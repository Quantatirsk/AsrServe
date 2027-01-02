"""Zero-transformers PyTorch BF16 engine for Cohere Transcribe 2.0 (2B).

Loads the pinned, SHA-256 verified CohereLabs/cohere-transcribe-2.0 snapshot directly
via safetensors + pure-Python SimpleTokenizer, avoiding transformers/tokenizers/torchaudio
version conflicts inside vendor Ascend CANN and Iluvatar CoreX containers (Python 3.10+).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from app.backends.assets import FILES, MODEL_DIR
from app.backends.protocol import RATE, BackendError, Clip, Hypothesis
from vendor.cohere_mlx.tokenizer import SimpleTokenizer

logger = logging.getLogger(__name__)

EPSILON = 1e-5
LOG_ZERO_GUARD = float(2.0**-24)
MIN_CLIP_SAMPLES = RATE // 10  # 0.1 s minimum window
DEFAULT_EOS_CHECK_INTERVAL = 8
DEFAULT_MAX_DECODE_GRAPHS = 16
_CROSS_BUCKETS = (64, 128, 192, 256, 320, 384, 448, 512)


def resolve_model_dir(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit
    override = os.getenv("COHERE_MODEL_DIR", "").strip()
    return Path(override) if override else MODEL_DIR


def verify_snapshot(root: Path) -> None:
    """Python 3.10+ compatible SHA-256 check (does not rely on 3.11+ hashlib.file_digest)."""
    for name, (size, expected) in FILES.items():
        path = root / name
        if not path.is_file() or path.stat().st_size != size:
            raise RuntimeError(
                f"Missing or corrupt {name} under {root}. "
                "Run `python -m scripts.prepare_models --download-only` first."
            )
        with path.open("rb") as f:
            if hasattr(hashlib, "file_digest"):
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            else:
                h = hashlib.sha256()
                while chunk := f.read(4 << 20):
                    h.update(chunk)
                digest = h.hexdigest()
        if digest != expected:
            raise RuntimeError(f"SHA-256 mismatch for {path}")


def _hertz_to_mel_slaney(freq: float | np.ndarray) -> float | np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    mels = 3.0 * freq / 200.0
    if isinstance(freq, np.ndarray):
        log_region = freq >= min_log_hertz
        mels[log_region] = min_log_mel + np.log(freq[log_region] / min_log_hertz) * logstep
    elif freq >= min_log_hertz:
        mels = min_log_mel + np.log(freq / min_log_hertz) * logstep
    return mels


def _mel_to_hertz_slaney(mels: float | np.ndarray) -> float | np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freq = 200.0 * mels / 3.0
    if isinstance(mels, np.ndarray):
        log_region = mels >= min_log_mel
        freq[log_region] = min_log_hertz * np.exp(logstep * (mels[log_region] - min_log_mel))
    elif mels >= min_log_mel:
        freq = min_log_hertz * np.exp(logstep * (mels - min_log_mel))
    return freq


def build_slaney_mel_filter_bank(
    num_frequency_bins: int = 257,
    num_mel_filters: int = 128,
    min_frequency: float = 0.0,
    max_frequency: float = 8000.0,
    sampling_rate: int = 16000,
) -> np.ndarray:
    """Pure-NumPy Slaney Mel filterbank matching CohereAsrFeatureExtractor."""
    mel_min = _hertz_to_mel_slaney(min_frequency)
    mel_max = _hertz_to_mel_slaney(max_frequency)
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2)
    filter_freqs = _mel_to_hertz_slaney(mel_freqs)
    fft_freqs = np.linspace(0, sampling_rate // 2, num_frequency_bins)

    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    mel_filters = np.maximum(np.zeros(1), np.minimum(down_slopes, up_slopes)).astype(
        np.float32, copy=False
    )
    enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
    mel_filters *= np.expand_dims(enorm, 0)
    return np.ascontiguousarray(mel_filters, dtype=np.float32)


def default_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """FP32-accumulated RMSNorm so eps=2.44140625e-10 never underflows in BF16/FP16."""
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return normed.to(x.dtype) * weight


def default_apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """NeoX split-half RoPE on (B, H, T, D) with cos/sin of shape (1, 1, T, D)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x.float() * cos + rotated.float() * sin).to(x.dtype)


def default_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Split-half SwiGLU activation: SiLU(gate) * up."""
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def default_encoder_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    pad_head_to: int | None = None,
    *,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bidirectional encoder self-attention on (B, H, T, D) with optional head-dim padding."""
    orig_d = q.shape[-1]
    if pad_head_to is not None and pad_head_to > orig_d:
        pad = pad_head_to - orig_d
        q = F.pad(q, (0, pad))
        k = F.pad(k, (0, pad))
        v = F.pad(v, (0, pad))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=scale)
    if out.shape[-1] != orig_d:
        out = out[..., :orig_d]
    return out


class AcceleratorOps(Protocol):
    """Pluggable device hooks for Ascend NPU (torch_npu) or Iluvatar CoreX (ixformer)."""

    device: torch.device
    dtype: torch.dtype
    encoder_head_pad_to: int | None

    def rms_norm(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor: ...

    def apply_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor: ...

    def encoder_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        *,
        valid_lens: list[int] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    def synchronize(self) -> None: ...


@dataclass
class DefaultTorchOps:
    """Portable PyTorch ops (used on CPU/MPS/CUDA and as hardware fallback)."""

    device: torch.device
    dtype: torch.dtype = torch.bfloat16
    encoder_head_pad_to: int | None = None

    def rms_norm(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        return default_rms_norm(x, weight, eps)

    def apply_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return default_apply_rope(x, cos, sin)

    def swiglu(self, gate_up: torch.Tensor) -> torch.Tensor:
        return default_swiglu(gate_up)

    def encoder_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        *,
        valid_lens: list[int] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del valid_lens
        return default_encoder_attention(
            q, k, v, scale, self.encoder_head_pad_to, attn_mask=attn_mask
        )

    def decoder_self_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        *,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        is_decode: bool = False,
    ) -> torch.Tensor:
        del is_decode
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, scale=scale, is_causal=is_causal
        )

    def decoder_cross_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        *,
        attn_mask: torch.Tensor | None = None,
        is_decode: bool = False,
    ) -> torch.Tensor:
        del is_decode
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=scale)

    def synchronize(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()


class TorchMelFeatureExtractor:
    """CPU FP32 Mel-STFT extractor bit-compatible with CohereAsrFeatureExtractor."""

    def __init__(
        self,
        feature_size: int = 128,
        sampling_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        preemphasis: float = 0.97,
        dither: float = 1e-5,
        max_audio_clip_s: float = 35.0,
    ) -> None:
        self.feature_size = int(feature_size)
        self.sampling_rate = int(sampling_rate)
        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.hop_length = int(hop_length)
        self.preemphasis = float(preemphasis) if preemphasis is not None else 0.0
        self.dither = float(dither)

        n_freqs = self.n_fft // 2 + 1
        win_pad_left = (self.n_fft - self.win_length) // 2
        self._center_pad_win = self.n_fft // 2 - win_pad_left

        self._window = torch.from_numpy(
            np.ascontiguousarray(np.hanning(self.win_length), np.float32)
        )
        self._mel_filters = torch.from_numpy(
            build_slaney_mel_filter_bank(
                num_frequency_bins=n_freqs,
                num_mel_filters=self.feature_size,
                min_frequency=0.0,
                max_frequency=self.sampling_rate / 2.0,
                sampling_rate=self.sampling_rate,
            )
        )
        init_cap = max(1, int(round((max_audio_clip_s + 5.0) * self.sampling_rate)))
        self._dither_np = self._build_dither(init_cap)

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> TorchMelFeatureExtractor:
        cfg_path = model_dir / "processor_config.json"
        fe: dict[str, object] = {}
        if cfg_path.is_file():
            fe = json.loads(cfg_path.read_text(encoding="utf-8")).get("feature_extractor", {})
        return cls(
            feature_size=int(fe.get("feature_size", 128)),  # type: ignore[arg-type]
            sampling_rate=int(fe.get("sampling_rate", 16000)),  # type: ignore[arg-type]
            n_fft=int(fe.get("n_fft", 512)),  # type: ignore[arg-type]
            win_length=int(fe.get("win_length", 400)),  # type: ignore[arg-type]
            hop_length=int(fe.get("hop_length", 160)),  # type: ignore[arg-type]
            preemphasis=float(fe.get("preemphasis", 0.97)),  # type: ignore[arg-type]
            dither=float(fe.get("dither", 1e-5)),  # type: ignore[arg-type]
            max_audio_clip_s=float(fe.get("max_audio_clip_s", 35.0)),  # type: ignore[arg-type]
        )

    def _build_dither(self, length: int) -> np.ndarray:
        if self.dither <= 0.0:
            return np.zeros(length, dtype=np.float32)
        rng = np.random.default_rng(42)
        return np.ascontiguousarray(rng.standard_normal(length) * self.dither, dtype=np.float32)

    def extract_cpu(self, waveform: np.ndarray) -> torch.Tensor:
        """Compute (1, T_in, 128) FP32 Mel features on CPU (thread-safe across workers)."""
        wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if wav.size < MIN_CLIP_SAMPLES:
            wav = np.pad(wav, (0, MIN_CLIP_SAMPLES - wav.size))
        n = int(wav.shape[0])
        valid_len = (n + (self.n_fft // 2) * 2 - self.n_fft) // self.hop_length
        if valid_len <= 1:
            return torch.zeros((1, max(1, valid_len), self.feature_size), dtype=torch.float32)

        dither_arr = self._dither_np
        if n > dither_arr.shape[0]:
            dither_arr = self._build_dither(max(n, dither_arr.shape[0] * 2))
            self._dither_np = dither_arr

        x = wav + dither_arr[:n] if self.dither > 0.0 else wav
        pad_l = self._center_pad_win
        min_len = (valid_len - 1) * self.hop_length + self.win_length
        total_len = max(pad_l + n + pad_l, min_len)

        buf = np.zeros(total_len, dtype=np.float32)
        if self.preemphasis != 0.0:
            buf[pad_l] = x[0]
            if n > 1:
                buf[pad_l + 1 : pad_l + n] = x[1:] - np.float32(self.preemphasis) * x[:-1]
        else:
            buf[pad_l : pad_l + n] = x

        frames = torch.from_numpy(buf).unfold(0, self.win_length, self.hop_length)[:valid_len]
        windowed = frames * self._window
        spec = torch.fft.rfft(windowed, n=self.n_fft, dim=-1)
        power = spec.real.square() + spec.imag.square()

        mel = power @ self._mel_filters
        mel = torch.log(mel + LOG_ZERO_GUARD)
        mel = mel - mel.mean(dim=0, keepdim=True)
        std = torch.sqrt(mel.square().sum(dim=0, keepdim=True) / float(valid_len - 1))
        mel = mel / (std + EPSILON)
        return mel.unsqueeze(0)

    def extract(
        self, waveform: np.ndarray, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        return self.extract_cpu(waveform).to(device=device, dtype=dtype)


@dataclass
class _SubsamplerWeights:
    conv0_w: torch.Tensor
    conv0_b: torch.Tensor
    conv2_w: torch.Tensor
    conv2_b: torch.Tensor
    conv3_w: torch.Tensor
    conv3_b: torch.Tensor
    conv5_w: torch.Tensor
    conv5_b: torch.Tensor
    conv6_w: torch.Tensor
    conv6_b: torch.Tensor
    out_w: torch.Tensor
    out_b: torch.Tensor


@dataclass
class _EncFFN:
    norm: torch.Tensor
    gate_up_w: torch.Tensor
    gate_up_b: torch.Tensor
    down_w: torch.Tensor
    down_b: torch.Tensor


@dataclass
class _EncoderLayer:
    ff1: _EncFFN
    norm_sa: torch.Tensor
    qkv_w: torch.Tensor
    sa_q_norm: torch.Tensor
    sa_k_norm: torch.Tensor
    sa_out_w: torch.Tensor
    sa_out_b: torch.Tensor
    norm_conv: torch.Tensor
    pw1_w: torch.Tensor
    pw1_b: torch.Tensor
    dw_w_2d: torch.Tensor
    dw_b: torch.Tensor
    pw2_w: torch.Tensor
    pw2_b: torch.Tensor
    ff2: _EncFFN


@dataclass
class _DecoderLayer:
    self_norm: torch.Tensor
    self_qkv_w: torch.Tensor
    self_q_norm: torch.Tensor
    self_k_norm: torch.Tensor
    self_o_w: torch.Tensor
    cross_norm: torch.Tensor
    cross_q_w: torch.Tensor
    cross_q_norm: torch.Tensor
    cross_o_w: torch.Tensor
    ffn_norm: torch.Tensor
    ffn_gate_up_w: torch.Tensor
    ffn_down_w: torch.Tensor


@dataclass
class _CapturedDecodeGraph:
    graph: torch.cuda.CUDAGraph
    tok: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    pos: torch.Tensor
    sa_mask: torch.Tensor
    cross_ks: list[torch.Tensor]
    cross_vs: list[torch.Tensor]
    cross_mask: torch.Tensor
    k_caches: list[torch.Tensor]
    v_caches: list[torch.Tensor]
    next_toks: torch.Tensor


def _fold_bn_into_dw_conv2d(
    dw_w: torch.Tensor,
    dw_b: torch.Tensor,
    bn_w: torch.Tensor,
    bn_b: torch.Tensor,
    bn_mean: torch.Tensor,
    bn_var: torch.Tensor,
    dtype: torch.dtype,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold BatchNorm1d into depthwise Conv1d in FP32 and reshape as (C, 1, 1, K) for Conv2d."""
    scale = bn_w.float() * torch.rsqrt(bn_var.float() + eps)
    w_fused = (dw_w.float() * scale[:, None, None]).unsqueeze(2).to(dtype).contiguous()
    b_fused = ((dw_b.float() - bn_mean.float()) * scale + bn_b.float()).to(dtype).contiguous()
    return w_fused, b_fused


def _zero_pad_4d(x: torch.Tensor, lengths: list[int]) -> None:
    """Zero time frames past each item's valid length in a (B, C, T, F) tensor."""
    max_t = int(x.shape[2])
    for b, length in enumerate(lengths):
        if length < max_t:
            x[b, :, max(length, 0) :, :].zero_()


def _bucket_cross_t(max_t: int) -> int:
    for cap in _CROSS_BUCKETS:
        if max_t <= cap:
            return cap
    return ((max_t + 63) // 64) * 64


def _bucket_indices_by_length(
    lengths: list[int], *, max_ratio: float = 1.6, min_spread: int = 160
) -> list[list[int]]:
    """Group clip indices into length-homogeneous sub-batches to avoid excess encoder padding."""
    n = len(lengths)
    if n <= 1:
        return [list(range(n))]
    order = sorted(range(n), key=lambda i: lengths[i], reverse=True)
    buckets: list[list[int]] = [[order[0]]]
    hi = lengths[order[0]]
    for idx in order[1:]:
        cur = lengths[idx]
        if hi - cur > min_spread and hi > cur * max_ratio:
            buckets.append([idx])
            hi = cur
        else:
            buckets[-1].append(idx)
    return buckets


class _RopeTable:
    """Cached FP32 cos/sin tables on target device for split-half RoPE."""

    def __init__(self, head_dim: int, theta: float, device: torch.device) -> None:
        self.head_dim = head_dim
        self.theta = theta
        self.device = device
        self._inv_freq = 1.0 / (
            theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / float(head_dim))
        )
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        self._cap = 0

    def _ensure(self, length: int) -> None:
        if length <= self._cap:
            return
        cap = max(length, 512, self._cap * 2)
        pos = torch.arange(cap, dtype=torch.float32, device=self.device)
        angles = torch.outer(pos, self._inv_freq)
        cos_h = torch.cos(angles)
        sin_h = torch.sin(angles)
        self._cos = torch.cat((cos_h, cos_h), dim=-1).view(1, 1, cap, self.head_dim).contiguous()
        self._sin = torch.cat((sin_h, sin_h), dim=-1).view(1, 1, cap, self.head_dim).contiguous()
        self._cap = cap

    def slice(self, start: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        self._ensure(start + length)
        assert self._cos is not None and self._sin is not None
        return (
            self._cos[:, :, start : start + length, :],
            self._sin[:, :, start : start + length, :],
        )


class CohereAsrV2TorchModel:
    """Pure-PyTorch BF16 execution graph for CohereAsrV2ForConditionalGeneration."""

    def __init__(
        self,
        model_dir: Path,
        ops: AcceleratorOps,
        *,
        eos_check_interval: int | None = None,
        use_decode_graph: bool | None = None,
    ) -> None:
        self.ops = ops
        self.device = ops.device
        self.dtype = ops.dtype

        if eos_check_interval is None:
            eos_check_interval = int(
                os.getenv("WORKER_EOS_CHECK_INTERVAL", str(DEFAULT_EOS_CHECK_INTERVAL))
            )
        self.eos_check_interval = max(1, int(eos_check_interval))

        if use_decode_graph is None:
            use_decode_graph = os.getenv("WORKER_USE_DECODE_GRAPH", "0").strip() in (
                "1",
                "true",
                "yes",
            )
        self.use_decode_graph = bool(use_decode_graph) and self.device.type == "cuda"

        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        enc_cfg, dec_cfg = cfg["encoder_config"], cfg["decoder_config"]

        self.enc_hidden = int(enc_cfg["hidden_size"])
        self.enc_layers_n = int(enc_cfg["num_hidden_layers"])
        self.enc_heads = int(enc_cfg["num_attention_heads"])
        self.enc_head_dim = self.enc_hidden // self.enc_heads
        self.enc_scale = self.enc_head_dim**-0.5
        self.enc_eps = float(enc_cfg["rms_norm_eps"])
        self.enc_rope_base = float(enc_cfg["rope_parameters"]["rope_theta"])
        self.enc_conv_pad = (int(enc_cfg["conv_kernel_size"]) - 1) // 2
        ff_scale = float(enc_cfg["feed_forward_residual_scale"])
        self.sub_channels = int(enc_cfg["subsampling_conv_channels"])

        self.dec_hidden = int(dec_cfg["hidden_size"])
        self.dec_layers_n = int(dec_cfg["num_hidden_layers"])
        self.dec_heads = int(dec_cfg["num_attention_heads"])
        self.dec_kv_heads = int(dec_cfg["num_key_value_heads"])
        self.dec_head_dim = int(dec_cfg["head_dim"])
        self.dec_scale = self.dec_head_dim**-0.5
        self.dec_eps = float(dec_cfg["rms_norm_eps"])
        self.dec_rope_base = float(dec_cfg["rope_parameters"]["rope_theta"])
        self.eos_token_id = int(cfg["eos_token_id"])

        self._enc_rope = _RopeTable(self.enc_head_dim, self.enc_rope_base, self.device)
        self._dec_rope = _RopeTable(self.dec_head_dim, self.dec_rope_base, self.device)

        # Static reusable KV cache buffers & causal step mask table.
        self._kv_cache_cap = 0
        self._kv_cache_batch = 0
        self._k_cache_pool: list[torch.Tensor] = []
        self._v_cache_pool: list[torch.Tensor] = []
        self._step_mask_table: torch.Tensor | None = None
        self._step_pos_table: torch.Tensor | None = None

        # Optional captured CUDA graphs keyed by (batch_size, cross_bucket, cache_cap).
        self.max_decode_graphs = max(
            1, int(os.getenv("WORKER_MAX_DECODE_GRAPHS", str(DEFAULT_MAX_DECODE_GRAPHS)))
        )
        self._decode_graphs: dict[tuple[int, int, int], _CapturedDecodeGraph] = {}
        self._compiled_decode_step = None
        compile_hook = getattr(self.ops, "compile_decode_step", None)
        if callable(compile_hook):
            self._compiled_decode_step = compile_hook(self._decoder_step_eager)

        self._load_weights(model_dir / "model.safetensors", ff_scale)

    def _swiglu(self, gate_up: torch.Tensor) -> torch.Tensor:
        fn = getattr(self.ops, "swiglu", None)
        if callable(fn):
            return fn(gate_up)
        return default_swiglu(gate_up)

    def _dec_self_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        is_decode: bool = False,
    ) -> torch.Tensor:
        fn = getattr(self.ops, "decoder_self_attention", None)
        if callable(fn):
            return fn(
                q,
                k,
                v,
                self.dec_scale,
                attn_mask=attn_mask,
                is_causal=is_causal,
                is_decode=is_decode,
            )
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, scale=self.dec_scale, is_causal=is_causal
        )

    def _dec_cross_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        is_decode: bool = False,
    ) -> torch.Tensor:
        fn = getattr(self.ops, "decoder_cross_attention", None)
        if callable(fn):
            return fn(q, k, v, self.dec_scale, attn_mask=attn_mask, is_decode=is_decode)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.dec_scale)

    def _ensure_step_tables(self, max_cache: int) -> int:
        cache_cap = ((max_cache + 15) // 16) * 16
        if self._step_mask_table is None or cache_cap > int(self._step_mask_table.shape[0]):
            new_cap = max(
                cache_cap, int(self._step_mask_table.shape[0]) if self._step_mask_table is not None else 0
            )
            idx = torch.arange(new_cap, device=self.device)
            # _step_mask_table[offset] has shape (1, 1, 1, new_cap): True for 0..offset.
            self._step_mask_table = (idx.unsqueeze(0) <= idx.unsqueeze(1)).view(
                new_cap, 1, 1, 1, new_cap
            )
            self._step_pos_table = torch.arange(new_cap, device=self.device, dtype=torch.int64)
        return cache_cap

    def _ensure_kv_pool(self, batch_size: int, cache_cap: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if batch_size > self._kv_cache_batch or cache_cap > self._kv_cache_cap:
            new_b = max(batch_size, self._kv_cache_batch)
            new_cap = max(cache_cap, self._kv_cache_cap)
            self._k_cache_pool = [
                torch.zeros(
                    (new_b, self.dec_heads, new_cap, self.dec_head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
                for _ in range(self.dec_layers_n)
            ]
            self._v_cache_pool = [
                torch.zeros(
                    (new_b, self.dec_heads, new_cap, self.dec_head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
                for _ in range(self.dec_layers_n)
            ]
            self._kv_cache_batch = new_b
            self._kv_cache_cap = new_cap

        k_views = [buf[:batch_size, :, :cache_cap, :] for buf in self._k_cache_pool]
        v_views = [buf[:batch_size, :, :cache_cap, :] for buf in self._v_cache_pool]
        return k_views, v_views

    def _load_weights(self, st_path: Path, ff_scale: float) -> None:
        raw = load_file(str(st_path), device="cpu")
        dev, dt = self.device, self.dtype

        def mv(key: str) -> torch.Tensor:
            return raw[key].to(device=dev, dtype=dt).contiguous()

        self.subsampler = _SubsamplerWeights(
            conv0_w=mv("encoder.pre_encode.conv.0.weight"),
            conv0_b=mv("encoder.pre_encode.conv.0.bias"),
            conv2_w=mv("encoder.pre_encode.conv.2.weight"),
            conv2_b=mv("encoder.pre_encode.conv.2.bias"),
            conv3_w=mv("encoder.pre_encode.conv.3.weight"),
            conv3_b=mv("encoder.pre_encode.conv.3.bias"),
            conv5_w=mv("encoder.pre_encode.conv.5.weight"),
            conv5_b=mv("encoder.pre_encode.conv.5.bias"),
            conv6_w=mv("encoder.pre_encode.conv.6.weight"),
            conv6_b=mv("encoder.pre_encode.conv.6.bias"),
            out_w=mv("encoder.pre_encode.out.weight"),
            out_b=mv("encoder.pre_encode.out.bias"),
        )

        def load_ffn(prefix: str, idx: int) -> _EncFFN:
            fp = f"{prefix}.feed_forward{idx}"
            gate_up_w = torch.cat(
                (raw[f"{fp}.gate_proj.weight"], raw[f"{fp}.up_proj.weight"]), dim=0
            )
            gate_up_b = torch.cat((raw[f"{fp}.gate_proj.bias"], raw[f"{fp}.up_proj.bias"]), dim=0)
            down_w = (raw[f"{fp}.down_proj.weight"].float() * ff_scale).to(dt)
            down_b = (raw[f"{fp}.down_proj.bias"].float() * ff_scale).to(dt)
            return _EncFFN(
                norm=mv(f"{prefix}.norm_feed_forward{idx}.weight"),
                gate_up_w=gate_up_w.to(device=dev, dtype=dt).contiguous(),
                gate_up_b=gate_up_b.to(device=dev, dtype=dt).contiguous(),
                down_w=down_w.to(device=dev).contiguous(),
                down_b=down_b.to(device=dev).contiguous(),
            )

        self.encoder_layers: list[_EncoderLayer] = []
        for i in range(self.enc_layers_n):
            p = f"encoder.layers.{i}"
            dw_w_2d, dw_b = _fold_bn_into_dw_conv2d(
                raw[f"{p}.conv.depthwise_conv.weight"],
                raw[f"{p}.conv.depthwise_conv.bias"],
                raw[f"{p}.conv.batch_norm.weight"],
                raw[f"{p}.conv.batch_norm.bias"],
                raw[f"{p}.conv.batch_norm.running_mean"],
                raw[f"{p}.conv.batch_norm.running_var"],
                dtype=dt,
            )
            qkv_w = torch.cat(
                (
                    raw[f"{p}.self_attn.linear_q.weight"],
                    raw[f"{p}.self_attn.linear_k.weight"],
                    raw[f"{p}.self_attn.linear_v.weight"],
                ),
                dim=0,
            )
            pw1 = (
                raw[f"{p}.conv.pointwise_conv1.weight"]
                .squeeze(-1)
                .to(device=dev, dtype=dt)
                .contiguous()
            )
            pw2 = (
                raw[f"{p}.conv.pointwise_conv2.weight"]
                .squeeze(-1)
                .to(device=dev, dtype=dt)
                .contiguous()
            )
            self.encoder_layers.append(
                _EncoderLayer(
                    ff1=load_ffn(p, 1),
                    norm_sa=mv(f"{p}.norm_self_att.weight"),
                    qkv_w=qkv_w.to(device=dev, dtype=dt).contiguous(),
                    sa_q_norm=mv(f"{p}.self_attn.q_norm.weight"),
                    sa_k_norm=mv(f"{p}.self_attn.k_norm.weight"),
                    sa_out_w=mv(f"{p}.self_attn.linear_out.weight"),
                    sa_out_b=mv(f"{p}.self_attn.linear_out.bias"),
                    norm_conv=mv(f"{p}.norm_conv.weight"),
                    pw1_w=pw1,
                    pw1_b=mv(f"{p}.conv.pointwise_conv1.bias"),
                    dw_w_2d=dw_w_2d.to(device=dev),
                    dw_b=dw_b.to(device=dev),
                    pw2_w=pw2,
                    pw2_b=mv(f"{p}.conv.pointwise_conv2.bias"),
                    ff2=load_ffn(p, 2),
                )
            )

        self.enc_final_norm = mv("encoder.final_norm.weight")
        self.encoder_bridge_w = mv("transf_decoder._decoder.encoder_bridge.weight")
        self.embed_w = mv("transf_decoder._decoder.embedding.token_embedding.weight")
        self.dec_final_norm = mv("transf_decoder._decoder.final_norm.weight")

        self.decoder_layers: list[_DecoderLayer] = []
        cross_kv_weights: list[torch.Tensor] = []
        cross_k_norms: list[torch.Tensor] = []
        for i in range(self.dec_layers_n):
            p = f"transf_decoder._decoder.layers.{i}"
            cross_kv_weights.append(raw[f"{p}.cross_attention.k_proj.weight"])
            cross_kv_weights.append(raw[f"{p}.cross_attention.v_proj.weight"])
            cross_k_norms.append(mv(f"{p}.cross_attention.k_norm.weight"))
            self_qkv = torch.cat(
                (
                    raw[f"{p}.self_attention.q_proj.weight"],
                    raw[f"{p}.self_attention.k_proj.weight"],
                    raw[f"{p}.self_attention.v_proj.weight"],
                ),
                dim=0,
            )
            ffn_gate_up = torch.cat(
                (
                    raw[f"{p}.ffn.gate_proj.weight"],
                    raw[f"{p}.ffn.up_proj.weight"],
                ),
                dim=0,
            )
            self.decoder_layers.append(
                _DecoderLayer(
                    self_norm=mv(f"{p}.self_norm.weight"),
                    self_qkv_w=self_qkv.to(device=dev, dtype=dt).contiguous(),
                    self_q_norm=mv(f"{p}.self_attention.q_norm.weight"),
                    self_k_norm=mv(f"{p}.self_attention.k_norm.weight"),
                    self_o_w=mv(f"{p}.self_attention.o_proj.weight"),
                    cross_norm=mv(f"{p}.cross_norm.weight"),
                    cross_q_w=mv(f"{p}.cross_attention.q_proj.weight"),
                    cross_q_norm=mv(f"{p}.cross_attention.q_norm.weight"),
                    cross_o_w=mv(f"{p}.cross_attention.o_proj.weight"),
                    ffn_norm=mv(f"{p}.ffn_norm.weight"),
                    ffn_gate_up_w=ffn_gate_up.to(device=dev, dtype=dt).contiguous(),
                    ffn_down_w=mv(f"{p}.ffn.down_proj.weight"),
                )
            )

        self.cross_kv_cat_w = (
            torch.cat(cross_kv_weights, dim=0).to(device=dev, dtype=dt).contiguous()
        )
        self.cross_k_norms: list[torch.Tensor] = cross_k_norms

    def _run_enc_ffn(self, x: torch.Tensor, ffn: _EncFFN) -> torch.Tensor:
        h = self.ops.rms_norm(x, ffn.norm, self.enc_eps)
        gate_up = F.linear(h, ffn.gate_up_w, ffn.gate_up_b)
        return x + F.linear(self._swiglu(gate_up), ffn.down_w, ffn.down_b)

    def _encode_padded_batch(
        self, mels_padded: torch.Tensor, input_lens: list[int]
    ) -> list[list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run 48-layer Conformer encoder on a (B, max_T_in, 128) batch with exact padding masks."""
        bsz = int(mels_padded.shape[0])
        has_pad = bsz > 1 and any(length != input_lens[0] for length in input_lens)

        sub = self.subsampler
        c = self.sub_channels
        cur_lens = list(input_lens)
        x2d = mels_padded.unsqueeze(1)  # (B, 1, max_T_in, 128)

        x2d = F.silu(F.conv2d(x2d, sub.conv0_w, sub.conv0_b, stride=2, padding=1))
        cur_lens = [(length + 1) // 2 for length in cur_lens]
        if has_pad:
            _zero_pad_4d(x2d, cur_lens)

        x2d = F.conv2d(x2d, sub.conv2_w, sub.conv2_b, stride=2, padding=1, groups=c)
        cur_lens = [(length + 1) // 2 for length in cur_lens]
        x2d = F.silu(F.conv2d(x2d, sub.conv3_w, sub.conv3_b))
        if has_pad:
            _zero_pad_4d(x2d, cur_lens)

        x2d = F.conv2d(x2d, sub.conv5_w, sub.conv5_b, stride=2, padding=1, groups=c)
        cur_lens = [(length + 1) // 2 for length in cur_lens]
        x2d = F.silu(F.conv2d(x2d, sub.conv6_w, sub.conv6_b))
        if has_pad:
            _zero_pad_4d(x2d, cur_lens)

        t5 = int(x2d.shape[2])
        x = F.linear(x2d.permute(0, 2, 1, 3).reshape(bsz, t5, c * 16), sub.out_w, sub.out_b)

        cos, sin = self._enc_rope.slice(0, t5)
        h_n, h_d = self.enc_heads, self.enc_head_dim
        pad = self.enc_conv_pad
        enc_hidden = self.enc_hidden

        enc_attn_mask: torch.Tensor | None = None
        conv_valid_mask: torch.Tensor | None = None
        valid_lens_arg: list[int] | None = cur_lens if bsz > 1 else None
        if has_pad:
            lens_t = torch.tensor(cur_lens, device=self.device, dtype=torch.int64).unsqueeze(1)
            valid_bt = torch.arange(t5, device=self.device, dtype=torch.int64).unsqueeze(0) < lens_t
            enc_attn_mask = valid_bt.view(bsz, 1, 1, t5)
            conv_valid_mask = valid_bt.to(self.dtype).view(bsz, 1, 1, t5)

        for layer in self.encoder_layers:
            x = self._run_enc_ffn(x, layer.ff1)

            h = self.ops.rms_norm(x, layer.norm_sa, self.enc_eps)
            q, k, v = F.linear(h, layer.qkv_w).view(bsz, t5, 3, h_n, h_d).unbind(dim=2)
            q = self.ops.rms_norm(q, layer.sa_q_norm, self.enc_eps).transpose(1, 2)
            k = self.ops.rms_norm(k, layer.sa_k_norm, self.enc_eps).transpose(1, 2)
            v = v.transpose(1, 2)
            q = self.ops.apply_rope(q, cos, sin)
            k = self.ops.apply_rope(k, cos, sin)
            if valid_lens_arg is not None or enc_attn_mask is not None:
                attn = self.ops.encoder_attention(
                    q, k, v, self.enc_scale, valid_lens=valid_lens_arg, attn_mask=enc_attn_mask
                )
            else:
                attn = self.ops.encoder_attention(q, k, v, self.enc_scale)
            x = x + F.linear(
                attn.transpose(1, 2).reshape(bsz, t5, enc_hidden),
                layer.sa_out_w,
                layer.sa_out_b,
            )

            hc = self.ops.rms_norm(x, layer.norm_conv, self.enc_eps)
            gated = F.glu(F.linear(hc, layer.pw1_w, layer.pw1_b), dim=-1).transpose(1, 2).unsqueeze(2)
            if conv_valid_mask is not None:
                gated = gated * conv_valid_mask
            dw = F.conv2d(
                gated,
                layer.dw_w_2d,
                layer.dw_b,
                padding=(0, pad),
                groups=enc_hidden,
            )
            h_dw = F.silu(dw.squeeze(2).transpose(1, 2))
            x = x + F.linear(h_dw, layer.pw2_w, layer.pw2_b)

            x = self._run_enc_ffn(x, layer.ff2)

        enc_proj = F.linear(
            self.ops.rms_norm(x, self.enc_final_norm, self.enc_eps),
            self.encoder_bridge_w,
        )
        all_kv = F.linear(enc_proj, self.cross_kv_cat_w).view(
            bsz, t5, self.dec_layers_n, 2, self.dec_heads, self.dec_head_dim
        )

        # Normalize cross-keys once across the whole batch, then split per clip.
        layer_ck: list[torch.Tensor] = []
        layer_cv: list[torch.Tensor] = []
        for j in range(self.dec_layers_n):
            ck = self.ops.rms_norm(all_kv[:, :, j, 0], self.cross_k_norms[j], self.dec_eps)
            cv = all_kv[:, :, j, 1]
            layer_ck.append(ck.transpose(1, 2))  # (B, H, T, D)
            layer_cv.append(cv.transpose(1, 2))

        outputs: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        for b in range(bsz):
            tb = cur_lens[b]
            pairs = [
                (
                    layer_ck[j][b : b + 1, :, :tb, :].contiguous(),
                    layer_cv[j][b : b + 1, :, :tb, :].contiguous(),
                )
                for j in range(self.dec_layers_n)
            ]
            outputs.append(pairs)
        return outputs

    @torch.inference_mode()
    def encode_single(self, mel: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Encode (1, T_in, 128) Mel tensor into per-decoder-layer (ck, cv) of shape (1, 8, T_enc, 128)."""
        return self._encode_padded_batch(mel, [int(mel.shape[1])])[0]

    @torch.inference_mode()
    def encode_batch(
        self, mels: list[torch.Tensor]
    ) -> list[list[tuple[torch.Tensor, torch.Tensor]]]:
        """Encode variable-length (1, T_i, 128) Mel tensors using length-bucketed batched passes."""
        if not mels:
            return []
        if len(mels) == 1:
            return [self.encode_single(mels[0].to(device=self.device, dtype=self.dtype))]

        lengths = [int(m.shape[1]) for m in mels]
        buckets = _bucket_indices_by_length(lengths)
        results: list[list[tuple[torch.Tensor, torch.Tensor]] | None] = [None] * len(mels)

        for bucket in buckets:
            b_lens = [lengths[i] for i in bucket]
            max_t = max(b_lens)
            if len(bucket) == 1:
                idx = bucket[0]
                results[idx] = self.encode_single(
                    mels[idx].to(device=self.device, dtype=self.dtype)
                )
                continue
            buf = torch.zeros(
                (len(bucket), max_t, int(mels[bucket[0]].shape[2])),
                device=self.device,
                dtype=self.dtype,
            )
            for row, idx in enumerate(bucket):
                t_i = b_lens[row]
                buf[row, :t_i, :] = mels[idx][0].to(
                    device=self.device, dtype=self.dtype, non_blocking=True
                )
            encoded = self._encode_padded_batch(buf, b_lens)
            for row, idx in enumerate(bucket):
                results[idx] = encoded[row]

        return [r for r in results if r is not None]

    def _decoder_step_eager(
        self,
        tok: torch.Tensor,
        cos_st: torch.Tensor,
        sin_st: torch.Tensor,
        pos_idx: torch.Tensor,
        sa_mask: torch.Tensor,
        cross_ks: list[torch.Tensor],
        cross_vs: list[torch.Tensor],
        cross_mask: torch.Tensor | None,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
    ) -> torch.Tensor:
        """Single static-shape autoregressive decode step over all 8 decoder layers."""
        batch_size = int(tok.shape[0])
        dh_n, dkv_n, dh_d = self.dec_heads, self.dec_kv_heads, self.dec_head_dim
        gqa_rep = dh_n // dkv_n
        q_dim = dh_n * dh_d
        kv_dim = dkv_n * dh_d

        x = F.embedding(tok, self.embed_w)  # (B, 1, hidden)
        for i, layer in enumerate(self.decoder_layers):
            h = self.ops.rms_norm(x, layer.self_norm, self.dec_eps)
            q_raw, k_raw, v_raw = F.linear(h, layer.self_qkv_w).split(
                (q_dim, kv_dim, kv_dim), dim=-1
            )
            q = self.ops.rms_norm(
                q_raw.view(batch_size, 1, dh_n, dh_d), layer.self_q_norm, self.dec_eps
            ).transpose(1, 2)
            k = self.ops.rms_norm(
                k_raw.view(batch_size, 1, dkv_n, dh_d), layer.self_k_norm, self.dec_eps
            ).transpose(1, 2)
            v = v_raw.view(batch_size, 1, dkv_n, dh_d).transpose(1, 2)
            q = self.ops.apply_rope(q, cos_st, sin_st)
            k = self.ops.apply_rope(k, cos_st, sin_st)

            # Expand GQA only for this single token instead of copying full KV history each step.
            if gqa_rep > 1:
                k = k.repeat_interleave(gqa_rep, dim=1)
                v = v.repeat_interleave(gqa_rep, dim=1)

            k_caches[i].index_copy_(2, pos_idx, k)
            v_caches[i].index_copy_(2, pos_idx, v)

            sa = self._dec_self_attn(
                q, k_caches[i], v_caches[i], attn_mask=sa_mask, is_decode=True
            )
            x = x + F.linear(
                sa.transpose(1, 2).reshape(batch_size, 1, self.dec_hidden), layer.self_o_w
            )

            hc = self.ops.rms_norm(x, layer.cross_norm, self.dec_eps)
            cq = self.ops.rms_norm(
                F.linear(hc, layer.cross_q_w).view(batch_size, 1, dh_n, dh_d),
                layer.cross_q_norm,
                self.dec_eps,
            ).transpose(1, 2)
            ca = self._dec_cross_attn(
                cq, cross_ks[i], cross_vs[i], attn_mask=cross_mask, is_decode=True
            )
            x = x + F.linear(
                ca.transpose(1, 2).reshape(batch_size, 1, self.dec_hidden), layer.cross_o_w
            )

            hf = self.ops.rms_norm(x, layer.ffn_norm, self.dec_eps)
            x = x + F.linear(self._swiglu(F.linear(hf, layer.ffn_gate_up_w)), layer.ffn_down_w)

        last_h = self.ops.rms_norm(x[:, 0, :], self.dec_final_norm, self.dec_eps)
        return torch.argmax(F.linear(last_h, self.embed_w), dim=-1)

    def _get_or_capture_decode_graph(
        self, batch_size: int, padded_t: int, cache_cap: int
    ) -> _CapturedDecodeGraph | None:
        key = (batch_size, padded_t, cache_cap)
        cached = self._decode_graphs.get(key)
        if cached is not None:
            return cached
        if len(self._decode_graphs) >= self.max_decode_graphs:
            return None
        try:
            static_tok = torch.zeros((batch_size, 1), device=self.device, dtype=torch.int64)
            static_cos = torch.ones(
                (1, 1, 1, self.dec_head_dim), device=self.device, dtype=torch.float32
            )
            static_sin = torch.zeros(
                (1, 1, 1, self.dec_head_dim), device=self.device, dtype=torch.float32
            )
            static_pos = torch.zeros((1,), device=self.device, dtype=torch.int64)
            static_sa_mask = torch.ones((1, 1, 1, cache_cap), device=self.device, dtype=torch.bool)
            static_cross_ks = [
                torch.zeros(
                    (batch_size, self.dec_heads, padded_t, self.dec_head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
                for _ in range(self.dec_layers_n)
            ]
            static_cross_vs = [
                torch.zeros(
                    (batch_size, self.dec_heads, padded_t, self.dec_head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
                for _ in range(self.dec_layers_n)
            ]
            static_cross_mask = torch.ones(
                (batch_size, 1, 1, padded_t), device=self.device, dtype=torch.bool
            )
            static_k_caches = [
                torch.zeros(
                    (batch_size, self.dec_heads, cache_cap, self.dec_head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
                for _ in range(self.dec_layers_n)
            ]
            static_v_caches = [
                torch.zeros(
                    (batch_size, self.dec_heads, cache_cap, self.dec_head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
                for _ in range(self.dec_layers_n)
            ]

            # Warmup on side stream before CUDA Graph capture.
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._decoder_step_eager(
                        static_tok,
                        static_cos,
                        static_sin,
                        static_pos,
                        static_sa_mask,
                        static_cross_ks,
                        static_cross_vs,
                        static_cross_mask,
                        static_k_caches,
                        static_v_caches,
                    )
            torch.cuda.current_stream(self.device).wait_stream(stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_next_toks = self._decoder_step_eager(
                    static_tok,
                    static_cos,
                    static_sin,
                    static_pos,
                    static_sa_mask,
                    static_cross_ks,
                    static_cross_vs,
                    static_cross_mask,
                    static_k_caches,
                    static_v_caches,
                )

            entry = _CapturedDecodeGraph(
                graph=graph,
                tok=static_tok,
                cos=static_cos,
                sin=static_sin,
                pos=static_pos,
                sa_mask=static_sa_mask,
                cross_ks=static_cross_ks,
                cross_vs=static_cross_vs,
                cross_mask=static_cross_mask,
                k_caches=static_k_caches,
                v_caches=static_v_caches,
                next_toks=static_next_toks,
            )
            self._decode_graphs[key] = entry
            return entry
        except Exception as exc:
            logger.warning("Disabling decode CUDA graph after capture error: %s", exc)
            self.use_decode_graph = False
            return None

    @torch.inference_mode()
    def batch_greedy_decode(
        self,
        prompt_batch: list[list[int]],
        cross_kv_list: list[list[tuple[torch.Tensor, torch.Tensor]]],
        max_new_tokens: int = 256,
    ) -> list[list[int]]:
        """Batched greedy decoding with static KV caches and periodic device-side EOS sync."""
        batch_size = len(cross_kv_list)
        if batch_size == 0:
            return []
        prompt_len = len(prompt_batch[0])
        if any(len(p) != prompt_len for p in prompt_batch):
            raise ValueError("All prompts in a batch must have identical prefix length")
        if max_new_tokens <= 0:
            return [list(p) for p in prompt_batch]

        max_cache = prompt_len + max_new_tokens
        dh_n, dkv_n, dh_d = self.dec_heads, self.dec_kv_heads, self.dec_head_dim
        gqa_rep = dh_n // dkv_n
        q_dim = dh_n * dh_d
        kv_dim = dkv_n * dh_d

        t_enc = [int(kv[0][0].shape[2]) for kv in cross_kv_list]
        max_t = max(t_enc)
        use_static_buckets = self.use_decode_graph or self._compiled_decode_step is not None
        padded_t = _bucket_cross_t(max_t) if use_static_buckets else ((max_t + 15) // 16) * 16

        cache_cap = self._ensure_step_tables(max_cache)
        assert self._step_mask_table is not None and self._step_pos_table is not None

        graph_entry = (
            self._get_or_capture_decode_graph(batch_size, padded_t, cache_cap)
            if self.use_decode_graph
            else None
        )
        if graph_entry is not None:
            k_caches = graph_entry.k_caches
            v_caches = graph_entry.v_caches
            cross_ks = graph_entry.cross_ks
            cross_vs = graph_entry.cross_vs
            for j in range(self.dec_layers_n):
                cross_ks[j].zero_()
                cross_vs[j].zero_()
                for b in range(batch_size):
                    tb = t_enc[b]
                    cross_ks[j][b, :, :tb, :] = cross_kv_list[b][j][0][0]
                    cross_vs[j][b, :, :tb, :] = cross_kv_list[b][j][1][0]
            lengths = torch.tensor(t_enc, device=self.device, dtype=torch.int64).unsqueeze(1)
            cross_mask = (
                torch.arange(padded_t, device=self.device, dtype=torch.int64).unsqueeze(0)
                < lengths
            ).view(batch_size, 1, 1, padded_t)
            graph_entry.cross_mask.copy_(cross_mask)
        else:
            k_caches, v_caches = self._ensure_kv_pool(batch_size, cache_cap)
            cross_ks = []
            cross_vs = []
            for j in range(self.dec_layers_n):
                if batch_size == 1 and padded_t == max_t:
                    cross_ks.append(cross_kv_list[0][j][0])
                    cross_vs.append(cross_kv_list[0][j][1])
                else:
                    ck_buf = torch.zeros(
                        (batch_size, dh_n, padded_t, dh_d), device=self.device, dtype=self.dtype
                    )
                    cv_buf = torch.zeros(
                        (batch_size, dh_n, padded_t, dh_d), device=self.device, dtype=self.dtype
                    )
                    for b in range(batch_size):
                        tb = t_enc[b]
                        ck_buf[b, :, :tb, :] = cross_kv_list[b][j][0][0]
                        cv_buf[b, :, :tb, :] = cross_kv_list[b][j][1][0]
                    cross_ks.append(ck_buf)
                    cross_vs.append(cv_buf)
            cross_mask = None
            if use_static_buckets or batch_size > 1 or padded_t != max_t:
                lengths = torch.tensor(t_enc, device=self.device, dtype=torch.int64).unsqueeze(1)
                cross_mask = (
                    torch.arange(padded_t, device=self.device, dtype=torch.int64).unsqueeze(0)
                    < lengths
                ).view(batch_size, 1, 1, padded_t)

        # Prefill prompt tokens into the expanded static KV cache.
        p_ids = torch.tensor(prompt_batch, device=self.device, dtype=torch.int64)
        x = F.embedding(p_ids, self.embed_w)
        cos_pf, sin_pf = self._dec_rope.slice(0, prompt_len)

        for i, layer in enumerate(self.decoder_layers):
            h = self.ops.rms_norm(x, layer.self_norm, self.dec_eps)
            q_raw, k_raw, v_raw = F.linear(h, layer.self_qkv_w).split(
                (q_dim, kv_dim, kv_dim), dim=-1
            )
            q = self.ops.rms_norm(
                q_raw.view(batch_size, prompt_len, dh_n, dh_d), layer.self_q_norm, self.dec_eps
            ).transpose(1, 2)
            k = self.ops.rms_norm(
                k_raw.view(batch_size, prompt_len, dkv_n, dh_d), layer.self_k_norm, self.dec_eps
            ).transpose(1, 2)
            v = v_raw.view(batch_size, prompt_len, dkv_n, dh_d).transpose(1, 2)
            q = self.ops.apply_rope(q, cos_pf, sin_pf)
            k = self.ops.apply_rope(k, cos_pf, sin_pf)

            k_exp = k.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else k
            v_exp = v.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else v
            k_caches[i][:, :, :prompt_len, :] = k_exp
            v_caches[i][:, :, :prompt_len, :] = v_exp

            sa = self._dec_self_attn(q, k_exp, v_exp, is_causal=prompt_len > 1, is_decode=False)
            x = x + F.linear(
                sa.transpose(1, 2).reshape(batch_size, prompt_len, self.dec_hidden),
                layer.self_o_w,
            )

            hc = self.ops.rms_norm(x, layer.cross_norm, self.dec_eps)
            cq = self.ops.rms_norm(
                F.linear(hc, layer.cross_q_w).view(batch_size, prompt_len, dh_n, dh_d),
                layer.cross_q_norm,
                self.dec_eps,
            ).transpose(1, 2)
            ca = self._dec_cross_attn(
                cq, cross_ks[i], cross_vs[i], attn_mask=cross_mask, is_decode=False
            )
            x = x + F.linear(
                ca.transpose(1, 2).reshape(batch_size, prompt_len, self.dec_hidden),
                layer.cross_o_w,
            )

            hf = self.ops.rms_norm(x, layer.ffn_norm, self.dec_eps)
            x = x + F.linear(self._swiglu(F.linear(hf, layer.ffn_gate_up_w)), layer.ffn_down_w)

        last_h = self.ops.rms_norm(x[:, -1, :], self.dec_final_norm, self.dec_eps)
        next_toks = torch.argmax(F.linear(last_h, self.embed_w), dim=-1)

        # Autoregressive decode with periodic device-side EOS check (eliminates per-step D2H sync).
        gen_buf = torch.empty((batch_size, max_new_tokens), device=self.device, dtype=torch.int64)
        finished_mask = torch.zeros(batch_size, device=self.device, dtype=torch.bool)
        eos = self.eos_token_id
        check_interval = self.eos_check_interval
        step_fn = (
            self._compiled_decode_step
            if self._compiled_decode_step is not None
            else self._decoder_step_eager
        )

        n_steps = max_new_tokens
        offset = prompt_len
        for step in range(max_new_tokens):
            gen_buf[:, step] = next_toks
            finished_mask |= next_toks == eos
            if (
                step == 0
                or (step + 1) % check_interval == 0
                or step + 1 >= max_new_tokens
            ):
                if step + 1 >= max_new_tokens or bool(finished_mask.all().item()):
                    n_steps = step + 1
                    break

            cos_st, sin_st = self._dec_rope.slice(offset, 1)
            sa_mask = self._step_mask_table[offset, :, :, :, :cache_cap]
            pos_idx = self._step_pos_table[offset : offset + 1]

            if graph_entry is not None:
                graph_entry.tok.copy_(next_toks.unsqueeze(1))
                graph_entry.cos.copy_(cos_st)
                graph_entry.sin.copy_(sin_st)
                graph_entry.pos.copy_(pos_idx)
                graph_entry.sa_mask.copy_(sa_mask)
                graph_entry.graph.replay()
                next_toks = graph_entry.next_toks
            else:
                next_toks = step_fn(
                    next_toks.unsqueeze(1),
                    cos_st,
                    sin_st,
                    pos_idx,
                    sa_mask,
                    cross_ks,
                    cross_vs,
                    cross_mask,
                    k_caches,
                    v_caches,
                )
            offset += 1

        # One single D2H transfer for the whole batch; truncate each clip at its first EOS.
        gen_rows = gen_buf[:, :n_steps].tolist()
        out_ids: list[list[int]] = []
        for p, row in zip(prompt_batch, gen_rows, strict=True):
            seq = list(p)
            for tv in row:
                tok_val = int(tv)
                seq.append(tok_val)
                if tok_val == eos:
                    break
            out_ids.append(seq)
        return out_ids


class CohereAsrV2TorchEngine:
    """High-level clip-to-text batch engine mirroring app.backends.mlx.Engine."""

    def __init__(
        self,
        ops: AcceleratorOps,
        model_dir: Path | None = None,
        *,
        max_batch_size: int = 8,
        max_new_tokens: int = 256,
        verify_checksums: bool = True,
        eos_check_interval: int | None = None,
        use_decode_graph: bool | None = None,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        resolved_dir = resolve_model_dir(model_dir)
        if verify_checksums:
            verify_snapshot(resolved_dir)

        self.ops = ops
        self.model_dir = resolved_dir
        self.max_batch_size = max_batch_size
        self.max_new_tokens = max_new_tokens

        proc_cfg = json.loads((resolved_dir / "processor_config.json").read_text(encoding="utf-8"))
        self.template: list[str] = list(proc_cfg["prompt_template"])
        self.auto_lang: str = str(proc_cfg["prompt_slots"]["language"]["auto"])
        self.tokenizer = SimpleTokenizer(resolved_dir / "tokenizer.json")
        self.features = TorchMelFeatureExtractor.from_model_dir(resolved_dir)
        self.model = CohereAsrV2TorchModel(
            resolved_dir,
            ops,
            eos_check_interval=eos_check_interval,
            use_decode_graph=use_decode_graph,
        )

    def device_info(self) -> dict[str, object]:
        info: dict[str, object] = {
            "device": str(self.ops.device),
            "dtype": str(self.ops.dtype),
            "encoder_head_pad_to": self.ops.encoder_head_pad_to,
            "max_batch_size": self.max_batch_size,
            "eos_check_interval": self.model.eos_check_interval,
            "decode_graph": self.model.use_decode_graph,
        }
        ops_info = getattr(self.ops, "diagnostics", None)
        if callable(ops_info):
            info.update(ops_info())
        return info

    def extract_mel_cpu(self, pcm: np.ndarray) -> torch.Tensor:
        """Compute CPU Mel features off the accelerator owner thread."""
        return self.features.extract_cpu(pcm)

    def _prompt_ids(self, language: str | None) -> list[int]:
        lang_tok = language or self.auto_lang
        ids: list[int] = []
        for slot in self.template:
            tid = self.tokenizer.token_to_id(
                slot.format(language=lang_tok, transcript_mode="verbatim")
            )
            if tid is None:
                raise BackendError(f"Unknown Cohere control token for slot {slot!r}")
            ids.append(tid)
        return ids

    def warmup(self) -> None:
        probe = Clip(0, 0, RATE // 2, np.zeros(RATE // 2, dtype=np.float32), None)
        res = self.transcribe_batch([probe])
        if not res or res[0].finish_reason != "eos":
            raise BackendError("PyTorch startup probe did not terminate cleanly with EOS")
        self.ops.synchronize()

    def transcribe_batch_mels(
        self, clips: list[Clip], mels: list[torch.Tensor]
    ) -> list[Hypothesis]:
        """Decode clips using pre-extracted CPU Mel tensors via batched encoder + static-KV decoder."""
        if not clips:
            return []
        if len(clips) != len(mels):
            raise ValueError("clips and mels length mismatch")
        if len(clips) > self.max_batch_size:
            out: list[Hypothesis] = []
            for start in range(0, len(clips), self.max_batch_size):
                out.extend(
                    self.transcribe_batch_mels(
                        clips[start : start + self.max_batch_size],
                        mels[start : start + self.max_batch_size],
                    )
                )
            return out

        prompts = [self._prompt_ids(clip.language) for clip in clips]
        encoded = self.model.encode_batch(mels)
        sequences = self.model.batch_greedy_decode(
            prompts, encoded, max_new_tokens=self.max_new_tokens
        )
        results: list[Hypothesis] = []
        for clip, prompt, seq in zip(clips, prompts, sequences, strict=True):
            gen_ids = seq[len(prompt) :]
            if not gen_ids:
                raise BackendError("Model generated zero tokens")
            reason = "eos" if gen_ids[-1] == self.model.eos_token_id else "length"
            results.append(Hypothesis(clip.id, self.tokenizer.decode(gen_ids).strip(), reason))
        return results

    def transcribe_batch(self, clips: list[Clip]) -> list[Hypothesis]:
        if not clips:
            return []
        mels = [self.features.extract_cpu(clip.pcm) for clip in clips]
        return self.transcribe_batch_mels(clips, mels)
