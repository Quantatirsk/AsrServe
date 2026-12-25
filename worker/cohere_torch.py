"""Zero-transformers PyTorch BF16 engine for Cohere Transcribe 2.0 (2B).

Loads the pinned, SHA-256 verified CohereLabs/cohere-transcribe-2.0 snapshot directly
via safetensors + pure-Python SimpleTokenizer, avoiding transformers/tokenizers/torchaudio
version conflicts inside vendor Ascend CANN and Iluvatar CoreX containers (Python 3.10+).
"""

from __future__ import annotations

import hashlib
import json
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

EPSILON = 1e-5
LOG_ZERO_GUARD = float(2.0**-24)
MIN_CLIP_SAMPLES = RATE // 10  # 0.1 s minimum window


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


def default_encoder_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    pad_head_to: int | None = None,
) -> torch.Tensor:
    """Bidirectional encoder self-attention on (B, H, T, D) with optional head-dim padding."""
    orig_d = q.shape[-1]
    if pad_head_to is not None and pad_head_to > orig_d:
        pad = pad_head_to - orig_d
        q = F.pad(q, (0, pad))
        k = F.pad(k, (0, pad))
        v = F.pad(v, (0, pad))
    out = F.scaled_dot_product_attention(q, k, v, scale=scale)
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
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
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

    def encoder_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
    ) -> torch.Tensor:
        return default_encoder_attention(q, k, v, scale, self.encoder_head_pad_to)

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

    def extract(
        self, waveform: np.ndarray, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if wav.size < MIN_CLIP_SAMPLES:
            wav = np.pad(wav, (0, MIN_CLIP_SAMPLES - wav.size))
        n = int(wav.shape[0])
        valid_len = (n + (self.n_fft // 2) * 2 - self.n_fft) // self.hop_length
        if valid_len <= 1:
            return torch.zeros(
                (1, max(1, valid_len), self.feature_size), device=device, dtype=dtype
            )

        if n > self._dither_np.shape[0]:
            self._dither_np = self._build_dither(max(n, self._dither_np.shape[0] * 2))

        x = wav + self._dither_np[:n] if self.dither > 0.0 else wav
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
        return mel.unsqueeze(0).to(device=device, dtype=dtype)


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

    def __init__(self, model_dir: Path, ops: AcceleratorOps) -> None:
        self.ops = ops
        self.device = ops.device
        self.dtype = ops.dtype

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

        self._load_weights(model_dir / "model.safetensors", ff_scale)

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
        gate, up = F.linear(h, ffn.gate_up_w, ffn.gate_up_b).chunk(2, dim=-1)
        return x + F.linear(F.silu(gate) * up, ffn.down_w, ffn.down_b)

    @torch.inference_mode()
    def encode_single(self, mel: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Encode (1, T_in, 128) Mel tensor into per-decoder-layer (ck, cv) of shape (1, 8, T_enc, 128)."""
        sub = self.subsampler
        c = self.sub_channels
        x2d = mel.unsqueeze(1)
        x2d = F.silu(F.conv2d(x2d, sub.conv0_w, sub.conv0_b, stride=2, padding=1))
        x2d = F.conv2d(x2d, sub.conv2_w, sub.conv2_b, stride=2, padding=1, groups=c)
        x2d = F.silu(F.conv2d(x2d, sub.conv3_w, sub.conv3_b))
        x2d = F.conv2d(x2d, sub.conv5_w, sub.conv5_b, stride=2, padding=1, groups=c)
        x2d = F.silu(F.conv2d(x2d, sub.conv6_w, sub.conv6_b))

        t5 = x2d.shape[2]
        x = F.linear(x2d.permute(0, 2, 1, 3).reshape(1, t5, c * 16), sub.out_w, sub.out_b)

        cos, sin = self._enc_rope.slice(0, t5)
        h_n, h_d = self.enc_heads, self.enc_head_dim
        pad = self.enc_conv_pad
        enc_hidden = self.enc_hidden

        for layer in self.encoder_layers:
            x = self._run_enc_ffn(x, layer.ff1)

            h = self.ops.rms_norm(x, layer.norm_sa, self.enc_eps)
            q, k, v = F.linear(h, layer.qkv_w).view(1, t5, 3, h_n, h_d).unbind(dim=2)
            q = self.ops.rms_norm(q, layer.sa_q_norm, self.enc_eps).transpose(1, 2)
            k = self.ops.rms_norm(k, layer.sa_k_norm, self.enc_eps).transpose(1, 2)
            v = v.transpose(1, 2)
            q = self.ops.apply_rope(q, cos, sin)
            k = self.ops.apply_rope(k, cos, sin)
            attn = self.ops.encoder_attention(q, k, v, self.enc_scale)
            x = x + F.linear(
                attn.transpose(1, 2).reshape(1, t5, enc_hidden),
                layer.sa_out_w,
                layer.sa_out_b,
            )

            hc = self.ops.rms_norm(x, layer.norm_conv, self.enc_eps)
            a, g = F.linear(hc, layer.pw1_w, layer.pw1_b).chunk(2, dim=-1)
            gated = (a * torch.sigmoid(g)).transpose(1, 2).unsqueeze(2)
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
            1, t5, self.dec_layers_n, 2, self.dec_heads, self.dec_head_dim
        )
        pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for j in range(self.dec_layers_n):
            ck = self.ops.rms_norm(all_kv[:, :, j, 0], self.cross_k_norms[j], self.dec_eps)
            cv = all_kv[:, :, j, 1]
            pairs.append((ck.transpose(1, 2).contiguous(), cv.transpose(1, 2).contiguous()))
        return pairs

    @torch.inference_mode()
    def batch_greedy_decode(
        self,
        prompt_batch: list[list[int]],
        cross_kv_list: list[list[tuple[torch.Tensor, torch.Tensor]]],
        max_new_tokens: int = 256,
    ) -> list[list[int]]:
        """Batched greedy decoding supporting mixed-language micro-batches."""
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
        padded_t = ((max_t + 15) // 16) * 16
        cross_ks: list[torch.Tensor] = []
        cross_vs: list[torch.Tensor] = []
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

        cross_mask: torch.Tensor | None = None
        if batch_size > 1 or padded_t != max_t:
            lengths = torch.tensor(t_enc, device=self.device, dtype=torch.int64).unsqueeze(1)
            cross_mask = (
                torch.arange(padded_t, device=self.device, dtype=torch.int64).unsqueeze(0) < lengths
            ).view(batch_size, 1, 1, padded_t)

        k_caches = [
            torch.zeros((batch_size, dkv_n, max_cache, dh_d), device=self.device, dtype=self.dtype)
            for _ in range(self.dec_layers_n)
        ]
        v_caches = [
            torch.zeros((batch_size, dkv_n, max_cache, dh_d), device=self.device, dtype=self.dtype)
            for _ in range(self.dec_layers_n)
        ]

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
            k_caches[i][:, :, :prompt_len, :] = k
            v_caches[i][:, :, :prompt_len, :] = v

            k_exp = k.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else k
            v_exp = v.repeat_interleave(gqa_rep, dim=1) if gqa_rep > 1 else v
            sa = F.scaled_dot_product_attention(
                q, k_exp, v_exp, scale=self.dec_scale, is_causal=prompt_len > 1
            )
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
            ca = F.scaled_dot_product_attention(
                cq, cross_ks[i], cross_vs[i], attn_mask=cross_mask, scale=self.dec_scale
            )
            x = x + F.linear(
                ca.transpose(1, 2).reshape(batch_size, prompt_len, self.dec_hidden),
                layer.cross_o_w,
            )

            hf = self.ops.rms_norm(x, layer.ffn_norm, self.dec_eps)
            gate, up = F.linear(hf, layer.ffn_gate_up_w).chunk(2, dim=-1)
            x = x + F.linear(F.silu(gate) * up, layer.ffn_down_w)

        last_h = self.ops.rms_norm(x[:, -1, :], self.dec_final_norm, self.dec_eps)
        next_toks = torch.argmax(F.linear(last_h, self.embed_w), dim=-1)

        out_ids = [list(p) for p in prompt_batch]
        finished = [False] * batch_size
        remaining = batch_size
        eos = self.eos_token_id
        offset = prompt_len

        for step in range(max_new_tokens):
            tok_list = next_toks.tolist()
            for b in range(batch_size):
                if not finished[b]:
                    tv = int(tok_list[b])
                    out_ids[b].append(tv)
                    if tv == eos:
                        finished[b] = True
                        remaining -= 1
            if remaining == 0 or step + 1 >= max_new_tokens:
                break

            x = F.embedding(next_toks.unsqueeze(1), self.embed_w)
            cos_st, sin_st = self._dec_rope.slice(offset, 1)
            kv_len = offset + 1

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

                k_caches[i][:, :, offset:kv_len, :] = k
                v_caches[i][:, :, offset:kv_len, :] = v
                kc_valid = k_caches[i][:, :, :kv_len, :]
                vc_valid = v_caches[i][:, :, :kv_len, :]
                if gqa_rep > 1:
                    kc_valid = kc_valid.repeat_interleave(gqa_rep, dim=1)
                    vc_valid = vc_valid.repeat_interleave(gqa_rep, dim=1)

                sa = F.scaled_dot_product_attention(q, kc_valid, vc_valid, scale=self.dec_scale)
                x = x + F.linear(
                    sa.transpose(1, 2).reshape(batch_size, 1, self.dec_hidden), layer.self_o_w
                )

                hc = self.ops.rms_norm(x, layer.cross_norm, self.dec_eps)
                cq = self.ops.rms_norm(
                    F.linear(hc, layer.cross_q_w).view(batch_size, 1, dh_n, dh_d),
                    layer.cross_q_norm,
                    self.dec_eps,
                ).transpose(1, 2)
                ca = F.scaled_dot_product_attention(
                    cq, cross_ks[i], cross_vs[i], attn_mask=cross_mask, scale=self.dec_scale
                )
                x = x + F.linear(
                    ca.transpose(1, 2).reshape(batch_size, 1, self.dec_hidden), layer.cross_o_w
                )

                hf = self.ops.rms_norm(x, layer.ffn_norm, self.dec_eps)
                gate, up = F.linear(hf, layer.ffn_gate_up_w).chunk(2, dim=-1)
                x = x + F.linear(F.silu(gate) * up, layer.ffn_down_w)

            last_h = self.ops.rms_norm(x[:, 0, :], self.dec_final_norm, self.dec_eps)
            next_toks = torch.argmax(F.linear(last_h, self.embed_w), dim=-1)
            offset = kv_len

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
        self.model = CohereAsrV2TorchModel(resolved_dir, ops)

    def device_info(self) -> dict[str, object]:
        return {
            "device": str(self.ops.device),
            "dtype": str(self.ops.dtype),
            "encoder_head_pad_to": self.ops.encoder_head_pad_to,
            "max_batch_size": self.max_batch_size,
        }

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

    def transcribe_batch(self, clips: list[Clip]) -> list[Hypothesis]:
        if not clips:
            return []
        if len(clips) > self.max_batch_size:
            out: list[Hypothesis] = []
            for start in range(0, len(clips), self.max_batch_size):
                out.extend(self.transcribe_batch(clips[start : start + self.max_batch_size]))
            return out

        prompts = [self._prompt_ids(clip.language) for clip in clips]
        encoded = [
            self.model.encode_single(
                self.features.extract(clip.pcm, self.ops.device, self.ops.dtype)
            )
            for clip in clips
        ]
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
