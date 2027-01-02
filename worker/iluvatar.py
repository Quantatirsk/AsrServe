"""Iluvatar CoreX (ivcore11 — BI-V150 / MR-V100 / MR-V50) runtime and operator hooks.

Enforces explicit `ivcore11` architecture verification against `ixformer.cuda.cuda_arch`
(preventing CoreX's silent garbled-output failure mode on mismatched compiled extensions),
re-enables CoreX cuDNN/Flash SDP backends, dispatches true varlen packed 160->256
FlashAttention through `ixformer` when present, and optionally probes fused `ixformer`
elementwise ops (SwiGLU / RMSNorm) with pure-PyTorch fallback.
"""

from __future__ import annotations

import importlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TARGET_COREX_ARCH = "ivcore11"
ILUVATAR_ENCODER_HEAD_PAD = 256  # ceil(160 / 128) * 128, matching IluMMEncoderAttention

ILUVATAR_ENV_DEFAULTS: dict[str, str] = {
    "COREX_ARCH": TARGET_COREX_ARCH,
    "TORCH_CUDA_ARCH_LIST": TARGET_COREX_ARCH,
    "OMP_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
}


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def parse_iluvatar_device(spec: str | None = None) -> tuple[str, int]:
    raw = (spec if spec is not None else os.getenv("ILUVATAR_DEVICE", "")).strip()
    if not raw:
        idx_raw = os.getenv("ILUVATAR_GPU", os.getenv("ASR_GPU", "0")).strip() or "0"
        raw = f"cuda:{idx_raw}"
    if raw == "cuda":
        return "cuda:0", 0
    prefix, sep, tail = raw.partition(":")
    if prefix != "cuda" or not sep or not tail.isdigit():
        raise ValueError(f"Expected CoreX CUDA device like 'cuda:0', got {raw!r}")
    idx = int(tail)
    return f"cuda:{idx}", idx


def apply_iluvatar_env_defaults(environ: dict[str, str] | None = None) -> dict[str, str]:
    target = os.environ if environ is None else environ
    applied: dict[str, str] = {}
    for key, val in ILUVATAR_ENV_DEFAULTS.items():
        if not target.get(key):
            target[key] = val
        applied[key] = target[key]
    return applied


def verify_corex_arch(
    ixformer_mod: Any | None,
    *,
    expected_arch: str | None = None,
    allow_mismatch: bool | None = None,
) -> str:
    expected = (
        expected_arch
        if expected_arch is not None
        else os.getenv("ILUVATAR_EXPECTED_ARCH", TARGET_COREX_ARCH).strip()
    ) or TARGET_COREX_ARCH
    permit = (
        os.getenv("ILUVATAR_ALLOW_ARCH_MISMATCH", "0").strip() in ("1", "true", "yes")
        if allow_mismatch is None
        else allow_mismatch
    )

    if ixformer_mod is None:
        return expected

    cuda_sub = getattr(ixformer_mod, "cuda", None)
    detected = getattr(cuda_sub, "cuda_arch", None)
    if detected is None:
        return expected

    detected_str = str(detected).strip()
    if detected_str != expected:
        msg = (
            f"Iluvatar CoreX arch mismatch: ixformer compiled for {detected_str!r}, "
            f"expected {expected!r}. Wrong-arch CoreX kernels produce degenerate output "
            "without crashing; rebuild/select matching ivcore11 image or set "
            "ILUVATAR_ALLOW_ARCH_MISMATCH=1 only for cross-arch testing."
        )
        if not permit:
            raise RuntimeError(msg)
        logger.warning(msg)
    return detected_str


@dataclass
class IluvatarTorchOps:
    """AcceleratorOps implementation for Iluvatar CoreX (`ivcore11`)."""

    device: Any
    dtype: Any
    torch_mod: Any
    ixformer_fa_fn: Any | None = None
    ixformer_swiglu_fn: Any | None = None
    ixformer_rms_norm_fn: Any | None = None
    device_name: str = "Iluvatar CoreX (ivcore11)"
    corex_arch: str = TARGET_COREX_ARCH
    encoder_head_pad_to: int | None = ILUVATAR_ENCODER_HEAD_PAD

    def diagnostics(self) -> dict[str, object]:
        return {
            "device_name": self.device_name,
            "corex_arch": self.corex_arch,
            "ixformer_fa": self.ixformer_fa_fn is not None,
            "ixformer_swiglu": self.ixformer_swiglu_fn is not None,
            "ixformer_rms_norm": self.ixformer_rms_norm_fn is not None,
        }

    def rms_norm(self, x: Any, weight: Any, eps: float) -> Any:
        if self.ixformer_rms_norm_fn is not None and getattr(x, "is_cuda", False):
            try:
                w = weight if weight.dtype == x.dtype else weight.to(x.dtype)
                return self.ixformer_rms_norm_fn(x, w, eps)
            except Exception as exc:  # pragma: no cover - safety net across CoreX builds
                logger.warning("Disabling ixformer rms_norm after error: %s", exc)
                self.ixformer_rms_norm_fn = None
        # FP32 variance accumulation prevents eps=2.44140625e-10 underflow on all CoreX builds.
        xf = x.float()
        normed = xf * self.torch_mod.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return normed.to(x.dtype) * weight

    def apply_rope(self, x: Any, cos: Any, sin: Any) -> Any:
        half = x.shape[-1] // 2
        rotated = self.torch_mod.cat((-x[..., half:], x[..., :half]), dim=-1)
        return (x.float() * cos + rotated.float() * sin).to(x.dtype)

    def swiglu(self, gate_up: Any) -> Any:
        if self.ixformer_swiglu_fn is not None and getattr(gate_up, "is_cuda", False):
            try:
                return self.ixformer_swiglu_fn(gate_up)
            except Exception as exc:  # pragma: no cover - safety net across CoreX builds
                logger.warning("Disabling ixformer swiglu after error: %s", exc)
                self.ixformer_swiglu_fn = None
        F = self.torch_mod.nn.functional
        gate, up = gate_up.chunk(2, dim=-1)
        return F.silu(gate) * up

    def encoder_attention(
        self,
        q: Any,
        k: Any,
        v: Any,
        scale: float,
        *,
        valid_lens: list[int] | None = None,
        attn_mask: Any | None = None,
    ) -> Any:
        # q, k, v: (B, H, T, D=160)
        F = self.torch_mod.nn.functional
        bsz, heads, seq_len, orig_d = q.shape
        target_d = (
            self.encoder_head_pad_to
            if (self.encoder_head_pad_to is not None and self.encoder_head_pad_to > orig_d)
            else orig_d
        )
        pad = target_d - orig_d

        if self.ixformer_fa_fn is not None and q.is_cuda:
            try:
                # Mirror vllm_iluvatar IluMMEncoderAttention: (B, T, H, D_pad) -> varlen FA -> [:160]
                q4 = q.transpose(1, 2)
                k4 = k.transpose(1, 2)
                v4 = v.transpose(1, 2)
                if pad > 0:
                    q4 = F.pad(q4, (0, pad))
                    k4 = F.pad(k4, (0, pad))
                    v4 = F.pad(v4, (0, pad))

                if valid_lens is not None and any(length != seq_len for length in valid_lens):
                    # True varlen packing: skip padded frames completely in FlashAttention.
                    q_parts = [q4[b, : valid_lens[b]] for b in range(bsz)]
                    k_parts = [k4[b, : valid_lens[b]] for b in range(bsz)]
                    v_parts = [v4[b, : valid_lens[b]] for b in range(bsz)]
                    q3 = self.torch_mod.cat(q_parts, dim=0).contiguous()
                    k3 = self.torch_mod.cat(k_parts, dim=0).contiguous()
                    v3 = self.torch_mod.cat(v_parts, dim=0).contiguous()
                    cu_list = [0]
                    for length in valid_lens:
                        cu_list.append(cu_list[-1] + int(length))
                    cu = self.torch_mod.tensor(cu_list, dtype=self.torch_mod.int32, device=q.device)
                    max_seq = int(max(valid_lens))
                    out3 = self.ixformer_fa_fn(
                        q3,
                        k3,
                        v3,
                        cu,
                        cu,
                        max_seq,
                        max_seq,
                        softmax_scale=scale,
                        causal=False,
                    )
                    out4 = self.torch_mod.zeros(
                        (bsz, seq_len, heads, orig_d), device=q.device, dtype=out3.dtype
                    )
                    pos = 0
                    for b, length in enumerate(valid_lens):
                        end = pos + int(length)
                        out4[b, :length] = out3[pos:end, :, :orig_d]
                        pos = end
                    return out4.transpose(1, 2).contiguous()

                q3 = q4.reshape(bsz * seq_len, heads, target_d)
                k3 = k4.reshape(bsz * seq_len, heads, target_d)
                v3 = v4.reshape(bsz * seq_len, heads, target_d)
                cu = self.torch_mod.arange(
                    0,
                    (bsz + 1) * seq_len,
                    seq_len,
                    dtype=self.torch_mod.int32,
                    device=q.device,
                )
                out3 = self.ixformer_fa_fn(
                    q3,
                    k3,
                    v3,
                    cu,
                    cu,
                    seq_len,
                    seq_len,
                    softmax_scale=scale,
                    causal=False,
                )
                out4 = out3.view(bsz, seq_len, heads, target_d)
                if pad > 0:
                    out4 = out4[..., :orig_d]
                return out4.transpose(1, 2).contiguous()
            except Exception as exc:  # pragma: no cover - safety net across CoreX builds
                logger.warning("Disabling ixformer flash_attn after error: %s", exc)
                self.ixformer_fa_fn = None

        if pad > 0:
            q = F.pad(q, (0, pad))
            k = F.pad(k, (0, pad))
            v = F.pad(v, (0, pad))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=scale)
        if out.shape[-1] != orig_d:
            out = out[..., :orig_d]
        return out

    def synchronize(self) -> None:
        dev_type = getattr(self.device, "type", None)
        if dev_type is not None and dev_type != "cuda":
            return
        cuda_ns = getattr(self.torch_mod, "cuda", None)
        if cuda_ns is not None and cuda_ns.is_available():
            cuda_ns.synchronize(self.device)


def _probe_ixformer() -> tuple[Any | None, Any | None, Any | None, Any | None]:
    try:
        ixf = importlib.import_module("ixformer")
    except ImportError:
        return None, None, None, None

    fa_fn = None
    if _env_flag("ILUVATAR_USE_IXFORMER_FA", True):
        try:
            fa_mod = importlib.import_module("ixformer.contrib.vllm_flash_attn")
            fa_fn = getattr(fa_mod, "flash_attn_varlen_func", None)
        except ImportError:
            fa_fn = None

    swiglu_fn = None
    rms_norm_fn = None
    ops_ns = None
    for sub in ("ixformer.functions", "ixformer.ops"):
        try:
            ops_ns = importlib.import_module(sub)
            break
        except ImportError:
            continue

    if ops_ns is not None:
        if _env_flag("ILUVATAR_USE_IXFORMER_SWIGLU", True):
            for name in ("silu_and_mul", "swiglu"):
                cand = getattr(ops_ns, name, None)
                if callable(cand):
                    swiglu_fn = cand
                    break
        # Opt-in for RMSNorm because Cohere uses eps=2.44140625e-10 (verify FP32 variance on target build).
        if _env_flag("ILUVATAR_USE_IXFORMER_RMS_NORM", False):
            cand = getattr(ops_ns, "rms_norm", None)
            if callable(cand):
                rms_norm_fn = cand

    return ixf, fa_fn, swiglu_fn, rms_norm_fn


def init_iluvatar_ops(
    device_spec: str | None = None,
    *,
    expected_arch: str | None = None,
    allow_arch_mismatch: bool | None = None,
    torch_mod: Any = None,
    ixformer_mod: Any | None = None,
    ixformer_fa_fn: Any | None = None,
    ixformer_swiglu_fn: Any | None = None,
    ixformer_rms_norm_fn: Any | None = None,
) -> IluvatarTorchOps:
    apply_iluvatar_env_defaults()
    dev_str, idx = parse_iluvatar_device(device_spec)

    if torch_mod is None:
        torch_mod = importlib.import_module("torch")

    cuda_ns = getattr(torch_mod, "cuda", None)
    if cuda_ns is None or not cuda_ns.is_available():
        raise RuntimeError(
            f"Iluvatar CoreX GPU {dev_str} is not available. Verify /usr/local/corex/lib64/libcuda.so* "
            "mounts, device passthrough, and host driver status (`ixsmi`)."
        )
    count = int(cuda_ns.device_count()) if callable(getattr(cuda_ns, "device_count", None)) else 1
    if idx >= count:
        raise RuntimeError(f"Requested {dev_str}, but only {count} CoreX GPU(s) are visible")

    cuda_ns.set_device(idx)

    # Re-enable CoreX cuDNN / Flash SDP pathways (mirrors vllm_iluvatar IluPlatform).
    backends_cuda = getattr(getattr(torch_mod, "backends", None), "cuda", None)
    if backends_cuda is not None:
        for hook in ("enable_cudnn_sdp", "enable_flash_sdp", "enable_mem_efficient_sdp"):
            fn = getattr(backends_cuda, hook, None)
            if callable(fn):
                try:
                    fn(True)
                except Exception:
                    pass

    if (
        ixformer_mod is None
        and ixformer_fa_fn is None
        and ixformer_swiglu_fn is None
        and ixformer_rms_norm_fn is None
    ):
        ixformer_mod, ixformer_fa_fn, ixformer_swiglu_fn, ixformer_rms_norm_fn = _probe_ixformer()

    detected_arch = verify_corex_arch(
        ixformer_mod,
        expected_arch=expected_arch,
        allow_mismatch=allow_arch_mismatch,
    )
    dev_name = (
        str(cuda_ns.get_device_name(idx))
        if callable(getattr(cuda_ns, "get_device_name", None))
        else f"Iluvatar CoreX ({detected_arch})"
    )
    device = torch_mod.device(dev_str)
    ops = IluvatarTorchOps(
        device=device,
        dtype=torch_mod.bfloat16,
        torch_mod=torch_mod,
        ixformer_fa_fn=ixformer_fa_fn,
        ixformer_swiglu_fn=ixformer_swiglu_fn,
        ixformer_rms_norm_fn=ixformer_rms_norm_fn,
        device_name=dev_name,
        corex_arch=detected_arch,
        encoder_head_pad_to=ILUVATAR_ENCODER_HEAD_PAD,
    )
    logger.info("Initialized Iluvatar CoreX %s: %s", dev_str, ops.diagnostics())
    return ops


def build_iluvatar_engine(
    *,
    model_dir: Path | None = None,
    device_spec: str | None = None,
    max_batch_size: int = 8,
    verify_checksums: bool = True,
):
    from worker.cohere_torch import CohereAsrV2TorchEngine

    ops = init_iluvatar_ops(device_spec)
    return CohereAsrV2TorchEngine(
        ops,
        model_dir=model_dir,
        max_batch_size=max_batch_size,
        verify_checksums=verify_checksums,
    )
