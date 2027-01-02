"""Huawei Ascend 910B (aarch64 / CANN / torch_npu) runtime and operator hooks.

Designed so device-string parsing, environment bootstrapping, and NPU startup checks
can be unit-tested without an NPU or PyTorch installed, while binding real DaVinci
BF16 kernels (`npu_rms_norm`, `npu_rotary_mul`, `npu_swiglu`, optional `npu_prompt/incre_flash_attention`,
and optional `npugraph_ex` decode compilation) inside the Ascend container with automatic fallback.
"""

from __future__ import annotations

import importlib
import logging
import os
import platform
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ASCEND_ENV_DEFAULTS: dict[str, str] = {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "TASK_QUEUE_ENABLE": "1",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "OMP_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "4",
}

# Ascend CANN FlashAttention / FIA native head widths are [64, 72, 128, 256];
# CohereAsrV2 encoder uses head_dim=160 (1280 / 8), so we zero-pad 160 -> 256.
ASCEND_ENCODER_HEAD_PAD = 256


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def parse_npu_device(spec: str | None = None) -> tuple[str, int]:
    raw = (spec if spec is not None else os.getenv("ASCEND_DEVICE", "")).strip()
    if not raw:
        idx_raw = os.getenv("ASCEND_NPU", "0").strip() or "0"
        raw = f"npu:{idx_raw}"
    if raw == "npu":
        return "npu:0", 0
    prefix, sep, tail = raw.partition(":")
    if prefix != "npu" or not sep or not tail.isdigit():
        raise ValueError(f"Expected Ascend device like 'npu:0', got {raw!r}")
    idx = int(tail)
    return f"npu:{idx}", idx


def apply_ascend_env_defaults(environ: dict[str, str] | None = None) -> dict[str, str]:
    target = os.environ if environ is None else environ
    applied: dict[str, str] = {}
    for key, val in ASCEND_ENV_DEFAULTS.items():
        if not target.get(key):
            target[key] = val
        applied[key] = target[key]
    return applied


def check_host_arch(*, machine: str | None = None, strict: bool | None = None) -> str:
    arch = (machine or platform.machine()).lower()
    enforce = (
        os.getenv("ASCEND_REQUIRE_AARCH64", "0").strip() in ("1", "true", "yes")
        if strict is None
        else strict
    )
    if arch not in ("aarch64", "arm64"):
        msg = f"Ascend 910B branch targets Linux aarch64, but host reports {arch!r}"
        if enforce:
            raise RuntimeError(msg)
        logger.warning(msg)
    return arch


@dataclass
class AscendTorchOps:
    """AcceleratorOps implementation for Huawei Ascend 910B (`torch_npu`)."""

    device: Any
    dtype: Any
    torch_mod: Any
    torch_npu_mod: Any
    device_name: str = "Ascend910B"
    arch: str = "aarch64"
    encoder_head_pad_to: int | None = ASCEND_ENCODER_HEAD_PAD
    use_npu_rms_norm: bool = True
    use_npu_rope: bool = True
    use_npu_swiglu: bool = True
    use_npu_fa: bool = False
    use_npu_pfa: bool | None = None
    use_npu_ifa: bool | None = None
    use_decode_compile: bool = False

    def __post_init__(self) -> None:
        if self.use_npu_pfa is None:
            self.use_npu_pfa = self.use_npu_fa
        if self.use_npu_ifa is None:
            self.use_npu_ifa = self.use_npu_fa

    def diagnostics(self) -> dict[str, object]:
        return {
            "device_name": self.device_name,
            "arch": self.arch,
            "npu_rms_norm": self.use_npu_rms_norm and hasattr(self.torch_npu_mod, "npu_rms_norm"),
            "npu_rope": self.use_npu_rope and hasattr(self.torch_npu_mod, "npu_rotary_mul"),
            "npu_swiglu": self.use_npu_swiglu and hasattr(self.torch_npu_mod, "npu_swiglu"),
            "npu_fa": (bool(self.use_npu_pfa) and hasattr(self.torch_npu_mod, "npu_prompt_flash_attention"))
            or (bool(self.use_npu_ifa) and hasattr(self.torch_npu_mod, "npu_incre_flash_attention")),
            "npu_decode_compile": self.use_decode_compile,
        }

    def rms_norm(self, x: Any, weight: Any, eps: float) -> Any:
        if self.use_npu_rms_norm and hasattr(self.torch_npu_mod, "npu_rms_norm"):
            try:
                w = weight if weight.dtype == x.dtype else weight.to(x.dtype)
                return self.torch_npu_mod.npu_rms_norm(x, w, epsilon=eps)[0]
            except Exception as exc:  # pragma: no cover - safety net across CANN builds
                logger.warning("Falling back to FP32 RMSNorm after npu_rms_norm error: %s", exc)
                self.use_npu_rms_norm = False
        xf = x.float()
        normed = xf * self.torch_mod.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return normed.to(x.dtype) * weight

    def apply_rope(self, x: Any, cos: Any, sin: Any) -> Any:
        if self.use_npu_rope and hasattr(self.torch_npu_mod, "npu_rotary_mul"):
            try:
                cos_cast = cos if cos.dtype == x.dtype else cos.to(x.dtype)
                sin_cast = sin if sin.dtype == x.dtype else sin.to(x.dtype)
                return self.torch_npu_mod.npu_rotary_mul(x, cos_cast, sin_cast)
            except Exception as exc:  # pragma: no cover - safety net across CANN builds
                logger.warning("Falling back to FP32 RoPE after npu_rotary_mul error: %s", exc)
                self.use_npu_rope = False
        half = x.shape[-1] // 2
        rotated = self.torch_mod.cat((-x[..., half:], x[..., :half]), dim=-1)
        return (x.float() * cos + rotated.float() * sin).to(x.dtype)

    def swiglu(self, gate_up: Any) -> Any:
        if self.use_npu_swiglu and hasattr(self.torch_npu_mod, "npu_swiglu"):
            try:
                return self.torch_npu_mod.npu_swiglu(gate_up, dim=-1)
            except Exception as exc:  # pragma: no cover - safety net across CANN builds
                logger.warning("Falling back to PyTorch SwiGLU after npu_swiglu error: %s", exc)
                self.use_npu_swiglu = False
        F = self.torch_mod.nn.functional
        gate, up = gate_up.chunk(2, dim=-1)
        return F.silu(gate) * up

    def _expand_cann_mask(self, q: Any, k: Any, attn_mask: Any | None) -> Any | None:
        if attn_mask is None:
            return None
        # CANN atten_mask semantics: True means MASKED OUT (inverse of PyTorch SDPA bool mask),
        # and CANN BNSD FA requires explicit (B, 1, S_q, S_kv) shape without dim-0/dim-2 broadcast.
        return (~attn_mask).expand(int(q.shape[0]), 1, int(q.shape[2]), int(k.shape[2])).contiguous()

    def _try_npu_pfa(self, q: Any, k: Any, v: Any, scale: float, attn_mask: Any | None) -> Any | None:
        if not self.use_npu_pfa or not hasattr(self.torch_npu_mod, "npu_prompt_flash_attention"):
            return None
        try:
            cann_mask = self._expand_cann_mask(q, k, attn_mask)
            return self.torch_npu_mod.npu_prompt_flash_attention(
                q,
                k,
                v,
                num_heads=int(q.shape[1]),
                num_key_value_heads=int(k.shape[1]),
                input_layout="BNSD",
                scale_value=float(scale),
                atten_mask=cann_mask,
            )
        except Exception as exc:  # pragma: no cover - safety net across CANN builds
            logger.warning("Disabling npu_prompt_flash_attention after error: %s", exc)
            self.use_npu_pfa = False
            return None

    def _try_npu_ifa(self, q: Any, k: Any, v: Any, scale: float, attn_mask: Any | None) -> Any | None:
        if not self.use_npu_ifa or not hasattr(self.torch_npu_mod, "npu_incre_flash_attention"):
            return None
        try:
            cann_mask = self._expand_cann_mask(q, k, attn_mask)
            return self.torch_npu_mod.npu_incre_flash_attention(
                q,
                k,
                v,
                num_heads=int(q.shape[1]),
                num_key_value_heads=int(k.shape[1]),
                input_layout="BNSD",
                scale_value=float(scale),
                atten_mask=cann_mask,
            )
        except Exception as exc:  # pragma: no cover - safety net across CANN builds
            logger.warning("Disabling npu_incre_flash_attention after error: %s", exc)
            self.use_npu_ifa = False
            return None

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
        del valid_lens
        F = self.torch_mod.nn.functional
        orig_d = q.shape[-1]
        if self.encoder_head_pad_to is not None and self.encoder_head_pad_to > orig_d:
            pad = self.encoder_head_pad_to - orig_d
            q = F.pad(q, (0, pad))
            k = F.pad(k, (0, pad))
            v = F.pad(v, (0, pad))
        out = self._try_npu_pfa(q, k, v, scale, attn_mask)
        if out is None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=scale)
        if out.shape[-1] != orig_d:
            out = out[..., :orig_d]
        return out

    def decoder_self_attention(
        self,
        q: Any,
        k: Any,
        v: Any,
        scale: float,
        *,
        attn_mask: Any | None = None,
        is_causal: bool = False,
        is_decode: bool = False,
    ) -> Any:
        if is_decode:
            out = self._try_npu_ifa(q, k, v, scale, attn_mask)
            if out is not None:
                return out
        F = self.torch_mod.nn.functional
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, scale=scale, is_causal=is_causal
        )

    def decoder_cross_attention(
        self,
        q: Any,
        k: Any,
        v: Any,
        scale: float,
        *,
        attn_mask: Any | None = None,
        is_decode: bool = False,
    ) -> Any:
        if is_decode:
            out = self._try_npu_ifa(q, k, v, scale, attn_mask)
            if out is not None:
                return out
        F = self.torch_mod.nn.functional
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=scale)

    def compile_decode_step(self, fn: Callable[..., Any]) -> Callable[..., Any] | None:
        if not self.use_decode_compile:
            return None
        compile_fn = getattr(self.torch_mod, "compile", None)
        if not callable(compile_fn):
            return None
        backend = os.getenv("ASCEND_DECODE_COMPILE_BACKEND", "npugraph_ex").strip() or "npugraph_ex"
        try:
            compiled = compile_fn(fn, backend=backend, dynamic=False)
            logger.info("Enabled Ascend decode step compilation with backend=%s", backend)
            return compiled
        except Exception as exc:  # pragma: no cover - depends on CANN/torchair version
            logger.warning(
                "Ascend decode compilation backend=%s unavailable, using eager: %s", backend, exc
            )
            self.use_decode_compile = False
            return None

    def synchronize(self) -> None:
        dev_type = getattr(self.device, "type", None)
        if dev_type is not None and dev_type != "npu":
            return
        npu = getattr(self.torch_mod, "npu", None)
        if npu is not None and callable(getattr(npu, "synchronize", None)):
            npu.synchronize(self.device)


def init_ascend_ops(
    device_spec: str | None = None,
    *,
    strict_aarch64: bool | None = None,
    torch_mod: Any = None,
    torch_npu_mod: Any = None,
) -> AscendTorchOps:
    apply_ascend_env_defaults()
    arch = check_host_arch(strict=strict_aarch64)
    dev_str, idx = parse_npu_device(device_spec)

    if torch_mod is None:
        torch_mod = importlib.import_module("torch")
    if torch_npu_mod is None:
        try:
            torch_npu_mod = importlib.import_module("torch_npu")
        except ImportError as exc:
            raise RuntimeError(
                "torch_npu is unavailable. Run inside the Ascend CANN container with "
                "/usr/local/Ascend/driver mounted."
            ) from exc

    npu_ns = getattr(torch_mod, "npu", None)
    if npu_ns is None or not npu_ns.is_available():
        raise RuntimeError(
            f"Ascend NPU {dev_str} is not available. Verify /dev/davinci* device passthrough "
            "and host driver status (`npu-smi info`)."
        )
    count = int(npu_ns.device_count()) if callable(getattr(npu_ns, "device_count", None)) else 1
    if idx >= count:
        raise RuntimeError(f"Requested {dev_str}, but only {count} Ascend NPU(s) are visible")

    npu_ns.set_device(idx)
    dev_name = (
        str(npu_ns.get_device_name(idx))
        if callable(getattr(npu_ns, "get_device_name", None))
        else "Ascend910B"
    )
    use_npu_rms = _env_flag("ASCEND_USE_NPU_RMS_NORM", True)
    use_npu_rope = _env_flag("ASCEND_USE_NPU_ROPE", True)
    use_npu_swiglu = _env_flag("ASCEND_USE_NPU_SWIGLU", True)
    use_npu_fa = _env_flag("ASCEND_USE_NPU_FA", False)
    use_decode_compile = _env_flag("ASCEND_USE_DECODE_COMPILE", False)

    device = torch_mod.device(dev_str)
    ops = AscendTorchOps(
        device=device,
        dtype=torch_mod.bfloat16,
        torch_mod=torch_mod,
        torch_npu_mod=torch_npu_mod,
        device_name=dev_name,
        arch=arch,
        encoder_head_pad_to=ASCEND_ENCODER_HEAD_PAD,
        use_npu_rms_norm=use_npu_rms,
        use_npu_rope=use_npu_rope,
        use_npu_swiglu=use_npu_swiglu,
        use_npu_fa=use_npu_fa,
        use_decode_compile=use_decode_compile,
    )
    logger.info("Initialized Ascend NPU %s (%s) on %s: %s", dev_str, dev_name, arch, ops.diagnostics())
    return ops


def build_ascend_engine(
    *,
    model_dir: Path | None = None,
    device_spec: str | None = None,
    max_batch_size: int = 8,
    verify_checksums: bool = True,
):
    from worker.cohere_torch import CohereAsrV2TorchEngine

    ops = init_ascend_ops(device_spec)
    return CohereAsrV2TorchEngine(
        ops,
        model_dir=model_dir,
        max_batch_size=max_batch_size,
        verify_checksums=verify_checksums,
    )
