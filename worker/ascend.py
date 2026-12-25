"""Huawei Ascend 910B (aarch64 / CANN / torch_npu) runtime and operator hooks.

Designed so device-string parsing, environment bootstrapping, and NPU startup checks
can be unit-tested without an NPU or PyTorch installed, while binding real DaVinci
BF16 kernels (`torch_npu.npu_rms_norm` + 256-padded SDPA) inside the Ascend container.
"""

from __future__ import annotations

import importlib
import logging
import os
import platform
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
        half = x.shape[-1] // 2
        rotated = self.torch_mod.cat((-x[..., half:], x[..., :half]), dim=-1)
        return (x.float() * cos + rotated.float() * sin).to(x.dtype)

    def encoder_attention(self, q: Any, k: Any, v: Any, scale: float) -> Any:
        F = self.torch_mod.nn.functional
        orig_d = q.shape[-1]
        if self.encoder_head_pad_to is not None and self.encoder_head_pad_to > orig_d:
            pad = self.encoder_head_pad_to - orig_d
            q = F.pad(q, (0, pad))
            k = F.pad(k, (0, pad))
            v = F.pad(v, (0, pad))
        out = F.scaled_dot_product_attention(q, k, v, scale=scale)
        if out.shape[-1] != orig_d:
            out = out[..., :orig_d]
        return out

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
    use_npu_rms = os.getenv("ASCEND_USE_NPU_RMS_NORM", "1").strip() not in ("0", "false", "no")
    device = torch_mod.device(dev_str)
    logger.info("Initialized Ascend NPU %s (%s) on %s", dev_str, dev_name, arch)
    return AscendTorchOps(
        device=device,
        dtype=torch_mod.bfloat16,
        torch_mod=torch_mod,
        torch_npu_mod=torch_npu_mod,
        device_name=dev_name,
        arch=arch,
        encoder_head_pad_to=ASCEND_ENCODER_HEAD_PAD,
        use_npu_rms_norm=use_npu_rms,
    )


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
