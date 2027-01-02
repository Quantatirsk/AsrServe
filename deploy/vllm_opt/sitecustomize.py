"""Runtime optimizations for Cohere Transcribe 2.0 on vLLM (mounted via PYTHONPATH).

Installs a zero-overhead lazy import hook so non-vLLM Python invocations (such as
Docker's 15 s HTTP healthcheck) never import torch, triton, or vllm.

Controlled by environment variables:
- COHERE_VLLM_FUSE_CONV=1: Fold BatchNorm1d into Conformer depthwise_conv and run
  packed depthwise conv1d + SiLU in a single fused Triton kernel (lossless).
- COHERE_VLLM_FP8_ENCODER=1: Quantize the 48-layer Conformer encoder linear
  projections to per-channel FP8 with dynamic per-token activations on SM89+
  GPUs (~46% weight VRAM reduction and higher batched throughput; keeps the
  8-layer decoder in full BF16).
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import sys

_TARGET_MODULE = "vllm.model_executor.models.cohere_asr"


def _patch_cohere_asr_module(ca) -> None:
    fuse_conv = os.environ.get("COHERE_VLLM_FUSE_CONV", "0") == "1"
    fp8_enc = os.environ.get("COHERE_VLLM_FP8_ENCODER", "0") == "1"
    if not (fuse_conv or fp8_enc):
        return
    if getattr(ca, "_cohere_opt_installed", False):
        return
    ca._cohere_opt_installed = True

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    triton_mod = None
    packed_dwconv_kernel = None
    if fuse_conv:
        try:
            import triton
            import triton.language as tl

            triton_mod = triton

            @triton.jit
            def _packed_dwconv1d_silu_kernel(
                x_ptr,
                w_ptr,
                b_ptr,
                seq_id_ptr,
                out_ptr,
                n_valid,
                D: tl.constexpr,
                K: tl.constexpr,
                HALF_K: tl.constexpr,
                BLOCK_T: tl.constexpr,
                BLOCK_D: tl.constexpr,
            ):
                pid_t = tl.program_id(0)
                pid_d = tl.program_id(1)
                offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
                offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
                mask_t = offs_t < n_valid
                mask_d = offs_d < D

                center_seq = tl.load(seq_id_ptr + offs_t, mask=mask_t, other=-1)
                acc = tl.load(b_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)[None, :]
                acc = tl.broadcast_to(acc, (BLOCK_T, BLOCK_D))

                for k in tl.static_range(K):
                    t_idx = offs_t + (k - HALF_K)
                    in_bounds = (t_idx >= 0) & (t_idx < n_valid)
                    nbr_seq = tl.load(seq_id_ptr + t_idx, mask=in_bounds, other=-2)
                    valid = mask_t & in_bounds & (nbr_seq == center_seq)
                    w_val = tl.load(w_ptr + offs_d * K + k, mask=mask_d, other=0.0).to(tl.float32)
                    x_val = tl.load(
                        x_ptr + t_idx[:, None] * D + offs_d[None, :],
                        mask=valid[:, None] & mask_d[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    acc += x_val * w_val[None, :]

                out = acc * tl.sigmoid(acc)
                tl.store(
                    out_ptr + offs_t[:, None] * D + offs_d[None, :],
                    out.to(out_ptr.dtype.element_ty),
                    mask=mask_t[:, None] & mask_d[None, :],
                )

            packed_dwconv_kernel = _packed_dwconv1d_silu_kernel
        except Exception as exc:
            print(f"[cohere_opt] Triton unavailable, using folded BN only: {exc}", flush=True)

    ops_mod = None
    fp8_supported = False
    if fp8_enc:
        try:
            from vllm import _custom_ops as ops

            if torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9):
                ops_mod = ops
                fp8_supported = True
            else:
                print(
                    "[cohere_opt] FP8 encoder requested but GPU compute capability < 8.9; skipping",
                    flush=True,
                )
        except Exception as exc:
            print(f"[cohere_opt] FP8 custom ops unavailable: {exc}", flush=True)

    def _get_seq_id(frames, device: torch.device) -> torch.Tensor:
        sid = getattr(frames, "_cohere_opt_seq_id", None)
        if sid is None:
            lens = frames.lengths.detach().cpu().long().numpy()
            arr = np.repeat(np.arange(len(lens), dtype=np.int32), lens)
            sid = ca.async_tensor_h2d(torch.from_numpy(arr), device=device)
            frames._cohere_opt_seq_id = sid
        return sid

    class _FP8PerChannelLinear(nn.Module):
        def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None) -> None:
            super().__init__()
            w_f = weight.detach().float()
            w_scale = (w_f.abs().amax(dim=1, keepdim=True) / 448.0).clamp(min=1e-12)
            w_fp8 = (w_f / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            self.register_buffer("_w_fp8_nk", w_fp8.contiguous())
            self.register_buffer("weight_scale_t", w_scale.t().contiguous())
            if bias is not None:
                self.register_buffer("bias", bias.detach().contiguous())
            else:
                self.bias = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            x2d = x.reshape(-1, orig_shape[-1])
            if x2d.shape[0] == 0:
                return x.new_empty(*orig_shape[:-1], self._w_fp8_nk.shape[0])
            a_fp8, a_scale = ops_mod.scaled_fp8_quant(x2d, use_per_token_if_dynamic=True)
            out = ops_mod.cutlass_scaled_mm(
                a_fp8,
                self._w_fp8_nk.t(),
                a_scale,
                self.weight_scale_t,
                out_dtype=x.dtype,
                bias=self.bias,
            )
            return out.reshape(*orig_shape[:-1], out.shape[-1])

    def _patch_conv_layer(conv_mod: nn.Module, use_triton: bool, use_fp8: bool) -> None:
        dw = conv_mod.depthwise_conv
        symmetric = (
            getattr(dw, "_left_padding", None) == getattr(dw, "_right_padding", None)
            and int(dw.weight.shape[-1]) % 2 == 1
        )
        can_triton = use_triton and packed_dwconv_kernel is not None and symmetric

        with torch.no_grad():
            bn = conv_mod.batch_norm
            if isinstance(bn, nn.BatchNorm1d):
                scale = bn.weight.float() / torch.sqrt(bn.running_var.float() + bn.eps)
                dw.weight.copy_((dw.weight.float() * scale.view(-1, 1, 1)).to(dw.weight.dtype))
                dw_bias = (
                    dw.bias.float()
                    if dw.bias is not None
                    else torch.zeros_like(bn.running_mean.float())
                )
                folded_bias = ((dw_bias - bn.running_mean.float()) * scale + bn.bias.float()).to(
                    dw.weight.dtype
                )
                if dw.bias is None:
                    dw.bias = nn.Parameter(folded_bias)
                else:
                    dw.bias.copy_(folded_bias)
                conv_mod.batch_norm = nn.Identity()

            conv_mod.register_buffer("_dw_w2d", dw.weight.detach().squeeze(1).contiguous())
            conv_mod.register_buffer("_dw_b", dw.bias.detach().contiguous())
            conv_mod._dw_k = int(dw.weight.shape[-1])
            conv_mod._dw_d = int(dw.weight.shape[0])

            if use_fp8:
                conv_mod._pw1 = _FP8PerChannelLinear(
                    conv_mod.pointwise_conv1.weight.squeeze(-1), conv_mod.pointwise_conv1.bias
                )
                conv_mod._pw2 = _FP8PerChannelLinear(
                    conv_mod.pointwise_conv2.weight.squeeze(-1), conv_mod.pointwise_conv2.bias
                )
                del conv_mod.pointwise_conv1
                del conv_mod.pointwise_conv2
            else:
                conv_mod._pw1 = None
                conv_mod._pw2 = None

        def _forward_packed(x: torch.Tensor, frames) -> torch.Tensor:
            if conv_mod._pw1 is not None:
                x = conv_mod._pw1(x)
            else:
                x = F.linear(
                    x, conv_mod.pointwise_conv1.weight.squeeze(-1), conv_mod.pointwise_conv1.bias
                )
            x = F.glu(x, dim=-1)
            if can_triton and x.is_cuda:
                n_valid, d_model = x.shape
                if n_valid > 0:
                    x = x.contiguous()
                    out = torch.empty_like(x)
                    seq_id = _get_seq_id(frames, x.device)
                    grid = (triton_mod.cdiv(n_valid, 32), triton_mod.cdiv(d_model, 128))
                    packed_dwconv_kernel[grid](
                        x,
                        conv_mod._dw_w2d,
                        conv_mod._dw_b,
                        seq_id,
                        out,
                        n_valid,
                        conv_mod._dw_d,
                        conv_mod._dw_k,
                        conv_mod._dw_k // 2,
                        32,
                        128,
                    )
                    x = out
            else:
                dw_c = conv_mod.depthwise_conv
                x = frames.unpack_padded(x, dw_c._left_padding, dw_c._right_padding)
                x = F.conv2d(
                    x.transpose(1, 2).unsqueeze(2),
                    dw_c.weight.unsqueeze(2),
                    dw_c.bias,
                    groups=dw_c.groups,
                )
                x = frames.pack(x.squeeze(2).transpose(1, 2))
                x = conv_mod.activation(x)
            if conv_mod._pw2 is not None:
                return conv_mod._pw2(x)
            return F.linear(
                x, conv_mod.pointwise_conv2.weight.squeeze(-1), conv_mod.pointwise_conv2.bias
            )

        conv_mod.forward_packed = _forward_packed

    orig_load_weights = ca.CohereAsrForConditionalGeneration.load_weights

    def _patched_load_weights(self, weights):
        loaded = orig_load_weights(self, weights)
        enc = getattr(self.model, "encoder", None)
        if enc is not None and getattr(enc, "arch_version", 1) == 2:
            apply_fp8 = fp8_enc and fp8_supported
            with torch.no_grad():
                for layer in enc.layers:
                    if fuse_conv or apply_fp8:
                        _patch_conv_layer(layer.conv, use_triton=fuse_conv, use_fp8=apply_fp8)
                    if apply_fp8:
                        layer.feed_forward1.gate_up_proj = _FP8PerChannelLinear(
                            layer.feed_forward1.gate_up_proj.weight,
                            layer.feed_forward1.gate_up_proj.bias,
                        )
                        layer.feed_forward1.down_proj = _FP8PerChannelLinear(
                            layer.feed_forward1.down_proj.weight,
                            layer.feed_forward1.down_proj.bias,
                        )
                        layer.feed_forward2.gate_up_proj = _FP8PerChannelLinear(
                            layer.feed_forward2.gate_up_proj.weight,
                            layer.feed_forward2.gate_up_proj.bias,
                        )
                        layer.feed_forward2.down_proj = _FP8PerChannelLinear(
                            layer.feed_forward2.down_proj.weight,
                            layer.feed_forward2.down_proj.bias,
                        )
                        layer.self_attn.qkv_proj = _FP8PerChannelLinear(
                            layer.self_attn.qkv_proj.weight,
                            layer.self_attn.qkv_proj.bias,
                        )
                        layer.self_attn.linear_out = _FP8PerChannelLinear(
                            layer.self_attn.linear_out.weight,
                            layer.self_attn.linear_out.bias,
                        )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(
                f"[cohere_opt] Patched ConformerEncoder v2: "
                f"fuse_conv={fuse_conv}, fp8_encoder={apply_fp8}",
                flush=True,
            )
        return loaded

    ca.CohereAsrForConditionalGeneration.load_weights = _patched_load_weights


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, wrapped: importlib.abc.Loader) -> None:
        self._wrapped = wrapped

    def create_module(self, spec):
        if hasattr(self._wrapped, "create_module"):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module) -> None:
        self._wrapped.exec_module(module)
        _patch_cohere_asr_module(module)


class _CohereOptFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._active = False

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname != _TARGET_MODULE or self._active:
            return None
        self._active = True
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostImportLoader(spec.loader)
                    return spec
            return None
        finally:
            self._active = False


def _install() -> None:
    fuse_conv = os.environ.get("COHERE_VLLM_FUSE_CONV", "0") == "1"
    fp8_enc = os.environ.get("COHERE_VLLM_FP8_ENCODER", "0") == "1"
    if not (fuse_conv or fp8_enc):
        return
    if _TARGET_MODULE in sys.modules:
        _patch_cohere_asr_module(sys.modules[_TARGET_MODULE])
        return
    if not any(isinstance(f, _CohereOptFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _CohereOptFinder())


_install()
