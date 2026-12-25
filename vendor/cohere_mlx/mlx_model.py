"""Unified native Apple MLX inference implementation of CohereAsrV2ForConditionalGeneration (nano & 2.0).

Supports BF16 and affine quantized modes (`q8`, `q8-q6`, `q8-q4`, `q4`) with automatic local
pre-quantized safetensors caching and zero regression on the BF16 path.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import mlx.core as mx
import mlx.nn as nn

from .metal_kernels import EncoderMetalKernels

QuantWeight = tuple[mx.array, mx.array, mx.array]
LinearWeight = mx.array | QuantWeight

# mode -> ((enc_bits, enc_group_size), (dec_bits, dec_group_size)) or None for BF16
QUANT_MODES: dict[str, tuple[tuple[int, int], tuple[int, int]] | None] = {
    "bf16": None,
    "q8": ((8, 128), (8, 64)),
    "q8-q6": ((8, 128), (6, 64)),
    "q8-q4": ((8, 128), (4, 64)),
    "q4": ((4, 64), (4, 64)),
}

_QUANT_CACHE_VERSION = "v1"


def _quant_cache_path(root: Path, quant_mode: str) -> Path:
    # AsrServe: root is the SHA-verified, revision-specific local snapshot.
    return root / f"{root.name}_{quant_mode}_{_QUANT_CACHE_VERSION}.safetensors"


def _fold_bn_into_dw_conv(
    dw_w: mx.array,
    dw_b: mx.array,
    bn_w: mx.array,
    bn_b: mx.array,
    bn_mean: mx.array,
    bn_var: mx.array,
    eps: float = 1e-5,
) -> tuple[mx.array, mx.array]:
    """Fold PyTorch BatchNorm1d exactly into depthwise Conv1d in float32, return coalesced (K, C) BF16."""
    scale = bn_w.astype(mx.float32) * mx.rsqrt(bn_var.astype(mx.float32) + eps)
    w_fused = mx.contiguous((dw_w.astype(mx.float32) * scale[:, None, None]).squeeze(1).T.astype(mx.bfloat16))
    b_fused = ((dw_b.astype(mx.float32) - bn_mean.astype(mx.float32)) * scale + bn_b.astype(mx.float32)).astype(
        mx.bfloat16
    )
    return w_fused, b_fused


def _put_q(store: dict[str, mx.array], prefix: str, qw: QuantWeight) -> QuantWeight:
    store[f"{prefix}.w"] = qw[0]
    store[f"{prefix}.s"] = qw[1]
    store[f"{prefix}.b"] = qw[2]
    return qw


def _get_q(store: dict[str, mx.array], prefix: str) -> QuantWeight:
    return (store[f"{prefix}.w"], store[f"{prefix}.s"], store[f"{prefix}.b"])


def _collect_arrays(obj: object, out: list[mx.array]) -> None:
    if isinstance(obj, mx.array):
        out.append(obj)
    elif isinstance(obj, tuple):
        for item in obj:
            _collect_arrays(item, out)
    elif hasattr(obj, "__dict__"):
        for val in obj.__dict__.values():
            _collect_arrays(val, out)


@dataclass
class SubsamplerWeights:
    conv0_w9c: mx.array  # (9, 256) coalesced for Metal fused conv0+conv2
    conv0_b: mx.array
    conv2_w9c: mx.array  # (9, 256) coalesced
    conv2_b: mx.array
    conv3_w: mx.array    # (256, 256) contiguous NN
    conv3_b: mx.array
    conv5_w9c: mx.array  # (9, 256) coalesced
    conv5_b: mx.array
    conv6_w: mx.array    # (256, 256) contiguous NN
    conv6_b: mx.array
    out_w: mx.array      # (4096, D_e) contiguous NN
    out_b: mx.array


@dataclass
class EncFFNWeights:
    norm: mx.array
    gate_w: LinearWeight  # BF16 (D_e, I_e) NN or QuantWeight from (I_e, D_e)
    gate_b: mx.array
    up_w: LinearWeight    # BF16 (D_e, I_e) NN or QuantWeight from (I_e, D_e)
    up_b: mx.array
    down_w: LinearWeight  # BF16 (I_e, D_e) NN or QuantWeight from (D_e, I_e)
    down_b: mx.array


@dataclass
class EncoderLayerWeights:
    ff1: EncFFNWeights
    norm_sa: mx.array
    sa_q_w: LinearWeight
    sa_k_w: LinearWeight
    sa_v_w: LinearWeight
    sa_q_norm: mx.array
    sa_k_norm: mx.array
    sa_out_w: LinearWeight
    sa_out_b: mx.array
    norm_conv: mx.array
    conv_pw1_w: LinearWeight  # BF16 (D_e, 2*D_e) NN or QuantWeight from (2*D_e, D_e)
    conv_pw1_b: mx.array      # (2*D_e,)
    conv_dw_w: mx.array       # (9, D_e) coalesced for Metal glu_dw1d
    conv_dw_b: mx.array
    conv_pw2_w: LinearWeight  # BF16 (D_e, D_e) NN or QuantWeight from (D_e, D_e)
    conv_pw2_b: mx.array
    ff2: EncFFNWeights


@dataclass
class DecoderLayerWeights:
    self_norm: mx.array
    self_q_w: LinearWeight
    self_k_w: LinearWeight
    self_v_w: LinearWeight
    self_q_norm: mx.array
    self_k_norm: mx.array
    self_o_w: LinearWeight
    cross_norm: mx.array
    cross_q_w: LinearWeight
    cross_q_norm: mx.array
    cross_o_w: LinearWeight
    ffn_norm: mx.array
    ffn_gate_w: LinearWeight
    ffn_up_w: LinearWeight
    ffn_down_w: LinearWeight


class CohereAsrV2MLXModel:
    """Unified native MLX CohereAsrV2 model supporting nano (456M) & 2.0 (2.1B) in BF16 or quantized modes."""

    def __init__(
        self,
        model_path: str | Path,
        cache_limit_mb: int = 512,
        init_kv_cache_len: int = 80,
        quant_mode: str = "bf16",
    ) -> None:
        if quant_mode not in QUANT_MODES:
            valid = ", ".join(QUANT_MODES.keys())
            raise ValueError(f"Unknown quant_mode {quant_mode!r}. Valid modes: {valid}")

        mx.set_cache_limit(int(cache_limit_mb) * 1024 * 1024)
        self.init_kv_cache_len = int(init_kv_cache_len)
        self.quant_mode = quant_mode
        self._quant_spec = QUANT_MODES[quant_mode]

        root = Path(model_path)
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        enc_cfg, dec_cfg = cfg["encoder_config"], cfg["decoder_config"]

        self.enc_hidden = int(enc_cfg["hidden_size"])
        self.enc_layers_n = int(enc_cfg["num_hidden_layers"])
        self.enc_heads = int(enc_cfg["num_attention_heads"])
        self.enc_head_dim = self.enc_hidden // self.enc_heads
        self.enc_scale = self.enc_head_dim ** -0.5
        self.enc_eps = float(enc_cfg["rms_norm_eps"])
        self.enc_rope_base = float(enc_cfg["rope_parameters"]["rope_theta"])
        self.enc_conv_pad = (int(enc_cfg["conv_kernel_size"]) - 1) // 2
        ff_scale_f = float(enc_cfg["feed_forward_residual_scale"])
        self.enc_ff_scale = mx.array(ff_scale_f, dtype=mx.bfloat16)
        self.sub_channels = int(enc_cfg["subsampling_conv_channels"])
        self.num_mel_bins = int(enc_cfg["num_mel_bins"])

        self.dec_hidden = int(dec_cfg["hidden_size"])
        self.dec_layers_n = int(dec_cfg["num_hidden_layers"])
        self.dec_heads = int(dec_cfg["num_attention_heads"])
        self.dec_kv_heads = int(dec_cfg["num_key_value_heads"])
        self.dec_head_dim = int(dec_cfg["head_dim"])
        self.dec_inter = int(dec_cfg["intermediate_size"])
        self.dec_scale = self.dec_head_dim ** -0.5
        self.dec_eps = float(dec_cfg["rms_norm_eps"])
        self.dec_rope_base = float(dec_cfg["rope_parameters"]["rope_theta"])
        self.eos_token_id = int(cfg["eos_token_id"])

        c = self.sub_channels
        assert self.num_mel_bins == 128 and c == 256 and self.enc_hidden % 32 == 0
        assert int(enc_cfg["conv_kernel_size"]) == 9
        assert self.dec_heads == 8 and self.dec_head_dim == 128 and self.dec_hidden == 1024

        # Pre-allocated int32 scalar offsets to avoid per-step array allocation in decode loop
        self._offsets = [mx.array(i, dtype=mx.int32) for i in range(512)]
        self.lm_head_q: QuantWeight | None = None

        if self._quant_spec is None:
            self._load_bf16_weights(root, ff_scale_f, c)
        else:
            self._load_quantized_weights(root, ff_scale_f, c, self._quant_spec)

        # Custom Metal kernels + shapeless-compiled 2D encoder blocks interleaved with Metal glu_dw1d
        self._metal = EncoderMetalKernels(
            enc_hidden=self.enc_hidden,
            dec_layers_n=self.dec_layers_n,
            dec_eps=self.dec_eps,
        )
        self._build_compiled_encoder()
        self._prefill_cache: dict[tuple[int, int], Callable] = {}
        self._dec_step_cache: dict[int, Callable] = {}
        self._batch_prefill_cache: dict[tuple[int, int, int], Callable] = {}
        self._batch_dec_step_cache: dict[tuple[int, int], Callable] = {}
        self._prompt_arr_cache: dict[tuple[int, ...], mx.array] = {}

    def _load_bf16_weights(self, root: Path, ff_scale_f: float, c: int) -> None:
        raw = mx.load(str(root / "model.safetensors"))
        bf16 = lambda key: raw[key].astype(mx.bfloat16)
        nn_w = lambda key: mx.contiguous(raw[key].astype(mx.bfloat16).T)

        self.subsampler = SubsamplerWeights(
            conv0_w9c=mx.contiguous(bf16("encoder.pre_encode.conv.0.weight").reshape(c, 9).T),
            conv0_b=bf16("encoder.pre_encode.conv.0.bias"),
            conv2_w9c=mx.contiguous(bf16("encoder.pre_encode.conv.2.weight").reshape(c, 9).T),
            conv2_b=bf16("encoder.pre_encode.conv.2.bias"),
            conv3_w=mx.contiguous(bf16("encoder.pre_encode.conv.3.weight").reshape(c, c).T),
            conv3_b=bf16("encoder.pre_encode.conv.3.bias"),
            conv5_w9c=mx.contiguous(bf16("encoder.pre_encode.conv.5.weight").reshape(c, 9).T),
            conv5_b=bf16("encoder.pre_encode.conv.5.bias"),
            conv6_w=mx.contiguous(bf16("encoder.pre_encode.conv.6.weight").reshape(c, c).T),
            conv6_b=bf16("encoder.pre_encode.conv.6.bias"),
            out_w=nn_w("encoder.pre_encode.out.weight"),
            out_b=bf16("encoder.pre_encode.out.bias"),
        )

        def load_ffn(prefix: str, idx: int) -> EncFFNWeights:
            fp = f"{prefix}.feed_forward{idx}"
            down_w = mx.contiguous((raw[f"{fp}.down_proj.weight"].astype(mx.float32) * ff_scale_f).astype(mx.bfloat16).T)
            down_b = (raw[f"{fp}.down_proj.bias"].astype(mx.float32) * ff_scale_f).astype(mx.bfloat16)
            return EncFFNWeights(
                norm=bf16(f"{prefix}.norm_feed_forward{idx}.weight"),
                gate_w=nn_w(f"{fp}.gate_proj.weight"),
                gate_b=bf16(f"{fp}.gate_proj.bias"),
                up_w=nn_w(f"{fp}.up_proj.weight"),
                up_b=bf16(f"{fp}.up_proj.bias"),
                down_w=down_w,
                down_b=down_b,
            )

        self.encoder_layers: list[EncoderLayerWeights] = []
        for i in range(self.enc_layers_n):
            p = f"encoder.layers.{i}"
            dw_w, dw_b = _fold_bn_into_dw_conv(
                raw[f"{p}.conv.depthwise_conv.weight"],
                raw[f"{p}.conv.depthwise_conv.bias"],
                raw[f"{p}.conv.batch_norm.weight"],
                raw[f"{p}.conv.batch_norm.bias"],
                raw[f"{p}.conv.batch_norm.running_mean"],
                raw[f"{p}.conv.batch_norm.running_var"],
            )
            pw1_w = mx.contiguous(bf16(f"{p}.conv.pointwise_conv1.weight").squeeze(-1).T)
            pw1_b = bf16(f"{p}.conv.pointwise_conv1.bias")
            self.encoder_layers.append(
                EncoderLayerWeights(
                    ff1=load_ffn(p, 1),
                    norm_sa=bf16(f"{p}.norm_self_att.weight"),
                    sa_q_w=nn_w(f"{p}.self_attn.linear_q.weight"),
                    sa_k_w=nn_w(f"{p}.self_attn.linear_k.weight"),
                    sa_v_w=nn_w(f"{p}.self_attn.linear_v.weight"),
                    sa_q_norm=bf16(f"{p}.self_attn.q_norm.weight"),
                    sa_k_norm=bf16(f"{p}.self_attn.k_norm.weight"),
                    sa_out_w=nn_w(f"{p}.self_attn.linear_out.weight"),
                    sa_out_b=bf16(f"{p}.self_attn.linear_out.bias"),
                    norm_conv=bf16(f"{p}.norm_conv.weight"),
                    conv_pw1_w=pw1_w,
                    conv_pw1_b=pw1_b,
                    conv_dw_w=dw_w,
                    conv_dw_b=dw_b,
                    conv_pw2_w=mx.contiguous(bf16(f"{p}.conv.pointwise_conv2.weight").squeeze(-1).T),
                    conv_pw2_b=bf16(f"{p}.conv.pointwise_conv2.bias"),
                    ff2=load_ffn(p, 2),
                )
            )

        self.enc_final_norm = bf16("encoder.final_norm.weight")
        self.encoder_bridge = nn_w("transf_decoder._decoder.encoder_bridge.weight")
        self.embed_w = bf16("transf_decoder._decoder.embedding.token_embedding.weight")
        self.dec_final_norm = bf16("transf_decoder._decoder.final_norm.weight")

        self.decoder_layers: list[DecoderLayerWeights] = []
        cross_kv_list: list[mx.array] = []
        cross_k_norm_list: list[mx.array] = []
        for i in range(self.dec_layers_n):
            p = f"transf_decoder._decoder.layers.{i}"
            cross_kv_list.append(bf16(f"{p}.cross_attention.k_proj.weight").T)
            cross_kv_list.append(bf16(f"{p}.cross_attention.v_proj.weight").T)
            cross_k_norm_list.append(bf16(f"{p}.cross_attention.k_norm.weight"))
            self.decoder_layers.append(
                DecoderLayerWeights(
                    self_norm=bf16(f"{p}.self_norm.weight"),
                    self_q_w=bf16(f"{p}.self_attention.q_proj.weight"),
                    self_k_w=bf16(f"{p}.self_attention.k_proj.weight"),
                    self_v_w=bf16(f"{p}.self_attention.v_proj.weight"),
                    self_q_norm=bf16(f"{p}.self_attention.q_norm.weight"),
                    self_k_norm=bf16(f"{p}.self_attention.k_norm.weight"),
                    self_o_w=bf16(f"{p}.self_attention.o_proj.weight"),
                    cross_norm=bf16(f"{p}.cross_norm.weight"),
                    cross_q_w=bf16(f"{p}.cross_attention.q_proj.weight"),
                    cross_q_norm=bf16(f"{p}.cross_attention.q_norm.weight"),
                    cross_o_w=bf16(f"{p}.cross_attention.o_proj.weight"),
                    ffn_norm=bf16(f"{p}.ffn_norm.weight"),
                    ffn_gate_w=bf16(f"{p}.ffn.gate_proj.weight"),
                    ffn_up_w=bf16(f"{p}.ffn.up_proj.weight"),
                    ffn_down_w=bf16(f"{p}.ffn.down_proj.weight"),
                )
            )

        self.cross_kv_w_batched = mx.contiguous(mx.stack(cross_kv_list, axis=0))
        self.cross_k_norms = mx.contiguous(mx.stack(cross_k_norm_list, axis=0))

        to_eval: list[mx.array] = [
            self.enc_ff_scale,
            self.enc_final_norm,
            self.encoder_bridge,
            self.embed_w,
            self.dec_final_norm,
            self.cross_kv_w_batched,
            self.cross_k_norms,
            *self._offsets,
        ]
        _collect_arrays(self.subsampler, to_eval)
        for layer in self.encoder_layers:
            _collect_arrays(layer, to_eval)
        for layer in self.decoder_layers:
            _collect_arrays(layer, to_eval)
        mx.eval(*to_eval)
        del raw
        mx.clear_cache()

    def _unpack_quantized_cache(self, store: dict[str, mx.array]) -> None:
        self.subsampler = SubsamplerWeights(
            conv0_w9c=store["sub.conv0_w9c"],
            conv0_b=store["sub.conv0_b"],
            conv2_w9c=store["sub.conv2_w9c"],
            conv2_b=store["sub.conv2_b"],
            conv3_w=store["sub.conv3_w"],
            conv3_b=store["sub.conv3_b"],
            conv5_w9c=store["sub.conv5_w9c"],
            conv5_b=store["sub.conv5_b"],
            conv6_w=store["sub.conv6_w"],
            conv6_b=store["sub.conv6_b"],
            out_w=store["sub.out_w"],
            out_b=store["sub.out_b"],
        )

        def unpack_ffn(prefix: str) -> EncFFNWeights:
            return EncFFNWeights(
                norm=store[f"{prefix}.norm"],
                gate_w=_get_q(store, f"{prefix}.gate"),
                gate_b=store[f"{prefix}.gate_b"],
                up_w=_get_q(store, f"{prefix}.up"),
                up_b=store[f"{prefix}.up_b"],
                down_w=_get_q(store, f"{prefix}.down"),
                down_b=store[f"{prefix}.down_b"],
            )

        self.encoder_layers = []
        for i in range(self.enc_layers_n):
            p = f"el.{i}"
            self.encoder_layers.append(
                EncoderLayerWeights(
                    ff1=unpack_ffn(f"{p}.ff1"),
                    norm_sa=store[f"{p}.norm_sa"],
                    sa_q_w=_get_q(store, f"{p}.sa_q"),
                    sa_k_w=_get_q(store, f"{p}.sa_k"),
                    sa_v_w=_get_q(store, f"{p}.sa_v"),
                    sa_q_norm=store[f"{p}.sa_q_norm"],
                    sa_k_norm=store[f"{p}.sa_k_norm"],
                    sa_out_w=_get_q(store, f"{p}.sa_out"),
                    sa_out_b=store[f"{p}.sa_out_b"],
                    norm_conv=store[f"{p}.norm_conv"],
                    conv_pw1_w=_get_q(store, f"{p}.conv_pw1"),
                    conv_pw1_b=store[f"{p}.conv_pw1_b"],
                    conv_dw_w=store[f"{p}.conv_dw_w"],
                    conv_dw_b=store[f"{p}.conv_dw_b"],
                    conv_pw2_w=_get_q(store, f"{p}.conv_pw2"),
                    conv_pw2_b=store[f"{p}.conv_pw2_b"],
                    ff2=unpack_ffn(f"{p}.ff2"),
                )
            )

        self.enc_final_norm = store["enc.final_norm"]
        self.encoder_bridge = store["enc.bridge"]
        self.embed_w = store["dec.embed_w"]
        self.lm_head_q = _get_q(store, "dec.lm_head")
        self.dec_final_norm = store["dec.final_norm"]
        self.cross_kv_w_batched = store["dec.cross_kv_w_batched"]
        self.cross_k_norms = store["dec.cross_k_norms"]

        self.decoder_layers = []
        for i in range(self.dec_layers_n):
            p = f"dl.{i}"
            self.decoder_layers.append(
                DecoderLayerWeights(
                    self_norm=store[f"{p}.self_norm"],
                    self_q_w=_get_q(store, f"{p}.self_q"),
                    self_k_w=_get_q(store, f"{p}.self_k"),
                    self_v_w=_get_q(store, f"{p}.self_v"),
                    self_q_norm=store[f"{p}.self_q_norm"],
                    self_k_norm=store[f"{p}.self_k_norm"],
                    self_o_w=_get_q(store, f"{p}.self_o"),
                    cross_norm=store[f"{p}.cross_norm"],
                    cross_q_w=_get_q(store, f"{p}.cross_q"),
                    cross_q_norm=store[f"{p}.cross_q_norm"],
                    cross_o_w=_get_q(store, f"{p}.cross_o"),
                    ffn_norm=store[f"{p}.ffn_norm"],
                    ffn_gate_w=_get_q(store, f"{p}.ffn_gate"),
                    ffn_up_w=_get_q(store, f"{p}.ffn_up"),
                    ffn_down_w=_get_q(store, f"{p}.ffn_down"),
                )
            )

    def _load_quantized_weights(
        self,
        root: Path,
        ff_scale_f: float,
        c: int,
        quant_spec: tuple[tuple[int, int], tuple[int, int]],
    ) -> None:
        cache_path = _quant_cache_path(root, self.quant_mode)
        if cache_path.exists():
            try:
                cached = mx.load(str(cache_path))
                self._unpack_quantized_cache(cached)
                to_eval: list[mx.array] = [self.enc_ff_scale, *self._offsets, *cached.values()]
                mx.eval(*to_eval)
                del cached
                mx.clear_cache()
                return
            except Exception:
                # Corrupted or incompatible cache file: fall back to clean rebuild
                pass

        (enc_bits, enc_gs), (dec_bits, dec_gs) = quant_spec
        raw = mx.load(str(root / "model.safetensors"))
        bf16 = lambda key: raw[key].astype(mx.bfloat16)
        nn_w = lambda key: mx.contiguous(raw[key].astype(mx.bfloat16).T)
        q_enc = lambda w: mx.quantize(w, group_size=enc_gs, bits=enc_bits)
        q_dec = lambda w: mx.quantize(w, group_size=dec_gs, bits=dec_bits)

        store: dict[str, mx.array] = {}

        def put(name: str, arr: mx.array) -> mx.array:
            store[name] = arr
            return arr

        # Subsampler stays BF16
        put("sub.conv0_w9c", mx.contiguous(bf16("encoder.pre_encode.conv.0.weight").reshape(c, 9).T))
        put("sub.conv0_b", bf16("encoder.pre_encode.conv.0.bias"))
        put("sub.conv2_w9c", mx.contiguous(bf16("encoder.pre_encode.conv.2.weight").reshape(c, 9).T))
        put("sub.conv2_b", bf16("encoder.pre_encode.conv.2.bias"))
        put("sub.conv3_w", mx.contiguous(bf16("encoder.pre_encode.conv.3.weight").reshape(c, c).T))
        put("sub.conv3_b", bf16("encoder.pre_encode.conv.3.bias"))
        put("sub.conv5_w9c", mx.contiguous(bf16("encoder.pre_encode.conv.5.weight").reshape(c, 9).T))
        put("sub.conv5_b", bf16("encoder.pre_encode.conv.5.bias"))
        put("sub.conv6_w", mx.contiguous(bf16("encoder.pre_encode.conv.6.weight").reshape(c, c).T))
        put("sub.conv6_b", bf16("encoder.pre_encode.conv.6.bias"))
        put("sub.out_w", nn_w("encoder.pre_encode.out.weight"))
        put("sub.out_b", bf16("encoder.pre_encode.out.bias"))

        def quant_ffn(raw_prefix: str, idx: int, dst_prefix: str) -> None:
            fp = f"{raw_prefix}.feed_forward{idx}"
            down_w = (raw[f"{fp}.down_proj.weight"].astype(mx.float32) * ff_scale_f).astype(mx.bfloat16)
            down_b = (raw[f"{fp}.down_proj.bias"].astype(mx.float32) * ff_scale_f).astype(mx.bfloat16)
            put(f"{dst_prefix}.norm", bf16(f"{raw_prefix}.norm_feed_forward{idx}.weight"))
            _put_q(store, f"{dst_prefix}.gate", q_enc(bf16(f"{fp}.gate_proj.weight")))
            put(f"{dst_prefix}.gate_b", bf16(f"{fp}.gate_proj.bias"))
            _put_q(store, f"{dst_prefix}.up", q_enc(bf16(f"{fp}.up_proj.weight")))
            put(f"{dst_prefix}.up_b", bf16(f"{fp}.up_proj.bias"))
            _put_q(store, f"{dst_prefix}.down", q_enc(down_w))
            put(f"{dst_prefix}.down_b", down_b)

        for i in range(self.enc_layers_n):
            rp = f"encoder.layers.{i}"
            dp = f"el.{i}"
            dw_w, dw_b = _fold_bn_into_dw_conv(
                raw[f"{rp}.conv.depthwise_conv.weight"],
                raw[f"{rp}.conv.depthwise_conv.bias"],
                raw[f"{rp}.conv.batch_norm.weight"],
                raw[f"{rp}.conv.batch_norm.bias"],
                raw[f"{rp}.conv.batch_norm.running_mean"],
                raw[f"{rp}.conv.batch_norm.running_var"],
            )
            quant_ffn(rp, 1, f"{dp}.ff1")
            put(f"{dp}.norm_sa", bf16(f"{rp}.norm_self_att.weight"))
            _put_q(store, f"{dp}.sa_q", q_enc(bf16(f"{rp}.self_attn.linear_q.weight")))
            _put_q(store, f"{dp}.sa_k", q_enc(bf16(f"{rp}.self_attn.linear_k.weight")))
            _put_q(store, f"{dp}.sa_v", q_enc(bf16(f"{rp}.self_attn.linear_v.weight")))
            put(f"{dp}.sa_q_norm", bf16(f"{rp}.self_attn.q_norm.weight"))
            put(f"{dp}.sa_k_norm", bf16(f"{rp}.self_attn.k_norm.weight"))
            _put_q(store, f"{dp}.sa_out", q_enc(bf16(f"{rp}.self_attn.linear_out.weight")))
            put(f"{dp}.sa_out_b", bf16(f"{rp}.self_attn.linear_out.bias"))
            put(f"{dp}.norm_conv", bf16(f"{rp}.norm_conv.weight"))
            _put_q(store, f"{dp}.conv_pw1", q_enc(bf16(f"{rp}.conv.pointwise_conv1.weight").squeeze(-1)))
            put(f"{dp}.conv_pw1_b", bf16(f"{rp}.conv.pointwise_conv1.bias"))
            put(f"{dp}.conv_dw_w", dw_w)
            put(f"{dp}.conv_dw_b", dw_b)
            _put_q(store, f"{dp}.conv_pw2", q_enc(bf16(f"{rp}.conv.pointwise_conv2.weight").squeeze(-1)))
            put(f"{dp}.conv_pw2_b", bf16(f"{rp}.conv.pointwise_conv2.bias"))
            quant_ffn(rp, 2, f"{dp}.ff2")

            # Periodically materialize to keep peak memory bounded during quantization
            if (i + 1) % 12 == 0:
                mx.eval(*store.values())

        put("enc.final_norm", bf16("encoder.final_norm.weight"))
        put("enc.bridge", nn_w("transf_decoder._decoder.encoder_bridge.weight"))
        embed_w = put("dec.embed_w", bf16("transf_decoder._decoder.embedding.token_embedding.weight"))
        _put_q(store, "dec.lm_head", q_dec(embed_w))
        put("dec.final_norm", bf16("transf_decoder._decoder.final_norm.weight"))

        cross_kv_list: list[mx.array] = []
        cross_k_norm_list: list[mx.array] = []
        for i in range(self.dec_layers_n):
            rp = f"transf_decoder._decoder.layers.{i}"
            dp = f"dl.{i}"
            cross_kv_list.append(bf16(f"{rp}.cross_attention.k_proj.weight").T)
            cross_kv_list.append(bf16(f"{rp}.cross_attention.v_proj.weight").T)
            cross_k_norm_list.append(bf16(f"{rp}.cross_attention.k_norm.weight"))

            put(f"{dp}.self_norm", bf16(f"{rp}.self_norm.weight"))
            _put_q(store, f"{dp}.self_q", q_dec(bf16(f"{rp}.self_attention.q_proj.weight")))
            _put_q(store, f"{dp}.self_k", q_dec(bf16(f"{rp}.self_attention.k_proj.weight")))
            _put_q(store, f"{dp}.self_v", q_dec(bf16(f"{rp}.self_attention.v_proj.weight")))
            put(f"{dp}.self_q_norm", bf16(f"{rp}.self_attention.q_norm.weight"))
            put(f"{dp}.self_k_norm", bf16(f"{rp}.self_attention.k_norm.weight"))
            _put_q(store, f"{dp}.self_o", q_dec(bf16(f"{rp}.self_attention.o_proj.weight")))
            put(f"{dp}.cross_norm", bf16(f"{rp}.cross_norm.weight"))
            _put_q(store, f"{dp}.cross_q", q_dec(bf16(f"{rp}.cross_attention.q_proj.weight")))
            put(f"{dp}.cross_q_norm", bf16(f"{rp}.cross_attention.q_norm.weight"))
            _put_q(store, f"{dp}.cross_o", q_dec(bf16(f"{rp}.cross_attention.o_proj.weight")))
            put(f"{dp}.ffn_norm", bf16(f"{rp}.ffn_norm.weight"))
            _put_q(store, f"{dp}.ffn_gate", q_dec(bf16(f"{rp}.ffn.gate_proj.weight")))
            _put_q(store, f"{dp}.ffn_up", q_dec(bf16(f"{rp}.ffn.up_proj.weight")))
            _put_q(store, f"{dp}.ffn_down", q_dec(bf16(f"{rp}.ffn.down_proj.weight")))

        put("dec.cross_kv_w_batched", mx.contiguous(mx.stack(cross_kv_list, axis=0)))
        put("dec.cross_k_norms", mx.contiguous(mx.stack(cross_k_norm_list, axis=0)))

        mx.eval(self.enc_ff_scale, *self._offsets, *store.values())
        del raw
        mx.clear_cache()

        self._unpack_quantized_cache(store)

        # Atomic write to local pre-quantized safetensors cache
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.parent / f".{cache_path.stem}.{os.getpid()}.tmp.safetensors"
            mx.save_safetensors(
                str(tmp_path),
                store,
                metadata={"quant_mode": self.quant_mode, "format": f"cohere-asr-mlx-q-{_QUANT_CACHE_VERSION}"},
            )
            os.replace(tmp_path, cache_path)
        except OSError as exc:
            raise RuntimeError("Unable to persist the local MLX quantization cache") from exc

    def _build_compiled_encoder(self) -> None:
        sub = self.subsampler
        enc_layers = self.encoder_layers
        enc_final_norm = self.enc_final_norm
        enc_bridge = self.encoder_bridge
        cross_kv_w_batched = self.cross_kv_w_batched
        enc_eps = self.enc_eps
        h_n, h_d, enc_scale, rope_base = self.enc_heads, self.enc_head_dim, self.enc_scale, self.enc_rope_base

        if self._quant_spec is None:
            def _lin(x: mx.array, w: LinearWeight) -> mx.array:
                return x @ w  # type: ignore[operator]
        else:
            enc_bits, enc_gs = self._quant_spec[0]

            def _lin(x: mx.array, w: LinearWeight) -> mx.array:
                return mx.quantized_matmul(x, w[0], w[1], w[2], transpose=True, group_size=enc_gs, bits=enc_bits)  # type: ignore[index]

        def _do_ffn(x: mx.array, f: EncFFNWeights) -> mx.array:
            h = mx.fast.rms_norm(x, f.norm, enc_eps)
            return x + (_lin(nn.silu(_lin(h, f.gate_w) + f.gate_b) * (_lin(h, f.up_w) + f.up_b), f.down_w) + f.down_b)

        def _do_sa(x: mx.array, l: EncoderLayerWeights) -> mx.array:
            h = mx.fast.rms_norm(x, l.norm_sa, enc_eps)
            q = mx.expand_dims(mx.fast.rms_norm(mx.unflatten(_lin(h, l.sa_q_w), -1, (h_n, h_d)), l.sa_q_norm, enc_eps).transpose(1, 0, 2), 0)
            k = mx.expand_dims(mx.fast.rms_norm(mx.unflatten(_lin(h, l.sa_k_w), -1, (h_n, h_d)), l.sa_k_norm, enc_eps).transpose(1, 0, 2), 0)
            v = mx.expand_dims(mx.unflatten(_lin(h, l.sa_v_w), -1, (h_n, h_d)).transpose(1, 0, 2), 0)
            q = mx.fast.rope(q, h_d, traditional=False, base=rope_base, scale=1.0, offset=0)
            k = mx.fast.rope(k, h_d, traditional=False, base=rope_base, scale=1.0, offset=0)
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=enc_scale)
            return x + (_lin(mx.flatten(mx.squeeze(attn, 0).transpose(1, 0, 2), -2, -1), l.sa_out_w) + l.sa_out_b)

        def _make_head(l0: EncoderLayerWeights) -> Callable:
            def _head(c6t: mx.array) -> tuple[mx.array, mx.array]:
                x = c6t @ sub.out_w + sub.out_b
                x = _do_ffn(x, l0.ff1)
                x = _do_sa(x, l0)
                ab = _lin(mx.fast.rms_norm(x, l0.norm_conv, enc_eps), l0.conv_pw1_w)
                return x, ab
            return mx.compile(_head, shapeless=True)

        def _make_mid(lp: EncoderLayerWeights, ln: EncoderLayerWeights) -> Callable:
            def _mid(x: mx.array, h_dw: mx.array) -> tuple[mx.array, mx.array]:
                x = x + (_lin(h_dw, lp.conv_pw2_w) + lp.conv_pw2_b)
                x = _do_ffn(x, lp.ff2)
                x = _do_ffn(x, ln.ff1)
                x = _do_sa(x, ln)
                ab = _lin(mx.fast.rms_norm(x, ln.norm_conv, enc_eps), ln.conv_pw1_w)
                return x, ab
            return mx.compile(_mid, shapeless=True)

        def _make_tail(ll: EncoderLayerWeights) -> Callable:
            def _tail(x: mx.array, h_dw: mx.array) -> mx.array:
                x = x + (_lin(h_dw, ll.conv_pw2_w) + ll.conv_pw2_b)
                x = _do_ffn(x, ll.ff2)
                enc_proj = mx.fast.rms_norm(x, enc_final_norm, enc_eps) @ enc_bridge
                return mx.expand_dims(enc_proj, 0) @ cross_kv_w_batched
            return mx.compile(_tail, shapeless=True)

        self._enc_head = _make_head(enc_layers[0])
        self._enc_mids = [_make_mid(enc_layers[i], enc_layers[i + 1]) for i in range(self.enc_layers_n - 1)]
        self._enc_tail = _make_tail(enc_layers[-1])

    def _get_prompt_array(self, prompt_ids: list[int]) -> mx.array:
        key = tuple(prompt_ids)
        arr = self._prompt_arr_cache.get(key)
        if arr is None:
            arr = mx.array(prompt_ids, dtype=mx.int32)
            if len(self._prompt_arr_cache) < 64:
                mx.eval(arr)
                self._prompt_arr_cache[key] = arr
        return arr

    def _get_compiled_prefill(self, prompt_len: int, cache_len: int) -> Callable:
        key = (prompt_len, cache_len)
        fn = self._prefill_cache.get(key)
        if fn is not None:
            return fn

        pad_len = cache_len - prompt_len
        zero_pad = (
            mx.zeros((1, self.dec_kv_heads, pad_len, self.dec_head_dim), dtype=mx.bfloat16)
            if pad_len > 0
            else None
        )
        last_idx = self._offsets[prompt_len - 1] if prompt_len - 1 < len(self._offsets) else mx.array(prompt_len - 1, dtype=mx.int32)
        if zero_pad is not None:
            mx.eval(zero_pad)

        dec_layers, embed_w, final_norm = self.decoder_layers, self.embed_w, self.dec_final_norm
        lm_head_q = self.lm_head_q
        dec_eps, dec_scale, dec_rope = self.dec_eps, self.dec_scale, self.dec_rope_base
        dec_hidden, dec_heads, dec_kv_heads, dec_hd = (
            self.dec_hidden, self.dec_heads, self.dec_kv_heads, self.dec_head_dim,
        )
        sa_mask = "causal" if prompt_len > 1 else None
        is_quant = self._quant_spec is not None

        if not is_quant:
            def _dec_prefill(p_arr, *flat_cross_kv):
                x = embed_w[p_arr]  # (P, 1024)
                out_kv: list[mx.array] = []

                for i, l in enumerate(dec_layers):
                    ck = flat_cross_kv[2 * i]
                    cv = flat_cross_kv[2 * i + 1]
                    h = mx.fast.rms_norm(x, l.self_norm, dec_eps)
                    q = mx.fast.rms_norm((h @ l.self_q_w.T).reshape(1, prompt_len, dec_heads, dec_hd), l.self_q_norm, dec_eps).transpose(0, 2, 1, 3)
                    k = mx.fast.rms_norm((h @ l.self_k_w.T).reshape(1, prompt_len, dec_kv_heads, dec_hd), l.self_k_norm, dec_eps).transpose(0, 2, 1, 3)
                    v = (h @ l.self_v_w.T).reshape(1, prompt_len, dec_kv_heads, dec_hd).transpose(0, 2, 1, 3)
                    q = mx.fast.rope(q, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=0)
                    k = mx.fast.rope(k, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=0)
                    if zero_pad is not None:
                        out_kv.append(mx.concatenate([k, zero_pad], axis=2))
                        out_kv.append(mx.concatenate([v, zero_pad], axis=2))
                    else:
                        out_kv.append(k)
                        out_kv.append(v)
                    sa = mx.fast.scaled_dot_product_attention(q, k, v, scale=dec_scale, mask=sa_mask)
                    x = mx.addmm(x, sa.transpose(0, 2, 1, 3).reshape(prompt_len, dec_hidden), l.self_o_w.T)

                    h = mx.fast.rms_norm(x, l.cross_norm, dec_eps)
                    cq = mx.fast.rms_norm((h @ l.cross_q_w.T).reshape(1, prompt_len, dec_heads, dec_hd), l.cross_q_norm, dec_eps).transpose(0, 2, 1, 3)
                    ca = mx.fast.scaled_dot_product_attention(cq, ck, cv, scale=dec_scale)
                    x = mx.addmm(x, ca.transpose(0, 2, 1, 3).reshape(prompt_len, dec_hidden), l.cross_o_w.T)

                    h = mx.fast.rms_norm(x, l.ffn_norm, dec_eps)
                    x = mx.addmm(x, nn.silu(h @ l.ffn_gate_w.T) * (h @ l.ffn_up_w.T), l.ffn_down_w.T)

                last_x = mx.take(x, last_idx, axis=0).reshape(1, dec_hidden)
                last_h = mx.fast.rms_norm(last_x, final_norm, dec_eps)
                next_tok = mx.argmax((last_h @ embed_w.T)[0], axis=-1)
                return (next_tok, *out_kv)
        else:
            dec_bits, dec_gs = self._quant_spec[1]

            def _qmm(h: mx.array, w: QuantWeight) -> mx.array:
                return mx.quantized_matmul(h, w[0], w[1], w[2], transpose=True, group_size=dec_gs, bits=dec_bits)

            def _dec_prefill(p_arr, *flat_cross_kv):
                x = embed_w[p_arr]  # (P, 1024)
                out_kv: list[mx.array] = []

                for i, l in enumerate(dec_layers):
                    ck = flat_cross_kv[2 * i]
                    cv = flat_cross_kv[2 * i + 1]
                    h = mx.fast.rms_norm(x, l.self_norm, dec_eps)
                    q = mx.fast.rms_norm(_qmm(h, l.self_q_w).reshape(1, prompt_len, dec_heads, dec_hd), l.self_q_norm, dec_eps).transpose(0, 2, 1, 3)
                    k = mx.fast.rms_norm(_qmm(h, l.self_k_w).reshape(1, prompt_len, dec_kv_heads, dec_hd), l.self_k_norm, dec_eps).transpose(0, 2, 1, 3)
                    v = _qmm(h, l.self_v_w).reshape(1, prompt_len, dec_kv_heads, dec_hd).transpose(0, 2, 1, 3)
                    q = mx.fast.rope(q, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=0)
                    k = mx.fast.rope(k, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=0)
                    if zero_pad is not None:
                        out_kv.append(mx.concatenate([k, zero_pad], axis=2))
                        out_kv.append(mx.concatenate([v, zero_pad], axis=2))
                    else:
                        out_kv.append(k)
                        out_kv.append(v)
                    sa = mx.fast.scaled_dot_product_attention(q, k, v, scale=dec_scale, mask=sa_mask)
                    x = x + _qmm(sa.transpose(0, 2, 1, 3).reshape(prompt_len, dec_hidden), l.self_o_w)

                    h = mx.fast.rms_norm(x, l.cross_norm, dec_eps)
                    cq = mx.fast.rms_norm(_qmm(h, l.cross_q_w).reshape(1, prompt_len, dec_heads, dec_hd), l.cross_q_norm, dec_eps).transpose(0, 2, 1, 3)
                    ca = mx.fast.scaled_dot_product_attention(cq, ck, cv, scale=dec_scale)
                    x = x + _qmm(ca.transpose(0, 2, 1, 3).reshape(prompt_len, dec_hidden), l.cross_o_w)

                    h = mx.fast.rms_norm(x, l.ffn_norm, dec_eps)
                    x = x + _qmm(nn.silu(_qmm(h, l.ffn_gate_w)) * _qmm(h, l.ffn_up_w), l.ffn_down_w)

                last_x = mx.take(x, last_idx, axis=0).reshape(1, dec_hidden)
                last_h = mx.fast.rms_norm(last_x, final_norm, dec_eps)
                next_tok = mx.argmax(_qmm(last_h, lm_head_q)[0], axis=-1)
                return (next_tok, *out_kv)

        fn = mx.compile(_dec_prefill, shapeless=True)
        self._prefill_cache[key] = fn
        return fn

    def _get_compiled_dec_step(self, cache_len: int) -> Callable:
        fn = self._dec_step_cache.get(cache_len)
        if fn is not None:
            return fn

        pos_row = mx.arange(cache_len, dtype=mx.int32).reshape(1, 1, 1, cache_len)
        mx.eval(pos_row)

        dec_layers, embed_w, final_norm = self.decoder_layers, self.embed_w, self.dec_final_norm
        lm_head_q = self.lm_head_q
        n_layers = self.dec_layers_n
        dec_eps, dec_scale, dec_rope = self.dec_eps, self.dec_scale, self.dec_rope_base
        dec_hidden, dec_heads, dec_kv_heads, dec_hd = (
            self.dec_hidden, self.dec_heads, self.dec_kv_heads, self.dec_head_dim,
        )
        is_quant = self._quant_spec is not None

        if not is_quant:
            def _dec_step(tok, offset, *flat_state):
                # flat_state = [kc0, vc0, ..., kc{L-1}, vc{L-1}, ck0, cv0, ..., ck{L-1}, cv{L-1}]
                x = embed_w[tok].reshape(1, dec_hidden)
                mask = pos_row <= offset
                ck_offset = 2 * n_layers
                new_kv: list[mx.array] = []

                for i, l in enumerate(dec_layers):
                    kc = flat_state[2 * i]
                    vc = flat_state[2 * i + 1]
                    ck = flat_state[ck_offset + 2 * i]
                    cv = flat_state[ck_offset + 2 * i + 1]

                    h = mx.fast.rms_norm(x, l.self_norm, dec_eps)
                    q = mx.fast.rms_norm((h @ l.self_q_w.T).reshape(1, dec_heads, 1, dec_hd), l.self_q_norm, dec_eps)
                    k = mx.fast.rms_norm((h @ l.self_k_w.T).reshape(1, dec_kv_heads, 1, dec_hd), l.self_k_norm, dec_eps)
                    v = (h @ l.self_v_w.T).reshape(1, dec_kv_heads, 1, dec_hd)
                    q = mx.fast.rope(q, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=offset)
                    k = mx.fast.rope(k, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=offset)
                    kc = mx.slice_update(kc, k, offset, axes=[2])
                    vc = mx.slice_update(vc, v, offset, axes=[2])
                    new_kv.append(kc)
                    new_kv.append(vc)
                    sa = mx.fast.scaled_dot_product_attention(q, kc, vc, scale=dec_scale, mask=mask).reshape(1, dec_hidden)
                    x = mx.addmm(x, sa, l.self_o_w.T)

                    h = mx.fast.rms_norm(x, l.cross_norm, dec_eps)
                    cq = mx.fast.rms_norm((h @ l.cross_q_w.T).reshape(1, dec_heads, 1, dec_hd), l.cross_q_norm, dec_eps)
                    ca = mx.fast.scaled_dot_product_attention(cq, ck, cv, scale=dec_scale).reshape(1, dec_hidden)
                    x = mx.addmm(x, ca, l.cross_o_w.T)

                    h = mx.fast.rms_norm(x, l.ffn_norm, dec_eps)
                    x = mx.addmm(x, nn.silu(h @ l.ffn_gate_w.T) * (h @ l.ffn_up_w.T), l.ffn_down_w.T)

                h = mx.fast.rms_norm(x, final_norm, dec_eps)
                next_tok = mx.argmax((h @ embed_w.T)[0], axis=-1)
                return (next_tok, *new_kv)
        else:
            dec_bits, dec_gs = self._quant_spec[1]

            def _qmm(h: mx.array, w: QuantWeight) -> mx.array:
                return mx.quantized_matmul(h, w[0], w[1], w[2], transpose=True, group_size=dec_gs, bits=dec_bits)

            def _dec_step(tok, offset, *flat_state):
                x = embed_w[tok].reshape(1, dec_hidden)
                mask = pos_row <= offset
                ck_offset = 2 * n_layers
                new_kv: list[mx.array] = []

                for i, l in enumerate(dec_layers):
                    kc = flat_state[2 * i]
                    vc = flat_state[2 * i + 1]
                    ck = flat_state[ck_offset + 2 * i]
                    cv = flat_state[ck_offset + 2 * i + 1]

                    h = mx.fast.rms_norm(x, l.self_norm, dec_eps)
                    q = mx.fast.rms_norm(_qmm(h, l.self_q_w).reshape(1, dec_heads, 1, dec_hd), l.self_q_norm, dec_eps)
                    k = mx.fast.rms_norm(_qmm(h, l.self_k_w).reshape(1, dec_kv_heads, 1, dec_hd), l.self_k_norm, dec_eps)
                    v = _qmm(h, l.self_v_w).reshape(1, dec_kv_heads, 1, dec_hd)
                    q = mx.fast.rope(q, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=offset)
                    k = mx.fast.rope(k, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=offset)
                    kc = mx.slice_update(kc, k, offset, axes=[2])
                    vc = mx.slice_update(vc, v, offset, axes=[2])
                    new_kv.append(kc)
                    new_kv.append(vc)
                    sa = mx.fast.scaled_dot_product_attention(q, kc, vc, scale=dec_scale, mask=mask).reshape(1, dec_hidden)
                    x = x + _qmm(sa, l.self_o_w)

                    h = mx.fast.rms_norm(x, l.cross_norm, dec_eps)
                    cq = mx.fast.rms_norm(_qmm(h, l.cross_q_w).reshape(1, dec_heads, 1, dec_hd), l.cross_q_norm, dec_eps)
                    ca = mx.fast.scaled_dot_product_attention(cq, ck, cv, scale=dec_scale).reshape(1, dec_hidden)
                    x = x + _qmm(ca, l.cross_o_w)

                    h = mx.fast.rms_norm(x, l.ffn_norm, dec_eps)
                    x = x + _qmm(nn.silu(_qmm(h, l.ffn_gate_w)) * _qmm(h, l.ffn_up_w), l.ffn_down_w)

                h = mx.fast.rms_norm(x, final_norm, dec_eps)
                next_tok = mx.argmax(_qmm(h, lm_head_q)[0], axis=-1)
                return (next_tok, *new_kv)

        fn = mx.compile(_dec_step, shapeless=True)
        self._dec_step_cache[cache_len] = fn
        return fn

    def _get_compiled_batch_prefill(self, batch_size: int, prompt_len: int, cache_len: int) -> Callable:
        key = (batch_size, prompt_len, cache_len)
        fn = self._batch_prefill_cache.get(key)
        if fn is not None:
            return fn

        pad_len = cache_len - prompt_len
        zero_pad = (
            mx.zeros((batch_size, self.dec_kv_heads, pad_len, self.dec_head_dim), dtype=mx.bfloat16)
            if pad_len > 0
            else None
        )
        last_idx = (
            self._offsets[prompt_len - 1]
            if prompt_len - 1 < len(self._offsets)
            else mx.array(prompt_len - 1, dtype=mx.int32)
        )
        if zero_pad is not None:
            mx.eval(zero_pad)

        dec_layers, embed_w, final_norm = self.decoder_layers, self.embed_w, self.dec_final_norm
        lm_head_q = self.lm_head_q
        dec_eps, dec_scale, dec_rope = self.dec_eps, self.dec_scale, self.dec_rope_base
        dec_hidden, dec_heads, dec_kv_heads, dec_hd = (
            self.dec_hidden,
            self.dec_heads,
            self.dec_kv_heads,
            self.dec_head_dim,
        )
        bp = batch_size * prompt_len
        sa_mask = "causal" if prompt_len > 1 else None
        is_quant = self._quant_spec is not None

        if not is_quant:
            def _batch_dec_prefill(p_arr, cross_mask, *flat_cross_kv):
                x = mx.broadcast_to(embed_w[p_arr][None, :, :], (batch_size, prompt_len, dec_hidden)).reshape(
                    bp, dec_hidden
                )
                out_kv: list[mx.array] = []

                for i, l in enumerate(dec_layers):
                    ck = flat_cross_kv[2 * i]
                    cv = flat_cross_kv[2 * i + 1]
                    h = mx.fast.rms_norm(x, l.self_norm, dec_eps)
                    q = mx.fast.rms_norm(
                        (h @ l.self_q_w.T).reshape(batch_size, prompt_len, dec_heads, dec_hd),
                        l.self_q_norm,
                        dec_eps,
                    ).transpose(0, 2, 1, 3)
                    k = mx.fast.rms_norm(
                        (h @ l.self_k_w.T).reshape(batch_size, prompt_len, dec_kv_heads, dec_hd),
                        l.self_k_norm,
                        dec_eps,
                    ).transpose(0, 2, 1, 3)
                    v = (h @ l.self_v_w.T).reshape(batch_size, prompt_len, dec_kv_heads, dec_hd).transpose(0, 2, 1, 3)
                    q = mx.fast.rope(q, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=0)
                    k = mx.fast.rope(k, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=0)
                    if zero_pad is not None:
                        out_kv.append(mx.concatenate([k, zero_pad], axis=2))
                        out_kv.append(mx.concatenate([v, zero_pad], axis=2))
                    else:
                        out_kv.append(k)
                        out_kv.append(v)
                    sa = mx.fast.scaled_dot_product_attention(q, k, v, scale=dec_scale, mask=sa_mask)
                    x = mx.addmm(x, sa.transpose(0, 2, 1, 3).reshape(bp, dec_hidden), l.self_o_w.T)

                    h = mx.fast.rms_norm(x, l.cross_norm, dec_eps)
                    cq = mx.fast.rms_norm(
                        (h @ l.cross_q_w.T).reshape(batch_size, prompt_len, dec_heads, dec_hd),
                        l.cross_q_norm,
                        dec_eps,
                    ).transpose(0, 2, 1, 3)
                    ca = mx.fast.scaled_dot_product_attention(cq, ck, cv, scale=dec_scale, mask=cross_mask)
                    x = mx.addmm(x, ca.transpose(0, 2, 1, 3).reshape(bp, dec_hidden), l.cross_o_w.T)

                    h = mx.fast.rms_norm(x, l.ffn_norm, dec_eps)
                    x = mx.addmm(x, nn.silu(h @ l.ffn_gate_w.T) * (h @ l.ffn_up_w.T), l.ffn_down_w.T)

                last_x = mx.take(x.reshape(batch_size, prompt_len, dec_hidden), last_idx, axis=1)
                last_h = mx.fast.rms_norm(last_x, final_norm, dec_eps)
                next_toks = mx.argmax(last_h @ embed_w.T, axis=-1)
                return (next_toks, *out_kv)
        else:
            dec_bits, dec_gs = self._quant_spec[1]

            def _qmm(h: mx.array, w: QuantWeight) -> mx.array:
                return mx.quantized_matmul(h, w[0], w[1], w[2], transpose=True, group_size=dec_gs, bits=dec_bits)

            def _batch_dec_prefill(p_arr, cross_mask, *flat_cross_kv):
                x = mx.broadcast_to(embed_w[p_arr][None, :, :], (batch_size, prompt_len, dec_hidden)).reshape(
                    bp, dec_hidden
                )
                out_kv: list[mx.array] = []

                for i, l in enumerate(dec_layers):
                    ck = flat_cross_kv[2 * i]
                    cv = flat_cross_kv[2 * i + 1]
                    h = mx.fast.rms_norm(x, l.self_norm, dec_eps)
                    q = mx.fast.rms_norm(
                        _qmm(h, l.self_q_w).reshape(batch_size, prompt_len, dec_heads, dec_hd),
                        l.self_q_norm,
                        dec_eps,
                    ).transpose(0, 2, 1, 3)
                    k = mx.fast.rms_norm(
                        _qmm(h, l.self_k_w).reshape(batch_size, prompt_len, dec_kv_heads, dec_hd),
                        l.self_k_norm,
                        dec_eps,
                    ).transpose(0, 2, 1, 3)
                    v = _qmm(h, l.self_v_w).reshape(batch_size, prompt_len, dec_kv_heads, dec_hd).transpose(0, 2, 1, 3)
                    q = mx.fast.rope(q, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=0)
                    k = mx.fast.rope(k, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=0)
                    if zero_pad is not None:
                        out_kv.append(mx.concatenate([k, zero_pad], axis=2))
                        out_kv.append(mx.concatenate([v, zero_pad], axis=2))
                    else:
                        out_kv.append(k)
                        out_kv.append(v)
                    sa = mx.fast.scaled_dot_product_attention(q, k, v, scale=dec_scale, mask=sa_mask)
                    x = x + _qmm(sa.transpose(0, 2, 1, 3).reshape(bp, dec_hidden), l.self_o_w)

                    h = mx.fast.rms_norm(x, l.cross_norm, dec_eps)
                    cq = mx.fast.rms_norm(
                        _qmm(h, l.cross_q_w).reshape(batch_size, prompt_len, dec_heads, dec_hd),
                        l.cross_q_norm,
                        dec_eps,
                    ).transpose(0, 2, 1, 3)
                    ca = mx.fast.scaled_dot_product_attention(cq, ck, cv, scale=dec_scale, mask=cross_mask)
                    x = x + _qmm(ca.transpose(0, 2, 1, 3).reshape(bp, dec_hidden), l.cross_o_w)

                    h = mx.fast.rms_norm(x, l.ffn_norm, dec_eps)
                    x = x + _qmm(nn.silu(_qmm(h, l.ffn_gate_w)) * _qmm(h, l.ffn_up_w), l.ffn_down_w)

                last_x = mx.take(x.reshape(batch_size, prompt_len, dec_hidden), last_idx, axis=1)
                last_h = mx.fast.rms_norm(last_x, final_norm, dec_eps)
                next_toks = mx.argmax(_qmm(last_h, lm_head_q), axis=-1)
                return (next_toks, *out_kv)

        fn = mx.compile(_batch_dec_prefill)
        self._batch_prefill_cache[key] = fn
        return fn

    def _get_compiled_batch_dec_step(self, batch_size: int, cache_len: int) -> Callable:
        key = (batch_size, cache_len)
        fn = self._batch_dec_step_cache.get(key)
        if fn is not None:
            return fn

        pos_row = mx.arange(cache_len, dtype=mx.int32).reshape(1, 1, 1, cache_len)
        mx.eval(pos_row)

        dec_layers, embed_w, final_norm = self.decoder_layers, self.embed_w, self.dec_final_norm
        lm_head_q = self.lm_head_q
        n_layers = self.dec_layers_n
        dec_eps, dec_scale, dec_rope = self.dec_eps, self.dec_scale, self.dec_rope_base
        dec_hidden, dec_heads, dec_kv_heads, dec_hd = (
            self.dec_hidden,
            self.dec_heads,
            self.dec_kv_heads,
            self.dec_head_dim,
        )
        is_quant = self._quant_spec is not None

        if not is_quant:
            def _batch_dec_step(toks, offset, cross_mask, *flat_state):
                x = embed_w[toks].reshape(batch_size, dec_hidden)
                mask = pos_row <= offset
                ck_offset = 2 * n_layers
                new_kv: list[mx.array] = []

                for i, l in enumerate(dec_layers):
                    kc = flat_state[2 * i]
                    vc = flat_state[2 * i + 1]
                    ck = flat_state[ck_offset + 2 * i]
                    cv = flat_state[ck_offset + 2 * i + 1]

                    h = mx.fast.rms_norm(x, l.self_norm, dec_eps)
                    q = mx.fast.rms_norm(
                        (h @ l.self_q_w.T).reshape(batch_size, dec_heads, 1, dec_hd),
                        l.self_q_norm,
                        dec_eps,
                    )
                    k = mx.fast.rms_norm(
                        (h @ l.self_k_w.T).reshape(batch_size, dec_kv_heads, 1, dec_hd),
                        l.self_k_norm,
                        dec_eps,
                    )
                    v = (h @ l.self_v_w.T).reshape(batch_size, dec_kv_heads, 1, dec_hd)
                    q = mx.fast.rope(q, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=offset)
                    k = mx.fast.rope(k, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=offset)
                    kc = mx.slice_update(kc, k, offset, axes=[2])
                    vc = mx.slice_update(vc, v, offset, axes=[2])
                    new_kv.append(kc)
                    new_kv.append(vc)
                    sa = mx.fast.scaled_dot_product_attention(q, kc, vc, scale=dec_scale, mask=mask).reshape(
                        batch_size, dec_hidden
                    )
                    x = mx.addmm(x, sa, l.self_o_w.T)

                    h = mx.fast.rms_norm(x, l.cross_norm, dec_eps)
                    cq = mx.fast.rms_norm(
                        (h @ l.cross_q_w.T).reshape(batch_size, dec_heads, 1, dec_hd),
                        l.cross_q_norm,
                        dec_eps,
                    )
                    ca = mx.fast.scaled_dot_product_attention(cq, ck, cv, scale=dec_scale, mask=cross_mask).reshape(
                        batch_size, dec_hidden
                    )
                    x = mx.addmm(x, ca, l.cross_o_w.T)

                    h = mx.fast.rms_norm(x, l.ffn_norm, dec_eps)
                    x = mx.addmm(x, nn.silu(h @ l.ffn_gate_w.T) * (h @ l.ffn_up_w.T), l.ffn_down_w.T)

                h = mx.fast.rms_norm(x, final_norm, dec_eps)
                next_toks = mx.argmax(h @ embed_w.T, axis=-1)
                return (next_toks, *new_kv)
        else:
            dec_bits, dec_gs = self._quant_spec[1]

            def _qmm(h: mx.array, w: QuantWeight) -> mx.array:
                return mx.quantized_matmul(h, w[0], w[1], w[2], transpose=True, group_size=dec_gs, bits=dec_bits)

            def _batch_dec_step(toks, offset, cross_mask, *flat_state):
                x = embed_w[toks].reshape(batch_size, dec_hidden)
                mask = pos_row <= offset
                ck_offset = 2 * n_layers
                new_kv: list[mx.array] = []

                for i, l in enumerate(dec_layers):
                    kc = flat_state[2 * i]
                    vc = flat_state[2 * i + 1]
                    ck = flat_state[ck_offset + 2 * i]
                    cv = flat_state[ck_offset + 2 * i + 1]

                    h = mx.fast.rms_norm(x, l.self_norm, dec_eps)
                    q = mx.fast.rms_norm(
                        _qmm(h, l.self_q_w).reshape(batch_size, dec_heads, 1, dec_hd),
                        l.self_q_norm,
                        dec_eps,
                    )
                    k = mx.fast.rms_norm(
                        _qmm(h, l.self_k_w).reshape(batch_size, dec_kv_heads, 1, dec_hd),
                        l.self_k_norm,
                        dec_eps,
                    )
                    v = _qmm(h, l.self_v_w).reshape(batch_size, dec_kv_heads, 1, dec_hd)
                    q = mx.fast.rope(q, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=offset)
                    k = mx.fast.rope(k, dec_hd, traditional=False, base=dec_rope, scale=1.0, offset=offset)
                    kc = mx.slice_update(kc, k, offset, axes=[2])
                    vc = mx.slice_update(vc, v, offset, axes=[2])
                    new_kv.append(kc)
                    new_kv.append(vc)
                    sa = mx.fast.scaled_dot_product_attention(q, kc, vc, scale=dec_scale, mask=mask).reshape(
                        batch_size, dec_hidden
                    )
                    x = x + _qmm(sa, l.self_o_w)

                    h = mx.fast.rms_norm(x, l.cross_norm, dec_eps)
                    cq = mx.fast.rms_norm(
                        _qmm(h, l.cross_q_w).reshape(batch_size, dec_heads, 1, dec_hd),
                        l.cross_q_norm,
                        dec_eps,
                    )
                    ca = mx.fast.scaled_dot_product_attention(cq, ck, cv, scale=dec_scale, mask=cross_mask).reshape(
                        batch_size, dec_hidden
                    )
                    x = x + _qmm(ca, l.cross_o_w)

                    h = mx.fast.rms_norm(x, l.ffn_norm, dec_eps)
                    x = x + _qmm(nn.silu(_qmm(h, l.ffn_gate_w)) * _qmm(h, l.ffn_up_w), l.ffn_down_w)

                h = mx.fast.rms_norm(x, final_norm, dec_eps)
                next_toks = mx.argmax(_qmm(h, lm_head_q), axis=-1)
                return (next_toks, *new_kv)

        fn = mx.compile(_batch_dec_step)
        self._batch_dec_step_cache[key] = fn
        return fn

    def encode(self, input_features: mx.array, valid_len: int | None = None) -> list[tuple[mx.array, mx.array]]:
        """Run Metal-fused subsampler + N Conformer blocks + batched cross-KV precomputation."""
        mel = input_features[:, :valid_len, :] if (valid_len is not None and valid_len < input_features.shape[1]) else input_features
        mel = mx.contiguous(mel)

        sub, mk = self.subsampler, self._metal
        t_in = mel.shape[1]
        t0 = (t_in - 1) // 2 + 1
        t2 = (t0 - 1) // 2 + 1
        t5 = (t2 - 1) // 2 + 1

        x = mk.sub_c0c2(mel, sub.conv0_w9c, sub.conv0_b, sub.conv2_w9c, sub.conv2_b, t2)
        x = (x.reshape(t2 * 32, 256) @ sub.conv3_w).reshape(1, t2, 32, 256)
        x = mk.sub_c5(x, sub.conv3_b, sub.conv5_w9c, sub.conv5_b, t5)
        x = x.reshape(t5 * 16, 256) @ sub.conv6_w
        c6t = mk.sub_c6_silu_tr(x, sub.conv6_b, t5)

        x, ab = self._enc_head(c6t)
        mids = self._enc_mids
        for i, l in enumerate(self.encoder_layers):
            h_dw = mk.enc_glu_dw1d(ab, l.conv_pw1_b, l.conv_dw_w, l.conv_dw_b, t5)
            if i < len(mids):
                x, ab = mids[i](x, h_dw)
            else:
                all_kv = self._enc_tail(x, h_dw)
                flat_kv = mk.cross_kv_norm_tr(all_kv, self.cross_k_norms, t5)
                return [(flat_kv[2 * j], flat_kv[2 * j + 1]) for j in range(self.dec_layers_n)]
        raise RuntimeError("unreachable")

    def _decoder_prefill_layer(
        self,
        layer: DecoderLayerWeights,
        x: mx.array,
        cross_k: mx.array,
        cross_v: mx.array,
    ) -> mx.array:
        bsz, seq_len, _ = x.shape
        dh_n, dkv_n, dh_d = self.dec_heads, self.dec_kv_heads, self.dec_head_dim
        eps, scale = self.dec_eps, self.dec_scale

        if self._quant_spec is None:
            lin = lambda h, w: h @ w.T
        else:
            dec_bits, dec_gs = self._quant_spec[1]
            lin = lambda h, w: mx.quantized_matmul(h, w[0], w[1], w[2], transpose=True, group_size=dec_gs, bits=dec_bits)

        h = mx.fast.rms_norm(x, layer.self_norm, eps)
        q = mx.fast.rms_norm(lin(h, layer.self_q_w).reshape(bsz, seq_len, dh_n, dh_d), layer.self_q_norm, eps).transpose(0, 2, 1, 3)
        k = mx.fast.rms_norm(lin(h, layer.self_k_w).reshape(bsz, seq_len, dkv_n, dh_d), layer.self_k_norm, eps).transpose(0, 2, 1, 3)
        v = lin(h, layer.self_v_w).reshape(bsz, seq_len, dkv_n, dh_d).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, dh_d, traditional=False, base=self.dec_rope_base, scale=1.0, offset=0)
        k = mx.fast.rope(k, dh_d, traditional=False, base=self.dec_rope_base, scale=1.0, offset=0)

        sa_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal" if seq_len > 1 else None)
        x = x + lin(sa_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.dec_hidden), layer.self_o_w)

        cq = mx.fast.rms_norm(
            lin(mx.fast.rms_norm(x, layer.cross_norm, eps), layer.cross_q_w).reshape(bsz, seq_len, dh_n, dh_d),
            layer.cross_q_norm,
            eps,
        ).transpose(0, 2, 1, 3)
        ca_out = mx.fast.scaled_dot_product_attention(cq, cross_k, cross_v, scale=scale)
        x = x + lin(ca_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.dec_hidden), layer.cross_o_w)

        h = mx.fast.rms_norm(x, layer.ffn_norm, eps)
        return x + lin(nn.silu(lin(h, layer.ffn_gate_w)) * lin(h, layer.ffn_up_w), layer.ffn_down_w)

    def greedy_decode(
        self,
        prompt_ids: list[int],
        cross_kv: list[tuple[mx.array, mx.array]],
        max_new_tokens: int = 256,
    ) -> list[int]:
        """Run compiled L-layer prefill + compiled greedy decode with growing KV cache and 1-token async pipelining."""
        prompt_len = len(prompt_ids)
        if max_new_tokens <= 0:
            return list(prompt_ids)

        needed = prompt_len + max_new_tokens
        max_cache = 264 if needed <= 264 else ((needed + 63) // 64) * 64
        init_cache = self.init_kv_cache_len
        cache_len = init_cache if (init_cache > prompt_len and init_cache < max_cache) else max_cache

        flat_cross_kv = tuple(arr for kv in cross_kv for arr in kv)
        prefill_fn = self._get_compiled_prefill(prompt_len, cache_len)
        pf_out = prefill_fn(self._get_prompt_array(prompt_ids), *flat_cross_kv)
        next_tok = pf_out[0]
        kv_state = pf_out[1:]
        mx.async_eval(next_tok)

        dec_step_fn = self._get_compiled_dec_step(cache_len)
        offsets = self._offsets
        out_ids, eos, offset = list(prompt_ids), self.eos_token_id, prompt_len

        for step in range(max_new_tokens):
            if step + 1 < max_new_tokens:
                if offset >= cache_len:
                    new_cache = max_cache if offset < max_cache else ((offset + 64) // 64) * 64
                    pad_spec = [(0, 0), (0, 0), (0, new_cache - cache_len), (0, 0)]
                    kv_state = tuple(mx.pad(arr, pad_spec) for arr in kv_state)
                    cache_len = new_cache
                    dec_step_fn = self._get_compiled_dec_step(cache_len)

                off_arr = offsets[offset] if offset < len(offsets) else mx.array(offset, dtype=mx.int32)
                step_out = dec_step_fn(next_tok, off_arr, *kv_state, *flat_cross_kv)
                queued_tok = step_out[0]
                kv_state = step_out[1:]
                mx.async_eval(queued_tok)
            else:
                queued_tok = None

            tok_val = int(next_tok.item())
            out_ids.append(tok_val)
            if tok_val == eos or queued_tok is None:
                break
            next_tok = queued_tok
            offset += 1

        return out_ids

    def batch_greedy_decode(
        self,
        prompt_ids: list[int],
        cross_kv_list: list[list[tuple[mx.array, mx.array]]],
        max_new_tokens: int = 256,
    ) -> list[list[int]]:
        """Run concurrent batched GPU greedy decoding over B encoded chunks with exact cross-attention masking."""
        batch_size = len(cross_kv_list)
        if batch_size == 0:
            return []
        if batch_size == 1:
            return [self.greedy_decode(prompt_ids, cross_kv_list[0], max_new_tokens=max_new_tokens)]
        if max_new_tokens <= 0:
            return [list(prompt_ids) for _ in range(batch_size)]

        prompt_len = len(prompt_ids)
        needed = prompt_len + max_new_tokens
        max_cache = 264 if needed <= 264 else ((needed + 63) // 64) * 64
        init_cache = self.init_kv_cache_len
        cache_len = init_cache if (init_cache > prompt_len and init_cache < max_cache) else max_cache

        t_enc = [int(kv[0][0].shape[2]) for kv in cross_kv_list]
        max_t = max(t_enc)
        padded_t = ((max_t + 63) // 64) * 64
        flat_cross_kv_list: list[mx.array] = []
        for i in range(self.dec_layers_n):
            cks: list[mx.array] = []
            cvs: list[mx.array] = []
            for b in range(batch_size):
                ck_b, cv_b = cross_kv_list[b][i]
                pad = padded_t - t_enc[b]
                if pad > 0:
                    pad_spec = [(0, 0), (0, 0), (0, pad), (0, 0)]
                    ck_b = mx.pad(ck_b, pad_spec)
                    cv_b = mx.pad(cv_b, pad_spec)
                cks.append(ck_b)
                cvs.append(cv_b)
            flat_cross_kv_list.append(mx.concatenate(cks, axis=0))
            flat_cross_kv_list.append(mx.concatenate(cvs, axis=0))
        flat_cross_kv = tuple(flat_cross_kv_list)

        cross_mask = (
            mx.arange(padded_t, dtype=mx.int32)[None, :] < mx.array(t_enc, dtype=mx.int32)[:, None]
        ).reshape(batch_size, 1, 1, padded_t)

        prefill_fn = self._get_compiled_batch_prefill(batch_size, prompt_len, cache_len)
        pf_out = prefill_fn(self._get_prompt_array(prompt_ids), cross_mask, *flat_cross_kv)
        next_toks = pf_out[0]
        kv_state = pf_out[1:]
        mx.async_eval(next_toks)

        dec_step_fn = self._get_compiled_batch_dec_step(batch_size, cache_len)
        offsets = self._offsets
        out_ids = [list(prompt_ids) for _ in range(batch_size)]
        finished = [False] * batch_size
        remaining = batch_size
        eos = self.eos_token_id
        offset = prompt_len

        for step in range(max_new_tokens):
            if step + 1 < max_new_tokens:
                if offset >= cache_len:
                    new_cache = max_cache if offset < max_cache else ((offset + 64) // 64) * 64
                    pad_spec = [(0, 0), (0, 0), (0, new_cache - cache_len), (0, 0)]
                    kv_state = tuple(mx.pad(arr, pad_spec) for arr in kv_state)
                    cache_len = new_cache
                    dec_step_fn = self._get_compiled_batch_dec_step(batch_size, cache_len)

                off_arr = offsets[offset] if offset < len(offsets) else mx.array(offset, dtype=mx.int32)
                step_out = dec_step_fn(next_toks, off_arr, cross_mask, *kv_state, *flat_cross_kv)
                queued_toks = step_out[0]
                kv_state = step_out[1:]
                mx.async_eval(queued_toks)
            else:
                queued_toks = None

            tok_vals = next_toks.tolist()
            for b in range(batch_size):
                if not finished[b]:
                    tv = int(tok_vals[b])
                    out_ids[b].append(tv)
                    if tv == eos:
                        finished[b] = True
                        remaining -= 1

            if remaining == 0 or queued_toks is None:
                break
            next_toks = queued_toks
            offset += 1

        return out_ids

    def teacher_forced_logits(
        self,
        input_features: mx.array,
        valid_len: int | None,
        dec_input_ids: list[int],
        prompt_len: int,
    ) -> mx.array:
        """Compute teacher-forced next-token logits for positions [prompt_len - 1 :]."""
        cross_kv = self.encode(input_features, valid_len=valid_len)
        x = self.embed_w[mx.array(dec_input_ids, dtype=mx.int32)][None, :, :]
        for i, layer in enumerate(self.decoder_layers):
            x = self._decoder_prefill_layer(layer, x, cross_kv[i][0], cross_kv[i][1])
        x = mx.fast.rms_norm(x[:, prompt_len - 1 :, :], self.dec_final_norm, self.dec_eps)
        if self._quant_spec is None:
            logits = (x @ self.embed_w.T)[0]
        else:
            dec_bits, dec_gs = self._quant_spec[1]
            w = self.lm_head_q
            logits = mx.quantized_matmul(x, w[0], w[1], w[2], transpose=True, group_size=dec_gs, bits=dec_bits)[0]  # type: ignore[index]
        return logits.astype(mx.float32)
