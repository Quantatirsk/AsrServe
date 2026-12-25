"""Custom Apple Metal kernels (via mx.fast.metal_kernel) for FastConformer encoders (nano & 2.0)."""

from __future__ import annotations

import mlx.core as mx

# ---------------------------------------------------------------------------
# E4a: Fused Subsampler conv0 (3x3 s2, 1->256) + SiLU + conv2 (dw3x3 s2, 256) + bias
# Shared across Cohere Transcribe 2.0 Nano and 2.0 (both num_mel_bins=128, sub_channels=256).
# Grid: (256, 8, T_out2), Threadgroup: (256, 1, 1).
# ---------------------------------------------------------------------------
_SUB_C0C2_1X4_SRC = """
    uint c = thread_position_in_threadgroup.x;
    int f2_base = (int)threadgroup_position_in_grid.y * 4;
    int t2 = (int)threadgroup_position_in_grid.z;
    int T_in = (int)mel_shape[1];
    int T_out0 = (T_in - 1) / 2 + 1;

    threadgroup float mpatch[7 * 19];
    if (c < 133) {
        int pr = (int)(c / 19);
        int pc = (int)(c % 19);
        int r = 4 * t2 + pr - 3;
        int col = 4 * f2_base + pc - 3;
        mpatch[c] = (r >= 0 && r < T_in && col >= 0 && col < 128) ? float(mel[r * 128 + col]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w0_0 = float(c0_w[0 * 256 + c]), w0_1 = float(c0_w[1 * 256 + c]), w0_2 = float(c0_w[2 * 256 + c]);
    float w0_3 = float(c0_w[3 * 256 + c]), w0_4 = float(c0_w[4 * 256 + c]), w0_5 = float(c0_w[5 * 256 + c]);
    float w0_6 = float(c0_w[6 * 256 + c]), w0_7 = float(c0_w[7 * 256 + c]), w0_8 = float(c0_w[8 * 256 + c]);
    float b0 = float(c0_b[c]);

    float acc0 = float(c2_b[c]);
    float acc1 = acc0, acc2 = acc0, acc3 = acc0;
    int r0_base = 2 * t2 - 1;
    int c0_base = 2 * f2_base - 1;

    #define CONV0_SILU(MR, MC) ({ \
        float _a = b0 \
            + mpatch[(MR + 0) * 19 + (MC + 0)] * w0_0 + mpatch[(MR + 0) * 19 + (MC + 1)] * w0_1 + mpatch[(MR + 0) * 19 + (MC + 2)] * w0_2 \
            + mpatch[(MR + 1) * 19 + (MC + 0)] * w0_3 + mpatch[(MR + 1) * 19 + (MC + 1)] * w0_4 + mpatch[(MR + 1) * 19 + (MC + 2)] * w0_5 \
            + mpatch[(MR + 2) * 19 + (MC + 0)] * w0_6 + mpatch[(MR + 2) * 19 + (MC + 1)] * w0_7 + mpatch[(MR + 2) * 19 + (MC + 2)] * w0_8; \
        float(T(metal::fast::divide(_a, 1.0f + metal::fast::exp(-_a)))); \
    })

    for (int dr2 = 0; dr2 < 3; dr2++) {
        int r0 = r0_base + dr2;
        if (r0 < 0 || r0 >= T_out0) continue;
        int mr = 2 * dr2;
        float k0 = float(c2_w[(dr2 * 3 + 0) * 256 + c]);
        float k1 = float(c2_w[(dr2 * 3 + 1) * 256 + c]);
        float k2 = float(c2_w[(dr2 * 3 + 2) * 256 + c]);

        if (c0_base >= 0)       { acc0 += CONV0_SILU(mr, 0) * k0; }
        { float s1 = CONV0_SILU(mr, 2);  acc0 += s1 * k1; }
        { float s2 = CONV0_SILU(mr, 4);  acc0 += s2 * k2; acc1 += s2 * k0; }
        { float s3 = CONV0_SILU(mr, 6);  acc1 += s3 * k1; }
        { float s4 = CONV0_SILU(mr, 8);  acc1 += s4 * k2; acc2 += s4 * k0; }
        { float s5 = CONV0_SILU(mr, 10); acc2 += s5 * k1; }
        { float s6 = CONV0_SILU(mr, 12); acc2 += s6 * k2; acc3 += s6 * k0; }
        { float s7 = CONV0_SILU(mr, 14); acc3 += s7 * k1; }
        if (c0_base + 8 < 64)   { acc3 += CONV0_SILU(mr, 16) * k2; }
    }
    #undef CONV0_SILU

    uint base_out = (t2 * 32 + f2_base) * 256 + c;
    out[base_out + 0 * 256] = T(acc0);
    out[base_out + 1 * 256] = T(acc1);
    out[base_out + 2 * 256] = T(acc2);
    out[base_out + 3 * 256] = T(acc3);
"""

# ---------------------------------------------------------------------------
# E4b: Fused (conv3_bias + SiLU) + conv5 (dw3x3 s2, 256) + conv5_bias.
# Grid: (256, 4, T_out5), Threadgroup: (256, 1, 1).
# ---------------------------------------------------------------------------
_SUB_C5_1X4_SRC = """
    uint c = thread_position_in_threadgroup.x;
    int w_base = (int)threadgroup_position_in_grid.y * 4;
    int h_out = (int)threadgroup_position_in_grid.z;
    int H_in = (int)x_shape[1];
    int W_in = 32;
    int W_out = 16;

    float in_bias = float(in_b[c]);
    float acc0 = float(b[c]);
    float acc1 = acc0, acc2 = acc0, acc3 = acc0;
    int r_base = 2 * h_out - 1;
    int col_base = 2 * w_base - 1;

    #define LOAD_SILU(R, COL) ({ \
        float _v = float(x[((R) * W_in + (COL)) * 256 + c]) + in_bias; \
        float(T(metal::fast::divide(_v, 1.0f + metal::fast::exp(-_v)))); \
    })

    for (int dr = 0; dr < 3; dr++) {
        int r = r_base + dr;
        if (r < 0 || r >= H_in) continue;
        float k0 = float(w[(dr * 3 + 0) * 256 + c]);
        float k1 = float(w[(dr * 3 + 1) * 256 + c]);
        float k2 = float(w[(dr * 3 + 2) * 256 + c]);

        if (col_base >= 0)         { acc0 += LOAD_SILU(r, col_base + 0) * k0; }
        { float s1 = LOAD_SILU(r, col_base + 1); acc0 += s1 * k1; }
        { float s2 = LOAD_SILU(r, col_base + 2); acc0 += s2 * k2; acc1 += s2 * k0; }
        { float s3 = LOAD_SILU(r, col_base + 3); acc1 += s3 * k1; }
        { float s4 = LOAD_SILU(r, col_base + 4); acc1 += s4 * k2; acc2 += s4 * k0; }
        { float s5 = LOAD_SILU(r, col_base + 5); acc2 += s5 * k1; }
        { float s6 = LOAD_SILU(r, col_base + 6); acc2 += s6 * k2; acc3 += s6 * k0; }
        { float s7 = LOAD_SILU(r, col_base + 7); acc3 += s7 * k1; }
        if (col_base + 8 < W_in)   { acc3 += LOAD_SILU(r, col_base + 8) * k2; }
    }
    #undef LOAD_SILU

    uint base_out = (h_out * W_out + w_base) * 256 + c;
    out[base_out + 0 * 256] = T(acc0);
    out[base_out + 1 * 256] = T(acc1);
    out[base_out + 2 * 256] = T(acc2);
    out[base_out + 3 * 256] = T(acc3);
"""

# ---------------------------------------------------------------------------
# E4c: Fused conv6_bias + SiLU + transpose (T, 16, 256) -> (T, 256, 16) flattened to (T, 4096).
# Grid: (256, 16, T), Threadgroup: (256, 1, 1).
# ---------------------------------------------------------------------------
_SUB_C6_SILU_TR_SRC = """
    uint c = thread_position_in_grid.x;
    uint f = thread_position_in_grid.y;
    uint t = thread_position_in_grid.z;
    float v = float(x[(t * 16 + f) * 256 + c]) + float(b[c]);
    out[t * 4096 + c * 16 + f] = T(metal::fast::divide(v, 1.0f + metal::fast::exp(-v)));
"""

# ---------------------------------------------------------------------------
# E2: Fused GLU (pw1_bias + sigmoid + mul) + DWConv1d (K=9, pad=4, groups=C) + bias + SiLU.
# Parameterized over encoder hidden_size C (768 for nano, 1280 for 2.0; must be multiple of 32).
# Grid: (C, ((T + 63) // 64) * 8, 1), Threadgroup: (32, 8, 1).
# ---------------------------------------------------------------------------
_ENC_GLU_DW1D_T64_TMPL = """
    uint tx = thread_position_in_threadgroup.x;
    uint ty = thread_position_in_threadgroup.y;
    uint c = threadgroup_position_in_grid.x * 32 + tx;
    int t_base = (int)(threadgroup_position_in_grid.y * 64);
    int T_len = (int)ab_shape[0];
    const int C = __C__;
    const uint C2 = __2C__;

    float ba = float(ab_b[c]);
    float bb = float(ab_b[c + C]);

    threadgroup T tile[72][32];
    for (int i = (int)ty; i < 72; i += 8) {
        int tr = t_base + i - 4;
        if (tr >= 0 && tr < T_len) {
            uint row = (uint)tr * C2;
            float a = float(T(float(ab[row + c]) + ba));
            float g = float(T(float(ab[row + C + c]) + bb));
            tile[i][tx] = T(a * float(T(metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-g)))));
        } else {
            tile[i][tx] = T(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w0 = float(dw_w[0 * C + c]), w1 = float(dw_w[1 * C + c]), w2 = float(dw_w[2 * C + c]);
    float w3 = float(dw_w[3 * C + c]), w4 = float(dw_w[4 * C + c]), w5 = float(dw_w[5 * C + c]);
    float w6 = float(dw_w[6 * C + c]), w7 = float(dw_w[7 * C + c]), w8 = float(dw_w[8 * C + c]);
    float bias = float(dw_b[c]);

    int ti0 = (int)ty * 8;
    float s0 = float(tile[ti0 + 0][tx]), s1 = float(tile[ti0 + 1][tx]), s2 = float(tile[ti0 + 2][tx]);
    float s3 = float(tile[ti0 + 3][tx]), s4 = float(tile[ti0 + 4][tx]), s5 = float(tile[ti0 + 5][tx]);
    float s6 = float(tile[ti0 + 6][tx]), s7 = float(tile[ti0 + 7][tx]);

    #pragma unroll
    for (int step = 0; step < 8; step++) {
        int t_out = t_base + ti0 + step;
        float s8 = float(tile[ti0 + step + 8][tx]);
        if (t_out < T_len) {
            float acc = bias
                + s0 * w0 + s1 * w1 + s2 * w2
                + s3 * w3 + s4 * w4 + s5 * w5
                + s6 * w6 + s7 * w7 + s8 * w8;
            out[t_out * C + c] = T(metal::fast::divide(acc, 1.0f + metal::fast::exp(-acc)));
        }
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8;
    }
"""

# ---------------------------------------------------------------------------
# Cross-KV fused RMSNorm + transpose for L decoder layers from batched (2*L, T, 1024).
# Zero threadgroup memory: 1 simdgroup (32 lanes) per head of 128 dims (4 elems/lane).
# Supports any dec_layers_n (4 for nano, 8 for 2.0).
# Grid: (32, 8, T), Threadgroup: (32, 8, 1).
# ---------------------------------------------------------------------------
_CROSS_KV_NORM_TR_HEADER = """
    uint lane = thread_position_in_threadgroup.x;
    uint h    = thread_position_in_threadgroup.y;
    uint t    = threadgroup_position_in_grid.z;
    uint T_len = all_kv_shape[1];
    uint stride_b = T_len * 1024;
    uint in_base = t * 1024 + h * 128;
    uint out_base = (h * T_len + t) * 128;

    #define DO_LAYER(L, CK_OUT, CV_OUT) { \
        uint kb = (2 * L) * stride_b + in_base; \
        uint vb = (2 * L + 1) * stride_b + in_base; \
        float k0 = float(all_kv[kb + lane]); \
        float k1 = float(all_kv[kb + lane + 32]); \
        float k2 = float(all_kv[kb + lane + 64]); \
        float k3 = float(all_kv[kb + lane + 96]); \
        float ss = simd_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3); \
        float inv = metal::rsqrt(ss / 128.0f + __DEC_EPS__f); \
        uint nw = L * 128; \
        CK_OUT[out_base + lane]      = T(k0 * inv * float(k_norms[nw + lane])); \
        CK_OUT[out_base + lane + 32] = T(k1 * inv * float(k_norms[nw + lane + 32])); \
        CK_OUT[out_base + lane + 64] = T(k2 * inv * float(k_norms[nw + lane + 64])); \
        CK_OUT[out_base + lane + 96] = T(k3 * inv * float(k_norms[nw + lane + 96])); \
        CV_OUT[out_base + lane]      = all_kv[vb + lane]; \
        CV_OUT[out_base + lane + 32] = all_kv[vb + lane + 32]; \
        CV_OUT[out_base + lane + 64] = all_kv[vb + lane + 64]; \
        CV_OUT[out_base + lane + 96] = all_kv[vb + lane + 96]; \
    }
"""


class EncoderMetalKernels:
    """Compiled Metal kernels for FastConformer subsampler, conv module, and cross-KV."""

    def __init__(self, enc_hidden: int, dec_layers_n: int, dec_eps: float) -> None:
        if enc_hidden % 32 != 0:
            raise ValueError(f"enc_hidden must be divisible by 32, got {enc_hidden}")
        self.enc_hidden = enc_hidden
        self.dec_layers_n = dec_layers_n

        self._c0c2 = mx.fast.metal_kernel(
            name="sub_c0c2_1x4",
            input_names=["mel", "c0_w", "c0_b", "c2_w", "c2_b"],
            output_names=["out"],
            source=_SUB_C0C2_1X4_SRC,
        )
        self._c5 = mx.fast.metal_kernel(
            name="sub_c5_1x4",
            input_names=["x", "in_b", "w", "b"],
            output_names=["out"],
            source=_SUB_C5_1X4_SRC,
        )
        self._c6_tr = mx.fast.metal_kernel(
            name="sub_c6_silu_tr",
            input_names=["x", "b"],
            output_names=["out"],
            source=_SUB_C6_SILU_TR_SRC,
        )
        glu_src = _ENC_GLU_DW1D_T64_TMPL.replace("__C__", str(enc_hidden)).replace("__2C__", str(2 * enc_hidden))
        self._glu_dw1d = mx.fast.metal_kernel(
            name=f"enc_glu_dw1d_t64_c{enc_hidden}",
            input_names=["ab", "ab_b", "dw_w", "dw_b"],
            output_names=["out"],
            source=glu_src,
        )

        # Dynamically generate DO_LAYER calls for dec_layers_n (4 for nano, 8 for 2.0)
        ckv_outputs = [name for i in range(dec_layers_n) for name in (f"ck{i}", f"cv{i}")]
        layer_calls = "\n".join(f"    DO_LAYER({i}, ck{i}, cv{i});" for i in range(dec_layers_n))
        ckv_src = (
            _CROSS_KV_NORM_TR_HEADER.replace("__DEC_EPS__", f"{dec_eps:.17g}")
            + layer_calls
            + "\n    #undef DO_LAYER\n"
        )
        self._cross_kv = mx.fast.metal_kernel(
            name=f"enc_cross_kv_norm_tr_l{dec_layers_n}",
            input_names=["all_kv", "k_norms"],
            output_names=ckv_outputs,
            source=ckv_src,
        )

    def sub_c0c2(
        self, mel: mx.array, c0_w: mx.array, c0_b: mx.array, c2_w: mx.array, c2_b: mx.array, t2: int
    ) -> mx.array:
        return self._c0c2(
            inputs=[mel, c0_w, c0_b, c2_w, c2_b],
            template=[("T", mx.bfloat16)],
            grid=(256, 8, t2),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, t2, 32, 256)],
            output_dtypes=[mx.bfloat16],
        )[0]

    def sub_c5(self, x: mx.array, in_b: mx.array, w: mx.array, b: mx.array, t5: int) -> mx.array:
        return self._c5(
            inputs=[x, in_b, w, b],
            template=[("T", mx.bfloat16)],
            grid=(256, 4, t5),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, t5, 16, 256)],
            output_dtypes=[mx.bfloat16],
        )[0]

    def sub_c6_silu_tr(self, x: mx.array, b: mx.array, t5: int) -> mx.array:
        return self._c6_tr(
            inputs=[x, b],
            template=[("T", mx.bfloat16)],
            grid=(256, 16, t5),
            threadgroup=(256, 1, 1),
            output_shapes=[(t5, 4096)],
            output_dtypes=[mx.bfloat16],
        )[0]

    def enc_glu_dw1d(
        self, ab: mx.array, ab_b: mx.array, dw_w: mx.array, dw_b: mx.array, t: int
    ) -> mx.array:
        grid_y = ((t + 63) // 64) * 8
        return self._glu_dw1d(
            inputs=[ab, ab_b, dw_w, dw_b],
            template=[("T", mx.bfloat16)],
            grid=(self.enc_hidden, grid_y, 1),
            threadgroup=(32, 8, 1),
            output_shapes=[(t, self.enc_hidden)],
            output_dtypes=[mx.bfloat16],
        )[0]

    def cross_kv_norm_tr(self, all_kv: mx.array, k_norms: mx.array, t: int) -> list[mx.array]:
        n_out = 2 * self.dec_layers_n
        return self._cross_kv(
            inputs=[all_kv, k_norms],
            template=[("T", mx.bfloat16)],
            grid=(32, 8, t),
            threadgroup=(32, 8, 1),
            output_shapes=[(1, 8, t, 128)] * n_out,
            output_dtypes=[mx.bfloat16] * n_out,
        )
