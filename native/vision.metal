#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float v_unpack_bf16(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float v_read_val(device const uchar *base, ulong idx, uint dtype) {
    if (dtype == 0u) return reinterpret_cast<device const float *>(base)[idx];
    if (dtype == 1u) return float(reinterpret_cast<device const half *>(base)[idx]);
    return v_unpack_bf16(reinterpret_cast<device const ushort *>(base)[idx]);
}

inline half v_read_half(device const uchar *base, ulong idx, uint dtype) {
    if (dtype == 0u) return half(reinterpret_cast<device const float *>(base)[idx]);
    if (dtype == 1u) return reinterpret_cast<device const half *>(base)[idx];
    return half(v_unpack_bf16(reinterpret_cast<device const ushort *>(base)[idx]));
}

inline float v_gelu_tanh(float x) {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const float k0 = 0.7978845608028654f;
    const float k1 = 0.044715f;
    float inner = k0 * (x + k1 * x * x * x);
    return 0.5f * x * (1.0f + tanh(clamp(inner, -15.0f, 15.0f)));
}

inline float v_erf_approx(float x) {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                       - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return s * y;
}

inline float v_gelu_erf(float x) {
    return 0.5f * x * (1.0f + v_erf_approx(x * 0.7071067811865475f));
}

struct VisionNormParams {
    uint rows, cols, w_dtype, b_dtype;
    float eps;
};

// LayerNorm: y = (x - mean) * rsqrt(var + eps) * weight + bias.
// Grid: (rows, 1, 1), threads: (256, 1, 1).
kernel void vision_layernorm(device const float *x [[buffer(0)]],
                             device const uchar *w [[buffer(1)]],
                             device const uchar *b [[buffer(2)]],
                             device float *y [[buffer(3)]],
                             constant VisionNormParams &p [[buffer(4)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    threadgroup float partials[8];
    threadgroup float tg_mean, tg_inv;
    device const float *xr = x + ulong(row) * p.cols;
    device float *yr = y + ulong(row) * p.cols;

    float sum = 0.0f;
    for (uint i = tid; i < p.cols; i += 256u) sum += xr[i];
    float sg_s = simd_sum(sum);
    if (lane == 0u) partials[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0u) tg_mean = tot / float(p.cols);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mu = tg_mean;
    float vsum = 0.0f;
    for (uint i = tid; i < p.cols; i += 256u) {
        float d = xr[i] - mu;
        vsum += d * d;
    }
    float sg_v = simd_sum(vsum);
    if (lane == 0u) partials[sg] = sg_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0u) tg_inv = rsqrt(tot / float(p.cols) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = tg_inv;
    for (uint i = tid; i < p.cols; i += 256u) {
        float wv = v_read_val(w, i, p.w_dtype);
        float bv = v_read_val(b, i, p.b_dtype);
        yr[i] = (xr[i] - mu) * inv * wv + bv;
    }
}

struct VisionGemmParams {
    uint m, n, k;
    uint w_dtype, b_dtype, has_bias, act_mode, pad;
    // act_mode: 0 = store, 1 = gelu_tanh, 2 = gelu_erf, 3 = add_residual into y, 4 = add_extra (y = out + extra)
};

// Portable Metal 3.2/4.0/4.1 simdgroup_matrix 32x32x32 GEMM: Y[M,N] = X[M,K] @ W[N,K]^T + bias[N].
// Grid: ((N + 31)/32, (M + 31)/32, 1), threads: (128, 1, 1) (4 simdgroups, each owns 16x16).
kernel void vision_gemm_bias(device const float *x [[buffer(0)]],
                             device const uchar *w [[buffer(1)]],
                             device const uchar *b [[buffer(2)]],
                             device float *y [[buffer(3)]],
                             device const float *extra [[buffer(4)]],
                             constant VisionGemmParams &p [[buffer(5)]],
                             uint2 tgid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.n || m0 >= p.m) return;

    threadgroup half A_tg[32 * 32];
    threadgroup half W_tg[32 * 32];
    threadgroup float C_tg[32 * 32];

    simdgroup_float8x8 acc[2][2];
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 2u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 2u; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 16u;

    for (uint k0 = 0; k0 < p.k; k0 += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint r = idx >> 5;
            uint c = idx & 31u;
            uint gm = m0 + r;
            uint gn = n0 + r;
            uint gk = k0 + c;
            A_tg[idx] = (gm < p.m && gk < p.k) ? half(x[ulong(gm) * p.k + gk]) : half(0.0h);
            W_tg[idx] = (gn < p.n && gk < p.k) ? v_read_half(w, ulong(gn) * p.k + gk, p.w_dtype) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 am[2], bm[2];
            simdgroup_load(am[0], A_tg + (sg_m + 0u) * 32u + kk, 32u);
            simdgroup_load(am[1], A_tg + (sg_m + 8u) * 32u + kk, 32u);
            simdgroup_load(bm[0], W_tg + (sg_n + 0u) * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_load(bm[1], W_tg + (sg_n + 8u) * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], am[0], bm[0], acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], am[0], bm[1], acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], am[1], bm[0], acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], am[1], bm[1], acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint im = 0; im < 2u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 2u; ++in) {
            simdgroup_store(acc[im][in], C_tg + (sg_m + im * 8u) * 32u + (sg_n + in * 8u), 32u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5;
        uint c = idx & 31u;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < p.m && gn < p.n) {
            float v = C_tg[idx];
            if (p.has_bias) v += v_read_val(b, gn, p.b_dtype);
            ulong off = ulong(gm) * p.n + gn;
            if (p.act_mode == 1u) {
                y[off] = v_gelu_tanh(v);
            } else if (p.act_mode == 2u) {
                y[off] = v_gelu_erf(v);
            } else if (p.act_mode == 3u) {
                y[off] += v;
            } else if (p.act_mode == 4u) {
                y[off] = v + extra[off];
            } else {
                y[off] = v;
            }
        }
    }
}

struct VisionAttnParams {
    uint seq_len, heads, head_dim, num_segs;
};

// Apply 2D rotary embeddings in-place to Q and K inside qkv [seq_len, 3, heads, head_dim].
// `freqs` has shape [seq_len, head_dim / 2].
// Grid: (seq_len, heads, 1), threads: (32, 1, 1).
kernel void vision_rope_qk(device float *qkv [[buffer(0)]],
                           device const float *freqs [[buffer(1)]],
                           constant VisionAttnParams &p [[buffer(2)]],
                           uint2 gid [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint tok = gid.x;
    uint h = gid.y;
    if (tok >= p.seq_len || h >= p.heads) return;
    uint D = p.head_dim;
    uint half_d = D >> 1;
    uint hdim_all = p.heads * D;
    device float *q = qkv + ulong(tok) * (3u * hdim_all) + ulong(h) * D;
    device float *k = q + hdim_all;
    device const float *fr = freqs + ulong(tok) * half_d;

    for (uint d = lane; d < half_d; d += 32u) {
        float ang = fr[d];
        float cs = cos(ang), sn = sin(ang);
        float q0 = q[d], q1 = q[d + half_d];
        q[d]          = q0 * cs - q1 * sn;
        q[d + half_d] = q1 * cs + q0 * sn;
        float k0 = k[d], k1 = k[d + half_d];
        k[d]          = k0 * cs - k1 * sn;
        k[d + half_d] = k1 * cs + k0 * sn;
    }
}

// Bidirectional segmented online-softmax FlashAttention over qkv [seq_len, 3, heads, head_dim]
// -> out [seq_len, heads, head_dim] (head_dim <= 128).
// Grid: (seq_len, heads, 1), threads: (128, 1, 1) (4 simdgroups).
kernel void vision_sdpa(device const float *qkv [[buffer(0)]],
                        device const uint *cu_seqlens [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        constant VisionAttnParams &p [[buffer(3)]],
                        uint2 gid [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    uint tok = gid.x;
    uint h = gid.y;
    if (tok >= p.seq_len || h >= p.heads) return;

    uint seg_s = 0u, seg_e = p.seq_len;
    for (uint s = 0; s < p.num_segs; ++s) {
        uint a = cu_seqlens[s];
        uint b = cu_seqlens[s + 1u];
        if (tok >= a && tok < b) {
            seg_s = a;
            seg_e = b;
            break;
        }
    }

    threadgroup float tg_q[128];
    threadgroup float tg_scores[64];
    threadgroup float tg_m_new, tg_alpha, tg_tsum;

    uint D = p.head_dim;
    uint hdim_all = p.heads * D;
    ulong qkv_stride = ulong(3u * hdim_all);
    device const float *q_ptr = qkv + ulong(tok) * qkv_stride + ulong(h) * D;
    if (tid < D) tg_q[tid] = q_ptr[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = rsqrt(float(D));
    float acc = 0.0f;
    float m_prev = -INFINITY;
    float l_sum = 0.0f;

    for (uint k0 = seg_s; k0 < seg_e; k0 += 64u) {
        uint k_len = min(64u, seg_e - k0);
        for (uint j = sg; j < k_len; j += 4u) {
            device const float *kp = qkv + ulong(k0 + j) * qkv_stride + ulong(hdim_all) + ulong(h) * D;
            float dot_v = 0.0f;
            for (uint d = lane; d < D; d += 32u) dot_v += tg_q[d] * kp[d];
            float sc = simd_sum(dot_v) * scale;
            if (lane == 0u) tg_scores[j] = sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float m_tile = -INFINITY;
            for (uint j = lane; j < k_len; j += 32u) m_tile = max(m_tile, tg_scores[j]);
            m_tile = simd_max(m_tile);
            float m_new = max(m_prev, m_tile);
            float alpha = (m_prev == -INFINITY) ? 0.0f : exp(m_prev - m_new);
            float tsum = 0.0f;
            for (uint j = lane; j < k_len; j += 32u) {
                float pv = isfinite(m_new) ? exp(tg_scores[j] - m_new) : 0.0f;
                tg_scores[j] = pv;
                tsum += pv;
            }
            tsum = simd_sum(tsum);
            if (lane == 0u) {
                tg_m_new = m_new;
                tg_alpha = alpha;
                tg_tsum = tsum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float alpha = tg_alpha;
        m_prev = tg_m_new;
        l_sum = l_sum * alpha + tg_tsum;
        if (tid < D) {
            float y = acc * alpha;
            ulong v_base = ulong(2u * hdim_all) + ulong(h) * D + tid;
            for (uint j = 0; j < k_len; ++j) {
                y += tg_scores[j] * qkv[ulong(k0 + j) * qkv_stride + v_base];
            }
            acc = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < D) {
        out[ulong(tok) * hdim_all + ulong(h) * D + tid] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    }
}
