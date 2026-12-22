// Each Qwen4 mixer normalizes four residual streams independently. The second
// one first injects the attention output into the same row's residuals.
struct HcShape { uint width, inject; float eps; };

// Fast low-SRAM (68 B vs 8.2 KB) float4-vectorized RMSNorm + optional attention
// injection specialized for Qwen4 width == 2048 with 512 threads (16 SIMDs).
kernel void hc_norm_2048(constant HcShape &s [[buffer(0)]],
                         device float4 *streams4 [[buffer(1)]],
                         device const float4 *weights4 [[buffer(2)]],
                         device const float4 *attention4 [[buffer(3)]],
                         device const float *logits [[buffer(4)]],
                         device float4 *normalized4 [[buffer(5)]],
                         device atomic_uint *invalid [[buffer(6)]],
                         device const uint *stop [[buffer(7)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partials[16], inv;
    uint row = group / 4;
    uint start4 = group * 512u;
    bool inject = s.inject && !*stop;
    float scale = inject ? 2.0f * logistic(logits[group] * 0.25f) : 0.0f;
    float4 x = streams4[start4 + tid];
    if (inject) {
        x += scale * attention4[row * 512u + tid];
        streams4[start4 + tid] = x;
    }
    float sum = simd_sum(dot(x, x));
    if (lane == 0) partials[tid >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float squares = simd_sum(lane < 16 ? partials[lane] : 0.0f);
        if (tid == 0) {
            if (!isfinite(squares)) atomic_fetch_or_explicit(invalid, 1u << row, memory_order_relaxed);
            inv = 1.0f / sqrt(squares / 2048.0f + s.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 w = weights4[(group & 3u) * 512u + tid];
    float4 y = x * inv * (float4(1.0f) + w);
    bool bad = !isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w);
    normalized4[start4 + tid] = y;
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u << row, memory_order_relaxed);
}

inline float hc_no_fma_madd(float acc, float a, float b) {
    #pragma clang fp contract(off)
    return acc + a * b;
}

inline float4 hc_no_fma_madd4(float4 acc, float a, float4 b) {
    #pragma clang fp contract(off)
    return acc + a * b;
}

struct HcMoeShape { uint width, k; float eps; };

// Fused MoE weighted combine + 4-stream residual inject + RMSNorm (width == 2048).
// Eliminates the separate resident_combine kernel, its full-GPU barrier, and
// a 4-stream residual L2/DRAM round-trip between adjacent layers.
kernel void hc_norm_2048_moe(constant HcMoeShape &s [[buffer(0)]],
                             device float4 *streams4 [[buffer(1)]],
                             device const float4 *weights4 [[buffer(2)]],
                             device const float4 *moe_out4 [[buffer(3)]],
                             device const float *scores [[buffer(4)]],
                             device const float *inject [[buffer(5)]],
                             device float4 *normalized4 [[buffer(6)]],
                             device atomic_uint *invalid [[buffer(7)]],
                             device const uint *stop [[buffer(8)]],
                             device atomic_uint *moe_invalid [[buffer(9)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partials[16], inv;
    uint row = group / 4;
    uint start4 = group * 512u;
    float4 x = streams4[start4 + tid];
    if (!*stop) {
        ulong base = ulong(row) * (s.k + 1);
        float4 sum = float4(0.0f);
        for (uint rank = 0; rank <= s.k; ++rank) {
            ulong slot = base + rank;
            sum = hc_no_fma_madd4(sum, scores[slot], moe_out4[slot * 512u + tid]);
        }
        float inj = inject[group];
        bool ok_x = isfinite(sum.x), ok_y = isfinite(sum.y), ok_z = isfinite(sum.z), ok_w = isfinite(sum.w);
        bool moe_bad = !(ok_x && ok_y && ok_z && ok_w);
        float vx = ok_x ? hc_no_fma_madd(x.x, inj, sum.x) : x.x;
        float vy = ok_y ? hc_no_fma_madd(x.y, inj, sum.y) : x.y;
        float vz = ok_z ? hc_no_fma_madd(x.z, inj, sum.z) : x.z;
        float vw = ok_w ? hc_no_fma_madd(x.w, inj, sum.w) : x.w;
        if (ok_x) { if (isfinite(vx)) x.x = vx; else moe_bad = true; }
        if (ok_y) { if (isfinite(vy)) x.y = vy; else moe_bad = true; }
        if (ok_z) { if (isfinite(vz)) x.z = vz; else moe_bad = true; }
        if (ok_w) { if (isfinite(vw)) x.w = vw; else moe_bad = true; }
        if (simd_any(moe_bad) && lane == 0) {
            atomic_fetch_or_explicit(moe_invalid, 1u << row, memory_order_relaxed);
        }
        streams4[start4 + tid] = x;
    }
    float sum_sq = simd_sum(dot(x, x));
    if (lane == 0) partials[tid >> 5] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float squares = simd_sum(lane < 16 ? partials[lane] : 0.0f);
        if (tid == 0) {
            if (!isfinite(squares)) atomic_fetch_or_explicit(invalid, 1u << row, memory_order_relaxed);
            inv = 1.0f / sqrt(squares / 2048.0f + s.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 w = weights4[(group & 3u) * 512u + tid];
    float4 y = x * inv * (float4(1.0f) + w);
    bool bad = !isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w);
    normalized4[start4 + tid] = y;
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u << row, memory_order_relaxed);
}

kernel void hc_norm(constant HcShape &s [[buffer(0)]],
                    device float *streams [[buffer(1)]],
                    device const float *weights [[buffer(2)]],
                    device const float *attention [[buffer(3)]],
                    device const float *logits [[buffer(4)]],
                    device float *normalized [[buffer(5)]],
                    device atomic_uint *invalid [[buffer(6)]],
                    device const uint *stop [[buffer(7)]],
                    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                    uint tid [[thread_index_in_threadgroup]], uint size [[threads_per_threadgroup]]) {
    threadgroup float tile[2048], partials[16], inv;
    uint row = group / 4;
    uint start = group * s.width;
    bool inject = s.inject && !*stop;
    float scale = inject ? 2.0f * logistic(logits[group] * 0.25f) : 0.0f;
    // Fast parallel 16-SIMD reduction for wide Qwen4 streams (width == 2048);
    // keeps exact 32-lane order on smaller test fixtures.
    if (s.width == 2048 && size == 512) {
        float vals[4];
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4; ++k) {
            uint i = tid + k * 512;
            float x = streams[start + i];
            if (inject) {
                x += scale * attention[row * 2048 + i];
                streams[start + i] = x;
            }
            vals[k] = x;
            sum += x * x;
        }
        sum = simd_sum(sum);
        if (lane == 0) partials[tid / 32] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32) {
            float squares = simd_sum(lane < 16 ? partials[lane] : 0.0f);
            if (tid == 0) {
                if (!isfinite(squares)) atomic_fetch_or_explicit(invalid, 1u << row, memory_order_relaxed);
                inv = 1.0f / sqrt(squares / 2048.0f + s.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_v = inv;
        bool bad = false;
        uint wbase = (group % 4) * 2048;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4; ++k) {
            uint i = tid + k * 512;
            float x = vals[k] * inv_v * (1.0f + weights[wbase + i]);
            bad |= !isfinite(x);
            normalized[start + i] = x;
        }
        if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u << row, memory_order_relaxed);
        return;
    }
    float sum = 0;
    for (uint i = tid; i < s.width; i += size) {
        float x = streams[start + i];
        if (inject) {
            x += scale * attention[row * s.width + i];
            streams[start + i] = x;
        }
        if (size > 32) tile[i] = x;
        else sum += x * x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        // Parallelize the loads and stores, but keep the same 32-lane sum
        // and column order as the single-SIMD fallback for wide streams.
        if (size > 32) {
            #pragma clang loop unroll_count(8)
            for (uint i = lane; i < s.width; i += 32) sum += tile[i] * tile[i];
        }
        float squares = simd_sum(sum);
        if (tid == 0) {
            if (!isfinite(squares)) atomic_fetch_or_explicit(invalid, 1u << row, memory_order_relaxed);
            inv = 1.0f / sqrt(squares / float(s.width) + s.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool bad = false;
    for (uint i = tid; i < s.width; i += size) {
        float value = size > 32 ? tile[i] : streams[start + i];
        float x = value * inv * (1.0f + weights[(group % 4) * s.width + i]);
        bad |= !isfinite(x);
        normalized[start + i] = x;
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u << row, memory_order_relaxed);
}

inline float mix_streams(device const float *normalized, device const float *logits,
                         device atomic_uint *invalid, uint width, uint local_row, uint err_row,
                         uint col, thread const float *up) {
    float sum = 0;
    bool bad = false;
    for (uint j = 0; j < 4; ++j) {
        uint stream = local_row * 4 + j;
        bad |= !isfinite(up[j]) || !isfinite(logits[stream]);
        sum += normalized[stream * width + col] * logistic(up[j]) * 0.25f;
    }
    if (bad || !isfinite(sum)) atomic_fetch_or_explicit(invalid, 1u << err_row, memory_order_relaxed);
    return sum;
}

// Up-project all 4 streams (cols == 256, sequential uint4) and fuse mix_streams
// across N = 1..=8 inputs: dequant-once per stream (only 8 live weight floats,
// zero register spills, 100% coalesced float4 X loads, zero intermediate DRAM).
template <uint N>
inline void hc_up_mix_impl(device const float *x, device const uint *words, device float *mixed,
                           uint base_row, device const ushort *scales, device const ushort *biases,
                           device const float *normalized, device const float *logits,
                           device atomic_uint *invalid, uint width, uint col, uint lane) {
    uint lg = lane >> 3;
    ulong wstride = ulong(width) * 32u;
    ulong pstride = ulong(width) * 4u;
    device const uint *w0 = words + ulong(col) * 32u;
    device const ushort *sc0 = scales + ulong(col) * 4u;
    device const ushort *bi0 = biases + ulong(col) * 4u;
    uint pw[4] = { w0[lane], w0[wstride + lane], w0[2u * wstride + lane], w0[3u * wstride + lane] };
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float my_up[4];
    if constexpr (N >= 6) {
        float s0 = unpack_bf16_1(sc0[lg]), b0 = unpack_bf16_1(bi0[lg]);
        float s1 = unpack_bf16_1(sc0[pstride + lg]), b1 = unpack_bf16_1(bi0[pstride + lg]);
        float s2 = unpack_bf16_1(sc0[2u * pstride + lg]), b2 = unpack_bf16_1(bi0[2u * pstride + lg]);
        float s3 = unpack_bf16_1(sc0[3u * pstride + lg]), b3 = unpack_bf16_1(bi0[3u * pstride + lg]);
        uint p0 = pw[0], p1 = pw[1], p2 = pw[2], p3 = pw[3];
        float4 w0a = fma(float4(p0 & 15u, (p0 >> 4) & 15u, (p0 >> 8) & 15u, (p0 >> 12) & 15u), s0, b0);
        float4 w0b = fma(float4((p0 >> 16) & 15u, (p0 >> 20) & 15u, (p0 >> 24) & 15u, p0 >> 28), s0, b0);
        float4 w1a = fma(float4(p1 & 15u, (p1 >> 4) & 15u, (p1 >> 8) & 15u, (p1 >> 12) & 15u), s1, b1);
        float4 w1b = fma(float4((p1 >> 16) & 15u, (p1 >> 20) & 15u, (p1 >> 24) & 15u, p1 >> 28), s1, b1);
        float4 w2a = fma(float4(p2 & 15u, (p2 >> 4) & 15u, (p2 >> 8) & 15u, (p2 >> 12) & 15u), s2, b2);
        float4 w2b = fma(float4((p2 >> 16) & 15u, (p2 >> 20) & 15u, (p2 >> 24) & 15u, p2 >> 28), s2, b2);
        float4 w3a = fma(float4(p3 & 15u, (p3 >> 4) & 15u, (p3 >> 8) & 15u, (p3 >> 12) & 15u), s3, b3);
        float4 w3b = fma(float4((p3 >> 16) & 15u, (p3 >> 20) & 15u, (p3 >> 24) & 15u, p3 >> 28), s3, b3);
        #pragma clang loop unroll(full)
        for (uint t = 0; t < N; ++t) {
            float4 xa = x4[ulong(t) * 64u + lane * 2u];
            float4 xb = x4[ulong(t) * 64u + lane * 2u + 1u];
            float u0 = simd_sum(dot(w0a, xa) + dot(w0b, xb));
            float u1 = simd_sum(dot(w1a, xa) + dot(w1b, xb));
            float u2 = simd_sum(dot(w2a, xa) + dot(w2b, xb));
            float u3 = simd_sum(dot(w3a, xa) + dot(w3b, xb));
            if (lane == t) { my_up[0] = u0; my_up[1] = u1; my_up[2] = u2; my_up[3] = u3; }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint st = 0; st < 4; ++st) {
            uint pk = pw[st];
            float sc = unpack_bf16_1(sc0[st * pstride + lg]);
            float bi = unpack_bf16_1(bi0[st * pstride + lg]);
            float4 wa = fma(float4(pk & 15u, (pk >> 4) & 15u, (pk >> 8) & 15u, (pk >> 12) & 15u), sc, bi);
            float4 wb = fma(float4((pk >> 16) & 15u, (pk >> 20) & 15u, (pk >> 24) & 15u, pk >> 28), sc, bi);
            #pragma clang loop unroll(full)
            for (uint t = 0; t < N; ++t) {
                float4 xa = x4[ulong(t) * 64u + lane * 2u];
                float4 xb = x4[ulong(t) * 64u + lane * 2u + 1u];
                float u = simd_sum(dot(wa, xa) + dot(wb, xb));
                if (lane == t) my_up[st] = u;
            }
        }
    }
    if (lane < N) {
        mixed[ulong(lane) * width + col] = mix_streams(normalized, logits, invalid, width, lane, base_row + lane, col, my_up);
    }
}

kernel void hc_up_mix(device const float *x [[buffer(0)]], device const uint *words [[buffer(1)]],
                      device float *mixed [[buffer(2)]], constant uint2 &params [[buffer(3)]],
                      device const ushort *scales [[buffer(4)]], device const ushort *biases [[buffer(5)]],
                      device const float *normalized [[buffer(6)]], device const float *logits [[buffer(7)]],
                      device atomic_uint *invalid [[buffer(8)]], uint i [[thread_position_in_grid]],
                      uint threads [[threads_per_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint width = threads / 32, col = i / 32, base_row = params.y;
    if (PairTile == 8) hc_up_mix_impl<8>(x, words, mixed, base_row, scales, biases, normalized, logits, invalid, width, col, lane);
    else if (PairTile == 7) hc_up_mix_impl<7>(x, words, mixed, base_row, scales, biases, normalized, logits, invalid, width, col, lane);
    else if (PairTile == 6) hc_up_mix_impl<6>(x, words, mixed, base_row, scales, biases, normalized, logits, invalid, width, col, lane);
    else if (PairTile == 5) hc_up_mix_impl<5>(x, words, mixed, base_row, scales, biases, normalized, logits, invalid, width, col, lane);
    else if (PairTile == 4) hc_up_mix_impl<4>(x, words, mixed, base_row, scales, biases, normalized, logits, invalid, width, col, lane);
    else if (PairTile == 3) hc_up_mix_impl<3>(x, words, mixed, base_row, scales, biases, normalized, logits, invalid, width, col, lane);
    else if (PairTile == 2) hc_up_mix_impl<2>(x, words, mixed, base_row, scales, biases, normalized, logits, invalid, width, col, lane);
    else hc_up_mix_impl<1>(x, words, mixed, base_row, scales, biases, normalized, logits, invalid, width, col, lane);
}

kernel void hc_mix(constant uint &width [[buffer(0)]],
                   device const float *normalized [[buffer(1)]],
                   device const float *up [[buffer(2)]],
                   device const float *logits [[buffer(3)]],
                   device float *mixed [[buffer(4)]],
                   device atomic_uint *invalid [[buffer(5)]],
                   uint i [[thread_position_in_grid]]) {
    uint row = i / width, col = i % width;
    float values[4];
    for (uint j = 0; j < 4; ++j) values[j] = up[(row * 4 + j) * width + col];
    mixed[i] = mix_streams(normalized, logits, invalid, width, row, row, col, values);
}

// GPU-resident Qwen4 Per-Layer Embedding (PLE) gate + norm + dilated causal conv.
struct PleShape {
    uint width, kernel_size, dilation, ring_cap, base_pos, span, first;
    float eps;
};

kernel void ple_gate_norm(constant PleShape &s [[buffer(0)]],
                          device const float *streams [[buffer(1)]],
                          device float *key_gated [[buffer(2)]],
                          device const float *value [[buffer(3)]],
                          device const float *norm_key [[buffer(4)]],
                          device const float *norm_query [[buffer(5)]],
                          device const float *norm_conv [[buffer(6)]],
                          device float *ring [[buffer(7)]],
                          device atomic_uint *invalid [[buffer(8)]],
                          device const uint *stop [[buffer(9)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint t = group / 4;
    uint stream = group % 4;
    uint row = s.first + t;
    ulong channels = ulong(s.width) * 4;
    ulong row_off = ulong(row) * channels + ulong(stream) * s.width;
    ulong w_off = ulong(stream) * s.width;
    ulong v_off = ulong(row) * s.width;

    float sum_k = 0.0f, sum_q = 0.0f;
    for (uint i = lane; i < s.width; i += 32) {
        float kv = key_gated[row_off + i];
        float qv = streams[row_off + i];
        sum_k += kv * kv;
        sum_q += qv * qv;
    }
    float sk = simd_sum(sum_k), sq = simd_sum(sum_q);
    bool bad = !isfinite(sk) || !isfinite(sq);
    float inv_k = 1.0f / sqrt(sk / float(s.width) + s.eps);
    float inv_q = 1.0f / sqrt(sq / float(s.width) + s.eps);

    float dot = 0.0f;
    for (uint i = lane; i < s.width; i += 32) {
        float kn = key_gated[row_off + i] * inv_k * (1.0f + norm_key[w_off + i]);
        float qn = streams[row_off + i] * inv_q * (1.0f + norm_query[w_off + i]);
        dot += kn * qn;
    }
    float dsum = simd_sum(dot) / sqrt(float(s.width));
    float score = (dsum == 0.0f) ? 0.0f : copysign(sqrt(max(fabs(dsum), 1e-6f)), dsum);
    float scale = logistic(score);
    bad |= !isfinite(scale);

    float sum_g = 0.0f;
    for (uint i = lane; i < s.width; i += 32) {
        float g = value[v_off + i] * scale;
        key_gated[row_off + i] = g;
        sum_g += g * g;
    }
    float sg = simd_sum(sum_g);
    bad |= !isfinite(sg);
    float inv_g = 1.0f / sqrt(sg / float(s.width) + s.eps);

    uint slot = (s.base_pos + t) % s.ring_cap;
    ulong ring_off = ulong(slot) * channels + ulong(stream) * s.width;
    for (uint i = lane; i < s.width; i += 32) {
        float c = key_gated[row_off + i] * inv_g * (1.0f + norm_conv[w_off + i]);
        bad |= !isfinite(c);
        ring[ring_off + i] = c;
    }
    if (simd_any(bad) && lane == 0) {
        atomic_fetch_or_explicit(invalid, 1u << row, memory_order_relaxed);
    }
}

kernel void ple_conv_add(constant PleShape &s [[buffer(0)]],
                         device float *streams [[buffer(1)]],
                         device const float *gated [[buffer(2)]],
                         device const float *ring [[buffer(3)]],
                         device const float *conv_w [[buffer(4)]],
                         device atomic_uint *invalid [[buffer(5)]],
                         device const uint *stop [[buffer(6)]],
                         uint ch [[thread_position_in_grid]]) {
    if (*stop) return;
    uint channels = 4 * s.width;
    if (ch >= channels) return;
    for (uint t = 0; t < s.span; ++t) {
        int cur = int(s.base_pos + t);
        float sum = 0.0f;
        for (uint j = 0; j < s.kernel_size; ++j) {
            int src = cur - int((s.kernel_size - 1 - j) * s.dilation);
            if (src >= 0) {
                uint slot = uint(src) % s.ring_cap;
                sum += ring[ulong(slot) * channels + ch] * conv_w[ulong(ch) * s.kernel_size + j];
            }
        }
        float local = sum * logistic(sum);
        ulong off = ulong(s.first + t) * channels + ch;
        float out = streams[off] + gated[off] + local;
        if (!isfinite(out)) atomic_fetch_or_explicit(invalid, 1u << (s.first + t), memory_order_relaxed);
        streams[off] = out;
    }
}
