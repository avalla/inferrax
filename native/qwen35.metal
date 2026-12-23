// Modular GPU-resident dense Qwen3.5 / Prism-Hadamard Metal 4.1 kernels.
// Included after mistral5.metal; reuses AttentionShape, AttentionWindow,
// delta_all_head_1, delta_conv_prepare, delta_update_gate, gqa_prepare,
// gqa_flash, m5_dot_q2_16, m5_greedy_tiles, and unpack_bf16_1.

struct Q35NormShape {
    uint width, count, w_off, sign_off;
    uint flags, pad; // flags bit 0: add resid to x; bit 1: hadamard -> h_rot
    float eps, offset;
};

struct Q35HadamardShape {
    uint width, count, sign_off, pad;
};

struct Q35ProjShape {
    uint cols, rows, count, fmt; // fmt: 0=F32 dense, 1=F16 params, 2=BF16 params
};

inline float q35_unpack_param(ushort u, uint fmt) {
    return (fmt == 1u) ? float(as_type<half>(u)) : unpack_bf16_1(u);
}

// Fused optional residual add (x += resid) + RMSNorm (h = rms_norm(x, w + offset)).
// Grid: (count, 1, 1), TG: (256, 1, 1).
kernel void q35_add_rms_norm(constant Q35NormShape &s [[buffer(0)]],
                             device float *x [[buffer(1)]],
                             device const float *resid [[buffer(2)]],
                             device const float *aux [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             device atomic_uint *invalid [[buffer(5)]],
                             uint token [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    if (token >= s.count) return;
    threadgroup float partials[8], inv;
    uint w4 = s.width >> 2;
    ulong row_off4 = ulong(token) * w4;
    device float4 *x4 = reinterpret_cast<device float4 *>(x) + row_off4;
    device const float4 *r4 = reinterpret_cast<device const float4 *>(resid) + row_off4;
    device const float4 *w4_ptr = reinterpret_cast<device const float4 *>(aux + s.w_off);
    device float4 *o4 = reinterpret_cast<device float4 *>(out) + row_off4;
    bool do_add = (s.flags & 1u) != 0u;

    float sum_sq = 0.0f;
    for (uint i = tid; i < w4; i += 256u) {
        float4 v = x4[i];
        if (do_add) {
            v += r4[i];
            x4[i] = v;
        }
        sum_sq += dot(v, v);
    }
    float sg_sum = simd_sum(sum_sq);
    if (lane == 0u) partials[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0u) {
            if (!isfinite(tot)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
            inv = rsqrt(tot / float(s.width) + s.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float iv = inv;
    float off = s.offset;
    bool bad = false;
    for (uint i = tid; i < w4; i += 256u) {
        float4 y = x4[i] * iv * (w4_ptr[i] + float4(off));
        bad |= !isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w);
        o4[i] = y;
    }
    if (simd_any(bad) && lane == 0u) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
}

// Single-token fused (x += resid) + RMSNorm -> h_out + Prism Hadamard -> h_rot in ONE launch!
// Eliminates 256 kernel launches & 256 full-GPU barriers per decode token across 64 layers.
template <uint BLOCK>
inline void q35_add_norm_hadamard_1_impl(constant Q35NormShape &s,
                                         device float *x,
                                         device const float *resid,
                                         device const float *aux,
                                         device const float *signs,
                                         device float *h_out,
                                         device float *h_rot,
                                         device atomic_uint *invalid,
                                         threadgroup float4 *tg,
                                         threadgroup float *partials,
                                         threadgroup float &inv,
                                         uint tid, uint lane, uint sg) {
    constexpr uint T = BLOCK >> 2;
    constexpr uint NSG = BLOCK >> 7;
    uint w4 = s.width >> 2;
    device float4 *x4 = reinterpret_cast<device float4 *>(x);
    device const float4 *r4 = reinterpret_cast<device const float4 *>(resid);
    device const float4 *w4_ptr = reinterpret_cast<device const float4 *>(aux + s.w_off);
    device const float4 *sgn4 = reinterpret_cast<device const float4 *>(signs + s.sign_off);
    device float4 *ho4 = reinterpret_cast<device float4 *>(h_out);
    device float4 *hr4 = reinterpret_cast<device float4 *>(h_rot);
    bool do_add = (s.flags & 1u) != 0u;

    float sum_sq = 0.0f;
    for (uint i = tid; i < w4; i += T) {
        float4 v = x4[i];
        if (do_add) {
            v += r4[i];
            x4[i] = v;
        }
        sum_sq += dot(v, v);
    }
    float sg_sum = simd_sum(sum_sq);
    if (lane == 0u) partials[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < NSG ? partials[lane] : 0.0f);
        if (lane == 0u) {
            if (!isfinite(tot)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
            inv = rsqrt(tot / float(s.width) + s.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float iv = inv;
    float off = s.offset;
    float hscale = rsqrt(float(BLOCK));
    bool bad = false;
    uint nblk = s.width / BLOCK;
    for (uint blk = 0u; blk < nblk; ++blk) {
        uint off4 = blk * T + tid;
        float4 h = x4[off4] * iv * (w4_ptr[off4] + float4(off));
        bad |= !isfinite(h.x) || !isfinite(h.y) || !isfinite(h.z) || !isfinite(h.w);
        ho4[off4] = h;
        float4 v = h * sgn4[off4];
        float a0 = v.x + v.y, a1 = v.x - v.y;
        float a2 = v.z + v.w, a3 = v.z - v.w;
        v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
        #pragma clang loop unroll(full)
        for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
            float4 p = simd_shuffle_xor(v, ushort(mask));
            v = ((lane & mask) != 0u) ? (p - v) : (v + p);
        }
        #pragma clang loop unroll(full)
        for (uint sg_mask = 1u; sg_mask < NSG; sg_mask <<= 1u) {
            tg[tid] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float4 p = tg[(sg ^ sg_mask) * 32u + lane];
            v = ((sg & sg_mask) != 0u) ? (p - v) : (v + p);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        hr4[off4] = v * hscale;
    }
    if (simd_any(bad) && lane == 0u) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
}

kernel void q35_add_norm_hadamard_512(constant Q35NormShape &s [[buffer(0)]],
                                      device float *x [[buffer(1)]],
                                      device const float *resid [[buffer(2)]],
                                      device const float *aux [[buffer(3)]],
                                      device const float *signs [[buffer(4)]],
                                      device float *h_out [[buffer(5)]],
                                      device float *h_rot [[buffer(6)]],
                                      device atomic_uint *invalid [[buffer(7)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[128];
    threadgroup float partials[16], inv;
    q35_add_norm_hadamard_1_impl<512>(s, x, resid, aux, signs, h_out, h_rot, invalid, tg, partials, inv, tid, lane, sg);
}

kernel void q35_add_norm_hadamard_1024(constant Q35NormShape &s [[buffer(0)]],
                                       device float *x [[buffer(1)]],
                                       device const float *resid [[buffer(2)]],
                                       device const float *aux [[buffer(3)]],
                                       device const float *signs [[buffer(4)]],
                                       device float *h_out [[buffer(5)]],
                                       device float *h_rot [[buffer(6)]],
                                       device atomic_uint *invalid [[buffer(7)]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[256];
    threadgroup float partials[16], inv;
    q35_add_norm_hadamard_1_impl<1024>(s, x, resid, aux, signs, h_out, h_rot, invalid, tg, partials, inv, tid, lane, sg);
}

kernel void q35_add_norm_hadamard_2048(constant Q35NormShape &s [[buffer(0)]],
                                       device float *x [[buffer(1)]],
                                       device const float *resid [[buffer(2)]],
                                       device const float *aux [[buffer(3)]],
                                       device const float *signs [[buffer(4)]],
                                       device float *h_out [[buffer(5)]],
                                       device float *h_rot [[buffer(6)]],
                                       device atomic_uint *invalid [[buffer(7)]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[512];
    threadgroup float partials[16], inv;
    q35_add_norm_hadamard_1_impl<2048>(s, x, resid, aux, signs, h_out, h_rot, invalid, tg, partials, inv, tid, lane, sg);
}

// Vectorized residual add: x[i] += y[i] (float4).
kernel void q35_add_residual(device float4 *x [[buffer(0)]],
                             device const float4 *y [[buffer(1)]],
                             constant uint &n4 [[buffer(2)]],
                             device atomic_uint *invalid [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= n4) return;
    float4 v = x[i] + y[i];
    if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) {
        atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    }
    x[i] = v;
}

// Vectorized SwiGLU activation in-place: gate[i] = silu(gate[i]) * up[i] (for NAX prefill).
kernel void q35_swiglu_vec(device float4 *gate [[buffer(0)]],
                           device const float4 *up [[buffer(1)]],
                           constant uint &n4 [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= n4) return;
    float4 g = gate[i];
    float4 u = up[i];
    float4 s = float4(g.x * logistic(g.x), g.y * logistic(g.y),
                      g.z * logistic(g.z), g.w * logistic(g.w));
    gate[i] = s * u;
}

// Signed normalized Sylvester Walsh-Hadamard transform (forward) on GPU!
// Matches src/prism.rs::signed_hadamard bit-for-bit in <1.5 us:
//   - Strides 1, 2 in registers (0 barriers)
//   - Strides 4, 8, 16, 32, 64 via simd_shuffle_xor (0 barriers)
//   - Strides 128..BLOCK/2 via TG SRAM (only log2(BLOCK/128) barriers!)
template <uint BLOCK, bool OUT_HALF>
inline void q35_hadamard_impl(constant Q35HadamardShape &s,
                              device const float *src,
                              device const float *signs,
                              device float *dst_f,
                              device half *dst_h,
                              threadgroup float4 *tg,
                              uint2 gid, uint tid, uint lane, uint sg) {
    uint b4 = BLOCK >> 2;
    uint w4 = s.width >> 2;
    uint tok = gid.y;
    uint blk = gid.x;
    if (tok >= s.count) return;
    uint off4 = blk * b4 + tid;
    device const float4 *src4 = reinterpret_cast<device const float4 *>(src) + ulong(tok) * w4;
    device const float4 *sgn4 = reinterpret_cast<device const float4 *>(signs + s.sign_off);

    float4 v = src4[off4] * sgn4[off4];
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma clang loop unroll(full)
    for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        float4 p = simd_shuffle_xor(v, ushort(mask));
        v = ((lane & mask) != 0u) ? (p - v) : (v + p);
    }
    constexpr uint NSG = BLOCK >> 7;
    #pragma clang loop unroll(full)
    for (uint sg_mask = 1u; sg_mask < NSG; sg_mask <<= 1u) {
        tg[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 p = tg[(sg ^ sg_mask) * 32u + lane];
        v = ((sg & sg_mask) != 0u) ? (p - v) : (v + p);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float4 out = v * rsqrt(float(BLOCK));
    if (OUT_HALF) {
        device half4 *dh4 = reinterpret_cast<device half4 *>(dst_h) + ulong(tok) * w4;
        dh4[off4] = half4(out);
    } else {
        device float4 *df4 = reinterpret_cast<device float4 *>(dst_f) + ulong(tok) * w4;
        df4[off4] = out;
    }
}

kernel void q35_hadamard_512(constant Q35HadamardShape &s [[buffer(0)]],
                             device const float *src [[buffer(1)]],
                             device const float *signs [[buffer(2)]],
                             device float *dst [[buffer(3)]],
                             uint2 gid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[128];
    q35_hadamard_impl<512, false>(s, src, signs, dst, nullptr, tg, gid, tid, lane, sg);
}

kernel void q35_hadamard_1024(constant Q35HadamardShape &s [[buffer(0)]],
                              device const float *src [[buffer(1)]],
                              device const float *signs [[buffer(2)]],
                              device float *dst [[buffer(3)]],
                              uint2 gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[256];
    q35_hadamard_impl<1024, false>(s, src, signs, dst, nullptr, tg, gid, tid, lane, sg);
}

kernel void q35_hadamard_2048(constant Q35HadamardShape &s [[buffer(0)]],
                              device const float *src [[buffer(1)]],
                              device const float *signs [[buffer(2)]],
                              device float *dst [[buffer(3)]],
                              uint2 gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[512];
    q35_hadamard_impl<2048, false>(s, src, signs, dst, nullptr, tg, gid, tid, lane, sg);
}

kernel void q35_hadamard_512_h(constant Q35HadamardShape &s [[buffer(0)]],
                               device const float *src [[buffer(1)]],
                               device const float *signs [[buffer(2)]],
                               device half *dst_h [[buffer(3)]],
                               uint2 gid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[128];
    q35_hadamard_impl<512, true>(s, src, signs, nullptr, dst_h, tg, gid, tid, lane, sg);
}

kernel void q35_hadamard_1024_h(constant Q35HadamardShape &s [[buffer(0)]],
                                device const float *src [[buffer(1)]],
                                device const float *signs [[buffer(2)]],
                                device half *dst_h [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[256];
    q35_hadamard_impl<1024, true>(s, src, signs, nullptr, dst_h, tg, gid, tid, lane, sg);
}

kernel void q35_hadamard_2048_h(constant Q35HadamardShape &s [[buffer(0)]],
                                device const float *src [[buffer(1)]],
                                device const float *signs [[buffer(2)]],
                                device half *dst_h [[buffer(3)]],
                                uint2 gid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 tg[512];
    q35_hadamard_impl<2048, true>(s, src, signs, nullptr, dst_h, tg, gid, tid, lane, sg);
}

// ---------------------------------------------------------------------------
// Coalesced 2-bit Group-128 Affine GEMV/GEMM (F16 or BF16 scales/biases)
// 1 SIMD computes 4 rows x N tokens (N = 1..4), stepping 1024 weights/iter.
// Each lane reads uint2 (32 weights) entirely inside ONE group of 128!
// ---------------------------------------------------------------------------

template <uint N>
inline void q35_q2_g128_quads_run(device const float *x, device const uint *w,
                                  device const ushort *scales, device const ushort *biases,
                                  device float *y, constant Q35ProjShape &s, uint row, uint lane) {
    uint cols4 = s.cols >> 2;
    ulong w64_stride = s.cols >> 5;
    ulong p_stride = s.cols >> 7;
    auto w64 = reinterpret_cast<device const uint2 *>(w);
    auto w0 = w64 + ulong(row) * w64_stride;
    auto w1 = w0 + w64_stride;
    auto w2 = w1 + w64_stride;
    auto w3 = w2 + w64_stride;
    auto sr0 = scales + ulong(row) * p_stride;
    auto br0 = biases + ulong(row) * p_stride;
    auto x4 = reinterpret_cast<device const float4 *>(x);
    uint lg = lane >> 2;
    uint fmt = s.fmt;

    float sum[N][4] = {};
    for (uint col = 0u; col < s.cols; col += 1024u) {
        uint wi = (col >> 5) + lane;
        uint gi = (col >> 7) + lg;
        uint2 p0 = w0[wi], p1 = w1[wi], p2 = w2[wi], p3 = w3[wi];
        float sc0 = q35_unpack_param(sr0[gi], fmt);
        float bi0 = q35_unpack_param(br0[gi], fmt);
        float sc1 = q35_unpack_param(sr0[p_stride + gi], fmt);
        float bi1 = q35_unpack_param(br0[p_stride + gi], fmt);
        float sc2 = q35_unpack_param(sr0[2u * p_stride + gi], fmt);
        float bi2 = q35_unpack_param(br0[2u * p_stride + gi], fmt);
        float sc3 = q35_unpack_param(sr0[3u * p_stride + gi], fmt);
        float bi3 = q35_unpack_param(br0[3u * p_stride + gi], fmt);

        uint xoff4 = (col >> 2) + lane * 8u;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < N; ++m) {
            device const float4 *xm = x4 + ulong(m) * cols4 + xoff4;
            float4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
            float4 x4v = xm[4], x5 = xm[5], x6 = xm[6], x7 = xm[7];
            float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w))
                     + ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w))
                     + ((x4v.x + x4v.y) + (x4v.z + x4v.w)) + ((x5.x + x5.y) + (x5.z + x5.w))
                     + ((x6.x + x6.y) + (x6.z + x6.w)) + ((x7.x + x7.y) + (x7.z + x7.w));
            float d0 = m5_dot_q2_16(p0.x, x0, x1, x2, x3) + m5_dot_q2_16(p0.y, x4v, x5, x6, x7);
            float d1 = m5_dot_q2_16(p1.x, x0, x1, x2, x3) + m5_dot_q2_16(p1.y, x4v, x5, x6, x7);
            float d2 = m5_dot_q2_16(p2.x, x0, x1, x2, x3) + m5_dot_q2_16(p2.y, x4v, x5, x6, x7);
            float d3 = m5_dot_q2_16(p3.x, x0, x1, x2, x3) + m5_dot_q2_16(p3.y, x4v, x5, x6, x7);
            sum[m][0] = fma(d0, sc0, fma(sx, bi0, sum[m][0]));
            sum[m][1] = fma(d1, sc1, fma(sx, bi1, sum[m][1]));
            sum[m][2] = fma(d2, sc2, fma(sx, bi2, sum[m][2]));
            sum[m][3] = fma(d3, sc3, fma(sx, bi3, sum[m][3]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        sum[m][0] = simd_sum(sum[m][0]);
        sum[m][1] = simd_sum(sum[m][1]);
        sum[m][2] = simd_sum(sum[m][2]);
        sum[m][3] = simd_sum(sum[m][3]);
    }
    if (lane == 0u) {
        for (uint m = 0; m < N; ++m) {
            device float *dst = y + ulong(m) * s.rows + row;
            dst[0] = sum[m][0];
            dst[1] = sum[m][1];
            dst[2] = sum[m][2];
            dst[3] = sum[m][3];
        }
    }
}

kernel void q35_q2_g128_quads(device const float *x [[buffer(0)]],
                              device const uint *w [[buffer(1)]],
                              device const ushort *scales [[buffer(2)]],
                              device const ushort *biases [[buffer(3)]],
                              device float *y [[buffer(4)]],
                              constant Q35ProjShape &s [[buffer(5)]],
                              uint3 pos [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32u) * 4u;
    if (row >= s.rows) return;
    uint first = pos.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * s.rows;
    if (PairTile == 4) q35_q2_g128_quads_run<4>(x, w, scales, biases, y, s, row, lane);
    else if (PairTile == 3) q35_q2_g128_quads_run<3>(x, w, scales, biases, y, s, row, lane);
    else if (PairTile == 2) q35_q2_g128_quads_run<2>(x, w, scales, biases, y, s, row, lane);
    else q35_q2_g128_quads_run<1>(x, w, scales, biases, y, s, row, lane);
}

// Fused 2-bit g128 Gate + Up + SiLU*Up (1 SIMD computes 2 rows of gate & up together!).
template <uint N>
inline void q35_q2_g128_swiglu_run(device const float *x,
                                   device const uint *wg, device const ushort *sg, device const ushort *bg,
                                   device const uint *wu, device const ushort *su, device const ushort *bu,
                                   device float *y, constant Q35ProjShape &s, uint row, uint lane) {
    uint cols4 = s.cols >> 2;
    ulong w64_stride = s.cols >> 5;
    ulong p_stride = s.cols >> 7;
    auto wg64 = reinterpret_cast<device const uint2 *>(wg) + ulong(row) * w64_stride;
    auto wu64 = reinterpret_cast<device const uint2 *>(wu) + ulong(row) * w64_stride;
    auto sg0 = sg + ulong(row) * p_stride, bg0 = bg + ulong(row) * p_stride;
    auto su0 = su + ulong(row) * p_stride, bu0 = bu + ulong(row) * p_stride;
    auto x4 = reinterpret_cast<device const float4 *>(x);
    uint lg = lane >> 2;
    uint fmt = s.fmt;

    float gsum[N][2] = {};
    float usum[N][2] = {};
    for (uint col = 0u; col < s.cols; col += 1024u) {
        uint wi = (col >> 5) + lane;
        uint gi = (col >> 7) + lg;
        uint2 pg0 = wg64[wi], pg1 = wg64[w64_stride + wi];
        uint2 pu0 = wu64[wi], pu1 = wu64[w64_stride + wi];
        float gsc0 = q35_unpack_param(sg0[gi], fmt), gbi0 = q35_unpack_param(bg0[gi], fmt);
        float gsc1 = q35_unpack_param(sg0[p_stride + gi], fmt), gbi1 = q35_unpack_param(bg0[p_stride + gi], fmt);
        float usc0 = q35_unpack_param(su0[gi], fmt), ubi0 = q35_unpack_param(bu0[gi], fmt);
        float usc1 = q35_unpack_param(su0[p_stride + gi], fmt), ubi1 = q35_unpack_param(bu0[p_stride + gi], fmt);

        uint xoff4 = (col >> 2) + lane * 8u;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < N; ++m) {
            device const float4 *xm = x4 + ulong(m) * cols4 + xoff4;
            float4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
            float4 x4v = xm[4], x5 = xm[5], x6 = xm[6], x7 = xm[7];
            float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w))
                     + ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w))
                     + ((x4v.x + x4v.y) + (x4v.z + x4v.w)) + ((x5.x + x5.y) + (x5.z + x5.w))
                     + ((x6.x + x6.y) + (x6.z + x6.w)) + ((x7.x + x7.y) + (x7.z + x7.w));
            float dg0 = m5_dot_q2_16(pg0.x, x0, x1, x2, x3) + m5_dot_q2_16(pg0.y, x4v, x5, x6, x7);
            float dg1 = m5_dot_q2_16(pg1.x, x0, x1, x2, x3) + m5_dot_q2_16(pg1.y, x4v, x5, x6, x7);
            float du0 = m5_dot_q2_16(pu0.x, x0, x1, x2, x3) + m5_dot_q2_16(pu0.y, x4v, x5, x6, x7);
            float du1 = m5_dot_q2_16(pu1.x, x0, x1, x2, x3) + m5_dot_q2_16(pu1.y, x4v, x5, x6, x7);
            gsum[m][0] = fma(dg0, gsc0, fma(sx, gbi0, gsum[m][0]));
            gsum[m][1] = fma(dg1, gsc1, fma(sx, gbi1, gsum[m][1]));
            usum[m][0] = fma(du0, usc0, fma(sx, ubi0, usum[m][0]));
            usum[m][1] = fma(du1, usc1, fma(sx, ubi1, usum[m][1]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        float g0 = simd_sum(gsum[m][0]);
        float g1 = simd_sum(gsum[m][1]);
        float u0 = simd_sum(usum[m][0]);
        float u1 = simd_sum(usum[m][1]);
        if (lane == 0u) {
            device float *dst = y + ulong(m) * s.rows + row;
            dst[0] = (g0 * logistic(g0)) * u0;
            dst[1] = (g1 * logistic(g1)) * u1;
        }
    }
}

kernel void q35_q2_g128_swiglu(device const float *x [[buffer(0)]],
                               device const uint *wg [[buffer(1)]],
                               device const ushort *sg [[buffer(2)]],
                               device const ushort *bg [[buffer(3)]],
                               device const uint *wu [[buffer(4)]],
                               device const ushort *su [[buffer(5)]],
                               device const ushort *bu [[buffer(6)]],
                               device float *y [[buffer(7)]],
                               constant Q35ProjShape &s [[buffer(8)]],
                               uint3 pos [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32u) * 2u;
    if (row >= s.rows) return;
    uint first = pos.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * s.rows;
    if (PairTile == 4) q35_q2_g128_swiglu_run<4>(x, wg, sg, bg, wu, su, bu, y, s, row, lane);
    else if (PairTile == 3) q35_q2_g128_swiglu_run<3>(x, wg, sg, bg, wu, su, bu, y, s, row, lane);
    else if (PairTile == 2) q35_q2_g128_swiglu_run<2>(x, wg, sg, bg, wu, su, bu, y, s, row, lane);
    else q35_q2_g128_swiglu_run<1>(x, wg, sg, bg, wu, su, bu, y, s, row, lane);
}

// Fast 4-SIMD-per-row dense F32/F16/BF16 GEMV for narrow projections (in_proj_a, in_proj_b [48, 5120]).
template <uint N>
inline void q35_dense_k4_run(device const float *x, device const uchar *w,
                             device float *y, constant Q35ProjShape &s, uint row,
                             uint lane, uint sg, threadgroup float (*partials)[8]) {
    uint chunk4 = s.cols >> 4; // cols % 512 == 0 -> chunk4 % 32 == 0
    uint start4 = sg * chunk4;
    uint cols4 = s.cols >> 2;
    auto x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N] = {};
    if (s.fmt == 0u) {
        auto w4 = reinterpret_cast<device const float4 *>(w) + ulong(row) * cols4;
        for (uint c4 = start4 + lane; c4 < start4 + chunk4; c4 += 32u) {
            float4 wv = w4[c4];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < N; ++m) sum[m] += dot(wv, x4[ulong(m) * cols4 + c4]);
        }
    } else if (s.fmt == 1u) {
        auto w4 = reinterpret_cast<device const half4 *>(w) + ulong(row) * cols4;
        for (uint c4 = start4 + lane; c4 < start4 + chunk4; c4 += 32u) {
            float4 wv = float4(w4[c4]);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < N; ++m) sum[m] += dot(wv, x4[ulong(m) * cols4 + c4]);
        }
    } else {
        auto w4 = reinterpret_cast<device const ushort4 *>(w) + ulong(row) * cols4;
        for (uint c4 = start4 + lane; c4 < start4 + chunk4; c4 += 32u) {
            ushort4 bv = w4[c4];
#if __METAL_VERSION__ >= 310
            float4 wv = float4(as_type<bfloat4>(bv));
#else
            float4 wv = float4(unpack_bf16_1(bv.x), unpack_bf16_1(bv.y),
                               unpack_bf16_1(bv.z), unpack_bf16_1(bv.w));
#endif
            #pragma clang loop unroll(full)
            for (uint m = 0; m < N; ++m) sum[m] += dot(wv, x4[ulong(m) * cols4 + c4]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        float sg_val = simd_sum(sum[m]);
        if (lane == 0u) partials[sg][m] = sg_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < N) {
        y[ulong(lane) * s.rows + row] = (partials[0][lane] + partials[1][lane])
                                      + (partials[2][lane] + partials[3][lane]);
    }
}

kernel void q35_dense_k4(device const float *x [[buffer(0)]],
                         device const uchar *w [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant Q35ProjShape &s [[buffer(3)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][8];
    uint row = group.x;
    if (row >= s.rows) return;
    uint first = group.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * s.rows;
    if (PairTile == 8) q35_dense_k4_run<8>(x, w, y, s, row, lane, sg, partials);
    else if (PairTile == 7) q35_dense_k4_run<7>(x, w, y, s, row, lane, sg, partials);
    else if (PairTile == 6) q35_dense_k4_run<6>(x, w, y, s, row, lane, sg, partials);
    else if (PairTile == 5) q35_dense_k4_run<5>(x, w, y, s, row, lane, sg, partials);
    else if (PairTile == 4) q35_dense_k4_run<4>(x, w, y, s, row, lane, sg, partials);
    else if (PairTile == 3) q35_dense_k4_run<3>(x, w, y, s, row, lane, sg, partials);
    else if (PairTile == 2) q35_dense_k4_run<2>(x, w, y, s, row, lane, sg, partials);
    else q35_dense_k4_run<1>(x, w, y, s, row, lane, sg, partials);
}

#if __METAL_VERSION__ >= 310
// Double-buffered 64x64 2-bit group-128 affine tile loader into threadgroup half[64*64] (8 KB).
// 128 threads (NSG=4): each thread loads 2 rows x 1 uint word (16 2-bit weights!) + 1 scale/bias!
inline void q35_load_u2_g128_tile(device const uint *w_u2,
                                  device const ushort *scales,
                                  device const ushort *biases,
                                  threadgroup half *W_tg,
                                  int n0, int k, uint N, uint K, uint fmt, uint tid) {
    uint G = K >> 7;
    uint g = uint(k) >> 7;
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3u;  // 0..3 (16 elems = 1 uint word)
    uint w_col = (uint(k) >> 4) + chunk;
    uint w_stride = K >> 4;
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 32u;
        uint row_g = min(uint(n0) + r_local, N - 1u);
        ulong sb_idx = ulong(row_g) * G + g;
        half sc = (fmt == 1u) ? as_type<half>(scales[sb_idx]) : half(as_type<bfloat>(scales[sb_idx]));
        half bi = (fmt == 1u) ? as_type<half>(biases[sb_idx]) : half(as_type<bfloat>(biases[sb_idx]));
        uint pk = w_u2[ulong(row_g) * w_stride + w_col];
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + chunk * 16u);
        dst4[0] = half4(half(pk & 3u), half((pk >> 2) & 3u), half((pk >> 4) & 3u), half((pk >> 6) & 3u)) * sc + bi;
        dst4[1] = half4(half((pk >> 8) & 3u), half((pk >> 10) & 3u), half((pk >> 12) & 3u), half((pk >> 14) & 3u)) * sc + bi;
        dst4[2] = half4(half((pk >> 16) & 3u), half((pk >> 18) & 3u), half((pk >> 20) & 3u), half((pk >> 22) & 3u)) * sc + bi;
        dst4[3] = half4(half((pk >> 24) & 3u), half((pk >> 26) & 3u), half((pk >> 28) & 3u), half(pk >> 30)) * sc + bi;
    }
}

#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// Hardware Metal 4.1 Double-Buffered Hybrid TG-Dequant + FP16 NAX 2-bit g128 GEMM!
// BM=64, BN=64, BK=64, NSG=4 (128 threads), 16 KB double-buffered W_tg[2][64*64].
kernel void q35_q2_g128_nax(device half *x_h [[buffer(0)]],
                            device const uint *w_u2 [[buffer(1)]],
                            device const ushort *scales [[buffer(2)]],
                            device const ushort *biases [[buffer(3)]],
                            device float *y [[buffer(4)]],
                            constant Q35ProjShape &p [[buffer(5)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 4;
    threadgroup half W_tg[2][BN * BK];

    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.count) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    int K = int(p.cols);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[0], extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[1], extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    q35_load_u2_g128_tile(w_u2, scales, biases, W_tg[0], n0, 0, p.rows, p.cols, p.fmt, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        int next_k = k + BK;
        if (next_k < K) {
            q35_load_u2_g128_tile(w_u2, scales, biases, W_tg[buf ^ 1], n0, next_k, p.rows, p.cols, p.fmt, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        y + ulong(m0) * p.rows + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.rows)});
    acc.store(tY);
}

// Hardware Metal 4.1 Fused 2-bit g128 Gate + Up + SiLU*Up NAX GEMM!
// Reads x_h ONCE across both gate & up, computes SiLU(gate)*up in cooperative registers,
// eliminates mlp_u buffer (35 MB/layer -> 2.3 GB DRAM/512 tok!) and swiglu_vec dispatch!
kernel void q35_q2_g128_swiglu_nax(device half *x_h [[buffer(0)]],
                                   device const uint *wg [[buffer(1)]],
                                   device const ushort *sg [[buffer(2)]],
                                   device const ushort *bg [[buffer(3)]],
                                   device const uint *wu [[buffer(4)]],
                                   device const ushort *su [[buffer(5)]],
                                   device const ushort *bu [[buffer(6)]],
                                   device float *y [[buffer(7)]],
                                   constant Q35ProjShape &p [[buffer(8)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 4;
    threadgroup half W_g[BN * BK];
    threadgroup half W_u[BN * BK];

    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.count) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    int K = int(p.cols);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tWg = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_g, extents<int, BK, BN>());
    auto tWu = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_u, extents<int, BK, BN>());
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tWg), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tWu), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
    }

    q35_load_u2_g128_tile(wg, sg, bg, W_g, n0, 0, p.rows, p.cols, p.fmt, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        op.run(tA, tWg, acc_g);
        q35_load_u2_g128_tile(wu, su, bu, W_u, n0, k, p.rows, p.cols, p.fmt, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tWu, acc_u);
        int next_k = k + BK;
        if (next_k < K) {
            q35_load_u2_g128_tile(wg, sg, bg, W_g, n0, next_k, p.rows, p.cols, p.fmt, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            float gv = acc_g[i];
            acc_g[i] = (gv * logistic(gv)) * acc_u[i];
        }
    }
    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        y + ulong(m0) * p.rows + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.rows)});
    acc_g.store(tY);
}
#else
// Metal 3 (macOS 15 / Apple7-9) hardware simdgroup_matrix (8x8) 2-bit g128 GEMM & fused SwiGLU!
kernel void q35_q2_g128_nax(device half *x_h [[buffer(0)]],
                            device const uint *w_u2 [[buffer(1)]],
                            device const ushort *scales [[buffer(2)]],
                            device const ushort *biases [[buffer(3)]],
                            device float *y [[buffer(4)]],
                            constant Q35ProjShape &p [[buffer(5)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);

    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.rows) - n0);
    int m0 = int(tgid.y) * 64;
    int m_len = min(64, int(p.count) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    simdgroup_float8x8 acc[4][4];
    m3_zero_acc(acc);
    int K = int(p.cols);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile(x_h, A_tg, m0, m_len, k, p.cols, tid);
        q35_load_u2_g128_tile(w_u2, scales, biases, W_tg, n0, k, p.rows, p.cols, p.fmt, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    m3_store_f32_64x64(acc, reinterpret_cast<threadgroup float *>(smem), y, m0, m_len, n0, n_rem, p.rows, sg, tid);
}

kernel void q35_q2_g128_swiglu_nax(device half *x_h [[buffer(0)]],
                                   device const uint *wg [[buffer(1)]],
                                   device const ushort *sg_buf [[buffer(2)]],
                                   device const ushort *bg [[buffer(3)]],
                                   device const uint *wu [[buffer(4)]],
                                   device const ushort *su [[buffer(5)]],
                                   device const ushort *bu [[buffer(6)]],
                                   device float *y [[buffer(7)]],
                                   constant Q35ProjShape &p [[buffer(8)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint smem[4096];
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);

    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.rows) - n0);
    int m0 = int(tgid.y) * 64;
    int m_len = min(64, int(p.count) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    simdgroup_float8x8 acc_g[4][4], acc_u[4][4];
    m3_zero_acc(acc_g);
    m3_zero_acc(acc_u);
    int K = int(p.cols);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile(x_h, A_tg, m0, m_len, k, p.cols, tid);
        q35_load_u2_g128_tile(wg, sg_buf, bg, W_tg, n0, k, p.rows, p.cols, p.fmt, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc_g, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        q35_load_u2_g128_tile(wu, su, bu, W_tg, n0, k, p.rows, p.cols, p.fmt, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc_u, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    m3_store_swiglu_f32_64x64(acc_g, acc_u, smem, y, m0, m_len, n0, n_rem, p.rows, sg, tid);
}
#endif // __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
#endif // __METAL_VERSION__ >= 310
