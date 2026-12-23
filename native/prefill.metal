// Model-agnostic Metal 4.1 NAX batched prefill primitives for Apple Silicon.
// Included after linear.metal, attention.metal, hyper.metal, and resident_moe.metal.
// All kernels support arbitrary sequence batch M (1..2048+) with 1-bit error flags
// and zero per-token staging blowup.

struct PrefillGemmParams {
    uint m, rows, cols, mode; // mode: 0=F32, 1=F16, 2=BF16 (dense fallback)
};

struct PrefillMoeTile {
    uint expert_id, slot_start, len, pad;
};

struct PrefillMoeParams {
    uint width, hidden, num_tiles, k;
};

struct PrefillGqaParams {
    uint nk, heads, dk, span, pos, gate, rotary, pad;
    float eps, theta, offset;
    int rope_delta;
};

struct PrefillCastParams {
    uint m, cols, write_back, pad;
    float silu_scale;
};

// Convert X[M, K] FP32 -> X_h[M, K] FP16 and precompute exact group-64 sums
// X_sum[M, K/64] FP32 once so every downstream quantized NAX projection shares them.
// Optional silu_scale fuses `v = silu(v) * silu_scale` (for Qwen4 hyperconnection down->up).
kernel void prefill_f32_to_half_sum(device float *x [[buffer(0)]],
                                    device half *x_h [[buffer(1)]],
                                    device float *x_sum [[buffer(2)]],
                                    constant PrefillCastParams &p [[buffer(3)]],
                                    uint2 gid [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    uint g = gid.x;
    uint r = gid.y;
    uint K = p.cols;
    uint G = K >> 6;
    if (r >= p.m || g >= G) return;
    ulong base = ulong(r) * K + ulong(g) * 64u + ulong(lane) * 2u;
    float a = x[base];
    float b = x[base + 1u];
    if (p.silu_scale != 0.0f) {
        float xa = a * p.silu_scale;
        float xb = b * p.silu_scale;
        a = xa * logistic(xa);
        b = xb * logistic(xb);
        if (p.write_back) {
            x[base] = a;
            x[base + 1u] = b;
        }
    }
    x_h[base] = half(a);
    x_h[base + 1u] = half(b);
    float s = simd_sum(a + b);
    if (lane == 0) x_sum[ulong(r) * G + g] = s;
}

// Fast bulk FP32 -> FP16 copy (float4 -> half4) for GQA KV cache prefix hydration.
kernel void prefill_f32_to_half_bulk(device const float4 *src [[buffer(0)]],
                                     device half4 *dst [[buffer(1)]],
                                     constant uint &n4 [[buffer(2)]],
                                     uint i [[thread_position_in_grid]]) {
    if (i < n4) dst[i] = half4(src[i]);
}

// Gather x_h and x_sum into contiguous wave-slot order once per MoE wave so
// prefill_moe_gate_up_u4 reads device half directly via hardware NAX DMA at BM=64!
kernel void prefill_moe_gather_x(device const half4 *x_h [[buffer(0)]],
                                 device const float *x_sum [[buffer(1)]],
                                 device const uint *sorted_tok [[buffer(2)]],
                                 device half4 *out_h [[buffer(3)]],
                                 device float *out_sum [[buffer(4)]],
                                 constant uint2 &dims [[buffer(5)]], // (total_slots, width)
                                 uint slot [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    if (slot >= dims.x) return;
    uint tok = sorted_tok[slot];
    uint w4 = dims.y >> 2;
    uint G = dims.y >> 6;
    device const half4 *src_h = x_h + ulong(tok) * w4;
    device half4 *dst_h = out_h + ulong(slot) * w4;
    for (uint i = tid; i < w4; i += 256u) dst_h[i] = src_h[i];
    if (tid < G) out_sum[ulong(slot) * G + tid] = x_sum[ulong(tok) * G + tid];
}

#if __METAL_VERSION__ >= 310
inline half4 prefill_decode_u4_u16(ushort pk) {
    return half4(half(pk & 15u), half((pk >> 4) & 15u),
                 half((pk >> 8) & 15u), half((pk >> 12) & 15u));
}

// Double-buffered 64x64 4-bit group-64 affine tile loader into threadgroup half[64*64] (8 KB).
// 128 threads (NSG=4): each thread loads 2 rows x 16 elems = 32 elems via 2 vectorized ushort4 reads!
inline void prefill_load_u4_tile(device const uchar *w_u4,
                                 device const ushort *scales,
                                 device const ushort *biases,
                                 threadgroup half *W_tg,
                                 int n0, int k, uint N, uint K, uint tid) {
    uint G = K >> 6;
    uint g = uint(k) >> 6;
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3u;  // 0..3 (16 elems each)
    uint col_u16 = (uint(k) + chunk * 16u) >> 2;
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 32u;
        uint row_g = min(uint(n0) + r_local, N - 1u);
        device const ushort *w_row = reinterpret_cast<device const ushort *>(w_u4 + ulong(row_g) * (K >> 1));
        ulong sb_idx = ulong(row_g) * G + g;
        half sc = half(as_type<bfloat>(scales[sb_idx]));
        half bi = half(as_type<bfloat>(biases[sb_idx]));
        ushort4 pk = *reinterpret_cast<device const ushort4 *>(w_row + col_u16);
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + chunk * 16u);
        dst4[0] = prefill_decode_u4_u16(pk.x) * sc + bi;
        dst4[1] = prefill_decode_u4_u16(pk.y) * sc + bi;
        dst4[2] = prefill_decode_u4_u16(pk.z) * sc + bi;
        dst4[3] = prefill_decode_u4_u16(pk.w) * sc + bi;
    }
}

// Double-buffered 64x64 4-bit group-32 affine tile loader into threadgroup half[64*64] (8 KB).
// chunk 0,1 read group (k/32)+0; chunk 2,3 read group (k/32)+1 — identical speed to g64!
inline void prefill_load_u4_g32_tile(device const uchar *w_u4,
                                     device const ushort *scales,
                                     device const ushort *biases,
                                     threadgroup half *W_tg,
                                     int n0, int k, uint N, uint K, uint tid) {
    uint G = K >> 5;
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3u;  // 0..3 (16 elems each)
    uint g = (uint(k) >> 5) + (chunk >> 1);
    uint col_u16 = (uint(k) + chunk * 16u) >> 2;
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 32u;
        uint row_g = min(uint(n0) + r_local, N - 1u);
        device const ushort *w_row = reinterpret_cast<device const ushort *>(w_u4 + ulong(row_g) * (K >> 1));
        ulong sb_idx = ulong(row_g) * G + g;
        half sc = half(as_type<bfloat>(scales[sb_idx]));
        half bi = half(as_type<bfloat>(biases[sb_idx]));
        ushort4 pk = *reinterpret_cast<device const ushort4 *>(w_row + col_u16);
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + chunk * 16u);
        dst4[0] = prefill_decode_u4_u16(pk.x) * sc + bi;
        dst4[1] = prefill_decode_u4_u16(pk.y) * sc + bi;
        dst4[2] = prefill_decode_u4_u16(pk.z) * sc + bi;
        dst4[3] = prefill_decode_u4_u16(pk.w) * sc + bi;
    }
}

// Double-buffered 64x64 5-bit group-64 affine tile loader into threadgroup half[64*64] (8 KB).
// 128 threads (NSG=4): each thread loads 2 rows x 16 elems (80 bits = 10 bytes) + 1 scale/bias.
inline void prefill_load_u5_tile(device const uchar *w_u5,
                                 device const ushort *scales,
                                 device const ushort *biases,
                                 threadgroup half *W_tg,
                                 int n0, int k, uint N, uint K, uint tid) {
    uint G = K >> 6;
    uint g = uint(k) >> 6;
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3u;  // 0..3 (16 elems = 10 bytes each)
    ulong row_bytes = (ulong(K) >> 3) * 5ul;
    ulong byte_off = ulong((uint(k) + chunk * 16u) >> 4) * 10ul;
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 32u;
        uint row_g = min(uint(n0) + r_local, N - 1u);
        ulong sb_idx = ulong(row_g) * G + g;
        half sc = half(as_type<bfloat>(scales[sb_idx]));
        half bi = half(as_type<bfloat>(biases[sb_idx]));
        device const uchar *p10 = w_u5 + ulong(row_g) * row_bytes + byte_off;
        ulong lo = ulong(p10[0]) | (ulong(p10[1]) << 8) | (ulong(p10[2]) << 16)
                 | (ulong(p10[3]) << 24) | (ulong(p10[4]) << 32);
        ulong hi = ulong(p10[5]) | (ulong(p10[6]) << 8) | (ulong(p10[7]) << 16)
                 | (ulong(p10[8]) << 24) | (ulong(p10[9]) << 32);
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + chunk * 16u);
        dst4[0] = half4(half(uint(lo) & 31u), half(uint(lo >> 5) & 31u),
                        half(uint(lo >> 10) & 31u), half(uint(lo >> 15) & 31u)) * sc + bi;
        dst4[1] = half4(half(uint(lo >> 20) & 31u), half(uint(lo >> 25) & 31u),
                        half(uint(lo >> 30) & 31u), half(uint(lo >> 35) & 31u)) * sc + bi;
        dst4[2] = half4(half(uint(hi) & 31u), half(uint(hi >> 5) & 31u),
                        half(uint(hi >> 10) & 31u), half(uint(hi >> 15) & 31u)) * sc + bi;
        dst4[3] = half4(half(uint(hi >> 20) & 31u), half(uint(hi >> 25) & 31u),
                        half(uint(hi >> 30) & 31u), half(uint(hi >> 35) & 31u)) * sc + bi;
    }
}

// Double-buffered 64x64 8-bit group-64 affine tile loader into threadgroup half[64*64] (8 KB).
inline void prefill_load_q8_tile(device const uchar *w_u8,
                                 device const ushort *scales,
                                 device const ushort *biases,
                                 threadgroup half *W_tg,
                                 int n0, int k, uint N, uint K, uint tid) {
    uint G = K >> 6;
    uint g = uint(k) >> 6;
    uint r_base = tid >> 2;
    uint chunk  = tid & 3u;
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 32u;
        uint row_g = min(uint(n0) + r_local, N - 1u);
        ulong sb_idx = ulong(row_g) * G + g;
        half sc = half(as_type<bfloat>(scales[sb_idx]));
        half bi = half(as_type<bfloat>(biases[sb_idx]));
        device const uchar4 *src4 = reinterpret_cast<device const uchar4 *>(
            w_u8 + ulong(row_g) * K + uint(k) + chunk * 16u);
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + chunk * 16u);
        dst4[0] = half4(src4[0]) * sc + bi;
        dst4[1] = half4(src4[1]) * sc + bi;
        dst4[2] = half4(src4[2]) * sc + bi;
        dst4[3] = half4(src4[3]) * sc + bi;
    }
}

#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// Hardware Metal 4.1 Double-Buffered Hybrid TG-Dequant + FP16 NAX 4-bit g64 affine GEMM!
// BM=64, BN=64, BK=64, NSG=4 (128 threads), 16 KB double-buffered W_tg[2][64*64].
// True hardware multiply_accumulate directly into ONE cooperative accumulator (32 regs/thread),
// ZERO tmp tensor, ZERO get_multidimensional_index, ZERO x_sum, ZERO bias epilogue!
kernel void prefill_u4_nax(device half *x_h [[buffer(0)]],
                           device const float *x_sum [[buffer(1)]],
                           device uchar *w_u4 [[buffer(2)]],
                           device const ushort *scales [[buffer(3)]],
                           device const ushort *biases [[buffer(4)]],
                           device float *y [[buffer(5)]],
                           constant PrefillGemmParams &p [[buffer(6)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum;
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 4;
    threadgroup half W_tg[2][BN * BK]; // 16 KB double-buffered!

    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.m) - m0);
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

    prefill_load_u4_tile(w_u4, scales, biases, W_tg[0], n0, 0, p.rows, p.cols, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        int next_k = k + BK;
        if (next_k < K) {
            prefill_load_u4_tile(w_u4, scales, biases, W_tg[buf ^ 1], n0, next_k, p.rows, p.cols, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        y + ulong(m0) * p.rows + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.rows)});
    acc.store(tY);
}

// Hardware Metal 4.1 Double-Buffered Hybrid TG-Dequant + FP16 NAX 8-bit g64 affine GEMM!
// BM=64, BN=64, BK=64, NSG=4 (128 threads), 16 KB double-buffered W_tg[2][64*64].
kernel void prefill_q8_nax(device half *x_h [[buffer(0)]],
                           device const float *x_sum [[buffer(1)]],
                           device const uchar *w_u8 [[buffer(2)]],
                           device const ushort *scales [[buffer(3)]],
                           device const ushort *biases [[buffer(4)]],
                           device float *y [[buffer(5)]],
                           constant PrefillGemmParams &p [[buffer(6)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum;
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 4;
    threadgroup half W_tg[2][BN * BK]; // 16 KB double-buffered!

    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.m) - m0);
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

    prefill_load_q8_tile(w_u8, scales, biases, W_tg[0], n0, 0, p.rows, p.cols, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        int next_k = k + BK;
        if (next_k < K) {
            prefill_load_q8_tile(w_u8, scales, biases, W_tg[buf ^ 1], n0, next_k, p.rows, p.cols, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tY = tensor<device float, dextents<int, 2>, tensor_inline>(
        y + ulong(m0) * p.rows + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.rows)});
    acc.store(tY);
}
#else
// Metal 3 (macOS 15 / Apple7-9) hardware simdgroup_matrix (8x8) batched prefill primitives.
// Reused across Qwen4 and Qwen3.5 prefill kernels with identical entry points and grids (16 KB SRAM).
inline void m3_load_a_tile(device const half *x_h,
                           threadgroup half *A_tg,
                           int m0, int m_len, int k, uint K, uint tid) {
    uint r_base = tid >> 2;  // 0..31
    uint chunk  = tid & 3u;  // 0..3 (16 elems = 4 x half4)
    uint col_off = uint(k) + chunk * 16u;
    #pragma clang loop unroll(full)
    for (uint pass = 0; pass < 2u; ++pass) {
        uint r_local = r_base + pass * 32u;
        threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(A_tg + r_local * 64u + chunk * 16u);
        if (int(r_local) < m_len) {
            device const half4 *src4 = reinterpret_cast<device const half4 *>(
                x_h + ulong(m0 + int(r_local)) * K + col_off);
            dst4[0] = src4[0];
            dst4[1] = src4[1];
            dst4[2] = src4[2];
            dst4[3] = src4[3];
        } else {
            dst4[0] = half4(0.0h);
            dst4[1] = half4(0.0h);
            dst4[2] = half4(0.0h);
            dst4[3] = half4(0.0h);
        }
    }
}

inline void m3_zero_acc(thread simdgroup_float8x8 (&acc)[4][4]) {
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 4u; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
}

inline void m3_mma_64x64(threadgroup const half *A_tg,
                         threadgroup const half *W_tg,
                         thread simdgroup_float8x8 (&acc)[4][4],
                         uint sg) {
    uint sg_m = (sg >> 1) * 32u;
    uint sg_n = (sg & 1u) * 32u;
    for (uint kk = 0; kk < 64u; kk += 8u) {
        simdgroup_half8x8 a[4], b[4];
        #pragma clang loop unroll(full)
        for (uint im = 0; im < 4u; ++im) {
            simdgroup_load(a[im], A_tg + (sg_m + im * 8u) * 64u + kk, 64u);
        }
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 4u; ++in) {
            simdgroup_load(b[in], W_tg + (sg_n + in * 8u) * 64u + kk, 64u, ulong2(0, 0), true);
        }
        #pragma clang loop unroll(full)
        for (uint im = 0; im < 4u; ++im) {
            #pragma clang loop unroll(full)
            for (uint in = 0; in < 4u; ++in) {
                simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
            }
        }
    }
}

inline void m3_store_f32_64x64(thread const simdgroup_float8x8 (&acc)[4][4],
                               threadgroup float *tg_c,
                               device float *y,
                               int m0, int m_len, int n0, int n_rem, uint N,
                               uint sg, uint tid) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_m = (sg >> 1) * 32u;
    uint sg_n = (sg & 1u) * 32u;
    #pragma clang loop unroll(full)
    for (uint im = 0; im < 4u; ++im) {
        #pragma clang loop unroll(full)
        for (uint in = 0; in < 4u; ++in) {
            simdgroup_store(acc[im][in], tg_c + (sg_m + im * 8u) * 64u + (sg_n + in * 8u), 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = uint(m_len) * 64u;
    for (uint idx = tid; idx < total; idx += 128u) {
        uint r = idx >> 6;
        uint c = idx & 63u;
        if (int(c) < n_rem) {
            y[ulong(m0 + int(r)) * N + uint(n0) + c] = tg_c[idx];
        }
    }
}

inline void m3_store_swiglu_h_64x64(thread const simdgroup_float8x8 (&acc_g)[4][4],
                                    thread const simdgroup_float8x8 (&acc_u)[4][4],
                                    threadgroup uint *smem,
                                    device half *h_out,
                                    int m0, int m_len, int n0, int n_rem, uint N,
                                    uint sg, uint tid) {
    threadgroup float *tg_g = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *tg_u = reinterpret_cast<threadgroup float *>(smem + 2048);
    uint sg_n = (sg & 1u) * 32u;
    device half4 *h_out4 = reinterpret_cast<device half4 *>(h_out);
    uint h4 = N >> 2;
    uint n0_4 = uint(n0) >> 2;
    uint n_rem4 = uint(n_rem) >> 2;

    #pragma clang loop unroll(full)
    for (uint half_idx = 0; half_idx < 2u; ++half_idx) {
        int row_start = int(half_idx * 32u);
        int rows_here = min(32, m_len - row_start);
        if (rows_here <= 0) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sg >> 1) == half_idx) {
            #pragma clang loop unroll(full)
            for (uint im = 0; im < 4u; ++im) {
                #pragma clang loop unroll(full)
                for (uint in = 0; in < 4u; ++in) {
                    simdgroup_store(acc_g[im][in], tg_g + (im * 8u) * 64u + (sg_n + in * 8u), 64u);
                    simdgroup_store(acc_u[im][in], tg_u + (im * 8u) * 64u + (sg_n + in * 8u), 64u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < uint(rows_here) * 16u; idx += 128u) {
            uint r = idx >> 4;
            uint c4 = idx & 15u;
            if (c4 < n_rem4) {
                float4 gv = reinterpret_cast<threadgroup const float4 *>(tg_g)[r * 16u + c4];
                float4 uv = reinterpret_cast<threadgroup const float4 *>(tg_u)[r * 16u + c4];
                float4 sv = float4(gv.x * logistic(gv.x), gv.y * logistic(gv.y),
                                   gv.z * logistic(gv.z), gv.w * logistic(gv.w)) * uv;
                h_out4[ulong(m0 + row_start + int(r)) * h4 + n0_4 + c4] = half4(clamp(sv, -65504.0f, 65504.0f));
            }
        }
    }
}

inline void m3_store_swiglu_f32_64x64(thread const simdgroup_float8x8 (&acc_g)[4][4],
                                      thread const simdgroup_float8x8 (&acc_u)[4][4],
                                      threadgroup uint *smem,
                                      device float *y,
                                      int m0, int m_len, int n0, int n_rem, uint N,
                                      uint sg, uint tid) {
    threadgroup float *tg_g = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *tg_u = reinterpret_cast<threadgroup float *>(smem + 2048);
    uint sg_n = (sg & 1u) * 32u;

    #pragma clang loop unroll(full)
    for (uint half_idx = 0; half_idx < 2u; ++half_idx) {
        int row_start = int(half_idx * 32u);
        int rows_here = min(32, m_len - row_start);
        if (rows_here <= 0) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sg >> 1) == half_idx) {
            #pragma clang loop unroll(full)
            for (uint im = 0; im < 4u; ++im) {
                #pragma clang loop unroll(full)
                for (uint in = 0; in < 4u; ++in) {
                    simdgroup_store(acc_g[im][in], tg_g + (im * 8u) * 64u + (sg_n + in * 8u), 64u);
                    simdgroup_store(acc_u[im][in], tg_u + (im * 8u) * 64u + (sg_n + in * 8u), 64u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint total = uint(rows_here) * 64u;
        for (uint idx = tid; idx < total; idx += 128u) {
            uint r = idx >> 6;
            uint c = idx & 63u;
            if (int(c) < n_rem) {
                float gv = tg_g[idx];
                y[ulong(m0 + row_start + int(r)) * N + uint(n0) + c] = (gv * logistic(gv)) * tg_u[idx];
            }
        }
    }
}

kernel void prefill_u4_nax(device half *x_h [[buffer(0)]],
                           device const float *x_sum [[buffer(1)]],
                           device uchar *w_u4 [[buffer(2)]],
                           device const ushort *scales [[buffer(3)]],
                           device const ushort *biases [[buffer(4)]],
                           device float *y [[buffer(5)]],
                           constant PrefillGemmParams &p [[buffer(6)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)x_sum;
    threadgroup uint smem[4096]; // 16 KB: A_tg (8 KB) + W_tg (8 KB), aliased with tg_c (16 KB)
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);

    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.rows) - n0);
    int m0 = int(tgid.y) * 64;
    int m_len = min(64, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    simdgroup_float8x8 acc[4][4];
    m3_zero_acc(acc);
    int K = int(p.cols);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile(x_h, A_tg, m0, m_len, k, p.cols, tid);
        prefill_load_u4_tile(w_u4, scales, biases, W_tg, n0, k, p.rows, p.cols, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    m3_store_f32_64x64(acc, reinterpret_cast<threadgroup float *>(smem), y, m0, m_len, n0, n_rem, p.rows, sg, tid);
}

kernel void prefill_q8_nax(device half *x_h [[buffer(0)]],
                           device const float *x_sum [[buffer(1)]],
                           device const uchar *w_u8 [[buffer(2)]],
                           device const ushort *scales [[buffer(3)]],
                           device const ushort *biases [[buffer(4)]],
                           device float *y [[buffer(5)]],
                           constant PrefillGemmParams &p [[buffer(6)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)x_sum;
    threadgroup uint smem[4096];
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);

    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.rows) - n0);
    int m0 = int(tgid.y) * 64;
    int m_len = min(64, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    simdgroup_float8x8 acc[4][4];
    m3_zero_acc(acc);
    int K = int(p.cols);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile(x_h, A_tg, m0, m_len, k, p.cols, tid);
        prefill_load_q8_tile(w_u8, scales, biases, W_tg, n0, k, p.rows, p.cols, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    m3_store_f32_64x64(acc, reinterpret_cast<threadgroup float *>(smem), y, m0, m_len, n0, n_rem, p.rows, sg, tid);
}
#endif // __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
#endif // __METAL_VERSION__ >= 310

// Generic dense F32/F16/BF16 batched matmul fallback (1 simdgroup per (row, m)).
kernel void prefill_dense_gemm(device const float *x [[buffer(0)]],
                               device const uchar *w_raw [[buffer(1)]],
                               device float *y [[buffer(2)]],
                               constant PrefillGemmParams &p [[buffer(3)]],
                               uint2 gid [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint row = gid.x;
    uint m = gid.y;
    if (row >= p.rows || m >= p.m) return;
    device const float *xr = x + ulong(m) * p.cols;
    float sum = 0.0f;
    if (p.mode == 0u) {
        device const float *wr = reinterpret_cast<device const float *>(w_raw) + ulong(row) * p.cols;
        for (uint k = lane; k < p.cols; k += 32u) sum += xr[k] * wr[k];
    } else if (p.mode == 1u) {
        device const half *wr = reinterpret_cast<device const half *>(w_raw) + ulong(row) * p.cols;
        for (uint k = lane; k < p.cols; k += 32u) sum += xr[k] * float(wr[k]);
    } else {
        device const ushort *wr = reinterpret_cast<device const ushort *>(w_raw) + ulong(row) * p.cols;
        for (uint k = lane; k < p.cols; k += 32u) sum += xr[k] * unpack_bf16_1(wr[k]);
    }
    sum = simd_sum(sum);
    if (lane == 0) y[ulong(m) * p.rows + row] = sum;
}

// Batched Qwen4 4-stream RMSNorm + optional residual injection for arbitrary M (width == 2048).
// Fuses FP16 cast + exact group-64 sum (hc_h + hc_sum) directly into the norm pass,
// eliminating 80 separate f32_to_half_sum dispatches and ~46 GB DRAM traffic per 12K tokens!
kernel void prefill_hc_norm_2048(constant HcShape &s [[buffer(0)]],
                                 device float4 *streams4 [[buffer(1)]],
                                 device const float4 *weights4 [[buffer(2)]],
                                 device const float4 *attention4 [[buffer(3)]],
                                 device const float *logits [[buffer(4)]],
                                 device float4 *normalized4 [[buffer(5)]],
                                 device atomic_uint *invalid [[buffer(6)]],
                                 device half4 *out_h4 [[buffer(7)]],
                                 device float *out_sum [[buffer(8)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partials[16], inv;
    uint row = group / 4u;
    ulong start4 = ulong(group) * 512u;
    float scale = s.inject ? 2.0f * logistic(logits[group] * 0.25f) : 0.0f;
    float4 x = streams4[start4 + tid];
    if (s.inject) {
        x += scale * attention4[ulong(row) * 512u + tid];
        streams4[start4 + tid] = x;
    }
    float sum = simd_sum(dot(x, x));
    if (lane == 0) partials[tid >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float squares = simd_sum(lane < 16 ? partials[lane] : 0.0f);
        if (tid == 0) {
            if (!isfinite(squares)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
            inv = 1.0f / sqrt(squares / 2048.0f + s.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 w = weights4[(group & 3u) * 512u + tid];
    float4 y = x * inv * (float4(1.0f) + w);
    bool bad = !isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w);
    normalized4[start4 + tid] = y;
    out_h4[start4 + tid] = half4(y);
    // 16 consecutive threads hold 16 * 4 = 64 floats (one group-64): reduce with 4 shuffle_xors!
    float gs = (y.x + y.y) + (y.z + y.w);
    gs += simd_shuffle_xor(gs, 8);
    gs += simd_shuffle_xor(gs, 4);
    gs += simd_shuffle_xor(gs, 2);
    gs += simd_shuffle_xor(gs, 1);
    if ((lane & 15u) == 0u) out_sum[ulong(group) * 32u + (tid >> 4)] = gs;
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
}

// Batched Qwen4 4-stream hyperconnection mix fused with FP16 cast + exact group-64 sum!
// Grid: (width / 64, M, 1), threads: 32 (1 simdgroup = 64 cols = 2 cols/lane).
// Writes mixed (FP32, for DFlash2 capture / final hidden), out_h (FP16), and out_sum (FP32) in ONE pass!
kernel void prefill_hc_mix(constant uint2 &dims [[buffer(0)]], // (M, width)
                           device const float *normalized [[buffer(1)]],
                           device const float *up [[buffer(2)]],
                           device const float *logits [[buffer(3)]],
                           device float *mixed [[buffer(4)]],
                           device atomic_uint *invalid [[buffer(5)]],
                           device half *out_h [[buffer(6)]],
                           device float *out_sum [[buffer(7)]],
                           uint2 gid [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint g = gid.x;
    uint row = gid.y;
    uint width = dims.y;
    uint G = width >> 6;
    if (row >= dims.x || g >= G) return;
    uint col0 = (g << 6) + (lane << 1);
    uint col1 = col0 + 1u;
    float o0 = 0.0f, o1 = 0.0f;
    bool bad = false;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4u; ++j) {
        ulong stream = ulong(row) * 4u + j;
        ulong base = stream * width;
        float u0 = up[base + col0];
        float u1 = up[base + col1];
        float lg = logits[stream];
        bad |= !isfinite(u0) || !isfinite(u1) || !isfinite(lg);
        o0 += normalized[base + col0] * logistic(u0) * 0.25f;
        o1 += normalized[base + col1] * logistic(u1) * 0.25f;
    }
    bad |= !isfinite(o0) || !isfinite(o1);
    ulong out_off = ulong(row) * width + col0;
    mixed[out_off] = o0;
    mixed[out_off + 1u] = o1;
    out_h[out_off] = half(o0);
    out_h[out_off + 1u] = half(o1);
    float s = simd_sum(o0 + o1);
    if (lane == 0) out_sum[ulong(row) * G + g] = s;
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
}

// Batched PLE gate/norm & dilated causal conv for arbitrary M (1-bit error flag).
// Writes normalized conv inputs linearly to conv_in[span, 4 * width] so arbitrary
// slab sizes (up to 512+) never wrap/overwrite the small Decode PLE ring buffer.
kernel void prefill_ple_gate_norm(constant PleShape &s [[buffer(0)]],
                                  device const float *streams [[buffer(1)]],
                                  device float *key_gated [[buffer(2)]],
                                  device const float *value [[buffer(3)]],
                                  device const float *norm_key [[buffer(4)]],
                                  device const float *norm_query [[buffer(5)]],
                                  device const float *norm_conv [[buffer(6)]],
                                  device float *conv_in [[buffer(7)]],
                                  device atomic_uint *invalid [[buffer(8)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint t = group / 4u;
    uint stream = group % 4u;
    if (t >= s.span) return;
    ulong channels = ulong(s.width) * 4u;
    ulong row_off = ulong(t) * channels + ulong(stream) * s.width;
    ulong w_off = ulong(stream) * s.width;
    ulong v_off = ulong(t) * s.width;

    float sum_k = 0.0f, sum_q = 0.0f;
    for (uint i = lane; i < s.width; i += 32u) {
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
    for (uint i = lane; i < s.width; i += 32u) {
        float kn = key_gated[row_off + i] * inv_k * (1.0f + norm_key[w_off + i]);
        float qn = streams[row_off + i] * inv_q * (1.0f + norm_query[w_off + i]);
        dot += kn * qn;
    }
    float dsum = simd_sum(dot) / sqrt(float(s.width));
    float score = (dsum == 0.0f) ? 0.0f : copysign(sqrt(max(fabs(dsum), 1e-6f)), dsum);
    float scale = logistic(score);
    bad |= !isfinite(scale);

    float sum_g = 0.0f;
    for (uint i = lane; i < s.width; i += 32u) {
        float g = value[v_off + i] * scale;
        key_gated[row_off + i] = g;
        sum_g += g * g;
    }
    float sg = simd_sum(sum_g);
    bad |= !isfinite(sg);
    float inv_g = 1.0f / sqrt(sg / float(s.width) + s.eps);

    for (uint i = lane; i < s.width; i += 32u) {
        float c = key_gated[row_off + i] * inv_g * (1.0f + norm_conv[w_off + i]);
        bad |= !isfinite(c);
        conv_in[row_off + i] = c;
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
}

kernel void prefill_ple_conv_add(constant PleShape &s [[buffer(0)]],
                                 device float *streams [[buffer(1)]],
                                 device const float *gated [[buffer(2)]],
                                 device float *ring [[buffer(3)]],
                                 device const float *conv_w [[buffer(4)]],
                                 device atomic_uint *invalid [[buffer(5)]],
                                 device const float *conv_in [[buffer(6)]],
                                 uint ch [[thread_position_in_grid]]) {
    uint channels = 4u * s.width;
    if (ch >= channels) return;
    int base = int(s.base_pos);
    for (uint t = 0; t < s.span; ++t) {
        int cur = base + int(t);
        float sum = 0.0f;
        for (uint j = 0; j < s.kernel_size; ++j) {
            int src = cur - int((s.kernel_size - 1u - j) * s.dilation);
            if (src >= base) {
                sum += conv_in[ulong(src - base) * channels + ch] * conv_w[ulong(ch) * s.kernel_size + j];
            } else if (src >= 0) {
                uint slot = uint(src) % s.ring_cap;
                sum += ring[ulong(slot) * channels + ch] * conv_w[ulong(ch) * s.kernel_size + j];
            }
        }
        float local = sum * logistic(sum);
        ulong off = ulong(t) * channels + ch;
        float out = streams[off] + gated[off] + local;
        if (!isfinite(out)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
        streams[off] = out;
    }
    // Commit tail tokens into the persistent ring buffer in exact decode slot order.
    uint t_start = (s.span > s.ring_cap) ? (s.span - s.ring_cap) : 0u;
    for (uint t = t_start; t < s.span; ++t) {
        uint slot = (s.base_pos + t) % s.ring_cap;
        ring[ulong(slot) * channels + ch] = conv_in[ulong(t) * channels + ch];
    }
}

// Batched DeltaNet depthwise causal convolution for arbitrary span (1..2048+).
kernel void prefill_delta_conv(constant AttentionShape &s [[buffer(0)]],
                               device float *state [[buffer(1)]],
                               device const float *weights [[buffer(2)]],
                               device float *qkv [[buffer(3)]],
                               constant uint3 &win [[buffer(4)]], // (span, qk_read, qk_write)
                               device atomic_uint *invalid [[buffer(5)]],
                               uint i [[thread_position_in_grid]]) {
    uint qk_ch = 2u * s.nk * s.dk;
    uint channels = qk_ch + s.heads * s.dv;
    if (i >= channels) return;
    uint span = win.x, qk_read = win.y, qk_write = win.z;
    bool is_qk = (s.conv > 1u) && (i < qk_ch);
    uint r_off = is_qk ? qk_hist_offset(s, qk_read, i) : (s.heads * s.dv * s.dk + (s.conv > 1u ? i : 0u));
    uint w_off = is_qk ? qk_hist_offset(s, qk_write, i) : (s.heads * s.dv * s.dk + (s.conv > 1u ? i : 0u));
    uint r_stride = is_qk ? qk_hist_stride(s, qk_read) : channels;
    uint w_stride = is_qk ? qk_hist_stride(s, qk_write) : channels;

    device const float *w = weights + ulong(i) * s.conv;
    float taps[8];
    for (uint j = 0; j + 1u < s.conv; ++j) taps[j] = state[r_off + j * r_stride];
    for (uint t = 0; t < span; ++t) {
        ulong idx = ulong(t) * channels + i;
        float cur = qkv[idx];
        if (!isfinite(cur)) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
        taps[s.conv - 1u] = cur;
        float sum = 0.0f;
        for (uint j = 0; j < s.conv; ++j) {
            sum += taps[j] * w[j];
            if (j) taps[j - 1u] = taps[j];
        }
        qkv[idx] = sum * logistic(sum);
    }
    for (uint j = 0; j + 1u < s.conv; ++j) state[w_off + j * w_stride] = taps[j];
}

// Batched DeltaNet L2 Q/K normalization + decay/beta preparation for arbitrary span.
kernel void prefill_delta_prepare(constant AttentionShape &s [[buffer(0)]],
                                  device const float *weights [[buffer(1)]],
                                  device float *qkv [[buffer(2)]],
                                  device float *b [[buffer(3)]],
                                  device float *a [[buffer(4)]],
                                  device atomic_uint *invalid [[buffer(5)]],
                                  uint2 pos [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x;
    uint t = pos.y;
    uint channels = 2u * s.nk * s.dk + s.heads * s.dv;
    qkv += ulong(t) * channels;
    a += ulong(t) * s.heads;
    b += ulong(t) * s.heads;
    if (h < 2u * s.nk) {
        device float *v = qkv + h * s.dk;
        float sum = 0.0f;
        for (uint i = lane; i < s.dk; i += 32u) sum += v[i] * v[i];
        float scale = (h < s.nk ? rsqrt(float(s.dk)) : 1.0f) * rsqrt(simd_sum(sum) + 1e-6f);
        for (uint i = lane; i < s.dk; i += 32u) v[i] *= scale;
    } else if (lane == 0) {
        uint i = h - 2u * s.nk;
        if (!isfinite(a[i]) || !isfinite(b[i])) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
        device const float *dt = weights + ulong(channels) * s.conv;
        float tv = a[i] + dt[i];
        float x = exp(-abs(tv)), u = 1.0f + x;
        float softplus = max(tv, 0.0f) + (u == 1.0f ? x : log(u) * (x / (u - 1.0f)));
        a[i] = exp(-exp(dt[s.heads + i]) * softplus);
        b[i] = logistic(b[i]);
    }
}

// Batched DeltaNet recurrent state update for arbitrary span (1..2048+).
// Keeps 4 value rows x 128 cols in registers across the entire slab: reads/writes state ONCE!
kernel void prefill_delta_update(constant AttentionShape &s [[buffer(0)]],
                                 device float *state [[buffer(1)]],
                                 device float *qkv [[buffer(2)]],
                                 device const float *beta [[buffer(3)]],
                                 device const float *decay [[buffer(4)]],
                                 constant uint &span [[buffer(5)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint channels = 2u * s.nk * s.dk + s.heads * s.dv;
    uint ratio = s.heads / s.nk;
    if (s.dk == 128u && (s.dv & 3u) == 0u) {
        uint row = group * 4u;
        uint h = row / s.dv;
        uint kh = h / ratio;
        device float4 *mem4 = reinterpret_cast<device float4 *>(state + ulong(row) * 128u);
        float4 local[4];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) local[r] = mem4[r * 32u + lane];
        for (uint t = 0; t < span; ++t) {
            device float *cur = qkv + ulong(t) * channels;
            float4 qv = reinterpret_cast<device const float4 *>(cur + kh * 128u)[lane];
            float4 kv = reinterpret_cast<device const float4 *>(cur + (s.nk + kh) * 128u)[lane];
            device float *vals = cur + 2u * s.nk * 128u + row;
            uint hi = t * s.heads + h;
            float dec = decay[hi], bet = beta[hi];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                float delta = (vals[r] - dec * simd_sum(dot(local[r], kv))) * bet;
                local[r] = dec * local[r] + kv * delta;
                float out_v = simd_sum(dot(local[r], qv));
                if (lane == 0) vals[r] = out_v;
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) mem4[r * 32u + lane] = local[r];
    } else {
        uint row = group;
        if (row >= s.heads * s.dv) return;
        uint h = row / s.dv;
        uint kh = h / ratio;
        uint words = (s.dk + 31u - lane) / 32u;
        device float *mem = state + ulong(row) * s.dk;
        float local[8];
        for (uint i = 0; i < words; ++i) local[i] = mem[32u * i + lane];
        for (uint t = 0; t < span; ++t) {
            device float *cur = qkv + ulong(t) * channels;
            device const float *q = cur + kh * s.dk;
            device const float *k = q + s.nk * s.dk;
            device float *val = cur + 2u * s.nk * s.dk + row;
            float dot = 0.0f;
            for (uint i = 0; i < words; ++i) dot += local[i] * k[32u * i + lane];
            uint hi = t * s.heads + h;
            float dec = decay[hi], bet = beta[hi];
            float delta = (*val - dec * simd_sum(dot)) * bet;
            float res = 0.0f;
            for (uint i = 0; i < words; ++i) {
                float next = delta_next(dec, local[i], k[32u * i + lane], delta);
                local[i] = next;
                res += next * q[32u * i + lane];
            }
            float out_v = simd_sum(res);
            if (lane == 0) *val = out_v;
        }
        for (uint i = 0; i < words; ++i) mem[32u * i + lane] = local[i];
    }
}

// Batched DeltaNet gated RMSNorm output for arbitrary span.
kernel void prefill_delta_gate(constant AttentionShape &s [[buffer(0)]],
                               device const float *weights [[buffer(1)]],
                               device const float *qkv [[buffer(2)]],
                               device const float *z [[buffer(3)]],
                               device float *out [[buffer(4)]],
                               device atomic_uint *invalid [[buffer(5)]],
                               uint2 pos [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x, t = pos.y;
    uint channels = 2u * s.nk * s.dk + s.heads * s.dv;
    device const float *v = qkv + ulong(t) * channels + 2u * s.nk * s.dk + h * s.dv;
    device const float *zv = z + (ulong(t) * s.heads + h) * s.dv;
    device float *dst = out + (ulong(t) * s.heads + h) * s.dv;
    device const float *norm = weights + ulong(channels) * s.conv + 2u * s.heads;
    float sum = 0.0f;
    bool bad = false;
    for (uint i = lane; i < s.dv; i += 32u) {
        float x = v[i], g = zv[i];
        bad |= !isfinite(x) || !isfinite(g);
        sum += x * x;
    }
    float scale = rsqrt(simd_sum(sum) / float(s.dv) + s.eps);
    for (uint i = lane; i < s.dv; i += 32u) {
        float g = zv[i];
        float gate = s.gate ? logistic(g) : (g * logistic(g));
        float y = v[i] * scale * norm[i] * gate;
        bad |= !isfinite(y);
        dst[i] = y;
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
}

// Batched GQA Q/K RMSNorm + RoPE + KV cache append (writes BOTH persistent FP32 KV
// and transient half kv_h + group-major half q_h for 8/4/1-head-shared BM=64 NAX FlashAttn).
inline ulong prefill_qh_row_index(uint tok, uint h, uint heads, uint dk, uint q_grp) {
    if (q_grp == 8u) {
        uint qb = tok >> 3, r_loc = tok & 7u, hg = h >> 3, gh = h & 7u;
        return ulong((qb * (heads >> 3) + hg) * 64u + gh * 8u + r_loc) * dk;
    } else if (q_grp == 4u) {
        uint qb = tok >> 4, r_loc = tok & 15u, hg = h >> 2, gh = h & 3u;
        return ulong((qb * (heads >> 2) + hg) * 64u + gh * 16u + r_loc) * dk;
    } else {
        uint qb = tok >> 6, r_loc = tok & 63u;
        return ulong((qb * heads + h) * 64u + r_loc) * dk;
    }
}

kernel void prefill_gqa_prepare(constant PrefillGqaParams &s [[buffer(0)]],
                                device float *kv [[buffer(1)]],
                                device const float *norm [[buffer(2)]],
                                device float *q [[buffer(3)]],
                                device const float *k [[buffer(4)]],
                                device const float *v [[buffer(5)]],
                                device atomic_uint *invalid [[buffer(6)]],
                                device half *kv_h [[buffer(7)]],
                                device half *q_h [[buffer(8)]],
                                uint2 pos [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x;
    uint tok = pos.y;
    bool query = h < s.heads;
    uint q_grp = s.pad; // 8, 4, or 1
    // Zero-pad tail rows of q_h when span is not a multiple of (64 / q_grp).
    if (tok >= s.span) {
        if (query) {
            ulong qh_row = prefill_qh_row_index(tok, h, s.heads, s.dk, q_grp);
            for (uint i = lane; i < s.dk; i += 32u) q_h[qh_row + i] = half(0.0f);
        }
        return;
    }
    uint time = s.pos + tok;
    uint start = query ? h * 2u * s.dk : (h - s.heads) * s.dk;
    uint width = s.nk * s.dk;
    q += ulong(tok) * 2u * s.heads * s.dk;
    k += ulong(tok) * width;
    v += ulong(tok) * width;
    device const float *src = query ? (q + start) : (k + start);
    device float *dst = query ? (q + start) : (kv + ulong(2u * width) * time + start);
    device half *dst_h = query
        ? (q_h + prefill_qh_row_index(tok, h, s.heads, s.dk, q_grp))
        : (kv_h + ulong(2u * width) * time + start);
    device const float *w = norm + (query ? 0u : s.dk);
    float sum = 0.0f;
    bool bad = false;
    for (uint i = lane; i < s.dk; i += 32u) {
        bad |= !isfinite(src[i]) || !isfinite(query ? src[s.dk + i] : v[start + i]);
        sum += src[i] * src[i];
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    float scale = rsqrt(simd_sum(sum) / float(s.dk) + s.eps);
    bool write_f32 = query || (s.gate != 2u);
    uint pairs = s.rotary / 2u;
    float rope_time = float(int(time) + s.rope_delta);
    for (uint i = lane; i < pairs; i += 32u) {
        float a = src[i] * (scale * (w[i] + s.offset));
        float b = src[i + pairs] * (scale * (w[i + pairs] + s.offset));
        float angle = rope_time * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float r0 = a * cs - b * sn;
        float r1 = b * cs + a * sn;
        if (write_f32) {
            dst[i] = r0;
            dst[i + pairs] = r1;
        }
        dst_h[i] = half(r0);
        dst_h[i + pairs] = half(r1);
    }
    for (uint i = s.rotary + lane; i < s.dk; i += 32u) {
        float rv = src[i] * (scale * (w[i] + s.offset));
        if (write_f32) dst[i] = rv;
        dst_h[i] = half(rv);
    }
    if (!query) {
        for (uint i = lane; i < s.dk; i += 32u) {
            float vv = v[start + i];
            if (write_f32) dst[width + i] = vv;
            dst_h[width + i] = half(vv);
        }
    }
}

kernel void prefill_gqa_prepare_mrope(constant PrefillGqaParams &s [[buffer(0)]],
                                      device float *kv [[buffer(1)]],
                                      device const float *norm [[buffer(2)]],
                                      device float *q [[buffer(3)]],
                                      device const float *k [[buffer(4)]],
                                      device const float *v [[buffer(5)]],
                                      device atomic_uint *invalid [[buffer(6)]],
                                      device half *kv_h [[buffer(7)]],
                                      device half *q_h [[buffer(8)]],
                                      device const uint *mrope_pos [[buffer(9)]],
                                      constant MropeParams &mp [[buffer(10)]],
                                      uint2 pos [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x;
    uint tok = pos.y;
    bool query = h < s.heads;
    uint q_grp = s.pad;
    if (tok >= s.span) {
        if (query) {
            ulong qh_row = prefill_qh_row_index(tok, h, s.heads, s.dk, q_grp);
            for (uint i = lane; i < s.dk; i += 32u) q_h[qh_row + i] = half(0.0f);
        }
        return;
    }
    uint time = s.pos + tok;
    uint start = query ? h * 2u * s.dk : (h - s.heads) * s.dk;
    uint width = s.nk * s.dk;
    q += ulong(tok) * 2u * s.heads * s.dk;
    k += ulong(tok) * width;
    v += ulong(tok) * width;
    device const float *src = query ? (q + start) : (k + start);
    device float *dst = query ? (q + start) : (kv + ulong(2u * width) * time + start);
    device half *dst_h = query
        ? (q_h + prefill_qh_row_index(tok, h, s.heads, s.dk, q_grp))
        : (kv_h + ulong(2u * width) * time + start);
    device const float *w = norm + (query ? 0u : s.dk);
    float sum = 0.0f;
    bool bad = false;
    for (uint i = lane; i < s.dk; i += 32u) {
        bad |= !isfinite(src[i]) || !isfinite(query ? src[s.dk + i] : v[start + i]);
        sum += src[i] * src[i];
    }
    if (simd_any(bad) && lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
    float scale = rsqrt(simd_sum(sum) / float(s.dk) + s.eps);
    bool write_f32 = query || (s.gate != 2u);
    uint pairs = s.rotary / 2u;
    device const uint *mp3 = mrope_pos + ulong(tok) * 3u;
    for (uint i = lane; i < pairs; i += 32u) {
        float a = src[i] * (scale * (w[i] + s.offset));
        float b = src[i + pairs] * (scale * (w[i + pairs] + s.offset));
        uint ax = mrope_axis(mp, i);
        float angle = float(mp3[ax]) * pow(s.theta, -float(i) / float(pairs));
        float sn = sin(angle), cs = cos(angle);
        float r0 = a * cs - b * sn;
        float r1 = b * cs + a * sn;
        if (write_f32) {
            dst[i] = r0;
            dst[i + pairs] = r1;
        }
        dst_h[i] = half(r0);
        dst_h[i + pairs] = half(r1);
    }
    for (uint i = s.rotary + lane; i < s.dk; i += 32u) {
        float rv = src[i] * (scale * (w[i] + s.offset));
        if (write_f32) dst[i] = rv;
        dst_h[i] = half(rv);
    }
    if (!query) {
        for (uint i = lane; i < s.dk; i += 32u) {
            float vv = v[start + i];
            if (write_f32) dst[width + i] = vv;
            dst_h[width + i] = half(vv);
        }
    }
}

#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// 4-Q-Head-Shared Half-KV Hardware Metal 4.1 NAX FlashAttention for prefill (dk % 64 == 0, dk <= 256).
// BM=64 (4 Q heads x 16 tokens when (heads/nk)%4==0, else 1 Q head x 64 tokens) x BK=64 x BD=64, NSG=8.
// Reads Q, K, and V directly from device half* via hardware NAX DMA (ZERO tg_q, ZERO tg_kv,
// ONLY 2 barriers per 64 KV tokens, 4x less KV DRAM bandwidth vs FP32 BQ=32!).
kernel void prefill_gqa_flash_nax(constant PrefillGqaParams &s [[buffer(0)]],
                                  device half *kv_h [[buffer(1)]],
                                  device half *q_h [[buffer(2)]],
                                  device const float *q_gate [[buffer(3)]],
                                  device float *out [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64, BK = 64, BD = 64, NSG = 8;
    threadgroup uint smem[4096];        // 16 KB: tg_s[64*64] float aliased with tg_out[64*64] float
    threadgroup float *tg_s = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *tg_out = reinterpret_cast<threadgroup float *>(smem);
    threadgroup half tg_p[BM * BK];     // 8 KB
    threadgroup float tg_m[BM];         // 256 B
    threadgroup float tg_l[BM];         // 256 B
    threadgroup float tg_alpha[BM];     // 256 B -> 24.75 KB total SRAM!

    uint q_grp = s.pad;
    uint dk = s.dk;
    uint dk4 = dk >> 2;
    int d_chunks = int(dk / 64u);
    uint h0, q0, q_len, num_hgroups;
    if (q_grp == 8u) {
        num_hgroups = s.heads >> 3;
        h0 = group.x * 8u;
        q0 = group.y * 8u;
        if (group.x >= num_hgroups || q0 >= s.span) return;
        q_len = min(8u, s.span - q0);
    } else if (q_grp == 4u) {
        num_hgroups = s.heads >> 2;
        h0 = group.x * 4u;
        q0 = group.y * 16u;
        if (group.x >= num_hgroups || q0 >= s.span) return;
        q_len = min(16u, s.span - q0);
    } else {
        num_hgroups = s.heads;
        h0 = group.x;
        q0 = group.y * 64u;
        if (h0 >= s.heads || q0 >= s.span) return;
        q_len = min(64u, s.span - q0);
    }
    uint kv_h_idx = h0 / (s.heads / s.nk);
    int kv_stride = int(2u * s.nk * dk);
    ulong k_base = ulong(kv_h_idx * dk);
    ulong v_base = ulong((s.nk + kv_h_idx) * dk);
    float inv_sqrt_dk = rsqrt(float(dk));
    device half *qh_base = q_h + ulong((group.y * num_hgroups + group.x) * 64u) * dk;

    if (tid < uint(BM)) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BM, BK, BD, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BM, BD, BK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

    auto tQ0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        qh_base, dextents<int, 2>(BD, BM), array<int, 2>{1, int(dk)});
    auto tK0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        kv_h + k_base, dextents<int, 2>(BD, BK), array<int, 2>{1, kv_stride});
    auto tP = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_p, extents<int, BK, BM>());
    auto tV0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        kv_h + v_base, dextents<int, 2>(BD, BK), array<int, 2>{1, kv_stride});

    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    auto o2 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    auto o3 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tV0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) { o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f; }
    }

    uint max_kv_len = s.pos + q0 + q_len;
    for (uint k0 = 0; k0 < max_kv_len; k0 += uint(BK)) {
        uint k_len = min(uint(BK), max_kv_len - k0);

        // 1. S = Q @ K^T via direct device half* NAX DMA across d_chunks (ZERO barriers in dc loop!).
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;
        }
        ulong k_row_off = ulong(k0) * ulong(kv_stride) + k_base;
        for (int dc = 0; dc < d_chunks; ++dc) {
            uint d0 = uint(dc) * 64u;
            auto tQc = tensor<device half, dextents<int, 2>, tensor_inline>(
                qh_base + d0, dextents<int, 2>(BD, BM), array<int, 2>{1, int(dk)});
            auto tKc = tensor<device half, dextents<int, 2>, tensor_inline>(
                kv_h + k_row_off + d0, dextents<int, 2>(BD, int(k_len)), array<int, 2>{1, kv_stride});
            op_qk.run(tQc, tKc, s_acc);
        }

        auto tS = tensor<threadgroup float, extents<int, BK, BM>, tensor_inline>(tg_s, extents<int, BK, BM>());
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Causal mask + exact FP32 online softmax (8 simdgroups x 8 rows = 64 rows, 2 KV cols/lane).
        for (uint r = sg; r < uint(BM); r += 8u) {
            uint r_loc = (q_grp == 8u) ? (r & 7u) : (q_grp == 4u) ? (r & 15u) : r;
            uint q_abs = s.pos + q0 + r_loc;
            uint ka = k0 + lane;
            uint kb = k0 + lane + 32u;
            bool va = (r_loc < q_len) && (lane < k_len) && (ka <= q_abs);
            bool vb = (r_loc < q_len) && (lane + 32u < k_len) && (kb <= q_abs);
            float sa = va ? (tg_s[r * 64u + lane] * inv_sqrt_dk) : -INFINITY;
            float sb = vb ? (tg_s[r * 64u + lane + 32u] * inv_sqrt_dk) : -INFINITY;
            float m_tile = simd_max(max(sa, sb));
            float m_old = tg_m[r];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float pa = (va && isfinite(m_new)) ? exp(sa - m_new) : 0.0f;
            float pb = (vb && isfinite(m_new)) ? exp(sb - m_new) : 0.0f;
            float l_tile = simd_sum(pa + pb);
            tg_p[r * 64u + lane] = half(pa);
            tg_p[r * 64u + lane + 32u] = half(pb);
            if (lane == 0) {
                tg_m[r] = m_new;
                tg_alpha[r] = alpha;
                tg_l[r] = tg_l[r] * alpha + l_tile;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale O accumulators and run O += P @ V via direct device half* NAX DMA (ZERO dc barriers!).
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                auto idx = o0.get_multidimensional_index(i);
                float al = tg_alpha[idx[1]];
                o0[i] *= al;
                if (d_chunks > 1) o1[i] *= al;
                if (d_chunks > 2) o2[i] *= al;
                if (d_chunks > 3) o3[i] *= al;
            }
        }
        ulong v_row_off = ulong(k0) * ulong(kv_stride) + v_base;
        for (int dc = 0; dc < d_chunks; ++dc) {
            uint d0 = uint(dc) * 64u;
            auto tVc = tensor<device half, dextents<int, 2>, tensor_inline>(
                kv_h + v_row_off + d0, dextents<int, 2>(BD, int(k_len)), array<int, 2>{1, kv_stride});
            if (dc == 0) op_pv.run(tP, tVc, o0);
            else if (dc == 1) op_pv.run(tP, tVc, o1);
            else if (dc == 2) op_pv.run(tP, tVc, o2);
            else op_pv.run(tP, tVc, o3);
        }
    }

    // 4. Normalize by l_row, apply optional Qwen4 sigmoid gate, write out[q0..q0+q_len, h0+gh, dk].
    auto tO = tensor<threadgroup float, extents<int, BD, BM>, tensor_inline>(tg_out, extents<int, BD, BM>());
    device const float4 *qg4 = reinterpret_cast<device const float4 *>(q_gate);
    device float4 *out4 = reinterpret_cast<device float4 *>(out);
    for (int dc = 0; dc < d_chunks; ++dc) {
        if (dc == 0) o0.store(tO);
        else if (dc == 1) o1.store(tO);
        else if (dc == 2) o2.store(tO);
        else o3.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint d4 = uint(dc) * 16u;
        for (uint idx = tid; idx < uint(BM * 16); idx += 256u) {
            uint r = idx >> 4;
            uint dl4 = idx & 15u;
            uint gh = (q_grp == 8u) ? (r >> 3) : (q_grp == 4u) ? (r >> 4) : 0u;
            uint r_loc = (q_grp == 8u) ? (r & 7u) : (q_grp == 4u) ? (r & 15u) : r;
            if (r_loc < q_len) {
                float denom = tg_l[r];
                float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                float4 y = reinterpret_cast<threadgroup const float4 *>(tg_out)[idx] * inv_l;
                uint h = h0 + gh;
                if (s.gate) {
                    float4 g = qg4[(ulong(q0 + r_loc) * 2u * s.heads + 2u * h + 1u) * dk4 + d4 + dl4];
                    y *= float4(logistic(g.x), logistic(g.y), logistic(g.z), logistic(g.w));
                }
                out4[(ulong(q0 + r_loc) * s.heads + h) * dk4 + d4 + dl4] = y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#elif __METAL_VERSION__ >= 310
// Metal 3 (macOS 15 / Apple7-9) hardware simdgroup_matrix (8x8) FlashAttention (24.75 KB SRAM).
inline void m3_flash_load_kv(device const half *kv_h,
                             threadgroup half *tg_kv,
                             uint k0, uint k_len, uint kv_stride,
                             ulong base_col, uint d0, uint tid) {
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(tg_kv);
    for (uint idx = tid; idx < 64u * 16u; idx += 256u) {
        uint r = idx >> 4;
        uint c4 = idx & 15u;
        if (r < k_len) {
            dst4[idx] = *reinterpret_cast<device const half4 *>(
                kv_h + ulong(k0 + r) * ulong(kv_stride) + base_col + d0 + c4 * 4u);
        } else {
            dst4[idx] = half4(0.0h);
        }
    }
}

inline void m3_flash_rescale_chunk(thread simdgroup_float8x8 (&o)[8],
                                   threadgroup float *tg_out,
                                   threadgroup const float *tg_alpha,
                                   uint sg, uint tid) {
    #pragma clang loop unroll(full)
    for (uint dn = 0; dn < 8u; ++dn) {
        simdgroup_store(o[dn], tg_out + (sg * 8u) * 64u + dn * 8u, 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float4 *tg_out4 = reinterpret_cast<threadgroup float4 *>(tg_out);
    for (uint idx = tid; idx < 64u * 16u; idx += 256u) {
        tg_out4[idx] *= tg_alpha[idx >> 4];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint dn = 0; dn < 8u; ++dn) {
        simdgroup_load(o[dn], tg_out + (sg * 8u) * 64u + dn * 8u, 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void m3_flash_pv_chunk(thread simdgroup_float8x8 (&o)[8],
                              threadgroup const half *tg_p,
                              threadgroup const half *tg_v,
                              uint sg) {
    for (uint kk = 0; kk < 64u; kk += 8u) {
        simdgroup_half8x8 pm;
        simdgroup_load(pm, tg_p + (sg * 8u) * 64u + kk, 64u);
        #pragma clang loop unroll(full)
        for (uint dn = 0; dn < 8u; ++dn) {
            simdgroup_half8x8 vm;
            simdgroup_load(vm, tg_v + kk * 64u + dn * 8u, 64u);
            simdgroup_multiply_accumulate(o[dn], pm, vm, o[dn]);
        }
    }
}

inline void m3_flash_store_chunk(thread const simdgroup_float8x8 (&o)[8],
                                 threadgroup float *tg_out,
                                 uint sg) {
    #pragma clang loop unroll(full)
    for (uint dn = 0; dn < 8u; ++dn) {
        simdgroup_store(o[dn], tg_out + (sg * 8u) * 64u + dn * 8u, 64u);
    }
}

kernel void prefill_gqa_flash_nax(constant PrefillGqaParams &s [[buffer(0)]],
                                  device half *kv_h [[buffer(1)]],
                                  device half *q_h [[buffer(2)]],
                                  device const float *q_gate [[buffer(3)]],
                                  device float *out [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BM = 64, BK = 64;
    threadgroup uint smem[4096];        // 16 KB: tg_s / tg_out float[64*64], aliased with tg_v half[64*64]
    threadgroup float *tg_s = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *tg_out = reinterpret_cast<threadgroup float *>(smem);
    threadgroup half *tg_v = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half tg_p[BM * BK];     // 8 KB: aliased with tg_k during Q @ K^T
    threadgroup float tg_m[BM];
    threadgroup float tg_l[BM];
    threadgroup float tg_alpha[BM];

    uint q_grp = s.pad;
    uint dk = s.dk;
    uint dk4 = dk >> 2;
    int d_chunks = int(dk / 64u);
    uint h0, q0, q_len, num_hgroups;
    if (q_grp == 8u) {
        num_hgroups = s.heads >> 3;
        h0 = group.x * 8u;
        q0 = group.y * 8u;
        if (group.x >= num_hgroups || q0 >= s.span) return;
        q_len = min(8u, s.span - q0);
    } else if (q_grp == 4u) {
        num_hgroups = s.heads >> 2;
        h0 = group.x * 4u;
        q0 = group.y * 16u;
        if (group.x >= num_hgroups || q0 >= s.span) return;
        q_len = min(16u, s.span - q0);
    } else {
        num_hgroups = s.heads;
        h0 = group.x;
        q0 = group.y * 64u;
        if (h0 >= s.heads || q0 >= s.span) return;
        q_len = min(64u, s.span - q0);
    }
    uint kv_h_idx = h0 / (s.heads / s.nk);
    uint kv_stride = 2u * s.nk * dk;
    ulong k_base = ulong(kv_h_idx * dk);
    ulong v_base = ulong((s.nk + kv_h_idx) * dk);
    float inv_sqrt_dk = rsqrt(float(dk));
    device const half *qh_base = q_h + ulong((group.y * num_hgroups + group.x) * 64u) * dk;

    if (tid < uint(BM)) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o0[8], o1[8], o2[8], o3[8];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i) {
        o0[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        o1[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        o2[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        o3[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint max_kv_len = s.pos + q0 + q_len;
    for (uint k0 = 0; k0 < max_kv_len; k0 += uint(BK)) {
        uint k_len = min(uint(BK), max_kv_len - k0);

        // 1. S = Q @ K^T using tg_p as temporary 8 KB K tile buffer.
        simdgroup_float8x8 s_acc[8];
        #pragma clang loop unroll(full)
        for (uint kn = 0; kn < 8u; ++kn) {
            s_acc[kn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (int dc = 0; dc < d_chunks; ++dc) {
            uint d0 = uint(dc) * 64u;
            m3_flash_load_kv(kv_h, tg_p, k0, k_len, kv_stride, k_base, d0, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < 64u; kk += 8u) {
                simdgroup_half8x8 qm;
                simdgroup_load(qm, qh_base + ulong(sg * 8u) * dk + d0 + kk, dk);
                #pragma clang loop unroll(full)
                for (uint kn = 0; kn < 8u; ++kn) {
                    simdgroup_half8x8 km;
                    simdgroup_load(km, tg_p + (kn * 8u) * 64u + kk, 64u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_acc[kn], qm, km, s_acc[kn]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (uint kn = 0; kn < 8u; ++kn) {
            simdgroup_store(s_acc[kn], tg_s + (sg * 8u) * 64u + kn * 8u, 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Causal mask + exact FP32 online softmax.
        for (uint r = sg; r < uint(BM); r += 8u) {
            uint r_loc = (q_grp == 8u) ? (r & 7u) : (q_grp == 4u) ? (r & 15u) : r;
            uint q_abs = s.pos + q0 + r_loc;
            uint ka = k0 + lane;
            uint kb = k0 + lane + 32u;
            bool va = (r_loc < q_len) && (lane < k_len) && (ka <= q_abs);
            bool vb = (r_loc < q_len) && (lane + 32u < k_len) && (kb <= q_abs);
            float sa = va ? (tg_s[r * 64u + lane] * inv_sqrt_dk) : -INFINITY;
            float sb = vb ? (tg_s[r * 64u + lane + 32u] * inv_sqrt_dk) : -INFINITY;
            float m_tile = simd_max(max(sa, sb));
            float m_old = tg_m[r];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float pa = (va && isfinite(m_new)) ? exp(sa - m_new) : 0.0f;
            float pb = (vb && isfinite(m_new)) ? exp(sb - m_new) : 0.0f;
            float l_tile = simd_sum(pa + pb);
            tg_p[r * 64u + lane] = half(pa);
            tg_p[r * 64u + lane + 32u] = half(pb);
            if (lane == 0) {
                tg_m[r] = m_new;
                tg_alpha[r] = alpha;
                tg_l[r] = tg_l[r] * alpha + l_tile;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale O accumulators via tg_out, then accumulate O += P @ V using tg_v (aliasing smem).
        if (k0 > 0u) {
            m3_flash_rescale_chunk(o0, tg_out, tg_alpha, sg, tid);
            if (d_chunks > 1) m3_flash_rescale_chunk(o1, tg_out, tg_alpha, sg, tid);
            if (d_chunks > 2) m3_flash_rescale_chunk(o2, tg_out, tg_alpha, sg, tid);
            if (d_chunks > 3) m3_flash_rescale_chunk(o3, tg_out, tg_alpha, sg, tid);
        }
        for (int dc = 0; dc < d_chunks; ++dc) {
            uint d0 = uint(dc) * 64u;
            m3_flash_load_kv(kv_h, tg_v, k0, k_len, kv_stride, v_base, d0, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dc == 0) m3_flash_pv_chunk(o0, tg_p, tg_v, sg);
            else if (dc == 1) m3_flash_pv_chunk(o1, tg_p, tg_v, sg);
            else if (dc == 2) m3_flash_pv_chunk(o2, tg_p, tg_v, sg);
            else m3_flash_pv_chunk(o3, tg_p, tg_v, sg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 4. Normalize by l_row, apply optional Qwen4 sigmoid gate, write out[q0..q0+q_len, h0+gh, dk].
    device const float4 *qg4 = reinterpret_cast<device const float4 *>(q_gate);
    device float4 *out4 = reinterpret_cast<device float4 *>(out);
    for (int dc = 0; dc < d_chunks; ++dc) {
        if (dc == 0) m3_flash_store_chunk(o0, tg_out, sg);
        else if (dc == 1) m3_flash_store_chunk(o1, tg_out, sg);
        else if (dc == 2) m3_flash_store_chunk(o2, tg_out, sg);
        else m3_flash_store_chunk(o3, tg_out, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint d4 = uint(dc) * 16u;
        for (uint idx = tid; idx < uint(BM * 16); idx += 256u) {
            uint r = idx >> 4;
            uint dl4 = idx & 15u;
            uint gh = (q_grp == 8u) ? (r >> 3) : (q_grp == 4u) ? (r >> 4) : 0u;
            uint r_loc = (q_grp == 8u) ? (r & 7u) : (q_grp == 4u) ? (r & 15u) : r;
            if (r_loc < q_len) {
                float denom = tg_l[r];
                float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                float4 y = reinterpret_cast<threadgroup const float4 *>(tg_out)[idx] * inv_l;
                uint h = h0 + gh;
                if (s.gate) {
                    float4 g = qg4[(ulong(q0 + r_loc) * 2u * s.heads + 2u * h + 1u) * dk4 + d4 + dl4];
                    y *= float4(logistic(g.x), logistic(g.y), logistic(g.z), logistic(g.w));
                }
                out4[(ulong(q0 + r_loc) * s.heads + h) * dk4 + d4 + dl4] = y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif // __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

// Batched top-k router selection for experts == 256, k <= 8, arbitrary M (1-bit error flag).
// Also converts inject logits -> 2 * sigmoid(logit / 4) and shared_gate -> sigmoid(shared_gate).
kernel void prefill_router_select_256(constant ResidentMoE &s [[buffer(0)]],
                                      device const float *logits [[buffer(1)]],
                                      device float *shared [[buffer(2)]],
                                      device float *inject [[buffer(3)]],
                                      device uint *out_ids [[buffer(4)]],
                                      device float *out_wts [[buffer(5)]],
                                      device atomic_uint *invalid [[buffer(6)]],
                                      constant uint &m [[buffer(7)]],
                                      uint token [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    if (token >= m) return;
    float sh_val = shared[token];
    bool bad = !isfinite(sh_val);
    float v[8];
    float local_max = -INFINITY;
    device const float *row_logits = logits + ulong(token) * 256u;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
        float lv = row_logits[i * 32u + lane];
        v[i] = lv;
        bad |= !isfinite(lv);
        local_max = max(local_max, lv);
    }
    if (simd_any(bad)) {
        if (lane == 0) atomic_fetch_or_explicit(invalid, 1u, memory_order_relaxed);
        return;
    }
    if (lane < 4u) {
        ulong i = ulong(token) * 4u + lane;
        inject[i] = 2.0f * logistic(inject[i] * 0.25f);
    }
    if (lane == 0) {
        shared[token] = logistic(sh_val);
    }
    float peak = simd_max(local_max);
    float e[8];
    float local_sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8; ++i) {
        e[i] = exp(v[i] - peak);
        local_sum += e[i];
    }
    float denom = simd_sum(local_sum);

    uint my_choice = 0u;
    float my_e = 0.0f;
    for (uint rank = 0; rank < s.k; ++rank) {
        float best = -INFINITY;
        uint best_i = 0;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            if (v[i] > best) { best = v[i]; best_i = i; }
        }
        uint best_id = best_i * 32u + lane;
        float gm = simd_max(best);
        uint winner = simd_min(best == gm ? best_id : 256u);
        uint win_lane = winner & 31u;
        float cand_e = e[0];
        for (uint i = 1; i < 8; ++i) { if (i == best_i) cand_e = e[i]; }
        float win_e = simd_shuffle(cand_e, ushort(win_lane));
        if (lane == win_lane) {
            for (uint i = 0; i < 8; ++i) { if (i == best_i) v[i] = -INFINITY; }
        }
        if (lane == rank) {
            my_choice = winner;
            my_e = win_e;
        }
    }
    float prob = (lane < s.k) ? (my_e / denom) : 0.0f;
    float mass = simd_sum(prob);
    if (lane < s.k) {
        ulong idx = ulong(token) * s.k + lane;
        out_ids[idx] = my_choice;
        out_wts[idx] = s.normalize ? (prob / mass) : prob;
    }
}

#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// Hardware Metal 4.1 Double-Buffered Hybrid TG-Dequant + FP16 NAX Grouped MoE gate+up+SiLU!
// Supports both 4-bit group-64 (G32=false) and 4-bit group-32 (G32=true) with zero duplication.
template <bool G32>
inline void prefill_moe_gate_up_u4_impl(device half *x_h,
                                        device const ResidentPlane *table,
                                        device const PrefillMoeTile *tiles,
                                        device half *h_out,
                                        constant PrefillMoeParams &p,
                                        threadgroup uint *smem,
                                        uint2 tgid,
                                        uint tid) {
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 4;
    threadgroup half *W_g  = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_u  = reinterpret_cast<threadgroup half *>(smem + 2048);
    threadgroup float *tg_c = reinterpret_cast<threadgroup float *>(smem);

    if (tgid.y >= p.num_tiles) return;
    PrefillMoeTile tile = tiles[tgid.y];
    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.hidden) - n0);
    int m0 = int(tile.slot_start);
    int m_len = int(tile.len);
    if (n_rem <= 0 || m_len <= 0) return;

    ResidentPlane plane = table[tile.expert_id];
    ulong elems = ulong(p.width) * p.hidden;
    ulong p_stride = G32 ? (elems / 32u) : (elems / 64u);
    device const uchar *g_u4 = reinterpret_cast<device const uchar *>(plane.gate);
    device const ushort *g_sc = reinterpret_cast<device const ushort *>(plane.gate + elems / 8u);
    device const ushort *g_bi = g_sc + p_stride;
    device const uchar *u_u4 = reinterpret_cast<device const uchar *>(plane.up);
    device const ushort *u_sc = reinterpret_cast<device const ushort *>(plane.up + elems / 8u);
    device const ushort *u_bi = u_sc + p_stride;

    int K = int(p.width);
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

    if (G32) prefill_load_u4_g32_tile(g_u4, g_sc, g_bi, W_g, n0, 0, p.hidden, p.width, tid);
    else     prefill_load_u4_tile(g_u4, g_sc, g_bi, W_g, n0, 0, p.hidden, p.width, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        op.run(tA, tWg, acc_g);
        if (G32) prefill_load_u4_g32_tile(u_u4, u_sc, u_bi, W_u, n0, k, p.hidden, p.width, tid);
        else     prefill_load_u4_tile(u_u4, u_sc, u_bi, W_u, n0, k, p.hidden, p.width, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tWu, acc_u);
        int next_k = k + BK;
        if (next_k < K) {
            if (G32) prefill_load_u4_g32_tile(g_u4, g_sc, g_bi, W_g, n0, next_k, p.hidden, p.width, tid);
            else     prefill_load_u4_tile(g_u4, g_sc, g_bi, W_g, n0, next_k, p.hidden, p.width, tid);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_c, extents<int, BN, BM>());
    acc_g.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half4 *h_out4 = reinterpret_cast<device half4 *>(h_out);
    uint h4 = p.hidden >> 2;
    uint n0_4 = uint(n0) >> 2;
    uint n_rem4 = uint(n_rem) >> 2;
    for (uint idx = tid; idx < uint(m_len) * 16u; idx += 128u) {
        uint r = idx >> 4;
        uint c4 = idx & 15u;
        if (c4 < n_rem4) {
            float4 v = reinterpret_cast<threadgroup const float4 *>(tg_c)[r * 16u + c4];
            h_out4[ulong(m0 + int(r)) * h4 + n0_4 + c4] = half4(v);
        }
    }
}

kernel void prefill_moe_gate_up_u4(device half *x_h [[buffer(0)]],
                                   device const float *x_sum [[buffer(1)]],
                                   device const ResidentPlane *table [[buffer(2)]],
                                   device const PrefillMoeTile *tiles [[buffer(3)]],
                                   device half *h_out [[buffer(4)]],
                                   device float *h_sum [[buffer(5)]],
                                   constant PrefillMoeParams &p [[buffer(6)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum; (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_gate_up_u4_impl<false>(x_h, table, tiles, h_out, p, smem, tgid, tid);
}

kernel void prefill_moe_gate_up_u4_g32(device half *x_h [[buffer(0)]],
                                       device const float *x_sum [[buffer(1)]],
                                       device const ResidentPlane *table [[buffer(2)]],
                                       device const PrefillMoeTile *tiles [[buffer(3)]],
                                       device half *h_out [[buffer(4)]],
                                       device float *h_sum [[buffer(5)]],
                                       constant PrefillMoeParams &p [[buffer(6)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum; (void)h_sum;
    threadgroup uint smem[4096];
    prefill_moe_gate_up_u4_impl<true>(x_h, table, tiles, h_out, p, smem, tgid, tid);
}

// Hardware Metal 4.1 Double-Buffered Hybrid TG-Dequant + FP16 NAX Grouped MoE down projection!
// Mode 0 = 4-bit g64, Mode 1 = 4-bit g32, Mode 2 = 5-bit g64.
template <int Mode>
inline void prefill_moe_down_impl(device half *h_in,
                                  device const ResidentPlane *table,
                                  device const PrefillMoeTile *tiles,
                                  device float *out,
                                  constant PrefillMoeParams &p,
                                  threadgroup half (*W_tg)[64 * 64],
                                  uint2 tgid,
                                  uint tid) {
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 4;

    if (tgid.y >= p.num_tiles) return;
    PrefillMoeTile tile = tiles[tgid.y];
    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.width) - n0);
    int m0 = int(tile.slot_start);
    int m_len = int(tile.len);
    if (n_rem <= 0 || m_len <= 0) return;

    ResidentPlane plane = table[tile.expert_id];
    ulong elems = ulong(p.hidden) * p.width;
    ulong w_words = (Mode == 2) ? ((elems / 32u) * 5u) : (elems / 8u);
    ulong p_stride = (Mode == 1) ? (elems / 32u) : (elems / 64u);
    device const uchar *d_w = reinterpret_cast<device const uchar *>(plane.down);
    device const ushort *d_sc = reinterpret_cast<device const ushort *>(plane.down + w_words);
    device const ushort *d_bi = d_sc + p_stride;

    int K = int(p.hidden);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        h_in + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[0], extents<int, BK, BN>());
    auto tW1 = tensor<threadgroup half, extents<int, BK, BN>, tensor_inline>(W_tg[1], extents<int, BK, BN>());
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    if constexpr (Mode == 2)      prefill_load_u5_tile(d_w, d_sc, d_bi, W_tg[0], n0, 0, p.width, p.hidden, tid);
    else if constexpr (Mode == 1) prefill_load_u4_g32_tile(d_w, d_sc, d_bi, W_tg[0], n0, 0, p.width, p.hidden, tid);
    else                          prefill_load_u4_tile(d_w, d_sc, d_bi, W_tg[0], n0, 0, p.width, p.hidden, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int buf = 0;
    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            h_in + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        if (buf == 0) op.run(tA, tW0, acc);
        else          op.run(tA, tW1, acc);
        int next_k = k + BK;
        if (next_k < K) {
            if constexpr (Mode == 2)      prefill_load_u5_tile(d_w, d_sc, d_bi, W_tg[buf ^ 1], n0, next_k, p.width, p.hidden, tid);
            else if constexpr (Mode == 1) prefill_load_u4_g32_tile(d_w, d_sc, d_bi, W_tg[buf ^ 1], n0, next_k, p.width, p.hidden, tid);
            else                          prefill_load_u4_tile(d_w, d_sc, d_bi, W_tg[buf ^ 1], n0, next_k, p.width, p.hidden, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tOut = tensor<device float, dextents<int, 2>, tensor_inline>(
        out + ulong(m0) * p.width + n0, dextents<int, 2>(n_rem, m_len), array<int, 2>{1, int(p.width)});
    acc.store(tOut);
}

kernel void prefill_moe_down_u4(device half *h_in [[buffer(0)]],
                                device const float *h_sum [[buffer(1)]],
                                device const ResidentPlane *table [[buffer(2)]],
                                device const PrefillMoeTile *tiles [[buffer(3)]],
                                device float *out [[buffer(4)]],
                                constant PrefillMoeParams &p [[buffer(5)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup half W_tg[2][64 * 64];
    prefill_moe_down_impl<0>(h_in, table, tiles, out, p, W_tg, tgid, tid);
}

kernel void prefill_moe_down_u4_g32(device half *h_in [[buffer(0)]],
                                    device const float *h_sum [[buffer(1)]],
                                    device const ResidentPlane *table [[buffer(2)]],
                                    device const PrefillMoeTile *tiles [[buffer(3)]],
                                    device float *out [[buffer(4)]],
                                    constant PrefillMoeParams &p [[buffer(5)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup half W_tg[2][64 * 64];
    prefill_moe_down_impl<1>(h_in, table, tiles, out, p, W_tg, tgid, tid);
}

kernel void prefill_moe_down_u5(device half *h_in [[buffer(0)]],
                                device const float *h_sum [[buffer(1)]],
                                device const ResidentPlane *table [[buffer(2)]],
                                device const PrefillMoeTile *tiles [[buffer(3)]],
                                device float *out [[buffer(4)]],
                                constant PrefillMoeParams &p [[buffer(5)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup half W_tg[2][64 * 64];
    prefill_moe_down_impl<2>(h_in, table, tiles, out, p, W_tg, tgid, tid);
}

// Hardware Metal 4.1 Double-Buffered Hybrid TG-Dequant + FP16 NAX fused shared-expert gate+up+SiLU!
// Supports both 4-bit g64 (Q8=false) and 8-bit g64 (Q8=true).
template <bool Q8>
inline void prefill_shared_gate_up_impl(device half *x_h,
                                        device const uchar *g_w,
                                        device const ushort *g_sc,
                                        device const ushort *g_bi,
                                        device const uchar *u_w,
                                        device const ushort *u_sc,
                                        device const ushort *u_bi,
                                        device half *sh_h,
                                        constant PrefillGemmParams &p,
                                        threadgroup uint *smem,
                                        uint2 tgid,
                                        uint tid) {
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 4;
    threadgroup half *W_g  = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_u  = reinterpret_cast<threadgroup half *>(smem + 2048);
    threadgroup float *tg_c = reinterpret_cast<threadgroup float *>(smem);

    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * BM;
    int m_len = min(BM, int(p.m) - m0);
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

    if (Q8) prefill_load_q8_tile(g_w, g_sc, g_bi, W_g, n0, 0, p.rows, p.cols, tid);
    else    prefill_load_u4_tile(g_w, g_sc, g_bi, W_g, n0, 0, p.rows, p.cols, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < K; k += BK) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
        op.run(tA, tWg, acc_g);
        if (Q8) prefill_load_q8_tile(u_w, u_sc, u_bi, W_u, n0, k, p.rows, p.cols, tid);
        else    prefill_load_u4_tile(u_w, u_sc, u_bi, W_u, n0, k, p.rows, p.cols, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tWu, acc_u);
        int next_k = k + BK;
        if (next_k < K) {
            if (Q8) prefill_load_q8_tile(g_w, g_sc, g_bi, W_g, n0, next_k, p.rows, p.cols, tid);
            else    prefill_load_u4_tile(g_w, g_sc, g_bi, W_g, n0, next_k, p.rows, p.cols, tid);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_c, extents<int, BN, BM>());
    acc_g.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half4 *sh_h4 = reinterpret_cast<device half4 *>(sh_h);
    uint h4 = p.rows >> 2;
    uint n0_4 = uint(n0) >> 2;
    uint n_rem4 = uint(n_rem) >> 2;
    for (uint idx = tid; idx < uint(m_len) * 16u; idx += 128u) {
        uint r = idx >> 4;
        uint c4 = idx & 15u;
        if (c4 < n_rem4) {
            float4 v = reinterpret_cast<threadgroup const float4 *>(tg_c)[r * 16u + c4];
            sh_h4[ulong(m0 + int(r)) * h4 + n0_4 + c4] = half4(v);
        }
    }
}

kernel void prefill_shared_gate_up_u4(device half *x_h [[buffer(0)]],
                                      device const float *x_sum [[buffer(1)]],
                                      device uchar *g_u4 [[buffer(2)]],
                                      device const ushort *g_sc [[buffer(3)]],
                                      device const ushort *g_bi [[buffer(4)]],
                                      device uchar *u_u4 [[buffer(5)]],
                                      device const ushort *u_sc [[buffer(6)]],
                                      device const ushort *u_bi [[buffer(7)]],
                                      device half *sh_h [[buffer(8)]],
                                      device float *sh_sum [[buffer(9)]],
                                      constant PrefillGemmParams &p [[buffer(10)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum; (void)sh_sum;
    threadgroup uint smem[4096];
    prefill_shared_gate_up_impl<false>(x_h, g_u4, g_sc, g_bi, u_u4, u_sc, u_bi, sh_h, p, smem, tgid, tid);
}

kernel void prefill_shared_gate_up_q8(device half *x_h [[buffer(0)]],
                                      device const float *x_sum [[buffer(1)]],
                                      device const uchar *g_u8 [[buffer(2)]],
                                      device const ushort *g_sc [[buffer(3)]],
                                      device const ushort *g_bi [[buffer(4)]],
                                      device const uchar *u_u8 [[buffer(5)]],
                                      device const ushort *u_sc [[buffer(6)]],
                                      device const ushort *u_bi [[buffer(7)]],
                                      device half *sh_h [[buffer(8)]],
                                      device float *sh_sum [[buffer(9)]],
                                      constant PrefillGemmParams &p [[buffer(10)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    (void)x_sum; (void)sh_sum;
    threadgroup uint smem[4096];
    prefill_shared_gate_up_impl<true>(x_h, g_u8, g_sc, g_bi, u_u8, u_sc, u_bi, sh_h, p, smem, tgid, tid);
}
#elif __METAL_VERSION__ >= 310
// Metal 3 (macOS 15 / Apple7-9) hardware simdgroup_matrix (8x8) Grouped MoE & Shared Expert kernels.
template <bool G32>
inline void m3_prefill_moe_gate_up_u4_impl(device half *x_h,
                                           device const ResidentPlane *table,
                                           device const PrefillMoeTile *tiles,
                                           device half *h_out,
                                           constant PrefillMoeParams &p,
                                           threadgroup uint *smem,
                                           uint2 tgid,
                                           uint tid,
                                           uint sg) {
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);

    if (tgid.y >= p.num_tiles) return;
    PrefillMoeTile tile = tiles[tgid.y];
    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.hidden) - n0);
    int m0 = int(tile.slot_start);
    int m_len = int(tile.len);
    if (n_rem <= 0 || m_len <= 0) return;

    ResidentPlane plane = table[tile.expert_id];
    ulong elems = ulong(p.width) * p.hidden;
    ulong p_stride = G32 ? (elems / 32u) : (elems / 64u);
    device const uchar *g_u4 = reinterpret_cast<device const uchar *>(plane.gate);
    device const ushort *g_sc = reinterpret_cast<device const ushort *>(plane.gate + elems / 8u);
    device const ushort *g_bi = g_sc + p_stride;
    device const uchar *u_u4 = reinterpret_cast<device const uchar *>(plane.up);
    device const ushort *u_sc = reinterpret_cast<device const ushort *>(plane.up + elems / 8u);
    device const ushort *u_bi = u_sc + p_stride;

    simdgroup_float8x8 acc_g[4][4], acc_u[4][4];
    m3_zero_acc(acc_g);
    m3_zero_acc(acc_u);
    int K = int(p.width);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile(x_h, A_tg, m0, m_len, k, p.width, tid);
        if (G32) prefill_load_u4_g32_tile(g_u4, g_sc, g_bi, W_tg, n0, k, p.hidden, p.width, tid);
        else     prefill_load_u4_tile(g_u4, g_sc, g_bi, W_tg, n0, k, p.hidden, p.width, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc_g, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (G32) prefill_load_u4_g32_tile(u_u4, u_sc, u_bi, W_tg, n0, k, p.hidden, p.width, tid);
        else     prefill_load_u4_tile(u_u4, u_sc, u_bi, W_tg, n0, k, p.hidden, p.width, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc_u, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    m3_store_swiglu_h_64x64(acc_g, acc_u, smem, h_out, m0, m_len, n0, n_rem, p.hidden, sg, tid);
}

kernel void prefill_moe_gate_up_u4(device half *x_h [[buffer(0)]],
                                   device const float *x_sum [[buffer(1)]],
                                   device const ResidentPlane *table [[buffer(2)]],
                                   device const PrefillMoeTile *tiles [[buffer(3)]],
                                   device half *h_out [[buffer(4)]],
                                   device float *h_sum [[buffer(5)]],
                                   constant PrefillMoeParams &p [[buffer(6)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)x_sum; (void)h_sum;
    threadgroup uint smem[4096];
    m3_prefill_moe_gate_up_u4_impl<false>(x_h, table, tiles, h_out, p, smem, tgid, tid, sg);
}

kernel void prefill_moe_gate_up_u4_g32(device half *x_h [[buffer(0)]],
                                       device const float *x_sum [[buffer(1)]],
                                       device const ResidentPlane *table [[buffer(2)]],
                                       device const PrefillMoeTile *tiles [[buffer(3)]],
                                       device half *h_out [[buffer(4)]],
                                       device float *h_sum [[buffer(5)]],
                                       constant PrefillMoeParams &p [[buffer(6)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)x_sum; (void)h_sum;
    threadgroup uint smem[4096];
    m3_prefill_moe_gate_up_u4_impl<true>(x_h, table, tiles, h_out, p, smem, tgid, tid, sg);
}

template <int Mode>
inline void m3_prefill_moe_down_impl(device half *h_in,
                                     device const ResidentPlane *table,
                                     device const PrefillMoeTile *tiles,
                                     device float *out,
                                     constant PrefillMoeParams &p,
                                     threadgroup uint *smem,
                                     uint2 tgid,
                                     uint tid,
                                     uint sg) {
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);

    if (tgid.y >= p.num_tiles) return;
    PrefillMoeTile tile = tiles[tgid.y];
    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.width) - n0);
    int m0 = int(tile.slot_start);
    int m_len = int(tile.len);
    if (n_rem <= 0 || m_len <= 0) return;

    ResidentPlane plane = table[tile.expert_id];
    ulong elems = ulong(p.hidden) * p.width;
    ulong w_words = (Mode == 2) ? ((elems / 32u) * 5u) : (elems / 8u);
    ulong p_stride = (Mode == 1) ? (elems / 32u) : (elems / 64u);
    device const uchar *d_w = reinterpret_cast<device const uchar *>(plane.down);
    device const ushort *d_sc = reinterpret_cast<device const ushort *>(plane.down + w_words);
    device const ushort *d_bi = d_sc + p_stride;

    simdgroup_float8x8 acc[4][4];
    m3_zero_acc(acc);
    int K = int(p.hidden);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile(h_in, A_tg, m0, m_len, k, p.hidden, tid);
        if constexpr (Mode == 2)      prefill_load_u5_tile(d_w, d_sc, d_bi, W_tg, n0, k, p.width, p.hidden, tid);
        else if constexpr (Mode == 1) prefill_load_u4_g32_tile(d_w, d_sc, d_bi, W_tg, n0, k, p.width, p.hidden, tid);
        else                          prefill_load_u4_tile(d_w, d_sc, d_bi, W_tg, n0, k, p.width, p.hidden, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    m3_store_f32_64x64(acc, reinterpret_cast<threadgroup float *>(smem), out, m0, m_len, n0, n_rem, p.width, sg, tid);
}

kernel void prefill_moe_down_u4(device half *h_in [[buffer(0)]],
                                device const float *h_sum [[buffer(1)]],
                                device const ResidentPlane *table [[buffer(2)]],
                                device const PrefillMoeTile *tiles [[buffer(3)]],
                                device float *out [[buffer(4)]],
                                constant PrefillMoeParams &p [[buffer(5)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup uint smem[4096];
    m3_prefill_moe_down_impl<0>(h_in, table, tiles, out, p, smem, tgid, tid, sg);
}

kernel void prefill_moe_down_u4_g32(device half *h_in [[buffer(0)]],
                                    device const float *h_sum [[buffer(1)]],
                                    device const ResidentPlane *table [[buffer(2)]],
                                    device const PrefillMoeTile *tiles [[buffer(3)]],
                                    device float *out [[buffer(4)]],
                                    constant PrefillMoeParams &p [[buffer(5)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup uint smem[4096];
    m3_prefill_moe_down_impl<1>(h_in, table, tiles, out, p, smem, tgid, tid, sg);
}

kernel void prefill_moe_down_u5(device half *h_in [[buffer(0)]],
                                device const float *h_sum [[buffer(1)]],
                                device const ResidentPlane *table [[buffer(2)]],
                                device const PrefillMoeTile *tiles [[buffer(3)]],
                                device float *out [[buffer(4)]],
                                constant PrefillMoeParams &p [[buffer(5)]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)h_sum;
    threadgroup uint smem[4096];
    m3_prefill_moe_down_impl<2>(h_in, table, tiles, out, p, smem, tgid, tid, sg);
}

template <bool Q8>
inline void m3_prefill_shared_gate_up_impl(device half *x_h,
                                           device const uchar *g_w,
                                           device const ushort *g_sc,
                                           device const ushort *g_bi,
                                           device const uchar *u_w,
                                           device const ushort *u_sc,
                                           device const ushort *u_bi,
                                           device half *sh_h,
                                           constant PrefillGemmParams &p,
                                           threadgroup uint *smem,
                                           uint2 tgid,
                                           uint tid,
                                           uint sg) {
    threadgroup half *A_tg = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *W_tg = reinterpret_cast<threadgroup half *>(smem + 2048);

    int n0 = int(tgid.x) * 64;
    int n_rem = min(64, int(p.rows) - n0);
    int m0 = int(tgid.y) * 64;
    int m_len = min(64, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;

    simdgroup_float8x8 acc_g[4][4], acc_u[4][4];
    m3_zero_acc(acc_g);
    m3_zero_acc(acc_u);
    int K = int(p.cols);
    for (int k = 0; k < K; k += 64) {
        m3_load_a_tile(x_h, A_tg, m0, m_len, k, p.cols, tid);
        if (Q8) prefill_load_q8_tile(g_w, g_sc, g_bi, W_tg, n0, k, p.rows, p.cols, tid);
        else    prefill_load_u4_tile(g_w, g_sc, g_bi, W_tg, n0, k, p.rows, p.cols, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc_g, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (Q8) prefill_load_q8_tile(u_w, u_sc, u_bi, W_tg, n0, k, p.rows, p.cols, tid);
        else    prefill_load_u4_tile(u_w, u_sc, u_bi, W_tg, n0, k, p.rows, p.cols, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m3_mma_64x64(A_tg, W_tg, acc_u, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    m3_store_swiglu_h_64x64(acc_g, acc_u, smem, sh_h, m0, m_len, n0, n_rem, p.rows, sg, tid);
}

kernel void prefill_shared_gate_up_u4(device half *x_h [[buffer(0)]],
                                      device const float *x_sum [[buffer(1)]],
                                      device uchar *g_u4 [[buffer(2)]],
                                      device const ushort *g_sc [[buffer(3)]],
                                      device const ushort *g_bi [[buffer(4)]],
                                      device uchar *u_u4 [[buffer(5)]],
                                      device const ushort *u_sc [[buffer(6)]],
                                      device const ushort *u_bi [[buffer(7)]],
                                      device half *sh_h [[buffer(8)]],
                                      device float *sh_sum [[buffer(9)]],
                                      constant PrefillGemmParams &p [[buffer(10)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)x_sum; (void)sh_sum;
    threadgroup uint smem[4096];
    m3_prefill_shared_gate_up_impl<false>(x_h, g_u4, g_sc, g_bi, u_u4, u_sc, u_bi, sh_h, p, smem, tgid, tid, sg);
}

kernel void prefill_shared_gate_up_q8(device half *x_h [[buffer(0)]],
                                      device const float *x_sum [[buffer(1)]],
                                      device const uchar *g_u8 [[buffer(2)]],
                                      device const ushort *g_sc [[buffer(3)]],
                                      device const ushort *g_bi [[buffer(4)]],
                                      device const uchar *u_u8 [[buffer(5)]],
                                      device const ushort *u_sc [[buffer(6)]],
                                      device const ushort *u_bi [[buffer(7)]],
                                      device half *sh_h [[buffer(8)]],
                                      device float *sh_sum [[buffer(9)]],
                                      constant PrefillGemmParams &p [[buffer(10)]],
                                      uint2 tgid [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)x_sum; (void)sh_sum;
    threadgroup uint smem[4096];
    m3_prefill_shared_gate_up_impl<true>(x_h, g_u8, g_sc, g_bi, u_u8, u_sc, u_bi, sh_h, p, smem, tgid, tid, sg);
}
#endif // __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

// Initialize accum[tok_offset..tok_offset+m, width] = shared_scale * shared_out.
kernel void prefill_scale_init(device float *accum [[buffer(0)]],
                               device const float *shared_out [[buffer(1)]],
                               device const float *shared_scale [[buffer(2)]],
                               constant uint3 &params [[buffer(3)]], // (m, width, tok_offset)
                               uint2 gid [[thread_position_in_grid]]) {
    uint col = gid.x, r = gid.y;
    if (r >= params.x || col >= params.y) return;
    uint tok = params.z + r;
    accum[ulong(tok) * params.y + col] = shared_scale[tok] * shared_out[ulong(r) * params.y + col];
}

struct PrefillWaveAddParams {
    uint P, width, k, slot_base, slot_end;
};

// Add a wave of routed expert outputs into accum[0..P, width] deterministically (no atomics!).
// Pre-filters active slots in [slot_base, slot_end): skips untouched tokens completely (zero DRAM
// traffic for idle waves!) and uses coalesced float4 loads/stores.
kernel void prefill_moe_wave_add(device float4 *accum4 [[buffer(0)]],
                                 device const float4 *moe_out4 [[buffer(1)]],
                                 device const uint *tok_slots [[buffer(2)]],
                                 device const float *sorted_wt [[buffer(3)]],
                                 constant PrefillWaveAddParams &params [[buffer(4)]],
                                 uint token [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    uint P = params.P, w4 = params.width >> 2, k = params.k;
    uint sb = params.slot_base, se = params.slot_end;
    if (token >= P) return;
    device const uint *slots = tok_slots + ulong(token) * k;
    uint act_sl[8];
    float act_wt[8];
    uint n_act = 0u;
    for (uint j = 0; j < k; ++j) {
        uint sl = slots[j];
        if (sl >= sb && sl < se) {
            act_sl[n_act] = sl - sb;
            act_wt[n_act] = sorted_wt[sl];
            ++n_act;
        }
    }
    if (n_act == 0u) return;
    device float4 *dst = accum4 + ulong(token) * w4;
    for (uint col = tid; col < w4; col += 256u) {
        float4 sum = dst[col];
        for (uint j = 0; j < n_act; ++j) {
            sum += act_wt[j] * moe_out4[ulong(act_sl[j]) * w4 + col];
        }
        dst[col] = sum;
    }
}

// Inject final MoE output accum[0..P, width] into 4-stream residual streams[0..P, 4, width].
kernel void prefill_accum_inject(device float4 *streams4 [[buffer(0)]],
                                 device const float4 *accum4 [[buffer(1)]],
                                 device const float *inject [[buffer(2)]],
                                 constant uint2 &params [[buffer(3)]], // (P, width)
                                 uint token [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    uint P = params.x, w4 = params.y >> 2;
    if (token >= P) return;
    float inj0 = inject[ulong(token) * 4u + 0u];
    float inj1 = inject[ulong(token) * 4u + 1u];
    float inj2 = inject[ulong(token) * 4u + 2u];
    float inj3 = inject[ulong(token) * 4u + 3u];
    device const float4 *src = accum4 + ulong(token) * w4;
    device float4 *s0 = streams4 + ulong(token) * 4u * w4;
    for (uint col = tid; col < w4; col += 256u) {
        float4 v = src[col];
        s0[col] += inj0 * v;
        s0[w4 + col] += inj1 * v;
        s0[2u * w4 + col] += inj2 * v;
        s0[3u * w4 + col] += inj3 * v;
    }
}

// Deterministic lock-free combine of top-k expert outputs + shared expert -> 4-stream residual inject!
// Grid: (M, 1, 1), threads: 256.
kernel void prefill_moe_combine_inject(device float *streams [[buffer(0)]],
                                       device const float *moe_out [[buffer(1)]],
                                       device const uint *tok_to_slot [[buffer(2)]],
                                       device const float *sorted_wt [[buffer(3)]],
                                       device const float *shared_out [[buffer(4)]],
                                       device const float *shared_scale [[buffer(5)]],
                                       device const float *inject [[buffer(6)]],
                                       constant uint4 &params [[buffer(7)]], // (M, width, k, mode: 0=full, 1=wave_init, 2=wave_add, 3=wave_finish)
                                       device float *accum [[buffer(8)]],
                                       uint token [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    uint m = params.x, width = params.y, k = params.z, mode = params.w;
    if (token >= m) return;
    float sh_s = shared_scale[token];
    float inj0 = inject[ulong(token) * 4u + 0u];
    float inj1 = inject[ulong(token) * 4u + 1u];
    float inj2 = inject[ulong(token) * 4u + 2u];
    float inj3 = inject[ulong(token) * 4u + 3u];
    device const uint *slots = tok_to_slot + ulong(token) * k;
    for (uint col = tid; col < width; col += 256u) {
        float sum = (mode == 0u || mode == 1u) ? (sh_s * shared_out[ulong(token) * width + col])
                                               : accum[ulong(token) * width + col];
        for (uint j = 0; j < k; ++j) {
            uint sl = slots[j];
            if (sl != 0xffffffffu) {
                sum += sorted_wt[sl] * moe_out[ulong(sl) * width + col];
            }
        }
        if (mode == 1u || mode == 2u) {
            accum[ulong(token) * width + col] = sum;
        } else {
            ulong base = ulong(token) * 4u * width + col;
            streams[base + 0u * width] += inj0 * sum;
            streams[base + 1u * width] += inj1 * sum;
            streams[base + 2u * width] += inj2 * sum;
            streams[base + 3u * width] += inj3 * sum;
        }
    }
}
