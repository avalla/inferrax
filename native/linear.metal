#include <metal_stdlib>
#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Layout {
    uint cols, bits, group, format;
    ulong weight_stride, param_stride;
    float silu_scale;
    uint lane_tile;
};

inline float finish_row(float sum, float silu_scale) {
    if (silu_scale == 0) return sum;
    float x = sum * silu_scale;
    return x * (1.0f / (1.0f + exp(-x)));
}

// One SIMD group per 512 vocabulary entries. Ordered integer keys preserve
// subnormals, tie both signed zeros, and make any nonfinite logit win so the
// host rejects the row. Padding sorts below every finite value.
kernel void greedy_tiles(device const uint *logits [[buffer(0)]],
                         device uint2 *tiles [[buffer(1)]], constant uint &vocab [[buffer(2)]],
                         uint2 group [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint best = 0, token = vocab;
    uint start = group.x * 512;
    for (uint id = start + lane; id < min(start + 512, vocab); id += 32) {
        uint bits = logits[group.y * vocab + id];
        uint absbits = bits & 0x7fffffffu;
        uint key = absbits >= 0x7f800000u ? 0xffffffffu :
                   (bits > 0x80000000u ? ~bits : (absbits | 0x80000000u));
        if (key > best) { best = key; token = id; }
    }
    uint peak = simd_max(best);
    uint winner = simd_min(best == peak ? token : vocab);
    if (lane == 0) tiles[group.y * grid.x + group.x] = uint2(peak, winner);
}

// Whole gate/up grids are contiguous in [input, hidden] order. The down
// projection consumes the result directly, even when several rows share it.
kernel void swiglu(device const float *gate [[buffer(0)]],
                   device const float *up [[buffer(1)]],
                   device float *hidden [[buffer(2)]],
                   device atomic_uint *invalid [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    float g = gate[i], u = up[i];
    float v = finish_row(g, 1.0f) * u;
    if (!isfinite(g) || !isfinite(u) || !isfinite(v)) {
        atomic_store_explicit(invalid, 1u, memory_order_relaxed);
    }
    hidden[i] = v;
}

inline float read_float(device const uchar *data, ulong index, uint format) {
    if (format == 0) return reinterpret_cast<device const float *>(data)[index];
    ushort value = reinterpret_cast<device const ushort *>(data)[index];
    return format == 1 ? float(as_type<half>(value)) : as_type<float>(uint(value) << 16);
}

// One SIMD group per (row, input), including widths not divisible by 32.
// The grid's x extent is the current fragment's output stride; y selects input.
kernel void dense_gemv(device const float *x [[buffer(0)]],
                       device const uchar *weights [[buffer(1)]],
                       device float *y [[buffer(2)]],
                       constant Layout &s [[buffer(3)]],
                       uint3 position [[threadgroup_position_in_grid]],
                       uint3 grid [[threadgroups_per_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint row = position.x;
    x += ulong(position.y) * s.cols;
    y += ulong(position.y) * grid.x;
    device const uchar *w = weights + row * s.weight_stride;
    float sum = 0;
    if (s.format == 2 && (s.cols & 127u) == 0u && (s.weight_stride & 7u) == 0u) {
        auto w4 = reinterpret_cast<device const ushort4 *>(w);
        auto x4 = reinterpret_cast<device const float4 *>(x);
        uint cols4 = s.cols >> 2;
        for (uint c4 = lane; c4 < cols4; c4 += 32) {
            ushort4 bv = w4[c4];
#if __METAL_VERSION__ >= 310
            float4 wv = float4(as_type<bfloat4>(bv));
#else
            float4 wv = float4(as_type<float>(uint(bv.x) << 16), as_type<float>(uint(bv.y) << 16),
                               as_type<float>(uint(bv.z) << 16), as_type<float>(uint(bv.w) << 16));
#endif
            sum += dot(wv, x4[c4]);
        }
    } else if (s.format == 0 && (s.cols & 127u) == 0u && (s.weight_stride & 15u) == 0u) {
        auto w4 = reinterpret_cast<device const float4 *>(w);
        auto x4 = reinterpret_cast<device const float4 *>(x);
        uint cols4 = s.cols >> 2;
        for (uint c4 = lane; c4 < cols4; c4 += 32) {
            sum += dot(w4[c4], x4[c4]);
        }
    } else {
        for (ulong col = lane; col < s.cols; col += 32) {
            sum += read_float(w, col, s.format) * x[col];
        }
    }
    float result = simd_sum(sum);
    if (lane == 0) y[row] = finish_row(result, s.silu_scale);
}

// Fetch one contiguous SIMD stripe (128 bytes) and redistribute the packed
// codes to the same lanes as the column-strided reference. Each lane still
// accumulates in ascending column order, including across parameter groups.
template <uint Bits>
inline float affine64_dot(device const float *x, device const uint *words,
                          device const ushort *scales, device const ushort *biases,
                          uint cols, uint lane) {
    constexpr uint codes = 32 / Bits;
    uint shift = (lane % codes) * Bits;
    float sum = 0;
    for (uint col = 0; col < cols; col += 32 * codes) {
        uint packed = words[col / codes + lane];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < codes; j += 2) {
            uint group = col / 64 + j / 2;
            float a = as_type<float>(uint(scales[group]) << 16);
            float b = as_type<float>(uint(biases[group]) << 16);
            uint src = j * Bits + lane / codes;
            uint lo = simd_shuffle(packed, ushort(src));
            uint hi = simd_shuffle(packed, ushort(src + Bits));
            sum += (float((lo >> shift) & ((1u << Bits) - 1)) * a + b) * x[col + j * 32 + lane];
            sum += (float((hi >> shift) & ((1u << Bits) - 1)) * a + b) * x[col + (j + 1) * 32 + lane];
        }
    }
    return simd_sum(sum);
}

// Packed parameters are BF16 bit patterns. Keep them packed in 16-bit lanes
// to halve register pressure across wide tiles, widening each scalar on use.
inline float unpack_bf16_1(ushort bits) {
#if __METAL_VERSION__ >= 310
    return float(as_type<bfloat>(bits));
#else
    return as_type<float>(uint(bits) << 16);
#endif
}

// Sequential 8-bit BF16 group-64 dot product (native MLX/SafeTensors layout).
// Each lane owns 8 contiguous bytes in ONE group (g = col/64 + (lane>>3)):
// 1 coalesced 8-byte uint2 weight load + 1 scale/bias + 2 float4 X loads.
// Supports any cols % 256 == 0 (768, 1536, 2048, 3072, 4096, 6144, 8192, 12288).
struct Seq8Row {
    device const uint2 *words;
    device const ushort *scales, *biases;
};

inline Seq8Row seq8_row(device const uchar *weights, device const ushort *scales,
                        device const ushort *biases, uint cols, uint row) {
    ulong offset = ulong(row) * cols;
    return {reinterpret_cast<device const uint2 *>(weights + offset),
            scales + offset / 64, biases + offset / 64};
}

template <uint R, uint N, uint S = 1>
inline void seq8_dot_at(device const float *x, thread const uint (&inputs)[N],
                        thread const Seq8Row (&rows)[R], uint cols, uint lane,
                        thread float (&sum)[N][R]) {
    uint lg = lane >> 3;
    uint cols4 = cols >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    for (uint col = 0; col < cols; col += 256 * S) {
        uint2 pk[S][R];
        float sc[S][R], bi[S][R];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) {
            uint wi = (col >> 3) + k * 32 + lane;
            uint gi = (col >> 6) + k * 4 + lg;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < R; ++r) {
                pk[k][r] = rows[r].words[wi];
                sc[k][r] = unpack_bf16_1(rows[r].scales[gi]);
                bi[k][r] = unpack_bf16_1(rows[r].biases[gi]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) {
            uint xoff4 = ((col >> 2) + k * 64) + lane * 2;
            if constexpr (N == 1) {
                float4 xa = x4[ulong(inputs[0]) * cols4 + xoff4];
                float4 xb = x4[ulong(inputs[0]) * cols4 + xoff4 + 1];
                #pragma clang loop unroll(full)
                for (uint r = 0; r < R; ++r) {
                    uint2 p = pk[k][r];
                    float4 wa = fma(float4(as_type<uchar4>(p.x)), sc[k][r], bi[k][r]);
                    float4 wb = fma(float4(as_type<uchar4>(p.y)), sc[k][r], bi[k][r]);
                    sum[0][r] += dot(wa, xa) + dot(wb, xb);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint r = 0; r < R; ++r) {
                    uint2 p = pk[k][r];
                    float4 wa = fma(float4(as_type<uchar4>(p.x)), sc[k][r], bi[k][r]);
                    float4 wb = fma(float4(as_type<uchar4>(p.y)), sc[k][r], bi[k][r]);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < N; ++i) {
                        float4 xa = x4[ulong(inputs[i]) * cols4 + xoff4];
                        float4 xb = x4[ulong(inputs[i]) * cols4 + xoff4 + 1];
                        sum[i][r] += dot(wa, xa) + dot(wb, xb);
                    }
                }
            }
        }
    }
    for (uint i = 0; i < N; ++i)
        for (uint r = 0; r < R; ++r) sum[i][r] = simd_sum(sum[i][r]);
}

template <uint R, uint N, uint S = 1>
inline void seq8_dot(device const float *x, thread const Seq8Row (&rows)[R],
                     uint cols, uint lane, thread float (&sum)[N][R]) {
    uint inputs[N];
    for (uint i = 0; i < N; ++i) inputs[i] = i;
    seq8_dot_at<R, N, S>(x, inputs, rows, cols, lane, sum);
}

template <uint R, uint N, uint S = 1>
inline void seq8_tile(device const float *x, device const uchar *weights, device float *y,
                      constant Layout &s, device const ushort *scales, device const ushort *biases,
                      uint rows, uint lane) {
    float sum[N][R] = {};
    Seq8Row tile[R];
    for (uint r = 0; r < R; ++r) tile[r] = seq8_row(weights, scales, biases, s.cols, r);
    seq8_dot<R, N, S>(x, tile, s.cols, lane, sum);
    if (lane == 0) {
        for (uint i = 0; i < N; ++i)
            for (uint r = 0; r < R; ++r) y[ulong(i) * rows + r] = finish_row(sum[i][r], s.silu_scale);
    }
}

// Sequential 3-bit BF16 group-64 dot product (native MLX/SafeTensors layout).
// 256 weights = 4 groups = 24 uint32 words (96 bytes). Lanes 0..23 issue one
// coalesced burst and 2 simd_shuffles give every lane its 8 contiguous 3-bit
// codes (24 bits) all inside ONE group (g = col/64 + (lane>>3)).
struct Seq3Row {
    device const uint *words;
    device const ushort *scales, *biases;
};

inline Seq3Row seq3_row(device const uint *words, device const ushort *scales,
                        device const ushort *biases, uint cols, uint row) {
    return {words + ulong(row) * ((cols >> 5) * 3u),
            scales + ulong(row) * (cols >> 6),
            biases + ulong(row) * (cols >> 6)};
}

inline uint seq3_extract(uint raw, uint lane) {
    uint blk = lane >> 2;
    uint sub = lane & 3u;
    uint idx0 = blk * 3u + ((sub * 3u) >> 2);
    uint lo = simd_shuffle(raw, ushort(idx0));
    uint hi = simd_shuffle(raw, ushort(idx0 + 1u));
    uint sh = (sub * 24u) & 31u;
    return (sh == 0u) ? lo : ((lo >> sh) | (hi << (32u - sh)));
}

template <uint R, uint N, uint S = 1>
inline void seq3_dot_at(device const float *x, thread const uint (&inputs)[N],
                        thread const Seq3Row (&rows)[R], uint cols, uint lane,
                        thread float (&sum)[N][R]) {
    uint lg = lane >> 3;
    uint cols4 = cols >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    for (uint col = 0; col < cols; col += 256 * S) {
        uint raw[S][R];
        float sc[S][R], bi[S][R];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) {
            uint wb = ((col + k * 256u) >> 5) * 3u;
            uint gi = (col >> 6) + k * 4 + lg;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < R; ++r) {
                raw[k][r] = (lane < 24u) ? rows[r].words[wb + lane] : 0u;
                sc[k][r] = unpack_bf16_1(rows[r].scales[gi]);
                bi[k][r] = unpack_bf16_1(rows[r].biases[gi]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) {
            uint xoff4 = ((col >> 2) + k * 64) + lane * 2;
            if constexpr (N == 1) {
                float4 xa = x4[ulong(inputs[0]) * cols4 + xoff4];
                float4 xb = x4[ulong(inputs[0]) * cols4 + xoff4 + 1];
                float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                #pragma clang loop unroll(full)
                for (uint r = 0; r < R; ++r) {
                    uint p = seq3_extract(raw[k][r], lane);
                    float d = dot(float4(p & 7u, (p >> 3) & 7u, (p >> 6) & 7u, (p >> 9) & 7u), xa)
                            + dot(float4((p >> 12) & 7u, (p >> 15) & 7u, (p >> 18) & 7u, (p >> 21) & 7u), xb);
                    sum[0][r] = fma(d, sc[k][r], fma(sx, bi[k][r], sum[0][r]));
                }
            } else {
                float sx[N];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(inputs[i]) * cols4 + xoff4];
                    float4 xb = x4[ulong(inputs[i]) * cols4 + xoff4 + 1];
                    sx[i] = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                }
                #pragma clang loop unroll(full)
                for (uint r = 0; r < R; ++r) {
                    uint p = seq3_extract(raw[k][r], lane);
                    float4 ca = float4(p & 7u, (p >> 3) & 7u, (p >> 6) & 7u, (p >> 9) & 7u);
                    float4 cb = float4((p >> 12) & 7u, (p >> 15) & 7u, (p >> 18) & 7u, (p >> 21) & 7u);
                    float s_r = sc[k][r], b_r = bi[k][r];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < N; ++i) {
                        float4 xa = x4[ulong(inputs[i]) * cols4 + xoff4];
                        float4 xb = x4[ulong(inputs[i]) * cols4 + xoff4 + 1];
                        float d = dot(ca, xa) + dot(cb, xb);
                        sum[i][r] = fma(d, s_r, fma(sx[i], b_r, sum[i][r]));
                    }
                }
            }
        }
    }
    for (uint i = 0; i < N; ++i)
        for (uint r = 0; r < R; ++r) sum[i][r] = simd_sum(sum[i][r]);
}

template <uint R, uint N, uint S = 1>
inline void seq3_dot(device const float *x, thread const Seq3Row (&rows)[R],
                     uint cols, uint lane, thread float (&sum)[N][R]) {
    uint inputs[N];
    for (uint i = 0; i < N; ++i) inputs[i] = i;
    seq3_dot_at<R, N, S>(x, inputs, rows, cols, lane, sum);
}

struct Seq2Row {
    device const uint *words;
    device const ushort *scales, *biases;
};

inline Seq2Row seq2_row(device const uint *words, device const ushort *scales,
                        device const ushort *biases, uint cols, uint row) {
    return {words + ulong(row) * (cols >> 4),
            scales + ulong(row) * (cols >> 6),
            biases + ulong(row) * (cols >> 6)};
}

template <uint R, uint N, uint S = 1>
inline void seq2_dot_at(device const float *x, thread const uint (&inputs)[N],
                        thread const Seq2Row (&rows)[R], uint cols, uint lane,
                        thread float (&sum)[N][R]) {
    uint lg = lane >> 3;
    uint word_in_blk = lane >> 1;
    uint bit_shift = (lane & 1u) * 16u;
    uint cols4 = cols >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    for (uint col = 0; col < cols; col += 256u * S) {
        uint raw[S][R];
        float sc[S][R], bi[S][R];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) {
            uint wb = (col + k * 256u) >> 4;
            uint gi = (col >> 6) + k * 4u + lg;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < R; ++r) {
                raw[k][r] = rows[r].words[wb + word_in_blk];
                sc[k][r] = unpack_bf16_1(rows[r].scales[gi]);
                bi[k][r] = unpack_bf16_1(rows[r].biases[gi]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) {
            uint xoff4 = ((col >> 2) + k * 64u) + lane * 2u;
            if constexpr (N == 1) {
                float4 xa = x4[ulong(inputs[0]) * cols4 + xoff4];
                float4 xb = x4[ulong(inputs[0]) * cols4 + xoff4 + 1u];
                float sx = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                #pragma clang loop unroll(full)
                for (uint r = 0; r < R; ++r) {
                    uint p = raw[k][r] >> bit_shift;
                    float d = dot(float4(p & 3u, (p >> 2) & 3u, (p >> 4) & 3u, (p >> 6) & 3u), xa)
                            + dot(float4((p >> 8) & 3u, (p >> 10) & 3u, (p >> 12) & 3u, (p >> 14) & 3u), xb);
                    sum[0][r] = fma(d, sc[k][r], fma(sx, bi[k][r], sum[0][r]));
                }
            } else {
                float sx[N];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(inputs[i]) * cols4 + xoff4];
                    float4 xb = x4[ulong(inputs[i]) * cols4 + xoff4 + 1u];
                    sx[i] = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                }
                #pragma clang loop unroll(full)
                for (uint r = 0; r < R; ++r) {
                    uint p = raw[k][r] >> bit_shift;
                    float4 ca = float4(p & 3u, (p >> 2) & 3u, (p >> 4) & 3u, (p >> 6) & 3u);
                    float4 cb = float4((p >> 8) & 3u, (p >> 10) & 3u, (p >> 12) & 3u, (p >> 14) & 3u);
                    float s_r = sc[k][r], b_r = bi[k][r];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < N; ++i) {
                        float4 xa = x4[ulong(inputs[i]) * cols4 + xoff4];
                        float4 xb = x4[ulong(inputs[i]) * cols4 + xoff4 + 1u];
                        float d = dot(ca, xa) + dot(cb, xb);
                        sum[i][r] = fma(d, s_r, fma(sx[i], b_r, sum[i][r]));
                    }
                }
            }
        }
    }
    for (uint i = 0; i < N; ++i)
        for (uint r = 0; r < R; ++r) sum[i][r] = simd_sum(sum[i][r]);
}

template <uint R, uint N, uint S = 1>
inline void seq2_dot(device const float *x, thread const Seq2Row (&rows)[R],
                     uint cols, uint lane, thread float (&sum)[N][R]) {
    uint inputs[N];
    for (uint i = 0; i < N; ++i) inputs[i] = i;
    seq2_dot_at<R, N, S>(x, inputs, rows, cols, lane, sum);
}

template <uint R, uint N, uint S = 1>
inline void seq3_tile(device const float *x, device const uint *words, device float *y,
                      constant Layout &s, device const ushort *scales, device const ushort *biases,
                      uint rows, uint lane) {
    float sum[N][R] = {};
    Seq3Row tile[R];
    for (uint r = 0; r < R; ++r) tile[r] = seq3_row(words, scales, biases, s.cols, r);
    seq3_dot<R, N, S>(x, tile, s.cols, lane, sum);
    if (lane == 0) {
        for (uint i = 0; i < N; ++i)
            for (uint r = 0; r < R; ++r) y[ulong(i) * rows + r] = finish_row(sum[i][r], s.silu_scale);
    }
}

// Packed 4-bit BF16 group64 buffers already contain each lane's eight
// codes in ascending column order. Reuse an activation across R output
// rows and one decoded weight across N inputs. Each group of four BF16
// parameters is aligned to eight bytes because cols is divisible by 256.
struct PackedRow {
    device const uint *words;
    device const ushort4 *scales, *biases;
};

inline PackedRow packed_row(device const uint *words, device const ushort *scales,
                            device const ushort *biases, uint cols, uint row) {
    ulong offset = ulong(row) * cols;
    return {words + offset / 8, reinterpret_cast<device const ushort4 *>(scales + offset / 64),
            reinterpret_cast<device const ushort4 *>(biases + offset / 64)};
}

// For long rows with few independent outputs, issue the loads for S stripes
// together, but still accumulate each lane's columns in their original order.
template <uint R, uint N, uint S = 1>
inline void lane_dot_at(device const float *x, thread const uint (&inputs)[N], thread const PackedRow (&rows)[R],
                        uint cols, uint lane, thread float (&sum)[N][R]) {
    for (uint col = 0; col < cols; col += 256 * S) {
        uint packed[S][R];
        ushort4 scale[S][R], bias[S][R];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) for (uint r = 0; r < R; ++r) {
            packed[k][r] = rows[r].words[col / 8 + k * 32 + lane];
            scale[k][r] = rows[r].scales[col / 256 + k];
            bias[k][r] = rows[r].biases[col / 256 + k];
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8 * S; j += 2) {
            uint k = j / 8, group = j % 8 / 2;
            float2 weight[R];
            for (uint r = 0; r < R; ++r) {
                uint p = packed[k][r] >> ((j % 8) * 4);
                weight[r] = float2(p & 15u, (p >> 4) & 15u) * unpack_bf16_1(scale[k][r][group])
                          + unpack_bf16_1(bias[k][r][group]);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                uint index = inputs[i] * cols + col + j * 32 + lane;
                float a = x[index], b = x[index + 32];
                for (uint r = 0; r < R; ++r) {
                    sum[i][r] += weight[r].x * a;
                    sum[i][r] += weight[r].y * b;
                }
            }
        }
    }
    for (uint i = 0; i < N; ++i)
        for (uint r = 0; r < R; ++r) sum[i][r] = simd_sum(sum[i][r]);
}

template <uint R, uint N, uint S = 1>
inline void lane_dot(device const float *x, thread const PackedRow (&rows)[R],
                     uint cols, uint lane, thread float (&sum)[N][R]) {
    uint inputs[N];
    for (uint i = 0; i < N; ++i) inputs[i] = i;
    lane_dot_at<R, N, S>(x, inputs, rows, cols, lane, sum);
}

// Sequential uint4 BF16 group-64 dot product (native MLX/SafeTensors layout,
// zero emlx_pack_lanes CPU repacking, directly compatible with Metal 4.1
// hardware uint4b_format NAX). Each lane owns 8 contiguous nibbles all in ONE
// group (g = col/64 + (lane>>3)): 1 scale/bias unpack per lane + 2 float4 X loads.
struct Seq4Row {
    device const uint *words;
    device const ushort *scales, *biases;
};

inline Seq4Row seq4_row(device const uint *words, device const ushort *scales,
                        device const ushort *biases, uint cols, uint row) {
    ulong offset = ulong(row) * cols;
    return {words + offset / 8, scales + offset / 64, biases + offset / 64};
}

template <uint R, uint N, uint S = 1>
inline void seq4_dot_at(device const float *x, thread const uint (&inputs)[N],
                        thread const Seq4Row (&rows)[R], uint cols, uint lane,
                        thread float (&sum)[N][R]) {
    uint lg = lane >> 3;
    uint cols4 = cols >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    for (uint col = 0; col < cols; col += 256 * S) {
        uint pk[S][R];
        float sc[S][R], bi[S][R];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) {
            uint wi = (col >> 3) + k * 32 + lane;
            uint gi = (col >> 6) + k * 4 + lg;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < R; ++r) {
                pk[k][r] = rows[r].words[wi];
                sc[k][r] = unpack_bf16_1(rows[r].scales[gi]);
                bi[k][r] = unpack_bf16_1(rows[r].biases[gi]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) {
            uint xoff4 = ((col >> 2) + k * 64) + lane * 2;
            if constexpr (N == 1) {
                float4 xa = x4[ulong(inputs[0]) * cols4 + xoff4];
                float4 xb = x4[ulong(inputs[0]) * cols4 + xoff4 + 1];
                #pragma clang loop unroll(full)
                for (uint r = 0; r < R; ++r) {
                    uint p = pk[k][r];
                    float4 wa = fma(float4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), sc[k][r], bi[k][r]);
                    float4 wb = fma(float4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), sc[k][r], bi[k][r]);
                    sum[0][r] += dot(wa, xa) + dot(wb, xb);
                }
            } else if constexpr (R <= 2) {
                float4 wa[R], wb[R];
                #pragma clang loop unroll(full)
                for (uint r = 0; r < R; ++r) {
                    uint p = pk[k][r];
                    wa[r] = fma(float4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), sc[k][r], bi[k][r]);
                    wb[r] = fma(float4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), sc[k][r], bi[k][r]);
                }
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(inputs[i]) * cols4 + xoff4];
                    float4 xb = x4[ulong(inputs[i]) * cols4 + xoff4 + 1];
                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < R; ++r) {
                        sum[i][r] += dot(wa[r], xa) + dot(wb[r], xb);
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint r = 0; r < R; ++r) {
                    uint p = pk[k][r];
                    float4 wa = fma(float4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), sc[k][r], bi[k][r]);
                    float4 wb = fma(float4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), sc[k][r], bi[k][r]);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < N; ++i) {
                        float4 xa = x4[ulong(inputs[i]) * cols4 + xoff4];
                        float4 xb = x4[ulong(inputs[i]) * cols4 + xoff4 + 1];
                        sum[i][r] += dot(wa, xa) + dot(wb, xb);
                    }
                }
            }
        }
    }
    for (uint i = 0; i < N; ++i)
        for (uint r = 0; r < R; ++r) sum[i][r] = simd_sum(sum[i][r]);
}

template <uint R, uint N, uint S = 1>
inline void seq4_dot(device const float *x, thread const Seq4Row (&rows)[R],
                     uint cols, uint lane, thread float (&sum)[N][R]) {
    uint inputs[N];
    for (uint i = 0; i < N; ++i) inputs[i] = i;
    seq4_dot_at<R, N, S>(x, inputs, rows, cols, lane, sum);
}

template <uint R, uint N, uint S = 1>
inline void seq4_tile(device const float *x, device const uint *words, device float *y,
                      constant Layout &s, device const ushort *scales, device const ushort *biases,
                      uint rows, uint lane) {
    float sum[N][R] = {};
    Seq4Row tile[R];
    for (uint r = 0; r < R; ++r) tile[r] = seq4_row(words, scales, biases, s.cols, r);
    seq4_dot<R, N, S>(x, tile, s.cols, lane, sum);
    if (lane == 0) {
        for (uint i = 0; i < N; ++i)
            for (uint r = 0; r < R; ++r) y[i * rows + r] = finish_row(sum[i][r], s.silu_scale);
    }
}

template <uint R, uint N, uint S = 1>
inline void lane_tile(device const float *x, device const uint *words, device float *y,
                      constant Layout &s, device const ushort *scales, device const ushort *biases,
                      uint rows, uint lane) {
    seq4_tile<R, N, S>(x, words, y, s, scales, biases, rows, lane);
}

constant uint PairTile [[function_constant(0)]];

kernel void affine_lanes(device const float *x [[buffer(0)]],
                         device const uint *words [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant Layout &s [[buffer(3)]],
                         device const ushort *scales [[buffer(4)]],
                         device const ushort *biases [[buffer(5)]],
                         uint3 pos [[thread_position_in_grid]], uint3 grid [[threads_per_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint row = pos.x / 32, rows = grid.x / 32, first = pos.y * PairTile;
    x += first * s.cols;
    y += first * rows + row;
    words += ulong(row) * (s.cols / 8);
    scales += ulong(row) * (s.cols / 64);
    biases += ulong(row) * (s.cols / 64);
    if (PairTile == 12) lane_tile<1, 12>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 11) lane_tile<1, 11>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 10) lane_tile<1, 10>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 9) lane_tile<1, 9>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 8) lane_tile<1, 8>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 7) lane_tile<1, 7>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 6) lane_tile<1, 6>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 5) lane_tile<1, 5>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 4) lane_tile<1, 4>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 3) lane_tile<1, 3>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 2) {
        if (s.cols >= 4096 && s.cols % 1024 == 0 && rows <= 512)
            lane_tile<1, 2, 2>(x, words, y, s, scales, biases, rows, lane);
        else lane_tile<1, 2>(x, words, y, s, scales, biases, rows, lane);
    } else {
        if (s.cols % 1024 == 0)
            lane_tile<1, 1, 4>(x, words, y, s, scales, biases, rows, lane);
        else lane_tile<1, 1>(x, words, y, s, scales, biases, rows, lane);
    }
}

kernel void affine_pairs(device const float *x [[buffer(0)]],
                         device const uint *words [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant Layout &s [[buffer(3)]],
                         device const ushort *scales [[buffer(4)]],
                         device const ushort *biases [[buffer(5)]],
                         uint3 pos [[thread_position_in_grid]], uint3 grid [[threads_per_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint row = pos.x / 32 * 2, rows = grid.x / 32 * 2, first = pos.y * PairTile;
    x += first * s.cols;
    y += first * rows + row;
    words += ulong(row) * (s.cols / 8);
    scales += ulong(row) * (s.cols / 64);
    biases += ulong(row) * (s.cols / 64);
    if (PairTile == 8) lane_tile<2, 8>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 7) lane_tile<2, 7>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 6) lane_tile<2, 6>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 5) lane_tile<2, 5>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 4) lane_tile<2, 4>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 3) lane_tile<2, 3>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 2) {
        if (s.cols % 512 == 0) lane_tile<2, 2, 2>(x, words, y, s, scales, biases, rows, lane);
        else lane_tile<2, 2>(x, words, y, s, scales, biases, rows, lane);
    } else {
        if (s.cols % 512 == 0) lane_tile<2, 1, 2>(x, words, y, s, scales, biases, rows, lane);
        else lane_tile<2, 1>(x, words, y, s, scales, biases, rows, lane);
    }
}

// Low-register 4-row sequential uint4 dequant-once row-outer dot product:
// unpacks wa/wb ONCE per row (only 8 live weight floats, zero inner unpacks, 460 GB/s at M=4).
template <uint N>
inline void lane_dot_4_lowreg(device const float *x, device const uint *words,
                              device const ushort *scales, device const ushort *biases,
                              uint cols, uint lane, thread float (&sum)[N][4]) {
    ulong ws = cols >> 3;
    ulong ps = cols >> 6;
    uint lg = lane >> 3;
    uint cols4 = cols >> 2;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    for (uint col = 0; col < cols; col += 256) {
        uint wi = (col >> 3) + lane;
        uint gi = (col >> 6) + lg;
        uint p[4] = { words[wi], words[ws + wi], words[2 * ws + wi], words[3 * ws + wi] };
        uint xoff4 = (col >> 2) + lane * 2;
        if constexpr (N >= 2) {
            float s0 = unpack_bf16_1(scales[gi]), b0 = unpack_bf16_1(biases[gi]);
            float s1 = unpack_bf16_1(scales[ps + gi]), b1 = unpack_bf16_1(biases[ps + gi]);
            float s2 = unpack_bf16_1(scales[2 * ps + gi]), b2 = unpack_bf16_1(biases[2 * ps + gi]);
            float s3 = unpack_bf16_1(scales[3 * ps + gi]), b3 = unpack_bf16_1(biases[3 * ps + gi]);
            half4 q0a = half4(p[0] & 15u, (p[0] >> 4) & 15u, (p[0] >> 8) & 15u, (p[0] >> 12) & 15u);
            half4 q0b = half4((p[0] >> 16) & 15u, (p[0] >> 20) & 15u, (p[0] >> 24) & 15u, p[0] >> 28);
            half4 q1a = half4(p[1] & 15u, (p[1] >> 4) & 15u, (p[1] >> 8) & 15u, (p[1] >> 12) & 15u);
            half4 q1b = half4((p[1] >> 16) & 15u, (p[1] >> 20) & 15u, (p[1] >> 24) & 15u, p[1] >> 28);
            half4 q2a = half4(p[2] & 15u, (p[2] >> 4) & 15u, (p[2] >> 8) & 15u, (p[2] >> 12) & 15u);
            half4 q2b = half4((p[2] >> 16) & 15u, (p[2] >> 20) & 15u, (p[2] >> 24) & 15u, p[2] >> 28);
            half4 q3a = half4(p[3] & 15u, (p[3] >> 4) & 15u, (p[3] >> 8) & 15u, (p[3] >> 12) & 15u);
            half4 q3b = half4((p[3] >> 16) & 15u, (p[3] >> 20) & 15u, (p[3] >> 24) & 15u, p[3] >> 28);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < N; ++i) {
                float4 xa = x4[ulong(i) * cols4 + xoff4];
                float4 xb = x4[ulong(i) * cols4 + xoff4 + 1];
                float sx = (xa.x + xa.y) + (xa.z + xa.w) + (xb.x + xb.y) + (xb.z + xb.w);
                sum[i][0] = fma(dot(float4(q0a), xa) + dot(float4(q0b), xb), s0, fma(sx, b0, sum[i][0]));
                sum[i][1] = fma(dot(float4(q1a), xa) + dot(float4(q1b), xb), s1, fma(sx, b1, sum[i][1]));
                sum[i][2] = fma(dot(float4(q2a), xa) + dot(float4(q2b), xb), s2, fma(sx, b2, sum[i][2]));
                sum[i][3] = fma(dot(float4(q3a), xa) + dot(float4(q3b), xb), s3, fma(sx, b3, sum[i][3]));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                uint pk = p[r];
                float sc = unpack_bf16_1(scales[r * ps + gi]);
                float bi = unpack_bf16_1(biases[r * ps + gi]);
                float4 wa = fma(float4(pk & 15u, (pk >> 4) & 15u, (pk >> 8) & 15u, (pk >> 12) & 15u), sc, bi);
                float4 wb = fma(float4((pk >> 16) & 15u, (pk >> 20) & 15u, (pk >> 24) & 15u, pk >> 28), sc, bi);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(i) * cols4 + xoff4];
                    float4 xb = x4[ulong(i) * cols4 + xoff4 + 1];
                    sum[i][r] += dot(wa, xa) + dot(wb, xb);
                }
            }
        }
    }
    for (uint i = 0; i < N; ++i)
        for (uint r = 0; r < 4; ++r) sum[i][r] = simd_sum(sum[i][r]);
}

template <uint N>
inline void lane_tile_4_lowreg(device const float *x, device const uint *words, device float *y,
                               constant Layout &s, device const ushort *scales, device const ushort *biases,
                               uint rows, uint lane) {
    float sum[N][4] = {};
    lane_dot_4_lowreg<N>(x, words, scales, biases, s.cols, lane, sum);
    if (lane == 0) {
        for (uint i = 0; i < N; ++i)
            for (uint r = 0; r < 4; ++r) y[i * rows + r] = finish_row(sum[i][r], s.silu_scale);
    }
}

// Four output rows per SIMD for multi-row 4-bit projections (N = 2..=6): halves
// L1/L2 activation-read traffic while remaining bit-identical to affine_pairs.
kernel void affine_quads(device const float *x [[buffer(0)]],
                         device const uint *words [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant Layout &s [[buffer(3)]],
                         device const ushort *scales [[buffer(4)]],
                         device const ushort *biases [[buffer(5)]],
                         uint3 pos [[thread_position_in_grid]], uint3 grid [[threads_per_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32) * 4, rows = (grid.x / 32) * 4, first = pos.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * rows + row;
    words += ulong(row) * (s.cols / 8);
    scales += ulong(row) * (s.cols / 64);
    biases += ulong(row) * (s.cols / 64);
    if (PairTile == 8) lane_tile_4_lowreg<8>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 7) lane_tile_4_lowreg<7>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 6) lane_tile_4_lowreg<6>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 5) lane_tile_4_lowreg<5>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 4) lane_tile_4_lowreg<4>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 3) lane_tile_4_lowreg<3>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 2) lane_tile_4_lowreg<2>(x, words, y, s, scales, biases, rows, lane);
    else lane_tile_4_lowreg<1>(x, words, y, s, scales, biases, rows, lane);
}

// Model-agnostic fused multi-projection primitives: execute 2..=4 direct-packed
// 4-bit group-64 projections sharing the same input x in a single GPU dispatch
// via Tier-2 GPU pointers (e.g., DeltaNet qkv+z+b+a, GQA q+k+v, HC down+inject).
// Bit-identical to independent affine_pairs / affine_lanes_k4 calls.
struct MultiTarget {
    device const uint *words;
    device const ushort *scales;
    device const ushort *biases;
    uint out_off;
    uint rows;
    uint row_prefix;
    float silu_scale;
};

struct MultiShape {
    uint cols, count, inputs, total_rows;
    MultiTarget targets[4];
};

template <uint N>
inline void multi_pairs_run(device const float *x, device float *staging_f,
                            constant MultiShape &s, uint row, uint lane) {
    uint t = 0;
    if (s.count > 1 && row >= s.targets[1].row_prefix) t = 1;
    if (s.count > 2 && row >= s.targets[2].row_prefix) t = 2;
    if (s.count > 3 && row >= s.targets[3].row_prefix) t = 3;
    MultiTarget tgt = s.targets[t];
    uint local_row = row - tgt.row_prefix;
    Seq4Row tile[2] = {
        seq4_row(tgt.words, tgt.scales, tgt.biases, s.cols, local_row),
        seq4_row(tgt.words, tgt.scales, tgt.biases, s.cols, local_row + 1),
    };
    float sum[N][2] = {};
    if (N <= 2 && s.cols % 512 == 0) seq4_dot<2, N, 2>(x, tile, s.cols, lane, sum);
    else seq4_dot<2, N>(x, tile, s.cols, lane, sum);
    if (lane == 0) {
        device float *y = staging_f + tgt.out_off + local_row;
        for (uint i = 0; i < N; ++i) {
            y[ulong(i) * tgt.rows + 0] = finish_row(sum[i][0], tgt.silu_scale);
            y[ulong(i) * tgt.rows + 1] = finish_row(sum[i][1], tgt.silu_scale);
        }
    }
}

kernel void affine_multi_pairs(device const float *x [[buffer(0)]],
                               device float *staging_f [[buffer(1)]],
                               constant MultiShape &s [[buffer(2)]],
                               uint3 pos [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32) * 2;
    if (row >= s.total_rows) return;
    if (PairTile == 8) multi_pairs_run<8>(x, staging_f, s, row, lane);
    else if (PairTile == 7) multi_pairs_run<7>(x, staging_f, s, row, lane);
    else if (PairTile == 6) multi_pairs_run<6>(x, staging_f, s, row, lane);
    else if (PairTile == 5) multi_pairs_run<5>(x, staging_f, s, row, lane);
    else if (PairTile == 4) multi_pairs_run<4>(x, staging_f, s, row, lane);
    else if (PairTile == 3) multi_pairs_run<3>(x, staging_f, s, row, lane);
    else if (PairTile == 2) multi_pairs_run<2>(x, staging_f, s, row, lane);
    else multi_pairs_run<1>(x, staging_f, s, row, lane);
}

// Four output rows per SIMD (low-register float4 weight-once, S=2 unrolled when
// cols % 512 == 0) for fused multi-projections at M = 2..=4: halves L1/L2
// activation reads and overlaps two 256-col weight bursts under MTLMathModeSafe.
template <uint N>
inline void multi_quads_run(device const float *x, device float *staging_f,
                            constant MultiShape &s, uint row, uint lane) {
    uint t = 0;
    if (s.count > 1 && row >= s.targets[1].row_prefix) t = 1;
    if (s.count > 2 && row >= s.targets[2].row_prefix) t = 2;
    if (s.count > 3 && row >= s.targets[3].row_prefix) t = 3;
    MultiTarget tgt = s.targets[t];
    uint local_row = row - tgt.row_prefix;
    ulong ws = s.cols >> 3, ps = s.cols >> 6;
    uint lg = lane >> 3, cols4 = s.cols >> 2;
    device const uint *w = tgt.words + ulong(local_row) * ws;
    device const ushort *sc = tgt.scales + ulong(local_row) * ps;
    device const ushort *bi = tgt.biases + ulong(local_row) * ps;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][4] = {};
    if (s.cols % 512 == 0) {
        for (uint col = 0; col < s.cols; col += 512) {
            uint wi0 = (col >> 3) + lane, wi1 = wi0 + 32u;
            uint gi0 = (col >> 6) + lg, gi1 = gi0 + 4u;
            uint pkA[4] = { w[wi0], w[ws + wi0], w[2 * ws + wi0], w[3 * ws + wi0] };
            uint pkB[4] = { w[wi1], w[ws + wi1], w[2 * ws + wi1], w[3 * ws + wi1] };
            uint xoff0 = (col >> 2) + lane * 2u;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                uint p = pkA[r];
                float sv = unpack_bf16_1(sc[r * ps + gi0]);
                float bv = unpack_bf16_1(bi[r * ps + gi0]);
                float4 wa = fma(float4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), sv, bv);
                float4 wb = fma(float4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), sv, bv);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(i) * cols4 + xoff0];
                    float4 xb = x4[ulong(i) * cols4 + xoff0 + 1u];
                    sum[i][r] += dot(wa, xa) + dot(wb, xb);
                }
            }
            uint xoff1 = xoff0 + 64u;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                uint p = pkB[r];
                float sv = unpack_bf16_1(sc[r * ps + gi1]);
                float bv = unpack_bf16_1(bi[r * ps + gi1]);
                float4 wa = fma(float4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), sv, bv);
                float4 wb = fma(float4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), sv, bv);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(i) * cols4 + xoff1];
                    float4 xb = x4[ulong(i) * cols4 + xoff1 + 1u];
                    sum[i][r] += dot(wa, xa) + dot(wb, xb);
                }
            }
        }
    } else {
        for (uint col = 0; col < s.cols; col += 256) {
            uint wi = (col >> 3) + lane, gi = (col >> 6) + lg;
            uint pk[4] = { w[wi], w[ws + wi], w[2 * ws + wi], w[3 * ws + wi] };
            float sv[4] = { unpack_bf16_1(sc[gi]), unpack_bf16_1(sc[ps + gi]),
                            unpack_bf16_1(sc[2 * ps + gi]), unpack_bf16_1(sc[3 * ps + gi]) };
            float bv[4] = { unpack_bf16_1(bi[gi]), unpack_bf16_1(bi[ps + gi]),
                            unpack_bf16_1(bi[2 * ps + gi]), unpack_bf16_1(bi[3 * ps + gi]) };
            uint xoff = (col >> 2) + lane * 2;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) {
                uint p = pk[r];
                float4 wa = fma(float4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), sv[r], bv[r]);
                float4 wb = fma(float4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), sv[r], bv[r]);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < N; ++i) {
                    float4 xa = x4[ulong(i) * cols4 + xoff];
                    float4 xb = x4[ulong(i) * cols4 + xoff + 1];
                    sum[i][r] += dot(wa, xa) + dot(wb, xb);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < N; ++i) {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) sum[i][r] = simd_sum(sum[i][r]);
    }
    if (lane == 0) {
        device float *y = staging_f + tgt.out_off + local_row;
        for (uint i = 0; i < N; ++i) {
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 4; ++r) y[ulong(i) * tgt.rows + r] = finish_row(sum[i][r], tgt.silu_scale);
        }
    }
}

kernel void affine_multi_quads(device const float *x [[buffer(0)]],
                               device float *staging_f [[buffer(1)]],
                               constant MultiShape &s [[buffer(2)]],
                               uint3 pos [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32) * 4;
    if (row >= s.total_rows) return;
    if (PairTile == 8) multi_quads_run<8>(x, staging_f, s, row, lane);
    else if (PairTile == 7) multi_quads_run<7>(x, staging_f, s, row, lane);
    else if (PairTile == 6) multi_quads_run<6>(x, staging_f, s, row, lane);
    else if (PairTile == 5) multi_quads_run<5>(x, staging_f, s, row, lane);
    else if (PairTile == 4) multi_quads_run<4>(x, staging_f, s, row, lane);
    else if (PairTile == 3) multi_quads_run<3>(x, staging_f, s, row, lane);
    else if (PairTile == 2) multi_quads_run<2>(x, staging_f, s, row, lane);
    else multi_quads_run<1>(x, staging_f, s, row, lane);
}

template <uint N, uint S>
inline void multi_k4_run(device const float *x, device float *staging_f,
                         constant MultiShape &s, uint row, uint lane, uint sg,
                         threadgroup float (*partials)[8]) {
    uint t = 0;
    if (s.count > 1 && row >= s.targets[1].row_prefix) t = 1;
    if (s.count > 2 && row >= s.targets[2].row_prefix) t = 2;
    if (s.count > 3 && row >= s.targets[3].row_prefix) t = 3;
    MultiTarget tgt = s.targets[t];
    uint local_row = row - tgt.row_prefix;
    uint chunk = s.cols / 4;
    uint start = sg * chunk;
    uint lg = lane >> 3, cols4 = s.cols >> 2;
    Seq4Row pr = seq4_row(tgt.words, tgt.scales, tgt.biases, s.cols, local_row);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N] = {};
    for (uint col = start; col < start + chunk; col += 256 * S) {
        uint pk[S];
        float sc[S], bi[S];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) {
            pk[k] = pr.words[(col >> 3) + k * 32 + lane];
            uint gi = (col >> 6) + k * 4 + lg;
            sc[k] = unpack_bf16_1(pr.scales[gi]);
            bi[k] = unpack_bf16_1(pr.biases[gi]);
        }
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) {
            uint p = pk[k];
            float4 wa = fma(float4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), sc[k], bi[k]);
            float4 wb = fma(float4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), sc[k], bi[k]);
            uint xoff4 = ((col >> 2) + k * 64) + lane * 2;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < N; ++m) {
                float4 xa = x4[ulong(m) * cols4 + xoff4];
                float4 xb = x4[ulong(m) * cols4 + xoff4 + 1];
                sum[m] += dot(wa, xa) + dot(wb, xb);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        float sg_val = simd_sum(sum[m]);
        if (lane == 0) partials[sg][m] = sg_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < N) {
        float total = (partials[0][lane] + partials[1][lane]) + (partials[2][lane] + partials[3][lane]);
        staging_f[tgt.out_off + ulong(lane) * tgt.rows + local_row] = finish_row(total, tgt.silu_scale);
    }
}

kernel void affine_multi_k4(device const float *x [[buffer(0)]],
                            device float *staging_f [[buffer(1)]],
                            constant MultiShape &s [[buffer(2)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][8];
    if (row >= s.total_rows) return;
    if (PairTile == 8) multi_k4_run<8, 1>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 7) multi_k4_run<7, 1>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 6) multi_k4_run<6, 1>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 5) multi_k4_run<5, 1>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 4) multi_k4_run<4, 1>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 3) multi_k4_run<3, 1>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 2) multi_k4_run<2, 2>(x, staging_f, s, row, lane, sg, partials);
    else multi_k4_run<1, 4>(x, staging_f, s, row, lane, sg, partials);
}

// Two adjacent rows per 4-SIMD threadgroup for wide-K multi-projections (N = 2..=8):
// halves L1/L2 activation-read traffic while preserving exact 4-chunk reduction order.
template <uint N>
inline void multi_k4_r2_run(device const float *x, device float *staging_f,
                            constant MultiShape &s, uint row, uint lane, uint sg,
                            threadgroup float (*partials)[8][2]) {
    uint t = 0;
    if (s.count > 1 && row >= s.targets[1].row_prefix) t = 1;
    if (s.count > 2 && row >= s.targets[2].row_prefix) t = 2;
    if (s.count > 3 && row >= s.targets[3].row_prefix) t = 3;
    MultiTarget tgt = s.targets[t];
    uint local_row = row - tgt.row_prefix;
    uint chunk = s.cols / 4;
    uint start = sg * chunk;
    uint lg = lane >> 3, cols4 = s.cols >> 2;
    Seq4Row r0 = seq4_row(tgt.words, tgt.scales, tgt.biases, s.cols, local_row);
    Seq4Row r1 = seq4_row(tgt.words, tgt.scales, tgt.biases, s.cols, local_row + 1);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][2] = {};
    for (uint col = start; col < start + chunk; col += 256) {
        uint pk0 = r0.words[(col >> 3) + lane];
        uint pk1 = r1.words[(col >> 3) + lane];
        uint gi = (col >> 6) + lg;
        float sc0 = unpack_bf16_1(r0.scales[gi]), bi0 = unpack_bf16_1(r0.biases[gi]);
        float sc1 = unpack_bf16_1(r1.scales[gi]), bi1 = unpack_bf16_1(r1.biases[gi]);
        float4 w0a = fma(float4(pk0 & 15u, (pk0 >> 4) & 15u, (pk0 >> 8) & 15u, (pk0 >> 12) & 15u), sc0, bi0);
        float4 w0b = fma(float4((pk0 >> 16) & 15u, (pk0 >> 20) & 15u, (pk0 >> 24) & 15u, pk0 >> 28), sc0, bi0);
        float4 w1a = fma(float4(pk1 & 15u, (pk1 >> 4) & 15u, (pk1 >> 8) & 15u, (pk1 >> 12) & 15u), sc1, bi1);
        float4 w1b = fma(float4((pk1 >> 16) & 15u, (pk1 >> 20) & 15u, (pk1 >> 24) & 15u, pk1 >> 28), sc1, bi1);
        uint xoff4 = (col >> 2) + lane * 2;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < N; ++m) {
            float4 xa = x4[ulong(m) * cols4 + xoff4];
            float4 xb = x4[ulong(m) * cols4 + xoff4 + 1];
            sum[m][0] += dot(w0a, xa) + dot(w0b, xb);
            sum[m][1] += dot(w1a, xa) + dot(w1b, xb);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        float v0 = simd_sum(sum[m][0]);
        float v1 = simd_sum(sum[m][1]);
        if (lane == 0) {
            partials[sg][m][0] = v0;
            partials[sg][m][1] = v1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < N) {
        float t0 = (partials[0][lane][0] + partials[1][lane][0]) + (partials[2][lane][0] + partials[3][lane][0]);
        float t1 = (partials[0][lane][1] + partials[1][lane][1]) + (partials[2][lane][1] + partials[3][lane][1]);
        device float *y = staging_f + tgt.out_off + ulong(lane) * tgt.rows + local_row;
        y[0] = finish_row(t0, tgt.silu_scale);
        y[1] = finish_row(t1, tgt.silu_scale);
    }
}

kernel void affine_multi_k4_r2(device const float *x [[buffer(0)]],
                               device float *staging_f [[buffer(1)]],
                               constant MultiShape &s [[buffer(2)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][8][2];
    uint row = group * 2;
    if (row >= s.total_rows) return;
    if (PairTile == 8) multi_k4_r2_run<8>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 7) multi_k4_r2_run<7>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 6) multi_k4_r2_run<6>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 5) multi_k4_r2_run<5>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 4) multi_k4_r2_run<4>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 3) multi_k4_r2_run<3>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 2) multi_k4_r2_run<2>(x, staging_f, s, row, lane, sg, partials);
    else multi_k4_r2_run<1>(x, staging_f, s, row, lane, sg, partials);
}

// 8-SIMD-per-TG (256 threads) parallel K-reduction for wide-K projections (cols % 8192 == 0),
// 2 rows per TG for N = 2..=6: doubles GPU parallelism while halving L1/L2 activation reads.
template <uint N>
inline void multi_k8_r2_run(device const float *x, device float *staging_f,
                            constant MultiShape &s, uint row, uint lane, uint sg,
                            threadgroup float (*partials)[8][2]) {
    uint t = 0;
    if (s.count > 1 && row >= s.targets[1].row_prefix) t = 1;
    if (s.count > 2 && row >= s.targets[2].row_prefix) t = 2;
    if (s.count > 3 && row >= s.targets[3].row_prefix) t = 3;
    MultiTarget tgt = s.targets[t];
    uint local_row = row - tgt.row_prefix;
    uint chunk = s.cols / 8;
    uint start = sg * chunk;
    uint lg = lane >> 3, cols4 = s.cols >> 2;
    Seq4Row r0 = seq4_row(tgt.words, tgt.scales, tgt.biases, s.cols, local_row);
    Seq4Row r1 = seq4_row(tgt.words, tgt.scales, tgt.biases, s.cols, local_row + 1);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][2] = {};
    for (uint col = start; col < start + chunk; col += 256) {
        uint pk0 = r0.words[(col >> 3) + lane];
        uint pk1 = r1.words[(col >> 3) + lane];
        uint gi = (col >> 6) + lg;
        float sc0 = unpack_bf16_1(r0.scales[gi]), bi0 = unpack_bf16_1(r0.biases[gi]);
        float sc1 = unpack_bf16_1(r1.scales[gi]), bi1 = unpack_bf16_1(r1.biases[gi]);
        float4 w0a = fma(float4(pk0 & 15u, (pk0 >> 4) & 15u, (pk0 >> 8) & 15u, (pk0 >> 12) & 15u), sc0, bi0);
        float4 w0b = fma(float4((pk0 >> 16) & 15u, (pk0 >> 20) & 15u, (pk0 >> 24) & 15u, pk0 >> 28), sc0, bi0);
        float4 w1a = fma(float4(pk1 & 15u, (pk1 >> 4) & 15u, (pk1 >> 8) & 15u, (pk1 >> 12) & 15u), sc1, bi1);
        float4 w1b = fma(float4((pk1 >> 16) & 15u, (pk1 >> 20) & 15u, (pk1 >> 24) & 15u, pk1 >> 28), sc1, bi1);
        uint xoff4 = (col >> 2) + lane * 2;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < N; ++m) {
            float4 xa = x4[ulong(m) * cols4 + xoff4];
            float4 xb = x4[ulong(m) * cols4 + xoff4 + 1];
            sum[m][0] += dot(w0a, xa) + dot(w0b, xb);
            sum[m][1] += dot(w1a, xa) + dot(w1b, xb);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        float v0 = simd_sum(sum[m][0]);
        float v1 = simd_sum(sum[m][1]);
        if (lane == 0) {
            partials[sg][m][0] = v0;
            partials[sg][m][1] = v1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < N) {
        float t0 = ((partials[0][lane][0] + partials[1][lane][0]) + (partials[2][lane][0] + partials[3][lane][0]))
                 + ((partials[4][lane][0] + partials[5][lane][0]) + (partials[6][lane][0] + partials[7][lane][0]));
        float t1 = ((partials[0][lane][1] + partials[1][lane][1]) + (partials[2][lane][1] + partials[3][lane][1]))
                 + ((partials[4][lane][1] + partials[5][lane][1]) + (partials[6][lane][1] + partials[7][lane][1]));
        device float *y = staging_f + tgt.out_off + ulong(lane) * tgt.rows + local_row;
        y[0] = finish_row(t0, tgt.silu_scale);
        y[1] = finish_row(t1, tgt.silu_scale);
    }
}

kernel void affine_multi_k8_r2(device const float *x [[buffer(0)]],
                               device float *staging_f [[buffer(1)]],
                               constant MultiShape &s [[buffer(2)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[8][8][2];
    uint row = group * 2;
    if (row >= s.total_rows) return;
    if (PairTile == 8) multi_k8_r2_run<8>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 7) multi_k8_r2_run<7>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 6) multi_k8_r2_run<6>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 5) multi_k8_r2_run<5>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 4) multi_k8_r2_run<4>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 3) multi_k8_r2_run<3>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 2) multi_k8_r2_run<2>(x, staging_f, s, row, lane, sg, partials);
    else multi_k8_r2_run<1>(x, staging_f, s, row, lane, sg, partials);
}

// 8-SIMD-per-TG (256 threads), 4 rows per TG (half4 x-once) for wide-K multi-projections
// (cols % 8192 == 0, all targets rows % 4 == 0) at M = 4..=8: halves activation reads vs K8R2.
template <uint N>
inline void multi_k8_r4_run(device const float *x, device float *staging_f,
                            constant MultiShape &s, uint row, uint lane, uint sg,
                            threadgroup float (*partials)[8][4]) {
    uint t = 0;
    if (s.count > 1 && row >= s.targets[1].row_prefix) t = 1;
    if (s.count > 2 && row >= s.targets[2].row_prefix) t = 2;
    if (s.count > 3 && row >= s.targets[3].row_prefix) t = 3;
    MultiTarget tgt = s.targets[t];
    uint local_row = row - tgt.row_prefix;
    uint chunk = s.cols / 8;
    uint start = sg * chunk;
    ulong ws = s.cols >> 3, ps = s.cols >> 6;
    uint lg = lane >> 3, cols4 = s.cols >> 2;
    device const uint *w = tgt.words + ulong(local_row) * ws;
    device const ushort *sc = tgt.scales + ulong(local_row) * ps;
    device const ushort *bi = tgt.biases + ulong(local_row) * ps;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][4] = {};
    for (uint col = start; col < start + chunk; col += 256) {
        uint wi = (col >> 3) + lane, gi = (col >> 6) + lg;
        uint p0 = w[wi], p1 = w[ws + wi], p2 = w[2 * ws + wi], p3 = w[3 * ws + wi];
        float s0 = unpack_bf16_1(sc[gi]), b0 = unpack_bf16_1(bi[gi]);
        float s1 = unpack_bf16_1(sc[ps + gi]), b1 = unpack_bf16_1(bi[ps + gi]);
        float s2 = unpack_bf16_1(sc[2 * ps + gi]), b2 = unpack_bf16_1(bi[2 * ps + gi]);
        float s3 = unpack_bf16_1(sc[3 * ps + gi]), b3 = unpack_bf16_1(bi[3 * ps + gi]);
        half4 q0a = half4(p0 & 15u, (p0 >> 4) & 15u, (p0 >> 8) & 15u, (p0 >> 12) & 15u);
        half4 q0b = half4((p0 >> 16) & 15u, (p0 >> 20) & 15u, (p0 >> 24) & 15u, p0 >> 28);
        half4 q1a = half4(p1 & 15u, (p1 >> 4) & 15u, (p1 >> 8) & 15u, (p1 >> 12) & 15u);
        half4 q1b = half4((p1 >> 16) & 15u, (p1 >> 20) & 15u, (p1 >> 24) & 15u, p1 >> 28);
        half4 q2a = half4(p2 & 15u, (p2 >> 4) & 15u, (p2 >> 8) & 15u, (p2 >> 12) & 15u);
        half4 q2b = half4((p2 >> 16) & 15u, (p2 >> 20) & 15u, (p2 >> 24) & 15u, p2 >> 28);
        half4 q3a = half4(p3 & 15u, (p3 >> 4) & 15u, (p3 >> 8) & 15u, (p3 >> 12) & 15u);
        half4 q3b = half4((p3 >> 16) & 15u, (p3 >> 20) & 15u, (p3 >> 24) & 15u, p3 >> 28);
        uint xoff = (col >> 2) + lane * 2;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < N; ++m) {
            float4 xa = x4[ulong(m) * cols4 + xoff];
            float4 xb = x4[ulong(m) * cols4 + xoff + 1];
            float sx = (xa.x + xa.y) + (xa.z + xa.w) + (xb.x + xb.y) + (xb.z + xb.w);
            sum[m][0] = fma(dot(float4(q0a), xa) + dot(float4(q0b), xb), s0, fma(sx, b0, sum[m][0]));
            sum[m][1] = fma(dot(float4(q1a), xa) + dot(float4(q1b), xb), s1, fma(sx, b1, sum[m][1]));
            sum[m][2] = fma(dot(float4(q2a), xa) + dot(float4(q2b), xb), s2, fma(sx, b2, sum[m][2]));
            sum[m][3] = fma(dot(float4(q3a), xa) + dot(float4(q3b), xb), s3, fma(sx, b3, sum[m][3]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            float v = simd_sum(sum[m][r]);
            if (lane == 0) partials[sg][m][r] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < N) {
        device float *y = staging_f + tgt.out_off + ulong(lane) * tgt.rows + local_row;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            float tot = ((partials[0][lane][r] + partials[1][lane][r]) + (partials[2][lane][r] + partials[3][lane][r]))
                      + ((partials[4][lane][r] + partials[5][lane][r]) + (partials[6][lane][r] + partials[7][lane][r]));
            y[r] = finish_row(tot, tgt.silu_scale);
        }
    }
}

kernel void affine_multi_k8_r4(device const float *x [[buffer(0)]],
                               device float *staging_f [[buffer(1)]],
                               constant MultiShape &s [[buffer(2)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[8][8][4];
    uint row = group * 4;
    if (row >= s.total_rows) return;
    if (PairTile == 8) multi_k8_r4_run<8>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 7) multi_k8_r4_run<7>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 6) multi_k8_r4_run<6>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 5) multi_k8_r4_run<5>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 4) multi_k8_r4_run<4>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 3) multi_k8_r4_run<3>(x, staging_f, s, row, lane, sg, partials);
    else if (PairTile == 2) multi_k8_r4_run<2>(x, staging_f, s, row, lane, sg, partials);
    else multi_k8_r4_run<1>(x, staging_f, s, row, lane, sg, partials);
}

// Model-agnostic 4-SIMD-per-TG (128 threads), 4-rows-per-TG parallel K-reduction
// (low-register float4 weight-once) for medium-height wide-K 4-bit projections
// (e.g. out_proj 2048x4096 at M = 4: 512 TGs x 4 SIMDs, halves X reads vs PairsK4).
template <uint N>
inline void lane_quads_k4_run(device const float *x, device const uint *words, device float *y,
                              constant Layout &s, device const ushort *scales, device const ushort *biases,
                              uint row, uint rows, uint lane, uint sg,
                              threadgroup float (*partials)[8][4]) {
    uint chunk = s.cols / 4;
    uint start = sg * chunk;
    ulong ws = s.cols >> 3, ps = s.cols >> 6;
    uint lg = lane >> 3, cols4 = s.cols >> 2;
    device const uint *w = words + ulong(row) * ws;
    device const ushort *sc = scales + ulong(row) * ps;
    device const ushort *bi = biases + ulong(row) * ps;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][4] = {};
    for (uint col = start; col < start + chunk; col += 256) {
        uint wi = (col >> 3) + lane, gi = (col >> 6) + lg;
        uint pk[4] = { w[wi], w[ws + wi], w[2 * ws + wi], w[3 * ws + wi] };
        float sv[4] = { unpack_bf16_1(sc[gi]), unpack_bf16_1(sc[ps + gi]),
                        unpack_bf16_1(sc[2 * ps + gi]), unpack_bf16_1(sc[3 * ps + gi]) };
        float bv[4] = { unpack_bf16_1(bi[gi]), unpack_bf16_1(bi[ps + gi]),
                        unpack_bf16_1(bi[2 * ps + gi]), unpack_bf16_1(bi[3 * ps + gi]) };
        uint xoff = (col >> 2) + lane * 2;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            uint p = pk[r];
            float4 wa = fma(float4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), sv[r], bv[r]);
            float4 wb = fma(float4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), sv[r], bv[r]);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < N; ++m) {
                float4 xa = x4[ulong(m) * cols4 + xoff];
                float4 xb = x4[ulong(m) * cols4 + xoff + 1];
                sum[m][r] += dot(wa, xa) + dot(wb, xb);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            float v = simd_sum(sum[m][r]);
            if (lane == 0) partials[sg][m][r] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < N) {
        device float *ym = y + ulong(lane) * rows + row;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            float tot = (partials[0][lane][r] + partials[1][lane][r])
                      + (partials[2][lane][r] + partials[3][lane][r]);
            ym[r] = finish_row(tot, s.silu_scale);
        }
    }
}

kernel void affine_quads_k4(device const float *x [[buffer(0)]],
                            device const uint *words [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant Layout &s [[buffer(3)]],
                            device const ushort *scales [[buffer(4)]],
                            device const ushort *biases [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint2 grid [[threadgroups_per_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][8][4];
    uint row = group.x * 4, rows = grid.x * 4;
    uint first = group.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * rows;
    if (PairTile == 8) lane_quads_k4_run<8>(x, words, y, s, scales, biases, row, rows, lane, sg, partials);
    else if (PairTile == 7) lane_quads_k4_run<7>(x, words, y, s, scales, biases, row, rows, lane, sg, partials);
    else if (PairTile == 6) lane_quads_k4_run<6>(x, words, y, s, scales, biases, row, rows, lane, sg, partials);
    else if (PairTile == 5) lane_quads_k4_run<5>(x, words, y, s, scales, biases, row, rows, lane, sg, partials);
    else if (PairTile == 4) lane_quads_k4_run<4>(x, words, y, s, scales, biases, row, rows, lane, sg, partials);
    else if (PairTile == 3) lane_quads_k4_run<3>(x, words, y, s, scales, biases, row, rows, lane, sg, partials);
    else if (PairTile == 2) lane_quads_k4_run<2>(x, words, y, s, scales, biases, row, rows, lane, sg, partials);
    else lane_quads_k4_run<1>(x, words, y, s, scales, biases, row, rows, lane, sg, partials);
}

// Model-agnostic 4-SIMD-per-TG (128 threads), 2-rows-per-TG parallel K-reduction
// for medium-height wide-K 4-bit group-64 projections (e.g. out_proj 2048x4096).
// Quadruples active SIMDs (1024 -> 4096) over affine_pairs while halving L1/L2 x reads.
template <uint N, uint S>
inline void lane_pairs_k4_run(device const float *x, device const uint *words, device float *y,
                              constant Layout &s, device const ushort *scales, device const ushort *biases,
                              uint row, uint rows, uint lane, uint sg,
                              threadgroup float (*partials)[8][2]) {
    uint chunk = s.cols / 4;
    uint start = sg * chunk;
    uint lg = lane >> 3, cols4 = s.cols >> 2;
    Seq4Row r0 = seq4_row(words, scales, biases, s.cols, row);
    Seq4Row r1 = seq4_row(words, scales, biases, s.cols, row + 1);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N][2] = {};
    for (uint col = start; col < start + chunk; col += 256 * S) {
        uint pk0[S], pk1[S];
        float sc0[S], bi0[S], sc1[S], bi1[S];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) {
            uint wi = (col >> 3) + k * 32 + lane;
            uint gi = (col >> 6) + k * 4 + lg;
            pk0[k] = r0.words[wi]; pk1[k] = r1.words[wi];
            sc0[k] = unpack_bf16_1(r0.scales[gi]); bi0[k] = unpack_bf16_1(r0.biases[gi]);
            sc1[k] = unpack_bf16_1(r1.scales[gi]); bi1[k] = unpack_bf16_1(r1.biases[gi]);
        }
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) {
            uint p0 = pk0[k], p1 = pk1[k];
            float4 w0a = fma(float4(p0 & 15u, (p0 >> 4) & 15u, (p0 >> 8) & 15u, (p0 >> 12) & 15u), sc0[k], bi0[k]);
            float4 w0b = fma(float4((p0 >> 16) & 15u, (p0 >> 20) & 15u, (p0 >> 24) & 15u, p0 >> 28), sc0[k], bi0[k]);
            float4 w1a = fma(float4(p1 & 15u, (p1 >> 4) & 15u, (p1 >> 8) & 15u, (p1 >> 12) & 15u), sc1[k], bi1[k]);
            float4 w1b = fma(float4((p1 >> 16) & 15u, (p1 >> 20) & 15u, (p1 >> 24) & 15u, p1 >> 28), sc1[k], bi1[k]);
            uint xoff4 = ((col >> 2) + k * 64) + lane * 2;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < N; ++m) {
                float4 xa = x4[ulong(m) * cols4 + xoff4];
                float4 xb = x4[ulong(m) * cols4 + xoff4 + 1];
                sum[m][0] += dot(w0a, xa) + dot(w0b, xb);
                sum[m][1] += dot(w1a, xa) + dot(w1b, xb);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        float v0 = simd_sum(sum[m][0]);
        float v1 = simd_sum(sum[m][1]);
        if (lane == 0) {
            partials[sg][m][0] = v0;
            partials[sg][m][1] = v1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < N) {
        float t0 = (partials[0][lane][0] + partials[1][lane][0]) + (partials[2][lane][0] + partials[3][lane][0]);
        float t1 = (partials[0][lane][1] + partials[1][lane][1]) + (partials[2][lane][1] + partials[3][lane][1]);
        y[ulong(lane) * rows + row] = finish_row(t0, s.silu_scale);
        y[ulong(lane) * rows + row + 1] = finish_row(t1, s.silu_scale);
    }
}

kernel void affine_pairs_k4(device const float *x [[buffer(0)]],
                            device const uint *words [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant Layout &s [[buffer(3)]],
                            device const ushort *scales [[buffer(4)]],
                            device const ushort *biases [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint2 grid [[threadgroups_per_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][8][2];
    uint row = group.x * 2, rows = grid.x * 2;
    uint first = group.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * rows;
    if (PairTile == 8) lane_pairs_k4_run<8, 1>(x, words, y, s, scales, biases, row, rows, lane, sg, partials);
    else if (PairTile == 7) lane_pairs_k4_run<7, 1>(x, words, y, s, scales, biases, row, rows, lane, sg, partials);
    else if (PairTile == 6) lane_pairs_k4_run<6, 1>(x, words, y, s, scales, biases, row, rows, lane, sg, partials);
    else if (PairTile == 5) lane_pairs_k4_run<5, 1>(x, words, y, s, scales, biases, row, rows, lane, sg, partials);
    else if (PairTile == 4) lane_pairs_k4_run<4, 1>(x, words, y, s, scales, biases, row, rows, lane, sg, partials);
    else if (PairTile == 3) lane_pairs_k4_run<3, 2>(x, words, y, s, scales, biases, row, rows, lane, sg, partials);
    else if (PairTile == 2) lane_pairs_k4_run<2, 2>(x, words, y, s, scales, biases, row, rows, lane, sg, partials);
    else lane_pairs_k4_run<1, 2>(x, words, y, s, scales, biases, row, rows, lane, sg, partials);
}

// 8-SIMD-per-row (256 threads) parallel K-reduction for single-input wide-K
// 4-bit projections (cols % 8192 == 0, e.g. 256x8192 -> 2048 SIMDs, 1 S=4 burst).
kernel void affine_lanes_k8(device const float *x [[buffer(0)]],
                            device const uint *words [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant Layout &s [[buffer(3)]],
                            device const ushort *scales [[buffer(4)]],
                            device const ushort *biases [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[8];
    uint row = group.x;
    uint chunk = s.cols / 8;
    uint start = sg * chunk;
    uint lg = lane >> 3;
    Seq4Row pr = seq4_row(words, scales, biases, s.cols, row);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum = 0.0f;
    for (uint col = start; col < start + chunk; col += 1024) {
        uint pk[4];
        float sc[4], bi[4];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4; ++k) {
            pk[k] = pr.words[(col >> 3) + k * 32 + lane];
            uint gi = (col >> 6) + k * 4 + lg;
            sc[k] = unpack_bf16_1(pr.scales[gi]);
            bi[k] = unpack_bf16_1(pr.biases[gi]);
        }
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4; ++k) {
            uint p = pk[k];
            float4 wa = fma(float4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), sc[k], bi[k]);
            float4 wb = fma(float4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), sc[k], bi[k]);
            uint xoff4 = ((col >> 2) + k * 64) + lane * 2;
            sum += dot(wa, x4[xoff4]) + dot(wb, x4[xoff4 + 1]);
        }
    }
    float sg_val = simd_sum(sum);
    if (lane == 0) partials[sg] = sg_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float total = ((partials[0] + partials[1]) + (partials[2] + partials[3]))
                    + ((partials[4] + partials[5]) + (partials[6] + partials[7]));
        y[row] = finish_row(total, s.silu_scale);
    }
}

// 8-SIMD-per-row (256 threads) fused multi-projection for single-input wide-K
// 4-bit projections (cols % 8192 == 0, e.g. hc_down 256x8192 + hc_inject 4x8192):
// eliminates 80 separate 4x8192 dispatches per M=1 token while keeping S=4 burst.
kernel void affine_multi_k8_r1(device const float *x [[buffer(0)]],
                               device float *staging_f [[buffer(1)]],
                               constant MultiShape &s [[buffer(2)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[8];
    if (row >= s.total_rows) return;
    uint t = 0;
    if (s.count > 1 && row >= s.targets[1].row_prefix) t = 1;
    if (s.count > 2 && row >= s.targets[2].row_prefix) t = 2;
    if (s.count > 3 && row >= s.targets[3].row_prefix) t = 3;
    MultiTarget tgt = s.targets[t];
    uint local_row = row - tgt.row_prefix;
    uint chunk = s.cols / 8;
    uint start = sg * chunk;
    uint lg = lane >> 3;
    Seq4Row pr = seq4_row(tgt.words, tgt.scales, tgt.biases, s.cols, local_row);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum = 0.0f;
    for (uint col = start; col < start + chunk; col += 1024) {
        uint pk[4];
        float sc[4], bi[4];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4; ++k) {
            pk[k] = pr.words[(col >> 3) + k * 32 + lane];
            uint gi = (col >> 6) + k * 4 + lg;
            sc[k] = unpack_bf16_1(pr.scales[gi]);
            bi[k] = unpack_bf16_1(pr.biases[gi]);
        }
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4; ++k) {
            uint p = pk[k];
            float4 wa = fma(float4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), sc[k], bi[k]);
            float4 wb = fma(float4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), sc[k], bi[k]);
            uint xoff4 = ((col >> 2) + k * 64) + lane * 2;
            sum += dot(wa, x4[xoff4]) + dot(wb, x4[xoff4 + 1]);
        }
    }
    float sg_val = simd_sum(sum);
    if (lane == 0) partials[sg] = sg_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float total = ((partials[0] + partials[1]) + (partials[2] + partials[3]))
                    + ((partials[4] + partials[5]) + (partials[6] + partials[7]));
        staging_f[tgt.out_off + local_row] = finish_row(total, tgt.silu_scale);
    }
}

// 4-SIMD-per-row parallel K-reduction for 4-bit projections (down 256x8192,
// inject 4x8192, out_proj 2048x4096) across N = 1..=8 inputs.
template <uint N, uint S>
inline void affine_lanes_k4_impl(device const float *x, device const uint *words, device float *y,
                                 constant Layout &s, device const ushort *scales, device const ushort *biases,
                                 uint rows, uint row, uint lane, uint sg, threadgroup float (*partials)[8]) {
    uint chunk = s.cols / 4;
    uint start = sg * chunk;
    uint lg = lane >> 3, cols4 = s.cols >> 2;
    Seq4Row pr = seq4_row(words, scales, biases, s.cols, row);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N] = {};
    for (uint col = start; col < start + chunk; col += 256 * S) {
        uint pk[S];
        float sc[S], bi[S];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) {
            pk[k] = pr.words[(col >> 3) + k * 32 + lane];
            uint gi = (col >> 6) + k * 4 + lg;
            sc[k] = unpack_bf16_1(pr.scales[gi]);
            bi[k] = unpack_bf16_1(pr.biases[gi]);
        }
        #pragma clang loop unroll(full)
        for (uint k = 0; k < S; ++k) {
            uint p = pk[k];
            float4 wa = fma(float4(p & 15u, (p >> 4) & 15u, (p >> 8) & 15u, (p >> 12) & 15u), sc[k], bi[k]);
            float4 wb = fma(float4((p >> 16) & 15u, (p >> 20) & 15u, (p >> 24) & 15u, p >> 28), sc[k], bi[k]);
            uint xoff4 = ((col >> 2) + k * 64) + lane * 2;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < N; ++m) {
                float4 xa = x4[ulong(m) * cols4 + xoff4];
                float4 xb = x4[ulong(m) * cols4 + xoff4 + 1];
                sum[m] += dot(wa, xa) + dot(wb, xb);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        float sg_val = simd_sum(sum[m]);
        if (lane == 0) partials[sg][m] = sg_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < N) {
        float total = (partials[0][lane] + partials[1][lane]) + (partials[2][lane] + partials[3][lane]);
        y[ulong(lane) * rows + row] = finish_row(total, s.silu_scale);
    }
}

kernel void affine_lanes_k4(device const float *x [[buffer(0)]],
                            device const uint *words [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant Layout &s [[buffer(3)]],
                            device const ushort *scales [[buffer(4)]],
                            device const ushort *biases [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][8];
    uint rows = s.lane_tile, row = group.x, first = group.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * rows;
    if (PairTile == 8) affine_lanes_k4_impl<8, 1>(x, words, y, s, scales, biases, rows, row, lane, sg, partials);
    else if (PairTile == 7) affine_lanes_k4_impl<7, 1>(x, words, y, s, scales, biases, rows, row, lane, sg, partials);
    else if (PairTile == 6) affine_lanes_k4_impl<6, 1>(x, words, y, s, scales, biases, rows, row, lane, sg, partials);
    else if (PairTile == 5) affine_lanes_k4_impl<5, 1>(x, words, y, s, scales, biases, rows, row, lane, sg, partials);
    else if (PairTile == 4) affine_lanes_k4_impl<4, 1>(x, words, y, s, scales, biases, rows, row, lane, sg, partials);
    else if (PairTile == 3) affine_lanes_k4_impl<3, 1>(x, words, y, s, scales, biases, rows, row, lane, sg, partials);
    else if (PairTile == 2) affine_lanes_k4_impl<2, 2>(x, words, y, s, scales, biases, rows, row, lane, sg, partials);
    else affine_lanes_k4_impl<1, 4>(x, words, y, s, scales, biases, rows, row, lane, sg, partials);
}

// 8-SIMD-per-row (256 threads) parallel K-reduction for single-input 8-bit router
// projections (cols % 2048 == 0, rows <= 512): coalesced 8-byte uint2 loads.
kernel void affine_byte_k8(device const float *x [[buffer(0)]],
                           device const uchar *weights [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant Layout &s [[buffer(3)]],
                           device const uchar *scales [[buffer(4)]],
                           device const uchar *biases [[buffer(5)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[8];
    uint row = group;
    uint chunk = s.cols / 8;
    uint start = sg * chunk;
    auto w8 = reinterpret_cast<device const uint2 *>(weights + ulong(row) * s.weight_stride);
    auto a = reinterpret_cast<device const ushort *>(scales + ulong(row) * s.param_stride);
    auto b = reinterpret_cast<device const ushort *>(biases + ulong(row) * s.param_stride);
    auto x4 = reinterpret_cast<device const float4 *>(x);
    uint lg = lane >> 3;
    float sum = 0.0f;
    for (uint col = start; col < start + chunk; col += 256) {
        uint2 p = w8[(col >> 3) + lane];
        uint gi = (col >> 6) + lg;
        float sc = unpack_bf16_1(a[gi]);
        float bi = unpack_bf16_1(b[gi]);
        float4 wa = fma(float4(as_type<uchar4>(p.x)), sc, bi);
        float4 wb = fma(float4(as_type<uchar4>(p.y)), sc, bi);
        uint xoff4 = (col >> 2) + lane * 2u;
        sum += dot(wa, x4[xoff4]) + dot(wb, x4[xoff4 + 1u]);
    }
    float v = simd_sum(sum);
    if (lane == 0) partials[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float total = ((partials[0] + partials[1]) + (partials[2] + partials[3]))
                    + ((partials[4] + partials[5]) + (partials[6] + partials[7]));
        y[row] = finish_row(total, s.silu_scale);
    }
}

// 4-SIMD-per-row parallel K-reduction for 8-bit BF16 group-64 projections
// (cols % 1024 == 0, rows <= 1024; covers Qwen4 mlp.gate 256x2048 and
// Mistral 5 routed_expert_down_proj 768x3072 across N = 1..=8 inputs).
template <uint N>
inline void affine_byte_k4_impl(device const float *x, device const uchar *weights, device float *y,
                                constant Layout &s, device const uchar *scales, device const uchar *biases,
                                uint rows, uint row, uint lane, uint sg, threadgroup float (*partials)[8]) {
    uint chunk = s.cols / 4;
    uint start = sg * chunk;
    auto w8 = reinterpret_cast<device const uint2 *>(weights + ulong(row) * s.weight_stride);
    auto a = reinterpret_cast<device const ushort *>(scales + ulong(row) * s.param_stride);
    auto b = reinterpret_cast<device const ushort *>(biases + ulong(row) * s.param_stride);
    auto x4 = reinterpret_cast<device const float4 *>(x);
    uint cols4 = s.cols >> 2;
    uint lg = lane >> 3;
    float sum[N] = {};
    for (uint col = start; col < start + chunk; col += 256) {
        uint2 p = w8[(col >> 3) + lane];
        uint gi = (col >> 6) + lg;
        float sc = unpack_bf16_1(a[gi]);
        float bi = unpack_bf16_1(b[gi]);
        float4 wa = fma(float4(as_type<uchar4>(p.x)), sc, bi);
        float4 wb = fma(float4(as_type<uchar4>(p.y)), sc, bi);
        uint xoff4 = (col >> 2) + lane * 2u;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < N; ++m) {
            sum[m] += dot(wa, x4[ulong(m) * cols4 + xoff4])
                    + dot(wb, x4[ulong(m) * cols4 + xoff4 + 1u]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        float sg_val = simd_sum(sum[m]);
        if (lane == 0) partials[sg][m] = sg_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < N) {
        float total = (partials[0][lane] + partials[1][lane]) + (partials[2][lane] + partials[3][lane]);
        y[ulong(lane) * rows + row] = finish_row(total, s.silu_scale);
    }
}

// 4-SIMD-per-row parallel K-reduction for dense BF16 projections (cols % 512 == 0,
// rows <= 512; covers Mistral 5 gate 512x3072, w_decay_beta 96x3072, indexer.wk 128x3072).
template <uint N>
inline void dense_bf16_k4_impl(device const float *x, device const uchar *weights, device float *y,
                               constant Layout &s, uint rows, uint row, uint lane, uint sg,
                               threadgroup float (*partials)[8]) {
    uint chunk4 = s.cols >> 4;
    uint start4 = sg * chunk4;
    uint cols4 = s.cols >> 2;
    auto w4 = reinterpret_cast<device const ushort4 *>(weights + ulong(row) * s.weight_stride);
    auto x4 = reinterpret_cast<device const float4 *>(x);
    float sum[N] = {};
    for (uint c4 = start4 + lane; c4 < start4 + chunk4; c4 += 32) {
        ushort4 bv = w4[c4];
#if __METAL_VERSION__ >= 310
        float4 wv = float4(as_type<bfloat4>(bv));
#else
        float4 wv = float4(unpack_bf16_1(bv.x), unpack_bf16_1(bv.y),
                           unpack_bf16_1(bv.z), unpack_bf16_1(bv.w));
#endif
        #pragma clang loop unroll(full)
        for (uint m = 0; m < N; ++m) {
            sum[m] += dot(wv, x4[ulong(m) * cols4 + c4]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < N; ++m) {
        float sg_val = simd_sum(sum[m]);
        if (lane == 0) partials[sg][m] = sg_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < N) {
        float total = (partials[0][lane] + partials[1][lane]) + (partials[2][lane] + partials[3][lane]);
        y[ulong(lane) * rows + row] = finish_row(total, s.silu_scale);
    }
}

kernel void dense_bf16_k4(device const float *x [[buffer(0)]],
                          device const uchar *weights [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          constant Layout &s [[buffer(3)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][8];
    uint rows = s.lane_tile, row = group.x, first = group.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * rows;
    if (PairTile == 8) dense_bf16_k4_impl<8>(x, weights, y, s, rows, row, lane, sg, partials);
    else if (PairTile == 7) dense_bf16_k4_impl<7>(x, weights, y, s, rows, row, lane, sg, partials);
    else if (PairTile == 6) dense_bf16_k4_impl<6>(x, weights, y, s, rows, row, lane, sg, partials);
    else if (PairTile == 5) dense_bf16_k4_impl<5>(x, weights, y, s, rows, row, lane, sg, partials);
    else if (PairTile == 4) dense_bf16_k4_impl<4>(x, weights, y, s, rows, row, lane, sg, partials);
    else if (PairTile == 3) dense_bf16_k4_impl<3>(x, weights, y, s, rows, row, lane, sg, partials);
    else if (PairTile == 2) dense_bf16_k4_impl<2>(x, weights, y, s, rows, row, lane, sg, partials);
    else dense_bf16_k4_impl<1>(x, weights, y, s, rows, row, lane, sg, partials);
}

kernel void affine_byte_k4(device const float *x [[buffer(0)]],
                           device const uchar *weights [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant Layout &s [[buffer(3)]],
                           device const uchar *scales [[buffer(4)]],
                           device const uchar *biases [[buffer(5)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partials[4][8];
    uint rows = s.lane_tile, row = group.x, first = group.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * rows;
    if (PairTile == 8) affine_byte_k4_impl<8>(x, weights, y, s, scales, biases, rows, row, lane, sg, partials);
    else if (PairTile == 7) affine_byte_k4_impl<7>(x, weights, y, s, scales, biases, rows, row, lane, sg, partials);
    else if (PairTile == 6) affine_byte_k4_impl<6>(x, weights, y, s, scales, biases, rows, row, lane, sg, partials);
    else if (PairTile == 5) affine_byte_k4_impl<5>(x, weights, y, s, scales, biases, rows, row, lane, sg, partials);
    else if (PairTile == 4) affine_byte_k4_impl<4>(x, weights, y, s, scales, biases, rows, row, lane, sg, partials);
    else if (PairTile == 3) affine_byte_k4_impl<3>(x, weights, y, s, scales, biases, rows, row, lane, sg, partials);
    else if (PairTile == 2) affine_byte_k4_impl<2>(x, weights, y, s, scales, biases, rows, row, lane, sg, partials);
    else affine_byte_k4_impl<1>(x, weights, y, s, scales, biases, rows, row, lane, sg, partials);
}

#if __METAL_VERSION__ >= 410 && defined(__HAVE_TENSOR__) && defined(__HAVE_PACKED_NUMERIC__)
// Zero-Prep Metal 4.1 Hardware uint4b_format NAX with Dual-Half FP22 (~FP32)
// Precision for sequential 4-bit BF16 group-64 projections (M = 1..=16).
// Cooperatively loads 4 groups (256 cols) of X directly from device float* into
// threadgroup half tg_x[4 * 16 * 64] (8 KB) splitting [x_hi (0..7), x_lo (8..15)]
// and computing exact group sums tg_xsum[32] in ONE pass with ZERO u4_prep kernel,
// ZERO extra DRAM scratch, and ZERO inter-kernel barriers!

struct U4NaxParams {
    uint cols, rows, m, splits;
    float silu_scale;
};

template <int BN, int NSG>
inline void u4_nax_inline_core(device const float *x, device uchar *w_u4,
                               device const ushort *scales, device const ushort *biases,
                               device float *dst_base, int K, int n0, int n_rem,
                               int m0, int m_len, int g0, int g_end,
                               int dst_stride, int dst_col_off, bool apply_silu, float silu_scale,
                               uint tid, threadgroup half *tg_x, threadgroup float *tg_xsum,
                               threadgroup float *tg_sc, threadgroup float *tg_c) {
    constexpr int BM = 16, BK = 64;
    int G = K >> 6, G4 = G >> 2, K4 = K >> 2;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;
    using WPtr = typename tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>::data_handle_type;
    auto tA0 = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_x, extents<int, BK, BM>());
    auto tW0 = tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>(
        reinterpret_cast<WPtr>(w_u4 + ulong(n0) * (K >> 1)), dextents<int, 2>(BK, n_rem), array<int, 2>{1, K});
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    auto tmp = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    constexpr int MAX_C = (BN + NSG * 32 - 1) / (NSG * 32);
    float bacc[MAX_C][8] = {};

    device const ushort4 *sc4 = reinterpret_cast<device const ushort4 *>(scales);
    device const ushort4 *bi4 = reinterpret_cast<device const ushort4 *>(biases);
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x);
    int total_xrows = m_len * 4;

    for (int g = g0; g < g_end; g += 4) {
        float4 bi_reg[MAX_C];
        #pragma clang loop unroll(full)
        for (int ci = 0; ci < MAX_C; ++ci) {
            int c = int(tid) + ci * (NSG * 32);
            if (c < n_rem) {
                ushort4 sv = sc4[ulong(n0 + c) * G4 + (g >> 2)];
                ushort4 bv = bi4[ulong(n0 + c) * G4 + (g >> 2)];
                tg_sc[0 * BN + c] = unpack_bf16_1(sv.x);
                tg_sc[1 * BN + c] = unpack_bf16_1(sv.y);
                tg_sc[2 * BN + c] = unpack_bf16_1(sv.z);
                tg_sc[3 * BN + c] = unpack_bf16_1(sv.w);
                bi_reg[ci] = float4(unpack_bf16_1(bv.x), unpack_bf16_1(bv.y),
                                    unpack_bf16_1(bv.z), unpack_bf16_1(bv.w));
            } else {
                if (c < BN) {
                    tg_sc[0 * BN + c] = 0.0f; tg_sc[1 * BN + c] = 0.0f;
                    tg_sc[2 * BN + c] = 0.0f; tg_sc[3 * BN + c] = 0.0f;
                }
                bi_reg[ci] = float4(0.0f);
            }
        }
        int k4_base = g << 4;
        for (int rw = int(tid >> 4); rw < total_xrows; rw += NSG * 2) {
            int sub = rw / m_len;
            int r = rw - sub * m_len;
            int v = int(tid & 15u);
            float4 fv = x4[ulong(m0 + r) * K4 + k4_base + sub * 16 + v];
            half4 hi = half4(fv);
            half4 lo = half4(fv - float4(hi));
            threadgroup half *dst_sub = tg_x + sub * 1024;
            reinterpret_cast<threadgroup half4 *>(dst_sub + r * 64)[v] = hi;
            reinterpret_cast<threadgroup half4 *>(dst_sub + (r + 8) * 64)[v] = lo;
            float ps = (fv.x + fv.y) + (fv.z + fv.w);
            ps += simd_shuffle_xor(ps, 8);
            ps += simd_shuffle_xor(ps, 4);
            ps += simd_shuffle_xor(ps, 2);
            ps += simd_shuffle_xor(ps, 1);
            if (v == 0) tg_xsum[sub * 8 + r] = ps;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int sub = 0; sub < 4; ++sub) {
            int k = (g + sub) << 6;
            auto tA = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(
                tg_x + sub * 1024, extents<int, BK, BM>());
            auto tW = tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>(
                reinterpret_cast<WPtr>(w_u4 + ulong(n0) * (K >> 1) + (k >> 1)),
                dextents<int, 2>(BK, n_rem), array<int, 2>{1, K});
            op.run(tA, tW, tmp);
            threadgroup const float *scg = tg_sc + sub * BN;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    auto idx = acc.get_multidimensional_index(i);
                    acc[i] += tmp[i] * scg[idx[0]];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (int ci = 0; ci < MAX_C; ++ci) {
            int c = int(tid) + ci * (NSG * 32);
            if (c < n_rem) {
                float4 bv = bi_reg[ci];
                for (int r = 0; r < m_len; ++r) {
                    bacc[ci][r] += bv.x * tg_xsum[0 * 8 + r] + bv.y * tg_xsum[1 * 8 + r]
                                 + bv.z * tg_xsum[2 * 8 + r] + bv.w * tg_xsum[3 * 8 + r];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tTmp = tensor<threadgroup float, extents<int, BN, 16>, tensor_inline>(tg_c, extents<int, BN, 16>());
    acc.store(tTmp);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (int ci = 0; ci < MAX_C; ++ci) {
        int c = int(tid) + ci * (NSG * 32);
        if (c < n_rem) {
            for (int r = 0; r < m_len; ++r) {
                float v = tg_c[r * BN + c] + tg_c[(r + 8) * BN + c] + bacc[ci][r];
                if (apply_silu) v = finish_row(v, silu_scale);
                dst_base[ulong(m0 + r) * dst_stride + dst_col_off + c] = v;
            }
        }
    }
}

kernel void u4_nax_inline_128(device const float *x [[buffer(0)]],
                              device uchar *w_u4 [[buffer(1)]], device const ushort *scales [[buffer(2)]],
                              device const ushort *biases [[buffer(3)]], device float *y [[buffer(4)]],
                              constant U4NaxParams &p [[buffer(5)]],
                              uint3 tgid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    constexpr int BN = 128;
    threadgroup uint smem[2592]; // 10.4 KB: tg_x(8KB) + tg_sc(2KB) + tg_xsum(128B); tg_c(8KB) aliases tg_x!
    threadgroup half *tg_x = reinterpret_cast<threadgroup half *>(smem);
    threadgroup float *tg_sc = reinterpret_cast<threadgroup float *>(smem + 2048);
    threadgroup float *tg_xsum = reinterpret_cast<threadgroup float *>(smem + 2560);
    threadgroup float *tg_c = reinterpret_cast<threadgroup float *>(smem);
    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * 8;
    int m_len = min(8, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;
    int G = int(p.cols) >> 6;
    int splits = max(1, int(p.splits));
    int g_chunk = G / splits;
    int g0 = int(tgid.z) * g_chunk;
    device float *dst = y + ulong(tgid.z) * p.m * p.rows;
    u4_nax_inline_core<BN, 4>(x, w_u4, scales, biases, dst,
                              int(p.cols), n0, n_rem, m0, m_len, g0, g0 + g_chunk,
                              int(p.rows), n0, splits == 1, p.silu_scale, tid,
                              tg_x, tg_xsum, tg_sc, tg_c);
}

kernel void u4_nax_inline_64(device const float *x [[buffer(0)]],
                             device uchar *w_u4 [[buffer(1)]], device const ushort *scales [[buffer(2)]],
                             device const ushort *biases [[buffer(3)]], device float *y [[buffer(4)]],
                             constant U4NaxParams &p [[buffer(5)]],
                             uint3 tgid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    constexpr int BN = 64;
    threadgroup uint smem[2336]; // 9.3 KB: tg_x(8KB) + tg_sc(1KB) + tg_xsum(128B); tg_c(4KB) aliases tg_x!
    threadgroup half *tg_x = reinterpret_cast<threadgroup half *>(smem);
    threadgroup float *tg_sc = reinterpret_cast<threadgroup float *>(smem + 2048);
    threadgroup float *tg_xsum = reinterpret_cast<threadgroup float *>(smem + 2304);
    threadgroup float *tg_c = reinterpret_cast<threadgroup float *>(smem);
    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * 8;
    int m_len = min(8, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;
    int G = int(p.cols) >> 6;
    int splits = max(1, int(p.splits));
    int g_chunk = G / splits;
    int g0 = int(tgid.z) * g_chunk;
    device float *dst = y + ulong(tgid.z) * p.m * p.rows;
    u4_nax_inline_core<BN, 2>(x, w_u4, scales, biases, dst,
                              int(p.cols), n0, n_rem, m0, m_len, g0, g0 + g_chunk,
                              int(p.rows), n0, splits == 1, p.silu_scale, tid,
                              tg_x, tg_xsum, tg_sc, tg_c);
}

kernel void u4_nax_reduce_splitk(device const float *partials [[buffer(0)]],
                                 device float *y [[buffer(1)]],
                                 constant U4NaxParams &p [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
    uint total = p.m * p.rows;
    if (gid >= total) return;
    float sum = 0.0f;
    for (uint z = 0; z < p.splits; ++z) sum += partials[ulong(z) * total + gid];
    y[gid] = finish_row(sum, p.silu_scale);
}

// Fused multi-target Zero-Prep Hardware uint4b NAX Dual-Half FP22 (e.g. qkv+z+b+a, q+k+v, hc_down+inject)
template <int BN, int NSG>
inline void u4_nax_multi_inline_impl(device const float *x, device float *staging_or_partials,
                                     constant MultiShape &s, uint splits, uint3 tgid, uint tid,
                                     threadgroup half *tg_x, threadgroup float *tg_xsum,
                                     threadgroup float *tg_sc, threadgroup float *tg_c) {
    uint b_off = 0, t = 0;
    for (; t + 1 < s.count; ++t) {
        uint tb = (s.targets[t].rows + uint(BN) - 1u) / uint(BN);
        if (tgid.x < b_off + tb) break;
        b_off += tb;
    }
    MultiTarget tgt = s.targets[t];
    int n0 = int(tgid.x - b_off) * BN;
    int n_rem = min(BN, int(tgt.rows) - n0);
    int m0 = int(tgid.y) * 8;
    int m_len = min(8, int(s.inputs) - m0);
    if (n_rem <= 0 || m_len <= 0) return;
    int G = int(s.cols) >> 6;
    int sp = max(1, int(splits));
    int g_chunk = G / sp;
    int g0 = int(tgid.z) * g_chunk;
    device uchar *w_u4 = const_cast<device uchar *>(reinterpret_cast<device const uchar *>(tgt.words));
    device float *dst = (sp == 1)
        ? (staging_or_partials + tgt.out_off)
        : (staging_or_partials + ulong(tgid.z) * s.inputs * s.total_rows);
    int dst_stride = (sp == 1) ? int(tgt.rows) : int(s.total_rows);
    int dst_col = (sp == 1) ? n0 : (int(tgt.row_prefix) + n0);
    u4_nax_inline_core<BN, NSG>(x, w_u4, tgt.scales, tgt.biases, dst,
                                int(s.cols), n0, n_rem, m0, m_len, g0, g0 + g_chunk,
                                dst_stride, dst_col, sp == 1, tgt.silu_scale, tid,
                                tg_x, tg_xsum, tg_sc, tg_c);
}

kernel void u4_nax_multi_inline_128(device const float *x [[buffer(0)]],
                                    device float *out [[buffer(1)]], constant MultiShape &s [[buffer(2)]],
                                    constant uint &splits [[buffer(3)]],
                                    uint3 tgid [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint smem[2592];
    threadgroup half *tg_x = reinterpret_cast<threadgroup half *>(smem);
    threadgroup float *tg_sc = reinterpret_cast<threadgroup float *>(smem + 2048);
    threadgroup float *tg_xsum = reinterpret_cast<threadgroup float *>(smem + 2560);
    threadgroup float *tg_c = reinterpret_cast<threadgroup float *>(smem);
    u4_nax_multi_inline_impl<128, 4>(x, out, s, splits, tgid, tid, tg_x, tg_xsum, tg_sc, tg_c);
}

kernel void u4_nax_multi_inline_64(device const float *x [[buffer(0)]],
                                   device float *out [[buffer(1)]], constant MultiShape &s [[buffer(2)]],
                                   constant uint &splits [[buffer(3)]],
                                   uint3 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint smem[2336];
    threadgroup half *tg_x = reinterpret_cast<threadgroup half *>(smem);
    threadgroup float *tg_sc = reinterpret_cast<threadgroup float *>(smem + 2048);
    threadgroup float *tg_xsum = reinterpret_cast<threadgroup float *>(smem + 2304);
    threadgroup float *tg_c = reinterpret_cast<threadgroup float *>(smem);
    u4_nax_multi_inline_impl<64, 2>(x, out, s, splits, tgid, tid, tg_x, tg_xsum, tg_sc, tg_c);
}

kernel void u4_nax_multi_reduce(device const float *partials [[buffer(0)]],
                                device float *staging_f [[buffer(1)]],
                                constant MultiShape &s [[buffer(2)]],
                                constant uint &splits [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
    uint total = s.inputs * s.total_rows;
    if (gid >= total) return;
    uint m = gid / s.total_rows;
    uint row = gid % s.total_rows;
    uint t = 0;
    if (s.count > 1 && row >= s.targets[1].row_prefix) t = 1;
    if (s.count > 2 && row >= s.targets[2].row_prefix) t = 2;
    if (s.count > 3 && row >= s.targets[3].row_prefix) t = 3;
    MultiTarget tgt = s.targets[t];
    uint local_row = row - tgt.row_prefix;
    float sum = 0.0f;
    for (uint z = 0; z < splits; ++z) sum += partials[ulong(z) * total + gid];
    staging_f[tgt.out_off + ulong(m) * tgt.rows + local_row] = finish_row(sum, tgt.silu_scale);
}

// Single-Half Hardware uint4b_format NAX for half-precision inputs (e.g. DFlash2 lm_head):
// ZERO tg_x copy, reads half[M x K] directly via tensor_inline, only 4 KB SRAM during K-loop!
kernel void u4_nax_half_128(device half *x_h [[buffer(0)]],
                            device uchar *w_u4 [[buffer(1)]],
                            device const ushort *scales [[buffer(2)]],
                            device const ushort *biases [[buffer(3)]],
                            device float *y [[buffer(4)]],
                            constant U4NaxParams &p [[buffer(5)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr int BM = 16, BN = 128, BK = 64, NSG = 4;
    threadgroup uint smem[2048]; // 8 KB total: tg_sc(2KB) + tg_bi(2KB) + tg_xsum(128B); tg_c(8KB) aliases!
    threadgroup float *tg_sc = reinterpret_cast<threadgroup float *>(smem);
    threadgroup float *tg_bi = reinterpret_cast<threadgroup float *>(smem + 512);
    threadgroup float *tg_xsum = reinterpret_cast<threadgroup float *>(smem + 1024);
    threadgroup float *tg_c = reinterpret_cast<threadgroup float *>(smem);
    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.rows) - n0);
    int m0 = int(tgid.y) * 16;
    int m_len = min(16, int(p.m) - m0);
    if (n_rem <= 0 || m_len <= 0) return;
    int K = int(p.cols), G = K >> 6, G4 = G >> 2, K4 = K >> 2;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;
    using WPtr = typename tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>::data_handle_type;
    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_h + ulong(m0) * K, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
    auto tW0 = tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>(
        reinterpret_cast<WPtr>(w_u4 + ulong(n0) * (K >> 1)), dextents<int, 2>(BK, n_rem), array<int, 2>{1, K});
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    auto tmp = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    float bacc[16] = {};
    device const ushort4 *sc4 = reinterpret_cast<device const ushort4 *>(scales);
    device const ushort4 *bi4 = reinterpret_cast<device const ushort4 *>(biases);
    device const half4 *xh4 = reinterpret_cast<device const half4 *>(x_h);
    int total_xrows = m_len * 4;

    for (int g = 0; g < G; g += 4) {
        int c = int(tid);
        if (c < n_rem) {
            ushort4 sv = sc4[ulong(n0 + c) * G4 + (g >> 2)];
            ushort4 bv = bi4[ulong(n0 + c) * G4 + (g >> 2)];
            tg_sc[0 * BN + c] = unpack_bf16_1(sv.x);
            tg_sc[1 * BN + c] = unpack_bf16_1(sv.y);
            tg_sc[2 * BN + c] = unpack_bf16_1(sv.z);
            tg_sc[3 * BN + c] = unpack_bf16_1(sv.w);
            tg_bi[0 * BN + c] = unpack_bf16_1(bv.x);
            tg_bi[1 * BN + c] = unpack_bf16_1(bv.y);
            tg_bi[2 * BN + c] = unpack_bf16_1(bv.z);
            tg_bi[3 * BN + c] = unpack_bf16_1(bv.w);
        } else {
            tg_sc[0 * BN + c] = 0.0f; tg_sc[1 * BN + c] = 0.0f;
            tg_sc[2 * BN + c] = 0.0f; tg_sc[3 * BN + c] = 0.0f;
            tg_bi[0 * BN + c] = 0.0f; tg_bi[1 * BN + c] = 0.0f;
            tg_bi[2 * BN + c] = 0.0f; tg_bi[3 * BN + c] = 0.0f;
        }
        int k4_base = g << 4;
        for (int rw = int(tid >> 4); rw < total_xrows; rw += NSG * 2) {
            int sub = rw / m_len;
            int r = rw - sub * m_len;
            int v = int(tid & 15u);
            float4 fv = float4(xh4[ulong(m0 + r) * K4 + k4_base + sub * 16 + v]);
            float ps = (fv.x + fv.y) + (fv.z + fv.w);
            ps += simd_shuffle_xor(ps, 8);
            ps += simd_shuffle_xor(ps, 4);
            ps += simd_shuffle_xor(ps, 2);
            ps += simd_shuffle_xor(ps, 1);
            if (v == 0) tg_xsum[sub * 16 + r] = ps;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int sub = 0; sub < 4; ++sub) {
            int k = (g + sub) << 6;
            auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
                x_h + ulong(m0) * K + k, dextents<int, 2>(BK, m_len), array<int, 2>{1, K});
            auto tW = tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>(
                reinterpret_cast<WPtr>(w_u4 + ulong(n0) * (K >> 1) + (k >> 1)),
                dextents<int, 2>(BK, n_rem), array<int, 2>{1, K});
            op.run(tA, tW, tmp);
            threadgroup const float *scg = tg_sc + sub * BN;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    auto idx = acc.get_multidimensional_index(i);
                    acc[i] += tmp[i] * scg[idx[0]];
                }
            }
        }
        if (c < n_rem) {
            float b0 = tg_bi[0 * BN + c], b1 = tg_bi[1 * BN + c];
            float b2 = tg_bi[2 * BN + c], b3 = tg_bi[3 * BN + c];
            for (int r = 0; r < m_len; ++r) {
                bacc[r] += b0 * tg_xsum[0 * 16 + r] + b1 * tg_xsum[1 * 16 + r]
                         + b2 * tg_xsum[2 * 16 + r] + b3 * tg_xsum[3 * 16 + r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tTmp = tensor<threadgroup float, extents<int, BN, 16>, tensor_inline>(tg_c, extents<int, BN, 16>());
    acc.store(tTmp);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int c = int(tid);
    if (c < n_rem) {
        for (int r = 0; r < m_len; ++r) {
            y[ulong(m0 + r) * p.rows + n0 + c] = tg_c[r * BN + c] + bacc[r];
        }
    }
}

// Pre-split X[M, K] f32 -> X_dual[2*M, K] half (hi in 0..M-1, lo in M..2*M-1)
// and exact per-group64 sums X_sum[M, K/64] f32. Eliminates redundant per-TG
// conversion and 8KB tg_x SRAM across BN=32 NSG=1 NAX threadgroups.
kernel void u4_nax_prep_x_dual(device const float *x [[buffer(0)]],
                               device half *x_dual [[buffer(1)]],
                               device float *x_sum [[buffer(2)]],
                               constant U4NaxParams &p [[buffer(3)]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint m = tgid.y, g = tgid.x;
    uint K = p.cols, G = K >> 6;
    if (m >= p.m || g >= G) return;
    uint k0 = g * 64u + lane * 2u;
    float2 fv = *reinterpret_cast<device const float2 *>(x + ulong(m) * K + k0);
    half2 hi = half2(fv);
    half2 lo = half2(fv - float2(hi));
    *reinterpret_cast<device half2 *>(x_dual + ulong(m) * K + k0) = hi;
    *reinterpret_cast<device half2 *>(x_dual + ulong(m + p.m) * K + k0) = lo;
    float s = simd_sum(fv.x + fv.y);
    if (lane == 0) x_sum[ulong(m) * G + g] = s;
}

// Low-SRAM (2 KB) Zero-Barrier Hardware uint4b NAX Dual-Half FP22 (BM=16, BN=32, NSG=1):
// Reads pre-split device half x_dual[2*M, K] directly from L1/L2 via tensor_inline.
// Maximizes occupancy and DRAM latency hiding on M = 5..8 decode/verify passes.
inline void u4_nax_dev32_core(device half *x_dual, device const float *x_sum,
                              device uchar *w_u4, device const ushort *scales,
                              device const ushort *biases, device float *dst_base,
                              int K, int n0, int n_rem, int m_len, int g0, int g_end,
                              int dst_stride, int dst_col_off, bool apply_silu, float silu_scale,
                              uint tid, threadgroup float *smem) {
    constexpr int BM = 16, BN = 32, BK = 64, NSG = 1;
    int G = K >> 6, G4 = G >> 2;
    threadgroup float *tg_sc = smem;
    threadgroup float *tg_c = smem;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;
    using WPtr = typename tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>::data_handle_type;
    auto tA0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_dual, dextents<int, 2>(BK, 2 * m_len), array<int, 2>{1, K});
    auto tW0 = tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>(
        reinterpret_cast<WPtr>(w_u4 + ulong(n0) * (K >> 1)), dextents<int, 2>(BK, n_rem), array<int, 2>{1, K});
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    auto tmp = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    float bacc[8] = {};
    device const ushort4 *sc4 = reinterpret_cast<device const ushort4 *>(scales);
    device const ushort4 *bi4 = reinterpret_cast<device const ushort4 *>(biases);
    int c = int(tid);

    for (int g = g0; g < g_end; g += 4) {
        float4 bv = float4(0.0f);
        if (c < n_rem) {
            ushort4 sv = sc4[ulong(n0 + c) * G4 + (g >> 2)];
            ushort4 bi_u = bi4[ulong(n0 + c) * G4 + (g >> 2)];
            tg_sc[0 * BN + c] = unpack_bf16_1(sv.x);
            tg_sc[1 * BN + c] = unpack_bf16_1(sv.y);
            tg_sc[2 * BN + c] = unpack_bf16_1(sv.z);
            tg_sc[3 * BN + c] = unpack_bf16_1(sv.w);
            bv = float4(unpack_bf16_1(bi_u.x), unpack_bf16_1(bi_u.y),
                        unpack_bf16_1(bi_u.z), unpack_bf16_1(bi_u.w));
        } else {
            tg_sc[0 * BN + c] = 0.0f; tg_sc[1 * BN + c] = 0.0f;
            tg_sc[2 * BN + c] = 0.0f; tg_sc[3 * BN + c] = 0.0f;
        }
        #pragma clang loop unroll(full)
        for (int sub = 0; sub < 4; ++sub) {
            int k = (g + sub) << 6;
            auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
                x_dual + k, dextents<int, 2>(BK, 2 * m_len), array<int, 2>{1, K});
            auto tW = tensor<device metal::uint4b_format, dextents<int, 2>, tensor_inline>(
                reinterpret_cast<WPtr>(w_u4 + ulong(n0) * (K >> 1) + (k >> 1)),
                dextents<int, 2>(BK, n_rem), array<int, 2>{1, K});
            op.run(tA, tW, tmp);
            threadgroup const float *scg = tg_sc + sub * BN;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    auto idx = acc.get_multidimensional_index(i);
                    acc[i] += tmp[i] * scg[idx[0]];
                }
            }
        }
        if (c < n_rem) {
            for (int r = 0; r < m_len; ++r) {
                float4 xs = *reinterpret_cast<device const float4 *>(x_sum + ulong(r) * G + g);
                bacc[r] += dot(bv, xs);
            }
        }
    }

    auto tTmp = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_c, extents<int, BN, BM>());
    acc.store(tTmp);
    if (c < n_rem) {
        for (int r = 0; r < m_len; ++r) {
            float v = tg_c[r * BN + c] + tg_c[(r + m_len) * BN + c] + bacc[r];
            if (apply_silu) v = finish_row(v, silu_scale);
            dst_base[ulong(r) * dst_stride + dst_col_off + c] = v;
        }
    }
}

kernel void u4_nax_dev_32(device half *x_dual [[buffer(0)]],
                          device const float *x_sum [[buffer(1)]],
                          device uchar *w_u4 [[buffer(2)]],
                          device const ushort *scales [[buffer(3)]],
                          device const ushort *biases [[buffer(4)]],
                          device float *y [[buffer(5)]],
                          constant U4NaxParams &p [[buffer(6)]],
                          uint3 tgid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float smem[16 * 32];
    int n0 = int(tgid.x) * 32;
    int n_rem = min(32, int(p.rows) - n0);
    int m_len = int(p.m);
    if (n_rem <= 0 || m_len <= 0 || m_len > 8) return;
    int G = int(p.cols) >> 6;
    int splits = max(1, int(p.splits));
    int g_chunk = G / splits;
    int g0 = int(tgid.z) * g_chunk;
    device float *dst = y + ulong(tgid.z) * p.m * p.rows;
    u4_nax_dev32_core(x_dual, x_sum, w_u4, scales, biases, dst,
                      int(p.cols), n0, n_rem, m_len, g0, g0 + g_chunk,
                      int(p.rows), n0, splits == 1, p.silu_scale, tid, smem);
}

kernel void u4_nax_multi_dev_32(device half *x_dual [[buffer(0)]],
                                device const float *x_sum [[buffer(1)]],
                                device float *out [[buffer(2)]],
                                constant MultiShape &s [[buffer(3)]],
                                constant uint &splits [[buffer(4)]],
                                uint3 tgid [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float smem[16 * 32];
    uint b_off = 0, t = 0;
    for (; t + 1 < s.count; ++t) {
        uint tb = (s.targets[t].rows + 31u) / 32u;
        if (tgid.x < b_off + tb) break;
        b_off += tb;
    }
    MultiTarget tgt = s.targets[t];
    int n0 = int(tgid.x - b_off) * 32;
    int n_rem = min(32, int(tgt.rows) - n0);
    int m_len = int(s.inputs);
    if (n_rem <= 0 || m_len <= 0 || m_len > 8) return;
    int G = int(s.cols) >> 6;
    int sp = max(1, int(splits));
    int g_chunk = G / sp;
    int g0 = int(tgid.z) * g_chunk;
    device uchar *w_u4 = const_cast<device uchar *>(reinterpret_cast<device const uchar *>(tgt.words));
    device float *dst = (sp == 1)
        ? (out + tgt.out_off)
        : (out + ulong(tgid.z) * s.inputs * s.total_rows);
    int dst_stride = (sp == 1) ? int(tgt.rows) : int(s.total_rows);
    int dst_col = (sp == 1) ? n0 : (int(tgt.row_prefix) + n0);
    u4_nax_dev32_core(x_dual, x_sum, w_u4, tgt.scales, tgt.biases, dst,
                      int(s.cols), n0, n_rem, m_len, g0, g0 + g_chunk,
                      dst_stride, dst_col, sp == 1, tgt.silu_scale, tid, smem);
}
#endif

kernel void affine_byte_tile(device const float *x [[buffer(0)]],
                             device const uchar *weights [[buffer(1)]],
                             device float *y [[buffer(2)]],
                             constant Layout &s [[buffer(3)]],
                             device const uchar *scales [[buffer(4)]],
                             device const uchar *biases [[buffer(5)]],
                             uint3 pos [[thread_position_in_grid]], uint3 grid [[threads_per_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint row = pos.x / 32, rows = grid.x / 32, first = pos.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * rows + row;
    device const uchar *codes = weights + ulong(row) * s.weight_stride;
    auto a = reinterpret_cast<device const ushort *>(scales + ulong(row) * s.param_stride);
    auto b = reinterpret_cast<device const ushort *>(biases + ulong(row) * s.param_stride);
    if (PairTile == 8) seq8_tile<1, 8>(x, codes, y, s, a, b, rows, lane);
    else if (PairTile == 7) seq8_tile<1, 7>(x, codes, y, s, a, b, rows, lane);
    else if (PairTile == 6) seq8_tile<1, 6>(x, codes, y, s, a, b, rows, lane);
    else if (PairTile == 5) seq8_tile<1, 5>(x, codes, y, s, a, b, rows, lane);
    else if (PairTile == 4) seq8_tile<1, 4>(x, codes, y, s, a, b, rows, lane);
    else if (PairTile == 3) seq8_tile<1, 3>(x, codes, y, s, a, b, rows, lane);
    else if (PairTile == 2) seq8_tile<1, 2>(x, codes, y, s, a, b, rows, lane);
    else {
        if (s.cols % 512 == 0) seq8_tile<1, 1, 2>(x, codes, y, s, a, b, rows, lane);
        else seq8_tile<1, 1>(x, codes, y, s, a, b, rows, lane);
    }
}

kernel void affine_byte_pairs(device const float *x [[buffer(0)]],
                              device const uchar *weights [[buffer(1)]],
                              device float *y [[buffer(2)]],
                              constant Layout &s [[buffer(3)]],
                              device const uchar *scales [[buffer(4)]],
                              device const uchar *biases [[buffer(5)]],
                              uint3 pos [[thread_position_in_grid]], uint3 grid [[threads_per_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32) * 2, rows = (grid.x / 32) * 2, first = pos.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * rows + row;
    device const uchar *codes = weights + ulong(row) * s.weight_stride;
    auto a = reinterpret_cast<device const ushort *>(scales + ulong(row) * s.param_stride);
    auto b = reinterpret_cast<device const ushort *>(biases + ulong(row) * s.param_stride);
    if (PairTile == 8) seq8_tile<2, 8>(x, codes, y, s, a, b, rows, lane);
    else if (PairTile == 7) seq8_tile<2, 7>(x, codes, y, s, a, b, rows, lane);
    else if (PairTile == 6) seq8_tile<2, 6>(x, codes, y, s, a, b, rows, lane);
    else if (PairTile == 5) seq8_tile<2, 5>(x, codes, y, s, a, b, rows, lane);
    else if (PairTile == 4) seq8_tile<2, 4>(x, codes, y, s, a, b, rows, lane);
    else if (PairTile == 3) seq8_tile<2, 3>(x, codes, y, s, a, b, rows, lane);
    else if (PairTile == 2) {
        if (s.cols % 512 == 0) seq8_tile<2, 2, 2>(x, codes, y, s, a, b, rows, lane);
        else seq8_tile<2, 2>(x, codes, y, s, a, b, rows, lane);
    } else {
        if (s.cols % 512 == 0) seq8_tile<2, 1, 2>(x, codes, y, s, a, b, rows, lane);
        else seq8_tile<2, 1>(x, codes, y, s, a, b, rows, lane);
    }
}

kernel void affine_3bit_tile(device const float *x [[buffer(0)]],
                             device const uint *words [[buffer(1)]],
                             device float *y [[buffer(2)]],
                             constant Layout &s [[buffer(3)]],
                             device const ushort *scales [[buffer(4)]],
                             device const ushort *biases [[buffer(5)]],
                             uint3 pos [[thread_position_in_grid]], uint3 grid [[threads_per_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint row = pos.x / 32, rows = grid.x / 32, first = pos.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * rows + row;
    words += ulong(row) * ((s.cols >> 5) * 3u);
    scales += ulong(row) * (s.cols >> 6);
    biases += ulong(row) * (s.cols >> 6);
    if (PairTile == 8) seq3_tile<1, 8>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 7) seq3_tile<1, 7>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 6) seq3_tile<1, 6>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 5) seq3_tile<1, 5>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 4) seq3_tile<1, 4>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 3) seq3_tile<1, 3>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 2) seq3_tile<1, 2>(x, words, y, s, scales, biases, rows, lane);
    else {
        if (s.cols % 512 == 0) seq3_tile<1, 1, 2>(x, words, y, s, scales, biases, rows, lane);
        else seq3_tile<1, 1>(x, words, y, s, scales, biases, rows, lane);
    }
}

kernel void affine_3bit_pairs(device const float *x [[buffer(0)]],
                              device const uint *words [[buffer(1)]],
                              device float *y [[buffer(2)]],
                              constant Layout &s [[buffer(3)]],
                              device const ushort *scales [[buffer(4)]],
                              device const ushort *biases [[buffer(5)]],
                              uint3 pos [[thread_position_in_grid]], uint3 grid [[threads_per_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint row = (pos.x / 32) * 2, rows = (grid.x / 32) * 2, first = pos.y * PairTile;
    x += ulong(first) * s.cols;
    y += ulong(first) * rows + row;
    words += ulong(row) * ((s.cols >> 5) * 3u);
    scales += ulong(row) * (s.cols >> 6);
    biases += ulong(row) * (s.cols >> 6);
    if (PairTile == 8) seq3_tile<2, 8>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 7) seq3_tile<2, 7>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 6) seq3_tile<2, 6>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 5) seq3_tile<2, 5>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 4) seq3_tile<2, 4>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 3) seq3_tile<2, 3>(x, words, y, s, scales, biases, rows, lane);
    else if (PairTile == 2) {
        if (s.cols % 512 == 0) seq3_tile<2, 2, 2>(x, words, y, s, scales, biases, rows, lane);
        else seq3_tile<2, 2>(x, words, y, s, scales, biases, rows, lane);
    } else {
        if (s.cols % 512 == 0) seq3_tile<2, 1, 2>(x, words, y, s, scales, biases, rows, lane);
        else seq3_tile<2, 1>(x, words, y, s, scales, biases, rows, lane);
    }
}

inline Seq4Row expert_row(device const uint *w, uint row, uint cols, uint rows) {
    ulong elements = ulong(cols) * rows;
    auto scales = reinterpret_cast<device const ushort *>(w + elements / 8);
    return seq4_row(w, scales, scales + elements / 64, cols, row);
}

// Flatten (selected expert, input) pairs so no grid work is wasted on
// padding shorter lists. Packed weights, scales and biases are contiguous.
struct ExpertGridShape {
    device const uint *planes[17];
    uint cols, rows, activate;
    uint expert[17 * 8];
};

kernel void expert_grid(device const float *x [[buffer(0)]],
                        device float *y [[buffer(1)]],
                        device atomic_uint *invalid [[buffer(2)]],
                        constant ExpertGridShape &s [[buffer(3)]],
                        uint3 position [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint row = position.x / 32;
    device const uint *w = s.planes[s.expert[position.y]];
    Seq4Row tile[1] = {expert_row(w, row, s.cols, s.rows)};
    float sum[1][1] = {};
    seq4_dot<1, 1>(x + position.y * s.cols, tile, s.cols, lane, sum);
    if (lane == 0) {
        float v = sum[0][0];
        uint index = position.y * s.rows + row;
        if (s.activate) {
            float gate = y[index];
            float hidden = finish_row(gate, 1.0f) * v;
            if (!isfinite(gate) || !isfinite(v) || !isfinite(hidden))
                atomic_store_explicit(invalid, 1u, memory_order_relaxed);
            v = hidden;
        }
        y[index] = v;
    }
}

// Native MLX Q2, group 128, half or bfloat parameters. Keep the same
// per-lane column order as affine_gemv: lane, lane+32, lane+64, lane+96.
// Each group spans eight U32s. A lane has the same shift for all four
// products and the whole SIMD group uses one scale/bias pair.
inline float q2_g128_lane(device const float *x, device const uint *words,
                          device const uchar *scales, device const uchar *biases,
                          uint groups, uint format, uint lane) {
    const uint shift = (lane & 15u) * 2u;
    float sum = 0.0f;
    for (uint g = 0; g < groups; ++g) {
        const float scale = read_float(scales, g, format);
        const float bias = read_float(biases, g, format);
        const uint base = g * 8u + (lane >> 4);
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4; ++k) {
            uint code = (words[base + 2u * k] >> shift) & 3u;
            float weight = float(code) * scale + bias;
            sum += weight * x[g * 128u + 32u * k + lane];
        }
    }
    return sum;
}

// Same buffer bindings as q35_q2_g128_quads, but buffer 5 carries Layout.
// The grid width tracks the current output fragment, including odd row tails.
kernel void affine_q2_g128(device const float *x [[buffer(0)]],
                            device const uint *weights [[buffer(1)]],
                            device const uchar *scales [[buffer(2)]],
                            device const uchar *biases [[buffer(3)]],
                            device float *y [[buffer(4)]],
                            constant Layout &s [[buffer(5)]],
                            uint3 pos [[thread_position_in_grid]],
                            uint3 grid [[threads_per_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint row = pos.x / 32u;
    ulong p = ulong(row) * s.param_stride;
    float part = q2_g128_lane(x + ulong(pos.y) * s.cols,
        weights + ulong(row) * (s.weight_stride / 4u),
        scales + p, biases + p, s.cols / 128u, s.format, lane);
    float result = simd_sum(part);
    if (lane == 0) y[ulong(pos.y) * (grid.x / 32u) + row] = finish_row(result, s.silu_scale);
}

kernel void affine_gemv(device const float *x [[buffer(0)]],
                        device const uchar *weights [[buffer(1)]],
                        device float *y [[buffer(2)]],
                        constant Layout &s [[buffer(3)]],
                        device const uchar *scales [[buffer(4)]],
                        device const uchar *biases [[buffer(5)]],
                        uint3 position [[thread_position_in_grid]],
                        uint3 grid [[threads_per_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint row = position.x / 32;
    x += ulong(position.y) * s.cols;
    y += ulong(position.y) * (grid.x / 32);
    device const uint *words = reinterpret_cast<device const uint *>(weights + row * s.weight_stride);
    device const uchar *scale = scales + row * s.param_stride;
    device const uchar *bias = biases + row * s.param_stride;
    float sum = 0;
    if (s.group == 64 && s.format == 2 && s.cols % 256 == 0 && (s.bits == 3 || s.bits == 4 || s.bits == 8)) {
        auto a = reinterpret_cast<device const ushort *>(scale);
        auto b = reinterpret_cast<device const ushort *>(bias);
        float sum1[1][1] = {};
        if (s.bits == 4) {
            Seq4Row r[1] = {{words, a, b}};
            seq4_dot<1, 1, 1>(x, r, s.cols, lane, sum1);
        } else if (s.bits == 8) {
            Seq8Row r[1] = {{reinterpret_cast<device const uint2 *>(weights + row * s.weight_stride), a, b}};
            seq8_dot<1, 1, 1>(x, r, s.cols, lane, sum1);
        } else {
            Seq3Row r[1] = {{words, a, b}};
            seq3_dot<1, 1, 1>(x, r, s.cols, lane, sum1);
        }
        if (lane == 0) y[row] = finish_row(sum1[0][0], s.silu_scale);
        return;
    }
    uint mask = (1u << s.bits) - 1;
    for (ulong col = lane; col < s.cols; col += 32) {
        ulong bit = col * s.bits;
        ulong word = bit / 32;
        uint shift = uint(bit % 32);
        uint code = words[word] >> shift;
        // Complete packed rows guarantee a second word only on a crossing.
        if (shift + s.bits > 32) code |= words[word + 1] << (32 - shift);
        uint group = uint(col) / s.group;
        float weight = float(code & mask) * read_float(scale, group, s.format)
                     + read_float(bias, group, s.format);
        sum += weight * x[col];
    }
    float result = simd_sum(sum);
    if (lane == 0) y[row] = finish_row(result, s.silu_scale);
}

// Host selects only 4-bit BF16 group64 rows with cols divisible by 256.
// Each SIMD group reuses one row across four consecutive inputs, preserving
// affine64_dot<4>'s lane mapping and accumulation order for each input.
kernel void affine_tile(device const float *x [[buffer(0)]],
                        device const uchar *weights [[buffer(1)]],
                        device float *y [[buffer(2)]],
                        constant Layout &s [[buffer(3)]],
                        device const uchar *scales [[buffer(4)]],
                        device const uchar *biases [[buffer(5)]],
                        uint3 position [[thread_position_in_grid]],
                        uint3 grid [[threads_per_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint row = position.x / 32;
    uint rows = grid.x / 32;
    ulong first = ulong(position.y) * 4;
    x += first * s.cols;
    y += first * rows + row;
    auto words = reinterpret_cast<device const uint *>(weights + row * s.weight_stride);
    auto scale = reinterpret_cast<device const ushort *>(scales + row * s.param_stride);
    auto bias = reinterpret_cast<device const ushort *>(biases + row * s.param_stride);
    Seq4Row r[1] = {{words, scale, bias}};
    float sum[4][1] = {};
    seq4_dot<1, 4, 1>(x, r, s.cols, lane, sum);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        if (lane == 0) y[ulong(i) * rows] = finish_row(sum[i][0], s.silu_scale);
    }
}
