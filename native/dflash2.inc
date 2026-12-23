// Native Metal host bridge for DFlash2 speculative drafting.
// Included from linear.m so it shares the Metal device, queue, staging buffer,
// packed lm_head projection pipeline, and wait accounting.

typedef struct {
    uint32_t hidden;
    uint32_t intermediate;
    uint32_t num_layers;
    uint32_t nq;
    uint32_t nk;
    uint32_t hd;
    uint32_t num_captures;
    uint32_t block_size;
    uint32_t window;
    uint32_t ring_cap;
    uint32_t conv_ks;
    uint32_t conv_group;
    uint32_t selector_rank;
    uint32_t selector_top_k;
    uint32_t causal;
    uint32_t weight_bits;
    uint32_t weight_format;
    float eps;
    float theta;
} DFlash2Config;

typedef struct {
    size_t input_norm;
    size_t post_norm;
    size_t attn_base;
    size_t attn_kproj;
    size_t mlp_base;
    size_t mlp_kproj;
    size_t q_proj;
    size_t k_proj;
    size_t v_proj;
    size_t o_proj;
    size_t q_norm;
    size_t k_norm;
    size_t gate_proj;
    size_t up_proj;
    size_t down_proj;
    float ts_attn_kproj;
    float ts_mlp_kproj;
    float ts_q_proj;
    float ts_k_proj;
    float ts_v_proj;
    float ts_o_proj;
    float ts_gate_proj;
    float ts_up_proj;
    float ts_down_proj;
} DFlash2LayerOffsets;

typedef struct {
    size_t fc;
    size_t hidden_norm;
    size_t final_norm;
    size_t selector_proj;
    float ts_fc;
    float ts_selector_proj;
    const DFlash2LayerOffsets *layers;
} DFlash2WeightsLayout;

@interface EmlxDFlash2 : NSObject {
@public
    DFlash2Config cfg;
    id<MTLCommandQueue> queue;
    id mtl4;
    id<MTLBuffer> weights;
    id<MTLBuffer> scratch;
    id<MTLBuffer> work_priv;
    DFlash2LayerOffsets *layers;
    size_t off_fc;
    size_t off_hidden_norm;
    size_t off_final_norm;
    size_t off_selector_proj;
    float ts_fc;
    float ts_selector_proj;
    // Scratch buffer layout offsets
    size_t s_ctx_in;
    size_t s_h_ctx;
    size_t s_h;
    size_t s_x;
    size_t s_dyn;
    size_t s_x_prep;
    size_t s_q;
    size_t s_pk;
    size_t s_pv;
    size_t s_ck;
    size_t s_cv;
    size_t s_attn_out;
    size_t s_branch;
    size_t s_mlp_mid;
    size_t s_mlp_up;
    size_t s_work;
    size_t work_bytes;
    size_t s_norm_out;
    size_t s_proj_out;
    size_t s_topk_tiles;
    size_t s_topk_out;
    size_t s_invalid;
}
@end
@implementation EmlxDFlash2
- (void)dealloc {
    mtl4_untrack_buffer(weights);
    mtl4_untrack_buffer(scratch);
    mtl4_untrack_buffer(work_priv);
    mtl4 = nil;
    free(layers);
}
@end

static inline void dflash_f32_to_f16(_Float16 *dst, const float *src, size_t n) {
    // Clamp to FP16 finite range so large target hidden outliers never become +-Inf -> NaN.
    const float32x4_t vmin = vdupq_n_f32(-65504.0f);
    const float32x4_t vmax = vdupq_n_f32(65504.0f);
    size_t i = 0;
    float16_t *d16 = (float16_t *)dst;
    for (; i + 8 <= n; i += 8) {
        float32x4_t a = vminq_f32(vmaxq_f32(vld1q_f32(src + i), vmin), vmax);
        float32x4_t b = vminq_f32(vmaxq_f32(vld1q_f32(src + i + 4), vmin), vmax);
        float16x4_t lo = vcvt_f16_f32(a);
        float16x4_t hi = vcvt_f16_f32(b);
        vst1q_f16(d16 + i, vcombine_f16(lo, hi));
    }
    for (; i < n; ++i) {
        float v = src[i];
        if (v > 65504.0f) v = 65504.0f;
        else if (v < -65504.0f) v = -65504.0f;
        dst[i] = (_Float16)v;
    }
}

typedef struct {
    uint32_t cols, rows, inputs, x_f16;
} DFlashGemmShape;

typedef struct {
    uint32_t dim, out_f16;
    float eps;
} DFlashNormShape;

typedef struct {
    uint32_t hidden, length, ks, group_size, set, add_residual, out_f16;
} DFlashConvShape;

typedef struct {
    uint32_t hidden, length, ks, group_size, set, skip_first, write_half;
    float eps;
} DFlashConvNormShape;

typedef struct {
    uint32_t count, nq, nk, hd, ring_cap, pos_base;
    float eps, theta;
} DFlashRopeShape;

typedef struct {
    uint32_t block_len, nq, nk, hd, ring_cap, window, total_ctx, causal, out_f16;
    float eps, theta;
} DFlashAttnShape;

typedef struct {
    float val;
    uint32_t id;
} DFlashTopKEntry;

typedef struct {
    uint32_t vocab, tiles, k, prefix, tail_start;
} DFlashTopKShape;

enum { DFlashChunk = 8, DFlashTopKTiles = 256 };

static inline bool dflash_uses_quant_engine(DFlash2Config c) {
    return c.weight_format != QuantFmtBf16 &&
           c.weight_format != QuantFmtInt8Affine &&
           c.weight_format != QuantFmtInt4Affine;
}

void *emlx_dflash2_create(void *linear_handle, DFlash2Config cfg,
                          const uint8_t *blob, size_t blob_bytes,
                          DFlash2WeightsLayout layout,
                          char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)linear_handle;
        id<MTLDevice> device = linear->queue.device;
        bool use_qe = dflash_uses_quant_engine(cfg);
        if (!cfg.num_layers || !cfg.hidden || !cfg.intermediate || !cfg.nq || !cfg.nk || !cfg.hd ||
            cfg.hd > 128 || cfg.nq % cfg.nk != 0 || !cfg.block_size || cfg.block_size > DFlashChunk ||
            !cfg.conv_ks || !cfg.conv_group || cfg.hidden % cfg.conv_group != 0 ||
            !cfg.ring_cap || !cfg.selector_top_k || cfg.selector_top_k > 16 ||
            cfg.weight_format > QuantFmtInt4Row ||
            (!use_qe && cfg.weight_bits != 16 && cfg.weight_bits != 8 && cfg.weight_bits != 4) ||
            (!use_qe && cfg.weight_bits == 8 && (cfg.hidden % 128 != 0 || cfg.intermediate % 128 != 0 || (cfg.nq * cfg.hd) % 128 != 0)) ||
            (!use_qe && cfg.weight_bits == 4 && (cfg.hidden % 256 != 0 || cfg.intermediate % 256 != 0 || (cfg.nq * cfg.hd) % 256 != 0)) ||
            (use_qe && (cfg.hidden % 32 != 0 || cfg.intermediate % 32 != 0 || (cfg.nq * cfg.hd) % 32 != 0)) ||
            blob_bytes == 0 || blob_bytes > device.maxBufferLength) {
            report(error, capacity, @"Invalid DFlash2 model configuration");
            return NULL;
        }
        EmlxDFlash2 *df = [EmlxDFlash2 new];
        if (!df) {
            report(error, capacity, @"Could not allocate DFlash2 model object");
            return NULL;
        }
        df->cfg = cfg;
        df->queue = [device newCommandQueue] ?: linear->queue;
        df->layers = calloc(cfg.num_layers, sizeof(DFlash2LayerOffsets));
        if (!df->layers) {
            report(error, capacity, @"Could not allocate DFlash2 layer offsets");
            return NULL;
        }
        memcpy(df->layers, layout.layers, cfg.num_layers * sizeof(DFlash2LayerOffsets));
        df->off_fc = layout.fc;
        df->off_hidden_norm = layout.hidden_norm;
        df->off_final_norm = layout.final_norm;
        df->off_selector_proj = layout.selector_proj;
        df->ts_fc = layout.ts_fc;
        df->ts_selector_proj = layout.ts_selector_proj;

        // Upload immutable draft weights once into GPU-private storage (zero CPU coherency
        // overhead on every draft step), falling back to shared storage if blit is unavailable.
        id<MTLBuffer> stage_w = [device newBufferWithBytes:blob
                                                    length:blob_bytes
                                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> priv_w = stage_w ? [device newBufferWithLength:blob_bytes
                                                             options:MTLResourceStorageModePrivate] : nil;
        if (stage_w && priv_w) {
            id<MTLCommandBuffer> bcb = [df->queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
            if (bcb && blit) {
                [blit copyFromBuffer:stage_w sourceOffset:0 toBuffer:priv_w destinationOffset:0 size:blob_bytes];
                [blit endEncoding];
                [bcb commit];
                [bcb waitUntilCompleted];
                if (bcb.status == MTLCommandBufferStatusCompleted) {
                    df->weights = priv_w;
                }
            }
        }
        if (!df->weights) {
            df->weights = stage_w ?: [device newBufferWithBytes:blob
                                                         length:blob_bytes
                                                        options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        }
        if (!df->weights) {
            report(error, capacity, @"Could not allocate DFlash2 weight buffer");
            return NULL;
        }

        size_t maxM = DFlashChunk;
        size_t groups = cfg.hidden / cfg.conv_group;
        size_t dyn_dim = 2 * cfg.conv_ks * groups;
        size_t q_dim = (size_t)cfg.nq * cfg.hd;
        size_t kv_dim = (size_t)cfg.nk * cfg.hd;
        size_t concat_dim = (size_t)cfg.num_captures * cfg.hidden;
        size_t cursor = 0, limit = device.maxBufferLength;
        size_t max_proj_dim = MAX((size_t)cfg.hidden, (size_t)cfg.intermediate);
        size_t work_need = quant_align256(maxM * concat_dim * sizeof(uint16_t))
                         + quant_align256(8u * maxM * max_proj_dim * sizeof(float));
        bool ok =
            region(&cursor, maxM * concat_dim, sizeof(float), limit, &df->s_ctx_in) &&
            region(&cursor, maxM * cfg.hidden, sizeof(float), limit, &df->s_h_ctx) &&
            region(&cursor, maxM * cfg.hidden, sizeof(float), limit, &df->s_h) &&
            region(&cursor, maxM * cfg.hidden, sizeof(float), limit, &df->s_x) &&
            region(&cursor, maxM * dyn_dim, sizeof(float), limit, &df->s_dyn) &&
            region(&cursor, maxM * cfg.hidden, sizeof(float), limit, &df->s_x_prep) &&
            region(&cursor, maxM * q_dim, sizeof(float), limit, &df->s_q) &&
            region(&cursor, maxM * kv_dim, sizeof(float), limit, &df->s_pk) &&
            region(&cursor, maxM * kv_dim, sizeof(float), limit, &df->s_pv) &&
            region(&cursor, (size_t)cfg.num_layers * maxM * kv_dim, sizeof(float), limit, &df->s_ck) &&
            region(&cursor, (size_t)cfg.num_layers * maxM * kv_dim, sizeof(float), limit, &df->s_cv) &&
            region(&cursor, maxM * q_dim, sizeof(float), limit, &df->s_attn_out) &&
            region(&cursor, maxM * cfg.hidden, sizeof(float), limit, &df->s_branch) &&
            region(&cursor, maxM * cfg.intermediate, sizeof(float), limit, &df->s_mlp_mid) &&
            region(&cursor, maxM * cfg.intermediate, sizeof(float), limit, &df->s_mlp_up) &&
            region(&cursor, maxM * cfg.hidden, sizeof(float), limit, &df->s_norm_out) &&
            region(&cursor, maxM * cfg.selector_rank, sizeof(float), limit, &df->s_proj_out) &&
            region(&cursor, maxM * DFlashTopKTiles * 16, sizeof(DFlashTopKEntry), limit, &df->s_topk_tiles) &&
            region(&cursor, maxM * 16, sizeof(DFlashTopKEntry), limit, &df->s_topk_out) &&
            region(&cursor, 1, sizeof(uint32_t), limit, &df->s_invalid);
        if (!ok) {
            report(error, capacity, @"DFlash2 scratch layout overflow");
            return NULL;
        }
        df->s_work = 0;
        df->work_bytes = work_need;
        df->scratch = [device newBufferWithLength:cursor options:MTLResourceStorageModeShared];
        df->work_priv = [device newBufferWithLength:work_need options:MTLResourceStorageModePrivate];
        if (!df->scratch || !df->work_priv) {
            report(error, capacity, @"Could not allocate DFlash2 scratch buffer");
            return NULL;
        }
        if (dflash_uses_quant_engine(cfg)) {
            quant_prewarm(linear, cfg.weight_format);
        }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            df->mtl4 = mtl4_state_create(device, (256u << 10), false);
        }
#endif
        return (__bridge_retained void *)df;
    }
}

void emlx_dflash2_destroy(void *handle) {
    @autoreleasepool { (void)(__bridge_transfer EmlxDFlash2 *)handle; }
}

void *emlx_dflash2_state_create(void *linear_handle, void *model_handle, char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)linear_handle;
        EmlxDFlash2 *df = (__bridge EmlxDFlash2 *)model_handle;
        DFlash2Config c = df->cfg;
        size_t bytes = (size_t)c.num_layers * 2 * c.ring_cap * c.nk * c.hd * sizeof(float);
        if (bytes > linear->queue.device.maxBufferLength) {
            report(error, capacity, @"DFlash2 KV cache exceeds Metal maxBufferLength");
            return NULL;
        }
        id<MTLBuffer> kv = [linear->queue.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!kv) {
            report(error, capacity, @"Could not allocate DFlash2 private KV cache");
            return NULL;
        }
        return (__bridge_retained void *)kv;
    }
}

void emlx_dflash2_state_destroy(void *state_handle) {
    @autoreleasepool {
        if (state_handle) {
            id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)state_handle;
            mtl4_untrack_buffer(b);
        }
    }
}

static inline void dflash_barrier(id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> buf) {
    if (encoder.dispatchType == MTLDispatchTypeSerial) return;
    id<MTLResource> res = buf;
    [encoder memoryBarrierWithResources:&res count:1];
}

static inline void dflash_barrier2(id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> a, id<MTLBuffer> b) {
    if (encoder.dispatchType == MTLDispatchTypeSerial) return;
    id<MTLResource> res[2] = {a, b};
    [encoder memoryBarrierWithResources:res count:2];
}

static inline void quant_matrix_offsets(uint32_t weight_bits, size_t base, uint32_t rows, uint32_t cols,
                                        size_t *scales_off, size_t *biases_off) {
    size_t raw_codes = (weight_bits == 4) ? ((size_t)rows * (cols / 2)) : ((size_t)rows * cols);
    size_t code_bytes = (raw_codes + 255) & ~(size_t)255;
    size_t param_bytes = ((size_t)rows * (cols / 64) * sizeof(uint16_t) + 255) & ~(size_t)255;
    *scales_off = base + code_bytes;
    *biases_off = *scales_off + param_bytes;
}

static void encode_dflash_gemm_ex(EmlxLinear *linear, EmlxDFlash2 *df, id<MTLComputeCommandEncoder> encoder,
                                  uint32_t x_f16,
                                  id<MTLBuffer> x_buf, size_t x_off,
                                  id<MTLBuffer> w_buf, size_t w_off, float tensor_scale,
                                  id<MTLBuffer> y_buf, size_t y_off,
                                  uint32_t cols, uint32_t rows, uint32_t inputs,
                                  bool allow_work) {
    DFlash2Config c = df->cfg;
    if (dflash_uses_quant_engine(c)) {
        encode_quant_matmul(linear, encoder, c.weight_format, x_f16, 0u,
                            x_buf, x_off, w_buf, w_off, y_buf, y_off,
                            cols, rows, inputs, tensor_scale,
                            allow_work ? df->work_priv : nil,
                            0,
                            allow_work ? df->work_bytes : 0, 0u);
        return;
    }
    uint32_t weight_bits = c.weight_bits;
    DFlashGemmShape s = {cols, rows, inputs, x_f16};
    if (weight_bits == 4 || weight_bits == 8) {
        size_t sc_off = 0, bi_off = 0;
        quant_matrix_offsets(weight_bits, w_off, rows, cols, &sc_off, &bi_off);
        uint32_t k4_align = (weight_bits == 4) ? 1024u : 512u;
        if (!x_f16 && rows <= 512 && cols >= 2048 && cols % k4_align == 0) {
            id<MTLComputePipelineState> pk4 = linear->pipelines[(weight_bits == 4 ? DFlashQ4GemmK4 : DFlashQ8GemmK4) + (inputs - 1)];
            if (pk4.maxTotalThreadsPerThreadgroup >= 128) {
                [encoder setComputePipelineState:pk4];
                [encoder setBuffer:x_buf offset:x_off atIndex:0];
                [encoder setBuffer:w_buf offset:w_off atIndex:1];
                [encoder setBuffer:w_buf offset:sc_off atIndex:2];
                [encoder setBuffer:w_buf offset:bi_off atIndex:3];
                [encoder setBuffer:y_buf offset:y_off atIndex:4];
                [encoder setBytes:&s length:sizeof(s) atIndex:5];
                [encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
        }
        if (weight_bits == 4 && rows >= 1024 && rows % 4 == 0 && cols >= 8192 && cols % 256 == 0) {
            id<MTLComputePipelineState> pq = linear->pipelines[DFlashQ4Quad + (inputs - 1)];
            [encoder setComputePipelineState:pq];
            [encoder setBuffer:x_buf offset:x_off atIndex:0];
            [encoder setBuffer:w_buf offset:w_off atIndex:1];
            [encoder setBuffer:w_buf offset:sc_off atIndex:2];
            [encoder setBuffer:w_buf offset:bi_off atIndex:3];
            [encoder setBuffer:y_buf offset:y_off atIndex:4];
            [encoder setBytes:&s length:sizeof(s) atIndex:5];
            size_t threads = pq.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
            [encoder dispatchThreads:MTLSizeMake((size_t)(rows / 4) * SimdWidth, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            return;
        }
        id<MTLComputePipelineState> p = linear->pipelines[(weight_bits == 4 ? DFlashQ4Gemm : DFlashQ8Gemm) + (inputs - 1)];
        [encoder setComputePipelineState:p];
        [encoder setBuffer:x_buf offset:x_off atIndex:0];
        [encoder setBuffer:w_buf offset:w_off atIndex:1];
        [encoder setBuffer:w_buf offset:sc_off atIndex:2];
        [encoder setBuffer:w_buf offset:bi_off atIndex:3];
        [encoder setBuffer:y_buf offset:y_off atIndex:4];
        [encoder setBytes:&s length:sizeof(s) atIndex:5];
        size_t pairs = (rows + 1) / 2;
        size_t threads = p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
        [encoder dispatchThreads:MTLSizeMake(pairs * SimdWidth, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return;
    }
    if (rows <= 512 && cols >= 2048 && cols % 512 == 0) {
        id<MTLComputePipelineState> pk4 = linear->pipelines[DFlashGemmK4 + (inputs - 1)];
        if (pk4.maxTotalThreadsPerThreadgroup >= 128) {
            [encoder setComputePipelineState:pk4];
            [encoder setBuffer:x_buf offset:x_off atIndex:0];
            [encoder setBuffer:w_buf offset:w_off atIndex:1];
            [encoder setBuffer:y_buf offset:y_off atIndex:2];
            [encoder setBytes:&s length:sizeof(s) atIndex:3];
            [encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
    }
    id<MTLComputePipelineState> p = linear->pipelines[DFlashGemm + (inputs - 1)];
    [encoder setComputePipelineState:p];
    [encoder setBuffer:x_buf offset:x_off atIndex:0];
    [encoder setBuffer:w_buf offset:w_off atIndex:1];
    [encoder setBuffer:y_buf offset:y_off atIndex:2];
    [encoder setBytes:&s length:sizeof(s) atIndex:3];
    size_t pairs = (rows + 1) / 2;
    size_t threads = p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
    [encoder dispatchThreads:MTLSizeMake(pairs * SimdWidth, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

static inline void encode_dflash_gemm(EmlxLinear *linear, EmlxDFlash2 *df, id<MTLComputeCommandEncoder> encoder,
                                      id<MTLBuffer> x_buf, size_t x_off,
                                      id<MTLBuffer> w_buf, size_t w_off, float tensor_scale,
                                      id<MTLBuffer> y_buf, size_t y_off,
                                      uint32_t cols, uint32_t rows, uint32_t inputs,
                                      bool allow_work) {
    encode_dflash_gemm_ex(linear, df, encoder, 0, x_buf, x_off, w_buf, w_off, tensor_scale,
                          y_buf, y_off, cols, rows, inputs, allow_work);
}

typedef struct {
    uint32_t w_off, sc_off, bi_off, out_off, rows, row_prefix;
} DFlashMultiTarget;

typedef struct {
    uint32_t cols, count, inputs, total_rows, x_f16;
    DFlashMultiTarget targets[12];
} DFlashMultiShape;

static bool encode_dflash_multi(EmlxLinear *linear, EmlxDFlash2 *df, id<MTLComputeCommandEncoder> encoder,
                                uint32_t x_f16,
                                id<MTLBuffer> x_buf, size_t x_off,
                                id<MTLBuffer> w_buf, id<MTLBuffer> y_buf,
                                uint32_t cols, uint32_t inputs,
                                const size_t *w_offs, const size_t *y_offs,
                                const uint32_t *rows_arr, const float *tscales, uint32_t n_targets) {
    if (dflash_uses_quant_engine(df->cfg)) {
        return encode_quant_multi(linear, encoder, df->cfg.weight_format, x_f16, 0u,
                                  x_buf, x_off, w_buf, y_buf, cols, inputs,
                                  w_offs, y_offs, rows_arr, tscales, n_targets);
    }
    uint32_t weight_bits = df->cfg.weight_bits;
    if (n_targets < 2 || n_targets > 12 || !inputs || inputs > 8) return false;
    uint32_t align = (weight_bits == 4) ? 256u : (weight_bits == 8) ? 128u : 4u;
    if (cols % align != 0) return false;
    DFlashMultiShape ms = {0};
    ms.cols = cols;
    ms.count = n_targets;
    ms.inputs = inputs;
    ms.x_f16 = x_f16;
    uint32_t prefix = 0;
    for (uint32_t i = 0; i < n_targets; ++i) {
        if (!rows_arr[i] || rows_arr[i] % 2 != 0 || y_offs[i] % sizeof(float) != 0) return false;
        size_t sc_off = 0, bi_off = 0;
        if (weight_bits == 4 || weight_bits == 8) {
            quant_matrix_offsets(weight_bits, w_offs[i], rows_arr[i], cols, &sc_off, &bi_off);
        }
        if (w_offs[i] > UINT32_MAX || sc_off > UINT32_MAX || bi_off > UINT32_MAX ||
            y_offs[i] / sizeof(float) > UINT32_MAX) return false;
        ms.targets[i].w_off = (uint32_t)w_offs[i];
        ms.targets[i].sc_off = (uint32_t)sc_off;
        ms.targets[i].bi_off = (uint32_t)bi_off;
        ms.targets[i].out_off = (uint32_t)(y_offs[i] / sizeof(float));
        ms.targets[i].rows = rows_arr[i];
        ms.targets[i].row_prefix = prefix;
        prefix += rows_arr[i];
    }
    ms.total_rows = prefix;
    size_t pipe_base = (weight_bits == 4) ? DFlashQ4Multi : (weight_bits == 8) ? DFlashQ8Multi : DFlashBf16Multi;
    id<MTLComputePipelineState> p = linear->pipelines[pipe_base + (inputs - 1)];
    size_t threads = p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
    [encoder setComputePipelineState:p];
    [encoder setBuffer:x_buf offset:x_off atIndex:0];
    [encoder setBuffer:w_buf offset:0 atIndex:1];
    [encoder setBuffer:y_buf offset:0 atIndex:2];
    [encoder setBytes:&ms length:sizeof(ms) atIndex:3];
    [encoder dispatchThreads:MTLSizeMake((size_t)(prefix / 2) * SimdWidth, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    return true;
}

static void encode_dflash_head(EmlxLinear *linear, id<MTLComputeCommandEncoder> encoder,
                               const Projection *lm_head, Slice slice,
                               id<MTLBuffer> x_h_buf, size_t x_h_off,
                               size_t count, size_t drafts) {
    Layout s = lm_head->layout;
    bool packed4 = slice.direct && drafts >= 1 && drafts <= 8 && s.quant_fmt == 0u &&
        s.bits == 4 && s.format == 2 && s.group == 64 && s.cols % 256 == 0 &&
        count >= 1024 && count % 2 == 0;
    if (packed4 && drafts >= 3 && linear->u4_nax_half_128 && s.cols >= 2048) {
        id<MTLBuffer> weights = (__bridge id<MTLBuffer>)lm_head->packed;
        struct { uint32_t cols, rows, m, splits; float silu_scale; } np = {
            s.cols, (uint32_t)count, (uint32_t)drafts, 1u, 0.0f
        };
        [encoder setComputePipelineState:linear->u4_nax_half_128];
        [encoder setBuffer:x_h_buf offset:x_h_off atIndex:0];
        [encoder setBuffer:weights offset:slice.weights atIndex:1];
        [encoder setBuffer:weights offset:slice.scales atIndex:2];
        [encoder setBuffer:weights offset:slice.biases atIndex:3];
        [encoder setBuffer:linear->staging offset:slice.result atIndex:4];
        [encoder setBytes:&np length:sizeof(np) atIndex:5];
        [encoder dispatchThreadgroups:MTLSizeMake((count + 127) / 128, (drafts + 15) / 16, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (packed4 && count % 4 == 0) {
        s.lane_tile = (uint32_t)count;
        id<MTLBuffer> weights = (__bridge id<MTLBuffer>)lm_head->packed;
        id<MTLComputePipelineState> p = linear->pipelines[DFlashHeadHalf + (drafts - 1)];
        [encoder setComputePipelineState:p];
        [encoder setBuffer:x_h_buf offset:x_h_off atIndex:0];
        [encoder setBuffer:weights offset:slice.weights atIndex:1];
        [encoder setBuffer:linear->staging offset:slice.result atIndex:2];
        [encoder setBytes:&s length:sizeof(s) atIndex:3];
        [encoder setBuffer:weights offset:slice.scales atIndex:4];
        [encoder setBuffer:weights offset:slice.biases atIndex:5];
        size_t threads = p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
        [encoder dispatchThreads:MTLSizeMake((count / 4) * SimdWidth, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return;
    }
    project(linear, encoder, lm_head, slice, 0, count, drafts);
}

static void encode_dflash_swiglu(EmlxLinear *linear, EmlxDFlash2 *df, id<MTLComputeCommandEncoder> encoder,
                                 id<MTLBuffer> x_buf, size_t x_off,
                                 id<MTLBuffer> w_buf, size_t wg_off, float ts_g, size_t wu_off, float ts_u,
                                 id<MTLBuffer> y_buf, size_t y_off,
                                 uint32_t cols, uint32_t rows, uint32_t inputs) {
    DFlash2Config c = df->cfg;
    if (dflash_uses_quant_engine(c)) {
        if (encode_quant_swiglu(linear, encoder, c.weight_format, 1u, 1u,
                                x_buf, x_off, w_buf, wg_off, wu_off, y_buf, y_off,
                                cols, rows, inputs, ts_g, ts_u,
                                df->work_priv, 0, df->work_bytes)) {
            return;
        }
        // Generic fallback (e.g. FP16): gate -> s_mlp_mid, up -> s_mlp_up, then SwiGLU -> s_mlp_mid (f32).
        encode_quant_matmul(linear, encoder, c.weight_format, 1u, 0u,
                            x_buf, x_off, w_buf, wg_off, y_buf, y_off,
                            cols, rows, inputs, ts_g, nil, 0, 0, 0u);
        encode_quant_matmul(linear, encoder, c.weight_format, 1u, 0u,
                            x_buf, x_off, w_buf, wu_off, df->scratch, df->s_mlp_up,
                            cols, rows, inputs, ts_u, nil, 0, 0, 0u);
        dflash_barrier(encoder, df->scratch);
        id<MTLComputePipelineState> sw = linear->pipelines[SwiGlu];
        size_t total = (size_t)inputs * rows;
        [encoder setComputePipelineState:sw];
        [encoder setBuffer:y_buf offset:y_off atIndex:0];
        [encoder setBuffer:df->scratch offset:df->s_mlp_up atIndex:1];
        [encoder setBuffer:y_buf offset:y_off atIndex:2];
        [encoder setBuffer:df->scratch offset:df->s_invalid atIndex:3];
        [encoder dispatchThreads:MTLSizeMake(total, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, total), 1, 1)];
        return;
    }
    uint32_t weight_bits = c.weight_bits;
    DFlashGemmShape s = {cols, rows, inputs, (weight_bits == 4 || weight_bits == 8) ? 1u : 0u};
    if (weight_bits == 4 || weight_bits == 8) {
        size_t gs_off = 0, gb_off = 0, us_off = 0, ub_off = 0;
        quant_matrix_offsets(weight_bits, wg_off, rows, cols, &gs_off, &gb_off);
        quant_matrix_offsets(weight_bits, wu_off, rows, cols, &us_off, &ub_off);
        id<MTLComputePipelineState> p = linear->pipelines[(weight_bits == 4 ? DFlashQ4SwiGlu : DFlashQ8SwiGlu) + (inputs - 1)];
        [encoder setComputePipelineState:p];
        [encoder setBuffer:x_buf offset:x_off atIndex:0];
        [encoder setBuffer:w_buf offset:wg_off atIndex:1];
        [encoder setBuffer:w_buf offset:gs_off atIndex:2];
        [encoder setBuffer:w_buf offset:gb_off atIndex:3];
        [encoder setBuffer:w_buf offset:wu_off atIndex:4];
        [encoder setBuffer:w_buf offset:us_off atIndex:5];
        [encoder setBuffer:w_buf offset:ub_off atIndex:6];
        [encoder setBuffer:y_buf offset:y_off atIndex:7];
        [encoder setBytes:&s length:sizeof(s) atIndex:8];
        size_t threads = p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
        [encoder dispatchThreads:MTLSizeMake((size_t)(rows / 2) * SimdWidth, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return;
    }
    id<MTLComputePipelineState> p = linear->pipelines[DFlashSwiGlu + (inputs - 1)];
    [encoder setComputePipelineState:p];
    [encoder setBuffer:x_buf offset:x_off atIndex:0];
    [encoder setBuffer:w_buf offset:wg_off atIndex:1];
    [encoder setBuffer:w_buf offset:wu_off atIndex:2];
    [encoder setBuffer:y_buf offset:y_off atIndex:3];
    [encoder setBytes:&s length:sizeof(s) atIndex:4];
    size_t threads = p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
    [encoder dispatchThreads:MTLSizeMake((size_t)rows * SimdWidth, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

static void encode_conv_res_norm(EmlxLinear *linear, id<MTLComputeCommandEncoder> encoder,
                                 id<MTLBuffer> branch_buf, size_t branch_off,
                                 id<MTLBuffer> dyn_buf, size_t dyn_off,
                                 id<MTLBuffer> w_buf, size_t base_off, size_t norm_w_off,
                                 id<MTLBuffer> h_buf, size_t h_off,
                                 id<MTLBuffer> out_buf, size_t out_off,
                                 id<MTLBuffer> out_h_buf, size_t out_h_off,
                                 uint32_t hidden, uint32_t length, uint32_t ks, uint32_t group_size,
                                 uint32_t skip_first, uint32_t write_half, float eps) {
    id<MTLComputePipelineState> p = linear->pipelines[DFlashConvResNorm];
    DFlashConvNormShape cs = {hidden, length, ks, group_size, 1, skip_first, write_half, eps};
    [encoder setComputePipelineState:p];
    [encoder setBuffer:branch_buf offset:branch_off atIndex:0];
    [encoder setBuffer:dyn_buf offset:dyn_off atIndex:1];
    [encoder setBuffer:w_buf offset:base_off atIndex:2];
    [encoder setBuffer:h_buf offset:h_off atIndex:3];
    [encoder setBuffer:w_buf offset:norm_w_off atIndex:4];
    [encoder setBuffer:out_buf offset:out_off atIndex:5];
    [encoder setBytes:&cs length:sizeof(cs) atIndex:6];
    [encoder setBuffer:out_h_buf offset:out_h_off atIndex:7];
    size_t threads = (hidden == 2048 && p.maxTotalThreadsPerThreadgroup >= 512) ? 512
                   : p.maxTotalThreadsPerThreadgroup >= 256 ? 256
                   : p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
    [encoder dispatchThreadgroups:MTLSizeMake(length, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

static void encode_dflash_norm(EmlxLinear *linear, id<MTLComputeCommandEncoder> encoder,
                               id<MTLBuffer> x_buf, size_t x_off,
                               id<MTLBuffer> w_buf, size_t w_off,
                               id<MTLBuffer> y_buf, size_t y_off,
                               uint32_t dim, uint32_t rows, uint32_t out_f16, float eps) {
    id<MTLComputePipelineState> p = linear->pipelines[DFlashNorm];
    DFlashNormShape s = {dim, out_f16, eps};
    [encoder setComputePipelineState:p];
    [encoder setBuffer:x_buf offset:x_off atIndex:0];
    [encoder setBuffer:w_buf offset:w_off atIndex:1];
    [encoder setBuffer:y_buf offset:y_off atIndex:2];
    [encoder setBytes:&s length:sizeof(s) atIndex:3];
    size_t threads = (dim == 2048u && p.maxTotalThreadsPerThreadgroup >= 512) ? 512
                   : (p.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth);
    [encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

// Ingest S_new target captured feature rows into the per-request KV ring cache
// (without drafting). Batches all 8-row chunks into ONE single command buffer
// and ONE wait via staging when the context fits in staging (typical prompts).
bool emlx_dflash2_ingest(void *linear_handle, void *model_handle, void *state_handle,
                         const float *ctx_raw, uint32_t ctx_base, uint32_t ctx_count,
                         char *error, size_t capacity) {
    @autoreleasepool {
        if (!ctx_count) return true;
        EmlxLinear *linear = (__bridge EmlxLinear *)linear_handle;
        EmlxDFlash2 *df = (__bridge EmlxDFlash2 *)model_handle;
        id<MTLBuffer> kv = (__bridge id<MTLBuffer>)state_handle;
        DFlash2Config c = df->cfg;
        size_t concat_dim = (size_t)c.num_captures * c.hidden;
        size_t row_bytes = concat_dim * sizeof(float);
        size_t layer_kv_bytes = (size_t)2 * c.ring_cap * c.nk * c.hd * sizeof(float);

        uint32_t fc_f16 = (c.weight_bits == 4 || dflash_uses_quant_engine(c)) ? 1u : 0u;
        size_t in_row_bytes = fc_f16 ? (concat_dim * sizeof(_Float16)) : row_bytes;
        if (ensure_staging(linear, error, capacity) &&
            (size_t)ctx_count <= linear->staging.length / in_row_bytes) {
            if (fc_f16) {
                dflash_f32_to_f16((_Float16 *)linear->staging.contents, ctx_raw, (size_t)ctx_count * concat_dim);
            } else {
                memcpy(linear->staging.contents, ctx_raw, (size_t)ctx_count * row_bytes);
            }
            bool use_mtl4 = false;
            id<MTLCommandBuffer> cb = nil;
            id<MTLComputeCommandEncoder> enc = nil;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            EmlxMtl4State *dm4 = nil;
            if (df->mtl4) {
                if (@available(macOS 26.0, *)) {
                    dm4 = (EmlxMtl4State *)df->mtl4;
                    dm4->u_cursor = 0;
                    dm4->overflow = false;
                    if (mtl4_begin_cb(dm4, 0)) {
                        use_mtl4 = true;
                        enc = (id<MTLComputeCommandEncoder>)(id)dm4->enc_adapter;
                    }
                }
            }
#endif
            if (!use_mtl4) {
                cb = sync_command_buffer(df->queue);
                enc = [cb computeCommandEncoder];
            }
            if (!enc) {
                report(error, capacity, @"Could not encode DFlash2 context ingest");
                return false;
            }
            for (uint32_t done = 0; done < ctx_count; done += DFlashChunk) {
                uint32_t chunk = MIN(ctx_count - done, (uint32_t)DFlashChunk);
                if (done) dflash_barrier(enc, df->scratch);
                encode_dflash_gemm_ex(linear, df, enc, fc_f16, linear->staging, (size_t)done * in_row_bytes,
                                      df->weights, df->off_fc, df->ts_fc,
                                      df->scratch, df->s_h_ctx, (uint32_t)concat_dim, c.hidden, chunk, true);
                dflash_barrier(enc, df->scratch);
                uint32_t ctx_norm_f16 = dflash_uses_quant_engine(c) ? 1u : 0u;
                size_t ctx_norm_off = ctx_norm_f16 ? df->s_x_prep : df->s_h_ctx;
                encode_dflash_norm(linear, enc, df->scratch, df->s_h_ctx, df->weights, df->off_hidden_norm,
                                   df->scratch, ctx_norm_off, c.hidden, chunk, ctx_norm_f16, c.eps);
                dflash_barrier(enc, df->scratch);
                size_t ctx_kv_stride = (size_t)DFlashChunk * c.nk * c.hd * sizeof(float);
                bool fused_kv = false;
                if (c.num_layers * 2 <= 12) {
                    size_t w_offs[12], y_offs[12];
                    uint32_t rows_arr[12];
                    float tscales[12];
                    uint32_t kv_dim = c.nk * c.hd;
                    for (uint32_t l = 0; l < c.num_layers; ++l) {
                        w_offs[2 * l] = df->layers[l].k_proj;
                        y_offs[2 * l] = df->s_ck + l * ctx_kv_stride;
                        rows_arr[2 * l] = kv_dim;
                        tscales[2 * l] = df->layers[l].ts_k_proj;
                        w_offs[2 * l + 1] = df->layers[l].v_proj;
                        y_offs[2 * l + 1] = df->s_cv + l * ctx_kv_stride;
                        rows_arr[2 * l + 1] = kv_dim;
                        tscales[2 * l + 1] = df->layers[l].ts_v_proj;
                    }
                    fused_kv = encode_dflash_multi(linear, df, enc, ctx_norm_f16,
                                                   df->scratch, ctx_norm_off, df->weights, df->scratch,
                                                   c.hidden, chunk, w_offs, y_offs, rows_arr, tscales, c.num_layers * 2);
                }
                if (!fused_kv) {
                    for (uint32_t l = 0; l < c.num_layers; ++l) {
                        DFlash2LayerOffsets lo = df->layers[l];
                        encode_dflash_gemm_ex(linear, df, enc, ctx_norm_f16, df->scratch, ctx_norm_off, df->weights, lo.k_proj, lo.ts_k_proj,
                                              df->scratch, df->s_ck + l * ctx_kv_stride, c.hidden, c.nk * c.hd, chunk, false);
                        encode_dflash_gemm_ex(linear, df, enc, ctx_norm_f16, df->scratch, ctx_norm_off, df->weights, lo.v_proj, lo.ts_v_proj,
                                              df->scratch, df->s_cv + l * ctx_kv_stride, c.hidden, c.nk * c.hd, chunk, false);
                    }
                }
                dflash_barrier(enc, df->scratch);
                for (uint32_t l = 0; l < c.num_layers; ++l) {
                    DFlash2LayerOffsets lo = df->layers[l];
                    DFlashRopeShape rs = {chunk, c.nq, c.nk, c.hd, c.ring_cap, ctx_base + done, c.eps, c.theta};
                    [enc setComputePipelineState:linear->pipelines[DFlashCtxKv]];
                    [enc setBuffer:df->scratch offset:df->s_ck + l * ctx_kv_stride atIndex:0];
                    [enc setBuffer:df->scratch offset:df->s_cv + l * ctx_kv_stride atIndex:1];
                    [enc setBuffer:df->weights offset:lo.k_norm atIndex:2];
                    [enc setBuffer:kv offset:(size_t)l * layer_kv_bytes atIndex:3];
                    [enc setBytes:&rs length:sizeof(rs) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(c.nk, chunk, 1)
                        threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                }
                dflash_barrier(enc, df->scratch);
            }
            [enc endEncoding];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (use_mtl4) {
                if (@available(macOS 26.0, *)) {
                    if (dm4->overflow) {
                        [dm4->cb[0] endCommandBuffer];
                        report(error, capacity, @"DFlash2 Metal 4 uniform buffer overflow");
                        return false;
                    }
                    mtl4_commit_cb(dm4, 0, nil);
                    return mtl4_signal_and_wait(dm4, &linear->waits, error, capacity);
                }
            }
#endif
            return complete(linear, cb, error, capacity);
        }

        uint8_t *sc = df->scratch.contents;
        for (uint32_t done = 0; done < ctx_count; done += DFlashChunk) {
            uint32_t chunk = MIN(ctx_count - done, (uint32_t)DFlashChunk);
            memcpy(sc + df->s_ctx_in, ctx_raw + (size_t)done * concat_dim,
                   (size_t)chunk * row_bytes);
            id<MTLCommandBuffer> cb = sync_command_buffer(df->queue);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!cb || !enc) {
                report(error, capacity, @"Could not encode DFlash2 context ingest");
                return false;
            }
            encode_dflash_gemm(linear, df, enc, df->scratch, df->s_ctx_in, df->weights, df->off_fc, df->ts_fc,
                             df->scratch, df->s_h_ctx, (uint32_t)concat_dim, c.hidden, chunk, true);
            dflash_barrier(enc, df->scratch);
            encode_dflash_norm(linear, enc, df->scratch, df->s_h_ctx, df->weights, df->off_hidden_norm,
                               df->scratch, df->s_h_ctx, c.hidden, chunk, 0u, c.eps);
            dflash_barrier(enc, df->scratch);
            for (uint32_t l = 0; l < c.num_layers; ++l) {
                DFlash2LayerOffsets lo = df->layers[l];
                encode_dflash_gemm(linear, df, enc, df->scratch, df->s_h_ctx, df->weights, lo.k_proj, lo.ts_k_proj,
                                 df->scratch, df->s_ck, c.hidden, c.nk * c.hd, chunk, false);
                encode_dflash_gemm(linear, df, enc, df->scratch, df->s_h_ctx, df->weights, lo.v_proj, lo.ts_v_proj,
                                 df->scratch, df->s_cv, c.hidden, c.nk * c.hd, chunk, false);
                dflash_barrier(enc, df->scratch);
                DFlashRopeShape rs = {chunk, c.nq, c.nk, c.hd, c.ring_cap, ctx_base + done, c.eps, c.theta};
                [enc setComputePipelineState:linear->pipelines[DFlashCtxKv]];
                [enc setBuffer:df->scratch offset:df->s_ck atIndex:0];
                [enc setBuffer:df->scratch offset:df->s_cv atIndex:1];
                [enc setBuffer:df->weights offset:lo.k_norm atIndex:2];
                [enc setBuffer:kv offset:(size_t)l * layer_kv_bytes atIndex:3];
                [enc setBytes:&rs length:sizeof(rs) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(c.nk, chunk, 1)
                    threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                dflash_barrier(enc, df->scratch);
            }
            [enc endEncoding];
            if (!complete(linear, cb, error, capacity)) return false;
        }
        return true;
    }
}

// Run one full DFlash2 draft step in ONE command buffer:
// optional tail context ingest (<= 8 rows) -> 5 draft layers -> final norm ->
// candidate_selector.hidden_projection -> target lm_head (if packed) -> top-K extraction.
// If lm_head is NULL or unpacked, writes normalized draft_hidden [(B-1)*hidden] to `out_hidden`
// and sets `*used_gpu_head = false`.
static const char *const kDfStageNames[] = {
    "fc_ctx", "ctx_kv_norm", "attn_kproj", "attn_conv", "qkv",
    "attn", "o_proj", "attn_crn", "mlp_kproj", "mlp_conv",
    "swiglu", "down_proj", "mlp_crn", "lm_head", "topk"
};
enum { DfStageCount = sizeof(kDfStageNames) / sizeof(*kDfStageNames) };

typedef struct {
    __unsafe_unretained id<MTLCounterSampleBuffer> csb;
    uint8_t stages[128];
    uint32_t count;
} DfProfCtx;

static void df_prof_stage(DfProfCtx *p, id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> *enc_ref, uint8_t stage) {
    if (!p || !p->csb || !cb || p->count >= 128) return;
    if (*enc_ref) { [*enc_ref endEncoding]; *enc_ref = nil; }
    MTLComputePassDescriptor *desc = [MTLComputePassDescriptor computePassDescriptor];
    desc.dispatchType = MTLDispatchTypeConcurrent;
    desc.sampleBufferAttachments[0].sampleBuffer = p->csb;
    desc.sampleBufferAttachments[0].startOfEncoderSampleIndex = p->count * 2;
    desc.sampleBufferAttachments[0].endOfEncoderSampleIndex = p->count * 2 + 1;
    *enc_ref = [cb computeCommandEncoderWithDescriptor:desc];
    p->stages[p->count++] = stage;
}

bool emlx_dflash2_step(void *linear_handle, void *model_handle, void *state_handle,
                       const float *ctx_raw, uint32_t ctx_base, uint32_t ctx_count,
                       const float *block_embeds, uint32_t block_len,
                       const Projection *lm_head,
                       uint32_t head_prefix, uint32_t head_tail_start,
                       float *out_hidden, float *out_proj,
                       uint32_t *out_topk_ids, float *out_topk_vals,
                       bool *used_gpu_head, char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)linear_handle;
        EmlxDFlash2 *df = (__bridge EmlxDFlash2 *)model_handle;
        id<MTLBuffer> kv = (__bridge id<MTLBuffer>)state_handle;
        DFlash2Config c = df->cfg;
        *used_gpu_head = false;
        if (block_len < 2 || block_len > DFlashChunk || ctx_count > DFlashChunk) {
            report(error, capacity, @"Invalid DFlash2 step block or context size");
            return false;
        }
        uint32_t drafts = block_len - 1;
        size_t concat_dim = (size_t)c.num_captures * c.hidden;
        size_t layer_kv_bytes = (size_t)2 * c.ring_cap * c.nk * c.hd * sizeof(float);
        size_t groups = c.hidden / c.conv_group;
        uint32_t dyn_dim = (uint32_t)(2 * c.conv_ks * groups);
        uint32_t total_ctx = ctx_base + ctx_count;

        int df_prof = emlx_profile_mode();
        double df_t0 = df_prof ? CFAbsoluteTimeGetCurrent() : 0.0;
        if (!ensure_staging(linear, error, capacity)) return false;
        Slice head_slice = {0};
        bool gpu_head = lm_head && lm_head->packed &&
            plan_direct(lm_head, drafts, 0, linear->staging.length, &head_slice);

        uint8_t *sc = df->scratch.contents;
        *(uint32_t *)(sc + df->s_invalid) = 0;
        uint32_t fc_f16 = (c.weight_bits == 4 || dflash_uses_quant_engine(c)) ? 1u : 0u;
        if (ctx_count) {
            if (fc_f16) {
                dflash_f32_to_f16((_Float16 *)(sc + df->s_ctx_in), ctx_raw, (size_t)ctx_count * concat_dim);
            } else {
                memcpy(sc + df->s_ctx_in, ctx_raw, (size_t)ctx_count * concat_dim * sizeof(float));
            }
        }
        memcpy(sc + df->s_h, block_embeds, (size_t)block_len * c.hidden * sizeof(float));

        bool use_mtl4 = false;
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nil;
        DfProfCtx dfp = {nil, {0}, 0};
        if (df_prof == 3) {
            dfp.csb = prof_shared_csb(linear->queue.device);
        }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        EmlxMtl4State *dm4 = nil;
        if (!dfp.csb && df->mtl4) {
            if (@available(macOS 26.0, *)) {
                dm4 = (EmlxMtl4State *)df->mtl4;
                dm4->u_cursor = 0;
                dm4->overflow = false;
                if (mtl4_begin_cb(dm4, 0)) {
                    use_mtl4 = true;
                    enc = (id<MTLComputeCommandEncoder>)(id)dm4->enc_adapter;
                }
            }
        }
#endif
        if (!use_mtl4) {
            cb = sync_command_buffer(df->queue);
            if (!dfp.csb) enc = [cb computeCommandEncoder];
            else df_prof_stage(&dfp, cb, &enc, 0);
        }
        if (!enc) {
            report(error, capacity, @"Could not encode DFlash2 draft step");
            return false;
        }
        uint32_t ctx_norm_f16 = dflash_uses_quant_engine(c) ? 1u : 0u;
        size_t ctx_norm_off = ctx_norm_f16 ? df->s_x_prep : df->s_h_ctx;
        if (ctx_count) {
            encode_dflash_gemm_ex(linear, df, enc, fc_f16, df->scratch, df->s_ctx_in, df->weights, df->off_fc, df->ts_fc,
                                  df->scratch, df->s_h_ctx, (uint32_t)concat_dim, c.hidden, ctx_count, true);
            dflash_barrier(enc, df->scratch);
            encode_dflash_norm(linear, enc, df->scratch, df->s_h_ctx, df->weights, df->off_hidden_norm,
                               df->scratch, ctx_norm_off, c.hidden, ctx_count, ctx_norm_f16, c.eps);
            dflash_barrier(enc, df->scratch);
        }
        if (dfp.csb) df_prof_stage(&dfp, cb, &enc, 1);
        id<MTLBuffer> norm_dst = gpu_head ? linear->staging : df->scratch;
        size_t norm_dst_off = gpu_head ? head_slice.input : df->s_norm_out;
        size_t ctx_kv_stride = (size_t)DFlashChunk * c.nk * c.hd * sizeof(float);
        // Project ALL layers' context K/V concurrently with Layer 0 input_norm,
        // then write ALL layers' KV caches concurrently with Layer 0 attn_kproj.
        // Eliminates 4 sequential context-KV stages and 4 KV barriers per draft step.
        if (ctx_count) {
            bool fused_kv = false;
            if (c.num_layers * 2 <= 12) {
                size_t w_offs[12], y_offs[12];
                uint32_t rows_arr[12];
                float tscales[12];
                uint32_t kv_dim = c.nk * c.hd;
                for (uint32_t l = 0; l < c.num_layers; ++l) {
                    w_offs[2 * l] = df->layers[l].k_proj;
                    y_offs[2 * l] = df->s_ck + l * ctx_kv_stride;
                    rows_arr[2 * l] = kv_dim;
                    tscales[2 * l] = df->layers[l].ts_k_proj;
                    w_offs[2 * l + 1] = df->layers[l].v_proj;
                    y_offs[2 * l + 1] = df->s_cv + l * ctx_kv_stride;
                    rows_arr[2 * l + 1] = kv_dim;
                    tscales[2 * l + 1] = df->layers[l].ts_v_proj;
                }
                fused_kv = encode_dflash_multi(linear, df, enc, ctx_norm_f16,
                                               df->scratch, ctx_norm_off, df->weights, df->scratch,
                                               c.hidden, ctx_count, w_offs, y_offs, rows_arr, tscales, c.num_layers * 2);
            }
            if (!fused_kv) {
                for (uint32_t l = 0; l < c.num_layers; ++l) {
                    DFlash2LayerOffsets lo = df->layers[l];
                    encode_dflash_gemm_ex(linear, df, enc, ctx_norm_f16, df->scratch, ctx_norm_off, df->weights, lo.k_proj, lo.ts_k_proj,
                                          df->scratch, df->s_ck + l * ctx_kv_stride, c.hidden, c.nk * c.hd, ctx_count, false);
                    encode_dflash_gemm_ex(linear, df, enc, ctx_norm_f16, df->scratch, ctx_norm_off, df->weights, lo.v_proj, lo.ts_v_proj,
                                          df->scratch, df->s_cv + l * ctx_kv_stride, c.hidden, c.nk * c.hd, ctx_count, false);
                }
            }
        }
        encode_dflash_norm(linear, enc, df->scratch, df->s_h, df->weights, df->layers[0].input_norm,
                           df->scratch, df->s_x, c.hidden, block_len, 0u, c.eps);
        dflash_barrier(enc, df->scratch);
        for (uint32_t l = 0; l < c.num_layers; ++l) {
            DFlash2LayerOffsets lo = df->layers[l];
            size_t kv_off = (size_t)l * layer_kv_bytes;
            if (dfp.csb) df_prof_stage(&dfp, cb, &enc, 2);
            if (l == 0 && ctx_count) {
                DFlashRopeShape rs = {ctx_count, c.nq, c.nk, c.hd, c.ring_cap, ctx_base, c.eps, c.theta};
                [enc setComputePipelineState:linear->pipelines[DFlashCtxKv]];
                for (uint32_t cl = 0; cl < c.num_layers; ++cl) {
                    [enc setBuffer:df->scratch offset:df->s_ck + cl * ctx_kv_stride atIndex:0];
                    [enc setBuffer:df->scratch offset:df->s_cv + cl * ctx_kv_stride atIndex:1];
                    [enc setBuffer:df->weights offset:df->layers[cl].k_norm atIndex:2];
                    [enc setBuffer:kv offset:(size_t)cl * layer_kv_bytes atIndex:3];
                    [enc setBytes:&rs length:sizeof(rs) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(c.nk, ctx_count, 1)
                        threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                }
            }
            uint32_t kproj_f16 = (l > 0 && dflash_uses_quant_engine(c)) ? 1u : 0u;
            encode_dflash_gemm_ex(linear, df, enc, kproj_f16, df->scratch, kproj_f16 ? df->s_norm_out : df->s_x,
                                  df->weights, lo.attn_kproj, lo.ts_attn_kproj,
                                  df->scratch, df->s_dyn, c.hidden, dyn_dim, block_len, true);
            if (dfp.csb) df_prof_stage(&dfp, cb, &enc, 3);
            else if (l == 0 && ctx_count) dflash_barrier2(enc, df->scratch, kv);
            else dflash_barrier(enc, df->scratch);
            uint32_t quant_f16 = (c.weight_bits == 4 || c.weight_bits == 8 || dflash_uses_quant_engine(c)) ? 1u : 0u;
            uint32_t down_f16 = quant_f16;
            {
                DFlashConvShape cs = {c.hidden, block_len, c.conv_ks, c.conv_group, 0, 0, quant_f16};
                size_t conv_n = ((c.hidden & 3u) == 0 && (c.conv_group & 3u) == 0)
                    ? (size_t)block_len * (c.hidden / 4) : (size_t)block_len * c.hidden;
                [enc setComputePipelineState:linear->pipelines[DFlashConv]];
                [enc setBuffer:df->scratch offset:df->s_x atIndex:0];
                [enc setBuffer:df->scratch offset:df->s_dyn atIndex:1];
                [enc setBuffer:df->weights offset:lo.attn_base atIndex:2];
                [enc setBuffer:df->scratch offset:df->s_x_prep atIndex:3];
                [enc setBytes:&cs length:sizeof(cs) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(conv_n, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, conv_n), 1, 1)];
            }
            if (dfp.csb) df_prof_stage(&dfp, cb, &enc, 4);
            else dflash_barrier(enc, df->scratch);

            // Q/K/V projections on block: when using quant engine at M >= 4, run K+V (SIMT multi)
            // concurrently with Q (hardware NAX Split-K) so K+V hides behind Q (~35% faster!).
            if (dflash_uses_quant_engine(c) && block_len >= 4u && c.nq * c.hd >= 1024u) {
                size_t kv_w[2] = {lo.k_proj, lo.v_proj};
                size_t kv_y[2] = {df->s_pk, df->s_pv};
                uint32_t kv_r[2] = {c.nk * c.hd, c.nk * c.hd};
                float kv_ts[2] = {lo.ts_k_proj, lo.ts_v_proj};
                if (!encode_dflash_multi(linear, df, enc, quant_f16,
                                         df->scratch, df->s_x_prep, df->weights, df->scratch,
                                         c.hidden, block_len, kv_w, kv_y, kv_r, kv_ts, 2)) {
                    encode_dflash_gemm_ex(linear, df, enc, quant_f16, df->scratch, df->s_x_prep, df->weights, lo.k_proj, lo.ts_k_proj,
                                     df->scratch, df->s_pk, c.hidden, c.nk * c.hd, block_len, false);
                    encode_dflash_gemm_ex(linear, df, enc, quant_f16, df->scratch, df->s_x_prep, df->weights, lo.v_proj, lo.ts_v_proj,
                                     df->scratch, df->s_pv, c.hidden, c.nk * c.hd, block_len, false);
                }
                encode_dflash_gemm_ex(linear, df, enc, quant_f16, df->scratch, df->s_x_prep, df->weights, lo.q_proj, lo.ts_q_proj,
                                 df->scratch, df->s_q, c.hidden, c.nq * c.hd, block_len, true);
            } else {
                size_t w_offs[3] = {lo.q_proj, lo.k_proj, lo.v_proj};
                size_t y_offs[3] = {df->s_q, df->s_pk, df->s_pv};
                uint32_t rows_arr[3] = {c.nq * c.hd, c.nk * c.hd, c.nk * c.hd};
                float tscales[3] = {lo.ts_q_proj, lo.ts_k_proj, lo.ts_v_proj};
                if (!encode_dflash_multi(linear, df, enc, quant_f16,
                                         df->scratch, df->s_x_prep, df->weights, df->scratch,
                                         c.hidden, block_len, w_offs, y_offs, rows_arr, tscales, 3)) {
                    encode_dflash_gemm_ex(linear, df, enc, quant_f16, df->scratch, df->s_x_prep, df->weights, lo.q_proj, lo.ts_q_proj,
                                     df->scratch, df->s_q, c.hidden, c.nq * c.hd, block_len, true);
                    encode_dflash_gemm_ex(linear, df, enc, quant_f16, df->scratch, df->s_x_prep, df->weights, lo.k_proj, lo.ts_k_proj,
                                     df->scratch, df->s_pk, c.hidden, c.nk * c.hd, block_len, false);
                    encode_dflash_gemm_ex(linear, df, enc, quant_f16, df->scratch, df->s_x_prep, df->weights, lo.v_proj, lo.ts_v_proj,
                                     df->scratch, df->s_pv, c.hidden, c.nk * c.hd, block_len, false);
                }
            }
            if (dfp.csb) df_prof_stage(&dfp, cb, &enc, 5);
            else dflash_barrier(enc, df->scratch);

            // Fused Q/K RMSNorm + NeoX RoPE + striped GQA over ring KV + block KV.
            // Emits half directly when using the quant engine to skip quant_cast_f32_to_f16 + barrier.
            uint32_t attn_out_f16 = dflash_uses_quant_engine(c) ? 1u : 0u;
            {
                DFlashAttnShape as = {block_len, c.nq, c.nk, c.hd, c.ring_cap, c.window, total_ctx, c.causal, attn_out_f16, c.eps, c.theta};
                bool fast_q4 = c.hd == 128 && (c.nq / c.nk) % 4 == 0 &&
                    linear->pipelines[DFlashAttn128Q4].maxTotalThreadsPerThreadgroup >= 256;
                bool fast_attn = !fast_q4 && c.hd == 128 && (c.nq / c.nk) % 2 == 0;
                [enc setComputePipelineState:linear->pipelines[fast_q4 ? DFlashAttn128Q4 : (fast_attn ? DFlashAttn128 : DFlashAttn)]];
                [enc setBuffer:df->scratch offset:df->s_q atIndex:0];
                [enc setBuffer:kv offset:kv_off atIndex:1];
                [enc setBuffer:df->scratch offset:df->s_pk atIndex:2];
                [enc setBuffer:df->scratch offset:df->s_pv atIndex:3];
                [enc setBuffer:df->scratch offset:df->s_attn_out atIndex:4];
                [enc setBuffer:df->weights offset:lo.q_norm atIndex:5];
                [enc setBuffer:df->weights offset:lo.k_norm atIndex:6];
                [enc setBytes:&as length:sizeof(as) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(fast_q4 ? c.nq / 4 : (fast_attn ? c.nq / 2 : c.nq), block_len, 1)
                    threadsPerThreadgroup:MTLSizeMake(fast_q4 ? 256 : 128, 1, 1)];
            }
            if (dfp.csb) df_prof_stage(&dfp, cb, &enc, 6);
            else dflash_barrier(enc, df->scratch);

            // o_proj -> fused (attention_conv.finish + residual add + post_attention_layernorm)
            encode_dflash_gemm_ex(linear, df, enc, attn_out_f16, df->scratch, df->s_attn_out, df->weights, lo.o_proj, lo.ts_o_proj,
                             df->scratch, df->s_branch, c.nq * c.hd, c.hidden, block_len, true);
            if (dfp.csb) df_prof_stage(&dfp, cb, &enc, 7);
            else dflash_barrier(enc, df->scratch);
            uint32_t crn_half = dflash_uses_quant_engine(c) ? 1u : 0u;
            encode_conv_res_norm(linear, enc, df->scratch, df->s_branch, df->scratch, df->s_dyn,
                                 df->weights, lo.attn_base, lo.post_norm,
                                 df->scratch, df->s_h, df->scratch, df->s_x,
                                 df->scratch, df->s_norm_out,
                                 c.hidden, block_len, c.conv_ks, c.conv_group, 0, crn_half, c.eps);
            if (dfp.csb) df_prof_stage(&dfp, cb, &enc, 8);
            else dflash_barrier(enc, df->scratch);

            // MLP sub-layer: mlp_conv.prepare
            encode_dflash_gemm_ex(linear, df, enc, crn_half, df->scratch, crn_half ? df->s_norm_out : df->s_x,
                                  df->weights, lo.mlp_kproj, lo.ts_mlp_kproj,
                                  df->scratch, df->s_dyn, c.hidden, dyn_dim, block_len, true);
            if (dfp.csb) df_prof_stage(&dfp, cb, &enc, 9);
            else dflash_barrier(enc, df->scratch);
            {
                DFlashConvShape cs = {c.hidden, block_len, c.conv_ks, c.conv_group, 0, 0, quant_f16};
                size_t conv_n = ((c.hidden & 3u) == 0 && (c.conv_group & 3u) == 0)
                    ? (size_t)block_len * (c.hidden / 4) : (size_t)block_len * c.hidden;
                [enc setComputePipelineState:linear->pipelines[DFlashConv]];
                [enc setBuffer:df->scratch offset:df->s_x atIndex:0];
                [enc setBuffer:df->scratch offset:df->s_dyn atIndex:1];
                [enc setBuffer:df->weights offset:lo.mlp_base atIndex:2];
                [enc setBuffer:df->scratch offset:df->s_x_prep atIndex:3];
                [enc setBytes:&cs length:sizeof(cs) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(conv_n, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, conv_n), 1, 1)];
            }
            if (dfp.csb) df_prof_stage(&dfp, cb, &enc, 10);
            else dflash_barrier(enc, df->scratch);

            // Fused SwiGLU (gate + up + silu * up) -> down_proj -> fused (mlp_conv.finish + residual + next norm)
            encode_dflash_swiglu(linear, df, enc, df->scratch, df->s_x_prep,
                               df->weights, lo.gate_proj, lo.ts_gate_proj, lo.up_proj, lo.ts_up_proj,
                               df->scratch, df->s_mlp_mid, c.hidden, c.intermediate, block_len);
            if (dfp.csb) df_prof_stage(&dfp, cb, &enc, 11);
            else dflash_barrier(enc, df->scratch);
            encode_dflash_gemm_ex(linear, df, enc, down_f16, df->scratch, df->s_mlp_mid, df->weights, lo.down_proj, lo.ts_down_proj,
                             df->scratch, df->s_branch, c.intermediate, c.hidden, block_len, true);
            if (dfp.csb) df_prof_stage(&dfp, cb, &enc, 12);
            else dflash_barrier(enc, df->scratch);
            if (l + 1 < c.num_layers) {
                encode_conv_res_norm(linear, enc, df->scratch, df->s_branch, df->scratch, df->s_dyn,
                                     df->weights, lo.mlp_base, df->layers[l + 1].input_norm,
                                     df->scratch, df->s_h, df->scratch, df->s_x,
                                     df->scratch, df->s_norm_out,
                                     c.hidden, block_len, c.conv_ks, c.conv_group, 0, crn_half, c.eps);
                dflash_barrier(enc, df->scratch);
            } else {
                encode_conv_res_norm(linear, enc, df->scratch, df->s_branch, df->scratch, df->s_dyn,
                                     df->weights, lo.mlp_base, df->off_final_norm,
                                     df->scratch, df->s_h, norm_dst, norm_dst_off,
                                     df->scratch, df->s_norm_out,
                                     c.hidden, block_len, c.conv_ks, c.conv_group, 1, gpu_head ? 1u : 0u, c.eps);
                if (gpu_head) dflash_barrier2(enc, norm_dst, df->scratch);
                else dflash_barrier(enc, norm_dst);
            }
        }
        if (dfp.csb) df_prof_stage(&dfp, cb, &enc, 13);

        // CandidateSelector hidden_projection runs concurrently with target lm_head!
        uint32_t sel_f16 = (gpu_head && dflash_uses_quant_engine(c)) ? 1u : 0u;
        encode_dflash_gemm_ex(linear, df, enc, sel_f16,
                              sel_f16 ? df->scratch : norm_dst,
                              sel_f16 ? df->s_norm_out : norm_dst_off,
                              df->weights, df->off_selector_proj, df->ts_selector_proj,
                              df->scratch, df->s_proj_out, c.hidden, c.selector_rank, drafts, false);
        if (gpu_head) {
            uint32_t vocab = (uint32_t)lm_head->rows;
            uint32_t tail_rows = (head_tail_start < vocab) ? (vocab - head_tail_start) : 0;
            bool subrange = lm_head->layout.quant_fmt == 0u && head_prefix > 0 && tail_rows > 0 &&
                head_prefix < head_tail_start && (head_prefix + tail_rows + 256 <= vocab);
            size_t tail_result_off = head_slice.result;
            uint32_t tiles;
            if (subrange) {
                Slice tail_s = head_slice;
                tail_s.weights += (size_t)head_tail_start * lm_head->layout.weight_stride;
                tail_s.scales += (size_t)head_tail_start * lm_head->layout.param_stride;
                tail_s.biases += (size_t)head_tail_start * lm_head->layout.param_stride;
                size_t prefix_bytes = ((size_t)drafts * head_prefix * sizeof(float) + 255) & ~(size_t)255;
                tail_s.result = head_slice.result + prefix_bytes;
                tail_result_off = tail_s.result;
                encode_dflash_head(linear, enc, lm_head, head_slice, df->scratch, df->s_norm_out, head_prefix, drafts);
                project(linear, enc, lm_head, tail_s, 0, tail_rows, drafts);
                uint32_t ptiles = MIN((uint32_t)(DFlashTopKTiles - 1), (head_prefix + 511) / 512);
                if (ptiles == 0) ptiles = 1;
                tiles = ptiles + 1;
            } else {
                encode_dflash_head(linear, enc, lm_head, head_slice, df->scratch, df->s_norm_out, vocab, drafts);
                tiles = MIN((uint32_t)DFlashTopKTiles, (vocab + 31) / 32);
            }
            if (dfp.csb) df_prof_stage(&dfp, cb, &enc, 14);
            else dflash_barrier(enc, linear->staging);
            DFlashTopKShape ts = {vocab, tiles, c.selector_top_k, subrange ? head_prefix : 0u, subrange ? head_tail_start : 0u};
            [enc setComputePipelineState:linear->pipelines[DFlashTopkTiles]];
            [enc setBuffer:linear->staging offset:head_slice.result atIndex:0];
            [enc setBuffer:df->scratch offset:df->s_topk_tiles atIndex:1];
            [enc setBuffer:df->scratch offset:df->s_invalid atIndex:2];
            [enc setBytes:&ts length:sizeof(ts) atIndex:3];
            [enc setBuffer:linear->staging offset:tail_result_off atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((tiles + 3) / 4, drafts, 1)
                threadsPerThreadgroup:MTLSizeMake(4 * SimdWidth, 1, 1)];
            dflash_barrier(enc, df->scratch);
            [enc setComputePipelineState:linear->pipelines[DFlashTopkMerge]];
            [enc setBuffer:df->scratch offset:df->s_topk_tiles atIndex:0];
            [enc setBuffer:df->scratch offset:df->s_topk_out atIndex:1];
            [enc setBytes:&ts length:sizeof(ts) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(drafts, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(4 * SimdWidth, 1, 1)];
            if (drafts > 1) ++linear->batched_dispatches;
        }
        [enc endEncoding];
        double df_t1 = df_prof ? CFAbsoluteTimeGetCurrent() : 0.0;
        double gpu_ms = 0.0;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                if (dm4->overflow) {
                    [dm4->cb[0] endCommandBuffer];
                    report(error, capacity, @"DFlash2 Metal 4 uniform buffer overflow");
                    return false;
                }
                __block double fb_gpu_ms = 0.0;
                dispatch_semaphore_t df_fb_sem = df_prof ? dispatch_semaphore_create(0) : nil;
                MTL4CommitOptions *opts = nil;
                if (df_fb_sem) {
                    opts = [MTL4CommitOptions new];
                    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                        if (fb.GPUEndTime > fb.GPUStartTime) fb_gpu_ms = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
                        dispatch_semaphore_signal(df_fb_sem);
                    }];
                }
                mtl4_commit_cb(dm4, 0, opts);
                if (!mtl4_signal_and_wait(dm4, &linear->waits, error, capacity)) return false;
                if (df_fb_sem) {
                    dispatch_semaphore_wait(df_fb_sem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC));
                    gpu_ms = fb_gpu_ms;
                }
            }
        } else
#endif
        {
            if (!complete(linear, cb, error, capacity)) {
                return false;
            }
            if (df_prof && cb.GPUEndTime > cb.GPUStartTime) {
                gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
        }
        if (df_prof) {
            double df_t2 = CFAbsoluteTimeGetCurrent();
            double enc_ms = (df_t1 - df_t0) * 1000.0;
            double wall_ms = (df_t2 - df_t0) * 1000.0;
            static double best_gpu = 1e9, best_wall = 1e9, best_enc = 1e9;
            static double sum_gpu = 0.0, sum_wall = 0.0;
            static double df_st_sum[DfStageCount] = {0};
            static double df_st_min[DfStageCount] = {0};
            static uint64_t df_st_cnt = 0;
            static uint64_t df_cnt = 0;
            static uint32_t last_pfx = 0, last_drafts = 0, last_ctx = 0;
            static bool reg = false;
            if (!reg) {
                reg = true;
                for (int s = 0; s < DfStageCount; ++s) df_st_min[s] = 1e9;
                atexit_b(^{
                    if (df_cnt) {
                        fprintf(stderr, "\n=== [EMLX_DFLASH SUMMARY] calls=%llu best_gpu=%.3fms avg_gpu=%.3fms best_wall=%.3fms avg_wall=%.3fms best_enc=%.3fms last_pfx=%u last_d=%u last_ctx=%u ===\n",
                                (unsigned long long)df_cnt, best_gpu, sum_gpu / (double)df_cnt,
                                best_wall, sum_wall / (double)df_cnt, best_enc, last_pfx, last_drafts, last_ctx);
                    }
                    if (df_st_cnt) {
                        double tot = 0.0;
                        for (int s = 0; s < DfStageCount; ++s) tot += df_st_sum[s] / (double)df_st_cnt;
                        fprintf(stderr, "  [DFLASH STAGES] samples=%llu sum_avg=%.3fms\n", (unsigned long long)df_st_cnt, tot);
                        for (int s = 0; s < DfStageCount; ++s) {
                            double a = df_st_sum[s] / (double)df_st_cnt;
                            fprintf(stderr, "    %-12s avg=%.3fms (%.1f%%)  min=%.3fms\n",
                                    kDfStageNames[s], a, tot > 0 ? 100.0 * a / tot : 0.0,
                                    df_st_min[s] < 1e8 ? df_st_min[s] : 0.0);
                        }
                    }
                });
            }
            ++df_cnt;
            sum_gpu += gpu_ms;
            sum_wall += wall_ms;
            last_pfx = head_prefix; last_drafts = drafts; last_ctx = ctx_count;
            if (gpu_ms > 0.0 && gpu_ms < best_gpu) best_gpu = gpu_ms;
            if (wall_ms < best_wall) best_wall = wall_ms;
            if (enc_ms < best_enc) best_enc = enc_ms;
            if (dfp.csb && dfp.count > 0 && drafts >= 5) {
                NSData *data = [dfp.csb resolveCounterRange:NSMakeRange(0, dfp.count * 2)];
                if (data && data.length >= dfp.count * 2 * sizeof(MTLCounterResultTimestamp)) {
                    const MTLCounterResultTimestamp *ts = (const MTLCounterResultTimestamp *)data.bytes;
                    double acc[DfStageCount] = {0};
                    bool ok_ts = true;
                    for (uint32_t i = 0; i < dfp.count; ++i) {
                        uint64_t t0 = ts[i * 2].timestamp, t1 = ts[i * 2 + 1].timestamp;
                        if (t0 == MTLCounterErrorValue || t1 == MTLCounterErrorValue || t1 < t0) { ok_ts = false; break; }
                        acc[dfp.stages[i]] += (double)(t1 - t0) * 1e-6;
                    }
                    if (ok_ts) {
                        ++df_st_cnt;
                        for (int s = 0; s < DfStageCount; ++s) {
                            df_st_sum[s] += acc[s];
                            if (acc[s] < df_st_min[s]) df_st_min[s] = acc[s];
                        }
                    }
                }
            }
        }

        if (*(uint32_t *)(sc + df->s_invalid)) {
            report(error, capacity, @"non-finite DFlash2 logits");
            return false;
        }
        memcpy(out_proj, sc + df->s_proj_out, (size_t)drafts * c.selector_rank * sizeof(float));
        if (gpu_head) {
            *used_gpu_head = true;
            const DFlashTopKEntry *entries = (const DFlashTopKEntry *)(sc + df->s_topk_out);
            for (uint32_t i = 0; i < drafts * c.selector_top_k; ++i) {
                out_topk_ids[i] = entries[i].id;
                out_topk_vals[i] = entries[i].val;
            }
        } else if (out_hidden) {
            memcpy(out_hidden, sc + df->s_norm_out, (size_t)drafts * c.hidden * sizeof(float));
        }
        return true;
    }
}
