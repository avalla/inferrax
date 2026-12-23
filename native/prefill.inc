// Batched GPU-resident layer-major Metal 4.1 NAX prefill bridge.
// Included at the end of linear.m. Reuses EmlxLinear's device, queue, priv_pool,
// nax_library, and packed weight buffers with zero format conversion.

typedef struct {
    uint32_t m, rows, cols, mode;
} PrefillGemmParams;

typedef struct {
    uint32_t expert_id, slot_start, len, pad;
} PrefillMoeTile;

typedef struct {
    uint32_t width, hidden, num_tiles, k;
} PrefillMoeParams;

typedef struct {
    uint32_t nk, heads, dk, span, pos, gate, rotary, pad;
    float eps, theta, offset;
    int32_t rope_delta;
} PrefillGqaParams;

typedef struct {
    uint32_t width, inject;
    float eps;
} PrefillHcShape;

typedef struct {
    uint32_t width, kernel_size, dilation, ring_cap, base_pos, span, first;
    float eps;
} PrefillPleShape;

static inline void prefill_pool_recycle(EmlxLinear *linear, id<MTLBuffer> buf) {
    if (!buf) return;
    emlx_pool_recycle((__bridge void *)linear->priv_pool, (__bridge_retained void *)buf);
}

typedef struct {
    void **ring_state;
    uint32_t base_pos, embed_dim, kernel, dilation, ring_cap;
    float eps;
    Projection key_proj, value_proj;
    const float *embeds;
    void *norm_key_buf, *norm_query_buf, *norm_conv_buf, *conv_w_buf;
} PrefillPleDesc;

typedef struct {
    void **attn_state;
    uint32_t *qk_slot;
    AttentionShape shape;
    const float *attn_weights;
    void *attn_weights_buf;
    size_t attn_weight_count;
    Projection attn_jobs[5];
    Projection hc_attn[3];
    Projection hc_mlp[3];
    Projection router_jobs[2];
    void *hc_norm_buf[2];
    float eps;
    uint32_t experts, top_k, normalize;
    const PrefillPleDesc *ple;
    QsaShape qsa;
    void **qsa_raw_state;
    void **qsa_block_state;
    const uint32_t *mrope_pos;
    const uint32_t *qsa_blk_mrope_pos;
    uint64_t mrope_axis_lo;
    uint64_t mrope_axis_hi;
} PrefillPreMoeDesc;

typedef struct {
    const PrefillMoeTile *tiles;
    uint32_t num_tiles;
    uint32_t total_slots;
    const uint32_t *sorted_tok;
    const float *sorted_wt;
    const uint32_t *tok_slots;
    const uint64_t *expert_addrs;
    void *const *slabs;
    size_t slab_count;
} PrefillMoeWave;

typedef struct {
    uint32_t width, hidden, top_k, flags; // bit 0: run shared init, bit 1: run final inject
    Projection shared_jobs[3];
    const PrefillMoeWave *waves;
    size_t num_waves;
} PrefillMoeDesc;

typedef struct {
    void *norm_buf;
    Projection hc_down, hc_up;
    float eps;
    uint32_t start_tok, count;
} PrefillFinalDesc;

enum { PrefillSlabMax = 1024, PrefillMaxSlots = 8192 };

@interface EmlxPrefillArena : NSObject {
@public
    __unsafe_unretained EmlxLinear *linear;
    size_t cap_p;
    size_t width;
    size_t cur_p;
    // Persistent across layers for the outer prompt slab [0..P]
    id<MTLBuffer> res_all;        // P * 4 * width * 4
    id<MTLBuffer> accum;          // P * width * 4
    id<MTLBuffer> x_mlp_h_all;    // P * width * 2
    id<MTLBuffer> x_mlp_sum_all;  // P * (width/64) * 4
    id<MTLBuffer> inj_all;        // P * 4 * 4
    id<MTLBuffer> sh_scale_all;   // P * 4
    id<MTLBuffer> top_ids_all;    // P * 8 * 4
    id<MTLBuffer> top_wts_all;    // P * 8 * 4
    id<MTLBuffer> capture_buf;    // P * width * 4 (allocated lazily when DFlash2 capture requested)
    // Reusable per-slab (m <= 512) scratch buffers
    id<MTLBuffer> hc_norm;        // 512 * 4 * width * 4
    id<MTLBuffer> hc_h;           // 512 * 4 * width * 2
    id<MTLBuffer> hc_sum;         // 512 * (4*width/64) * 4
    id<MTLBuffer> hc_down_out;    // 512 * 256 * 4
    id<MTLBuffer> hc_down_h;      // 512 * 256 * 2
    id<MTLBuffer> hc_down_sum;    // 512 * 4 * 4
    id<MTLBuffer> hc_up_out;      // 512 * 4 * width * 4
    id<MTLBuffer> hc_inj_tmp;     // 512 * 4 * 4
    id<MTLBuffer> x_slab;         // 512 * width * 4
    id<MTLBuffer> x_slab_h;       // 512 * width * 2
    id<MTLBuffer> x_slab_sum;     // 512 * (width/64) * 4
    id<MTLBuffer> qkv;            // 512 * 8192 * 4 (also q for GQA)
    id<MTLBuffer> z_or_k;         // 512 * 4096 * 4
    id<MTLBuffer> b_or_v;         // 512 * 512 * 4
    id<MTLBuffer> a_buf;          // 512 * 64 * 4
    id<MTLBuffer> attn_out;       // 512 * 4096 * 4
    id<MTLBuffer> attn_out_h;     // 512 * 4096 * 2
    id<MTLBuffer> attn_out_sum;   // 512 * 64 * 4
    id<MTLBuffer> y_slab;         // 512 * width * 4 (o_proj / shared_down out)
    id<MTLBuffer> router_logits;  // 512 * 256 * 4
    id<MTLBuffer> ple_embeds;     // 512 * 256 * 4 (resized if embed_dim > 256)
    id<MTLBuffer> ple_embeds_h;   // 512 * 256 * 2
    id<MTLBuffer> ple_embeds_sum; // 512 * 4 * 4
    id<MTLBuffer> ple_key;        // 512 * 4 * width * 4
    id<MTLBuffer> ple_val;        // 512 * width * 4
    id<MTLBuffer> attn_w_tmp;     // small scratch if attn_weights_buf is NULL
    id<MTLBuffer> kv_h;           // (pos + P + 64) * 2 * nk * dk * 2 (transient half KV for NAX FlashAttn)
    id<MTLBuffer> q_h;            // PrefillSlabMax * heads * dk * 2 (group-major half Q for NAX FlashAttn)
    id<MTLBuffer> qsa_qk;         // PrefillSlabMax * (n_heads + 1) * head_dim * 4
    id<MTLBuffer> qsa_scores;     // sub_chunk * score_stride * 4
    id<MTLBuffer> qsa_sel_blocks; // sub_chunk * block_topk * 4
    // MoE wave scratch (up to PrefillMaxSlots = 4096 slots, hidden <= 1024)
    id<MTLBuffer> sh_h;           // 512 * 1024 * 2
    id<MTLBuffer> sh_sum;         // 512 * 16 * 4
    id<MTLBuffer> moe_x_h;        // 4096 * width * 2 (contiguous gathered X_h per wave)
    id<MTLBuffer> moe_x_sum;      // 4096 * (width/64) * 4 (contiguous gathered X_sum per wave)
    id<MTLBuffer> moe_h;          // 4096 * 1024 * 2
    id<MTLBuffer> moe_h_sum;      // 4096 * 16 * 4
    id<MTLBuffer> moe_out;        // 4096 * width * 4
    id<MTLBuffer> moe_table;      // 256 * 3 * 8
    id<MTLBuffer> moe_tiles;      // dynamic total tiles * 16
    id<MTLBuffer> moe_sorted_tok; // dynamic total slots * 4
    id<MTLBuffer> moe_sorted_wt;  // dynamic total slots * 4
    id<MTLBuffer> moe_tok_slots;  // P * 8 * 4
    id<MTLBuffer> invalid_flag;   // 4 bytes
    id<MTLBuffer> mrope_pos;      // P * 3 * 4 bytes (lazy multimodal 3D MRoPE)
    id<MTLBuffer> qsa_blk_mrope;  // blocks * 3 * 4 bytes (lazy multimodal QSA)
    // Cached pipelines
    id<MTLComputePipelineState> pso_f32_to_half_sum;
    id<MTLComputePipelineState> pso_f32_to_half_bulk;
    id<MTLComputePipelineState> pso_moe_gather_x;
    id<MTLComputePipelineState> pso_u4_nax;
    id<MTLComputePipelineState> pso_q8_nax;
    id<MTLComputePipelineState> pso_dense_gemm;
    id<MTLComputePipelineState> pso_hc_norm_2048;
    id<MTLComputePipelineState> pso_hc_mix;
    id<MTLComputePipelineState> pso_ple_gate_norm;
    id<MTLComputePipelineState> pso_ple_conv_add;
    id<MTLComputePipelineState> pso_delta_conv;
    id<MTLComputePipelineState> pso_delta_prepare;
    id<MTLComputePipelineState> pso_delta_update;
    id<MTLComputePipelineState> pso_delta_gate;
    id<MTLComputePipelineState> pso_gqa_prepare;
    id<MTLComputePipelineState> pso_gqa_prepare_mrope;
    id<MTLComputePipelineState> pso_gqa_flash_nax;
    id<MTLComputePipelineState> pso_qsa_prepare_qk;
    id<MTLComputePipelineState> pso_qsa_prepare_qk_mrope;
    id<MTLComputePipelineState> pso_qsa_pool_blocks;
    id<MTLComputePipelineState> pso_qsa_pool_blocks_mrope;
    id<MTLComputePipelineState> pso_qsa_score_blocks;
    id<MTLComputePipelineState> pso_qsa_topk_blocks;
    id<MTLComputePipelineState> pso_gqa_qsa_sparse_attn;
    id<MTLComputePipelineState> pso_router_select_256;
    id<MTLComputePipelineState> pso_moe_gate_up_u4;
    id<MTLComputePipelineState> pso_moe_gate_up_u4_g32;
    id<MTLComputePipelineState> pso_moe_down_u4;
    id<MTLComputePipelineState> pso_moe_down_u4_g32;
    id<MTLComputePipelineState> pso_moe_down_u5;
    id<MTLComputePipelineState> pso_shared_gate_up_u4;
    id<MTLComputePipelineState> pso_shared_gate_up_q8;
    id<MTLComputePipelineState> pso_scale_init;
    id<MTLComputePipelineState> pso_moe_wave_add;
    id<MTLComputePipelineState> pso_accum_inject;
    bool psos_ready;
}
@end

@implementation EmlxPrefillArena
@end

static id<MTLComputePipelineState> prefill_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    if (!lib) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return nil;
    return [dev newComputePipelineStateWithFunction:fn error:nil];
}

static bool prefill_ensure_psos(EmlxLinear *linear, EmlxPrefillArena *a) {
    if (a->psos_ready) return true;
    id<MTLDevice> dev = linear->queue.device;
    id<MTLLibrary> safe = linear->library;
    id<MTLLibrary> fast = linear->nax_library ?: safe;
    a->pso_f32_to_half_sum   = prefill_pso(dev, safe, @"prefill_f32_to_half_sum");
    a->pso_f32_to_half_bulk  = prefill_pso(dev, safe, @"prefill_f32_to_half_bulk");
    a->pso_moe_gather_x      = prefill_pso(dev, safe, @"prefill_moe_gather_x");
    a->pso_u4_nax            = prefill_pso(dev, fast, @"prefill_u4_nax");
    a->pso_q8_nax            = prefill_pso(dev, fast, @"prefill_q8_nax");
    a->pso_dense_gemm        = prefill_pso(dev, safe, @"prefill_dense_gemm");
    a->pso_hc_norm_2048      = prefill_pso(dev, safe, @"prefill_hc_norm_2048");
    a->pso_hc_mix            = prefill_pso(dev, safe, @"prefill_hc_mix");
    a->pso_ple_gate_norm     = prefill_pso(dev, safe, @"prefill_ple_gate_norm");
    a->pso_ple_conv_add      = prefill_pso(dev, safe, @"prefill_ple_conv_add");
    a->pso_delta_conv        = prefill_pso(dev, safe, @"prefill_delta_conv");
    a->pso_delta_prepare     = prefill_pso(dev, safe, @"prefill_delta_prepare");
    a->pso_delta_update      = prefill_pso(dev, safe, @"prefill_delta_update");
    a->pso_delta_gate        = prefill_pso(dev, safe, @"prefill_delta_gate");
    a->pso_gqa_prepare       = prefill_pso(dev, safe, @"prefill_gqa_prepare");
    a->pso_gqa_prepare_mrope = prefill_pso(dev, safe, @"prefill_gqa_prepare_mrope");
    a->pso_gqa_flash_nax     = prefill_pso(dev, fast, @"prefill_gqa_flash_nax");
    a->pso_qsa_prepare_qk    = prefill_pso(dev, safe, @"qsa_prepare_qk");
    a->pso_qsa_prepare_qk_mrope = prefill_pso(dev, safe, @"qsa_prepare_qk_mrope");
    a->pso_qsa_pool_blocks   = prefill_pso(dev, safe, @"qsa_pool_blocks");
    a->pso_qsa_pool_blocks_mrope = prefill_pso(dev, safe, @"qsa_pool_blocks_mrope");
    a->pso_qsa_score_blocks  = prefill_pso(dev, safe, @"qsa_score_blocks");
    a->pso_qsa_topk_blocks   = prefill_pso(dev, safe, @"qsa_topk_blocks");
    a->pso_gqa_qsa_sparse_attn = prefill_pso(dev, safe, @"gqa_qsa_sparse_attn");
    a->pso_router_select_256 = prefill_pso(dev, safe, @"prefill_router_select_256");
    a->pso_moe_gate_up_u4     = prefill_pso(dev, fast, @"prefill_moe_gate_up_u4");
    a->pso_moe_gate_up_u4_g32 = prefill_pso(dev, fast, @"prefill_moe_gate_up_u4_g32");
    a->pso_moe_down_u4        = prefill_pso(dev, fast, @"prefill_moe_down_u4");
    a->pso_moe_down_u4_g32    = prefill_pso(dev, fast, @"prefill_moe_down_u4_g32");
    a->pso_moe_down_u5        = prefill_pso(dev, fast, @"prefill_moe_down_u5");
    a->pso_shared_gate_up_u4  = prefill_pso(dev, fast, @"prefill_shared_gate_up_u4");
    a->pso_shared_gate_up_q8  = prefill_pso(dev, fast, @"prefill_shared_gate_up_q8");
    a->pso_scale_init         = prefill_pso(dev, safe, @"prefill_scale_init");
    a->pso_moe_wave_add       = prefill_pso(dev, safe, @"prefill_moe_wave_add");
    a->pso_accum_inject       = prefill_pso(dev, safe, @"prefill_accum_inject");
    a->psos_ready = (a->pso_f32_to_half_sum && a->pso_f32_to_half_bulk && a->pso_moe_gather_x &&
                     a->pso_u4_nax && a->pso_q8_nax && a->pso_dense_gemm &&
                     a->pso_hc_norm_2048 && a->pso_hc_mix && a->pso_ple_gate_norm && a->pso_ple_conv_add &&
                     a->pso_delta_conv && a->pso_delta_prepare && a->pso_delta_update && a->pso_delta_gate &&
                     a->pso_gqa_prepare && a->pso_gqa_prepare_mrope && a->pso_gqa_flash_nax && a->pso_router_select_256 &&
                     a->pso_qsa_prepare_qk && a->pso_qsa_prepare_qk_mrope &&
                     a->pso_qsa_pool_blocks && a->pso_qsa_pool_blocks_mrope &&
                     a->pso_qsa_score_blocks && a->pso_qsa_topk_blocks && a->pso_gqa_qsa_sparse_attn &&
                     a->pso_moe_gate_up_u4 && a->pso_moe_gate_up_u4_g32 &&
                     a->pso_moe_down_u4 && a->pso_moe_down_u4_g32 && a->pso_moe_down_u5 &&
                     a->pso_shared_gate_up_u4 && a->pso_shared_gate_up_q8 &&
                     a->pso_scale_init && a->pso_moe_wave_add && a->pso_accum_inject);
    return a->psos_ready;
}

static id<MTLBuffer> prefill_alloc(id<MTLDevice> dev, id<MTLBuffer> cur, size_t bytes, MTLResourceOptions opts) {
    if (bytes < 256) bytes = 256;
    if (cur && cur.length >= bytes) return cur;
    return [dev newBufferWithLength:bytes options:opts];
}

static bool prefill_ensure_arena(EmlxLinear *linear, size_t P, size_t width, char *error, size_t capacity) {
    EmlxPrefillArena *a = (EmlxPrefillArena *)linear->prefill_arena;
    if (!a) {
        a = [EmlxPrefillArena new];
        linear->prefill_arena = a;
    }
    a->linear = linear;
    if (!prefill_ensure_psos(linear, a)) {
        report(error, capacity, @"Metal 4.1 NAX prefill pipelines unavailable");
        return false;
    }
    id<MTLDevice> dev = linear->queue.device;
    MTLResourceOptions priv = MTLResourceStorageModePrivate;
    MTLResourceOptions shared = MTLResourceStorageModeShared;

    // Grow per-P buffers
    if (P > a->cap_p || width != a->width) {
        a->res_all       = prefill_alloc(dev, a->res_all,       P * 4 * width * sizeof(float), shared);
        a->accum         = prefill_alloc(dev, a->accum,         P * width * sizeof(float),     priv);
        a->x_mlp_h_all   = prefill_alloc(dev, a->x_mlp_h_all,   P * width * sizeof(uint16_t),  priv);
        a->x_mlp_sum_all = prefill_alloc(dev, a->x_mlp_sum_all, P * (width / 64) * sizeof(float), priv);
        a->inj_all       = prefill_alloc(dev, a->inj_all,       P * 4 * sizeof(float),         priv);
        a->sh_scale_all  = prefill_alloc(dev, a->sh_scale_all,  P * sizeof(float),             priv);
        a->top_ids_all   = prefill_alloc(dev, a->top_ids_all,   P * 8 * sizeof(uint32_t),      shared);
        a->top_wts_all   = prefill_alloc(dev, a->top_wts_all,   P * 8 * sizeof(float),         shared);
        a->moe_tok_slots = prefill_alloc(dev, a->moe_tok_slots, P * 8 * sizeof(uint32_t),      shared);
        a->cap_p = P;
    }
    // Allocate fixed per-slab buffers once (or if width changes)
    if (!a->hc_norm || width != a->width) {
        size_t S = PrefillSlabMax;
        size_t ch = 4 * width;
        a->hc_norm        = prefill_alloc(dev, a->hc_norm,        S * ch * sizeof(float),        priv);
        a->hc_h           = prefill_alloc(dev, a->hc_h,           S * ch * sizeof(uint16_t),     priv);
        a->hc_sum         = prefill_alloc(dev, a->hc_sum,         S * (ch / 64) * sizeof(float), priv);
        a->hc_down_out    = prefill_alloc(dev, a->hc_down_out,    S * 512 * sizeof(float),       priv);
        a->hc_down_h      = prefill_alloc(dev, a->hc_down_h,      S * 512 * sizeof(uint16_t),    priv);
        a->hc_down_sum    = prefill_alloc(dev, a->hc_down_sum,    S * 8 * sizeof(float),         priv);
        a->hc_up_out      = prefill_alloc(dev, a->hc_up_out,      S * ch * sizeof(float),        priv);
        a->hc_inj_tmp     = prefill_alloc(dev, a->hc_inj_tmp,     S * 4 * sizeof(float),         shared);
        a->x_slab         = prefill_alloc(dev, a->x_slab,         S * width * sizeof(float),     shared);
        a->x_slab_h       = prefill_alloc(dev, a->x_slab_h,       S * width * sizeof(uint16_t),  priv);
        a->x_slab_sum     = prefill_alloc(dev, a->x_slab_sum,     S * (width / 64) * sizeof(float), priv);
        a->qkv            = prefill_alloc(dev, a->qkv,            S * 8192 * sizeof(float),      priv);
        a->z_or_k         = prefill_alloc(dev, a->z_or_k,         S * 4096 * sizeof(float),      priv);
        a->b_or_v         = prefill_alloc(dev, a->b_or_v,         S * 1024 * sizeof(float),      priv);
        a->a_buf          = prefill_alloc(dev, a->a_buf,          S * 128 * sizeof(float),       priv);
        a->attn_out       = prefill_alloc(dev, a->attn_out,       S * 4096 * sizeof(float),      priv);
        a->attn_out_h     = prefill_alloc(dev, a->attn_out_h,     S * 4096 * sizeof(uint16_t),   priv);
        a->attn_out_sum   = prefill_alloc(dev, a->attn_out_sum,   S * 64 * sizeof(float),        priv);
        a->y_slab         = prefill_alloc(dev, a->y_slab,         S * width * sizeof(float),     priv);
        a->router_logits  = prefill_alloc(dev, a->router_logits,  S * 256 * sizeof(float),       priv);
        a->ple_embeds     = prefill_alloc(dev, a->ple_embeds,     S * 256 * sizeof(float),       shared);
        a->ple_embeds_h   = prefill_alloc(dev, a->ple_embeds_h,   S * 256 * sizeof(uint16_t),    priv);
        a->ple_embeds_sum = prefill_alloc(dev, a->ple_embeds_sum, S * 4 * sizeof(float),         priv);
        a->ple_key        = prefill_alloc(dev, a->ple_key,        S * ch * sizeof(float),        priv);
        a->ple_val        = prefill_alloc(dev, a->ple_val,        S * width * sizeof(float),     priv);
        a->sh_h           = prefill_alloc(dev, a->sh_h,           S * 1024 * sizeof(uint16_t),   priv);
        a->sh_sum         = prefill_alloc(dev, a->sh_sum,         S * 16 * sizeof(float),        priv);
        a->moe_x_h        = prefill_alloc(dev, a->moe_x_h,        PrefillMaxSlots * width * sizeof(uint16_t), priv);
        a->moe_x_sum      = prefill_alloc(dev, a->moe_x_sum,      PrefillMaxSlots * (width / 64u) * sizeof(float), priv);
        a->moe_h          = prefill_alloc(dev, a->moe_h,          PrefillMaxSlots * 1024 * sizeof(uint16_t), priv);
        a->moe_h_sum      = prefill_alloc(dev, a->moe_h_sum,      PrefillMaxSlots * 16 * sizeof(float), priv);
        a->moe_out        = prefill_alloc(dev, a->moe_out,        PrefillMaxSlots * width * sizeof(float), priv);
        a->moe_table      = prefill_alloc(dev, a->moe_table,      256 * 3 * sizeof(uint64_t),    shared);
        a->moe_tiles      = prefill_alloc(dev, a->moe_tiles,      PrefillMaxSlots * sizeof(PrefillMoeTile), shared);
        a->moe_sorted_tok = prefill_alloc(dev, a->moe_sorted_tok, PrefillMaxSlots * sizeof(uint32_t), shared);
        a->moe_sorted_wt  = prefill_alloc(dev, a->moe_sorted_wt,  PrefillMaxSlots * sizeof(float), shared);
        a->invalid_flag   = prefill_alloc(dev, a->invalid_flag,   256,                           shared);
        a->width = width;
    }
    if (!a->res_all || !a->accum || !a->hc_norm || !a->qkv || !a->moe_out || !a->invalid_flag) {
        report(error, capacity, @"Could not allocate Metal prefill arena buffers");
        return false;
    }
    return true;
}

typedef struct {
    uint32_t m, cols, write_back, pad;
    float silu_scale;
} PrefillCastParams;

static void prefill_encode_f32_to_half_sum(id<MTLComputeCommandEncoder> enc, EmlxPrefillArena *a,
                                           id<MTLBuffer> x, size_t x_off,
                                           id<MTLBuffer> x_h, size_t x_h_off,
                                           id<MTLBuffer> x_sum, size_t x_sum_off,
                                           uint32_t m, uint32_t cols, float silu_scale, uint32_t write_back) {
    PrefillCastParams cp = {m, cols, write_back, 0u, silu_scale};
    [enc setComputePipelineState:a->pso_f32_to_half_sum];
    [enc setBuffer:x offset:x_off atIndex:0];
    [enc setBuffer:x_h offset:x_h_off atIndex:1];
    [enc setBuffer:x_sum offset:x_sum_off atIndex:2];
    [enc setBytes:&cp length:sizeof(cp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(cols / 64u, m, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static bool prefill_encode_proj(id<MTLComputeCommandEncoder> enc, EmlxPrefillArena *a,
                                const Projection *proj,
                                id<MTLBuffer> x_f32, size_t x_f32_off,
                                id<MTLBuffer> x_h, size_t x_h_off,
                                id<MTLBuffer> x_sum, size_t x_sum_off,
                                id<MTLBuffer> y, size_t y_off,
                                uint32_t m, char *error, size_t capacity) {
    if (!proj->packed) {
        report(error, capacity, @"Prefill projection requires resident packed buffer");
        return false;
    }
    id<MTLBuffer> wbuf = (__bridge id<MTLBuffer>)proj->packed;
    size_t base = proj->packed_offset;
    Layout s = proj->layout;
    if (s.quant_fmt != 0u) {
        if (!a->linear) {
            report(error, capacity, @"Prefill arena missing linear context");
            return false;
        }
        uint32_t qfmt = s.quant_fmt - 1u;
        size_t need = quant_work_bytes_needed(m, (uint32_t)proj->rows, s.cols);
        id<MTLBuffer> work = quant_ensure_scratch(a->linear, need);
        if (!encode_quant_matmul(a->linear, enc, qfmt, 1u, 0u,
                                 x_h, x_h_off, wbuf, base, y, y_off,
                                 s.cols, (uint32_t)proj->rows, m, s.tensor_scale,
                                 work, 0, work ? work.length : 0, 0u)) {
            report(error, capacity, @"Quantized Qwen4 prefill projection failed");
            return false;
        }
        return true;
    }
    Slice sl = {0};
    if (!packed_regions(proj->rows * s.weight_stride, proj->rows * s.param_stride, wbuf.length - base, &sl)) {
        report(error, capacity, @"Prefill packed buffer layout mismatch");
        return false;
    }
    size_t w_off = base + sl.weights;
    size_t sc_off = base + sl.scales;
    size_t bi_off = base + sl.biases;
    PrefillGemmParams p = {m, (uint32_t)proj->rows, s.cols, s.format};

    if (s.bits == 4 && s.group == 64 && s.format == 2 && (s.cols % 64u) == 0) {
        [enc setComputePipelineState:a->pso_u4_nax];
        [enc setBuffer:x_h offset:x_h_off atIndex:0];
        [enc setBuffer:x_sum offset:x_sum_off atIndex:1];
        [enc setBuffer:wbuf offset:w_off atIndex:2];
        [enc setBuffer:wbuf offset:sc_off atIndex:3];
        [enc setBuffer:wbuf offset:bi_off atIndex:4];
        [enc setBuffer:y offset:y_off atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((proj->rows + 63u) / 64u, (m + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }
    if (s.bits == 8 && s.group == 64 && s.format == 2 && (s.cols % 64u) == 0) {
        [enc setComputePipelineState:a->pso_q8_nax];
        [enc setBuffer:x_h offset:x_h_off atIndex:0];
        [enc setBuffer:x_sum offset:x_sum_off atIndex:1];
        [enc setBuffer:wbuf offset:w_off atIndex:2];
        [enc setBuffer:wbuf offset:sc_off atIndex:3];
        [enc setBuffer:wbuf offset:bi_off atIndex:4];
        [enc setBuffer:y offset:y_off atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((proj->rows + 63u) / 64u, (m + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }
    if (s.bits == 0) {
        [enc setComputePipelineState:a->pso_dense_gemm];
        [enc setBuffer:x_f32 offset:x_f32_off atIndex:0];
        [enc setBuffer:wbuf offset:w_off atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(proj->rows, m, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return true;
    }
    report(error, capacity, @"Unsupported quantization layout for batched NAX prefill");
    return false;
}

bool emlx_prefill_supported(void *handle) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        if (!linear) return false;
        EmlxPrefillArena *a = (EmlxPrefillArena *)linear->prefill_arena;
        if (!a) {
            a = [EmlxPrefillArena new];
            linear->prefill_arena = a;
        }
        return prefill_ensure_psos(linear, a);
    }
}

bool emlx_prefill_begin(void *handle, const float *res_host, size_t P, size_t width,
                        char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        if (!P || width != 2048) {
            report(error, capacity, @"Invalid prefill begin shape");
            return false;
        }
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (linear->mtl4) {
            if (@available(macOS 26.0, *)) mtl4_drain_repair((EmlxMtl4State *)linear->mtl4);
        }
#endif
        if (!prefill_ensure_arena(linear, P, width, error, capacity)) return false;
        EmlxPrefillArena *a = (EmlxPrefillArena *)linear->prefill_arena;
        a->cur_p = P;
        memcpy(a->res_all.contents, res_host, P * 4 * width * sizeof(float));
        return true;
    }
}

bool emlx_prefill_layer_pre_moe(void *handle, const PrefillPreMoeDesc *desc,
                                uint32_t *out_top_ids, float *out_top_wts,
                                float *capture_dst, uint32_t capture_start, uint32_t capture_len,
                                char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        EmlxPrefillArena *a = (EmlxPrefillArena *)linear->prefill_arena;
        if (!a || !a->cur_p) { report(error, capacity, @"Prefill arena not initialized"); return false; }
        size_t P = a->cur_p;
        size_t width = a->width;
        size_t ch = 4 * width;

        // Ensure KV or DeltaNet state buffer can hold the full [pos0 .. pos0 + P - 1] range ONCE.
        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        if (!cmd) { report(error, capacity, @"Could not create prefill command buffer"); return false; }
        id<MTLBlitCommandEncoder> blit = nil;

        AttentionShape grow_shape = desc->shape;
        grow_shape.pos += (uint32_t)P - 1u;
        id<MTLBuffer> old_mem = *desc->attn_state ? (__bridge id<MTLBuffer>)*desc->attn_state : nil;
        id<MTLBuffer> mem = attention_memory_batched(linear, cmd, &blit, old_mem, grow_shape);
        if (!mem) {
            if (blit) [blit endEncoding];
            report(error, capacity, @"Could not grow attention state for prefill");
            return false;
        }
        bool has_qsa = (desc->shape.conv == 0 && desc->qsa.block_topk > 0u && desc->qsa.compress_ratio > 0u &&
                        desc->qsa_raw_state != NULL && desc->qsa_block_state != NULL);
        id<MTLBuffer> old_qsa_raw = nil, qsa_raw_mem = nil;
        id<MTLBuffer> old_qsa_blk = nil, qsa_blk_mem = nil;
        if (has_qsa) {
            size_t qd = desc->qsa.head_dim;
            size_t total_toks = (size_t)desc->shape.pos + P;
            size_t raw_need = total_toks * qd * sizeof(uint16_t);
            size_t blk_count = MAX(total_toks / (size_t)desc->qsa.compress_ratio, (size_t)1u);
            size_t blk_need = blk_count * qd * sizeof(uint16_t);
            old_qsa_raw = *desc->qsa_raw_state ? (__bridge id<MTLBuffer>)*desc->qsa_raw_state : nil;
            old_qsa_blk = *desc->qsa_block_state ? (__bridge id<MTLBuffer>)*desc->qsa_block_state : nil;
            qsa_raw_mem = qsa_grow_batched(linear, cmd, &blit, old_qsa_raw, raw_need, 256u * qd * sizeof(uint16_t));
            qsa_blk_mem = qsa_grow_batched(linear, cmd, &blit, old_qsa_blk, blk_need, 64u * qd * sizeof(uint16_t));
            if (!qsa_raw_mem || !qsa_blk_mem) {
                if (blit) [blit endEncoding];
                if (mem != old_mem) prefill_pool_recycle(linear, mem);
                if (qsa_raw_mem && qsa_raw_mem != old_qsa_raw) prefill_pool_recycle(linear, qsa_raw_mem);
                if (qsa_blk_mem && qsa_blk_mem != old_qsa_blk) prefill_pool_recycle(linear, qsa_blk_mem);
                report(error, capacity, @"Could not grow QSA state for prefill");
                return false;
            }
        }
        id<MTLBuffer> old_ple_ring = nil;
        id<MTLBuffer> ple_ring = nil;
        if (desc->ple) {
            size_t ring_bytes = (size_t)desc->ple->ring_cap * ch * sizeof(float);
            old_ple_ring = *desc->ple->ring_state ? (__bridge id<MTLBuffer>)*desc->ple->ring_state : nil;
            if (old_ple_ring && old_ple_ring.length >= ring_bytes) {
                ple_ring = old_ple_ring;
            } else {
                ple_ring = pool_take(linear, ring_bytes);
                if (!ple_ring) {
                    if (blit) [blit endEncoding];
                    report(error, capacity, @"Could not allocate PLE ring for prefill");
                    return false;
                }
                if (!blit) blit = [cmd blitCommandEncoder];
                [blit fillBuffer:ple_ring range:NSMakeRange(0, ring_bytes) value:0];
            }
            // Resize ple_embeds buffer if embed_dim > 256
            size_t emb_bytes = PrefillSlabMax * (size_t)desc->ple->embed_dim * sizeof(float);
            a->ple_embeds = prefill_alloc(linear->queue.device, a->ple_embeds, emb_bytes, MTLResourceStorageModeShared);
            a->ple_embeds_h = prefill_alloc(linear->queue.device, a->ple_embeds_h,
                                            PrefillSlabMax * (size_t)desc->ple->embed_dim * sizeof(uint16_t),
                                            MTLResourceStorageModePrivate);
            a->ple_embeds_sum = prefill_alloc(linear->queue.device, a->ple_embeds_sum,
                                              PrefillSlabMax * ((size_t)desc->ple->embed_dim / 64u + 1u) * sizeof(float),
                                              MTLResourceStorageModePrivate);
        }
        if (blit) [blit endEncoding];

        // Attention weights buffer (packed or tiny scratch copy)
        id<MTLBuffer> attn_w_buf = desc->attn_weights_buf ? (__bridge id<MTLBuffer>)desc->attn_weights_buf : nil;
        if (!attn_w_buf) {
            size_t wb = desc->attn_weight_count * sizeof(float);
            a->attn_w_tmp = prefill_alloc(linear->queue.device, a->attn_w_tmp, wb, MTLResourceStorageModeShared);
            memcpy(a->attn_w_tmp.contents, desc->attn_weights, wb);
            attn_w_buf = a->attn_w_tmp;
        }
        id<MTLBuffer> norm0 = (__bridge id<MTLBuffer>)desc->hc_norm_buf[0];
        id<MTLBuffer> norm1 = (__bridge id<MTLBuffer>)desc->hc_norm_buf[1];
        if (!norm0 || !norm1) { report(error, capacity, @"Missing resident HC norm buffer"); return false; }

        if (capture_dst && capture_len > 0) {
            a->capture_buf = prefill_alloc(linear->queue.device, a->capture_buf,
                                           (size_t)capture_len * width * sizeof(float),
                                           MTLResourceStorageModeShared);
        }

        memset(a->invalid_flag.contents, 0, 256);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) { report(error, capacity, @"Could not create prefill compute encoder"); return false; }

        uint32_t qsa_sub_chunk = 128u;
        uint32_t qsa_max_stride = 0u;
        if (has_qsa) {
            id<MTLDevice> dev = linear->queue.device;
            size_t qk_bytes = (size_t)PrefillSlabMax * (size_t)(desc->qsa.n_heads + 1u) * (size_t)desc->qsa.head_dim * sizeof(float);
            a->qsa_qk = prefill_alloc(dev, a->qsa_qk, qk_bytes, MTLResourceStorageModePrivate);
            size_t max_blk_all = ((size_t)desc->shape.pos + P) / (size_t)desc->qsa.compress_ratio;
            if (max_blk_all > (size_t)desc->qsa.block_topk) {
                if (max_blk_all > 32768u) qsa_sub_chunk = 64u;
                qsa_max_stride = (uint32_t)(((max_blk_all + 15u) / 16u) * 16u);
                a->qsa_scores = prefill_alloc(dev, a->qsa_scores,
                                              (size_t)qsa_sub_chunk * (size_t)qsa_max_stride * sizeof(float),
                                              MTLResourceStorageModePrivate);
                a->qsa_sel_blocks = prefill_alloc(dev, a->qsa_sel_blocks,
                                                  (size_t)qsa_sub_chunk * (size_t)desc->qsa.block_topk * sizeof(uint32_t),
                                                  MTLResourceStorageModePrivate);
                if (!a->qsa_qk || !a->qsa_scores || !a->qsa_sel_blocks) {
                    [enc endEncoding];
                    report(error, capacity, @"Could not allocate prefill QSA scratch buffers");
                    return false;
                }
            } else if (!a->qsa_qk) {
                [enc endEncoding];
                report(error, capacity, @"Could not allocate prefill QSA qk scratch");
                return false;
            }
        }

        uint32_t qk_slot = desc->qk_slot ? *desc->qk_slot : 0u;
        // For GQA layers: when persistent KV is already FP16 (gate == 2), read/write `mem`
        // directly with zero transient kv_h allocation and zero f32->f16 prefix hydration!
        bool gqa_kv_fp16 = (desc->shape.conv == 0 && desc->shape.gate == 2u);
        id<MTLBuffer> kv_half_buf = gqa_kv_fp16 ? mem : nil;
        if (desc->shape.conv == 0) {
            id<MTLDevice> dev = linear->queue.device;
            size_t kv_stride = 2u * (size_t)desc->shape.nk * (size_t)desc->shape.dk;
            size_t qh_bytes = (size_t)PrefillSlabMax * (size_t)desc->shape.heads * (size_t)desc->shape.dk * sizeof(uint16_t);
            a->q_h  = prefill_alloc(dev, a->q_h,  qh_bytes, MTLResourceStorageModePrivate);
            if (!gqa_kv_fp16) {
                size_t total_kv_rows = (size_t)desc->shape.pos + P + 64u;
                a->kv_h = prefill_alloc(dev, a->kv_h, total_kv_rows * kv_stride * sizeof(uint16_t), MTLResourceStorageModePrivate);
                kv_half_buf = a->kv_h;
                if (desc->shape.pos > 0) {
                    uint32_t n4 = (uint32_t)(((size_t)desc->shape.pos * kv_stride) >> 2);
                    [enc setComputePipelineState:a->pso_f32_to_half_bulk];
                    [enc setBuffer:mem offset:0 atIndex:0];
                    [enc setBuffer:a->kv_h offset:0 atIndex:1];
                    [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        }
        // If PLE is active with multiple slabs, upload the full P * embed_dim table once
        // so all slabs execute inside a single command buffer without host-GPU races!
        id<MTLBuffer> ple_all_embeds = nil;
        if (desc->ple) {
            size_t all_emb_bytes = P * (size_t)desc->ple->embed_dim * sizeof(float);
            a->ple_embeds = prefill_alloc(linear->queue.device, a->ple_embeds, all_emb_bytes, MTLResourceStorageModeShared);
            memcpy(a->ple_embeds.contents, desc->ple->embeds, all_emb_bytes);
            ple_all_embeds = a->ple_embeds;
        }
        bool has_mrope = (desc->mrope_pos != NULL);
        MropeParams mp = {desc->mrope_axis_lo, desc->mrope_axis_hi};
        uint32_t qsa_all_b_start = has_qsa ? (desc->shape.pos / desc->qsa.compress_ratio) : 0u;
        if (has_mrope) {
            size_t mp_bytes = P * 3u * sizeof(uint32_t);
            a->mrope_pos = prefill_alloc(linear->queue.device, a->mrope_pos, mp_bytes, MTLResourceStorageModeShared);
            memcpy(a->mrope_pos.contents, desc->mrope_pos, mp_bytes);
            if (has_qsa && desc->qsa_blk_mrope_pos != NULL) {
                uint32_t qsa_all_b_end = (desc->shape.pos + (uint32_t)P) / desc->qsa.compress_ratio;
                uint32_t total_blks = qsa_all_b_end > qsa_all_b_start ? (qsa_all_b_end - qsa_all_b_start) : 0u;
                if (total_blks > 0u) {
                    size_t blk_bytes = (size_t)total_blks * 3u * sizeof(uint32_t);
                    a->qsa_blk_mrope = prefill_alloc(linear->queue.device, a->qsa_blk_mrope, blk_bytes, MTLResourceStorageModeShared);
                    memcpy(a->qsa_blk_mrope.contents, desc->qsa_blk_mrope_pos, blk_bytes);
                }
            }
        }

        for (size_t off = 0; off < P; off += PrefillSlabMax) {
            uint32_t m = (uint32_t)MIN((size_t)PrefillSlabMax, P - off);
            size_t res_off = off * ch * sizeof(float);

            // 0. Optional PLE (layer 2 only)
            if (desc->ple) {
                uint32_t edim = desc->ple->embed_dim;
                size_t emb_off = off * (size_t)edim * sizeof(float);
                if (desc->ple->key_proj.layout.bits != 0 || desc->ple->key_proj.layout.quant_fmt != 0) {
                    prefill_encode_f32_to_half_sum(enc, a, ple_all_embeds, emb_off,
                                                   a->ple_embeds_h, 0, a->ple_embeds_sum, 0, m, edim, 0.0f, 0u);
                }
                if (!prefill_encode_proj(enc, a, &desc->ple->key_proj, ple_all_embeds, emb_off,
                                         a->ple_embeds_h, 0, a->ple_embeds_sum, 0,
                                         a->ple_key, 0, m, error, capacity) ||
                    !prefill_encode_proj(enc, a, &desc->ple->value_proj, ple_all_embeds, emb_off,
                                         a->ple_embeds_h, 0, a->ple_embeds_sum, 0,
                                         a->ple_val, 0, m, error, capacity)) {
                    [enc endEncoding];
                    return false;
                }
                PrefillPleShape ps = {(uint32_t)width, desc->ple->kernel, desc->ple->dilation,
                                      desc->ple->ring_cap, desc->ple->base_pos + (uint32_t)off, m, 0u, desc->ple->eps};
                [enc setComputePipelineState:a->pso_ple_gate_norm];
                [enc setBytes:&ps length:sizeof(ps) atIndex:0];
                [enc setBuffer:a->res_all offset:res_off atIndex:1];
                [enc setBuffer:a->ple_key offset:0 atIndex:2];
                [enc setBuffer:a->ple_val offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)desc->ple->norm_key_buf offset:0 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)desc->ple->norm_query_buf offset:0 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)desc->ple->norm_conv_buf offset:0 atIndex:6];
                [enc setBuffer:a->hc_up_out offset:0 atIndex:7];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(4u * m, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:a->pso_ple_conv_add];
                [enc setBytes:&ps length:sizeof(ps) atIndex:0];
                [enc setBuffer:a->res_all offset:res_off atIndex:1];
                [enc setBuffer:a->ple_key offset:0 atIndex:2];
                [enc setBuffer:ple_ring offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)desc->ple->conv_w_buf offset:0 atIndex:4];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                [enc setBuffer:a->hc_up_out offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((ch + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            // 1. Attention HyperConnection: fused norm+cast -> down/inject -> up -> fused mix+cast
            PrefillHcShape hc0 = {(uint32_t)width, 0u, desc->eps};
            [enc setComputePipelineState:a->pso_hc_norm_2048];
            [enc setBytes:&hc0 length:sizeof(hc0) atIndex:0];
            [enc setBuffer:a->res_all offset:res_off atIndex:1];
            [enc setBuffer:norm0 offset:0 atIndex:2];
            [enc setBuffer:a->y_slab offset:0 atIndex:3];
            [enc setBuffer:a->hc_inj_tmp offset:0 atIndex:4];
            [enc setBuffer:a->hc_norm offset:0 atIndex:5];
            [enc setBuffer:a->invalid_flag offset:0 atIndex:6];
            [enc setBuffer:a->hc_h offset:0 atIndex:7];
            [enc setBuffer:a->hc_sum offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(4u * m, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

            if (!prefill_encode_proj(enc, a, &desc->hc_attn[0], a->hc_norm, 0, a->hc_h, 0, a->hc_sum, 0,
                                     a->hc_down_out, 0, m, error, capacity) ||
                !prefill_encode_proj(enc, a, &desc->hc_attn[2], a->hc_norm, 0, a->hc_h, 0, a->hc_sum, 0,
                                     a->hc_inj_tmp, 0, m, error, capacity)) {
                [enc endEncoding];
                return false;
            }
            uint32_t down_dim = (uint32_t)desc->hc_attn[0].rows;
            prefill_encode_f32_to_half_sum(enc, a, a->hc_down_out, 0, a->hc_down_h, 0, a->hc_down_sum, 0, m, down_dim,
                                           0.25f, (desc->hc_attn[1].layout.bits == 0 && desc->hc_attn[1].layout.quant_fmt == 0) ? 1u : 0u);
            if (!prefill_encode_proj(enc, a, &desc->hc_attn[1], a->hc_down_out, 0, a->hc_down_h, 0, a->hc_down_sum, 0,
                                     a->hc_up_out, 0, m, error, capacity)) {
                [enc endEncoding];
                return false;
            }
            uint32_t mix_dims[2] = {m, (uint32_t)width};
            [enc setComputePipelineState:a->pso_hc_mix];
            [enc setBytes:mix_dims length:sizeof(mix_dims) atIndex:0];
            [enc setBuffer:a->hc_norm offset:0 atIndex:1];
            [enc setBuffer:a->hc_up_out offset:0 atIndex:2];
            [enc setBuffer:a->hc_inj_tmp offset:0 atIndex:3];
            [enc setBuffer:a->x_slab offset:0 atIndex:4];
            [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
            [enc setBuffer:a->x_slab_h offset:0 atIndex:6];
            [enc setBuffer:a->x_slab_sum offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(width / 64u, m, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            // Optional DFlash2 target feature capture for tokens intersecting [capture_start .. capture_start + capture_len)
            if (capture_dst && capture_len > 0) {
                size_t seg_s = MAX(off, (size_t)capture_start);
                size_t seg_e = MIN(off + (size_t)m, (size_t)capture_start + (size_t)capture_len);
                if (seg_e > seg_s) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> cblit = [cmd blitCommandEncoder];
                    [cblit copyFromBuffer:a->x_slab
                             sourceOffset:(seg_s - off) * width * sizeof(float)
                                 toBuffer:a->capture_buf
                        destinationOffset:(seg_s - (size_t)capture_start) * width * sizeof(float)
                                     size:(seg_e - seg_s) * width * sizeof(float)];
                    [cblit endEncoding];
                    enc = [cmd computeCommandEncoder];
                }
            }

            // 2. Attention Input Projections (NAX 4-bit; x_slab_h & x_slab_sum already written by hc_mix!)
            AttentionShape s = desc->shape;
            s.pos += (uint32_t)off;
            if (s.conv) {
                if (!prefill_encode_proj(enc, a, &desc->attn_jobs[0], a->x_slab, 0, a->x_slab_h, 0, a->x_slab_sum, 0, a->qkv, 0, m, error, capacity) ||
                    !prefill_encode_proj(enc, a, &desc->attn_jobs[1], a->x_slab, 0, a->x_slab_h, 0, a->x_slab_sum, 0, a->z_or_k, 0, m, error, capacity) ||
                    !prefill_encode_proj(enc, a, &desc->attn_jobs[2], a->x_slab, 0, a->x_slab_h, 0, a->x_slab_sum, 0, a->b_or_v, 0, m, error, capacity) ||
                    !prefill_encode_proj(enc, a, &desc->attn_jobs[3], a->x_slab, 0, a->x_slab_h, 0, a->x_slab_sum, 0, a->a_buf, 0, m, error, capacity)) {
                    [enc endEncoding];
                    return false;
                }
                // DeltaNet conv -> prepare -> update -> gate
                uint32_t qk_read = qk_slot & 1u;
                uint32_t qk_write = qk_read ^ 1u;
                uint32_t conv_win[3] = {m, qk_read, qk_write};
                uint32_t qkv_ch = 2u * s.nk * s.dk + s.heads * s.dv;
                [enc setComputePipelineState:a->pso_delta_conv];
                [enc setBytes:&s length:sizeof(s) atIndex:0];
                [enc setBuffer:mem offset:0 atIndex:1];
                [enc setBuffer:attn_w_buf offset:0 atIndex:2];
                [enc setBuffer:a->qkv offset:0 atIndex:3];
                [enc setBytes:conv_win length:sizeof(conv_win) atIndex:4];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((qkv_ch + 127u) / 128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (s.conv > 1u) qk_slot = qk_write;

                [enc setComputePipelineState:a->pso_delta_prepare];
                [enc setBytes:&s length:sizeof(s) atIndex:0];
                [enc setBuffer:attn_w_buf offset:0 atIndex:1];
                [enc setBuffer:a->qkv offset:0 atIndex:2];
                [enc setBuffer:a->b_or_v offset:0 atIndex:3];
                [enc setBuffer:a->a_buf offset:0 atIndex:4];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(2u * s.nk + s.heads, m, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                size_t row_tile = (s.dk == 128u && (s.dv % 4u) == 0u) ? 4u : 1u;
                [enc setComputePipelineState:a->pso_delta_update];
                [enc setBytes:&s length:sizeof(s) atIndex:0];
                [enc setBuffer:mem offset:0 atIndex:1];
                [enc setBuffer:a->qkv offset:0 atIndex:2];
                [enc setBuffer:a->b_or_v offset:0 atIndex:3];
                [enc setBuffer:a->a_buf offset:0 atIndex:4];
                [enc setBytes:&m length:sizeof(m) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((size_t)s.heads * s.dv / row_tile, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:a->pso_delta_gate];
                [enc setBytes:&s length:sizeof(s) atIndex:0];
                [enc setBuffer:attn_w_buf offset:0 atIndex:1];
                [enc setBuffer:a->qkv offset:0 atIndex:2];
                [enc setBuffer:a->z_or_k offset:0 atIndex:3];
                [enc setBuffer:a->attn_out offset:0 atIndex:4];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(s.heads, m, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                if (!prefill_encode_proj(enc, a, &desc->attn_jobs[0], a->x_slab, 0, a->x_slab_h, 0, a->x_slab_sum, 0, a->qkv, 0, m, error, capacity) ||
                    !prefill_encode_proj(enc, a, &desc->attn_jobs[1], a->x_slab, 0, a->x_slab_h, 0, a->x_slab_sum, 0, a->z_or_k, 0, m, error, capacity) ||
                    !prefill_encode_proj(enc, a, &desc->attn_jobs[2], a->x_slab, 0, a->x_slab_h, 0, a->x_slab_sum, 0, a->b_or_v, 0, m, error, capacity)) {
                    [enc endEncoding];
                    return false;
                }
                if (has_qsa) {
                    if (!prefill_encode_proj(enc, a, &desc->attn_jobs[4], a->x_slab, 0, a->x_slab_h, 0, a->x_slab_sum, 0, a->qsa_qk, 0, m, error, capacity)) {
                        [enc endEncoding];
                        return false;
                    }
                    QsaShape qsa = desc->qsa;
                    uint32_t b_start = s.pos / qsa.compress_ratio;
                    uint32_t b_end = (s.pos + m) / qsa.compress_ratio;
                    QsaRunParams qp = {s.pos, m, qsa_max_stride, b_end, 0u, 0u, 0u, 0u};
                    [enc setComputePipelineState:has_mrope ? a->pso_qsa_prepare_qk_mrope : a->pso_qsa_prepare_qk];
                    [enc setBytes:&s length:sizeof(s) atIndex:0];
                    [enc setBytes:&qsa length:sizeof(qsa) atIndex:1];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:2];
                    [enc setBuffer:attn_w_buf offset:0 atIndex:3];
                    [enc setBuffer:a->qsa_qk offset:0 atIndex:4];
                    [enc setBuffer:qsa_raw_mem offset:0 atIndex:5];
                    [enc setBuffer:a->invalid_flag offset:128 atIndex:6];
                    [enc setBuffer:a->invalid_flag offset:0 atIndex:7];
                    if (has_mrope) {
                        [enc setBuffer:a->mrope_pos offset:off * 3u * sizeof(uint32_t) atIndex:8];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:9];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(qsa.n_heads + 1u, m, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    if (b_end > b_start) {
                        bool blk_mrope = (has_mrope && desc->qsa_blk_mrope_pos != NULL);
                        [enc setComputePipelineState:blk_mrope ? a->pso_qsa_pool_blocks_mrope : a->pso_qsa_pool_blocks];
                        [enc setBytes:&s length:sizeof(s) atIndex:0];
                        [enc setBytes:&qsa length:sizeof(qsa) atIndex:1];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:2];
                        [enc setBuffer:attn_w_buf offset:0 atIndex:3];
                        [enc setBuffer:qsa_raw_mem offset:0 atIndex:4];
                        [enc setBuffer:qsa_blk_mem offset:0 atIndex:5];
                        [enc setBuffer:a->invalid_flag offset:128 atIndex:6];
                        if (blk_mrope) {
                            [enc setBuffer:a->qsa_blk_mrope offset:(size_t)(b_start - qsa_all_b_start) * 3u * sizeof(uint32_t) atIndex:7];
                            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(b_end - b_start, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                }
                uint32_t ratio = (s.nk > 0 && (s.heads % s.nk) == 0) ? (s.heads / s.nk) : 1u;
                uint32_t q_grp = ((ratio % 8u) == 0) ? 8u : ((ratio % 4u) == 0) ? 4u : 1u;
                uint32_t q_tok = 64u / q_grp;
                uint32_t q_blocks = (m + q_tok - 1u) / q_tok;
                uint32_t prep_rows = q_blocks * q_tok;
                PrefillGqaParams gp = {s.nk, s.heads, s.dk, m, s.pos, s.gate, s.rotary, q_grp, s.eps, s.theta, s.offset, s.rope_delta};
                [enc setComputePipelineState:has_mrope ? a->pso_gqa_prepare_mrope : a->pso_gqa_prepare];
                [enc setBytes:&gp length:sizeof(gp) atIndex:0];
                [enc setBuffer:mem offset:0 atIndex:1];
                [enc setBuffer:attn_w_buf offset:0 atIndex:2];
                [enc setBuffer:a->qkv offset:0 atIndex:3];
                [enc setBuffer:a->z_or_k offset:0 atIndex:4];
                [enc setBuffer:a->b_or_v offset:0 atIndex:5];
                [enc setBuffer:a->invalid_flag offset:0 atIndex:6];
                [enc setBuffer:kv_half_buf offset:0 atIndex:7];
                [enc setBuffer:a->q_h offset:0 atIndex:8];
                if (has_mrope) {
                    [enc setBuffer:a->mrope_pos offset:off * 3u * sizeof(uint32_t) atIndex:9];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:10];
                }
                [enc dispatchThreadgroups:MTLSizeMake(s.heads + s.nk, prep_rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                bool slab_sparse = has_qsa && (((s.pos + m) / desc->qsa.compress_ratio) > desc->qsa.block_topk);
                if (!slab_sparse) {
                    [enc setComputePipelineState:a->pso_gqa_flash_nax];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:0];
                    [enc setBuffer:kv_half_buf offset:0 atIndex:1];
                    [enc setBuffer:a->q_h offset:0 atIndex:2];
                    [enc setBuffer:a->qkv offset:0 atIndex:3];
                    [enc setBuffer:a->attn_out offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(s.heads / q_grp, q_blocks, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    QsaShape qsa = desc->qsa;
                    size_t qk_row_bytes = (size_t)(qsa.n_heads + 1u) * (size_t)qsa.head_dim * sizeof(float);
                    size_t q_row_bytes = (size_t)2u * s.heads * s.dk * sizeof(float);
                    size_t out_row_bytes = (size_t)s.heads * s.dk * sizeof(float);
                    for (uint32_t sub = 0; sub < m; sub += qsa_sub_chunk) {
                        uint32_t sub_m = MIN(qsa_sub_chunk, m - sub);
                        uint32_t sub_pos0 = s.pos + sub;
                        uint32_t sub_max_blk = (sub_pos0 + sub_m) / qsa.compress_ratio;
                        uint32_t sub_stride = ((sub_max_blk + 15u) / 16u) * 16u;
                        QsaRunParams qp = {sub_pos0, sub_m, sub_stride, sub_max_blk, 0u, 0u, 0u, 0u};
                        if (sub_max_blk > qsa.block_topk) {
                            [enc setComputePipelineState:a->pso_qsa_score_blocks];
                            [enc setBytes:&qsa length:sizeof(qsa) atIndex:0];
                            [enc setBytes:&qp length:sizeof(qp) atIndex:1];
                            [enc setBuffer:a->qsa_qk offset:(size_t)sub * qk_row_bytes atIndex:2];
                            [enc setBuffer:qsa_blk_mem offset:0 atIndex:3];
                            [enc setBuffer:a->qsa_scores offset:0 atIndex:4];
                            [enc setBuffer:a->invalid_flag offset:128 atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake((sub_max_blk + 3u) / 4u, sub_m, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [enc setComputePipelineState:a->pso_qsa_topk_blocks];
                            [enc setBytes:&qsa length:sizeof(qsa) atIndex:0];
                            [enc setBytes:&qp length:sizeof(qp) atIndex:1];
                            [enc setBuffer:a->qsa_scores offset:0 atIndex:2];
                            [enc setBuffer:a->qsa_sel_blocks offset:0 atIndex:3];
                            [enc setBuffer:a->invalid_flag offset:128 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(sub_m, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        [enc setComputePipelineState:a->pso_gqa_qsa_sparse_attn];
                        [enc setBytes:&s length:sizeof(s) atIndex:0];
                        [enc setBytes:&qsa length:sizeof(qsa) atIndex:1];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:2];
                        [enc setBuffer:mem offset:0 atIndex:3];
                        [enc setBuffer:a->qkv offset:(size_t)sub * q_row_bytes atIndex:4];
                        [enc setBuffer:a->qsa_sel_blocks offset:0 atIndex:5];
                        [enc setBuffer:a->attn_out offset:(size_t)sub * out_row_bytes atIndex:6];
                        [enc setBuffer:a->invalid_flag offset:128 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(s.heads, sub_m, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            }

            // 3. Attention Output Projection (NAX 4-bit)
            const Projection *o_proj = &desc->attn_jobs[s.conv ? 4 : 3];
            uint32_t attn_cols = o_proj->layout.cols;
            prefill_encode_f32_to_half_sum(enc, a, a->attn_out, 0, a->attn_out_h, 0, a->attn_out_sum, 0, m, attn_cols, 0.0f, 0u);
            if (!prefill_encode_proj(enc, a, o_proj, a->attn_out, 0, a->attn_out_h, 0, a->attn_out_sum, 0,
                                     a->y_slab, 0, m, error, capacity)) {
                [enc endEncoding];
                return false;
            }

            // 4. MLP HyperConnection (fused Attention Residual Injection + norm+cast + mix+cast!)
            PrefillHcShape hc1 = {(uint32_t)width, 1u, desc->eps};
            [enc setComputePipelineState:a->pso_hc_norm_2048];
            [enc setBytes:&hc1 length:sizeof(hc1) atIndex:0];
            [enc setBuffer:a->res_all offset:res_off atIndex:1];
            [enc setBuffer:norm1 offset:0 atIndex:2];
            [enc setBuffer:a->y_slab offset:0 atIndex:3];
            [enc setBuffer:a->hc_inj_tmp offset:0 atIndex:4];
            [enc setBuffer:a->hc_norm offset:0 atIndex:5];
            [enc setBuffer:a->invalid_flag offset:0 atIndex:6];
            [enc setBuffer:a->hc_h offset:0 atIndex:7];
            [enc setBuffer:a->hc_sum offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(4u * m, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

            size_t inj_off = off * 4 * sizeof(float);
            if (!prefill_encode_proj(enc, a, &desc->hc_mlp[0], a->hc_norm, 0, a->hc_h, 0, a->hc_sum, 0,
                                     a->hc_down_out, 0, m, error, capacity) ||
                !prefill_encode_proj(enc, a, &desc->hc_mlp[2], a->hc_norm, 0, a->hc_h, 0, a->hc_sum, 0,
                                     a->inj_all, inj_off, m, error, capacity)) {
                [enc endEncoding];
                return false;
            }
            uint32_t mlp_down_dim = (uint32_t)desc->hc_mlp[0].rows;
            prefill_encode_f32_to_half_sum(enc, a, a->hc_down_out, 0, a->hc_down_h, 0, a->hc_down_sum, 0, m, mlp_down_dim,
                                           0.25f, (desc->hc_mlp[1].layout.bits == 0 && desc->hc_mlp[1].layout.quant_fmt == 0) ? 1u : 0u);
            if (!prefill_encode_proj(enc, a, &desc->hc_mlp[1], a->hc_down_out, 0, a->hc_down_h, 0, a->hc_down_sum, 0,
                                     a->hc_up_out, 0, m, error, capacity)) {
                [enc endEncoding];
                return false;
            }
            // 5. Fused hc_mix -> x_mlp_h_all + x_mlp_sum_all directly, then Router + Shared Gate + Top-K Select!
            size_t xh_off = off * width * sizeof(uint16_t);
            size_t xs_off = off * (width / 64u) * sizeof(float);
            [enc setComputePipelineState:a->pso_hc_mix];
            [enc setBytes:mix_dims length:sizeof(mix_dims) atIndex:0];
            [enc setBuffer:a->hc_norm offset:0 atIndex:1];
            [enc setBuffer:a->hc_up_out offset:0 atIndex:2];
            [enc setBuffer:a->inj_all offset:inj_off atIndex:3];
            [enc setBuffer:a->x_slab offset:0 atIndex:4];
            [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
            [enc setBuffer:a->x_mlp_h_all offset:xh_off atIndex:6];
            [enc setBuffer:a->x_mlp_sum_all offset:xs_off atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(width / 64u, m, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (!prefill_encode_proj(enc, a, &desc->router_jobs[0], a->x_slab, 0, a->x_mlp_h_all, xh_off, a->x_mlp_sum_all, xs_off,
                                     a->router_logits, 0, m, error, capacity) ||
                !prefill_encode_proj(enc, a, &desc->router_jobs[1], a->x_slab, 0, a->x_mlp_h_all, xh_off, a->x_mlp_sum_all, xs_off,
                                     a->sh_scale_all, off * sizeof(float), m, error, capacity)) {
                [enc endEncoding];
                return false;
            }
            struct { uint32_t width, hidden, experts, k, normalize, flags; } rs = {
                (uint32_t)width, 0u, desc->experts, desc->top_k, desc->normalize, 0u
            };
            [enc setComputePipelineState:a->pso_router_select_256];
            [enc setBytes:&rs length:sizeof(rs) atIndex:0];
            [enc setBuffer:a->router_logits offset:0 atIndex:1];
            [enc setBuffer:a->sh_scale_all offset:off * sizeof(float) atIndex:2];
            [enc setBuffer:a->inj_all offset:inj_off atIndex:3];
            [enc setBuffer:a->top_ids_all offset:off * (size_t)desc->top_k * sizeof(uint32_t) atIndex:4];
            [enc setBuffer:a->top_wts_all offset:off * (size_t)desc->top_k * sizeof(float) atIndex:5];
            [enc setBuffer:a->invalid_flag offset:0 atIndex:6];
            [enc setBytes:&m length:sizeof(m) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        linear->waits += 1;

        if (cmd.status != MTLCommandBufferStatusCompleted || *(uint32_t *)a->invalid_flag.contents != 0) {
            if (mem != old_mem) prefill_pool_recycle(linear, mem);
            if (has_qsa && qsa_raw_mem != old_qsa_raw) prefill_pool_recycle(linear, qsa_raw_mem);
            if (has_qsa && qsa_blk_mem != old_qsa_blk) prefill_pool_recycle(linear, qsa_blk_mem);
            if (desc->ple && ple_ring != old_ple_ring) prefill_pool_recycle(linear, ple_ring);
            report(error, capacity, cmd.error.localizedDescription ?: @"Non-finite value or GPU failure during prefill pre-MoE");
            return false;
        }
        // Commit newly grown state buffers
        if (mem != old_mem) {
            if (old_mem) {
                id<MTLBuffer> drop_old = (__bridge_transfer id<MTLBuffer>)*desc->attn_state;
                prefill_pool_recycle(linear, drop_old);
            }
            *desc->attn_state = (__bridge_retained void *)mem;
        }
        if (has_qsa) {
            if (qsa_raw_mem != old_qsa_raw) {
                if (old_qsa_raw) {
                    id<MTLBuffer> drop_r = (__bridge_transfer id<MTLBuffer>)*desc->qsa_raw_state;
                    prefill_pool_recycle(linear, drop_r);
                }
                *desc->qsa_raw_state = (__bridge_retained void *)qsa_raw_mem;
            }
            if (qsa_blk_mem != old_qsa_blk) {
                if (old_qsa_blk) {
                    id<MTLBuffer> drop_b = (__bridge_transfer id<MTLBuffer>)*desc->qsa_block_state;
                    prefill_pool_recycle(linear, drop_b);
                }
                *desc->qsa_block_state = (__bridge_retained void *)qsa_blk_mem;
            }
        }
        if (desc->ple && ple_ring != old_ple_ring) {
            if (old_ple_ring) {
                id<MTLBuffer> drop_ple = (__bridge_transfer id<MTLBuffer>)*desc->ple->ring_state;
                prefill_pool_recycle(linear, drop_ple);
            }
            *desc->ple->ring_state = (__bridge_retained void *)ple_ring;
        }
        if (desc->qk_slot) *desc->qk_slot = qk_slot;
        memcpy(out_top_ids, a->top_ids_all.contents, P * (size_t)desc->top_k * sizeof(uint32_t));
        memcpy(out_top_wts, a->top_wts_all.contents, P * (size_t)desc->top_k * sizeof(float));
        if (capture_dst && capture_len > 0) {
            memcpy(capture_dst, a->capture_buf.contents, (size_t)capture_len * width * sizeof(float));
        }
        return true;
    }
}

bool emlx_prefill_layer_moe(void *handle, const PrefillMoeDesc *desc, char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        EmlxPrefillArena *a = (EmlxPrefillArena *)linear->prefill_arena;
        if (!a || !a->cur_p) { report(error, capacity, @"Prefill arena not initialized"); return false; }
        size_t P = a->cur_p;
        uint32_t width = desc->width;
        uint32_t hidden = desc->hidden;
        uint32_t k = desc->top_k;

        // Ensure hidden-sized buffers are big enough if hidden > 1024
        if (hidden > 1024u) {
            id<MTLDevice> dev = linear->queue.device;
            a->sh_h      = prefill_alloc(dev, a->sh_h,      PrefillSlabMax * (size_t)hidden * sizeof(uint16_t), MTLResourceStorageModePrivate);
            a->sh_sum    = prefill_alloc(dev, a->sh_sum,    PrefillSlabMax * ((size_t)hidden / 64u) * sizeof(float), MTLResourceStorageModePrivate);
            a->moe_h     = prefill_alloc(dev, a->moe_h,     PrefillMaxSlots * (size_t)hidden * sizeof(uint16_t), MTLResourceStorageModePrivate);
            a->moe_h_sum = prefill_alloc(dev, a->moe_h_sum, PrefillMaxSlots * ((size_t)hidden / 64u) * sizeof(float), MTLResourceStorageModePrivate);
        }

        // Validate shared expert packed layouts
        Slice sh_sl[3] = {0};
        id<MTLBuffer> sh_buf[3] = {nil, nil, nil};
        for (int j = 0; j < 3; ++j) {
            if (!desc->shared_jobs[j].packed) {
                report(error, capacity, @"Prefill shared expert requires packed buffer");
                return false;
            }
            sh_buf[j] = (__bridge id<MTLBuffer>)desc->shared_jobs[j].packed;
            Layout s = desc->shared_jobs[j].layout;
            if (!packed_regions(desc->shared_jobs[j].rows * s.weight_stride,
                                desc->shared_jobs[j].rows * s.param_stride,
                                sh_buf[j].length - desc->shared_jobs[j].packed_offset, &sh_sl[j])) {
                report(error, capacity, @"Prefill shared expert layout mismatch");
                return false;
            }
        }

        // 1. Optional shared expert across all P tokens -> initializes accum[0..P, width]!
        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        if (!cmd) { report(error, capacity, @"Could not create prefill MoE command buffer"); return false; }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) { report(error, capacity, @"Could not create prefill MoE compute encoder"); return false; }

        if (desc->flags & 1u) {
            size_t g_base = desc->shared_jobs[0].packed_offset;
            size_t u_base = desc->shared_jobs[1].packed_offset;
            bool sh_q8 = (desc->shared_jobs[0].layout.bits == 8u);
            for (size_t off = 0; off < P; off += PrefillSlabMax) {
                uint32_t m = (uint32_t)MIN((size_t)PrefillSlabMax, P - off);
                size_t xh_off = off * (size_t)width * sizeof(uint16_t);
                size_t xs_off = off * ((size_t)width / 64u) * sizeof(float);
                PrefillGemmParams gp = {m, hidden, width, 0u};
                [enc setComputePipelineState:sh_q8 ? a->pso_shared_gate_up_q8 : a->pso_shared_gate_up_u4];
                [enc setBuffer:a->x_mlp_h_all offset:xh_off atIndex:0];
                [enc setBuffer:a->x_mlp_sum_all offset:xs_off atIndex:1];
                [enc setBuffer:sh_buf[0] offset:g_base + sh_sl[0].weights atIndex:2];
                [enc setBuffer:sh_buf[0] offset:g_base + sh_sl[0].scales atIndex:3];
                [enc setBuffer:sh_buf[0] offset:g_base + sh_sl[0].biases atIndex:4];
                [enc setBuffer:sh_buf[1] offset:u_base + sh_sl[1].weights atIndex:5];
                [enc setBuffer:sh_buf[1] offset:u_base + sh_sl[1].scales atIndex:6];
                [enc setBuffer:sh_buf[1] offset:u_base + sh_sl[1].biases atIndex:7];
                [enc setBuffer:a->sh_h offset:0 atIndex:8];
                [enc setBuffer:a->sh_sum offset:0 atIndex:9];
                [enc setBytes:&gp length:sizeof(gp) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake((hidden + 63u) / 64u, (m + 63u) / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                if (!prefill_encode_proj(enc, a, &desc->shared_jobs[2], a->sh_h, 0, a->sh_h, 0, a->sh_sum, 0,
                                         a->y_slab, 0, m, error, capacity)) {
                    [enc endEncoding];
                    return false;
                }
                uint32_t sp[3] = {m, width, (uint32_t)off};
                [enc setComputePipelineState:a->pso_scale_init];
                [enc setBuffer:a->accum offset:0 atIndex:0];
                [enc setBuffer:a->y_slab offset:0 atIndex:1];
                [enc setBuffer:a->sh_scale_all offset:0 atIndex:2];
                [enc setBytes:sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((width + 255u) / 256u, m, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // 2. Routed expert waves (each wave <= PrefillMaxSlots = 4096 slots).
        // Upload all waves' tiny metadata once before encoding so EVERY wave runs
        // inside the SAME command buffer with ZERO inter-wave CPU/GPU waits!
        size_t sum_tiles = 0, sum_slots = 0;
        const PrefillMoeWave *first_wv = NULL;
        for (size_t w = 0; w < desc->num_waves; ++w) {
            const PrefillMoeWave *wv = &desc->waves[w];
            if (wv->num_tiles == 0 || wv->total_slots == 0) continue;
            if (wv->total_slots > PrefillMaxSlots) {
                [enc endEncoding];
                report(error, capacity, @"Prefill MoE wave exceeds slot capacity");
                return false;
            }
            if (!first_wv) first_wv = wv;
            sum_tiles += wv->num_tiles;
            sum_slots += wv->total_slots;
        }
        if (first_wv && sum_tiles > 0 && sum_slots > 0) {
            id<MTLDevice> dev = linear->queue.device;
            a->moe_tiles      = prefill_alloc(dev, a->moe_tiles,      sum_tiles * sizeof(PrefillMoeTile), MTLResourceStorageModeShared);
            a->moe_sorted_tok = prefill_alloc(dev, a->moe_sorted_tok, sum_slots * sizeof(uint32_t),       MTLResourceStorageModeShared);
            a->moe_sorted_wt  = prefill_alloc(dev, a->moe_sorted_wt,  sum_slots * sizeof(float),          MTLResourceStorageModeShared);
            memcpy(a->moe_table.contents, first_wv->expert_addrs, 256 * 3 * sizeof(uint64_t));
            memcpy(a->moe_tok_slots.contents, first_wv->tok_slots, P * (size_t)k * sizeof(uint32_t));

            PrefillMoeTile *tiles_dst = (PrefillMoeTile *)a->moe_tiles.contents;
            uint32_t *tok_dst = (uint32_t *)a->moe_sorted_tok.contents;
            float *wt_dst = (float *)a->moe_sorted_wt.contents;
            size_t t_cur = 0, s_cur = 0;
            for (size_t w = 0; w < desc->num_waves; ++w) {
                const PrefillMoeWave *wv = &desc->waves[w];
                if (wv->num_tiles == 0 || wv->total_slots == 0) continue;
                memcpy(tiles_dst + t_cur, wv->tiles, (size_t)wv->num_tiles * sizeof(PrefillMoeTile));
                memcpy(tok_dst + s_cur, wv->sorted_tok, (size_t)wv->total_slots * sizeof(uint32_t));
                memcpy(wt_dst + s_cur, wv->sorted_wt, (size_t)wv->total_slots * sizeof(float));
                t_cur += wv->num_tiles;
                s_cur += wv->total_slots;
            }
            for (size_t si = 0; si < first_wv->slab_count; ++si) {
                id<MTLResource> res = (__bridge id<MTLResource>)first_wv->slabs[si];
                if (res) [enc useResource:res usage:MTLResourceUsageRead];
            }

            uint32_t tile_off = 0, slot_off = 0;
            for (size_t w = 0; w < desc->num_waves; ++w) {
                const PrefillMoeWave *wv = &desc->waves[w];
                if (wv->num_tiles == 0 || wv->total_slots == 0) continue;
                PrefillMoeParams mp = {width, hidden, wv->num_tiles, k};
                size_t tiles_byte_off = (size_t)tile_off * sizeof(PrefillMoeTile);
                size_t slots_byte_off = (size_t)slot_off * sizeof(uint32_t);

                uint32_t gdims[2] = {wv->total_slots, width};
                [enc setComputePipelineState:a->pso_moe_gather_x];
                [enc setBuffer:a->x_mlp_h_all offset:0 atIndex:0];
                [enc setBuffer:a->x_mlp_sum_all offset:0 atIndex:1];
                [enc setBuffer:a->moe_sorted_tok offset:slots_byte_off atIndex:2];
                [enc setBuffer:a->moe_x_h offset:0 atIndex:3];
                [enc setBuffer:a->moe_x_sum offset:0 atIndex:4];
                [enc setBytes:gdims length:sizeof(gdims) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(wv->total_slots, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                bool routed_g32 = (desc->flags & 4u) != 0u;
                bool routed_q5  = (desc->flags & 8u) != 0u;
                [enc setComputePipelineState:routed_g32 ? a->pso_moe_gate_up_u4_g32 : a->pso_moe_gate_up_u4];
                [enc setBuffer:a->moe_x_h offset:0 atIndex:0];
                [enc setBuffer:a->moe_x_sum offset:0 atIndex:1];
                [enc setBuffer:a->moe_table offset:0 atIndex:2];
                [enc setBuffer:a->moe_tiles offset:tiles_byte_off atIndex:3];
                [enc setBuffer:a->moe_h offset:0 atIndex:4];
                [enc setBuffer:a->moe_h_sum offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((hidden + 63u) / 64u, wv->num_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:routed_q5 ? a->pso_moe_down_u5
                                                       : (routed_g32 ? a->pso_moe_down_u4_g32 : a->pso_moe_down_u4)];
                [enc setBuffer:a->moe_h offset:0 atIndex:0];
                [enc setBuffer:a->moe_h_sum offset:0 atIndex:1];
                [enc setBuffer:a->moe_table offset:0 atIndex:2];
                [enc setBuffer:a->moe_tiles offset:tiles_byte_off atIndex:3];
                [enc setBuffer:a->moe_out offset:0 atIndex:4];
                [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((width + 63u) / 64u, wv->num_tiles, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                struct { uint32_t P, width, k, slot_base, slot_end; } wp = {
                    (uint32_t)P, width, k, slot_off, slot_off + wv->total_slots
                };
                [enc setComputePipelineState:a->pso_moe_wave_add];
                [enc setBuffer:a->accum offset:0 atIndex:0];
                [enc setBuffer:a->moe_out offset:0 atIndex:1];
                [enc setBuffer:a->moe_tok_slots offset:0 atIndex:2];
                [enc setBuffer:a->moe_sorted_wt offset:0 atIndex:3];
                [enc setBytes:&wp length:sizeof(wp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                tile_off += wv->num_tiles;
                slot_off += wv->total_slots;
            }
        }

        // 3. Optional final inject of accumulated MoE output back into 4-stream residual!
        if (desc->flags & 2u) {
            uint32_t ip[2] = {(uint32_t)P, width};
            [enc setComputePipelineState:a->pso_accum_inject];
            [enc setBuffer:a->res_all offset:0 atIndex:0];
            [enc setBuffer:a->accum offset:0 atIndex:1];
            [enc setBuffer:a->inj_all offset:0 atIndex:2];
            [enc setBytes:ip length:sizeof(ip) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        linear->waits += 1;
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            report(error, capacity, cmd.error.localizedDescription ?: @"Prefill MoE execution failed");
            return false;
        }
        return true;
    }
}

bool emlx_prefill_finish(void *handle, const PrefillFinalDesc *desc, float *out_hidden,
                         char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        EmlxPrefillArena *a = (EmlxPrefillArena *)linear->prefill_arena;
        if (!a || !a->cur_p || desc->count == 0 || (size_t)desc->start_tok + desc->count > a->cur_p) {
            report(error, capacity, @"Invalid prefill finish range");
            return false;
        }
        size_t width = a->width;
        size_t ch = 4 * width;
        id<MTLBuffer> norm_buf = (__bridge id<MTLBuffer>)desc->norm_buf;
        if (!norm_buf) { report(error, capacity, @"Missing final mixer norm buffer"); return false; }

        *(uint32_t *)a->invalid_flag.contents = 0;
        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!cmd || !enc) { report(error, capacity, @"Could not create prefill finish encoder"); return false; }

        // Process requested tail tokens in <= 512-token slabs.
        size_t out_cursor = 0;
        for (uint32_t rel = 0; rel < desc->count; rel += PrefillSlabMax) {
            uint32_t m = MIN((uint32_t)PrefillSlabMax, desc->count - rel);
            size_t res_off = (size_t)(desc->start_tok + rel) * ch * sizeof(float);
            PrefillHcShape hc = {(uint32_t)width, 0u, desc->eps};
            [enc setComputePipelineState:a->pso_hc_norm_2048];
            [enc setBytes:&hc length:sizeof(hc) atIndex:0];
            [enc setBuffer:a->res_all offset:res_off atIndex:1];
            [enc setBuffer:norm_buf offset:0 atIndex:2];
            [enc setBuffer:a->y_slab offset:0 atIndex:3];
            [enc setBuffer:a->hc_inj_tmp offset:0 atIndex:4];
            [enc setBuffer:a->hc_norm offset:0 atIndex:5];
            [enc setBuffer:a->invalid_flag offset:0 atIndex:6];
            [enc setBuffer:a->hc_h offset:0 atIndex:7];
            [enc setBuffer:a->hc_sum offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(4u * m, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

            if (!prefill_encode_proj(enc, a, &desc->hc_down, a->hc_norm, 0, a->hc_h, 0, a->hc_sum, 0,
                                     a->hc_down_out, 0, m, error, capacity)) {
                [enc endEncoding];
                return false;
            }
            uint32_t down_dim = (uint32_t)desc->hc_down.rows;
            prefill_encode_f32_to_half_sum(enc, a, a->hc_down_out, 0, a->hc_down_h, 0, a->hc_down_sum, 0, m, down_dim,
                                           0.25f, (desc->hc_up.layout.bits == 0 && desc->hc_up.layout.quant_fmt == 0) ? 1u : 0u);
            if (!prefill_encode_proj(enc, a, &desc->hc_up, a->hc_down_out, 0, a->hc_down_h, 0, a->hc_down_sum, 0,
                                     a->hc_up_out, 0, m, error, capacity)) {
                [enc endEncoding];
                return false;
            }
            // Zero inject logits for final mixer (unused by mix, checked finite)
            memset(a->hc_inj_tmp.contents, 0, (size_t)m * 4 * sizeof(float));
            uint32_t mix_dims[2] = {m, (uint32_t)width};
            [enc setComputePipelineState:a->pso_hc_mix];
            [enc setBytes:mix_dims length:sizeof(mix_dims) atIndex:0];
            [enc setBuffer:a->hc_norm offset:0 atIndex:1];
            [enc setBuffer:a->hc_up_out offset:0 atIndex:2];
            [enc setBuffer:a->hc_inj_tmp offset:0 atIndex:3];
            [enc setBuffer:a->x_slab offset:0 atIndex:4];
            [enc setBuffer:a->invalid_flag offset:0 atIndex:5];
            [enc setBuffer:a->x_slab_h offset:0 atIndex:6];
            [enc setBuffer:a->x_slab_sum offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(width / 64u, m, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            linear->waits += 1;
            if (cmd.status != MTLCommandBufferStatusCompleted || *(uint32_t *)a->invalid_flag.contents != 0) {
                report(error, capacity, cmd.error.localizedDescription ?: @"Prefill final mixer failed");
                return false;
            }
            memcpy(out_hidden + out_cursor, a->x_slab.contents, (size_t)m * width * sizeof(float));
            out_cursor += (size_t)m * width;
            if (rel + m < desc->count) {
                cmd = sync_command_buffer(linear->queue);
                enc = [cmd computeCommandEncoder];
            }
        }
        return true;
    }
}
