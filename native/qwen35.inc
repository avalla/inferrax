// Part of linear.m: GPU-resident single-command-buffer Qwen3.5 (dense + optional Prism Hadamard)
// forward pass with Metal 4.1 NAX batched prefill for 2-bit group-128 affine weights.

typedef struct {
    __unsafe_unretained EmlxLinear *linear;
    id<MTLComputePipelineState> add_rms_norm;
    id<MTLComputePipelineState> add_norm_hadamard_512;
    id<MTLComputePipelineState> add_norm_hadamard_1024;
    id<MTLComputePipelineState> add_norm_hadamard_2048;
    id<MTLComputePipelineState> add_residual;
    id<MTLComputePipelineState> swiglu_vec;
    id<MTLComputePipelineState> hadamard_512;
    id<MTLComputePipelineState> hadamard_1024;
    id<MTLComputePipelineState> hadamard_2048;
    id<MTLComputePipelineState> hadamard_512_h;
    id<MTLComputePipelineState> hadamard_1024_h;
    id<MTLComputePipelineState> hadamard_2048_h;
    id<MTLComputePipelineState> f32_to_half;
    id<MTLComputePipelineState> greedy_tiles;
    id<MTLComputePipelineState> prefill_delta_conv;
    id<MTLComputePipelineState> prefill_delta_prepare;
    id<MTLComputePipelineState> prefill_delta_update;
    id<MTLComputePipelineState> prefill_delta_gate;
    id<MTLComputePipelineState> prefill_gqa_prepare;
    id<MTLComputePipelineState> prefill_gqa_prepare_mrope;
    id<MTLComputePipelineState> prefill_gqa_flash_nax;
    id<MTLComputePipelineState> q2_quads[4];
    id<MTLComputePipelineState> q2_swiglu[4];
    id<MTLComputePipelineState> dense_k4[8];
    id<MTLComputePipelineState> q2_nax;
    id<MTLComputePipelineState> q2_swiglu_nax;
} Q35Pipelines;

@interface EmlxQ35Arena : NSObject {
@public
    size_t cap_m;
    size_t hidden;
    size_t inter;
    size_t max_qkv;
    size_t max_z;
    id<MTLBuffer> x_stage;     // M * hidden * 4 (shared: host upload / optional hidden readback)
    id<MTLBuffer> x_buf;       // M * hidden * 4 (private: fast GPU residual stream!)
    id<MTLBuffer> h_buf;       // M * hidden * 4 (private)
    id<MTLBuffer> h_rot;       // M * hidden * 4 (private)
    id<MTLBuffer> x_h;         // M * max(hidden, max_z, inter) * 2 (private)
    id<MTLBuffer> qkv;         // M * max_qkv * 4 (private)
    id<MTLBuffer> k_buf;       // M * max_kv * 4 (private)
    id<MTLBuffer> v_buf;       // M * max_kv * 4 (private)
    id<MTLBuffer> z_or_out;    // M * max_z * 4 (private)
    id<MTLBuffer> z_rot;       // M * max_z * 4 (private)
    id<MTLBuffer> a_buf;       // M * max_heads * 4 (private)
    id<MTLBuffer> b_buf;       // M * max_heads * 4 (private)
    id<MTLBuffer> mlp_g;       // M * inter * 4 (private)
    id<MTLBuffer> mlp_u;       // min(M, 16) * inter * 4 (private; unused during NAX prefill!)
    id<MTLBuffer> attn_out;    // M * hidden * 4 (private)
    id<MTLBuffer> gqa_q_h;     // ceil(M/64)*64 * nq * head_dim * 2 (private, for NAX FlashAttn)
    id<MTLBuffer> logits;      // vocab * 4 (private)
    id<MTLBuffer> winners;     // vocab_tiles * 8 (shared)
    id<MTLBuffer> stop_zero;   // 256 (shared, always 0)
    id<MTLBuffer> invalid_buf; // 256 (shared)
    id<MTLBuffer> mrope_buf;   // M * 3 * 4 (shared, lazy)
    size_t vocab_cap;
}
@end
@implementation EmlxQ35Arena
- (void)dealloc {
    id<MTLBuffer> all[] = {
        x_stage, x_buf, h_buf, h_rot, x_h, qkv, k_buf, v_buf, z_or_out, z_rot,
        a_buf, b_buf, mlp_g, mlp_u, attn_out, gqa_q_h,
        logits, winners, stop_zero, invalid_buf, mrope_buf
    };
    for (size_t i = 0; i < sizeof(all) / sizeof(*all); ++i) {
        if (all[i]) mtl4_untrack_buffer(all[i]);
    }
}
@end

@interface EmlxQ35State : NSObject {
@public
    Q35Pipelines p;
    EmlxQ35Arena *arena;
}
@end
@implementation EmlxQ35State
- (void)dealloc {
    arena = nil;
}
@end

typedef struct {
    uint32_t width, count, w_off, sign_off;
    uint32_t flags, pad;
    float eps, offset;
} Q35NormShape;

typedef struct {
    uint32_t width, count, sign_off, pad;
} Q35HadamardShape;

typedef struct {
    uint32_t cols, rows, count, fmt;
} Q35ProjShape;

typedef struct {
    uint32_t span, first, separate, record, qk_read, qk_write;
} Q35AttnWindow;

typedef struct {
    uint32_t is_linear; // 1 = GatedDeltaNet, 0 = Full GQA
    uint32_t pad0;
    void *aux_buf;      // [input_norm, post_norm, attn_weights...]
    void **state_buf;   // private Metal buffer (Delta state or GQA KV cache)
    uint32_t *qk_slot;  // ping-pong slot (0 or 1) for Delta Q/K conv history
    uint32_t input_norm_off;
    uint32_t post_norm_off;
    uint32_t attn_weights_off;
    uint32_t pad1;
    // Attention projections (packed Metal buffers):
    // Linear: p0=in_proj_qkv, p1=in_proj_z, p2=in_proj_b, p3=in_proj_a, p4=out_proj
    // Full:   p0=q_proj,      p1=k_proj,    p2=v_proj,    p3=o_proj
    Projection p0, p1, p2, p3, p4;
    // Dense SwiGLU MLP projections:
    Projection gate_proj, up_proj, down_proj;
} Q35LayerDesc;

typedef struct {
    uint32_t hidden, inter, vocab;
    uint32_t nq, nk, head_dim, rotary;
    uint32_t linear_nk, linear_nv, linear_dk, linear_dv, conv_kernel, linear_sigmoid_gate;
    uint32_t base_pos, kv_fp16;
    float eps, norm_offset, rope_theta;
    // Optional Prism Hadamard sign table (signs_buf == NULL disables Hadamard):
    void *signs_buf;
    uint32_t hadamard_block;
    uint32_t sign_off_hidden;
    uint32_t sign_off_attn; // nq * head_dim == linear_nv * linear_dv
    uint32_t sign_off_inter;
    // Final norm & optional greedy lm_head:
    void *final_norm_buf;
    uint32_t final_norm_off;
    uint32_t do_greedy;
    int32_t rope_delta;
    const uint32_t *mrope_pos;
    uint64_t mrope_axis_lo;
    uint64_t mrope_axis_hi;
    Projection lm_head;
} Q35RunConfig;

static EmlxQ35State *q35_ensure_pipelines(EmlxLinear *linear, char *error, size_t capacity) {
    if (linear->q35) return (EmlxQ35State *)linear->q35;
    id<MTLDevice> device = linear->queue.device;
    id<MTLLibrary> lib = linear->library;
    EmlxQ35State *st = [EmlxQ35State new];
    if (!st || !lib) {
        report(error, capacity, @"Could not initialize Qwen3.5 Metal pipelines");
        return nil;
    }
    st->p.linear = linear;
    NSError *err = nil;
    NSString *plainNames[] = {
        @"q35_add_rms_norm",
        @"q35_add_norm_hadamard_512", @"q35_add_norm_hadamard_1024", @"q35_add_norm_hadamard_2048",
        @"q35_add_residual", @"q35_swiglu_vec",
        @"q35_hadamard_512", @"q35_hadamard_1024", @"q35_hadamard_2048",
        @"q35_hadamard_512_h", @"q35_hadamard_1024_h", @"q35_hadamard_2048_h",
        @"prefill_f32_to_half_bulk", @"m5_greedy_tiles",
        @"prefill_delta_conv", @"prefill_delta_prepare", @"prefill_delta_update",
        @"prefill_delta_gate", @"prefill_gqa_prepare", @"prefill_gqa_prepare_mrope"
    };
    id<MTLComputePipelineState> __strong *plainDst[] = {
        &st->p.add_rms_norm,
        &st->p.add_norm_hadamard_512, &st->p.add_norm_hadamard_1024, &st->p.add_norm_hadamard_2048,
        &st->p.add_residual, &st->p.swiglu_vec,
        &st->p.hadamard_512, &st->p.hadamard_1024, &st->p.hadamard_2048,
        &st->p.hadamard_512_h, &st->p.hadamard_1024_h, &st->p.hadamard_2048_h,
        &st->p.f32_to_half, &st->p.greedy_tiles,
        &st->p.prefill_delta_conv, &st->p.prefill_delta_prepare, &st->p.prefill_delta_update,
        &st->p.prefill_delta_gate, &st->p.prefill_gqa_prepare, &st->p.prefill_gqa_prepare_mrope
    };
    for (size_t i = 0; i < sizeof(plainNames) / sizeof(*plainNames); ++i) {
        id<MTLFunction> fn = [lib newFunctionWithName:plainNames[i]];
        if (!fn) {
            report(error, capacity, [NSString stringWithFormat:@"Missing Qwen3.5 kernel %@", plainNames[i]]);
            return nil;
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            report(error, capacity, err.localizedDescription ?: @"Qwen3.5 pipeline creation failed");
            return nil;
        }
        *plainDst[i] = pso;
    }
    for (uint32_t t = 0; t < 4; ++t) {
        uint32_t val = t + 1u;
        MTLFunctionConstantValues *vals = [MTLFunctionConstantValues new];
        [vals setConstantValue:&val type:MTLDataTypeUInt atIndex:0];
        id<MTLFunction> f1 = [lib newFunctionWithName:@"q35_q2_g128_quads" constantValues:vals error:&err];
        id<MTLFunction> f2 = [lib newFunctionWithName:@"q35_q2_g128_swiglu" constantValues:vals error:&err];
        if (!f1 || !f2) {
            report(error, capacity, err.localizedDescription ?: @"Missing Qwen3.5 2-bit kernel");
            return nil;
        }
        st->p.q2_quads[t] = [device newComputePipelineStateWithFunction:f1 error:&err];
        st->p.q2_swiglu[t] = [device newComputePipelineStateWithFunction:f2 error:&err];
        if (!st->p.q2_quads[t] || !st->p.q2_swiglu[t]) {
            report(error, capacity, err.localizedDescription ?: @"Qwen3.5 2-bit pipeline failed");
            return nil;
        }
    }
    for (uint32_t t = 0; t < 8; ++t) {
        uint32_t val = t + 1u;
        MTLFunctionConstantValues *vals = [MTLFunctionConstantValues new];
        [vals setConstantValue:&val type:MTLDataTypeUInt atIndex:0];
        id<MTLFunction> fd = [lib newFunctionWithName:@"q35_dense_k4" constantValues:vals error:&err];
        if (!fd) {
            report(error, capacity, err.localizedDescription ?: @"Missing Qwen3.5 dense k4 kernel");
            return nil;
        }
        st->p.dense_k4[t] = [device newComputePipelineStateWithFunction:fd error:&err];
        if (!st->p.dense_k4[t]) {
            report(error, capacity, err.localizedDescription ?: @"Qwen3.5 dense k4 pipeline failed");
            return nil;
        }
    }
    // Hardware Metal 4.0/4.1 MPP or Metal 3 simdgroup_matrix batched prefill pipelines.
    {
        id<MTLLibrary> fast = linear->nax_library ?: lib;
        id<MTLFunction> fnNax = [fast newFunctionWithName:@"q35_q2_g128_nax"];
        if (fnNax) {
            st->p.q2_nax = [device newComputePipelineStateWithFunction:fnNax error:nil];
        }
        id<MTLFunction> fnSwiNax = [fast newFunctionWithName:@"q35_q2_g128_swiglu_nax"];
        if (fnSwiNax) {
            st->p.q2_swiglu_nax = [device newComputePipelineStateWithFunction:fnSwiNax error:nil];
        }
        id<MTLFunction> fnFlash = [fast newFunctionWithName:@"prefill_gqa_flash_nax"];
        if (fnFlash) {
            st->p.prefill_gqa_flash_nax = [device newComputePipelineStateWithFunction:fnFlash error:nil];
        }
    }
    linear->q35 = st;
    return st;
}

static bool q35_ensure_arena(EmlxLinear *linear, EmlxQ35State *st, const Q35RunConfig *cfg,
                             size_t count, char *error, size_t capacity) {
    size_t need_m = count <= 16 ? 16 : MIN(MAX(count, (size_t)64), (size_t)512);
    size_t hidden = cfg->hidden;
    size_t inter = cfg->inter;
    size_t gdn_ch = (size_t)2 * cfg->linear_nk * cfg->linear_dk + (size_t)cfg->linear_nv * cfg->linear_dv;
    size_t gqa_q = (size_t)2 * cfg->nq * cfg->head_dim;
    size_t max_qkv = MAX(gdn_ch, gqa_q);
    size_t max_z = MAX((size_t)cfg->linear_nv * cfg->linear_dv, (size_t)cfg->nq * cfg->head_dim);
    size_t max_kv = (size_t)cfg->nk * cfg->head_dim;
    size_t max_heads = MAX((size_t)cfg->linear_nv, (size_t)cfg->nq);
    size_t max_half_cols = MAX(MAX(hidden, max_z), inter);
    size_t vocab = cfg->vocab;
    size_t vocab_tiles = (vocab + 511u) / 512u;

    EmlxQ35Arena *a = st->arena;
    if (a && a->cap_m >= need_m && a->hidden == hidden && a->inter == inter &&
        a->max_qkv >= max_qkv && a->max_z >= max_z && a->vocab_cap >= vocab) {
        return true;
    }
    id<MTLDevice> dev = linear->queue.device;
    MTLResourceOptions priv = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
    MTLResourceOptions shrd = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    EmlxQ35Arena *na = [EmlxQ35Arena new];
    na->cap_m = need_m;
    na->hidden = hidden;
    na->inter = inter;
    na->max_qkv = max_qkv;
    na->max_z = max_z;
    na->vocab_cap = vocab;

    na->x_stage     = [dev newBufferWithLength:need_m * hidden * sizeof(float) options:shrd];
    na->x_buf       = [dev newBufferWithLength:need_m * hidden * sizeof(float) options:priv];
    na->h_buf       = [dev newBufferWithLength:need_m * hidden * sizeof(float) options:priv];
    na->h_rot       = [dev newBufferWithLength:need_m * hidden * sizeof(float) options:priv];
    na->x_h         = [dev newBufferWithLength:need_m * max_half_cols * sizeof(uint16_t) options:priv];
    na->qkv         = [dev newBufferWithLength:need_m * max_qkv * sizeof(float) options:priv];
    na->k_buf       = [dev newBufferWithLength:need_m * max_kv * sizeof(float) options:priv];
    na->v_buf       = [dev newBufferWithLength:need_m * max_kv * sizeof(float) options:priv];
    na->z_or_out    = [dev newBufferWithLength:need_m * max_z * sizeof(float) options:priv];
    na->z_rot       = [dev newBufferWithLength:need_m * max_z * sizeof(float) options:priv];
    na->a_buf       = [dev newBufferWithLength:need_m * max_heads * sizeof(float) options:priv];
    na->b_buf       = [dev newBufferWithLength:need_m * max_heads * sizeof(float) options:priv];
    na->mlp_g       = [dev newBufferWithLength:need_m * inter * sizeof(float) options:priv];
    na->mlp_u       = [dev newBufferWithLength:need_m * inter * sizeof(float) options:priv];
    na->attn_out    = [dev newBufferWithLength:need_m * hidden * sizeof(float) options:priv];
    size_t qh_rows  = ((need_m + 63u) / 64u) * 64u;
    na->gqa_q_h     = [dev newBufferWithLength:qh_rows * cfg->nq * cfg->head_dim * sizeof(uint16_t) options:priv];
    na->logits      = [dev newBufferWithLength:vocab * sizeof(float) options:priv];
    na->winners     = [dev newBufferWithLength:vocab_tiles * 2u * sizeof(uint32_t) options:shrd];
    na->stop_zero   = [dev newBufferWithLength:256 options:shrd];
    na->invalid_buf = [dev newBufferWithLength:256 options:shrd];
    if (!na->x_stage || !na->x_buf || !na->h_buf || !na->h_rot || !na->x_h || !na->qkv || !na->k_buf ||
        !na->v_buf || !na->z_or_out || !na->z_rot || !na->a_buf || !na->b_buf ||
        !na->mlp_g || !na->mlp_u || !na->attn_out || !na->gqa_q_h ||
        !na->logits || !na->winners ||
        !na->stop_zero || !na->invalid_buf) {
        report(error, capacity, @"Could not allocate Qwen3.5 Metal workspace buffers");
        return false;
    }
    memset(na->stop_zero.contents, 0, 256);
    st->arena = na;
    return true;
}

static inline void q35_barrier(id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> buf) {
    if (encoder.dispatchType == MTLDispatchTypeSerial) return;
    id<MTLResource> r = buf;
    [encoder memoryBarrierWithResources:&r count:1];
}

static inline void q35_barrier2(id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> a, id<MTLBuffer> b) {
    if (encoder.dispatchType == MTLDispatchTypeSerial) return;
    id<MTLResource> r[2] = {a, b};
    [encoder memoryBarrierWithResources:r count:2];
}

static inline void q35_barrier_all(id<MTLComputeCommandEncoder> encoder, EmlxQ35Arena *a) {
    if (encoder.dispatchType == MTLDispatchTypeSerial) return;
    id<MTLResource> r[] = {a->x_buf, a->h_buf, a->h_rot, a->x_h, a->qkv, a->k_buf, a->v_buf,
                           a->z_or_out, a->z_rot, a->a_buf, a->b_buf, a->mlp_g, a->mlp_u, a->attn_out};
    [encoder memoryBarrierWithResources:r count:sizeof(r) / sizeof(*r)];
}

static void q35_encode_hadamard(const Q35Pipelines *p, id<MTLComputeCommandEncoder> enc,
                                id<MTLBuffer> src, id<MTLBuffer> signs, id<MTLBuffer> dst,
                                uint32_t width, uint32_t count, uint32_t block, uint32_t sign_off,
                                bool out_half) {
    Q35HadamardShape hs = {width, count, sign_off, 0u};
    id<MTLComputePipelineState> pso = out_half
        ? ((block == 512u) ? p->hadamard_512_h : (block == 2048u) ? p->hadamard_2048_h : p->hadamard_1024_h)
        : ((block == 512u) ? p->hadamard_512   : (block == 2048u) ? p->hadamard_2048   : p->hadamard_1024);
    [enc setComputePipelineState:pso];
    [enc setBytes:&hs length:sizeof(hs) atIndex:0];
    [enc setBuffer:src offset:0 atIndex:1];
    [enc setBuffer:signs offset:0 atIndex:2];
    [enc setBuffer:dst offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(width / block, count, 1)
        threadsPerThreadgroup:MTLSizeMake(block / 4u, 1, 1)];
}

static bool q35_encode_q2_swiglu_nax(const Q35Pipelines *p, id<MTLComputeCommandEncoder> enc,
                                     const Projection *gate, const Projection *up,
                                     id<MTLBuffer> x_h_buf, id<MTLBuffer> y_buf, size_t count) {
    id<MTLBuffer> wbg = nil, wbu = nil;
    size_t wg_off = 0, sg_off = 0, bg_off = 0;
    size_t wu_off = 0, su_off = 0, bu_off = 0;
    if (!m5_bind_proj_direct(gate, &wbg, &wg_off, &sg_off, &bg_off) ||
        !m5_bind_proj_direct(up, &wbu, &wu_off, &su_off, &bu_off)) return false;
    Q35ProjShape ps = {gate->layout.cols, (uint32_t)gate->rows, (uint32_t)count, gate->layout.format};
    [enc setComputePipelineState:p->q2_swiglu_nax];
    [enc setBuffer:x_h_buf offset:0 atIndex:0];
    [enc setBuffer:wbg offset:wg_off atIndex:1];
    [enc setBuffer:wbg offset:sg_off atIndex:2];
    [enc setBuffer:wbg offset:bg_off atIndex:3];
    [enc setBuffer:wbu offset:wu_off atIndex:4];
    [enc setBuffer:wbu offset:su_off atIndex:5];
    [enc setBuffer:wbu offset:bu_off atIndex:6];
    [enc setBuffer:y_buf offset:0 atIndex:7];
    [enc setBytes:&ps length:sizeof(ps) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((gate->rows + 63u) / 64u, (count + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

static void q35_encode_add_norm(const Q35Pipelines *p, id<MTLComputeCommandEncoder> enc,
                                id<MTLBuffer> x_buf, size_t x_off,
                                id<MTLBuffer> resid_buf, size_t resid_off,
                                id<MTLBuffer> aux_buf, uint32_t w_off,
                                id<MTLBuffer> signs_buf, uint32_t sign_off,
                                id<MTLBuffer> h_out, id<MTLBuffer> h_rot,
                                id<MTLBuffer> invalid_buf,
                                uint32_t width, uint32_t count, uint32_t block,
                                bool do_add, bool fused_hadamard_1,
                                float eps, float offset) {
    Q35NormShape ns = {width, count, w_off, sign_off,
                       (do_add ? 1u : 0u) | (fused_hadamard_1 ? 2u : 0u), 0u, eps, offset};
    if (fused_hadamard_1) {
        id<MTLComputePipelineState> pso = (block == 512u) ? p->add_norm_hadamard_512
                                        : (block == 2048u) ? p->add_norm_hadamard_2048
                                        : p->add_norm_hadamard_1024;
        [enc setComputePipelineState:pso];
        [enc setBytes:&ns length:sizeof(ns) atIndex:0];
        [enc setBuffer:x_buf offset:x_off atIndex:1];
        [enc setBuffer:resid_buf offset:resid_off atIndex:2];
        [enc setBuffer:aux_buf offset:0 atIndex:3];
        [enc setBuffer:signs_buf offset:0 atIndex:4];
        [enc setBuffer:h_out offset:0 atIndex:5];
        [enc setBuffer:h_rot offset:0 atIndex:6];
        [enc setBuffer:invalid_buf offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(block / 4u, 1, 1)];
    } else {
        [enc setComputePipelineState:p->add_rms_norm];
        [enc setBytes:&ns length:sizeof(ns) atIndex:0];
        [enc setBuffer:x_buf offset:x_off atIndex:1];
        [enc setBuffer:resid_buf offset:resid_off atIndex:2];
        [enc setBuffer:aux_buf offset:0 atIndex:3];
        [enc setBuffer:h_out offset:0 atIndex:4];
        [enc setBuffer:invalid_buf offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static bool q35_encode_q2(const Q35Pipelines *p, id<MTLComputeCommandEncoder> enc,
                          const Projection *job, id<MTLBuffer> x_buf, size_t x_off,
                          id<MTLBuffer> x_h_buf, bool use_nax,
                          id<MTLBuffer> y_buf, size_t y_off, size_t count) {
    if (job->layout.quant_fmt != 0u) {
        if (!job->packed || !p->linear) return false;
        uint32_t qfmt = job->layout.quant_fmt - 1u;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)job->packed;
        uint32_t x_f16 = (use_nax && x_h_buf) ? 1u : 0u;
        id<MTLBuffer> xb = x_f16 ? x_h_buf : x_buf;
        size_t xo = x_f16 ? 0u : x_off;
        size_t need = quant_work_bytes_needed((uint32_t)count, (uint32_t)job->rows, job->layout.cols);
        id<MTLBuffer> work = quant_ensure_scratch(p->linear, need);
        return encode_quant_matmul(p->linear, enc, qfmt, x_f16, 0u,
                                   xb, xo, wb, job->packed_offset,
                                   y_buf, y_off,
                                   job->layout.cols, (uint32_t)job->rows, (uint32_t)count,
                                   job->layout.tensor_scale,
                                   work, 0, work ? work.length : 0, 0u);
    }
    id<MTLBuffer> wb = nil;
    size_t w_off = 0, s_off = 0, b_off = 0;
    if (!m5_bind_proj_direct(job, &wb, &w_off, &s_off, &b_off)) return false;
    Q35ProjShape ps = {job->layout.cols, (uint32_t)job->rows, (uint32_t)count, job->layout.format};
    if (use_nax && p->q2_nax && x_h_buf && (job->layout.cols % 128u) == 0u) {
        [enc setComputePipelineState:p->q2_nax];
        [enc setBuffer:x_h_buf offset:0 atIndex:0];
        [enc setBuffer:wb offset:w_off atIndex:1];
        [enc setBuffer:wb offset:s_off atIndex:2];
        [enc setBuffer:wb offset:b_off atIndex:3];
        [enc setBuffer:y_buf offset:y_off atIndex:4];
        [enc setBytes:&ps length:sizeof(ps) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((job->rows + 63u) / 64u, (count + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }
    [enc setBuffer:x_buf offset:x_off atIndex:0];
    [enc setBuffer:wb offset:w_off atIndex:1];
    [enc setBuffer:wb offset:s_off atIndex:2];
    [enc setBuffer:wb offset:b_off atIndex:3];
    [enc setBuffer:y_buf offset:y_off atIndex:4];
    [enc setBytes:&ps length:sizeof(ps) atIndex:5];
    for (size_t done = 0; done < count;) {
        size_t left = count - done;
        size_t tile = MIN(left, (size_t)4);
        size_t groups = left / tile;
        if (done) {
            [enc setBufferOffset:x_off + done * job->layout.cols * sizeof(float) atIndex:0];
            [enc setBufferOffset:y_off + done * job->rows * sizeof(float) atIndex:4];
        }
        id<MTLComputePipelineState> pso = p->q2_quads[tile - 1];
        [enc setComputePipelineState:pso];
        size_t threads = pso.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
        [enc dispatchThreads:MTLSizeMake((size_t)(job->rows / 4) * SimdWidth, groups, 1)
       threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        done += groups * tile;
    }
    return true;
}

static bool q35_encode_q2_swiglu(const Q35Pipelines *p, id<MTLComputeCommandEncoder> enc,
                                 const Projection *gate, const Projection *up,
                                 id<MTLBuffer> x_buf, id<MTLBuffer> y_buf, size_t count) {
    id<MTLBuffer> wbg = nil, wbu = nil;
    size_t wg_off = 0, sg_off = 0, bg_off = 0;
    size_t wu_off = 0, su_off = 0, bu_off = 0;
    if (!m5_bind_proj_direct(gate, &wbg, &wg_off, &sg_off, &bg_off) ||
        !m5_bind_proj_direct(up, &wbu, &wu_off, &su_off, &bu_off)) return false;
    Q35ProjShape ps = {gate->layout.cols, (uint32_t)gate->rows, (uint32_t)count, gate->layout.format};
    [enc setBuffer:x_buf offset:0 atIndex:0];
    [enc setBuffer:wbg offset:wg_off atIndex:1];
    [enc setBuffer:wbg offset:sg_off atIndex:2];
    [enc setBuffer:wbg offset:bg_off atIndex:3];
    [enc setBuffer:wbu offset:wu_off atIndex:4];
    [enc setBuffer:wbu offset:su_off atIndex:5];
    [enc setBuffer:wbu offset:bu_off atIndex:6];
    [enc setBuffer:y_buf offset:0 atIndex:7];
    [enc setBytes:&ps length:sizeof(ps) atIndex:8];
    for (size_t done = 0; done < count;) {
        size_t left = count - done;
        size_t tile = MIN(left, (size_t)4);
        size_t groups = left / tile;
        if (done) {
            [enc setBufferOffset:done * gate->layout.cols * sizeof(float) atIndex:0];
            [enc setBufferOffset:done * gate->rows * sizeof(float) atIndex:7];
        }
        id<MTLComputePipelineState> pso = p->q2_swiglu[tile - 1];
        [enc setComputePipelineState:pso];
        size_t threads = pso.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
        [enc dispatchThreads:MTLSizeMake((size_t)(gate->rows / 2) * SimdWidth, groups, 1)
       threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        done += groups * tile;
    }
    return true;
}

static bool q35_encode_gate(const Q35Pipelines *p, id<MTLComputeCommandEncoder> enc,
                             const Projection *job, id<MTLBuffer> x_buf, id<MTLBuffer> y_buf,
                             size_t count) {
    // Small native affine gates use FP32 input even for batched prefill.
    // The half scratch may hold a rotated vector, so never select NAX here.
    if (job->layout.bits == 2u) {
        if (job->layout.group != 128u || job->rows % 4u || job->layout.cols % 1024u)
            return false;
        return q35_encode_q2(p, enc, job, x_buf, 0, nil, false, y_buf, 0, count);
    }
    id<MTLBuffer> wb = nil;
    size_t w_off = 0, s_off = 0, b_off = 0;
    if (!m5_bind_proj_direct(job, &wb, &w_off, &s_off, &b_off)) return false;
    Q35ProjShape ps = {job->layout.cols, (uint32_t)job->rows, (uint32_t)count, job->layout.format};
    [enc setBuffer:x_buf offset:0 atIndex:0];
    [enc setBuffer:wb offset:w_off atIndex:1];
    [enc setBuffer:y_buf offset:0 atIndex:2];
    [enc setBytes:&ps length:sizeof(ps) atIndex:3];
    for (size_t done = 0; done < count;) {
        size_t left = count - done;
        size_t tile = MIN(left, (size_t)8);
        size_t groups = left / tile;
        if (done) {
            [enc setBufferOffset:done * job->layout.cols * sizeof(float) atIndex:0];
            [enc setBufferOffset:done * job->rows * sizeof(float) atIndex:2];
        }
        [enc setComputePipelineState:p->dense_k4[tile - 1]];
        [enc dispatchThreadgroups:MTLSizeMake(job->rows, groups, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        done += groups * tile;
    }
    return true;
}

static void q35_cast_half(const Q35Pipelines *p, id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> src, id<MTLBuffer> dst, size_t elems) {
    uint32_t n4 = (uint32_t)(elems >> 2);
    [enc setComputePipelineState:p->f32_to_half];
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n4, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)n4), 1, 1)];
}

// Execute all Qwen3.5 layers (1..256 tokens) + final norm + optional greedy lm_head
// inside ONE single Metal 4 command buffer and ONE wait!
bool emlx_qwen35_forward(void *handle,
                         const Q35RunConfig *cfg,
                         const Q35LayerDesc *layers,
                         size_t layer_count,
                         const float *x_in,
                         size_t count,
                         float *last_hidden_out,
                         uint32_t *greedy_token_out,
                         char *error,
                         size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        EmlxQ35State *st = q35_ensure_pipelines(linear, error, capacity);
        if (!st) return false;
        if (!count || count > 512 || !layer_count || layer_count > 128) {
            report(error, capacity, @"Invalid Qwen3.5 dispatch bounds");
            return false;
        }
        if (!q35_ensure_arena(linear, st, cfg, count, error, capacity)) return false;

        const Q35Pipelines *p = &st->p;
        EmlxQ35Arena *a = st->arena;
        size_t hidden = cfg->hidden;
        size_t inter = cfg->inter;
        size_t gdn_v = (size_t)cfg->linear_nv * cfg->linear_dv;
        size_t gqa_q = (size_t)2 * cfg->nq * cfg->head_dim;
        size_t gqa_kv = (size_t)cfg->nk * cfg->head_dim;
        size_t gqa_o = (size_t)cfg->nq * cfg->head_dim;
        bool use_prism = (cfg->signs_buf != NULL);
        id<MTLBuffer> signsBuf = use_prism ? (__bridge id<MTLBuffer>)cfg->signs_buf : nil;
        bool use_nax = (p->q2_nax != nil && count >= 16);
        bool fused_norm_h1 = (count == 1 && use_prism);
        size_t x_bytes = count * hidden * sizeof(float);

        memcpy(a->x_stage.contents, x_in, x_bytes);
        *(uint32_t *)a->invalid_buf.contents = 0u;
        bool has_mrope = (cfg->mrope_pos != NULL);
        MropeParams mp = {cfg->mrope_axis_lo, cfg->mrope_axis_hi};
        if (has_mrope) {
            size_t mbytes = count * 3u * sizeof(uint32_t);
            if (!a->mrope_buf || a->mrope_buf.length < mbytes) {
                if (a->mrope_buf) mtl4_untrack_buffer(a->mrope_buf);
                a->mrope_buf = [linear->queue.device newBufferWithLength:MAX(mbytes, (size_t)256u)
                                                                options:MTLResourceStorageModeShared];
                if (!a->mrope_buf) {
                    report(error, capacity, @"Out of GPU memory allocating Qwen3.5 MRoPE buffer");
                    return false;
                }
            }
            memcpy(a->mrope_buf.contents, cfg->mrope_pos, mbytes);
        }

        id<MTLBuffer> memories[128] = {nil};
        bool use_mtl4 = false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        EmlxMtl4State *m4 = nil;
        if (@available(macOS 26.0, *)) {
            m4 = (EmlxMtl4State *)linear->mtl4;
            if (m4) use_mtl4 = true;
        }
#endif
        id<MTLCommandBuffer> command = use_mtl4 ? nil : sync_command_buffer(linear->queue);
        if (!use_mtl4 && !command) {
            report(error, capacity, @"Could not create Qwen3.5 command buffer");
            return false;
        }
        id<MTLComputeCommandEncoder> encoder = nil;

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                m4->u_cursor = 0;
                m4->overflow = false;
                id<MTL4ComputeCommandEncoder> enc4 = mtl4_begin_cb(m4, 0);
                if (!enc4) {
                    report(error, capacity, @"Could not create Metal 4 Qwen3.5 encoder");
                    return false;
                }
                (void)mtl4_ensure_resident(m4, a->x_stage);
                (void)mtl4_ensure_resident(m4, a->x_buf);
                [enc4 copyFromBuffer:a->x_stage sourceOffset:0 toBuffer:a->x_buf destinationOffset:0 size:x_bytes];
                bool did_blit = true;
                for (size_t l = 0; l < layer_count; ++l) {
                    id<MTLBuffer> old = (__bridge id<MTLBuffer>)*layers[l].state_buf;
                    AttentionShape as = layers[l].is_linear
                        ? (AttentionShape){cfg->linear_nk, cfg->linear_nv, cfg->linear_dk, cfg->linear_dv,
                                           cfg->conv_kernel, cfg->linear_sigmoid_gate, 0u, 0u,
                                           cfg->eps, 1.0f, 0.0f, 0}
                        : (AttentionShape){cfg->nk, cfg->nq, cfg->head_dim, cfg->head_dim,
                                           0u, cfg->kv_fp16 ? 2u : 1u, cfg->rotary,
                                           (uint32_t)(cfg->base_pos + count - 1u),
                                           cfg->eps, cfg->rope_theta, cfg->norm_offset, cfg->rope_delta};
                    memories[l] = attention_memory_mtl4(linear, m4, enc4, &did_blit, old, as);
                    if (!memories[l]) {
                        [enc4 endEncoding];
                        report(error, capacity, @"Could not allocate Qwen3.5 private attention state");
                        return false;
                    }
                }
                if (did_blit) {
                    [enc4 barrierAfterEncoderStages:MTLStageBlit
                                beforeEncoderStages:MTLStageDispatch
                                  visibilityOptions:MTL4VisibilityOptionDevice];
                }
                encoder = (id<MTLComputeCommandEncoder>)(id)m4->enc_adapter;
            }
        } else
#endif
        {
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            if (!blit) {
                report(error, capacity, @"Could not create Qwen3.5 blit encoder");
                return false;
            }
            [blit copyFromBuffer:a->x_stage sourceOffset:0 toBuffer:a->x_buf destinationOffset:0 size:x_bytes];
            for (size_t l = 0; l < layer_count; ++l) {
                id<MTLBuffer> old = (__bridge id<MTLBuffer>)*layers[l].state_buf;
                AttentionShape as = layers[l].is_linear
                    ? (AttentionShape){cfg->linear_nk, cfg->linear_nv, cfg->linear_dk, cfg->linear_dv,
                                       cfg->conv_kernel, cfg->linear_sigmoid_gate, 0u, 0u,
                                       cfg->eps, 1.0f, 0.0f, 0}
                    : (AttentionShape){cfg->nk, cfg->nq, cfg->head_dim, cfg->head_dim,
                                       0u, cfg->kv_fp16 ? 2u : 1u, cfg->rotary,
                                       (uint32_t)(cfg->base_pos + count - 1u),
                                       cfg->eps, cfg->rope_theta, cfg->norm_offset, cfg->rope_delta};
                memories[l] = attention_memory_batched(linear, command, &blit, old, as);
                if (!memories[l]) {
                    if (blit) [blit endEncoding];
                    report(error, capacity, @"Could not allocate Qwen3.5 private attention state");
                    return false;
                }
            }
            [blit endEncoding];
            encoder = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!encoder) {
                report(error, capacity, @"Could not create Qwen3.5 compute encoder");
                return false;
            }
        }

        uint32_t next_qk_slots[128] = {0};
        for (size_t l = 0; l < layer_count; ++l) {
            const Q35LayerDesc *L = &layers[l];
            id<MTLBuffer> auxBuf = (__bridge id<MTLBuffer>)L->aux_buf;
            uint32_t cur_qk = L->qk_slot ? *L->qk_slot : 0u;

            // 1. Fused (if l > 0: x += prev_mlp_out) + RMSNorm(x, input_layernorm) (+ Hadamard for M=1)
            q35_encode_add_norm(p, encoder, a->x_buf, 0, a->attn_out, 0, auxBuf, L->input_norm_off,
                                signsBuf, cfg->sign_off_hidden, a->h_buf, a->h_rot, a->invalid_buf,
                                (uint32_t)hidden, (uint32_t)count, cfg->hadamard_block,
                                l > 0, fused_norm_h1, cfg->eps, cfg->norm_offset);
            id<MTLBuffer> proj_in = a->h_buf;
            if (fused_norm_h1) {
                proj_in = a->h_rot;
                q35_barrier2(encoder, a->h_buf, a->h_rot);
            } else {
                q35_barrier(encoder, a->h_buf);
                if (use_prism && use_nax) {
                    q35_encode_hadamard(p, encoder, a->h_buf, signsBuf, a->x_h,
                                        (uint32_t)hidden, (uint32_t)count,
                                        cfg->hadamard_block, cfg->sign_off_hidden, true);
                    q35_barrier(encoder, a->x_h);
                } else {
                    if (use_prism) {
                        q35_encode_hadamard(p, encoder, a->h_buf, signsBuf, a->h_rot,
                                            (uint32_t)hidden, (uint32_t)count,
                                            cfg->hadamard_block, cfg->sign_off_hidden, false);
                        proj_in = a->h_rot;
                        q35_barrier(encoder, a->h_rot);
                    }
                    if (use_nax) {
                        q35_cast_half(p, encoder, proj_in, a->x_h, count * hidden);
                        q35_barrier(encoder, a->x_h);
                    }
                }
            }

            if (L->is_linear) {
                // 2a. GatedDeltaNet projections concurrently!
                if (!q35_encode_q2(p, encoder, &L->p0, proj_in, 0, a->x_h, use_nax, a->qkv, 0, count) ||
                    !q35_encode_q2(p, encoder, &L->p1, proj_in, 0, a->x_h, use_nax, a->z_or_out, 0, count) ||
                    !q35_encode_gate(p, encoder, &L->p2, a->h_buf, a->b_buf, count) ||
                    !q35_encode_gate(p, encoder, &L->p3, a->h_buf, a->a_buf, count)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Qwen3.5 linear_attn projections must be packed");
                    return false;
                }
                q35_barrier_all(encoder, a);

                // 2b. GatedDeltaNet recurrence (single-token fused delta_all_head_1, or 1,536-SIMD prefill!)
                AttentionShape as = {cfg->linear_nk, cfg->linear_nv, cfg->linear_dk, cfg->linear_dv,
                                     cfg->conv_kernel, cfg->linear_sigmoid_gate, 0u, 0u,
                                     cfg->eps, 1.0f, 0.0f, 0};
                if (count == 1 && cfg->conv_kernel == 4 && cfg->linear_dk == 128 && cfg->linear_dv == 128 &&
                    linear->pipelines[DeltaAllHead1].maxTotalThreadsPerThreadgroup >= 512) {
                    uint32_t qk_next = cur_qk ^ 1u;
                    Q35AttnWindow win = {1u, 0u, 0u, 0u, cur_qk, qk_next};
                    [encoder setComputePipelineState:linear->pipelines[DeltaAllHead1]];
                    [encoder setBytes:&as length:sizeof(as) atIndex:0];
                    [encoder setBuffer:memories[l] offset:0 atIndex:1];
                    [encoder setBuffer:auxBuf offset:L->attn_weights_off * sizeof(float) atIndex:2];
                    [encoder setBuffer:a->qkv offset:0 atIndex:3];
                    [encoder setBuffer:a->z_or_out offset:0 atIndex:4];
                    [encoder setBuffer:a->b_buf offset:0 atIndex:5];
                    [encoder setBuffer:a->a_buf offset:0 atIndex:6];
                    [encoder setBuffer:a->z_rot offset:0 atIndex:7];
                    [encoder setBuffer:a->stop_zero offset:0 atIndex:9];
                    [encoder setBytes:&win length:sizeof(win) atIndex:10];
                    [encoder setBuffer:a->invalid_buf offset:0 atIndex:11];
                    [encoder setBuffer:memories[l] offset:0 atIndex:12];
                    [encoder setBuffer:a->stop_zero offset:0 atIndex:13];
                    [encoder dispatchThreadgroups:MTLSizeMake(cfg->linear_nv, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    cur_qk = qk_next;
                    q35_barrier2(encoder, memories[l], a->z_rot);
                } else {
                    uint32_t channels = 2u * cfg->linear_nk * cfg->linear_dk + cfg->linear_nv * cfg->linear_dv;
                    uint32_t win3[4] = {(uint32_t)count, cur_qk, cur_qk, 0u};
                    [encoder setComputePipelineState:p->prefill_delta_conv];
                    [encoder setBytes:&as length:sizeof(as) atIndex:0];
                    [encoder setBuffer:memories[l] offset:0 atIndex:1];
                    [encoder setBuffer:auxBuf offset:L->attn_weights_off * sizeof(float) atIndex:2];
                    [encoder setBuffer:a->qkv offset:0 atIndex:3];
                    [encoder setBytes:win3 length:sizeof(win3) atIndex:4];
                    [encoder setBuffer:a->invalid_buf offset:0 atIndex:5];
                    [encoder dispatchThreads:MTLSizeMake(channels, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)channels), 1, 1)];
                    q35_barrier2(encoder, memories[l], a->qkv);

                    [encoder setComputePipelineState:p->prefill_delta_prepare];
                    [encoder setBytes:&as length:sizeof(as) atIndex:0];
                    [encoder setBuffer:auxBuf offset:L->attn_weights_off * sizeof(float) atIndex:1];
                    [encoder setBuffer:a->qkv offset:0 atIndex:2];
                    [encoder setBuffer:a->b_buf offset:0 atIndex:3];
                    [encoder setBuffer:a->a_buf offset:0 atIndex:4];
                    [encoder setBuffer:a->invalid_buf offset:0 atIndex:5];
                    [encoder dispatchThreadgroups:MTLSizeMake((size_t)2 * cfg->linear_nk + cfg->linear_nv, count, 1)
                            threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                    q35_barrier_all(encoder, a);

                    uint32_t span_u32 = (uint32_t)count;
                    size_t upd_groups = (cfg->linear_dk == 128u && (cfg->linear_dv & 3u) == 0u)
                        ? ((size_t)cfg->linear_nv * (cfg->linear_dv / 4u))
                        : ((size_t)cfg->linear_nv * cfg->linear_dv);
                    [encoder setComputePipelineState:p->prefill_delta_update];
                    [encoder setBytes:&as length:sizeof(as) atIndex:0];
                    [encoder setBuffer:memories[l] offset:0 atIndex:1];
                    [encoder setBuffer:a->qkv offset:0 atIndex:2];
                    [encoder setBuffer:a->b_buf offset:0 atIndex:3];
                    [encoder setBuffer:a->a_buf offset:0 atIndex:4];
                    [encoder setBytes:&span_u32 length:sizeof(span_u32) atIndex:5];
                    [encoder dispatchThreadgroups:MTLSizeMake(upd_groups, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                    q35_barrier2(encoder, memories[l], a->qkv);

                    [encoder setComputePipelineState:p->prefill_delta_gate];
                    [encoder setBytes:&as length:sizeof(as) atIndex:0];
                    [encoder setBuffer:auxBuf offset:L->attn_weights_off * sizeof(float) atIndex:1];
                    [encoder setBuffer:a->qkv offset:0 atIndex:2];
                    [encoder setBuffer:a->z_or_out offset:0 atIndex:3];
                    [encoder setBuffer:a->z_rot offset:0 atIndex:4];
                    [encoder setBuffer:a->invalid_buf offset:0 atIndex:5];
                    [encoder dispatchThreadgroups:MTLSizeMake(cfg->linear_nv, count, 1)
                            threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                    q35_barrier(encoder, a->z_rot);
                }
                next_qk_slots[l] = cur_qk;

                // 2c. Optional Prism Hadamard (fused -> half for NAX!) -> out_proj
                id<MTLBuffer> out_in = a->z_rot;
                if (use_prism && use_nax) {
                    q35_encode_hadamard(p, encoder, a->z_rot, signsBuf, a->x_h,
                                        (uint32_t)gdn_v, (uint32_t)count,
                                        cfg->hadamard_block, cfg->sign_off_attn, true);
                    q35_barrier(encoder, a->x_h);
                } else {
                    if (use_prism) {
                        q35_encode_hadamard(p, encoder, a->z_rot, signsBuf, a->z_or_out,
                                            (uint32_t)gdn_v, (uint32_t)count,
                                            cfg->hadamard_block, cfg->sign_off_attn, false);
                        out_in = a->z_or_out;
                        q35_barrier(encoder, a->z_or_out);
                    }
                    if (use_nax) {
                        q35_cast_half(p, encoder, out_in, a->x_h, count * gdn_v);
                        q35_barrier(encoder, a->x_h);
                    }
                }
                if (!q35_encode_q2(p, encoder, &L->p4, out_in, 0, a->x_h, use_nax, a->attn_out, 0, count)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Qwen3.5 linear_attn.out_proj must be packed");
                    return false;
                }
            } else {
                // 2a. Full GQA q_proj, k_proj, v_proj concurrently!
                if (!q35_encode_q2(p, encoder, &L->p0, proj_in, 0, a->x_h, use_nax, a->qkv, 0, count) ||
                    !q35_encode_q2(p, encoder, &L->p1, proj_in, 0, a->x_h, use_nax, a->k_buf, 0, count) ||
                    !q35_encode_q2(p, encoder, &L->p2, proj_in, 0, a->x_h, use_nax, a->v_buf, 0, count)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Qwen3.5 self_attn q/k/v_proj must be packed");
                    return false;
                }
                q35_barrier_all(encoder, a);

                // 2b. GQA prepare + NAX FlashAttention (prefill) or FlashAttention (decode)
                if (use_nax && cfg->kv_fp16 && p->prefill_gqa_flash_nax &&
                    cfg->head_dim % 64u == 0u && cfg->head_dim <= 256u) {
                    uint32_t q_grp = 1u;
                    size_t padded_rows = ((count + 63u) / 64u) * 64u;
                    PrefillGqaParams gp = {
                        cfg->nk, cfg->nq, cfg->head_dim, (uint32_t)count, cfg->base_pos,
                        2u, cfg->rotary, q_grp, cfg->eps, cfg->rope_theta, cfg->norm_offset, cfg->rope_delta
                    };
                    [encoder setComputePipelineState:has_mrope ? p->prefill_gqa_prepare_mrope : p->prefill_gqa_prepare];
                    [encoder setBytes:&gp length:sizeof(gp) atIndex:0];
                    [encoder setBuffer:memories[l] offset:0 atIndex:1];
                    [encoder setBuffer:auxBuf offset:L->attn_weights_off * sizeof(float) atIndex:2];
                    [encoder setBuffer:a->qkv offset:0 atIndex:3];
                    [encoder setBuffer:a->k_buf offset:0 atIndex:4];
                    [encoder setBuffer:a->v_buf offset:0 atIndex:5];
                    [encoder setBuffer:a->invalid_buf offset:0 atIndex:6];
                    [encoder setBuffer:memories[l] offset:0 atIndex:7];
                    [encoder setBuffer:a->gqa_q_h offset:0 atIndex:8];
                    if (has_mrope) {
                        [encoder setBuffer:a->mrope_buf offset:0 atIndex:9];
                        [encoder setBytes:&mp length:sizeof(mp) atIndex:10];
                    }
                    [encoder dispatchThreadgroups:MTLSizeMake((size_t)cfg->nq + cfg->nk, padded_rows, 1)
                            threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                    q35_barrier2(encoder, memories[l], a->gqa_q_h);

                    [encoder setComputePipelineState:p->prefill_gqa_flash_nax];
                    [encoder setBytes:&gp length:sizeof(gp) atIndex:0];
                    [encoder setBuffer:memories[l] offset:0 atIndex:1];
                    [encoder setBuffer:a->gqa_q_h offset:0 atIndex:2];
                    [encoder setBuffer:a->qkv offset:0 atIndex:3];
                    [encoder setBuffer:a->z_rot offset:0 atIndex:4];
                    [encoder dispatchThreadgroups:MTLSizeMake(cfg->nq, (count + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    q35_barrier(encoder, a->z_rot);
                } else {
                    for (size_t t0 = 0; t0 < count; t0 += 16u) {
                        size_t span = MIN((size_t)16u, count - t0);
                        AttentionShape as = {cfg->nk, cfg->nq, cfg->head_dim, cfg->head_dim,
                                             0u, cfg->kv_fp16 ? 2u : 1u, cfg->rotary,
                                             (uint32_t)(cfg->base_pos + t0),
                                             cfg->eps, cfg->rope_theta, cfg->norm_offset, cfg->rope_delta};
                        Q35AttnWindow win = {(uint32_t)span, 0u, 0u, 0u, 0u, 0u};
                        [encoder setComputePipelineState:linear->pipelines[has_mrope ? GqaPrepareMrope : GqaPrepare]];
                        [encoder setBytes:&as length:sizeof(as) atIndex:0];
                        [encoder setBuffer:memories[l] offset:0 atIndex:1];
                        [encoder setBuffer:auxBuf offset:L->attn_weights_off * sizeof(float) atIndex:2];
                        [encoder setBuffer:a->qkv offset:t0 * gqa_q * sizeof(float) atIndex:3];
                        [encoder setBuffer:a->k_buf offset:t0 * gqa_kv * sizeof(float) atIndex:4];
                        [encoder setBuffer:a->v_buf offset:t0 * gqa_kv * sizeof(float) atIndex:5];
                        [encoder setBuffer:a->stop_zero offset:0 atIndex:9];
                        [encoder setBytes:&win length:sizeof(win) atIndex:10];
                        [encoder setBuffer:a->invalid_buf offset:0 atIndex:11];
                        if (has_mrope) {
                            [encoder setBuffer:a->mrope_buf offset:t0 * 3u * sizeof(uint32_t) atIndex:12];
                            [encoder setBytes:&mp length:sizeof(mp) atIndex:13];
                        }
                        [encoder dispatchThreadgroups:MTLSizeMake((size_t)cfg->nq + cfg->nk, span, 1)
                                threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                    }
                    q35_barrier2(encoder, memories[l], a->qkv);

                    AttentionShape as = {cfg->nk, cfg->nq, cfg->head_dim, cfg->head_dim,
                                         0u, cfg->kv_fp16 ? 2u : 1u, cfg->rotary,
                                         cfg->base_pos,
                                         cfg->eps, cfg->rope_theta, cfg->norm_offset, cfg->rope_delta};
                    [encoder setComputePipelineState:linear->pipelines[GqaFlash]];
                    [encoder setBytes:&as length:sizeof(as) atIndex:0];
                    [encoder setBuffer:memories[l] offset:0 atIndex:1];
                    [encoder setBuffer:a->qkv offset:0 atIndex:3];
                    [encoder setBuffer:a->z_rot offset:0 atIndex:7];
                    [encoder setBuffer:a->stop_zero offset:0 atIndex:9];
                    [encoder dispatchThreadgroups:MTLSizeMake(cfg->nq, count, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    q35_barrier(encoder, a->z_rot);
                }

                // 2c. Optional Prism Hadamard (fused -> half for NAX!) -> o_proj
                id<MTLBuffer> out_in = a->z_rot;
                if (use_prism && use_nax) {
                    q35_encode_hadamard(p, encoder, a->z_rot, signsBuf, a->x_h,
                                        (uint32_t)gqa_o, (uint32_t)count,
                                        cfg->hadamard_block, cfg->sign_off_attn, true);
                    q35_barrier(encoder, a->x_h);
                } else {
                    if (use_prism) {
                        q35_encode_hadamard(p, encoder, a->z_rot, signsBuf, a->z_or_out,
                                            (uint32_t)gqa_o, (uint32_t)count,
                                            cfg->hadamard_block, cfg->sign_off_attn, false);
                        out_in = a->z_or_out;
                        q35_barrier(encoder, a->z_or_out);
                    }
                    if (use_nax) {
                        q35_cast_half(p, encoder, out_in, a->x_h, count * gqa_o);
                        q35_barrier(encoder, a->x_h);
                    }
                }
                if (!q35_encode_q2(p, encoder, &L->p3, out_in, 0, a->x_h, use_nax, a->attn_out, 0, count)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Qwen3.5 self_attn.o_proj must be packed");
                    return false;
                }
            }
            q35_barrier(encoder, a->attn_out);

            // 3+4. Fused (x += attn_out) + RMSNorm(x, post_attention_layernorm) (+ Hadamard for M=1)
            q35_encode_add_norm(p, encoder, a->x_buf, 0, a->attn_out, 0, auxBuf, L->post_norm_off,
                                signsBuf, cfg->sign_off_hidden, a->h_buf, a->h_rot, a->invalid_buf,
                                (uint32_t)hidden, (uint32_t)count, cfg->hadamard_block,
                                true, fused_norm_h1, cfg->eps, cfg->norm_offset);
            id<MTLBuffer> mlp_in = a->h_buf;
            if (fused_norm_h1) {
                mlp_in = a->h_rot;
                q35_barrier(encoder, a->h_rot);
            } else {
                q35_barrier(encoder, a->h_buf);
                if (use_prism && use_nax) {
                    q35_encode_hadamard(p, encoder, a->h_buf, signsBuf, a->x_h,
                                        (uint32_t)hidden, (uint32_t)count,
                                        cfg->hadamard_block, cfg->sign_off_hidden, true);
                    q35_barrier(encoder, a->x_h);
                } else {
                    if (use_prism) {
                        q35_encode_hadamard(p, encoder, a->h_buf, signsBuf, a->h_rot,
                                            (uint32_t)hidden, (uint32_t)count,
                                            cfg->hadamard_block, cfg->sign_off_hidden, false);
                        mlp_in = a->h_rot;
                        q35_barrier(encoder, a->h_rot);
                    }
                    if (use_nax) {
                        q35_cast_half(p, encoder, mlp_in, a->x_h, count * hidden);
                        q35_barrier(encoder, a->x_h);
                    }
                }
            }

            // 5. Dense SwiGLU MLP: fused NAX gate+up+SiLU (prefill) or fused SIMT gate+up+SiLU (decode)
            bool quant_mlp = (L->gate_proj.layout.quant_fmt != 0u || L->up_proj.layout.quant_fmt != 0u);
            if (use_nax && p->q2_swiglu_nax && !quant_mlp) {
                if (!q35_encode_q2_swiglu_nax(p, encoder, &L->gate_proj, &L->up_proj, a->x_h, a->mlp_g, count)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Qwen3.5 mlp gate/up must be packed");
                    return false;
                }
                q35_barrier(encoder, a->mlp_g);
            } else if (use_nax || quant_mlp) {
                if (!q35_encode_q2(p, encoder, &L->gate_proj, mlp_in, 0, a->x_h, use_nax, a->mlp_g, 0, count) ||
                    !q35_encode_q2(p, encoder, &L->up_proj, mlp_in, 0, a->x_h, use_nax, a->mlp_u, 0, count)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Qwen3.5 mlp gate/up must be packed");
                    return false;
                }
                q35_barrier2(encoder, a->mlp_g, a->mlp_u);
                uint32_t n4 = (uint32_t)((count * inter) >> 2);
                [encoder setComputePipelineState:p->swiglu_vec];
                [encoder setBuffer:a->mlp_g offset:0 atIndex:0];
                [encoder setBuffer:a->mlp_u offset:0 atIndex:1];
                [encoder setBytes:&n4 length:sizeof(n4) atIndex:2];
                [encoder dispatchThreads:MTLSizeMake(n4, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(MIN((size_t)256, (size_t)n4), 1, 1)];
                q35_barrier(encoder, a->mlp_g);
            } else {
                if (!q35_encode_q2_swiglu(p, encoder, &L->gate_proj, &L->up_proj, mlp_in, a->mlp_g, count)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Qwen3.5 mlp gate/up must be packed");
                    return false;
                }
                q35_barrier(encoder, a->mlp_g);
            }

            id<MTLBuffer> down_in = a->mlp_g;
            if (use_prism && use_nax) {
                q35_encode_hadamard(p, encoder, a->mlp_g, signsBuf, a->x_h,
                                    (uint32_t)inter, (uint32_t)count,
                                    cfg->hadamard_block, cfg->sign_off_inter, true);
                q35_barrier(encoder, a->x_h);
            } else {
                if (use_prism) {
                    q35_encode_hadamard(p, encoder, a->mlp_g, signsBuf, a->mlp_u,
                                        (uint32_t)inter, (uint32_t)count,
                                        cfg->hadamard_block, cfg->sign_off_inter, false);
                    down_in = a->mlp_u;
                    q35_barrier(encoder, a->mlp_u);
                }
                if (use_nax) {
                    q35_cast_half(p, encoder, down_in, a->x_h, count * inter);
                    q35_barrier(encoder, a->x_h);
                }
            }
            if (!q35_encode_q2(p, encoder, &L->down_proj, down_in, 0, a->x_h, use_nax, a->attn_out, 0, count)) {
                [encoder endEncoding];
                report(error, capacity, @"Qwen3.5 mlp.down_proj must be packed");
                return false;
            }
            q35_barrier(encoder, a->attn_out);
            // Residual add (x += mlp_out) is fused into the next layer's input_layernorm (or final norm)!
        }

        // Fused (x[last] += last_mlp_out) + Final RMSNorm (+ Hadamard for greedy lm_head!)
        size_t vocab_tiles = (cfg->vocab + 511u) / 512u;
        if (last_hidden_out || cfg->do_greedy) {
            id<MTLBuffer> fnBuf = (__bridge id<MTLBuffer>)cfg->final_norm_buf;
            size_t last_off = (count - 1u) * hidden * sizeof(float);
            id<MTLBuffer> norm_dst = last_hidden_out ? a->x_stage : a->h_buf;
            bool final_fused_h = (cfg->do_greedy && use_prism);
            q35_encode_add_norm(p, encoder, a->x_buf, last_off, a->attn_out, last_off,
                                fnBuf, cfg->final_norm_off, signsBuf, cfg->sign_off_hidden,
                                norm_dst, a->h_rot, a->invalid_buf,
                                (uint32_t)hidden, 1u, cfg->hadamard_block,
                                true, final_fused_h, cfg->eps, cfg->norm_offset);
            if (cfg->do_greedy) {
                id<MTLBuffer> head_in = final_fused_h ? a->h_rot : norm_dst;
                q35_barrier(encoder, head_in);
                if (!q35_encode_q2(p, encoder, &cfg->lm_head, head_in, 0, nil, false, a->logits, 0, 1u)) {
                    [encoder endEncoding];
                    report(error, capacity, @"Qwen3.5 lm_head must be packed");
                    return false;
                }
                q35_barrier(encoder, a->logits);
                uint32_t vocab_u32 = cfg->vocab;
                [encoder setComputePipelineState:p->greedy_tiles];
                [encoder setBuffer:a->logits offset:0 atIndex:0];
                [encoder setBuffer:a->winners offset:0 atIndex:1];
                [encoder setBytes:&vocab_u32 length:sizeof(vocab_u32) atIndex:2];
                [encoder setBuffer:a->stop_zero offset:0 atIndex:3];
                [encoder dispatchThreadgroups:MTLSizeMake(vocab_tiles, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
            }
        }

        [encoder endEncoding];
        bool wait_ok = false;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                if (m4->overflow) {
                    report(error, capacity, @"Metal 4 uniform buffer overflow in Qwen3.5");
                    return false;
                }
                mtl4_commit_cb(m4, 0, nil);
                wait_ok = mtl4_signal_and_wait(m4, &linear->waits, error, capacity);
            }
        } else
#endif
        {
            wait_ok = complete(linear, command, error, capacity);
        }
        if (!wait_ok) return false;

        for (size_t l = 0; l < layer_count; ++l) {
            id<MTLBuffer> old = (__bridge id<MTLBuffer>)*layers[l].state_buf;
            if (memories[l] != old) {
                if (old) {
                    mtl4_untrack_buffer(old);
                    CFRelease(*layers[l].state_buf);
                }
                *layers[l].state_buf = (__bridge_retained void *)memories[l];
            }
            if (layers[l].is_linear && layers[l].qk_slot) {
                *layers[l].qk_slot = next_qk_slots[l];
            }
        }

        uint32_t inv_bits = *(const uint32_t *)a->invalid_buf.contents;
        if (inv_bits != 0u) {
            report(error, capacity, @"non-finite value in Qwen3.5 GPU pass");
            return false;
        }
        if (last_hidden_out) {
            memcpy(last_hidden_out, a->x_stage.contents, hidden * sizeof(float));
        }
        if (cfg->do_greedy && greedy_token_out) {
            typedef struct { uint32_t score, id; } Winner;
            const Winner *winners = (const Winner *)a->winners.contents;
            Winner best = {0u, cfg->vocab};
            for (size_t j = 0; j < vocab_tiles; ++j) {
                Winner w = winners[j];
                if (w.score > best.score) best = w;
            }
            if (best.score == UINT32_MAX || best.id >= cfg->vocab) {
                report(error, capacity, @"non-finite Qwen3.5 lm_head logit");
                return false;
            }
            *greedy_token_out = best.id;
        }
        return true;
    }
}
