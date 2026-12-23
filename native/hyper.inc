// Optional fixed Qwen4 envelope around one private attention span. No expert
// weights are bound here: the host selects them only after reading the gates.
typedef struct {
    float *residual, *inject, *logits, *shared;
    uint32_t failure;
} RoutedRow;

typedef struct {
    const Projection *down;
    const Projection *up;
    const float *norm;
    void *norm_buf;
    const Projection *lm_head;
    uint32_t *tokens;
    float *hidden;
    float eps;
    bool head_last_only;
    bool need_hidden;
    bool completed;
    bool head_completed;
} FinalTail;

typedef struct {
    size_t output, scores, inject, status;
    uint32_t k;
} PrevMoe;

static bool encode_final_tail(EmlxLinear *linear, id<MTLCommandBuffer> command,
                              id<MTLComputeCommandEncoder> *encoder_ref, ProfCtx *prof,
                              FinalTail *tail, const PrevMoe *prev_moe, size_t streams, size_t stop,
                              size_t count, size_t sequences,
                              size_t cursor, size_t cpu_limit, size_t limit,
                              size_t *out_mixed, size_t *out_winners, size_t *out_tiles,
                              size_t *out_head_count, size_t *out_invalid, bool *out_head) {
    *out_head = false;
    *out_head_count = 0;
    if (!tail || !tail->down || !tail->up || !tail->down->packed || !tail->up->packed) return false;
    id<MTLComputeCommandEncoder> encoder = *encoder_ref;
    id<MTLBuffer> staging = linear->staging;
    uint8_t *storage = staging.contents;
    size_t channels = tail->down->layout.cols;
    uint32_t width = (uint32_t)(channels / 4);
    if (!channels || channels % 4 != 0 || !sequences || count % sequences != 0) return false;
    size_t span = count / sequences;

    size_t norm_off = 0, normed_off = 0, zeros_off = 0, mixed_off = 0, inv_off = 0;
    Slice down_s = {0}, up_s = {0};
    // CPU-written scratch (inv, optional norm, zeros) must stay below cpu_limit
    // so earlier in-flight command buffers cannot overlap them.
    if (!region(&cursor, 1, sizeof(uint32_t), cpu_limit, &inv_off) ||
        (!tail->norm_buf && !region(&cursor, channels, sizeof(float), cpu_limit, &norm_off)) ||
        !region(&cursor, 4, count * sizeof(float), cpu_limit, &zeros_off) ||
        !region(&cursor, channels, count * sizeof(float), limit, &normed_off) ||
        !region(&cursor, width, count * sizeof(float), limit, &mixed_off)) return false;

    // Plan down/up scratch after mixed_off. Down writes into its result; up
    // either fuses via HcUpMix or writes into up_s.result before HcMix.
    size_t scratch_cursor = cursor;
    if (!plan_direct(tail->down, count, scratch_cursor, limit, &down_s)) return false;
    scratch_cursor = down_s.end;
    bool fused_up = count <= 8 && tail->up->layout.quant_fmt == 0u && tail->up->layout.cols == 256 &&
        tail->up->layout.bits == 4 && tail->up->layout.group == 64 && tail->up->layout.format == 2;
    if (!plan_direct(tail->up, count, scratch_cursor, limit, &up_s)) return false;

    // Optionally plan packed greedy lm_head reusing scratch_cursor (after up/mix finish).
    Slice head_s = {0};
    size_t winners_off = 0, tiles = 0;
    size_t head_count = tail->head_last_only ? sequences : count;
    bool run_head = false;
    if (tail->lm_head && tail->lm_head->packed && tail->tokens) {
        size_t head_cursor = cursor;
        if (plan_direct(tail->lm_head, head_count, head_cursor, limit, &head_s)) {
            uint32_t vocab = (uint32_t)tail->lm_head->rows;
            tiles = (vocab + 511) / 512;
            typedef struct { uint32_t score, id; } Winner;
            if (region(&head_s.end, head_count * tiles, sizeof(Winner), limit, &winners_off)) {
                run_head = true;
            }
        }
    }

    *(uint32_t *)(storage + inv_off) = 0;
    memset(storage + zeros_off, 0, 4 * count * sizeof(float));
    if (!tail->norm_buf) memcpy(storage + norm_off, tail->norm, channels * sizeof(float));

    id<MTLBuffer> normBuf = tail->norm_buf ? (__bridge id<MTLBuffer>)tail->norm_buf : staging;
    size_t normBufOff = tail->norm_buf ? 0 : norm_off;
    if (prof && prof->detailed) { prof_stage(prof, command, encoder_ref, ProfFinalMixer); encoder = *encoder_ref; }
    else staging_barrier(linear, encoder);
    if (prev_moe && width == 2048 && linear->pipelines[HcNorm2048Moe].maxTotalThreadsPerThreadgroup >= 512) {
        struct { uint32_t width, k; float eps; } mshape = {width, prev_moe->k, tail->eps};
        [encoder setComputePipelineState:linear->pipelines[HcNorm2048Moe]];
        [encoder setBytes:&mshape length:sizeof(mshape) atIndex:0];
        [encoder setBuffer:staging offset:streams atIndex:1];
        [encoder setBuffer:normBuf offset:normBufOff atIndex:2];
        [encoder setBuffer:staging offset:prev_moe->output atIndex:3];
        [encoder setBuffer:staging offset:prev_moe->scores atIndex:4];
        [encoder setBuffer:staging offset:prev_moe->inject atIndex:5];
        [encoder setBuffer:staging offset:normed_off atIndex:6];
        [encoder setBuffer:staging offset:inv_off atIndex:7];
        [encoder setBuffer:staging offset:prev_moe->status atIndex:8];
        [encoder setBuffer:staging offset:prev_moe->status + sizeof(uint32_t) atIndex:9];
        [encoder dispatchThreadgroups:MTLSizeMake(4 * count, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    } else {
        struct { uint32_t width, inject; float eps; } shape = {width, 0u, tail->eps};
        bool fast_norm = width == 2048 && linear->pipelines[HcNorm2048].maxTotalThreadsPerThreadgroup >= 512;
        [encoder setComputePipelineState:linear->pipelines[fast_norm ? HcNorm2048 : HcNorm]];
        [encoder setBytes:&shape length:sizeof(shape) atIndex:0];
        [encoder setBuffer:staging offset:streams atIndex:1];
        [encoder setBuffer:normBuf offset:normBufOff atIndex:2];
        [encoder setBuffer:staging offset:mixed_off atIndex:3];
        [encoder setBuffer:staging offset:zeros_off atIndex:4];
        [encoder setBuffer:staging offset:normed_off atIndex:5];
        [encoder setBuffer:staging offset:inv_off atIndex:6];
        [encoder setBuffer:staging offset:stop atIndex:7];
        size_t threads = fast_norm ? 512 : SimdWidth;
        if (!fast_norm && width <= 2048) {
            size_t tlim = MIN(512, linear->pipelines[HcNorm].maxTotalThreadsPerThreadgroup);
            while (2 * threads <= MIN(tlim, width)) threads *= 2;
        }
        [encoder dispatchThreadgroups:MTLSizeMake(4 * count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    staging_barrier(linear, encoder);

    Projection down_job = *tail->down;
    down_job.layout.silu_scale = 0.25f;
    down_s.input = normed_off;
    project(linear, encoder, &down_job, down_s, 0, down_job.rows, count);
    staging_barrier(linear, encoder);

    up_s.input = down_s.result;
    if (fused_up) {
        id<MTLBuffer> weights = (__bridge id<MTLBuffer>)tail->up->packed;
        id<MTLComputePipelineState> pipeline = linear->pipelines[HcUpMix + (count - 1)];
        size_t group = pipeline.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:weights offset:up_s.weights atIndex:1];
        [encoder setBuffer:weights offset:up_s.scales atIndex:4];
        [encoder setBuffer:weights offset:up_s.biases atIndex:5];
        [encoder setBuffer:staging offset:inv_off atIndex:8];
        uint32_t params[2] = {(uint32_t)count, 0u};
        [encoder setBuffer:staging offset:up_s.input atIndex:0];
        [encoder setBuffer:staging offset:mixed_off atIndex:2];
        [encoder setBytes:params length:sizeof(params) atIndex:3];
        [encoder setBuffer:staging offset:normed_off atIndex:6];
        [encoder setBuffer:staging offset:zeros_off atIndex:7];
        [encoder dispatchThreads:MTLSizeMake((size_t)width * SimdWidth, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    } else {
        project(linear, encoder, tail->up, up_s, 0, tail->up->rows, count);
        staging_barrier(linear, encoder);
        id<MTLComputePipelineState> mixPipe = linear->pipelines[HcMix];
        size_t mixThreads = MIN(256, mixPipe.maxTotalThreadsPerThreadgroup);
        [encoder setComputePipelineState:mixPipe];
        [encoder setBytes:&width length:sizeof(width) atIndex:0];
        [encoder setBuffer:staging offset:normed_off atIndex:1];
        [encoder setBuffer:staging offset:up_s.result atIndex:2];
        [encoder setBuffer:staging offset:zeros_off atIndex:3];
        [encoder setBuffer:staging offset:mixed_off atIndex:4];
        [encoder setBuffer:staging offset:inv_off atIndex:5];
        [encoder dispatchThreads:MTLSizeMake((size_t)width * count, 1, 1) threadsPerThreadgroup:MTLSizeMake(mixThreads, 1, 1)];
    }
    if (count > 1) linear->batched_dispatches += fused_up ? 2 : 3;

    if (run_head) {
        if (tail->head_last_only && span > 1 && sequences > 1) {
            size_t row_bytes = (size_t)width * sizeof(float);
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (!command) {
                if (@available(macOS 26.0, *)) {
                    EmlxMtl4Encoder *m4e = (EmlxMtl4Encoder *)(id)encoder;
                    [m4e->enc4 barrierAfterEncoderStages:MTLStageDispatch
                                     beforeEncoderStages:MTLStageBlit
                                       visibilityOptions:MTL4VisibilityOptionDevice];
                    for (size_t s = 0; s < sequences; ++s) {
                        size_t src = mixed_off + ((s + 1) * span - 1) * row_bytes;
                        [m4e->enc4 copyFromBuffer:staging sourceOffset:src toBuffer:staging
                                destinationOffset:head_s.input + s * row_bytes size:row_bytes];
                    }
                    [m4e->enc4 barrierAfterEncoderStages:MTLStageBlit
                                     beforeEncoderStages:MTLStageDispatch
                                       visibilityOptions:MTL4VisibilityOptionDevice];
                }
            } else
#endif
            {
                [encoder endEncoding];
                id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
                if (!blit) { *encoder_ref = nil; return false; }
                for (size_t s = 0; s < sequences; ++s) {
                    size_t src = mixed_off + ((s + 1) * span - 1) * row_bytes;
                    [blit copyFromBuffer:staging sourceOffset:src toBuffer:staging
                       destinationOffset:head_s.input + s * row_bytes size:row_bytes];
                }
                [blit endEncoding];
                encoder = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                *encoder_ref = encoder;
                if (!encoder) return false;
            }
        } else {
            staging_barrier(linear, encoder);
            head_s.input = (tail->head_last_only && span > 1)
                ? mixed_off + (span - 1) * (size_t)width * sizeof(float)
                : mixed_off;
        }
        uint32_t vocab = (uint32_t)tail->lm_head->rows;
        if (prof && prof->detailed) { prof_stage(prof, command, encoder_ref, ProfLmHead); encoder = *encoder_ref; }
        project(linear, encoder, tail->lm_head, head_s, 0, vocab, head_count);
        if (prof && prof->detailed) { prof_stage(prof, command, encoder_ref, ProfGreedy); encoder = *encoder_ref; }
        else staging_barrier(linear, encoder);
        [encoder setComputePipelineState:linear->pipelines[GreedyTiles]];
        [encoder setBuffer:staging offset:head_s.result atIndex:0];
        [encoder setBuffer:staging offset:winners_off atIndex:1];
        [encoder setBytes:&vocab length:sizeof(vocab) atIndex:2];
        [encoder dispatchThreadgroups:MTLSizeMake(tiles, head_count, 1) threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
        if (head_count > 1) ++linear->batched_dispatches;
    }

    *out_mixed = mixed_off;
    *out_winners = winners_off;
    *out_tiles = tiles;
    *out_head_count = head_count;
    *out_invalid = inv_off;
    *out_head = run_head;
    return true;
}

// Standalone GPU final mixer using the exact same kernels as encode_final_tail
// so cold-miss fallback and warm fused execution produce bit-identical outputs.
bool emlx_final_mixer(void *handle, FinalTail *tail, const float *const *inputs,
                      size_t count, char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        if (!tail) return false;
        tail->completed = false;
        tail->head_completed = false;
        if (!count || count > 16 || !tail->down || !tail->up || !tail->down->packed || !tail->up->packed) return true;
        if (!ensure_staging(linear, error, capacity)) return false;
        id<MTLBuffer> staging = linear->staging;
        uint8_t *storage = staging.contents;
        size_t channels = tail->down->layout.cols;
        if (!channels || channels % 4 != 0) return true;
        size_t cursor = 0, stop_off = 0, streams_off = 0;
        if (!region(&cursor, 1, sizeof(uint32_t), staging.length, &stop_off) ||
            !region(&cursor, channels, count * sizeof(float), staging.length, &streams_off)) return true;
        *(uint32_t *)(storage + stop_off) = 0;
        size_t row_bytes = channels * sizeof(float);
        for (size_t i = 0; i < count; ++i) memcpy(storage + streams_off + i * row_bytes, inputs[i], row_bytes);
        id<MTLCommandBuffer> command = sync_command_buffer(linear->queue);
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!command || !encoder) {
            report(error, capacity, @"Could not create Metal final mixer command");
            return false;
        }
        size_t mixed = 0, winners = 0, tiles = 0, head_count = 0, invalid = 0;
        bool has_head = false;
        bool encoded = encode_final_tail(linear, command, &encoder, NULL, tail, NULL, streams_off, stop_off,
            count, count, cursor, staging.length, staging.length,
            &mixed, &winners, &tiles, &head_count, &invalid, &has_head);
        if (encoder) [encoder endEncoding];
        if (!encoded) return true;
        if (!complete(linear, command, error, capacity)) return false;
        if (*(uint32_t *)(storage + invalid) == 0) {
            size_t width_bytes = (channels / 4) * sizeof(float);
            if (tail->hidden) memcpy(tail->hidden, storage + mixed, count * width_bytes);
            tail->completed = true;
        }
        return true;
    }
}

typedef struct {
    void **states[8];
    uint32_t pos[8];
    const Projection *key_proj;
    const Projection *value_proj;
    const float *embeds;
    void *norm_key_buf;
    void *norm_query_buf;
    void *norm_conv_buf;
    void *conv_w_buf;
    uint32_t embed_dim;
    uint32_t kernel;
    uint32_t dilation;
    uint32_t ring_cap;
    float eps;
} PleLayer;

typedef struct {
    Slice key_s, value_s;
    size_t embeds;
} PlePlan;

static id<MTLBuffer> ple_memory_batched(EmlxLinear *linear, id<MTLCommandBuffer> command,
                                        id<MTLBlitCommandEncoder> __strong *blit_ref,
                                        id<MTLBuffer> old, size_t bytes) {
    if (old && old.length >= bytes) return old;
    if (bytes > command.device.maxBufferLength) return nil;
    id<MTLBuffer> memory = pool_take(linear, bytes);
    if (!memory) return nil;
    if (!*blit_ref) {
        *blit_ref = [command blitCommandEncoder];
        if (!*blit_ref) return nil;
    }
    [*blit_ref fillBuffer:memory range:NSMakeRange(0, bytes) value:0];
    return memory;
}

static bool scratch_projection(const Projection *job, size_t count, size_t *top, Slice *slice);

static bool plan_ple(const PleLayer *ple, size_t count, size_t *cursor, size_t limit, size_t *top, PlePlan *plan) {
    if (!ple || !ple->key_proj || !ple->value_proj || !ple->key_proj->packed || !ple->value_proj->packed ||
        !ple->norm_key_buf || !ple->norm_query_buf || !ple->norm_conv_buf || !ple->conv_w_buf ||
        !ple->embed_dim || !ple->kernel || !ple->ring_cap) return false;
    if (!scratch_projection(ple->key_proj, count, top, &plan->key_s) ||
        !scratch_projection(ple->value_proj, count, top, &plan->value_s)) return false;
    limit = MIN(limit, *top);
    return region(cursor, ple->embed_dim, count * sizeof(float), limit, &plan->embeds);
}

static void encode_ple(EmlxLinear *linear, id<MTLComputeCommandEncoder> encoder,
                       const PleLayer *ple, PlePlan *plan, id<MTLBuffer> __strong *rings,
                       size_t streams, size_t count, size_t sequences, size_t invalid, size_t stop) {
    id<MTLBuffer> staging = linear->staging;
    uint8_t *storage = staging.contents;
    size_t span = count / sequences;
    uint32_t width = (uint32_t)ple->value_proj->rows;
    uint32_t channels = 4 * width;
    memcpy(storage + plan->embeds, ple->embeds, count * ple->embed_dim * sizeof(float));

    plan->key_s.input = plan->embeds;
    plan->value_s.input = plan->embeds;
    project(linear, encoder, ple->key_proj, plan->key_s, 0, ple->key_proj->rows, count);
    project(linear, encoder, ple->value_proj, plan->value_s, 0, ple->value_proj->rows, count);
    if (count > 1) linear->batched_dispatches += 2;
    if (encoder.dispatchType != MTLDispatchTypeSerial) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    struct { uint32_t width, kernel_size, dilation, ring_cap, base_pos, span, first; float eps; } shape = {
        width, ple->kernel, ple->dilation, ple->ring_cap, 0, (uint32_t)span, 0, ple->eps
    };
    [encoder setComputePipelineState:linear->pipelines[PleGateNorm]];
    [encoder setBuffer:staging offset:streams atIndex:1];
    [encoder setBuffer:staging offset:plan->key_s.result atIndex:2];
    [encoder setBuffer:staging offset:plan->value_s.result atIndex:3];
    [encoder setBuffer:(__bridge id<MTLBuffer>)ple->norm_key_buf offset:0 atIndex:4];
    [encoder setBuffer:(__bridge id<MTLBuffer>)ple->norm_query_buf offset:0 atIndex:5];
    [encoder setBuffer:(__bridge id<MTLBuffer>)ple->norm_conv_buf offset:0 atIndex:6];
    [encoder setBuffer:staging offset:invalid atIndex:8];
    [encoder setBuffer:staging offset:stop atIndex:9];
    for (size_t r = 0; r < sequences; ++r) {
        shape.base_pos = ple->pos[r];
        shape.first = (uint32_t)(r * span);
        [encoder setBytes:&shape length:sizeof(shape) atIndex:0];
        [encoder setBuffer:rings[r] offset:0 atIndex:7];
        [encoder dispatchThreadgroups:MTLSizeMake(4 * span, 1, 1) threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
    }
    if (encoder.dispatchType != MTLDispatchTypeSerial) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    id<MTLComputePipelineState> convPipe = linear->pipelines[PleConvAdd];
    size_t convThreads = MIN(256, convPipe.maxTotalThreadsPerThreadgroup);
    [encoder setComputePipelineState:convPipe];
    [encoder setBuffer:staging offset:streams atIndex:1];
    [encoder setBuffer:staging offset:plan->key_s.result atIndex:2];
    [encoder setBuffer:(__bridge id<MTLBuffer>)ple->conv_w_buf offset:0 atIndex:4];
    [encoder setBuffer:staging offset:invalid atIndex:5];
    [encoder setBuffer:staging offset:stop atIndex:6];
    for (size_t r = 0; r < sequences; ++r) {
        shape.base_pos = ple->pos[r];
        shape.first = (uint32_t)(r * span);
        [encoder setBytes:&shape length:sizeof(shape) atIndex:0];
        [encoder setBuffer:rings[r] offset:0 atIndex:3];
        [encoder dispatchThreads:MTLSizeMake(channels, 1, 1) threadsPerThreadgroup:MTLSizeMake(convThreads, 1, 1)];
    }
    if (encoder.dispatchType != MTLDispatchTypeSerial) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

typedef struct {
    const Projection *jobs;
    const float *norm[2];
    void *norm_buf[2];
    RoutedRow *rows;
    float eps;
} RouteChain;

typedef struct {
    Slice jobs[8];
    size_t streams, norm[2];
} RoutePlan;

// CPU uploads and possible miss readbacks grow from the front. GPU-only
// intermediates grow from the back and can reuse the previous encoder's
// space: tracked staging orders successive layers, including across commits.
static bool scratch_projection(const Projection *job, size_t count, size_t *top, Slice *slice) {
    if (!plan_direct(job, count, 0, *top, slice)) return false;
    *top = (*top - slice->end) / BufferAlignment * BufferAlignment;
    slice->input += *top;
    slice->result += *top;
    return true;
}

static bool plan_routes(const RouteChain *chain, size_t count, size_t cursor, size_t limit,
                        size_t *top, size_t streams, RoutePlan *plan) {
    size_t channels = chain->jobs[0].layout.cols;
    plan->streams = streams;
    if (!streams && !region(&cursor, channels, count * sizeof(float), limit, &plan->streams)) return false;
    for (size_t i = 0; i < 2; ++i)
        if (!chain->norm_buf[i] && !region(&cursor, channels, sizeof(float), limit, &plan->norm[i])) return false;
    for (size_t i = 0; i < 6; ++i)
        if (!scratch_projection(&chain->jobs[i], count, top, &plan->jobs[i])) return false;
    // On a miss, the host needs this layer's injection, mixed input and
    // router outputs even if subsequent GPU layers have already run.
    limit = MIN(limit, *top);
    if (!region(&cursor, 4, count * sizeof(float), limit, &plan->jobs[3].result)) return false;
    for (size_t i = 6; i < 8; ++i) {
        if (!plan_direct(&chain->jobs[i], count, cursor, limit, &plan->jobs[i])) return false;
        cursor = plan->jobs[i].end;
    }
    return true;
}

static void encode_mixer(EmlxLinear *linear, id<MTLCommandBuffer> command,
                         id<MTLComputeCommandEncoder> *encoder_ref, ProfCtx *prof,
                         const RouteChain *chain, RoutePlan *plan, const PrevMoe *prev_moe,
                         size_t count, size_t mixer,
                         size_t attention, size_t mixed, size_t invalid, size_t stop) {
    if (prof && prof->detailed) prof_stage(prof, command, encoder_ref, mixer ? ProfHcNormMlp : ProfHcNormAttn);
    id<MTLComputeCommandEncoder> encoder = *encoder_ref;
    const Projection *jobs = chain->jobs + 3 * mixer;
    Slice *slices = plan->jobs + 3 * mixer;
    uint32_t width = jobs[0].layout.cols / 4;
    id<MTLBuffer> staging = linear->staging;
    id<MTLBuffer> normBuf = chain->norm_buf[mixer] ? (__bridge id<MTLBuffer>)chain->norm_buf[mixer] : staging;
    size_t normOff = chain->norm_buf[mixer] ? 0 : plan->norm[mixer];
    if (prev_moe && !mixer && width == 2048 && linear->pipelines[HcNorm2048Moe].maxTotalThreadsPerThreadgroup >= 512) {
        struct { uint32_t width, k; float eps; } mshape = {width, prev_moe->k, chain->eps};
        [encoder setComputePipelineState:linear->pipelines[HcNorm2048Moe]];
        [encoder setBytes:&mshape length:sizeof(mshape) atIndex:0];
        [encoder setBuffer:staging offset:plan->streams atIndex:1];
        [encoder setBuffer:normBuf offset:normOff atIndex:2];
        [encoder setBuffer:staging offset:prev_moe->output atIndex:3];
        [encoder setBuffer:staging offset:prev_moe->scores atIndex:4];
        [encoder setBuffer:staging offset:prev_moe->inject atIndex:5];
        [encoder setBuffer:staging offset:slices[0].input atIndex:6];
        [encoder setBuffer:staging offset:invalid atIndex:7];
        [encoder setBuffer:staging offset:prev_moe->status atIndex:8];
        [encoder setBuffer:staging offset:prev_moe->status + sizeof(uint32_t) atIndex:9];
        [encoder dispatchThreadgroups:MTLSizeMake(4 * count, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    } else {
        struct { uint32_t width, inject; float eps; } shape = {width, (uint32_t)mixer, chain->eps};
        bool fast_norm = width == 2048 && linear->pipelines[HcNorm2048].maxTotalThreadsPerThreadgroup >= 512;
        [encoder setComputePipelineState:linear->pipelines[fast_norm ? HcNorm2048 : HcNorm]];
        [encoder setBytes:&shape length:sizeof(shape) atIndex:0];
        [encoder setBuffer:staging offset:plan->streams atIndex:1];
        [encoder setBuffer:normBuf offset:normOff atIndex:2];
        [encoder setBuffer:staging offset:attention atIndex:3];
        [encoder setBuffer:staging offset:plan->jobs[0].result atIndex:4];
        [encoder setBuffer:staging offset:slices[0].input atIndex:5];
        [encoder setBuffer:staging offset:invalid atIndex:6];
        [encoder setBuffer:staging offset:stop atIndex:7];
        size_t threads = fast_norm ? 512 : SimdWidth;
        if (!fast_norm && width <= 2048) {
            size_t limit = MIN(512, linear->pipelines[HcNorm].maxTotalThreadsPerThreadgroup);
            while (2 * threads <= MIN(limit, width)) threads *= 2;
        }
        [encoder dispatchThreadgroups:MTLSizeMake(4 * count, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    if (prof && prof->detailed) { prof_stage(prof, command, encoder_ref, mixer ? ProfHcDownMlp : ProfHcDownAttn); encoder = *encoder_ref; }
    else staging_barrier(linear, encoder);
    slices[1].input = slices[0].input;
    slices[2].input = slices[1].result;
    // Fuse down + inject into one K4 dispatch when count <= 8, else concurrent pair.
    if (!project_multi_k4(linear, encoder, jobs, slices, 2, count)) {
        for (size_t i = 0; i < 2; ++i) {
            project(linear, encoder, &jobs[i], slices[i], 0, jobs[i].rows, count);
        }
    }
    if (prof && prof->detailed) { prof_stage(prof, command, encoder_ref, mixer ? ProfHcUpMlp : ProfHcUpAttn); encoder = *encoder_ref; }
    else staging_barrier(linear, encoder);
    // Project all four streams for a column and mix immediately for count <= 8
    // (0 extra barriers, 0 intermediate DRAM; saves 0.45-0.57ms at M=6..8 vs NAX+HcMix).
    Layout up = jobs[2].layout;
    if (count <= 8 && up.quant_fmt == 0u && up.cols == 256 && up.bits == 4 && up.group == 64 && up.format == 2) {
        id<MTLBuffer> weights = (__bridge id<MTLBuffer>)jobs[2].packed;
        id<MTLComputePipelineState> pipeline = linear->pipelines[HcUpMix + (count - 1)];
        size_t group = pipeline.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
        uint32_t params[2] = {(uint32_t)count, 0u};
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:staging offset:slices[2].input atIndex:0];
        [encoder setBuffer:weights offset:slices[2].weights atIndex:1];
        [encoder setBuffer:staging offset:mixed atIndex:2];
        [encoder setBytes:params length:sizeof(params) atIndex:3];
        [encoder setBuffer:weights offset:slices[2].scales atIndex:4];
        [encoder setBuffer:weights offset:slices[2].biases atIndex:5];
        [encoder setBuffer:staging offset:slices[0].input atIndex:6];
        [encoder setBuffer:staging offset:slices[0].result atIndex:7];
        [encoder setBuffer:staging offset:invalid atIndex:8];
        [encoder dispatchThreads:MTLSizeMake((size_t)width * SimdWidth, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
        staging_barrier(linear, encoder);
        return;
    }
    project(linear, encoder, &jobs[2], slices[2], 0, jobs[2].rows, count);
    staging_barrier(linear, encoder);
    id<MTLComputePipelineState> mixPipe = linear->pipelines[HcMix];
    size_t mixThreads = MIN(256, mixPipe.maxTotalThreadsPerThreadgroup);
    [encoder setComputePipelineState:mixPipe];
    [encoder setBytes:&width length:sizeof(width) atIndex:0];
    [encoder setBuffer:staging offset:slices[0].input atIndex:1];
    [encoder setBuffer:staging offset:slices[2].result atIndex:2];
    [encoder setBuffer:staging offset:slices[0].result atIndex:3];
    [encoder setBuffer:staging offset:mixed atIndex:4];
    [encoder setBuffer:staging offset:invalid atIndex:5];
    [encoder dispatchThreads:MTLSizeMake(width * count, 1, 1) threadsPerThreadgroup:MTLSizeMake(mixThreads, 1, 1)];
    staging_barrier(linear, encoder);
}
