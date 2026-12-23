// A sparse snapshot of complete, already-loaded BF16 affine triples. A missing
// entry never points at file storage. The host resolves misses after the wait.
typedef struct {
    uint32_t width, hidden, experts, k, normalize, flags;
} ResidentMoE;

typedef struct {
    ResidentMoE shape;
    const uint64_t *addrs;
    void *table_buf;
    void *const *resources;
    size_t resource_count;
    uint32_t *ids;
    float *scores;
    bool selected, completed;
} CachedExperts;

typedef struct {
    size_t table, ids, scores, selected, matches, hidden, output, status;
} ExpertPlan;

static bool plan_cached(const CachedExperts *cache, size_t count, size_t cursor, size_t limit,
                        size_t *top, ExpertPlan *p) {
    ResidentMoE s = cache->shape;
    if (!s.width || s.width % 256 || s.hidden % 256 ||
        s.experts > 256 || !s.k || s.k > s.experts || s.k > 8) return false;
    size_t slots = count * (s.k + 1);
    if (s.hidden) {
        // The intermediate activations are never read by the host. Both
        // widths are multiples of 256, so these start at aligned offsets.
        size_t bytes = slots * sizeof(float) * ((size_t)s.hidden + s.width);
        if (bytes > *top) return false;
        *top -= bytes;
        p->hidden = *top;
        p->output = *top + slots * sizeof(float) * s.hidden;
        limit = MIN(limit, *top);
    }
    bool has_tbl = s.hidden && cache->table_buf != NULL;
    return (has_tbl || region(&cursor, s.experts + 1, 3 * sizeof(uint64_t), limit, &p->table)) &&
        region(&cursor, slots, sizeof(uint32_t), limit, &p->ids) &&
        region(&cursor, slots, sizeof(float), limit, &p->scores) &&
        region(&cursor, slots, 3 * sizeof(uint64_t), limit, &p->selected) &&
        (count == 1 || !s.hidden || region(&cursor, slots, sizeof(uint32_t), limit, &p->matches)) &&
        region(&cursor, 2, sizeof(uint32_t), limit, &p->status);
}

static void use_void_resources(id<MTLComputeCommandEncoder> encoder, void *const *ptrs, size_t count) {
    id<MTLResource> __unsafe_unretained batch[256];
    for (size_t done = 0; done < count;) {
        size_t take = MIN(count - done, (size_t)256);
        for (size_t i = 0; i < take; ++i) batch[i] = (__bridge id<MTLResource>)ptrs[done + i];
        [encoder useResources:batch count:take usage:MTLResourceUsageRead];
        done += take;
    }
}

typedef struct {
    uint64_t words, scales, biases;
    uint32_t enabled;
    uint32_t pad;
} SharedGate4;

static bool build_shared_gate4(EmlxLinear *linear, const Projection *job, const Slice *slice,
                               uint32_t width, SharedGate4 *out, id<MTLResource> __unsafe_unretained *buf) {
    memset(out, 0, sizeof(*out));
    *buf = nil;
    if (!job || !job->packed || !slice || !slice->direct) return false;
    if (@available(macOS 13.0, *)) {
        if (linear->queue.device.argumentBuffersSupport != MTLArgumentBuffersTier2) return false;
    } else { return false; }
    Layout l = job->layout;
    if (job->rows != 1 || l.quant_fmt != 0u || l.cols != width || l.cols % 256 != 0 ||
        l.bits != 4 || l.group != 64 || l.format != 2 || l.silu_scale != 0.0f) return false;
    id<MTLBuffer> wb = (__bridge id<MTLBuffer>)job->packed;
    uint64_t base = wb.gpuAddress;
    if (!base) return false;
    out->words = base + slice->weights;
    out->scales = base + slice->scales;
    out->biases = base + slice->biases;
    out->enabled = 1u;
    *buf = wb;
    return true;
}

static bool encode_cached(EmlxLinear *linear, id<MTLCommandBuffer> command,
                          id<MTLComputeCommandEncoder> *encoder_ref, ProfCtx *prof,
                          CachedExperts *cache, const RoutePlan *route,
                          const SharedGate4 *shared_gate, id<MTLResource> shared_buf,
                          bool defer_combine, size_t count, size_t stop, ExpertPlan *p) {
    if (prof && prof->detailed) prof_stage(prof, command, encoder_ref, ProfMoeSelect);
    id<MTLComputeCommandEncoder> encoder = *encoder_ref;
    if (@available(macOS 13.0, *)) {
        if (linear->queue.device.argumentBuffersSupport != MTLArgumentBuffersTier2) return false;
    } else { return false; }
    id<MTLBuffer> staging = linear->staging;
    ResidentMoE s = cache->shape;
    uint8_t *storage = staging.contents;
    size_t table_bytes = (size_t)(s.experts + 1) * 3 * sizeof(uint64_t);
    id<MTLBuffer> tableBuf = staging;
    size_t tableOff = p->table;
    if (s.hidden) {
        if (cache->table_buf) {
            tableBuf = (__bridge id<MTLBuffer>)cache->table_buf;
            tableOff = 0;
        } else {
            if (!cache->addrs) return false;
            memcpy(storage + p->table, cache->addrs, table_bytes);
        }
        if (cache->resource_count) {
            use_void_resources(encoder, cache->resources, cache->resource_count);
        }
    } else {
        memset(storage + p->table, 0, table_bytes);
    }
    if (shared_gate && shared_gate->enabled && shared_buf) {
        [encoder useResource:shared_buf usage:MTLResourceUsageRead];
    }
    memset(storage + p->status, 0, 2 * sizeof(uint32_t));
    [encoder setBytes:&s length:sizeof(s) atIndex:0];
    [encoder setBuffer:staging offset:route->jobs[6].result atIndex:1];
    [encoder setBuffer:staging offset:route->jobs[7].result atIndex:2];
    [encoder setBuffer:tableBuf offset:tableOff atIndex:3];
    [encoder setBuffer:staging offset:p->ids atIndex:4];
    [encoder setBuffer:staging offset:p->scores atIndex:5];
    [encoder setBuffer:staging offset:p->status atIndex:6];
    [encoder setBuffer:staging offset:stop atIndex:7];
    [encoder setBuffer:staging offset:route->jobs[3].result atIndex:8];
    [encoder setBuffer:staging offset:p->selected atIndex:9];
    bool fast_sel = s.experts == 256 && s.k <= 8 && count >= 1;
    bool fused_sel_match = fast_sel && s.hidden && count >= 2 && count <= 8 &&
        linear->pipelines[ResidentSelectMatch256].maxTotalThreadsPerThreadgroup >= count * SimdWidth;
    bool is_serial = (encoder.dispatchType == MTLDispatchTypeSerial);
    bool overlap_shared = !is_serial && s.hidden && (count == 1 || (s.hidden % 2 == 0 && count >= 2));
    {
        SharedGate4 zero_sg = {0};
        const SharedGate4 *sg_ptr = (shared_gate && shared_gate->enabled) ? shared_gate : &zero_sg;
        if (fused_sel_match) {
            id<MTLComputePipelineState> sel = linear->pipelines[ResidentSelectMatch256];
            [encoder setComputePipelineState:sel];
            [encoder setBytes:sg_ptr length:sizeof(*sg_ptr) atIndex:10];
            [encoder setBuffer:staging offset:route->jobs[6].input atIndex:11];
            [encoder setBuffer:staging offset:p->matches atIndex:12];
            [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(count * SimdWidth, 1, 1)];
        } else if (fast_sel) {
            id<MTLComputePipelineState> sel = linear->pipelines[ResidentSelect256];
            [encoder setComputePipelineState:sel];
            [encoder setBytes:sg_ptr length:sizeof(*sg_ptr) atIndex:10];
            [encoder setBuffer:staging offset:route->jobs[6].input atIndex:11];
            [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
        } else {
            id<MTLComputePipelineState> sel = linear->pipelines[ResidentSelect];
            size_t sthreads = (s.experts == 256 && sel.maxTotalThreadsPerThreadgroup >= 256) ? 256 : SimdWidth;
            [encoder setComputePipelineState:sel];
            [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(sthreads, 1, 1)];
        }
        if (overlap_shared) {
            uint32_t cnt_u32 = (uint32_t)count;
            size_t sh_rows = (size_t)s.hidden;
            size_t sh_groups = (count == 1) ? 1u : ((count + 3u) / 4u);
            if ((s.flags & 2u) != 0u && s.width >= 1024 && s.width % 1024 == 0 &&
                linear->pipelines[ResidentSharedGateUpQ8].maxTotalThreadsPerThreadgroup >= 128) {
                id<MTLComputePipelineState> sh = linear->pipelines[ResidentSharedGateUpQ8];
                [encoder setComputePipelineState:sh];
                [encoder setBytes:&s length:sizeof(s) atIndex:0];
                [encoder setBuffer:tableBuf offset:tableOff atIndex:1];
                [encoder setBuffer:staging offset:route->jobs[6].input atIndex:3];
                [encoder setBuffer:staging offset:p->hidden atIndex:4];
                [encoder setBuffer:staging offset:stop atIndex:5];
                [encoder setBytes:&cnt_u32 length:sizeof(cnt_u32) atIndex:6];
                [encoder setBuffer:staging offset:p->status + sizeof(uint32_t) atIndex:7];
                [encoder dispatchThreadgroups:MTLSizeMake(sh_rows, sh_groups, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if ((s.flags & 2u) == 0u && count == 1 && s.width >= 1024 && s.width % 1024 == 0 &&
                linear->pipelines[ResidentSharedGateUpK4].maxTotalThreadsPerThreadgroup >= 128) {
                id<MTLComputePipelineState> sh = linear->pipelines[ResidentSharedGateUpK4];
                [encoder setComputePipelineState:sh];
                [encoder setBytes:&s length:sizeof(s) atIndex:0];
                [encoder setBuffer:tableBuf offset:tableOff atIndex:1];
                [encoder setBuffer:staging offset:route->jobs[6].input atIndex:3];
                [encoder setBuffer:staging offset:p->hidden atIndex:4];
                [encoder setBuffer:staging offset:stop atIndex:5];
                [encoder setBytes:&cnt_u32 length:sizeof(cnt_u32) atIndex:6];
                [encoder setBuffer:staging offset:p->status + sizeof(uint32_t) atIndex:7];
                [encoder dispatchThreadgroups:MTLSizeMake(sh_rows, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if ((s.flags & 2u) == 0u && count >= 2 && s.width >= 512 && s.width % 512 == 0 &&
                       linear->pipelines[ResidentSharedGateUpK2].maxTotalThreadsPerThreadgroup >= 64) {
                id<MTLComputePipelineState> sh = linear->pipelines[ResidentSharedGateUpK2];
                size_t k2_groups = (count + 7u) / 8u;
                [encoder setComputePipelineState:sh];
                [encoder setBytes:&s length:sizeof(s) atIndex:0];
                [encoder setBuffer:tableBuf offset:tableOff atIndex:1];
                [encoder setBuffer:staging offset:route->jobs[6].input atIndex:3];
                [encoder setBuffer:staging offset:p->hidden atIndex:4];
                [encoder setBuffer:staging offset:stop atIndex:5];
                [encoder setBytes:&cnt_u32 length:sizeof(cnt_u32) atIndex:6];
                [encoder setBuffer:staging offset:p->status + sizeof(uint32_t) atIndex:7];
                [encoder dispatchThreadgroups:MTLSizeMake(sh_rows, k2_groups, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else if ((s.flags & 2u) == 0u) {
                id<MTLComputePipelineState> sh = linear->pipelines[ResidentSharedGateUp];
                size_t sthreads = sh.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
                [encoder setComputePipelineState:sh];
                [encoder setBytes:&s length:sizeof(s) atIndex:0];
                [encoder setBuffer:tableBuf offset:tableOff atIndex:1];
                [encoder setBuffer:staging offset:route->jobs[6].input atIndex:3];
                [encoder setBuffer:staging offset:p->hidden atIndex:4];
                [encoder setBuffer:staging offset:stop atIndex:5];
                [encoder setBytes:&cnt_u32 length:sizeof(cnt_u32) atIndex:6];
                [encoder setBuffer:staging offset:p->status + sizeof(uint32_t) atIndex:7];
                [encoder dispatchThreads:MTLSizeMake(sh_rows * SimdWidth, sh_groups, 1)
                     threadsPerThreadgroup:MTLSizeMake(sthreads, 1, 1)];
            } else {
                overlap_shared = false;
            }
        }
        staging_barrier(linear, encoder);
    }
    if (!s.hidden) return true;

    if (s.flags != 0u) {
        if (count >= 2 && !fused_sel_match) {
            [encoder setBuffer:staging offset:p->matches atIndex:2];
            [encoder setBuffer:staging offset:p->ids atIndex:4];
            [encoder setBuffer:staging offset:p->status atIndex:5];
            dispatch(linear, encoder, ResidentMatch, count * (s.k + 1));
        }
        if (prof && prof->detailed) { prof_stage(prof, command, encoder_ref, ProfMoeGateUp); encoder = *encoder_ref; }
        uint32_t gu_mode = (overlap_shared ? 1u : 0u) | (count >= 2 ? 2u : 0u);
        uint32_t use_m = (count >= 2) ? 1u : 0u;
        size_t match_off = (count >= 2) ? p->matches : p->ids;
        id<MTLComputePipelineState> gu = linear->pipelines[ResidentGateUpFlex];
        size_t gthreads = gu.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
        [encoder setComputePipelineState:gu];
        [encoder setBytes:&s length:sizeof(s) atIndex:0];
        [encoder setBuffer:staging offset:p->selected atIndex:1];
        [encoder setBuffer:staging offset:match_off atIndex:2];
        [encoder setBuffer:staging offset:route->jobs[6].input atIndex:3];
        [encoder setBuffer:staging offset:p->hidden atIndex:4];
        [encoder setBuffer:staging offset:p->status atIndex:5];
        [encoder setBytes:&gu_mode length:sizeof(gu_mode) atIndex:6];
        [encoder setBuffer:staging offset:p->status + sizeof(uint32_t) atIndex:7];
        [encoder dispatchThreads:MTLSizeMake((size_t)s.hidden * SimdWidth, count * (s.k + 1u), 1)
             threadsPerThreadgroup:MTLSizeMake(gthreads, 1, 1)];
        if (prof && prof->detailed) { prof_stage(prof, command, encoder_ref, ProfMoeDown); encoder = *encoder_ref; }
        else staging_barrier(linear, encoder);

        id<MTLComputePipelineState> dn = linear->pipelines[ResidentDownFlex];
        size_t dthreads = dn.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
        [encoder setComputePipelineState:dn];
        [encoder setBytes:&s length:sizeof(s) atIndex:0];
        [encoder setBuffer:staging offset:p->selected atIndex:1];
        [encoder setBuffer:staging offset:match_off atIndex:2];
        [encoder setBuffer:staging offset:p->hidden atIndex:3];
        [encoder setBuffer:staging offset:p->output atIndex:4];
        [encoder setBuffer:staging offset:p->status atIndex:5];
        [encoder setBytes:&use_m length:sizeof(use_m) atIndex:6];
        [encoder setBuffer:staging offset:p->status + sizeof(uint32_t) atIndex:7];
        [encoder dispatchThreads:MTLSizeMake((size_t)(s.width / 2u) * SimdWidth, count * (s.k + 1u), 1)
             threadsPerThreadgroup:MTLSizeMake(dthreads, 1, 1)];
        if (!defer_combine) {
            if (prof && prof->detailed) { prof_stage(prof, command, encoder_ref, ProfMoeCombine); encoder = *encoder_ref; }
            else staging_barrier(linear, encoder);
            id<MTLComputePipelineState> comb = linear->pipelines[ResidentCombine];
            size_t cthreads = comb.maxTotalThreadsPerThreadgroup >= 256 ? 256 : SimdWidth;
            [encoder setComputePipelineState:comb];
            [encoder setBytes:&s length:sizeof(s) atIndex:0];
            [encoder setBuffer:staging offset:p->output atIndex:1];
            [encoder setBuffer:staging offset:p->scores atIndex:2];
            [encoder setBuffer:staging offset:route->jobs[3].result atIndex:3];
            [encoder setBuffer:staging offset:route->streams atIndex:4];
            [encoder setBuffer:staging offset:p->status atIndex:5];
            [encoder setBuffer:staging offset:p->status + sizeof(uint32_t) atIndex:6];
            [encoder dispatchThreads:MTLSizeMake(count * s.width, 1, 1) threadsPerThreadgroup:MTLSizeMake(cthreads, 1, 1)];
        }
        if (count >= 2) linear->batched_dispatches += 2;
        return true;
    }

    [encoder setBytes:&s length:sizeof(s) atIndex:0];
    [encoder setBuffer:staging offset:p->status atIndex:5];
    if (count == 1) {
        if (prof && prof->detailed) { prof_stage(prof, command, encoder_ref, ProfMoeGateUp); encoder = *encoder_ref; }
        [encoder setBytes:&s length:sizeof(s) atIndex:0];
        [encoder setBuffer:staging offset:p->status atIndex:5];
        id<MTLComputePipelineState> gateUp = linear->pipelines[ResidentExpert];
        size_t threads = gateUp.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
        uint32_t j = 0;
        [encoder setComputePipelineState:gateUp];
        size_t start_slot = overlap_shared ? 1u : 0u;
        size_t n_experts = overlap_shared ? (size_t)s.k : (size_t)(s.k + 1u);
        [encoder setBuffer:staging offset:p->selected + start_slot * 3 * sizeof(uint64_t) atIndex:1];
        [encoder setBuffer:staging offset:route->jobs[6].input atIndex:3];
        [encoder setBuffer:staging offset:p->hidden + start_slot * (size_t)s.hidden * sizeof(float) atIndex:4];
        [encoder setBytes:&j length:sizeof(j) atIndex:6];
        [encoder setBuffer:staging offset:p->status + sizeof(uint32_t) atIndex:7];
        size_t gu_rows = (s.width % 1024 == 0) ? (size_t)s.hidden
                       : (s.hidden % 2 == 0) ? (size_t)(s.hidden / 2) : (size_t)s.hidden;
        [encoder dispatchThreads:MTLSizeMake(gu_rows * SimdWidth, n_experts, 1)
             threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        if (prof && prof->detailed) { prof_stage(prof, command, encoder_ref, ProfMoeDown); encoder = *encoder_ref; }
        else staging_barrier(linear, encoder);

        if (defer_combine && (s.width % 4 == 0)) {
            uint32_t j2 = 2;
            size_t dn_rows = (s.hidden == 512 && (s.width & 1u) == 0u) ? (size_t)(s.width / 2) : (size_t)(s.width / 4);
            [encoder setComputePipelineState:gateUp];
            [encoder setBytes:&s length:sizeof(s) atIndex:0];
            [encoder setBuffer:staging offset:p->selected atIndex:1];
            [encoder setBuffer:staging offset:p->hidden atIndex:3];
            [encoder setBuffer:staging offset:p->output atIndex:4];
            [encoder setBuffer:staging offset:p->status atIndex:5];
            [encoder setBytes:&j2 length:sizeof(j2) atIndex:6];
            [encoder setBuffer:staging offset:p->status + sizeof(uint32_t) atIndex:7];
            [encoder dispatchThreads:MTLSizeMake(dn_rows * SimdWidth, (size_t)(s.k + 1u), 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            return true;
        }

        id<MTLComputePipelineState> downComb = linear->pipelines[ResidentDownCombine];
        size_t dthreads = (size_t)(s.k + 1) * SimdWidth;
        size_t dgroups = (s.hidden == 512 && (s.width & 1u) == 0u) ? (s.width / 2) : s.width;
        [encoder setComputePipelineState:downComb];
        [encoder setBytes:&s length:sizeof(s) atIndex:0];
        [encoder setBuffer:staging offset:p->selected atIndex:1];
        [encoder setBuffer:staging offset:p->scores atIndex:2];
        [encoder setBuffer:staging offset:p->hidden atIndex:3];
        [encoder setBuffer:staging offset:route->jobs[3].result atIndex:4];
        [encoder setBuffer:staging offset:route->streams atIndex:5];
        [encoder setBuffer:staging offset:p->status atIndex:6];
        [encoder setBuffer:staging offset:p->status + sizeof(uint32_t) atIndex:7];
        [encoder dispatchThreadgroups:MTLSizeMake(dgroups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(dthreads, 1, 1)];
        return true;
    }

    if (!fused_sel_match) {
        [encoder setBuffer:staging offset:p->matches atIndex:2];
        [encoder setBuffer:staging offset:p->ids atIndex:4];
        dispatch(linear, encoder, ResidentMatch, count * (s.k + 1));
    }
    if (prof && prof->detailed) { prof_stage(prof, command, encoder_ref, ProfMoeGateUp); encoder = *encoder_ref; }
    [encoder setBytes:&s length:sizeof(s) atIndex:0];
    [encoder setBuffer:staging offset:p->selected atIndex:1];
    [encoder setBuffer:staging offset:p->matches atIndex:2];
    [encoder setBuffer:staging offset:p->status atIndex:5];
    [encoder setBuffer:staging offset:p->status + sizeof(uint32_t) atIndex:7];
    {
        // High-occupancy R=1 S=2 x-once gate+up beats R=2 across all M=2..8 (-130..-417us).
        bool use_gu4 = (s.width % 512 != 0) && (s.hidden % 2 == 0) && count >= 2;
        uint32_t skip_sh = overlap_shared ? 1u : 0u;
        id<MTLComputePipelineState> gu = linear->pipelines[use_gu4 ? ResidentPairedGateUp4 : ResidentPairedGateUp];
        size_t threads = gu.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
        size_t gu_rows = use_gu4 ? (s.hidden / 2) : s.hidden;
        [encoder setComputePipelineState:gu];
        [encoder setBuffer:staging offset:route->jobs[6].input atIndex:3];
        [encoder setBuffer:staging offset:p->hidden atIndex:4];
        [encoder setBytes:&skip_sh length:sizeof(skip_sh) atIndex:6];
        [encoder dispatchThreads:MTLSizeMake(gu_rows * SimdWidth, count * (s.k + 1), 1)
             threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        if (prof && prof->detailed) { prof_stage(prof, command, encoder_ref, ProfMoeDown); encoder = *encoder_ref; }
        else staging_barrier(linear, encoder);
    }
    {
        bool use_r4_lp = (count >= 4 && s.hidden == 512 && (s.width & 3u) == 0u);
        id<MTLComputePipelineState> dn = linear->pipelines[use_r4_lp ? ResidentPairedDownR4 : ResidentPairedDown];
        size_t threads = dn.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
        size_t dn_rows = use_r4_lp ? (size_t)(s.width / 4)
                       : (s.hidden == 512 && (s.width & 1u) == 0u) ? (size_t)(s.width / 2)
                       : (size_t)(s.width / 4);
        [encoder setComputePipelineState:dn];
        [encoder setBytes:&s length:sizeof(s) atIndex:0];
        [encoder setBuffer:staging offset:p->selected atIndex:1];
        [encoder setBuffer:staging offset:p->matches atIndex:2];
        [encoder setBuffer:staging offset:p->hidden atIndex:3];
        [encoder setBuffer:staging offset:p->output atIndex:4];
        [encoder setBuffer:staging offset:p->status atIndex:5];
        [encoder setBuffer:staging offset:p->status + sizeof(uint32_t) atIndex:7];
        [encoder dispatchThreads:MTLSizeMake(dn_rows * SimdWidth, count * (s.k + 1), 1)
             threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        if (!defer_combine) {
            if (prof && prof->detailed) { prof_stage(prof, command, encoder_ref, ProfMoeCombine); encoder = *encoder_ref; }
            else staging_barrier(linear, encoder);
        }
    }
    if (!defer_combine) {
        id<MTLComputePipelineState> comb = linear->pipelines[ResidentCombine];
        size_t cthreads = comb.maxTotalThreadsPerThreadgroup >= 256 ? 256 : SimdWidth;
        [encoder setComputePipelineState:comb];
        [encoder setBytes:&s length:sizeof(s) atIndex:0];
        [encoder setBuffer:staging offset:p->output atIndex:1];
        [encoder setBuffer:staging offset:p->scores atIndex:2];
        [encoder setBuffer:staging offset:route->jobs[3].result atIndex:3];
        [encoder setBuffer:staging offset:route->streams atIndex:4];
        [encoder setBuffer:staging offset:p->status atIndex:5];
        [encoder setBuffer:staging offset:p->status + sizeof(uint32_t) atIndex:6];
        [encoder dispatchThreads:MTLSizeMake(count * s.width, 1, 1) threadsPerThreadgroup:MTLSizeMake(cthreads, 1, 1)];
    }
    linear->batched_dispatches += 2;
    return true;
}
