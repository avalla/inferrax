// One dense block or up to 16 selected experts and a shared expert. Each
// block is indivisible: never spill an intermediate into a split submission.
typedef struct {
    Projection jobs[3];
    const float *inputs[8];
    float *outputs[8];
    size_t count;
} SwiGluBlock;

static bool plan_swiglu(const SwiGluBlock *block, size_t cursor, size_t limit, Slice slices[3]) {
    for (size_t j = 0; j < 3; ++j) {
        const Projection *p = &block->jobs[j];
        if (!plan_direct(p, block->count, cursor, limit, &slices[j]) &&
            !plan(p->layout, p->rows, block->count, cursor, limit, &slices[j])) return false;
        cursor = slices[j].end;
    }
    return true;
}

// A common geometry allows one grid per projection, not per expert. The
// sorted input lists need not have equal lengths. The up grid consumes gate
// in place; after that, down can reuse the original input region for output.
typedef struct {
    uint64_t planes[17];
    uint32_t cols, rows, activate;
    uint32_t expert[17 * 8];
} ExpertGridShape;

static bool expert_grid(EmlxLinear *linear, id<MTLComputeCommandEncoder> encoder,
                        const SwiGluBlock *blocks, size_t count, size_t results[17]) {
    // Tier 2 on macOS 13+ permits C layout for GPU addresses in argument buffers.
    if (@available(macOS 13.0, *)) {
        if (linear->queue.device.argumentBuffersSupport != MTLArgumentBuffersTier2) return false;
    } else { return false; }
    size_t width = blocks[0].jobs[0].layout.cols, hidden = blocks[0].jobs[0].rows;
    if (count < 2 || width % 256 || hidden % 256) return false;
    size_t inputs = 0, cursor = sizeof(uint32_t), x, h;
    ExpertGridShape shape = {0};
    bool shared = false;
    for (size_t i = 0; i < count; ++i) {
        const SwiGluBlock *b = &blocks[i];
        if (b->jobs[0].layout.cols != width || b->jobs[0].rows != hidden) return false;
        for (size_t j = 0; j < 3; ++j) {
            const Projection *p = &b->jobs[j];
            Layout s = p->layout;
            if (!p->packed || s.quant_fmt != 0u || s.bits != 4 || s.group != 64 || s.format != 2) return false;
            id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)p->packed;
            if (p->packed_offset > buffer.length || buffer.length - p->packed_offset < width * hidden / 16 * 9) return false;
        }
        for (size_t r = 0; r < b->count; ++r) shape.expert[inputs++] = (uint32_t)i;
        shared |= b->count > 1;
    }
    size_t limit = MIN(linear->staging.length, (size_t)ApplyBatchBytes);
    if (!region(&cursor, width, inputs * sizeof(float), limit, &x) ||
        !region(&cursor, hidden, inputs * sizeof(float), limit, &h)) return false;
    uint8_t *storage = linear->staging.contents;
    size_t offset = x;
    for (size_t i = 0; i < count; ++i) {
        results[i] = offset;
        for (size_t r = 0; r < blocks[i].count; ++r) {
            memcpy(storage + offset, blocks[i].inputs[r], width * sizeof(float));
            offset += width * sizeof(float);
        }
    }
    id<MTLComputePipelineState> pipeline = linear->pipelines[ExpertGrid];
    size_t threads = pipeline.maxTotalThreadsPerThreadgroup >= 128 ? 128 : SimdWidth;
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:linear->staging offset:0 atIndex:2];
    for (size_t j = 0; j < 3; ++j) {
        shape.cols = blocks[0].jobs[j].layout.cols;
        shape.rows = (uint32_t)blocks[0].jobs[j].rows;
        shape.activate = j == 1;
        [encoder setBuffer:linear->staging offset:j == 2 ? h : x atIndex:0];
        [encoder setBuffer:linear->staging offset:j == 2 ? x : h atIndex:1];
        id<MTLResource> __unsafe_unretained planes[17];
        for (size_t i = 0; i < count; ++i) {
            id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)blocks[i].jobs[j].packed;
            planes[i] = buffer;
            if (@available(macOS 13.0, *)) shape.planes[i] = buffer.gpuAddress + blocks[i].jobs[j].packed_offset;
        }
        [encoder useResources:planes count:count usage:MTLResourceUsageRead];
        [encoder setBytes:&shape length:sizeof(shape) atIndex:3];
        [encoder dispatchThreads:MTLSizeMake(shape.rows * SimdWidth, inputs, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    if (shared) linear->batched_dispatches += 3;
    return true;
}

bool emlx_swiglu_apply(void *handle, const SwiGluBlock *blocks, size_t count,
                       bool *fits, char *error, size_t capacity) {
    @autoreleasepool {
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        if (!ensure_staging(linear, error, capacity)) return false;
        size_t limit = MIN(linear->staging.length, (size_t)ApplyBatchBytes);
        uint8_t *storage = linear->staging.contents;
        // Preflight every block. Only fall back before the first submission.
        *fits = false;
        size_t results[17];
        if (count > 17) return true;
        for (size_t i = 0; i < count; ++i) {
            Slice trial[3] = {0};
            if (!plan_swiglu(&blocks[i], sizeof(uint32_t), limit, trial)) return true;
        }
        *fits = true;
        size_t first = 0;
        while (first < count) {
            id<MTLCommandBuffer> command = [linear->queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (!command || !encoder) {
                report(error, capacity, @"Could not create Metal SwiGLU encoder");
                return false;
            }
            size_t cursor = sizeof(uint32_t), end = first;
            memset(storage, 0, sizeof(uint32_t));
            if (!first && expert_grid(linear, encoder, blocks, count, results)) end = count;
            for (; end < count; ++end) {
                const SwiGluBlock *b = &blocks[end];
                Slice slices[3] = {0};
                if (!plan_swiglu(b, cursor, limit, slices)) break;
                size_t bytes = b->jobs[0].layout.cols * sizeof(float);
                for (size_t r = 0; r < b->count; ++r)
                    memcpy(storage + slices[0].input + r * bytes, b->inputs[r], bytes);
                slices[1].input = slices[0].input;
                for (size_t j = 0; j < 2; ++j)
                    project(linear, encoder, &b->jobs[j], slices[j], 0, b->jobs[j].rows, b->count);
                [encoder setComputePipelineState:linear->pipelines[SwiGlu]];
                [encoder setBuffer:linear->staging offset:slices[0].result atIndex:0];
                [encoder setBuffer:linear->staging offset:slices[1].result atIndex:1];
                [encoder setBuffer:linear->staging offset:slices[2].input atIndex:2];
                [encoder setBuffer:linear->staging offset:0 atIndex:3];
                [encoder dispatchThreads:MTLSizeMake(b->jobs[0].rows * b->count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
                project(linear, encoder, &b->jobs[2], slices[2], 0, b->jobs[2].rows, b->count);
                if (b->count > 1) linear->batched_dispatches += 3;
                results[end] = slices[2].result;
                cursor = slices[2].end;
            }
            [encoder endEncoding];
            if (!complete(linear, command, error, capacity)) return false;
            if (*(uint32_t *)storage) {
                report(error, capacity, @"non-finite SwiGLU projection or activation");
                return false;
            }
            for (; first < end; ++first) {
                const SwiGluBlock *b = &blocks[first];
                size_t bytes = b->jobs[2].rows * sizeof(float);
                for (size_t r = 0; r < b->count; ++r)
                    memcpy(b->outputs[r], storage + results[first] + r * bytes, bytes);
            }
        }
        return true;
    }
}
