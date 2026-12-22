// Zero-overhead opt-in GPU stage profiler (activated only when EMLX_PROFILE=1 or 2).
// Mode 1: per-stage hardware GPUTimestamp breakdown via MTLCounterSampleBuffer,
//         reporting both the cleanest (lowest GPU time) full pass and per-stage
//         minimums across all warm passes per batch count.
// Mode 2: unperturbed per-CB GPU/CPU/wall timing without splitting encoders.

typedef enum {
    ProfPle = 0,
    ProfHcNormAttn,
    ProfHcDownAttn,
    ProfHcUpAttn,
    ProfAttnInProj,
    ProfDeltaAttn,
    ProfGqaAttn,
    ProfAttnOutProj,
    ProfHcNormMlp,
    ProfHcDownMlp,
    ProfHcUpMlp,
    ProfRouterProj,
    ProfMoeSelect,
    ProfMoeGateUp,
    ProfMoeDown,
    ProfMoeCombine,
    ProfFinalMixer,
    ProfLmHead,
    ProfGreedy,
    ProfStageCount
} ProfStage;

static const char *const kProfStageNames[ProfStageCount] = {
    "ple", "hc_norm_attn", "hc_down_attn", "hc_up_attn", "attn_in_proj",
    "delta_attn", "gqa_attn", "attn_out_proj", "hc_norm_mlp", "hc_down_mlp",
    "hc_up_mlp", "router_proj", "moe_select", "moe_gate_up", "moe_down",
    "moe_combine", "final_mixer", "lm_head", "greedy"
};

static int emlx_profile_mode(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *env = getenv("EMLX_PROFILE");
        mode = (env && env[0]) ? atoi(env) : 0;
    }
    return mode;
}

enum { ProfMaxMarks = 1024 };

typedef struct {
    __unsafe_unretained id<MTLCounterSampleBuffer> csb;
    uint8_t stages[ProfMaxMarks];
    uint32_t count;
    bool detailed;
    void *const *slabs;
    size_t slab_count;
} ProfCtx;

typedef struct {
    uint32_t samples;
    double best_gpu_ms;
    double best_wall_ms;
    double best_encode_ms;
    double sum_gpu_ms;
    double sum_wall_ms;
    double best_active_ms;
    double best_gap_ms;
    double best_stage_ms[ProfStageCount];
    double min_stage_ms[ProfStageCount];
    double sum_stage_ms[ProfStageCount];
    uint32_t stage_calls[ProfStageCount];
} ProfBucket;

static ProfBucket gProfBuckets[17];
static bool gProfAtexitRegistered = false;

static void prof_print_summary(void) {
    for (size_t c = 1; c <= 16; ++c) {
        ProfBucket *b = &gProfBuckets[c];
        if (!b->samples) continue;
        fprintf(stderr,
                "\n=== [EMLX_PROFILE SUMMARY] count=%zu samples=%u best_gpu=%.3fms best_wall=%.3fms avg_gpu=%.3fms avg_wall=%.3fms best_encode=%.3fms ===\n",
                c, b->samples, b->best_gpu_ms, b->best_wall_ms,
                b->sum_gpu_ms / (double)b->samples, b->sum_wall_ms / (double)b->samples, b->best_encode_ms);
        if (b->best_active_ms > 0.0) {
            fprintf(stderr, "  best pass: active=%.3fms gap=%.3fms (%.1f%%)\n",
                    b->best_active_ms, b->best_gap_ms,
                    b->best_gpu_ms > 0.0 ? 100.0 * b->best_gap_ms / b->best_gpu_ms : 0.0);
            double sum_min = 0.0;
            for (int s = 0; s < ProfStageCount; ++s) {
                if (!b->stage_calls[s]) continue;
                sum_min += b->min_stage_ms[s];
            }
            fprintf(stderr, "  %-14s %5s | %8s %6s %7s | %8s %6s | %8s\n",
                    "stage", "calls", "best_ms", "pct", "us/call", "min_ms", "min%", "avg_ms");
            for (int s = 0; s < ProfStageCount; ++s) {
                if (!b->stage_calls[s]) continue;
                double bms = b->best_stage_ms[s];
                double mms = b->min_stage_ms[s];
                double ams = b->sum_stage_ms[s] / (double)b->samples;
                fprintf(stderr, "  %-14s %5u | %7.3fms %5.1f%% %6.1fus | %7.3fms %5.1f%% | %7.3fms\n",
                        kProfStageNames[s], b->stage_calls[s],
                        bms, b->best_gpu_ms > 0.0 ? 100.0 * bms / b->best_gpu_ms : 0.0,
                        bms * 1000.0 / (double)b->stage_calls[s],
                        mms, sum_min > 0.0 ? 100.0 * mms / sum_min : 0.0, ams);
            }
            fprintf(stderr, "  %-14s %5s | %7.3fms %5.1f%% %7s | %7.3fms\n",
                    "SUM(active)", "", b->best_active_ms,
                    b->best_gpu_ms > 0.0 ? 100.0 * b->best_active_ms / b->best_gpu_ms : 0.0, "", sum_min);
        }
    }
}

static void prof_ensure_atexit(void) {
    if (!gProfAtexitRegistered) {
        gProfAtexitRegistered = true;
        atexit(prof_print_summary);
    }
}

static id<MTLCounterSampleBuffer> prof_shared_csb(id<MTLDevice> device) {
    static id<MTLCounterSampleBuffer> csb = nil;
    static bool tried = false;
    if (!tried) {
        tried = true;
        if ([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            id<MTLCounterSet> ts_set = nil;
            for (id<MTLCounterSet> cs in device.counterSets) {
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                    ts_set = cs;
                    break;
                }
            }
            if (ts_set) {
                MTLCounterSampleBufferDescriptor *desc = [MTLCounterSampleBufferDescriptor new];
                desc.counterSet = ts_set;
                desc.storageMode = MTLStorageModeShared;
                desc.sampleCount = ProfMaxMarks * 2;
                csb = [device newCounterSampleBufferWithDescriptor:desc error:nil];
            }
        }
    }
    return csb;
}

static void prof_begin(ProfCtx *p, id<MTLDevice> device, void *const *slabs, size_t slab_count) {
    p->csb = nil;
    p->count = 0;
    p->detailed = false;
    p->slabs = NULL;
    p->slab_count = 0;
    if (emlx_profile_mode() == 1) {
        p->csb = prof_shared_csb(device);
        p->detailed = (p->csb != nil);
        p->slabs = slabs;
        p->slab_count = slab_count;
    }
}

static void prof_use_slabs(id<MTLComputeCommandEncoder> encoder, void *const *ptrs, size_t count) {
    id<MTLResource> __unsafe_unretained batch[256];
    for (size_t done = 0; done < count;) {
        size_t take = MIN(count - done, (size_t)256);
        for (size_t i = 0; i < take; ++i) batch[i] = (__bridge id<MTLResource>)ptrs[done + i];
        [encoder useResources:batch count:take usage:MTLResourceUsageRead];
        done += take;
    }
}

static void prof_stage(ProfCtx *p, id<MTLCommandBuffer> cmd, id<MTLComputeCommandEncoder> *enc_ref,
                       ProfStage stage) {
    if (!p || !p->detailed || !cmd || p->count >= ProfMaxMarks) return;
    if (*enc_ref) {
        [*enc_ref endEncoding];
        *enc_ref = nil;
    }
    MTLComputePassDescriptor *desc = [MTLComputePassDescriptor computePassDescriptor];
    desc.dispatchType = MTLDispatchTypeConcurrent;
    desc.sampleBufferAttachments[0].sampleBuffer = p->csb;
    desc.sampleBufferAttachments[0].startOfEncoderSampleIndex = p->count * 2;
    desc.sampleBufferAttachments[0].endOfEncoderSampleIndex = p->count * 2 + 1;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDescriptor:desc];
    if (!enc) return;
    if (p->slab_count && p->slabs) {
        prof_use_slabs(enc, p->slabs, p->slab_count);
    }
    p->stages[p->count++] = (uint8_t)stage;
    *enc_ref = enc;
}

static void prof_record_mode2(size_t batch_count, double wall_ms, double encode_ms, double gpu_span) {
    if (batch_count == 0 || batch_count > 16) return;
    prof_ensure_atexit();
    ProfBucket *b = &gProfBuckets[batch_count];
    if (!b->samples || gpu_span < b->best_gpu_ms) {
        b->best_gpu_ms = gpu_span;
        b->best_wall_ms = wall_ms;
        b->best_encode_ms = encode_ms;
    }
    b->sum_gpu_ms += gpu_span;
    b->sum_wall_ms += wall_ms;
    b->samples += 1;
}

static void prof_record_detailed(ProfCtx *p, size_t batch_count, double wall_ms,
                                 double encode_ms, double gpu_total_ms) {
    if (!p || !p->detailed || !p->count || batch_count == 0 || batch_count > 16) return;
    if (gpu_total_ms <= 0.0 || gpu_total_ms > 5000.0) return;
    NSData *data = [p->csb resolveCounterRange:NSMakeRange(0, p->count * 2)];
    if (!data || data.length < p->count * 2 * sizeof(MTLCounterResultTimestamp)) return;
    const MTLCounterResultTimestamp *ts = (const MTLCounterResultTimestamp *)data.bytes;
    uint64_t t_first = UINT64_MAX, t_last = 0;
    uint64_t stage_ticks[ProfStageCount] = {0};
    uint32_t stage_calls[ProfStageCount] = {0};
    uint64_t sum_ticks = 0;
    for (uint32_t i = 0; i < p->count; ++i) {
        uint64_t a = ts[i * 2].timestamp;
        uint64_t b = ts[i * 2 + 1].timestamp;
        if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a) continue;
        if (a < t_first) t_first = a;
        if (b > t_last) t_last = b;
        uint64_t dt = b - a;
        uint8_t st = p->stages[i];
        if (st < ProfStageCount) {
            stage_ticks[st] += dt;
            stage_calls[st] += 1;
        }
        sum_ticks += dt;
    }
    if (t_last <= t_first) return;
    double span_ticks = (double)(t_last - t_first);
    double ticks_to_ms = gpu_total_ms / span_ticks;
    double active_ms = (double)sum_ticks * ticks_to_ms;
    double gap_ms = (span_ticks - (double)sum_ticks) * ticks_to_ms;

    prof_ensure_atexit();
    ProfBucket *b = &gProfBuckets[batch_count];
    bool is_best = (!b->samples || gpu_total_ms < b->best_gpu_ms);
    if (is_best) {
        b->best_gpu_ms = gpu_total_ms;
        b->best_wall_ms = wall_ms;
        b->best_encode_ms = encode_ms;
        b->best_active_ms = active_ms;
        b->best_gap_ms = gap_ms;
    }
    for (int s = 0; s < ProfStageCount; ++s) {
        if (!stage_calls[s]) continue;
        double ms = (double)stage_ticks[s] * ticks_to_ms;
        if (!b->samples || ms < b->min_stage_ms[s] || b->stage_calls[s] == 0) {
            b->min_stage_ms[s] = ms;
        }
        b->sum_stage_ms[s] += ms;
        if (is_best) {
            b->best_stage_ms[s] = ms;
            b->stage_calls[s] = stage_calls[s];
        }
    }
    b->sum_gpu_ms += gpu_total_ms;
    b->sum_wall_ms += wall_ms;
    b->samples += 1;
}
