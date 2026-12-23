// Native Metal 4 (macOS 26+) command queue, residency set, argument table, and
// compute encoder adapter shared across all eMLX models (Qwen4, Qwen3.5, Mistral5, DFlash2).
// Included from native/linear.m; gracefully degrades to Metal 3 on older macOS or EMLX_MTL4=0.

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000

#include <os/lock.h>
#include <sched.h>

typedef struct {
    uintptr_t key;
    uint64_t gpu_addr;
} Mtl4ResEntry;

@class EmlxMtl4State;

static inline bool emlx_mtl4_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char *env = getenv("EMLX_MTL4");
        const char *ver = getenv("EMLX_METAL_VERSION");
        bool force3 = ver && (ver[0] == '3');
        enabled = ((env && env[0] == '0' && env[1] == '\0') || force3) ? 0 : 1;
    }
    return enabled != 0;
}

static inline bool emlx_mtl4_poll_enabled(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *env = getenv("EMLX_MTL4_POLL");
        mode = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
    }
    return mode != 0;
}

API_AVAILABLE(macos(26.0))
static inline MTL4VisibilityOptions emlx_mtl4_vis_option(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *env = getenv("EMLX_MTL4_VIS");
        mode = (env && strcmp(env, "none") == 0) ? 0 : 1;
    }
    return mode ? MTL4VisibilityOptionDevice : MTL4VisibilityOptionNone;
}

static os_unfair_lock gMtl4RegLock = OS_UNFAIR_LOCK_INIT;
static EmlxMtl4State *__unsafe_unretained gMtl4Reg[64];
static size_t gMtl4RegCount = 0;

API_AVAILABLE(macos(26.0))
@interface EmlxMtl4Encoder : NSObject {
@public
    __unsafe_unretained EmlxMtl4State *state;
    id<MTL4ComputeCommandEncoder> enc4;
    id<MTL4ArgumentTable> arg_table;
    __unsafe_unretained id<MTLComputePipelineState> cur_pso;
    uint64_t bound_base[16];
    MTL4VisibilityOptions vis_opt;
}
- (MTLDispatchType)dispatchType;
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state;
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index;
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index;
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup;
- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup;
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained *)resources count:(NSUInteger)count;
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope;
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage;
- (void)useResources:(const id<MTLResource> __unsafe_unretained *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage;
- (void)endEncoding;
@end

API_AVAILABLE(macos(26.0))
@interface EmlxMtl4State : NSObject {
@public
    id<MTL4CommandQueue> q4;
    id<MTLResidencySet> res_set;
    os_unfair_lock res_lock;
    Mtl4ResEntry *res_tab;
    size_t res_cap;
    size_t res_count;
    bool res_dirty;

    id<MTL4CommandAllocator> alloc[2];
    id<MTL4CommandBuffer> cb[2];
    id<MTL4ArgumentTable> arg_table;
    id<MTLBuffer> uniforms;
    uint8_t *u_ptr;
    uint64_t u_gpu;
    size_t u_cap;
    size_t u_cursor;
    bool overflow;

    id<MTL4CommandAllocator> repair_alloc;
    id<MTL4CommandBuffer> repair_cb;
    id<MTL4ArgumentTable> repair_at;
    id<MTLBuffer> repair_uniforms;
    uint8_t *ru_ptr;
    uint64_t ru_gpu;
    size_t ru_cap;

    id<MTLSharedEvent> ev;
    uint64_t ev_val;
    uint64_t repair_ev_val;

    EmlxMtl4Encoder *enc_adapter;
}
@end

API_AVAILABLE(macos(26.0))
static inline size_t mtl4_hash_ptr(uintptr_t key, size_t mask) {
    return (size_t)(((uint64_t)(key >> 4) * 11400714819323198485ULL) & (uint64_t)mask);
}

API_AVAILABLE(macos(26.0))
static bool mtl4_res_grow(EmlxMtl4State *m4) {
    size_t new_cap = m4->res_cap ? (m4->res_cap * 2) : 4096;
    Mtl4ResEntry *nt = (Mtl4ResEntry *)calloc(new_cap, sizeof(Mtl4ResEntry));
    if (!nt) return false;
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < m4->res_cap; ++i) {
        if (m4->res_tab[i].key) {
            size_t slot = mtl4_hash_ptr(m4->res_tab[i].key, mask);
            while (nt[slot].key) slot = (slot + 1) & mask;
            nt[slot] = m4->res_tab[i];
        }
    }
    free(m4->res_tab);
    m4->res_tab = nt;
    m4->res_cap = new_cap;
    return true;
}

API_AVAILABLE(macos(26.0))
static inline uint64_t mtl4_ensure_resident(EmlxMtl4State *m4, id<MTLBuffer> buf) {
    if (!buf) return 0;
    uintptr_t key = (uintptr_t)(__bridge void *)buf;
    os_unfair_lock_lock(&m4->res_lock);
    size_t mask = m4->res_cap - 1;
    size_t slot = mtl4_hash_ptr(key, mask);
    while (m4->res_tab[slot].key) {
        if (m4->res_tab[slot].key == key) {
            uint64_t addr = m4->res_tab[slot].gpu_addr;
            os_unfair_lock_unlock(&m4->res_lock);
            return addr;
        }
        slot = (slot + 1) & mask;
    }
    if ((m4->res_count + 1) * 2 >= m4->res_cap) {
        if (!mtl4_res_grow(m4)) {
            os_unfair_lock_unlock(&m4->res_lock);
            return buf.gpuAddress;
        }
        mask = m4->res_cap - 1;
        slot = mtl4_hash_ptr(key, mask);
        while (m4->res_tab[slot].key) slot = (slot + 1) & mask;
    }
    uint64_t addr = buf.gpuAddress;
    m4->res_tab[slot].key = key;
    m4->res_tab[slot].gpu_addr = addr;
    ++m4->res_count;
    [m4->res_set addAllocation:buf];
    m4->res_dirty = true;
    os_unfair_lock_unlock(&m4->res_lock);
    return addr;
}

API_AVAILABLE(macos(26.0))
static inline void mtl4_flush_residency(EmlxMtl4State *m4) {
    os_unfair_lock_lock(&m4->res_lock);
    if (m4->res_dirty) {
        [m4->res_set commit];
        m4->res_dirty = false;
    }
    os_unfair_lock_unlock(&m4->res_lock);
}

API_AVAILABLE(macos(26.0))
static void mtl4_state_untrack(EmlxMtl4State *m4, id<MTLBuffer> buf) {
    uintptr_t key = (uintptr_t)(__bridge void *)buf;
    os_unfair_lock_lock(&m4->res_lock);
    if (!m4->res_tab || !m4->res_cap) {
        os_unfair_lock_unlock(&m4->res_lock);
        return;
    }
    size_t mask = m4->res_cap - 1;
    size_t slot = mtl4_hash_ptr(key, mask);
    bool found = false;
    while (m4->res_tab[slot].key) {
        if (m4->res_tab[slot].key == key) {
            found = true;
            break;
        }
        slot = (slot + 1) & mask;
    }
    if (found) {
        // Drain any in-flight async Delta repair before removing a buffer from residency.
        if (m4->repair_ev_val > 0 && m4->ev.signaledValue < m4->repair_ev_val) {
            uint64_t target = m4->repair_ev_val;
            os_unfair_lock_unlock(&m4->res_lock);
            [m4->ev waitUntilSignaledValue:target timeoutMS:60000];
            os_unfair_lock_lock(&m4->res_lock);
            // Re-locate slot after re-acquiring lock.
            mask = m4->res_cap - 1;
            slot = mtl4_hash_ptr(key, mask);
            found = false;
            while (m4->res_tab[slot].key) {
                if (m4->res_tab[slot].key == key) { found = true; break; }
                slot = (slot + 1) & mask;
            }
        }
        if (found) {
            // Tombstone-free backward-shift deletion.
            size_t empty = slot;
            size_t next = (slot + 1) & mask;
            while (m4->res_tab[next].key) {
                size_t ideal = mtl4_hash_ptr(m4->res_tab[next].key, mask);
                if (((next - ideal) & mask) >= ((next - empty) & mask)) {
                    m4->res_tab[empty] = m4->res_tab[next];
                    empty = next;
                }
                next = (next + 1) & mask;
            }
            m4->res_tab[empty].key = 0;
            m4->res_tab[empty].gpu_addr = 0;
            --m4->res_count;
            [m4->res_set removeAllocation:buf];
            [m4->res_set commit];
            m4->res_dirty = false;
        }
    }
    os_unfair_lock_unlock(&m4->res_lock);
}

API_AVAILABLE(macos(26.0))
static void mtl4_register_state(EmlxMtl4State *m4) {
    os_unfair_lock_lock(&gMtl4RegLock);
    if (gMtl4RegCount < 64) {
        gMtl4Reg[gMtl4RegCount++] = m4;
    }
    os_unfair_lock_unlock(&gMtl4RegLock);
}

API_AVAILABLE(macos(26.0))
static void mtl4_unregister_state(EmlxMtl4State *m4) {
    os_unfair_lock_lock(&gMtl4RegLock);
    for (size_t i = 0; i < gMtl4RegCount; ++i) {
        if (gMtl4Reg[i] == m4) {
            gMtl4Reg[i] = gMtl4Reg[--gMtl4RegCount];
            gMtl4Reg[gMtl4RegCount] = nil;
            break;
        }
    }
    os_unfair_lock_unlock(&gMtl4RegLock);
}

@implementation EmlxMtl4Encoder
- (MTLDispatchType)dispatchType {
    return MTLDispatchTypeConcurrent;
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)pso {
    if (pso != cur_pso) {
        cur_pso = pso;
        [enc4 setComputePipelineState:pso];
    }
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    uint64_t base = mtl4_ensure_resident(state, buffer);
    if (index < 16) bound_base[index] = base;
    [arg_table setAddress:(base + offset) atIndex:index];
}
- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index < 16) {
        [arg_table setAddress:(bound_base[index] + offset) atIndex:index];
    }
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index {
    size_t aligned = (length + 15u) & ~(size_t)15u;
    if (state->u_cursor + aligned > state->u_cap) {
        state->overflow = true;
        return;
    }
    size_t off = state->u_cursor;
    state->u_cursor += aligned;
    memcpy(state->u_ptr + off, bytes, length);
    uint64_t addr = state->u_gpu + off;
    if (index < 16) bound_base[index] = addr;
    [arg_table setAddress:addr atIndex:index];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    [enc4 setThreadgroupMemoryLength:length atIndex:index];
}
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    [enc4 dispatchThreadgroups:threadgroupsPerGrid threadsPerThreadgroup:threadsPerThreadgroup];
}
- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    [enc4 dispatchThreads:threadsPerGrid threadsPerThreadgroup:threadsPerThreadgroup];
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained *)resources count:(NSUInteger)count {
    (void)resources;
    (void)count;
    [enc4 barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:vis_opt];
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    (void)scope;
    [enc4 barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:vis_opt];
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    (void)usage;
    if (resource) (void)mtl4_ensure_resident(state, (id<MTLBuffer>)resource);
}
- (void)useResources:(const id<MTLResource> __unsafe_unretained *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage {
    (void)usage;
    for (NSUInteger i = 0; i < count; ++i) {
        if (resources[i]) (void)mtl4_ensure_resident(state, (id<MTLBuffer>)resources[i]);
    }
}
- (void)endEncoding {
    if (enc4) {
        [enc4 endEncoding];
        enc4 = nil;
        cur_pso = nil;
    }
}
@end

@implementation EmlxMtl4State
- (void)dealloc {
    mtl4_unregister_state(self);
    if (ev && ev_val > 0 && ev.signaledValue < ev_val) {
        [ev waitUntilSignaledValue:ev_val timeoutMS:5000];
    }
    if (res_set) {
        [res_set endResidency];
        if (q4) [q4 removeResidencySet:res_set];
    }
    free(res_tab);
    res_tab = NULL;
}
@end

API_AVAILABLE(macos(26.0))
static EmlxMtl4State *mtl4_state_create(id<MTLDevice> device, size_t uniform_bytes, bool with_repair) {
    if (!device || !emlx_mtl4_enabled()) return nil;
    id<MTL4CommandQueue> q4 = [device newMTL4CommandQueue];
    if (!q4) return nil;
    NSError *err = nil;
    MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
    rsd.initialCapacity = 1024;
    id<MTLResidencySet> rset = [device newResidencySetWithDescriptor:rsd error:&err];
    if (!rset) return nil;
    [rset requestResidency];
    [q4 addResidencySet:rset];

    MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
    atd.maxBufferBindCount = 16;
    id<MTL4ArgumentTable> at = [device newArgumentTableWithDescriptor:atd error:&err];
    if (!at) { [rset endResidency]; [q4 removeResidencySet:rset]; return nil; }

    id<MTL4CommandAllocator> a0 = [device newCommandAllocator];
    id<MTL4CommandAllocator> a1 = [device newCommandAllocator];
    id<MTL4CommandBuffer> c0 = [device newCommandBuffer];
    id<MTL4CommandBuffer> c1 = [device newCommandBuffer];
    id<MTLBuffer> uni = [device newBufferWithLength:uniform_bytes
                                            options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    id<MTLSharedEvent> ev = [device newSharedEvent];
    if (!a0 || !a1 || !c0 || !c1 || !uni || !ev) {
        [rset endResidency];
        [q4 removeResidencySet:rset];
        return nil;
    }

    EmlxMtl4State *m4 = [EmlxMtl4State new];
    if (!m4) { [rset endResidency]; [q4 removeResidencySet:rset]; return nil; }
    m4->q4 = q4;
    m4->res_set = rset;
    m4->res_lock = OS_UNFAIR_LOCK_INIT;
    m4->res_cap = 4096;
    m4->res_tab = (Mtl4ResEntry *)calloc(m4->res_cap, sizeof(Mtl4ResEntry));
    m4->res_count = 0;
    m4->res_dirty = false;
    m4->alloc[0] = a0;
    m4->alloc[1] = a1;
    m4->cb[0] = c0;
    m4->cb[1] = c1;
    m4->arg_table = at;
    m4->uniforms = uni;
    m4->u_ptr = (uint8_t *)uni.contents;
    m4->u_gpu = uni.gpuAddress;
    m4->u_cap = uniform_bytes;
    m4->u_cursor = 0;
    m4->overflow = false;
    m4->ev = ev;
    m4->ev_val = 0;
    m4->repair_ev_val = 0;
    if (!m4->res_tab) { return nil; }

    (void)mtl4_ensure_resident(m4, uni);

    if (with_repair) {
        MTL4ArgumentTableDescriptor *ratd = [MTL4ArgumentTableDescriptor new];
        ratd.maxBufferBindCount = 8;
        m4->repair_at = [device newArgumentTableWithDescriptor:ratd error:&err];
        m4->repair_alloc = [device newCommandAllocator];
        m4->repair_cb = [device newCommandBuffer];
        m4->repair_uniforms = [device newBufferWithLength:(64u << 10)
                                                  options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!m4->repair_at || !m4->repair_alloc || !m4->repair_cb || !m4->repair_uniforms) {
            return nil;
        }
        m4->ru_ptr = (uint8_t *)m4->repair_uniforms.contents;
        m4->ru_gpu = m4->repair_uniforms.gpuAddress;
        m4->ru_cap = 64u << 10;
        (void)mtl4_ensure_resident(m4, m4->repair_uniforms);
    }

    EmlxMtl4Encoder *adapter = [EmlxMtl4Encoder new];
    adapter->state = m4;
    adapter->arg_table = at;
    adapter->vis_opt = emlx_mtl4_vis_option();
    m4->enc_adapter = adapter;

    mtl4_flush_residency(m4);
    mtl4_register_state(m4);
    return m4;
}

API_AVAILABLE(macos(26.0))
static inline id<MTL4ComputeCommandEncoder> mtl4_begin_cb(EmlxMtl4State *m4, int slot) {
    [m4->alloc[slot] reset];
    [m4->cb[slot] beginCommandBufferWithAllocator:m4->alloc[slot]];
    id<MTL4ComputeCommandEncoder> enc4 = [m4->cb[slot] computeCommandEncoder];
    if (!enc4) {
        [m4->cb[slot] endCommandBuffer];
        return nil;
    }
    [enc4 setArgumentTable:m4->arg_table];
    [enc4 barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                     beforeStages:(MTLStageDispatch | MTLStageBlit)
                visibilityOptions:MTL4VisibilityOptionDevice];
    m4->enc_adapter->enc4 = enc4;
    m4->enc_adapter->cur_pso = nil;
    return enc4;
}

API_AVAILABLE(macos(26.0))
static inline void mtl4_commit_cb(EmlxMtl4State *m4, int slot, MTL4CommitOptions *opts) {
    if (m4->enc_adapter->enc4) {
        [m4->enc_adapter endEncoding];
    }
    [m4->cb[slot] endCommandBuffer];
    mtl4_flush_residency(m4);
    id<MTL4CommandBuffer> arr[1] = { m4->cb[slot] };
    if (opts) [m4->q4 commit:arr count:1 options:opts];
    else [m4->q4 commit:arr count:1];
}

API_AVAILABLE(macos(26.0))
static inline bool mtl4_signal_and_wait(EmlxMtl4State *m4, uint64_t *waits_counter,
                                        char *error, size_t capacity) {
    uint64_t val = ++m4->ev_val;
    [m4->q4 signalEvent:m4->ev value:val];
    if (waits_counter) ++(*waits_counter);
    if (emlx_mtl4_poll_enabled()) {
        // Yield-poll low-latency decode/verify passes (<= 20 ms) to avoid ~75 us
        // Mach interrupt wakeup jitter; fall back to kernel blocking wait on long prefills.
        double poll_deadline = CFAbsoluteTimeGetCurrent() + 0.020;
        uint32_t spins = 0;
        while (m4->ev.signaledValue < val) {
            if ((++spins & 63u) == 0u && CFAbsoluteTimeGetCurrent() >= poll_deadline) {
                if (![m4->ev waitUntilSignaledValue:val timeoutMS:60000]) {
                    report(error, capacity, @"Metal 4 command timed out");
                    return false;
                }
                break;
            }
            sched_yield();
        }
        return true;
    }
    if (![m4->ev waitUntilSignaledValue:val timeoutMS:60000]) {
        report(error, capacity, @"Metal 4 command timed out");
        return false;
    }
    return true;
}

API_AVAILABLE(macos(26.0))
static inline void mtl4_drain_repair(EmlxMtl4State *m4) {
    if (m4 && m4->repair_ev_val > 0 && m4->ev.signaledValue < m4->repair_ev_val) {
        [m4->ev waitUntilSignaledValue:m4->repair_ev_val timeoutMS:60000];
    }
}

#endif // __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000

static inline void mtl4_untrack_buffer(id<MTLBuffer> buf) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (!buf) return;
    if (@available(macOS 26.0, *)) {
        os_unfair_lock_lock(&gMtl4RegLock);
        for (size_t i = 0; i < gMtl4RegCount; ++i) {
            mtl4_state_untrack(gMtl4Reg[i], buf);
        }
        os_unfair_lock_unlock(&gMtl4RegLock);
    }
#else
    (void)buf;
#endif
}
