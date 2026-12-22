#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct { uint32_t width, hidden, experts, top_k; } Shape;
typedef struct { uint32_t expert; float weight; } Route;

enum { KernelCount = 4, BufferCount = 8, SimdWidth = 32 };

@interface EmlxMoe : NSObject {
@public
    Shape shape;
    NSData *name;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipelines[KernelCount];
    MTLSize groups[KernelCount];
    id<MTLBuffer> buffers[BufferCount];
}
@end
@implementation EmlxMoe
@end

static void report(char *error, size_t capacity, NSString *message) {
    if (error && capacity) {
        snprintf(error, capacity, "%s", message.UTF8String ?: "Metal error");
    }
}

void *emlx_create(Shape s, const char *shader_source, const float *router,
                  const uint8_t *packed, const float *scales, char *error, size_t capacity) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            report(error, capacity, @"No Metal device available");
            return NULL;
        }
        EmlxMoe *moe = [EmlxMoe new];
        const char *name = device.name.UTF8String;
        if (!moe || !name || !*name) {
            report(error, capacity, @"Could not initialize Metal device state");
            return NULL;
        }
        moe->shape = s;
        // NSString's UTF8String may expire when this autorelease pool drains.
        moe->name = [NSData dataWithBytes:name length:strlen(name) + 1];
        moe->queue = [device newCommandQueue];
        if (!moe->name || !moe->queue) {
            report(error, capacity, @"Could not allocate Metal device name or command queue");
            return NULL;
        }

        NSString *source = [NSString stringWithUTF8String:shader_source];
        MTLCompileOptions *options = [MTLCompileOptions new];
        if (!source || !options) {
            report(error, capacity, @"Could not initialize Metal shader source or options");
            return NULL;
        }
#if __MAC_OS_X_VERSION_MIN_REQUIRED >= 150000
        options.mathMode = MTLMathModeSafe;
#else
        options.fastMathEnabled = NO;
#endif
        NSError *issue = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&issue];
        if (!library) {
            report(error, capacity, issue.localizedDescription ?: @"Metal shader compilation failed");
            return NULL;
        }
        NSString *kernels[KernelCount] = {@"router_logits", @"select_experts", @"gate_up", @"down_mix"};
        moe->groups[0] = MTLSizeMake(s.experts, 1, 1);
        moe->groups[1] = MTLSizeMake(1, 1, 1);
        moe->groups[2] = MTLSizeMake(s.hidden, s.top_k, 1);
        moe->groups[3] = MTLSizeMake(s.width, 1, 1);
        for (NSUInteger i = 0; i < KernelCount; ++i) {
            id<MTLFunction> fn = [library newFunctionWithName:kernels[i]];
            if (!fn) {
                report(error, capacity, [NSString stringWithFormat:@"Missing Metal kernel %@", kernels[i]]);
                return NULL;
            }
            id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:fn error:&issue];
            if (!pipeline) {
                report(error, capacity, issue.localizedDescription ?: @"Metal pipeline creation failed");
                return NULL;
            }
            if (pipeline.threadExecutionWidth != SimdWidth || pipeline.maxTotalThreadsPerThreadgroup < SimdWidth) {
                report(error, capacity, @"Metal kernels require 32-thread SIMD groups");
                return NULL;
            }
            moe->pipelines[i] = pipeline;
        }

        // The indices match the shared buffer bindings in all four kernels.
        size_t n = (size_t)3 * s.width * s.hidden * s.experts;
        size_t lengths[BufferCount] = {
            s.width * sizeof(float), s.experts * s.width * sizeof(float),
            n / 2, n / 32 * sizeof(float), s.experts * sizeof(float),
            s.top_k * sizeof(Route), s.top_k * s.hidden * sizeof(float), s.width * sizeof(float)
        };
        const void *initial[BufferCount] = {[1] = router, [2] = packed, [3] = scales};
        for (NSUInteger i = 0; i < BufferCount; ++i) {
            if (lengths[i] > device.maxBufferLength) {
                report(error, capacity, @"Model exceeds Metal device buffer length limit");
                return NULL;
            }
            moe->buffers[i] = initial[i]
                ? [device newBufferWithBytes:initial[i] length:lengths[i] options:MTLResourceStorageModeShared]
                : [device newBufferWithLength:lengths[i] options:MTLResourceStorageModeShared];
            if (!moe->buffers[i]) {
                report(error, capacity, [NSString stringWithFormat:@"Could not allocate Metal buffer %zu", i]);
                return NULL;
            }
        }
        return (__bridge_retained void *)moe;
    }
}

bool emlx_forward(void *handle, const float *input, float *output, char *error, size_t capacity) {
    @autoreleasepool {
        EmlxMoe *moe = (__bridge EmlxMoe *)handle;
        id<MTLCommandBuffer> command = [moe->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!command || !encoder) {
            report(error, capacity, @"Could not create Metal command buffer or compute encoder");
            return false;
        }
        size_t bytes = moe->shape.width * sizeof(float);
        memcpy(moe->buffers[0].contents, input, bytes);
        for (NSUInteger i = 0; i < BufferCount; ++i) {
            [encoder setBuffer:moe->buffers[i] offset:0 atIndex:i];
        }
        [encoder setBytes:&moe->shape length:sizeof(Shape) atIndex:BufferCount];
        // A serial encoder orders the dependent dispatches without a CPU round trip.
        for (NSUInteger i = 0; i < KernelCount; ++i) {
            [encoder setComputePipelineState:moe->pipelines[i]];
            [encoder dispatchThreadgroups:moe->groups[i] threadsPerThreadgroup:MTLSizeMake(SimdWidth, 1, 1)];
        }
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            report(error, capacity, command.error.localizedDescription ?: @"Metal command failed");
            return false;
        }
        memcpy(output, moe->buffers[7].contents, bytes);
        return true;
    }
}

const char *emlx_device_name(void *handle) {
    @autoreleasepool {
        EmlxMoe *moe = (__bridge EmlxMoe *)handle;
        return moe->name.bytes;
    }
}

void emlx_destroy(void *handle) {
    @autoreleasepool {
        (void)(__bridge_transfer EmlxMoe *)handle;
    }
}
