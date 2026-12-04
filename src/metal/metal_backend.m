#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../kernels.h"

struct ai_metal_ctx {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> pso_matvec_f32;
    id<MTLComputePipelineState> pso_matvec_q8_0;
    id<MTLComputePipelineState> pso_rmsnorm_f32;
    char device_name[128];
};

struct ai_metal_buf {
    id<MTLBuffer> buf;
};

typedef struct {
    uint32_t rows;
    uint32_t cols;
} metal_matvec_params_t;

typedef struct {
    uint32_t n;
    float eps;
} metal_rmsnorm_params_t;

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name)
{
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "metal: function %s not found\n", [name UTF8String]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "metal: pipeline %s failed: %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
    }
    return pso;
}

ai_metal_ctx *ai_metal_init(const char *shader_path)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "metal: no default Metal device found\n");
            return NULL;
        }

        NSError *err = nil;
        NSString *path = [NSString stringWithUTF8String:shader_path];
        NSString *src = [NSString stringWithContentsOfFile:path
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            fprintf(stderr, "metal: failed to read %s: %s\n",
                    shader_path, [[err localizedDescription] UTF8String]);
            return NULL;
        }

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "metal: shader compile failed:\n%s\n",
                    [[err localizedDescription] UTF8String]);
            return NULL;
        }

        ai_metal_ctx *ctx = calloc(1, sizeof(*ctx));
        ctx->device = dev;
        ctx->queue = [dev newCommandQueue];
        ctx->library = lib;
        ctx->pso_matvec_f32 = make_pso(dev, lib, @"matvec_f32_kernel");
        ctx->pso_matvec_q8_0 = make_pso(dev, lib, @"matvec_q8_0_f32_kernel");
        ctx->pso_rmsnorm_f32 = make_pso(dev, lib, @"rmsnorm_f32_kernel");

        const char *name = [[dev name] UTF8String];
        snprintf(ctx->device_name, sizeof(ctx->device_name), "%s", name ? name : "Apple GPU");

        if (!ctx->queue || !ctx->pso_matvec_f32 || !ctx->pso_matvec_q8_0 || !ctx->pso_rmsnorm_f32) {
            ai_metal_free(ctx);
            return NULL;
        }
        return ctx;
    }
}

void ai_metal_free(ai_metal_ctx *ctx)
{
    if (!ctx) return;
    @autoreleasepool {
        ctx->pso_rmsnorm_f32 = nil;
        ctx->pso_matvec_q8_0 = nil;
        ctx->pso_matvec_f32 = nil;
        ctx->library = nil;
        ctx->queue = nil;
        ctx->device = nil;
        free(ctx);
    }
}

const char *ai_metal_device_name(const ai_metal_ctx *ctx)
{
    return ctx ? ctx->device_name : "none";
}

ai_metal_buf *ai_metal_buf_alloc(ai_metal_ctx *ctx, size_t bytes)
{
    if (!ctx) return NULL;
    if (bytes == 0) bytes = 16;
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithLength:bytes
                                                   options:MTLResourceStorageModeShared];
        if (!b) return NULL;
        ai_metal_buf *wrap = calloc(1, sizeof(*wrap));
        wrap->buf = b;
        return wrap;
    }
}

void *ai_metal_buf_ptr(ai_metal_buf *buf)
{
    return buf ? [buf->buf contents] : NULL;
}

void ai_metal_buf_free(ai_metal_buf *buf)
{
    if (!buf) return;
    @autoreleasepool {
        buf->buf = nil;
        free(buf);
    }
}

static int run_matvec_batched(ai_metal_ctx *ctx, id<MTLComputePipelineState> pso,
                              ai_metal_buf *y, ai_metal_buf *W, ai_metal_buf *x,
                              size_t rows, size_t cols, int reps, double *gpu_sec)
{
    if (!ctx || !pso || reps <= 0) return -1;
    if (rows == 0) {
        if (gpu_sec) *gpu_sec = 0.0;
        return 0;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        metal_matvec_params_t params = { (uint32_t)rows, (uint32_t)cols };
        /* 4 rows per simdgroup (32 threads), 4 simdgroups = 128 threads = 16 rows per threadgroup */
        NSUInteger rows_per_tg = 16;
        NSUInteger num_tgs = (rows + rows_per_tg - 1) / rows_per_tg;
        MTLSize grid = MTLSizeMake(num_tgs, 1, 1);
        MTLSize tg = MTLSizeMake(128, 1, 1);

        [enc setComputePipelineState:pso];
        [enc setBuffer:y->buf offset:0 atIndex:0];
        [enc setBuffer:W->buf offset:0 atIndex:1];
        [enc setBuffer:x->buf offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];

        for (int i = 0; i < reps; i++) {
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
        [enc endEncoding];

        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            return -1;
        }
        if (gpu_sec) {
            double dt = [cb GPUEndTime] - [cb GPUStartTime];
            *gpu_sec = (dt > 0.0) ? (dt / (double)reps) : 0.0;
        }
        return 0;
    }
}

int ai_metal_matvec_f32(ai_metal_ctx *ctx, ai_metal_buf *y, ai_metal_buf *W, ai_metal_buf *x,
                        size_t rows, size_t cols, double *gpu_sec)
{
    return run_matvec_batched(ctx, ctx->pso_matvec_f32, y, W, x, rows, cols, 1, gpu_sec);
}

int ai_metal_matvec_q8_0(ai_metal_ctx *ctx, ai_metal_buf *y, ai_metal_buf *W, ai_metal_buf *x,
                         size_t rows, size_t nblocks, double *gpu_sec)
{
    return run_matvec_batched(ctx, ctx->pso_matvec_q8_0, y, W, x, rows, nblocks, 1, gpu_sec);
}

int ai_metal_bench_matvec_f32_batched(ai_metal_ctx *ctx, ai_metal_buf *y, ai_metal_buf *W, ai_metal_buf *x,
                                      size_t rows, size_t cols, int reps, double *gpu_sec)
{
    return run_matvec_batched(ctx, ctx->pso_matvec_f32, y, W, x, rows, cols, reps, gpu_sec);
}

int ai_metal_bench_matvec_q8_0_batched(ai_metal_ctx *ctx, ai_metal_buf *y, ai_metal_buf *W, ai_metal_buf *x,
                                       size_t rows, size_t nblocks, int reps, double *gpu_sec)
{
    return run_matvec_batched(ctx, ctx->pso_matvec_q8_0, y, W, x, rows, nblocks, reps, gpu_sec);
}

int ai_metal_rmsnorm_f32(ai_metal_ctx *ctx, ai_metal_buf *out, ai_metal_buf *x, ai_metal_buf *weight,
                         size_t n, float eps, double *gpu_sec)
{
    if (!ctx || n == 0) return -1;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        metal_rmsnorm_params_t params = { (uint32_t)n, eps };
        [enc setComputePipelineState:ctx->pso_rmsnorm_f32];
        [enc setBuffer:out->buf offset:0 atIndex:0];
        [enc setBuffer:x->buf offset:0 atIndex:1];
        [enc setBuffer:weight->buf offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];

        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            return -1;
        }
        if (gpu_sec) {
            double dt = [cb GPUEndTime] - [cb GPUStartTime];
            *gpu_sec = (dt > 0.0) ? dt : 0.0;
        }
        return 0;
    }
}
