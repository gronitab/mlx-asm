/* Paper 2 Exp 2.6: Controlled Apple AGX Negative-Lesson Microbenchmarks.
 * Compile on macOS: clang -O2 -fobjc-arc -framework Metal -framework Foundation bench_agx_lessons.m -o bench_agx_lessons
 * Measures:
 *   1. atomic_float CAS contention vs explicit staged reduction (sweeping contending experts K=1..64)
 *   2. Threadgroup occupancy cliff (TG count = 16, 32, 60, 64, 120, 240, 960, 3840, 7760)
 *   3. Dual-die UltraFusion memoryBarrierWithScope latency (N = 1, 10, 40, 80, 120, 200 barriers)
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>

static NSString *const kShaderSrc = @R"(
#include <metal_stdlib>
using namespace metal;

kernel void atomic_add_bench(
    device const float   *src [[buffer(0)]],
    device atomic_float  *dst [[buffer(1)]],
    constant uint        &K   [[buffer(2)]],
    uint2 gid                 [[thread_position_in_grid]])
{
    uint idx = gid.x;
    uint k   = gid.y;
    if (idx < 2048 && k < K) {
        atomic_fetch_add_explicit(&dst[idx], src[k * 2048 + idx], memory_order_relaxed);
    }
}

kernel void staged_red_bench(
    device const float *src [[buffer(0)]],
    device       float *dst [[buffer(1)]],
    constant uint      &K   [[buffer(2)]],
    uint gid                [[thread_position_in_grid]])
{
    if (gid >= 2048) return;
    float s = 0.0f;
    for (uint k = 0; k < K; ++k) s += src[k * 2048 + gid];
    dst[gid] = s;
}

kernel void occ_bw_bench(
    device const float4 *src [[buffer(0)]],
    device       float4 *dst [[buffer(1)]],
    constant uint       &N4  [[buffer(2)]],
    constant uint       &nTG [[buffer(3)]],
    uint tgpig               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]])
{
    uint stride = nTG * 128u;
    float4 acc = float4(0.0f);
    for (uint i = tgpig * 128u + tid; i < N4; i += stride) {
        acc += src[i];
    }
    if (tid == 0) dst[tgpig] = acc;
}

kernel void tiny_touch(device float *buf [[buffer(0)]], uint gid [[thread_position_in_grid]])
{
    if (gid == 0) buf[0] += 1.0f;
}
)";

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kShaderSrc options:nil error:&err];
        if (!lib) { fprintf(stderr, "Metal compile err: %s\n", [[err localizedDescription] UTF8String]); return 1; }
        id<MTLComputePipelineState> p_atom = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"atomic_add_bench"] error:&err];
        id<MTLComputePipelineState> p_red  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"staged_red_bench"] error:&err];
        id<MTLComputePipelineState> p_occ  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"occ_bw_bench"] error:&err];
        id<MTLComputePipelineState> p_tiny = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tiny_touch"] error:&err];

        printf("# Device: %s\n", [[dev name] UTF8String]);

        /* 1. Atomic CAS vs Staged Reduction across contending expert counts K */
        printf("\n[EXP_2_6_ATOMIC]\n");
        printf("K,atomic_us_per_layer,staged_us_per_layer,delta_40L_ms\n");
        id<MTLBuffer> b_src = [dev newBufferWithLength:64 * 2048 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_dst = [dev newBufferWithLength:2048 * 4 options:MTLResourceStorageModeShared];
        float *sp = (float *)[b_src contents];
        for (int i = 0; i < 64 * 2048; i++) sp[i] = 0.001f;
        uint32_t Ks[] = {1, 2, 4, 8, 9, 16, 32, 64};
        for (size_t ki = 0; ki < sizeof(Ks)/sizeof(Ks[0]); ki++) {
            uint32_t K = Ks[ki];
            double t_at = 0, t_rd = 0;
            const int ITERS = 50;
            for (int it = -5; it < ITERS; it++) {
                id<MTLCommandBuffer> cb1 = [q commandBuffer];
                id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoder];
                for (int l = 0; l < 40; l++) {
                    [e1 setComputePipelineState:p_atom];
                    [e1 setBuffer:b_src offset:0 atIndex:0];
                    [e1 setBuffer:b_dst offset:0 atIndex:1];
                    [e1 setBytes:&K length:4 atIndex:2];
                    [e1 dispatchThreads:MTLSizeMake(2048, K, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [e1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [e1 endEncoding]; [cb1 commit]; [cb1 waitUntilCompleted];
                if (it >= 0) t_at += ([cb1 GPUEndTime] - [cb1 GPUStartTime]) * 1e6 / 40.0;

                id<MTLCommandBuffer> cb2 = [q commandBuffer];
                id<MTLComputeCommandEncoder> e2 = [cb2 computeCommandEncoder];
                for (int l = 0; l < 40; l++) {
                    [e2 setComputePipelineState:p_red];
                    [e2 setBuffer:b_src offset:0 atIndex:0];
                    [e2 setBuffer:b_dst offset:0 atIndex:1];
                    [e2 setBytes:&K length:4 atIndex:2];
                    [e2 dispatchThreads:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [e2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
                if (it >= 0) t_rd += ([cb2 GPUEndTime] - [cb2 GPUStartTime]) * 1e6 / 40.0;
            }
            t_at /= ITERS; t_rd /= ITERS;
            printf("%u,%.3f,%.3f,%.3f\n", K, t_at, t_rd, (t_at - t_rd) * 40.0 / 1000.0);
        }

        /* 2. Threadgroup Occupancy Cliff (256 MB streaming read across varying TG counts) */
        printf("\n[EXP_2_6_OCCUPANCY]\n");
        printf("nTG,gpu_ms,achieved_gbs\n");
        const size_t SZ_B = 256ULL * 1024 * 1024;
        uint32_t N4 = (uint32_t)(SZ_B / 16);
        id<MTLBuffer> b_big = [dev newBufferWithLength:SZ_B options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out = [dev newBufferWithLength:16384 * 16 options:MTLResourceStorageModeShared];
        memset([b_big contents], 1, SZ_B);
        uint32_t TGs[] = {16, 32, 60, 64, 120, 240, 480, 960, 1920, 3840, 7760};
        for (size_t ti = 0; ti < sizeof(TGs)/sizeof(TGs[0]); ti++) {
            uint32_t nTG = TGs[ti];
            double ms = 0;
            const int ITERS = 30;
            for (int it = -5; it < ITERS; it++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:p_occ];
                [e setBuffer:b_big offset:0 atIndex:0];
                [e setBuffer:b_out offset:0 atIndex:1];
                [e setBytes:&N4 length:4 atIndex:2];
                [e setBytes:&nTG length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(nTG, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (it >= 0) ms += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
            }
            ms /= ITERS;
            double gbs = (double)SZ_B / (ms * 1e6);
            printf("%u,%.4f,%.2f\n", nTG, ms, gbs);
        }

        /* 3. Dual-Die UltraFusion Barrier Latency Probe */
        printf("\n[EXP_2_6_BARRIER]\n");
        printf("n_barriers,total_us,us_per_barrier\n");
        id<MTLBuffer> b_t = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        uint32_t Bs[] = {1, 10, 40, 80, 120, 160, 200};
        for (size_t bi = 0; bi < sizeof(Bs)/sizeof(Bs[0]); bi++) {
            uint32_t nb = Bs[bi];
            double us = 0;
            const int ITERS = 50;
            for (int it = -5; it < ITERS; it++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                for (uint32_t k = 0; k < nb; k++) {
                    [e setComputePipelineState:p_tiny];
                    [e setBuffer:b_t offset:0 atIndex:0];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (it >= 0) us += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e6;
            }
            us /= ITERS;
            printf("%u,%.3f,%.3f\n", nb, us, us / nb);
        }
    }
    return 0;
}
