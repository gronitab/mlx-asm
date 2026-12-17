/* Tests the disk-backed expert cache without a model: a small file holds experts with
   known contents, and the GPU copies what the slot numbers point at. */
#include "../src/metal/expert_cache.h"

#define STRIDE 4096
#define STEPS  4000

static uint32_t word(uint32_t l, uint32_t k, uint32_t e, uint32_t w) { return (l << 24) ^ (k << 20) ^ (e << 10) ^ w ^ 0x5a5a5a5au; }

static const char *SRC =
"#include <metal_stdlib>\nusing namespace metal;\n"
"kernel void route(device uint *n [[buffer(0)]], device int *u [[buffer(1)]], constant int *want [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
"  if (i == 0) n[0] = uint(want[0]); u[i] = want[i + 1]; }\n"
"kernel void use(device const int *u [[buffer(0)]], device const uint *a [[buffer(1)]], device const uint *b [[buffer(2)]], device const uint *c [[buffer(3)]],\n"
"  device uint *out [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {\n"
"  int s = u[p.y]; uint at = p.y * 3072 + p.x; if (s < 0) { out[at] = 0; return; }\n"
"  device const uint *src = p.x < 1024 ? a : (p.x < 2048 ? b : c); out[at] = src[uint(s) * 1024 + (p.x & 1023)]; }\n";

static uint32_t rnd(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s; }

int main(void)
{
    @autoreleasepool {
    char path[] = "/tmp/test_expert_cache.XXXXXX";
    int fd = mkstemp(path); unlink(path);
    uint32_t pg[1024];
    for (uint32_t l = 0; l < XC_LAYERS; l++) for (uint32_t k = 0; k < 3; k++) for (uint32_t e = 0; e < XC_EXPERTS; e++) {
        for (uint32_t w = 0; w < 1024; w++) pg[w] = word(l, k, e, w);
        if (write(fd, pg, STRIDE) != STRIDE) { perror("write"); return 1; }
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(SRC) options:nil error:&err];
    if (!lib) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }
    id<MTLComputePipelineState> route = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"route"] error:&err];
    id<MTLComputePipelineState> use = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"use"] error:&err];
    MTLResourceOptions opt = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> n = [dev newBufferWithLength:16 options:opt], u = [dev newBufferWithLength:65 * 4 options:opt];

    static xc_t c;
    for (int l = 0; l < XC_LAYERS; l++) for (int k = 0; k < 3; k++)
        c.src[l][k] = (xc_src_t){ fd, ((uint64_t)l * 3 + (uint64_t)k) * XC_EXPERTS * STRIDE };
    if (xc_init(&c, dev, STRIDE, 1, n, u) == 0) { printf("FAIL: accepted a cache that is too small\n"); return 1; }
    memset(&c.n_slots, 0, sizeof(c.n_slots));
    if (xc_init(&c, dev, STRIDE, 8, n, u) != 0) return 1;

    /* A hot, full cache: the clock hand must pass over the slots this very layer uses. */
    int32_t *ids = u.contents;
    for (uint32_t l = 0; l < 11; l++) for (int32_t e0 = 0; e0 < 256; e0 += 64) {
        *(uint32_t *)n.contents = 64;
        for (int32_t i = 0; i < 64; i++) ids[i] = e0 + i;
        xc_serve(&c, l);
    }
    memset(c.heat, 7, c.n_slots);
    int32_t ask[64];
    for (int32_t i = 0; i < 64; i++) ids[i] = ask[i] = i < 32 ? 192 + i : i; /* 32 are in memory, 32 are not */
    c.hand = (uint32_t)c.slot_of[10][192];
    for (int32_t i = 32; i < 64; i++) if (c.slot_of[10][i] >= 0) { c.owner[c.slot_of[10][i]] = -1; c.slot_of[10][i] = -1; }
    xc_serve(&c, 10);
    for (int32_t i = 0; i < 64; i++) for (uint32_t k = 0; k < 3; k++)
        if (((const uint32_t *)c.buf[k].contents)[(size_t)ids[i] * 1024 + 5] != word(10, k, (uint32_t)ask[i], 5)) {
            printf("FAILED: expert %d was replaced while in use\n", ask[i]); return 1;
        }

    xc_set_active(&c, 1);

    /* Each command buffer runs 3 layers. Some are dropped, and some pairs run in reverse order. */
    uint32_t seed = 12345, bad = 0, ran = 0, dropped = 0, swapped = 0;
    enum { L_PER = 3, U = 65 };
    for (int st = 0; st < STEPS / L_PER; st += 2) { @autoreleasepool {
        id<MTLCommandBuffer> cb[2]; id<MTLBuffer> out[2];
        int32_t want[2][L_PER][U + 1]; uint32_t layer[2][L_PER];
        for (int i = 0; i < 2; i++) {
            cb[i] = [q commandBuffer];
            out[i] = [dev newBufferWithLength:L_PER * U * 3072 * 4 options:opt];
            uint32_t bell = xc_begin(&c);
            id<MTLComputeCommandEncoder> e = [cb[i] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (int j = 0; j < L_PER; j++) {
                uint32_t l = layer[i][j] = rnd(&seed) % XC_LAYERS, cnt = 8 + rnd(&seed) % 57;
                uint8_t taken[XC_EXPERTS] = {0};
                for (uint32_t x = 0; x < cnt; x++) {
                    uint32_t ex; do ex = rnd(&seed) % ((rnd(&seed) & 3) ? 80 : XC_EXPERTS); while (taken[ex]);
                    taken[ex] = 1; want[i][j][x + 1] = (int32_t)ex;
                }
                for (uint32_t x = cnt; x < U; x++) want[i][j][x + 1] = -1;
                want[i][j][0] = (int32_t)cnt + 1; /* the last one is the shared expert */
                if (cnt == U) want[i][j][0] = U;
                [e setComputePipelineState:route];
                [e setBuffer:n offset:0 atIndex:0]; [e setBuffer:u offset:0 atIndex:1];
                [e setBytes:want[i][j] length:(U + 1) * 4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(U, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                e = xc_exchange(&c, bell, l, cb[i], e);
                [e setComputePipelineState:use];
                [e setBuffer:u offset:0 atIndex:0];
                for (int k = 0; k < 3; k++) [e setBuffer:c.buf[k] offset:0 atIndex:(NSUInteger)k + 1];
                [e setBuffer:out[i] offset:(NSUInteger)j * U * 3072 * 4 atIndex:4];
                [e dispatchThreads:MTLSizeMake(3072, U, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [e endEncoding];
        }
        int first = (rnd(&seed) & 3) == 0, skip = (rnd(&seed) & 3) == 0;
        swapped += (uint32_t)first;
        for (int o = 0; o < 2; o++) {
            int i = o ^ first;
            if (o == 1 && skip) { dropped++; continue; }
            [cb[i] commit]; [cb[i] waitUntilCompleted];
            if (cb[i].status != MTLCommandBufferStatusCompleted) { printf("FAIL: GPU error\n"); return 1; }
            const uint32_t *r = out[i].contents;
            for (uint32_t j = 0; j < L_PER; j++) for (int32_t x = 0; x < want[i][j][0]; x++) for (uint32_t w = 0; w < 3072; w++) {
                int32_t ex = want[i][j][x + 1];
                uint32_t exp = ex < 0 ? 0 : word(layer[i][j], w >> 10, (uint32_t)ex, w & 1023);
                if (r[j * U * 3072 + (uint32_t)x * 3072 + w] != exp) bad++;
            }
            ran += L_PER;
        }
    } }
    xc_set_active(&c, 0);
    printf("layers run %u, dropped buffers %u, reordered pairs %u, wrong words %u\n", ran, dropped, swapped, bad);
    uint64_t h = c.hits, m = c.misses;
    xc_report(&c, "test");
    xc_free(&c);
    if (bad || !h || !m || !dropped || !swapped) { printf("FAILED\n"); return 1; }
    printf("ALL PASSED\n");
    }
    return 0;
}
