/* Disk-backed cache for the routed MoE experts of Qwen4-35B-A3B.
 *
 * The routed experts are about 90 % of the model, and one token uses 8 of 256 per
 * layer. This file keeps the recently used ones in a fixed number of slots and reads
 * the others from the GGUF when the router asks for them.
 *
 * How one layer runs:
 *   1. The GPU router writes the list of unique expert ids (u_exp), then rings a bell.
 *   2. The CPU thread here finds a slot for each id, reads the missing experts from
 *      disk, and REPLACES each id in u_exp with its slot number. Then it answers.
 *   3. The GPU runs the unchanged expert kernels. They index base + id * stride, and
 *      base now points at the slots, so they need no knowledge of the cache.
 *
 * The GPU waits between 1 and 3, so a slot is never replaced while a kernel reads it.
 *
 * Every command buffer takes its own pair of events from a small ring. The engine
 * encodes some command buffers ahead and then drops or reorders them, so one global
 * counter could release a layer before its experts are in place.
 */
#ifndef MLXASM_EXPERT_CACHE_H
#define MLXASM_EXPERT_CACHE_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define XC_LAYERS  40
#define XC_EXPERTS 256
#define XC_BELLS   16
#define XC_MAX_UNIQ 256

typedef struct { int fd; uint64_t off; } xc_src_t; /* expert 0 of one tensor in its file */

typedef struct {
    size_t   stride;                    /* bytes of one expert in one of gate/up/down */
    uint32_t n_slots;
    xc_src_t src[XC_LAYERS][3];
    id<MTLBuffer> buf[3];               /* gate, up, down: n_slots * stride each */
    id<MTLBuffer> b_n_uniq, b_u_exp;

    int32_t  slot_of[XC_LAYERS][XC_EXPERTS];
    int32_t  *owner;                    /* slot -> layer * 256 + expert, or -1 */
    uint8_t  *heat;                     /* small use counter, aged by the clock hand */
    uint64_t *pin;                      /* step that last used the slot */
    uint64_t step;
    uint32_t hand, used;

    id<MTLSharedEvent> ask[XC_BELLS], answer[XC_BELLS];
    uint64_t next_val[XC_BELLS];        /* encoder side */
    uint64_t seen[XC_BELLS];            /* thread side */
    uint8_t  layer_of[XC_BELLS][4096];
    uint32_t next_bell;

    pthread_t tid;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    int started, quit;
    _Atomic int active;

    _Atomic uint64_t hits, misses, read_bytes, wait_ns;
} xc_t;

static uint64_t xc_now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

/* Cache size asked for, in MiB. 0 = keep all experts mapped, as before. */
static size_t xc_mib(void)
{
    const char *e = getenv("MLXASM_EXPERT_CACHE_MIB");
    return e ? (size_t)strtoull(e, NULL, 10) : 0;
}

static int xc_is_expert(const char *name) { return strstr(name, "_exps.weight") != NULL; }

static uint32_t xc_take_slot(xc_t *c)
{
    if (c->used < c->n_slots) return c->used++;
    for (;;) {
        uint32_t s = c->hand;
        c->hand = (c->hand + 1) % c->n_slots;
        if (c->pin[s] == c->step) continue;      /* in use by this very layer */
        if (c->heat[s]) { c->heat[s]--; continue; }
        return s;
    }
}

static void xc_read(int fd, uint8_t *dst, size_t n, uint64_t off)
{
    while (n) {
        ssize_t r = pread(fd, dst, n, (off_t)off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            /* Wrong weights would give silent nonsense, so stop here. */
            fprintf(stderr, "[EXPERTS] cannot read %zu bytes at %llu: %s\n", n,
                    (unsigned long long)off, r ? strerror(errno) : "end of file");
            abort();
        }
        dst += r; off += (uint64_t)r; n -= (size_t)r;
    }
}

/* Make every expert of this step resident, and turn the ids into slot numbers. */
static void xc_serve(xc_t *c, uint32_t layer)
{
    int32_t *ids = (int32_t *)[c->b_u_exp contents];
    uint32_t n = *(const uint32_t *)[c->b_n_uniq contents];
    if (n > XC_MAX_UNIQ) { fprintf(stderr, "[EXPERTS] bad expert count %u\n", n); abort(); }
    int32_t miss_e[XC_MAX_UNIQ]; uint32_t miss_s[XC_MAX_UNIQ], nm = 0, nh = 0;
    c->step++;
    for (uint32_t i = 0; i < n; i++) {           /* pin the hits first */
        if (ids[i] < 0) continue;                /* the shared expert */
        if (ids[i] >= XC_EXPERTS) { fprintf(stderr, "[EXPERTS] bad expert id %d\n", ids[i]); abort(); }
        int32_t s = c->slot_of[layer][ids[i]];
        if (s >= 0) { c->pin[s] = c->step; if (c->heat[s] < 7) c->heat[s]++; nh++; }
    }
    for (uint32_t i = 0; i < n; i++) {
        int32_t e = ids[i];
        if (e < 0) continue;
        int32_t s = c->slot_of[layer][e];
        if (s < 0) {
            s = (int32_t)xc_take_slot(c);
            if (c->owner[s] >= 0) c->slot_of[c->owner[s] >> 8][c->owner[s] & 255] = -1;
            c->owner[s] = (int32_t)(layer << 8) | e;
            c->slot_of[layer][e] = s;
            c->pin[s] = c->step;
            c->heat[s] = 1;
            miss_e[nm] = e; miss_s[nm++] = (uint32_t)s;
        }
        ids[i] = s;
    }
    if (nm) {
        uint64_t t0 = xc_now_ns();
        const int32_t *me = miss_e; const uint32_t *ms = miss_s;
        dispatch_apply((size_t)nm * 3, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) {
            size_t m = j / 3, k = j % 3;
            xc_read(c->src[layer][k].fd, (uint8_t *)[c->buf[k] contents] + (size_t)ms[m] * c->stride,
                    c->stride, c->src[layer][k].off + (uint64_t)me[m] * c->stride);
        });
        atomic_fetch_add(&c->wait_ns, xc_now_ns() - t0);
        atomic_fetch_add(&c->read_bytes, (uint64_t)nm * 3 * c->stride);
    }
    atomic_fetch_add(&c->hits, nh);
    atomic_fetch_add(&c->misses, nm);
}

static void *xc_thread(void *arg)
{
    xc_t *c = arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    for (;;) {
        pthread_mutex_lock(&c->mu);
        while (!c->quit && !atomic_load(&c->active)) pthread_cond_wait(&c->cv, &c->mu);
        int quit = c->quit;
        pthread_mutex_unlock(&c->mu);
        if (quit) return NULL;
        uint64_t idle_from = xc_now_ns();
        while (atomic_load_explicit(&c->active, memory_order_acquire)) {
            int found = 0;
            @autoreleasepool {
                for (uint32_t b = 0; b < XC_BELLS; b++) {
                    uint64_t v = c->ask[b].signaledValue;
                    if (v <= c->seen[b]) continue;
                    c->seen[b] = v;
                    xc_serve(c, c->layer_of[b][v & 4095]);
                    c->answer[b].signaledValue = v;
                    found = 1;
                }
            }
            if (found) idle_from = xc_now_ns();
            else if (xc_now_ns() - idle_from > 3000000) usleep(50); /* nothing for 3 ms */
            else __asm__ volatile("yield");
        }
    }
}

static int xc_init(xc_t *c, id<MTLDevice> dev, size_t stride, size_t mib, id<MTLBuffer> n_uniq, id<MTLBuffer> u_exp)
{
    c->stride = stride;
    c->n_slots = (uint32_t)((mib << 20) / (3 * stride));
    if (c->n_slots > XC_LAYERS * XC_EXPERTS) c->n_slots = XC_LAYERS * XC_EXPERTS;
    if (c->n_slots < 2 * XC_MAX_UNIQ) {
        fprintf(stderr, "[EXPERTS] a cache of %zu MiB holds only %u experts; use at least %zu MiB\n",
                mib, c->n_slots, (2 * XC_MAX_UNIQ * 3 * stride >> 20) + 1);
        return -1;
    }
    for (int k = 0; k < 3; k++) {
        c->buf[k] = [dev newBufferWithLength:(NSUInteger)c->n_slots * stride
                                     options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
        if (!c->buf[k]) { fprintf(stderr, "[EXPERTS] no memory for the cache\n"); return -1; }
    }
    c->b_n_uniq = n_uniq;
    c->b_u_exp = u_exp;
    memset(c->slot_of, 0xff, sizeof(c->slot_of));
    c->owner = malloc(c->n_slots * sizeof(int32_t));
    memset(c->owner, 0xff, c->n_slots * sizeof(int32_t));
    c->heat = calloc(c->n_slots, 1);
    c->pin = calloc(c->n_slots, sizeof(uint64_t));
    for (int b = 0; b < XC_BELLS; b++) {
        c->ask[b] = [dev newSharedEvent];
        c->answer[b] = [dev newSharedEvent];
        if (!c->ask[b] || !c->answer[b]) return -1;
    }
    pthread_mutex_init(&c->mu, NULL);
    pthread_cond_init(&c->cv, NULL);
    if (pthread_create(&c->tid, NULL, xc_thread, c) != 0) return -1;
    c->started = 1;
    fprintf(stderr, "[EXPERTS] disk cache: %u of %u experts in %.2f GB\n", c->n_slots,
            XC_LAYERS * XC_EXPERTS, (double)c->n_slots * 3 * stride / 1e9);
    return 0;
}

static void xc_set_active(xc_t *c, int on)
{
    pthread_mutex_lock(&c->mu);
    atomic_store(&c->active, on);
    pthread_cond_signal(&c->cv);
    pthread_mutex_unlock(&c->mu);
}

static void xc_free(xc_t *c)
{
    if (c->started) {
        pthread_mutex_lock(&c->mu);
        c->quit = 1;
        atomic_store(&c->active, 0);
        pthread_cond_signal(&c->cv);
        pthread_mutex_unlock(&c->mu);
        pthread_join(c->tid, NULL);
        c->started = 0;
    }
    for (int k = 0; k < 3; k++) c->buf[k] = nil;
    for (int b = 0; b < XC_BELLS; b++) { c->ask[b] = nil; c->answer[b] = nil; }
    c->b_n_uniq = nil; c->b_u_exp = nil;
    free(c->owner); free(c->heat); free(c->pin);
    c->owner = NULL; c->heat = NULL; c->pin = NULL;
}

/* One per command buffer, before its first layer. */
static uint32_t xc_begin(xc_t *c) { return c->next_bell++ % XC_BELLS; }

/* Between the router and the experts of one layer. Returns the encoder to continue with. */
static id<MTLComputeCommandEncoder> xc_exchange(xc_t *c, uint32_t bell, uint32_t layer,
                                                id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc)
{
    uint64_t v = ++c->next_val[bell];
    c->layer_of[bell][v & 4095] = (uint8_t)layer;
    [enc endEncoding];
    [cb encodeSignalEvent:c->ask[bell] value:v];
    [cb encodeWaitForEvent:c->answer[bell] value:v];
    return [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
}

static void xc_report(xc_t *c, const char *what)
{
    uint64_t h = atomic_exchange(&c->hits, 0), m = atomic_exchange(&c->misses, 0);
    uint64_t rb = atomic_exchange(&c->read_bytes, 0), ns = atomic_exchange(&c->wait_ns, 0);
    fprintf(stderr, "[EXPERTS] %s: %.1f%% in memory (%llu hits, %llu read), %.2f GB from disk in %.2f s (%.2f GB/s), %u/%u slots used\n",
            what, h + m ? 100.0 * (double)h / (double)(h + m) : 0.0, (unsigned long long)h, (unsigned long long)m,
            (double)rb / 1e9, (double)ns / 1e9, ns ? (double)rb / (double)ns : 0.0, c->used, c->n_slots);
}

#endif
