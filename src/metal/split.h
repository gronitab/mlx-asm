/* Two or more Macs, one model: the near side runs layers 0..k-1 and everything around the model
 * (tokenizer, n-gram table, drafting, sampling). The far side runs the rest and the output head.
 *
 * Each verify step is one round trip. The near GPU stops at layer k and rings a shared event; a
 * thread sends the hidden state, waits for the answer, stores it and lets the GPU continue.
 * The far side keeps the state of its own layers. How many tokens of the previous step were
 * accepted follows from how far the position moved, so there is nothing else to agree on.
 *
 * A chain of more Macs (MLXASM-6): a Mac in the middle is a far side to the Mac before it and a
 * near side to the Mac after it. It runs its layers, sends the state on with the same step, and
 * passes the answer back with its own features in it. Every link speaks the same protocol.
 *
 * MLXASM_SPLIT_LISTEN=<address:port>   near side or middle: wait there for the next Mac
 * MLXASM_SPLIT_LAYER=<k>               near side or middle: first layer of the next Mac
 * MLXASM_SPLIT_CONNECT=<address:port>  far side or middle: the Mac before it
 */
#ifndef MLXASM_SPLIT_H
#define MLXASM_SPLIT_H
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#undef PF_MAX /* the engine has a variable with this name */
#include <time.h>
#include <unistd.h>

#define SP_MAGIC 0x53345131u /* protocol version 1 */
#define SP_BELLS 16
#define SP_HC 8192
#define SP_FEAT 10240
#define SP_VOCAB 248320
#define SP_TOPK 64
#define SP_MAX_NT 16

typedef struct { uint32_t magic, k, pos0, nt, head, feats, logits, topk; } sp_step_t;
typedef struct { uint32_t magic, nt; uint64_t ns; } sp_reply_t;

typedef struct {
    int far;                            /* there is a Mac before this one */
    int up, down;                       /* the links to the Mac before and after this one, or -1 */
    uint32_t k;                         /* the first layer of the Mac after this one */
    int want_logits;                    /* the near side samples from full logits */
    id<MTLBuffer> hc, feats, argmax, topk_id, topk_v, logits;
    id<MTLSharedEvent> ask[SP_BELLS], answer[SP_BELLS];
    uint64_t next_val[SP_BELLS], seen[SP_BELLS];
    sp_step_t step_of[SP_BELLS][1024];
    uint32_t next_bell;
    pthread_t tid;
    _Atomic int active;
    _Atomic uint64_t steps, rtt_ns, far_ns;
} sp_t;

static const char *sp_env(const char *n) { const char *e = getenv(n); return e && e[0] ? e : NULL; }
static int sp_wanted(void) { return sp_env("MLXASM_SPLIT_LISTEN") || sp_env("MLXASM_SPLIT_CONNECT"); }
static uint64_t sp_now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

/* Half a model gives silent nonsense, so a lost partner ends the process; whoever started it decides what next. */
static void sp_die(const char *what)
{
    fprintf(stderr, "[SPLIT] %s%s%s\n", what, errno ? ": " : "", errno ? strerror(errno) : "");
    _exit(75);
}
static void sp_send(int fd, const void *p, size_t n)
{
    for (const uint8_t *b = p; n;) {
        ssize_t r = send(fd, b, n, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) sp_die("lost the other Mac while sending");
        b += r; n -= (size_t)r;
    }
}
static void sp_recv(int fd, void *p, size_t n)
{
    for (uint8_t *b = p; n;) {
        ssize_t r = recv(fd, b, n, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r == 0) errno = 0;
        if (r <= 0) sp_die("lost the other Mac while receiving");
        b += r; n -= (size_t)r;
    }
}

static int sp_addr(const char *s, struct sockaddr_in *a)
{
    char host[64]; const char *c = strrchr(s, ':');
    if (!c || (size_t)(c - s) >= sizeof(host)) return -1;
    memcpy(host, s, (size_t)(c - s)); host[c - s] = 0;
    memset(a, 0, sizeof(*a));
    a->sin_family = AF_INET; a->sin_port = htons((uint16_t)atoi(c + 1));
    return inet_pton(AF_INET, host, &a->sin_addr) == 1 ? 0 : -1;
}

/* One step on the near side: hidden state out, results in. */
static void sp_trip(sp_t *s, const sp_step_t *m)
{
    uint64_t t0 = sp_now();
    sp_reply_t r;
    sp_send(s->down, m, sizeof(*m));
    sp_send(s->down, [s->hc contents], (size_t)m->nt * SP_HC * 4);
    sp_recv(s->down, &r, sizeof(r));
    errno = 0;
    if (r.magic != SP_MAGIC || r.nt != m->nt) sp_die("the other Mac answered something else than it was asked");
    if (m->feats) {                     /* keep the features of our own layers */
        float row[SP_FEAT];
        uint32_t tap = 0;
        while (tap < 5 && 20 + 4 * tap < m->k) tap++;
        for (uint32_t i = 0; i < m->nt; i++) {
            sp_recv(s->down, row, sizeof(row));
            memcpy((float *)[s->feats contents] + (size_t)i * SP_FEAT + tap * 2048, row + tap * 2048, (size_t)(5 - tap) * 2048 * 4);
        }
    }
    if (m->head && m->topk) {
        sp_recv(s->down, [s->topk_id contents], (size_t)m->nt * SP_TOPK * 4);
        sp_recv(s->down, [s->topk_v contents], (size_t)m->nt * SP_TOPK * 4);
    }
    if (m->head) sp_recv(s->down, [s->argmax contents], (size_t)m->nt * 4);
    if (m->head && m->logits) sp_recv(s->down, [s->logits contents], (size_t)m->nt * SP_VOCAB * 4);
    atomic_fetch_add(&s->steps, 1);
    atomic_fetch_add(&s->rtt_ns, sp_now() - t0);
    atomic_fetch_add(&s->far_ns, r.ns);
}

static void *sp_thread(void *arg)
{
    sp_t *s = arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    for (;;) {
        if (!atomic_load(&s->active)) { usleep(1000); continue; }
        @autoreleasepool {
            for (uint32_t b = 0; b < SP_BELLS; b++) {
                uint64_t v = s->ask[b].signaledValue;
                if (v <= s->seen[b]) continue;
                s->seen[b] = v;
                sp_trip(s, &s->step_of[b][v & 1023]);
                s->answer[b].signaledValue = v;
            }
        }
        usleep(20);
    }
    return NULL;
}

/* Near side, at layer k. Returns the encoder to continue with. */
static id<MTLComputeCommandEncoder> sp_exchange(sp_t *s, sp_step_t m, id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc)
{
    uint32_t bell = s->next_bell++ % SP_BELLS;
    uint64_t v = ++s->next_val[bell];
    s->step_of[bell][v & 1023] = m;
    [enc endEncoding];
    [cb encodeSignalEvent:s->ask[bell] value:v];
    [cb encodeWaitForEvent:s->answer[bell] value:v];
    return [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
}

static int sp_link_opts(int fd, int timeout)
{
    int one = 1, idle = 20;             /* notice a Mac that went to sleep */
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPALIVE, &idle, sizeof(idle));
    if (timeout) {                      /* a step takes well under a second; a far side may wait for hours */
        struct timeval tv = {60, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    }
    return fd;
}

/* listen: wait there for the next Mac, which runs from layer k. connect: the Mac before this one,
 * whose step says where this one starts. A middle has both. It waits for the next Mac first, so that
 * the Mac before it sees a link only when the whole chain behind it stands. */
static int sp_open(sp_t *s, id<MTLDevice> dev, const char *l, const char *c, int k, int first)
{
    struct sockaddr_in a;
    int one = 1;
    s->far = c != NULL; s->up = s->down = -1;
    s->k = l ? (uint32_t)k : 40;
    if (l && (s->k < 2 || s->k > 39 || (int)s->k <= first)) { fprintf(stderr, "[SPLIT] the split layer must be 2 to 39, after layer %d\n", first); return -1; }
    if (l) {
        if (sp_addr(l, &a) != 0) { fprintf(stderr, "[SPLIT] bad address %s\n", l); return -1; }
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (bind(fd, (struct sockaddr *)&a, sizeof(a)) != 0 || listen(fd, 1) != 0) { perror("[SPLIT] listen"); return -1; }
        fprintf(stderr, "[SPLIT] waiting for the next Mac on %s\n", l);
        s->down = accept(fd, NULL, NULL);
        close(fd);
        if (s->down < 0) { perror("[SPLIT] accept"); return -1; }
        sp_link_opts(s->down, 1);
    }
    if (c) {
        if (sp_addr(c, &a) != 0) { fprintf(stderr, "[SPLIT] bad address %s\n", c); return -1; }
        int fd = socket(AF_INET, SOCK_STREAM, 0), ok = -1;
        for (int i = 0; i < 1200 && ok != 0; i++) {
            ok = connect(fd, (struct sockaddr *)&a, sizeof(a));
            if (ok != 0) { close(fd); usleep(100000); fd = socket(AF_INET, SOCK_STREAM, 0); }
        }
        if (ok != 0) { perror("[SPLIT] connect"); return -1; }
        s->up = sp_link_opts(fd, 0);
    }
    if (!s->far) {                      /* the near side: the GPU rings, a thread makes the trip */
        for (int b = 0; b < SP_BELLS; b++) {
            s->ask[b] = [dev newSharedEvent];
            s->answer[b] = [dev newSharedEvent];
        }
        if (pthread_create(&s->tid, NULL, sp_thread, s) != 0) return -1;
        fprintf(stderr, "[SPLIT] layers 0-%u here, %u-39 on the other Mac\n", s->k - 1, s->k);
    } else if (l) fprintf(stderr, "[SPLIT] layers %d-%u here, %u-39 further on\n", first, s->k - 1, s->k);
    return 0;
}

static int sp_init(sp_t *s, id<MTLDevice> dev)
{
    const char *k = sp_env("MLXASM_SPLIT_LAYER"), *f = sp_env("MLXASM_SPLIT_FIRST");
    return sp_open(s, dev, sp_env("MLXASM_SPLIT_LISTEN"), sp_env("MLXASM_SPLIT_CONNECT"), k ? atoi(k) : 20, f ? atoi(f) : 0);
}

/* A far side or a middle: the next step from the Mac before. The hidden state lands in s->hc. */
static sp_step_t sp_take(sp_t *s, uint32_t max_ctx)
{
    sp_step_t m;
    sp_recv(s->up, &m, sizeof(m));
    errno = 0;
    if (m.magic != SP_MAGIC || m.nt < 1 || m.nt > SP_MAX_NT || m.k < 2 || m.k >= s->k || m.topk > SP_TOPK ||
        (size_t)m.pos0 + m.nt >= max_ctx) sp_die("the other Mac asked for something impossible");
    sp_recv(s->up, [s->hc contents], (size_t)m.nt * SP_HC * 4);
    return m;
}

/* After this Mac ran its layers: a middle sends the step on and waits for the rest of the chain, which
 * fills the features of its layers and the results of the head. Then the answer goes back. */
static void sp_give(sp_t *s, const sp_step_t *m, uint64_t t0)
{
    if (s->down >= 0) {
        sp_step_t d = *m;
        d.k = s->k;
        sp_trip(s, &d);
    }
    sp_reply_t r = {SP_MAGIC, m->nt, sp_now() - t0};
    sp_send(s->up, &r, sizeof(r));
    if (m->feats) sp_send(s->up, [s->feats contents], (size_t)m->nt * SP_FEAT * 4);
    if (m->head && m->topk) {
        sp_send(s->up, [s->topk_id contents], (size_t)m->nt * SP_TOPK * 4);
        sp_send(s->up, [s->topk_v contents], (size_t)m->nt * SP_TOPK * 4);
    }
    if (m->head) sp_send(s->up, [s->argmax contents], (size_t)m->nt * 4);
    if (m->head && m->logits) sp_send(s->up, [s->logits contents], (size_t)m->nt * SP_VOCAB * 4);
}

static void sp_report(sp_t *s, const char *what)
{
    uint64_t n = atomic_exchange(&s->steps, 0), r = atomic_exchange(&s->rtt_ns, 0), f = atomic_exchange(&s->far_ns, 0);
    if (n) fprintf(stderr, "[SPLIT] %s: %llu round trips, %.2f ms each, of which %.2f ms computing there\n", what,
                   (unsigned long long)n, (double)r / 1e6 / (double)n, (double)f / 1e6 / (double)n);
}
#endif
