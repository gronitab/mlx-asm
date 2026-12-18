/* The chain of src/metal/split.h without the model (MLXASM-6). Each Mac is a process of this program,
 * and a small stand-in computes "layers" on the CPU. The near side checks every answer against the
 * same stand-in run over all 40 layers in one process. Then a middle Mac dies, and the others must end.
 *
 *   test_split_chain            runs the chains of 2, 3 and 4 Macs and the loss, on ports 18241-18259
 */
#include "../src/metal/split.h"
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>

extern char **environ;

typedef struct { float *hc, *feats, *topk_v, *logits; uint32_t *argmax, *topk_id; } bufs_t;

/* One stand-in layer: cheap, but each layer and each token changes the state differently. */
static void layer(float *hc, float *feats, int l, uint32_t nt, int capture)
{
    for (uint32_t i = 0; i < nt; i++) {
        float *h = hc + (size_t)i * SP_HC;
        for (int j = 0; j < SP_HC; j++) h[j] = h[j] * 0.75f + (float)((l * 31 + j * 7 + (int)i) % 97) * 0.01f;
        if (capture && l >= 20 && l <= 36 && l % 4 == 0)
            memcpy(feats + (size_t)i * SP_FEAT + (size_t)(l - 20) / 4 * 2048, h, 2048 * 4);
    }
}

static void head(const bufs_t *b, const sp_step_t *m)
{
    for (uint32_t i = 0; i < m->nt; i++) {
        const float *h = b->hc + (size_t)i * SP_HC;
        double s = 0;
        for (int j = 0; j < SP_HC; j++) s += h[j] * (float)(j % 5);
        b->argmax[i] = (uint32_t)(s * 1000) % SP_VOCAB;
        for (uint32_t t = 0; t < m->topk; t++) { b->topk_id[i * SP_TOPK + t] = b->argmax[i] ^ t; b->topk_v[i * SP_TOPK + t] = (float)s - (float)t; }
        if (m->logits) for (int v = 0; v < SP_VOCAB; v++) b->logits[(size_t)i * SP_VOCAB + v] = h[v % SP_HC] + (float)i;
    }
}

static bufs_t wrap(sp_t *s, id<MTLDevice> dev)
{
    s->hc = [dev newBufferWithLength:SP_MAX_NT * SP_HC * 4 options:MTLResourceStorageModeShared];
    s->feats = [dev newBufferWithLength:SP_MAX_NT * SP_FEAT * 4 options:MTLResourceStorageModeShared];
    s->argmax = [dev newBufferWithLength:SP_MAX_NT * 4 options:MTLResourceStorageModeShared];
    s->topk_id = [dev newBufferWithLength:SP_MAX_NT * SP_TOPK * 4 options:MTLResourceStorageModeShared];
    s->topk_v = [dev newBufferWithLength:SP_MAX_NT * SP_TOPK * 4 options:MTLResourceStorageModeShared];
    s->logits = [dev newBufferWithLength:(size_t)SP_MAX_NT * SP_VOCAB * 4 options:MTLResourceStorageModeShared];
    return (bufs_t){[s->hc contents], [s->feats contents], [s->topk_v contents], [s->logits contents], [s->argmax contents], [s->topk_id contents]};
}

static const char *arg(const char *a) { return strcmp(a, "-") ? a : NULL; }

/* A far side or a middle, as the engine's far loop runs it. */
static int far_stage(int first, int end, const char *listen, const char *connect)
{
    sp_t *s = calloc(1, sizeof(*s));
    bufs_t b = wrap(s, MTLCreateSystemDefaultDevice());
    if (sp_open(s, nil, listen, connect, end, first) != 0) return 2;
    for (;;) @autoreleasepool {
        sp_step_t m = sp_take(s, 8192);
        if ((int)m.k != first) sp_die("the step starts at another layer than this Mac's first");
        uint64_t t0 = sp_now();
        for (int l = first; l < (int)s->k; l++) layer(b.hc, b.feats, l, m.nt, m.feats != 0);
        if (s->down < 0 && m.head) head(&b, &m);
        sp_give(s, &m, t0);
    }
}

/* The near side: layers 0..k-1 here, a trip down the chain, and a check against the whole model here. */
static int near_stage(int k, const char *listen, int steps, pid_t kill_after_one)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        sp_t *s = calloc(1, sizeof(*s)), *ref = calloc(1, sizeof(*ref));
        bufs_t b = wrap(s, dev), r = wrap(ref, dev);
        if (sp_open(s, dev, listen, NULL, k, 0) != 0) return 2;
        uint32_t pos = 0;
        for (int n = 0; n < steps; n++) {
            sp_step_t m = {SP_MAGIC, (uint32_t)k, pos, 1 + (uint32_t)(n * 5) % SP_MAX_NT, n % 3 != 2, n % 2 == 0, n == 1, n % 2 ? SP_TOPK : 0};
            for (size_t j = 0; j < (size_t)m.nt * SP_HC; j++) b.hc[j] = r.hc[j] = (float)((j * 13 + (size_t)n) % 101) * 0.02f;
            memset(b.feats, 0, SP_MAX_NT * SP_FEAT * 4); memset(r.feats, 0, SP_MAX_NT * SP_FEAT * 4);
            for (int l = 0; l < k; l++) layer(b.hc, b.feats, l, m.nt, m.feats != 0);
            sp_trip(s, &m);
            for (int l = 0; l < 40; l++) layer(r.hc, r.feats, l, m.nt, m.feats != 0);
            if (m.head) head(&r, &m);
            int bad = (m.feats && memcmp(b.feats, r.feats, (size_t)m.nt * SP_FEAT * 4)) ||
                      (m.head && memcmp(b.argmax, r.argmax, m.nt * 4)) ||
                      (m.head && m.topk && (memcmp(b.topk_id, r.topk_id, m.nt * SP_TOPK * 4) || memcmp(b.topk_v, r.topk_v, m.nt * SP_TOPK * 4))) ||
                      (m.head && m.logits && memcmp(b.logits, r.logits, (size_t)m.nt * SP_VOCAB * 4));
            printf("step %d: %u tokens, head %u, features %u, logits %u, top-k %u: %s\n", n, m.nt, m.head, m.feats, m.logits, m.topk, bad ? "DIFFERENT" : "same as one Mac");
            fflush(stdout);
            if (bad) return 1;
            pos += m.nt;
            if (kill_after_one) { kill(kill_after_one, SIGKILL); kill_after_one = 0; usleep(200000); }
        }
        return 0;
    }
}

static pid_t spawn(char *const argv[])
{
    pid_t pid;
    if (posix_spawn(&pid, argv[0], NULL, NULL, argv, environ) != 0) { perror("posix_spawn"); exit(2); }
    return pid;
}

static int wait_code(pid_t pid)
{
    int st;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

/* A chain with the near side at layers 0..ks[0]-1 and one Mac after each boundary. */
static int chain(char *self, const int *ks, int n, int port, int lose)
{
    char addr[8][32], first[8][8], end[8][8], kill_s[16] = "0", steps[8];
    pid_t far[8];
    for (int i = 0; i < n; i++) snprintf(addr[i], 32, "127.0.0.1:%d", port + i);
    for (int i = n - 1; i >= 0; i--) {      /* the Mac after boundary i connects to addr[i] and listens on addr[i+1] */
        snprintf(first[i], 8, "%d", ks[i]);
        snprintf(end[i], 8, "%d", i + 1 < n ? ks[i + 1] : 40);
        char *a[] = {self, "far", first[i], end[i], i + 1 < n ? addr[i + 1] : "-", addr[i], NULL};
        far[i] = spawn(a);
    }
    char k0[8];
    snprintf(k0, 8, "%d", ks[0]);
    snprintf(steps, 8, "%d", lose ? 3 : 6);
    if (lose) snprintf(kill_s, 16, "%d", far[0]);
    char *a[] = {self, "near", k0, addr[0], steps, kill_s, NULL};
    int near = wait_code(spawn(a)), fail = 0;
    printf("%d Macs%s: the near side ended with %d\n", n + 1, lose ? ", the first helper dies after one step" : "", near);
    for (int i = 0; i < n; i++) {
        if (!lose) kill(far[i], SIGTERM);
        int c = wait_code(far[i]);
        if (lose && i > 0 && c != 75) { printf("   helper %d ended with %d, and not with 75\n", i + 1, c); fail = 1; }
    }
    if (lose) return fail || near != 75;  /* every Mac that is left ends, so that its manager decides what next */
    return near != 0;
}

int main(int argc, char **argv)
{
    if (argc == 6 && !strcmp(argv[1], "far")) return far_stage(atoi(argv[2]), atoi(argv[3]), arg(argv[4]), argv[5]);
    if (argc == 6 && !strcmp(argv[1], "near")) return near_stage(atoi(argv[2]), argv[3], atoi(argv[4]), (pid_t)atoi(argv[5]));
    static const int two[] = {20}, three[] = {13, 27}, four[] = {5, 22, 33}, lose[] = {10, 30};
    int fail = chain(argv[0], two, 1, 18241, 0);
    fail |= chain(argv[0], three, 2, 18245, 0);
    fail |= chain(argv[0], four, 3, 18249, 0);
    fail |= chain(argv[0], lose, 2, 18255, 1);
    printf(fail ? "FAIL\n" : "PASS: the chain gives what one Mac gives, and a lost Mac ends the rest\n");
    return fail;
}
