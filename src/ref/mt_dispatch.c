#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include "kernels.h"

#define AI_MAX_THREADS 64
#define AI_SPIN_ITERS  200000

static inline void cpu_relax(void)
{
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__)
    __asm__ __volatile__("pause" ::: "memory");
#endif
}

typedef enum {
    JOB_NONE = 0,
    JOB_F32 = 1,
    JOB_Q8_MULTI = 2,
    JOB_Q8_B4 = 3,
    JOB_Q4 = 4,
} job_kind_t;

typedef struct {
    int nthreads;             /* active workers + main = nthreads */
    int spawned;              /* number of background threads created */
    pthread_t threads[AI_MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t cv;

    _Atomic uint64_t gen;
    _Atomic int done_count;
    _Atomic int sleeping;
    uint64_t init_gen[AI_MAX_THREADS];
    int shutdown;

    /* Current dispatch payload */
    job_kind_t kind;
    int active_threads;

    /* JOB_F32 */
    float *f32_y;
    const float *f32_W;
    const float *f32_x;
    size_t f32_rows;
    size_t f32_cols;

    /* JOB_Q8_MULTI / JOB_Q8_B4 */
    ai_q8_proj_t projs[4];
    int n_projs;
    const ai_block_q8_0 *q8_x;
    size_t q8_nblocks;
    size_t q8_total_rows;
    size_t q8_y_stride;
    float *q4_y;
    const ai_block_q4_0 *q4_W;
    size_t q4_rows;
} thread_pool_t;

static thread_pool_t g_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv = PTHREAD_COND_INITIALIZER,
};

static void execute_slice(int tid)
{
    int nt = g_pool.active_threads;
    if (tid >= nt) return;

    if (g_pool.kind == JOB_F32) {
        size_t rows = g_pool.f32_rows;
        size_t chunks = (rows + 3) / 4;
        size_t per = (chunks + (size_t)nt - 1) / (size_t)nt;
        size_t start = (size_t)tid * per * 4;
        if (start >= rows) return;
        size_t end = start + per * 4;
        if (end > rows) end = rows;
        ai_matvec_f32(g_pool.f32_y + start,
                      g_pool.f32_W + start * g_pool.f32_cols,
                      g_pool.f32_x, end - start, g_pool.f32_cols);
    } else if (g_pool.kind == JOB_Q8_MULTI) {
        size_t total = g_pool.q8_total_rows;
        size_t chunks = (total + 3) / 4;
        size_t per = (chunks + (size_t)nt - 1) / (size_t)nt;
        size_t g_start = (size_t)tid * per * 4;
        if (g_start >= total) return;
        size_t g_end = g_start + per * 4;
        if (g_end > total) g_end = total;

        size_t offset = 0;
        for (int p = 0; p < g_pool.n_projs; p++) {
            size_t pr = g_pool.projs[p].rows;
            size_t p_end = offset + pr;
            if (g_end > offset && g_start < p_end) {
                size_t s = (g_start > offset) ? (g_start - offset) : 0;
                size_t e = (g_end < p_end) ? (g_end - offset) : pr;
                ai_matvec_q8_0(g_pool.projs[p].y + s,
                               g_pool.projs[p].W + s * g_pool.q8_nblocks,
                               g_pool.q8_x, e - s, g_pool.q8_nblocks);
            }
            offset = p_end;
        }
    } else if (g_pool.kind == JOB_Q8_B4) {
        size_t rows = g_pool.projs[0].rows;
        size_t chunks = (rows + 3) / 4;
        size_t per = (chunks + (size_t)nt - 1) / (size_t)nt;
        size_t start = (size_t)tid * per * 4;
        if (start >= rows) return;
        size_t end = start + per * 4;
        if (end > rows) end = rows;
        ai_matmul_q8_0_b4(g_pool.projs[0].y + start,
                          g_pool.projs[0].W + start * g_pool.q8_nblocks,
                          g_pool.q8_x, end - start, g_pool.q8_nblocks, g_pool.q8_y_stride);
    } else if (g_pool.kind == JOB_Q4) {
        size_t rows = g_pool.q4_rows;
        size_t chunks = (rows + 3) / 4;
        size_t per = (chunks + (size_t)nt - 1) / (size_t)nt;
        size_t start = (size_t)tid * per * 4;
        if (start >= rows) return;
        size_t end = start + per * 4;
        if (end > rows) end = rows;
        ai_matvec_q4_0(g_pool.q4_y + start,
                       g_pool.q4_W + start * g_pool.q8_nblocks,
                       g_pool.q8_x, end - start, g_pool.q8_nblocks);
    }
}

static void *pool_worker(void *arg)
{
    int tid = (int)(intptr_t)arg;
    uint64_t seen = g_pool.init_gen[tid];

    for (;;) {
        uint64_t cur = seen;
        int spins = 0;
        while ((cur = atomic_load_explicit(&g_pool.gen, memory_order_acquire)) == seen) {
            if (spins < AI_SPIN_ITERS) {
                cpu_relax();
                spins++;
            } else {
                pthread_mutex_lock(&g_pool.mu);
                atomic_fetch_add_explicit(&g_pool.sleeping, 1, memory_order_seq_cst);
                while ((cur = atomic_load_explicit(&g_pool.gen, memory_order_seq_cst)) == seen && !g_pool.shutdown) {
                    pthread_cond_wait(&g_pool.cv, &g_pool.mu);
                }
                atomic_fetch_sub_explicit(&g_pool.sleeping, 1, memory_order_seq_cst);
                pthread_mutex_unlock(&g_pool.mu);
                break;
            }
        }
        if (g_pool.shutdown) break;
        seen = cur;

        execute_slice(tid);
        atomic_fetch_add_explicit(&g_pool.done_count, 1, memory_order_release);
    }
    return NULL;
}

static void pool_shutdown(void)
{
    if (g_pool.spawned == 0) return;
    pthread_mutex_lock(&g_pool.mu);
    g_pool.shutdown = 1;
    atomic_fetch_add_explicit(&g_pool.gen, 1, memory_order_release);
    pthread_cond_broadcast(&g_pool.cv);
    pthread_mutex_unlock(&g_pool.mu);
    for (int t = 1; t <= g_pool.spawned; t++) {
        pthread_join(g_pool.threads[t], NULL);
    }
    g_pool.spawned = 0;
}

static void pool_ensure(int nthreads)
{
    if (nthreads > AI_MAX_THREADS) nthreads = AI_MAX_THREADS;
    int need = nthreads - 1;
    if (need <= g_pool.spawned) return;
    if (g_pool.spawned == 0) atexit(pool_shutdown);
    uint64_t cur_gen = atomic_load_explicit(&g_pool.gen, memory_order_relaxed);
    for (int t = g_pool.spawned + 1; t <= need; t++) {
        g_pool.init_gen[t] = cur_gen;
        pthread_create(&g_pool.threads[t], NULL, pool_worker, (void *)(intptr_t)t);
    }
    g_pool.spawned = need;
}

static void pool_run(int nthreads)
{
    pool_ensure(nthreads);
    g_pool.active_threads = nthreads;
    atomic_store_explicit(&g_pool.done_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pool.gen, 1, memory_order_seq_cst);

    if (atomic_load_explicit(&g_pool.sleeping, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&g_pool.mu);
        pthread_cond_broadcast(&g_pool.cv);
        pthread_mutex_unlock(&g_pool.mu);
    }

    execute_slice(0);

    int wait_for = g_pool.spawned;
    while (atomic_load_explicit(&g_pool.done_count, memory_order_acquire) < wait_for) {
        cpu_relax();
    }
}

void ai_matvec_f32_mt(float *y, const float *W, const float *x, size_t rows, size_t cols, int nthreads)
{
    if (nthreads <= 1 || rows < 64) {
        ai_matvec_f32(y, W, x, rows, cols);
        return;
    }
    if (nthreads > AI_MAX_THREADS) nthreads = AI_MAX_THREADS;
    g_pool.kind = JOB_F32;
    g_pool.f32_y = y;
    g_pool.f32_W = W;
    g_pool.f32_x = x;
    g_pool.f32_rows = rows;
    g_pool.f32_cols = cols;
    pool_run(nthreads);
}

void ai_matvec_q8_0_multi_mt(const ai_q8_proj_t *projs, int n_projs,
                             const ai_block_q8_0 *x, size_t nblocks, int nthreads)
{
    size_t total = 0;
    for (int i = 0; i < n_projs; i++) total += projs[i].rows;
    if (nthreads <= 1 || total < 64) {
        for (int i = 0; i < n_projs; i++) {
            ai_matvec_q8_0(projs[i].y, projs[i].W, x, projs[i].rows, nblocks);
        }
        return;
    }
    if (nthreads > AI_MAX_THREADS) nthreads = AI_MAX_THREADS;
    g_pool.kind = JOB_Q8_MULTI;
    g_pool.n_projs = n_projs;
    for (int i = 0; i < n_projs; i++) g_pool.projs[i] = projs[i];
    g_pool.q8_x = x;
    g_pool.q8_nblocks = nblocks;
    g_pool.q8_total_rows = total;
    pool_run(nthreads);
}

void ai_matvec_q8_0_mt(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks, int nthreads)
{
    ai_q8_proj_t p = { y, W, rows };
    ai_matvec_q8_0_multi_mt(&p, 1, x, nblocks, nthreads);
}

void ai_matmul_q8_0_b4_mt(float *Y, const ai_block_q8_0 *W, const ai_block_q8_0 *X,
                          size_t rows, size_t nblocks, size_t y_stride, int nthreads)
{
    if (nthreads <= 1 || rows < 64) {
        ai_matmul_q8_0_b4(Y, W, X, rows, nblocks, y_stride);
        return;
    }
    if (nthreads > AI_MAX_THREADS) nthreads = AI_MAX_THREADS;
    g_pool.kind = JOB_Q8_B4;
    g_pool.projs[0] = (ai_q8_proj_t){ Y, W, rows };
    g_pool.q8_x = X;
    g_pool.q8_nblocks = nblocks;
    g_pool.q8_y_stride = y_stride;
    pool_run(nthreads);
}

void ai_matvec_q4_0_mt(float *y, const ai_block_q4_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks, int nthreads)
{
    if (nthreads <= 1 || rows < 64) {
        ai_matvec_q4_0(y, W, x, rows, nblocks);
        return;
    }
    if (nthreads > AI_MAX_THREADS) nthreads = AI_MAX_THREADS;
    g_pool.kind = JOB_Q4;
    g_pool.q4_y = y;
    g_pool.q4_W = W;
    g_pool.q4_rows = rows;
    g_pool.q8_x = x;
    g_pool.q8_nblocks = nblocks;
    pool_run(nthreads);
}
