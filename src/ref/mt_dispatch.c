#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#include <pthread.h>
#include <stddef.h>
#include "kernels.h"

#define AI_MAX_THREADS 16

typedef struct {
    float *y;
    const float *W;
    const float *x;
    size_t row_start;
    size_t row_count;
    size_t cols;
} f32_job_t;

typedef struct {
    float *y;
    const ai_block_q8_0 *W;
    const ai_block_q8_0 *x;
    size_t row_start;
    size_t row_count;
    size_t nblocks;
} q8_job_t;

#ifdef __APPLE__

void ai_matvec_f32_mt(float *y, const float *W, const float *x, size_t rows, size_t cols, int nthreads)
{
    if (nthreads <= 1 || rows < 64) {
        ai_matvec_f32(y, W, x, rows, cols);
        return;
    }
    if (nthreads > AI_MAX_THREADS) nthreads = AI_MAX_THREADS;
    size_t n = (size_t)nthreads;
    size_t per = (rows + n - 1) / n;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(n, q, ^(size_t t) {
        size_t start = t * per;
        if (start >= rows) return;
        size_t end = start + per;
        if (end > rows) end = rows;
        ai_matvec_f32(y + start, W + start * cols, x, end - start, cols);
    });
}

void ai_matvec_q8_0_mt(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks, int nthreads)
{
    if (nthreads <= 1 || rows < 64) {
        ai_matvec_q8_0(y, W, x, rows, nblocks);
        return;
    }
    if (nthreads > AI_MAX_THREADS) nthreads = AI_MAX_THREADS;
    size_t n = (size_t)nthreads;
    size_t per = (rows + n - 1) / n;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(n, q, ^(size_t t) {
        size_t start = t * per;
        if (start >= rows) return;
        size_t end = start + per;
        if (end > rows) end = rows;
        ai_matvec_q8_0(y + start, W + start * nblocks, x, end - start, nblocks);
    });
}

#else

static void *f32_worker(void *arg)
{
    f32_job_t *j = (f32_job_t *)arg;
    ai_matvec_f32(j->y + j->row_start, j->W + j->row_start * j->cols, j->x, j->row_count, j->cols);
    return NULL;
}

void ai_matvec_f32_mt(float *y, const float *W, const float *x, size_t rows, size_t cols, int nthreads)
{
    if (nthreads <= 1 || rows < 64) {
        ai_matvec_f32(y, W, x, rows, cols);
        return;
    }
    if (nthreads > AI_MAX_THREADS) nthreads = AI_MAX_THREADS;
    pthread_t th[AI_MAX_THREADS];
    f32_job_t jobs[AI_MAX_THREADS];

    size_t chunks = (rows + 3) / 4;
    size_t per_thread = (chunks + (size_t)nthreads - 1) / (size_t)nthreads;
    int launched = 0;
    size_t start = 0;
    for (int t = 0; t < nthreads && start < rows; t++) {
        size_t end = start + per_thread * 4;
        if (end > rows) end = rows;
        jobs[launched] = (f32_job_t){ y, W, x, start, end - start, cols };
        launched++;
        start = end;
    }
    for (int t = 1; t < launched; t++) pthread_create(&th[t], NULL, f32_worker, &jobs[t]);
    f32_worker(&jobs[0]);
    for (int t = 1; t < launched; t++) pthread_join(th[t], NULL);
}

static void *q8_worker(void *arg)
{
    q8_job_t *j = (q8_job_t *)arg;
    ai_matvec_q8_0(j->y + j->row_start, j->W + j->row_start * j->nblocks, j->x, j->row_count, j->nblocks);
    return NULL;
}

void ai_matvec_q8_0_mt(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks, int nthreads)
{
    if (nthreads <= 1 || rows < 64) {
        ai_matvec_q8_0(y, W, x, rows, nblocks);
        return;
    }
    if (nthreads > AI_MAX_THREADS) nthreads = AI_MAX_THREADS;
    pthread_t th[AI_MAX_THREADS];
    q8_job_t jobs[AI_MAX_THREADS];

    size_t chunks = (rows + 3) / 4;
    size_t per_thread = (chunks + (size_t)nthreads - 1) / (size_t)nthreads;
    int launched = 0;
    size_t start = 0;
    for (int t = 0; t < nthreads && start < rows; t++) {
        size_t end = start + per_thread * 4;
        if (end > rows) end = rows;
        jobs[launched] = (q8_job_t){ y, W, x, start, end - start, nblocks };
        launched++;
        start = end;
    }
    for (int t = 1; t < launched; t++) pthread_create(&th[t], NULL, q8_worker, &jobs[t]);
    q8_worker(&jobs[0]);
    for (int t = 1; t < launched; t++) pthread_join(th[t], NULL);
}

#endif
