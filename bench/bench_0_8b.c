#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../src/kernels.h"

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    const char *label;
    size_t rows;
    size_t cols;
    int per_token_count; /* approx calls per 0.8B forward pass (28 layers) */
} shape_t;

/*
 * Representative 0.8B Qwen-style transformer decode shapes (hidden=1024, ffn=3072, vocab=151936, 28 layers).
 * Attention uses GQA (Q: 1024x1024, K/V: 512x1024 each ~ 1x 1024x1024 combined, O: 1024x1024 -> 3x 1024x1024/layer).
 * FFN uses SwiGLU (gate + up: 2x 3072x1024/layer, down: 1x 1024x3072/layer).
 * LM head: 1x 151936x1024 per token.
 */
static const shape_t SHAPES[] = {
    {"Attn Q/KV/O",   1024,   1024, 28 * 3},
    {"FFN gate/up",   3072,   1024, 28 * 2},
    {"FFN down",      1024,   3072, 28 * 1},
    {"LM head",     151936,   1024, 1},
};

#define N_SHAPES (sizeof(SHAPES) / sizeof(SHAPES[0]))

static double bench_f32_cpu(void (*fn)(float *, const float *, const float *, size_t, size_t),
                            float *y, const float *W, const float *x, size_t rows, size_t cols, int reps)
{
    fn(y, W, x, rows, cols);
    double best = 1e30;
    for (int t = 0; t < 5; t++) {
        double t0 = now_sec();
        for (int i = 0; i < reps; i++) fn(y, W, x, rows, cols);
        double dt = (now_sec() - t0) / reps;
        if (dt < best) best = dt;
    }
    return best;
}

static double bench_f32_mt(float *y, const float *W, const float *x, size_t rows, size_t cols, int nthreads, int reps)
{
    ai_matvec_f32_mt(y, W, x, rows, cols, nthreads);
    double best = 1e30;
    for (int t = 0; t < 5; t++) {
        double t0 = now_sec();
        for (int i = 0; i < reps; i++) ai_matvec_f32_mt(y, W, x, rows, cols, nthreads);
        double dt = (now_sec() - t0) / reps;
        if (dt < best) best = dt;
    }
    return best;
}

static double bench_q8_cpu(void (*fn)(float *, const ai_block_q8_0 *, const ai_block_q8_0 *, size_t, size_t),
                           float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nb, int reps)
{
    fn(y, W, x, rows, nb);
    double best = 1e30;
    for (int t = 0; t < 5; t++) {
        double t0 = now_sec();
        for (int i = 0; i < reps; i++) fn(y, W, x, rows, nb);
        double dt = (now_sec() - t0) / reps;
        if (dt < best) best = dt;
    }
    return best;
}

static double bench_q8_mt(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nb, int nthreads, int reps)
{
    ai_matvec_q8_0_mt(y, W, x, rows, nb, nthreads);
    double best = 1e30;
    for (int t = 0; t < 5; t++) {
        double t0 = now_sec();
        for (int i = 0; i < reps; i++) ai_matvec_q8_0_mt(y, W, x, rows, nb, nthreads);
        double dt = (now_sec() - t0) / reps;
        if (dt < best) best = dt;
    }
    return best;
}

int main(void)
{
    int nthreads = 4;
    const char *env_t = getenv("AI_THREADS");
    if (env_t && atoi(env_t) > 0) nthreads = atoi(env_t);

#ifdef AI_HAS_METAL
    ai_metal_ctx *mctx = ai_metal_init("src/metal/kernels.metal");
    printf("=== Assembly Infer: 0.8B Model Side-by-Side Benchmark ===\n");
    printf("CPU ISA: %s | threads: %d | Metal GPU: %s\n\n", ai_cpu_isa_name(), nthreads, mctx ? ai_metal_device_name(mctx) : "unavailable");
#else
    printf("=== Assembly Infer: 0.8B Model Side-by-Side Benchmark ===\n");
    printf("CPU ISA: %s | threads: %d | Metal GPU: n/a (non-macOS)\n\n", ai_cpu_isa_name(), nthreads);
#endif

    /* -------------------- F32 -------------------- */
    printf("[1] F32 MatVec (4.00 B/weight) — Bandwidth in GB/s (and us/op)\n");
#ifdef AI_HAS_METAL
    printf("%-12s %11s | %10s | %10s | %10s | %11s | %11s\n",
           "Layer", "Shape", "C scalar", "C -O3", "Asm 1T", "Asm MT", "Metal GPU");
    printf("-------------------------------------------------------------------------------------------\n");
#else
    printf("%-12s %11s | %10s | %10s | %10s | %11s\n",
           "Layer", "Shape", "C scalar", "C -O3", "Asm 1T", "Asm MT");
    printf("-----------------------------------------------------------------------------\n");
#endif

    double tot_f32_c = 0, tot_f32_cvec = 0, tot_f32_asm1 = 0, tot_f32_asmmt = 0;
#ifdef AI_HAS_METAL
    double tot_f32_gpu = 0;
#endif

    for (size_t k = 0; k < N_SHAPES; k++) {
        size_t rows = SHAPES[k].rows, cols = SHAPES[k].cols;
        double bytes = (double)(rows * cols + rows + cols) * sizeof(float);
        int reps = (rows > 10000) ? 3 : 40;
        int c_reps = (rows > 10000) ? 1 : 10;

        float *W = malloc(rows * cols * sizeof(float));
        float *x = malloc(cols * sizeof(float));
        float *y = malloc(rows * sizeof(float));
        for (size_t i = 0; i < rows * cols; i++) W[i] = (float)(i & 15) * 0.01f;
        for (size_t i = 0; i < cols; i++) x[i] = 0.25f;

        double t_c = bench_f32_cpu(c_matvec_f32, y, W, x, rows, cols, c_reps);
        double t_cvec = bench_f32_cpu(cvec_matvec_f32, y, W, x, rows, cols, reps);
        double t_asm1 = bench_f32_cpu(ai_matvec_f32, y, W, x, rows, cols, reps);
        double t_asmmt = bench_f32_mt(y, W, x, rows, cols, nthreads, reps);

        tot_f32_c += t_c * SHAPES[k].per_token_count;
        tot_f32_cvec += t_cvec * SHAPES[k].per_token_count;
        tot_f32_asm1 += t_asm1 * SHAPES[k].per_token_count;
        tot_f32_asmmt += t_asmmt * SHAPES[k].per_token_count;

        char shape_buf[32];
        snprintf(shape_buf, sizeof(shape_buf), "%zux%zu", rows, cols);

#ifdef AI_HAS_METAL
        double t_gpu = 0.0;
        if (mctx) {
            ai_metal_buf *bW = ai_metal_buf_alloc(mctx, rows * cols * sizeof(float));
            ai_metal_buf *bx = ai_metal_buf_alloc(mctx, cols * sizeof(float));
            ai_metal_buf *by = ai_metal_buf_alloc(mctx, rows * sizeof(float));
            memcpy(ai_metal_buf_ptr(bW), W, rows * cols * sizeof(float));
            memcpy(ai_metal_buf_ptr(bx), x, cols * sizeof(float));
            int gpu_reps = (rows > 10000) ? 5 : 40;
            ai_metal_bench_matvec_f32_batched(mctx, by, bW, bx, rows, cols, 2, NULL); /* warmup */
            double best_gpu = 1e30;
            for (int t = 0; t < 5; t++) {
                double g = 0.0;
                if (ai_metal_bench_matvec_f32_batched(mctx, by, bW, bx, rows, cols, gpu_reps, &g) == 0 && g > 0 && g < best_gpu) {
                    best_gpu = g;
                }
            }
            t_gpu = best_gpu;
            tot_f32_gpu += t_gpu * SHAPES[k].per_token_count;
            ai_metal_buf_free(bW); ai_metal_buf_free(bx); ai_metal_buf_free(by);
        }
        printf("%-12s %11s | %6.1f GB/s | %6.1f GB/s | %6.1f GB/s | %6.1f GB/s | %6.1f GB/s\n",
               SHAPES[k].label, shape_buf,
               bytes / t_c / 1e9, bytes / t_cvec / 1e9,
               bytes / t_asm1 / 1e9, bytes / t_asmmt / 1e9,
               t_gpu > 0 ? bytes / t_gpu / 1e9 : 0.0);
#else
        printf("%-12s %11s | %6.1f GB/s | %6.1f GB/s | %6.1f GB/s | %6.1f GB/s\n",
               SHAPES[k].label, shape_buf,
               bytes / t_c / 1e9, bytes / t_cvec / 1e9,
               bytes / t_asm1 / 1e9, bytes / t_asmmt / 1e9);
#endif
        free(W); free(x); free(y);
    }

    printf("\nEst. 0.8B F32 linear-layer decode throughput (28L + LM head):\n");
    printf("  C scalar: %5.1f tok/s (%.1f ms/tok) | C -O3: %5.1f tok/s | Asm 1T: %5.1f tok/s | Asm %dT: %5.1f tok/s",
           1.0 / tot_f32_c, tot_f32_c * 1e3,
           1.0 / tot_f32_cvec, 1.0 / tot_f32_asm1, nthreads, 1.0 / tot_f32_asmmt);
#ifdef AI_HAS_METAL
    if (mctx && tot_f32_gpu > 0) {
        printf(" | Metal GPU: %5.1f tok/s (%.1f ms/tok)", 1.0 / tot_f32_gpu, tot_f32_gpu * 1e3);
    }
#endif
    printf("\n\n");

    /* -------------------- Q8_0 -------------------- */
    printf("[2] Q8_0 Quantized MatVec (1.0625 B/weight, native 34B GGUF) — Bandwidth in GB/s\n");
#ifdef AI_HAS_METAL
    printf("%-12s %11s | %10s | %10s | %10s | %11s | %11s\n",
           "Layer", "Shape", "C scalar", "C -O3", "Asm 1T", "Asm MT", "Metal GPU");
    printf("-------------------------------------------------------------------------------------------\n");
#else
    printf("%-12s %11s | %10s | %10s | %10s | %11s\n",
           "Layer", "Shape", "C scalar", "C -O3", "Asm 1T", "Asm MT");
    printf("-----------------------------------------------------------------------------\n");
#endif

    double tot_q8_c = 0, tot_q8_cvec = 0, tot_q8_asm1 = 0, tot_q8_asmmt = 0;
#ifdef AI_HAS_METAL
    double tot_q8_gpu = 0;
#endif

    for (size_t k = 0; k < N_SHAPES; k++) {
        size_t rows = SHAPES[k].rows, cols = SHAPES[k].cols;
        size_t nb = cols / AI_QK8_0;
        double bytes = (double)(rows * nb + nb) * sizeof(ai_block_q8_0) + (double)rows * sizeof(float);
        int reps = (rows > 10000) ? 5 : 60;
        int c_reps = (rows > 10000) ? 1 : 10;

        ai_block_q8_0 *W = malloc(rows * nb * sizeof(ai_block_q8_0));
        ai_block_q8_0 *x = malloc(nb * sizeof(ai_block_q8_0));
        float *xf = malloc(cols * sizeof(float));
        float *y = malloc(rows * sizeof(float));
        uint16_t d_w = ai_f32_to_fp16(0.01f);
        uint16_t d_x = ai_f32_to_fp16(0.02f);
        for (size_t i = 0; i < rows * nb; i++) {
            W[i].d = d_w;
            for (int j = 0; j < AI_QK8_0; j++) W[i].qs[j] = (int8_t)((i + j) & 63);
        }
        for (size_t i = 0; i < nb; i++) {
            x[i].d = d_x;
            for (int j = 0; j < AI_QK8_0; j++) x[i].qs[j] = (int8_t)(j - 16);
        }
        for (size_t i = 0; i < cols; i++) xf[i] = 0.25f;

        double t_c = bench_q8_cpu(c_matvec_q8_0, y, W, x, rows, nb, c_reps);
        double t_cvec = bench_q8_cpu(cvec_matvec_q8_0, y, W, x, rows, nb, reps);
        double t_asm1 = bench_q8_cpu(ai_matvec_q8_0, y, W, x, rows, nb, reps);
        double t_asmmt = bench_q8_mt(y, W, x, rows, nb, nthreads, reps);

        tot_q8_c += t_c * SHAPES[k].per_token_count;
        tot_q8_cvec += t_cvec * SHAPES[k].per_token_count;
        tot_q8_asm1 += t_asm1 * SHAPES[k].per_token_count;
        tot_q8_asmmt += t_asmmt * SHAPES[k].per_token_count;

        char shape_buf[32];
        snprintf(shape_buf, sizeof(shape_buf), "%zux%zu", rows, cols);

#ifdef AI_HAS_METAL
        double t_gpu = 0.0;
        if (mctx) {
            ai_metal_buf *bW = ai_metal_buf_alloc(mctx, rows * nb * sizeof(ai_block_q8_0));
            ai_metal_buf *bx = ai_metal_buf_alloc(mctx, cols * sizeof(float));
            ai_metal_buf *by = ai_metal_buf_alloc(mctx, rows * sizeof(float));
            memcpy(ai_metal_buf_ptr(bW), W, rows * nb * sizeof(ai_block_q8_0));
            memcpy(ai_metal_buf_ptr(bx), xf, cols * sizeof(float));
            int gpu_reps = (rows > 10000) ? 10 : 60;
            ai_metal_bench_matvec_q8_0_batched(mctx, by, bW, bx, rows, nb, 2, NULL);
            double best_gpu = 1e30;
            for (int t = 0; t < 5; t++) {
                double g = 0.0;
                if (ai_metal_bench_matvec_q8_0_batched(mctx, by, bW, bx, rows, nb, gpu_reps, &g) == 0 && g > 0 && g < best_gpu) {
                    best_gpu = g;
                }
            }
            t_gpu = best_gpu;
            tot_q8_gpu += t_gpu * SHAPES[k].per_token_count;
            ai_metal_buf_free(bW); ai_metal_buf_free(bx); ai_metal_buf_free(by);
        }
        printf("%-12s %11s | %6.1f GB/s | %6.1f GB/s | %6.1f GB/s | %6.1f GB/s | %6.1f GB/s\n",
               SHAPES[k].label, shape_buf,
               bytes / t_c / 1e9, bytes / t_cvec / 1e9,
               bytes / t_asm1 / 1e9, bytes / t_asmmt / 1e9,
               t_gpu > 0 ? bytes / t_gpu / 1e9 : 0.0);
#else
        printf("%-12s %11s | %6.1f GB/s | %6.1f GB/s | %6.1f GB/s | %6.1f GB/s\n",
               SHAPES[k].label, shape_buf,
               bytes / t_c / 1e9, bytes / t_cvec / 1e9,
               bytes / t_asm1 / 1e9, bytes / t_asmmt / 1e9);
#endif
        free(W); free(x); free(xf); free(y);
    }

    printf("\nEst. 0.8B Q8_0 linear-layer decode throughput (28L + LM head):\n");
    printf("  C scalar: %5.1f tok/s (%.1f ms/tok) | C -O3: %5.1f tok/s | Asm 1T: %5.1f tok/s | Asm %dT: %5.1f tok/s",
           1.0 / tot_q8_c, tot_q8_c * 1e3,
           1.0 / tot_q8_cvec, 1.0 / tot_q8_asm1, nthreads, 1.0 / tot_q8_asmmt);
#ifdef AI_HAS_METAL
    if (mctx && tot_q8_gpu > 0) {
        printf(" | Metal GPU: %5.1f tok/s (%.1f ms/tok)", 1.0 / tot_q8_gpu, tot_q8_gpu * 1e3);
    }
    ai_metal_free(mctx);
#endif
    printf("\n");
    return 0;
}
