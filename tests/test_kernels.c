#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/kernels.h"

static float *alloc_random_f32(size_t n, unsigned seed)
{
    float *p = malloc((n ? n : 1) * sizeof(float));
    srand(seed);
    for (size_t i = 0; i < n; i++) {
        p[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f;
    }
    return p;
}

static float max_abs_diff(const float *a, const float *b, size_t n)
{
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static int test_matvec_f32(void)
{
    const size_t shapes[][2] = {
        {1, 1}, {3, 5}, {4, 8}, {7, 19}, {16, 33}, {65, 131}, {1024, 1024}
    };
    int failures = 0;
    for (size_t k = 0; k < sizeof(shapes) / sizeof(shapes[0]); k++) {
        size_t rows = shapes[k][0];
        size_t cols = shapes[k][1];
        float *W = alloc_random_f32(rows * cols, 10 + (unsigned)k);
        float *x = alloc_random_f32(cols, 100 + (unsigned)k);
        float *ref = calloc(rows, sizeof(float));
        float *got = calloc(rows, sizeof(float));
        float *got_mt = calloc(rows, sizeof(float));

        ref_matvec_f32(ref, W, x, rows, cols);
        ai_matvec_f32(got, W, x, rows, cols);
        ai_matvec_f32_mt(got_mt, W, x, rows, cols, 4);

        float tol = 1e-4f * (float)(cols + 1);
        float d1 = max_abs_diff(ref, got, rows);
        float d2 = max_abs_diff(ref, got_mt, rows);
        int ok = (d1 <= tol) && (d2 <= tol);
        printf("matvec_f32  %4zux%-4zu  max_diff=%.2e  mt_diff=%.2e  %s\n",
               rows, cols, d1, d2, ok ? "ok" : "FAIL");
        failures += !ok;

        free(W); free(x); free(ref); free(got); free(got_mt);
    }
    return failures;
}

static int test_matvec_q8_0(void)
{
    const size_t shapes[][2] = {
        {1, 32}, {3, 64}, {4, 32}, {7, 128}, {65, 256}, {1024, 1024}
    };
    int failures = 0;
    for (size_t k = 0; k < sizeof(shapes) / sizeof(shapes[0]); k++) {
        size_t rows = shapes[k][0];
        size_t cols = shapes[k][1];
        size_t nb = cols / AI_QK8_0;

        float *Wf = alloc_random_f32(rows * cols, 200 + (unsigned)k);
        float *xf = alloc_random_f32(cols, 300 + (unsigned)k);
        ai_block_q8_0 *Wq = malloc(rows * nb * sizeof(ai_block_q8_0));
        ai_block_q8_0 *xq = malloc(nb * sizeof(ai_block_q8_0));
        ai_quantize_q8_0(Wf, Wq, rows * cols);
        ai_quantize_q8_0(xf, xq, cols);

        float *ref = calloc(rows, sizeof(float));
        float *got = calloc(rows, sizeof(float));
        float *got_mt = calloc(rows, sizeof(float));

        ref_matvec_q8_0(ref, Wq, xq, rows, nb);
        ai_matvec_q8_0(got, Wq, xq, rows, nb);
        ai_matvec_q8_0_mt(got_mt, Wq, xq, rows, nb, 4);

        float tol = 1e-4f * (float)(cols + 1);
        float d1 = max_abs_diff(ref, got, rows);
        float d2 = max_abs_diff(ref, got_mt, rows);
        int ok = (d1 <= tol) && (d2 <= tol);
        printf("matvec_q8_0 %4zux%-4zu  max_diff=%.2e  mt_diff=%.2e  %s\n",
               rows, cols, d1, d2, ok ? "ok" : "FAIL");
        failures += !ok;

        free(Wf); free(xf); free(Wq); free(xq); free(ref); free(got); free(got_mt);
    }
    return failures;
}

static int test_matmul_q8_0_b4(void)
{
    const size_t shapes[][2] = {
        {1, 32}, {3, 64}, {7, 128}, {65, 256}, {256, 1024}
    };
    int failures = 0;
    for (size_t k = 0; k < sizeof(shapes) / sizeof(shapes[0]); k++) {
        size_t rows = shapes[k][0];
        size_t cols = shapes[k][1];
        size_t nb = cols / AI_QK8_0;
        size_t stride = rows + 7;

        float *Wf = alloc_random_f32(rows * cols, 250 + (unsigned)k);
        float *Xf = alloc_random_f32(4 * cols, 350 + (unsigned)k);
        ai_block_q8_0 *Wq = malloc(rows * nb * sizeof(ai_block_q8_0));
        ai_block_q8_0 *Xq = malloc(4 * nb * sizeof(ai_block_q8_0));
        ai_quantize_q8_0(Wf, Wq, rows * cols);
        for (int t = 0; t < 4; t++) {
            ai_quantize_q8_0(Xf + (size_t)t * cols, Xq + (size_t)t * nb, cols);
        }

        float *ref = calloc(4 * stride, sizeof(float));
        float *got = calloc(4 * stride, sizeof(float));
        float *got_mt = calloc(4 * stride, sizeof(float));

        for (int t = 0; t < 4; t++) {
            ref_matvec_q8_0(ref + (size_t)t * stride, Wq, Xq + (size_t)t * nb, rows, nb);
        }
        ai_matmul_q8_0_b4(got, Wq, Xq, rows, nb, stride);
        ai_matmul_q8_0_b4_mt(got_mt, Wq, Xq, rows, nb, stride, 4);

        float tol = 1e-4f * (float)(cols + 1);
        float d1 = 0.0f, d2 = 0.0f;
        for (int t = 0; t < 4; t++) {
            float e1 = max_abs_diff(ref + (size_t)t * stride, got + (size_t)t * stride, rows);
            float e2 = max_abs_diff(ref + (size_t)t * stride, got_mt + (size_t)t * stride, rows);
            if (e1 > d1) d1 = e1;
            if (e2 > d2) d2 = e2;
        }
        int ok = (d1 <= tol) && (d2 <= tol);
        printf("matmul_q8_b4 %3zux%-4zu  max_diff=%.2e  mt_diff=%.2e  %s\n",
               rows, cols, d1, d2, ok ? "ok" : "FAIL");
        failures += !ok;

        free(Wf); free(Xf); free(Wq); free(Xq); free(ref); free(got); free(got_mt);
    }
    return failures;
}

static int test_matvec_q4_0(void)
{
    const size_t shapes[][2] = {
        {1, 32}, {3, 64}, {4, 32}, {7, 128}, {65, 256}, {1024, 1024}
    };
    int failures = 0;
    for (size_t k = 0; k < sizeof(shapes) / sizeof(shapes[0]); k++) {
        size_t rows = shapes[k][0];
        size_t cols = shapes[k][1];
        size_t nb = cols / AI_QK4_0;

        float *Wf = alloc_random_f32(rows * cols, 220 + (unsigned)k);
        float *xf = alloc_random_f32(cols, 320 + (unsigned)k);
        ai_block_q8_0 *Wq8 = malloc(rows * nb * sizeof(ai_block_q8_0));
        ai_block_q4_0 *Wq4 = malloc(rows * nb * sizeof(ai_block_q4_0));
        ai_block_q8_0 *xq = malloc(nb * sizeof(ai_block_q8_0));
        ai_quantize_q8_0(Wf, Wq8, rows * cols);
        ai_q8_0_to_q4_0_blocks(Wq8, Wq4, rows * nb);
        ai_quantize_q8_0(xf, xq, cols);

        float *ref = calloc(rows, sizeof(float));
        float *got = calloc(rows, sizeof(float));
        float *got_mt = calloc(rows, sizeof(float));

        ref_matvec_q4_0(ref, Wq4, xq, rows, nb);
        ai_matvec_q4_0(got, Wq4, xq, rows, nb);
        ai_matvec_q4_0_mt(got_mt, Wq4, xq, rows, nb, 4);

        float tol = 1e-4f * (float)(cols + 1);
        float d1 = max_abs_diff(ref, got, rows);
        float d2 = max_abs_diff(ref, got_mt, rows);
        int ok = (d1 <= tol) && (d2 <= tol);
        printf("matvec_q4_0 %4zux%-4zu  max_diff=%.2e  mt_diff=%.2e  %s\n",
               rows, cols, d1, d2, ok ? "ok" : "FAIL");
        failures += !ok;

        free(Wf); free(xf); free(Wq8); free(Wq4); free(xq); free(ref); free(got); free(got_mt);
    }
    return failures;
}

static int test_rmsnorm_f32(void)
{
    const size_t sizes[] = {1, 3, 4, 15, 16, 33, 128, 1024, 3072};
    int failures = 0;
    for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); k++) {
        size_t n = sizes[k];
        float *x = alloc_random_f32(n, 400 + (unsigned)k);
        float *w = alloc_random_f32(n, 500 + (unsigned)k);
        float *ref = calloc(n, sizeof(float));
        float *got = calloc(n, sizeof(float));

        ref_rmsnorm_f32(ref, x, w, n, 1e-6f);
        ai_rmsnorm_f32(got, x, w, n, 1e-6f);

        float d = max_abs_diff(ref, got, n);
        int ok = d <= 1e-4f;
        printf("rmsnorm_f32 n=%-6zu  max_diff=%.2e  %s\n", n, d, ok ? "ok" : "FAIL");
        failures += !ok;

        free(x); free(w); free(ref); free(got);
    }
    return failures;
}

static int test_vec_ops(void)
{
    int failures = 0;
    const size_t sizes[] = {1, 3, 4, 15, 16, 33, 64, 128, 1024};
    for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); k++) {
        size_t n = sizes[k];
        float *a = alloc_random_f32(n, 900 + (unsigned)k);
        float *b = alloc_random_f32(n, 950 + (unsigned)k);
        float *ref_axpy = malloc(n * sizeof(float));
        float *got_axpy = malloc(n * sizeof(float));
        float *ref_add  = malloc(n * sizeof(float));
        float *got_add  = malloc(n * sizeof(float));
        memcpy(ref_axpy, a, n * sizeof(float));
        memcpy(got_axpy, a, n * sizeof(float));
        memcpy(ref_add,  a, n * sizeof(float));
        memcpy(got_add,  a, n * sizeof(float));

        float alpha = 0.375f;
        for (size_t i = 0; i < n; i++) {
            ref_axpy[i] += alpha * b[i];
            ref_add[i]  += b[i];
        }
        ai_axpy_f32(got_axpy, b, alpha, n);
        ai_add_f32(got_add, b, n);

        float d1 = max_abs_diff(ref_axpy, got_axpy, n);
        float d2 = max_abs_diff(ref_add,  got_add,  n);
        int ok = (d1 <= 1e-5f) && (d2 <= 1e-5f);
        printf("vec_ops     n=%-6zu  axpy=%.2e  add=%.2e  %s\n", n, d1, d2, ok ? "ok" : "FAIL");
        failures += !ok;
        free(a); free(b); free(ref_axpy); free(got_axpy); free(ref_add); free(got_add);
    }

    /* RoPE apply test (half=64 -> head_dim=128) */
    {
        size_t half = 64;
        float *h_ref = alloc_random_f32(half * 2, 1001);
        float *h_got = malloc(half * 2 * sizeof(float));
        memcpy(h_got, h_ref, half * 2 * sizeof(float));
        float *ct = malloc(half * sizeof(float));
        float *st = malloc(half * sizeof(float));
        for (size_t i = 0; i < half; i++) {
            float ang = 17.0f * powf(1000000.0f, -2.0f * (float)i / 128.0f);
            ct[i] = cosf(ang);
            st[i] = sinf(ang);
            float v0 = h_ref[i], v1 = h_ref[i + half];
            h_ref[i]        = v0 * ct[i] - v1 * st[i];
            h_ref[i + half] = v0 * st[i] + v1 * ct[i];
        }
        ai_rope_apply_f32(h_got, ct, st, half);
        float d = max_abs_diff(h_ref, h_got, half * 2);
        int ok = d <= 1e-5f;
        printf("rope_apply  half=%-3zu  max_diff=%.2e  %s\n", half, d, ok ? "ok" : "FAIL");
        failures += !ok;
        free(h_ref); free(h_got); free(ct); free(st);
    }

    /* Qwen4 / DFlash2 assembly kernels: iq4nl_dequant, q8_0_dequant_mul, q8_0_dot, bf16_to_q8_0, q8_0_to_q4_0 */
    {
        static const int8_t klut[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        const size_t nb = 16;
        uint8_t *iq4 = malloc(nb * 18);
        srand(2001);
        for (size_t b = 0; b < nb; b++) {
            uint16_t dh = ai_f32_to_fp16(((float)rand() / RAND_MAX - 0.5f) * 0.2f);
            memcpy(iq4 + b * 18, &dh, 2);
            for (int j = 0; j < 16; j++) iq4[b * 18 + 2 + j] = (uint8_t)(rand() & 0xff);
        }
        float *ref = calloc(nb * 32, sizeof(float));
        float *got = calloc(nb * 32, sizeof(float));
        for (size_t b = 0; b < nb; b++) {
            uint16_t dh; memcpy(&dh, iq4 + b * 18, 2);
            float d = ai_fp16_to_f32(dh);
            for (int j = 0; j < 16; j++) {
                uint8_t byte = iq4[b * 18 + 2 + j];
                ref[b * 32 + j]      = (float)klut[byte & 0x0fu] * d;
                ref[b * 32 + j + 16] = (float)klut[byte >> 4]    * d;
            }
        }
        ai_iq4nl_dequant_blocks(iq4, got, nb);
        float d = max_abs_diff(ref, got, nb * 32);
        int ok = d <= 1e-6f;
        printf("iq4nl_deq   nb=%-5zu  max_diff=%.2e  %s\n", nb, d, ok ? "ok" : "FAIL");
        failures += !ok;
        free(iq4); free(ref); free(got);
    }
    {
        const size_t nb = 8;
        float *w_f = alloc_random_f32(nb * 32, 2002);
        float *g_f = alloc_random_f32(nb * 32, 2003);
        ai_block_q8_0 *wq = malloc(nb * sizeof(ai_block_q8_0));
        ai_quantize_q8_0(w_f, wq, nb * 32);

        float *ref_m = calloc(nb * 32, sizeof(float));
        float *got_m = calloc(nb * 32, sizeof(float));
        double ref_dot = 0.0;
        for (size_t b = 0; b < nb; b++) {
            float sc = ai_fp16_to_f32(wq[b].d);
            for (int j = 0; j < 32; j++) {
                float v = (float)wq[b].qs[j] * sc;
                ref_m[b * 32 + j] = v * g_f[b * 32 + j];
                ref_dot += (double)v * (double)g_f[b * 32 + j];
            }
        }
        ai_q8_0_dequant_mul_f32(wq, g_f, got_m, nb);
        float got_dot = ai_q8_0_dot_f32(wq, g_f, nb);
        float dm = max_abs_diff(ref_m, got_m, nb * 32);
        float dd = fabsf((float)ref_dot - got_dot);
        int ok = (dm <= 1e-5f) && (dd <= 1e-4f);
        printf("q8_sel_asm  nb=%-5zu  mul=%.2e  dot=%.2e  %s\n", nb, dm, dd, ok ? "ok" : "FAIL");
        failures += !ok;
        free(w_f); free(g_f); free(wq); free(ref_m); free(got_m);
    }
    {
        const size_t nb = 16;
        uint16_t *bf = malloc(nb * 32 * sizeof(uint16_t));
        float *orig = alloc_random_f32(nb * 32, 2004);
        for (size_t i = 0; i < nb * 32; i++) {
            uint32_t u; memcpy(&u, &orig[i], 4);
            bf[i] = (uint16_t)(u >> 16);
        }
        ai_block_q8_0 *q8 = calloc(nb, sizeof(ai_block_q8_0));
        ai_bf16_to_q8_0_blocks(bf, q8, nb);
        float max_err = 0.0f;
        for (size_t b = 0; b < nb; b++) {
            float d = ai_fp16_to_f32(q8[b].d);
            for (int j = 0; j < 32; j++) {
                uint32_t u = ((uint32_t)bf[b * 32 + j]) << 16;
                float vf; memcpy(&vf, &u, 4);
                float e = fabsf(vf - (float)q8[b].qs[j] * d);
                if (e > max_err) max_err = e;
            }
        }
        uint8_t *q4 = calloc(nb, 18);
        ai_q8_0_to_q4_0_blocks(q8, q4, nb);
        float max_q4_err = 0.0f;
        for (size_t b = 0; b < nb; b++) {
            uint16_t dh; memcpy(&dh, q4 + b * 18, 2);
            float d4 = ai_fp16_to_f32(dh);
            float d8 = ai_fp16_to_f32(q8[b].d);
            for (int j = 0; j < 16; j++) {
                uint8_t byte = q4[b * 18 + 2 + j];
                float v0 = (float)((int)(byte & 0x0fu) - 8) * d4;
                float v1 = (float)((int)(byte >> 4)    - 8) * d4;
                float e0 = fabsf((float)q8[b].qs[j]      * d8 - v0);
                float e1 = fabsf((float)q8[b].qs[j + 16] * d8 - v1);
                if (e0 > max_q4_err) max_q4_err = e0;
                if (e1 > max_q4_err) max_q4_err = e1;
            }
        }
        int ok = (max_err <= 0.02f) && (max_q4_err <= 0.25f);
        printf("q4_q8_asm   nb=%-5zu  bf16->q8=%.2e  q8->q4=%.2e  %s\n", nb, max_err, max_q4_err, ok ? "ok" : "FAIL");
        failures += !ok;
        free(bf); free(orig); free(q8); free(q4);
    }
    return failures;
}

#ifdef AI_HAS_METAL
static int test_metal_kernels(void)
{
    ai_metal_ctx *ctx = ai_metal_init("src/metal/kernels.metal");
    if (!ctx) {
        printf("metal: init FAILED\n");
        return 1;
    }
    printf("metal device: %s\n", ai_metal_device_name(ctx));
    int failures = 0;

    /* 1. Metal matvec_f32 (both multiple-of-4 and odd sizes) */
    const size_t f32_shapes[][2] = {{7, 19}, {65, 128}, {1024, 1024}};
    for (size_t k = 0; k < 3; k++) {
        size_t rows = f32_shapes[k][0], cols = f32_shapes[k][1];
        ai_metal_buf *bW = ai_metal_buf_alloc(ctx, rows * cols * sizeof(float));
        ai_metal_buf *bx = ai_metal_buf_alloc(ctx, cols * sizeof(float));
        ai_metal_buf *by = ai_metal_buf_alloc(ctx, rows * sizeof(float));
        float *W = ai_metal_buf_ptr(bW);
        float *x = ai_metal_buf_ptr(bx);
        float *y = ai_metal_buf_ptr(by);
        float *ref = calloc(rows, sizeof(float));

        srand(600 + (unsigned)k);
        for (size_t i = 0; i < rows * cols; i++) W[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
        for (size_t i = 0; i < cols; i++) x[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;

        ref_matvec_f32(ref, W, x, rows, cols);
        int rc = ai_metal_matvec_f32(ctx, by, bW, bx, rows, cols, NULL);
        float d = max_abs_diff(ref, y, rows);
        int ok = (rc == 0) && (d <= 1e-3f * (float)(cols + 1));
        printf("metal_f32   %4zux%-4zu  max_diff=%.2e  %s\n", rows, cols, d, ok ? "ok" : "FAIL");
        failures += !ok;

        free(ref);
        ai_metal_buf_free(bW); ai_metal_buf_free(bx); ai_metal_buf_free(by);
    }

    /* 2. Metal matvec_q8_0 (direct Q8_0 x F32!) */
    {
        size_t rows = 1024, cols = 1024, nb = cols / AI_QK8_0;
        float *Wf = alloc_random_f32(rows * cols, 701);
        float *xf = alloc_random_f32(cols, 702);
        ai_metal_buf *bW = ai_metal_buf_alloc(ctx, rows * nb * sizeof(ai_block_q8_0));
        ai_metal_buf *bx = ai_metal_buf_alloc(ctx, cols * sizeof(float));
        ai_metal_buf *by = ai_metal_buf_alloc(ctx, rows * sizeof(float));
        ai_quantize_q8_0(Wf, ai_metal_buf_ptr(bW), rows * cols);
        memcpy(ai_metal_buf_ptr(bx), xf, cols * sizeof(float));

        /* Double-precision reference for direct Q8_0 weights x F32 activations */
        float *ref = calloc(rows, sizeof(float));
        const ai_block_q8_0 *Wq = ai_metal_buf_ptr(bW);
        for (size_t r = 0; r < rows; r++) {
            double acc = 0.0;
            for (size_t b = 0; b < nb; b++) {
                double d = (double)ai_fp16_to_f32(Wq[r * nb + b].d);
                for (int i = 0; i < AI_QK8_0; i++) {
                    acc += (double)Wq[r * nb + b].qs[i] * d * (double)xf[b * AI_QK8_0 + (size_t)i];
                }
            }
            ref[r] = (float)acc;
        }

        int rc = ai_metal_matvec_q8_0(ctx, by, bW, bx, rows, nb, NULL);
        float d = max_abs_diff(ref, ai_metal_buf_ptr(by), rows);
        int ok = (rc == 0) && (d <= 1e-3f * (float)(cols + 1));
        printf("metal_q8_0  %4zux%-4zu  max_diff=%.2e  %s\n", rows, cols, d, ok ? "ok" : "FAIL");
        failures += !ok;

        free(Wf); free(xf); free(ref);
        ai_metal_buf_free(bW); ai_metal_buf_free(bx); ai_metal_buf_free(by);
    }

    /* 3. Metal rmsnorm_f32 */
    {
        size_t n = 1024;
        ai_metal_buf *bx = ai_metal_buf_alloc(ctx, n * sizeof(float));
        ai_metal_buf *bw = ai_metal_buf_alloc(ctx, n * sizeof(float));
        ai_metal_buf *bo = ai_metal_buf_alloc(ctx, n * sizeof(float));
        float *x = ai_metal_buf_ptr(bx), *w = ai_metal_buf_ptr(bw), *o = ai_metal_buf_ptr(bo);
        float *ref = calloc(n, sizeof(float));
        srand(800);
        for (size_t i = 0; i < n; i++) {
            x[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
            w[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
        }
        ref_rmsnorm_f32(ref, x, w, n, 1e-6f);
        int rc = ai_metal_rmsnorm_f32(ctx, bo, bx, bw, n, 1e-6f, NULL);
        float d = max_abs_diff(ref, o, n);
        int ok = (rc == 0) && (d <= 1e-4f);
        printf("metal_rms   n=%-6zu  max_diff=%.2e  %s\n", n, d, ok ? "ok" : "FAIL");
        failures += !ok;

        free(ref);
        ai_metal_buf_free(bx); ai_metal_buf_free(bw); ai_metal_buf_free(bo);
    }

    ai_metal_free(ctx);
    return failures;
}
#endif

int main(void)
{
    printf("cpu isa: %s (caps=0x%x)\n", ai_cpu_isa_name(), ai_cpu_caps());
    int failures = 0;
    failures += test_matvec_f32();
    failures += test_matvec_q8_0();
    failures += test_matmul_q8_0_b4();
    failures += test_matvec_q4_0();
    failures += test_rmsnorm_f32();
    failures += test_vec_ops();
#ifdef AI_HAS_METAL
    failures += test_metal_kernels();
#endif
    printf("\n%s (%d failures)\n", failures ? "FAILED" : "ALL PASSED", failures);
    return failures ? 1 : 0;
}
