#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include "kernels.h"

void ai_quantize_q8_0(const float *src, ai_block_q8_0 *dst, size_t n)
{
    size_t nblocks = n / AI_QK8_0;
    for (size_t b = 0; b < nblocks; b++) {
        const float *p = src + b * AI_QK8_0;
        float amax = 0.0f;
        for (int i = 0; i < AI_QK8_0; i++) {
            float v = fabsf(p[i]);
            if (v > amax) {
                amax = v;
            }
        }
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = d;
        for (int i = 0; i < AI_QK8_0; i++) {
            float v = p[i] * id;
            int q = (int)lrintf(v);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[b].qs[i] = (int8_t)q;
        }
    }
}

void ref_matvec_f32(float *y, const float *W, const float *x, size_t rows, size_t cols)
{
    for (size_t r = 0; r < rows; r++) {
        const float *row = W + r * cols;
        double acc = 0.0;
        for (size_t c = 0; c < cols; c++) {
            acc += (double)row[c] * (double)x[c];
        }
        y[r] = (float)acc;
    }
}

void c_matvec_f32(float *y, const float *W, const float *x, size_t rows, size_t cols)
{
    for (size_t r = 0; r < rows; r++) {
        const float *row = W + r * cols;
        float acc = 0.0f;
        for (size_t c = 0; c < cols; c++) {
            acc += row[c] * x[c];
        }
        y[r] = acc;
    }
}

void ref_matvec_q8_0(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks)
{
    for (size_t r = 0; r < rows; r++) {
        const ai_block_q8_0 *row = W + r * nblocks;
        double acc = 0.0;
        for (size_t b = 0; b < nblocks; b++) {
            int32_t isum = 0;
            for (int i = 0; i < AI_QK8_0; i++) {
                isum += (int32_t)row[b].qs[i] * (int32_t)x[b].qs[i];
            }
            acc += (double)isum * (double)row[b].d * (double)x[b].d;
        }
        y[r] = (float)acc;
    }
}

void c_matvec_q8_0(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks)
{
    for (size_t r = 0; r < rows; r++) {
        const ai_block_q8_0 *row = W + r * nblocks;
        float acc = 0.0f;
        for (size_t b = 0; b < nblocks; b++) {
            int32_t isum = 0;
            for (int i = 0; i < AI_QK8_0; i++) {
                isum += (int32_t)row[b].qs[i] * (int32_t)x[b].qs[i];
            }
            acc += (float)isum * (row[b].d * x[b].d);
        }
        y[r] = acc;
    }
}

void ref_rmsnorm_f32(float *out, const float *x, const float *weight, size_t n, float eps)
{
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) {
        ss += (double)x[i] * (double)x[i];
    }
    double scale = 1.0 / sqrt(ss / (double)n + (double)eps);
    for (size_t i = 0; i < n; i++) {
        out[i] = (float)((double)x[i] * scale * (double)weight[i]);
    }
}

void c_rmsnorm_f32(float *out, const float *x, const float *weight, size_t n, float eps)
{
    float ss = 0.0f;
    for (size_t i = 0; i < n; i++) {
        ss += x[i] * x[i];
    }
    float scale = 1.0f / sqrtf(ss / (float)n + eps);
    for (size_t i = 0; i < n; i++) {
        out[i] = x[i] * scale * weight[i];
    }
}
