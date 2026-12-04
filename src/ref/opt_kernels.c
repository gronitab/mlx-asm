#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "kernels.h"

static inline float fast_fp16_to_f32(uint16_t h)
{
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 hf;
    memcpy(&hf, &h, 2);
    return (float)hf;
#else
    return ai_fp16_to_f32(h);
#endif
}

void cvec_matvec_f32(float * restrict y, const float * restrict W, const float * restrict x, size_t rows, size_t cols)
{
    for (size_t r = 0; r < rows; r++) {
        const float * restrict row = W + r * cols;
        float acc = 0.0f;
        for (size_t c = 0; c < cols; c++) acc += row[c] * x[c];
        y[r] = acc;
    }
}

void cvec_matvec_q8_0(float * restrict y, const ai_block_q8_0 * restrict W, const ai_block_q8_0 * restrict x, size_t rows, size_t nblocks)
{
    for (size_t r = 0; r < rows; r++) {
        const ai_block_q8_0 * restrict row = W + r * nblocks;
        float acc = 0.0f;
        for (size_t b = 0; b < nblocks; b++) {
            int32_t isum = 0;
            for (int i = 0; i < AI_QK8_0; i++) {
                isum += (int32_t)row[b].qs[i] * (int32_t)x[b].qs[i];
            }
            acc += (float)isum * (fast_fp16_to_f32(row[b].d) * fast_fp16_to_f32(x[b].d));
        }
        y[r] = acc;
    }
}

void cvec_rmsnorm_f32(float *out, const float *x, const float *weight, size_t n, float eps)
{
    float ss = 0.0f;
    for (size_t i = 0; i < n; i++) ss += x[i] * x[i];
    float scale = 1.0f / sqrtf(ss / (float)n + eps);
    for (size_t i = 0; i < n; i++) out[i] = x[i] * scale * weight[i];
}
