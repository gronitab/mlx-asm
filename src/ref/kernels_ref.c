#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "kernels.h"

float ai_fp16_to_f32(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t ai_f32_to_fp16(float f)
{
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    mant += 0x00001000u;
    if (mant & 0x00800000u) { mant = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

void ai_quantize_q8_0(const float *src, ai_block_q8_0 *dst, size_t n)
{
    size_t nblocks = n / AI_QK8_0;
    for (size_t b = 0; b < nblocks; b++) {
        const float *p = src + b * AI_QK8_0;
        float amax = 0.0f;
        for (int i = 0; i < AI_QK8_0; i++) {
            float v = fabsf(p[i]);
            if (v > amax) amax = v;
        }
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = ai_f32_to_fp16(d);
        for (int i = 0; i < AI_QK8_0; i++) {
            int q = (int)lrintf(p[i] * id);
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
        for (size_t c = 0; c < cols; c++) acc += (double)row[c] * (double)x[c];
        y[r] = (float)acc;
    }
}

void c_matvec_f32(float *y, const float *W, const float *x, size_t rows, size_t cols)
{
    for (size_t r = 0; r < rows; r++) {
        const float *row = W + r * cols;
        float acc = 0.0f;
        for (size_t c = 0; c < cols; c++) acc += row[c] * x[c];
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
            acc += (double)isum * (double)ai_fp16_to_f32(row[b].d) * (double)ai_fp16_to_f32(x[b].d);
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
            acc += (float)isum * (ai_fp16_to_f32(row[b].d) * ai_fp16_to_f32(x[b].d));
        }
        y[r] = acc;
    }
}

void ref_rmsnorm_f32(float *out, const float *x, const float *weight, size_t n, float eps)
{
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    double scale = 1.0 / sqrt(ss / (double)n + (double)eps);
    for (size_t i = 0; i < n; i++) out[i] = (float)((double)x[i] * scale * (double)weight[i]);
}

void c_rmsnorm_f32(float *out, const float *x, const float *weight, size_t n, float eps)
{
    float ss = 0.0f;
    for (size_t i = 0; i < n; i++) ss += x[i] * x[i];
    float scale = 1.0f / sqrtf(ss / (float)n + eps);
    for (size_t i = 0; i < n; i++) out[i] = x[i] * scale * weight[i];
}

#ifndef __aarch64__
/* Portable fallback on non-ARM64 (calls x86-64 AVX2/F16C ai_matvec_q8_0) */
void ai_matmul_q8_0_b4(float *Y, const ai_block_q8_0 *W, const ai_block_q8_0 *X,
                       size_t rows, size_t nblocks, size_t y_stride)
{
    for (int t = 0; t < 4; t++) {
        ai_matvec_q8_0(Y + (size_t)t * y_stride, W, X + (size_t)t * nblocks, rows, nblocks);
    }
}
#endif
