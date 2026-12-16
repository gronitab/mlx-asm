#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "kernels.h"

static const int8_t AI_IQ4NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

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

void c_quantize_q8_0(const float *src, ai_block_q8_0 *dst, size_t n)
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

void c_matmul_q8_0_b4(float *Y, const ai_block_q8_0 *W, const ai_block_q8_0 *X,
                      size_t rows, size_t nblocks, size_t y_stride)
{
    for (int t = 0; t < 4; t++) {
        cvec_matvec_q8_0(Y + (size_t)t * y_stride, W, X + (size_t)t * nblocks, rows, nblocks);
    }
}

void ref_matvec_q4_0(float *y, const ai_block_q4_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks)
{
    for (size_t r = 0; r < rows; r++) {
        const ai_block_q4_0 *row = W + r * nblocks;
        double acc = 0.0;
        for (size_t b = 0; b < nblocks; b++) {
            int32_t isum = 0;
            for (int j = 0; j < 16; j++) {
                uint8_t byte = row[b].qs[j];
                int32_t w0 = (int32_t)(byte & 0x0fu) - 8;
                int32_t w1 = (int32_t)(byte >> 4) - 8;
                isum += w0 * (int32_t)x[b].qs[j] + w1 * (int32_t)x[b].qs[j + 16];
            }
            acc += (double)isum * (double)ai_fp16_to_f32(row[b].d) * (double)ai_fp16_to_f32(x[b].d);
        }
        y[r] = (float)acc;
    }
}

void c_matvec_q4_0(float *y, const ai_block_q4_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks)
{
    for (size_t r = 0; r < rows; r++) {
        const ai_block_q4_0 *row = W + r * nblocks;
        float acc = 0.0f;
        for (size_t b = 0; b < nblocks; b++) {
            int32_t isum = 0;
            for (int j = 0; j < 16; j++) {
                uint8_t byte = row[b].qs[j];
                int32_t w0 = (int32_t)(byte & 0x0fu) - 8;
                int32_t w1 = (int32_t)(byte >> 4) - 8;
                isum += w0 * (int32_t)x[b].qs[j] + w1 * (int32_t)x[b].qs[j + 16];
            }
            acc += (float)isum * (ai_fp16_to_f32(row[b].d) * ai_fp16_to_f32(x[b].d));
        }
        y[r] = acc;
    }
}

void ai_matvec_f16(float *y, const uint16_t *W, const float *x, size_t rows, size_t cols)
{
    for (size_t r = 0; r < rows; r++) {
        const uint16_t *row = W + r * cols;
        float acc = 0.0f;
        for (size_t c = 0; c < cols; c++) acc += ai_fp16_to_f32(row[c]) * x[c];
        y[r] = acc;
    }
}

void ai_matvec_bf16(float *y, const uint16_t *W, const float *x, size_t rows, size_t cols)
{
    for (size_t r = 0; r < rows; r++) {
        const uint16_t *row = W + r * cols;
        float acc = 0.0f;
        for (size_t c = 0; c < cols; c++) {
            uint32_t u = ((uint32_t)row[c]) << 16;
            float w;
            memcpy(&w, &u, 4);
            acc += w * x[c];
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

void c_axpy_f32(float *dst, const float *src, float a, size_t n)
{
    for (size_t i = 0; i < n; i++) dst[i] += a * src[i];
}

void c_add_f32(float *dst, const float *src, size_t n)
{
    for (size_t i = 0; i < n; i++) dst[i] += src[i];
}

void c_rope_apply_f32(float *head, const float *cos_tab, const float *sin_tab, size_t half)
{
    for (size_t i = 0; i < half; i++) {
        float c = cos_tab[i], s = sin_tab[i];
        float v0 = head[i], v1 = head[i + half];
        head[i] = v0 * c - v1 * s;
        head[i + half] = v0 * s + v1 * c;
    }
}

void c_iq4nl_dequant_blocks(const void *src, float *dst, size_t nblocks)
{
    const uint8_t *p = (const uint8_t *)src;
    for (size_t b = 0; b < nblocks; b++) {
        uint16_t dh;
        memcpy(&dh, p + b * 18, 2);
        float d = ai_fp16_to_f32(dh);
        const uint8_t *qs = p + b * 18 + 2;
        for (int j = 0; j < 16; j++) {
            uint8_t byte = qs[j];
            dst[b * 32 + (size_t)j] = (float)AI_IQ4NL_LUT[byte & 0x0fu] * d;
            dst[b * 32 + (size_t)j + 16] = (float)AI_IQ4NL_LUT[byte >> 4] * d;
        }
    }
}

void c_q8_0_dequant_mul_f32(const void *src_q8, const float *gate, float *dst, size_t nblocks)
{
    const ai_block_q8_0 *blk = (const ai_block_q8_0 *)src_q8;
    for (size_t b = 0; b < nblocks; b++) {
        float d = ai_fp16_to_f32(blk[b].d);
        for (int j = 0; j < 32; j++) {
            dst[b * 32 + (size_t)j] = (float)blk[b].qs[j] * d * gate[b * 32 + (size_t)j];
        }
    }
}

float c_q8_0_dot_f32(const void *src_q8, const float *x, size_t nblocks)
{
    const ai_block_q8_0 *blk = (const ai_block_q8_0 *)src_q8;
    float acc = 0.0f;
    for (size_t b = 0; b < nblocks; b++) {
        float d = ai_fp16_to_f32(blk[b].d);
        float s = 0.0f;
        for (int j = 0; j < 32; j++) {
            s += (float)blk[b].qs[j] * x[b * 32 + (size_t)j];
        }
        acc += s * d;
    }
    return acc;
}

void c_bf16_to_q8_0_blocks(const uint16_t *src_bf16, void *dst_q8, size_t nblocks)
{
    ai_block_q8_0 *dst = (ai_block_q8_0 *)dst_q8;
    float tmp[32];
    for (size_t b = 0; b < nblocks; b++) {
        for (int j = 0; j < 32; j++) {
            uint32_t u = ((uint32_t)src_bf16[b * 32 + (size_t)j]) << 16;
            memcpy(&tmp[j], &u, 4);
        }
        c_quantize_q8_0(tmp, &dst[b], 32);
    }
}

void c_q8_0_to_q4_0_blocks(const void *src_q8, void *dst_q4, size_t nblocks)
{
    const ai_block_q8_0 *src = (const ai_block_q8_0 *)src_q8;
    uint8_t *dst = (uint8_t *)dst_q4;
    for (size_t b = 0; b < nblocks; b++) {
        float d8 = ai_fp16_to_f32(src[b].d);
        int amax = 0;
        for (int j = 0; j < 32; j++) {
            int v = src[b].qs[j];
            if (v < 0) v = -v;
            if (v > amax) amax = v;
        }
        float d4 = (d8 * (float)amax) / 7.5f;
        uint16_t dh = ai_f32_to_fp16(d4);
        memcpy(dst + b * 18, &dh, 2);
        float inv = (d4 > 0.0f) ? (d8 / d4) : 0.0f;
        for (int j = 0; j < 16; j++) {
            int q0 = (int)lrintf((float)src[b].qs[j] * inv) + 8;
            int q1 = (int)lrintf((float)src[b].qs[j + 16] * inv) + 8;
            if (q0 < 0) q0 = 0;
            if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0;
            if (q1 > 15) q1 = 15;
            dst[b * 18 + 2 + j] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}
