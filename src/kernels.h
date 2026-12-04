#ifndef ASSEMBLY_INFER_KERNELS_H
#define ASSEMBLY_INFER_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#define AI_QK8_0 32

/* Native 34-byte GGUF Q8_0 block (zero-copy directly from mmap'd GGUF!) */
typedef struct __attribute__((packed)) {
    uint16_t d;              /* IEEE 754 binary16 scale */
    int8_t qs[AI_QK8_0];     /* 32 quantized int8 weights */
} ai_block_q8_0;

float ai_fp16_to_f32(uint16_t h);
uint16_t ai_f32_to_fp16(float f);

/* Dot product (f32) */
float ai_dot_f32(const float *a, const float *b, size_t n);
float ref_dot_f32(const float *a, const float *b, size_t n);
float c_dot_f32(const float *a, const float *b, size_t n);
float cvec_dot_f32(const float *a, const float *b, size_t n);

/* Matrix-vector multiply: y[rows] = W[rows, cols] * x[cols] */
void ai_matvec_f32(float *y, const float *W, const float *x, size_t rows, size_t cols);
void ref_matvec_f32(float *y, const float *W, const float *x, size_t rows, size_t cols);
void c_matvec_f32(float *y, const float *W, const float *x, size_t rows, size_t cols);
void cvec_matvec_f32(float *y, const float *W, const float *x, size_t rows, size_t cols);
void ai_matvec_f32_mt(float *y, const float *W, const float *x, size_t rows, size_t cols, int nthreads);

/* Quantized Q8_0 helpers and matrix-vector multiply (nblocks = cols / 32) */
void ai_quantize_q8_0(const float *src, ai_block_q8_0 *dst, size_t n);
void ai_matvec_q8_0(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks);
void ref_matvec_q8_0(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks);
void c_matvec_q8_0(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks);
void cvec_matvec_q8_0(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks);
void ai_matvec_q8_0_mt(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks, int nthreads);

/* Fused multi-matrix parallel Q8_0 dispatch (1 barrier for Q+K+V or gate+up!) */
typedef struct {
    float *y;
    const ai_block_q8_0 *W;
    size_t rows;
} ai_q8_proj_t;

void ai_matvec_q8_0_multi_mt(const ai_q8_proj_t *projs, int n_projs,
                             const ai_block_q8_0 *x, size_t nblocks, int nthreads);

/* Batched 4-token Q8_0 matmul: Y[t*y_stride + r] = W[r] . X[t] for t in 0..3 */
void ai_matmul_q8_0_b4(float *Y, const ai_block_q8_0 *W, const ai_block_q8_0 *X,
                       size_t rows, size_t nblocks, size_t y_stride);
void ai_matmul_q8_0_b4_mt(float *Y, const ai_block_q8_0 *W, const ai_block_q8_0 *X,
                          size_t rows, size_t nblocks, size_t y_stride, int nthreads);

/* RMSNorm: out[i] = x[i] * weight[i] / sqrt(mean(x^2) + eps) */
void ai_rmsnorm_f32(float *out, const float *x, const float *weight, size_t n, float eps);
void ref_rmsnorm_f32(float *out, const float *x, const float *weight, size_t n, float eps);
void c_rmsnorm_f32(float *out, const float *x, const float *weight, size_t n, float eps);
void cvec_rmsnorm_f32(float *out, const float *x, const float *weight, size_t n, float eps);

/* Assembly vector ops for Attention V-acc, residual connections, and NeoX RoPE */
void ai_axpy_f32(float *dst, const float *src, float a, size_t n);
void ai_add_f32(float *dst, const float *src, size_t n);
void ai_rope_apply_f32(float *head, const float *cos_tab, const float *sin_tab, size_t half);

/* Assembly Qwen4 / DFlash2 quant & LUT kernels (ARM64 NEON+TBL / x86-64 AVX2+F16C) */
void  ai_iq4nl_dequant_blocks(const void *src, float *dst, size_t nblocks);
void  ai_q8_0_dequant_mul_f32(const void *src_q8, const float *gate, float *dst, size_t nblocks);
float ai_q8_0_dot_f32(const void *src_q8, const float *x, size_t nblocks);
void  ai_bf16_to_q8_0_blocks(const uint16_t *src_bf16, void *dst_q8, size_t nblocks);
void  ai_q8_0_to_q4_0_blocks(const void *src_q8, void *dst_q4, size_t nblocks);

/* Optional Apple Metal GPU backend (enabled when AI_HAS_METAL=1 on macOS) */
#ifdef AI_HAS_METAL
typedef struct ai_metal_ctx ai_metal_ctx;
typedef struct ai_metal_buf ai_metal_buf;

ai_metal_ctx *ai_metal_init(const char *shader_path);
void ai_metal_free(ai_metal_ctx *ctx);
const char *ai_metal_device_name(const ai_metal_ctx *ctx);

ai_metal_buf *ai_metal_buf_alloc(ai_metal_ctx *ctx, size_t bytes);
void *ai_metal_buf_ptr(ai_metal_buf *buf);
void ai_metal_buf_free(ai_metal_buf *buf);

int ai_metal_matvec_f32(ai_metal_ctx *ctx, ai_metal_buf *y, ai_metal_buf *W, ai_metal_buf *x,
                        size_t rows, size_t cols, double *gpu_sec);
int ai_metal_matvec_q8_0(ai_metal_ctx *ctx, ai_metal_buf *y, ai_metal_buf *W, ai_metal_buf *x_f32,
                         size_t rows, size_t nblocks, double *gpu_sec);
int ai_metal_rmsnorm_f32(ai_metal_ctx *ctx, ai_metal_buf *out, ai_metal_buf *x, ai_metal_buf *weight,
                         size_t n, float eps, double *gpu_sec);

int ai_metal_bench_matvec_f32_batched(ai_metal_ctx *ctx, ai_metal_buf *y, ai_metal_buf *W, ai_metal_buf *x,
                                      size_t rows, size_t cols, int reps, double *gpu_sec);
int ai_metal_bench_matvec_q8_0_batched(ai_metal_ctx *ctx, ai_metal_buf *y, ai_metal_buf *W, ai_metal_buf *x_f32,
                                       size_t rows, size_t nblocks, int reps, double *gpu_sec);
#endif

#endif
