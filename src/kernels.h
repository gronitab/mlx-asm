#ifndef ASSEMBLY_INFER_KERNELS_H
#define ASSEMBLY_INFER_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#define AI_QK8_0 32
#define AI_QK4_0 32

#define AI_CAP_AVX2       (1u << 0)
#define AI_CAP_FMA        (1u << 1)
#define AI_CAP_F16C       (1u << 2)
#define AI_CAP_AVX512F    (1u << 3)
#define AI_CAP_AVX512BW   (1u << 4)
#define AI_CAP_AVX512VL   (1u << 5)
#define AI_CAP_AVX512VNNI (1u << 6)
#define AI_CAP_NEON       (1u << 7)
#define AI_CAP_DOTPROD    (1u << 8)
#define AI_CAP_FP16       (1u << 9)
#define AI_CAP_I8MM       (1u << 10)

typedef struct __attribute__((packed)) {
    uint16_t d;
    int8_t qs[AI_QK8_0];
} ai_block_q8_0;

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t qs[AI_QK4_0 / 2];
} ai_block_q4_0;

uint32_t ai_cpu_caps(void);
const char *ai_cpu_isa_name(void);
int ai_cpu_set_isa(const char *isa_name);

float ai_fp16_to_f32(uint16_t h);
uint16_t ai_f32_to_fp16(float f);

float ai_dot_f32(const float *a, const float *b, size_t n);
float ref_dot_f32(const float *a, const float *b, size_t n);
float c_dot_f32(const float *a, const float *b, size_t n);
float cvec_dot_f32(const float *a, const float *b, size_t n);

void ai_matvec_f32(float *y, const float *W, const float *x, size_t rows, size_t cols);
void ref_matvec_f32(float *y, const float *W, const float *x, size_t rows, size_t cols);
void c_matvec_f32(float *y, const float *W, const float *x, size_t rows, size_t cols);
void cvec_matvec_f32(float *y, const float *W, const float *x, size_t rows, size_t cols);
void ai_matvec_f32_mt(float *y, const float *W, const float *x, size_t rows, size_t cols, int nthreads);

void ai_quantize_q8_0(const float *src, ai_block_q8_0 *dst, size_t n);
void c_quantize_q8_0(const float *src, ai_block_q8_0 *dst, size_t n);
void ai_matvec_q8_0(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks);
void ref_matvec_q8_0(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks);
void c_matvec_q8_0(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks);
void cvec_matvec_q8_0(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks);
void ai_matvec_q8_0_mt(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks, int nthreads);

typedef struct {
    float *y;
    const ai_block_q8_0 *W;
    size_t rows;
} ai_q8_proj_t;

void ai_matvec_q8_0_multi_mt(const ai_q8_proj_t *projs, int n_projs,
                             const ai_block_q8_0 *x, size_t nblocks, int nthreads);

void ai_matmul_q8_0_b4(float *Y, const ai_block_q8_0 *W, const ai_block_q8_0 *X,
                       size_t rows, size_t nblocks, size_t y_stride);
void c_matmul_q8_0_b4(float *Y, const ai_block_q8_0 *W, const ai_block_q8_0 *X,
                      size_t rows, size_t nblocks, size_t y_stride);
void ai_matmul_q8_0_b4_mt(float *Y, const ai_block_q8_0 *W, const ai_block_q8_0 *X,
                          size_t rows, size_t nblocks, size_t y_stride, int nthreads);

void ai_matvec_q4_0(float *y, const ai_block_q4_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks);
void ref_matvec_q4_0(float *y, const ai_block_q4_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks);
void c_matvec_q4_0(float *y, const ai_block_q4_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks);
void ai_matvec_q4_0_mt(float *y, const ai_block_q4_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks, int nthreads);
void ai_matvec_f16(float *y, const uint16_t *W, const float *x, size_t rows, size_t cols);
void ai_matvec_bf16(float *y, const uint16_t *W, const float *x, size_t rows, size_t cols);

void ai_rmsnorm_f32(float *out, const float *x, const float *weight, size_t n, float eps);
void ref_rmsnorm_f32(float *out, const float *x, const float *weight, size_t n, float eps);
void c_rmsnorm_f32(float *out, const float *x, const float *weight, size_t n, float eps);
void cvec_rmsnorm_f32(float *out, const float *x, const float *weight, size_t n, float eps);

void ai_axpy_f32(float *dst, const float *src, float a, size_t n);
void c_axpy_f32(float *dst, const float *src, float a, size_t n);
void ai_add_f32(float *dst, const float *src, size_t n);
void c_add_f32(float *dst, const float *src, size_t n);
void ai_rope_apply_f32(float *head, const float *cos_tab, const float *sin_tab, size_t half);
void c_rope_apply_f32(float *head, const float *cos_tab, const float *sin_tab, size_t half);

void  ai_iq4nl_dequant_blocks(const void *src, float *dst, size_t nblocks);
void  c_iq4nl_dequant_blocks(const void *src, float *dst, size_t nblocks);
void  ai_q8_0_dequant_mul_f32(const void *src_q8, const float *gate, float *dst, size_t nblocks);
void  c_q8_0_dequant_mul_f32(const void *src_q8, const float *gate, float *dst, size_t nblocks);
float ai_q8_0_dot_f32(const void *src_q8, const float *x, size_t nblocks);
float c_q8_0_dot_f32(const void *src_q8, const float *x, size_t nblocks);
void  ai_bf16_to_q8_0_blocks(const uint16_t *src_bf16, void *dst_q8, size_t nblocks);
void  c_bf16_to_q8_0_blocks(const uint16_t *src_bf16, void *dst_q8, size_t nblocks);
void  ai_q8_0_to_q4_0_blocks(const void *src_q8, void *dst_q4, size_t nblocks);
void  c_q8_0_to_q4_0_blocks(const void *src_q8, void *dst_q4, size_t nblocks);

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
