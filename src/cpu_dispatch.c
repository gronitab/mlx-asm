#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "kernels.h"

#if defined(__APPLE__) && defined(__aarch64__)
#include <sys/sysctl.h>
#elif defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#endif

#if !defined(AI_PORTABLE) && defined(__x86_64__)
float ai_dot_f32_avx2(const float *a, const float *b, size_t n);
void  ai_matvec_f32_avx2(float *y, const float *W, const float *x, size_t rows, size_t cols);
void  ai_matvec_q8_0_avx2(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks);
void  ai_matmul_q8_0_b4_avx2(float *Y, const ai_block_q8_0 *W, const ai_block_q8_0 *X, size_t rows, size_t nblocks, size_t y_stride);
void  ai_matvec_q8_0_avx512(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks);
void  ai_matmul_q8_0_b4_avx512(float *Y, const ai_block_q8_0 *W, const ai_block_q8_0 *X, size_t rows, size_t nblocks, size_t y_stride);
void  ai_matvec_q4_0_avx2(float *y, const ai_block_q4_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks);
void  ai_rmsnorm_f32_avx2(float *out, const float *x, const float *weight, size_t n, float eps);
void  ai_axpy_f32_avx2(float *dst, const float *src, float a, size_t n);
void  ai_add_f32_avx2(float *dst, const float *src, size_t n);
void  ai_rope_apply_f32_avx2(float *head, const float *cos_tab, const float *sin_tab, size_t half);
void  ai_iq4nl_dequant_blocks_avx2(const void *src, float *dst, size_t nblocks);
void  ai_q8_0_dequant_mul_f32_avx2(const void *src_q8, const float *gate, float *dst, size_t nblocks);
float ai_q8_0_dot_f32_avx2(const void *src_q8, const float *x, size_t nblocks);
void  ai_bf16_to_q8_0_blocks_avx2(const uint16_t *src_bf16, void *dst_q8, size_t nblocks);
void  ai_q8_0_to_q4_0_blocks_avx2(const void *src_q8, void *dst_q4, size_t nblocks);
void  ai_quantize_q8_0_avx2(const float *src, ai_block_q8_0 *dst, size_t n);
#elif !defined(AI_PORTABLE) && defined(__aarch64__)
float ai_dot_f32_neon(const float *a, const float *b, size_t n);
void  ai_matvec_f32_neon(float *y, const float *W, const float *x, size_t rows, size_t cols);
void  ai_matvec_q8_0_dotprod(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks);
void  ai_matmul_q8_0_b4_dotprod(float *Y, const ai_block_q8_0 *W, const ai_block_q8_0 *X, size_t rows, size_t nblocks, size_t y_stride);
void  ai_matmul_q8_0_b4_i8mm(float *Y, const ai_block_q8_0 *W, const ai_block_q8_0 *X, size_t rows, size_t nblocks, size_t y_stride);
void  ai_matvec_q4_0_dotprod(float *y, const ai_block_q4_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks);
void  ai_quantize_q8_0_fp16(const float *src, ai_block_q8_0 *dst, size_t n);
void  ai_rmsnorm_f32_neon(float *out, const float *x, const float *weight, size_t n, float eps);
void  ai_axpy_f32_neon(float *dst, const float *src, float a, size_t n);
void  ai_add_f32_neon(float *dst, const float *src, size_t n);
void  ai_rope_apply_f32_neon(float *head, const float *cos_tab, const float *sin_tab, size_t half);
void  ai_iq4nl_dequant_blocks_fp16(const void *src, float *dst, size_t nblocks);
void  ai_q8_0_dequant_mul_f32_fp16(const void *src_q8, const float *gate, float *dst, size_t nblocks);
float ai_q8_0_dot_f32_fp16(const void *src_q8, const float *x, size_t nblocks);
void  ai_bf16_to_q8_0_blocks_fp16(const uint16_t *src_bf16, void *dst_q8, size_t nblocks);
void  ai_q8_0_to_q4_0_blocks_fp16(const void *src_q8, void *dst_q4, size_t nblocks);
#endif

typedef struct {
    float (*dot_f32)(const float *, const float *, size_t);
    void  (*matvec_f32)(float *, const float *, const float *, size_t, size_t);
    void  (*quantize_q8_0)(const float *, ai_block_q8_0 *, size_t);
    void  (*matvec_q8_0)(float *, const ai_block_q8_0 *, const ai_block_q8_0 *, size_t, size_t);
    void  (*matmul_q8_0_b4)(float *, const ai_block_q8_0 *, const ai_block_q8_0 *, size_t, size_t, size_t);
    void  (*matvec_q4_0)(float *, const ai_block_q4_0 *, const ai_block_q8_0 *, size_t, size_t);
    void  (*rmsnorm_f32)(float *, const float *, const float *, size_t, float);
    void  (*axpy_f32)(float *, const float *, float, size_t);
    void  (*add_f32)(float *, const float *, size_t);
    void  (*rope_apply_f32)(float *, const float *, const float *, size_t);
    void  (*iq4nl_dequant)(const void *, float *, size_t);
    void  (*q8_dequant_mul)(const void *, const float *, float *, size_t);
    float (*q8_dot_f32)(const void *, const float *, size_t);
    void  (*bf16_to_q8)(const uint16_t *, void *, size_t);
    void  (*q8_to_q4)(const void *, void *, size_t);
} ai_dispatch_t;

static ai_dispatch_t g_ops;
static uint32_t g_caps = 0;
static const char *g_isa_name = "scalar";
static int g_inited = 0;

static void bind_scalar(void)
{
    g_ops.dot_f32        = cvec_dot_f32;
    g_ops.matvec_f32     = cvec_matvec_f32;
    g_ops.quantize_q8_0  = c_quantize_q8_0;
    g_ops.matvec_q8_0    = cvec_matvec_q8_0;
    g_ops.matmul_q8_0_b4 = c_matmul_q8_0_b4;
    g_ops.matvec_q4_0    = c_matvec_q4_0;
    g_ops.rmsnorm_f32    = cvec_rmsnorm_f32;
    g_ops.axpy_f32       = c_axpy_f32;
    g_ops.add_f32        = c_add_f32;
    g_ops.rope_apply_f32 = c_rope_apply_f32;
    g_ops.iq4nl_dequant  = c_iq4nl_dequant_blocks;
    g_ops.q8_dequant_mul = c_q8_0_dequant_mul_f32;
    g_ops.q8_dot_f32     = c_q8_0_dot_f32;
    g_ops.bf16_to_q8     = c_bf16_to_q8_0_blocks;
    g_ops.q8_to_q4       = c_q8_0_to_q4_0_blocks;
    g_isa_name           = "portable-c";
}

#if !defined(AI_PORTABLE) && defined(__x86_64__)
static void x86_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d)
{
    __asm__ __volatile__("cpuid"
                         : "=a"(*a), "=b"(*b), "=c"(*c), "=d"(*d)
                         : "a"(leaf), "c"(subleaf));
}

static uint64_t x86_xgetbv0(void)
{
    uint32_t lo, hi;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((uint64_t)hi << 32) | lo;
}

static uint32_t detect_caps(void)
{
    uint32_t a, b, c, d, caps = 0;
    x86_cpuid(0, 0, &a, &b, &c, &d);
    uint32_t max_leaf = a;
    if (max_leaf < 1) return 0;

    x86_cpuid(1, 0, &a, &b, &c, &d);
    int has_osxsave = (int)((c >> 27) & 1u);
    int has_avx     = (int)((c >> 28) & 1u);
    int has_fma     = (int)((c >> 12) & 1u);
    int has_f16c    = (int)((c >> 29) & 1u);
    if (!has_osxsave || !has_avx) return 0;

    uint64_t xcr0 = x86_xgetbv0();
    int os_ymm = ((xcr0 & 0x6u) == 0x6u);
    int os_zmm = ((xcr0 & 0xe6u) == 0xe6u);
    if (!os_ymm) return 0;

    if (has_fma) caps |= AI_CAP_FMA;
    if (has_f16c) caps |= AI_CAP_F16C;

    if (max_leaf >= 7) {
        x86_cpuid(7, 0, &a, &b, &c, &d);
        if ((b >> 5) & 1u) caps |= AI_CAP_AVX2;
        if (os_zmm) {
            if ((b >> 16) & 1u) caps |= AI_CAP_AVX512F;
            if ((b >> 30) & 1u) caps |= AI_CAP_AVX512BW;
            if ((b >> 31) & 1u) caps |= AI_CAP_AVX512VL;
            if ((c >> 11) & 1u) caps |= AI_CAP_AVX512VNNI;
        }
    }
    return caps;
}

static void bind_avx2(void)
{
    g_ops.dot_f32        = ai_dot_f32_avx2;
    g_ops.matvec_f32     = ai_matvec_f32_avx2;
    g_ops.quantize_q8_0  = ai_quantize_q8_0_avx2;
    g_ops.matvec_q8_0    = ai_matvec_q8_0_avx2;
    g_ops.matmul_q8_0_b4 = ai_matmul_q8_0_b4_avx2;
    g_ops.matvec_q4_0    = ai_matvec_q4_0_avx2;
    g_ops.rmsnorm_f32    = ai_rmsnorm_f32_avx2;
    g_ops.axpy_f32       = ai_axpy_f32_avx2;
    g_ops.add_f32        = ai_add_f32_avx2;
    g_ops.rope_apply_f32 = ai_rope_apply_f32_avx2;
    g_ops.iq4nl_dequant  = ai_iq4nl_dequant_blocks_avx2;
    g_ops.q8_dequant_mul = ai_q8_0_dequant_mul_f32_avx2;
    g_ops.q8_dot_f32     = ai_q8_0_dot_f32_avx2;
    g_ops.bf16_to_q8     = ai_bf16_to_q8_0_blocks_avx2;
    g_ops.q8_to_q4       = ai_q8_0_to_q4_0_blocks_avx2;
    g_isa_name           = "x86_64-avx2-fma";
}

static void bind_avx512(void)
{
    bind_avx2();
    g_ops.matvec_q8_0    = ai_matvec_q8_0_avx512;
    g_ops.matmul_q8_0_b4 = ai_matmul_q8_0_b4_avx512;
    g_isa_name           = "x86_64-avx512-vnni";
}

#elif !defined(AI_PORTABLE) && defined(__aarch64__)
static uint32_t detect_caps(void)
{
    uint32_t caps = AI_CAP_NEON;
#if defined(__APPLE__)
    int val = 0;
    size_t sz = sizeof(val);
    if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &val, &sz, NULL, 0) == 0 && val) caps |= AI_CAP_DOTPROD;
    val = 0; sz = sizeof(val);
    if (sysctlbyname("hw.optional.arm.FEAT_FP16", &val, &sz, NULL, 0) == 0 && val) caps |= AI_CAP_FP16;
    val = 0; sz = sizeof(val);
    if (sysctlbyname("hw.optional.arm.FEAT_I8MM", &val, &sz, NULL, 0) == 0 && val) caps |= AI_CAP_I8MM;
#elif defined(__linux__)
    unsigned long hwcap = getauxval(AT_HWCAP);
    unsigned long hwcap2 = getauxval(AT_HWCAP2);
    if (hwcap & (1ul << 20)) caps |= AI_CAP_DOTPROD;
    if (hwcap & (1ul << 9))  caps |= AI_CAP_FP16;
    if (hwcap2 & (1ul << 13)) caps |= AI_CAP_I8MM;
#endif
    return caps;
}

static void bind_neon(void)
{
    bind_scalar();
    g_ops.dot_f32        = ai_dot_f32_neon;
    g_ops.matvec_f32     = ai_matvec_f32_neon;
    g_ops.rmsnorm_f32    = ai_rmsnorm_f32_neon;
    g_ops.axpy_f32       = ai_axpy_f32_neon;
    g_ops.add_f32        = ai_add_f32_neon;
    g_ops.rope_apply_f32 = ai_rope_apply_f32_neon;
    g_isa_name           = "aarch64-neon";
}

static void bind_dotprod(void)
{
    bind_neon();
    g_ops.quantize_q8_0  = ai_quantize_q8_0_fp16;
    g_ops.matvec_q8_0    = ai_matvec_q8_0_dotprod;
    g_ops.matmul_q8_0_b4 = ai_matmul_q8_0_b4_dotprod;
    g_ops.matvec_q4_0    = ai_matvec_q4_0_dotprod;
    g_ops.iq4nl_dequant  = ai_iq4nl_dequant_blocks_fp16;
    g_ops.q8_dequant_mul = ai_q8_0_dequant_mul_f32_fp16;
    g_ops.q8_dot_f32     = ai_q8_0_dot_f32_fp16;
    g_ops.bf16_to_q8     = ai_bf16_to_q8_0_blocks_fp16;
    g_ops.q8_to_q4       = ai_q8_0_to_q4_0_blocks_fp16;
    g_isa_name           = "aarch64-dotprod-fp16";
}

static void bind_i8mm(void)
{
    bind_dotprod();
    g_ops.matmul_q8_0_b4 = ai_matmul_q8_0_b4_i8mm;
    g_isa_name           = "aarch64-i8mm-dotprod-fp16";
}
#else
static uint32_t detect_caps(void)
{
    return 0;
}
#endif

static int apply_isa(const char *req)
{
    if (!req || strcmp(req, "auto") == 0) {
#if !defined(AI_PORTABLE) && defined(__x86_64__)
        uint32_t avx512_need = AI_CAP_AVX2 | AI_CAP_FMA | AI_CAP_F16C |
                               AI_CAP_AVX512F | AI_CAP_AVX512BW | AI_CAP_AVX512VL | AI_CAP_AVX512VNNI;
        uint32_t avx2_need = AI_CAP_AVX2 | AI_CAP_FMA | AI_CAP_F16C;
        if ((g_caps & avx512_need) == avx512_need) { bind_avx512(); return 0; }
        if ((g_caps & avx2_need) == avx2_need) { bind_avx2(); return 0; }
        bind_scalar();
        return 0;
#elif !defined(AI_PORTABLE) && defined(__aarch64__)
        uint32_t i8mm_need = AI_CAP_NEON | AI_CAP_DOTPROD | AI_CAP_FP16 | AI_CAP_I8MM;
        uint32_t dp_need = AI_CAP_NEON | AI_CAP_DOTPROD | AI_CAP_FP16;
        if ((g_caps & i8mm_need) == i8mm_need) { bind_i8mm(); return 0; }
        if ((g_caps & dp_need) == dp_need) { bind_dotprod(); return 0; }
        if (g_caps & AI_CAP_NEON) { bind_neon(); return 0; }
        bind_scalar();
        return 0;
#else
        bind_scalar();
        return 0;
#endif
    }
    if (strcmp(req, "scalar") == 0 || strcmp(req, "portable") == 0) {
        bind_scalar();
        return 0;
    }
#if !defined(AI_PORTABLE) && defined(__x86_64__)
    if (strcmp(req, "avx2") == 0) {
        uint32_t need = AI_CAP_AVX2 | AI_CAP_FMA | AI_CAP_F16C;
        if ((g_caps & need) != need) return -1;
        bind_avx2();
        return 0;
    }
    if (strcmp(req, "avx512") == 0) {
        uint32_t need = AI_CAP_AVX2 | AI_CAP_FMA | AI_CAP_F16C |
                        AI_CAP_AVX512F | AI_CAP_AVX512BW | AI_CAP_AVX512VL | AI_CAP_AVX512VNNI;
        if ((g_caps & need) != need) return -1;
        bind_avx512();
        return 0;
    }
#elif !defined(AI_PORTABLE) && defined(__aarch64__)
    if (strcmp(req, "neon") == 0) {
        bind_neon();
        return 0;
    }
    if (strcmp(req, "dotprod") == 0) {
        uint32_t need = AI_CAP_NEON | AI_CAP_DOTPROD | AI_CAP_FP16;
        if ((g_caps & need) != need) return -1;
        bind_dotprod();
        return 0;
    }
    if (strcmp(req, "i8mm") == 0) {
        uint32_t need = AI_CAP_NEON | AI_CAP_DOTPROD | AI_CAP_FP16 | AI_CAP_I8MM;
        if ((g_caps & need) != need) return -1;
        bind_i8mm();
        return 0;
    }
#endif
    return -1;
}

__attribute__((constructor))
static void ai_dispatch_init(void)
{
    if (g_inited) return;
    g_caps = detect_caps();
    const char *env = getenv("MLXASM_ISA");
    if (!env || apply_isa(env) != 0) {
        apply_isa("auto");
    }
    g_inited = 1;
}

uint32_t ai_cpu_caps(void)
{
    if (!g_inited) ai_dispatch_init();
    return g_caps;
}

const char *ai_cpu_isa_name(void)
{
    if (!g_inited) ai_dispatch_init();
    return g_isa_name;
}

int ai_cpu_set_isa(const char *isa_name)
{
    if (!g_inited) ai_dispatch_init();
    return apply_isa(isa_name);
}

float ai_dot_f32(const float *a, const float *b, size_t n) { return g_ops.dot_f32(a, b, n); }
void  ai_matvec_f32(float *y, const float *W, const float *x, size_t rows, size_t cols) { g_ops.matvec_f32(y, W, x, rows, cols); }
void  ai_quantize_q8_0(const float *src, ai_block_q8_0 *dst, size_t n) { g_ops.quantize_q8_0(src, dst, n); }
void  ai_matvec_q8_0(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks) { g_ops.matvec_q8_0(y, W, x, rows, nblocks); }
void  ai_matmul_q8_0_b4(float *Y, const ai_block_q8_0 *W, const ai_block_q8_0 *X, size_t rows, size_t nblocks, size_t y_stride) { g_ops.matmul_q8_0_b4(Y, W, X, rows, nblocks, y_stride); }
void  ai_matvec_q4_0(float *y, const ai_block_q4_0 *W, const ai_block_q8_0 *x, size_t rows, size_t nblocks) { g_ops.matvec_q4_0(y, W, x, rows, nblocks); }
void  ai_rmsnorm_f32(float *out, const float *x, const float *weight, size_t n, float eps) { g_ops.rmsnorm_f32(out, x, weight, n, eps); }
void  ai_axpy_f32(float *dst, const float *src, float a, size_t n) { g_ops.axpy_f32(dst, src, a, n); }
void  ai_add_f32(float *dst, const float *src, size_t n) { g_ops.add_f32(dst, src, n); }
void  ai_rope_apply_f32(float *head, const float *cos_tab, const float *sin_tab, size_t half) { g_ops.rope_apply_f32(head, cos_tab, sin_tab, half); }
void  ai_iq4nl_dequant_blocks(const void *src, float *dst, size_t nblocks) { g_ops.iq4nl_dequant(src, dst, nblocks); }
void  ai_q8_0_dequant_mul_f32(const void *src_q8, const float *gate, float *dst, size_t nblocks) { g_ops.q8_dequant_mul(src_q8, gate, dst, nblocks); }
float ai_q8_0_dot_f32(const void *src_q8, const float *x, size_t nblocks) { return g_ops.q8_dot_f32(src_q8, x, nblocks); }
void  ai_bf16_to_q8_0_blocks(const uint16_t *src_bf16, void *dst_q8, size_t nblocks) { g_ops.bf16_to_q8(src_bf16, dst_q8, nblocks); }
void  ai_q8_0_to_q4_0_blocks(const void *src_q8, void *dst_q4, size_t nblocks) { g_ops.q8_to_q4(src_q8, dst_q4, nblocks); }
