#include "../asm_macros.h"

/*
 * void ai_axpy_f32(float *dst, const float *src, float a, size_t n)
 * %rdi = dst, %rsi = src, %xmm0 = a, %rdx = n
 */
FUNC_START(ai_axpy_f32_avx2)
    vbroadcastss %xmm0, %ymm0
    cmpq    $16, %rdx
    jb      .Lxaxpy_check8

.Lxaxpy_loop16:
    vmovups (%rdi), %ymm1
    vmovups 32(%rdi), %ymm2
    vfmadd231ps (%rsi), %ymm0, %ymm1
    vfmadd231ps 32(%rsi), %ymm0, %ymm2
    vmovups %ymm1, (%rdi)
    vmovups %ymm2, 32(%rdi)
    addq    $64, %rdi
    addq    $64, %rsi
    subq    $16, %rdx
    cmpq    $16, %rdx
    jae     .Lxaxpy_loop16

.Lxaxpy_check8:
    cmpq    $8, %rdx
    jb      .Lxaxpy_check1
    vmovups (%rdi), %ymm1
    vfmadd231ps (%rsi), %ymm0, %ymm1
    vmovups %ymm1, (%rdi)
    addq    $32, %rdi
    addq    $32, %rsi
    subq    $8, %rdx

.Lxaxpy_check1:
    testq   %rdx, %rdx
    jz      .Lxaxpy_done

.Lxaxpy_loop1:
    vmovss  (%rdi), %xmm1
    vfmadd231ss (%rsi), %xmm0, %xmm1
    vmovss  %xmm1, (%rdi)
    addq    $4, %rdi
    addq    $4, %rsi
    decq    %rdx
    jnz     .Lxaxpy_loop1

.Lxaxpy_done:
    vzeroupper
    ret
FUNC_END(ai_axpy_f32_avx2)

/*
 * void ai_add_f32(float *dst, const float *src, size_t n)
 * %rdi = dst, %rsi = src, %rdx = n
 */
FUNC_START(ai_add_f32_avx2)
    cmpq    $16, %rdx
    jb      .Lxadd_check8

.Lxadd_loop16:
    vmovups (%rdi), %ymm1
    vmovups 32(%rdi), %ymm2
    vaddps  (%rsi), %ymm1, %ymm1
    vaddps  32(%rsi), %ymm2, %ymm2
    vmovups %ymm1, (%rdi)
    vmovups %ymm2, 32(%rdi)
    addq    $64, %rdi
    addq    $64, %rsi
    subq    $16, %rdx
    cmpq    $16, %rdx
    jae     .Lxadd_loop16

.Lxadd_check8:
    cmpq    $8, %rdx
    jb      .Lxadd_check1
    vmovups (%rdi), %ymm1
    vaddps  (%rsi), %ymm1, %ymm1
    vmovups %ymm1, (%rdi)
    addq    $32, %rdi
    addq    $32, %rsi
    subq    $8, %rdx

.Lxadd_check1:
    testq   %rdx, %rdx
    jz      .Lxadd_done

.Lxadd_loop1:
    vmovss  (%rdi), %xmm1
    vaddss  (%rsi), %xmm1, %xmm1
    vmovss  %xmm1, (%rdi)
    addq    $4, %rdi
    addq    $4, %rsi
    decq    %rdx
    jnz     .Lxadd_loop1

.Lxadd_done:
    vzeroupper
    ret
FUNC_END(ai_add_f32_avx2)

/*
 * void ai_rope_apply_f32(float *head, const float *cos_tab, const float *sin_tab, size_t half)
 * %rdi = head, %rsi = cos_tab, %rdx = sin_tab, %rcx = half
 */
FUNC_START(ai_rope_apply_f32_avx2)
    leaq    (%rdi,%rcx,4), %r8          /* head + half */
    cmpq    $8, %rcx
    jb      .Lxrope_check1

.Lxrope_loop8:
    vmovups (%rdi), %ymm0               /* v0 */
    vmovups (%r8), %ymm1                /* v1 */
    vmovups (%rsi), %ymm2               /* c */
    vmovups (%rdx), %ymm3               /* s */
    vmulps  %ymm2, %ymm0, %ymm4         /* v0 * c */
    vfnmadd231ps %ymm3, %ymm1, %ymm4    /* - v1 * s */
    vmulps  %ymm3, %ymm0, %ymm5         /* v0 * s */
    vfmadd231ps %ymm2, %ymm1, %ymm5     /* + v1 * c */
    vmovups %ymm4, (%rdi)
    vmovups %ymm5, (%r8)
    addq    $32, %rdi
    addq    $32, %r8
    addq    $32, %rsi
    addq    $32, %rdx
    subq    $8, %rcx
    cmpq    $8, %rcx
    jae     .Lxrope_loop8

.Lxrope_check1:
    testq   %rcx, %rcx
    jz      .Lxrope_done

.Lxrope_loop1:
    vmovss  (%rdi), %xmm0
    vmovss  (%r8), %xmm1
    vmovss  (%rsi), %xmm2
    vmovss  (%rdx), %xmm3
    vmulss  %xmm2, %xmm0, %xmm4
    vfnmadd231ss %xmm3, %xmm1, %xmm4
    vmulss  %xmm3, %xmm0, %xmm5
    vfmadd231ss %xmm2, %xmm1, %xmm5
    vmovss  %xmm4, (%rdi)
    vmovss  %xmm5, (%r8)
    addq    $4, %rdi
    addq    $4, %r8
    addq    $4, %rsi
    addq    $4, %rdx
    decq    %rcx
    jnz     .Lxrope_loop1

.Lxrope_done:
    vzeroupper
    ret
FUNC_END(ai_rope_apply_f32_avx2)
