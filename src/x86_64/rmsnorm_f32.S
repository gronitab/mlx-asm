#include "../asm_macros.h"

/*
 * void ai_rmsnorm_f32(float *out, const float *x, const float *weight, size_t n, float eps)
 * %rdi = out, %rsi = x, %rdx = weight, %rcx = n, %xmm0 = eps
 *
 * Two-pass x86-64 AVX2/FMA RMSNorm (32 floats/iter).
 */
FUNC_START(ai_rmsnorm_f32_avx2)
    testq   %rcx, %rcx
    jz      .Lxrms_done

    movq    %rsi, %r8                   /* x ptr for pass 1 */
    movq    %rcx, %r9                   /* remaining count */
    vxorps  %ymm1, %ymm1, %ymm1
    vxorps  %ymm2, %ymm2, %ymm2
    vxorps  %ymm3, %ymm3, %ymm3
    vxorps  %ymm4, %ymm4, %ymm4

    cmpq    $32, %r9
    jb      .Lxrms_ss_check8

.Lxrms_ss_loop32:
    vmovups (%r8), %ymm5
    vmovups 32(%r8), %ymm6
    vmovups 64(%r8), %ymm7
    vmovups 96(%r8), %ymm8
    vfmadd231ps %ymm5, %ymm5, %ymm1
    vfmadd231ps %ymm6, %ymm6, %ymm2
    vfmadd231ps %ymm7, %ymm7, %ymm3
    vfmadd231ps %ymm8, %ymm8, %ymm4
    addq    $128, %r8
    subq    $32, %r9
    cmpq    $32, %r9
    jae     .Lxrms_ss_loop32

.Lxrms_ss_check8:
    vaddps  %ymm2, %ymm1, %ymm1
    vaddps  %ymm4, %ymm3, %ymm3
    vaddps  %ymm3, %ymm1, %ymm1

    cmpq    $8, %r9
    jb      .Lxrms_ss_reduce

.Lxrms_ss_loop8:
    vmovups (%r8), %ymm5
    vfmadd231ps %ymm5, %ymm5, %ymm1
    addq    $32, %r8
    subq    $8, %r9
    cmpq    $8, %r9
    jae     .Lxrms_ss_loop8

.Lxrms_ss_reduce:
    vextractf128 $1, %ymm1, %xmm2
    vaddps  %xmm2, %xmm1, %xmm1
    vhaddps %xmm1, %xmm1, %xmm1
    vhaddps %xmm1, %xmm1, %xmm1
    testq   %r9, %r9
    jz      .Lxrms_scale

.Lxrms_ss_loop1:
    vmovss  (%r8), %xmm5
    vfmadd231ss %xmm5, %xmm5, %xmm1
    addq    $4, %r8
    decq    %r9
    jnz     .Lxrms_ss_loop1

.Lxrms_scale:
    vcvtsi2ssq %rcx, %xmm2, %xmm2       /* (float)n */
    vdivss  %xmm2, %xmm1, %xmm1         /* ss / n */
    vaddss  %xmm0, %xmm1, %xmm1         /* ss / n + eps */
    vsqrtss %xmm1, %xmm1, %xmm1
    movl    $0x3f800000, %eax           /* 1.0f */
    vmovd   %eax, %xmm2
    vdivss  %xmm1, %xmm2, %xmm1         /* scale = 1.0f / sqrt(...) */
    vbroadcastss %xmm1, %ymm5

    /* Pass 2: out[i] = x[i] * scale * weight[i] */
    movq    %rcx, %r9
    cmpq    $32, %r9
    jb      .Lxrms_out_check8

.Lxrms_out_loop32:
    vmulps  (%rsi), %ymm5, %ymm6
    vmulps  32(%rsi), %ymm5, %ymm7
    vmulps  64(%rsi), %ymm5, %ymm8
    vmulps  96(%rsi), %ymm5, %ymm9
    vmulps  (%rdx), %ymm6, %ymm6
    vmulps  32(%rdx), %ymm7, %ymm7
    vmulps  64(%rdx), %ymm8, %ymm8
    vmulps  96(%rdx), %ymm9, %ymm9
    vmovups %ymm6, (%rdi)
    vmovups %ymm7, 32(%rdi)
    vmovups %ymm8, 64(%rdi)
    vmovups %ymm9, 96(%rdi)
    addq    $128, %rsi
    addq    $128, %rdx
    addq    $128, %rdi
    subq    $32, %r9
    cmpq    $32, %r9
    jae     .Lxrms_out_loop32

.Lxrms_out_check8:
    cmpq    $8, %r9
    jb      .Lxrms_out_check1

.Lxrms_out_loop8:
    vmulps  (%rsi), %ymm5, %ymm6
    vmulps  (%rdx), %ymm6, %ymm6
    vmovups %ymm6, (%rdi)
    addq    $32, %rsi
    addq    $32, %rdx
    addq    $32, %rdi
    subq    $8, %r9
    cmpq    $8, %r9
    jae     .Lxrms_out_loop8

.Lxrms_out_check1:
    testq   %r9, %r9
    jz      .Lxrms_done

.Lxrms_out_loop1:
    vmulss  (%rsi), %xmm1, %xmm6
    vmulss  (%rdx), %xmm6, %xmm6
    vmovss  %xmm6, (%rdi)
    addq    $4, %rsi
    addq    $4, %rdx
    addq    $4, %rdi
    decq    %r9
    jnz     .Lxrms_out_loop1

.Lxrms_done:
    vzeroupper
    ret
FUNC_END(ai_rmsnorm_f32_avx2)
