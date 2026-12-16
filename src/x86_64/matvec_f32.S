#include "../asm_macros.h"

/*
 * void ai_matvec_f32(float *y, const float *W, const float *x, size_t rows, size_t cols)
 * %rdi = y, %rsi = W, %rdx = x, %rcx = rows, %r8 = cols
 *
 * x86-64 AVX2/FMA 4-row tiled matvec (16 floats/iter across 4 rows).
 */
FUNC_START(ai_matvec_f32_avx2)
    pushq   %rbx
    pushq   %r12
    pushq   %r13

    leaq    (,%r8,4), %r9               /* stride = cols * 4 */

    cmpq    $4, %rcx
    jb      .Lxmv_row1_check

.Lxmv_row4_loop:
    movq    %rsi, %r10                  /* row 0 */
    leaq    (%r10,%r9), %r11            /* row 1 */
    leaq    (%r11,%r9), %r12            /* row 2 */
    leaq    (%r12,%r9), %r13            /* row 3 */
    leaq    (%r13,%r9), %rsi            /* advance W by 4 rows */

    vxorps  %ymm0, %ymm0, %ymm0
    vxorps  %ymm1, %ymm1, %ymm1
    vxorps  %ymm2, %ymm2, %ymm2
    vxorps  %ymm3, %ymm3, %ymm3
    vxorps  %ymm4, %ymm4, %ymm4
    vxorps  %ymm5, %ymm5, %ymm5
    vxorps  %ymm6, %ymm6, %ymm6
    vxorps  %ymm7, %ymm7, %ymm7

    movq    %rdx, %rax                  /* x ptr */
    movq    %r8, %rbx                   /* k = cols */
    cmpq    $16, %rbx
    jb      .Lxmv_row4_col8

.Lxmv_row4_col16:
    vmovups (%rax), %ymm8
    vmovups 32(%rax), %ymm9
    vfmadd231ps (%r10), %ymm8, %ymm0
    vfmadd231ps 32(%r10), %ymm9, %ymm1
    vfmadd231ps (%r11), %ymm8, %ymm2
    vfmadd231ps 32(%r11), %ymm9, %ymm3
    vfmadd231ps (%r12), %ymm8, %ymm4
    vfmadd231ps 32(%r12), %ymm9, %ymm5
    vfmadd231ps (%r13), %ymm8, %ymm6
    vfmadd231ps 32(%r13), %ymm9, %ymm7
    addq    $64, %rax
    addq    $64, %r10
    addq    $64, %r11
    addq    $64, %r12
    addq    $64, %r13
    subq    $16, %rbx
    cmpq    $16, %rbx
    jae     .Lxmv_row4_col16

.Lxmv_row4_col8:
    vaddps  %ymm1, %ymm0, %ymm0
    vaddps  %ymm3, %ymm2, %ymm2
    vaddps  %ymm5, %ymm4, %ymm4
    vaddps  %ymm7, %ymm6, %ymm6

    cmpq    $8, %rbx
    jb      .Lxmv_row4_reduce
    vmovups (%rax), %ymm8
    vfmadd231ps (%r10), %ymm8, %ymm0
    vfmadd231ps (%r11), %ymm8, %ymm2
    vfmadd231ps (%r12), %ymm8, %ymm4
    vfmadd231ps (%r13), %ymm8, %ymm6
    addq    $32, %rax
    addq    $32, %r10
    addq    $32, %r11
    addq    $32, %r12
    addq    $32, %r13
    subq    $8, %rbx

.Lxmv_row4_reduce:
    /* Horizontal sum of ymm0, ymm2, ymm4, ymm6 into xmm0, xmm2, xmm4, xmm6 */
    vextractf128 $1, %ymm0, %xmm1
    vaddps  %xmm1, %xmm0, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0

    vextractf128 $1, %ymm2, %xmm3
    vaddps  %xmm3, %xmm2, %xmm2
    vhaddps %xmm2, %xmm2, %xmm2
    vhaddps %xmm2, %xmm2, %xmm2

    vextractf128 $1, %ymm4, %xmm5
    vaddps  %xmm5, %xmm4, %xmm4
    vhaddps %xmm4, %xmm4, %xmm4
    vhaddps %xmm4, %xmm4, %xmm4

    vextractf128 $1, %ymm6, %xmm7
    vaddps  %xmm7, %xmm6, %xmm6
    vhaddps %xmm6, %xmm6, %xmm6
    vhaddps %xmm6, %xmm6, %xmm6

    testq   %rbx, %rbx
    jz      .Lxmv_row4_store

.Lxmv_row4_col1:
    vmovss  (%rax), %xmm8
    vfmadd231ss (%r10), %xmm8, %xmm0
    vfmadd231ss (%r11), %xmm8, %xmm2
    vfmadd231ss (%r12), %xmm8, %xmm4
    vfmadd231ss (%r13), %xmm8, %xmm6
    addq    $4, %rax
    addq    $4, %r10
    addq    $4, %r11
    addq    $4, %r12
    addq    $4, %r13
    decq    %rbx
    jnz     .Lxmv_row4_col1

.Lxmv_row4_store:
    vmovss  %xmm0, (%rdi)
    vmovss  %xmm2, 4(%rdi)
    vmovss  %xmm4, 8(%rdi)
    vmovss  %xmm6, 12(%rdi)
    addq    $16, %rdi
    subq    $4, %rcx
    cmpq    $4, %rcx
    jae     .Lxmv_row4_loop

.Lxmv_row1_check:
    testq   %rcx, %rcx
    jz      .Lxmv_done

.Lxmv_row1_loop:
    movq    %rsi, %r10
    addq    %r9, %rsi
    movq    %rdx, %rax
    movq    %r8, %rbx
    vxorps  %ymm0, %ymm0, %ymm0
    vxorps  %ymm1, %ymm1, %ymm1

    cmpq    $16, %rbx
    jb      .Lxmv_row1_col8

.Lxmv_row1_col16:
    vmovups (%rax), %ymm8
    vmovups 32(%rax), %ymm9
    vfmadd231ps (%r10), %ymm8, %ymm0
    vfmadd231ps 32(%r10), %ymm9, %ymm1
    addq    $64, %rax
    addq    $64, %r10
    subq    $16, %rbx
    cmpq    $16, %rbx
    jae     .Lxmv_row1_col16

.Lxmv_row1_col8:
    vaddps  %ymm1, %ymm0, %ymm0
    cmpq    $8, %rbx
    jb      .Lxmv_row1_reduce
    vmovups (%rax), %ymm8
    vfmadd231ps (%r10), %ymm8, %ymm0
    addq    $32, %rax
    addq    $32, %r10
    subq    $8, %rbx

.Lxmv_row1_reduce:
    vextractf128 $1, %ymm0, %xmm1
    vaddps  %xmm1, %xmm0, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0
    testq   %rbx, %rbx
    jz      .Lxmv_row1_store

.Lxmv_row1_col1:
    vmovss  (%rax), %xmm8
    vfmadd231ss (%r10), %xmm8, %xmm0
    addq    $4, %rax
    addq    $4, %r10
    decq    %rbx
    jnz     .Lxmv_row1_col1

.Lxmv_row1_store:
    vmovss  %xmm0, (%rdi)
    addq    $4, %rdi
    decq    %rcx
    jnz     .Lxmv_row1_loop

.Lxmv_done:
    vzeroupper
    popq    %r13
    popq    %r12
    popq    %rbx
    ret
FUNC_END(ai_matvec_f32_avx2)
