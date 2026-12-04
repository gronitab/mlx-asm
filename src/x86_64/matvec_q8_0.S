#include "../asm_macros.h"

/*
 * void ai_matvec_q8_0(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x,
 *                     size_t rows, size_t nblocks)
 * %rdi = y, %rsi = W, %rdx = x, %rcx = rows, %r8 = nblocks
 *
 * Native 34-byte GGUF Q8_0 block layout:
 *   offset 0: uint16_t d (IEEE fp16 scale)
 *   offset 2: int8_t qs[32]
 *
 * x86-64 AVX2 + F16C 4-row tiled Q8_0 matvec.
 */
FUNC_START(ai_matvec_q8_0)
    pushq   %rbx
    pushq   %r12
    pushq   %r13
    pushq   %r14

    /* stride = nblocks * 34 */
    movq    %r8, %r9
    shlq    $4, %r9                     /* 16 * nblocks */
    addq    %r8, %r9                    /* 17 * nblocks */
    shlq    $1, %r9                     /* 34 * nblocks */

    cmpq    $4, %rcx
    jb      .Lxq8_row1_check

.Lxq8_row4_loop:
    movq    %rsi, %r10                  /* row 0 */
    leaq    (%r10,%r9), %r11            /* row 1 */
    leaq    (%r11,%r9), %r12            /* row 2 */
    leaq    (%r12,%r9), %r13            /* row 3 */
    leaq    (%r13,%r9), %rsi            /* advance W by 4 rows */

    vxorps  %xmm0, %xmm0, %xmm0
    vxorps  %xmm1, %xmm1, %xmm1
    vxorps  %xmm2, %xmm2, %xmm2
    vxorps  %xmm3, %xmm3, %xmm3

    movq    %rdx, %rax                  /* x ptr */
    movq    %r8, %rbx                   /* remaining blocks */
    testq   %rbx, %rbx
    jz      .Lxq8_row4_store

.Lxq8_blk4_loop:
    movzwl      (%rax), %r14d
    vmovd       %r14d, %xmm4
    vcvtph2ps   %xmm4, %xmm4            /* dx */
    vpmovsxbw   2(%rax), %ymm5          /* x.qs[0..15] */
    vpmovsxbw   18(%rax), %ymm6         /* x.qs[16..31] */
    addq        $34, %rax

    /* Row 0 */
    vpmovsxbw   2(%r10), %ymm7
    vpmovsxbw   18(%r10), %ymm8
    vpmaddwd    %ymm5, %ymm7, %ymm7
    vpmaddwd    %ymm6, %ymm8, %ymm8
    vpaddd      %ymm8, %ymm7, %ymm7
    vextracti128 $1, %ymm7, %xmm8
    vpaddd      %xmm8, %xmm7, %xmm7
    vphaddd     %xmm7, %xmm7, %xmm7
    vphaddd     %xmm7, %xmm7, %xmm7
    vcvtdq2ps   %xmm7, %xmm7
    movzwl      (%r10), %r14d
    vmovd       %r14d, %xmm8
    vcvtph2ps   %xmm8, %xmm8
    vmulss      %xmm4, %xmm8, %xmm8
    vfmadd231ss %xmm8, %xmm7, %xmm0
    addq        $34, %r10

    /* Row 1 */
    vpmovsxbw   2(%r11), %ymm7
    vpmovsxbw   18(%r11), %ymm8
    vpmaddwd    %ymm5, %ymm7, %ymm7
    vpmaddwd    %ymm6, %ymm8, %ymm8
    vpaddd      %ymm8, %ymm7, %ymm7
    vextracti128 $1, %ymm7, %xmm8
    vpaddd      %xmm8, %xmm7, %xmm7
    vphaddd     %xmm7, %xmm7, %xmm7
    vphaddd     %xmm7, %xmm7, %xmm7
    vcvtdq2ps   %xmm7, %xmm7
    movzwl      (%r11), %r14d
    vmovd       %r14d, %xmm8
    vcvtph2ps   %xmm8, %xmm8
    vmulss      %xmm4, %xmm8, %xmm8
    vfmadd231ss %xmm8, %xmm7, %xmm1
    addq        $34, %r11

    /* Row 2 */
    vpmovsxbw   2(%r12), %ymm7
    vpmovsxbw   18(%r12), %ymm8
    vpmaddwd    %ymm5, %ymm7, %ymm7
    vpmaddwd    %ymm6, %ymm8, %ymm8
    vpaddd      %ymm8, %ymm7, %ymm7
    vextracti128 $1, %ymm7, %xmm8
    vpaddd      %xmm8, %xmm7, %xmm7
    vphaddd     %xmm7, %xmm7, %xmm7
    vphaddd     %xmm7, %xmm7, %xmm7
    vcvtdq2ps   %xmm7, %xmm7
    movzwl      (%r12), %r14d
    vmovd       %r14d, %xmm8
    vcvtph2ps   %xmm8, %xmm8
    vmulss      %xmm4, %xmm8, %xmm8
    vfmadd231ss %xmm8, %xmm7, %xmm2
    addq        $34, %r12

    /* Row 3 */
    vpmovsxbw   2(%r13), %ymm7
    vpmovsxbw   18(%r13), %ymm8
    vpmaddwd    %ymm5, %ymm7, %ymm7
    vpmaddwd    %ymm6, %ymm8, %ymm8
    vpaddd      %ymm8, %ymm7, %ymm7
    vextracti128 $1, %ymm7, %xmm8
    vpaddd      %xmm8, %xmm7, %xmm7
    vphaddd     %xmm7, %xmm7, %xmm7
    vphaddd     %xmm7, %xmm7, %xmm7
    vcvtdq2ps   %xmm7, %xmm7
    movzwl      (%r13), %r14d
    vmovd       %r14d, %xmm8
    vcvtph2ps   %xmm8, %xmm8
    vmulss      %xmm4, %xmm8, %xmm8
    vfmadd231ss %xmm8, %xmm7, %xmm3
    addq        $34, %r13

    decq        %rbx
    jnz         .Lxq8_blk4_loop

.Lxq8_row4_store:
    vmovss  %xmm0, (%rdi)
    vmovss  %xmm1, 4(%rdi)
    vmovss  %xmm2, 8(%rdi)
    vmovss  %xmm3, 12(%rdi)
    addq    $16, %rdi
    subq    $4, %rcx
    cmpq    $4, %rcx
    jae     .Lxq8_row4_loop

.Lxq8_row1_check:
    testq   %rcx, %rcx
    jz      .Lxq8_done

.Lxq8_row1_loop:
    movq    %rsi, %r10
    addq    %r9, %rsi
    movq    %rdx, %rax
    movq    %r8, %rbx
    vxorps  %xmm0, %xmm0, %xmm0
    testq   %rbx, %rbx
    jz      .Lxq8_row1_store

.Lxq8_blk1_loop:
    movzwl      (%rax), %r14d
    vmovd       %r14d, %xmm4
    vcvtph2ps   %xmm4, %xmm4
    vpmovsxbw   2(%rax), %ymm5
    vpmovsxbw   18(%rax), %ymm6
    addq        $34, %rax

    vpmovsxbw   2(%r10), %ymm7
    vpmovsxbw   18(%r10), %ymm8
    vpmaddwd    %ymm5, %ymm7, %ymm7
    vpmaddwd    %ymm6, %ymm8, %ymm8
    vpaddd      %ymm8, %ymm7, %ymm7
    vextracti128 $1, %ymm7, %xmm8
    vpaddd      %xmm8, %xmm7, %xmm7
    vphaddd     %xmm7, %xmm7, %xmm7
    vphaddd     %xmm7, %xmm7, %xmm7
    vcvtdq2ps   %xmm7, %xmm7
    movzwl      (%r10), %r14d
    vmovd       %r14d, %xmm8
    vcvtph2ps   %xmm8, %xmm8
    vmulss      %xmm4, %xmm8, %xmm8
    vfmadd231ss %xmm8, %xmm7, %xmm0
    addq        $34, %r10

    decq        %rbx
    jnz         .Lxq8_blk1_loop

.Lxq8_row1_store:
    vmovss  %xmm0, (%rdi)
    addq    $4, %rdi
    decq    %rcx
    jnz     .Lxq8_row1_loop

.Lxq8_done:
    vzeroupper
    popq    %r14
    popq    %r13
    popq    %r12
    popq    %rbx
    ret
FUNC_END(ai_matvec_q8_0)
