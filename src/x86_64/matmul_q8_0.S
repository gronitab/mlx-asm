#include "../asm_macros.h"

FUNC_START(ai_matmul_q8_0_b4_avx2)
    pushq   %rbx
    pushq   %rbp
    pushq   %r12
    pushq   %r13
    pushq   %r14
    pushq   %r15

    testq   %rcx, %rcx
    jz      .Lxb4_done

    movq    %r8, %r14
    shlq    $4, %r14
    addq    %r8, %r14
    shlq    $1, %r14

    shlq    $2, %r9

    vpcmpeqw %ymm15, %ymm15, %ymm15
    vpsrlw  $15, %ymm15, %ymm15

.Lxb4_row_loop:
    movq    %rdx, %r10
    leaq    (%r10,%r14), %r11
    leaq    (%r11,%r14), %r12
    leaq    (%r12,%r14), %r13

    vxorps  %xmm0, %xmm0, %xmm0
    movq    %r8, %rbx
    testq   %rbx, %rbx
    jz      .Lxb4_store

.Lxb4_blk_loop:
    movzwl      (%rsi), %eax
    vmovd       %eax, %xmm4
    vcvtph2ps   %xmm4, %xmm4
    vbroadcastss %xmm4, %xmm4
    vmovdqu     2(%rsi), %ymm5
    vpabsb      %ymm5, %ymm14
    addq        $34, %rsi

    vmovdqu     2(%r10), %ymm6
    vpsignb     %ymm5, %ymm6, %ymm6
    vpmaddubsw  %ymm6, %ymm14, %ymm6
    vpmaddwd    %ymm15, %ymm6, %ymm6

    vmovdqu     2(%r11), %ymm7
    vpsignb     %ymm5, %ymm7, %ymm7
    vpmaddubsw  %ymm7, %ymm14, %ymm7
    vpmaddwd    %ymm15, %ymm7, %ymm7

    vmovdqu     2(%r12), %ymm8
    vpsignb     %ymm5, %ymm8, %ymm8
    vpmaddubsw  %ymm8, %ymm14, %ymm8
    vpmaddwd    %ymm15, %ymm8, %ymm8

    vmovdqu     2(%r13), %ymm9
    vpsignb     %ymm5, %ymm9, %ymm9
    vpmaddubsw  %ymm9, %ymm14, %ymm9
    vpmaddwd    %ymm15, %ymm9, %ymm9

    vpunpckldq  %ymm7, %ymm6, %ymm10
    vpunpckhdq  %ymm7, %ymm6, %ymm11
    vpaddd      %ymm11, %ymm10, %ymm6

    vpunpckldq  %ymm9, %ymm8, %ymm10
    vpunpckhdq  %ymm9, %ymm8, %ymm11
    vpaddd      %ymm11, %ymm10, %ymm8

    vpunpcklqdq %ymm8, %ymm6, %ymm10
    vpunpckhqdq %ymm8, %ymm6, %ymm11
    vpaddd      %ymm11, %ymm10, %ymm6

    vextracti128 $1, %ymm6, %xmm10
    vpaddd      %xmm10, %xmm6, %xmm6
    vcvtdq2ps   %xmm6, %xmm6

    movzwl      (%r11), %eax
    shll        $16, %eax
    movzwl      (%r10), %ebp
    orl         %ebp, %eax
    movzwl      (%r13), %r15d
    shll        $16, %r15d
    movzwl      (%r12), %ebp
    orl         %ebp, %r15d
    shlq        $32, %r15
    orq         %rax, %r15
    vmovq       %r15, %xmm10
    vcvtph2ps   %xmm10, %xmm10

    vmulps      %xmm4, %xmm10, %xmm10
    vfmadd231ps %xmm10, %xmm6, %xmm0

    addq        $34, %r10
    addq        $34, %r11
    addq        $34, %r12
    addq        $34, %r13
    decq        %rbx
    jnz         .Lxb4_blk_loop

.Lxb4_store:
    vmovss      %xmm0, (%rdi)
    vextractps  $1, %xmm0, (%rdi,%r9)
    leaq        (%rdi,%r9,2), %rax
    vextractps  $2, %xmm0, (%rax)
    vextractps  $3, %xmm0, (%rax,%r9)
    addq        $4, %rdi
    decq        %rcx
    jnz         .Lxb4_row_loop

.Lxb4_done:
    vzeroupper
    popq    %r15
    popq    %r14
    popq    %r13
    popq    %r12
    popq    %rbp
    popq    %rbx
    ret
FUNC_END(ai_matmul_q8_0_b4_avx2)
