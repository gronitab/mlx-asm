#include "../asm_macros.h"

FUNC_START(ai_matvec_q8_0_avx512)
    pushq   %rbx
    pushq   %rbp
    pushq   %r12
    pushq   %r13
    pushq   %r14
    pushq   %r15

    movq    %r8, %r9
    shlq    $4, %r9
    addq    %r8, %r9
    shlq    $1, %r9

    cmpq    $4, %rcx
    jb      .Lzq8_row1_check

.Lzq8_row4_loop:
    movq    %rsi, %r10
    leaq    (%r10,%r9), %r11
    leaq    (%r11,%r9), %r12
    leaq    (%r12,%r9), %r13
    leaq    (%r13,%r9), %rsi

    vxorps  %xmm0, %xmm0, %xmm0
    movq    %rdx, %rax
    movq    %r8, %rbx
    testq   %rbx, %rbx
    jz      .Lzq8_row4_store

.Lzq8_blk4_loop:
    movzwl      (%rax), %r14d
    vmovd       %r14d, %xmm4
    vcvtph2ps   %xmm4, %xmm4
    vbroadcastss %xmm4, %xmm4
    vmovdqu     2(%rax), %ymm5
    addq        $34, %rax

    vmovdqu     2(%r10), %ymm6
    vpabsb      %ymm6, %ymm10
    vpsignb     %ymm6, %ymm5, %ymm6
    vpxord      %ymm16, %ymm16, %ymm16
    vpdpbusd    %ymm6, %ymm10, %ymm16

    vmovdqu     2(%r11), %ymm7
    vpabsb      %ymm7, %ymm10
    vpsignb     %ymm7, %ymm5, %ymm7
    vpxord      %ymm17, %ymm17, %ymm17
    vpdpbusd    %ymm7, %ymm10, %ymm17

    vmovdqu     2(%r12), %ymm8
    vpabsb      %ymm8, %ymm10
    vpsignb     %ymm8, %ymm5, %ymm8
    vpxord      %ymm18, %ymm18, %ymm18
    vpdpbusd    %ymm8, %ymm10, %ymm18

    vmovdqu     2(%r13), %ymm9
    vpabsb      %ymm9, %ymm10
    vpsignb     %ymm9, %ymm5, %ymm9
    vpxord      %ymm19, %ymm19, %ymm19
    vpdpbusd    %ymm9, %ymm10, %ymm19

    vpunpckldq  %ymm17, %ymm16, %ymm10
    vpunpckhdq  %ymm17, %ymm16, %ymm11
    vpaddd      %ymm11, %ymm10, %ymm16

    vpunpckldq  %ymm19, %ymm18, %ymm10
    vpunpckhdq  %ymm19, %ymm18, %ymm11
    vpaddd      %ymm11, %ymm10, %ymm18

    vpunpcklqdq %ymm18, %ymm16, %ymm10
    vpunpckhqdq %ymm18, %ymm16, %ymm11
    vpaddd      %ymm11, %ymm10, %ymm16

    vextracti32x4 $1, %ymm16, %xmm10
    vpaddd      %xmm10, %xmm16, %xmm16
    vcvtdq2ps   %xmm16, %xmm16

    movzwl      (%r11), %r14d
    shll        $16, %r14d
    movzwl      (%r10), %ebp
    orl         %ebp, %r14d
    movzwl      (%r13), %r15d
    shll        $16, %r15d
    movzwl      (%r12), %ebp
    orl         %ebp, %r15d
    shlq        $32, %r15
    orq         %r14, %r15
    vmovq       %r15, %xmm10
    vcvtph2ps   %xmm10, %xmm10

    vmulps      %xmm4, %xmm10, %xmm10
    vfmadd231ps %xmm10, %xmm16, %xmm0

    addq        $34, %r10
    addq        $34, %r11
    addq        $34, %r12
    addq        $34, %r13
    decq        %rbx
    jnz         .Lzq8_blk4_loop

.Lzq8_row4_store:
    vmovups %xmm0, (%rdi)
    addq    $16, %rdi
    subq    $4, %rcx
    cmpq    $4, %rcx
    jae     .Lzq8_row4_loop

.Lzq8_row1_check:
    testq   %rcx, %rcx
    jz      .Lzq8_done

.Lzq8_row1_loop:
    movq    %rsi, %r10
    addq    %r9, %rsi
    movq    %rdx, %rax
    movq    %r8, %rbx
    vxorps  %xmm0, %xmm0, %xmm0
    testq   %rbx, %rbx
    jz      .Lzq8_row1_store

.Lzq8_blk1_loop:
    movzwl      (%rax), %r14d
    vmovd       %r14d, %xmm4
    vcvtph2ps   %xmm4, %xmm4
    vmovdqu     2(%rax), %ymm5
    addq        $34, %rax

    vmovdqu     2(%r10), %ymm6
    vpabsb      %ymm6, %ymm10
    vpsignb     %ymm6, %ymm5, %ymm6
    vpxord      %ymm16, %ymm16, %ymm16
    vpdpbusd    %ymm6, %ymm10, %ymm16

    vextracti32x4 $1, %ymm16, %xmm10
    vpaddd      %xmm10, %xmm16, %xmm16
    vpshufd     $0x4e, %xmm16, %xmm10
    vpaddd      %xmm10, %xmm16, %xmm16
    vpshufd     $0xb1, %xmm16, %xmm10
    vpaddd      %xmm10, %xmm16, %xmm16
    vcvtdq2ps   %xmm16, %xmm16

    movzwl      (%r10), %r14d
    vmovd       %r14d, %xmm10
    vcvtph2ps   %xmm10, %xmm10
    vmulss      %xmm4, %xmm10, %xmm10
    vfmadd231ss %xmm10, %xmm16, %xmm0
    addq        $34, %r10

    decq        %rbx
    jnz         .Lzq8_blk1_loop

.Lzq8_row1_store:
    vmovss  %xmm0, (%rdi)
    addq    $4, %rdi
    decq    %rcx
    jnz     .Lzq8_row1_loop

.Lzq8_done:
    vzeroupper
    popq    %r15
    popq    %r14
    popq    %r13
    popq    %r12
    popq    %rbp
    popq    %rbx
    ret
FUNC_END(ai_matvec_q8_0_avx512)

FUNC_START(ai_matmul_q8_0_b4_avx512)
    pushq   %rbx
    pushq   %rbp
    pushq   %r12
    pushq   %r13
    pushq   %r14
    pushq   %r15

    testq   %rcx, %rcx
    jz      .Lzb4_done

    movq    %r8, %r14
    shlq    $4, %r14
    addq    %r8, %r14
    shlq    $1, %r14
    shlq    $2, %r9

.Lzb4_row_loop:
    movq    %rdx, %r10
    leaq    (%r10,%r14), %r11
    leaq    (%r11,%r14), %r12
    leaq    (%r12,%r14), %r13

    vxorps  %xmm0, %xmm0, %xmm0
    movq    %r8, %rbx
    testq   %rbx, %rbx
    jz      .Lzb4_store

.Lzb4_blk_loop:
    movzwl      (%rsi), %eax
    vmovd       %eax, %xmm4
    vcvtph2ps   %xmm4, %xmm4
    vbroadcastss %xmm4, %xmm4
    vmovdqu     2(%rsi), %ymm5
    vpabsb      %ymm5, %ymm14
    addq        $34, %rsi

    vmovdqu     2(%r10), %ymm6
    vpsignb     %ymm5, %ymm6, %ymm6
    vpxord      %ymm16, %ymm16, %ymm16
    vpdpbusd    %ymm6, %ymm14, %ymm16

    vmovdqu     2(%r11), %ymm7
    vpsignb     %ymm5, %ymm7, %ymm7
    vpxord      %ymm17, %ymm17, %ymm17
    vpdpbusd    %ymm7, %ymm14, %ymm17

    vmovdqu     2(%r12), %ymm8
    vpsignb     %ymm5, %ymm8, %ymm8
    vpxord      %ymm18, %ymm18, %ymm18
    vpdpbusd    %ymm8, %ymm14, %ymm18

    vmovdqu     2(%r13), %ymm9
    vpsignb     %ymm5, %ymm9, %ymm9
    vpxord      %ymm19, %ymm19, %ymm19
    vpdpbusd    %ymm9, %ymm14, %ymm19

    vpunpckldq  %ymm17, %ymm16, %ymm10
    vpunpckhdq  %ymm17, %ymm16, %ymm11
    vpaddd      %ymm11, %ymm10, %ymm16

    vpunpckldq  %ymm19, %ymm18, %ymm10
    vpunpckhdq  %ymm19, %ymm18, %ymm11
    vpaddd      %ymm11, %ymm10, %ymm18

    vpunpcklqdq %ymm18, %ymm16, %ymm10
    vpunpckhqdq %ymm18, %ymm16, %ymm11
    vpaddd      %ymm11, %ymm10, %ymm16

    vextracti32x4 $1, %ymm16, %xmm10
    vpaddd      %xmm10, %xmm16, %xmm16
    vcvtdq2ps   %xmm16, %xmm16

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
    vfmadd231ps %xmm10, %xmm16, %xmm0

    addq        $34, %r10
    addq        $34, %r11
    addq        $34, %r12
    addq        $34, %r13
    decq        %rbx
    jnz         .Lzb4_blk_loop

.Lzb4_store:
    vmovss      %xmm0, (%rdi)
    vextractps  $1, %xmm0, (%rdi,%r9)
    leaq        (%rdi,%r9,2), %rax
    vextractps  $2, %xmm0, (%rax)
    vextractps  $3, %xmm0, (%rax,%r9)
    addq        $4, %rdi
    decq        %rcx
    jnz         .Lzb4_row_loop

.Lzb4_done:
    vzeroupper
    popq    %r15
    popq    %r14
    popq    %r13
    popq    %r12
    popq    %rbp
    popq    %rbx
    ret
FUNC_END(ai_matmul_q8_0_b4_avx512)
