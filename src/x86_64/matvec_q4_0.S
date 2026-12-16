#include "../asm_macros.h"

    .section .rodata
    .p2align 5
.Lxq4_ones_b:
    .fill 32, 1, 1
.Lxq4_nib_mask:
    .fill 16, 1, 0x0f

    .text

FUNC_START(ai_matvec_q4_0_avx2)
    pushq   %rbx
    pushq   %rbp
    pushq   %r12
    pushq   %r13
    pushq   %r14
    pushq   %r15

    movq    %r8, %r9
    shlq    $3, %r9
    addq    %r8, %r9
    shlq    $1, %r9

    vmovdqa .Lxq4_nib_mask(%rip), %xmm14
    vmovdqa .Lxq4_ones_b(%rip), %ymm13
    vpcmpeqw %ymm15, %ymm15, %ymm15
    vpsrlw  $15, %ymm15, %ymm15

    cmpq    $4, %rcx
    jb      .Lxq4_row1_check

.Lxq4_row4_loop:
    movq    %rsi, %r10
    leaq    (%r10,%r9), %r11
    leaq    (%r11,%r9), %r12
    leaq    (%r12,%r9), %r13
    leaq    (%r13,%r9), %rsi

    vxorps  %xmm0, %xmm0, %xmm0
    movq    %rdx, %rax
    movq    %r8, %rbx
    testq   %rbx, %rbx
    jz      .Lxq4_row4_store

.Lxq4_blk4_loop:
    movzwl      (%rax), %r14d
    vmovd       %r14d, %xmm4
    vcvtph2ps   %xmm4, %xmm4
    vbroadcastss %xmm4, %xmm4
    vmovdqu     2(%rax), %ymm5
    addq        $34, %rax

    vpmaddubsw  %ymm5, %ymm13, %ymm3
    vpmaddwd    %ymm15, %ymm3, %ymm3
    vextracti128 $1, %ymm3, %xmm10
    vpaddd      %xmm10, %xmm3, %xmm3
    vpshufd     $0x4e, %xmm3, %xmm10
    vpaddd      %xmm10, %xmm3, %xmm3
    vpshufd     $0xb1, %xmm3, %xmm10
    vpaddd      %xmm10, %xmm3, %xmm3
    vpslld      $3, %xmm3, %xmm3

    vmovdqu     2(%r10), %xmm6
    vpsrlw      $4, %xmm6, %xmm10
    vpand       %xmm14, %xmm6, %xmm6
    vpand       %xmm14, %xmm10, %xmm10
    vinserti128 $1, %xmm10, %ymm6, %ymm6
    vpmaddubsw  %ymm5, %ymm6, %ymm6
    vpmaddwd    %ymm15, %ymm6, %ymm6

    vmovdqu     2(%r11), %xmm7
    vpsrlw      $4, %xmm7, %xmm10
    vpand       %xmm14, %xmm7, %xmm7
    vpand       %xmm14, %xmm10, %xmm10
    vinserti128 $1, %xmm10, %ymm7, %ymm7
    vpmaddubsw  %ymm5, %ymm7, %ymm7
    vpmaddwd    %ymm15, %ymm7, %ymm7

    vmovdqu     2(%r12), %xmm8
    vpsrlw      $4, %xmm8, %xmm10
    vpand       %xmm14, %xmm8, %xmm8
    vpand       %xmm14, %xmm10, %xmm10
    vinserti128 $1, %xmm10, %ymm8, %ymm8
    vpmaddubsw  %ymm5, %ymm8, %ymm8
    vpmaddwd    %ymm15, %ymm8, %ymm8

    vmovdqu     2(%r13), %xmm9
    vpsrlw      $4, %xmm9, %xmm10
    vpand       %xmm14, %xmm9, %xmm9
    vpand       %xmm14, %xmm10, %xmm10
    vinserti128 $1, %xmm10, %ymm9, %ymm9
    vpmaddubsw  %ymm5, %ymm9, %ymm9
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
    vpsubd      %xmm3, %xmm6, %xmm6
    vcvtdq2ps   %xmm6, %xmm6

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
    vfmadd231ps %xmm10, %xmm6, %xmm0

    addq        $18, %r10
    addq        $18, %r11
    addq        $18, %r12
    addq        $18, %r13
    decq        %rbx
    jnz         .Lxq4_blk4_loop

.Lxq4_row4_store:
    vmovups %xmm0, (%rdi)
    addq    $16, %rdi
    subq    $4, %rcx
    cmpq    $4, %rcx
    jae     .Lxq4_row4_loop

.Lxq4_row1_check:
    testq   %rcx, %rcx
    jz      .Lxq4_done

.Lxq4_row1_loop:
    movq    %rsi, %r10
    addq    %r9, %rsi
    movq    %rdx, %rax
    movq    %r8, %rbx
    vxorps  %xmm0, %xmm0, %xmm0
    testq   %rbx, %rbx
    jz      .Lxq4_row1_store

.Lxq4_blk1_loop:
    movzwl      (%rax), %r14d
    vmovd       %r14d, %xmm4
    vcvtph2ps   %xmm4, %xmm4
    vmovdqu     2(%rax), %ymm5
    addq        $34, %rax

    vpmaddubsw  %ymm5, %ymm13, %ymm3
    vpmaddwd    %ymm15, %ymm3, %ymm3
    vextracti128 $1, %ymm3, %xmm10
    vpaddd      %xmm10, %xmm3, %xmm3
    vpshufd     $0x4e, %xmm3, %xmm10
    vpaddd      %xmm10, %xmm3, %xmm3
    vpshufd     $0xb1, %xmm3, %xmm10
    vpaddd      %xmm10, %xmm3, %xmm3
    vpslld      $3, %xmm3, %xmm3

    vmovdqu     2(%r10), %xmm6
    vpsrlw      $4, %xmm6, %xmm10
    vpand       %xmm14, %xmm6, %xmm6
    vpand       %xmm14, %xmm10, %xmm10
    vinserti128 $1, %xmm10, %ymm6, %ymm6
    vpmaddubsw  %ymm5, %ymm6, %ymm6
    vpmaddwd    %ymm15, %ymm6, %ymm6

    vextracti128 $1, %ymm6, %xmm10
    vpaddd      %xmm10, %xmm6, %xmm6
    vpshufd     $0x4e, %xmm6, %xmm10
    vpaddd      %xmm10, %xmm6, %xmm6
    vpshufd     $0xb1, %xmm6, %xmm10
    vpaddd      %xmm10, %xmm6, %xmm6
    vpsubd      %xmm3, %xmm6, %xmm6
    vcvtdq2ps   %xmm6, %xmm6

    movzwl      (%r10), %r14d
    vmovd       %r14d, %xmm10
    vcvtph2ps   %xmm10, %xmm10
    vmulss      %xmm4, %xmm10, %xmm10
    vfmadd231ss %xmm10, %xmm6, %xmm0
    addq        $18, %r10

    decq        %rbx
    jnz         .Lxq4_blk1_loop

.Lxq4_row1_store:
    vmovss  %xmm0, (%rdi)
    addq    $4, %rdi
    decq    %rcx
    jnz     .Lxq4_row1_loop

.Lxq4_done:
    vzeroupper
    popq    %r15
    popq    %r14
    popq    %r13
    popq    %r12
    popq    %rbp
    popq    %rbx
    ret
FUNC_END(ai_matvec_q4_0_avx2)
