#include "../asm_macros.h"

/*
 * Pure x86-64 AVX2 + FMA + F16C assembly kernels for Qwen4-35B-A3B & DFlash2 CPU paths:
 *   1. ai_iq4nl_dequant_blocks   — Hardware `vpshufb` 16-way LUT dequant for PLE IQ4_NL blocks
 *   2. ai_q8_0_dequant_mul_f32   — Fused Q8_0 dequant * gate for DFlash2 selector_predecessor
 *   3. ai_q8_0_dot_f32           — Fused Q8_0 dequant . cond for DFlash2 selector_successor
 *   4. ai_bf16_to_q8_0_blocks    — Pure AVX2+F16C BF16 -> Q8_0 block quantizer
 *   5. ai_q8_0_to_q4_0_blocks    — Pure AVX2+F16C Q8_0 -> Q4_0 block requantizer
 */

    .section .rodata
    .p2align 5
.Lx_abs_mask:
    .fill 8, 4, 0x7fffffff
.Lx_iq4nl_lut:
    .byte -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
.Lx_nibble_mask:
    .fill 16, 1, 0x0f
.Lx_clamp_lo_q8:
    .fill 16, 1, -127
.Lx_bias8:
    .fill 16, 1, 8
.Lx_max15:
    .fill 16, 1, 15
.Lx_inv127:
    .float 0.007874015748031496
.Lx_inv7_5:
    .float 0.13333333333333333
.Lx_one:
    .float 1.0

    .text

/*
 * void ai_iq4nl_dequant_blocks(const void *src, float *dst, size_t nblocks)
 * rdi = src (18B/block), rsi = dst, rdx = nblocks
 */
FUNC_START(ai_iq4nl_dequant_blocks_avx2)
    testq   %rdx, %rdx
    jz      .Lx_iq4_done
    vmovdqa .Lx_iq4nl_lut(%rip), %xmm15
    vmovdqa .Lx_nibble_mask(%rip), %xmm14

.Lx_iq4_loop:
    movzwl  (%rdi), %eax
    vmovd   %eax, %xmm0
    vcvtph2ps %xmm0, %xmm0
    vbroadcastss %xmm0, %ymm0

    vmovdqu 2(%rdi), %xmm1
    addq    $18, %rdi

    vpand   %xmm14, %xmm1, %xmm2        /* low nibbles 0..15 */
    vpsrlw  $4, %xmm1, %xmm3
    vpand   %xmm14, %xmm3, %xmm3        /* high nibbles 16..31 */

    vpshufb %xmm2, %xmm15, %xmm2        /* 16-way hardware LUT */
    vpshufb %xmm3, %xmm15, %xmm3

    /* Elems 0..7 */
    vpmovsxbd %xmm2, %ymm4
    vcvtdq2ps %ymm4, %ymm4
    vmulps  %ymm0, %ymm4, %ymm4
    vmovups %ymm4, (%rsi)
    /* Elems 8..15 */
    vpsrldq $8, %xmm2, %xmm5
    vpmovsxbd %xmm5, %ymm4
    vcvtdq2ps %ymm4, %ymm4
    vmulps  %ymm0, %ymm4, %ymm4
    vmovups %ymm4, 32(%rsi)
    /* Elems 16..23 */
    vpmovsxbd %xmm3, %ymm4
    vcvtdq2ps %ymm4, %ymm4
    vmulps  %ymm0, %ymm4, %ymm4
    vmovups %ymm4, 64(%rsi)
    /* Elems 24..31 */
    vpsrldq $8, %xmm3, %xmm5
    vpmovsxbd %xmm5, %ymm4
    vcvtdq2ps %ymm4, %ymm4
    vmulps  %ymm0, %ymm4, %ymm4
    vmovups %ymm4, 96(%rsi)

    addq    $128, %rsi
    decq    %rdx
    jnz     .Lx_iq4_loop

.Lx_iq4_done:
    vzeroupper
    ret
FUNC_END(ai_iq4nl_dequant_blocks_avx2)

/*
 * void ai_q8_0_dequant_mul_f32(const void *src_q8, const float *gate, float *dst, size_t nblocks)
 * rdi = src_q8 (34B/block), rsi = gate, rdx = dst, rcx = nblocks
 */
FUNC_START(ai_q8_0_dequant_mul_f32_avx2)
    testq   %rcx, %rcx
    jz      .Lx_q8m_done

.Lx_q8m_loop:
    movzwl  (%rdi), %eax
    vmovd   %eax, %xmm0
    vcvtph2ps %xmm0, %xmm0
    vbroadcastss %xmm0, %ymm0

    vpmovsxbd 2(%rdi), %ymm1
    vcvtdq2ps %ymm1, %ymm1
    vmulps  %ymm0, %ymm1, %ymm1
    vmulps  (%rsi), %ymm1, %ymm1
    vmovups %ymm1, (%rdx)

    vpmovsxbd 10(%rdi), %ymm2
    vcvtdq2ps %ymm2, %ymm2
    vmulps  %ymm0, %ymm2, %ymm2
    vmulps  32(%rsi), %ymm2, %ymm2
    vmovups %ymm2, 32(%rdx)

    vpmovsxbd 18(%rdi), %ymm3
    vcvtdq2ps %ymm3, %ymm3
    vmulps  %ymm0, %ymm3, %ymm3
    vmulps  64(%rsi), %ymm3, %ymm3
    vmovups %ymm3, 64(%rdx)

    vpmovsxbd 26(%rdi), %ymm4
    vcvtdq2ps %ymm4, %ymm4
    vmulps  %ymm0, %ymm4, %ymm4
    vmulps  96(%rsi), %ymm4, %ymm4
    vmovups %ymm4, 96(%rdx)

    addq    $34, %rdi
    addq    $128, %rsi
    addq    $128, %rdx
    decq    %rcx
    jnz     .Lx_q8m_loop

.Lx_q8m_done:
    vzeroupper
    ret
FUNC_END(ai_q8_0_dequant_mul_f32_avx2)

/*
 * float ai_q8_0_dot_f32(const void *src_q8, const float *x, size_t nblocks)
 * rdi = src_q8 (34B/block), rsi = x, rdx = nblocks
 */
FUNC_START(ai_q8_0_dot_f32_avx2)
    vxorps  %ymm7, %ymm7, %ymm7
    testq   %rdx, %rdx
    jz      .Lx_q8d_done

.Lx_q8d_loop:
    movzwl  (%rdi), %eax
    vmovd   %eax, %xmm0
    vcvtph2ps %xmm0, %xmm0
    vbroadcastss %xmm0, %ymm0

    vpmovsxbd 2(%rdi), %ymm1
    vcvtdq2ps %ymm1, %ymm1
    vmulps  (%rsi), %ymm1, %ymm5

    vpmovsxbd 10(%rdi), %ymm2
    vcvtdq2ps %ymm2, %ymm2
    vfmadd231ps 32(%rsi), %ymm2, %ymm5

    vpmovsxbd 18(%rdi), %ymm3
    vcvtdq2ps %ymm3, %ymm3
    vfmadd231ps 64(%rsi), %ymm3, %ymm5

    vpmovsxbd 26(%rdi), %ymm4
    vcvtdq2ps %ymm4, %ymm4
    vfmadd231ps 96(%rsi), %ymm4, %ymm5

    vfmadd231ps %ymm0, %ymm5, %ymm7

    addq    $34, %rdi
    addq    $128, %rsi
    decq    %rdx
    jnz     .Lx_q8d_loop

.Lx_q8d_done:
    vextractf128 $1, %ymm7, %xmm1
    vaddps  %xmm1, %xmm7, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0
    vzeroupper
    ret
FUNC_END(ai_q8_0_dot_f32_avx2)

/*
 * void ai_bf16_to_q8_0_blocks(const uint16_t *src_bf16, void *dst_q8, size_t nblocks)
 * rdi = src_bf16 (64B/block), rsi = dst_q8 (34B/block), rdx = nblocks
 */
FUNC_START(ai_bf16_to_q8_0_blocks_avx2)
    testq   %rdx, %rdx
    jz      .Lx_bf_done
    vmovdqa .Lx_abs_mask(%rip), %ymm14
    vmovdqa .Lx_clamp_lo_q8(%rip), %xmm13
    vmovss  .Lx_inv127(%rip), %xmm12
    vmovss  .Lx_one(%rip), %xmm11
    vxorps  %xmm10, %xmm10, %xmm10

.Lx_bf_loop:
    /* Unpack 32 BF16 -> 4 x ymm float32 (zero-extend 16->32 then shift left 16) */
    vpmovzxwd (%rdi), %ymm0
    vpslld  $16, %ymm0, %ymm0
    vpmovzxwd 16(%rdi), %ymm1
    vpslld  $16, %ymm1, %ymm1
    vpmovzxwd 32(%rdi), %ymm2
    vpslld  $16, %ymm2, %ymm2
    vpmovzxwd 48(%rdi), %ymm3
    vpslld  $16, %ymm3, %ymm3
    addq    $64, %rdi

    /* Block amax */
    vandps  %ymm14, %ymm0, %ymm4
    vandps  %ymm14, %ymm1, %ymm5
    vmaxps  %ymm5, %ymm4, %ymm4
    vandps  %ymm14, %ymm2, %ymm5
    vmaxps  %ymm5, %ymm4, %ymm4
    vandps  %ymm14, %ymm3, %ymm5
    vmaxps  %ymm5, %ymm4, %ymm4
    vextractf128 $1, %ymm4, %xmm5
    vmaxps  %xmm5, %xmm4, %xmm4
    vpermilps $0x4e, %xmm4, %xmm5
    vmaxps  %xmm5, %xmm4, %xmm4
    vpermilps $0xb1, %xmm4, %xmm5
    vmaxps  %xmm5, %xmm4, %xmm4         /* xmm4[0] = amax */

    vmulss  %xmm12, %xmm4, %xmm5        /* d = amax / 127 */
    vcvtps2ph $0, %xmm5, %xmm6
    vmovd   %xmm6, %eax
    movw    %ax, (%rsi)

    vucomiss %xmm10, %xmm5
    jbe     .Lx_bf_zero
    vdivss  %xmm5, %xmm11, %xmm5        /* inv = 1 / d */
    jmp     .Lx_bf_scale
.Lx_bf_zero:
    vxorps  %xmm5, %xmm5, %xmm5
.Lx_bf_scale:
    vbroadcastss %xmm5, %ymm5

    /* Quantize 0..15 -> xmm8 */
    vmulps  %ymm5, %ymm0, %ymm0
    vmulps  %ymm5, %ymm1, %ymm1
    vcvtps2dq %ymm0, %ymm0
    vcvtps2dq %ymm1, %ymm1
    vextracti128 $1, %ymm0, %xmm6
    vpackssdw %xmm6, %xmm0, %xmm0       /* 8 x int16 (elems 0..7) */
    vextracti128 $1, %ymm1, %xmm6
    vpackssdw %xmm6, %xmm1, %xmm1       /* 8 x int16 (elems 8..15) */
    vpacksswb %xmm1, %xmm0, %xmm8       /* 16 x int8 (elems 0..15) */
    vpmaxsb %xmm13, %xmm8, %xmm8        /* clamp -128 -> -127 */
    vmovdqu %xmm8, 2(%rsi)

    /* Quantize 16..31 -> xmm9 */
    vmulps  %ymm5, %ymm2, %ymm2
    vmulps  %ymm5, %ymm3, %ymm3
    vcvtps2dq %ymm2, %ymm2
    vcvtps2dq %ymm3, %ymm3
    vextracti128 $1, %ymm2, %xmm6
    vpackssdw %xmm6, %xmm2, %xmm2
    vextracti128 $1, %ymm3, %xmm6
    vpackssdw %xmm6, %xmm3, %xmm3
    vpacksswb %xmm3, %xmm2, %xmm9
    vpmaxsb %xmm13, %xmm9, %xmm9
    vmovdqu %xmm9, 18(%rsi)

    addq    $34, %rsi
    decq    %rdx
    jnz     .Lx_bf_loop

.Lx_bf_done:
    vzeroupper
    ret
FUNC_END(ai_bf16_to_q8_0_blocks_avx2)

/*
 * void ai_q8_0_to_q4_0_blocks(const void *src_q8, void *dst_q4, size_t nblocks)
 * rdi = src_q8 (34B/block), rsi = dst_q4 (18B/block), rdx = nblocks
 */
FUNC_START(ai_q8_0_to_q4_0_blocks_avx2)
    testq   %rdx, %rdx
    jz      .Lx_q84_done
    vmovss  .Lx_inv7_5(%rip), %xmm14
    vmovdqa .Lx_bias8(%rip), %xmm13
    vmovdqa .Lx_max15(%rip), %xmm12
    vpxor   %xmm11, %xmm11, %xmm11

.Lx_q84_loop:
    movzwl  (%rdi), %eax
    vmovd   %eax, %xmm0
    vcvtph2ps %xmm0, %xmm0              /* xmm0 = d8 */

    vmovdqu 2(%rdi), %xmm1              /* qs[0..15] */
    vmovdqu 18(%rdi), %xmm2             /* qs[16..31] */
    addq    $34, %rdi

    /* Integer amax across 32 signed bytes */
    vpabsb  %xmm1, %xmm3
    vpabsb  %xmm2, %xmm4
    vpmaxub %xmm4, %xmm3, %xmm3
    vpsrldq $8, %xmm3, %xmm4
    vpmaxub %xmm4, %xmm3, %xmm3
    vpsrldq $4, %xmm3, %xmm4
    vpmaxub %xmm4, %xmm3, %xmm3
    vpsrldq $2, %xmm3, %xmm4
    vpmaxub %xmm4, %xmm3, %xmm3
    vpsrldq $1, %xmm3, %xmm4
    vpmaxub %xmm4, %xmm3, %xmm3
    vmovd   %xmm3, %eax
    movzbl  %al, %eax
    vcvtsi2ss %eax, %xmm5, %xmm5        /* (float)amax_i */

    vmulss  %xmm0, %xmm5, %xmm5
    vmulss  %xmm14, %xmm5, %xmm5        /* d4 = d8 * amax_i / 7.5 */
    vcvtps2ph $0, %xmm5, %xmm6
    vmovd   %xmm6, %eax
    movw    %ax, (%rsi)

    vucomiss %xmm11, %xmm5
    jbe     .Lx_q84_zero
    vdivss  %xmm5, %xmm0, %xmm5         /* inv = d8 / d4 */
    jmp     .Lx_q84_scale
.Lx_q84_zero:
    vxorps  %xmm5, %xmm5, %xmm5
.Lx_q84_scale:
    vbroadcastss %xmm5, %ymm5

    /* Quantize low 16 (xmm1 -> xmm8 in [0..15]) */
    vpmovsxbd %xmm1, %ymm6
    vcvtdq2ps %ymm6, %ymm6
    vmulps  %ymm5, %ymm6, %ymm6
    vcvtps2dq %ymm6, %ymm6
    vpsrldq $8, %xmm1, %xmm7
    vpmovsxbd %xmm7, %ymm7
    vcvtdq2ps %ymm7, %ymm7
    vmulps  %ymm5, %ymm7, %ymm7
    vcvtps2dq %ymm7, %ymm7
    vextracti128 $1, %ymm6, %xmm3
    vpackssdw %xmm3, %xmm6, %xmm6
    vextracti128 $1, %ymm7, %xmm3
    vpackssdw %xmm3, %xmm7, %xmm7
    vpacksswb %xmm7, %xmm6, %xmm8
    vpaddb  %xmm13, %xmm8, %xmm8
    vpmaxsb %xmm11, %xmm8, %xmm8
    vpminsb %xmm12, %xmm8, %xmm8

    /* Quantize high 16 (xmm2 -> xmm9 in [0..15]) */
    vpmovsxbd %xmm2, %ymm6
    vcvtdq2ps %ymm6, %ymm6
    vmulps  %ymm5, %ymm6, %ymm6
    vcvtps2dq %ymm6, %ymm6
    vpsrldq $8, %xmm2, %xmm7
    vpmovsxbd %xmm7, %ymm7
    vcvtdq2ps %ymm7, %ymm7
    vmulps  %ymm5, %ymm7, %ymm7
    vcvtps2dq %ymm7, %ymm7
    vextracti128 $1, %ymm6, %xmm3
    vpackssdw %xmm3, %xmm6, %xmm6
    vextracti128 $1, %ymm7, %xmm3
    vpackssdw %xmm3, %xmm7, %xmm7
    vpacksswb %xmm7, %xmm6, %xmm9
    vpaddb  %xmm13, %xmm9, %xmm9
    vpmaxsb %xmm11, %xmm9, %xmm9
    vpminsb %xmm12, %xmm9, %xmm9

    /* Pack nibbles: low | (high << 4) */
    vpsllw  $4, %xmm9, %xmm9
    vpor    %xmm9, %xmm8, %xmm8
    vmovdqu %xmm8, 2(%rsi)

    addq    $18, %rsi
    decq    %rdx
    jnz     .Lx_q84_loop

.Lx_q84_done:
    vzeroupper
    ret
FUNC_END(ai_q8_0_to_q4_0_blocks_avx2)

FUNC_START(ai_quantize_q8_0_avx2)
    shrq    $5, %rdx
    testq   %rdx, %rdx
    jz      .Lx_qq8_done
    vmovdqa .Lx_abs_mask(%rip), %ymm14
    vmovdqa .Lx_clamp_lo_q8(%rip), %xmm13
    vmovss  .Lx_inv127(%rip), %xmm12
    vmovss  .Lx_one(%rip), %xmm11
    vxorps  %xmm10, %xmm10, %xmm10

.Lx_qq8_loop:
    vmovups (%rdi), %ymm0
    vmovups 32(%rdi), %ymm1
    vmovups 64(%rdi), %ymm2
    vmovups 96(%rdi), %ymm3
    addq    $128, %rdi

    vandps  %ymm14, %ymm0, %ymm4
    vandps  %ymm14, %ymm1, %ymm5
    vmaxps  %ymm5, %ymm4, %ymm4
    vandps  %ymm14, %ymm2, %ymm5
    vmaxps  %ymm5, %ymm4, %ymm4
    vandps  %ymm14, %ymm3, %ymm5
    vmaxps  %ymm5, %ymm4, %ymm4
    vextractf128 $1, %ymm4, %xmm5
    vmaxps  %xmm5, %xmm4, %xmm4
    vpermilps $0x4e, %xmm4, %xmm5
    vmaxps  %xmm5, %xmm4, %xmm4
    vpermilps $0xb1, %xmm4, %xmm5
    vmaxps  %xmm5, %xmm4, %xmm4

    vmulss  %xmm12, %xmm4, %xmm5
    vcvtps2ph $0, %xmm5, %xmm6
    vmovd   %xmm6, %eax
    movw    %ax, (%rsi)

    vucomiss %xmm10, %xmm5
    jbe     .Lx_qq8_zero
    vdivss  %xmm5, %xmm11, %xmm5
    jmp     .Lx_qq8_scale
.Lx_qq8_zero:
    vxorps  %xmm5, %xmm5, %xmm5
.Lx_qq8_scale:
    vbroadcastss %xmm5, %ymm5

    vmulps  %ymm5, %ymm0, %ymm0
    vmulps  %ymm5, %ymm1, %ymm1
    vcvtps2dq %ymm0, %ymm0
    vcvtps2dq %ymm1, %ymm1
    vextracti128 $1, %ymm0, %xmm6
    vpackssdw %xmm6, %xmm0, %xmm0
    vextracti128 $1, %ymm1, %xmm6
    vpackssdw %xmm6, %xmm1, %xmm1
    vpacksswb %xmm1, %xmm0, %xmm8
    vpmaxsb %xmm13, %xmm8, %xmm8
    vmovdqu %xmm8, 2(%rsi)

    vmulps  %ymm5, %ymm2, %ymm2
    vmulps  %ymm5, %ymm3, %ymm3
    vcvtps2dq %ymm2, %ymm2
    vcvtps2dq %ymm3, %ymm3
    vextracti128 $1, %ymm2, %xmm6
    vpackssdw %xmm6, %xmm2, %xmm2
    vextracti128 $1, %ymm3, %xmm6
    vpackssdw %xmm6, %xmm3, %xmm3
    vpacksswb %xmm3, %xmm2, %xmm9
    vpmaxsb %xmm13, %xmm9, %xmm9
    vmovdqu %xmm9, 18(%rsi)

    addq    $34, %rsi
    decq    %rdx
    jnz     .Lx_qq8_loop

.Lx_qq8_done:
    vzeroupper
    ret
FUNC_END(ai_quantize_q8_0_avx2)
