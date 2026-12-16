#include "../asm_macros.h"

/*
 * Pure ARM64 NEON + FP16 assembly kernels for Qwen4-35B-A3B & DFlash2 CPU paths:
 *   1. ai_iq4nl_dequant_blocks   — Hardware `tbl` 16-way LUT dequant for PLE IQ4_NL blocks
 *   2. ai_q8_0_dequant_mul_f32   — Fused Q8_0 dequant * gate for DFlash2 selector_predecessor
 *   3. ai_q8_0_dot_f32           — Fused Q8_0 dequant . cond for DFlash2 selector_successor
 *   4. ai_bf16_to_q8_0_blocks    — Pure NEON BF16 -> Q8_0 block quantizer (HC weights)
 *   5. ai_q8_0_to_q4_0_blocks    — Pure NEON Q8_0 -> Q4_0 block requantizer (DFlash2 draft)
 *
 * Uses ONLY caller-saved registers (x0-x15, v0-v7, v16-v31) -> zero stack frame overhead.
 */

    .text
    .p2align 4
.Liq4nl_lut:
    .byte -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
.Lconst_f32:
    .float 127.0, 0.007874015748031496, 7.5, 0.13333333333333333  /* 127, 1/127, 7.5, 1/7.5 */

/*
 * void ai_iq4nl_dequant_blocks(const void *src, float *dst, size_t nblocks)
 * x0 = src (18B/block: fp16 d + 16B qs), x1 = dst (float[nblocks*32]), x2 = nblocks
 */
FUNC_START(ai_iq4nl_dequant_blocks_fp16)
    cbz     x2, .Liq4_done
    adr     x3, .Liq4nl_lut
    ldr     q16, [x3]                   /* v16.16b = KVALUES_IQ4NL[0..15] */
    movi    v17.16b, #0x0f

.Liq4_loop:
    ldr     h0, [x0]                    /* fp16 scale d */
    fcvt    s0, h0
    dup     v0.4s, v0.s[0]
    add     x3, x0, #2
    ldr     q1, [x3]                    /* 16 packed nibble bytes */
    add     x0, x0, #18

    and     v2.16b, v1.16b, v17.16b     /* low nibbles  -> elems 0..15  */
    ushr    v3.16b, v1.16b, #4          /* high nibbles -> elems 16..31 */
    tbl     v2.16b, {v16.16b}, v2.16b   /* 16-way hardware LUT! */
    tbl     v3.16b, {v16.16b}, v3.16b   /* 16-way hardware LUT! */

    /* Elems 0..15 */
    sxtl    v4.8h, v2.8b
    sxtl2   v5.8h, v2.16b
    sxtl    v6.4s, v4.4h
    sxtl2   v7.4s, v4.8h
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v6.4s, v6.4s, v0.4s
    fmul    v7.4s, v7.4s, v0.4s
    stp     q6, q7, [x1], #32

    sxtl    v6.4s, v5.4h
    sxtl2   v7.4s, v5.8h
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v6.4s, v6.4s, v0.4s
    fmul    v7.4s, v7.4s, v0.4s
    stp     q6, q7, [x1], #32

    /* Elems 16..31 */
    sxtl    v4.8h, v3.8b
    sxtl2   v5.8h, v3.16b
    sxtl    v6.4s, v4.4h
    sxtl2   v7.4s, v4.8h
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v6.4s, v6.4s, v0.4s
    fmul    v7.4s, v7.4s, v0.4s
    stp     q6, q7, [x1], #32

    sxtl    v6.4s, v5.4h
    sxtl2   v7.4s, v5.8h
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v6.4s, v6.4s, v0.4s
    fmul    v7.4s, v7.4s, v0.4s
    stp     q6, q7, [x1], #32

    subs    x2, x2, #1
    b.ne    .Liq4_loop

.Liq4_done:
    ret
FUNC_END(ai_iq4nl_dequant_blocks_fp16)

/*
 * void ai_q8_0_dequant_mul_f32(const void *src_q8, const float *gate, float *dst, size_t nblocks)
 * x0 = src_q8 (34B/block), x1 = gate, x2 = dst, x3 = nblocks
 * Fused: dst[i] = dequant(src_q8)[i] * gate[i]
 */
FUNC_START(ai_q8_0_dequant_mul_f32_fp16)
    cbz     x3, .Lq8m_done

.Lq8m_loop:
    ldr     h0, [x0]
    fcvt    s0, h0
    dup     v0.4s, v0.s[0]
    add     x4, x0, #2
    ldp     q1, q2, [x4]
    add     x0, x0, #34

    /* First 16 elements */
    sxtl    v4.8h, v1.8b
    sxtl2   v5.8h, v1.16b
    sxtl    v6.4s, v4.4h
    sxtl2   v7.4s, v4.8h
    ldp     q16, q17, [x1], #32
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v6.4s, v6.4s, v0.4s
    fmul    v7.4s, v7.4s, v0.4s
    fmul    v6.4s, v6.4s, v16.4s
    fmul    v7.4s, v7.4s, v17.4s
    stp     q6, q7, [x2], #32

    sxtl    v6.4s, v5.4h
    sxtl2   v7.4s, v5.8h
    ldp     q16, q17, [x1], #32
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v6.4s, v6.4s, v0.4s
    fmul    v7.4s, v7.4s, v0.4s
    fmul    v6.4s, v6.4s, v16.4s
    fmul    v7.4s, v7.4s, v17.4s
    stp     q6, q7, [x2], #32

    /* Second 16 elements */
    sxtl    v4.8h, v2.8b
    sxtl2   v5.8h, v2.16b
    sxtl    v6.4s, v4.4h
    sxtl2   v7.4s, v4.8h
    ldp     q16, q17, [x1], #32
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v6.4s, v6.4s, v0.4s
    fmul    v7.4s, v7.4s, v0.4s
    fmul    v6.4s, v6.4s, v16.4s
    fmul    v7.4s, v7.4s, v17.4s
    stp     q6, q7, [x2], #32

    sxtl    v6.4s, v5.4h
    sxtl2   v7.4s, v5.8h
    ldp     q16, q17, [x1], #32
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v6.4s, v6.4s, v0.4s
    fmul    v7.4s, v7.4s, v0.4s
    fmul    v6.4s, v6.4s, v16.4s
    fmul    v7.4s, v7.4s, v17.4s
    stp     q6, q7, [x2], #32

    subs    x3, x3, #1
    b.ne    .Lq8m_loop

.Lq8m_done:
    ret
FUNC_END(ai_q8_0_dequant_mul_f32_fp16)

/*
 * float ai_q8_0_dot_f32(const void *src_q8, const float *x, size_t nblocks)
 * x0 = src_q8 (34B/block), x1 = x, x2 = nblocks
 * Fused Q8_0 dequant + F32 dot directly in NEON registers (zero temp buffer!).
 */
FUNC_START(ai_q8_0_dot_f32_fp16)
    movi    v20.4s, #0
    movi    v21.4s, #0
    cbz     x2, .Lq8d_done

.Lq8d_loop:
    ldr     h0, [x0]
    fcvt    s0, h0
    dup     v0.4s, v0.s[0]
    add     x3, x0, #2
    ldp     q1, q2, [x3]
    add     x0, x0, #34

    /* First 16 elements */
    sxtl    v4.8h, v1.8b
    sxtl2   v5.8h, v1.16b
    sxtl    v6.4s, v4.4h
    sxtl2   v7.4s, v4.8h
    ldp     q16, q17, [x1], #32
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v18.4s, v6.4s, v16.4s
    fmul    v19.4s, v7.4s, v17.4s

    sxtl    v6.4s, v5.4h
    sxtl2   v7.4s, v5.8h
    ldp     q16, q17, [x1], #32
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmla    v18.4s, v6.4s, v16.4s
    fmla    v19.4s, v7.4s, v17.4s

    /* Second 16 elements */
    sxtl    v4.8h, v2.8b
    sxtl2   v5.8h, v2.16b
    sxtl    v6.4s, v4.4h
    sxtl2   v7.4s, v4.8h
    ldp     q16, q17, [x1], #32
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmla    v18.4s, v6.4s, v16.4s
    fmla    v19.4s, v7.4s, v17.4s

    sxtl    v6.4s, v5.4h
    sxtl2   v7.4s, v5.8h
    ldp     q16, q17, [x1], #32
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmla    v18.4s, v6.4s, v16.4s
    fmla    v19.4s, v7.4s, v17.4s

    fmla    v20.4s, v18.4s, v0.4s
    fmla    v21.4s, v19.4s, v0.4s

    subs    x2, x2, #1
    b.ne    .Lq8d_loop

.Lq8d_done:
    fadd    v20.4s, v20.4s, v21.4s
    faddp   v20.4s, v20.4s, v20.4s
    faddp   s0, v20.2s
    ret
FUNC_END(ai_q8_0_dot_f32_fp16)

/*
 * void ai_bf16_to_q8_0_blocks(const uint16_t *src_bf16, void *dst_q8, size_t nblocks)
 * x0 = src_bf16 (64B/block), x1 = dst_q8 (34B/block), x2 = nblocks
 * Pure NEON BF16 -> Q8_0 block quantizer (32 elems/iter).
 */
FUNC_START(ai_bf16_to_q8_0_blocks_fp16)
    cbz     x2, .Lbf_done
    adr     x3, .Lconst_f32
    ldr     q20, [x3]                   /* s20=127, s20[1]=1/127, s20[2]=7.5, s20[3]=1/7.5 */
    dup     v21.4s, v20.s[1]            /* s21 = 1/127 */
    fmov    s22, #1.0
    movi    v23.4s, #0                  /* zero for BF16 zip & zero-scale select */
    movi    v19.16b, #0x81              /* -127 clamp floor */

.Lbf_loop:
    ldp     q0, q1, [x0], #32           /* 16 BF16s */
    ldp     q2, q3, [x0], #32           /* 16 BF16s */

    /* Unpack 32 BF16 -> 8 F32 vectors (v24..v31): zero in low 16b, bf16 in high 16b */
    zip1    v24.8h, v23.8h, v0.8h
    zip2    v25.8h, v23.8h, v0.8h
    zip1    v26.8h, v23.8h, v1.8h
    zip2    v27.8h, v23.8h, v1.8h
    zip1    v28.8h, v23.8h, v2.8h
    zip2    v29.8h, v23.8h, v2.8h
    zip1    v30.8h, v23.8h, v3.8h
    zip2    v31.8h, v23.8h, v3.8h

    /* Block amax across all 32 floats */
    fabs    v4.4s, v24.4s
    fabs    v5.4s, v25.4s
    fabs    v6.4s, v26.4s
    fabs    v7.4s, v27.4s
    fmaxnm  v4.4s, v4.4s, v5.4s
    fmaxnm  v6.4s, v6.4s, v7.4s
    fabs    v5.4s, v28.4s
    fabs    v7.4s, v29.4s
    fmaxnm  v4.4s, v4.4s, v6.4s
    fmaxnm  v5.4s, v5.4s, v7.4s
    fabs    v6.4s, v30.4s
    fabs    v7.4s, v31.4s
    fmaxnm  v4.4s, v4.4s, v5.4s
    fmaxnm  v6.4s, v6.4s, v7.4s
    fmaxnm  v4.4s, v4.4s, v6.4s
    fmaxnmv s4, v4.4s

    /* d = amax / 127; store fp16 d; inv = (d > 0) ? 1/d : 0 */
    fmul    s5, s4, s21
    fcvt    h6, s5
    str     h6, [x1]
    fcmp    s5, #0.0
    fdiv    s6, s22, s5
    fcsel   s5, s6, s23, gt
    dup     v5.4s, v5.s[0]

    /* Quantize v24..v27 -> 16 int8 in v0 */
    fmul    v24.4s, v24.4s, v5.4s
    fmul    v25.4s, v25.4s, v5.4s
    fmul    v26.4s, v26.4s, v5.4s
    fmul    v27.4s, v27.4s, v5.4s
    fcvtns  v24.4s, v24.4s
    fcvtns  v25.4s, v25.4s
    fcvtns  v26.4s, v26.4s
    fcvtns  v27.4s, v27.4s
    sqxtn   v4.4h, v24.4s
    sqxtn2  v4.8h, v25.4s
    sqxtn   v6.4h, v26.4s
    sqxtn2  v6.8h, v27.4s
    sqxtn   v0.8b, v4.8h
    sqxtn2  v0.16b, v6.8h
    smax    v0.16b, v0.16b, v19.16b     /* clamp -128 -> -127 */

    /* Quantize v28..v31 -> 16 int8 in v1 */
    fmul    v28.4s, v28.4s, v5.4s
    fmul    v29.4s, v29.4s, v5.4s
    fmul    v30.4s, v30.4s, v5.4s
    fmul    v31.4s, v31.4s, v5.4s
    fcvtns  v28.4s, v28.4s
    fcvtns  v29.4s, v29.4s
    fcvtns  v30.4s, v30.4s
    fcvtns  v31.4s, v31.4s
    sqxtn   v4.4h, v28.4s
    sqxtn2  v4.8h, v29.4s
    sqxtn   v6.4h, v30.4s
    sqxtn2  v6.8h, v31.4s
    sqxtn   v1.8b, v4.8h
    sqxtn2  v1.16b, v6.8h
    smax    v1.16b, v1.16b, v19.16b

    add     x3, x1, #2
    stp     q0, q1, [x3]
    add     x1, x1, #34

    subs    x2, x2, #1
    b.ne    .Lbf_loop

.Lbf_done:
    ret
FUNC_END(ai_bf16_to_q8_0_blocks_fp16)

/*
 * void ai_q8_0_to_q4_0_blocks(const void *src_q8, void *dst_q4, size_t nblocks)
 * x0 = src_q8 (34B/block), x1 = dst_q4 (18B/block), x2 = nblocks
 * Pure NEON Q8_0 -> Q4_0 block requantizer (32 elems -> 18B/iter).
 */
FUNC_START(ai_q8_0_to_q4_0_blocks_fp16)
    cbz     x2, .Lq84_done
    adr     x3, .Lconst_f32
    ldr     q20, [x3]                   /* s20[3] = 1/7.5 */
    dup     v21.4s, v20.s[3]
    movi    v22.4s, #0
    movi    v23.16b, #8                 /* +8 bias */
    movi    v19.16b, #15                /* upper clamp 15 */

.Lq84_loop:
    ldr     h0, [x0]
    fcvt    s0, h0                      /* s0 = d8 */
    add     x3, x0, #2
    ldp     q1, q2, [x3]                /* v1 = qs[0..15], v2 = qs[16..31] */
    add     x0, x0, #34

    /* Integer max(abs(qs)) across 32 bytes */
    abs     v3.16b, v1.16b
    abs     v4.16b, v2.16b
    umax    v3.16b, v3.16b, v4.16b
    umaxv   b3, v3.16b
    umov    w3, v3.b[0]
    ucvtf   s3, w3                      /* s3 = (float)amax_i */

    /* d4 = (d8 * amax_i) / 7.5; store fp16 d4; inv = (d4 > 0) ? (d8 / d4) : 0 */
    fmul    s4, s0, s3
    fmul    s4, s4, s21
    fcvt    h5, s4
    str     h5, [x1]
    fcmp    s4, #0.0
    fdiv    s5, s0, s4
    fcsel   s4, s5, s22, gt
    dup     v4.4s, v4.s[0]

    /* Low 16 elements (v1 -> v16.16b in [0..15]) */
    sxtl    v5.8h, v1.8b
    sxtl2   v6.8h, v1.16b
    sxtl    v24.4s, v5.4h
    sxtl2   v25.4s, v5.8h
    sxtl    v26.4s, v6.4h
    sxtl2   v27.4s, v6.8h
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    fmul    v24.4s, v24.4s, v4.4s
    fmul    v25.4s, v25.4s, v4.4s
    fmul    v26.4s, v26.4s, v4.4s
    fmul    v27.4s, v27.4s, v4.4s
    fcvtns  v24.4s, v24.4s
    fcvtns  v25.4s, v25.4s
    fcvtns  v26.4s, v26.4s
    fcvtns  v27.4s, v27.4s
    sqxtn   v5.4h, v24.4s
    sqxtn2  v5.8h, v25.4s
    sqxtn   v6.4h, v26.4s
    sqxtn2  v6.8h, v27.4s
    sqxtn   v16.8b, v5.8h
    sqxtn2  v16.16b, v6.8h
    add     v16.16b, v16.16b, v23.16b
    smax    v16.16b, v16.16b, v22.16b
    smin    v16.16b, v16.16b, v19.16b

    /* High 16 elements (v2 -> v17.16b in [0..15]) */
    sxtl    v5.8h, v2.8b
    sxtl2   v6.8h, v2.16b
    sxtl    v24.4s, v5.4h
    sxtl2   v25.4s, v5.8h
    sxtl    v26.4s, v6.4h
    sxtl2   v27.4s, v6.8h
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    fmul    v24.4s, v24.4s, v4.4s
    fmul    v25.4s, v25.4s, v4.4s
    fmul    v26.4s, v26.4s, v4.4s
    fmul    v27.4s, v27.4s, v4.4s
    fcvtns  v24.4s, v24.4s
    fcvtns  v25.4s, v25.4s
    fcvtns  v26.4s, v26.4s
    fcvtns  v27.4s, v27.4s
    sqxtn   v5.4h, v24.4s
    sqxtn2  v5.8h, v25.4s
    sqxtn   v6.4h, v26.4s
    sqxtn2  v6.8h, v27.4s
    sqxtn   v17.8b, v5.8h
    sqxtn2  v17.16b, v6.8h
    add     v17.16b, v17.16b, v23.16b
    smax    v17.16b, v17.16b, v22.16b
    smin    v17.16b, v17.16b, v19.16b

    /* Pack nibbles: low | (high << 4) */
    shl     v17.16b, v17.16b, #4
    orr     v16.16b, v16.16b, v17.16b
    add     x3, x1, #2
    str     q16, [x3]
    add     x1, x1, #18

    subs    x2, x2, #1
    b.ne    .Lq84_loop

.Lq84_done:
    ret
FUNC_END(ai_q8_0_to_q4_0_blocks_fp16)

FUNC_START(ai_quantize_q8_0_fp16)
    lsr     x2, x2, #5
    cbz     x2, .Lqq8_done
    adr     x3, .Lconst_f32
    ldr     q20, [x3]
    dup     v21.4s, v20.s[1]
    fmov    s22, #1.0
    movi    v23.4s, #0
    movi    v19.16b, #0x81

.Lqq8_loop:
    ldp     q24, q25, [x0], #32
    ldp     q26, q27, [x0], #32
    ldp     q28, q29, [x0], #32
    ldp     q30, q31, [x0], #32

    fabs    v4.4s, v24.4s
    fabs    v5.4s, v25.4s
    fabs    v6.4s, v26.4s
    fabs    v7.4s, v27.4s
    fmaxnm  v4.4s, v4.4s, v5.4s
    fmaxnm  v6.4s, v6.4s, v7.4s
    fabs    v5.4s, v28.4s
    fabs    v7.4s, v29.4s
    fmaxnm  v4.4s, v4.4s, v6.4s
    fmaxnm  v5.4s, v5.4s, v7.4s
    fabs    v6.4s, v30.4s
    fabs    v7.4s, v31.4s
    fmaxnm  v4.4s, v4.4s, v5.4s
    fmaxnm  v6.4s, v6.4s, v7.4s
    fmaxnm  v4.4s, v4.4s, v6.4s
    fmaxnmv s4, v4.4s

    fmul    s5, s4, s21
    fcvt    h6, s5
    str     h6, [x1]
    fcmp    s5, #0.0
    fdiv    s6, s22, s5
    fcsel   s5, s6, s23, gt
    dup     v5.4s, v5.s[0]

    fmul    v24.4s, v24.4s, v5.4s
    fmul    v25.4s, v25.4s, v5.4s
    fmul    v26.4s, v26.4s, v5.4s
    fmul    v27.4s, v27.4s, v5.4s
    fcvtns  v24.4s, v24.4s
    fcvtns  v25.4s, v25.4s
    fcvtns  v26.4s, v26.4s
    fcvtns  v27.4s, v27.4s
    sqxtn   v4.4h, v24.4s
    sqxtn2  v4.8h, v25.4s
    sqxtn   v6.4h, v26.4s
    sqxtn2  v6.8h, v27.4s
    sqxtn   v0.8b, v4.8h
    sqxtn2  v0.16b, v6.8h
    smax    v0.16b, v0.16b, v19.16b

    fmul    v28.4s, v28.4s, v5.4s
    fmul    v29.4s, v29.4s, v5.4s
    fmul    v30.4s, v30.4s, v5.4s
    fmul    v31.4s, v31.4s, v5.4s
    fcvtns  v28.4s, v28.4s
    fcvtns  v29.4s, v29.4s
    fcvtns  v30.4s, v30.4s
    fcvtns  v31.4s, v31.4s
    sqxtn   v4.4h, v28.4s
    sqxtn2  v4.8h, v29.4s
    sqxtn   v6.4h, v30.4s
    sqxtn2  v6.8h, v31.4s
    sqxtn   v1.8b, v4.8h
    sqxtn2  v1.16b, v6.8h
    smax    v1.16b, v1.16b, v19.16b

    add     x3, x1, #2
    stp     q0, q1, [x3]
    add     x1, x1, #34

    subs    x2, x2, #1
    b.ne    .Lqq8_loop

.Lqq8_done:
    ret
FUNC_END(ai_quantize_q8_0_fp16)
