#include "../asm_macros.h"

/*
 * void ai_axpy_f32(float *dst, const float *src, float a, size_t n)
 * x0 = dst, x1 = src, s0 = a, x2 = n
 *
 * ARM64 NEON 4-way unrolled AXPY: dst[i] += a * src[i] (16 floats/iter).
 * Used for attention weighted-V accumulation.
 */
FUNC_START(ai_axpy_f32_neon)
    dup     v0.4s, v0.s[0]
    cmp     x2, #16
    b.lo    .Laxpy_check4

.Laxpy_loop16:
    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32
    ldp     q20, q21, [x0]
    ldp     q22, q23, [x0, #32]
    fmla    v20.4s, v16.4s, v0.4s
    fmla    v21.4s, v17.4s, v0.4s
    fmla    v22.4s, v18.4s, v0.4s
    fmla    v23.4s, v19.4s, v0.4s
    stp     q20, q21, [x0], #32
    stp     q22, q23, [x0], #32
    sub     x2, x2, #16
    cmp     x2, #16
    b.hs    .Laxpy_loop16

.Laxpy_check4:
    cmp     x2, #4
    b.lo    .Laxpy_check1

.Laxpy_loop4:
    ldr     q16, [x1], #16
    ldr     q20, [x0]
    fmla    v20.4s, v16.4s, v0.4s
    str     q20, [x0], #16
    sub     x2, x2, #4
    cmp     x2, #4
    b.hs    .Laxpy_loop4

.Laxpy_check1:
    cbz     x2, .Laxpy_done

.Laxpy_loop1:
    ldr     s16, [x1], #4
    ldr     s20, [x0]
    fmadd   s20, s16, s0, s20
    str     s20, [x0], #4
    subs    x2, x2, #1
    b.ne    .Laxpy_loop1

.Laxpy_done:
    ret
FUNC_END(ai_axpy_f32_neon)

/*
 * void ai_add_f32(float *dst, const float *src, size_t n)
 * x0 = dst, x1 = src, x2 = n
 *
 * ARM64 NEON 4-way unrolled residual add: dst[i] += src[i] (16 floats/iter).
 */
FUNC_START(ai_add_f32_neon)
    cmp     x2, #16
    b.lo    .Ladd_check4

.Ladd_loop16:
    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32
    ldp     q20, q21, [x0]
    ldp     q22, q23, [x0, #32]
    fadd    v20.4s, v20.4s, v16.4s
    fadd    v21.4s, v21.4s, v17.4s
    fadd    v22.4s, v22.4s, v18.4s
    fadd    v23.4s, v23.4s, v19.4s
    stp     q20, q21, [x0], #32
    stp     q22, q23, [x0], #32
    sub     x2, x2, #16
    cmp     x2, #16
    b.hs    .Ladd_loop16

.Ladd_check4:
    cmp     x2, #4
    b.lo    .Ladd_check1

.Ladd_loop4:
    ldr     q16, [x1], #16
    ldr     q20, [x0]
    fadd    v20.4s, v20.4s, v16.4s
    str     q20, [x0], #16
    sub     x2, x2, #4
    cmp     x2, #4
    b.hs    .Ladd_loop4

.Ladd_check1:
    cbz     x2, .Ladd_done

.Ladd_loop1:
    ldr     s16, [x1], #4
    ldr     s20, [x0]
    fadd    s20, s20, s16
    str     s20, [x0], #4
    subs    x2, x2, #1
    b.ne    .Ladd_loop1

.Ladd_done:
    ret
FUNC_END(ai_add_f32_neon)

/*
 * void ai_rope_apply_f32(float *head, const float *cos_tab, const float *sin_tab, size_t half)
 * x0 = head (first half), x1 = cos_tab, x2 = sin_tab, x3 = half
 *
 * ARM64 NEON NeoX half-split RoPE rotation (8 pairs/iter):
 *   out0 = v0 * c - v1 * s
 *   out1 = v0 * s + v1 * c
 */
FUNC_START(ai_rope_apply_f32_neon)
    add     x4, x0, x3, lsl #2          /* x4 = head + half */
    cmp     x3, #8
    b.lo    .Lrope_check4

.Lrope_loop8:
    ldp     q16, q17, [x0]              /* v0_a, v0_b */
    ldp     q18, q19, [x4]              /* v1_a, v1_b */
    ldp     q20, q21, [x1], #32         /* c_a, c_b */
    ldp     q22, q23, [x2], #32         /* s_a, s_b */

    fmul    v24.4s, v16.4s, v20.4s      /* v0_a * c_a */
    fmul    v25.4s, v17.4s, v21.4s      /* v0_b * c_b */
    fmls    v24.4s, v18.4s, v22.4s      /* - v1_a * s_a */
    fmls    v25.4s, v19.4s, v23.4s      /* - v1_b * s_b */

    fmul    v26.4s, v16.4s, v22.4s      /* v0_a * s_a */
    fmul    v27.4s, v17.4s, v23.4s      /* v0_b * s_b */
    fmla    v26.4s, v18.4s, v20.4s      /* + v1_a * c_a */
    fmla    v27.4s, v19.4s, v21.4s      /* + v1_b * c_b */

    stp     q24, q25, [x0], #32
    stp     q26, q27, [x4], #32
    sub     x3, x3, #8
    cmp     x3, #8
    b.hs    .Lrope_loop8

.Lrope_check4:
    cmp     x3, #4
    b.lo    .Lrope_check1

.Lrope_loop4:
    ldr     q16, [x0]
    ldr     q18, [x4]
    ldr     q20, [x1], #16
    ldr     q22, [x2], #16
    fmul    v24.4s, v16.4s, v20.4s
    fmls    v24.4s, v18.4s, v22.4s
    fmul    v26.4s, v16.4s, v22.4s
    fmla    v26.4s, v18.4s, v20.4s
    str     q24, [x0], #16
    str     q26, [x4], #16
    sub     x3, x3, #4
    cmp     x3, #4
    b.hs    .Lrope_loop4

.Lrope_check1:
    cbz     x3, .Lrope_done

.Lrope_loop1:
    ldr     s16, [x0]
    ldr     s18, [x4]
    ldr     s20, [x1], #4
    ldr     s22, [x2], #4
    fmul    s24, s16, s20
    fnmsub  s24, s18, s22, s24
    fmul    s26, s16, s22
    fmadd   s26, s18, s20, s26
    str     s24, [x0], #4
    str     s26, [x4], #4
    subs    x3, x3, #1
    b.ne    .Lrope_loop1

.Lrope_done:
    ret
FUNC_END(ai_rope_apply_f32_neon)
