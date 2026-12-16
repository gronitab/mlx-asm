#include "../asm_macros.h"

/*
 * void ai_rmsnorm_f32(float *out, const float *x, const float *weight, size_t n, float eps)
 * x0 = out, x1 = x, x2 = weight, x3 = n, s0 = eps
 *
 * Two-pass ARM64 NEON RMSNorm (16 floats/iter).
 */
FUNC_START(ai_rmsnorm_f32_neon)
    cbz     x3, .Lrms_done

    mov     x4, x1                      /* x ptr for pass 1 */
    mov     x5, x3                      /* remaining count */
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v4.4s, #0

    cmp     x5, #16
    b.lo    .Lrms_ss_check4

.Lrms_ss_loop16:
    ldp     q16, q17, [x4], #32
    ldp     q18, q19, [x4], #32
    fmla    v1.4s, v16.4s, v16.4s
    fmla    v2.4s, v17.4s, v17.4s
    fmla    v3.4s, v18.4s, v18.4s
    fmla    v4.4s, v19.4s, v19.4s
    sub     x5, x5, #16
    cmp     x5, #16
    b.hs    .Lrms_ss_loop16

.Lrms_ss_check4:
    fadd    v1.4s, v1.4s, v2.4s
    fadd    v3.4s, v3.4s, v4.4s
    fadd    v1.4s, v1.4s, v3.4s

    cmp     x5, #4
    b.lo    .Lrms_ss_reduce

.Lrms_ss_loop4:
    ldr     q16, [x4], #16
    fmla    v1.4s, v16.4s, v16.4s
    sub     x5, x5, #4
    cmp     x5, #4
    b.hs    .Lrms_ss_loop4

.Lrms_ss_reduce:
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s
    cbz     x5, .Lrms_scale

.Lrms_ss_loop1:
    ldr     s16, [x4], #4
    fmadd   s1, s16, s16, s1
    subs    x5, x5, #1
    b.ne    .Lrms_ss_loop1

.Lrms_scale:
    ucvtf   s2, x3                      /* (float)n */
    fdiv    s1, s1, s2                  /* ss / n */
    fadd    s1, s1, s0                  /* ss / n + eps */
    fsqrt   s1, s1
    fmov    s2, #1.0
    fdiv    s1, s2, s1                  /* scale = 1 / sqrt(ss/n + eps) */
    dup     v5.4s, v1.s[0]

    /* Pass 2: out[i] = x[i] * scale * weight[i] */
    mov     x5, x3
    cmp     x5, #16
    b.lo    .Lrms_out_check4

.Lrms_out_loop16:
    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32
    ldp     q20, q21, [x2], #32
    ldp     q22, q23, [x2], #32
    fmul    v16.4s, v16.4s, v5.4s
    fmul    v17.4s, v17.4s, v5.4s
    fmul    v18.4s, v18.4s, v5.4s
    fmul    v19.4s, v19.4s, v5.4s
    fmul    v16.4s, v16.4s, v20.4s
    fmul    v17.4s, v17.4s, v21.4s
    fmul    v18.4s, v18.4s, v22.4s
    fmul    v19.4s, v19.4s, v23.4s
    stp     q16, q17, [x0], #32
    stp     q18, q19, [x0], #32
    sub     x5, x5, #16
    cmp     x5, #16
    b.hs    .Lrms_out_loop16

.Lrms_out_check4:
    cmp     x5, #4
    b.lo    .Lrms_out_check1

.Lrms_out_loop4:
    ldr     q16, [x1], #16
    ldr     q20, [x2], #16
    fmul    v16.4s, v16.4s, v5.4s
    fmul    v16.4s, v16.4s, v20.4s
    str     q16, [x0], #16
    sub     x5, x5, #4
    cmp     x5, #4
    b.hs    .Lrms_out_loop4

.Lrms_out_check1:
    cbz     x5, .Lrms_done

.Lrms_out_loop1:
    ldr     s16, [x1], #4
    ldr     s20, [x2], #4
    fmul    s16, s16, s1
    fmul    s16, s16, s20
    str     s16, [x0], #4
    subs    x5, x5, #1
    b.ne    .Lrms_out_loop1

.Lrms_done:
    ret
FUNC_END(ai_rmsnorm_f32_neon)
