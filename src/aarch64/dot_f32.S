#include "../asm_macros.h"

/*
 * float ai_dot_f32(const float *a, const float *b, size_t n)
 * ARM64 NEON, 4-way unrolled (16 floats/iter)
 */
FUNC_START(ai_dot_f32_neon)
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0

    cmp     x2, #16
    b.lo    .Ldot_check4

.Ldot_loop16:
    ldp     q4, q5, [x0], #32
    ldp     q6, q7, [x0], #32
    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32
    fmla    v0.4s, v4.4s, v16.4s
    fmla    v1.4s, v5.4s, v17.4s
    fmla    v2.4s, v6.4s, v18.4s
    fmla    v3.4s, v7.4s, v19.4s
    sub     x2, x2, #16
    cmp     x2, #16
    b.hs    .Ldot_loop16

.Ldot_check4:
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s

    cmp     x2, #4
    b.lo    .Ldot_reduce

.Ldot_loop4:
    ldr     q4, [x0], #16
    ldr     q16, [x1], #16
    fmla    v0.4s, v4.4s, v16.4s
    sub     x2, x2, #4
    cmp     x2, #4
    b.hs    .Ldot_loop4

.Ldot_reduce:
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x2, .Ldot_done

.Ldot_loop1:
    ldr     s4, [x0], #4
    ldr     s5, [x1], #4
    fmadd   s0, s4, s5, s0
    subs    x2, x2, #1
    b.ne    .Ldot_loop1

.Ldot_done:
    ret
FUNC_END(ai_dot_f32_neon)
