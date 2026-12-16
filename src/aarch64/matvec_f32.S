#include "../asm_macros.h"

/*
 * void ai_matvec_f32(float *y, const float *W, const float *x, size_t rows, size_t cols)
 * x0 = y, x1 = W, x2 = x, x3 = rows, x4 = cols
 *
 * Apple Silicon / ARM64 single-stream NEON matvec:
 * x fits in L1D (4-12 KB for 0.8B models), so streaming W linearly 1 row at a time
 * (16 floats = 64B cache line per iter, 4 independent FMA accumulators) avoids 4 KB
 * multi-stream stride aliasing and lets the M4 prefetcher saturate DRAM bandwidth.
 */
FUNC_START(ai_matvec_f32_neon)
    cbz     x3, .Lmv_done

.Lmv_row_loop:
    mov     x5, x2                      /* x ptr */
    mov     x6, x4                      /* k = cols */
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0

    cmp     x6, #16
    b.lo    .Lmv_col4_check

.Lmv_col16_loop:
    ldp     q16, q17, [x5], #32
    ldp     q18, q19, [x5], #32
    ldp     q20, q21, [x1], #32
    ldp     q22, q23, [x1], #32
    fmla    v0.4s, v20.4s, v16.4s
    fmla    v1.4s, v21.4s, v17.4s
    fmla    v2.4s, v22.4s, v18.4s
    fmla    v3.4s, v23.4s, v19.4s
    sub     x6, x6, #16
    cmp     x6, #16
    b.hs    .Lmv_col16_loop

.Lmv_col4_check:
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s

    cmp     x6, #4
    b.lo    .Lmv_reduce

.Lmv_col4_loop:
    ldr     q16, [x5], #16
    ldr     q20, [x1], #16
    fmla    v0.4s, v20.4s, v16.4s
    sub     x6, x6, #4
    cmp     x6, #4
    b.hs    .Lmv_col4_loop

.Lmv_reduce:
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x6, .Lmv_store

.Lmv_col1_loop:
    ldr     s16, [x5], #4
    ldr     s20, [x1], #4
    fmadd   s0, s20, s16, s0
    subs    x6, x6, #1
    b.ne    .Lmv_col1_loop

.Lmv_store:
    str     s0, [x0], #4
    subs    x3, x3, #1
    b.ne    .Lmv_row_loop

.Lmv_done:
    ret
FUNC_END(ai_matvec_f32_neon)
