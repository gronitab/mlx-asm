#include "../asm_macros.h"

.arch armv8.2-a+dotprod

/*
 * void ai_matvec_q8_0(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x,
 *                     size_t rows, size_t nblocks)
 * x0 = y, x1 = W, x2 = x, x3 = rows, x4 = nblocks
 *
 * Block layout (36 bytes):
 *   offset 0:  float d
 *   offset 4:  int8_t qs[32]
 *
 * Apple M4 / ARM64 biased-pointer 2-block-unrolled SDOT matvec:
 * Keeps W+4 and x+4 pointers so ldp + ldur(-4) execute in parallel with zero
 * address-writeback dependency chains, with 2 independent float accumulators.
 */
FUNC_START(ai_matvec_q8_0)
    cbz     x3, .Lq8_done

    add     x1, x1, #4                  /* W_qs = &W[0].qs[0] */
    add     x2, x2, #4                  /* x_qs = &x[0].qs[0] */

.Lq8_row_loop:
    mov     x5, x2                      /* x_qs ptr */
    mov     x6, x4                      /* remaining blocks */
    movi    d0, #0                      /* acc0 */
    movi    d1, #0                      /* acc1 */

    cmp     x6, #2
    b.lo    .Lq8_blk1_check

.Lq8_blk2_loop:
    add     x7, x1, #36                 /* W block b+1 qs ptr */
    add     x9, x5, #36                 /* x block b+1 qs ptr */

    ldp     q16, q17, [x1]              /* W[b].qs */
    ldp     q18, q19, [x5]              /* x[b].qs */
    ldp     q20, q21, [x7]              /* W[b+1].qs */
    ldp     q22, q23, [x9]              /* x[b+1].qs */

    movi    v24.4s, #0
    movi    v25.4s, #0
    sdot    v24.4s, v16.16b, v18.16b
    sdot    v25.4s, v20.16b, v22.16b
    sdot    v24.4s, v17.16b, v19.16b
    sdot    v25.4s, v21.16b, v23.16b

    ldur    s26, [x1, #-4]              /* W[b].d */
    ldur    s27, [x5, #-4]              /* x[b].d */
    ldur    s28, [x7, #-4]              /* W[b+1].d */
    ldur    s29, [x9, #-4]              /* x[b+1].d */

    addv    s24, v24.4s
    addv    s25, v25.4s
    scvtf   s24, s24
    scvtf   s25, s25

    fmul    s26, s26, s27
    fmul    s28, s28, s29
    fmadd   s0, s24, s26, s0
    fmadd   s1, s25, s28, s1

    add     x1, x1, #72
    add     x5, x5, #72
    sub     x6, x6, #2
    cmp     x6, #2
    b.hs    .Lq8_blk2_loop

.Lq8_blk1_check:
    fadd    s0, s0, s1
    cbz     x6, .Lq8_store

.Lq8_blk1_loop:
    ldp     q16, q17, [x1]
    ldp     q18, q19, [x5]
    movi    v24.4s, #0
    sdot    v24.4s, v16.16b, v18.16b
    sdot    v24.4s, v17.16b, v19.16b
    addv    s24, v24.4s
    scvtf   s24, s24
    ldur    s26, [x1, #-4]
    ldur    s27, [x5, #-4]
    fmul    s26, s26, s27
    fmadd   s0, s24, s26, s0
    add     x1, x1, #36
    add     x5, x5, #36
    subs    x6, x6, #1
    b.ne    .Lq8_blk1_loop

.Lq8_store:
    str     s0, [x0], #4
    subs    x3, x3, #1
    b.ne    .Lq8_row_loop

.Lq8_done:
    ret
FUNC_END(ai_matvec_q8_0)
