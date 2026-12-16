#include "../asm_macros.h"

.arch armv8.2-a+dotprod+fp16

/*
 * void ai_matvec_q8_0(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x,
 *                     size_t rows, size_t nblocks)
 * x0 = y, x1 = W, x2 = x, x3 = rows, x4 = nblocks
 *
 * Native 34-byte GGUF Q8_0 block layout:
 *   offset 0:  uint16_t d (IEEE fp16 scale)
 *   offset 2:  int8_t qs[32]
 *
 * Biased-pointer 2-block-unrolled SDOT+FP16 matvec (68 bytes/iter).
 */
FUNC_START(ai_matvec_q8_0_dotprod)
    cbz     x3, .Lq8_done

    add     x1, x1, #2                  /* W_qs = &W[0].qs[0] */
    add     x2, x2, #2                  /* x_qs = &x[0].qs[0] */

.Lq8_row_loop:
    mov     x5, x2                      /* x_qs ptr */
    mov     x6, x4                      /* remaining blocks */
    movi    d0, #0                      /* acc0 */
    movi    d1, #0                      /* acc1 */

    cmp     x6, #2
    b.lo    .Lq8_blk1_check

.Lq8_blk2_loop:
    add     x7, x1, #34                 /* W block b+1 qs ptr */
    add     x9, x5, #34                 /* x block b+1 qs ptr */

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

    ldur    h26, [x1, #-2]              /* W[b].d (fp16) */
    ldur    h27, [x5, #-2]              /* x[b].d (fp16) */
    ldur    h28, [x7, #-2]              /* W[b+1].d (fp16) */
    ldur    h29, [x9, #-2]              /* x[b+1].d (fp16) */

    fcvt    s26, h26
    fcvt    s27, h27
    fcvt    s28, h28
    fcvt    s29, h29

    addv    s24, v24.4s
    addv    s25, v25.4s
    scvtf   s24, s24
    scvtf   s25, s25

    fmul    s26, s26, s27
    fmul    s28, s28, s29
    fmadd   s0, s24, s26, s0
    fmadd   s1, s25, s28, s1

    add     x1, x1, #68
    add     x5, x5, #68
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
    ldur    h26, [x1, #-2]
    ldur    h27, [x5, #-2]
    fcvt    s26, h26
    fcvt    s27, h27
    fmul    s26, s26, s27
    fmadd   s0, s24, s26, s0
    add     x1, x1, #34
    add     x5, x5, #34
    subs    x6, x6, #1
    b.ne    .Lq8_blk1_loop

.Lq8_store:
    str     s0, [x0], #4
    subs    x3, x3, #1
    b.ne    .Lq8_row_loop

.Lq8_done:
    ret
FUNC_END(ai_matvec_q8_0_dotprod)
