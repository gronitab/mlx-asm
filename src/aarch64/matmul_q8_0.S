#include "../asm_macros.h"

.arch armv8.2-a+dotprod+fp16

/*
 * void ai_matmul_q8_0_b4(float *Y, const ai_block_q8_0 *W, const ai_block_q8_0 *X,
 *                        size_t rows, size_t nblocks, size_t y_stride)
 * x0 = Y (token-major: token t, row r at Y[t * y_stride + r])
 * x1 = W [rows, nblocks] (native 34-byte GGUF Q8_0)
 * x2 = X [4, nblocks]    (4 contiguous tokens of native 34-byte Q8_0)
 * x3 = rows
 * x4 = nblocks
 * x5 = y_stride (in floats)
 *
 * Loads each 34-byte W block ONCE and runs 4x SDOT against 4 prompt tokens
 * simultaneously -> 4x weight reuse and 4x less DRAM traffic during prefill!
 * Uses only caller-saved registers (x0-x15, v0-v7, v16-v31); never touches x18.
 */
FUNC_START(ai_matmul_q8_0_b4_dotprod)
    cbz     x3, .Lb4_done

    /* x_stride = nblocks * 34 */
    mov     x6, x4
    lsl     x6, x6, #4                  /* 16 * nb */
    add     x6, x6, x4                  /* 17 * nb */
    lsl     x6, x6, #1                  /* 34 * nb */

    lsl     x5, x5, #2                  /* y_stride in bytes */
    add     x1, x1, #2                  /* W_qs = &W[0].qs[0] */
    add     x2, x2, #2                  /* X0_qs = &X[0].qs[0] */

    /* Output pointers for the 4 tokens: x12=Y0, x13=Y1, x14=Y2, x15=Y3 */
    mov     x12, x0
    add     x13, x12, x5
    add     x14, x13, x5
    add     x15, x14, x5

.Lb4_row_loop:
    mov     x7, x2                      /* X0 ptr */
    add     x9, x7, x6                  /* X1 ptr */
    add     x10, x9, x6                 /* X2 ptr */
    add     x11, x10, x6                /* X3 ptr */

    movi    v0.4s, #0                   /* [acc_t0, acc_t1, acc_t2, acc_t3] */
    mov     x0, x4                      /* remaining blocks */
    cbz     x0, .Lb4_store

.Lb4_blk_loop:
    /* Load W block ONCE */
    ldp     q16, q17, [x1]
    ldur    h18, [x1, #-2]
    fcvt    s18, h18
    add     x1, x1, #34

    /* Load 4 token scales into v19.4s */
    ldur    h20, [x7, #-2]
    ldur    h21, [x9, #-2]
    ldur    h22, [x10, #-2]
    ldur    h23, [x11, #-2]
    fcvt    s20, h20
    fcvt    s21, h21
    fcvt    s22, h22
    fcvt    s23, h23
    mov     v19.s[0], v20.s[0]
    mov     v19.s[1], v21.s[0]
    mov     v19.s[2], v22.s[0]
    mov     v19.s[3], v23.s[0]

    /* Load 4 token int8 blocks & run 4 parallel SDOT pairs against W (q16, q17) */
    ldp     q24, q25, [x7]
    ldp     q26, q27, [x9]
    ldp     q28, q29, [x10]
    ldp     q30, q31, [x11]
    add     x7, x7, #34
    add     x9, x9, #34
    add     x10, x10, #34
    add     x11, x11, #34

    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0

    sdot    v20.4s, v16.16b, v24.16b
    sdot    v21.4s, v16.16b, v26.16b
    sdot    v22.4s, v16.16b, v28.16b
    sdot    v23.4s, v16.16b, v30.16b

    sdot    v20.4s, v17.16b, v25.16b
    sdot    v21.4s, v17.16b, v27.16b
    sdot    v22.4s, v17.16b, v29.16b
    sdot    v23.4s, v17.16b, v31.16b

    /* Vectorized 4-token reduction + scvtf + scale + fmla */
    addp    v20.4s, v20.4s, v21.4s
    addp    v22.4s, v22.4s, v23.4s
    addp    v20.4s, v20.4s, v22.4s
    scvtf   v20.4s, v20.4s
    fmul    v19.4s, v19.4s, v18.s[0]
    fmla    v0.4s, v20.4s, v19.4s

    subs    x0, x0, #1
    b.ne    .Lb4_blk_loop

.Lb4_store:
    st1     {v0.s}[0], [x12], #4
    st1     {v0.s}[1], [x13], #4
    st1     {v0.s}[2], [x14], #4
    st1     {v0.s}[3], [x15], #4
    subs    x3, x3, #1
    b.ne    .Lb4_row_loop

.Lb4_done:
    ret
FUNC_END(ai_matmul_q8_0_b4_dotprod)
