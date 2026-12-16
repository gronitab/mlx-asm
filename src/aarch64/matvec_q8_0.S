#include "../asm_macros.h"

.arch armv8.2-a+dotprod+fp16

FUNC_START(ai_matvec_q8_0_dotprod)
    cbz     x3, .Lq8_done

    add     x1, x1, #2
    add     x2, x2, #2

.Lq8_row_loop:
    mov     x5, x2
    mov     x6, x4
    movi    v0.4s, #0

    cmp     x6, #4
    b.lo    .Lq8_blk1_check

.Lq8_blk4_loop:
    add     x7, x1, #34
    add     x9, x1, #68
    add     x10, x1, #102
    add     x11, x5, #34
    add     x12, x5, #68
    add     x13, x5, #102

    ldp     q24, q25, [x1]
    ldp     q26, q27, [x5]
    ldp     q28, q29, [x7]
    ldp     q30, q31, [x11]

    movi    v20.4s, #0
    movi    v21.4s, #0
    sdot    v20.4s, v24.16b, v26.16b
    sdot    v21.4s, v28.16b, v30.16b
    sdot    v20.4s, v25.16b, v27.16b
    sdot    v21.4s, v29.16b, v31.16b

    ldp     q24, q25, [x9]
    ldp     q26, q27, [x12]
    ldp     q28, q29, [x10]
    ldp     q30, q31, [x13]

    movi    v22.4s, #0
    movi    v23.4s, #0
    sdot    v22.4s, v24.16b, v26.16b
    sdot    v23.4s, v28.16b, v30.16b
    sdot    v22.4s, v25.16b, v27.16b
    sdot    v23.4s, v29.16b, v31.16b

    ldur    h2, [x1, #-2]
    ldur    h3, [x7, #-2]
    ldur    h4, [x9, #-2]
    ldur    h5, [x10, #-2]
    zip1    v2.4h, v2.4h, v3.4h
    zip1    v4.4h, v4.4h, v5.4h
    zip1    v16.2s, v2.2s, v4.2s
    fcvtl   v16.4s, v16.4h

    ldur    h2, [x5, #-2]
    ldur    h3, [x11, #-2]
    ldur    h4, [x12, #-2]
    ldur    h5, [x13, #-2]
    zip1    v2.4h, v2.4h, v3.4h
    zip1    v4.4h, v4.4h, v5.4h
    zip1    v17.2s, v2.2s, v4.2s
    fcvtl   v17.4s, v17.4h

    addp    v20.4s, v20.4s, v21.4s
    addp    v22.4s, v22.4s, v23.4s
    addp    v20.4s, v20.4s, v22.4s
    scvtf   v20.4s, v20.4s
    fmul    v16.4s, v16.4s, v17.4s
    fmla    v0.4s, v20.4s, v16.4s

    add     x1, x1, #136
    add     x5, x5, #136
    sub     x6, x6, #4
    cmp     x6, #4
    b.hs    .Lq8_blk4_loop

.Lq8_blk1_check:
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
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
