#include "../asm_macros.h"

.arch armv8.2-a+dotprod+fp16+i8mm

FUNC_START(ai_matmul_q8_0_b4_i8mm)
    cbz     x3, .Li8b4_done

    mov     x6, x4
    lsl     x6, x6, #4
    add     x6, x6, x4
    lsl     x6, x6, #1

    lsl     x5, x5, #2
    add     x1, x1, #2
    add     x2, x2, #2

    mov     x12, x0
    add     x13, x12, x5
    add     x14, x13, x5
    add     x15, x14, x5

    cmp     x3, #2
    b.lo    .Li8b4_row1_check

.Li8b4_row2_loop:
    mov     x7, x2
    add     x9, x7, x6
    add     x10, x9, x6
    add     x11, x10, x6

    mov     x8, x1
    add     x1, x8, x6

    movi    v0.4s, #0
    movi    v1.4s, #0
    mov     x0, x4
    cbz     x0, .Li8b4_row2_store

.Li8b4_blk2_loop:
    ldur    h2, [x8, #-2]
    ldur    h3, [x1, #-2]
    fcvt    s2, h2
    fcvt    s3, h3

    ldp     q16, q17, [x8]
    ldp     q18, q19, [x1]
    add     x8, x8, #34
    add     x1, x1, #34

    trn1    v4.2d, v16.2d, v18.2d
    trn2    v5.2d, v16.2d, v18.2d
    trn1    v6.2d, v17.2d, v19.2d
    trn2    v7.2d, v17.2d, v19.2d

    ldur    h24, [x7, #-2]
    ldur    h25, [x9, #-2]
    ldur    h26, [x10, #-2]
    ldur    h27, [x11, #-2]
    zip1    v24.4h, v24.4h, v25.4h
    zip1    v26.4h, v26.4h, v27.4h
    zip1    v22.2s, v24.2s, v26.2s
    fcvtl   v22.4s, v22.4h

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

    trn1    v16.2d, v24.2d, v26.2d
    trn2    v17.2d, v24.2d, v26.2d
    trn1    v18.2d, v25.2d, v27.2d
    trn2    v19.2d, v25.2d, v27.2d
    smmla   v20.4s, v4.16b, v16.16b
    smmla   v20.4s, v5.16b, v17.16b
    smmla   v20.4s, v6.16b, v18.16b
    smmla   v20.4s, v7.16b, v19.16b

    trn1    v16.2d, v28.2d, v30.2d
    trn2    v17.2d, v28.2d, v30.2d
    trn1    v18.2d, v29.2d, v31.2d
    trn2    v19.2d, v29.2d, v31.2d
    smmla   v21.4s, v4.16b, v16.16b
    smmla   v21.4s, v5.16b, v17.16b
    smmla   v21.4s, v6.16b, v18.16b
    smmla   v21.4s, v7.16b, v19.16b

    trn1    v16.2d, v20.2d, v21.2d
    trn2    v17.2d, v20.2d, v21.2d

    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s

    fmul    v18.4s, v22.4s, v2.s[0]
    fmul    v19.4s, v22.4s, v3.s[0]
    fmla    v0.4s, v16.4s, v18.4s
    fmla    v1.4s, v17.4s, v19.4s

    subs    x0, x0, #1
    b.ne    .Li8b4_blk2_loop

.Li8b4_row2_store:
    trn1    v4.4s, v0.4s, v1.4s
    trn2    v5.4s, v0.4s, v1.4s
    str     d4, [x12], #8
    str     d5, [x13], #8
    st1     {v4.d}[1], [x14], #8
    st1     {v5.d}[1], [x15], #8

    sub     x3, x3, #2
    cmp     x3, #2
    b.hs    .Li8b4_row2_loop

.Li8b4_row1_check:
    cbz     x3, .Li8b4_done

    mov     x7, x2
    add     x9, x7, x6
    add     x10, x9, x6
    add     x11, x10, x6
    movi    v0.4s, #0
    mov     x0, x4
    cbz     x0, .Li8b4_row1_store

.Li8b4_blk1_loop:
    ldp     q16, q17, [x1]
    ldur    h18, [x1, #-2]
    fcvt    s18, h18
    add     x1, x1, #34

    ldur    h24, [x7, #-2]
    ldur    h25, [x9, #-2]
    ldur    h26, [x10, #-2]
    ldur    h27, [x11, #-2]
    zip1    v24.4h, v24.4h, v25.4h
    zip1    v26.4h, v26.4h, v27.4h
    zip1    v19.2s, v24.2s, v26.2s
    fcvtl   v19.4s, v19.4h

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

    addp    v20.4s, v20.4s, v21.4s
    addp    v22.4s, v22.4s, v23.4s
    addp    v20.4s, v20.4s, v22.4s
    scvtf   v20.4s, v20.4s
    fmul    v19.4s, v19.4s, v18.s[0]
    fmla    v0.4s, v20.4s, v19.4s

    subs    x0, x0, #1
    b.ne    .Li8b4_blk1_loop

.Li8b4_row1_store:
    st1     {v0.s}[0], [x12]
    st1     {v0.s}[1], [x13]
    st1     {v0.s}[2], [x14]
    st1     {v0.s}[3], [x15]

.Li8b4_done:
    ret
FUNC_END(ai_matmul_q8_0_b4_i8mm)
