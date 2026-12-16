#include "../asm_macros.h"

.arch armv8.2-a+dotprod+fp16

FUNC_START(ai_matvec_q4_0_dotprod)
    cbz     x3, .Lq4_done

    movi    v18.16b, #0x0f
    movi    v19.16b, #8
    add     x1, x1, #2
    add     x2, x2, #2

.Lq4_row_loop:
    mov     x5, x2
    mov     x6, x4
    movi    v0.4s, #0

    cmp     x6, #4
    b.lo    .Lq4_blk1_check

.Lq4_blk4_loop:
    add     x7, x1, #18
    add     x9, x1, #36
    add     x10, x1, #54
    add     x11, x5, #34
    add     x12, x5, #68
    add     x13, x5, #102

    ldr     q24, [x1]
    ldr     q28, [x7]
    and     v25.16b, v24.16b, v18.16b
    ushr    v24.16b, v24.16b, #4
    sub     v25.16b, v25.16b, v19.16b
    sub     v24.16b, v24.16b, v19.16b
    ldp     q26, q27, [x5]

    and     v29.16b, v28.16b, v18.16b
    ushr    v28.16b, v28.16b, #4
    sub     v29.16b, v29.16b, v19.16b
    sub     v28.16b, v28.16b, v19.16b
    ldp     q30, q31, [x11]

    movi    v20.4s, #0
    movi    v21.4s, #0
    sdot    v20.4s, v25.16b, v26.16b
    sdot    v21.4s, v29.16b, v30.16b
    sdot    v20.4s, v24.16b, v27.16b
    sdot    v21.4s, v28.16b, v31.16b

    ldr     q24, [x9]
    ldr     q28, [x10]
    and     v25.16b, v24.16b, v18.16b
    ushr    v24.16b, v24.16b, #4
    sub     v25.16b, v25.16b, v19.16b
    sub     v24.16b, v24.16b, v19.16b
    ldp     q26, q27, [x12]

    and     v29.16b, v28.16b, v18.16b
    ushr    v28.16b, v28.16b, #4
    sub     v29.16b, v29.16b, v19.16b
    sub     v28.16b, v28.16b, v19.16b
    ldp     q30, q31, [x13]

    movi    v22.4s, #0
    movi    v23.4s, #0
    sdot    v22.4s, v25.16b, v26.16b
    sdot    v23.4s, v29.16b, v30.16b
    sdot    v22.4s, v24.16b, v27.16b
    sdot    v23.4s, v28.16b, v31.16b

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

    add     x1, x1, #72
    add     x5, x5, #136
    sub     x6, x6, #4
    cmp     x6, #4
    b.hs    .Lq4_blk4_loop

.Lq4_blk1_check:
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x6, .Lq4_store

.Lq4_blk1_loop:
    ldr     q24, [x1]
    and     v25.16b, v24.16b, v18.16b
    ushr    v24.16b, v24.16b, #4
    sub     v25.16b, v25.16b, v19.16b
    sub     v24.16b, v24.16b, v19.16b
    ldp     q26, q27, [x5]
    movi    v20.4s, #0
    sdot    v20.4s, v25.16b, v26.16b
    sdot    v20.4s, v24.16b, v27.16b
    addv    s20, v20.4s
    scvtf   s20, s20
    ldur    h2, [x1, #-2]
    ldur    h3, [x5, #-2]
    fcvt    s2, h2
    fcvt    s3, h3
    fmul    s2, s2, s3
    fmadd   s0, s20, s2, s0
    add     x1, x1, #18
    add     x5, x5, #34
    subs    x6, x6, #1
    b.ne    .Lq4_blk1_loop

.Lq4_store:
    str     s0, [x0], #4
    subs    x3, x3, #1
    b.ne    .Lq4_row_loop

.Lq4_done:
    ret
FUNC_END(ai_matvec_q4_0_dotprod)
