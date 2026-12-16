    .text
    .globl ai_dot_f32_avx2
    .type ai_dot_f32_avx2, @function
ai_dot_f32_avx2:
    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm3, %ymm3, %ymm3
    cmpq $32, %rdx
    jb .Lcheck8
.Lloop32:
    vmovups (%rdi), %ymm4
    vmovups 32(%rdi), %ymm5
    vmovups 64(%rdi), %ymm6
    vmovups 96(%rdi), %ymm7
    vfmadd231ps (%rsi), %ymm4, %ymm0
    vfmadd231ps 32(%rsi), %ymm5, %ymm1
    vfmadd231ps 64(%rsi), %ymm6, %ymm2
    vfmadd231ps 96(%rsi), %ymm7, %ymm3
    addq $128, %rdi
    addq $128, %rsi
    subq $32, %rdx
    cmpq $32, %rdx
    jae .Lloop32
.Lcheck8:
    cmpq $8, %rdx
    jb .Lreduce
.Lloop8:
    vmovups (%rdi), %ymm4
    vfmadd231ps (%rsi), %ymm4, %ymm0
    addq $32, %rdi
    addq $32, %rsi
    subq $8, %rdx
    cmpq $8, %rdx
    jae .Lloop8
.Lreduce:
    vaddps %ymm1, %ymm0, %ymm0
    vaddps %ymm3, %ymm2, %ymm2
    vaddps %ymm2, %ymm0, %ymm0
    vextractf128 $1, %ymm0, %xmm1
    vaddps %xmm1, %xmm0, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0
    vhaddps %xmm0, %xmm0, %xmm0
    testq %rdx, %rdx
    jz .Ldone
.Lloop1:
    vmovss (%rdi), %xmm1
    vfmadd231ss (%rsi), %xmm1, %xmm0
    addq $4, %rdi
    addq $4, %rsi
    decq %rdx
    jnz .Lloop1
.Ldone:
    vzeroupper
    ret
    .size ai_dot_f32_avx2, .-ai_dot_f32_avx2
    .section .note.GNU-stack, "", @progbits
