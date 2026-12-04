#ifndef ASSEMBLY_INFER_ASM_MACROS_H
#define ASSEMBLY_INFER_ASM_MACROS_H

#ifdef __APPLE__
.macro AI_FUNC_START name
    .text
    .p2align 4
    .globl _\name
_\name:
.endm

.macro AI_FUNC_END name
.endm
#else
.macro AI_FUNC_START name
    .text
    .p2align 4
    .globl \name
    .type \name, @function
\name:
.endm

.macro AI_FUNC_END name
    .size \name, .-\name
    .section .note.GNU-stack, "", @progbits
.endm
#endif

#define FUNC_START(name) AI_FUNC_START name
#define FUNC_END(name)   AI_FUNC_END name

#endif
