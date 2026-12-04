#ifndef ASSEMBLY_INFER_KERNELS_H
#define ASSEMBLY_INFER_KERNELS_H

#include <stddef.h>

float ai_dot_f32(const float *a, const float *b, size_t n);
float ref_dot_f32(const float *a, const float *b, size_t n);
float c_dot_f32(const float *a, const float *b, size_t n);
float cvec_dot_f32(const float *a, const float *b, size_t n);

#endif
