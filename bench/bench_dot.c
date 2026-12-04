#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../src/kernels.h"

typedef float (*dot_fn)(const float *, const float *, size_t);

static double now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double gbps(dot_fn fn, const float *a, const float *b, size_t n, int reps)
{
    volatile float sink = 0.0f;
    for (int i = 0; i < 3; i++) {
        sink += fn(a, b, n);
    }
    double best = 1e30;
    for (int trial = 0; trial < 7; trial++) {
        double t0 = now_seconds();
        for (int i = 0; i < reps; i++) {
            sink += fn(a, b, n);
        }
        double dt = (now_seconds() - t0) / reps;
        if (dt < best) {
            best = dt;
        }
    }
    (void)sink;
    return (double)(2 * n * sizeof(float)) / best / 1e9;
}

int main(void)
{
    size_t sizes[] = {1024, 16384, 262144, 16777216};
    printf("%-10s %14s %14s %12s\n", "n", "c scalar GB/s", "c avx2 GB/s", "asm GB/s");
    for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); k++) {
        size_t n = sizes[k];
        float *a = malloc(n * sizeof(float));
        float *b = malloc(n * sizeof(float));
        for (size_t i = 0; i < n; i++) {
            a[i] = 0.5f;
            b[i] = 0.25f;
        }
        int reps = (int)(2000000000ull / (n * 8) + 1);
        printf("%-10zu %14.2f %14.2f %12.2f\n", n,
               gbps(c_dot_f32, a, b, n, reps),
               gbps(cvec_dot_f32, a, b, n, reps),
               gbps(ai_dot_f32, a, b, n, reps));
        free(a);
        free(b);
    }
    return 0;
}
