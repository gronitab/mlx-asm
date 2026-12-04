#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "../src/kernels.h"

static float *aligned_random(size_t n, unsigned seed)
{
    float *p = malloc(n * sizeof(float) + 64);
    srand(seed);
    for (size_t i = 0; i < n; i++) {
        p[i] = (float)rand() / (float)RAND_MAX - 0.5f;
    }
    return p;
}

int main(void)
{
    size_t sizes[] = {0, 1, 2, 7, 8, 9, 31, 32, 33, 63, 64, 127, 128, 1000, 4096, 4099, 65536};
    int failures = 0;
    for (size_t k = 0; k < sizeof(sizes) / sizeof(sizes[0]); k++) {
        size_t n = sizes[k];
        float *a = aligned_random(n + 1, 1);
        float *b = aligned_random(n + 1, 2);
        float want = ref_dot_f32(a, b, n);
        float got = ai_dot_f32(a, b, n);
        float tolerance = 1e-5f * (float)(n + 1);
        int ok = fabsf(want - got) <= tolerance;
        printf("n=%-6zu ref=%-12.6f asm=%-12.6f %s\n", n, want, got, ok ? "ok" : "FAIL");
        failures += !ok;
        free(a);
        free(b);
    }
    return failures ? 1 : 0;
}
