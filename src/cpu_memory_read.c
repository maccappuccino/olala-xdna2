#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return time.tv_sec + time.tv_nsec * 1e-9;
}

int main(void) {
    const size_t count = (512UL << 20) / sizeof(double);
    double *data = aligned_alloc(64, count * sizeof(*data));
    if (!data) {
        return EXIT_FAILURE;
    }
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < count; ++i) {
        data[i] = (double) (i & 255);
    }
    for (int repeat = 0; repeat < 8; ++repeat) {
        double sum = 0;
        const double start = now();
        #pragma omp parallel for simd schedule(static) reduction(+:sum)
        for (size_t i = 0; i < count; ++i) {
            sum += data[i];
        }
        const double seconds = now() - start;
        if (sum != count * 127.5) {
            fprintf(stderr, "stream checksum mismatch: %.0f\n", sum);
            free(data);
            return EXIT_FAILURE;
        }
        if (repeat) {
            printf("%.3f\n", count * sizeof(*data) / seconds / 1e9);
        }
    }
    free(data);
}
