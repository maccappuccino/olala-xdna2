#include "ggml.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

// Interpose exported GGML functions for an untimed graph audit.
#define TRACE_DOT(name, Input)                                                                  \
    extern "C" void name(int n, float *s, size_t bs, Input *x, size_t bx,                       \
                         Input *y, size_t by, int nrc) {                                         \
        static const auto next = reinterpret_cast<decltype(&name)>(dlsym(RTLD_NEXT, #name));     \
        if (!next) {                                                                           \
            std::fprintf(stderr, "cannot resolve %s\n", #name);                                  \
            std::abort();                                                                       \
        }                                                                                       \
        static std::atomic_flag seen = ATOMIC_FLAG_INIT;                                         \
        if (!seen.test_and_set(std::memory_order_relaxed)) {                                     \
            std::fprintf(stderr, "olala-cpu-dot: %s n=%d nrc=%d\n", #name, n, nrc);              \
        }                                                                                       \
        next(n, s, bs, x, bx, y, by, nrc);                                                       \
    }

TRACE_DOT(ggml_vec_dot_q8_0_q8_0, const void)
TRACE_DOT(ggml_vec_dot_q6_K_q8_K, const void)
TRACE_DOT(ggml_vec_dot_bf16, ggml_bf16_t)
TRACE_DOT(ggml_vec_dot_f32, const float)

struct ggml_compute_params;

#define TRACE_OP(name)                                                                         \
    extern "C" void name(const ggml_compute_params *params, ggml_tensor *dst) {                  \
        static const auto next = reinterpret_cast<decltype(&name)>(dlsym(RTLD_NEXT, #name));     \
        if (!next) {                                                                           \
            std::fprintf(stderr, "cannot resolve %s\n", #name);                                  \
            std::abort();                                                                       \
        }                                                                                       \
        static std::atomic_flag seen = ATOMIC_FLAG_INIT;                                         \
        if (!seen.test_and_set(std::memory_order_relaxed)) {                                     \
            std::fprintf(stderr, "olala-cpu-op: %s\n", #name);                                    \
        }                                                                                       \
        next(params, dst);                                                                      \
    }

TRACE_OP(ggml_compute_forward_mamba3_mimo)
TRACE_OP(ggml_compute_forward_olala_moe)
