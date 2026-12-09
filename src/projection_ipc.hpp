#pragma once
#include <type_traits>

#include "ggml.h"
#include "decode_state_abi.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <limits>
#include <sys/socket.h>

namespace olala_xdna2 {

inline int decode_layers() {
    const char * value = std::getenv("OLALA_XDNA2_DECODE_LAYERS");
    if (!value) {
        return 0;
    }
    char * end = nullptr;
    const long layers = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || layers < 1 || layers > 36) {
        GGML_ABORT("OLALA_XDNA2_DECODE_LAYERS must be between 1 and 36");
    }
    return static_cast<int>(layers);
}

inline void decode_state(int layer, std::int64_t position, const void * identity, DecodeHead * heads) {
    static const char * directory = std::getenv("OLALA_XDNA2_DECODE_PROGRAMS");
    static const auto run = [] {
        const char * path = std::getenv("OLALA_XDNA2_NATIVE_LIBRARY");
        if (!path || !directory) {
            GGML_ABORT("set the native HRX plugin and decode-program paths");
        }
        void * handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            GGML_ABORT("loading native HRX plugin: %s", dlerror());
        }
        auto function = reinterpret_cast<DecodeStep>(dlsym(handle, "olala_native_decode_state"));
        if (!function) {
            GGML_ABORT("loading native HRX recurrence entry point: %s", dlerror());
        }
        return function;
    }();
    if (run(directory, layer, position, identity, heads)) {
        GGML_ABORT("native XDNA 2 recurrence failed");
    }
}

inline int native_layers() {
    const char * value = std::getenv("OLALA_XDNA2_NATIVE_LAYERS");
    if (!value) {
        return 0;
    }
    char * end = nullptr;
    const long layers = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || layers < 1 || layers > 36) {
        GGML_ABORT("OLALA_XDNA2_NATIVE_LAYERS must be between 1 and 36");
    }
    return static_cast<int>(layers);
}

template <typename Destination>
inline void native_project_typed(ggml_tensor * dst, int thread, int, void * layer) {
    if (thread != 0) {
        return;
    }
    using Function = int (*)(const char *, const ggml_tensor *, const ggml_tensor *,
                             const float *, Destination *, size_t, size_t);
    static const char * directory = std::getenv("OLALA_XDNA2_NATIVE_PROGRAMS");
    static const auto project = [] {
        const char * path = std::getenv("OLALA_XDNA2_NATIVE_LIBRARY");
        if (!path || !directory) {
            GGML_ABORT("set the native HRX plugin and program paths");
        }
        void * handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            GGML_ABORT("loading native HRX plugin: %s", dlerror());
        }
        auto function = reinterpret_cast<Function>(dlsym(handle, std::is_same_v<Destination, float> ? "olala_native_project_v2" : "olala_native_project_bf16"));
        if (!function) {
            GGML_ABORT("loading native HRX entry point: %s", dlerror());
        }
        return function;
    }();
    if (project(directory, dst->src[1], dst->src[2],
                static_cast<const float *>(dst->src[0]->data), static_cast<Destination *>(dst->data),
                ggml_nrows(dst), reinterpret_cast<std::uintptr_t>(layer))) {
        GGML_ABORT("native XDNA 2 projection failed");
    }
}

inline bool mamba_bf16_row_major() {
    return std::getenv("OLALA_XDNA2_EXPERIMENTAL_MAMBA_ROW_MAJOR") != nullptr;
}

inline ggml_tensor * mamba_joint(ggml_context * ctx, ggml_tensor * first, ggml_tensor * second,
                                ggml_tensor * activation, int layer, bool bf16_boundary = false) {
    const auto tokens = ggml_nrows(activation);
    const bool packed_short = tokens == 64 && std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_SHORT128")
        && std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16_M256");
    const bool supported = std::getenv("OLALA_XDNA2_NATIVE_ADAPTIVE")
        ? packed_short || (tokens >= 96 && tokens <= 512)
        : tokens == 128 || tokens == 512 ||
            (tokens == 256 && (std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_M256") ||
                               std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16_M256")));
    const bool q8 = first->type == GGML_TYPE_Q8_0 && second->type == GGML_TYPE_Q8_0;
    const bool bf16 = first->type == GGML_TYPE_BF16 && second->type == GGML_TYPE_BF16 &&
        std::getenv("OLALA_XDNA2_NATIVE_BF16");
    const int packed_tokens = std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_M256") ? 256 : 512;
    const bool packed_shape = packed_short ||
        (tokens == packed_tokens && std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16")) ||
        ((tokens == 256 || (tokens == 128 && (std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_PAD128") ||
                                             std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_EXACT128")))) &&
            std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_BFP16_M256"));
    const bool packed_static_q8 = packed_shape && first->type == GGML_TYPE_Q8_0 &&
        second->type == GGML_TYPE_BF16 && std::getenv("OLALA_XDNA2_NATIVE_BF16") &&
        std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_STATIC_Q8");
    if (!std::getenv("OLALA_XDNA2_NATIVE_MAMBA_FUSED") || layer >= native_layers() ||
        !supported || activation->ne[0] != 1536 ||
        activation->type != GGML_TYPE_F32 || !ggml_is_contiguous(activation) ||
        (!q8 && !bf16 && !packed_static_q8) ||
        first->ne[0] != 1536 || second->ne[0] != 1536 ||
        first->ne[1] != 6288 || second->ne[1] != 1056 ||
        !ggml_is_contiguous(first) || !ggml_is_contiguous(second)) {
        return nullptr;
    }
    if (packed_short && !bf16 && !packed_static_q8) {
        return nullptr;
    }
    ggml_tensor * inputs[] = { activation, first, second };
    const bool packed_output = bf16_boundary && (bf16 || packed_static_q8) && packed_shape;
    const int64_t width = packed_output && mamba_bf16_row_major() ? 7680 : 7344;
    return ggml_custom_4d(ctx, packed_output ? GGML_TYPE_BF16 : GGML_TYPE_F32, width, tokens,
                          1, 1, inputs, 3,
                          packed_output ? native_project_typed<void> : native_project_typed<float>, 1,
                          reinterpret_cast<void *>(static_cast<std::uintptr_t>(layer)));
}

inline ggml_tensor * native_node(ggml_context * ctx, ggml_tensor * weights,
                                 ggml_tensor * activation, int layer) {
    ggml_tensor * inputs[] = { activation, weights };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, weights->ne[1], activation->ne[1],
                          activation->ne[2], activation->ne[3], inputs, 2, native_project_typed<float>, 1,
                          reinterpret_cast<void *>(static_cast<std::uintptr_t>(layer)));
}

inline ggml_tensor * mamba_projection(ggml_context * ctx, ggml_tensor * weights,
                                      ggml_tensor * activation, int layer) {
    const auto tokens = ggml_nrows(activation);
    if (std::getenv("OLALA_XDNA2_NATIVE_MAMBA") && layer < native_layers() &&
        (tokens == 128 || tokens == 512) &&
        weights->type == GGML_TYPE_Q8_0 && weights->ne[0] == 1536 &&
        (weights->ne[1] == 6288 || weights->ne[1] == 1056) &&
        activation->type == GGML_TYPE_F32 && activation->ne[0] == 1536 &&
        ggml_is_contiguous(weights) && ggml_is_contiguous(activation)) {
        return native_node(ctx, weights, activation, layer);
    }
    return ggml_mul_mat(ctx, weights, activation);
}

inline ggml_tensor * mamba_output(ggml_context * ctx, ggml_tensor * weights,
                                 ggml_tensor * activation, int layer) {
    if (std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_MAMBA_OUT") &&
        std::getenv("OLALA_XDNA2_NATIVE_BF16") && layer < native_layers() &&
        ggml_nrows(activation) == 128 && activation->ne[0] == 3072 &&
        activation->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_BF16 &&
        weights->ne[0] == 3072 && weights->ne[1] == 1536 &&
        ggml_is_contiguous(activation) && ggml_is_contiguous(weights)) {
        return native_node(ctx, weights, activation, layer);
    }
    return ggml_mul_mat(ctx, weights, activation);
}

inline void shared_expert(ggml_tensor * dst, int thread, int, void * layer) {
    if (thread) {
        return;
    }
    using Function = int (*)(const char *, const float *, float *, size_t);
    static const char * directory = std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_SHARED_EXPERT");
    static const auto run = [] {
        const char * path = std::getenv("OLALA_XDNA2_NATIVE_LIBRARY");
        void * handle = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : nullptr;
        if (!handle) {
            GGML_ABORT("loading FastFlowLM shared expert plugin");
        }
        auto function = reinterpret_cast<Function>(dlsym(handle, "olala_native_shared_expert"));
        if (!function) {
            GGML_ABORT("loading FastFlowLM shared expert entry point: %s", dlerror());
        }
        return function;
    }();
    const bool submit = dst->src[1] == nullptr;
    const auto * activation = submit ? static_cast<const float *>(dst->src[0]->data) : nullptr;
    auto * destination = submit ? nullptr : static_cast<float *>(dst->data);
    if (run(directory, activation, destination, reinterpret_cast<std::uintptr_t>(layer))) {
        GGML_ABORT("FastFlowLM shared expert failed");
    }
}

inline ggml_tensor * submit_shared_expert(ggml_context * ctx, ggml_tensor * activation,
                                        const ggml_tensor * up, const ggml_tensor * down, int layer) {
    if (!std::getenv("OLALA_XDNA2_EXPERIMENTAL_FLM_SHARED_EXPERT") ||
        activation->type != GGML_TYPE_F32 || activation->ne[0] != 1536 ||
        ggml_nrows(activation) != 128 || !ggml_is_contiguous(activation) ||
        up->type != GGML_TYPE_BF16 || down->type != GGML_TYPE_BF16 ||
        up->ne[0] != 1536 || up->ne[1] != 1536 || down->ne[0] != 1536 || down->ne[1] != 1536) {
        return nullptr;
    }
    ggml_tensor * inputs[] = { activation };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1, inputs, 1, shared_expert, 1,
                          reinterpret_cast<void *>(static_cast<std::uintptr_t>(layer)));
}

inline ggml_tensor * collect_shared_expert(ggml_context * ctx, ggml_tensor * submitted, ggml_tensor * routed) {
    ggml_tensor * inputs[] = { submitted, routed };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 1536, 128, 1, 1, inputs, 2, shared_expert, 1, nullptr);
}

inline int projection_fd() {
    const char * value = std::getenv("OLALA_XDNA2_PROJECTION_V2_FD");
    if (!value) {
        return -1;
    }
    char * end = nullptr;
    const long fd = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || fd < 3 || fd > std::numeric_limits<int>::max()) {
        GGML_ABORT("invalid OLALA_XDNA2_PROJECTION_V2_FD");
    }
    return static_cast<int>(fd);
}

inline void transfer(int fd, void * data, size_t remaining, bool send_data) {
    auto * bytes = static_cast<char *>(data);
    while (remaining > 0) {
        const auto count = send_data ? ::send(fd, bytes, remaining, MSG_NOSIGNAL)
                                     : ::recv(fd, bytes, remaining, 0);
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count <= 0) {
            GGML_ABORT("Olala XDNA2 projection transport failed");
        }
        bytes += count;
        remaining -= count;
    }
}

inline void project(ggml_tensor * dst, int thread, int, void *) {
    // The CPU backend calls custom operations from every graph worker.
    if (thread != 0) {
        return;
    }
    const int fd = projection_fd();
    auto tokens = static_cast<std::uint32_t>(ggml_nrows(dst));
    transfer(fd, &tokens, sizeof(tokens), true);
    transfer(fd, dst->src[0]->data, tokens * 384 * sizeof(float), true);
    transfer(fd, dst->data, tokens * 1536 * sizeof(float), false);
}

inline ggml_tensor * latent_up(ggml_context * ctx, ggml_tensor * weights,
                              ggml_tensor * activation, int layer) {
    const auto tokens = ggml_nrows(activation);
    const bool prefill = std::getenv("OLALA_XDNA2_PREFILL_ONLY") != nullptr;
    const bool supported = prefill ? tokens == 128 || tokens == 512 : tokens == 1;
    if (supported && weights->type == GGML_TYPE_BF16 &&
        weights->ne[0] == 384 && weights->ne[1] == 1536 &&
        activation->type == GGML_TYPE_F32 && activation->ne[0] == 384 &&
        ggml_is_contiguous(activation)) {
        const bool mamba = std::getenv("OLALA_XDNA2_NATIVE_MAMBA") ||
                           std::getenv("OLALA_XDNA2_NATIVE_MAMBA_FUSED");
        const bool extra_prefill = prefill && std::getenv("OLALA_XDNA2_NATIVE_LATENT_PREFILL");
        if (layer < native_layers() && (!mamba || extra_prefill) &&
            ggml_is_contiguous(weights)) {
            return native_node(ctx, weights, activation, layer);
        }
        if (layer == 0 && projection_fd() >= 0) {
            ggml_tensor * inputs[] = { activation };
            return ggml_custom_4d(ctx, GGML_TYPE_F32, 1536, activation->ne[1],
                                  activation->ne[2], activation->ne[3], inputs, 1, project, 1, nullptr);
        }
    }
    return ggml_mul_mat(ctx, weights, activation);
}

} // namespace olala_xdna2
