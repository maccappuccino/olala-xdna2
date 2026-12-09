// Isolated Olala M128 mixer using the native GGML graph from the local CPU build.
// The input is the captured FP32 mixer input. The output precedes the geodesic residual.
#include "ggml-cpu.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace {
constexpr int tokens = 128;
constexpr int width = 1536;
constexpr int heads = 48;
constexpr int rank = 4;
constexpr int keys = 128;
constexpr int values = 64;
constexpr int fragment = values / 2;
constexpr int inner = heads * values;
constexpr int statics = heads * (2 * values + 3);
constexpr int dynamics = 2 * rank * keys + keys / 4;
constexpr int state_width = heads * (keys * values + rank * (keys + values) + keys / 4);
constexpr int steps = 8;
constexpr int packets = tokens / steps + keys / steps;
constexpr int packet_size = steps * fragment;

struct Layer {
    ggml_context * context = nullptr;
    ggml_threadpool * pool = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * prev = nullptr;
    ggml_tensor * next = nullptr;
    ggml_tensor * output = nullptr;
    ggml_tensor * output_input = nullptr;
    ggml_tensor * output_only = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_cgraph * epilogue = nullptr;
    ggml_cplan plan{};
    ggml_cplan epilogue_plan{};
    std::vector<uint8_t> work;
    std::vector<uint8_t> epilogue_work;
    int32_t sequence_id = 0;

    ~Layer() {
        if (pool) {
            ggml_threadpool_free(pool);
        }
        if (context) {
            ggml_free(context);
        }
    }
};

// Model coefficients and run inputs have storage outside the reusable graph arena.
ggml_tensor * external(ggml_context * context, ggml_type type, int64_t columns, int64_t rows,
                       int64_t batches, const void * address = nullptr) {
    ggml_set_no_alloc(context, true);
    auto * tensor = ggml_new_tensor_3d(context, type, columns, rows, batches);
    ggml_set_no_alloc(context, false);
    tensor->data = const_cast<void *>(address);
    return tensor;
}

// Match GGML's scalar BF16 boundary, including signed zeros and NaN quieting.
// Keeping the conversion here allows SIMD inlining for each contiguous V32 fragment.
uint16_t bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return uint16_t((bits >> 16) | 64u);
    }
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
} // namespace

extern "C" __attribute__((visibility("default")))
Layer * olala_mamba_layer_create(const uint16_t * w_static, const uint16_t * w_dynamic,
    const uint16_t * w_out, const float * bias, const float * mxz, const float * mimo_o,
    const float * norms, const float * misc, float epsilon, int threads, const int * cpus) {
    if (!w_static || !w_dynamic || !w_out || !bias || !mxz || !mimo_o || !norms || !misc ||
        !std::isfinite(epsilon) || epsilon <= 0.0f || threads < 1 || threads > heads || !cpus) {
        return nullptr;
    }
    try {
        auto layer = std::make_unique<Layer>();
        auto params = ggml_threadpool_params_default(threads);
        for (int i = 0; i < threads; ++i) {
            if (cpus[i] < 0 || cpus[i] >= GGML_MAX_N_THREADS || params.cpumask[cpus[i]]) {
                return nullptr;
            }
            params.cpumask[cpus[i]] = true;
        }
        params.strict_cpu = true;
        layer->pool = ggml_threadpool_new(&params);
        layer->context = ggml_init({16u << 20, nullptr, false});
        if (!layer->pool || !layer->context) {
            return nullptr;
        }

        auto * ctx = layer->context;
        auto * w_s = external(ctx, GGML_TYPE_BF16, width, statics, 1, w_static);
        auto * w_d = external(ctx, GGML_TYPE_BF16, width, dynamics, 1, w_dynamic);
        auto * w_o = external(ctx, GGML_TYPE_BF16, inner, width, 1, w_out);
        auto * c_bias = external(ctx, GGML_TYPE_F32, keys, 2 * rank, heads, bias);
        auto * c_mxz = external(ctx, GGML_TYPE_F32, values, 2 * rank, heads, mxz);
        auto * c_o = external(ctx, GGML_TYPE_F32, values, rank, heads, mimo_o);
        auto * c_norms = external(ctx, GGML_TYPE_F32, keys, 2, 1, norms);
        auto * c_misc = external(ctx, GGML_TYPE_F32, heads, 2, 1, misc);
        auto * sequence_ids = external(ctx, GGML_TYPE_I32, 1, 1, 1, &layer->sequence_id);
        layer->input = external(ctx, GGML_TYPE_F32, width, tokens, 1);
        layer->prev = external(ctx, GGML_TYPE_F32, state_width, 1, 1);
        layer->next = external(ctx, GGML_TYPE_F32, state_width, 1, 1);

        auto * p_static = ggml_mul_mat(ctx, w_s, layer->input);
        auto * p_dynamic = ggml_mul_mat(ctx, w_d, layer->input);
        auto * readout = ggml_mamba3_mimo_inplace(ctx, p_dynamic, p_static, c_bias, c_mxz,
            c_o, c_norms, c_misc, layer->prev, sequence_ids, layer->next, epsilon, 1e-4f);
        layer->output = ggml_mul_mat(ctx, w_o, ggml_reshape_2d(ctx, readout, inner, tokens));
        layer->graph = ggml_new_graph_custom(ctx, 32, false);
        ggml_build_forward_expand(layer->graph, layer->output);
        layer->plan = ggml_graph_plan(layer->graph, threads, layer->pool);
        layer->work.resize(layer->plan.work_size);
        layer->plan.work_data = layer->work.data();

        layer->output_input = external(ctx, GGML_TYPE_F32, inner, tokens, 1);
        layer->output_only = ggml_mul_mat(ctx, w_o, layer->output_input);
        layer->epilogue = ggml_new_graph_custom(ctx, 16, false);
        ggml_build_forward_expand(layer->epilogue, layer->output_only);
        layer->epilogue_plan = ggml_graph_plan(layer->epilogue, threads, layer->pool);
        layer->epilogue_work.resize(layer->epilogue_plan.work_size);
        layer->epilogue_plan.work_data = layer->epilogue_work.data();
        return layer.release();
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
}

extern "C" __attribute__((visibility("default")))
int olala_mamba_layer_run(Layer * layer, const float * input, const float * previous,
                          float * next, float * result) {
    if (!layer || !input || !previous || !next || !result) {
        return GGML_STATUS_FAILED;
    }
    layer->input->data = const_cast<float *>(input);
    // The native in-place GGML op also supports a cache row as both arguments.
    layer->prev->data = const_cast<float *>(previous);
    layer->next->data = next;
    layer->output->data = result;
    return ggml_graph_compute(layer->graph, &layer->plan);
}

extern "C" __attribute__((visibility("default")))
int olala_mamba_layer_output(Layer * layer, const float * readout, float * result) {
    if (!layer || !readout || !result) {
        return GGML_STATUS_FAILED;
    }
    layer->output_input->data = const_cast<float *>(readout);
    layer->output_only->data = result;
    return ggml_graph_compute(layer->epilogue, &layer->epilogue_plan);
}

extern "C" __attribute__((visibility("default")))
void olala_mamba_layer_destroy(Layer * layer) {
    delete layer;
}

extern "C" __attribute__((visibility("default")))
void olala_mamba_layer_bf16(const float * input, uint16_t * output, int elements) {
    for (int i = 0; i < elements; ++i) {
        output[i] = bf16(input[i]);
    }
}

extern "C" __attribute__((visibility("default")))
void olala_mamba_layer_f32(const uint16_t * input, float * output, int elements) {
    for (int i = 0; i < elements; ++i) {
        const uint32_t bits = uint32_t(input[i]) << 16;
        std::memcpy(output + i, &bits, sizeof(bits));
    }
}

extern "C" __attribute__((visibility("default")))
int olala_mamba_layer_pack_readout(const float * packed, uint16_t * output,
                                   int head_offset, int group_heads) {
    if (!packed || !output || head_offset < 0 || group_heads < 1 || group_heads > heads ||
        head_offset > heads - group_heads) {
        return GGML_STATUS_FAILED;
    }
    for (int token = 0; token < tokens; ++token) {
        auto * token_row = output + token * inner + head_offset * values;
        const int offset = (token / steps) * packet_size + (token % steps) * fragment;
        for (int head = 0; head < group_heads; ++head) {
            const auto * left = packed + head * 2 * packets * packet_size + offset;
            const auto * right = left + packets * packet_size;
            auto * destination = token_row + head * values;
            for (int channel = 0; channel < fragment; ++channel) {
                destination[channel] = bf16(left[channel]);
                destination[channel + fragment] = bf16(right[channel]);
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

extern "C" __attribute__((visibility("default")))
int olala_mamba_layer_pack_readout_f32(const float * packed, float * output,
                                      int head_offset, int group_heads) {
    if (!packed || !output || head_offset < 0 || group_heads < 1 || group_heads > heads ||
        head_offset > heads - group_heads) {
        return GGML_STATUS_FAILED;
    }
    for (int token = 0; token < tokens; ++token) {
        auto * token_row = output + token * inner + head_offset * values;
        const int offset = (token / steps) * packet_size + (token % steps) * fragment;
        for (int head = 0; head < group_heads; ++head) {
            const auto * left = packed + head * 2 * packets * packet_size + offset;
            const auto * right = left + packets * packet_size;
            auto * destination = token_row + head * values;
            std::memcpy(destination, left, fragment * sizeof(float));
            std::memcpy(destination + fragment, right, fragment * sizeof(float));
        }
    }
    return GGML_STATUS_SUCCESS;
}
