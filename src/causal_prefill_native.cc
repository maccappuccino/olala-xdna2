#ifdef OLALA_MODEL_SOURCE
// Historical control using the Olala custom op and two compact projection arrays.
#include OLALA_MODEL_SOURCE
#include "ggml-cpu.h"

#include <array>

namespace {
constexpr int heads = 48;
constexpr int rank = 4;
constexpr int keys = 128;
constexpr int values = 64;
constexpr int tokens = 128;
constexpr int dynamic_width = 1056;
constexpr int static_width = heads * (2 * values + 3);
constexpr int projection_stride = 7680;
constexpr int state_width = heads * (keys * values + rank * (keys + values) + keys / 4);

struct Replay {
    ggml_context * context = nullptr;
    ggml_threadpool * pool = nullptr;
    olala_packed_weights weights{};
    olala_m_kernel_userdata config{};
    std::array<ggml_tensor *, 4> inputs{};
    ggml_tensor * output = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_cplan plan{};
    std::vector<uint8_t> work;
    std::vector<uint16_t> dynamic = std::vector<uint16_t>(tokens * dynamic_width);
    std::vector<uint16_t> statics = std::vector<uint16_t>(tokens * static_width);

    ~Replay() {
        if (pool) ggml_threadpool_free(pool);
        if (context) ggml_free(context);
    }
};
}

extern "C" __attribute__((visibility("default")))
Replay * causal_mamba_create(const float * bias, const float * mxz, const float * mimo_o,
                            const float * norms, const float * misc, float epsilon, int threads,
                            const int * cpus) {
    if (threads < 1 || threads > heads || olala_state_mode() != OLALA_STATE_F32) {
        return nullptr;
    }
    auto replay = std::make_unique<Replay>();
    auto params = ggml_threadpool_params_default(threads);
    for (int i = 0; i < threads; ++i) {
        if (cpus[i] < 0 || cpus[i] >= GGML_MAX_N_THREADS) return nullptr;
        params.cpumask[cpus[i]] = true;
    }
    params.strict_cpu = true;
    replay->pool = ggml_threadpool_new(&params);
    replay->context = ggml_init({ggml_graph_overhead() + 8 * ggml_tensor_overhead(), nullptr, true});
    if (!replay->context || !replay->pool) return nullptr;

    replay->weights = {{}, bias, mxz, mimo_o, norms, misc};
    replay->config = {1, epsilon, keys, values, rank, heads, &replay->weights, nullptr};
    auto * ctx = replay->context;
    replay->inputs = {
        ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, dynamic_width, tokens),
        ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, static_width, tokens),
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state_width, 1),
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state_width, 1),
    };
    replay->inputs[0]->data = replay->dynamic.data();
    replay->inputs[1]->data = replay->statics.data();
    replay->output = ggml_custom_4d(ctx, GGML_TYPE_F32, values, heads, tokens, 1,
                                    replay->inputs.data(), replay->inputs.size(),
                                    olala_mamba3_mimo_kernel, GGML_N_TASKS_MAX, &replay->config);
    replay->graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(replay->graph, replay->output);
    replay->plan = ggml_graph_plan(replay->graph, threads, replay->pool);
    replay->work.resize(replay->plan.work_size);
    replay->plan.work_data = replay->work.data();
    return replay.release();
}

extern "C" __attribute__((visibility("default")))
int causal_mamba_run(Replay * replay, const uint16_t * projection, const float * previous,
                     float * next, float * result) {
    for (int token = 0; token < tokens; ++token) {
        const auto * row = projection + token * projection_stride;
        std::copy_n(row, static_width, replay->statics.data() + token * static_width);
        std::copy_n(row + static_width, dynamic_width, replay->dynamic.data() + token * dynamic_width);
    }
    replay->inputs[2]->data = const_cast<float *>(previous);
    replay->inputs[3]->data = next;
    replay->output->data = result;
    return ggml_graph_compute(replay->graph, &replay->plan);
}

extern "C" __attribute__((visibility("default")))
void causal_mamba_destroy(Replay * replay) {
    delete replay;
}

extern "C" __attribute__((visibility("default")))
void causal_mamba_prepare(const float * input, ggml_bf16_t * output, int elements) {
    ggml_fp32_to_bf16_row(input, output, elements);
}
#else
// Diagnostic bridge to the checkout's existing GGML Olala Mamba op.
#include "ggml-cpu.h"
#include "ggml.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace {
constexpr int heads = 48;
constexpr int rank = 4;
constexpr int keys = 128;
constexpr int values = 64;
constexpr int tokens = 128;
constexpr int dynamic_width = 1056;
constexpr int static_width = heads * (2 * values + 3);
constexpr int projection_stride = 7680;
constexpr int state_width = heads * (keys * values + rank * (keys + values) + keys / 4);

struct Replay {
    ggml_context * context = nullptr;
    ggml_threadpool * pool = nullptr;
    ggml_tensor * projection = nullptr;
    ggml_tensor * dynamic = nullptr;
    ggml_tensor * statics = nullptr;
    ggml_tensor * previous = nullptr;
    ggml_tensor * next = nullptr;
    ggml_tensor * output = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_cplan plan{};
    int32_t sequence_id = 0;
    std::vector<uint8_t> work;
    std::vector<uint16_t> scratch = std::vector<uint16_t>(tokens * projection_stride);

    ~Replay() {
        if (pool) ggml_threadpool_free(pool);
        if (context) ggml_free(context);
    }
};

int run(Replay * replay, const uint16_t * projection, const float * previous,
        float * next, float * result) {
    // These tensors are created without an allocator and point to caller-owned storage.
    // The producer has already invalidated C and keeps this slot alive until compute returns.
    auto * data = const_cast<uint16_t *>(projection);
    replay->projection->data = data;
    replay->statics->data = data;
    replay->dynamic->data = data + static_width;
    replay->previous->data = const_cast<float *>(previous);
    replay->next->data = next;
    replay->output->data = result;
    return ggml_graph_compute(replay->graph, &replay->plan);
}
} // namespace

extern "C" __attribute__((visibility("default")))
Replay * causal_mamba_create(const float * bias, const float * mxz, const float * mimo_o,
                            const float * norms, const float * misc, float epsilon, int threads,
                            const int * cpus) {
    if (threads < 1 || threads > heads) {
        return nullptr;
    }
    auto replay = std::make_unique<Replay>();
    auto params = ggml_threadpool_params_default(threads);
    for (int i = 0; i < threads; ++i) {
        if (cpus[i] < 0 || cpus[i] >= GGML_MAX_N_THREADS) return nullptr;
        params.cpumask[cpus[i]] = true;
    }
    params.strict_cpu = true;
    replay->pool = ggml_threadpool_new(&params);
    replay->context = ggml_init({ggml_graph_overhead() + 12 * ggml_tensor_overhead(), nullptr, true});
    if (!replay->context || !replay->pool) return nullptr;

    auto * ctx = replay->context;
    replay->projection = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, projection_stride, tokens);
    const auto stride = replay->projection->nb[1];
    replay->statics = ggml_view_2d(ctx, replay->projection, static_width, tokens, stride, 0);
    replay->dynamic = ggml_view_2d(ctx, replay->projection, dynamic_width, tokens, stride,
                                   static_width * ggml_type_size(GGML_TYPE_BF16));

    auto * bc_bias = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, keys, 2 * rank, heads);
    auto * xz_weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, values, 2 * rank, heads);
    auto * output_weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, values, rank, heads);
    auto * bc_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, keys, 2);
    auto * dt_and_skip = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, heads, 2);
    bc_bias->data = const_cast<float *>(bias);
    xz_weights->data = const_cast<float *>(mxz);
    output_weights->data = const_cast<float *>(mimo_o);
    bc_norm->data = const_cast<float *>(norms);
    dt_and_skip->data = const_cast<float *>(misc);

    replay->previous = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state_width, 1);
    replay->next = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state_width, 1);
    auto * sequence_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    sequence_ids->data = &replay->sequence_id;
    replay->output = ggml_mamba3_mimo_inplace(ctx, replay->dynamic, replay->statics,
        bc_bias, xz_weights, output_weights, bc_norm, dt_and_skip,
        replay->previous, sequence_ids, replay->next, epsilon, 1e-4f);
    replay->graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(replay->graph, replay->output);
    replay->plan = ggml_graph_plan(replay->graph, threads, replay->pool);
    replay->work.resize(replay->plan.work_size);
    replay->plan.work_data = replay->work.data();
    return replay.release();
}

extern "C" __attribute__((visibility("default")))
int causal_mamba_run(Replay * replay, const uint16_t * projection, const float * previous,
                     float * next, float * result) {
    std::memcpy(replay->scratch.data(), projection, replay->scratch.size() * sizeof(uint16_t));
    return run(replay, replay->scratch.data(), previous, next, result);
}

extern "C" __attribute__((visibility("default")))
int causal_mamba_run_view(Replay * replay, const uint16_t * projection, const float * previous,
                          float * next, float * result) {
    return run(replay, projection, previous, next, result);
}

extern "C" __attribute__((visibility("default")))
void causal_mamba_destroy(Replay * replay) {
    delete replay;
}

extern "C" __attribute__((visibility("default")))
void causal_mamba_prepare(const float * input, ggml_bf16_t * output, int elements) {
    ggml_fp32_to_bf16_row(input, output, elements);
}
#endif
