// Compact BF16-weight / FP32-output Olala projections with the native GGML matmul.
#include "ggml-cpu.h"
#include "ggml.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace {
constexpr int tokens = 128;
constexpr int width = 1536;
constexpr int max_columns = 7344;

struct Projection {
    ggml_context * context = nullptr;
    ggml_threadpool * pool = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * output = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_cplan plan{};
    std::vector<uint8_t> work;

    ~Projection() {
        if (pool) {
            ggml_threadpool_free(pool);
        }
        if (context) {
            ggml_free(context);
        }
    }
};
} // namespace

extern "C" __attribute__((visibility("default")))
Projection * olala_phase_projection_create(const uint16_t * weights, int columns, int threads, const int * cpus) {
    if (!weights || columns < 1 || columns > max_columns || threads < 1 || threads > GGML_MAX_N_THREADS || !cpus) {
        return nullptr;
    }
    try {
        auto projection = std::make_unique<Projection>();
        auto params = ggml_threadpool_params_default(threads);
        for (int i = 0; i < threads; ++i) {
            if (cpus[i] < 0 || cpus[i] >= GGML_MAX_N_THREADS || params.cpumask[cpus[i]]) {
                return nullptr;
            }
            params.cpumask[cpus[i]] = true;
        }
        params.strict_cpu = true;
        projection->pool = ggml_threadpool_new(&params);
        projection->context = ggml_init({1u << 20, nullptr, true});
        if (!projection->pool || !projection->context) {
            return nullptr;
        }
        auto * ctx = projection->context;
        auto * model = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, width, columns);
        model->data = const_cast<uint16_t *>(weights);
        projection->input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, tokens);
        projection->output = ggml_mul_mat(ctx, model, projection->input);
        projection->graph = ggml_new_graph_custom(ctx, 8, false);
        ggml_build_forward_expand(projection->graph, projection->output);
        projection->plan = ggml_graph_plan(projection->graph, threads, projection->pool);
        projection->work.resize(projection->plan.work_size);
        projection->plan.work_data = projection->work.data();
        return projection.release();
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
}

extern "C" __attribute__((visibility("default")))
int olala_phase_projection_run(Projection * projection, const float * input, float * result) {
    if (!projection || !input || !result) {
        return GGML_STATUS_FAILED;
    }
    projection->input->data = const_cast<float *>(input);
    projection->output->data = result;
    return ggml_graph_compute(projection->graph, &projection->plan);
}

extern "C" __attribute__((visibility("default")))
void olala_phase_projection_destroy(Projection * projection) {
    delete projection;
}
