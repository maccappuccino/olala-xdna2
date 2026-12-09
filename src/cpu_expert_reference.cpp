#include "ggml-cpu.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {
void project(ggml_type type, const std::uint8_t *weights, const float *input,
             int width, int rows, float *output, std::uint8_t *scratch) {
    const auto *traits = ggml_get_type_traits_cpu(type);
    ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float(input, scratch, width);
    const auto row_bytes = ggml_row_size(type, width);
    for (int row = 0; row < rows; ++row) {
        traits->vec_dot(width, output + row, 0, weights + row * row_bytes,
                        0, scratch, 0, 1);
    }
}
}

extern "C" void cpu_expert_reference(const std::uint8_t *up, const std::uint8_t *down,
                                    const float *input, int experts, int latent,
                                    int hidden, float *output) {
    const auto up_bytes = ggml_row_size(GGML_TYPE_Q8_0, latent) * hidden;
    const auto down_bytes = ggml_row_size(GGML_TYPE_Q6_K, hidden) * latent;
    const auto scratch_bytes = std::max(ggml_row_size(GGML_TYPE_Q8_0, latent),
                                        ggml_row_size(GGML_TYPE_Q8_K, hidden));
    std::vector<std::uint8_t> scratch(scratch_bytes);
    std::vector<float> activation(hidden);
    for (int expert = 0; expert < experts; ++expert) {
        project(GGML_TYPE_Q8_0, up + expert * up_bytes, input, latent, hidden,
                activation.data(), scratch.data());
        for (auto &value : activation) {
            const float positive = std::max(value, 0.0f);
            value = positive * positive;
        }
        project(GGML_TYPE_Q6_K, down + expert * down_bytes, activation.data(), hidden, latent,
                output + expert * latent, scratch.data());
    }
}
