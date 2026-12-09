// Consume a compact, row-major projection fragment on an AIE core.
#include <aie_api/aie.hpp>

namespace {
constexpr unsigned width = 128;
constexpr unsigned lanes = 32;
using FloatVector = aie::vector<float, lanes>;

static inline FloatVector widen(const bfloat16 *p) {
    return aie::accum<accfloat, lanes>(aie::load_v<lanes>(p)).to_vector<float>();
}

static inline void store(bfloat16 *out, FloatVector input, FloatVector scale) {
    aie::store_v(out, aie::mul(input, scale).to_vector<bfloat16>());
}
}

extern "C" void mamba_compact_bc(const bfloat16 *input, bfloat16 *result) {
    for (unsigned row = 0; row < MAMBA_COMPACT_ROWS; ++row) {
        const auto x0 = widen(input);
        const auto x1 = widen(input + 32);
        const auto x2 = widen(input + 64);
        const auto x3 = widen(input + 96);
        auto square = aie::mul(x0, x0);
        square = aie::mac(square, x1, x1);
        square = aie::mac(square, x2, x2);
        square = aie::mac(square, x3, x3);
        const auto scale = aie::broadcast<float, lanes>(aie::invsqrt(
            aie::reduce_add(square.to_vector<float>()) / width + MAMBA_COMPACT_EPSILON));
        store(result, x0, scale);
        store(result + 32, x1, scale);
        store(result + 64, x2, scale);
        store(result + 96, x3, scale);
        input += width;
        result += width;
    }
}

#ifdef MAMBA_COMPACT_CONTRACTION
// The replay freezes state and phase at a prompt boundary. Fold the transpose
// rotation and the learned RMS weight into each contraction vector. The bias
// goes through the same rotation, but is independent of the RMS scale.
extern "C" void mamba_contract_bc(const bfloat16 *input, const float *coefficients,
                                  bfloat16 *output) {
    auto *result = reinterpret_cast<float *>(output);
    for (unsigned row = 0; row < MAMBA_COMPACT_ROWS; ++row) {
        auto square = aie::zeros<accfloat, lanes>();
        auto dot = aie::zeros<accfloat, lanes>();
        for (unsigned i = 0; i < width; i += lanes) {
            const auto x = widen(input + i);
            square = aie::mac(square, x, x);
            dot = aie::mac(dot, x, aie::load_v<lanes>(coefficients + i));
        }
        const float mean = aie::reduce_add(square.to_vector<float>()) / width;
        result[row] = aie::reduce_add(dot.to_vector<float>()) * aie::invsqrt(mean + MAMBA_COMPACT_EPSILON)
                      + coefficients[width];
        input += width;
    }
}
#endif

#ifdef MAMBA_COMPACT_ALL_HEADS
namespace {
constexpr unsigned heads = MAMBA_COMPACT_ALL_HEADS;
constexpr unsigned stride = width + 16;

template<bool sparse>
void contract_heads(const bfloat16 *input, const float *coefficients, bfloat16 *output) {
    auto *result = reinterpret_cast<float *>(output);
    for (unsigned row = 0; row < MAMBA_COMPACT_ROWS; ++row) {
        auto square = aie::zeros<accfloat, lanes>();
        for (unsigned i = 0; i < width; i += lanes) {
            const auto x = widen(input + i);
            square = aie::mac(square, x, x);
        }
        const float mean = aie::reduce_add(square.to_vector<float>()) / width;
        const float scale = aie::invsqrt(mean + MAMBA_COMPACT_EPSILON);
        for (unsigned head = 0; head < heads; ++head) {
            const auto *selected = coefficients + head * stride;
            float dot;
            if constexpr (sparse) {
                // Inverse rotation of a single key coordinate has two terms.
                dot = static_cast<float>(input[0]) * selected[0] +
                      static_cast<float>(input[2 * lanes]) * selected[2 * lanes];
            } else {
                auto accum = aie::zeros<accfloat, lanes>();
                for (unsigned i = 0; i < width; i += lanes) {
                    accum = aie::mac(accum, widen(input + i), aie::load_v<lanes>(selected + i));
                }
                dot = aie::reduce_add(accum.to_vector<float>());
            }
            result[head] = dot * scale + selected[width];
        }
        input += width;
        result += heads;
    }
}
}

extern "C" void mamba_contract_head_keys(const bfloat16 *input, const float *coefficients, bfloat16 *output) {
    contract_heads<true>(input, coefficients, output);
}

extern "C" void mamba_contract_head_queries(const bfloat16 *input, const float *coefficients, bfloat16 *output) {
    contract_heads<false>(input, coefficients, output);
}
#endif
