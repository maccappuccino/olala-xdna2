// Produce the private V and MIMO readout panels from Olala's static projection.
#include <aie_api/aie.hpp>

namespace {
#ifndef MAMBA_BLOCK_STEPS
#define MAMBA_BLOCK_STEPS 8
#endif
constexpr unsigned width = 32, steps = MAMBA_BLOCK_STEPS, rank = 4;
constexpr unsigned key_rows = (steps + 2) * rank;
constexpr unsigned panel = rank * width;
using FloatVector = aie::vector<float, width>;

static inline FloatVector widen(const bfloat16 *data) {
    return aie::accum<accfloat, width>(aie::load_v<width>(data)).to_vector<float>();
}

static inline FloatVector multiply(FloatVector a, FloatVector b) {
    return aie::mul(a, b).to_vector<float>();
}

static inline FloatVector silu(FloatVector z) {
    // Approximate exp(-abs(z)) in FP32. The fourth-order series is evaluated
    // on [-1/8, 0] and raised to 256 by repeated squaring.
    const auto reduced_input = aie::mul(aie::min(aie::abs(z), 32.0f), -1.0f / 256).to_vector<float>();
    auto reduced = aie::add(aie::mul(reduced_input, 1.0f / 24).to_vector<float>(), 1.0f / 6);
    reduced = aie::add(multiply(reduced_input, reduced), 0.5f);
    reduced = aie::add(multiply(reduced_input, reduced), 1.0f);
    reduced = aie::add(multiply(reduced_input, reduced), 1.0f);
    for (unsigned bit = 0; bit < 8; ++bit) {
        reduced = multiply(reduced, reduced);
    }
    const auto ones = aie::broadcast<float, width>(1.0f);
    const auto numerator = aie::select(reduced, ones, aie::ge(z, 0.0f));
    const auto denominator = aie::add(ones, reduced);
    // On [1, 2] the initial reciprocal has relative error at most 1/17.
    // Three vector Newton steps bring the error to FP32 rounding.
    auto reciprocal = aie::sub(24.0f / 17, aie::mul(denominator, 8.0f / 17).to_vector<float>());
    for (unsigned step = 0; step < 3; ++step) {
        reciprocal = multiply(reciprocal, aie::sub(2.0f, multiply(denominator, reciprocal)));
    }
    return multiply(multiply(z, numerator), reciprocal);
}

static inline void store(bfloat16 *out, FloatVector values) {
    aie::store_v(out, aie::accum<accfloat, width>(values).to_vector<bfloat16>());
}
} // namespace

extern "C" void mamba_prepare_v(const bfloat16 *__restrict projection,
                                const float *__restrict coefficients,
                                bfloat16 *__restrict result) {
    const auto rounding = aie::swap_rounding(aie::rounding_mode::conv_even);
    alignas(32) bfloat16 values[key_rows * width];
    alignas(32) bfloat16 gates[rank * width];
    for (unsigned token = 0; token < steps + 1; ++token) {
        const auto x = widen(projection + token * width);
        for (unsigned r = 0; r < rank; ++r) {
            store(values + (token * rank + r) * width,
                  multiply(x, aie::load_v<width>(coefficients + r * width)));
        }
    }
    for (unsigned r = 0; r < rank; ++r) {
        aie::store_v(values + (steps + 1) * panel + r * width, aie::zeros<bfloat16, width>());
    }
    for (unsigned d = 0; d < width; d += 8) {
        for (unsigned t = 0; t < key_rows; t += 8) {
            const auto *tile = values + t * width + d;
            const auto rows = aie::concat(
                aie::load_v<8>(tile), aie::load_v<8>(tile + width),
                aie::load_v<8>(tile + 2 * width), aie::load_v<8>(tile + 3 * width),
                aie::load_v<8>(tile + 4 * width), aie::load_v<8>(tile + 5 * width),
                aie::load_v<8>(tile + 6 * width), aie::load_v<8>(tile + 7 * width));
            const auto transposed = aie::transpose(rows, 8, 8);
            auto *out = result + (d / 8 * (key_rows / 8) + t / 8) * 64;
            aie::store_v(out, transposed.extract<32>(0));
            aie::store_v(out + 32, transposed.extract<32>(1));
        }
    }
    for (unsigned token = 0; token < steps; ++token) {
        const auto z = widen(projection + (steps + 1 + token) * width);
        for (unsigned r = 0; r < rank; ++r) {
            const auto gated = silu(multiply(z, aie::load_v<width>(coefficients + panel + r * width)));
            store(gates + r * width,
                  multiply(gated, aie::load_v<width>(coefficients + 2 * panel + r * width)));
        }
        for (unsigned r = 0; r < rank; r += 2) {
            const unsigned row = token * rank + r;
            for (unsigned d = 0; d < width; d += 16) {
                const auto upper = aie::load_v<16>(gates + r * width + d);
                const auto lower = aie::load_v<16>(gates + (r + 1) * width + d);
                auto *out = result + key_rows * width + (row / 8 * (width / 8) + d / 8) * 64 + row % 8 * 8;
                aie::store_v(out, aie::concat(upper.extract<8>(0), lower.extract<8>(0)));
                aie::store_v(out + 64, aie::concat(upper.extract<8>(1), lower.extract<8>(1)));
            }
        }
    }
    aie::set_rounding(rounding);
}
