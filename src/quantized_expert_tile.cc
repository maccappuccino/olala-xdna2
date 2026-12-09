#include <aie_api/aie.hpp>
#include <cstdint>

namespace {
constexpr unsigned inputs = INPUTS;
constexpr unsigned cols = 8;
constexpr unsigned group = 32;

float decode_scale(std::uint16_t bits) {
    const unsigned exponent = (bits >> 10) & 31;
    const unsigned fraction = bits & 1023;
    if (exponent == 0) {
        return fraction * 0x1p-24f;
    }
    return __builtin_bit_cast(float, ((exponent + 112) << 23) | (fraction << 13));
}
}

extern "C" void quantized_expert_tile(const int8 *activation, const int8 *packed, float *output) {
    using Matrix = aie::mmul<8, 8, 8, int8, int8>;
    const auto *scales = reinterpret_cast<const std::uint16_t *>(packed + inputs * cols);
    alignas(32) int32 partial[Matrix::size_C];
    float result[cols] = {};
    for (unsigned block = 0; block < inputs / group; ++block) {
        const unsigned offset = block * group * cols;
        Matrix sum;
        sum.mul(aie::load_v<64>(activation + offset), aie::load_v<64>(packed + offset));
        for (unsigned fragment = 1; fragment < group / 8; ++fragment) {
            const unsigned index = offset + fragment * 64;
            sum.mac(aie::load_v<64>(activation + index), aie::load_v<64>(packed + index));
        }
        aie::store_v(partial, sum.to_vector<int32>());
        for (unsigned col = 0; col < cols; ++col) {
            result[col] += partial[col] * decode_scale(scales[block * cols + col]);
        }
    }
    for (unsigned col = 0; col < cols; ++col) {
        output[col] = result[col];
    }
}
