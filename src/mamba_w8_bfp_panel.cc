#include <aie_api/aie.hpp>

// One FastFlowLM 128 x 64 L1 chunk, in (N8, K8, K lane, N lane)
// order. FP16-sized BF16 scales are carried once per output channel.
extern "C" void mamba_w8_bfp_panel(const int8 *__restrict packed, uint8 *__restrict output) {
    constexpr unsigned width = 64;
    constexpr unsigned depth = 128;
    constexpr unsigned block = 64;
    aie::block_vector_output_buffer_stream<bfp16ebs8, block> stream(
        reinterpret_cast<bfp16ebs8 *>(output));
#ifdef MAMBA_W8_POW2
    // A power-of-two scale is already an exact BFP block exponent. The
    // host arranges the signed codes in the native (N, K) block order.
    const auto *exponents = packed + width * depth;
    for (unsigned n = 0; n < width / 8; ++n) {
        v8int8 scale;
        __builtin_memcpy(&scale, exponents + n * 8, 8);
        for (unsigned k = 0; k < depth / 8; ++k) {
            v64bfp16ebs8 encoded;
            encoded.mantissa = aie::load_v<block>(packed + (n * (depth / 8) + k) * block);
            encoded.exponent = scale;
            stream << aie::block_vector<bfp16ebs8, block>(encoded);
        }
    }
#else
    const auto *scales = reinterpret_cast<const bfloat16 *>(packed + width * depth);
    const auto saved = aie::swap_rounding(aie::rounding_mode::conv_even);
    for (unsigned n = 0; n < width / 8; ++n) {
        const auto scale8 = aie::load_v<8>(scales + n * 8);
        const auto scale16 = aie::concat(scale8, scale8);
        const auto scale32 = aie::concat(scale16, scale16);
        const auto scale64 = aie::concat(scale32, scale32);
        for (unsigned k = 0; k < depth / 8; ++k) {
            const auto code = aie::load_v<block>(packed + (n * (depth / 8) + k) * block);
            const auto q = aie::accum<accfloat, block>(aie::to_float(code, 0)).to_vector<bfloat16>();
            const auto dq = aie::mul(q, scale64).to_vector<bfloat16>();
            const aie::accum<accfloat, block> transposed(aie::transpose(dq, 8, 8));
            stream << transposed.to_vector<bfp16ebs8>();
        }
    }
    aie::set_rounding(saved);
#endif
}
