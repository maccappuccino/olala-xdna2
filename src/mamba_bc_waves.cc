// Retain the lower half of 64 B/C vectors across two projection waves.
#include <aie_api/aie.hpp>

namespace {
constexpr unsigned width = 64;
constexpr unsigned rows = 64;
constexpr unsigned lanes = 32;

void copy(const bfloat16 *in, bfloat16 *out) {
    for (unsigned i = 0; i < rows * width; i += lanes)
        aie::store_v(out + i, aie::load_v<lanes>(in + i));
}
}

#ifdef ENABLE_FORWARD
extern "C" void mamba_bc_forward(const bfloat16 *in, bfloat16 *out) {
    copy(in, out);
}

#endif

#ifdef ENABLE_RETAIN_LOCAL
extern "C" void mamba_bc_retain_local(const bfloat16 *in, bfloat16 *low) {
    copy(in, low);
}
#endif

#ifdef ENABLE_RETAIN
extern "C" void mamba_bc_retain(const bfloat16 *in, bfloat16 *out, bfloat16 *low) {
    for (unsigned i = 0; i < rows * width; i += lanes) {
        const auto values = aie::load_v<lanes>(in + i);
        aie::store_v(low + i, values);
        aie::store_v(out + i, values);
    }
}

#endif

#ifdef ENABLE_UPPER_RMS
extern "C" void mamba_bc_upper_rms(const bfloat16 *in, bfloat16 *out, const bfloat16 *low) {
    for (unsigned row = 0; row < rows; ++row) {
        const unsigned offset = row * width;
        const auto l0 = aie::accum<accfloat, lanes>(aie::load_v<lanes>(low + offset)).to_vector<float>();
        const auto l1 = aie::accum<accfloat, lanes>(aie::load_v<lanes>(low + offset + lanes)).to_vector<float>();
        const auto h0 = aie::accum<accfloat, lanes>(aie::load_v<lanes>(in + offset)).to_vector<float>();
        const auto h1 = aie::accum<accfloat, lanes>(aie::load_v<lanes>(in + offset + lanes)).to_vector<float>();
        auto square = aie::mul(l0, l0);
        square = aie::mac(square, l1, l1);
        square = aie::mac(square, h0, h0);
        square = aie::mac(square, h1, h1);
        const float mean = aie::reduce_add(square.to_vector<float>()) / (2 * width);
        const auto scale = aie::broadcast<float, lanes>(aie::invsqrt(mean + MAMBA_BC_EPSILON));
        aie::store_v(out + offset, aie::mul(h0, scale).to_vector<bfloat16>());
        aie::store_v(out + offset + lanes, aie::mul(h1, scale).to_vector<bfloat16>());
    }
}
#endif
