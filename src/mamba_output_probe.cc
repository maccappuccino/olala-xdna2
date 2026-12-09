#include <aie_api/aie.hpp>

extern "C" void mamba_output_probe(bfloat16 * output, const int32 * lane) {
    constexpr unsigned chunk = 1024;
    constexpr unsigned lanes = 32;
    const auto values = aie::broadcast<bfloat16, lanes>(static_cast<bfloat16>(static_cast<float>(*lane)));
    for (unsigned i = 0; i < chunk; i += lanes) {
        aie::store_v(output + i, values);
    }
}
