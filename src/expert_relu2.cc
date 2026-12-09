#include <aie_api/aie.hpp>

extern "C" void expert_relu2(const bfloat16 *input, bfloat16 *output) {
    constexpr unsigned lanes = 32;
    static_assert(ELEMENTS % lanes == 0);
    const auto zero = aie::zeros<bfloat16, lanes>();
    for (unsigned offset = 0; offset < ELEMENTS; offset += lanes) {
        const auto positive = aie::max(aie::load_v<lanes>(input + offset), zero);
        aie::store_v(output + offset, aie::mul(positive, positive).to_vector<bfloat16>());
    }
}
