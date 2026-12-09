#include <aie_api/aie.hpp>

namespace {
constexpr unsigned reduction = 1536;

#ifdef PACKED_INT4
using Weight = int4;
constexpr unsigned rows = 4;
constexpr unsigned inner = 16;
constexpr unsigned columns = 16;
constexpr unsigned weights_per_byte = 2;
#else
using Weight = int8;
constexpr unsigned rows = 8;
constexpr unsigned inner = 8;
constexpr unsigned columns = 8;
constexpr unsigned weights_per_byte = 1;
#endif
}

extern "C" void quantized_mmul_tile(const int8 * activation, const Weight * weight, int32 * output) {
    using Matrix = aie::mmul<rows, inner, columns, int8, Weight>;
    constexpr unsigned activation_elements = rows * inner;
    constexpr unsigned weight_elements = inner * columns;
    // Peano's int4 pointers advance in bytes, with two weights per byte.
    constexpr unsigned weight_stride = weight_elements / weights_per_byte;
    Matrix sum;
    sum.mul(aie::load_v<activation_elements>(activation), aie::load_v<weight_elements>(weight));
    for (unsigned block = 1; block < reduction / inner; ++block) {
        sum.mac(aie::load_v<activation_elements>(activation + block * activation_elements),
                aie::load_v<weight_elements>(weight + block * weight_stride));
    }
    aie::store_v(output, sum.to_vector<int32>());
}
