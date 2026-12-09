#include <aie_api/aie.hpp>

namespace {
constexpr unsigned partial_count = 64 * 64;
constexpr unsigned lanes = 16;
}

#if defined(MAMBA_CASCADE_SEND)
extern "C" void mamba_cascade_send(const int32 *partial) {
    for (unsigned i = 0; i < partial_count; i += lanes) {
        put_mcd(static_cast<v16int32>(aie::load_v<lanes>(partial + i)));
    }
}
#elif defined(MAMBA_CASCADE_REDUCE)
extern "C" void mamba_cascade_reduce(const int32 *local, int32 *merged) {
    for (unsigned i = 0; i < partial_count; i += lanes) {
        const aie::vector<int32, lanes> remote(get_scd_v16int32());
        aie::store_v(merged + i, aie::add(aie::load_v<lanes>(local + i), remote));
    }
}
#endif
