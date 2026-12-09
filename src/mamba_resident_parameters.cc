// Experimental resident parameter packet copy for Mamba B/C and phase data.
#include <aie_api/aie.hpp>

#ifdef ENABLE_COPY_PARAMETERS
extern "C" void mamba_copy_parameters(const float *__restrict packet,
                                         float *__restrict local, unsigned slot) {
    auto *destination = local + slot * 640;
    for (unsigned i = 0; i < 640; i += 32)
        aie::store_v(destination + i, aie::load_v<32>(packet + i));
}
#endif

#ifdef ENABLE_WAIT_START
extern "C" void mamba_wait_start() {
    event0();
}
#endif

#ifdef ENABLE_WAIT_STOP
extern "C" void mamba_wait_stop() {
    event1();
}
#endif
