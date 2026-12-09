#include <aie_api/aie.hpp>
#include <stdint.h>

extern "C" void emit_events(const int32_t *request, int32_t *result) {
    const int32_t n = request[0];
    for (int32_t i = 0; i < n; ++i) {
        event0();
    }
    result[0] = n ^ 0x3c5a54f1;
    result[1] = request[1];
    result[2] = request[2];
    result[3] = request[3];
}
