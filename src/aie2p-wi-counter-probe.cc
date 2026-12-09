#include <aie_api/aie.hpp>
#include <stdint.h>

namespace {
constexpr uint32_t parity(uint32_t word) {
    return word | (uint32_t(__builtin_parity(word) ^ 1) << 31);
}
constexpr uint32_t reply_id = 10;
constexpr unsigned n_counters = 4;
constexpr uint32_t request = parity(0x31520 | ((n_counters - 1) << 20) |
                                    (1U << 22) | (reply_id << 24));

bool receive(uint32_t &value, bool expected_last) {
    for (unsigned attempt = 0; attempt < 512; ++attempt) {
        bool valid, last;
        const uint32_t candidate = get_ss_nb_uint(valid, last);
        if (valid) {
            value = candidate;
            return last == expected_last;
        }
    }
    return false;
}
}

extern "C" void wi_probe_tick() { event0(); }

extern "C" void wi_probe_capture(int16_t *out) {
    put_ms(parity(9), 0);
    put_ms(request, 1);
    uint32_t header = 0;
    bool valid = receive(header, false) && (header & 31U) == reply_id &&
                 __builtin_parity(header);
    out[0] = static_cast<int16_t>(header);
    out[1] = static_cast<int16_t>(header >> 16);
    for (unsigned i = 0; i < n_counters; ++i) {
        uint32_t count = 0;
        if (valid)
            valid = receive(count, i + 1 == n_counters);
        out[2 + 2*i] = static_cast<int16_t>(count);
        out[3 + 2*i] = static_cast<int16_t>(count >> 16);
    }
    out[10] = valid ? 0x1a2e : 0x0bad;
}
