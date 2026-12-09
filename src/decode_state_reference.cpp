// Host-only implementation of the experimental recurrence ABI for graph tests.
#include "decode_state_abi.hpp"

#include <cstdio>
#include <cstring>

namespace {
struct Calls {
    unsigned long count = 0;
    ~Calls() {
        std::fprintf(stderr, "Olala recurrence ABI host reference: %lu whole-layer steps\n", count);
    }
};
}

extern "C" int olala_native_decode_state(const char *, int, std::int64_t,
    const void *, olala_xdna2::DecodeHead * heads) {
    static Calls calls;
    for (int h = 0; h < 48; ++h) {
        auto & head = heads[h];
        for (int p = 0; p < 64; ++p) {
            float dots[4]{};
            for (int d = 0; d < 128; ++d) {
                float before = 0, after = 0;
                for (int r = 0; r < 4; ++r) {
                    before += head.previous_key[r * 128 + d] * head.previous_value[r * 64 + p];
                    after += head.key[r * 128 + d] * head.value[r * 64 + p];
                }
                auto & state = head.state[p * 128 + d];
                state = head.alpha * state + head.beta * before + head.gamma * after;
                for (int r = 0; r < 4; ++r) {
                    dots[r] += state * head.query[r * 128 + d];
                }
            }
            for (int r = 0; r < 4; ++r) {
                head.output[p] += head.output_weight[r * 64 + p] * dots[r];
            }
        }
        std::memcpy(head.previous_key, head.key, sizeof(head.key));
        std::memcpy(head.previous_value, head.value, sizeof(head.value));
    }
    ++calls.count;
    return 0;
}
