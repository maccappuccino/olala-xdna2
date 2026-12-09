#include <aie2pintrin.h>
#include <cstdint>

namespace {
// XAIE2PGBL_CORE_MODULE_TIMER_LOW in the SDK register map.
constexpr unsigned timer_low = 0x340f8;
constexpr unsigned samples = 16;
}

#ifdef CYCLE_SAMPLE
extern "C" void mamba_cycle_sample(uint32_t *timing, unsigned phase) {
#ifdef CYCLE_TRANSPORT
    const uint32_t cycle = timing[samples - 1] + 1;
#else
    const uint32_t cycle = read_tm(timer_low);
#endif
    if (phase < samples - 2) {
        timing[phase] += cycle - timing[samples - 1];
    }
    timing[samples - 1] = cycle;
}
#endif

#ifdef CYCLE_RESET
extern "C" void mamba_cycle_reset(uint32_t *timing) {
    for (unsigned index = 0; index < samples; ++index) {
        timing[index] = 0;
    }
#ifndef CYCLE_TRANSPORT
    timing[samples - 2] = read_tm(timer_low);
#endif
    timing[samples - 1] = timing[samples - 2];
}
#endif

static void publish(const uint32_t *qk, const uint32_t *rec, float *carry) {
    // Phase and the key occupy the first 320 words. Host import/export does
    // not consume the remainder of this existing 640-word packet.
    auto *payload = reinterpret_cast<uint32_t *>(carry) + 320;
    payload[0] = 0x4f4c4331;
    for (unsigned index = 0; index < samples; ++index) {
        payload[1 + index] = qk[index];
        payload[1 + samples + index] = rec ? rec[index] : 0;
    }
}

#ifdef CYCLE_PUBLISH
extern "C" void mamba_cycle_publish(const uint32_t *qk, const uint32_t *rec, float *carry) {
    publish(qk, rec, carry);
}
#endif

#ifdef CYCLE_PUBLISH_QK
extern "C" void mamba_cycle_publish_qk(const uint32_t *qk, float *carry) {
    publish(qk, nullptr, carry);
}
#endif
