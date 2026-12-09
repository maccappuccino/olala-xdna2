#include <aie_api/aie.hpp>

#ifdef TRACE_BEGIN
extern "C" void mamba_trace_begin() {
    event0();
}
#endif

#ifdef TRACE_END
extern "C" void mamba_trace_end() {
    event1();
}
#endif
