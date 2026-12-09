"""Read-only AMD XDNA context observations for the Olala Wo diagnostic."""

import ctypes
import errno
import fcntl
import os
import struct
from time import perf_counter_ns


# Linux UAPI amdxdna_accel.h. GET_ARRAY is DRM_COMMAND_BASE + 10, and
# HW_CONTEXT_ALL (0) returns the currently allocated contexts.
GET_ARRAY = struct.Struct("=IIIIQ")
CONTEXT = struct.Struct("=IIIIq8Q14I")
IOCTL_GET_ARRAY = 3 << 30 | GET_ARRAY.size << 16 | ord("d") << 8 | 0x4A
FIELDS = (
    "context_id", "start_col", "num_col", "hwctx_id", "pid",
    "command_submissions", "command_completions", "migrations", "preemptions",
    "errors", "priority", "heap_usage", "suspensions", "state",
)


class ContextObserver:
    def __init__(self):
        self.fd = os.open("/dev/accel/accel0", os.O_RDONLY | os.O_CLOEXEC)
        self.pid = os.getpid()

    def close(self):
        os.close(self.fd)

    def read(self):
        capacity = 128
        storage = ctypes.create_string_buffer(capacity * CONTEXT.size)
        request = bytearray(GET_ARRAY.pack(0, CONTEXT.size, capacity, 0, ctypes.addressof(storage)))
        started = perf_counter_ns()
        try:
            fcntl.ioctl(self.fd, IOCTL_GET_ARRAY, request, True)
        except OSError as error:
            if error.errno == errno.ENOENT:
                return {"contexts": [], "query_ns": perf_counter_ns() - started}
            return {"errno": error.errno, "query_ns": perf_counter_ns() - started}
        _, stride, count, _, _ = GET_ARRAY.unpack(request)
        if not 96 <= stride <= CONTEXT.size or count > capacity:
            raise RuntimeError(f"unexpected AMD XDNA context record: size {stride}, count {count}")
        prefix = struct.Struct("=IIIIq8QI")
        # Older kernels may append fewer diagnostic fields after state.
        rows = [prefix.unpack_from(storage, index * stride) for index in range(count)]
        return {
            "contexts": [dict(zip(FIELDS, row, strict=True)) for row in rows if row[4] == self.pid],
            "query_ns": perf_counter_ns() - started,
        }
