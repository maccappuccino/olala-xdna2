#!/usr/bin/env python3
"""Check an AIR BF16 vector_add artifact against the local HRX BO ABI."""

import argparse
from array import array
from contextlib import ExitStack
from ctypes import memmove, memset, string_at
from pathlib import Path


def check(context, executable, ordinal, elements, shared, epoch):
    size = 2 * elements
    guard = 4096
    canary = 0xD7
    a = array("H", (0x3F80 if (i + epoch) % 2 else 0x4000 for i in range(elements)))
    b = array("H", (0x4000 if i % 4 < 2 else 0x3F80 for i in range(elements)))
    sum_bits = {(0x3F80, 0x3F80): 0x4000, (0x4000, 0x4000): 0x4080}
    expected = array("H", (sum_bits.get((x, y), 0x4040) for x, y in zip(a, b))).tobytes()

    with ExitStack() as stack:
        def allocate(length):
            buffer, pointer = context.allocate_persistent(length)
            stack.callback(context.release_buffer, buffer)
            memset(pointer, canary, length)
            return buffer, pointer, length

        if shared:
            pitch = ((size + guard + guard - 1) // guard) * guard
            allocation = allocate(3 * pitch + guard)
            order = (2, 0, 1) if epoch % 2 else (0, 1, 2)
            spans = [(allocation, guard + pitch * i) for i in order]
            allocations = [allocation]
        else:
            allocations = [allocate(size) for _ in range(3)]
            spans = [(allocation, 0) for allocation in allocations]

        for ((_, pointer, _), offset), data in zip(spans, (a, b)):
            memmove(pointer + offset, data.tobytes(), size)
        for buffer, _, length in allocations:
            context.flush_range(buffer, 0, length)
        context.dispatch(executable, ordinal, [(buf, offset, size) for (buf, _, _), offset in spans])
        context.synchronize()
        for buffer, _, length in allocations:
            context.invalidate_range(buffer, 0, length)

        for ((_, pointer, _), offset), data in zip(spans, (a.tobytes(), b.tobytes(), expected)):
            if string_at(pointer + offset, size) != data:
                raise RuntimeError(f"Incorrect BF16 span, shared={shared}, epoch={epoch}, offset={offset}")
        if shared:
            _, pointer, length = allocation
            ranges = sorted((offset, offset + size) for _, offset in spans)
            end = 0
            for start, next_end in [*ranges, (length, length)]:
                if string_at(pointer + end, start - end) != bytes([canary]) * (start - end):
                    raise RuntimeError(f"BO canary overwritten in [{end}, {start})")
                end = next_end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("instructions", type=Path)
    parser.add_argument("--entry", default="MLIR_AIE")
    parser.add_argument("--elements", default=65536, type=int)
    args = parser.parse_args()
    if args.elements <= 0:
        parser.error("--elements must be positive and match the compiled artifact")

    from aie.utils.hostruntime.hrxruntime.context import HRXContext

    context = HRXContext.get()
    executable = context.create_executable(args.image.read_bytes(), args.instructions.read_bytes(), args.entry)
    try:
        ordinal = context.lookup_export(executable, args.entry)
        check(context, executable, ordinal, args.elements, shared=False, epoch=0)
        for epoch in (0, 1):
            check(context, executable, ordinal, args.elements, shared=True, epoch=epoch)
    finally:
        context.release_executable(executable)
    print(f"PASS: {args.elements} BF16 words per run, separate BOs and two shared BO offset layouts")


if __name__ == "__main__":
    main()
