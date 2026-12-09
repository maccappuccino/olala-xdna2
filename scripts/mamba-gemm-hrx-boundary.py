"""Audit the host boundary of the resident N64 Olala Wi projection."""

import ctypes
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
from aie.utils.hostruntime.hrxruntime.context import HRXContext


def audit(tile, entry, activations, operands, output_words, pack_reference, library):
    a, b, c = operands
    names = {tensor.buffer_object().value: name for name, tensor in zip("abc", operands, strict=True)}
    binding = tuple((tensor.buffer_object(), 0, tensor.nbytes_alloc()) for tensor in operands)
    ctx = HRXContext.get()
    native = ctypes.CDLL(str(Path(library).resolve()))
    encode = native.olala_pack_a
    encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, *([ctypes.c_size_t] * 6), ctypes.c_int, ctypes.c_int]
    encode.restype = ctypes.c_int
    geometry = (tile.M, tile.joins, tile.rows // tile.joins, tile.m_chunk, tile.k_tile, tile.ct_k)
    sources = (activations, np.ascontiguousarray(activations[::-1]))
    destination = a.data.ctypes.data

    def produce(index):
        if encode(sources[index].ctypes.data, destination, *geometry, 1, 1):
            raise RuntimeError("native EBS8 A production failed")

    for index, source in enumerate(sources):
        produce(index)
        expected = pack_reference(source)
        np.testing.assert_array_equal(a.data.view(np.uint8).ravel(), expected.view(np.uint8).ravel())

    dispatch = ctx.dispatch
    flush = ctx.flush_range
    calls = []

    def remember(executable, ordinal, bindings):
        calls.append((executable, ordinal, tuple(bindings)))
        return dispatch(executable, ordinal, bindings)

    with patch.object(ctx, "dispatch", remember):
        tile(*operands)
    [(executable, ordinal, observed)] = calls
    if [(buf.value, off, size) for buf, off, size in binding] != [
        (buf.value, off, size) for buf, off, size in observed
    ]:
        raise RuntimeError("IRON and the directional path use different bindings")

    references = []
    for index in range(len(sources)):
        produce(index)
        tile(*operands)
        ctx.invalidate_range(*binding[2])
        references.append(output_words(tile, c).copy())
    if np.array_equal(*references):
        raise RuntimeError("both activation orders produced the same output")

    # B is immutable across calls. C is initially published and is thereafter
    # written exclusively by the NPU. Host reads never write to its mapping.
    # A is regenerated and published on every dispatch in all four arms.
    flush(*binding[1])
    flush(*binding[2])
    times = {}

    def measure_flush(buffer, offset, length):
        start = perf_counter_ns()
        flush(buffer, offset, length)
        key = f"flush_{names[buffer.value]}"
        times[key] += perf_counter_ns() - start

    def run(index, directional):
        times.clear()
        times.update(flush_a=0, flush_b=0, flush_c=0)
        start = perf_counter_ns()
        produce(index)
        packed = perf_counter_ns()
        if directional:
            measure_flush(*binding[0])
            submitted = perf_counter_ns()
            dispatch(executable, ordinal, binding)
            ctx.synchronize()
            hrx = perf_counter_ns() - submitted
        else:
            _, result = tile(*operands)
            hrx = result.npu_time
        returned = perf_counter_ns()
        ctx.invalidate_range(*binding[2])
        published = perf_counter_ns()
        return dict(times, pack_a=packed - start, hrx=hrx, call=returned - packed,
                    other_call=returned - packed - hrx - sum(times.values()),
                    invalidate_c=published - returned, ready=published - packed,
                    complete=published - start)

    order = ("generic_watch", "generic", "directional", "directional_watch")
    samples = []
    previous_timeout = os.environ.get("IRON_HRX_TIMEOUT")
    try:
        with patch.object(ctx, "flush_range", measure_flush):
            for mode in (*order, *reversed(order)):
                os.environ["IRON_HRX_TIMEOUT"] = "8" if mode.endswith("_watch") else "0"
                directional = mode.startswith("directional")
                for index in (0, 1):
                    run(index, directional)
                    np.testing.assert_array_equal(output_words(tile, c), references[index])
                block = [run(sample % 2, directional) for sample in range(40)]
                np.testing.assert_array_equal(output_words(tile, c), references[1])
                summary = {k: median(row[k] for row in block) / 1000 for k in block[0]}
                samples.append({"mode": mode, "calls": len(block), "median_us": summary})
    finally:
        if previous_timeout is None:
            os.environ.pop("IRON_HRX_TIMEOUT", None)
        else:
            os.environ["IRON_HRX_TIMEOUT"] = previous_timeout
    print(json.dumps({"image_sha256": entry["image_sha256"], "instructions_sha256": entry["instructions_sha256"],
                      "exact_words_per_activation_order": references[0].size,
                      "output_sha256": [hashlib.sha256(ref.tobytes()).hexdigest() for ref in references],
                      "capture": entry["capture"], "blocks": samples}))
