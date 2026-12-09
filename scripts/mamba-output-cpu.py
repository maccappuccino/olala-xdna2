"""Compare the optimized Wo queue with CPU Wo scheduled during the next AIE window."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
from runpy import run_path
from time import perf_counter_ns

import aie.iron as iron
from aie.iron.device import NPU2
from ml_dtypes import bfloat16
import numpy as np


SCRIPTS = Path(__file__).resolve().parent


def experiment(args, pipe, setup, native, hidden, queue_cls):
    _, collect, _, recurrence, results = pipe["build_schedule"](args, setup, 2, simd_gates=True, simd_values=True)
    pointer = ctypes.c_void_p
    pack_f32 = native.lib.olala_mamba_layer_pack_readout_f32
    pack_f32.argtypes = [pointer, pointer, ctypes.c_int, ctypes.c_int]
    pack_f32.restype = ctypes.c_int
    projection = native.lib.olala_mamba_layer_output
    projection.argtypes = [pointer] * 3
    projection.restype = ctypes.c_int
    readout = [iron.zeros((128 * 3072,), dtype=bfloat16, device="npu") for _ in hidden]
    output = [iron.zeros((128 * 1536,), dtype=bfloat16, device="npu") for _ in hidden]
    npu_readout = [tensor.data.ctypes.data for tensor in readout]
    npu_output = [tensor.data.ctypes.data for tensor in output]
    cpu_readout = np.empty((args.windows, 128 * 3072), dtype=np.float32)
    published = np.empty((args.windows, 128 * 1536), dtype=np.float32)
    cpu_readout_ptrs = [row.ctypes.data for row in cpu_readout]
    published_ptrs = [row.ctypes.data for row in published]
    inputs = [row.ctypes.data for row in hidden]
    source_groups = [[group[0].data.ctypes.data for group in window] for window in results]
    cpu_spans = []

    def cast(window, target):
        native.bf16(inputs[window], target.data.ctypes.data, hidden[window].size)

    def pack(window, target, fn):
        for group, source in enumerate(source_groups[window]):
            if fn(source, target, group * 16, 16):
                raise RuntimeError("could not pack Wo readout")

    def cpu_output(window):
        start = perf_counter_ns()
        packed = cpu_readout_ptrs[window]
        pack(window, packed, pack_f32)
        if projection(native.handle, packed, published_ptrs[window]):
            raise RuntimeError("GGML Wo failed")
        cpu_spans.append(perf_counter_ns() - start)

    logs = {"npu_queue": [], "cpu_overlap": []}
    snapshots = {}
    cores = set(args.cpus)
    with (queue_cls(args.output_bundle, args.layer, readout, output) as queue,
          ThreadPoolExecutor(max_workers=1, initializer=os.sched_setaffinity, initargs=(0, cores)) as pool):
        pool.submit(lambda: None).result()
        for name in ("npu_queue", "cpu_overlap", "cpu_overlap", "npu_queue"):
            rows = []
            for index in range(args.samples + args.warmup):
                cpu_spans.clear()
                start = perf_counter_ns()
                timing = recurrence(pool, anticipate=True, cast=cast,
                                    consume_window=cpu_output if name == "cpu_overlap" else None)
                if name == "npu_queue":
                    for window, target in enumerate(npu_readout):
                        pack(window, target, native.pack)
                    queue_times = queue.run("chain_input_only")
                    for source, target in zip(npu_output, published_ptrs, strict=True):
                        native.f32(source, target, 128 * 1536)
                    wo_us = queue_times["wall_us"]
                else:
                    wo_us = sum(cpu_spans) / 1000
                end = perf_counter_ns()
                if index >= args.warmup:
                    rows.append([(end - start) / 1000, timing[4], timing[8], timing[9], wo_us])
            logs[name].append(rows)
            captures = (published.copy(), *(np.concatenate([collect(window)[i] for window in range(args.windows)])
                                             for i in range(1, 4)))
            if name in snapshots:
                for old, new in zip(snapshots[name], captures, strict=True):
                    np.testing.assert_array_equal(old.view(np.uint16), new.view(np.uint16))
            snapshots[name] = captures
    for old, new in zip(snapshots["npu_queue"][1:], snapshots["cpu_overlap"][1:], strict=True):
        np.testing.assert_array_equal(old.view(np.uint16), new.view(np.uint16))
    deviation = [setup[0]["relative_l2"](cpu, npu) for cpu, npu in
                 zip(snapshots["cpu_overlap"][0], snapshots["npu_queue"][0], strict=True)]
    if not all(np.isfinite(v) and v < .02 for v in deviation):
        raise ValueError(f"CPU Wo deviation is excessive: {deviation}")
    print(json.dumps({"columns_us": ["chain_wall", "recurrence_hrx", "first_group_admission", "later_group_admission",
                                     "wo_compute_cpu_or_npu_queue_wall"],
                      "blocks": logs, "median_us": {k: pipe["summarize"](v) for k, v in logs.items()},
                      "output_l2": deviation, "same_state_phase_key_bits": True}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "model", "projection-bundle", "output-bundle", "private-library", "ggml-library", "artifacts"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--windows", type=int, default=3, choices=(2, 3, 4))
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    args.threads = len(args.cpus)
    args.parameter_archive = None
    if len(set(args.cpus)) != args.threads or args.samples < 1 or args.warmup < 1:
        parser.error("provide a distinct list of CPUs and positive sample and warmup counts")
    pipe = run_path(str(SCRIPTS / "mamba-wave-pipeline.py"))
    native_cls = run_path(str(SCRIPTS / "mamba-layer-compare.py"))["NativeLayer"]
    queue_cls = run_path(str(SCRIPTS / "mamba-output-transition.py"))["OutputQueue"]
    hidden = pipe["load_capture"](args.capture, args.windows)
    with iron.set_current_device(NPU2()):
        setup = pipe["setup"](args)
        with native_cls(args.ggml_library, args.model, setup[2], args.cpus, args.layer) as native:
            experiment(args, pipe, setup, native, hidden, queue_cls)


if __name__ == "__main__":
    main()
