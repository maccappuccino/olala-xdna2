"""Measure resident Olala mixers one window at a time without the GGML graph barrier."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes
import functools
import json
import os
from pathlib import Path
from runpy import run_path
from time import perf_counter_ns
import zlib

import aie.iron as iron
from aie.iron.device import NPU2
from gguf import GGMLQuantizationType
from ml_dtypes import bfloat16
import numpy as np


SCRIPTS = Path(__file__).resolve().parent
CPU_CORES = (0, 2, 4, 1, 3, 5)
NPU_CORES = (0, 2, 4, 1)
FIXTURES = {0: "m_00_00_in.bin", 17: "block_17_in.bin", 35: "block_35_in.bin"}


def profile_fixture(args, owner, layer, capture, symbols, bridge, load_capture, stack):
    hidden = load_capture(capture, 4)
    output = np.empty_like(hidden)
    state = np.zeros(symbols["STATE_ELEMENTS"], dtype=np.float32)
    address = state.ctypes.data

    @functools.lru_cache(maxsize=None)
    def tensor_f32(name, shape):
        entry = owner.entries[f"blk.{layer}." + name.removeprefix("blk.0.")]
        dtype = bfloat16 if entry.tensor_type == GGMLQuantizationType.BF16 else np.float32
        return np.ascontiguousarray(entry.data.view(dtype).reshape(shape), dtype=np.float32)

    cpu = stack.enter_context(bridge(args.ggml_library, args.model, tensor_f32, CPU_CORES, layer))
    for block, arm in enumerate(("cpu", "live", "live", "cpu")):
        os.sched_setaffinity(0, CPU_CORES if arm == "cpu" else NPU_CORES)
        for sample in range(args.samples + 2):
            ctypes.memset(address, 0, state.nbytes)
            windows = []
            for source, target in zip(hidden, output, strict=True):
                budget = {}
                begin = perf_counter_ns()
                if arm == "cpu":
                    if cpu.run(cpu.handle, source.ctypes.data, address, address, target.ctypes.data):
                        raise RuntimeError("standalone GGML mixer failed")
                else:
                    owner.dispatch(layer, source, address, target.ctypes.data, address, budget=budget)
                windows.append(dict(budget, total_ns=perf_counter_ns() - begin))
            if sample >= 2:
                print(json.dumps({"kind": "serial_replay", "arm": arm, "layer": layer,
                                  "block": block, "windows": windows}))

    if layer == 17:
        os.sched_setaffinity(0, NPU_CORES)
        active = owner.layers[layer]
        for _ in range(args.samples):
            ctypes.memset(address, 0, state.nbytes)
            first, same = {}, {}
            owner.dispatch(layer, hidden[0], address, output[0].ctypes.data, address, budget=first)
            # Check outside both intervals that reissuing Wo reads the exact
            # same operands and produces the same BF16 words.
            crc_first = zlib.crc32(active.result.data.view(np.uint16))
            owner.wo.run(active.readout_binding, active.wo_weights_binding, active.result_binding, same)
            crc_same = zlib.crc32(active.result.data.view(np.uint16))
            if crc_first != crc_same:
                raise RuntimeError("reissued Wo changed the BF16 result")
            print(json.dumps({"kind": "paired_wo", "after_recurrence_ns": first["wo_wait_ns"],
                              "after_wo_ns": same["wo_wait_ns"], "crc": crc_same}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "projection-bundle", "output-bundle", "private-library", "ggml-library",
                 "state-library", "selective-library", "artifacts", "capture-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--samples", type=int, default=7)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    args.cpus = NPU_CORES
    args.phase_cpus = NPU_CORES[:1]
    args.no_wo_prime = False
    args.trace_boundary = False
    symbols = run_path(str(SCRIPTS / "mamba-live-worker.py"))
    bridge = run_path(str(SCRIPTS / "mamba-layer-compare.py"))["NativeLayer"]
    capture = run_path(str(SCRIPTS / "mamba-wave-pipeline.py"))["load_capture"]
    with ExitStack() as stack:
        stack.enter_context(iron.set_current_device(NPU2()))
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, initializer=os.sched_setaffinity,
                                                      initargs=(0, set(NPU_CORES))))
        pool.submit(lambda: None).result()
        owner = symbols["Mixer"](args, pool, stack)
        for layer, name in FIXTURES.items():
            profile_fixture(args, owner, layer, args.capture_root / name, symbols, bridge, capture, stack)


if __name__ == "__main__":
    main()
