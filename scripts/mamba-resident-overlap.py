"""Measure overlapping independent Olala Wi and recurrence on the resident PDI."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import zip_longest
import json
import os
from pathlib import Path
from runpy import run_path
import struct
from time import perf_counter_ns

import aie.iron as iron
from aie.iron.device import NPU2
from aie.utils.txn_trace import Header, decode, load
from ml_dtypes import bfloat16
import numpy as np


SCRIPTS = Path(__file__).resolve().parent
CORES = (0, 2, 4, 1)
BARRIERS = {"maskpoll32", "tct"}
LOCAL = {"blockwrite", "patch", "write32", "maskwrite32", "maskpoll32"}


def split_ops(path, allowed_columns, arg_count, offset=0):
    words = load(path)
    header = Header.of(words)
    ops = []
    for op in decode(words)[1:]:
        data = list(op.words)
        if op.kind in LOCAL:
            if op.addr >> 25 not in allowed_columns:
                raise ValueError(f"{path}: instruction addresses a different partition")
        elif op.kind == "tct":
            # The compiler encodes a column and row range in each TCT. A
            # partition-exclusive TCT must start and finish in its columns.
            column, width = (data[2] >> 16) & 0xFF, (data[3] >> 16) & 0xFF
            if column not in allowed_columns or not 1 <= width <= len(allowed_columns):
                raise ValueError(f"{path}: unexpected TCT region {column}/{width}")
            if column + width - 1 not in allowed_columns:
                raise ValueError(f"{path}: TCT crosses the partner partition")
        else:
            raise ValueError(f"{path}: unsupported shared instruction {op.kind}")
        if op.kind == "patch":
            if not 0 <= op.data[0] < arg_count:
                raise ValueError(f"{path}: invalid BO index")
            data[8] += offset
        ops.append((op.kind, data))
    return list(map(int, words[:2])), header, ops


def bursts(ops):
    chunk = []
    for kind, data in ops:
        if kind in BARRIERS:
            yield chunk, [data]
            chunk = []
        else:
            chunk.append(data)
    if chunk:
        yield chunk, []


def transaction(prefix, ops):
    body = [word for op in ops for word in op]
    words = [*prefix, len(ops), (len(body) + 4) * 4, *body]
    return struct.pack(f"<{len(words)}I", *words)


def workloads(bundle):
    prefix, wi_header, wi = split_ops(bundle / "wi.txn", range(4), 3, 7)
    rec_prefix, rec_header, recurrence = split_ops(bundle / "rec.txn", range(4, 8), 7)
    if prefix != rec_prefix or wi_header.device != rec_header.device:
        raise ValueError("the two transaction headers have differing devices")
    serial = [data for _, data in (*recurrence, *wi)]
    parallel = []
    for left, right in zip_longest(bursts(recurrence), bursts(wi), fillvalue=([], [])):
        parallel.extend((*left[0], *right[0], *left[1], *right[1]))
    if Counter(map(tuple, serial)) != Counter(map(tuple, parallel)):
        raise ValueError("interleaving lost a command")
    return {name: transaction(prefix, ops) for name, ops in (("serial", serial), ("interleaved", parallel))}


def benchmark(args):
    symbols = run_path(str(SCRIPTS / "mamba-live-worker.py"))
    load_capture = run_path(str(SCRIPTS / "mamba-wave-pipeline.py"))["load_capture"]
    hidden = load_capture(args.capture, 2)
    buffers = {}
    args.cpus = CORES
    args.phase_cpus = CORES[:1]
    args.no_wo_prime = False
    args.trace_boundary = False
    args.wo_context = False
    args.wo_mode = "resident"
    with (iron.set_current_device(NPU2()), ExitStack() as stack,
          ThreadPoolExecutor(max_workers=1, initializer=os.sched_setaffinity, initargs=(0, set(CORES))) as pool):
        mixer = symbols["Mixer"](args, pool, stack)
        wi, recurrence = mixer.wi, mixer.shared.recurrence

        def observe_wi(*tensors):
            buffers["wi"] = tensors
            return wi(*tensors)

        def observe_recurrence(group, *tensors):
            if group == 0:
                buffers["rec"] = tensors
            return recurrence(group, *tensors)

        mixer.wi, mixer.shared.recurrence = observe_wi, observe_recurrence
        state = np.zeros(symbols["STATE_ELEMENTS"], np.float32)
        output = np.empty_like(hidden[0])
        mixer.dispatch(args.layer, hidden[0], state.ctypes.data, output.ctypes.data, state.ctypes.data)
        rec = buffers["rec"]
        # The second activation uses separate BOs and represents an already
        # available independent sequence. It cannot change the recurrence input.
        act = iron.zeros((hidden.shape[1],), dtype=bfloat16, device="npu")
        result = iron.zeros((128 * 7680,), dtype=bfloat16, device="npu")
        mixer.native.bf16(hidden[1].ctypes.data, act.data.ctypes.data, hidden.shape[1])
        projection = act, buffers["wi"][1], result
        wi(*projection)
        recurrence(0, *rec)
        rec_outputs = rec[-2:]
        expected = [tensor.numpy().view(np.uint8).copy() for tensor in (*rec_outputs, result)]
        for tensor in (*rec, *projection):
            tensor._sync_to_device()
        bindings = tuple(symbols["memory_binding"](tensor) for tensor in (*rec, *projection))
        context = mixer.shared.context
        image = (args.wo_artifacts / "resident.xclbin").read_bytes()
        handles = {}
        for label, instr in workloads(args.wo_artifacts).items():
            exe = context.create_executable(image, instr, "MLIR_AIE")
            stack.callback(context.release_executable, exe)
            handles[label] = exe, context.lookup_export(exe, "MLIR_AIE")

        for run, label in enumerate(("serial", "interleaved", "interleaved", "serial")):
            samples = []
            for index in range(args.samples + 2):
                start = perf_counter_ns()
                context.dispatch(*handles[label], bindings)
                context.synchronize()
                if index >= 2:
                    samples.append(perf_counter_ns() - start)
            for tensor, expected_bytes in zip((*rec_outputs, result), expected, strict=True):
                tensor._sync_from_device()
                np.testing.assert_array_equal(tensor.data.view(np.uint8), expected_bytes)
            print(json.dumps({"arm": label, "block": run, "sample_ns": samples, "bit_exact": True}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "projection-bundle", "output-bundle", "private-library", "ggml-library",
                 "state-library", "selective-library", "artifacts", "capture", "wo-artifacts"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    benchmark(args)


if __name__ == "__main__":
    main()
