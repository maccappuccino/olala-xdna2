"""Measure the Olala recurrence-to-Wo handoff with the same HRX executable and BOs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
from runpy import run_path
from statistics import median
from time import perf_counter_ns

import aie.iron as iron
from aie.iron.device import NPU2
from aie.utils.hostruntime.hrxruntime import _bindings as hrx
from aie.utils.hostruntime.hrxruntime.context import HRXContext
from ml_dtypes import bfloat16
import numpy as np


SCRIPTS = Path(__file__).resolve().parent
TOKENS, INNER, OUTPUTS, GROUP_HEADS = 128, 3072, 1536, 16


def binding(buffer):
    return buffer.buffer_object(), 0, buffer.nbytes_alloc()


class OutputQueue:
    def __init__(self, bundle, layer, inputs, outputs):
        self.context = HRXContext.get()
        self.image = (bundle / "mamba-flm-out-128.xclbin").read_bytes()
        self.transaction = (bundle / "mamba-flm-out-128.txn").read_bytes()
        self.weight_bytes = (bundle / f"layer-{layer}.bfp16").read_bytes()
        self.weights = iron.tensor(np.frombuffer(self.weight_bytes, dtype=np.uint8), device="npu")
        self.executable = self.context.create_executable(self.image, self.transaction, "MLIR_AIE")
        try:
            self.ordinal = self.context.lookup_export(self.executable, "MLIR_AIE")
        except Exception:
            self.context.release_executable(self.executable)
            raise
        self.inputs = [binding(buffer) for buffer in inputs]
        self.outputs = [binding(buffer) for buffer in outputs]
        self.weight_binding = binding(self.weights)
        self.context.flush_range(*self.weight_binding)
        self.runs = [(self.executable, self.ordinal, (src, self.weight_binding, dst))
                     for src, dst in zip(self.inputs, self.outputs, strict=True)]
        lib = hrx.lib._cdll
        self.submit = lib.hrx_stream_flush
        self.wait = lib.hrx_stream_wait
        for fn in (self.submit, self.wait):
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.c_void_p

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.context.release_executable(self.executable)

    def run(self, mode):
        start = perf_counter_ns()
        for src, dst in zip(self.inputs, self.outputs, strict=True):
            self.context.flush_range(*src)
            if mode != "chain_input_only":
                self.context.flush_range(*self.weight_binding)
                self.context.flush_range(*dst)
        published = perf_counter_ns()
        stages = []
        batches = [self.runs] if mode != "serial" else [(item,) for item in self.runs]
        for batch in batches:
            begin = perf_counter_ns()
            self.context.dispatch_chain(batch)
            recorded = perf_counter_ns()
            hrx._check(self.submit(self.context.stream), "submit Wo command buffer")
            submitted = perf_counter_ns()
            hrx._check(self.wait(self.context.stream), "wait for Wo command buffer")
            waited = perf_counter_ns()
            stages.append([(recorded - begin) / 1000, (submitted - recorded) / 1000, (waited - submitted) / 1000])
        drained = perf_counter_ns()
        for output in self.outputs:
            self.context.invalidate_range(*output)
        complete = perf_counter_ns()
        return {"publish_us": (published - start) / 1000, "stages_us": stages,
                "queue_us": (drained - published) / 1000, "invalidate_us": (complete - drained) / 1000,
                "wall_us": (complete - start) / 1000}


def measure(args, pipe, setup, native, hidden):
    _, collect, _, recurrence, results = pipe["build_schedule"](args, setup, 2, simd_gates=True, simd_values=True)
    readouts = [iron.zeros((TOKENS * INNER,), dtype=bfloat16, device="npu") for _ in hidden]
    outputs = [iron.zeros((TOKENS * OUTPUTS,), dtype=bfloat16, device="npu") for _ in hidden]
    raw_input_addresses = [row.ctypes.data for row in hidden]
    packed_addresses = [[current[0].data.ctypes.data for current in groups] for groups in results]
    readout_addresses = [buffer.data.ctypes.data for buffer in readouts]

    def cast(window, target):
        native.bf16(raw_input_addresses[window], target.data.ctypes.data, hidden[window].size)

    control, candidate = {"queue": ("serial", "chain"), "publication": ("chain", "chain_input_only")}[args.compare]
    records = {control: [], candidate: []}
    fingerprint = None
    cores = set(args.cpus)
    with (OutputQueue(args.output_bundle, args.layer, readouts, outputs) as queue,
          ThreadPoolExecutor(max_workers=1, thread_name_prefix="olala-private",
                             initializer=os.sched_setaffinity, initargs=(0, cores)) as pool):
        pool.submit(lambda: None).result()
        for mode in (control, candidate, candidate, control):
            samples = []
            for i in range(args.samples + args.warmup):
                os.sched_setaffinity(0, cores)
                start = perf_counter_ns()
                recurrence(pool, anticipate=True, cast=cast)
                recurrent_end = perf_counter_ns()
                for window, target in zip(packed_addresses, readout_addresses, strict=True):
                    for group, source in enumerate(window):
                        if native.pack(source, target, group * GROUP_HEADS, GROUP_HEADS):
                            raise RuntimeError("could not pack the real Olala readout")
                packed = perf_counter_ns()
                timing = queue.run(mode)
                timing.update({"mixer_to_bf16_us": (perf_counter_ns() - start) / 1000,
                               "recurrence_prefix_us": (recurrent_end - start) / 1000,
                               "pack_us": (packed - recurrent_end) / 1000})
                if i >= args.warmup:
                    samples.append(timing)
                # Validate each retained run after the timed interval. The output remains
                # read-only on the host when testing the selective publication policy.
                if i >= args.warmup:
                    bits = tuple(sha256(buffer.data.view(np.uint16)).hexdigest() for buffer in outputs)
                    if fingerprint is None:
                        if not all(np.any(buffer.data.view(np.uint16)) for buffer in outputs):
                            raise RuntimeError("unexpected zero Wo output")
                        fingerprint = bits
                    elif bits != fingerprint:
                        raise ValueError(f"Wo output differs bit for bit in {mode}")
            records[mode].append(samples)
        state = collect(args.windows - 1)[1]
        if not np.all(np.isfinite(state)) or not np.any(state):
            raise RuntimeError("unexpected terminal Olala state")
        artifacts = {"wo_image_sha256": sha256(queue.image).hexdigest(),
                     "wo_txn_sha256": sha256(queue.transaction).hexdigest(),
                     "wo_packed_weight_sha256": sha256(queue.weight_bytes).hexdigest()}

    scalar_fields = ("publish_us", "queue_us", "invalidate_us", "wall_us", "mixer_to_bf16_us",
                     "recurrence_prefix_us", "pack_us")
    stats = {}
    for mode, blocks in records.items():
        flat = [sample for block in blocks for sample in block]
        stats[mode] = {field: median(row[field] for row in flat) for field in scalar_fields}
        stats[mode]["median_stages_us"] = [list(map(median, zip(*column, strict=True)))
                                           for column in zip(*(row["stages_us"] for row in flat), strict=True)]
    print(json.dumps({"kind": "mamba_wo_transition", "compare": args.compare, "windows": args.windows, "layer": args.layer,
                      "capture_sha256": sha256(args.capture.read_bytes()).hexdigest(),
                      "cpus": args.cpus, "stage_columns": ["record", "submit", "wait"],
                      "artifacts": artifacts, "blocks": records, "medians": stats,
                      "output_bf16_sha256": fingerprint}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "model", "projection-bundle", "output-bundle", "parameter-archive",
                 "private-library", "ggml-library", "artifacts"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    parser.add_argument("--compare", choices=("queue", "publication"), default="queue")
    parser.add_argument("--windows", type=int, default=3, choices=(2, 3, 4))
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    args.threads = len(args.cpus)
    if args.samples < 1 or args.warmup < 1 or len(set(args.cpus)) != args.threads:
        parser.error("samples and warmup must be positive, and CPU ids distinct")
    pipe = run_path(str(SCRIPTS / "mamba-wave-pipeline.py"))
    native_layer = run_path(str(SCRIPTS / "mamba-layer-compare.py"))["NativeLayer"]
    hidden = pipe["load_capture"](args.capture, args.windows)
    with iron.set_current_device(NPU2()):
        setup = pipe["setup"](args)
        with native_layer(args.ggml_library, args.model, setup[2], args.cpus, args.layer) as native:
            measure(args, pipe, setup, native, hidden)


if __name__ == "__main__":
    main()
