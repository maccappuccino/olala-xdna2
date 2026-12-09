"""Exercise diagnostic variants of the resident Olala IRON image."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from runpy import run_path
import json
import os
from statistics import median
import struct
import sys
from time import perf_counter_ns

import aie.iron as iron
from aie.iron.device import NPU2
from aie.utils.trace import TraceConfig
from aie.utils.trace.events import CoreEvent, ShimTileEvent
from aie.utils.txn_trace import decode
import numpy as np
from ml_dtypes import bfloat16


SCRIPTS = Path(__file__).resolve().parent
CORES = (0, 2, 4, 1)


def local_trace_transaction(payload, coordinates):
    """Replace compiler broadcast triggers with core-local trace events.

    The diagnostic uses the same packet routes and host BO. The AIE2P SDK
    defines Event_Generate at 0x34008 and Trace_Control0 at 0x340d0.
    """
    words = struct.unpack(f"<{len(payload) // 4}I", payload)
    ops = decode(words)
    tiles = {(col << 25) | (row << 20) for col, row in coordinates}
    generators = {int(ShimTileEvent.USER_EVENT_1): int(CoreEvent.USER_EVENT_1),
                  int(ShimTileEvent.USER_EVENT_0): int(CoreEvent.USER_EVENT_0)}
    body = []
    triggers = 0
    for op in ops[1:]:
        cmd = list(op.words)
        if op.kind == "write32":
            tile, register = op.addr & ~0xFFFFF, op.addr & 0xFFFFF
            if tile in tiles and register == 0x340D0:
                cmd[4] = ((op.value & 0x80FFFFFF & ~0x007F0000)
                          | (int(CoreEvent.USER_EVENT_1) << 16) | (int(CoreEvent.USER_EVENT_0) << 24))
            if tile in tiles and register == 0x34000 and op.value == int(CoreEvent.BROADCAST_15) << 8:
                cmd[4] = int(CoreEvent.USER_EVENT_1) << 8
            if register == 0x34008 and tile == 7 << 25 and op.value in generators:
                body.append(cmd)
                body.extend([0, 0, target | 0x34008, 0, generators[op.value], 24] for target in sorted(tiles))
                triggers += 1
                continue
        body.append(cmd)
    if triggers != 2:
        raise ValueError(f"expected a trace start and stop, found {triggers} triggers")
    flat = [value for instruction in body for value in instruction]
    return struct.pack(f"<{len(flat) + 4}I", *words[:2], len(body), (len(flat) + 4) * 4, *flat)


def execute(args, bundle, symbols, windows, directory=None):
    args.wo_artifacts = bundle
    manifest = json.loads((bundle / "manifest.json").read_text())
    size = manifest.get("trace_size", 0)
    if bool(size) != (directory is not None):
        raise ValueError(f"{bundle}: unexpected trace ABI")
    state = np.zeros(symbols["STATE_ELEMENTS"], np.float32)
    output = np.empty_like(windows)
    captures = []

    with (iron.set_current_device(NPU2()), ExitStack() as stack,
          ThreadPoolExecutor(max_workers=1, initializer=os.sched_setaffinity, initargs=(0, set(CORES))) as pool):
        mixer = symbols["Mixer"](args, pool, stack)
        if size:
            if args.local_trigger:
                context = mixer.shared.context
                image = (bundle / "resident.xclbin").read_bytes()
                for role, name in (("wi", "wi"), ("rec", "rec"), ("wo-load", "wo"), ("prime", "wo")):
                    body = local_trace_transaction((bundle / f"{name}.txn").read_bytes(), manifest["trace_tiles"])
                    handle = context.create_executable(image, body, "MLIR_AIE")
                    stack.callback(context.release_executable, handle)
                    mixer.shared.handles[role] = handle, context.lookup_export(handle, "MLIR_AIE")
            dispatch = mixer.shared.dispatch

            def traced_dispatch(role, bindings):
                buffer = iron.zeros((size,), dtype=np.uint8, device="npu")
                captures.append((role, buffer))
                dispatch(role, (*bindings, symbols["memory_binding"](buffer)))

            mixer.shared.dispatch = traced_dispatch

        if manifest.get("cycles", False):
            print(f"dispatching in-band diagnostic on {bundle.name}", file=sys.stderr, flush=True)
        for index, (source, target) in enumerate(zip(windows, output, strict=True)):
            budget = {} if manifest.get("cycles", False) else None
            mixer.dispatch(args.layer, source, state.ctypes.data, target.ctypes.data, state.ctypes.data, budget=budget)
            if budget is not None:
                if "transport_samples" in budget:
                    samples = np.asarray(budget["transport_samples"])
                    np.testing.assert_array_equal(samples[..., :4], np.full(samples[..., :4].shape, 16))
                    np.testing.assert_array_equal(samples[..., 14], np.zeros(samples[..., 14].shape))
                    np.testing.assert_array_equal(samples[..., 15], np.full(samples[..., 15].shape, 81))
                print(json.dumps({"window": index, **budget}), flush=True)
            traces = captures[:]
            captures.clear()
            for ordinal, (role, buffer) in enumerate(traces):
                if role == "prime":
                    continue
                sequence = "wo" if role == "wo-load" else role
                trace = TraceConfig(size, trace_file=str(directory / f"{index}-{ordinal}-{sequence}.txt"))
                mlir = bundle / ("resident.prj" if sequence == "wi" else f"{sequence}.prj") / "input_with_addresses.mlir"
                buffer._sync_from_device()
                payload = buffer.numpy().view(np.uint32)
                if not payload.any():
                    print(json.dumps({"window": index, "role": sequence, "files": [], "packets": 0}), flush=True)
                    continue
                trace.write_trace(payload)
                traces_json = trace.trace_to_json(str(mlir), str(Path(trace.trace_file).with_suffix(".json")),
                                                  kernel=f"main:{sequence}")
                print(json.dumps({"window": index, "role": sequence, "files": traces_json}), flush=True)
    return output, state


def projection_batches(args, symbols, windows):
    args.wo_artifacts = args.diagnostic
    with (iron.set_current_device(NPU2()), ExitStack() as stack,
          ThreadPoolExecutor(max_workers=1, initializer=os.sched_setaffinity, initargs=(0, set(CORES))) as pool):
        print(f"opening resident image {args.diagnostic.name}", file=sys.stderr, flush=True)
        mixer = symbols["Mixer"](args, pool, stack)
        recurrent = np.zeros(symbols["STATE_ELEMENTS"], np.float32)
        readouts = []
        for index, activation in enumerate(windows):
            print(f"preparing causal readout {index + 1}", file=sys.stderr, flush=True)
            target = np.empty_like(activation)
            mixer.dispatch(args.layer, activation, recurrent.ctypes.data, target.ctypes.data, recurrent.ctypes.data)
            readouts.append(mixer.layers[args.layer].readout.data.copy().reshape(128, 3072))
        print("causal reference readouts ready", file=sys.stderr, flush=True)
        layer = mixer.layers[args.layer]
        for role, activation, weights, cols in (
            ("wi", windows.reshape(512, 1536), layer.wi_weights, 7680),
            ("wo-load", np.concatenate(readouts), layer.wo_weights, 1536),
        ):
            binding = symbols["memory_binding"]
            weights._sync_to_device()
            batches = {}
            for tokens in (128, 256, 512):
                entry = role if tokens == 128 else f"{role[:2]}{tokens}"
                batches[tokens] = []
                for start in range(0, 512, tokens):
                    block = activation[start:start + tokens]
                    source = iron.zeros(block.shape, dtype=bfloat16, device="npu")
                    output = iron.zeros((tokens, cols), dtype=bfloat16, device="npu")
                    if role == "wi":
                        mixer.native.bf16(block.ctypes.data, source.data.ctypes.data, block.size)
                    else:
                        np.copyto(source.data, block)
                    source._sync_to_device()
                    output._sync_to_device()
                    batches[tokens].append((entry, (binding(source), binding(weights), binding(output)), source, output))
            context = mixer.shared.context
            expected = None
            for tokens in (128, 256, 512, 512, 256, 128):
                print(f"dispatching {role} in batches of {tokens}", file=sys.stderr, flush=True)
                times = []
                for sample in range(8):
                    start = perf_counter_ns()
                    for entry, bindings, _, _ in batches[tokens]:
                        mixer.shared.dispatch(entry, bindings)
                        context.synchronize()
                    if sample >= 2:
                        times.append(perf_counter_ns() - start)
                parts = []
                for _, _, _, output in batches[tokens]:
                    output._sync_from_device()
                    parts.append(output.data.view(np.uint16))
                data = np.concatenate(parts)
                if expected is None:
                    expected = data.copy()
                np.testing.assert_array_equal(data, expected)
                print(json.dumps({"role": role, "batch": tokens, "median_ns": median(times), "samples_ns": times,
                                  "parity": True}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "projection-bundle", "output-bundle", "private-library", "ggml-library",
                 "state-library", "selective-library", "artifacts", "capture", "reference",
                 "diagnostic", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--local-trigger", action="store_true", help="arm trace on each core instead of a shim broadcast")
    parser.add_argument("--cycles", action="store_true", help="read in-band samples with no trace buffer")
    parser.add_argument("--projection-batches", action="store_true", help="compare M128, M256 and M512 projection commands")
    args = parser.parse_args()
    work = (SCRIPTS.parent / ".work").resolve()
    if not args.output.resolve().is_relative_to(work):
        parser.error("--output must be in .work")
    args.output.mkdir(parents=True, exist_ok=True)
    args.cpus = CORES
    args.phase_cpus = CORES[:1]
    args.no_wo_prime = False
    args.trace_boundary = False
    args.wo_context = False
    args.wo_mode = "resident"
    symbols = run_path(str(SCRIPTS / "mamba-live-worker.py"))
    load = run_path(str(SCRIPTS / "mamba-wave-pipeline.py"))["load_capture"]
    if args.projection_batches:
        projection_batches(args, symbols, load(args.capture, 4))
        return
    hidden = load(args.capture, 2)
    reference = execute(args, args.reference, symbols, hidden)
    if args.cycles and not json.loads((args.diagnostic / "manifest.json").read_text()).get("cycles"):
        parser.error("--cycles requires a diagnostic image compiled with --cycles")
    measured = execute(args, args.diagnostic, symbols, hidden, None if args.cycles else args.output)
    for left, right in zip(reference, measured, strict=True):
        np.testing.assert_array_equal(left.view(np.uint32), right.view(np.uint32))
    print(json.dumps({"layer": args.layer, "windows": len(hidden), "parity": True}))


if __name__ == "__main__":
    main()
