"""Compare 8, 12 and 16 concurrent Mamba state lanes after shared AIE Q/K."""

import argparse
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from runpy import run_path
import json
import os
from statistics import median
from time import perf_counter_ns

import aie.iron as iron
from aie.iron import CompileTime, Program
from aie.iron.device import NPU2
from aie.utils.compile.jit.compilabledesign import CompilableDesign
from aie.utils.hostruntime.hrxruntime.context import HRXContext
from ml_dtypes import bfloat16
import numpy as np


SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
CORES = (0, 2, 4, 1)
LAYOUT = run_path(str(SCRIPTS / "mamba-wave-packed.py"))["recurrence_resources"]


def graph(stage: CompileTime[str], lanes: CompileTime[int]):
    runtime, workers = LAYOUT(48 // lanes, lanes, stage=stage)
    return Program(NPU2(), runtime, workers=workers).resolve_program()


def compile_graphs(bundle, local_lanes, rms_on_peer):
    with iron.set_current_device(NPU2()):
        local_stage = "local-peer" if rms_on_peer else "local"
        stages = ((local_stage, local_lanes),) if local_lanes else (("qk", 8), ("state", 8), ("state", 12), ("state", 16))
        for stage, lanes in stages:
            path = bundle / f"{stage}-{lanes}"
            design = CompilableDesign(graph, compile_kwargs={"stage": stage, "lanes": lanes},
                                       aiecc_flags=["--reclaim-runtime-bds", "--xclbin-kernel-name=MLIR_AIE"])
            design.compile(xclbin_path=path.with_suffix(".xclbin"), inst_path=path.with_suffix(".txn"))
            print(json.dumps({"compiled": path.name}), flush=True)


def capture(args, symbols, stack, count):
    args.wo_artifacts, args.wo_mode = args.reference, "resident"
    args.cpus, args.phase_cpus = CORES, CORES[:1]
    args.no_wo_prime = args.trace_boundary = args.wo_context = False
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, initializer=os.sched_setaffinity,
                                                   initargs=(0, set(CORES))))
    mixer = symbols["Mixer"](args, pool, stack)
    observed = {}
    dispatch = mixer.shared.recurrence
    head_count = mixer.lanes * mixer.waves
    active = False

    def observe(group, projected, coeff, operands, state, carry, state_out, carry_out):
        returned = dispatch(group, projected, coeff, operands, state, carry, state_out, carry_out)
        if active:
            p = operands.data.reshape(mixer.waves, 16, mixer.lanes, 2 * 3488)
            p = p.transpose(0, 2, 1, 3).reshape(head_count, 16, 2 * 3488).copy()
            state_out._sync_from_device()
            carry_out._sync_from_device()
            observed[group] = tuple(np.array(t.data, copy=True) for t in (projected, coeff, state, carry, state_out, carry_out)) + (p,)
        return returned

    mixer.shared.recurrence = observe
    load = run_path(str(SCRIPTS / "mamba-wave-pipeline.py"))["load_capture"]
    hidden = load(args.capture, count + 1)
    state = np.zeros(symbols["STATE_ELEMENTS"], np.float32)
    output = np.empty(hidden.shape[-1], np.float32)
    frames = []
    for window, source in enumerate(hidden):
        active = window > 0
        mixer.dispatch(args.layer, source, state.ctypes.data, output.ctypes.data, state.ctypes.data)
        if active:
            groups = tuple(observed[index] for index in sorted(observed))
            if len(groups) * head_count != 48:
                raise ValueError("the reference did not dispatch all 48 Olala heads")
            projected = groups[0][0]
            coeff, incoming, carry, expected, last_carry, private = (
                np.concatenate(columns) for columns in zip(*(group[1:] for group in groups), strict=True))
            frames.append((projected, coeff, incoming, carry, expected, last_carry, private.reshape(-1)))
            observed.clear()
    return frames


def bench(args):
    symbols = run_path(str(SCRIPTS / "mamba-live-worker.py"))
    with iron.set_current_device(NPU2()), ExitStack() as stack:
        frames = capture(args, symbols, stack, 2)
        context = HRXContext.get()
        binding = symbols["memory_binding"]
        handles = {}
        for stage, lanes in (("qk", 8), ("state", 8), ("state", 12), ("state", 16)):
            path = args.output / f"{stage}-{lanes}"
            exe = context.create_executable(path.with_suffix(".xclbin").read_bytes(),
                                             path.with_suffix(".txn").read_bytes(), "MLIR_AIE")
            stack.callback(context.release_executable, exe)
            handles[stage, lanes] = exe, context.lookup_export(exe, "MLIR_AIE")

        def execute(stage, lanes, args):
            begin = perf_counter_ns()
            context.dispatch(*handles[stage, lanes], args)
            context.synchronize()
            return perf_counter_ns() - begin

        for index, (projected, coeff, state, carry, expected, last_carry, private) in enumerate(frames):
            x, p, initial, phase, sidecar = [iron.tensor(a, device="npu") for a in (projected, coeff, state, carry, private)]
            keys = iron.zeros((48 * 16 * 9216,), dtype=bfloat16, device="npu")
            out_carry = iron.zeros((48 * 640,), dtype=np.float32, device="npu")
            result = iron.zeros((48 * 2 * 32 * 256,), dtype=np.float32, device="npu")
            for tensor in (x, p, initial, phase, sidecar, keys, out_carry, result):
                tensor._sync_to_device()
            qk = tuple(map(binding, (x, p, phase, keys, out_carry)))
            recurrence = tuple(map(binding, (keys, sidecar, initial, result)))
            for block, lanes in enumerate((8, 12, 16, 16, 12, 8)):
                timings = []
                print(json.dumps({"window": index, "lanes": lanes, "block": block, "begin": True}), flush=True)
                for sample in range(args.samples + 2):
                    qk_ns = execute("qk", 8, qk)
                    rec_ns = execute("state", lanes, recurrence)
                    if sample >= 2:
                        timings.append((qk_ns, rec_ns))
                result._sync_from_device()
                out_carry._sync_from_device()
                np.testing.assert_array_equal(result.data.view(np.uint32), expected.view(np.uint32))
                np.testing.assert_array_equal(out_carry.data.view(np.uint32), last_carry.view(np.uint32))
                print(json.dumps({"window": index, "lanes": lanes, "block": block,
                                  "median_ns": [median(values) for values in zip(*timings)],
                                  "samples_ns": timings, "bit_exact": True}), flush=True)


def compare_local(args):
    reference = json.loads((args.reference / "manifest.json").read_text())
    if (reference["lanes"], reference["waves"], reference["projection_columns"]) != (6, 4, 2):
        raise ValueError("the L1 experiment requires the resident 8/24 control")
    symbols = run_path(str(SCRIPTS / "mamba-live-worker.py"))
    with iron.set_current_device(NPU2()), ExitStack() as stack:
        frames = capture(args, symbols, stack, 2)
        context = HRXContext.get()
        binding = symbols["memory_binding"]
        candidate = args.output / f"local-{args.local_lanes}"
        if args.rms_on_peer:
            peer = args.output / f"local-peer-{args.local_lanes}"
        paths = [("reference", args.reference / "resident.xclbin", args.reference / "rec.txn"),
                 ("local", candidate.with_suffix(".xclbin"), candidate.with_suffix(".txn"))]
        if args.rms_on_peer:
            paths.append(("peer", peer.with_suffix(".xclbin"), peer.with_suffix(".txn")))
        handles = {}
        for tag, image, transaction in paths:
            exe = context.create_executable(image.read_bytes(), transaction.read_bytes(), "MLIR_AIE")
            stack.callback(context.release_executable, exe)
            handles[tag] = exe, context.lookup_export(exe, "MLIR_AIE")
        for index, (projected, coeff, state, carry, expected, last_carry, private) in enumerate(frames):
            x = iron.tensor(projected, device="npu")
            sets = {}
            for tag, heads in (("reference", 24), ("local", 48)):
                commands = []
                buffers = []
                for start in range(0, 48, heads):
                    stop = start + heads
                    side = private.reshape(48, 16, -1)[start:stop]
                    if tag == "reference":
                        side = side.reshape(4, 6, 16, -1).transpose(0, 2, 1, 3).copy()
                    array = [coeff.reshape(48, -1)[start:stop], side.reshape(-1),
                             state.reshape(48, -1)[start:stop], carry.reshape(48, -1)[start:stop]]
                    inputs = [iron.tensor(np.ascontiguousarray(data), device="npu") for data in array]
                    outputs = [iron.zeros((heads * 2 * 32 * 256,), dtype=np.float32, device="npu"),
                               iron.zeros((heads * 640,), dtype=np.float32, device="npu")]
                    for tensor in (x, *inputs, *outputs):
                        tensor._sync_to_device()
                    commands.append(tuple(map(binding, (x, *inputs, *outputs))))
                    buffers.append((inputs, outputs))
                sets[tag] = commands, buffers
            if args.rms_on_peer:
                sets["peer"] = sets["local"]
            arms = tuple(handles)
            for block, tag in enumerate((*arms, *reversed(arms))):
                print(json.dumps({"window": index, "arm": tag, "block": block, "begin": True}), flush=True)
                commands, buffers = sets[tag]
                timings = []
                for sample in range(args.samples + 2):
                    begin = perf_counter_ns()
                    for command in commands:
                        context.dispatch(*handles[tag], command)
                        context.synchronize()
                    if sample >= 2:
                        timings.append(perf_counter_ns() - begin)
                parts = ([], [])
                for _, outputs in buffers:
                    for part, tensor in zip(parts, outputs, strict=True):
                        tensor._sync_from_device()
                        part.append(tensor.data.view(np.uint32))
                for part, control in zip(parts, (expected, last_carry), strict=True):
                    np.testing.assert_array_equal(np.concatenate(part), control.view(np.uint32))
                print(json.dumps({"window": index, "arm": tag, "block": block, "median_ns": median(timings),
                                  "samples_ns": timings, "bit_exact": True}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("output", "model", "projection-bundle", "output-bundle", "private-library", "ggml-library",
                 "state-library", "selective-library", "artifacts", "capture", "reference"):
        parser.add_argument("--" + path, type=Path, required=path == "output")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--local-lanes", type=int, choices=(8, 12), help="compile or compare the L1 handoff")
    parser.add_argument("--rms-on-peer", action="store_true", help="reuse a V32 core for the RMS before each block")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--samples", type=int, default=6)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT / ".work"):
        parser.error("--output must be inside .work")
    if args.rms_on_peer and not args.local_lanes:
        parser.error("--rms-on-peer requires a local placement")
    if args.compile_only:
        args.output.mkdir(parents=True, exist_ok=True)
        compile_graphs(args.output, args.local_lanes, args.rms_on_peer)
    else:
        if any(value is None for value in (args.model, args.projection_bundle, args.output_bundle,
                                            args.private_library, args.ggml_library, args.state_library,
                                            args.selective_library, args.artifacts, args.capture, args.reference)):
            parser.error("the replay requires the mixer artifacts and Olala activations")
        if args.local_lanes:
            compare_local(args)
        else:
            bench(args)


if __name__ == "__main__":
    main()
