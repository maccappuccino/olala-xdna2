"""Measure CPU work overlapped with a submitted chain of routed Olala experts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes
import json
import math
import os
from runpy import run_path
from pathlib import Path
from statistics import median
from threading import Event
from time import perf_counter_ns

from aie.utils.hostruntime.hrxruntime._bindings import _check, lib
from aie.utils.hostruntime.hrxruntime.context import HRXContext
from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from gguf import GGUFReader, dequantize
from iron.operators import GEMV
from ml_dtypes import bfloat16
import numpy as np


@iron.jit
def relu2(src: In, dst: Out, *, elements: CompileTime[int]):
    ty = np.ndarray[(elements,), np.dtype[bfloat16]]
    inputs = ObjectFifo(ty, name="relu2_input", depth=1)
    outputs = ObjectFifo(ty, name="relu2_output", depth=1)
    kernel = ExternalFunction("expert_relu2",
                              source_file=str(Path(__file__).resolve().parents[1] / "src/expert_relu2.cc"),
                              arg_types=[ty, ty], compile_flags=["-O3", f"-DELEMENTS={elements}"])

    def core(src, dst, run):
        run(src.acquire(1), dst.acquire(1))
        src.release(1)
        dst.release(1)

    def transfer(src, dst, input_fifo, output_fifo):
        input_fifo.fill(src)
        output_fifo.drain(dst, wait=True)

    worker = Worker(core, fn_args=[inputs.cons(), outputs.prod(), kernel])
    runtime = Runtime(transfer, [ty, ty, inputs.prod(), outputs.cons()])
    return Program(NPU2(), runtime, workers=[worker]).resolve_program()


@iron.jit
def expert_ffn(src: In, weights: In, result: Out, *, latent: CompileTime[int],
               hidden: CompileTime[int], count: CompileTime[int], payload: CompileTime[int],
               group: CompileTime[int] = 1):
    up_records = hidden // (payload // latent)
    down_rows = payload // hidden
    down_records = latent // down_rows
    record_words = payload + 32
    records = up_records + down_records
    activation_type = np.ndarray[(latent * group,), np.dtype[bfloat16]]
    weight_type = np.ndarray[(record_words,), np.dtype[bfloat16]]
    hidden_type = np.ndarray[(hidden * group,), np.dtype[bfloat16]]
    out_type = np.ndarray[(down_rows * group,), np.dtype[np.float32]]
    activation = [ObjectFifo(activation_type, name=f"x_{i}", depth=1) for i in range(count)]
    weight = [ObjectFifo(weight_type, name=f"w_{i}", depth=2) for i in range(count)]
    output = [ObjectFifo(out_type, name=f"y_{i}", depth=2) for i in range(count)]
    kernel = ExternalFunction("expert_ffn", source_file=str(Path(__file__).resolve().parents[1] / "src/expert_ffn.cc"),
                              arg_types=[activation_type, weight_type, hidden_type, out_type],
                              compile_flags=["-O3", f"-DLATENT={latent}", f"-DHIDDEN={hidden}", f"-DPAYLOAD={payload}",
                                             f"-DTOKEN_GROUP={group}"])

    def core(src, w, dst, intermediate, scratch, run):
        x = src.acquire(1)
        for _ in range_(up_records):
            run(x, w.acquire(1), intermediate, scratch)
            w.release(1)
        for _ in range_(down_records):
            run(x, w.acquire(1), intermediate, dst.acquire(1))
            w.release(1)
            dst.release(1)
        src.release(1)

    workers = [Worker(core, fn_args=[activation[i].cons(), weight[i].cons(), output[i].prod(),
                                     Buffer(type=hidden_type), Buffer(type=out_type), kernel],
                      tile=Tile(i, 2)) for i in range(count)]

    def slice_expert(expert, width):
        return TensorAccessPattern((count, width), expert * width, [1, 1, 1, width], [0, 0, 0, 1])

    def transfer(src, weights, result, *handles):
        for i in range(count):
            handles[i].fill(src, slice_expert(i, latent * group))
            handles[count + i].fill(weights, slice_expert(i, records * record_words))
        for i in range(count):
            handles[2 * count + i].drain(result, slice_expert(i, latent * group), wait=True)

    types = [np.ndarray[(count * width,), dtype] for width, dtype in
             ((latent * group, np.dtype[bfloat16]), (records * record_words, np.dtype[bfloat16]),
              (latent * group, np.dtype[np.float32]))]
    runtime = Runtime(transfer, types
                      + [fifo.prod(tile=Tile(i, 0)) for i, fifo in enumerate(activation)]
                      + [fifo.prod(tile=Tile(i, 0)) for i, fifo in enumerate(weight)]
                      + [fifo.cons(tile=Tile(i, 0)) for i, fifo in enumerate(output)])
    return Program(NPU2(), runtime, workers=workers).resolve_program()


def pack_ffn(up, down, payload):
    matrices = []
    for stage, weights in enumerate((up, down)):
        experts, rows, width = weights.shape
        rows_per_record = payload // width
        if rows % rows_per_record:
            raise ValueError(f"unsupported expert matrix shape: {weights.shape}")
        records = np.zeros((experts, rows // rows_per_record, payload + 32), dtype=bfloat16)
        headers = records.view(np.uint16)
        headers[..., 0] = np.arange(0, rows, rows_per_record)
        headers[..., 1] = stage
        records[..., 32:] = weights.reshape(experts, -1, payload)
        matrices.append(records)
    return np.concatenate(matrices, axis=1).ravel()


def bound_ffn(stack, context, up, down, activation, group=1):
    count, hidden, latent = up.shape
    payload = 4 * math.lcm(latent, hidden)
    with iron.set_current_device(NPU2()):
        xclbin, txn = expert_ffn.specialize(latent=latent, hidden=hidden, count=count,
                                          payload=payload, group=group).compile()
    executable = context.create_executable(Path(xclbin).read_bytes(), Path(txn).read_bytes(), "MLIR_AIE")
    stack.callback(context.release_executable, executable)
    ordinal = context.lookup_export(executable, "MLIR_AIE")
    weights = HRXTensor(pack_ffn(up, down, payload))
    result = HRXTensor((count, latent * group), dtype=np.float32)

    def record(*_):
        tensors = (activation, weights, result)
        context.dispatch(executable, ordinal, [(t.buffer_object(), 0, t.nbytes_alloc()) for t in tensors])

    def collect():
        context.synchronize()
        data = result.numpy()
        if group == 1:
            return data.copy()
        down_rows = payload // hidden
        return data.reshape(count, latent // down_rows, group, down_rows).transpose(0, 2, 1, 3).copy().reshape(count, group, latent)

    return record, collect


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def cpu_experts(up, down, x):
    hidden = (up @ x[..., None])[..., 0].astype(bfloat16).astype(np.float32)
    activated = (np.maximum(hidden, 0) ** 2).astype(bfloat16).astype(np.float32)
    return (down @ activated[..., None])[..., 0].astype(bfloat16).astype(np.float32)


def ggml_cpu_reference(path, latent, hidden):
    library = ctypes.CDLL(str(path))
    library.ggml_cpu_init.argtypes = []
    library.ggml_cpu_init.restype = None
    library.ggml_cpu_init()
    function = library.cpu_expert_reference
    address = ctypes.c_void_p
    function.argtypes = [address, address, address, ctypes.c_int, ctypes.c_int, ctypes.c_int, address]
    function.restype = None

    def run(up, down, x):
        y = np.empty((len(up), latent), dtype=np.float32)
        function(up.ctypes.data, down.ctypes.data, x.ctypes.data, len(up), latent, hidden, y.ctypes.data)
        return y

    return run


def bind_stream_calls():
    flush = lib._cdll.hrx_stream_flush
    flush.argtypes = [ctypes.c_void_p]
    flush.restype = ctypes.c_void_p
    query = lib._cdll.hrx_stream_query
    query.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_bool)]
    query.restype = ctypes.c_void_p
    wait = lib._cdll.hrx_stream_wait
    wait.argtypes = [ctypes.c_void_p]
    wait.restype = ctypes.c_void_p
    return flush, query, wait


def memory_contention(pool, slot, context, flush, query, wait, size_mib):
    source = np.full(size_mib << 20, 17, dtype=np.uint8)
    target = np.empty_like(source)
    samples = []

    def copy(started):
        begin = perf_counter_ns()
        started.set()
        np.copyto(target, source)
        return (perf_counter_ns() - begin) / 1000

    for iteration in range(27):
        row = {}
        variants = ("copy", "npu", "contended")
        for variant in variants[::(-1 if iteration % 2 else 1)]:
            started = Event()
            if variant == "copy":
                row["copy_us"] = pool.submit(copy, started).result()
                continue
            slot[4](0, None)
            begin = perf_counter_ns()
            _check(flush(context.stream), "hrx_stream_flush")
            submitted = perf_counter_ns()
            if variant == "contended":
                future = pool.submit(copy, started)
                started.wait()
                complete = ctypes.c_bool()
                _check(query(context.stream, ctypes.byref(complete)), "hrx_stream_query")
                row["pending_at_copy"] = not complete.value
            _check(wait(context.stream), "hrx_stream_wait")
            elapsed = (perf_counter_ns() - submitted) / 1000
            row[f"{variant}_wait_us"] = elapsed
            row[f"{variant}_submit_us"] = (submitted - begin) / 1000
            if variant == "contended":
                row["contended_copy_us"] = future.result()
        if iteration >= 2:
            samples.append(row)
    if not np.array_equal(target, source):
        raise RuntimeError("memory copy verification failed")
    return {"copy_mib": size_mib, "samples": samples,
            "pending_at_copy": sum(row["pending_at_copy"] for row in samples),
            "median": {key: median(row[key] for row in samples)
                       for key in samples[0] if key.endswith("_us")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--pilot-cpu", type=int)
    parser.add_argument("--worker-cpu", type=int)
    parser.add_argument("--fused-relu2", action="store_true")
    parser.add_argument("--fused-ffn", action="store_true")
    parser.add_argument("--memory-mib", type=int, default=0)
    parser.add_argument("--cpu-library", type=Path)
    args = parser.parse_args()
    if args.worker_cpu is not None and args.worker_cpu == args.pilot_cpu:
        parser.error("use distinct CPU numbers for the pilot and a separate worker")
    if args.memory_mib and (args.memory_mib < 1 or args.worker_cpu is None or not args.fused_ffn):
        parser.error("--memory-mib requires a positive size, a separate CPU worker and --fused-ffn")
    if args.pilot_cpu is not None:
        os.sched_setaffinity(0, {args.pilot_cpu})
    reader = GGUFReader(args.model)
    tensors = {tensor.name: tensor for tensor in reader.tensors}

    def weight(suffix):
        tensor = tensors["blk.0." + suffix]
        return dequantize(tensor.data, tensor.tensor_type)

    router = weight("ffn_gate_inp.weight")
    bias = weight("exp_probs_b")
    latent = weight("ffn_latent_down.weight")
    arch = reader.get_field("general.architecture").contents()
    route_scale = reader.get_field(f"{arch}.expert_weights_scale").contents()
    count = reader.get_field(f"{arch}.expert_used_count").contents()
    up = tensors["blk.0.ffn_up_exps.weight"]
    down = tensors["blk.0.ffn_down_exps.weight"]
    cpu_projection = cpu_experts
    if args.cpu_library is not None:
        if up.tensor_type.name != "Q8_0" or down.tensor_type.name != "Q6_K":
            parser.error("the GGML CPU control requires Safe2 Q8_0-up and Q6_K-down weights")
        cpu_projection = ggml_cpu_reference(args.cpu_library, *map(int, up.shape[:2]))
    npu_count = count // 2
    if not args.fused_ffn:
        operators = [GEMV(M=int(t.shape[1]), K=int(t.shape[0]), num_batches=npu_count) for t in (up, down)]
        chain = run_path(str(Path(__file__).with_name("moe-projection.py")))["expert_chain"]
    rng = np.random.default_rng(42)
    slots = []
    modes = ("cpu_only", "serial", "overlap", "double_buffer")
    if not args.fused_ffn:
        modes += ("split_serial", "split_overlap")
    records = {mode: [] for mode in modes}
    context = HRXContext.get()
    flush, query, wait = bind_stream_calls()

    def compile_relu2(elements):
        with iron.set_current_device(NPU2()):
            return relu2.specialize(elements=elements).compile()

    with ExitStack() as stack:
        pool = None
        if args.worker_cpu is not None:
            pool = stack.enter_context(ThreadPoolExecutor(
                max_workers=1, initializer=lambda: os.sched_setaffinity(0, {args.worker_cpu})))
        for _ in range(2):
            x = rng.standard_normal(router.shape[1], dtype=np.float32)
            prob = sigmoid(router @ x)
            ids = np.argsort(-(prob + bias), kind="stable")[:count]
            coef = prob[ids] / max(float(np.sum(prob[ids])), 2 ** -14) * route_scale
            latent_activation = latent @ x
            x_latent = np.tile(latent_activation.astype(bfloat16), (count, 1))
            u, d = (dequantize(t.data[ids], t.tensor_type).astype(bfloat16) for t in (up, down))
            npu_input = HRXTensor(x_latent[:npu_count].copy())
            if args.fused_ffn:
                record, collect = bound_ffn(stack, context, u[:npu_count], d[:npu_count], npu_input)
            else:
                npu_weights = [HRXTensor(w[:npu_count].copy()) for w in (u, d)]
                record, collect = stack.enter_context(chain(
                    operators, npu_weights, npu_input, split=True,
                    fused_relu2=compile_relu2 if args.fused_relu2 else None,
                ))
            if args.cpu_library is None:
                cpu_args = tuple(w.astype(np.float32) for w in (u, d, x_latent))
            else:
                cpu_args = (np.ascontiguousarray(up.data[ids]), np.ascontiguousarray(down.data[ids]),
                            np.tile(latent_activation, (count, 1)))
            reference = coef @ cpu_projection(*cpu_args)
            slots.append((ids, coef, x_latent, npu_input, record, collect, cpu_args, reference))

        if args.memory_mib:
            print(json.dumps(memory_contention(pool, slots[0], context, flush, query, wait, args.memory_mib),
                             indent=2))
            return

        def prepare(slot):
            _, _, x, dst, *_ = slot
            dst.data[:] = x[:npu_count]
            context.flush_range(dst.buffer_object(), 0, dst.nbytes_alloc())

        def cpu(slot, offset):
            arguments = tuple(array[offset:] for array in slot[-2])

            def execute():
                start = perf_counter_ns()
                y = cpu_projection(*arguments)
                return y, (perf_counter_ns() - start) / 1000

            return pool.submit(execute).result() if pool is not None else execute()

        for mode, samples in records.items():
            for repetition in range(27):
                slot = slots[repetition % len(slots)]
                _, coef, _, _, record, collect, _, reference = slot
                start = perf_counter_ns()
                row = {}
                if mode == "cpu_only":
                    out, row["cpu_us"] = cpu(slot, 0)
                else:
                    before_prepare = perf_counter_ns()
                    if mode != "double_buffer" or repetition == 0:
                        prepare(slot)
                    before_record = perf_counter_ns()
                    row["prepare_us"] = (before_record - before_prepare) / 1000
                    segmented = mode.startswith("split_")
                    record(0, 1 if segmented else None)
                    before_submit = perf_counter_ns()
                    row["record_us"] = (before_submit - before_record) / 1000
                    _check(flush(context.stream), "hrx_stream_flush")
                    submitted = perf_counter_ns()
                    row["submit_us"] = (submitted - before_submit) / 1000
                    if mode in ("serial", "split_serial"):
                        wait_start = perf_counter_ns()
                        if segmented:
                            _check(wait(context.stream), "hrx_stream_wait")
                            row["up_wait_us"] = (perf_counter_ns() - wait_start) / 1000
                        else:
                            npu = collect()
                            row["wait_and_read_us"] = (perf_counter_ns() - wait_start) / 1000
                        host, row["cpu_us"] = cpu(slot, npu_count)
                    else:
                        complete = ctypes.c_bool()
                        _check(query(context.stream, ctypes.byref(complete)), "hrx_stream_query")
                        pending_before = not complete.value
                        host, row["cpu_us"] = cpu(slot, npu_count)
                        if mode == "double_buffer":
                            preparing = perf_counter_ns()
                            prepare(slots[(repetition + 1) % len(slots)])
                            row["next_prepare_us"] = (perf_counter_ns() - preparing) / 1000
                        _check(query(context.stream, ctypes.byref(complete)), "hrx_stream_query")
                        row["pending_before_cpu"] = pending_before
                        row["pending_after_work"] = not complete.value
                        wait_start = perf_counter_ns()
                        if segmented:
                            _check(wait(context.stream), "hrx_stream_wait")
                            row["up_wait_us"] = (perf_counter_ns() - wait_start) / 1000
                        else:
                            npu = collect()
                            row["wait_and_read_us"] = (perf_counter_ns() - wait_start) / 1000
                    if segmented:
                        record(1)
                        remainder = perf_counter_ns()
                        npu = collect()
                        row["remaining_submit_wait_read_us"] = (perf_counter_ns() - remainder) / 1000
                    out = np.concatenate((npu, host), axis=0)
                result = coef @ out
                row["wall_us"] = (perf_counter_ns() - start) / 1000
                error = float(np.linalg.norm(result - reference) / np.linalg.norm(reference))
                if not error < 0.02:
                    raise RuntimeError(f"{mode}: routing-weighted relative L2 {error}")
                row["relative_l2"] = error
                if repetition >= 2:
                    samples.append(row)

    report = {}
    for mode, samples in records.items():
        report[mode] = {key: median(row[key] for row in samples)
                        for key in samples[0] if key.endswith("_us")}
        report[mode]["max_relative_l2"] = max(row["relative_l2"] for row in samples)
        for key in ("pending_before_cpu", "pending_after_work"):
            if key in samples[0]:
                report[mode][key] = sum(row[key] for row in samples)
    print(json.dumps({"routed_ids": [slot[0].tolist() for slot in slots], "npu_experts": npu_count,
                      "fused_relu2": args.fused_relu2, "fused_ffn": args.fused_ffn,
                      "cpu_backend": "ggml-q8-q6" if args.cpu_library else "numpy-bf16-reference",
                      "repetitions": 25, "profiles": report, "samples": records}, indent=2))


if __name__ == "__main__":
    main()
