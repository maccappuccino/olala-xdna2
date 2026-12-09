"""Measure equal-volume BF16 output over direct and MemTile-forwarded paths."""

import json
from pathlib import Path
from statistics import median
from tempfile import mkdtemp
from time import perf_counter_ns

import aie.iron as iron
from aie.dialects.aie import get_target_model
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, ExternalFunction, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.utils.trace import TraceConfig
from aie.utils.trace.events import CoreEvent
from ml_dtypes import bfloat16
import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "src/mamba_output_probe.cc"
CHUNK = 1024
ELEMENTS = 512 * 7680


@iron.jit
def drain(output: Out, *, columns: CompileTime[int], forwarded: CompileTime[bool], joined: CompileTime[bool], trace_config: CompileTime[TraceConfig | None] = None):
    lanes = 2 * columns
    physical_columns = get_target_model(NPU2().resolve()).columns()
    per_lane = ELEMENTS // (2 * physical_columns)
    if per_lane % CHUNK:
        raise ValueError("Output volume must divide into full FIFO objects")
    chunk_type = np.ndarray[(CHUNK,), np.dtype[bfloat16]]
    label_type = np.ndarray[(1,), np.dtype[np.int32]]
    source = ExternalFunction("mamba_output_probe", source_file=str(SOURCE),
                              arg_types=[chunk_type, label_type], compile_flags=["-O3"])

    def emit(send, label, fill):
        for _ in range_(per_lane // CHUNK // (2 if joined else 1)):
            tile = send.acquire(1)
            fill(tile, label)
            send.release(1)

    workers, drains = [], []
    for column in range(columns):
        for row in range(2):
            lane = column * 2 + row
            if joined:
                result_type = np.ndarray[(2 * CHUNK,), np.dtype[bfloat16]]
                result = ObjectFifo(result_type, depth=2)
                sources = result.prod().join(
                    [0, CHUNK], tile=Tile(column, 1), obj_types=[chunk_type, chunk_type]
                )
                producers = [source_fifo.prod() for source_fifo in sources]
            else:
                fifo = ObjectFifo(chunk_type, depth=2)
                result = fifo.cons().forward(tile=Tile(column, 1)) if forwarded else fifo
                producers = [fifo.prod()]
            for source_row, producer in enumerate(producers):
                number = 2 * lane + source_row + 1 if joined else lane + 1
                label = Buffer(label_type, initial_value=np.array([number], dtype=np.int32))
                core_row = 2 + (2 * row + source_row if joined else row)
                workers.append(Worker(emit, [producer, label, source], tile=Tile(column, core_row)))
            drains.append(result.cons(tile=Tile(column, 0)))

    def transfers(buffer, *handles):
        pattern = TensorAccessPattern.full((lanes, per_lane))
        for lane, handle in enumerate(handles):
            handle.drain(buffer, pattern[lane], wait=True)

    host_type = np.ndarray[(lanes * per_lane,), np.dtype[bfloat16]]
    runtime = Runtime(transfers, [host_type, *drains])
    program = Program(NPU2(), runtime, workers=workers)
    if trace_config is not None:
        program.enable_trace(trace_config.trace_size, workers=[workers[len(workers) // 2]],
                             coretile_events=[CoreEvent.LOCK_STALL, CoreEvent.MEMORY_STALL],
                             egress_shim_col=physical_columns - 1)
    return program.resolve_program()


def measure_output_paths():
    device = NPU2()
    columns = get_target_model(device.resolve()).columns()
    lanes = 2 * columns
    expected = np.arange(1, lanes + 1)
    with iron.set_current_device(device):
        output = iron.zeros((ELEMENTS,), dtype=bfloat16, device="npu")
        for label, forwarded, joined in (
            ("direct-before", False, False), ("memtile", True, False),
            ("memtile-join", False, True), ("direct-after", False, False),
        ):
            settings = dict(columns=columns, forwarded=forwarded, joined=joined)
            drain.specialize(**settings).compile()
            for _ in range(3):
                drain(output, **settings)
            samples = []
            for _ in range(100):
                start = perf_counter_ns()
                drain(output, **settings)
                samples.append(perf_counter_ns() - start)
            raw = output.numpy().reshape(lanes, -1)
            if joined:
                raw = raw.reshape(lanes, -1, 2, CHUNK)
                ids = np.arange(1, 2 * lanes + 1).reshape(lanes, 1, 2, 1)
            else:
                ids = expected[:, None]
            np.testing.assert_array_equal(raw, np.broadcast_to(ids, raw.shape))
            us = median(samples) / 1000
            print(json.dumps({"operator": label, "lanes": lanes, "output_bytes": ELEMENTS * 2,
                              "median_us": us, "output_GB_s": ELEMENTS * 2 / us / 1000}), flush=True)


def trace_output_join():
    import os

    directory = Path(mkdtemp(prefix="mamba-output-trace-", dir=os.environ["TMPDIR"]))
    device = NPU2()
    physical_columns = get_target_model(device.resolve()).columns()
    columns = physical_columns - 1
    elements = ELEMENTS // physical_columns * columns
    config = TraceConfig(trace_size=1 << 20, trace_file=str(directory / "trace.txt"))
    from hrx_trace import capture, summarize

    with iron.set_current_device(device):
        output = iron.zeros((elements,), dtype=bfloat16, device="npu")
        specialized = drain.specialize(columns=columns, forwarded=False, joined=True, trace_config=config)
        paths = capture(specialized, config, output)
        raw = output.numpy().reshape(2 * columns, -1, 2, CHUNK)
        ids = np.arange(1, 4 * columns + 1).reshape(2 * columns, 1, 2, 1)
        np.testing.assert_array_equal(raw, np.broadcast_to(ids, raw.shape))
    print(json.dumps({"operator": "memtile-join-trace", "paths": [str(path) for path in paths],
                      "summary": [summarize(path) for path in paths]}), flush=True)
