"""Measure the 32 x 128 x 36 Olala QK correlation on a single AIE."""

import argparse
import json
from contextlib import contextmanager
from runpy import run_path
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.dialects.aie import DMAChannelDir
from aie.iron import (Acquire, Bd, Buffer, CompileTime, DmaChannel, ExternalFunction, Flow, In, Lock,
                      ObjectFifo, Out, Program, Release, Runtime, TaskGroup, TileDma, Worker)
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, NPU2Col4, Tile
from ml_dtypes import bfloat16
import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "src/mamba_block_correlation.cc"
QUERIES, DEPTH, KEYS, PADDED_KEYS = 32, 128, 36, 40
VALUES = 64


@iron.jit
def correlate(q: In, k: In, c: Out, *, native: CompileTime[bool],
              passes: CompileTime[int], reuse_query: CompileTime[bool], causal: CompileTime[bool], fused: CompileTime[bool], incoming_state: CompileTime[bool], update_state: CompileTime[bool], persistent: CompileTime[int] = 0, packed_dma: CompileTime[bool] = False, double_query: CompileTime[bool] = False, load_initial_state: CompileTime[bool] = False, reduced: CompileTime[bool] = False):
    gate_rows = QUERIES // 4 if update_state else QUERIES
    query_elements = QUERIES * DEPTH + (2 * gate_rows * PADDED_KEYS if causal else 0)
    value_width = VALUES // 2 if update_state else VALUES
    key_elements = PADDED_KEYS * (DEPTH + (value_width if fused else 0))
    if incoming_state:
        query_elements += 2 * QUERIES * 8
        if not persistent:
            key_elements += value_width * DEPTH * (2 if update_state else 1)
    if persistent:
        query_elements += 32
    output_width = value_width if fused else PADDED_KEYS
    if reduced:
        key_elements += QUERIES * value_width
    input_objects = persistent + int(load_initial_state)
    result_elements = (QUERIES // 4 if reduced else QUERIES) * output_width * (persistent if persistent else 1) + (value_width * DEPTH if update_state else 0)
    shape = [
        np.ndarray[(query_elements,), np.dtype[bfloat16]],
        np.ndarray[(key_elements,), np.dtype[bfloat16]],
        np.ndarray[(result_elements,), np.dtype[np.float32]],
    ]
    query, key, result = [ObjectFifo(ty, name=name, depth=2 if double_query and name == "query" else 1)
                          for ty, name in zip(shape, ("query", "key", "result"))]
    kernel = ExternalFunction("mamba_block_correlation", source_file=str(SOURCE), arg_types=shape,
                              compile_flags=["-O3", f"-DCORRELATION_PASSES={passes}", f"-DVALUE_WIDTH={value_width}", *(["-DNATIVE_BFP"] if native else []),
                                             *(["-DREUSE_QUERY"] if reuse_query else []),
                                             *(["-DCAUSAL_CORRELATION"] if causal else []),
                                             *(["-DFUSED_READOUT"] if fused else []),
                                             *(["-DINCOMING_STATE"] if incoming_state else []),
                                             *(["-DUPDATE_STATE"] if update_state else []),
                                             *([f"-DPERSISTENT_CHAIN={persistent}"] if persistent else []),
                                             *(["-DLOAD_INITIAL_STATE"] if load_initial_state else []),
                                             *(["-DREDUCED_READOUT"] if reduced else [])])

    def core(lhs, rhs, output, mmul):
        mmul(lhs.acquire(1), rhs.acquire(1), output.acquire(1))
        lhs.release(1)
        rhs.release(1)
        output.release(1)

    def chain(lhs, rhs, output, mmul):
        target = output.acquire(1)
        for _ in range_(input_objects):
            mmul(lhs.acquire(1), rhs.acquire(1), target)
            lhs.release(1)
            rhs.release(1)
        output.release(1)

    def transfer_pair(q_buffer, k_buffer, c_buffer, lhs, rhs, output):
        for i in range(input_objects):
            q_tap = TensorAccessPattern((input_objects, query_elements), i * query_elements,
                                        [1, 1, 1, query_elements], [0, 0, 0, 1])
            k_tap = TensorAccessPattern((input_objects, key_elements), i * key_elements,
                                        [1, 1, 1, key_elements], [0, 0, 0, 1])
            lhs.fill(q_buffer, q_tap)
            rhs.fill(k_buffer, k_tap)
        output.drain(c_buffer, wait=True)

    def transfer(q_buffer, k_buffer, c_buffer, lhs, rhs, output):
        lhs.fill(q_buffer)
        rhs.fill(k_buffer)
        output.drain(c_buffer, wait=True)

    worker = Worker(chain if persistent else core, [query.cons(), key.cons(), result.prod(), kernel])
    host_shape = shape
    if persistent:
        host_shape = [np.ndarray[(input_objects * query_elements,), np.dtype[bfloat16]],
                      np.ndarray[(input_objects * key_elements,), np.dtype[bfloat16]], shape[-1]]
    runtime = Runtime(transfer_pair if persistent and not packed_dma else transfer,
                      host_shape + [query.prod(), key.prod(), result.cons()])
    return Program(NPU2(), runtime, workers=[worker]).resolve_program()


def multicast_kernel(query_type, private_type, result_type, packed=False, dma_floor=False, private_first=False, zero_start=False, share_key=False, short_output=False, prepare_private=False, split_qk=False, direct_private=False, chain_blocks=4, resident_state_type=None, routed_floor=False, transport_floor=False, steps=8, tiled_state_update=False, two_acc_state_update=False, cache_v_state_update=False, pair_incoming_state=False):
    name = "mamba_split_qk" if split_qk else "mamba_block_correlation"
    if packed:
        name = "mamba_packed_head_prefix" if private_first else "mamba_packed_head"
    flags = ["-O3", "-DCORRELATION_PASSES=1", "-DVALUE_WIDTH=32",
                                           f"-DMAMBA_BLOCK_STEPS={steps}", "-DNATIVE_BFP", "-DREUSE_QUERY", "-DCAUSAL_CORRELATION",
                                           "-DFUSED_READOUT", "-DINCOMING_STATE", "-DUPDATE_STATE",
                                           f"-DPERSISTENT_CHAIN={chain_blocks}", "-DREDUCED_READOUT", "-DSHARED_QUERY",
                                           *(["-DSPLIT_QK_INPUT"] if split_qk else []),
                                           *(["-DLOAD_INITIAL_STATE"] if not zero_start else []),
                                           *(["-DPACKED_HEAD_INPUT"] if packed else []),
                                           *(["-DHEAD_DMA_FLOOR"] if dma_floor else []),
                                           *(["-DPACKED_PRIVATE_FIRST"] if private_first else []),
                                           *(["-DSHARE_KEY"] if share_key else []),
                                           *(["-DPREPARE_PRIVATE_PANEL"] if prepare_private else []),
                                           *(["-DDIRECT_PRIVATE"] if direct_private else []),
                                           *(["-DHEAD_DMA_SHORT"] if short_output else []),
                                           *(["-DUPDATE_STATE_REUSE_KEY"] if tiled_state_update else []),
                                           *(["-DUPDATE_STATE_TWO_ACC"] if two_acc_state_update else []),
                                           *(["-DUPDATE_STATE_CACHE_V"] if cache_v_state_update else []),
                                           *(["-DPAIR_INCOMING_STATE"] if pair_incoming_state else [])]
    if resident_state_type is not None:
        flags.append("-DSTREAM_READOUT")
        if routed_floor:
            flags.append("-DROUTED_RECURRENCE_FLOOR")
        if transport_floor:
            flags.append("-DROUTED_QK_FLOOR")
        # Compiled as distinct objects so each export is linked only once.
        return (
            ExternalFunction(name, source_file=str(SOURCE),
                             arg_types=[query_type, private_type, resident_state_type, result_type], compile_flags=flags),
            ExternalFunction("mamba_stream_state", source_file=str(SOURCE),
                             arg_types=[resident_state_type, result_type, np.int32],
                             compile_flags=["-O3", "-DVALUE_WIDTH=32", "-DSTREAM_STATE_ONLY", f"-DMAMBA_BLOCK_STEPS={steps}"]),
        )
    return ExternalFunction(name, source_file=str(SOURCE),
                            arg_types=[query_type, result_type] if packed else [query_type, private_type, result_type],
                            compile_flags=flags)


def run_head_fragment_chain(lhs, rhs, output, mmul):
    target = output.acquire(1)
    for _ in range_(5):
        mmul(lhs.acquire(1), rhs.acquire(1), target)
        lhs.release(1)
        rhs.release(1)
    output.release(1)


@iron.jit
def correlate_multicast(q: In, k0: In, k1: In, c0: Out, c1: Out, *,
                        staged: CompileTime[bool], duplicate: CompileTime[bool]):
    # Four eight-token blocks plus one initialization object.
    query_elements = QUERIES * DEPTH + 2 * (8 * PADDED_KEYS + QUERIES * 8) + 32
    fragment = VALUES // 2
    private_elements = 2 * fragment * DEPTH  # Full FP32 initial state fits in the same FIFO.
    result_elements = 32 * fragment + fragment * DEPTH
    query_type = np.ndarray[(query_elements,), np.dtype[bfloat16]]
    private_type = np.ndarray[(private_elements,), np.dtype[bfloat16]]
    result_type = np.ndarray[(result_elements,), np.dtype[np.float32]]
    query = ObjectFifo(query_type, name="shared_q", depth=1)
    second_query = ObjectFifo(query_type, name="duplicate_q", depth=1) if duplicate else None
    broadcast = query.cons().forward(tile=Tile(0, 1)) if staged else query
    inputs = [ObjectFifo(private_type, name=f"kv{i}", depth=1) for i in range(2)]
    outputs = [ObjectFifo(result_type, name=f"result{i}", depth=1) for i in range(2)]
    kernel = multicast_kernel(query_type, private_type, result_type)

    def transfer(q_buffer, k0_buffer, k1_buffer, c0_buffer, c1_buffer, qs, ks0, ks1, cs0, cs1):
        qs.fill(q_buffer)
        ks0.fill(k0_buffer)
        ks1.fill(k1_buffer)
        cs0.drain(c0_buffer, wait=True)
        cs1.drain(c1_buffer, wait=True)

    def transfer_duplicate(q_buffer, k0_buffer, k1_buffer, c0_buffer, c1_buffer, qs, qs1, ks0, ks1, cs0, cs1):
        window = 5 * query_elements
        first = TensorAccessPattern((2, window), 0, [1, 1, 1, window], [0, 0, 0, 1])
        second = TensorAccessPattern((2, window), window, [1, 1, 1, window], [0, 0, 0, 1])
        qs.fill(q_buffer, first)
        qs1.fill(q_buffer, second)
        ks0.fill(k0_buffer)
        ks1.fill(k1_buffer)
        cs0.drain(c0_buffer, wait=True)
        cs1.drain(c1_buffer, wait=True)

    query_sources = [broadcast, second_query if duplicate else broadcast]
    workers = [Worker(run_head_fragment_chain, [query_sources[i].cons(), inputs[i].cons(), outputs[i].prod(), kernel],
                      tile=Tile(i, 2)) for i in range(2)]
    full_q = np.ndarray[(5 * query_elements * (2 if duplicate else 1),), np.dtype[bfloat16]]
    full_k = np.ndarray[(5 * private_elements,), np.dtype[bfloat16]]
    handles = [query.prod(tile=Tile(0, 0)), inputs[0].prod(tile=Tile(0, 0)), inputs[1].prod(tile=Tile(1, 0)),
               outputs[0].cons(tile=Tile(0, 0)), outputs[1].cons(tile=Tile(1, 0))]
    if duplicate:
        handles.insert(1, second_query.prod(tile=Tile(1, 0)))
    runtime = Runtime(transfer_duplicate if duplicate else transfer,
                      [full_q, full_k, full_k, result_type, result_type, *handles])
    return Program(NPU2(), runtime, workers=workers).resolve_program()


@iron.jit
def correlate_head_batch(q: In, kv: In, c: Out, *, heads: CompileTime[int]):
    fragment = VALUES // 2
    query_elements = QUERIES * DEPTH + 2 * (8 * PADDED_KEYS + QUERIES * 8) + 32
    private_elements = 2 * fragment * DEPTH
    result_elements = (32 + DEPTH) * fragment
    columns = min(8, 2 * heads)
    rows = 2 * heads // columns
    query_lanes = columns // 2
    joined_output = rows > 2
    query_type = np.ndarray[(query_elements,), np.dtype[bfloat16]]
    private_type = np.ndarray[(private_elements,), np.dtype[bfloat16]]
    result_type = np.ndarray[(result_elements,), np.dtype[np.float32]]
    query_group = np.ndarray[(rows * query_elements,), np.dtype[bfloat16]]
    private_group = np.ndarray[(rows * private_elements,), np.dtype[bfloat16]]
    result_group = np.ndarray[(rows * result_elements,), np.dtype[np.float32]]
    queries = [ObjectFifo(query_group, name=f"q{i}", depth=1) for i in range(query_lanes)]
    inputs = [ObjectFifo(private_group, name=f"kv{i}", depth=1) for i in range(columns)]
    outputs = [ObjectFifo(result_group if joined_output else result_type, name=f"result{i}", depth=1)
               for i in range(columns if joined_output else columns * rows)]
    kernel = multicast_kernel(query_type, private_type, result_type)
    q_routes = [[fifo] for fifo in queries]
    k_routes = [[fifo] for fifo in inputs]
    out_routes = [[outputs[r * columns + i] for r in range(rows)] for i in range(columns)] if not joined_output else []
    if rows > 1:
        q_routes = [fifo.cons().split([r * query_elements for r in range(rows)], tile=Tile(2 * i, 1),
                                     obj_types=[query_type] * rows, depths=[1] * rows)
                    for i, fifo in enumerate(queries)]
        k_routes = [fifo.cons().split([r * private_elements for r in range(rows)], tile=Tile(i, 1),
                                     obj_types=[private_type] * rows, depths=[1] * rows)
                    for i, fifo in enumerate(inputs)]
    if joined_output:
        out_routes = [fifo.prod().join([r * result_elements for r in range(rows)], tile=Tile(i, 1),
                                      obj_types=[result_type] * rows, depths=[1] * rows)
                      for i, fifo in enumerate(outputs)]

    def transfer(q_buffer, kv_buffer, c_buffer, *ports):
        for i in range(query_lanes):
            width = 5 * rows * query_elements
            tap = TensorAccessPattern((query_lanes, width), i * width, [1, 1, 1, width], [0, 0, 0, 1])
            ports[i].fill(q_buffer, tap)
        for i in range(columns):
            width = 5 * rows * private_elements
            tap = TensorAccessPattern((columns, width), i * width, [1, 1, 1, width], [0, 0, 0, 1])
            ports[query_lanes + i].fill(kv_buffer, tap)
        output_lanes = columns if joined_output else columns * rows
        width = rows * result_elements if joined_output else result_elements
        for i in range(output_lanes):
            tap = TensorAccessPattern((output_lanes, width), i * width, [1, 1, 1, width], [0, 0, 0, 1])
            ports[query_lanes + columns + i].drain(c_buffer, tap, wait=True)

    workers = [Worker(run_head_fragment_chain,
                      [q_routes[i // 2][r].cons(), k_routes[i][r].cons(), out_routes[i][r].prod(), kernel],
                      tile=Tile(i, 2 + r)) for r in range(rows) for i in range(columns)]
    full_q = np.ndarray[(heads * 5 * query_elements,), np.dtype[bfloat16]]
    full_k = np.ndarray[(2 * heads * 5 * private_elements,), np.dtype[bfloat16]]
    full_c = np.ndarray[(2 * heads * result_elements,), np.dtype[np.float32]]
    handles = ([fifo.prod(tile=Tile(2 * i, 0)) for i, fifo in enumerate(queries)]
               + [fifo.prod(tile=Tile(i, 0)) for i, fifo in enumerate(inputs)]
               + [fifo.cons(tile=Tile(i % columns, 0)) for i, fifo in enumerate(outputs)])
    runtime = Runtime(transfer, [full_q, full_k, full_c, *handles])
    return Program(NPU2(), runtime, workers=workers).resolve_program()


@iron.jit
def correlate_packed_array(data: In, c: Out, *, rows: CompileTime[int], dma_floor: CompileTime[bool] = False):
    columns = 8
    fragment = VALUES // 2
    query_elements = QUERIES * DEPTH + 2 * (8 * PADDED_KEYS + QUERIES * 8) + 32
    private_elements = 2 * fragment * DEPTH
    input_elements = query_elements + private_elements
    output_elements = (32 + DEPTH) * fragment
    input_type = np.ndarray[(input_elements,), np.dtype[bfloat16]]
    output_type = np.ndarray[(output_elements,), np.dtype[np.float32]]
    lane_elements = rows * input_elements
    lane_input = np.ndarray[(lane_elements,), np.dtype[bfloat16]]
    lane_output = np.ndarray[(rows * output_elements,), np.dtype[np.float32]]
    inputs = [ObjectFifo(lane_input, name=f"packed_{column}", depth=1) for column in range(columns)]
    outputs = [ObjectFifo(lane_output, name=f"out_{column}", depth=1) for column in range(columns)]
    incoming = [fifo.cons().split([r * input_elements for r in range(rows)], tile=Tile(i, 1),
                                 obj_types=[input_type] * rows, depths=[1] * rows)
                for i, fifo in enumerate(inputs)]
    outgoing = [fifo.prod().join([r * output_elements for r in range(rows)], tile=Tile(i, 1),
                                 obj_types=[output_type] * rows, depths=[1] * rows)
                for i, fifo in enumerate(outputs)]
    kernel = multicast_kernel(input_type, None, output_type, packed=True, dma_floor=dma_floor)

    def core(source, output, mmul):
        target = output.acquire(1)
        for _ in range_(5):
            mmul(source.acquire(1), target)
            source.release(1)
        output.release(1)

    def transfer(source, result, *ports):
        input_width = 5 * lane_elements
        output_width = rows * output_elements
        for i in range(columns):
            tap = TensorAccessPattern((columns, input_width), i * input_width,
                                      [1, 1, 1, input_width], [0, 0, 0, 1])
            ports[i].fill(source, tap)
        for i in range(columns):
            tap = TensorAccessPattern((columns, output_width), i * output_width,
                                      [1, 1, 1, output_width], [0, 0, 0, 1])
            ports[columns + i].drain(result, tap, wait=True)

    workers = [Worker(core, [incoming[i][r].cons(), outgoing[i][r].prod(), kernel], tile=Tile(i, r + 2))
               for r in range(rows) for i in range(columns)]
    full_input = np.ndarray[(columns * 5 * lane_elements,), np.dtype[bfloat16]]
    full_output = np.ndarray[(columns * rows * output_elements,), np.dtype[np.float32]]
    handles = ([fifo.prod(tile=Tile(i, 0)) for i, fifo in enumerate(inputs)]
               + [fifo.cons(tile=Tile(i, 0)) for i, fifo in enumerate(outputs)])
    return Program(NPU2(), Runtime(transfer, [full_input, full_output, *handles]),
                   workers=workers).resolve_program()


@iron.jit
def correlate_shared_dma_array(data: In, c: Out, *, rows: CompileTime[int],
                               dma_floor: CompileTime[bool] = False, mem_slots: CompileTime[int] = 1, output_groups: CompileTime[int] = 1, zero_start: CompileTime[bool] = False, share_key: CompileTime[bool] = False, input_groups: CompileTime[int] = 1, short_output: CompileTime[bool] = False, columns: CompileTime[int] = 8,
                               floor_records: CompileTime[int] = 0, replay_records: CompileTime[int] = 1,
                               partitioned: CompileTime[bool] = False, prepare_private: CompileTime[bool] = False):
    runtime, workers = build_shared_dma_array(
        rows=rows, dma_floor=dma_floor, mem_slots=mem_slots, output_groups=output_groups,
        zero_start=zero_start, share_key=share_key, input_groups=input_groups,
        short_output=short_output, columns=columns, floor_records=floor_records,
        replay_records=replay_records, prepare_private=prepare_private)
    return Program(NPU2Col4() if partitioned else NPU2(), runtime, workers=workers).resolve_program()


def build_shared_dma_array(*, rows, dma_floor=False, mem_slots=1, output_groups=1,
                           zero_start=False, share_key=False, input_groups=1,
                           short_output=False, columns=8, floor_records=0,
                           replay_records=1, offset_columns=0, batch_count=1, prepare_private=False):
    host_records = floor_records if floor_records else (4 if zero_start else 5)
    records = host_records * replay_records
    fragment = VALUES // 2
    query_elements = QUERIES * DEPTH + 2 * (8 * PADDED_KEYS + QUERIES * 8) + 32
    private_elements = (PADDED_KEYS + QUERIES) * fragment if share_key else 2 * fragment * DEPTH
    if prepare_private:
        private_elements = (17 + 2 * 3 * 4) * fragment
    common_elements = query_elements + (PADDED_KEYS * DEPTH if share_key else 0)
    input_elements = common_elements + private_elements
    output_elements = 32 if short_output else (32 + DEPTH) * fragment
    pair_elements = 2 * private_elements + common_elements
    input_rows = rows // input_groups
    lane_elements = input_rows // 2 * pair_elements
    signal_elements = 32
    host_lane_elements = lane_elements + (input_rows - 1) * signal_elements
    input_type = np.ndarray[(input_elements,), np.dtype[bfloat16]]
    output_type = np.ndarray[(output_elements,), np.dtype[np.float32]]
    lane_input = np.ndarray[(lane_elements,), np.dtype[bfloat16]]
    output_rows = rows // output_groups
    lane_output = np.ndarray[(output_rows * output_elements,), np.dtype[np.float32]]
    kernel = multicast_kernel(input_type, None, output_type, packed=True, dma_floor=dma_floor, zero_start=zero_start, share_key=share_key, short_output=short_output, prepare_private=prepare_private)
    prefix_kernel = multicast_kernel(input_type, None, output_type, packed=True,
                                     dma_floor=dma_floor, private_first=True, zero_start=zero_start, share_key=share_key, short_output=short_output, prepare_private=prepare_private)
    outputs = [ObjectFifo(lane_output, name=f"out_{i}", depth=1)
               for i in range(columns * output_groups)]
    outgoing = [fifo.prod().join([r * output_elements for r in range(output_rows)],
                                 tile=Tile(i // output_groups + offset_columns, 1),
                                 obj_types=[output_type] * output_rows, depths=[1] * output_rows)
                for i, fifo in enumerate(outputs)]

    def core(source, filled, free, output, mmul):
        target = output.acquire(1)
        for _ in range_(records):
            filled.acquire()
            mmul(source, target)
            free.release()
        output.release(1)

    workers, ingress, dmas, flows = [], [], [], []
    for i in range(columns):
        mem = Tile(i + offset_columns, 1)
        channels = []
        groups = []
        for _ in range(input_groups):
            in_flow = Flow(Tile(i + offset_columns, 0), mem)
            ingress.append(in_flow)
            staging = [Buffer(lane_input, tile=mem) for _ in range(mem_slots)]
            free = [Lock(mem, init=input_rows * replay_records) for _ in range(mem_slots)]
            ready = [[Lock(mem, init=0) for _ in range(input_rows)] for _ in range(mem_slots)]
            groups.append((staging, free, ready))
            # Each hardware BD has one acquire and one release field.
            signal = Buffer(np.ndarray[(signal_elements,), np.dtype[bfloat16]], tile=mem)
            always = Lock(mem, init=0)
            arrivals = []
            for slot in range(mem_slots):
                arrivals.append(Bd(staging[slot], acquires=[Acquire(free[slot], input_rows * replay_records)],
                                   releases=[Release(ready[slot][0], replay_records)]))
                arrivals.extend(Bd(signal, acquires=[Acquire(always, 0, greater_equal=False)],
                                   releases=[Release(lock, replay_records)]) for lock in ready[slot][1:])
            channels.append(DmaChannel(DMAChannelDir.S2MM, in_flow.endpoint(mem), arrivals))
        for r in range(rows):
            worker_tile = Tile(i + offset_columns, r + 2)
            route = Flow(mem, worker_tile)
            flows.append(route)
            group, group_row = divmod(r, input_rows)
            staging, free, ready = groups[group]
            offset = group_row // 2 * pair_elements + group_row % 2 * private_elements
            tap = TensorAccessPattern((1, lane_elements), offset,
                                      [1, 1, 1, input_elements], [0, 0, 0, 1])
            channels.append(DmaChannel(DMAChannelDir.MM2S, route.endpoint(mem),
                                       [Bd(staging[slot], tap=tap, acquires=[Acquire(ready[slot][group_row])],
                                           releases=[Release(free[slot])]) for slot in range(mem_slots)]))
            panel = Buffer(input_type, tile=worker_tile)
            panel_free = Lock(worker_tile, init=1)
            panel_ready = Lock(worker_tile, init=0)
            dmas.append(TileDma(worker_tile, [
                DmaChannel(DMAChannelDir.S2MM, route.endpoint(worker_tile),
                           [Bd(panel, acquires=[Acquire(panel_free)], releases=[Release(panel_ready)])])
            ]))
            worker_kernel = prefix_kernel if r % 2 == 0 else kernel
            workers.append(Worker(core, [panel, panel_ready, panel_free, outgoing[i * output_groups + r // output_rows][r % output_rows].prod(), worker_kernel],
                                  tile=worker_tile))
        dmas.append(TileDma(mem, channels))

    def transfer(source, result, *ports):
        input_width = host_records * host_lane_elements
        output_width = output_rows * output_elements
        input_lanes = columns * input_groups
        output_lanes = columns * output_groups
        for batch in range(batch_count):
            group = TaskGroup() if batch_count > 1 else None
            for i in range(input_lanes):
                tap = TensorAccessPattern((batch_count * input_lanes, input_width),
                                          (batch * input_lanes + i) * input_width,
                                          [1, 1, 1, input_width], [0, 0, 0, 1])
                ingress[i].fill(source, tap=tap, group=group, wait=group is not None)
            for i in range(output_lanes):
                tap = TensorAccessPattern((batch_count * output_lanes, output_width),
                                          (batch * output_lanes + i) * output_width,
                                          [1, 1, 1, output_width], [0, 0, 0, 1])
                ports[i].drain(result, tap, wait=True, group=group)
            if group is not None:
                group.finish()

    full_input = np.ndarray[(batch_count * columns * input_groups * host_records * host_lane_elements,), np.dtype[bfloat16]]
    full_output = np.ndarray[(batch_count * columns * rows * output_elements,), np.dtype[np.float32]]
    runtime = Runtime(transfer, [full_input, full_output, *[fifo.cons(tile=Tile(i // output_groups + offset_columns, 0))
                                                           for i, fifo in enumerate(outputs)]])
    for flow in ingress + flows:
        runtime.add_flow(flow)
    for dma in dmas:
        runtime.add_tile_dma(dma)
    return runtime, workers


def pack_batch_inputs(records, lanes, blocks=5):
    """Pack each lane as five DMA objects, with one panel from each row per object."""
    rows = len(records) // lanes
    return np.stack(records).reshape(rows, lanes, blocks, -1).transpose(1, 2, 0, 3).copy().ravel()


def pack_shared_inputs(panels, groups, blocks):
    # A lane belongs to a column and one set of adjacent row pairs.
    columns = 8
    pairs_per_group = len(panels) // (columns * groups)
    packed = np.stack(panels).reshape(groups, pairs_per_group, columns, blocks, -1)
    packed = packed.transpose(2, 0, 3, 1, 4).copy().reshape(columns, groups, blocks, -1)
    signal_elements = (2 * pairs_per_group - 1) * 32
    return np.pad(packed, ((0, 0), (0, 0), (0, 0), (0, signal_elements))).ravel()


def pack_projected_dma(parts):
    """Write the two head pairs per column directly into the recurrence DMA layout."""
    batches, pairs, columns = 3, 2, 8
    _, blocks = parts[0].shape[:2]
    widths = [part.shape[-1] for part in parts]
    record = sum(widths)
    signal_elements = (2 * pairs - 1) * 32
    dma = np.empty((batches, columns, blocks, pairs * record + signal_elements), dtype=np.uint16)
    dma[..., -signal_elements:] = 0
    payload = dma[..., :pairs * record].reshape(batches, columns, blocks, pairs, record)
    offset = 0
    for part, width in zip(parts, widths):
        source = part.reshape(batches, pairs, columns, blocks, width).transpose(0, 2, 3, 1, 4)
        payload[..., offset:offset + width] = source
        offset += width
    return dma.ravel().view(bfloat16)


def pack(array):
    outer, rows, cols = array.shape[:-2], array.shape[-2], array.shape[-1]
    tiled = array.reshape(*outer, rows // 8, 8, cols // 8, 8).swapaxes(-3, -2)
    return tiled.copy().reshape(*outer, rows * cols)


def relative_l2(actual, expected):
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def read_dump(directory, tag, dimensions):
    path = directory / f"m_00_{tag}.bin"
    with path.open("rb") as stream:
        shape = tuple(np.fromfile(stream, dtype="<i4", count=4))
        payload = np.fromfile(stream, dtype="<f4")
    if shape != dimensions:
        raise ValueError(f"{path}: expected GGML shape {dimensions}, got {shape}")
    return payload.reshape(dimensions[::-1])


def measure_floor_variants(design, variants):
    """Report call wall time and HRX dispatch+wait, with switched and reused images."""
    switched = {name: [] for name in variants}
    warm = {name: [] for name in variants}

    def run(name, samples):
        source, target, settings = variants[name]
        start = perf_counter_ns()
        _, result = design(source, target, **settings)
        samples.append(((perf_counter_ns() - start) / 1000, result.npu_time / 1000))

    order = tuple(variants)
    for sample in range(10):
        offset = sample % len(order)
        for name in order[offset:] + order[:offset]:
            run(name, switched[name])
    for name in order:
        for _ in range(12):
            run(name, warm[name])
    return {
        name: {
            "rotating_wall_us": median(wall for wall, _ in switched[name][1:]),
            "rotating_hrx_us": median(hrx for _, hrx in switched[name][1:]),
            "warm_wall_us": median(wall for wall, _ in warm[name][3:]),
            "warm_hrx_us": median(hrx for _, hrx in warm[name][3:]),
        }
        for name in order
    }


def measure_full_layer(design, prepared):
    from aie.utils import DefaultNPURuntime

    # Prepare each executable before measuring submission and completion.
    runs = []
    for source, target, _, settings in prepared:
        handle, _ = design(source, target, **settings)
        runs.append((handle, [source, target]))
    sequential_wall, sequential_hrx = [], []
    chain_wall, chain_hrx = [], []
    for sample in range(12):
        start = perf_counter_ns()
        hrx_sum = 0
        for source, target, _, settings in prepared:
            _, result = design(source, target, **settings)
            hrx_sum += result.npu_time
        wall = (perf_counter_ns() - start) / 1000
        if sample >= 3:
            sequential_wall.append(wall)
            sequential_hrx.append(hrx_sum / 1000)
        start = perf_counter_ns()
        result = DefaultNPURuntime.run_chain(runs)
        wall = (perf_counter_ns() - start) / 1000
        if sample >= 3:
            chain_wall.append(wall)
            chain_hrx.append(result.npu_time / 1000)
    for _, target, expected, _ in prepared:
        target.data[:] = np.nan
    DefaultNPURuntime.run_chain(runs)
    for _, target, expected, _ in prepared:
        np.testing.assert_array_equal(target.numpy(), expected)
    return {
        "batches": len(prepared),
        "sequential_wall_us": median(sequential_wall),
        "sequential_hrx_us": median(sequential_hrx),
        "chain_wall_us": median(chain_wall),
        "chain_hrx_us": median(chain_hrx),
        "chain_bit_exact": True,
    }


def measure_projection_transition(design, prepared, bundle, hidden, static_weights):
    from aie.utils import DefaultNPURuntime
    from aie.utils.npukernel import NPUKernel

    tokens, hidden_size, projected = 128, 1536, 7680
    projection = NPUKernel(bundle / "mamba-flm-128.xclbin", bundle / "mamba-flm-128.txn",
                           num_host_bos=3)
    activations = np.zeros((tokens, hidden_size), dtype=bfloat16)
    activations[:len(hidden)] = hidden.astype(bfloat16)
    weights = np.fromfile(bundle / "layer-0.bfp16", dtype=np.uint8)
    if weights.size != hidden_size * projected * 9 // 8:
        raise ValueError(f"Unexpected FastFlowLM packed size {weights.size}")
    lhs = iron.tensor(activations.ravel(), device="npu")
    rhs = iron.tensor(weights, device="npu")
    output = iron.zeros((tokens * projected,), dtype=bfloat16, device="npu")
    projection_handle, _ = projection(lhs, rhs, output)
    projected_output = output.numpy().reshape(tokens, projected).copy()
    expected = activations[:8].astype(np.float32) @ static_weights.reshape(-1, hidden_size)[:64].T
    error = relative_l2(projected_output[:8, :64].astype(np.float32), expected)
    if error >= .03:
        raise ValueError(f"FastFlowLM sampled L2 error {error}")
    np.testing.assert_array_equal(projected_output[len(hidden):], 0)
    np.testing.assert_array_equal(projected_output[:, 7344:], 0)

    runs = []
    for source, target, _, options in prepared:
        handle, _ = design(source, target, **options)
        runs.append((handle, [source, target]))

    samples = {name: [] for name in ("projection_warm", "recurrence_warm", "projection_after_recurrence",
                                     "recurrence_after_projection", "recurrence_after_recurrence",
                                     "projection_then_layer_chain")}
    for iteration in range(12):
        projection(lhs, rhs, output)
        _, timing = projection(lhs, rhs, output)
        samples["projection_warm"].append(timing.npu_time / 1000)
        source, target, _, options = prepared[0]
        _, timing = design(source, target, **options)
        samples["recurrence_after_projection"].append(timing.npu_time / 1000)
        _, timing = design(source, target, **options)
        samples["recurrence_warm"].append(timing.npu_time / 1000)
        _, timing = projection(lhs, rhs, output)
        samples["projection_after_recurrence"].append(timing.npu_time / 1000)
        design(source, target, **options)
        for source, target, _, options in prepared[1:]:
            _, timing = design(source, target, **options)
            samples["recurrence_after_recurrence"].append(timing.npu_time / 1000)
        timing = DefaultNPURuntime.run_chain([(projection_handle, [lhs, rhs, output]), *runs])
        samples["projection_then_layer_chain"].append(timing.npu_time / 1000)

    # Revalidate from clean output buffers after the last mixed-image chain.
    output.data[:] = np.nan
    for _, target, _, _ in prepared:
        target.data[:] = np.nan
    DefaultNPURuntime.run_chain([(projection_handle, [lhs, rhs, output]), *runs])
    np.testing.assert_array_equal(output.numpy().reshape(tokens, projected), projected_output)
    for _, target, reference, _ in prepared:
        np.testing.assert_array_equal(target.numpy(), reference)
    return {
        "projection_tokens": tokens,
        "recurrence_tokens": 32,
        "projection_sample_relative_l2": error,
        "images_independently_validated": True,
        "hrx_median_us": {name: median(values[3:]) for name, values in samples.items()},
    }


@contextmanager
def build_partitioned_projection(after_projection=None, packet_input=False, columns=4, panel_drain=False, local_bc=None, two_rows=False):
    from collections import Counter
    from inspect import getsource
    from textwrap import dedent
    from unittest.mock import patch

    from aie.dialects._aie_enum_gen import AIETileType
    from aie.dialects.aie import Packet, Port, Transport
    from aie.iron.device import NPU2Col2
    from iron.common import Precision
    from iron.common.design.design import BuiltArray, OperatorDesign
    from iron.operators.flm import ProjectionGEMM
    from iron.operators.flm.gemm import op as projection_definition

    short_layout = run_path(str(Path(__file__).with_name("flm-short-shape.py")))["short_projection_layout"]
    allocated = Counter()

    def left_tile(col=None, row=None, *, tile_type=None, **options):
        if col is None:
            index = allocated[tile_type]
            allocated[tile_type] += 1
            if tile_type == AIETileType.CoreTile:
                col, row = index % columns, 2 + index // columns
            else:
                col, row = index, int(tile_type == AIETileType.MemTile)
        return Tile(col, row, tile_type=tile_type, **options)

    def projection_worker(core_fn, args, *, tile):
        if after_projection is None or (tile.col, tile.row) != (3, 2):
            return Worker(core_fn, args, tile=tile)
        next_core, next_args, iterations = after_projection
        if packet_input:
            # The SDK builds A's multicast with forward(), which does not
            # expose a Transport argument. Set the transport before resolution.
            activation_handle = args[5]
            activation_handle._object_fifo._transport = Transport.dma(packet=Packet(), out_of_order=True)
            activation_handle._end_port = Port.dma(0)
            next_args[0]._end_port = Port.dma(0)
        projection_arg_count = len(args)

        def run_phases(*combined):
            core_fn(*combined[:projection_arg_count])
            for _ in range_(iterations):
                next_core(*combined[projection_arg_count:])

        return Worker(run_phases, [*args, *next_args], tile=tile)

    def panel_tap(mega_col, column, original):
        first_row = original.offset // 7680
        band = mega_col * columns + column
        if band < 16:
            half, vector = divmod(band, 8)
            offset = (vector * 128 + first_row) * 128 + half * 64
            stride = 128
        else:
            stride = 6656
            offset = 128 * 1024 + first_row * stride + (band - 16) * 64
        return TensorAccessPattern((128 * 7680,), offset, original.sizes, (0, stride, 1))

    extra_workers = []

    def attach(column, half, raw):
        if local_bc is None:
            return raw
        return local_bc["attach"](column, half, raw, extra_workers)

    with short_layout(2 if columns == 2 or two_rows else 4):
        sequence = ProjectionGEMM.sequence
        build = ProjectionGEMM.build
        if local_bc is not None:
            source = dedent(getsource(build))
            hook = "c_l2l3_fifos.append((c, of_c))"
            if source.count(hook) != 1:
                raise RuntimeError("FastFlowLM SDK changed around the C FIFO")
            source = source.replace(hook, "c_l2l3_fifos.append((c, attach(c, h, of_c)))")
            if local_bc["omitted_lanes"]:
                binding = "self.C.bind([f.cons(tile=Tile(c, 0)) for c, f in c_l2l3_fifos])"
                if source.count(binding) != 1:
                    raise RuntimeError("FastFlowLM SDK changed around the C shim binding")
                source = source.replace(binding,
                    "connected = [f.cons(tile=Tile(c, 0)) if f is not None else None for c, f in c_l2l3_fifos]\n"
                    "    self.C.bind([end if end is not None else connected[0] for end in connected])")
            namespace = {}
            exec(compile(source,
                         projection_definition.__file__, "exec"),
                 {**vars(projection_definition), "Tile": left_tile, "attach": attach}, namespace)
            build = namespace["build"]
        if panel_drain:
            source = dedent(getsource(sequence))
            hook = "return C[half, row_blocks, :, mega_col * COLS + c]"
            if source.count(hook) != 1:
                raise RuntimeError("FastFlowLM SDK changed around the C drain")
            source = source.replace(hook, "return panel_tap(mega_col, c, C[half, row_blocks, :, mega_col * COLS + c])")
            if local_bc is not None:
                drain = "for c in range(active_cols):\n                last ="
                if source.count(drain) != 1:
                    raise RuntimeError("FastFlowLM SDK changed around the wave drain")
                source = source.replace(drain, "if mega_col < 4:\n                continue\n            " + drain)
                if local_bc["omitted_lanes"]:
                    half_loop = "for half in range(JOINS):\n                    task = self.C.drain("
                    if source.count(half_loop) != 1:
                        raise RuntimeError("FastFlowLM SDK changed around the C half drain")
                    omitted = tuple(sorted(local_bc["omitted_lanes"]))
                    source = source.replace(half_loop, "for half in range(JOINS):\n"
                                            f"                    if (c, half) in {omitted!r}:\n"
                                            "                        continue\n"
                                            "                    task = self.C.drain(")

            namespace = {}
            exec(compile(source, projection_definition.__file__, "exec"),
                 {**vars(projection_definition), "panel_tap": panel_tap}, namespace)
            sequence = namespace["sequence"]
        with (patch.object(ProjectionGEMM, "sequence", sequence),
              patch.object(ProjectionGEMM, "build", build),
              iron.set_current_device(NPU2Col2() if columns == 2 else NPU2Col4()),
              patch.object(projection_definition, "Tile", left_tile),
              patch.object(projection_definition, "Worker", projection_worker if after_projection is not None else Worker)):
            projection = ProjectionGEMM(M=128, K=1536, N=7680, precision=Precision.MEDIUM,
                                        bfp16_b=True, ct_k=128)
            array = BuiltArray(OperatorDesign(projection, full_elf=False))
            for column, endpoint in enumerate(array.op.A.handles):
                endpoint._shim_tile = Tile(column, 0)
            runtime = array.runtime(array, "projection_phase")
            yield runtime, [*array.workers, *extra_workers]


@iron.jit(aiecc_flags=["--reclaim-runtime-bds"])
def unified_projection_recurrence(a: In, weights: In, projected: Out, state_in: In, state_out: Out, *,
                                   batches: CompileTime[int], phase: CompileTime[str] = "both",
                                   prepare_private: CompileTime[bool] = False):
    with build_partitioned_projection() as (projection_runtime, projection_workers):
        recurrent_runtime, recurrent_workers = build_shared_dma_array(
            rows=4, columns=4, offset_columns=4, zero_start=True, share_key=True, batch_count=batches,
            prepare_private=prepare_private)
        runtimes = [projection_runtime, recurrent_runtime]
        if phase == "both":
            entries = Runtime.merge(runtimes, name="projection_recurrence")
        else:
            def phase_entry(index, name):
                def issue(calls):
                    runtime, arguments = calls[index]
                    runtime._seq_fn(*arguments)

                return Runtime.merge(runtimes, name=name, run=issue)

            entries = [phase_entry(0, "projection_only"), phase_entry(1, "recurrence_only")]
            # Both entry points share the first entry’s static DMA program.
            entries[1]._tile_dmas.clear()
        return Program(NPU2(), entries, workers=[*projection_workers, *recurrent_workers]).resolve_program()


def measure_unified_image(bundle, hidden, static_weights, prepared):
    from aie.utils.npukernel import NPUKernel

    hidden_size, projected = 1536, 7680
    inputs = np.zeros((128, hidden_size), dtype=bfloat16)
    inputs[:len(hidden)] = hidden.astype(bfloat16)
    lhs = iron.tensor(inputs.ravel(), device="npu")
    weights = np.fromfile(bundle / "layer-0.bfp16", dtype=np.uint8)
    rhs = iron.tensor(weights, device="npu")
    standalone = NPUKernel(bundle / "mamba-flm-128.xclbin", bundle / "mamba-flm-128.txn", num_host_bos=3)
    reference_out = iron.zeros((128 * projected,), dtype=bfloat16, device="npu")
    standalone(lhs, rhs, reference_out)
    reference_projection = reference_out.numpy().copy()
    reference_sample = inputs[:8].astype(np.float32) @ static_weights.reshape(-1, hidden_size)[:64].T
    error = relative_l2(reference_projection.reshape(128, projected)[:8, :64].astype(np.float32),
                        reference_sample)
    if error >= .03:
        raise ValueError(f"Unified projection sampled relative L2 error {error}")
    halves = [(in_part.copy(), out_part.copy()) for source, _, expected, _ in prepared
              for in_part, out_part in zip(np.split(source.numpy(), 2), np.split(expected, 2))]
    results = {}
    for batches in (1, len(halves)):
        projection_out = iron.zeros((128 * projected,), dtype=bfloat16, device="npu")
        recurrent_in = iron.tensor(np.concatenate([source for source, _ in halves[:batches]]), device="npu")
        expected = np.concatenate([target for _, target in halves[:batches]])
        recurrent_out = iron.tensor(np.full(expected.size, np.nan, np.float32), device="npu")
        unified_projection_recurrence.specialize(batches=batches).compile()
        wall_times, hrx_times = [], []
        for sample in range(14):
            start = perf_counter_ns()
            _, result = unified_projection_recurrence(lhs, rhs, projection_out, recurrent_in,
                                                      recurrent_out, batches=batches)
            wall = (perf_counter_ns() - start) / 1000
            if sample >= 3:
                wall_times.append(wall)
                hrx_times.append(result.npu_time / 1000)
        projection_out.data[:] = np.nan
        recurrent_out.data[:] = np.nan
        unified_projection_recurrence(lhs, rhs, projection_out, recurrent_in, recurrent_out, batches=batches)
        np.testing.assert_array_equal(projection_out.numpy(), reference_projection)
        np.testing.assert_array_equal(recurrent_out.numpy(), expected)
        results[batches] = {"recurrence_heads": 8 * batches, "warm_wall_median_us": median(wall_times),
                            "warm_hrx_median_us": median(hrx_times), "projection_bit_exact": True,
                            "recurrence_bit_exact": True}
    return {"projection_columns": 4, "recurrence_columns": 4, "projection_tokens": 128,
            "recurrence_tokens": 32, "projection_sample_relative_l2": error, "batches": results}


def measure_projection_partition(bundle, hidden, static_weights, dynamic_weights, design, prepared):
    from aie.utils.npukernel import NPUKernel
    from iron.common import Precision
    from iron.operators.flm import ProjectionGEMM

    rows, hidden_size, projected = 128, 1536, 7680
    inputs = np.zeros((rows, hidden_size), dtype=bfloat16)
    inputs[:len(hidden)] = hidden.astype(bfloat16)
    weights = np.zeros((projected, hidden_size), dtype=bfloat16)
    weights[:6288] = static_weights.reshape(6288, hidden_size)
    weights[6288:7344] = dynamic_weights
    short_layout = run_path(str(Path(__file__).with_name("flm-short-shape.py")))["short_projection_layout"]
    with iron.set_current_device(NPU2Col4()), short_layout(4):
        operator = ProjectionGEMM(M=rows, K=hidden_size, N=projected, precision=Precision.MEDIUM,
                                  bfp16_b=True, ct_k=128)
        artifacts = operator.compile()
        packed_four = np.ascontiguousarray(operator.pack_b(weights.T)).view(np.uint8).ravel()
    packed_eight = np.fromfile(bundle / "layer-0.bfp16", dtype=np.uint8)
    lhs = iron.tensor(inputs.ravel(), device="npu")
    reference = inputs[:8].astype(np.float32) @ weights[:64].astype(np.float32).T
    timings = {}
    outputs = {}
    for columns, image, instructions, packed in (
        (8, bundle / "mamba-flm-128.xclbin", bundle / "mamba-flm-128.txn", packed_eight),
        (4, artifacts.image, artifacts.insts, packed_four),
    ):
        executable = NPUKernel(image, instructions, num_host_bos=3)
        rhs = iron.tensor(packed, device="npu")
        result = iron.zeros((rows * projected,), dtype=bfloat16, device="npu")
        samples = []
        for sample in range(14):
            _, timing = executable(lhs, rhs, result)
            if sample >= 3:
                samples.append(timing.npu_time / 1000)
        dense = result.numpy().reshape(rows, projected).copy()
        error = relative_l2(dense[:8, :64].astype(np.float32), reference)
        if error >= .03:
            raise ValueError(f"{columns}-column FastFlowLM sampled L2 error {error}")
        np.testing.assert_array_equal(dense[len(hidden):], 0)
        np.testing.assert_array_equal(dense[:, 7344:], 0)
        timings[columns] = {"hrx_warm_median_us": median(samples), "sample_relative_l2": error}
        outputs[columns] = dense
    # The four-column projection remains the last loaded executable above.
    projection_four, projection_rhs, projection_out = executable, rhs, result
    recurrence = []
    for source, _, expected, settings in prepared:
        options = dict(settings, columns=4, partitioned=True)
        for half_source, half_expected in zip(np.split(source.numpy(), 2), np.split(expected, 2)):
            input_buffer = iron.tensor(half_source.copy(), device="npu")
            output_buffer = iron.tensor(np.full(half_expected.size, np.nan, np.float32), device="npu")
            design(input_buffer, output_buffer, **options)
            np.testing.assert_array_equal(output_buffer.numpy(), half_expected)
            recurrence.append((input_buffer, output_buffer, half_expected, options))

    samples = {name: [] for name in ("projection_warm", "recurrence_warm", "projection_after_recurrence",
                                      "recurrence_after_projection")}
    for iteration in range(12):
        source, target, _, options = recurrence[iteration % len(recurrence)]
        projection_four(lhs, projection_rhs, projection_out)
        _, timing = projection_four(lhs, projection_rhs, projection_out)
        samples["projection_warm"].append(timing.npu_time / 1000)
        _, timing = design(source, target, **options)
        samples["recurrence_after_projection"].append(timing.npu_time / 1000)
        _, timing = design(source, target, **options)
        samples["recurrence_warm"].append(timing.npu_time / 1000)
        _, timing = projection_four(lhs, projection_rhs, projection_out)
        samples["projection_after_recurrence"].append(timing.npu_time / 1000)
    np.testing.assert_array_equal(projection_out.numpy().reshape(rows, projected), outputs[4])
    for _, target, expected, _ in recurrence:
        np.testing.assert_array_equal(target.numpy(), expected)
    return {"columns": timings, "weights_bit_exact": bool(np.array_equal(packed_four, packed_eight)),
            "outputs_bit_exact": bool(np.array_equal(outputs[4], outputs[8])),
            "output_relative_l2_between_partitions": relative_l2(outputs[4].astype(np.float32),
                                                               outputs[8].astype(np.float32)),
            "four_column_transitions_hrx_us": {name: median(values[3:]) for name, values in samples.items()},
            "four_column_recurrence_bit_exact": True}


def fastflow_projection_data(bundle, hidden):
    from aie.utils.npukernel import NPUKernel

    width, hidden_size = 7680, 1536
    activations = np.zeros((128, hidden_size), dtype=bfloat16)
    activations[:len(hidden)] = hidden.astype(bfloat16)
    lhs = iron.tensor(activations.ravel(), device="npu")
    rhs = iron.tensor(np.fromfile(bundle / "layer-0.bfp16", dtype=np.uint8), device="npu")
    output = iron.zeros((128 * width,), dtype=bfloat16, device="npu")
    projection = NPUKernel(bundle / "mamba-flm-128.xclbin", bundle / "mamba-flm-128.txn",
                           num_host_bos=3)
    projection(lhs, rhs, output)
    return output.numpy().reshape(128, width)[:len(hidden)].astype(np.float32)


def private_projection_coefficients(tensor_f32):
    heads, rank, fragment = 48, 4, VALUES // 2
    coefficients = np.stack([tensor_f32(f"blk.0.ssm_mimo_{name}", (heads, rank, VALUES))
                             for name in ("x", "z", "o")], axis=1)
    coefficients = coefficients.reshape(heads, 3, rank, 2, fragment)
    return coefficients.transpose(0, 3, 1, 2, 4).copy().reshape(2 * heads, 3, rank, fragment)


def split_private_projection(data, tensor_f32):
    heads, fragment = 48, VALUES // 2
    static = data[:, :6288].reshape(len(data), heads, 2 * VALUES + 3)
    joined_x = static[..., VALUES:2 * VALUES].reshape(len(data), 2 * heads, fragment)
    joined_z = static[..., :VALUES].reshape(len(data), 2 * heads, fragment)
    return np.pad(joined_x, ((1, 0), (0, 0), (0, 0))), joined_z, private_projection_coefficients(tensor_f32)


def pack_private_projection(data, tensor_f32):
    joined_x, joined_z, coefficients = split_private_projection(data, tensor_f32)
    weights = coefficients.reshape(len(coefficients), -1).view(np.uint16)
    records = []
    for start in range(0, len(data), 8):
        x = joined_x[start:start + 9].transpose(1, 0, 2)
        z = joined_z[start:start + 8].transpose(1, 0, 2)
        projected = np.concatenate((x, z), axis=1).reshape(len(coefficients), -1)
        records.append(np.concatenate((projected.astype(bfloat16).view(np.uint16), weights), axis=1))
    return np.stack(records, axis=1)


def fastflow_operands_from_data(data, tensor_f32, rms_epsilon, skip_private=False, skip_qk=False):
    heads, rank = 48, 4
    static = data[:, :6288].reshape(len(data), heads, 2 * VALUES + 3)
    dynamic = data[:, 6288:7344]

    def project_key_query(name, offset):
        panel = dynamic[:, offset:offset + rank * DEPTH].reshape(len(data), rank, DEPTH)
        scale = np.reciprocal(np.sqrt(np.mean(panel * panel, axis=-1, keepdims=True) + rms_epsilon))
        norm = tensor_f32(f"blk.0.ssm_{name}_norm.weight", (DEPTH,))
        bias = tensor_f32(f"blk.0.ssm_{name}_bias", (heads, rank, DEPTH))
        return (panel * scale * norm)[:, None] + bias[None]

    query = None if skip_qk else project_key_query("c", rank * DEPTH)
    key = None if skip_qk else project_key_query("b", 0)
    value = gate = None
    if not skip_private:
        value = static[:, :, None, VALUES:2 * VALUES] * tensor_f32("blk.0.ssm_mimo_x", (heads, rank, VALUES))
        gate = static[:, :, None, :VALUES] * tensor_f32("blk.0.ssm_mimo_z", (heads, rank, VALUES))
    return query, key, value, gate, dynamic[:, -32:], static[:, :, -3:]


def prepare_recurrence_operands(query, key, angle, raw, bias):
    dt = np.logaddexp(np.float32(0), raw[:, :, 0] + bias)
    alpha = np.exp(np.minimum(-np.logaddexp(np.float32(0), raw[:, :, 1]), -1e-4) * dt)
    trap = np.exp(-np.logaddexp(np.float32(0), -raw[:, :, 2]))
    beta, gamma = (1 - trap) * dt * alpha, trap * dt
    if query is None:
        return alpha, beta, gamma
    phase = np.cumsum(dt[:, :, None] * (np.tanh(angle)[:, None, :] * np.float32(np.pi)), axis=0)
    cosine, sine = np.cos(phase)[:, :, None, :], np.sin(phase)[:, :, None, :]
    for operand in (query, key):
        first, third = operand[..., :32].copy(), operand[..., 64:96].copy()
        operand[..., :32] = first * cosine - third * sine
        operand[..., 64:96] = first * sine + third * cosine
    return alpha, beta, gamma


def reduce_gates(z, mimo, fast):
    if not fast:
        return z * np.exp(-np.logaddexp(np.float32(0), -z)) * mimo[:, None]
    exponent = np.exp(-np.abs(z))
    sigmoid = np.where(z >= 0, np.float32(1), exponent) / (np.float32(1) + exponent)
    coefficients = z * sigmoid * mimo[:, None]
    # Re-evaluate near a BF16 rounding midpoint with the reference expression.
    remainder = coefficients.view(np.uint32) & 0xFFFF
    edge = (remainder >= 0x7FF0) & (remainder <= 0x8010)
    precise_z = z[edge]
    precise_mimo = np.broadcast_to(mimo[:, None], z.shape)[edge]
    coefficients[edge] = precise_z * np.exp(-np.logaddexp(np.float32(0), -precise_z)) * precise_mimo
    return coefficients


def packed_bf16(array, fast):
    if not fast:
        return pack(array.astype(bfloat16)).view(np.uint16)
    bits = array.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16
    return pack(rounded.astype(np.uint16))


def pack_projected_layer_inputs(data, tensor_f32, rms_epsilon, fast_gate=False, fast_cast=False,
                                prepare_private=False, routed_head=None, direct_private=False, steps=8):
    heads, rank, fragment = 48, 4, 32
    data = data[:32] if routed_head is None else data
    blocks = len(data) // steps
    padded_keys = (steps + 2) * rank
    keys = (steps + 1) * rank
    query, key, value, gate, angle, raw = fastflow_operands_from_data(
        data, tensor_f32, rms_epsilon, skip_private=prepare_private, skip_qk=routed_head is not None)
    alpha, beta, gamma = prepare_recurrence_operands(query, key, angle, raw,
                                                    tensor_f32("blk.0.ssm_dt_bias", (heads,)))
    skip = tensor_f32("blk.0.ssm_d", (heads,))
    # Work on corresponding token positions across every head and block.
    a, b, g = (x.T.reshape(heads, blocks, steps) for x in (alpha, beta, gamma))
    weights = np.zeros((heads, blocks, steps, steps + 1), dtype=np.float32)
    for t in range(steps):
        decay = np.ones((heads, blocks), dtype=np.float32)
        for previous in range(t, -1, -1):
            weights[:, :, t, previous + 1] += g[:, :, previous] * decay
            weights[:, :, t, previous] += b[:, :, previous] * decay
            decay *= a[:, :, previous]
    compact = np.pad(weights.repeat(rank, axis=-1), ((0, 0), (0, 0), (0, 0), (0, padded_keys - keys)))
    compact = compact.reshape(heads, blocks, -1)
    prefix = np.cumprod(a, axis=-1).repeat(rank * 8, axis=-1)
    metadata = np.zeros((heads, blocks, 16), dtype=np.float32)
    metadata[:, :, 0] = np.arange(blocks)
    metadata[:, :, 1] = skip[:, None]
    selected = steps * np.arange(blocks)[:, None] + np.arange(steps + 1)
    weight_parts = (compact.view(np.uint16), prefix.view(np.uint16), metadata.view(np.uint16))
    single_head = isinstance(routed_head, int)
    head_slice = slice(routed_head, routed_head + 1) if single_head else routed_head or slice(None)
    private_heads = len(range(heads)[head_slice])
    if direct_private:
        weights = private_projection_coefficients(tensor_f32).reshape(2 * heads, -1).view(np.uint16)
        private = tuple(np.broadcast_to(weights[side::2][head_slice, None], (private_heads, blocks, weights.shape[-1]))
                        for side in range(2))
    elif prepare_private:
        raw = pack_private_projection(data, tensor_f32)
        private = (raw[::2][head_slice], raw[1::2][head_slice])
    else:
        mimo = tensor_f32("blk.0.ssm_mimo_o", (heads, rank, VALUES))[head_slice]
        value_blocks = np.pad(value[:, head_slice].transpose(1, 0, 2, 3), ((0, 0), (1, 0), (0, 0), (0, 0)))
        value_blocks = value_blocks[:, selected].reshape(private_heads, blocks, KEYS, VALUES)
        z = gate[:, head_slice].transpose(1, 0, 2, 3)
        projection = reduce_gates(z, mimo, fast_gate).reshape(private_heads, blocks, QUERIES, VALUES)
        private = []
        for side in (0, fragment):
            values = value_blocks[..., side:side + fragment].swapaxes(-2, -1)
            values = np.pad(values, ((0, 0), (0, 0), (0, 0), (0, padded_keys - keys)))
            gates = projection[..., side:side + fragment]
            private.append(np.concatenate((packed_bf16(values, fast_cast), packed_bf16(gates, fast_cast)),
                                          axis=-1))
    if routed_head is not None:
        weights = np.concatenate([part[head_slice] for part in weight_parts], axis=-1)
        sidecars = np.stack([np.concatenate((weights, part), axis=-1) for part in private], axis=2)
        if direct_private:
            sidecars.view(np.float32)[:, :, 1, steps * (padded_keys + rank * 8) + 2] = 1
        return sidecars[0] if single_head else sidecars
    key_blocks = np.pad(key[:32].transpose(1, 0, 2, 3), ((0, 0), (1, 0), (0, 0), (0, 0)))
    key_blocks = key_blocks[:, selected].reshape(heads, 4, KEYS, DEPTH)
    key_blocks = np.pad(key_blocks, ((0, 0), (0, 0), (0, padded_keys - keys), (0, 0)))
    q_blocks = query[:32].transpose(1, 0, 2, 3).reshape(heads, 4, QUERIES, DEPTH)
    return pack_projected_dma((private[0], packed_bf16(q_blocks, fast_cast), *weight_parts,
                               packed_bf16(key_blocks, fast_cast), private[1]))


def measure_causal_unified_image(bundle, hidden, prepared, tensor_f32, rms_epsilon, fast_host_gate, fast_host_cast,
                                 prepare_private=False):
    from functools import lru_cache

    from aie.utils.hostruntime.hrxruntime.context import HRXContext

    read_tensor = lru_cache(maxsize=None)(tensor_f32)
    halves = [(in_part.copy(), out_part.copy()) for source, _, expected, _ in prepared
              for in_part, out_part in zip(np.split(source.numpy(), 2), np.split(expected, 2))]
    batches = len(halves)
    combined = unified_projection_recurrence.specialize(batches=batches, phase="split", prepare_private=prepare_private)
    combined.compile()

    inputs = np.zeros((128, 1536), dtype=bfloat16)
    inputs[:len(hidden)] = hidden.astype(bfloat16)
    lhs = iron.tensor(inputs.ravel(), device="npu")
    rhs = iron.tensor(np.fromfile(bundle / "layer-0.bfp16", dtype=np.uint8), device="npu")
    projection_out = iron.zeros((128 * 7680,), dtype=bfloat16, device="npu")
    packed_expected = np.concatenate([source for source, _ in halves])
    expected = np.concatenate([target for _, target in halves])
    input_count = packed_expected.size
    if prepare_private:
        input_count -= (PADDED_KEYS + QUERIES - 17 - 2*3*4) * 32 * 4 * 96
    recurrent_in = iron.zeros((input_count,), dtype=bfloat16, device="npu")
    recurrent_out = iron.tensor(np.full(expected.size, np.nan, np.float32), device="npu")
    arguments = [lhs, rhs, projection_out, recurrent_in, recurrent_out]
    variants = {"reference_gate": (False, False)}
    if prepare_private:
        variants = {"private_on_core": (False, fast_host_cast)}
        fast_host_gate = fast_host_cast = False
    if fast_host_gate:
        variants["fast_gate"] = (True, False)
    if fast_host_cast:
        variants["fast_gate_and_cast"] = (True, True)
    samples = {name: [] for name in variants}
    order = tuple(samples)
    for iteration in range(10):
        offset = iteration % len(order)
        for name in order[offset:] + order[:offset]:
            fast_gate, fast_cast = variants[name]
            start = perf_counter_ns()
            _, projection = combined(*arguments, entry="projection_only")
            projected = perf_counter_ns()
            output_bytes = len(hidden) * 7680 * 2
            HRXContext.get().invalidate_range(projection_out.buffer_object(), 0, output_bytes)
            raw = projection_out.data.view(np.uint16).reshape(128, 7680)[:len(hidden)]
            data = (raw.astype(np.uint32) << 16).view(np.float32)
            read = perf_counter_ns()
            prepared_inputs = pack_projected_layer_inputs(
                data, read_tensor, rms_epsilon, fast_gate=fast_gate, fast_cast=fast_cast, prepare_private=prepare_private)
            packed_cpu = perf_counter_ns()
            recurrent_in.data[:] = prepared_inputs
            packed = perf_counter_ns()
            _, recurrence = combined(*arguments, entry="recurrence_only")
            complete = perf_counter_ns()
            if iteration >= 2:
                samples[name].append(((complete - start) / 1000, (packed - projected) / 1000,
                                      projection.npu_time / 1000, recurrence.npu_time / 1000,
                                      (read - projected) / 1000, (packed_cpu - read) / 1000,
                                      (packed - packed_cpu) / 1000))
            if iteration == 9 and not prepare_private:
                np.testing.assert_array_equal(recurrent_in.data.view(np.uint16), packed_expected.view(np.uint16))
                np.testing.assert_array_equal(recurrent_out.numpy(), expected)
    labels = ("wall_us", "host_transform_us", "projection_hrx_us", "recurrence_hrx_us",
              "host_read_us", "host_pack_us", "host_write_us")
    timings = {name: dict(zip(labels, map(median, zip(*values)))) for name, values in samples.items()}
    if prepare_private:
        actual = recurrent_out.numpy().reshape(-1, (32 + DEPTH) * 32)
        reference = expected.reshape(actual.shape)
        split = 32 * 32
        np.testing.assert_array_equal(actual[:, split:], reference[:, split:])
        relative_error = relative_l2(actual[:, :split], reference[:, :split])
        if not relative_error < .001:
            raise ValueError(f"Unexpected readout error relative to CPU-prepared panels: {relative_error}")
        return {**timings, "state_bit_exact": True, "readout_relative_l2": relative_error,
                "input_bytes": recurrent_in.nbytes_alloc()}
    return {**timings, "packed_input_bit_exact": True, "recurrence_bit_exact": True}


def validate_capture(directory, model, reduced, multicast, head_batch, packed_array, dma_floor, shared_dma, mem_slots, output_groups, zero_start, share_key, input_groups, short_dma_floor, sweep_columns, sweep_records, layer_chain, mixed_layer_chain, projection_bundle, projection_partition, unified_image, projected_input, causal_image, fast_host_gate, fast_host_cast, qk_from_aie, private_from_aie, prepare_private_on_core, causal_private_on_core):
    from gguf import GGMLQuantizationType, GGUFReader

    cpu = run_path(str(Path(__file__).with_name("mamba-block-recurrence.py")))
    reader = GGUFReader(model)
    tensors = {tensor.name: tensor for tensor in reader.tensors}

    def tensor_f32(name, shape):
        tensor = tensors[name]
        data = tensor.data
        if tensor.tensor_type == GGMLQuantizationType.BF16:
            data = data.view(bfloat16)
        elif tensor.tensor_type not in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
            raise ValueError(f"{name}: expected BF16, F16 or FP32, got {tensor.tensor_type}")
        return data.reshape(shape).astype(np.float32)

    tokens, heads, rank, fragment = 40, 48, 4, 32
    warmup = 0 if zero_start else 8
    stop_token = warmup + 32
    span = slice(warmup, stop_token)
    hidden = read_dump(directory, "00_in", (1536, tokens, 1, 1)).reshape(tokens, 1536)
    query = read_dump(directory, "01_qf", (DEPTH, rank, heads, tokens))
    key = read_dump(directory, "02_kf", (DEPTH, rank, heads, tokens))
    value = read_dump(directory, "03_vf", (VALUES, rank, heads, tokens))
    gate = read_dump(directory, "04_zf", (VALUES, rank, heads, tokens))
    output = read_dump(directory, "06_kernel_out", (VALUES, heads, tokens, 1))[0, span]
    mimo = tensor_f32("blk.0.ssm_mimo_o", (heads, rank, VALUES))
    skip = tensor_f32("blk.0.ssm_d", (heads,))
    angle = read_dump(directory, "05c_ang", (32, tokens, 1, 1)).reshape(tokens, 32)
    static_projection = tensor_f32("blk.0.ssm_in.weight", (heads, 2 * VALUES + 3, 1536))
    constants = static_projection[:, -3:].copy().reshape(heads * 3, 1536)
    raw = (hidden @ constants.T).reshape(tokens, heads, 3)
    if projected_input:
        field = reader.fields["olala.attention.layer_norm_rms_epsilon"]
        rms_epsilon = np.float32(field.parts[field.data[0]][0])
        with iron.set_current_device(NPU2()):
            data = fastflow_projection_data(projection_bundle, hidden)
        query, key, value, gate, angle, raw = fastflow_operands_from_data(data, tensor_f32, rms_epsilon)
    bias = tensor_f32("blk.0.ssm_dt_bias", (heads,))
    alpha, beta, gamma = prepare_recurrence_operands(query, key, angle, raw, bias)
    if qk_from_aie:
        recorded = np.load(qk_from_aie, allow_pickle=False)
        if recorded.shape != (2, 32, heads, rank, DEPTH) or recorded.dtype != np.uint16:
            raise ValueError(f"{qk_from_aie}: unexpected packed BF16 Q/K capture")
        prepared_key, prepared_query = (recorded.astype(np.uint32) << 16).view(np.float32)
        key[:32], query[:32] = prepared_key, prepared_query

    private_panels = None
    if private_from_aie:
        private_panels = np.load(private_from_aie, allow_pickle=False)
        if private_panels.shape != (2 * heads, 4, (PADDED_KEYS + QUERIES) * fragment) or private_panels.dtype != np.uint16:
            raise ValueError(f"{private_from_aie}: unexpected packed BF16 V/MIMO capture")

    raw_private = pack_private_projection(data[:32], tensor_f32) if prepare_private_on_core else None
    prepared_private_on_core = []

    config = dict(native=True, passes=1, reuse_query=True, causal=True, fused=True,
                  incoming_state=True, update_state=True, persistent=4, packed_dma=True,
                  load_initial_state=True, reduced=reduced)
    readout_count = (QUERIES // rank if reduced else QUERIES) * fragment
    fragment_errors = []
    dispatch_times = []
    payload_bytes = 0
    variants = {"direct": (False, False), "duplicate": (False, True)} if multicast else {}
    if multicast == "memtile":
        variants["memtile"] = (True, False)
    multicast_bytes = {name: 0 for name in variants}
    multicast_times = {name: [] for name in variants}
    serial_head_times = []
    array_design = correlate_shared_dma_array if shared_dma else correlate_packed_array
    array_settings = {"rows": head_batch // 4} if head_batch else {}
    if shared_dma:
        array_settings.update(mem_slots=mem_slots, output_groups=output_groups, input_groups=input_groups)
    batch_times = []
    floor_times = {"loaded_state": [], "zero_start": [], "shared_key": []}
    zero_times = []
    shared_key_times = []
    short_floor_times = []
    column_floor = {}
    prepared_layer = []
    prepared_mixed_layer = []
    layer_result = None
    transition_result = None
    partition_result = None
    unified_result = None
    causal_result = None
    record_floor = {}
    record_variants = {
        "one": dict(floor_records=1),
        "two": dict(floor_records=2),
        "four": {},
        "one_replayed_four": dict(floor_records=1, replay_records=4),
    }
    shared_key_payload_bytes = 0
    zero_payload_bytes = 0
    batch_payload_bytes = 0
    batched_queries, batched_keys, batched_expected = [], [], []
    shareable_query_bytes = 0
    cpu_reduced = np.empty_like(output)
    aie_reduced = np.empty_like(output)
    with iron.set_current_device(NPU2()):
        correlate.specialize(**config).compile()
        for staged, duplicate in variants.values():
            correlate_multicast.specialize(staged=staged, duplicate=duplicate).compile()
        if packed_array:
            array_design.specialize(**array_settings).compile()
            if zero_start:
                array_design.specialize(**array_settings, zero_start=True).compile()
            if share_key:
                array_design.specialize(**array_settings, zero_start=True, share_key=True).compile()
            if dma_floor:
                array_design.specialize(**array_settings, dma_floor=True).compile()
                if zero_start:
                    array_design.specialize(**array_settings, dma_floor=True, zero_start=True).compile()
                if share_key:
                    array_design.specialize(**array_settings, dma_floor=True, zero_start=True, share_key=True).compile()
            if short_dma_floor:
                array_design.specialize(**array_settings, dma_floor=True, zero_start=True,
                                        share_key=True, short_output=True).compile()
            if sweep_columns:
                for columns in (1, 2, 4):
                    array_design.specialize(**array_settings, dma_floor=True, zero_start=True, share_key=True,
                                            short_output=True, columns=columns).compile()
            if sweep_records:
                for options in record_variants.values():
                    array_design.specialize(**array_settings, dma_floor=True, zero_start=True,
                                            share_key=True, short_output=True, **options).compile()
        elif head_batch:
            correlate_head_batch.specialize(heads=head_batch).compile()
        for head in range(heads):
            multicast_private = []
            serialized_results = []
            reference_queries = None
            for value_offset in (0, fragment):
                q = query[:, head]
                k = key[:, head]
                v = value[:, head, :, value_offset:value_offset + fragment]
                slices = slice(value_offset, value_offset + fragment)
                z = gate[span, head, :, slices]
                silu = z * np.exp(-np.logaddexp(np.float32(0), -z))
                projection = silu * mimo[head, :, slices]
                skip_value = skip[head] * v[span]
                a, b, g = alpha[:, head], beta[:, head], gamma[:, head]
                k_with_carry = np.pad(k, ((1, 0), (0, 0), (0, 0)))
                v_with_carry = np.pad(v, ((1, 0), (0, 0), (0, 0)))
                initial = np.zeros((fragment, DEPTH), np.float32)
                if warmup:
                    initial, _ = cpu["sequential"](initial, k_with_carry[:warmup + 1], v_with_carry[:warmup + 1],
                                                    q[:warmup], a[:warmup], b[:warmup], g[:warmup])
                final, readout = cpu["sequential"](initial, k_with_carry[warmup:stop_token + 1],
                                                    v_with_carry[warmup:stop_token + 1], q[span],
                                                    a[span], b[span], g[span])
                queries, key_values = [], []
                for block, start in enumerate(range(warmup, stop_token, 8)):
                    stop = start + 8
                    prefix, mask = cpu["causal_weights"](a[start:stop], b[start:stop], g[start:stop])
                    compact = np.pad(mask.repeat(rank, axis=1), ((0, 0), (0, PADDED_KEYS - KEYS))).ravel()
                    decay = np.repeat(prefix, rank * 8)
                    meta = np.zeros(16, dtype=np.float32)
                    meta[0] = block
                    meta[1] = skip[head]
                    head_q = q[start:stop].reshape(QUERIES, DEPTH).astype(bfloat16)
                    queries.append(np.concatenate((pack(head_q).view(np.uint16), compact.view(np.uint16),
                                                   decay.view(np.uint16), meta.view(np.uint16))))
                    block_k = k_with_carry[start:stop + 1].reshape(KEYS, DEPTH)
                    block_v = v_with_carry[start:stop + 1].reshape(KEYS, fragment)
                    key_panel = pack(np.pad(block_k.astype(bfloat16), ((0, PADDED_KEYS - KEYS), (0, 0))))
                    value_panel = pack(np.pad(block_v.astype(bfloat16).T, ((0, 0), (0, PADDED_KEYS - KEYS))))
                    fragment_payload = [key_panel, value_panel]
                    if reduced:
                        gates = projection[start - warmup:stop - warmup].reshape(QUERIES, fragment)
                        fragment_payload.append(pack(gates.astype(bfloat16)))
                    if private_panels is not None:
                        fragment_index = 2 * head + value_offset // fragment
                        aie_private = private_panels[fragment_index, block]
                        np.testing.assert_array_equal(aie_private[:PADDED_KEYS * fragment].view(bfloat16), value_panel)
                        fragment_payload = [key_panel, aie_private.view(bfloat16)]
                    key_values.append(np.concatenate(fragment_payload).view(np.uint16))
                if reference_queries is None:
                    reference_queries = np.stack(queries)
                else:
                    np.testing.assert_array_equal(np.stack(queries), reference_queries)
                    shareable_query_bytes += reference_queries.nbytes
                state_q, state_k = np.split(pack(initial).view(np.uint16), 2)
                q_init, k_init = np.zeros_like(queries[0]), np.zeros_like(key_values[0])
                q_init[:state_q.size], k_init[:state_k.size] = state_q, state_k
                metadata_offset = q_init.size - 32
                q_init[metadata_offset:metadata_offset + 2] = np.array([-1], dtype=np.float32).view(np.uint16)
                lhs = iron.tensor(np.concatenate([q_init, *queries]).view(bfloat16), device="npu")
                rhs = iron.tensor(np.concatenate([k_init, *key_values]).view(bfloat16), device="npu")
                out = iron.tensor(np.full(4 * readout_count + final.size, np.nan, np.float32), device="npu")
                payload_bytes += lhs.nbytes_alloc() + rhs.nbytes_alloc() + out.nbytes_alloc()
                start = perf_counter_ns()
                correlate(lhs, rhs, out, **config)
                dispatch_times.append((perf_counter_ns() - start) / 1000)
                if multicast:
                    state_bits = pack(initial).view(np.uint16)
                    records = [state_bits]
                    records.extend(np.pad(record, (0, state_bits.size - record.size)) for record in key_values)
                    multicast_private.append(iron.tensor(np.concatenate(records).view(bfloat16), device="npu"))
                    serialized_results.append(out.numpy().copy())
                result = out.numpy()
                cpu_reduced[:, head, slices] = ((readout + skip_value) * projection).sum(axis=1)
                if reduced:
                    expected = cpu_reduced[:, head, slices].ravel()
                    aie_reduced[:, head, slices] = result[:4 * readout_count].reshape(32, fragment)
                else:
                    expected = readout.reshape(4, QUERIES, fragment)
                    expected = np.concatenate([pack(block_readout) for block_readout in expected])
                    tiled = result[:4 * readout_count].reshape(4, QUERIES // 8, fragment // 8, 8, 8)
                    dense = tiled.transpose(0, 1, 3, 2, 4).reshape(32, rank, fragment)
                    aie_reduced[:, head, slices] = ((dense + skip_value) * projection).sum(axis=1)
                errors = [relative_l2(result[:4 * readout_count], expected),
                          relative_l2(result[4 * readout_count:], pack(final))]
                if not np.all(np.isfinite(errors)):
                    raise ValueError(f"nonfinite output for head {head}, fragment {value_offset}")
                fragment_errors.append(errors)
            if multicast:
                shared_init = q_init.copy()
                shared_init[:state_q.size] = 0
                q_payload = np.concatenate([shared_init, *reference_queries])
                if head_batch:
                    batched_queries.append(q_payload.copy())
                    batched_keys.extend(t.numpy().copy() for t in multicast_private)
                    batched_expected.extend(serialized_results)
                    if len(batched_queries) == head_batch:
                        if shared_dma:
                            paired_inputs = []
                            for index, query_records in enumerate(batched_queries):
                                shared = query_records.reshape(5, -1)
                                first, second = [record.view(np.uint16).reshape(5, -1)
                                                 for record in batched_keys[2 * index:2 * index + 2]]
                                paired_inputs.append(np.concatenate((first, shared, second), axis=1).ravel())
                            packed = pack_shared_inputs(paired_inputs, input_groups, blocks=5)
                            combined = iron.tensor(packed.view(bfloat16), device="npu")
                        elif packed_array:
                            paired_inputs = []
                            for index, key_records in enumerate(batched_keys):
                                shared = batched_queries[index // 2].reshape(5, -1)
                                private = key_records.view(np.uint16).reshape(5, -1)
                                paired_inputs.append(np.concatenate((shared, private), axis=1).ravel())
                            combined = iron.tensor(pack_batch_inputs(paired_inputs, 8).view(bfloat16),
                                                   device="npu")
                        else:
                            batched_q = iron.tensor(pack_batch_inputs(batched_queries, min(4, head_batch)).view(bfloat16),
                                                    device="npu")
                            batched_k = iron.tensor(pack_batch_inputs(batched_keys, min(8, 2 * head_batch)), device="npu")
                        if shared_dma:
                            batched_reference = np.stack(batched_expected).reshape(head_batch // 8, 8, 2, -1)
                            batched_reference = batched_reference.transpose(1, 0, 2, 3).copy().ravel()
                        elif head_batch > 8 or packed_array:
                            batched_reference = np.stack(batched_expected).reshape(head_batch // 4, 8, -1)
                            batched_reference = batched_reference.transpose(1, 0, 2).copy().ravel()
                        else:
                            batched_reference = np.concatenate(batched_expected)
                        batched_c = iron.tensor(np.full(batched_reference.size, np.nan, np.float32), device="npu")
                        if packed_array:
                            batch_payload_bytes += combined.nbytes_alloc() + batched_c.nbytes_alloc()
                        else:
                            batch_payload_bytes += batched_q.nbytes_alloc() + batched_k.nbytes_alloc() + batched_c.nbytes_alloc()
                        start = perf_counter_ns()
                        if packed_array:
                            array_design(combined, batched_c, **array_settings)
                        else:
                            correlate_head_batch(batched_q, batched_k, batched_c, heads=head_batch)
                        batch_times.append((perf_counter_ns() - start) / 1000)
                        np.testing.assert_array_equal(batched_c.numpy(), batched_reference)
                        if zero_start:
                            zero_panels = [panel.reshape(5, -1)[1:].copy().ravel() for panel in paired_inputs]
                            zero_packed = pack_shared_inputs(zero_panels, input_groups, blocks=4)
                            zero_input = iron.tensor(zero_packed.view(bfloat16), device="npu")
                            zero_out = iron.tensor(np.full(batched_reference.size, np.nan, np.float32), device="npu")
                            zero_payload_bytes += zero_input.nbytes_alloc() + zero_out.nbytes_alloc()
                            start = perf_counter_ns()
                            array_design(zero_input, zero_out, **array_settings, zero_start=True)
                            zero_times.append((perf_counter_ns() - start) / 1000)
                            np.testing.assert_array_equal(zero_out.numpy(), batched_reference)
                        if share_key:
                            shared_panels = []
                            key_end = PADDED_KEYS * DEPTH
                            value_end = key_end + (PADDED_KEYS + QUERIES) * fragment
                            for index, query_records in enumerate(batched_queries):
                                shared_query = query_records.reshape(5, -1)[1:]
                                left, right = [record.view(np.uint16).reshape(5, -1)[1:]
                                               for record in batched_keys[2 * index:2 * index + 2]]
                                np.testing.assert_array_equal(left[:, :key_end], right[:, :key_end])
                                shared_panels.append(np.concatenate(
                                    (left[:, key_end:value_end], shared_query, left[:, :key_end],
                                     right[:, key_end:value_end]), axis=1).ravel())
                            packed_shared = pack_shared_inputs(shared_panels, input_groups, blocks=4)
                            qk_input = iron.tensor(packed_shared.view(bfloat16), device="npu")
                            qk_out = iron.tensor(np.full(batched_reference.size, np.nan, np.float32), device="npu")
                            shared_key_payload_bytes += qk_input.nbytes_alloc() + qk_out.nbytes_alloc()
                            start = perf_counter_ns()
                            array_design(qk_input, qk_out, **array_settings, zero_start=True, share_key=True)
                            shared_key_times.append((perf_counter_ns() - start) / 1000)
                            np.testing.assert_array_equal(qk_out.numpy(), batched_reference)
                            if layer_chain:
                                settings = dict(array_settings, zero_start=True, share_key=True)
                                binding = (qk_input, qk_out, batched_reference, settings)
                                if mixed_layer_chain:
                                    # Use Q alone in the middle batch, preserving the reference result.
                                    mixed = binding
                                    if len(prepared_layer) == 1:
                                        mixed = (zero_input, zero_out, batched_reference,
                                                 dict(array_settings, zero_start=True))
                                    prepared_mixed_layer.append(mixed)
                                prepared_layer.append(binding)
                                if raw_private is not None:
                                    first_fragment = 2 * (head + 1 - head_batch)
                                    raw_pairs = []
                                    for index, query_records in enumerate(batched_queries):
                                        left_key = batched_keys[2 * index].view(np.uint16).reshape(5, -1)[1:, :key_end]
                                        shared_query = query_records.reshape(5, -1)[1:]
                                        left, right = raw_private[first_fragment + 2 * index:first_fragment + 2 * index + 2]
                                        raw_pairs.append(np.concatenate((left, shared_query, left_key, right), axis=1))
                                    packed_raw = pack_shared_inputs(raw_pairs, input_groups, blocks=4)
                                    raw_input = iron.tensor(packed_raw.view(bfloat16), device="npu")
                                    raw_out = iron.tensor(np.full(batched_reference.size, np.nan, np.float32), device="npu")
                                    options = dict(settings, prepare_private=True)
                                    prepared_private_on_core.append((raw_input, raw_out, batched_reference, options))

                        if dma_floor:
                            sentinels = np.repeat(skip[head + 1 - head_batch:head + 1], 2)
                            if shared_dma:
                                sentinels = sentinels.reshape(head_batch // 8, 8, 2).transpose(1, 0, 2)
                            else:
                                sentinels = sentinels.reshape(head_batch // 4, 8).T
                            sentinels = sentinels.reshape(-1, 1)
                            floor_variants = [("loaded_state", combined, {})]
                            if zero_start:
                                floor_variants.append(("zero_start", zero_input, {"zero_start": True}))
                            if share_key:
                                floor_variants.append(("shared_key", qk_input, {"zero_start": True, "share_key": True}))
                            offset = (head // head_batch) % len(floor_variants)
                            for name, floor_input, options in floor_variants[offset:] + floor_variants[:offset]:
                                floor_c = iron.tensor(np.full(batched_reference.size, np.nan, np.float32), device="npu")
                                start = perf_counter_ns()
                                array_design(floor_input, floor_c, **array_settings, dma_floor=True, **options)
                                floor_times[name].append((perf_counter_ns() - start) / 1000)
                                floor_result = floor_c.numpy().reshape(2 * head_batch, -1)
                                np.testing.assert_array_equal(floor_result, np.broadcast_to(sentinels, floor_result.shape))
                            if short_dma_floor:
                                short_c = iron.tensor(np.full(2 * head_batch * 32, np.nan, np.float32), device="npu")
                                start = perf_counter_ns()
                                array_design(qk_input, short_c, **array_settings, dma_floor=True, zero_start=True,
                                             share_key=True, short_output=True)
                                short_floor_times.append((perf_counter_ns() - start) / 1000)
                                short_result = short_c.numpy().reshape(2 * head_batch, 32)
                                np.testing.assert_array_equal(short_result, np.broadcast_to(sentinels, short_result.shape))
                                if sweep_columns and not column_floor:
                                    rows = head_batch // 4
                                    column_inputs = {}
                                    column_outputs = {}
                                    column_variants = {}
                                    packed_lanes = packed_shared.reshape(8, -1)
                                    for columns in (1, 2, 4, 8):
                                        column_inputs[columns] = iron.tensor(
                                            packed_lanes[:columns].copy().ravel().view(bfloat16), device="npu")
                                        column_outputs[columns] = iron.tensor(
                                            np.full(columns * rows * 32, np.nan, np.float32), device="npu")
                                        options = dict(array_settings, dma_floor=True, zero_start=True,
                                                       share_key=True, short_output=True, columns=columns)
                                        column_variants[columns] = (column_inputs[columns], column_outputs[columns], options)
                                    column_floor = measure_floor_variants(array_design, column_variants)
                                    for columns, result in column_outputs.items():
                                        actual = result.numpy().reshape(columns * rows, 32)
                                        expected = np.broadcast_to(sentinels[:columns * rows], actual.shape)
                                        np.testing.assert_array_equal(actual, expected)
                                if sweep_records and not record_floor:
                                    lanes = 8 * input_groups
                                    by_record = packed_shared.reshape(lanes, 4, -1)
                                    record_probes = {}
                                    for name, options in record_variants.items():
                                        count = options.get("floor_records", 4)
                                        source = iron.tensor(
                                            by_record[:, -count:, :].copy().ravel().view(bfloat16), device="npu")
                                        target = iron.tensor(
                                            np.full(2 * head_batch * 32, np.nan, np.float32), device="npu")
                                        settings = dict(array_settings, dma_floor=True, zero_start=True,
                                                        share_key=True, short_output=True, **options)
                                        record_probes[name] = (source, target, settings)
                                    record_floor = measure_floor_variants(array_design, record_probes)
                                    for _, result, _ in record_probes.values():
                                        actual = result.numpy().reshape(2 * head_batch, 32)
                                        np.testing.assert_array_equal(actual, np.broadcast_to(sentinels, actual.shape))
                        batched_queries.clear()
                        batched_keys.clear()
                        batched_expected.clear()
                query_inputs = {False: iron.tensor(q_payload.view(bfloat16), device="npu"),
                                True: iron.tensor(np.tile(q_payload, 2).view(bfloat16), device="npu")}
                serial_head_times.append(sum(dispatch_times[-2:]))
                ordered = list(variants.items())
                offset = head % len(ordered)
                for name, (staged, duplicate) in ordered[offset:] + ordered[:offset]:
                    outputs = [iron.tensor(np.full(data.size, np.nan, np.float32), device="npu")
                               for data in serialized_results]
                    query_input = query_inputs[duplicate]
                    multicast_bytes[name] += sum(t.nbytes_alloc() for t in (query_input, *multicast_private, *outputs))
                    start = perf_counter_ns()
                    correlate_multicast(query_input, *multicast_private, *outputs, staged=staged, duplicate=duplicate)
                    multicast_times[name].append((perf_counter_ns() - start) / 1000)
                    for actual, expected in zip(outputs, serialized_results):
                        np.testing.assert_array_equal(actual.numpy(), expected)
        if layer_chain:
            layer_result = measure_full_layer(array_design, prepared_layer)
            if prepare_private_on_core:
                layer_result["private_on_core"] = measure_full_layer(array_design, prepared_private_on_core)
                layer_result["private_on_core"]["input_bytes"] = sum(source.nbytes_alloc()
                                                                       for source, *_ in prepared_private_on_core)
                layer_result["prepacked_input_bytes"] = sum(source.nbytes_alloc() for source, *_ in prepared_layer)

            if mixed_layer_chain:
                layer_result["mixed_images"] = measure_full_layer(array_design, prepared_mixed_layer)
            if projection_bundle:
                transition_result = measure_projection_transition(array_design, prepared_layer, projection_bundle,
                                                                  hidden, static_projection)
            if projection_partition:
                dynamic = tensor_f32("blk.0.ssm_in_dyn.weight", (1056, 1536))
                partition_result = measure_projection_partition(projection_bundle, hidden, static_projection, dynamic,
                                                                array_design, prepared_layer)
            if unified_image:
                unified_result = measure_unified_image(projection_bundle, hidden, static_projection, prepared_layer)
            if causal_image:
                causal_result = measure_causal_unified_image(projection_bundle, hidden, prepared_layer,
                                                             tensor_f32, rms_epsilon, fast_host_gate, fast_host_cast)
                if causal_private_on_core:
                    causal_result["prepare_private_on_core"] = measure_causal_unified_image(
                        projection_bundle, hidden, prepared_layer, tensor_f32, rms_epsilon,
                        fast_host_gate, fast_host_cast, prepare_private=True)
    errors = np.array(fragment_errors)
    print(json.dumps({"reduced_on_aie": reduced, "heads": heads, "fragments": len(errors), "warmup_tokens": warmup, "tested_tokens": 32,
                      "serialized_fragment_dispatch_median_us": median(dispatch_times),
                      "allocated_payload_bytes": payload_bytes,
                      "multicast_payload_bytes": multicast_bytes if multicast else None,
                      "parallel_head_dispatch_median_us": {name: median(times) for name, times in multicast_times.items()},
                      "serialized_head_dispatch_median_us": median(serial_head_times) if multicast else None,
                      "multicast_bit_exact": True if multicast else None,
                      "heads_per_batch": head_batch or None, "packed_array": packed_array, "shared_dma": shared_dma, "input_groups": input_groups if shared_dma else None, "mem_slots": mem_slots if shared_dma else None, "output_groups": output_groups if shared_dma else None,
                      "batch_dispatch_median_us": median(batch_times) if batch_times else None,
                      "batch_allocated_payload_bytes": batch_payload_bytes if batch_times else None,
                      "batch_dma_floor_median_us": median(floor_times["loaded_state"]) if floor_times["loaded_state"] else None,
                      "zero_start_dma_floor_median_us": median(floor_times["zero_start"]) if floor_times["zero_start"] else None,
                      "shared_key_dma_floor_median_us": median(floor_times["shared_key"]) if floor_times["shared_key"] else None,
                      "short_output_dma_floor_median_us": median(short_floor_times) if short_floor_times else None,
                      "column_dma_floor": column_floor or None,
                      "record_dma_floor": record_floor or None,
                      "full_layer_chain": layer_result,
                      "projection_transition": transition_result,
                      "projection_partition": partition_result,
                      "unified_image": unified_result, "projected_input": projected_input, "qk_from_aie": qk_from_aie is not None,
                      "private_from_aie": private_from_aie is not None,
                      "causal_unified_image": causal_result,
                      "zero_start_median_us": median(zero_times) if zero_times else None,
                      "shared_key_median_us": median(shared_key_times) if shared_key_times else None,
                      "shared_key_allocated_payload_bytes": shared_key_payload_bytes if shared_key_times else None,
                      "zero_start_allocated_payload_bytes": zero_payload_bytes if zero_times else None,
                      "batch_bit_exact": True if batch_times else None,
                      "shareable_query_bytes": shareable_query_bytes,
                      "readout_relative_l2_median": float(np.median(errors[:, 0])),
                      "readout_relative_l2_max": float(errors[:, 0].max()),
                      "state_relative_l2_median": float(np.median(errors[:, 1])),
                      "state_relative_l2_max": float(errors[:, 1].max()),
                      "reduced_cpu_relative_l2_vs_dump": relative_l2(cpu_reduced, output),
                      "reduced_aie_relative_l2_vs_dump": relative_l2(aie_reduced, output)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resident", action="store_true")
    parser.add_argument("--reuse-query", action="store_true")
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--fused-readout", action="store_true")
    parser.add_argument("--incoming-state", action="store_true")
    parser.add_argument("--update-state", action="store_true")
    parser.add_argument("--persistent-pair", action="store_true")
    parser.add_argument("--packed-dma", action="store_true")
    parser.add_argument("--double-query", action="store_true")
    parser.add_argument("--persistent-blocks", type=int, choices=(2, 4), default=2)
    parser.add_argument("--load-initial-state", action="store_true")
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--reduce-on-aie", action="store_true")
    parser.add_argument("--multicast", choices=("direct", "memtile"))
    parser.add_argument("--head-batch", type=int, choices=(2, 4, 8, 16))
    parser.add_argument("--packed-array", action="store_true")
    parser.add_argument("--array-dma-floor", action="store_true")
    parser.add_argument("--shared-dma", action="store_true")
    parser.add_argument("--mem-slots", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output-groups", type=int, choices=(1, 2), default=1)
    parser.add_argument("--zero-start", action="store_true")
    parser.add_argument("--share-key", action="store_true")
    parser.add_argument("--input-groups", type=int, choices=(1, 2), default=1)
    parser.add_argument("--short-dma-floor", action="store_true")
    parser.add_argument("--sweep-columns", action="store_true")
    parser.add_argument("--sweep-records", action="store_true")
    parser.add_argument("--layer-chain", action="store_true")
    parser.add_argument("--mixed-layer-chain", action="store_true")
    parser.add_argument("--projection-bundle", type=Path)
    parser.add_argument("--projection-partition", action="store_true")
    parser.add_argument("--unified-image", action="store_true")
    parser.add_argument("--projected-input", action="store_true")
    parser.add_argument("--causal-image", action="store_true")
    parser.add_argument("--fast-host-gate", action="store_true")
    parser.add_argument("--fast-host-cast", action="store_true")
    parser.add_argument("--qk-from-aie", type=Path)
    parser.add_argument("--private-from-aie", type=Path)
    parser.add_argument("--prepare-private-on-core", action="store_true")
    parser.add_argument("--causal-private-on-core", action="store_true")
    args = parser.parse_args()
    if args.causal_private_on_core and not (args.causal_image and args.zero_start and args.head_batch == 16):
        parser.error("--causal-private-on-core requires --causal-image, --zero-start and --head-batch 16")
    if args.prepare_private_on_core and (not args.private_from_aie or not args.layer_chain):
        parser.error("--prepare-private-on-core requires --private-from-aie and --layer-chain for its control")
    if args.private_from_aie and (not args.projected_input or not args.zero_start or not args.reduce_on_aie or args.causal_image):
        parser.error("--private-from-aie requires reduced, zero-state projected input without the CPU causal packer")
    if args.qk_from_aie and (not args.projected_input or not args.zero_start or args.causal_image):
        parser.error("--qk-from-aie requires zero-state projected input without the CPU causal packer")
    if args.fast_host_cast and not args.fast_host_gate:
        parser.error("--fast-host-cast requires --fast-host-gate")
    if args.fast_host_gate and not args.causal_image:
        parser.error("--fast-host-gate requires --causal-image")
    if args.causal_image and not args.projected_input:
        parser.error("--causal-image requires --projected-input")
    if args.projected_input and not args.unified_image:
        parser.error("--projected-input requires --unified-image")
    if args.unified_image and not args.projection_bundle:
        parser.error("--unified-image requires --projection-bundle")
    if args.projection_partition and not args.projection_bundle:
        parser.error("--projection-partition requires --projection-bundle")
    if args.projection_bundle and not args.layer_chain:
        parser.error("--projection-bundle requires --layer-chain")
    if args.mixed_layer_chain and not args.layer_chain:
        parser.error("--mixed-layer-chain requires --layer-chain")
    if args.layer_chain and not args.share_key:
        parser.error("--layer-chain requires --share-key")
    if args.sweep_records and not args.short_dma_floor:
        parser.error("--sweep-records requires --short-dma-floor")
    if args.sweep_columns and not args.short_dma_floor:
        parser.error("--sweep-columns requires --short-dma-floor")
    if args.short_dma_floor and (not args.share_key or not args.array_dma_floor):
        parser.error("--short-dma-floor requires --share-key and --array-dma-floor")
    if args.input_groups > 1 and (not args.shared_dma or args.head_batch != 16):
        parser.error("--input-groups 2 requires sixteen heads with --shared-dma")
    if args.share_key and not args.zero_start:
        parser.error("--share-key requires --zero-start")
    if args.zero_start and not args.shared_dma:
        parser.error("--zero-start requires --shared-dma")
    if args.output_groups > 1 and (not args.shared_dma or args.head_batch != 16):
        parser.error("--output-groups 2 requires sixteen heads with --shared-dma")
    if args.mem_slots > 1 and not args.shared_dma:
        parser.error("--mem-slots requires --shared-dma")
    if args.shared_dma and not args.packed_array:
        parser.error("--shared-dma requires --packed-array")
    if args.array_dma_floor and not args.packed_array:
        parser.error("--array-dma-floor requires --packed-array")
    if args.packed_array and args.head_batch not in (8, 16):
        parser.error("--packed-array requires eight or sixteen heads per batch")
    if args.head_batch and not args.multicast:
        parser.error("--head-batch requires --multicast")
    if args.multicast and not args.reduce_on_aie:
        parser.error("--multicast requires --reduce-on-aie")
    if args.reduce_on_aie and not args.capture:
        parser.error("--reduce-on-aie requires --capture")
    if args.capture:
        if not args.model:
            parser.error("--capture requires --model for the three static gates")
        validate_capture(args.capture, args.model, args.reduce_on_aie, args.multicast, args.head_batch, args.packed_array, args.array_dma_floor, args.shared_dma, args.mem_slots, args.output_groups, args.zero_start, args.share_key, args.input_groups, args.short_dma_floor, args.sweep_columns, args.sweep_records, args.layer_chain, args.mixed_layer_chain, args.projection_bundle, args.projection_partition, args.unified_image, args.projected_input, args.causal_image, args.fast_host_gate, args.fast_host_cast, args.qk_from_aie, args.private_from_aie, args.prepare_private_on_core, args.causal_private_on_core)
        return
    if args.load_initial_state and not args.persistent_pair:
        parser.error("--load-initial-state requires --persistent-pair")
    if args.persistent_blocks == 4 and (not args.persistent_pair or args.double_query):
        parser.error("four blocks require --persistent-pair with a single Q buffer")
    if args.double_query and not args.packed_dma:
        parser.error("--double-query requires --packed-dma")
    if args.packed_dma and not args.persistent_pair:
        parser.error("--packed-dma requires --persistent-pair")
    if args.persistent_pair and not args.update_state:
        parser.error("--persistent-pair requires --update-state")
    if args.update_state and not args.incoming_state:
        parser.error("--update-state requires --incoming-state")
    if args.incoming_state and not args.fused_readout:
        parser.error("--incoming-state requires --fused-readout")
    if args.fused_readout and args.resident:
        parser.error("--fused-readout currently measures a single fused block")
    if args.fused_readout and not args.causal:
        parser.error("--fused-readout requires --causal")
    if args.causal and not args.reuse_query:
        parser.error("--causal requires --reuse-query")
    rng = np.random.default_rng(42)
    query = rng.standard_normal((QUERIES, DEPTH), dtype=np.float32) * .1
    key = rng.standard_normal((KEYS, DEPTH), dtype=np.float32) * .1
    rounded_query, rounded_key = query.astype(bfloat16), key.astype(bfloat16)
    fp32 = query @ key.T
    bf16 = rounded_query.astype(np.float32) @ rounded_key.astype(np.float32).T
    weights = np.ones((QUERIES, KEYS), dtype=np.float32)
    if args.causal:
        gates = rng.uniform(.7, 1, QUERIES // 4).astype(np.float32)
        beta, gamma = rng.uniform(0, .5, (2, QUERIES // 4)).astype(np.float32)
        # Reuse the CPU-validated recurrence mask without copying its recurrence logic.
        causal_weights = run_path(str(Path(__file__).with_name("mamba-block-recurrence.py")))["causal_weights"]
        initial_decay, token_weights = causal_weights(gates, beta, gamma)
        weights = token_weights.repeat(4, axis=0).repeat(4, axis=1)
        fp32 *= weights
        bf16 *= weights
    value_width = VALUES // 2 if args.update_state else VALUES
    output_width = PADDED_KEYS
    packed_key = pack(np.pad(rounded_key, ((0, PADDED_KEYS - KEYS), (0, 0))))
    if args.fused_readout:
        value = rng.standard_normal((KEYS, value_width), dtype=np.float32) * .1
        rounded_value = value.astype(bfloat16)
        fp32 = fp32 @ value
        bf16 = bf16 @ rounded_value.astype(np.float32)
        packed_value = pack(np.pad(rounded_value.T, ((0, 0), (0, PADDED_KEYS - KEYS))))
        packed_key = np.concatenate((packed_key, packed_value))
        output_width = value_width
    if args.incoming_state:
        state = rng.standard_normal((value_width, DEPTH), dtype=np.float32) * .1
        if args.persistent_pair and not args.load_initial_state:
            state.fill(0)
        rounded_state = state.astype(bfloat16)
        decay = initial_decay.repeat(4)[:, None]
        fp32 += (query @ state.T) * decay
        bf16 += (rounded_query.astype(np.float32) @ rounded_state.astype(np.float32).T) * decay
        state_input = pack(state).view(bfloat16) if args.update_state else pack(rounded_state)
        packed_key = np.concatenate((packed_key, state_input))
    if args.update_state:
        final_weights = weights[-1]
        expected_state = initial_decay[-1] * state + (value * final_weights[:, None]).T @ key
    result_elements = QUERIES * output_width + (value_width * DEPTH if args.update_state else 0)
    with iron.set_current_device(NPU2()):
        # Co-pack FP32 gates with Q to keep two incoming DMA streams per AIE.
        packed_query = pack(rounded_query)
        if args.causal:
            if args.update_state:
                packed_weights = np.pad(weights[::4], ((0, 0), (0, PADDED_KEYS - KEYS))).ravel()
            else:
                packed_weights = pack(np.pad(weights, ((0, 0), (0, PADDED_KEYS - KEYS))))
            packed_query = np.concatenate((packed_query.view(np.uint16),
                                           packed_weights.view(np.uint16))).view(bfloat16)
        if args.incoming_state:
            packed_decay = np.repeat(decay, 8, axis=1).ravel()
            packed_query = np.concatenate((packed_query.view(np.uint16),
                                           packed_decay.view(np.uint16))).view(bfloat16)
        lhs = iron.tensor(packed_query, device="npu")
        rhs = iron.tensor(packed_key, device="npu")
        for native in ((True,) if args.reuse_query else (False, True)):
            timings = {}
            for passes in ((64, 256) if args.resident else (1,)):
                settings = dict(native=native, passes=passes, reuse_query=args.reuse_query, causal=args.causal, fused=args.fused_readout, incoming_state=args.incoming_state, update_state=args.update_state)
                correlate.specialize(**settings).compile()
                result = iron.zeros((result_elements,), dtype=np.float32, device="npu")
                for _ in range(3):
                    correlate(lhs, rhs, result, **settings)
                duration = []
                for _ in range(25):
                    start = perf_counter_ns()
                    correlate(lhs, rhs, result, **settings)
                    duration.append((perf_counter_ns() - start) / 1000)
                checked = iron.tensor(np.full(result_elements, np.nan, np.float32), device="npu")
                correlate(lhs, rhs, checked, **settings)
                raw = checked.numpy()
                state_error = None
                if args.update_state:
                    state_tiles = raw[QUERIES * output_width:].reshape(value_width // 8, DEPTH // 8, 8, 8)
                    actual_state = state_tiles.transpose(0, 2, 1, 3).reshape(value_width, DEPTH)
                    state_error = relative_l2(actual_state, expected_state)
                    assert state_error < .03, state_error
                dense = raw[:QUERIES * output_width].reshape(QUERIES // 8, output_width // 8, 8, 8)
                dense = dense.transpose(0, 2, 1, 3).reshape(QUERIES, output_width)
                if args.fused_readout:
                    actual = dense / passes
                else:
                    np.testing.assert_array_equal(dense[:, KEYS:], 0)
                    actual = dense[:, :KEYS] / passes
                    if args.causal:
                        np.testing.assert_array_equal(actual[weights == 0], 0)
                chained_error = None
                chained_readout_error = None
                if args.update_state:
                    # Second block keeps the same gates and queries but carries K/V and FP32 state.
                    carried_key = key.copy()
                    carried_key[:4] = key[-4:]
                    carried_value = value.copy()
                    carried_value[:4] = value[-4:]
                    key_panel = pack(np.pad(carried_key.astype(bfloat16),
                                            ((0, PADDED_KEYS - KEYS), (0, 0))))
                    value_panel = pack(np.pad(carried_value.astype(bfloat16).T,
                                              ((0, 0), (0, PADDED_KEYS - KEYS))))
                    carried_state = raw[QUERIES * output_width:].copy().view(bfloat16)
                    second_rhs = iron.tensor(np.concatenate((key_panel, value_panel, carried_state)),
                                             device="npu")
                    second_output = iron.tensor(np.full(result_elements, np.nan, np.float32), device="npu")
                    correlate(lhs, second_rhs, second_output, **settings)
                    second_raw = second_output.numpy()
                    second_state = second_raw[QUERIES * output_width:]
                    second_readout = second_raw[:QUERIES * output_width]
                    second_readout = second_readout.reshape(QUERIES // 8, output_width // 8, 8, 8)
                    second_readout = second_readout.transpose(0, 2, 1, 3).reshape(QUERIES, output_width)
                    expected_readout = ((query @ carried_key.T) * weights) @ carried_value
                    expected_readout += (query @ expected_state.T) * decay
                    chained_readout_error = relative_l2(second_readout, expected_readout)
                    assert chained_readout_error < .03, chained_readout_error
                    expected_second = (initial_decay[-1] * expected_state
                                       + (carried_value * final_weights[:, None]).T @ carried_key)
                    chained_error = relative_l2(second_state, pack(expected_second))
                    assert chained_error < .03, chained_error
                    if args.persistent_pair:
                        block_count = args.persistent_blocks
                        variants = {"separate_dma": dict(settings, persistent=block_count,
                                                         load_initial_state=args.load_initial_state)}
                        if args.packed_dma:
                            variants["packed_dma"] = dict(variants["separate_dma"], packed_dma=True)
                        if args.double_query:
                            variants["packed_double_q"] = dict(variants["packed_dma"], double_query=True)
                        query_objects = []
                        part = packed_query.view(np.uint16)
                        for block_index in range(block_count):
                            metadata = np.zeros(32, dtype=np.uint16)
                            metadata[:2] = np.array([block_index], dtype=np.float32).view(np.uint16)
                            query_objects.extend((part, metadata))
                        key_size = PADDED_KEYS * (DEPTH + value_width)
                        key_payload = np.concatenate((key_panel, value_panel))
                        key_objects = [packed_key[:key_size], np.tile(key_payload, block_count - 1)]
                        if args.load_initial_state:
                            state_bits = pack(state).view(np.uint16)
                            state_q, state_k = np.split(state_bits, 2)
                            q_init = np.zeros(part.size + metadata.size, dtype=np.uint16)
                            q_init[:state_q.size] = state_q
                            q_init[part.size:part.size + 2] = np.array([-1], dtype=np.float32).view(np.uint16)
                            k_init = np.zeros(key_size, dtype=np.uint16)
                            k_init[:state_k.size] = state_k
                            query_objects.insert(0, q_init)
                            key_objects.insert(0, k_init.view(bfloat16))
                        pair_lhs = iron.tensor(np.concatenate(query_objects).view(bfloat16), device="npu")
                        pair_rhs = iron.tensor(np.concatenate(key_objects), device="npu")
                        readout_count = QUERIES * output_width
                        pair_elements = result_elements + (block_count - 1) * readout_count
                        pair_output = iron.tensor(np.full(pair_elements, np.nan, np.float32), device="npu")
                        host_readouts = [raw[:readout_count].copy(), second_raw[:readout_count].copy()]
                        host_final = second_state.copy()
                        for _ in range(2, block_count):
                            second_rhs.data[key_size:] = host_final.view(bfloat16)
                            correlate(lhs, second_rhs, second_output, **settings)
                            host_readouts.append(second_output.numpy()[:readout_count].copy())
                            host_final = second_output.numpy()[readout_count:].copy()
                        reference = np.concatenate((*host_readouts, host_final))
                        for variant in variants.values():
                            correlate.specialize(**variant).compile()
                            correlate(pair_lhs, pair_rhs, pair_output, **variant)
                            np.testing.assert_array_equal(pair_output.numpy(), reference)
                            pair_output.data[:] = np.nan
                        host_times = []
                        paired_times = {name: [] for name in variants}
                        ordered_variants = tuple(variants.items())
                        for sample in range(25):
                            start = perf_counter_ns()
                            correlate(lhs, rhs, result, **settings)
                            source = result
                            for _ in range(1, block_count):
                                second_rhs.data[key_size:] = source.numpy()[readout_count:].view(bfloat16)
                                correlate(lhs, second_rhs, second_output, **settings)
                                source = second_output
                            host_times.append((perf_counter_ns() - start) / 1000)
                            offset = sample % len(ordered_variants)
                            rotated = ordered_variants[offset:] + ordered_variants[:offset]
                            for name, variant in rotated:
                                start = perf_counter_ns()
                                correlate(pair_lhs, pair_rhs, pair_output, **variant)
                                paired_times[name].append((perf_counter_ns() - start) / 1000)
                        print(json.dumps({"blocks": block_count, "bit_exact_vs_host": True,
                                          "initial_state_loaded": args.load_initial_state,
                                          "host_pair_median_us": median(host_times),
                                          "persistent_pair_median_us": {
                                              name: median(times) for name, times in paired_times.items()
                                          }}), flush=True)
                error = relative_l2(actual, bf16)
                assert error < (.03 if native else 3e-5), error
                timings[passes] = median(duration)
                print(json.dumps({"native_bfp16_ebs8": native, "reuse_query": args.reuse_query, "causal": args.causal, "fused_readout": args.fused_readout, "incoming_state": args.incoming_state, "update_state": args.update_state, "shape": [QUERIES, DEPTH, KEYS],
                                  "passes": passes, "median_dispatch_us": timings[passes],
                                  "relative_l2_vs_fp32": relative_l2(actual, fp32),
                                  "relative_l2_vs_bf16": error, "state_relative_l2_vs_fp32": state_error,
                                  "chained_state_relative_l2_vs_fp32": chained_error,
                                  "chained_readout_relative_l2_vs_fp32": chained_readout_error}), flush=True)
            if args.resident:
                per_pass_us = (timings[256] - timings[64]) / (256 - 64)
                print(json.dumps({"native_bfp16_ebs8": native, "reuse_query": args.reuse_query, "causal": args.causal, "fused_readout": args.fused_readout, "incoming_state": args.incoming_state, "update_state": args.update_state, "resident_pass_us": per_pass_us,
                                  "useful_gflops": 2 * DEPTH * np.count_nonzero(weights) / per_pass_us / 1000}),
                      flush=True)



if __name__ == "__main__":
    main()
