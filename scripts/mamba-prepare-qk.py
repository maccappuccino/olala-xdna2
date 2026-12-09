"""Measure production of Olala's BF16 recurrence panels on XDNA 2."""

import argparse
import json
import os
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from statistics import median
from time import perf_counter_ns

import aie.iron as iron
from aie.dialects.aie import DMAChannelDir, Packet, Transport
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (Acquire, Bd, Buffer, CompileTime, DmaChannel, ExternalFunction, Flow, In, Lock,
                      ObjectFifo, Out, Program, Release, Runtime, TileDma, Worker)
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.utils.npukernel import NPUKernel
from gguf import GGMLQuantizationType, GGUFReader
from ml_dtypes import bfloat16
import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "src/mamba_prepare_qk.cc"
STEPS, RANK, WIDTH = 8, 4, 128
HEADS = 48
PROJECTION_ROWS, PROJECTION_WIDTH, BC_OFFSET = 128, 7680, 6288
RESIDENT_PACKET = 640
STATIC_PARAMETERS = 2 * RESIDENT_PACKET
QK_BLOCKS = 4
SIDECAR = 2 * (8 * 40 + 32 * 8 + 16) + (40 + 32) * 32
RAW_SIDECAR = 2 * (8 * 40 + 32 * 8 + 16) + (17 + 2 * 3 * RANK) * 32
DYNAMIC = 2 * STEPS * RANK * WIDTH
PARAMETERS = 2 * WIDTH + 2 * RANK * WIDTH + STEPS * 2 * (WIDTH // 4) + 8
FRAGMENT = 32
PRIVATE_INPUT = (2 * STEPS + 1) * FRAGMENT
PRIVATE_COEFFICIENTS = 3 * RANK * FRAGMENT
PRIVATE_OUTPUT = (2 * STEPS + 2) * RANK * FRAGMENT


def projection_bc_tap(block, blocks=1, steps=STEPS):
    return TensorAccessPattern((PROJECTION_ROWS, PROJECTION_WIDTH),
                               block * steps * PROJECTION_WIDTH + BC_OFFSET,
                               [blocks, 2, steps, RANK * WIDTH],
                               [steps * PROJECTION_WIDTH if blocks > 1 else 0,
                                RANK * WIDTH, PROJECTION_WIDTH, 1])


def recurrence_qk_oracle(panels, pack):
    packed = panels.view(np.uint16)
    blocks, heads = packed.shape[:2]
    key_width = DYNAMIC // 2
    keys = packed[..., :key_width].reshape(blocks, heads, STEPS * RANK // 8, WIDTH // 8, 8, 8)
    keys = keys.swapaxes(-3, -2).reshape(blocks, heads, STEPS, RANK, WIDTH)
    padded = np.zeros((blocks, heads, STEPS + 2, RANK, WIDTH), dtype=np.uint16)
    padded[:, :, 1:-1] = keys
    padded[1:, :, 0] = keys[:-1, :, -1]
    key_panels = pack(padded.reshape(blocks, heads, (STEPS + 2) * RANK, WIDTH))
    return np.concatenate((packed[..., key_width:], key_panels), axis=-1)


def routed_state_oracle(q, k, v, gate, recurrence_gates, tensor_f32, pack, head):
    sequential = run_path(str(Path(__file__).with_name("mamba-block-recurrence.py")))["sequential"]
    heads = (HEADS,)
    mimo = tensor_f32("blk.0.ssm_mimo_o", (HEADS, RANK, 64))[head]
    skip = tensor_f32("blk.0.ssm_d", heads)[head]
    gates = [value[:, head] for value in recurrence_gates]
    key = np.pad(k[:, head], ((1, 0), (0, 0), (0, 0)))
    output = []
    for start in (0, 32):
        fragment = slice(start, start + 32)
        value = v[:, head, :, fragment]
        z = gate[:, head, :, fragment]
        coefficients = z * np.exp(-np.logaddexp(np.float32(0), -z)) * mimo[:, fragment]
        state, readout = sequential(np.zeros((32, WIDTH), dtype=np.float32), key,
                                    np.pad(value, ((1, 0), (0, 0), (0, 0))),
                                    q[:, head], *gates)
        reduced = ((readout + skip * value) * coefficients).sum(axis=1)
        output.append(np.concatenate((reduced.ravel(), pack(state))))
    return np.stack(output)


@iron.jit(aiecc_flags=["--reclaim-runtime-bds"])
def prepare_qk(dynamic: In, params: In, output: Out, *, count: CompileTime[int],
               shared_norm: CompileTime[bool] = False, from_projection: CompileTime[bool] = False):
    runtime, workers = build_qk_runtime(count, shared_norm, from_projection)
    return Program(NPU2(), runtime, workers=workers).resolve_program()


def lock_markers():
    source = str(SOURCE.with_name("mamba_resident_parameters.cc"))
    return [ExternalFunction(f"mamba_wait_{phase}", source_file=source, arg_types=[],
                             compile_flags=["-O3", f"-DENABLE_WAIT_{phase.upper()}"])
            for phase in ("start", "stop")]


def build_local_bc(output, lanes, waves, shared_rms, counters, wait_trace, consumer_trace):
    """Buffer B/C waves locally until the routed recurrence can consume them."""
    shape = np.ndarray[(64 * 64,), np.dtype[bfloat16]]
    pair_stride = 2 * STEPS * (WIDTH + 2 * int(shared_rms))
    part = np.ndarray[(2 * pair_stride,), np.dtype[bfloat16]]
    full = np.ndarray[(4 * pair_stride,), np.dtype[bfloat16]]
    pair = np.ndarray[(8 * pair_stride,), np.dtype[bfloat16]]
    source = str(SOURCE.with_name("mamba_bc_gather.cc"))

    def kernel(name, types, flag):
        return ExternalFunction(name, source_file=source, arg_types=types,
                                compile_flags=["-O3", f"-D{flag}", *(["-DTRACE_COPY"] if counters and not wait_trace else [])])

    copy = kernel("mamba_bc_copy_4096", [shape, shape], "ENABLE_COPY_4096")
    pack = kernel("mamba_bc_pack_8x128_rms" if shared_rms else "mamba_bc_pack_8x128",
                  [shape] * 4 + [part, np.int32, np.int32], "ENABLE_PACK_RMS" if shared_rms else "ENABLE_PACK_8X128")
    relay = kernel("mamba_bc_copy_8320" if shared_rms else "mamba_bc_copy_8192", [full, full],
                   "ENABLE_COPY_8320" if shared_rms else "ENABLE_COPY_8192")
    unpack = kernel("mamba_bc_unpack_pair_rms" if shared_rms else "mamba_bc_unpack_pair",
                    [pair, full, np.int32], "ENABLE_UNPACK_PAIR_RMS" if shared_rms else "ENABLE_UNPACK_PAIR")
    halves, parts, workers, flows, dmas = [], [], [], [], []
    marks = lock_markers() if wait_trace else []
    omitted_lanes = {(3, 1)} if counters else set()
    if wait_trace:
        omitted_lanes.add((0, 1))
    if consumer_trace:
        omitted_lanes.add((2, 0))
    def unpack_half(paired, windows, unpack_pair):
        for _ in range_(4):
            source_pair = paired.acquire(1)
            for block in range(2):
                unpack_pair(source_pair, windows.acquire(1), block)
                windows.release(1)
            paired.release(1)

    def unpack_repeated(source_pair, filled, free, windows, unpack_pair):
        for _ in range_(waves * 4):
            filled.acquire()
            for block in range(2):
                unpack_pair(source_pair, windows.acquire(1), block)
                windows.release(1)
            free.release()

    def unpack_waits(source_pair, filled, free, windows, unpack_pair, start, stop):
        for _ in range_(waves * 4):
            start()
            filled.acquire()
            stop()
            for block in range(2):
                start()
                target = windows.acquire(1)
                stop()
                unpack_pair(source_pair, target, block)
                windows.release(1)
            free.release()

    for half, memcolumn in enumerate((4, 7)):
        memtile = Tile(memcolumn, 1)
        tile = Tile(7, 4 + half) if lanes == 4 else Tile(memcolumn, 4)
        half_stream = ObjectFifo(full, name=f"bc_windows_{half}", depth=1)
        halves.append(half_stream)
        if waves == 1:
            joined = ObjectFifo(pair, name=f"bc_half_{half}", depth=4)
            parts.append(joined.prod().join([column * 2 * pair_stride for column in range(4)],
                                            tile=memtile, obj_types=[part] * 4, depths=[1] * 4))
            workers.append(Worker(unpack_half, [joined.cons(depth=1), half_stream.prod(), unpack], tile=tile))
            continue

        # A slot is safe to overwrite only after every wave has acquired each
        # of its four segments. The drains visit all slots before looping.
        staging = [Buffer(pair, tile=memtile) for _ in range(4)]
        ready = [[Lock(memtile, init=0) for _ in range(4)] for _ in range(4)]
        taps = [TensorAccessPattern((8 * pair_stride,), column * 2 * pair_stride,
                                    [1, 1, 1, 2 * pair_stride], [0, 0, 0, 1]) for column in range(4)]
        channels, producers = [], []
        for column, tap in enumerate(taps):
            producer = Tile(column, 4 + half)
            incoming = Flow(producer, memtile)
            flows.append(incoming)
            source_part = Buffer(part, tile=producer)
            source_ready, source_free = Lock(producer, init=0), Lock(producer, init=1)
            producers.append((source_part, source_ready, source_free))
            dmas.append(TileDma(producer, [DmaChannel(DMAChannelDir.MM2S, incoming.endpoint(producer), [
                Bd(source_part, acquires=[Acquire(source_ready)], releases=[Release(source_free)])])]))
            channels.append(DmaChannel(DMAChannelDir.S2MM, incoming.endpoint(memtile), [
                Bd(buffer, tap=tap, acquires=[Acquire(ready[slot][column], 0, greater_equal=False)],
                   releases=[Release(ready[slot][column], waves)]) for slot, buffer in enumerate(staging)]))
        parts.append(producers)
        route = Flow(memtile, tile)
        flows.append(route)
        completion = Lock(memtile, init=0)
        channels.append(DmaChannel(DMAChannelDir.MM2S, route.endpoint(memtile), [
            Bd(buffer, tap=tap, acquires=[Acquire(ready[slot][column])], releases=[Release(completion, 0)])
            for slot, buffer in enumerate(staging) for column, tap in enumerate(taps)]))
        dmas.append(TileDma(memtile, channels))
        receiver = Buffer(pair, tile=tile)
        filled, free = Lock(tile, init=0), Lock(tile, init=1)
        dmas.append(TileDma(tile, [DmaChannel(DMAChannelDir.S2MM, route.endpoint(tile), [
            Bd(receiver, acquires=[Acquire(free)], releases=[Release(filled)])])]))
        worker = unpack_waits if wait_trace else unpack_repeated
        workers.append(Worker(worker, [receiver, filled, free, half_stream.prod(), unpack, *marks], tile=tile))

    def retain_and_pack(raw, rest, panels, low_a, low_b, high_a, copy_wave, pack_window):
        for slot in (low_a, low_b, high_a):
            copy_wave(raw.acquire(1), slot)
            raw.release(1)
        high_b = raw.acquire(1)
        for group in range_(4):
            panel = panels.acquire(1)
            for block in range(2):
                pack_window(low_a, low_b, high_a, high_b, panel, group * (2 * STEPS) + block * STEPS, block)
            panels.release(1)
        raw.release(1)
        for _ in range_(26):
            copy_wave(raw.acquire(1), rest.acquire(1))
            rest.release(1)
            raw.release(1)

    def retain_for_replay(raw, rest, panel, filled, free, low_a, low_b, high_a, copy_wave, pack_window):
        for slot in (low_a, low_b, high_a):
            copy_wave(raw.acquire(1), slot)
            raw.release(1)
        high_b = raw.acquire(1)
        for group in range_(4):
            free.acquire()
            for block in range(2):
                pack_window(low_a, low_b, high_a, high_b, panel, group * (2 * STEPS) + block * STEPS, block)
            filled.release()
        raw.release(1)
        for _ in range_(26):
            copy_wave(raw.acquire(1), rest.acquire(1))
            rest.release(1)
            raw.release(1)

    def retain_without_external_drain(raw, panel, filled, free, low_a, low_b, high_a, copy_wave, pack_window):
        for slot in (low_a, low_b, high_a):
            copy_wave(raw.acquire(1), slot)
            raw.release(1)
        high_b = raw.acquire(1)
        for group in range_(4):
            free.acquire()
            for block in range(2):
                pack_window(low_a, low_b, high_a, high_b, panel, group * (2 * STEPS) + block * STEPS, block)
            filled.release()
        raw.release(1)
        for _ in range_(26):
            raw.acquire(1)
            raw.release(1)

    def attach(column, half, raw, workers):
        tile = Tile(column, 4 + half)
        if (column, half) in omitted_lanes:
            args = [raw.cons(depth=1), *parts[half][column],
                    *[Buffer(shape, tile=tile) for _ in range(3)], copy, pack]
            workers.append(Worker(retain_without_external_drain, args, tile=tile))
            return None
        rest = ObjectFifo(shape, name=f"non_bc_{column}_{half}", depth=1)
        target = [parts[half][column].prod()] if waves == 1 else parts[half][column]
        args = [raw.cons(depth=1), rest.prod(), *target,
                *[Buffer(shape, tile=tile) for _ in range(3)], copy, pack]
        worker = retain_and_pack if waves == 1 else retain_for_replay
        workers.append(Worker(worker, args, tile=tile))
        return rest

    def merge_halves(first, second, result, copy_window):
        for _ in range_(waves):
            for half in (first, second):
                for _ in range_(8):
                    copy_window(half.acquire(1), result.acquire(1))
                    result.release(1)
                    half.release(1)

    def merge_waits(first, second, result, copy_window, start, stop):
        for _ in range_(waves):
            for half in (first, second):
                for _ in range_(8):
                    start()
                    source_window = half.acquire(1)
                    stop()
                    start()
                    target = result.acquire(1)
                    stop()
                    copy_window(source_window, target)
                    result.release(1)
                    half.release(1)

    worker = Worker(merge_waits if wait_trace else merge_halves,
                    [*[fifo.cons(depth=1) for fifo in halves], output.prod(), relay, *marks], tile=Tile(7, 2))
    return {"attach": attach, "workers": [*workers, worker], "flows": flows, "dmas": dmas, "omitted_lanes": omitted_lanes}



def build_qk_runtime(count, shared_norm, from_projection, offset=0, recurrence_layout=False,
                     recurrence_kernel=None, private_on_core=False, waves=1, direct_private=False,
                     recurrence_blocks=QK_BLOCKS, routed_floor=False, group_wave=False, transport_floor=False,
                     direct_qk_pack=False, qk_unit_rms=False, shared_rms_epsilon=None, projection_tail=None,
                     compact_rms=False, packet_rms=False, bf16_rms=False, qk_depth=1, split_qk_producers=False, steps=STEPS, carry_rotation=False, panel_drain=False, local_input=None, ungrouped_parameters=False, local_rms=False, resident_parameters=False, wait_trace=False, prefill_first=False, tiled_state_update=False, consumer_trace=False, two_acc_state_update=False, cache_v_state_update=False, group_resident=False, pair_incoming_state=False):
    dynamic_size = 2 * steps * RANK * WIDTH
    params_size = PARAMETERS + (steps - STEPS) * 2 * (WIDTH // 4)
    raw_size = dynamic_size + (2 * (2 * WIDTH + 8) if shared_norm else 0)
    dynamic_type = np.ndarray[(raw_size + (128 if local_rms else 0),), np.dtype[bfloat16]]
    output_size = (2 * steps + 2) * RANK * WIDTH if recurrence_layout else dynamic_size
    if direct_private:
        output_size += steps * 128
    qk_type = np.ndarray[(output_size,), np.dtype[bfloat16]]
    carry_type = np.ndarray[(RANK * WIDTH,), np.dtype[bfloat16]]
    rotation_type = np.ndarray[(2 * (WIDTH // 4),), np.dtype[np.float32]]
    normalized_type = np.ndarray[(dynamic_size,), np.dtype[np.float32]]
    source_type = normalized_type if shared_norm else dynamic_type
    params_type = np.ndarray[(params_size,), np.dtype[np.float32]]
    packet_type = np.ndarray[(RESIDENT_PACKET,), np.dtype[np.float32]]
    resident_type = np.ndarray[(STATIC_PARAMETERS + RESIDENT_PACKET,), np.dtype[np.float32]]
    shared = local_input if local_input is not None else ObjectFifo(dynamic_type, name="dynamic", depth=1)
    dynamic_ingress = shared
    shared_rms = shared_rms_epsilon is not None
    rms_input = None
    if direct_private:
        bc_size = dynamic_size + (4 * steps * RANK if shared_rms else 0)
        bc_type = np.ndarray[(bc_size,), np.dtype[bfloat16]]
        private_group_type = np.ndarray[(steps * count * 131,), np.dtype[bfloat16]]
        source_type = np.ndarray[(bc_size + steps * count * 131,), np.dtype[bfloat16]]
        shared = ObjectFifo(source_type, name="projection_group", depth=1)
        if compact_rms:
            scales_type = np.ndarray[(bc_size - dynamic_size,), np.dtype[bfloat16]]
            dynamic_ingress, scales_ingress, private_group = shared.prod().join(
                [0, dynamic_size, bc_size], tile=Tile(7, 1),
                obj_types=[dynamic_type, scales_type, private_group_type], depths=[1, 1, 1])
            transport = Transport.dma(packet=Packet(), out_of_order=True) if packet_rms else None
            rms_input = ObjectFifo(dynamic_type, name="rms_input", depth=1, transport=transport)
        else:
            bc_ingress, private_group = shared.prod().join(
                [0, bc_size], tile=Tile(7, 1), obj_types=[bc_type, private_group_type], depths=[1, 1])
            dynamic_ingress = ObjectFifo(dynamic_type, name="rms_input", depth=1) if shared_rms else bc_ingress
    normalized = ObjectFifo(normalized_type, name="normalized", depth=1) if shared_norm else shared
    input_params = packet_type if resident_parameters else params_type
    panels = [ObjectFifo(input_params, name=f"parameters_{col}", depth=1) for col in range(count)]
    wide_recurrence = recurrence_kernel is not None and count == 4
    parameter_ingress = panels
    if wide_recurrence and not ungrouped_parameters:
        param_group_type = np.ndarray[(count * params_size,), np.dtype[np.float32]]
        param_group = ObjectFifo(param_group_type, name="parameter_group", depth=1)
        parameter_ingress = [param_group]
        panels = param_group.cons().split([col * params_size for col in range(count)], tile=Tile(offset, 1),
                                          obj_types=[params_type] * count, depths=[1] * count)
    results = [ObjectFifo(qk_type, name=f"qk_{col}", depth=qk_depth) for col in range(count)]
    kernel = ExternalFunction("mamba_rotate_qk" if shared_norm else "mamba_prepare_qk",
                              source_file=str(SOURCE),
                              arg_types=[source_type, resident_type if resident_parameters else params_type, *([carry_type] if recurrence_layout else []),
                                         *([rotation_type] if carry_rotation else []), qk_type],
                              compile_flags=["-O3", f"-DMAMBA_BLOCK_STEPS={steps}", *(["-DPRE_NORMALIZED"] if shared_norm else []),
                                             *(["-DRECURRENCE_LAYOUT"] if recurrence_layout else []),
                                             *(["-DDIRECT_PRIVATE"] if direct_private else []),
                                             *(["-DROUTED_QK_FLOOR"] if transport_floor else []),
                                             *(["-DDIRECT_QK_PACK"] if direct_qk_pack else []),
                                             *(["-DQK_UNIT_RMS"] if qk_unit_rms else []),
                                             *(["-DBF16_RMS"] if bf16_rms else []),
                                             *(["-DSHARED_RMS"] if shared_rms else []),
                                             *(["-DCARRY_ROTATION"] if carry_rotation else []),
                                             *(["-DLOCAL_BC_COLUMNS"] if local_input is not None else []),
                                             *(["-DLOCAL_BC_RMS"] if local_rms else [])])

    def normalize(raw, out, run):
        run(raw.acquire(1), out.acquire(1))
        raw.release(1)
        out.release(1)

    def share_rms(raw, out, epsilon, run):
        run(raw.acquire(1), epsilon, out.acquire(1))
        raw.release(1)
        out.release(1)

    def core(raw, coefficients, out, run):
        run(raw.acquire(1), coefficients.acquire(1), out.acquire(1))
        raw.release(1)
        coefficients.release(1)
        out.release(1)

    def core_with_carry(raw, coefficients, out, carry, run):
        run(raw.acquire(1), coefficients.acquire(1), carry, out.acquire(1))
        raw.release(1)
        coefficients.release(1)
        out.release(1)

    def core_with_rotation(raw, coefficients, out, carry, rotation, run):
        run(raw.acquire(1), coefficients.acquire(1), carry, rotation, out.acquire(1))
        raw.release(1)
        coefficients.release(1)
        out.release(1)

    def core_with_resident_parameters(raw, packets, out, carry, rotation, local, copy_packet, run):
        for slot in range(2):
            copy_packet(packets.acquire(1), local, slot)
            packets.release(1)
        for _ in range_(recurrence_blocks):
            copy_packet(packets.acquire(1), local, 2)
            packets.release(1)
            run(raw.acquire(1), local, carry, rotation, out.acquire(1))
            raw.release(1)
            out.release(1)

    def core_with_parameter_waits(raw, packets, out, carry, rotation, local, copy_packet, run, start, stop):
        for slot in range(2):
            start()
            packet = packets.acquire(1)
            stop()
            copy_packet(packet, local, slot)
            packets.release(1)
        for _ in range_(recurrence_blocks):
            start()
            packet = packets.acquire(1)
            stop()
            copy_packet(packet, local, 2)
            packets.release(1)
            start()
            source = raw.acquire(1)
            stop()
            start()
            result = out.acquire(1)
            stop()
            run(source, local, carry, rotation, result)
            raw.release(1)
            out.release(1)

    if resident_parameters:
        copy_packet = ExternalFunction("mamba_copy_parameters",
                                       source_file=str(SOURCE.with_name("mamba_resident_parameters.cc")),
                                       arg_types=[packet_type, resident_type, np.int32],
                                       compile_flags=["-O3", "-DENABLE_COPY_PARAMETERS"])

    blocks = recurrence_blocks if from_projection else 1

    def fill_block(raw, coefficients, block, raw_dma, coefficient_ports, wave=0):
        if panel_drain:
            # Physical order B0,C0,...,B3,C3. The consumer sees side, token, rank, channel.
            tap = TensorAccessPattern((PROJECTION_ROWS * PROJECTION_WIDTH,), block * steps * WIDTH,
                                      [2, steps, RANK, WIDTH],
                                      [PROJECTION_ROWS * WIDTH, WIDTH, 2 * PROJECTION_ROWS * WIDTH, 1])
        else:
            tap = projection_bc_tap(block, steps=steps) if from_projection else None
        if raw_dma is not None:
            raw_dma.fill(raw, tap=tap)
        ports = len(coefficient_ports)
        if resident_parameters:
            stride = STATIC_PARAMETERS + blocks * RESIDENT_PACKET
            for col, port in enumerate(coefficient_ports):
                first = (wave * count + col) * stride
                offset = first if block == 0 else first + STATIC_PARAMETERS + block * RESIDENT_PACKET
                length = STATIC_PARAMETERS + RESIDENT_PACKET if block == 0 else RESIDENT_PACKET
                tap = TensorAccessPattern((waves * count * stride,), offset,
                                          [1, 1, 1, length], [0, 0, 0, 1])
                port.fill(coefficients, tap)
            return
        width = count * params_size // ports
        for col, port in enumerate(coefficient_ports):
            panel = (wave * blocks + block) * ports + col
            parameter_tap = TensorAccessPattern((waves * blocks * ports, width), panel * width,
                                                [1, 1, 1, width], [0, 0, 0, 1])
            port.fill(coefficients, parameter_tap)

    def transfer(raw, coefficients, result, raw_dma, *ports):
        for block in range(blocks):
            fill_block(raw, coefficients, block, raw_dma, ports[:count])
            for col in range(count):
                panel = block * count + col
                result_tap = TensorAccessPattern((blocks * count, output_size), panel * output_size,
                                                 [1, 1, 1, output_size], [0, 0, 0, 1])
                ports[count + col].drain(result, result_tap, wait=True)

    workers = []
    for col in range(count):
        tile = Tile(offset, 2 + col) if recurrence_kernel is not None else Tile(offset + col, 2)
        if split_qk_producers and col >= 2:
            tile = Tile(7, 2 + col)
        operands = [normalized.cons(), panels[col].cons(), results[col].prod()]
        if recurrence_layout:
            operands.append(Buffer(carry_type, tile=tile))
        worker = core_with_carry if recurrence_layout else core
        if carry_rotation:
            operands.append(Buffer(rotation_type, tile=tile))
            worker = core_with_rotation
        if resident_parameters:
            operands.extend((Buffer(resident_type, tile=tile), copy_packet))
            worker = core_with_resident_parameters
        if wait_trace and col == 0:
            instrumented = Worker(core_with_parameter_waits, [*operands, kernel, *lock_markers()], tile=tile)
            workers.append(instrumented)
        else:
            workers.append(Worker(worker, [*operands, kernel], tile=tile))
    if shared_norm:
        normalizer = ExternalFunction("mamba_normalize_bc", source_file=str(SOURCE),
                                      arg_types=[dynamic_type, normalized_type],
                                      compile_flags=["-O3", "-DNORMALIZE_BC"])
        workers.append(Worker(normalize, [shared.cons(), normalized.prod(), normalizer], tile=Tile(offset, 3)))
    if shared_rms:
        epsilon_type = np.ndarray[(1,), np.dtype[np.float32]]
        epsilon = Buffer(epsilon_type, initial_value=np.array([shared_rms_epsilon], dtype=np.float32))
        normalizer = ExternalFunction("mamba_share_rms", source_file=str(SOURCE),
                                      arg_types=[dynamic_type, epsilon_type, scales_type if compact_rms else bc_type],
                                      compile_flags=["-O3", "-DSHARE_RMS", *(["-DCOMPACT_RMS"] if compact_rms else [])])
        src = rms_input if compact_rms else dynamic_ingress
        dst = scales_ingress if compact_rms else bc_ingress
        args = [src.cons(), dst.prod(), epsilon, normalizer]
        if projection_tail is None:
            workers.append(Worker(share_rms, args, tile=Tile(7, 2)))
        else:
            projection_tail.extend((share_rms, args, waves * blocks))
    if recurrence_kernel is not None:
        return build_recurrence_runtime(fill_block, dynamic_ingress, parameter_ingress, results, workers,
                                        qk_type, recurrence_kernel, private_on_core, waves,
                                        private_group if direct_private else None, blocks, routed_floor, group_wave,
                                        transport_floor, rms_input, packet_rms, steps, params_size,
                                        local_input is not None, ungrouped_parameters, resident_parameters, prefill_first, tiled_state_update, consumer_trace, two_acc_state_update, cache_v_state_update, group_resident, pair_incoming_state)
    runtime = Runtime(transfer, [
        np.ndarray[(PROJECTION_ROWS * PROJECTION_WIDTH,), np.dtype[bfloat16]] if from_projection else dynamic_type,
        np.ndarray[(blocks * count * params_size,), np.dtype[np.float32]],
        np.ndarray[(blocks * count * output_size,), np.dtype[bfloat16]],
        shared.prod(tile=Tile(offset, 0)),
        *[fifo.prod(tile=Tile(offset + col, 0)) for col, fifo in enumerate(panels)],
        *[fifo.cons(tile=Tile(offset + col, 0)) for col, fifo in enumerate(results)],
    ])
    return runtime, workers


def build_recurrence_runtime(fill_block, dynamic, coefficients, qk, workers, qk_type, make_kernel,
                             private_on_core, waves, private_projection, blocks, routed_floor, group_wave,
                             transport_floor, rms_input=None, packet_rms=False, steps=STEPS, params_size=PARAMETERS, local_bc=False, ungrouped_parameters=False, resident_parameters=False, prefill_first=False,
                             tiled_state_update=False, consumer_trace=False, two_acc_state_update=False, cache_v_state_update=False, group_resident=False, pair_incoming_state=False):
    direct_private = private_projection is not None
    weight_words = steps * ((steps + 2) * RANK + RANK * 8) + 16
    sidecar_size = (2 * weight_words + 2 * 3 * RANK * FRAGMENT if direct_private
                    else RAW_SIDECAR if private_on_core else SIDECAR)
    sidecar_type = np.ndarray[(sidecar_size,), np.dtype[bfloat16]]
    result_elements = (blocks * steps + WIDTH) * 32
    stream_readout = blocks * steps > QK_BLOCKS * STEPS or steps != STEPS
    packet_elements = steps * 32 if stream_readout else result_elements
    state_packets = WIDTH // steps if stream_readout else 0
    records = blocks + state_packets if stream_readout else 1
    result_type = np.ndarray[(packet_elements,), np.dtype[np.float32]]
    resident_state_type = np.ndarray[(WIDTH * 32,), np.dtype[np.float32]] if stream_readout else None
    heads = len(qk)
    fragments = 2 * heads
    sidecars = [ObjectFifo(sidecar_type, name=f"sidecar_{fragment}", depth=1) for fragment in range(fragments)]
    results = [ObjectFifo(result_type, name=f"state_{fragment}", depth=1) for fragment in range(fragments)]
    wide = heads == 4
    ingress, egress = sidecars, results
    if wide:
        in_group_type = np.ndarray[(heads * sidecar_size,), np.dtype[bfloat16]]
        out_group_type = np.ndarray[(heads * packet_elements,), np.dtype[np.float32]]
        ingress, egress, sidecars, results = [], [], [None] * fragments, [None] * fragments
        for side in range(2):
            in_group = ObjectFifo(in_group_type, name=f"sidecar_group_{side}", depth=1)
            out_group = ObjectFifo(out_group_type, name=f"state_group_{side}", depth=1)
            memtile = Tile(5 + side, 1)
            sidecars[side::2] = in_group.cons().split([head * sidecar_size for head in range(heads)],
                                                     tile=memtile, obj_types=[sidecar_type] * heads,
                                                     depths=[1] * heads)
            results[side::2] = out_group.prod().join([head * packet_elements for head in range(heads)],
                                                    tile=memtile, obj_types=[result_type] * heads,
                                                    depths=[1] * heads)
            ingress.append(in_group)
            egress.append(out_group)
    kernel = make_kernel(qk_type, sidecar_type, result_type, zero_start=True, split_qk=True,
                         prepare_private=private_on_core, direct_private=direct_private, chain_blocks=blocks,
                         resident_state_type=resident_state_type, routed_floor=routed_floor,
                         transport_floor=transport_floor, steps=steps, tiled_state_update=tiled_state_update, two_acc_state_update=two_acc_state_update,
                         cache_v_state_update=cache_v_state_update, pair_incoming_state=pair_incoming_state)

    def consume(shared, sidecar, state, recurrence):
        target = state.acquire(1)
        for _ in range_(blocks):
            recurrence(shared.acquire(1), sidecar.acquire(1), target)
            shared.release(1)
            sidecar.release(1)
        state.release(1)

    def consume_stream(shared, sidecar, output, state, recurrence, stream_state):
        for _ in range_(blocks):
            recurrence(shared.acquire(1), sidecar.acquire(1), state, output.acquire(1))
            shared.release(1)
            sidecar.release(1)
            output.release(1)
        for panel in range(state_packets):
            stream_state(state, output.acquire(1), panel)
            output.release(1)

    def trace_consumer(shared, sidecar, output, state, recurrence, stream_state, start, stop):
        for _ in range_(blocks):
            start()
            panel = shared.acquire(1)
            stop()
            start()
            private = sidecar.acquire(1)
            stop()
            start()
            result = output.acquire(1)
            stop()
            start()
            recurrence(panel, private, state, result)
            stop()
            shared.release(1)
            sidecar.release(1)
            output.release(1)
        for panel in range(state_packets):
            stream_state(state, output.acquire(1), panel)
            output.release(1)

    for fragment in range(fragments):
        head, side = divmod(fragment, 2)
        tile = Tile(5 + side, 2 + head)
        ports = [qk[head].cons(depth=1), sidecars[fragment].cons(), results[fragment].prod()]
        if stream_readout:
            args = [*ports, Buffer(resident_state_type, tile=tile), *kernel]
            if consumer_trace and fragment == 0:
                workers.append(Worker(trace_consumer, [*args, *lock_markers()], tile=tile))
            else:
                workers.append(Worker(consume_stream, args, tile=tile))
        else:
            workers.append(Worker(consume, [*ports, kernel], tile=tile))

    def transfer(projected, params, operands, states, raw_dma, *ports, prime=False):
        num_params = len(coefficients)
        num_sidecars = len(ingress)
        input_ports = ports[num_params:num_params + num_sidecars]
        lanes_per_port = heads if wide else 1
        output_ports = ports[num_params + num_sidecars:num_params + num_sidecars + len(egress)]

        def drain_wave(wave):
            for fragment, port in enumerate(output_ports):
                panel = wave * records * fragments + fragment
                tap = TensorAccessPattern((waves * records * fragments, packet_elements),
                                          panel * packet_elements,
                                          [1, records, lanes_per_port, packet_elements],
                                          [0, fragments * packet_elements, 2 * packet_elements, 1])
                port.drain(states, tap, wait=True)

        def fill_wave(wave):
            bc_tap = projection_bc_tap(0, blocks, steps)
            raw_dma.fill(projected, tap=bc_tap)
            if rms_input is not None:
                ports[-2].fill(projected, tap=bc_tap, **({"out_of_order_id": 0} if packet_rms else {}))
            param_width = heads * params_size
            param_tap = TensorAccessPattern((waves * blocks, param_width), wave * blocks * param_width,
                                            [1, 1, 1, blocks * param_width], [0, 0, 0, 1])
            ports[0].fill(params, param_tap)
            if direct_private:
                width = heads * 131
                tap = TensorAccessPattern((PROJECTION_ROWS, PROJECTION_WIDTH), wave * width,
                                          [1, 1, blocks * steps, width], [0, 0, PROJECTION_WIDTH, 1])
                ports[-1].fill(projected, tap)
            for side, port in enumerate(input_ports):
                panel = wave * blocks * fragments + side
                tap = TensorAccessPattern((waves * fragments * blocks, sidecar_size), panel * sidecar_size,
                                          [1, blocks, heads, sidecar_size],
                                          [0, fragments * sidecar_size, 2 * sidecar_size, 1])
                port.fill(operands, tap)

        def fill_private(wave, block):
            if direct_private:
                width = heads * 131
                tap = TensorAccessPattern((PROJECTION_ROWS, PROJECTION_WIDTH),
                                          block * steps * PROJECTION_WIDTH + wave * width,
                                          [1, 1, steps, width], [0, 0, PROJECTION_WIDTH, 1])
                ports[-1].fill(projected, tap)
            for fragment, port in enumerate(input_ports):
                panel = (wave * blocks + block) * fragments + fragment
                tap = TensorAccessPattern((waves * fragments * blocks, sidecar_size),
                                          panel * sidecar_size,
                                          [1, 1, lanes_per_port, sidecar_size],
                                          [0, 0, 2 * sidecar_size, 1])
                port.fill(operands, tap)

        def fill_resident_wave(wave, first_block):
            remaining = blocks - first_block
            stride = STATIC_PARAMETERS + blocks * RESIDENT_PACKET
            for lane, port in enumerate(ports[:num_params]):
                base = (wave * heads + lane) * stride
                offset = base + (STATIC_PARAMETERS + first_block * RESIDENT_PACKET if first_block else 0)
                length = remaining * RESIDENT_PACKET + (0 if first_block else STATIC_PARAMETERS)
                tap = TensorAccessPattern((waves * heads * stride,), offset,
                                          [1, 1, 1, length], [0, 0, 0, 1])
                port.fill(params, tap)
            for side, port in enumerate(input_ports):
                panel = (wave * blocks + first_block) * fragments + side
                tap = TensorAccessPattern((waves * fragments * blocks, sidecar_size),
                                          panel * sidecar_size,
                                          [1, remaining, lanes_per_port, sidecar_size],
                                          [0, fragments * sidecar_size, 2 * sidecar_size, 1])
                port.fill(operands, tap)

        if prime:
            drain_wave(0)
            fill_block(projected, params, 0, raw_dma, ports[:num_params], 0)
            fill_private(0, 0)
            return
        # Each wave broadcasts one B/C panel per block to all active heads.
        # Distinct output offsets preserve the terminal state of every head.
        for wave in range(waves):
            if stream_readout and not (prefill_first and wave == 0):
                drain_wave(wave)
            if group_wave:
                fill_wave(wave)
                continue
            first_block = int(prefill_first and wave == 0)
            if group_resident:
                fill_resident_wave(wave, first_block)
                continue
            for block in range(first_block, blocks):
                fill_block(projected, params, block, raw_dma, ports[:num_params], wave)
                fill_private(wave, block)
            if not stream_readout:
                drain_wave(wave)

    def transfer_local(projected, params, operands, states, *ports, prime=False):
        transfer(projected, params, operands, states, None, *ports, prime=prime)

    coefficient_shims = (4, 4, 7, 3) if ungrouped_parameters else (4,) * len(coefficients)
    parameter_elements = waves * heads * (STATIC_PARAMETERS + blocks * RESIDENT_PACKET if resident_parameters
                                          else blocks * params_size)
    runtime = Runtime(transfer_local if local_bc else transfer, [
        np.ndarray[(PROJECTION_ROWS * PROJECTION_WIDTH,), np.dtype[bfloat16]],
        np.ndarray[(parameter_elements,), np.dtype[np.float32]],
        np.ndarray[(waves * fragments * blocks * sidecar_size,), np.dtype[bfloat16]],
        np.ndarray[(waves * fragments * result_elements,), np.dtype[np.float32]],
        *([] if local_bc else [dynamic.prod(tile=Tile(7, 0))]),
        *[fifo.prod(tile=Tile(shim, 0)) for fifo, shim in zip(coefficients, coefficient_shims, strict=True)],
        *[fifo.prod(tile=Tile(5 + fragment % 2, 0)) for fragment, fifo in enumerate(ingress)],
        *[fifo.cons(tile=Tile(5 + fragment % 2, 0)) for fragment, fifo in enumerate(egress)],
        *([rms_input.prod(tile=Tile(4, 0))] if rms_input is not None else []),
        *([private_projection.prod(tile=Tile(7, 0))] if direct_private else []),
    ])
    return runtime, workers


@iron.jit(aiecc_flags=["--reclaim-runtime-bds"])
def projection_and_recurrence(activations: In, weights: In, projected: Out,
                              source: In, coefficients: In, sidecars: In, states: Out, *,
                              private_on_core: CompileTime[bool] = False, lanes: CompileTime[int] = 1,
                              waves: CompileTime[int] = 1, direct_private: CompileTime[bool] = False,
                              blocks: CompileTime[int] = QK_BLOCKS, routed_floor: CompileTime[bool] = False,
                              group_wave: CompileTime[bool] = False, transport_floor: CompileTime[bool] = False,
                              direct_qk_pack: CompileTime[bool] = False, qk_unit_rms: CompileTime[bool] = False,
                              shared_rms_epsilon: CompileTime[float | None] = None,
                              reuse_projection_tile: CompileTime[bool] = False, compact_rms: CompileTime[bool] = False,
                              packet_rms: CompileTime[bool] = False, projection_columns: CompileTime[int] = 4,
                              bf16_rms: CompileTime[bool] = False, qk_depth: CompileTime[int] = 1,
                              split_qk_producers: CompileTime[bool] = False, steps: CompileTime[int] = STEPS,
                              carry_rotation: CompileTime[bool] = False, panel_drain: CompileTime[bool] = False,
                              local_bc: CompileTime[bool] = False, two_row_projection: CompileTime[bool] = False,
                              local_rms: CompileTime[bool] = False, local_counters: CompileTime[bool] = False,
                              resident_parameters: CompileTime[bool] = False, wait_trace: CompileTime[bool] = False,
                              prefill_first: CompileTime[bool] = False, tiled_state_update: CompileTime[bool] = False,
                              consumer_trace: CompileTime[bool] = False, two_acc_state_update: CompileTime[bool] = False,
                              cache_v_state_update: CompileTime[bool] = False, group_resident: CompileTime[bool] = False,
                              pair_incoming_state: CompileTime[bool] = False):
    helpers = run_path(str(Path(__file__).with_name("mamba-block-correlation.py")))
    projection_tail = [] if reuse_projection_tile else None
    local_input = ObjectFifo(np.ndarray[(DYNAMIC + (128 if local_rms else 0),), np.dtype[bfloat16]], name="local_bc", depth=1) if local_bc else None
    connection = build_local_bc(local_input, lanes, waves, local_rms, local_counters, wait_trace,
                                consumer_trace) if local_bc else None
    recurrent, recurrent_workers = build_qk_runtime(
        lanes, shared_norm=False, from_projection=True, offset=4, recurrence_layout=True,
        recurrence_kernel=helpers["multicast_kernel"], private_on_core=private_on_core, waves=waves,
        direct_private=direct_private, recurrence_blocks=blocks, routed_floor=routed_floor, group_wave=group_wave,
        transport_floor=transport_floor, direct_qk_pack=direct_qk_pack, qk_unit_rms=qk_unit_rms,
        shared_rms_epsilon=shared_rms_epsilon, projection_tail=projection_tail, compact_rms=compact_rms,
        packet_rms=packet_rms, bf16_rms=bf16_rms, qk_depth=qk_depth, split_qk_producers=split_qk_producers, steps=steps, carry_rotation=carry_rotation, panel_drain=panel_drain, local_input=local_input,
        ungrouped_parameters=two_row_projection and lanes == 4, local_rms=local_rms,
        resident_parameters=resident_parameters, wait_trace=wait_trace, prefill_first=prefill_first,
        tiled_state_update=tiled_state_update, consumer_trace=consumer_trace,
        two_acc_state_update=two_acc_state_update, cache_v_state_update=cache_v_state_update,
        group_resident=group_resident, pair_incoming_state=pair_incoming_state)
    with helpers["build_partitioned_projection"](after_projection=projection_tail, packet_input=packet_rms,
                                                  columns=projection_columns, panel_drain=panel_drain, local_bc=connection,
                                                  two_rows=two_row_projection) as (projection, projection_workers):
        def pipeline(calls):
            projection_step, projection_args = calls[0]
            recurrence_step, recurrence_args = calls[1]
            recurrence_step._seq_fn(*recurrence_args, prime=True)
            projection_step._seq_fn(*projection_args)
            recurrence_step._seq_fn(*recurrence_args)

        runtime = Runtime.merge([projection, recurrent], name="projection_and_recurrence",
                                run=pipeline if prefill_first else None)
        extras = connection["workers"] if local_bc else []
        if local_bc:
            for flow in connection["flows"]:
                runtime.add_flow(flow)
            for dma in connection["dmas"]:
                runtime.add_tile_dma(dma)
        program = Program(NPU2(), runtime, workers=[*projection_workers, *recurrent_workers, *extras])
        if local_counters:
            from aie.utils.trace.events import CoreEvent

            traced = [extras[0], extras[-1], recurrent_workers[0]] if wait_trace else extras
            if consumer_trace:
                traced = [recurrent_workers[0], recurrent_workers[-2 * lanes]]
            program.enable_trace(1 << 20, workers=traced, egress_shim_col=4 if wait_trace and not consumer_trace else 7,
                                 coretile_events=[CoreEvent.INSTR_EVENT_0, CoreEvent.INSTR_EVENT_1,
                                                  CoreEvent.LOCK_STALL, CoreEvent.STREAM_STALL])
        return program.resolve_program()


@iron.jit(aiecc_flags=["--reclaim-runtime-bds"])
def projection_and_qk(activations: In, weights: In, projected: Out,
                      source: In, coefficients: In, panels: Out, *,
                      recurrence_layout: CompileTime[bool] = False):
    helpers = run_path(str(Path(__file__).with_name("mamba-block-correlation.py")))
    with helpers["build_partitioned_projection"]() as (projection, projection_workers):
        qk, qk_workers = build_qk_runtime(4, shared_norm=False, from_projection=True, offset=4,
                                          recurrence_layout=recurrence_layout)
        # Bind projected and source to the same buffer at dispatch. The merged sequence
        # completes the projection drain before issuing reads for Q/K.
        runtime = Runtime.merge([projection, qk], name="projection_and_qk")
        return Program(NPU2(), runtime, workers=[*projection_workers, *qk_workers]).resolve_program()


@iron.jit
def prepare_private(projected: In, coefficients: In, output: Out, *, count: CompileTime[int]):
    projected_type = np.ndarray[(PRIVATE_INPUT,), np.dtype[bfloat16]]
    coefficient_type = np.ndarray[(PRIVATE_COEFFICIENTS,), np.dtype[np.float32]]
    output_type = np.ndarray[(PRIVATE_OUTPUT,), np.dtype[bfloat16]]
    shapes = (projected_type, coefficient_type, output_type)
    src, params, dst = [[ObjectFifo(shape, name=f"{name}_{col}", depth=1) for col in range(count)]
                        for name, shape in zip(("projection", "mimo", "private"), shapes)]
    kernel = ExternalFunction("mamba_prepare_v", source_file=str(SOURCE.with_name("mamba_prepare_v.cc")),
                              arg_types=list(shapes), compile_flags=["-O3"])

    def core(raw, weights, result, run):
        run(raw.acquire(1), weights.acquire(1), result.acquire(1))
        raw.release(1)
        weights.release(1)
        result.release(1)

    def transfer(raw, weights, result, *ports):
        sizes = (PRIVATE_INPUT, PRIVATE_COEFFICIENTS, PRIVATE_OUTPUT)
        for col in range(count):
            for kind, buffer in enumerate((raw, weights, result)):
                size = sizes[kind]
                tap = TensorAccessPattern((count, size), col * size, [1, 1, 1, size], [0, 0, 0, 1])
                port = ports[kind * count + col]
                if kind < 2:
                    port.fill(buffer, tap)
                else:
                    port.drain(buffer, tap, wait=True)

    shims = [fifo.prod(tile=Tile(col, 0)) for group in (src, params) for col, fifo in enumerate(group)]
    shims += [fifo.cons(tile=Tile(col, 0)) for col, fifo in enumerate(dst)]
    runtime = Runtime(transfer, [
        np.ndarray[(count * PRIVATE_INPUT,), np.dtype[bfloat16]],
        np.ndarray[(count * PRIVATE_COEFFICIENTS,), np.dtype[np.float32]],
        np.ndarray[(count * PRIVATE_OUTPUT,), np.dtype[bfloat16]],
        *shims,
    ])
    workers = [Worker(core, [src[col].cons(), params[col].cons(), dst[col].prod(), kernel],
                      tile=Tile(col, 2)) for col in range(count)]
    return Program(NPU2(), runtime, workers=workers).resolve_program()


def measure_private(data, tensor_f32, helpers, count, export_panels):
    rows = len(data)
    joined_x, joined_z, coefficients = helpers["split_private_projection"](data, tensor_f32)
    prepare_private.specialize(count=count).compile()
    errors, timings = [], []
    gate_matches = 0
    gate_panel = STEPS * RANK * FRAGMENT
    v_panel = PRIVATE_OUTPUT - gate_panel
    panels = np.empty((2 * HEADS, rows // STEPS, PRIVATE_OUTPUT), dtype=np.uint16) if export_panels else None
    for head in range(0, 2 * HEADS, count):
        section = slice(head, head + count)
        coeff = coefficients[section]
        weights = iron.tensor(coeff.copy().ravel(), device="npu")
        for start in range(0, rows, STEPS):
            stop = start + STEPS
            x = joined_x[start:stop + 1, section].transpose(1, 0, 2)
            z = joined_z[start:stop, section].transpose(1, 0, 2)
            source = iron.tensor(np.concatenate((x, z), axis=1).astype(bfloat16).ravel(), device="npu")
            output = iron.tensor(np.full(count * PRIVATE_OUTPUT, np.nan, dtype=bfloat16), device="npu")
            _, timing = prepare_private(source, weights, output, count=count)
            timings.append(timing.npu_time / 1000)
            value = (x[:, :, None] * coeff[:, None, 0]).reshape(count, -1, FRAGMENT).transpose(0, 2, 1)
            value = helpers["pack"](np.pad(value, ((0, 0), (0, 0), (0, RANK))).astype(bfloat16))
            z = z[:, :, None] * coeff[:, None, 1]
            gate = helpers["reduce_gates"](z, coeff[:, 2], False).reshape(count, -1, FRAGMENT)
            gate = helpers["pack"](gate.astype(bfloat16)).astype(np.float32)
            actual = output.numpy().reshape(count, PRIVATE_OUTPUT)
            if panels is not None:
                panels[section, start // STEPS] = actual.view(np.uint16)
            np.testing.assert_array_equal(actual[:, :v_panel], value)
            observed = actual[:, v_panel:].astype(np.float32)
            np.testing.assert_allclose(observed, gate, rtol=.015, atol=.002)
            gate_matches += int(np.count_nonzero(observed == gate))
            errors.extend(helpers["relative_l2"](obs, ref) for obs, ref in zip(observed, gate))
    expected = actual.copy()
    warm = []
    for sample in range(14):
        _, timing = prepare_private(source, weights, output, count=count)
        if sample >= 3:
            warm.append(timing.npu_time / 1000)
    np.testing.assert_array_equal(output.numpy().reshape(count, PRIVATE_OUTPUT), expected)
    if panels is not None:
        np.save(Path(os.environ["OLALA_PROJECTION_TRACE_DIR"]) / "aie_private.npy", panels, allow_pickle=False)
    print(json.dumps({"heads": HEADS, "tokens": rows, "fragments_per_dispatch": count,
                      "capture_hrx_median_us": median(timings), "warm_hrx_median_us": median(warm),
                      "verified_panels": len(errors), "value_exact": True, "gate_l2_max": max(errors),
                      "gate_l2_median": median(errors), "gate_element_agreement": gate_matches / (len(errors) * gate_panel)}))


COMPACT_ROWS = 8
COMPACT_N = 2 * WIDTH
COMPACT_K = 1536


@iron.jit(aiecc_flags=["--reclaim-runtime-bds"])
def compact_bc_projection(activations: In, weights: In, result: Out, *,
                          local: CompileTime[bool], epsilon: CompileTime[float],
                          width: CompileTime[int] = COMPACT_N,
                          coefficients: CompileTime[tuple] = ()):
    return compact_bc_program("local" if local else "raw", epsilon, width, coefficients)


@iron.jit(aiecc_flags=["--reclaim-runtime-bds"])
def compact_bc_ddr(activations: In, weights: In, projected: Out,
                   raw_input: In, result: Out, *,
                   epsilon: CompileTime[float], width: CompileTime[int],
                   coefficients: CompileTime[tuple] = ()):
    return compact_bc_program("ddr", epsilon, width, coefficients)


@iron.jit(aiecc_flags=["--reclaim-runtime-bds"])
def compact_bc_all_heads(activations: In, weights: In, result: Out, coefficients: In, *,
                         epsilon: CompileTime[float], width: CompileTime[int]):
    return compact_bc_program("local", epsilon, width, (), all_heads=True)


@iron.jit(aiecc_flags=["--reclaim-runtime-bds"])
def compact_bc_all_heads_ddr(activations: In, weights: In, projected: Out,
                             raw_input: In, result: Out, coefficients: In, *,
                             epsilon: CompileTime[float], width: CompileTime[int]):
    return compact_bc_program("ddr", epsilon, width, (), all_heads=True)


def compact_bc_program(mode, epsilon, width, coefficients, all_heads=False):
    from collections import Counter
    from inspect import getsource
    from textwrap import dedent
    from unittest.mock import patch

    from aie.dialects._aie_enum_gen import AIETileType
    from aie.iron.device import NPU2Col2, NPU2Col4
    from iron.common import Precision
    from iron.common.design.design import BuiltArray, OperatorDesign
    from iron.operators.flm.gemm import op as sdk

    device = NPU2Col2()
    short_layout = run_path(str(Path(__file__).with_name("flm-short-shape.py")))["short_projection_layout"]
    allocated = Counter()
    part_type = np.ndarray[(COMPACT_ROWS * WIDTH,), np.dtype[bfloat16]]
    contracted = bool(coefficients) or all_heads
    count = width // WIDTH
    groups = count // 2
    heads = HEADS if all_heads else 1
    elements_out = 2 * heads if contracted else WIDTH
    result_type = np.ndarray[(COMPACT_ROWS * elements_out,), np.dtype[bfloat16]]
    coefficient_type = np.ndarray[(heads * (WIDTH + 16),), np.dtype[np.float32]]
    source_file = str(SOURCE.with_name("mamba_compact_bc.cc"))
    flags = ["-O3", f"-DMAMBA_COMPACT_ROWS={COMPACT_ROWS}", f"-DMAMBA_COMPACT_EPSILON={epsilon:.9e}f"]
    if all_heads:
        flags.append(f"-DMAMBA_COMPACT_ALL_HEADS={HEADS}")
        head_kernels = [
            ExternalFunction(f"mamba_contract_head_{kind}", source_file=source_file,
                             arg_types=[part_type, coefficient_type, result_type], compile_flags=flags)
            for kind in ("keys", "queries")
        ]
        coefficient_fifos = [ObjectFifo(coefficient_type, name=f"contract_coefficients_{c}", depth=1)
                             for c in range(2)]
    else:
        kernel = ExternalFunction(
            "mamba_contract_bc" if contracted else "mamba_compact_bc", source_file=source_file,
            arg_types=[part_type, *([coefficient_type] if contracted else []), result_type],
            compile_flags=[*flags, *(["-DMAMBA_COMPACT_CONTRACTION"] if contracted else [])],
        )
        if contracted:
            coefficient_values = np.asarray(coefficients, dtype=np.float32).reshape(count, WIDTH + 16)

    def transfer_tap(mega, col, half):
        row_width = count * elements_out
        return TensorAccessPattern((PROJECTION_ROWS, width), half * 64 * row_width + (2 * mega + col) * elements_out,
                                   [1, 64, elements_out], [0, row_width, 1])


    def place(col=None, row=None, *, tile_type=None, **options):
        if col is None:
            index = allocated[tile_type]
            allocated[tile_type] += 1
            if tile_type == AIETileType.CoreTile:
                col, row = index % 2, 2 + index // 2
            else:
                col, row = index, int(tile_type == AIETileType.MemTile)
        return Tile(col, row, tile_type=tile_type, **options)

    def consume(raw, output, normalize):
        for _ in range_((width // COMPACT_N) * (64 // COMPACT_ROWS)):
            normalize(raw.acquire(1), output.acquire(1))
            output.release(1)
            raw.release(1)

    def consume_contracted(raw, output, normalize, *parameters):
        # The projection and DDR replay both issue all tokens of rank r
        # before rank r+1 on each column.
        for parameter in parameters:
            for _ in range_(64 // COMPACT_ROWS):
                normalize(raw.acquire(1), parameter, output.acquire(1))
                output.release(1)
                raw.release(1)

    def consume_head_groups(raw, output, coefficient, contract):
        for _ in range_(groups):
            matrix = coefficient.acquire(1)
            for _ in range_(64 // COMPACT_ROWS):
                contract(raw.acquire(1), matrix, output.acquire(1))
                output.release(1)
                raw.release(1)
            coefficient.release(1)

    extra_workers = []

    def consumer(c, half, raw, output):
        tile = Tile(c, 4 + half)
        if all_heads:
            args = [raw, output, coefficient_fifos[c].cons(depth=1), head_kernels[c]]
            extra_workers.append(Worker(consume_head_groups, args, tile=tile))
        elif contracted:
            params = [Buffer(coefficient_type, initial_value=coefficient_values[2 * rank + c], tile=tile)
                      for rank in range(groups)]
            extra_workers.append(Worker(consume_contracted, [raw, output, kernel, *params], tile=tile))
        else:
            extra_workers.append(Worker(consume, [raw, output, kernel], tile=tile))

    def make_consumer(c, half, raw):
        if mode != "local":
            return raw
        output = ObjectFifo(result_type, name=f"normalized_bc_{c}_{half}", depth=1)
        consumer(c, half, raw.cons(depth=1), output.prod())
        return output

    # Keep SDK A/B and projection math identical. Segment the row-major join
    # (one core per join); only its destination differs between variants.
    build = dedent(getsource(sdk.ProjectionGEMM.build))
    for before, after in (
        ("mt_out_ty = self.C.obj_type", f"mt_out_ty = np.ndarray[({COMPACT_ROWS} * N_TILE,), bf16_ty]"),
        ("TensorAccessPattern.full((M_TILE, N_TILE)).tile((R, T))",
         f"TensorAccessPattern.full(({COMPACT_ROWS}, N_TILE)).tile((R, T))"),
        ("C_SLICE_LEN * p for p in range(HALF)", f"{COMPACT_ROWS} * N_TILE * p for p in range(HALF)"),
        ("c_l2l3_fifos.append((c, of_c))", "c_l2l3_fifos.append((c, make_compact_consumer(c, h, of_c)))"),
    ):
        if build.count(before) != 1:
            raise RuntimeError(f"FastFlowLM SDK changed around {before}")
        build = build.replace(before, after)
    with iron.set_current_device(device), short_layout(2):
        namespace = {}
        exec(compile(build, sdk.__file__, "exec"),
             {**vars(sdk), "make_compact_consumer": make_consumer, "Tile": place}, namespace)
        sequence = sdk.ProjectionGEMM.sequence
        if mode == "local" and contracted:
            source = dedent(getsource(sequence))
            for before, after in (
                ("return C[half, row_blocks, :, mega_col * COLS + c]",
                 "return compact_output_tap(mega_col, c, half)"),
                ("length_unit=HALF * M_TILE * N_TILE,", f"length_unit=HALF * M_TILE * {elements_out},"),
            ):
                if source.count(before) != 1:
                    raise RuntimeError(f"FastFlowLM SDK changed around {before}")
                source = source.replace(before, after)
            exec(compile(source, sdk.__file__, "exec"),
                 {**vars(sdk), "compact_output_tap": transfer_tap}, namespace)
            sequence = namespace["sequence"]
        with (patch.object(sdk.ProjectionGEMM, "build", namespace["build"]),
              patch.object(sdk.ProjectionGEMM, "sequence", sequence)):
            projection = sdk.ProjectionGEMM(
                M=PROJECTION_ROWS, K=COMPACT_K, N=width, precision=Precision.MEDIUM,
                bfp16_b=True, tile_n=WIDTH, ct_k=128, tile_ma=16,
            )
            array = BuiltArray(OperatorDesign(projection, full_elf=False))
            for column, endpoint in enumerate(array.op.A.handles):
                endpoint._shim_tile = Tile(column, 0)
            runtime = array.runtime(array, "compact_bc")
            if mode == "ddr":
                # Projection consumes both channels on shims 0 and 1. Replay uses
                # shims 2 and 3, with the same four normalization compute tiles.
                inputs, outputs = [], []
                for c in range(2):
                    for half in range(2):
                        raw = ObjectFifo(part_type, name=f"replay_raw_{c}_{half}", depth=1)
                        normalized = ObjectFifo(result_type, name=f"replay_norm_{c}_{half}", depth=1)
                        inputs.append(raw.prod(tile=Tile(c + 2, 0)))
                        outputs.append(normalized.cons(tile=Tile(c + 2, 0)))
                        consumer(c, half, raw.cons(), normalized.prod())

                def tap(lane, output=False):
                    c, half = divmod(lane, 2)
                    elements = elements_out if output else WIDTH
                    row_width = count * elements
                    return TensorAccessPattern((PROJECTION_ROWS, width),
                                               half * 64 * row_width + c * elements,
                                               [groups, 64, elements], [2 * elements if groups > 1 else 0, row_width, 1])

                def replay(raw, result, *dma):
                    for lane, port in enumerate(dma[:4]):
                        port.fill(raw, tap(lane))
                    for lane, port in enumerate(dma[4:]):
                        port.drain(result, tap(lane, output=True), wait=True)

                whole = np.ndarray[(PROJECTION_ROWS * width,), np.dtype[bfloat16]]
                phase = Runtime(replay, [whole, whole, *inputs, *outputs])
                runtime = Runtime.merge([runtime, phase], name="compact_bc_projection_ddr_replay")
            if all_heads:
                # The coefficient MM2S ports are distinct from projection and DDR replay.
                # Queue them before GEMM. Matched result drains imply they have completed.
                rank_values = heads * (WIDTH + 16)
                total_values = count * rank_values

                def coefficients_first(*calls):
                    for step, args in [calls[-1], *calls[:-1]]:
                        step._seq_fn(*args)

                def load_coefficients(data, *ports):
                    for c, port in enumerate(ports):
                        tap = TensorAccessPattern((total_values,), c * groups * rank_values,
                                                  [1, 1, 1, groups * rank_values], [0, 0, 0, 1])
                        port.fill(data, tap, managed=False)

                whole_coefficients = np.ndarray[(total_values,), np.dtype[np.float32]]
                ingress = Runtime(load_coefficients, [whole_coefficients, *[
                    fifo.prod(tile=Tile(4 + c, 0)) for c, fifo in enumerate(coefficient_fifos)
                ]])
                runtime = Runtime.merge([runtime, ingress], name="compact_bc_all_heads",
                                        run=lambda calls: coefficients_first(*calls))
            return Program(NPU2() if all_heads else NPU2Col4(), runtime,
                           workers=[*array.workers, *extra_workers]).resolve_program()



def native_compact_input(library, source, destination):
    import ctypes

    if (source.dtype != np.float32 or destination.dtype != bfloat16
            or source.shape != destination.shape
            or not source.flags.c_contiguous or not destination.flags.c_contiguous):
        raise ValueError("native compact preparation needs contiguous FP32 and BF16 arrays of equal shape")
    module = ctypes.CDLL(str(library.resolve()))
    prepare = module.causal_mamba_prepare
    prepare.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    prepare.restype = None
    prepare(source.ctypes.data, destination.ctypes.data, source.size)


def compact_weight_source(reader, ranks):
    name = "blk.0.ssm_in_dyn.weight"
    entry = next((tensor for tensor in reader.tensors if tensor.name == name), None)
    if entry is None or entry.tensor_type != GGMLQuantizationType.BF16:
        raise ValueError(f"{name}: the compact BC control requires BF16 weights")
    dynamic = entry.data.view(bfloat16).reshape(2 * RANK * WIDTH + 32, COMPACT_K)
    return np.stack([dynamic[(direction * RANK + rank) * WIDTH:(direction * RANK + rank + 1) * WIDTH]
                     for rank in range(ranks) for direction in range(2)]).reshape(2 * WIDTH * ranks, COMPACT_K)


def pack_compact_weights(selected):
    from aie.iron.device import NPU2Col2
    from iron.common import Precision
    from iron.operators.flm import ProjectionGEMM

    short_layout = run_path(str(Path(__file__).with_name("flm-short-shape.py")))["short_projection_layout"]
    with iron.set_current_device(NPU2Col2()), short_layout(2):
        operator = ProjectionGEMM(M=PROJECTION_ROWS, K=COMPACT_K, N=selected.shape[0],
                                  precision=Precision.MEDIUM, bfp16_b=True,
                                  tile_n=WIDTH, ct_k=128, tile_ma=16)
        return np.ascontiguousarray(operator.pack_b(selected.T)).view(np.uint8).ravel()


def compact_weight_contract(selected, ranks, epsilon):
    from hashlib import sha256
    from iron.operators.flm import packing
    from iron.operators.flm.gemm import op as sdk

    packer_modules = {"projection": sdk, "packing": packing, "bfp": sdk.bfp}
    width = selected.shape[0]
    return {
        "format": "olala-compact-bc-flm-ebs8-v1",
        "layer": 0,
        "source_tensor": "blk.0.ssm_in_dyn.weight",
        "source_selection_sha256": sha256(selected.view("<u2")).hexdigest(),
        "rms_epsilon_hex": epsilon.hex(),
        "M": PROJECTION_ROWS,
        "K": COMPACT_K,
        "N": width,
        "order": [f"{side}{rank}" for rank in range(ranks) for side in ("B", "C")],
        "dtype": "BFP16EBS8",
        "rounding": "CONV_EVEN",
        "tile_n": WIDTH,
        "k_tile": sdk.K_TILE,
        "ct_k": 128,
        "tile_ma": 16,
        "s": sdk.S,
        "t": sdk.T,
        "packer_sha256": {name: sha256(Path(module.__file__).read_bytes()).hexdigest()
                          for name, module in packer_modules.items()},
        "weights_file": "weights.bin",
        "weights_bytes": width * COMPACT_K * sdk.bfp.BLOCK_BYTES // sdk.bfp.BLOCK,
    }


def export_compact_weights(destination, model, selected, contract):
    from hashlib import file_digest, sha256
    from tempfile import TemporaryDirectory

    work = SOURCE.parents[1] / ".work"
    destination = destination.resolve()
    if not destination.is_relative_to(work) or destination == work:
        raise ValueError("compact export directory must be inside .work")
    if destination.exists():
        raise FileExistsError(destination)
    packed = pack_compact_weights(selected)
    if packed.nbytes != contract["weights_bytes"]:
        raise ValueError("unexpected FastFlowLM packed weight size")
    with model.open("rb") as stream:
        source_sha256 = file_digest(stream, "sha256").hexdigest()
    manifest = dict(contract, source_sha256=source_sha256, weights_sha256=sha256(packed).hexdigest())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".compact-bc-", dir=destination.parent) as temp:
        staging = Path(temp)
        packed.tofile(staging / contract["weights_file"])
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        staging.rename(destination)
    print(json.dumps({"compact_weights": str(destination), **manifest}), flush=True)


def load_compact_weights(directory, contract):
    from hashlib import sha256
    from string import hexdigits

    manifest = json.loads((directory / "manifest.json").read_text())
    if not isinstance(manifest, dict):
        raise ValueError("compact weight manifest must be an object")
    for key, value in contract.items():
        if manifest.get(key) != value:
            raise ValueError(f"compact weight archive mismatch: {key}")
    digest = manifest.get("source_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in hexdigits for c in digest):
        raise ValueError("compact weight manifest is missing the source GGUF SHA-256")
    with (directory / contract["weights_file"]).open("rb") as stream:
        data = stream.read(contract["weights_bytes"] + 1)
    if len(data) != contract["weights_bytes"] or sha256(data).hexdigest() != manifest.get("weights_sha256"):
        raise ValueError("compact weight payload size or SHA-256 mismatch")
    return np.frombuffer(data, dtype=np.uint8)


def compact_contraction_coefficients(reader, model, prior, ranks, heads=1):
    helpers = run_path(str(Path(__file__).with_name("causal-prefill-cpu.py")))
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    widths = (6288, 1056)
    matrices = []
    for name, width in zip(("ssm_in", "ssm_in_dyn"), widths, strict=True):
        entry = tensors[f"blk.0.{name}.weight"]
        if entry.tensor_type != GGMLQuantizationType.BF16:
            raise ValueError(f"{entry.name}: the contraction requires BF16 weights")
        matrices.append(entry.data.view(bfloat16).reshape(width, COMPACT_K).astype(np.float32))
    left = prior.astype(bfloat16).astype(np.float32)
    projection = np.concatenate([left @ matrix.T for matrix in matrices], axis=1)
    _, state = helpers["load_recurrence"](model)(projection)
    _, norm, bias, *_ = helpers["load_coefficients"](model)
    vectors = np.zeros((2, ranks, heads, WIDTH), dtype=np.float32)
    # B: one element of V_r outer K_r, holding each head's carried V_r fixed.
    vectors[0, :, :, 0] = state.value[:heads, :ranks, 0].T
    # C: one element of Q_r @ S.T, holding one carried state row per head fixed.
    vectors[1] = state.state[None, :heads, 0]
    cosine, sine = np.cos(state.phase[:heads]), np.sin(state.phase[:heads])
    # R.T transforms the contraction vectors, avoiding an intermediate rotary panel.
    rotated_vectors = vectors.copy()
    helpers["_rotate"](rotated_vectors, cosine, -sine)
    rank_bias = bias[:, :heads, :ranks].swapaxes(1, 2)
    coefficients = np.zeros((ranks, 2, heads, WIDTH + 16), dtype=np.float32)
    coefficients[..., :WIDTH] = (rotated_vectors * norm[:, None, None, :]).swapaxes(0, 1)
    coefficients[..., WIDTH] = np.sum(rotated_vectors * rank_bias, axis=-1).swapaxes(0, 1)
    if not np.all(np.isfinite(coefficients)) or not np.all(np.any(coefficients[..., :WIDTH], axis=-1)):
        raise ValueError("the carried Mamba contraction is degenerate on this capture")

    def oracle(normalized):
        panels = normalized.reshape(PROJECTION_ROWS, ranks, 2, WIDTH).swapaxes(1, 2)
        panels = panels[..., None, :] * norm[None, :, None, None, :] + rank_bias[None]
        helpers["_rotate"](panels, cosine, sine)
        return np.sum(panels * vectors[None], axis=-1).swapaxes(1, 2).reshape(PROJECTION_ROWS, 2 * ranks * heads)

    return coefficients.reshape(2 * ranks, heads, WIDTH + 16), oracle



def measure_compact_bc(args):
    from hashlib import sha256
    from aie.utils.npukernel import NPUKernel

    reader = GGUFReader(args.model)
    field = reader.fields["olala.attention.layer_norm_rms_epsilon"]
    epsilon = float(field.parts[field.data[0]][0])
    width = 2 * WIDTH * args.compact_ranks
    selected = None
    packed = None
    if args.compact_export or args.compact_weights:
        selected = compact_weight_source(reader, args.compact_ranks)
        contract = compact_weight_contract(selected, args.compact_ranks, epsilon)
        if args.compact_export:
            export_compact_weights(args.compact_export, args.model, selected, contract)
            return
        packed = load_compact_weights(args.compact_weights, contract)
    coefficients = None
    heads = HEADS if args.compact_all_heads else 1
    if args.compact_contract and not (args.compile_only and args.compact_all_heads):
        capture_loader = run_path(str(Path(__file__).with_name("causal-prefill-replay.py")))["load_capture"]
        prior, capture = capture_loader(args.capture, 0)
        coefficients, contraction_oracle = compact_contraction_coefficients(
                reader, args.model, prior, args.compact_ranks, heads)
    raw = compact_bc_projection.specialize(local=False, epsilon=epsilon, width=width)
    if args.compact_all_heads:
        local = compact_bc_all_heads.specialize(epsilon=epsilon, width=width)
        ddr = compact_bc_all_heads_ddr.specialize(epsilon=epsilon, width=width)
    else:
        literals = tuple(map(float, coefficients.ravel())) if args.compact_contract else ()
        local = compact_bc_projection.specialize(local=True, epsilon=epsilon, width=width, coefficients=literals)
        ddr = compact_bc_ddr.specialize(epsilon=epsilon, width=width, coefficients=literals)
    variants = {"raw": raw, "local": local}
    if args.compact_paired:
        variants["ddr_replay"] = ddr
    artifacts = {}
    for mode, design in variants.items():
        image, instructions = design.compile()
        artifacts[mode] = (image, instructions)
        print(json.dumps({"mode": mode, "image": str(image), "instructions": str(instructions),
                          "image_sha256": sha256(image.read_bytes()).hexdigest(),
                          "instructions_sha256": sha256(instructions.read_bytes()).hexdigest(),
                          "mlir": str(image.parent / "input_with_addresses.mlir")}), flush=True)
    if args.compile_only:
        return

    if not args.compact_contract:
        capture_loader = run_path(str(Path(__file__).with_name("causal-prefill-replay.py")))["load_capture"]
        capture = capture_loader(args.capture, 0)[0]
    hidden = capture.astype(bfloat16)
    if packed is None:
        selected = compact_weight_source(reader, args.compact_ranks)
        packed = pack_compact_weights(selected)
    if args.compact_native_a:
        from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor

        source = iron.zeros((capture.size,), dtype=bfloat16, device="npu")
        if not isinstance(source, HRXTensor):
            raise RuntimeError("native compact preparation requires a persistent HRX mapping")
        native_compact_input(args.compact_native_a, capture.ravel(), source.data)
        np.testing.assert_array_equal(source.data.view(np.uint16), hidden.ravel().view(np.uint16))
        # NPUKernel publishes the mapped A through its ordinary HRX binding flush.
    else:
        source = iron.tensor(hidden.ravel(), device="npu")
    weights = iron.tensor(packed, device="npu")
    if args.compact_all_heads:
        coefficient_host = coefficients.reshape(args.compact_ranks, 2, heads, WIDTH + 16).swapaxes(0, 1)
        coefficient_bo = iron.tensor(np.ascontiguousarray(coefficient_host).ravel(), device="npu")
    output = iron.zeros((PROJECTION_ROWS * width,), dtype=bfloat16, device="npu")
    staging = iron.zeros((PROJECTION_ROWS * width,), dtype=bfloat16, device="npu")
    results, blocks = {}, {}
    sequence = ["raw", "local"]
    if args.compact_paired:
        sequence = ["raw", "local", "ddr_replay"]
        if not args.compact_check_only:
            sequence.extend(("ddr_replay", "local"))
    for mode in sequence:
        image, instructions = artifacts[mode]
        bindings = (source, weights, staging, staging, output) if mode == "ddr_replay" else (source, weights, output)
        if args.compact_all_heads and mode != "raw":
            bindings = (*bindings, coefficient_bo)
        before = perf_counter_ns()
        run = NPUKernel(image, instructions, num_host_bos=len(bindings))
        construction_us = (perf_counter_ns() - before) / 1000
        samples, walls = [], []
        for _ in range(1 if args.compact_check_only else 12):
            before = perf_counter_ns()
            _, timing = run(*bindings)
            walls.append((perf_counter_ns() - before) / 1000)
            samples.append(timing.npu_time / 1000)
        values = output.numpy()
        if args.compact_contract and mode != "raw":
            outputs_per_token = coefficients.shape[0] * heads
            observed = values[:2 * PROJECTION_ROWS * outputs_per_token].view(np.float32)
            observed = observed.reshape(PROJECTION_ROWS, outputs_per_token).copy()
        else:
            observed = values.reshape(PROJECTION_ROWS, 2 * args.compact_ranks, WIDTH).astype(np.float32)
        if mode in results:
            np.testing.assert_array_equal(results[mode].view(np.uint32), observed.view(np.uint32))
        results[mode] = observed
        if not args.compact_check_only:
            blocks.setdefault(mode, []).append({"construction_us": construction_us, "first_host_us": walls[0],
                                                "hrx": samples[3:], "host": walls[3:]})
    elapsed = {mode: median(value for block in series for value in block["hrx"]) for mode, series in blocks.items()}
    host = {mode: median(value for block in series for value in block["host"]) for mode, series in blocks.items()}
    raw, observed = results["raw"], results["local"]
    expected = raw / np.sqrt(np.mean(raw * raw, axis=-1, keepdims=True) + epsilon)
    if args.compact_contract:
        expected = contraction_oracle(expected)
    oracle = hidden.astype(np.float32) @ selected.astype(np.float32).T
    error_projection = np.linalg.norm(raw.reshape(oracle.shape) - oracle) / np.linalg.norm(oracle)
    error_normalization = np.linalg.norm(observed - expected) / np.linalg.norm(expected)
    if not (error_projection < .03 and error_normalization < .01):
        raise ValueError(f"compact BC oracle failed: projection {error_projection}, normalization {error_normalization}")
    if args.compact_paired:
        np.testing.assert_array_equal(staging.numpy().view(np.uint16), raw.astype(bfloat16).ravel().view(np.uint16))
        np.testing.assert_array_equal(results["ddr_replay"].view(np.uint32), observed.view(np.uint32))
    report = {"tokens": PROJECTION_ROWS, "rank_vectors": 2 * args.compact_ranks,
              "relative_l2_projection": float(error_projection),
              "relative_l2_normalization": float(error_normalization),
              "native_a_bitwise": bool(args.compact_native_a),
              "persistent_weights": bool(args.compact_weights),
              "frozen_state_contraction": args.compact_contract, "contraction_heads": heads if args.compact_contract else 0,
              "coefficient_bytes": coefficients.nbytes if args.compact_all_heads else 0,
              "final_output_bytes": PROJECTION_ROWS * 2 * args.compact_ranks * (4 * heads if args.compact_contract else 2 * WIDTH),
              "ddr_replay_bitwise": args.compact_paired}
    if not args.compact_check_only:
        report.update(hrx_us=elapsed, host_us=host, blocks=blocks)
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--projection-bundle", type=Path)
    parser.add_argument("--compact-bc", action="store_true", help="isolate local projection and B0/C0 normalization")
    parser.add_argument("--compact-paired", action="store_true", help="compare the same RMS after a DDR loop")
    weight_archive = parser.add_mutually_exclusive_group()
    weight_archive.add_argument("--compact-export", type=Path, help="export packed B/C weights and exit without NPU dispatch")
    weight_archive.add_argument("--compact-weights", type=Path, help="use a compatible persistent B/C weight archive")
    parser.add_argument("--compact-all-heads", action="store_true", help="contract the real prefix state of all 48 heads")
    parser.add_argument("--compact-contract", action="store_true", help="consume B/C with learned weights and a fixed carried-state contraction")
    parser.add_argument("--compact-check-only", action="store_true", help="validate each selected image once without reporting time")
    parser.add_argument("--compact-native-a", type=Path, help="cast FP32 into the mapped A buffer using the native GGML library")
    parser.add_argument("--compact-ranks", type=int, choices=(1, RANK), default=1)
    parser.add_argument("--heads", type=int, choices=(1, 8), default=8)
    parser.add_argument("--shared-normalization", action="store_true")
    parser.add_argument("--export-panels", action="store_true")
    parser.add_argument("--prepare-private", action="store_true")
    parser.add_argument("--direct-projection", action="store_true",
                        help="compare Q/K DMA from the projection buffer to CPU-packed inputs")
    parser.add_argument("--common-image", action="store_true",
                        help="also validate projection and four Q/K heads in one dispatch")
    parser.add_argument("--recurrence-layout", action="store_true",
                        help="emit recurrence Q/K panels with the carried key and padding")
    parser.add_argument("--compile-only", action="store_true",
                        help="compile the routed recurrence image without allocating NPU tensors")
    parser.add_argument("--route-recurrence", action="store_true",
                        help="run both fragments of each selected head directly on chip")
    parser.add_argument("--route-heads", type=int, choices=(1, 2, 4, 8, 12, 16, HEADS // 2, 32, HEADS), default=1)
    parser.add_argument("--route-lanes", type=int, choices=(2, 4), default=2)
    parser.add_argument("--route-tokens", type=int, choices=(32, PROJECTION_ROWS), default=32)
    parser.add_argument("--route-private-on-core", action="store_true",
                        help="also prepare V and SiLU–MIMO on the recurrence cores")
    parser.add_argument("--route-direct-private", action="store_true",
                        help="read private X/Z from the projection buffer on the NPU")
    parser.add_argument("--route-floor", action="store_true",
                        help="replace stream recurrence with sentinels while keeping projection, Q/K and DMA")
    parser.add_argument("--route-group-wave", action="store_true",
                        help="submit each wave of four heads with one DMA task per input")
    parser.add_argument("--route-transport-floor", action="store_true",
                        help="also replace Q/K preparation with a block marker while retaining both transfers")
    parser.add_argument("--route-direct-qk-pack", action="store_true",
                        help="pack Q/K from vector registers directly into the recurrence layout")
    parser.add_argument("--route-qk-unit-rms", action="store_true",
                        help="replace the RMS reduction with unit scale in the sentinel diagnostic")
    parser.add_argument("--route-bf16-rms", action="store_true",
                        help="multiply B/C in BF16 with FP32 accumulation for RMS")
    parser.add_argument("--route-split-qk-producers", action="store_true",
                        help="place the last two Q/K producers in column seven")
    parser.add_argument("--route-block-steps", type=int, choices=(4, 8), default=STEPS)
    parser.add_argument("--route-qk-depth", type=int, choices=(1, 2), default=1,
                        help="buffer one or two prepared blocks at the Q/K producer")
    parser.add_argument("--route-shared-rms", action="store_true",
                        help="compute each B/C RMS scale once for the four routed heads")
    parser.add_argument("--route-reuse-projection-tile", action="store_true",
                        help="run the shared RMS worker on a projection core after its GEMM phase")
    parser.add_argument("--route-compact-rms", action="store_true",
                        help="copy only the FP32 scales out of the RMS core, with B/C fed separately")
    parser.add_argument("--route-packet-rms", action="store_true",
                        help="attempt to share a projection DMA channel using packet routing")
    parser.add_argument("--route-projection-columns", type=int, choices=(2, 4), default=4,
                        help="physical columns occupied by the projection phase")
    parser.add_argument("--route-carry-rotation", action="store_true",
                        help="propagate the FP32 complex rotary phase across blocks on AIE")
    parser.add_argument("--route-panel-drain", action="store_true",
                        help="assemble reordered EBS8 B/C panels in the projection BO, then replay into Q/K")
    parser.add_argument("--route-local-bc", action="store_true",
                        help="join B/C locally and skip its projection BO drain and Q/K readback")
    parser.add_argument("--route-local-bc-shared-rms", action="store_true",
                        help="fuse shared FP32 RMS factors into the local B/C pack")
    parser.add_argument("--route-local-bc-counters", action="store_true",
                        help="record endpoint wait and copy cycles on the eight-head shared RMS graph")
    parser.add_argument("--route-parameter-archive", type=Path,
                        help="use layer-0 gains and biases from an offline archive and keep them per wave")
    parser.add_argument("--route-fifo-trace", action="store_true",
                        help="trace each separate FIFO wait on the resident-parameter two-wave graph")
    parser.add_argument("--route-prefill-first", action="store_true",
                        help="prime the first recurrent block and drain before starting the projection")
    parser.add_argument("--route-compare-qk-depth", action="store_true",
                        help="compare two Q/K producer buffers against one in the same resident graph")
    parser.add_argument("--route-tiled-state-update", action="store_true",
                        help="compare 2x2 state-update microtiles with the original recurrence")
    parser.add_argument("--route-consumer-trace", action="store_true",
                        help="trace recurrence input, output and active compute cycles")
    parser.add_argument("--route-two-acc-state-update", action="store_true",
                        help="compare two live accumulators with the 2x2 state-update reference")
    parser.add_argument("--route-cache-v-state-update", action="store_true",
                        help="compare cached V in the 2x2 update with the original 2x2 reference")
    parser.add_argument("--route-group-resident", action="store_true",
                        help="compare grouped resident and private DMA per wave against per-block DMA")
    parser.add_argument("--route-pair-incoming-state", action="store_true",
                        help="compare two query windows sharing incoming state conversions against 2x2")
    args = parser.parse_args()
    if args.route_pair_incoming_state and (not args.route_tiled_state_update or args.route_two_acc_state_update
                                          or args.route_cache_v_state_update or args.route_group_resident):
        parser.error("--route-pair-incoming-state requires the resident 2x2 graph")
    if args.route_group_resident and (not args.route_tiled_state_update or args.route_two_acc_state_update
                                     or args.route_cache_v_state_update or args.route_heads != 48):
        parser.error("--route-group-resident requires the 48-head resident 2x2 graph")
    if args.route_cache_v_state_update and (not args.route_tiled_state_update or args.route_two_acc_state_update):
        parser.error("--route-cache-v-state-update requires 2x2 without --route-two-acc-state-update")
    if args.route_two_acc_state_update and not args.route_tiled_state_update:
        parser.error("--route-two-acc-state-update requires the 2x2 control")
    if args.route_consumer_trace and not args.route_fifo_trace:
        parser.error("--route-consumer-trace requires --route-fifo-trace")
    if args.route_tiled_state_update and (not args.route_prefill_first or args.route_qk_depth != 1):
        parser.error("--route-tiled-state-update requires resident prefill and depth 1")
    if args.route_compare_qk_depth and (args.route_qk_depth != 2 or not args.route_prefill_first
                                       or args.route_local_bc_counters):
        parser.error("--route-compare-qk-depth requires resident prefill, depth 2 and no trace")
    if args.route_prefill_first and not args.route_parameter_archive:
        parser.error("--route-prefill-first requires resident parameters")
    if args.route_fifo_trace and (not args.route_parameter_archive or not args.route_local_bc_counters):
        parser.error("--route-fifo-trace requires a parameter archive and --route-local-bc-counters")
    if args.route_parameter_archive and (not args.route_local_bc_shared_rms or args.route_heads not in (8, 12, 16, 24, 32, 48)
                                         or (args.route_local_bc_counters and not args.route_fifo_trace)):
        parser.error("--route-parameter-archive requires shared RMS at 8, 12, 16, 24, 32 or 48 heads")
    if args.route_local_bc_counters and (not args.route_local_bc_shared_rms or
                                         (args.route_heads != 8 and not (args.route_heads == 48 and args.route_consumer_trace))):
        parser.error("--route-local-bc-counters requires eight heads or a 48-head consumer trace, with shared local RMS")
    if args.route_local_bc_shared_rms and (not args.route_local_bc or args.route_heads not in (4, 8, 12, 16, 24, 32, 48)):
        parser.error("--route-local-bc-shared-rms requires the local B/C graph at 4, 8, 12, 16, 24, 32 or 48 heads")
    if args.route_local_bc and (not args.route_panel_drain or args.route_heads not in (2, 4, 8, 12, 16, 24, 32, 48)
                               or (args.route_heads >= 4 and args.route_lanes != 4)
                               or args.route_block_steps != 8 or args.route_projection_columns != 4):
        parser.error("--route-local-bc requires 2 or a multiple of 4 heads with four projection columns")
    if args.route_panel_drain and (not args.route_carry_rotation or args.route_group_wave
                                  or args.route_direct_private or args.route_shared_rms):
        parser.error("--route-panel-drain requires the rotation replay with simple per-block B/C DMA")
    if args.route_carry_rotation and (not args.route_recurrence or args.route_floor or args.route_tokens != 128):
        parser.error("--route-carry-rotation requires real routed recurrence at M128")
    if args.compact_all_heads:
        if not args.compact_bc or args.compact_export:
            parser.error("--compact-all-heads requires a compact BC replay")
        args.compact_contract = True
    if args.capture is None and not (args.compact_bc and (args.compact_export or
                                     (args.compile_only and (not args.compact_contract or args.compact_all_heads)))):
        parser.error("--capture is required outside compact export or compact compile-only")
    if (args.compact_export or args.compact_weights) and not args.compact_bc:
        parser.error("compact weight archives require --compact-bc")
    if args.compact_bc:
        measure_compact_bc(args)
        return
    if args.projection_bundle is None:
        parser.error("--projection-bundle is required outside --compact-bc")
    if args.compile_only and not args.route_recurrence:
        parser.error("--compile-only requires --route-recurrence")
    if args.route_split_qk_producers and args.route_lanes != 4:
        parser.error("--route-split-qk-producers requires four routed lanes")
    if args.route_qk_depth != 1 and not args.route_recurrence:
        parser.error("--route-qk-depth requires --route-recurrence")
    if args.route_bf16_rms and (not args.route_recurrence or args.route_qk_unit_rms
                               or args.route_shared_rms or args.route_transport_floor):
        parser.error("--route-bf16-rms requires routed Q/K with local RMS")
    if args.route_tokens != 32 and not args.route_recurrence:
        parser.error("--route-tokens requires --route-recurrence")
    steps = args.route_block_steps
    if steps != STEPS and not (args.route_direct_private and args.route_group_wave and args.route_tokens == PROJECTION_ROWS):
        parser.error("four-token blocks require grouped M128 recurrence with direct X/Z")
    if steps != STEPS and args.route_shared_rms:
        parser.error("four-token blocks require RMS on the Q/K producers")
    route_blocks = args.route_tokens // steps
    params_size = PARAMETERS + (steps - STEPS) * 2 * (WIDTH // 4)
    if args.prepare_private and args.shared_normalization:
        parser.error("--shared-normalization applies to Q/K panels")
    if args.direct_projection and (args.prepare_private or args.shared_normalization):
        parser.error("--direct-projection compares the standard Q/K kernel")
    if args.common_image and (not args.direct_projection or args.heads != 8):
        parser.error("--common-image requires --direct-projection and --heads 8")
    if args.recurrence_layout and not args.common_image:
        parser.error("--recurrence-layout requires --common-image")
    if args.route_recurrence and (args.prepare_private or args.shared_normalization):
        parser.error("--route-recurrence requires the standard causal inputs")
    if args.route_heads != 1 and not args.route_recurrence:
        parser.error("--route-heads requires --route-recurrence")
    if args.route_lanes == 4 and (not args.route_recurrence or args.route_heads < 4):
        parser.error("--route-lanes 4 requires routed recurrence over 4, 8, 12, 16, 24, 32 or 48 heads")
    if args.route_heads == HEADS // 2 and not (args.route_lanes == 4 and args.route_tokens == PROJECTION_ROWS):
        parser.error("24 routed heads require four lanes and M128")
    if args.route_private_on_core and not args.route_recurrence:
        parser.error("--route-private-on-core requires --route-recurrence")
    if args.route_direct_private and not (args.route_lanes == 4 and args.route_private_on_core):
        parser.error("--route-direct-private requires four routes and --route-private-on-core")
    if args.route_floor and not (args.route_recurrence and args.route_tokens == PROJECTION_ROWS):
        parser.error("--route-floor requires streaming M128 recurrence")
    if args.route_group_wave and not (args.route_tokens == PROJECTION_ROWS and args.route_lanes == 4):
        parser.error("--route-group-wave requires the four-lane streaming M128 design")
    if args.route_transport_floor and not args.route_floor:
        parser.error("--route-transport-floor requires --route-floor")
    if args.route_direct_qk_pack and (not args.route_recurrence or args.route_transport_floor):
        parser.error("--route-direct-qk-pack requires routed Q/K computation")
    if args.route_qk_unit_rms and (not args.route_floor or args.route_transport_floor):
        parser.error("--route-qk-unit-rms requires the Q/K sentinel diagnostic")
    if args.route_shared_rms and (not args.route_direct_private or args.route_qk_unit_rms or args.route_transport_floor):
        parser.error("--route-shared-rms requires direct private routing and full Q/K preparation")
    if args.route_reuse_projection_tile and not args.route_shared_rms:
        parser.error("--route-reuse-projection-tile requires --route-shared-rms")
    if args.route_compact_rms and not (args.route_shared_rms and args.route_group_wave):
        parser.error("--route-compact-rms requires shared RMS and grouped DMA")
    if args.route_packet_rms and not (args.route_reuse_projection_tile and args.route_compact_rms):
        parser.error("--route-packet-rms requires tile reuse and compact RMS")
    if args.route_projection_columns == 2 and (not args.route_recurrence or args.route_reuse_projection_tile):
        parser.error("two projection columns require routed recurrence without projection tile reuse")
    helpers = run_path(str(Path(__file__).with_name("mamba-block-correlation.py")))
    reader = GGUFReader(args.model)
    tensors = {tensor.name: tensor for tensor in reader.tensors}

    @lru_cache(maxsize=None)
    def tensor_f32(name, shape):
        entry = tensors[name]
        data = entry.data
        if entry.tensor_type == GGMLQuantizationType.BF16:
            data = data.view(bfloat16)
        elif entry.tensor_type not in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
            raise ValueError(f"{name}: unexpected type {entry.tensor_type}")
        return data.reshape(shape).astype(np.float32)

    eps_field = reader.fields["olala.attention.layer_norm_rms_epsilon"]
    epsilon = np.float32(eps_field.parts[eps_field.data[0]][0])
    if args.route_recurrence:
        heads = args.route_heads
        lanes = min(heads, args.route_lanes)
        waves = heads // lanes
        design_options = dict(
            private_on_core=args.route_private_on_core, lanes=lanes, waves=waves,
            direct_private=args.route_direct_private, blocks=route_blocks,
            routed_floor=args.route_floor, group_wave=args.route_group_wave,
            transport_floor=args.route_transport_floor, direct_qk_pack=args.route_direct_qk_pack,
            qk_unit_rms=args.route_qk_unit_rms,
            shared_rms_epsilon=float(epsilon) if args.route_shared_rms else None,
            reuse_projection_tile=args.route_reuse_projection_tile, compact_rms=args.route_compact_rms,
            packet_rms=args.route_packet_rms, projection_columns=args.route_projection_columns,
            bf16_rms=args.route_bf16_rms, qk_depth=args.route_qk_depth,
            split_qk_producers=args.route_split_qk_producers, steps=steps)
        control_options = {**design_options, "qk_depth": 1} if args.route_compare_qk_depth else design_options
        design = projection_and_recurrence.specialize(**design_options, carry_rotation=args.route_carry_rotation,
                                                       panel_drain=args.route_panel_drain, local_bc=args.route_local_bc,
                                                       two_row_projection=args.route_local_bc, local_rms=args.route_local_bc_shared_rms,
                                                       local_counters=args.route_local_bc_counters,
                                                       resident_parameters=args.route_parameter_archive is not None, wait_trace=args.route_fifo_trace,
                                                       prefill_first=args.route_prefill_first,
                                                       tiled_state_update=args.route_tiled_state_update and not args.route_two_acc_state_update,
                                                       consumer_trace=args.route_consumer_trace,
                                                       two_acc_state_update=args.route_two_acc_state_update,
                                                       cache_v_state_update=args.route_cache_v_state_update, group_resident=args.route_group_resident,
                                                       pair_incoming_state=args.route_pair_incoming_state)
        if args.compile_only:
            artifacts = {}
            with iron.set_current_device(NPU2()):
                artifacts["candidate"] = design.compile()
                if args.route_carry_rotation:
                    control = projection_and_recurrence.specialize(
                        **control_options, carry_rotation=args.route_panel_drain,
                        panel_drain=args.route_local_bc, two_row_projection=args.route_local_bc,
                        local_bc=args.route_local_bc_shared_rms, local_rms=args.route_parameter_archive is not None,
                        resident_parameters=args.route_prefill_first,
                        prefill_first=args.route_compare_qk_depth or args.route_tiled_state_update,
                        tiled_state_update=args.route_two_acc_state_update or args.route_cache_v_state_update or args.route_group_resident or args.route_pair_incoming_state)
                    artifacts["control"] = control.compile()
            records = {mode: {name: {"path": str(path), "sha256": sha256(Path(path).read_bytes()).hexdigest()}
                              for name, path in zip(("image", "transaction"), paths, strict=True)}
                       for mode, paths in artifacts.items()}
            print(json.dumps({"compiled": True, "heads": heads, "tokens": args.route_tokens,
                              "lanes": lanes, "qk_depth": args.route_qk_depth, "artifacts": records}))
            return

    capture_rows = max(40, args.route_tokens)
    hidden = helpers["read_dump"](args.capture, "00_in", (1536, capture_rows, 1, 1)).reshape(capture_rows, 1536)
    activations = np.zeros((PROJECTION_ROWS, 1536), dtype=bfloat16)
    activations[:capture_rows] = hidden.astype(bfloat16)
    bundle = args.projection_bundle
    projection = NPUKernel(bundle / "mamba-flm-128.xclbin", bundle / "mamba-flm-128.txn",
                           num_host_bos=3)

    with iron.set_current_device(NPU2()):
        lhs = iron.tensor(activations.ravel(), device="npu")
        rhs = iron.tensor(np.fromfile(bundle / "layer-0.bfp16", dtype=np.uint8), device="npu")
        flat = iron.zeros((128 * 7680,), dtype=bfloat16, device="npu")
        projection(lhs, rhs, flat)
        output = flat.numpy().reshape(128, 7680)[:args.route_tokens].astype(np.float32)
        if args.prepare_private:
            measure_private(output, tensor_f32, helpers, args.heads, args.export_panels)
            return
        q, k, value, gate, angles, raw = helpers["fastflow_operands_from_data"](output, tensor_f32, epsilon)
        dt_bias = tensor_f32("blk.0.ssm_dt_bias", (HEADS,))
        recurrence_gates = helpers["prepare_recurrence_operands"](q, k, angles, raw, dt_bias)
        dt = np.logaddexp(np.float32(0), raw[:, :, 0] + dt_bias)
        increment = dt[:, :, None] * (np.tanh(angles)[:, None, :] * np.float32(np.pi))
        rotation = increment if args.route_carry_rotation else np.cumsum(increment, axis=0)
        phases = np.stack((np.cos(rotation), np.sin(rotation)), axis=2)
        norms = np.concatenate([tensor_f32(f"blk.0.ssm_{name}_norm.weight", (WIDTH,)) for name in ("b", "c")])
        biases = np.stack([tensor_f32(f"blk.0.ssm_{name}_bias", (HEADS, RANK, WIDTH)) for name in ("b", "c")], axis=1)
        if args.route_recurrence:
            params = np.zeros((route_blocks, heads, params_size), dtype=np.float32)
            for block in range(route_blocks):
                start = block * steps
                params[block, :, :2 * WIDTH] = norms
                params[block, :, 2 * WIDTH:2 * WIDTH + 2 * RANK * WIDTH] = biases[:heads].reshape(heads, -1)
                params[block, :, 2 * WIDTH + 2 * RANK * WIDTH:-8] = phases[
                    start:start + steps, :heads].transpose(1, 0, 2, 3).reshape(heads, -1)
                params[block, :, -8:-6] = epsilon, block
                if args.route_direct_private:
                    params[block, :, -6] = np.arange(heads) % lanes
            coefficients = iron.tensor(params.reshape(route_blocks, waves, lanes, params_size)
                                       .transpose(1, 0, 2, 3).copy().ravel(), device="npu")
            def pack_sidecars():
                panels = helpers["pack_projected_layer_inputs"](
                    output, tensor_f32, epsilon, routed_head=slice(heads), prepare_private=args.route_private_on_core,
                    direct_private=args.route_direct_private, steps=steps)
                return panels.reshape(waves, lanes, route_blocks, 2, -1).transpose(0, 2, 1, 3, 4).copy()

            host_operands = pack_sidecars()
            if args.route_floor:
                marker = np.arange(waves * route_blocks * lanes * 2, dtype=np.float32)
                marker = marker.reshape(waves, route_blocks, lanes, 2) + 1
                metadata_word = 2 * (steps * ((steps + 2) * RANK + RANK * 8) + 3)
                host_operands[..., metadata_word:metadata_word + 2] = marker[..., None].view(np.uint16)
            host_times = []
            for _ in range(0 if args.route_carry_rotation else 8):
                start = perf_counter_ns()
                pack_sidecars()
                host_times.append((perf_counter_ns() - start) / 1000)
            operands = iron.tensor(host_operands.ravel().view(bfloat16), device="npu")
            if args.route_floor:
                packets = np.concatenate((marker, np.repeat(-marker[:, :1], WIDTH // steps, axis=1)), axis=1)
                reference = np.broadcast_to(packets[..., None], (*packets.shape, steps * 32))
            else:
                reference = np.concatenate([
                    routed_state_oracle(q, k, value, gate, recurrence_gates, tensor_f32, helpers["pack"], head)
                    for head in range(heads)
                ])
            scratch = iron.tensor(np.full(flat.shape, np.nan, dtype=bfloat16), device="npu")
            state = iron.tensor(np.full(reference.size, np.nan, dtype=np.float32), device="npu")
            if args.route_carry_rotation:
                absolute_coefficients = coefficients
                if not args.route_panel_drain:
                    absolute = np.cumsum(increment, axis=0)
                    table = np.stack((np.cos(absolute), np.sin(absolute)), axis=2)
                    for block in range(route_blocks):
                        start = block * steps
                        params[block, :, 2 * WIDTH + 2 * RANK * WIDTH:-8] = table[
                            start:start + steps, :heads].transpose(1, 0, 2, 3).reshape(heads, -1)
                    absolute_coefficients = iron.tensor(params.reshape(route_blocks, waves, lanes, params_size)
                                                       .transpose(1, 0, 2, 3).copy().ravel(), device="npu")
                control = projection_and_recurrence.specialize(**control_options, carry_rotation=args.route_panel_drain,
                                                                 panel_drain=args.route_local_bc, two_row_projection=args.route_local_bc,
                                                                 local_bc=args.route_local_bc_shared_rms,
                                                                 local_rms=args.route_parameter_archive is not None,
                                                                 resident_parameters=args.route_prefill_first,
                                                                 prefill_first=args.route_compare_qk_depth or args.route_tiled_state_update,
                        tiled_state_update=args.route_two_acc_state_update or args.route_cache_v_state_update or args.route_group_resident or args.route_pair_incoming_state)
                candidate_rhs = rhs
                if args.route_panel_drain:
                    permutation = run_path(str(Path(__file__).with_name("replay-mamba-permutation.py")))
                    columns = permutation["consumer_order"]()
                    packed = permutation["permute_weights"]((bundle / "layer-0.bfp16").read_bytes(), columns)
                    candidate_rhs = iron.tensor(np.frombuffer(packed, dtype=np.uint8).copy(), device="npu")
                    indices = np.array([permutation["panel_index"](row, col)
                                        for row in range(PROJECTION_ROWS) for col in range(PROJECTION_WIDTH)])
                    reordered_ref = flat.numpy().reshape(PROJECTION_ROWS, PROJECTION_WIDTH)[:, columns].ravel()
                control.compile()
                design.compile()
                control_label, candidate_label = ("row_major", "panels") if args.route_panel_drain else ("absolute", "carried")
                if args.route_local_bc:
                    control_label, candidate_label = "panels_ddr", "panels_local"
                if args.route_local_bc_shared_rms:
                    control_label, candidate_label = "rms_per_head", "rms_shared"
                programs = {control_label: (control, coefficients if args.route_panel_drain else absolute_coefficients, rhs),
                            candidate_label: (design, coefficients, candidate_rhs)}
                if args.route_local_bc:
                    programs[control_label] = (control, coefficients, candidate_rhs)
                compact_parameter_bytes = None
                if args.route_parameter_archive:
                    directory = args.route_parameter_archive
                    payload = (directory / "parameters.f32").read_bytes()
                    archive = json.loads((directory / "manifest.json").read_text())
                    if sha256(payload).hexdigest() != archive["payload_sha256"]:
                        raise ValueError("resident parameter archive checksum differs")
                    constants = np.frombuffer(payload, dtype="<f4").reshape(HEADS, STATIC_PARAMETERS)[:heads]
                    np.testing.assert_array_equal(constants.view(np.uint32),
                                                  params[0, :, :STATIC_PARAMETERS].view(np.uint32))
                    compact = np.zeros((heads, STATIC_PARAMETERS + route_blocks * RESIDENT_PACKET), dtype=np.float32)
                    compact[:, :STATIC_PARAMETERS] = constants
                    tails = compact[:, STATIC_PARAMETERS:].reshape(heads, route_blocks, RESIDENT_PACKET)
                    tails[..., :params_size - STATIC_PARAMETERS] = params[..., STATIC_PARAMETERS:].transpose(1, 0, 2)
                    compact_parameter_bytes = compact.nbytes
                    control_label, candidate_label = "repeated_parameters", "resident_parameters"
                    programs = {control_label: (control, coefficients, candidate_rhs),
                                candidate_label: (design, iron.tensor(compact.ravel(), device="npu"), candidate_rhs)}
                if args.route_prefill_first:
                    control_label, candidate_label = "serial_admission", "first_block_prefill"
                    if args.route_compare_qk_depth:
                        control_label, candidate_label = "qk_depth_1", "qk_depth_2"
                    if args.route_tiled_state_update:
                        control_label, candidate_label = "state_update_original", "state_update_tiled"
                    if args.route_two_acc_state_update:
                        control_label, candidate_label = "state_update_tiled", "state_update_two_acc"
                    if args.route_cache_v_state_update:
                        control_label, candidate_label = "state_update_tiled", "state_update_cached_v"
                    if args.route_group_resident:
                        control_label, candidate_label = "resident_dma_per_block", "resident_dma_grouped"
                    if args.route_pair_incoming_state:
                        control_label, candidate_label = "state_update_tiled", "state_update_pair_incoming"
                    compact_buffer = iron.tensor(compact.ravel(), device="npu")
                    programs = {control_label: (control, compact_buffer, candidate_rhs),
                                candidate_label: (design, compact_buffer, candidate_rhs)}
                traces = {mode: [] for mode in programs}
                outputs = {}
                modes = (control_label, candidate_label)
                if not args.route_local_bc_counters:
                    modes += (candidate_label, control_label)
                trace_paths = []
                for mode in modes:
                    program, phase_data, weight_data = programs[mode]
                    samples = []
                    omitted = args.route_local_bc and (mode == candidate_label or args.route_local_bc_shared_rms)
                    if omitted:
                        scratch.data.view(np.uint16)[:PROJECTION_ROWS * 1024] = 0xD7D7
                    inputs = (lhs, weight_data, scratch, scratch, phase_data, operands, state)
                    if args.route_local_bc_counters and mode == candidate_label:
                        from tempfile import mkdtemp

                        from aie.utils.trace import TraceConfig
                        from hrx_trace import capture

                        directory = Path(mkdtemp(prefix="mamba-local-bc-trace-", dir=os.environ["TMPDIR"]))
                        config = TraceConfig(trace_size=1 << 20, trace_file=str(directory / "trace.txt"))
                        trace_paths = [str(path) for path in capture(program, config, *inputs)]
                    else:
                        for i in range(1 if args.route_local_bc_counters else 12):
                            _, timing = program(*inputs)
                            if i >= 3:
                                samples.append(timing.npu_time / 1000)
                    traces[mode].append(samples)
                    if args.route_panel_drain and (mode == candidate_label or args.route_local_bc):
                        actual_projection = scratch.numpy().view(np.uint16)
                        published = indices >= PROJECTION_ROWS * 1024 if omitted else slice(None)
                        if trace_paths and mode == candidate_label:
                            rows = np.arange(PROJECTION_ROWS)[:, None]
                            columns = np.arange(PROJECTION_WIDTH)[None, :]
                            lanes_omitted = ((columns // 64) % 4 == 3)
                            if args.route_fifo_trace:
                                lanes_omitted = lanes_omitted | ((columns // 64) % 4 == 0)
                            absent = (rows >= 64) & lanes_omitted
                            if args.route_consumer_trace:
                                absent |= (rows < 64) & (((columns // 64) % 4) == 2)
                            absent &= columns >= 1024
                            published &= ~absent.ravel()
                        np.testing.assert_array_equal(actual_projection[indices[published]],
                                                      reordered_ref.view(np.uint16)[published])
                        if omitted:
                            np.testing.assert_array_equal(actual_projection[:PROJECTION_ROWS * 1024], 0xD7D7)
                    else:
                        np.testing.assert_array_equal(scratch.numpy().view(np.uint16), flat.numpy().view(np.uint16))
                    actual = state.numpy().reshape(waves, route_blocks + WIDTH // steps, lanes, 2, steps * 32)
                    actual = actual.transpose(0, 2, 3, 1, 4).reshape(reference.shape).copy()
                    if mode in outputs:
                        np.testing.assert_array_equal(actual.view(np.uint32), outputs[mode].view(np.uint32))
                    outputs[mode] = actual
                split = steps * route_blocks * 32
                spans = {"readout": slice(0, split), "terminal_state": slice(split, None)}
                def compare(got, expected):
                    return {name: max(helpers["relative_l2"](a[span], b[span])
                                      for a, b in zip(got, expected, strict=True))
                            for name, span in spans.items()}
                against_oracle = {mode: compare(actual, reference) for mode, actual in outputs.items()}
                if any(not np.isfinite(value) or value >= .02
                       for error in against_oracle.values() for value in error.values()):
                    raise ValueError(f"Unexpected routed recurrence L2 errors: {against_oracle}")
                if args.route_panel_drain and (not args.route_local_bc_shared_rms or args.route_parameter_archive):
                    np.testing.assert_array_equal(outputs[candidate_label].view(np.uint32),
                                                  outputs[control_label].view(np.uint32))
                if trace_paths:
                    print(json.dumps({"trace_paths": trace_paths}))
                print(json.dumps({"panel_drain": args.route_panel_drain, "local_bc": args.route_local_bc, "local_shared_rms": args.route_local_bc_shared_rms, "heads": heads, "tokens": steps * route_blocks, "blocks": route_blocks,
                                  "against_fp32": against_oracle,
                                  "candidate_vs_control": compare(outputs[candidate_label], outputs[control_label]),
                                  "hrx_blocks_us": traces, "phase_parameter_bytes": params.nbytes,
                                  "resident_parameter_bytes": compact_parameter_bytes}))
                return
            design.compile()
            timings = []
            first_state = None
            for iteration in range(10):
                _, timing = design(lhs, rhs, scratch, scratch, coefficients, operands, state)
                if iteration >= 2:
                    timings.append(timing.npu_time / 1000)
                state_bits = state.numpy().view(np.uint32)
                if first_state is None:
                    first_state = state_bits.copy()
                else:
                    np.testing.assert_array_equal(state_bits, first_state)
            np.testing.assert_array_equal(scratch.numpy().view(np.uint16), flat.numpy().view(np.uint16))
            actual = state.numpy()
            if args.route_floor:
                np.testing.assert_array_equal(actual.reshape(reference.shape), reference)
                print(json.dumps({"routed_recurrence_floor": True, "tokens": args.route_tokens, "heads": heads,
                                  "lanes": lanes, "direct_private": args.route_direct_private,
                                  "group_wave": args.route_group_wave,
                                  "transport_floor": args.route_transport_floor,
                                  "direct_qk_pack": args.route_direct_qk_pack, "shared_rms": args.route_shared_rms,
                                  "reuse_projection_tile": args.route_reuse_projection_tile, "compact_rms": args.route_compact_rms,
                                  "packet_rms": args.route_packet_rms,
                                  "split_qk_producers": args.route_split_qk_producers,
                                  "projection_columns": args.route_projection_columns,
                                  "qk_unit_rms": args.route_qk_unit_rms, "bf16_rms": args.route_bf16_rms,
                                  "qk_depth": args.route_qk_depth, "block_steps": steps,
                                  "sentinel_elements": reference.size, "hrx_median_us": median(timings)}))
                return
            if route_blocks > QK_BLOCKS:
                records = route_blocks + WIDTH // steps
                actual = actual.reshape(waves, records, lanes, 2, steps * 32).transpose(0, 2, 3, 1, 4)
            actual = actual.reshape(reference.shape)
            split = steps * route_blocks * 32
            errors = [max(helpers["relative_l2"](got[span], expected[span])
                          for got, expected in zip(actual, reference, strict=True))
                      for span in (slice(0, split), slice(split, None))]
            if not all(error < .02 for error in errors):
                raise ValueError(f"Unexpected routed recurrence L2 errors: {errors}")
            print(json.dumps({"routed_recurrence": True, "carry_rotation": args.route_carry_rotation, "heads": heads, "lanes": lanes, "waves": waves,
                              "tokens": steps * route_blocks,
                              "private_on_core": args.route_private_on_core,
                              "direct_private": args.route_direct_private,
                              "group_wave": args.route_group_wave,
                              "direct_qk_pack": args.route_direct_qk_pack, "shared_rms": args.route_shared_rms,
                              "reuse_projection_tile": args.route_reuse_projection_tile, "compact_rms": args.route_compact_rms,
                              "packet_rms": args.route_packet_rms,
                              "split_qk_producers": args.route_split_qk_producers,
                              "projection_columns": args.route_projection_columns,
                              "bf16_rms": args.route_bf16_rms, "qk_depth": args.route_qk_depth, "block_steps": steps,
                              "repeated_state_bit_exact": True,
                              "readout_relative_l2": errors[0], "state_relative_l2": errors[1],
                              "host_sidecar_median_us": median(host_times),
                              "host_sidecar_bytes": host_operands.nbytes,
                              "hrx_median_us": median(timings)}))
            return
        prepare_qk.specialize(count=args.heads).compile()

        variants = [False, True] if args.shared_normalization else [False]
        if args.shared_normalization:
            prepare_qk.specialize(count=args.heads, shared_norm=True).compile()
        hrx_times = {variant: [] for variant in variants}
        errors = {variant: [] for variant in variants}
        exact_elements = {variant: 0 for variant in variants}
        if args.export_panels:
            qk = np.empty((2, len(output), HEADS, RANK, WIDTH), dtype=np.uint16)
        if args.direct_projection:
            direct_params = np.empty((HEADS // args.heads, QK_BLOCKS, args.heads, PARAMETERS), dtype=np.float32)
            direct_expected = np.empty((HEADS // args.heads, QK_BLOCKS, args.heads, DYNAMIC), dtype=bfloat16)
        for start in range(0, len(output), STEPS):
            end = start + STEPS
            dynamic = output[start:end, 6288:7312].reshape(STEPS, 2, RANK, WIDTH)
            packed = dynamic.transpose(1, 0, 2, 3).astype(bfloat16).copy().ravel()
            raw_buffer = iron.tensor(packed, device="npu")
            if args.shared_normalization:
                shared_parameters = np.zeros(2 * WIDTH + 8, dtype=np.float32)
                shared_parameters[:2 * WIDTH] = norms
                shared_parameters[-8] = epsilon
                shared_buffer = iron.tensor(np.concatenate(
                    (packed.view(np.uint16), shared_parameters.view(np.uint16))).view(bfloat16), device="npu")
            for h in range(0, HEADS, args.heads):
                stop = h + args.heads
                params = np.zeros((args.heads, PARAMETERS), dtype=np.float32)
                params[:, :2 * WIDTH] = norms
                params[:, 2 * WIDTH:2 * WIDTH + 2 * RANK * WIDTH] = biases[h:stop].reshape(args.heads, -1)
                params[:, 2 * WIDTH + 2 * RANK * WIDTH:-8] = phases[start:end, h:stop].transpose(1, 0, 2, 3).reshape(args.heads, -1)
                params[:, -8] = epsilon
                parameter_buffer = iron.tensor(params.ravel(), device="npu")
                expected = np.stack((k[start:end, h:stop], q[start:end, h:stop]), axis=1)
                expected = expected.transpose(2, 1, 0, 3, 4).reshape(args.heads, 2, -1, WIDTH)
                expected = helpers["pack"](expected.astype(bfloat16)).reshape(args.heads, DYNAMIC)
                order = variants if (start // STEPS + h // args.heads) % 2 == 0 else variants[::-1]
                paired_results = {}
                for variant in order:
                    result = iron.tensor(np.full(args.heads * DYNAMIC, np.nan, dtype=bfloat16), device="npu")
                    source = shared_buffer if variant else raw_buffer
                    _, timing = prepare_qk(source, parameter_buffer, result, count=args.heads, shared_norm=variant)
                    hrx_times[variant].append(timing.npu_time / 1000)
                    actual = result.numpy().reshape(args.heads, DYNAMIC)
                    paired_results[variant] = actual.copy()
                    if args.export_panels and not variant:
                        blocks = actual.view(np.uint16).reshape(args.heads, 2, STEPS * RANK // 8, WIDTH // 8, 8, 8)
                        dense = blocks.transpose(1, 0, 2, 4, 3, 5).reshape(2, args.heads, STEPS, RANK, WIDTH)
                        qk[:, start:end, h:stop] = dense.transpose(0, 2, 1, 3, 4)
                    try:
                        np.testing.assert_allclose(actual.astype(np.float32), expected.astype(np.float32),
                                                   rtol=.01, atol=.015)
                    except AssertionError:
                        directory = Path(os.environ["OLALA_PROJECTION_TRACE_DIR"])
                        np.savez(directory / "qk-mismatch.npz", actual=actual.astype(np.float32),
                                 expected=expected.astype(np.float32), raw=dynamic, params=params)
                        raise
                    for observed, reference in zip(actual, expected):
                        errors[variant].append(helpers["relative_l2"](observed.astype(np.float32),
                                                                     reference.astype(np.float32)))
                    exact_elements[variant] += int(np.count_nonzero(actual == expected))
                if args.shared_normalization:
                    np.testing.assert_array_equal(paired_results[False], paired_results[True])
                if args.direct_projection:
                    group, block = h // args.heads, start // STEPS
                    direct_params[group, block] = params
                    direct_expected[group, block] = paired_results[False]
        if args.direct_projection:
            timings = []
            count = args.heads
            prepare_qk.specialize(count=count, from_projection=True).compile()
            for coefficients, expected in zip(direct_params, direct_expected):
                params = iron.tensor(coefficients.ravel(), device="npu")
                result = iron.zeros((expected.size,), dtype=bfloat16, device="npu")
                _, timing = prepare_qk(flat, params, result, count=count, from_projection=True)
                np.testing.assert_array_equal(result.numpy().view(np.uint16), expected.ravel().view(np.uint16))
                timings.append(timing.npu_time / 1000)
            print(json.dumps({"direct_projection": True, "verified_panels": HEADS * QK_BLOCKS,
                              "panels_per_dispatch": count * QK_BLOCKS, "bit_exact": True,
                              "hrx_median_us": median(timings)}))
        if args.common_image:
            expected_projection = flat.numpy().view(np.uint16).copy()
            scratch = iron.tensor(np.full(flat.shape, np.nan, dtype=bfloat16), device="npu")
            host_coefficients = direct_params[0, :, :4].copy()
            expected_panels = direct_expected[0, :, :4]
            if args.recurrence_layout:
                # The float immediately after epsilon identifies the block.
                host_coefficients[:, :, -7] = np.arange(QK_BLOCKS)[:, None]
                expected_panels = recurrence_qk_oracle(expected_panels, helpers["pack"])
            coefficients = iron.tensor(host_coefficients.ravel(), device="npu")
            expected_panels = expected_panels.ravel().view(np.uint16)
            panels = iron.zeros((expected_panels.size,), dtype=bfloat16, device="npu")
            design = projection_and_qk.specialize(recurrence_layout=args.recurrence_layout)
            design.compile()
            _, timing = design(lhs, rhs, scratch, scratch, coefficients, panels)
            np.testing.assert_array_equal(scratch.numpy().view(np.uint16), expected_projection)
            np.testing.assert_array_equal(panels.numpy().view(np.uint16), expected_panels)
            if args.recurrence_layout:
                # The previous dispatch left a nonzero carried key on each core.
                panels.data.view(np.uint16)[:] = np.uint16(0x7FC0)
                design(lhs, rhs, scratch, scratch, coefficients, panels)
                np.testing.assert_array_equal(panels.numpy().view(np.uint16), expected_panels)
            print(json.dumps({"common_image": True, "verified_panels": QK_BLOCKS * 4,
                              "recurrence_layout": args.recurrence_layout,
                              "projection_and_panels_bit_exact": True, "hrx_us": timing.npu_time / 1000}))
        if args.export_panels:
            directory = Path(os.environ["OLALA_PROJECTION_TRACE_DIR"])
            np.save(directory / "aie_qk.npy", qk, allow_pickle=False)
        for variant in variants:
            source = shared_buffer if variant else raw_buffer
            result = iron.zeros((args.heads * DYNAMIC,), dtype=bfloat16, device="npu")
            warm = []
            for sample in range(14):
                _, timing = prepare_qk(source, parameter_buffer, result, count=args.heads, shared_norm=variant)
                if sample >= 3:
                    warm.append(timing.npu_time / 1000)
            np.testing.assert_array_equal(result.numpy().reshape(args.heads, DYNAMIC), paired_results[variant])
            print(json.dumps({"heads": HEADS, "tokens": len(output), "heads_per_dispatch": args.heads,
                              "shared_normalization": variant, "capture_hrx_median_us": median(hrx_times[variant]),
                              "warm_hrx_median_us": median(warm),
                              "verified_panels": len(errors[variant]), "relative_l2_max": max(errors[variant]),
                              "relative_l2_median": median(errors[variant]),
                              "bf16_element_agreement": exact_elements[variant] / (len(errors[variant]) * DYNAMIC)}))


if __name__ == "__main__":
    main()
