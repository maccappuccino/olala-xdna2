"""Measure one Olala-shaped INT8 projection with SRAM accumulation and scaled BF16 output."""

import argparse
from contextlib import ExitStack
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import os
from statistics import median
import sys
from time import perf_counter_ns

import aie.iron as iron
from aie.dialects.aie import DMAChannelDir, get_target_model
from aie.extras.dialects.memref import view
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (Acquire, Bd, Buffer, CompileTime, DmaChannel, ExternalFunction, Flow, In, Lock,
                      ObjectFifo, Out, Program, Release, Runtime, TileDma, Worker)
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.utils.trace import TraceConfig
from aie.utils.trace.events import CoreEvent
from ml_dtypes import bfloat16
import numpy as np


T = 64
CONSUMER_PANELS = {1536: 832, 3072: 1664}  # Rounded to the fill kernel’s 32-element alignment.
SOURCE = Path(__file__).resolve().parents[1] / "src/mamba_int8_projection.cc"
BAND_SOURCE = SOURCE.with_name("mamba_int8_bands.cc")


@iron.jit
def projection(a: In, b: In, c: Out, *, m: CompileTime[int], k: CompileTime[int], n: CompileTime[int],
               rows: CompileTime[int], cols: CompileTime[int], replay_b: CompileTime[bool],
               replay_a: CompileTime[bool], panel_k: CompileTime[int], unroll_k: CompileTime[bool],
               pair_m: CompileTime[bool], dma_floor: CompileTime[bool], wide_microtile: CompileTime[bool],
               packet_output: CompileTime[bool], epilogue_probe: CompileTime[str], thin_output: CompileTime[bool],
               trace_config: CompileTime[TraceConfig | None] = None,
               trace_phase: CompileTime[str] = "mac", early_release: CompileTime[bool] = False, output_joins: CompileTime[int] = 1, cursor_k: CompileTime[bool] = False, omit_b_floor: CompileTime[bool] = False, a_splits: CompileTime[int] = 1, output_only_floor: CompileTime[bool] = False, consumer_drain: CompileTime[int] = 0, drain_group: CompileTime[int] = 1,
               init_panel: CompileTime[bool] = False, omit_a_floor: CompileTime[bool] = False,
               group_k: CompileTime[int] = 1, group_prefetch: CompileTime[str] = "none",
               tile_m: CompileTime[int] = T, pair_update: CompileTime[bool] = False,
               pair_a_depth: CompileTime[int] = 2, tile_n: CompileTime[int] = T,
               fixed_bits: CompileTime[int] = 0, fixed_shift: CompileTime[int] = 0,
               register_schedule: CompileTime[str] = "", share_operands: CompileTime[str] = "",
               residency: CompileTime[str] = ""):
    mt, kt, nt = m // tile_m, k // panel_k, n // tile_n
    record_a, record_b = tile_m * (panel_k + 4), tile_n * (panel_k + 4)
    bands = residency.startswith("bands-")
    fused_bands = bands and residency != "bands-held"
    early_band_b_credits = residency != "bands-delayed-b"
    incremental_band_a = residency == "bands-step-a"
    split_mixed_bd = residency == "bands-split-bd"
    mixed_band_b = residency == "bands-mixed-b" or split_mixed_bd
    if bands:
        record_a = record_b = T * panel_k
    m_blocks, n_blocks = mt // rows, nt // cols
    window_a, window_b = kt * record_a, kt * record_b
    panel_a = np.ndarray[(4096 if bands else record_a * group_k,), np.dtype[np.int8]]
    panel_b = np.ndarray[(4096 if bands else record_b * group_k,), np.dtype[np.int8]]
    accum = np.ndarray[(tile_m * tile_n,), np.dtype[np.int32]]
    out_count = CONSUMER_PANELS[consumer_drain] if consumer_drain else (
        64 if epilogue_probe == "sample" else 2 * tile_m if epilogue_probe in ("partial_rms", "partial_rms_vector")
        else 32 if thin_output else tile_m * tile_n
    )
    out_count *= drain_group
    out_type = np.dtype[np.int8] if fixed_bits == 8 else np.dtype[np.int16] if fixed_bits == 16 else np.dtype[bfloat16]
    result = np.ndarray[(out_count,), out_type]
    output_rows = rows // output_joins
    joined = result if packet_output else np.ndarray[(output_rows * out_count,), out_type]
    shims = [Tile(i, 0) for i in range(cols)]
    mem = [Tile(i, 1) for i in range(cols)]
    tiles = [[Tile(i, 2 + r) for r in range(rows)] for i in range(cols)]
    share_a = share_operands in ("a", "ab")
    alternating_b = share_operands == "b-alternating"
    share_b = share_operands in ("b", "ab") or alternating_b
    a_lanes = 0 if output_only_floor or omit_a_floor else rows * a_splits
    columns_per_group = cols // a_splits
    a_cols = [group * columns_per_group + row * columns_per_group // rows
              for group in range(a_splits) for row in range(rows)]
    a_type = np.ndarray[(m_blocks * window_a,), np.dtype[np.int8]] if replay_a else panel_a
    inputs = [ObjectFifo(a_type, name=f"a_{r}", depth=1 if replay_a else 2) for r in range(a_lanes)]
    weight_type = np.ndarray[(window_b,), np.dtype[np.int8]] if replay_b else panel_b
    # N128 doubles the resident K window. Keep two B slots only on
    # columns whose MemTile does not also carry a full A window.
    weights = [ObjectFifo(weight_type, name=f"b_{i}",
                          depth=1 if tile_n == 128 and i in a_cols else 2)
               for i in range(0 if omit_b_floor else cols)]
    outputs = [ObjectFifo(joined, name=f"c_{i}", depth=2) for i in range(cols * output_joins)]
    if share_a:
        a_core = []
    elif replay_a:
        single_a = (group_k > 1 and group_prefetch not in ("a", "both")) or (tile_m == T and panel_k == 192) or (
            pair_m and tile_m == T and panel_k == 96 and epilogue_probe != "sample"
        )
        # A row's full M/K window is shared by all columns and replayed over N.
        a_core = [fifo.cons().forward(tile=mem[col], obj_type=panel_a,
                                     depth=4 if bands else 3 if residency else 1 if single_a else pair_a_depth,
                                     repeat_count=n_blocks)
                  for fifo, col in zip(inputs, a_cols)]
    else:
        a_core = [fifo.cons().forward(tile=mem[col]) for fifo, col in zip(inputs, a_cols)]
    if share_b or mixed_band_b:
        b_core = []
    elif replay_b:
        # Replay the whole K window for each M block before releasing it.
        if bands:
            b_depth = 5
        elif residency:
            b_depth = 3
        elif tile_n == 128:
            b_depth = 2 if panel_k == 64 else 1
        else:
            b_depth = None if group_k == 1 else (2 if group_prefetch in ("b", "both") else 1)
        b_core = [fifo.cons().forward(tile=mem[i], obj_type=panel_b,
                                    depth=b_depth, repeat_count=m_blocks // 2 if pair_m else m_blocks)
                  for i, fifo in enumerate(weights)]
    else:
        b_core = [fifo.cons().forward(tile=mem[i]) for i, fifo in enumerate(weights)]
    if packet_output:
        c_core = [fifo.prod().merge(rows, tile=mem[i]) for i, fifo in enumerate(outputs)]
    else:
        single_c = bool(residency) or tile_n == 128 or (tile_m == T and (pair_m or panel_k >= 128 or
                      (group_k > 1 and out_count == tile_m * tile_n)))
        c_core = []
        for i in range(cols):
            sources = []
            for group in range(output_joins):
                fifo = outputs[i * output_joins + group]
                sources += fifo.prod().join(
                    [r * out_count for r in range(output_rows)], tile=mem[i],
                    obj_types=[result] * output_rows,
                    depths=[1 if single_c else 2] * output_rows,
                )
            c_core.append(sources)

    def kernel(name, args):
        symbol = "UPDATE" if name in ("mamba_int8_init_panel", "mamba_int8_update_pair") else name.rsplit("_", 1)[-1].upper()
        flags = ["-O3", f"-DMAMBA_{symbol}", f"-DMAMBA_K_PANEL={panel_k}", f"-DMAMBA_TILE_M={tile_m}"]
        if tile_n != T:
            flags.append(f"-DMAMBA_TILE_N={tile_n}")
        if group_k > 1:
            flags.append(f"-DMAMBA_GROUP_K={group_k}")
        if name == "mamba_int8_init_panel":
            flags.append("-DMAMBA_INIT_PANEL")
        if name == "mamba_int8_update_pair":
            flags.append("-DMAMBA_PAIR_UPDATE")
        if wide_microtile and symbol == "UPDATE":
            flags.append("-DMAMBA_WIDE_MICROTILE")
        if cursor_k and symbol == "UPDATE":
            flags.append("-DMAMBA_CURSOR_K")
        if symbol == "UPDATE":
            if register_schedule == "bounded4":
                flags.append("-DMAMBA_BOUNDED_K=4")
            elif unroll_k:
                flags.append("-DMAMBA_UNROLL_K")
        if trace_config is not None and ((trace_phase == "mac" and symbol == "UPDATE") or
                                         (trace_phase == "output" and symbol == "FINISH")):
            flags.append("-DMAMBA_TRACE")
        if symbol == "FINISH" and early_release:
            flags.append("-DMAMBA_EARLY_RELEASE")
        if symbol == "FINISH" and epilogue_probe != "full":
            flags.extend([f"-DMAMBA_EPI_{epilogue_probe.upper()}", f"-DMAMBA_OUT_COUNT={out_count}"])
        if symbol == "FINISH" and fixed_bits:
            flags.extend([f"-DMAMBA_FIXED_OUTPUT={fixed_bits}", f"-DMAMBA_FIXED_SHIFT={fixed_shift}"])
        return ExternalFunction(name, source_file=str(SOURCE), arg_types=args,
                                compile_flags=flags)

    clear = kernel("mamba_int8_clear", [accum])
    update = (kernel("mamba_int8_update_pair", [panel_a, panel_a, panel_b, accum, accum])
              if pair_update else kernel("mamba_int8_update", [panel_a, panel_b, accum]))
    initialize = kernel("mamba_int8_init_panel", [panel_a, panel_b, accum]) if init_panel else clear
    resident_kernels = []
    if residency == "pair":
        pair_args = [panel_a, panel_b, panel_a, panel_b, accum]
        flags = ["-O3", "-DMAMBA_UPDATE", f"-DMAMBA_K_PANEL={panel_k}", "-DMAMBA_CURSOR_K",
                 "-DMAMBA_BOUNDED_K=4", "-DMAMBA_GROUP_K=2", "-DMAMBA_SEPARATE_K_PAIR"]
        resident_kernels = [
            ExternalFunction("mamba_int8_init_panel", source_file=str(SOURCE), arg_types=pair_args,
                             compile_flags=[*flags, "-DMAMBA_INIT_PANEL"]),
            ExternalFunction("mamba_int8_update", source_file=str(SOURCE), arg_types=pair_args,
                             compile_flags=flags),
            ExternalFunction("mamba_int8_final_update", source_file=str(SOURCE), arg_types=[*pair_args, result],
                             compile_flags=[*flags, "-DMAMBA_FINAL_UPDATE", f"-DMAMBA_FIXED_SHIFT={fixed_shift}"]),
        ]
    scale_a = np.ndarray[(tile_m,), np.dtype[np.float32]]
    scale_b = np.ndarray[(tile_n,), np.dtype[np.float32]]
    finish_inputs = (scale_a, scale_b) if early_release and residency != "held" else (panel_a, panel_b)
    finish = kernel("mamba_int8_finish", [*finish_inputs, accum, result])
    stash = kernel("mamba_int8_stash", [panel_a, panel_b, scale_a, scale_b]) if early_release else None
    marker = np.ndarray[(1,), np.dtype[np.int32]]
    stamp = kernel("mamba_int8_stamp", [result, marker]) if packet_output or consumer_drain else None

    flows, dmas = [], {}

    def dma(tile, direction, flow, descriptors):
        if tile not in dmas:
            dmas[tile] = TileDma(tile, [])
        dmas[tile].add_channel(DmaChannel(direction, flow.endpoint(tile), descriptors))

    def shared_stream(name, column, window_type, panel_type, depth, repeats, pairs):
        memory = mem[column]
        ingress = Flow(shims[column], memory, name=f"{name}_host")
        broadcast = Flow(memory, [owner for owner, _ in pairs], name=f"{name}_array")
        flows.extend((ingress, broadcast))

        free = Lock(memory, init=depth * repeats, name=f"{name}_free")
        ready = Lock(memory, name=f"{name}_ready")
        windows = [Buffer(window_type, tile=memory, name=f"{name}_window_{i}") for i in range(depth)]
        dma(memory, DMAChannelDir.S2MM, ingress,
            [Bd(window, acquires=[Acquire(free, repeats)], releases=[Release(ready, repeats)])
             for window in windows])
        dma(memory, DMAChannelDir.MM2S, broadcast,
            [Bd(window, acquires=[Acquire(ready)], releases=[Release(free)])
             for window in windows for _ in range(repeats if depth > 1 else 1)])

        readers = {}
        for pair, (owner, neighbor) in enumerate(pairs):
            readers[owner] = readers[neighbor] = shared_slots(f"{name}_pair_{pair}", owner, panel_type, broadcast)
        return ingress, readers

    def shared_slots(name, owner, panel_type, stream):
        slots = [Buffer(panel_type, tile=owner, name=f"{name}_panel_{i}") for i in range(2)]
        credit = [Lock(owner, init=2, name=f"{name}_credit_{i}") for i in range(2)]
        available = [Lock(owner, name=f"{name}_ready_{i}") for i in range(2)]
        # Each slot is visited once by each reader before the DMA can refill it.
        dma(owner, DMAChannelDir.S2MM, stream,
            [Bd(slot, acquires=[Acquire(free_slot, 2)], releases=[Release(arrived, 2)])
             for slot, free_slot, arrived in zip(slots, credit, available)])
        return slots, available, credit

    def interleaved_b_stream(column):
        memory = mem[column]
        name = f"shared_b_{column}"
        ingress = Flow(shims[column], memory, name=f"{name}_host")
        # Alternate B ownership across K and stagger the parity across columns.
        owners = [[tiles[column][r + ((parity + column) % 2)] for r in range(0, rows, 2)]
                  for parity in range(2)]
        broadcasts = [Flow(memory, parity_owners, name=f"{name}_{parity}_array")
                      for parity, parity_owners in enumerate(owners)]
        flows.extend([ingress, *broadcasts])
        windows = [Buffer(weight_type, tile=memory, name=f"{name}_window_{i}") for i in range(2)]
        readers_per_window = 2 * m_blocks
        free = [Lock(memory, init=readers_per_window, name=f"{name}_free_{i}") for i in range(2)]
        ready = [Lock(memory, name=f"{name}_ready_{i}") for i in range(2)]
        dma(memory, DMAChannelDir.S2MM, ingress,
            [Bd(window, acquires=[Acquire(credit, readers_per_window)],
                releases=[Release(arrived, readers_per_window)])
             for window, credit, arrived in zip(windows, free, ready)])
        for parity, broadcast in enumerate(broadcasts):
            half = kt // 2 * record_b
            tap = TensorAccessPattern((1, 2 * half), parity * half, [1, 1, 1, half], [0, 0, 0, 1])
            dma(memory, DMAChannelDir.MM2S, broadcast,
                [Bd(window, tap=tap, acquires=[Acquire(arrived)], releases=[Release(credit)])
                 for window, arrived, credit in zip(windows, ready, free) for _ in range(m_blocks)])
        readers = {}
        for pair, (even, odd) in enumerate(zip(*owners)):
            even_slots = shared_slots(f"{name}_pair_{pair}_even", even, panel_b, broadcasts[0])
            odd_slots = shared_slots(f"{name}_pair_{pair}_odd", odd, panel_b, broadcasts[1])
            # Traverse K in order, while both endpoints advance their own two slots.
            readers[even] = readers[odd] = tuple(
                [e0, o0, e1, o1] for (e0, e1), (o0, o1) in zip(even_slots, odd_slots))
        return ingress, readers

    def mixed_b_stream(column):
        memory = mem[column]
        name = f"mixed_b_{column}"
        even_column = column % 2 == 0
        ingress = Flow(shims[column], memory, src_channel=int(even_column),
                       dst_channel=2 if even_column else 1, name=f"{name}_host")
        broadcast = Flow(memory, tiles[column], src_channel=int(even_column),
                         dst_channel=1, name=f"{name}_array")
        flows.extend((ingress, broadcast))

        # Replay the same resident B windows and stream order as the ObjectFifo.
        first_window = m_blocks * window_a if even_column else 0
        windows = [Buffer(weight_type, tile=memory, address=first_window + i * window_b,
                          name=f"{name}_window_{i}") for i in range(2)]
        free = Lock(memory, init=len(windows) * m_blocks, name=f"{name}_free")
        ready = Lock(memory, name=f"{name}_ready")
        dma(memory, DMAChannelDir.S2MM, ingress,
            [Bd(window, acquires=[Acquire(free, m_blocks)], releases=[Release(ready, m_blocks)])
             for window in windows])
        dma(memory, DMAChannelDir.MM2S, broadcast,
            [Bd(window, acquires=[Acquire(ready)], releases=[Release(free)])
             for window in windows for _ in range(m_blocks)])

        readers = {}
        pair_type = np.ndarray[(8192,), np.dtype[np.int8]]
        for r, owner in enumerate(tiles[column]):
            slot_layout = (("first_even", panel_b, 28672), ("middle", pair_type, 32768),
                           ("last", panel_b, 40960), ("first_odd", panel_b, 45056))
            slots = []
            for role, slot_type, address in slot_layout:
                prefix = f"{name}_{r}_{role}"
                slots.append((Buffer(slot_type, tile=owner, address=address, name=prefix),
                              Lock(owner, name=f"{prefix}_ready"),
                              Lock(owner, init=1, name=f"{prefix}_credit")))
            # Each next B0 reaches its own slot before the DMA waits on B1+B2.
            descriptors = []
            for i in (0, 1, 2, 3, 1, 2):
                slot, arrived, credit = slots[i]
                if i == 1 and split_mixed_bd:
                    first_half = TensorAccessPattern((1, 8192), 0, [1, 1, 1, 4096], [0, 0, 0, 1])
                    second_half = TensorAccessPattern((1, 8192), 4096, [1, 1, 1, 4096], [0, 0, 0, 1])
                    # Locked BDs need both fields. The zero operations leave the
                    # publication lock untouched until the whole slot is valid.
                    descriptors += [
                        Bd(slot, tap=first_half, acquires=[Acquire(credit)], releases=[Release(arrived, 0)]),
                        Bd(slot, tap=second_half, acquires=[Acquire(arrived, 0, greater_equal=False)],
                           releases=[Release(arrived)]),
                    ]
                else:
                    descriptors.append(Bd(slot, acquires=[Acquire(credit)], releases=[Release(arrived)]))
            dma(owner, DMAChannelDir.S2MM, broadcast, descriptors)
            readers[owner] = slots
        return ingress, readers

    a_ingress, b_ingress = [], []
    a_readers, b_readers = {}, {}
    if share_a:
        for r, col in enumerate(a_cols):
            ingress, readers = shared_stream(
                f"shared_a_{r}", col, a_type, panel_a, 1, n_blocks,
                [(tiles[i][r], tiles[i + 1][r]) for i in range(0, cols, 2)])
            a_ingress.append(ingress)
            a_readers.update(readers)
    if share_b or mixed_band_b:
        for i in range(cols):
            if mixed_band_b:
                ingress, readers = mixed_b_stream(i)
            elif alternating_b:
                ingress, readers = interleaved_b_stream(i)
            else:
                ingress, readers = shared_stream(
                    f"shared_b_{i}", i, weight_type, panel_b, 2, m_blocks,
                    [(tiles[i][r + i % 2], tiles[i][r + 1 - i % 2]) for r in range(0, rows, 2)])
            b_ingress.append(ingress)
            b_readers.update(readers)

    def core(a, b, c, scratch, zero, mac, convert, stamp, marker):
        for _ in range_((mt // rows) * (nt // cols)):
            zero(scratch)
            for _ in range_(kt - 1):
                left, right = a.acquire(1), b.acquire(1)
                if not dma_floor:
                    mac(left, right, scratch)
                a.release(1)
                b.release(1)
            last_a, last_b = a.acquire(1), b.acquire(1)
            if not dma_floor:
                mac(last_a, last_b, scratch)
            output = c.acquire(1)
            convert(last_a, last_b, scratch, output)
            if packet_output or consumer_drain:
                stamp(output, marker)
            a.release(1)
            b.release(1)
            c.release(1)

    def core_early(a, b, c, scratch, sa, sb, zero, mac, copy_scales, convert):
        for _ in range_((mt // rows) * (nt // cols)):
            if init_panel:
                zero(a.acquire(1), b.acquire(1), scratch)
                a.release(1)
                b.release(1)
            else:
                zero(scratch)
            for _ in range_(kt // group_k - (2 if init_panel else 1)):
                left, right = a.acquire(1), b.acquire(1)
                if not dma_floor:
                    mac(left, right, scratch)
                a.release(1)
                b.release(1)
            last_a, last_b = a.acquire(1), b.acquire(1)
            if not dma_floor:
                mac(last_a, last_b, scratch)
            copy_scales(last_a, last_b, sa, sb)
            a.release(1)
            b.release(1)
            output = c.acquire(1)
            convert(sa, sb, scratch, output)
            c.release(1)

    def core_resident(a, b, c, scratch, initialize_pair, update_pair, finish_pair):
        for _ in range_(m_blocks * n_blocks):
            left, right = a.acquire(2), b.acquire(2)
            if residency == "pair":
                initialize_pair(left[0], right[0], left[1], right[1], scratch)
            else:
                initialize_pair(left[0], right[0], scratch)
                update_pair(left[1], right[1], scratch)
            a.release(2)
            b.release(2)
            for _ in range_(kt // 2 - 2):
                left, right = a.acquire(2), b.acquire(2)
                if residency == "pair":
                    update_pair(left[0], right[0], left[1], right[1], scratch)
                else:
                    update_pair(left[0], right[0], scratch)
                    update_pair(left[1], right[1], scratch)
                a.release(2)
                b.release(2)
            output = c.acquire(1)
            left, right = a.acquire(2), b.acquire(2)
            if residency == "pair":
                finish_pair(left[0], right[0], left[1], right[1], scratch, output)
            else:
                update_pair(left[0], right[0], scratch)
                update_pair(left[1], right[1], scratch)
                finish_pair(left[1], right[1], scratch, output)
            a.release(2)
            b.release(2)
            c.release(1)

    def core_bands(a, b, c, scratch, initialize_band, update_band, finish_band):
        def slab(stage, output):
            def compute(left, right, row, col):
                offset = row * 1024 + col * 128
                if fused_bands:
                    if stage == "final":
                        finish_band(left, right, scratch, output, offset)
                    else:
                        operation = initialize_band if stage == "initial" else update_band
                        operation(left, right, scratch, offset)
                else:
                    operation = initialize_band if stage == "initial" else update_band
                    operation(left, right, scratch, offset, 0)
                    update_band(left, right, scratch, offset, 1)
                    if stage == "final":
                        finish_band(scratch, output, offset)

            first = a.acquire(1)
            for col in range(4):
                right = b.acquire(col + 1)
                compute(first, right if col == 0 else right[col], 0, col)
            a.release(1)
            if not incremental_band_a:
                left = a.acquire(3)
            right = b.acquire(4)
            for row in range(1, 4):
                if incremental_band_a:
                    left = a.acquire(row)
                    activation_band = left if row == 1 else left[row - 1]
                else:
                    activation_band = left[row - 1]
                compute(activation_band, right[0], row, 0)
            if early_band_b_credits:
                b.release(1)
                right = b.acquire(3)
            b_offset = int(early_band_b_credits)
            for row in range(1, 4):
                for col in range(1, 4):
                    compute(left[row - 1], right[col - b_offset], row, col)
                    if early_band_b_credits and row == 3:
                        b.release(1)
                a.release(1)
            if not early_band_b_credits:
                b.release(4)

        for _ in range_(m_blocks * n_blocks):
            slab("initial", None)
            for _ in range_(kt // 2 - 2):
                slab("update", None)
            slab("final", c.acquire(1))
            c.release(1)

    def core_mixed_bands(a, b, c, scratch, initialize_band, update_band, finish_band):
        def slab(stage, output, first_b):
            def compute(left, right, row, col):
                offset = row * 1024 + col * 128
                if stage == "final":
                    finish_band(left, right, scratch, output, offset)
                else:
                    operation = initialize_band if stage == "initial" else update_band
                    operation(left, right, scratch, offset)

            first, first_ready, first_credit = b[first_b]
            middle, middle_ready, middle_credit = b[1]
            last, last_ready, last_credit = b[2]
            a0 = a.acquire(1)
            first_ready.acquire()
            compute(a0, first, 0, 0)
            middle_ready.acquire()
            b1 = view(middle.op, [4096])
            b2 = view(middle.op, [4096], shift=4096)
            compute(a0, b1, 0, 1)
            compute(a0, b2, 0, 2)
            last_ready.acquire()
            compute(a0, last, 0, 3)
            a.release(1)

            left = a.acquire(3)
            for row in range(1, 4):
                compute(left[row - 1], b1, row, 1)
                compute(left[row - 1], b2, row, 2)
            middle_credit.release()
            for row in range(1, 4):
                compute(left[row - 1], first, row, 0)
                if row == 3:
                    first_credit.release()
                compute(left[row - 1], last, row, 3)
                a.release(1)
            last_credit.release()

        for _ in range_(m_blocks * n_blocks):
            slab("initial", None, 0)
            for _ in range_((kt // 2 - 2) // 2):
                slab("update", None, 3)
                slab("update", None, 0)
            slab("final", c.acquire(1), 3)
            c.release(1)

    def acquire_panel(operand, slot, shared):
        if shared:
            buffers, available, _ = operand
            available[slot].acquire()
            return buffers[slot]
        return operand.acquire(1)

    def release_panel(operand, slot, shared):
        if shared:
            operand[2][slot].release()
        else:
            operand.release(1)

    def core_shared(a, b, c, scratch, sa, sb, zero, mac, copy_scales, convert):
        def panel(slot, operation, last=False):
            left = acquire_panel(a, slot, share_a)
            right = acquire_panel(b, slot, share_b)
            operation(left, right, scratch)
            if last:
                copy_scales(left, right, sa, sb)
            release_panel(a, slot, share_a)
            release_panel(b, slot, share_b)

        for _ in range_(m_blocks * n_blocks):
            period = 4 if alternating_b else 2
            panel(0, zero)
            for slot in range(1, period):
                panel(slot, mac)
            for _ in range_(kt // period - 2):
                for slot in range(period):
                    panel(slot, mac)
            for slot in range(period - 1):
                panel(slot, mac)
            panel(period - 1, mac, last=True)
            convert(sa, sb, scratch, c.acquire(1))
            c.release(1)

    def core_pair(a, b, c, scratch0, scratch1, zero, mac, convert, *epilogue):
        for _ in range_(n_blocks * m_blocks // 2):
            zero(scratch0)
            zero(scratch1)
            for _ in range_(kt - 1):
                right = b.acquire(1)
                if pair_update:
                    left = a.acquire(2)
                    if not dma_floor:
                        mac(left[0], left[1], right, scratch0, scratch1)
                    a.release(2)
                else:
                    for scratch in (scratch0, scratch1):
                        left = a.acquire(1)
                        if not dma_floor:
                            mac(left, right, scratch)
                        a.release(1)
                b.release(1)
            last_b = b.acquire(1)
            if early_release:
                copy_scales, sa0, sa1, sb = epilogue
                if pair_update:
                    last_a = a.acquire(2)
                    if not dma_floor:
                        mac(last_a[0], last_a[1], last_b, scratch0, scratch1)
                    copy_scales(last_a[0], last_b, sa0, sb)
                    copy_scales(last_a[1], last_b, sa1, sb)
                    a.release(2)
                else:
                    for scratch, sa in ((scratch0, sa0), (scratch1, sa1)):
                        last_a = a.acquire(1)
                        if not dma_floor:
                            mac(last_a, last_b, scratch)
                        copy_scales(last_a, last_b, sa, sb)
                        a.release(1)
                b.release(1)
                for scratch, sa in ((scratch0, sa0), (scratch1, sa1)):
                    convert(sa, sb, scratch, c.acquire(1))
                    c.release(1)
            else:
                for scratch in (scratch0, scratch1):
                    last_a = a.acquire(1)
                    if not dma_floor:
                        mac(last_a, last_b, scratch)
                    convert(last_a, last_b, scratch, c.acquire(1))
                    a.release(1)
                    c.release(1)
                b.release(1)

    def core_one_operand(operand, c, scratch, zero, convert, stamp, marker):
        for _ in range_((mt // rows) * (nt // cols)):
            zero(scratch)
            for _ in range_(kt - 1):
                operand.acquire(1)
                operand.release(1)
            last = operand.acquire(1)
            output = c.acquire(1)
            convert(last, last, scratch, output)
            if consumer_drain:
                stamp(output, marker)
            operand.release(1)
            c.release(1)

    def core_coalesced(a, b, c, scratch, zero, convert, stamp, marker):
        for _ in range_(mt // rows * n_blocks // drain_group):
            for _ in range_(drain_group):
                zero(scratch)
            for _ in range_(drain_group * kt - 1):
                a.acquire(1)
                b.acquire(1)
                a.release(1)
                b.release(1)
            last_a, last_b = a.acquire(1), b.acquire(1)
            output = c.acquire(1)
            convert(last_a, last_b, scratch, output)
            stamp(output, marker)
            a.release(1)
            b.release(1)
            c.release(1)

    def core_output_only(c, scratch, unused_panel, zero, convert, stamp, marker):
        for _ in range_((mt // rows) * (nt // cols) // drain_group):
            zero(scratch)
            output = c.acquire(1)
            convert(unused_panel, unused_panel, scratch, output)
            if consumer_drain:
                stamp(output, marker)
            c.release(1)

    workers = []
    for i in range(cols):
        for r in range(rows):
            if share_operands:
                tile = tiles[i][r]
                activation = a_readers[tile] if share_a else a_core[r].cons()
                weight = b_readers[tile] if share_b else b_core[i].cons()
                args = [activation, weight, c_core[i][r].prod(), Buffer(type=accum),
                        Buffer(type=scale_a), Buffer(type=scale_b), initialize, update, stash, finish]
                workers.append(Worker(core_shared, args, tile=tile))
                continue
            ident = Buffer(type=marker, initial_value=np.array([i * rows + r + 1], np.int32)) if consumer_drain else None
            if output_only_floor:
                args = [c_core[i][r].prod(), Buffer(type=accum), Buffer(type=panel_b), clear, finish, stamp, ident]
                workers.append(Worker(core_output_only, args, tile=Tile(i, 2 + r)))
                continue
            if omit_a_floor:
                args = [b_core[i].cons(), c_core[i][r].prod(), Buffer(type=accum), clear, finish, stamp, ident]
                workers.append(Worker(core_one_operand, args, tile=Tile(i, 2 + r)))
                continue
            activation = a_core[(i // columns_per_group) * rows + r].cons()
            if bands:
                def band_kernel(symbol, arg_types):
                    flags = ["-O3", f"-DBAND_{symbol}"]
                    if residency in ("bands-cursor", "bands-delayed-b", "bands-step-a") or mixed_band_b:
                        flags.append("-DBAND_SHARED_B_CURSOR")
                    return ExternalFunction("mamba_int8_band_" + symbol.lower(), source_file=str(BAND_SOURCE),
                                            arg_types=arg_types, compile_flags=flags)

                if fused_bands:
                    update_args = [panel_a, panel_b, accum, np.int32]
                    operations = (band_kernel("INIT2", update_args), band_kernel("UPDATE2", update_args),
                                  band_kernel("FINAL2", [panel_a, panel_b, accum, result, np.int32]))
                else:
                    update_args = [panel_a, panel_b, accum, np.int32, np.int32]
                    operations = (band_kernel("INIT1", update_args), band_kernel("UPDATE1", update_args),
                                  band_kernel("FINISH", [accum, result, np.int32]))
                weight = b_readers[tiles[i][r]] if mixed_band_b else b_core[i].cons()
                args = [activation, weight, c_core[i][r].prod(), Buffer(type=accum), *operations]
                workers.append(Worker(core_mixed_bands if mixed_band_b else core_bands,
                                      args, tile=tiles[i][r], stack_size=768))
                continue
            if residency in ("held", "pair"):
                operations = resident_kernels if residency == "pair" else (initialize, update, finish)
                args = [activation, b_core[i].cons(), c_core[i][r].prod(), Buffer(type=accum),
                        *operations]
                workers.append(Worker(core_resident, args, tile=tiles[i][r], stack_size=768))
                continue
            if drain_group > 1:
                args = [activation, b_core[i].cons(), c_core[i][r].prod(), Buffer(type=accum),
                        clear, finish, stamp, ident]
                workers.append(Worker(core_coalesced, args, tile=Tile(i, 2 + r)))
                continue
            if omit_b_floor:
                args = [activation, c_core[i][r].prod(), Buffer(type=accum), clear, finish, stamp, ident]
                workers.append(Worker(core_one_operand, args, tile=Tile(i, 2 + r)))
                continue
            buffers = [Buffer(type=accum) for _ in range(2 if pair_m else 1)]
            args = [activation, b_core[i].cons(), c_core[i][r].prod(), *buffers, clear, update, finish]
            if pair_m and early_release:
                args.extend([stash, Buffer(type=scale_a), Buffer(type=scale_a), Buffer(type=scale_b)])
                workers.append(Worker(core_pair, args, tile=Tile(i, 2 + r)))
                continue
            if early_release:
                args = [*args[:4], Buffer(type=scale_a), Buffer(type=scale_b), initialize, update, stash, finish]
                workers.append(Worker(core_early, args, tile=Tile(i, 2 + r),
                                      **({"stack_size": 768} if residency else {})))
                continue
            if not pair_m:
                ident = Buffer(type=marker, initial_value=np.array([r + 1], np.int32)) if packet_output else ident
                args.extend([stamp, ident])
            workers.append(Worker(core_pair if pair_m else core, args, tile=Tile(i, 2 + r)))
    lengths = (m_blocks * window_a * (1 if replay_a else n_blocks),
               n_blocks * window_b * (1 if replay_b else m_blocks),
               n_blocks * mt * out_count // drain_group)

    def transfer_lane(handle, operand, lanes, width, lane, drain=False):
        tap = TensorAccessPattern((lanes, width), lane * width, [1, 1, 1, width], [0, 0, 0, 1])
        if drain:
            handle.drain(operand, tap, wait=True)
        else:
            handle.fill(operand, tap=tap)

    def transfers(a, b, c, *handles):
        for lane in range(a_lanes):
            transfer_lane(a_ingress[lane] if share_a else handles[lane], a, a_lanes, lengths[0], lane)
        weight_offset = 0 if share_a else a_lanes
        if not omit_b_floor:
            for i in range(cols):
                transfer_lane(b_ingress[i] if share_b or mixed_band_b else handles[weight_offset + i],
                              b, cols, lengths[1], i)
        offset = weight_offset + (0 if share_b or mixed_band_b or omit_b_floor else cols)
        for i in range(cols * output_joins):
            transfer_lane(handles[offset + i], c, cols * output_joins,
                          lengths[2] // output_joins, i, drain=True)

    host = [np.ndarray[(rows * a_splits * lengths[0],), np.dtype[np.int8]],
            np.ndarray[(cols * lengths[1],), np.dtype[np.int8]],
            np.ndarray[(cols * lengths[2],), out_type]]
    runtime = Runtime(transfers, host + ([] if share_a else [f.prod(tile=shims[i]) for f, i in zip(inputs, a_cols)])
                      + ([] if share_b or mixed_band_b else [f.prod(tile=shims[i]) for i, f in enumerate(weights)])
                      + [f.cons(tile=shims[i // output_joins]) for i, f in enumerate(outputs)])
    for flow in flows:
        runtime.add_flow(flow)
    for dma_program in dmas.values():
        runtime.add_tile_dma(dma_program)
    program = Program(NPU2(), runtime, workers=workers)
    if trace_config is not None:
        program.enable_trace(trace_config.trace_size, workers=[workers[len(workers) // 2]],
                             coretile_events=[CoreEvent.INSTR_EVENT_0, CoreEvent.INSTR_EVENT_1,
                                              CoreEvent.LOCK_STALL, CoreEvent.MEMORY_STALL])
    return program.resolve_program()


def pack(matrix, scales, left, panel_k, tile_width=T):
    rows, cols = matrix.shape
    if left:
        blocks = matrix.reshape(rows // tile_width, tile_width // 8, 8, cols // panel_k, panel_k // 8, 8).transpose(0, 3, 4, 1, 2, 5)
    else:
        blocks = matrix.reshape(rows // panel_k, panel_k // 8, 8, cols // tile_width, tile_width // 8, 8).transpose(3, 0, 1, 4, 2, 5)
    outer, inner = blocks.shape[:2]
    payload = tile_width * panel_k
    packed = np.empty((outer, inner, payload + tile_width * 4), dtype=np.int8)
    packed[:, :, :payload] = blocks.reshape(outer, inner, payload)
    packed[:, :, payload:] = scales.astype("<f4").view(np.int8).reshape(outer, 1, tile_width * 4)
    return packed.ravel()


def pack_k256_bands(panels):
    """Reorder each K128 pair by M16 or N16 and keep scales on the host."""
    panel_bytes = 128 * T
    windows = panels.reshape(*panels.shape[:2], 6, 2, panel_bytes + T * 4)
    codes = windows[..., :panel_bytes].reshape(*windows.shape[:4], 16, 4, 128)
    return np.moveaxis(codes, -2, -4).copy()


def load_olala_operands(args, m, k, n, cols):
    """Load a verified offline B and construct the dynamic A fixture outside timing."""
    manifest = json.loads((args.olala_weights / "manifest.json").read_text())
    layout = manifest["layout"]
    expected = ("olala-xdna2-native", 1, "resident-int8-column-scale-f32", 0, k, n, 128, T, cols)
    if (manifest["format"], manifest["version"], layout["encoding"], manifest["layer"], layout["input"],
            layout["output"], layout["panel_k"], layout["tile_n"], layout["columns"]) != expected:
        raise ValueError("unexpected Olala INT8 B archive")
    payload = (args.olala_weights / "weights.bin").read_bytes()
    if len(payload) != n * (k // 128) * (128 + 4) or sha256(payload).hexdigest() != manifest["payload"]["sha256"]:
        raise ValueError("Olala INT8 B payload differs from the manifest")
    packed = np.frombuffer(payload, dtype=np.int8).reshape(cols, n // T // cols, -1)
    panel_bytes = 128 * T
    records = packed.transpose(1, 0, 2).reshape(n // T, k // 128, panel_bytes + T * 4)
    b = records[:, :, :panel_bytes].reshape(n // T, k // 128, 16, T // 8, 8, 8)
    b = b.transpose(1, 2, 4, 0, 3, 5).reshape(k, n)
    scales = np.ascontiguousarray(records[:, :, panel_bytes:]).view("<f4")
    np.testing.assert_array_equal(scales, np.broadcast_to(scales[:, :1], scales.shape))
    with args.olala_capture.open("rb") as stream:
        shape = tuple(np.fromfile(stream, dtype="<i4", count=4))
        activation = np.fromfile(stream, dtype="<f4")
    if shape != (k, m, 1, 1) or activation.size != m * k or not np.all(np.isfinite(activation)):
        raise ValueError("expected finite M512 Olala activations")
    activation = activation.reshape(m, k)
    sa = np.max(np.abs(activation), axis=1) / np.float32(127)
    sa[sa == 0] = 1
    a = np.rint(activation / sa[:, None]).clip(-127, 127).astype(np.int8)
    return a, b, sa, scales[:, 0].reshape(n), packed


def align_olala_bc_columns(codes, scales, width):
    """Move the eight consecutive full B/C ranks to the first N128 wave."""
    useful, bc_start, bc_width = 7344, 6288, 1024
    if codes.shape[1] < useful or width < codes.shape[1]:
        raise ValueError("unexpected Olala projection width")
    order = np.concatenate((np.arange(bc_start, bc_start + bc_width),
                            np.arange(bc_start), np.arange(bc_start + bc_width, codes.shape[1])))
    permuted = np.zeros((codes.shape[0], width), dtype=np.int8)
    permuted[:, :len(order)] = codes[:, order]
    output_scales = np.ones(width, dtype=np.float32)
    output_scales[:len(order)] = scales[order]
    return permuted, output_scales, np.argsort(order)


def fixed_output_schedules(args):
    bits = args.compare_fixed_output
    if args.compare_int16_residency == "bands":
        return {0: (16, "bounded4", "", "bands-held"), 16: (16, "bounded4", "", "bands-pair")}
    if args.compare_int16_residency == "bands-cursor":
        return {0: (16, "bounded4", "", "bands-pair"), 16: (16, "bounded4", "", "bands-cursor")}
    if args.compare_int16_residency == "bands-credits":
        return {0: (16, "bounded4", "", "bands-delayed-b"), 16: (16, "bounded4", "", "bands-cursor")}
    if args.compare_int16_residency == "bands-acquire":
        return {0: (16, "bounded4", "", "bands-cursor"), 16: (16, "bounded4", "", "bands-step-a")}
    if args.compare_int16_residency == "bands-mixed":
        return {0: (16, "bounded4", "", "bands-cursor"), 16: (16, "bounded4", "", "bands-mixed-b")}
    if args.compare_int16_residency == "bands-bd":
        return {0: (16, "bounded4", "", "bands-split-bd"), 16: (16, "bounded4", "", "bands-mixed-b")}
    if args.compare_int16_residency:
        return {0: (16, "bounded4", "", args.compare_int16_residency), 16: (16, "bounded4", "", "pair")}
    same_integer_format = args.compare_int16_schedule or args.compare_int16_sharing
    return {
        0: (bits if same_integer_format else 0, "bounded4" if args.compare_int16_sharing else "", "", ""),
        bits: (bits, "bounded4" if args.compare_int16_sharing else args.compare_int16_schedule or "",
               args.compare_int16_sharing or "", ""),
    }


def compare_fixed_output(args, settings, left, right, a, b, sa, sb, right_alternating=None, *,
                         prebuilt_pair=None, prepare_block=None):
    """Compare the same Olala projection using BF16 or integer blocked C."""
    from aie.utils.hostruntime.hrxruntime.context import HRXContext

    ctx = HRXContext.get()
    consumer = ctypes.CDLL(str(args.consumer_library.resolve())).olala_int8_consumer_unpack
    consumer.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
    consumer.restype = ctypes.c_int
    m, k, n = (settings[key] for key in ("m", "k", "n"))
    joins = settings["output_joins"]
    rows = settings["rows"]
    cols = settings["cols"]
    dtype = {0: bfloat16, 16: np.int16, 8: np.int8}
    bits = args.compare_fixed_output
    schedules = (fixed_output_schedules(args) if prebuilt_pair is None else
                 {mode: (bits, "bounded4", "", label) for mode, (label, _, _) in prebuilt_pair.items()})
    same_integer_format = schedules[0][0] == bits
    components = {mode: [] for mode in schedules}
    hashes = {}
    words = {}
    packets = {}
    info = {}

    with ExitStack() as stack:
        handles = {}
        buffers = {}
        shared_output = iron.zeros((m * n,), dtype=dtype[bits], device="npu") if prebuilt_pair else None
        for mode, (width, schedule, sharing, residency) in schedules.items():
            if prebuilt_pair is None:
                path, txn = projection.specialize(**settings, fixed_bits=width, register_schedule=schedule,
                                                  share_operands=sharing, residency=residency,
                                                  fixed_shift=args.fixed_shift if width else 0).compile()
            else:
                _, path, txn = prebuilt_pair[mode]
            image, instructions = path.read_bytes(), txn.read_bytes()
            info[mode] = dict(image=str(path), txn=str(txn), image_sha256=sha256(image).hexdigest(),
                              txn_sha256=sha256(instructions).hexdigest())
            executable = ctx.create_executable(image, instructions, "MLIR_AIE")
            stack.callback(ctx.release_executable, executable)
            ordinal = ctx.lookup_export(executable, "MLIR_AIE")
            output = shared_output if shared_output is not None else iron.zeros((m * n,), dtype=dtype[width], device="npu")
            target = np.empty((m, n), dtype=np.uint16)
            buffers[mode] = (output, target)
            weights = right_alternating if sharing == "b-alternating" else right
            bindings = [(tensor.buffer_object(), 0, tensor.nbytes_alloc()) for tensor in (left, weights, output)]
            for binding in bindings:
                ctx.flush_range(*binding)
            handles[mode] = executable, ordinal, bindings

        if (prebuilt_pair or args.compare_int16_schedule or args.compare_int16_residency) and (
            info[0]["txn_sha256"] != info[bits]["txn_sha256"]
        ):
            raise RuntimeError("INT16 schedules must share the same DMA transaction")

        def dispatch(mode):
            output, target = buffers[mode]
            executable, ordinal, bindings = handles[mode]
            width = schedules[mode][0]
            start = perf_counter_ns()
            ctx.flush_range(*bindings[0])
            published = perf_counter_ns()
            ctx.dispatch(executable, ordinal, bindings)
            ctx.synchronize()
            finished = perf_counter_ns()
            ctx.invalidate_range(*bindings[-1])
            visible = perf_counter_ns()
            code = consumer(output.data.ctypes.data, sa.ctypes.data, sb.ctypes.data, target.ctypes.data,
                            width, args.fixed_shift if width else 0, joins)
            complete = perf_counter_ns()
            if code:
                raise RuntimeError(f"consumer rejected {width}-bit output ({code})")
            return (published - start, finished - published, visible - finished,
                    complete - visible, visible - start, complete - start)

        # A flush per call models a freshly produced activation BO. B and the
        # write-only C have already been published once.
        for mode in (0, bits, bits, 0):
            label = schedules[mode][3] or schedules[mode][2] or schedules[mode][1] or "reference"
            print(f"Starting ABBA block for {schedules[mode][0]}-bit output ({label})", flush=True, file=sys.stderr)
            if prepare_block is not None:
                prepare_block(mode, ctx, handles[mode][2])
            for _ in range(3):
                dispatch(mode)
            measurements = [dispatch(mode) for _ in range(args.abba_calls)]
            components[mode].append(measurements)
            output, target = buffers[mode]
            packed = output.data
            digest = sha256(packed.tobytes()).hexdigest()
            if mode in hashes and hashes[mode] != digest:
                raise RuntimeError(f"packed output changed between ABBA blocks for arm {mode}")
            hashes[mode] = digest
            packets[mode] = packed.copy()
            words[mode] = target.copy()

    # Matmul on integral inputs is exact in float64 at the Olala K extent.
    # NumPy is only the oracle and does not run inside any timed block.
    sums = a.astype(np.float64) @ b.astype(np.float64)
    bits = args.compare_fixed_output
    limit = np.iinfo(dtype[bits])
    rounded = np.rint(sums / (1 << args.fixed_shift))
    codes = np.clip(rounded, limit.min, limit.max).astype(dtype[bits])
    c_shape = (cols, joins, n // T // cols, m // T // rows, rows // joins, T // 8, T // 8, 8, 8)

    def blocked_to_canonical(payload):
        return payload.reshape(c_shape).transpose(3, 1, 4, 5, 7, 2, 0, 6, 8).reshape(m, n)

    np.testing.assert_array_equal(blocked_to_canonical(packets[bits]), codes)
    if same_integer_format:
        np.testing.assert_array_equal(blocked_to_canonical(packets[0]), codes)
        np.testing.assert_array_equal(words[0], words[bits])
    else:
        np.testing.assert_array_equal(blocked_to_canonical(packets[0].view(np.uint16)), words[0])
    np.testing.assert_array_equal(
        ((codes.astype(np.float32) * np.float32(1 << args.fixed_shift) * sb) * sa[:, None])
        .astype(bfloat16).view(np.uint16), words[bits]
    )
    expected_bf16 = ((sums.astype(np.float32) * sb) * sa[:, None]).astype(bfloat16).view(np.uint16)
    if not same_integer_format:
        np.testing.assert_array_equal(expected_bf16, words[0])
    angles, dt, start_bc = np.arange(7312, 7344), np.arange(48) * 131 + 128, 6288
    private = np.arange(start_bc).reshape(48, 131)
    groups = {"z": private[:, :64].ravel(), "x": private[:, 64:128].ravel(),
              "a": private[:, 129], "trap": private[:, 130],
              "b": np.arange(start_bc, start_bc + 512), "c": np.arange(start_bc + 512, 7312),
              "dt": dt, "angles": angles}
    errors = {}
    ref = expected_bf16.view(bfloat16).astype(np.float64)
    actual = words[bits].view(bfloat16).astype(np.float64)
    for group, indexes in groups.items():
        clipped = (rounded[:, indexes] < limit.min) | (rounded[:, indexes] > limit.max)
        errors[group] = dict(relative_l2=float(np.linalg.norm(actual[:, indexes] - ref[:, indexes])
                                               / np.linalg.norm(ref[:, indexes])),
                             clipping_count=int(np.count_nonzero(clipped)), elements=clipped.size)
    fields = ("flush_a", "hrx", "invalidate_c", "consumer", "cpu_readable", "consumer_ready")
    ops = 2 * m * k * 7344
    for mode, blocks in components.items():
        width, schedule, sharing, residency = schedules[mode]
        def summary(block):
            return {key: median(values) / 1000 for key, values in zip(fields, zip(*block, strict=True), strict=True)}

        measured = summary([row for block in blocks for row in block])
        print(json.dumps(dict(output_bits=width, register_schedule=schedule, share_operands=sharing,
                              residency=residency,
                              shift=args.fixed_shift if width else 0,
                              calls=sum(map(len, blocks)), shape=[m, k, n], tiles=rows * cols,
                              output_bytes=packets[mode].nbytes, packed_sha256=hashes[mode],
                              bf16_sha256=sha256(words[mode].tobytes()).hexdigest(),
                              exact_packed_words=m * n, errors=errors if width else {},
                              abba_blocks_us=[summary(block) for block in blocks],
                              olala_useful_tops={key: ops / measured[key] / 1e6
                                                 for key in ("hrx", "cpu_readable", "consumer_ready")},
                              medians_us=measured, **info[mode])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--olala-weights", type=Path, help="resident layer-0 INT8 projection archive")
    parser.add_argument("--olala-capture", type=Path, help="Olala M512 layer-0 projection activation capture")
    parser.add_argument("--tile-n", type=int, choices=(T, 128), default=T, help="N128 aligns B/C ranks and uses two local B slots at K64")
    parser.add_argument("--tile-m", type=int, choices=(32, 64), default=T)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--replay-b", action="store_true")
    parser.add_argument("--replay-a", action="store_true")
    parser.add_argument("--panel-k", type=int, choices=(64, 96, 128, 192), default=64)
    parser.add_argument("--unroll-k", action="store_true")
    parser.add_argument("--wide-microtile", action="store_true")
    parser.add_argument("--cursor-k", action="store_true")
    parser.add_argument("--pair-m", action="store_true")
    parser.add_argument("--pair-update", action="store_true", help="reuse B vector loads across two M accumulators")
    parser.add_argument("--pair-a-depth", choices=(2, 3, 4), type=int, default=2)
    parser.add_argument("--dma-floor", action="store_true")
    parser.add_argument("--packet-output", action="store_true")
    parser.add_argument("--epilogue-probe", choices=("full", "convert", "fill", "blocked", "wide", "hoisted", "wider", "sample", "partial_rms", "partial_rms_vector"), default="full")
    parser.add_argument("--direct-hrx", action="store_true", help="reuse bindings on a single HRX stream instead of the IRON call path")
    parser.add_argument("--publish-output", action="store_true", help="invalidate C after every direct HRX dispatch")
    parser.add_argument("--compile-only", action="store_true", help="compile without allocating device buffers")
    parser.add_argument("--thin-output", action="store_true")
    parser.add_argument("--omit-b-floor", action="store_true")
    parser.add_argument("--omit-a-floor", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--trace-phase", choices=("mac", "output"), default="mac")
    parser.add_argument("--early-release", action="store_true")
    parser.add_argument("--init-panel", action="store_true", help="initialize accumulators during the first K panel")
    parser.add_argument("--group-k", type=int, choices=(1, 2), default=1)
    parser.add_argument("--group-prefetch", choices=("none", "a", "b", "both"), default="none")
    parser.add_argument("--output-joins", type=int, choices=(1, 2), default=1)
    parser.add_argument("--a-splits", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output-only-floor", action="store_true")
    parser.add_argument("--consumer-drain", type=int, nargs="?", const=3072, default=0,
                        choices=(1536, 3072), metavar="CHANNELS")
    parser.add_argument("--coalesce-drain", type=int, nargs="?", const=2, default=1,
                        choices=(2, 3, 5), metavar="PANELS")
    parser.add_argument("--compare-fixed-output", type=int, choices=(8, 16), metavar="BITS",
                        help="ABBA against the complete BF16 epilogue with a fixed-point integer C")
    parser.add_argument("--compare-int16-schedule", choices=("bounded4",),
                        help="compare two microkernel schedules at identical INT16 output and DMA")
    parser.add_argument("--compare-int16-sharing", choices=("a", "b", "ab", "b-alternating"),
                        help="compare DMA broadcast and adjacent L1 sharing with the bounded K schedule")
    parser.add_argument("--compare-int16-residency", nargs="?", const="panel",
                        choices=("panel", "held", "bands", "bands-cursor", "bands-credits",
                                 "bands-acquire", "bands-mixed", "bands-bd"),
                        help="compare K128 pair residency, the B cursor, or the band DMA schedule")
    parser.add_argument("--abba-calls", type=int, default=40, help="timed calls per ABBA block")
    parser.add_argument("--fixed-shift", type=int, default=8, metavar="BITS")
    parser.add_argument("--consumer-library", type=Path, help="native Olala BF16 reconstruction library")
    args = parser.parse_args()
    if (args.compare_int16_schedule or args.compare_int16_sharing or args.compare_int16_residency) and (
        args.compare_fixed_output != 16 or not args.unroll_k or not args.cursor_k or not args.init_panel
    ):
        parser.error("INT16 scheduling needs --compare-fixed-output 16 --unroll-k --cursor-k --init-panel")
    if args.compare_int16_sharing and (args.compare_int16_schedule or args.a_splits != 1 or args.output_joins != 1):
        parser.error("L1 sharing compares the single A split and output join, with the same bounded schedule")
    required_panel_k = 96 if args.compare_int16_residency in ("panel", "held") else 128
    if args.compare_int16_residency and (
        args.compare_int16_schedule or args.compare_int16_sharing or args.panel_k != required_panel_k
        or args.a_splits != 1 or args.output_joins != 1
    ):
        parser.error(f"INT16 residency requires K{required_panel_k}, a single A split and output join,"
                     " and no other comparison")
    band_comparison = args.compare_int16_residency in (
        "bands", "bands-cursor", "bands-credits", "bands-acquire", "bands-mixed", "bands-bd"
    )
    if band_comparison and args.fixed_shift != 8:
        parser.error("the K256 bands implement INT16 shift 8")
    if args.abba_calls < 1:
        parser.error("--abba-calls must be positive")
    if args.publish_output and not args.direct_hrx:
        parser.error("--publish-output requires --direct-hrx")
    tile_m, tile_n = args.tile_m, args.tile_n
    if tile_n == 128 and (tile_m != 32 or args.panel_k not in (64, 128) or not args.early_release or not args.replay_a
                          or not args.replay_b or args.pair_m or args.group_k != 1 or args.trace
                          or args.dma_floor or args.small or args.epilogue_probe not in ("full", "wide", "hoisted", "wider", "blocked")):
        parser.error("N128 requires M32, K64 or K128, both replays, early release and a full output")
    if args.pair_update and (not args.pair_m or tile_m != 32 or not args.early_release or args.wide_microtile):
        parser.error("--pair-update requires paired 32×64 tiles with early release")
    if args.pair_a_depth != 2 and not args.pair_update:
        parser.error("--pair-a-depth requires --pair-update")
    if tile_m != T and (not (args.early_release or args.pair_m) or not args.replay_a or not args.replay_b):
        parser.error("--tile-m 32 requires early release or paired M, and both replays")

    if args.group_prefetch != "none" and args.group_k == 1:
        parser.error("--group-prefetch requires grouped K panels")
    if args.group_k > 1 and (not args.early_release or not args.replay_a or not args.replay_b
                            or args.pair_m or args.wide_microtile or args.packet_output or args.small or args.panel_k == 192):
        parser.error("--group-k 2 requires the full unpaired early-release graph with both replays")
    if args.omit_a_floor and (not args.dma_floor or args.epilogue_probe != "fill" or args.early_release
                              or args.omit_b_floor or args.coalesce_drain > 1):
        parser.error("--omit-a-floor requires a single-panel fill diagnostic with B enabled")
    if args.init_panel and (not args.early_release or args.dma_floor or args.pair_m):
        parser.error("--init-panel requires unpaired --early-release with MACs enabled")
    if args.coalesce_drain > 1 and (not args.consumer_drain or args.small or
                                   (args.omit_b_floor and not args.output_only_floor)):
        parser.error("--coalesce-drain requires a full-shape consumer drain with both inputs or no inputs")
    if args.consumer_drain and (not args.dma_floor or args.epilogue_probe != "fill" or args.thin_output
                                or args.packet_output or args.early_release or args.output_joins != 1):
        parser.error("--consumer-drain requires the single-join circuit fill diagnostic")
    if args.output_only_floor and (not args.omit_b_floor or args.a_splits != 1):
        parser.error("--output-only-floor requires --omit-b-floor and a single A layout")
    if args.a_splits > 1 and (not args.replay_a or args.trace):
        parser.error("--a-splits requires untraced A replay")
    if args.output_joins > 1 and (args.packet_output or args.trace):
        parser.error("--output-joins 2 requires untraced circuit output")
    if args.early_release and (args.packet_output or (args.pair_m and tile_m == T)):
        parser.error("--early-release requires circuit output and 32×64 tiles for paired M")
    if (args.packet_output or args.epilogue_probe in ("convert", "fill") or args.thin_output) and (
        not args.dma_floor or args.pair_m or args.trace
    ):
        parser.error("output probes require --dma-floor and the unpaired, untraced layout")
    if args.omit_b_floor and (not args.dma_floor or args.epilogue_probe != "fill" or args.early_release):
        parser.error("--omit-b-floor requires the fill-only diagnostic without early release")
    if args.thin_output and args.epilogue_probe != "fill":
        parser.error("--thin-output requires --epilogue-probe fill")
    if args.panel_k == 192 and not args.replay_a:
        parser.error("K192 requires one local A buffer to fit in SRAM; enable --replay-a")
    if args.compare_fixed_output and (
        not args.consumer_library or not args.olala_weights or not args.olala_capture
        or not 1 <= args.fixed_shift <= 23 or args.trace or args.small or args.wide_microtile
        or not args.early_release or not args.replay_a or not args.replay_b or not args.direct_hrx
        or not args.publish_output or args.panel_k != required_panel_k
        or args.tile_m != T or args.tile_n != T
        or args.pair_m or args.group_k != 1 or args.epilogue_probe != "wider"
    ):
        parser.error("fixed output comparison requires complete real Olala Wi, M64/N64/K128, both replays,"
                     " early release, wider, direct HRX and output publication")
    rng = np.random.default_rng(42)
    device = NPU2()
    target = get_target_model(device.resolve())
    cols = target.columns()
    rows = target.rows() - 1 - target.get_num_mem_tile_rows()
    m, k, n = (tile_m * rows, args.panel_k * 2, tile_n * cols) if args.small else (512, 1536, 7680)
    if tile_n != T:
        n = ((n + tile_n * cols - 1) // (tile_n * cols)) * tile_n * cols
    if args.trace and rows == 4:
        # A trace stream needs a channel across the core/memory boundary.
        # Keep the two M blocks per core while tracing a narrower array.
        rows //= 2
        m //= 2
    if rows % args.output_joins:
        parser.error("output joins must divide the compute rows")
    if m % (tile_m * rows) or n % (tile_n * cols):
        raise SystemExit("Olala layout does not divide the detected geometry")
    if (m // (tile_m * rows)) * (n // (tile_n * cols)) % args.coalesce_drain:
        parser.error("the output object count per core must divide evenly into the drain groups")
    if args.pair_m and (not args.replay_a or not args.replay_b or m // (tile_m * rows) % 2
                        or args.panel_k > (128 if tile_m == 32 else 96)):
        parser.error("--pair-m requires both replays, complete M pairs, and a panel size that fits")
    if (args.olala_weights is None) != (args.olala_capture is None):
        parser.error("--olala-weights and --olala-capture are required together")
    packed_b, restore_columns = None, None
    if args.olala_weights:
        if (not args.replay_b or args.panel_k not in ((64, 96, 128) if args.compare_int16_residency else (64, 128))
            or args.dma_floor or (m, k) != (512, 1536)):
            parser.error("Olala inputs require a complete M512 projection with K64 or K128 and resident B")
        a, b, sa, sb, packed_b = load_olala_operands(args, m, k, 7680, cols)
        if tile_n != T:
            b, sb, restore_columns = align_olala_bc_columns(b, sb, n)
        if tile_n != T or args.panel_k != 128:
            # The archive is K128/N64. Reblock its original INT8 codes and
            # per-channel FP32 scales without changing the quantization.
            packed_b = None
    else:
        a = rng.integers(-32, 32, (m, k), dtype=np.int8)
        b = rng.integers(-32, 32, (k, n), dtype=np.int8)
        sa = rng.uniform(.002, .004, m).astype(np.float32)
        sb = rng.uniform(.003, .005, n).astype(np.float32)
    settings = dict(m=m, k=k, n=n, rows=rows, cols=cols, replay_b=args.replay_b,
                    replay_a=args.replay_a, panel_k=args.panel_k, unroll_k=args.unroll_k,
                    pair_m=args.pair_m, dma_floor=args.dma_floor, wide_microtile=args.wide_microtile,
                    packet_output=args.packet_output,
                    epilogue_probe=args.epilogue_probe, thin_output=args.thin_output, early_release=args.early_release,
                    output_joins=args.output_joins, cursor_k=args.cursor_k, omit_b_floor=args.omit_b_floor,
                    a_splits=args.a_splits, output_only_floor=args.output_only_floor,
                    consumer_drain=args.consumer_drain, drain_group=args.coalesce_drain,
                    init_panel=args.init_panel, omit_a_floor=args.omit_a_floor,
                    group_k=args.group_k, group_prefetch=args.group_prefetch, tile_m=tile_m,
                    pair_update=args.pair_update, pair_a_depth=args.pair_a_depth, tile_n=tile_n)
    if args.compile_only:
        if args.compare_int16_residency:
            with iron.set_current_device(device):
                for width, schedule, sharing, residency in fixed_output_schedules(args).values():
                    image, instructions = projection.specialize(
                        **settings, fixed_bits=width, register_schedule=schedule, share_operands=sharing,
                        residency=residency, fixed_shift=args.fixed_shift
                    ).compile()
                    print(json.dumps({"image": str(image), "instructions": str(instructions), "residency": residency}),
                          flush=True)
            return
        with iron.set_current_device(device):
            if not (args.compare_int16_schedule or args.compare_int16_sharing):
                image, instructions = projection.specialize(**settings).compile()
                print(json.dumps({"image": str(image), "instructions": str(instructions)}))
        if args.compare_fixed_output:
            with iron.set_current_device(device):
                image, instructions = projection.specialize(**settings, fixed_bits=args.compare_fixed_output,
                                                             register_schedule="bounded4" if args.compare_int16_sharing
                                                             else args.compare_int16_schedule or "",
                                                             share_operands=args.compare_int16_sharing or "",
                                                             fixed_shift=args.fixed_shift).compile()
            print(json.dumps({"image": str(image), "instructions": str(instructions),
                              "fixed_output": args.compare_fixed_output}))
        return
    with iron.set_current_device(device):
        # Linear DDR lanes avoid descriptor expansion for zero-stride repeats.
        # This control deliberately pays the duplicate A/B traffic.
        packed_a = pack(a, sa, True, args.panel_k, tile_m).reshape(m//tile_m//rows, rows, -1).transpose(1, 0, 2)
        if band_comparison:
            packed_a = pack_k256_bands(packed_a)
            packed_b = pack_k256_bands(packed_b)
        if args.pair_m:
            packed_a = packed_a.reshape(rows, m // tile_m // rows // 2, 2,
                                        k // args.panel_k, tile_m * (args.panel_k + 4))
            packed_a = packed_a.transpose(0, 1, 3, 2, 4)
        if packed_b is None:
            packed_b = pack(b, sb, False, args.panel_k, tile_n).reshape(n//tile_n//cols, cols, -1).transpose(1, 0, 2)
        if not args.replay_a:
            packed_a = np.tile(packed_a[:, None], (1, n//tile_n//cols, 1, 1))
        left = iron.tensor(np.tile(packed_a.ravel(), args.a_splits), device="npu")
        if not args.replay_b:
            packed_b = np.repeat(packed_b[:, :, None], m//tile_m//rows, axis=2)
        right = iron.tensor(packed_b.copy().ravel(), device="npu")
        if args.compare_fixed_output:
            right_alternating = None
            if args.compare_int16_sharing == "b-alternating":
                # The MemTile sees two contiguous halves, avoiding a long inner
                # dimension in the DMA descriptor for even and odd K panels.
                kt = k // args.panel_k
                panels = packed_b.reshape(cols, n // tile_n // cols, kt, tile_n * (args.panel_k + 4))
                native_order = np.r_[0:kt:2, 1:kt:2]
                right_alternating = iron.tensor(panels[:, :, native_order, :].ravel(), device="npu")
            compare_fixed_output(args, settings, left, right, a, b, sa, sb, right_alternating)
            return
        out_count = CONSUMER_PANELS[args.consumer_drain] if args.consumer_drain else (
            64 if args.epilogue_probe == "sample" else 2 * tile_m if args.epilogue_probe in ("partial_rms", "partial_rms_vector")
            else 32 if args.thin_output else tile_m * tile_n
        )
        out_size = m // tile_m * (n // tile_n) * out_count
        tagged_output = args.consumer_drain or args.epilogue_probe == "sample"
        out = (iron.tensor(np.full(out_size, np.nan, dtype=bfloat16), device="npu")
               if tagged_output else iron.zeros((out_size,), dtype=bfloat16, device="npu"))
        if args.trace:
            trace_dir = Path(os.environ["OLALA_PROJECTION_TRACE_DIR"])
            config = TraceConfig(trace_size=1 << 20, trace_file=str(trace_dir / "trace.txt"))
            from hrx_trace import capture, summarize

            specialized = projection.specialize(**settings, trace_config=config, trace_phase=args.trace_phase)
            paths = capture(specialized, config, left, right, out)
            print(json.dumps({"trace": [str(path) for path in paths], "shape": [m, k, n],
                              "tiles": rows * cols, "summary": [summarize(path) for path in paths]}))
            return
        image, instructions = projection.specialize(**settings).compile()
        context = executable = None
        if args.direct_hrx:
            if tagged_output:
                parser.error("--direct-hrx requires an untagged output")
            from aie.utils.hostruntime.hrxruntime.context import HRXContext
            context = HRXContext.get()
            executable = context.create_executable(image.read_bytes(), instructions.read_bytes(), "MLIR_AIE")
            ordinal = context.lookup_export(executable, "MLIR_AIE")
            bindings = [(tensor.buffer_object(), 0, tensor.nbytes_alloc()) for tensor in (left, right, out)]
            for binding in bindings:
                context.flush_range(*binding)

        def run():
            if context is None:
                _, result = projection(left, right, out, **settings)
                return result.npu_time
            start = perf_counter_ns()
            context.dispatch(executable, ordinal, bindings)
            context.synchronize()
            elapsed = perf_counter_ns() - start
            if args.publish_output:
                context.invalidate_range(*bindings[-1])
            return elapsed

        times, hrx_times = [], []
        try:
            for _ in range(3):
                run()
            for _ in range(25):
                start = perf_counter_ns()
                hrx_times.append(run())
                times.append(perf_counter_ns() - start)
        finally:
            if context is not None:
                out.device = "npu"
                context.invalidate_range(*bindings[-1])
                context.release_executable(executable)
        if tagged_output:
            # Validate an independent dispatch so that prior outputs cannot mask an incomplete drain.
            out = iron.tensor(np.full(out_size, np.nan, dtype=bfloat16), device="npu")
            projection(left, right, out, **settings)
        sample_rows = np.unique(np.linspace(0, m - 1, 48, dtype=int))
        output_digest = None
        if args.dma_floor:
            output = out.numpy().reshape(cols, -1, out_count * args.coalesce_drain)
            if args.packet_output:
                tags = np.repeat(np.arange(1, rows + 1), output.shape[1] // rows)
                np.testing.assert_array_equal(np.sort(output[:, :, 0], axis=1),
                                              np.broadcast_to(tags, output.shape[:2]))
                output = output[:, :, 1:]
            if args.consumer_drain:
                tags = np.arange(1, cols * rows + 1).reshape(cols, 1, rows)
                actual_tags = output[:, :, 0].reshape(cols, -1, rows)
                np.testing.assert_array_equal(actual_tags, np.broadcast_to(tags, actual_tags.shape))
                output = output[:, :, 1:]
            np.testing.assert_array_equal(output, 0)
        elif args.epilogue_probe == "sample":
            # The tile's first 8x8 block makes every physical output object checkable.
            a0 = a.reshape(-1, tile_m, k)[:, :8].astype(np.int32)
            b0 = b.T.reshape(-1, tile_n, k)[:, :8].astype(np.int32)
            sums = a0[:, None] @ b0[None].swapaxes(-1, -2)
            expected = (sums.astype(np.float32)
                        * sb.reshape(-1, tile_n)[None, :, None, :8]
                        * sa.reshape(-1, tile_m)[:, None, :8, None]).astype(bfloat16)
            actual = out.numpy().reshape(cols, n//tile_n//cols, m//tile_m//rows, rows, 8, 8)
            actual = actual.transpose(2, 3, 1, 0, 4, 5).reshape(expected.shape)
            np.testing.assert_array_equal(actual, expected)
        elif args.epilogue_probe in ("partial_rms", "partial_rms_vector"):
            actual = out.numpy().view(np.float32).reshape(cols, args.output_joins, n//tile_n//cols,
                                                         m//tile_m//rows, rows//args.output_joins, tile_m)
            actual = actual.transpose(3, 1, 4, 5, 2, 0).reshape(m, n // tile_n)
            expected = ((a[sample_rows].astype(np.int32) @ b.astype(np.int32)).astype(np.float32)
                        * sb * sa[sample_rows, None]).astype(bfloat16).astype(np.float32)
            expected = np.sum(expected.reshape(len(sample_rows), n // tile_n, T) ** 2, axis=-1)
            np.testing.assert_allclose(actual[sample_rows], expected, rtol=2e-6, atol=1e-10)
        else:
            actual = out.numpy().reshape(cols, args.output_joins, n//tile_n//cols, m//tile_m//rows,
                                         rows//args.output_joins, tile_m, tile_n)
            actual = actual.transpose(0, 2, 3, 1, 4, 5, 6).reshape(cols, n//tile_n//cols, m//tile_m, tile_m, tile_n)
            if args.epilogue_probe in ("blocked", "wide", "hoisted", "wider"):
                actual = actual.reshape(cols, n//tile_n//cols, m//tile_m, tile_m//8, tile_n//8, 8, 8)
                actual = actual.transpose(0, 1, 2, 3, 5, 4, 6).reshape(cols, n//tile_n//cols, m//tile_m, tile_m, tile_n)
            actual = actual.transpose(2, 3, 1, 0, 4).reshape(m, n)
            expected = ((a[sample_rows].astype(np.int32) @ b.astype(np.int32)).astype(np.float32)
                        * sb * sa[sample_rows, None]).astype(bfloat16)
            np.testing.assert_array_equal(actual[sample_rows], expected)
            if args.olala_weights:
                if restore_columns is not None:
                    np.testing.assert_array_equal(actual[:, len(restore_columns):], 0)
                    canonical = np.ascontiguousarray(actual[:, restore_columns])
                else:
                    canonical = np.ascontiguousarray(actual)
                output_digest = sha256(canonical.view(np.uint16)).hexdigest()
        print(json.dumps({"shape": [m, k, n], "tiles": rows * cols, "tile_m": tile_m, "tile_n": tile_n,
                          "canonical_bf16_sha256": output_digest, "median_us": median(times)/1000,
                          "olala_archive": str(args.olala_weights) if args.olala_weights else None,
                          "olala_useful_tops": 2*m*k*7344/median(times)/1000 if args.olala_weights else None,
                          "hrx_median_us": median(hrx_times) / 1000,
                          "direct_hrx": args.direct_hrx,
                          "publish_output": args.publish_output,
                          "olala_useful_hrx_tops": 2*m*k*7344/median(hrx_times)/1000 if args.olala_weights else None,
                          "tops": None if args.dma_floor else 2*m*k*n/median(times)/1000,
                          "sampled_rows_exact": None if args.consumer_drain or args.epilogue_probe in (
                              "sample", "partial_rms", "partial_rms_vector") else len(sample_rows),
                          "sampled_rows_within_tolerance": len(sample_rows) if args.epilogue_probe in (
                              "partial_rms", "partial_rms_vector") else None,
                          "verified_sample_tiles": (m // tile_m * (n // tile_n)
                                                    if args.epilogue_probe == "sample" and not args.dma_floor else None),
                          "verified_output_objects": output.shape[0] * output.shape[1] if args.consumer_drain else None, "dma_floor": args.dma_floor, "pair_m": args.pair_m,
                          "packet_output": args.packet_output, "early_release": args.early_release, "epilogue_probe": args.epilogue_probe,
                          "consumer_drain": args.consumer_drain, "coalesce_drain": args.coalesce_drain > 1,
                          "drain_group": args.coalesce_drain, "output_bytes": out.nbytes_alloc(), "output_joins": args.output_joins,
                          "panel_k": args.panel_k, "local_b_depth": 2 if tile_n == 128 and args.panel_k == 64 else
                              1 if tile_n == 128 else None, "cursor_k": args.cursor_k, "unroll_k": args.unroll_k, "wide_microtile": args.wide_microtile,
                          "init_panel": args.init_panel,
                          "group_k": args.group_k,
                          "group_prefetch": args.group_prefetch,
                          "pair_update": args.pair_update, "pair_a_depth": args.pair_a_depth,
                          "replay_a": args.replay_a, "replay_b": args.replay_b,
                          "activation_bytes": 0 if args.output_only_floor or args.omit_a_floor else left.nbytes_alloc(),
                          "weight_bytes": 0 if args.omit_b_floor else right.nbytes_alloc(),
                          "omit_a_floor": args.omit_a_floor,
                          "omit_b_floor": args.omit_b_floor, "output_only_floor": args.output_only_floor, "a_splits": args.a_splits,
                          "host_bound_bytes": left.nbytes_alloc() + right.nbytes_alloc() + out.nbytes_alloc()}))


if __name__ == "__main__":
    main()
