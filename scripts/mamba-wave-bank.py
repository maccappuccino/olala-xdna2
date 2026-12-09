"""Reassign the projection tiles to a wider causal recurrence in a second IRON dispatch."""

import argparse
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from runpy import run_path
from statistics import median
from time import perf_counter_ns

import aie.iron as iron
from aie.dialects.aie import DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (Acquire, Bd, Buffer, CompileTime, DmaChannel, ExternalFunction, Flow, In, Lock,
                      ObjectFifo, Out, Program, Release, Runtime, TileDma, Worker)
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.utils.npukernel import NPUKernel
from gguf import GGMLQuantizationType, GGUFReader
from ml_dtypes import bfloat16
import numpy as np


SCRIPTS = Path(__file__).resolve().parent
SOURCE = SCRIPTS.parent / "src"
HEADS, TOKENS, WIDTH, STEPS = 48, 128, 128, 8
BLOCKS = TOKENS // STEPS
RECORDS = BLOCKS + WIDTH // STEPS
RANK, FRAGMENT, PROJECTION_WIDTH = 4, 32, 7680
STATIC, PHASE, SIDECAR = 1280, 640, 3488
PACKET = STEPS * FRAGMENT
PARAMETERS = STATIC + BLOCKS * PHASE
BC_WORDS = 2 * STEPS * RANK * WIDTH
EPSILON = 1e-6


@iron.jit(aiecc_flags=["--reclaim-runtime-bds"])
def recurrence_bank(projected: In, resident: In, operands: In, state: Out, *,
                    lanes: CompileTime[int], epsilon: CompileTime[float],
                    replay: CompileTime[int] = 0):
    helpers = run_path(str(SCRIPTS / "mamba-block-correlation.py"))
    bf = np.dtype[bfloat16]
    f32 = np.dtype[np.float32]
    bc_type = np.ndarray[(BC_WORDS,), bf]
    shared_type = np.ndarray[(BC_WORDS + 128,), bf]
    packet_type = np.ndarray[(PHASE,), f32]
    local_type = np.ndarray[(STATIC + PHASE,), f32]
    carry_type = np.ndarray[(RANK * WIDTH,), bf]
    rotation_type = np.ndarray[(2 * (WIDTH // 4),), f32]
    qk_type = np.ndarray[((2 * STEPS + 2) * RANK * WIDTH,), bf]
    private_type = np.ndarray[(SIDECAR,), bf]
    state_type = np.ndarray[(WIDTH * FRAGMENT,), f32]
    output_type = np.ndarray[(PACKET,), f32]
    group_private_type = np.ndarray[(4 * SIDECAR,), bf]
    group_output_type = np.ndarray[(4 * PACKET,), f32]
    epsilon_type = np.ndarray[(1,), f32]

    qk = ExternalFunction("mamba_prepare_qk", source_file=str(SOURCE / "mamba_prepare_qk.cc"),
                          arg_types=[shared_type, local_type, carry_type, rotation_type, qk_type],
                          compile_flags=["-O3", "-DRECURRENCE_LAYOUT", "-DCARRY_ROTATION", "-DSHARED_RMS"])
    share_rms = ExternalFunction("mamba_share_rms", source_file=str(SOURCE / "mamba_prepare_qk.cc"),
                                 arg_types=[bc_type, epsilon_type, shared_type],
                                 compile_flags=["-O3", "-DSHARE_RMS"])
    copy_params = ExternalFunction("mamba_copy_parameters",
                                   source_file=str(SOURCE / "mamba_resident_parameters.cc"),
                                   arg_types=[packet_type, local_type, np.int32],
                                   compile_flags=["-O3", "-DENABLE_COPY_PARAMETERS"])
    recur, read_state = helpers["multicast_kernel"](
        qk_type, private_type, output_type, zero_start=True, split_qk=True, chain_blocks=BLOCKS,
        resident_state_type=state_type, tiled_state_update=True)

    def normalize(source, result, eps, run):
        run(source.acquire(1), eps, result.acquire(1))
        source.release(1)
        result.release(1)

    def normalize_replayed(source, ready, free, result, eps, run):
        ready.acquire()
        run(source, eps, result.acquire(1))
        free.release()
        result.release(1)

    def normalize_to_memtile(source, result, ready, free, eps, run):
        panel = source.acquire(1)
        free.acquire()
        run(panel, eps, result)
        ready.release()
        source.release(1)

    def prep(source, params, result, local, carry, rotation, load, run):
        for slot in range(2):
            load(params.acquire(1), local, slot)
            params.release(1)
        for _ in range_(BLOCKS):
            load(params.acquire(1), local, 2)
            params.release(1)
            run(source.acquire(1), local, carry, rotation, result.acquire(1))
            source.release(1)
            result.release(1)

    def prep_replayed(source, ready, free, params, result, local, carry, rotation, load, run):
        for slot in range(2):
            load(params.acquire(1), local, slot)
            params.release(1)
        for _ in range_(BLOCKS):
            load(params.acquire(1), local, 2)
            params.release(1)
            ready.acquire()
            run(source, local, carry, rotation, result.acquire(1))
            free.release()
            result.release(1)

    def consume(keys, private, result, local, run, finish):
        for _ in range_(BLOCKS):
            run(keys.acquire(1), private.acquire(1), local, result.acquire(1))
            keys.release(1)
            private.release(1)
            result.release(1)
        for panel in range(RECORDS - BLOCKS):
            finish(local, result.acquire(1), panel)
            result.release(1)

    waves = HEADS // lanes
    shared = ObjectFifo(shared_type, depth=1, name="bc_shared")
    raw = ObjectFifo(bc_type, depth=1, name="bc_ddr")
    shim, memtile, rms_tile = Tile(1, 0), Tile(1, 1), Tile(1, 5)
    prep_tiles = [Tile(lane, 2) for lane in range(lanes)]
    eps = Buffer(epsilon_type, tile=rms_tile, initial_value=np.array([epsilon], dtype=np.float32))
    flows, dmas = [], []
    if replay:
        normalized = replay == 2
        receivers = prep_tiles if normalized else rms_tile
        incoming, outgoing = Flow(rms_tile if normalized else shim, memtile), Flow(memtile, receivers)
        slots = [Buffer(shared_type if normalized else bc_type, tile=memtile) for _ in range(BLOCKS)]
        credits = [Lock(memtile, init=0) for _ in slots]
        completion = Lock(memtile, init=0)
        mem_dma = TileDma(memtile, [
            DmaChannel(DMAChannelDir.S2MM, incoming.endpoint(memtile),
                       [Bd(slot, acquires=[Acquire(credit, 0, greater_equal=False)],
                           releases=[Release(credit, waves)]) for slot, credit in zip(slots, credits)]),
            DmaChannel(DMAChannelDir.MM2S, outgoing.endpoint(memtile),
                       [Bd(slot, acquires=[Acquire(credit)], releases=[Release(completion, 0)])
                        for slot, credit in zip(slots, credits)]),
        ])
        panel = Buffer(shared_type if normalized else bc_type, tile=rms_tile)
        ready, free = Lock(rms_tile, init=0), Lock(rms_tile, init=1)
        if normalized:
            channel = DmaChannel(DMAChannelDir.MM2S, incoming.endpoint(rms_tile),
                                 [Bd(panel, acquires=[Acquire(ready)], releases=[Release(free)])])
            workers = [Worker(normalize_to_memtile, [raw.cons(), panel, ready, free, eps, share_rms], tile=rms_tile)]
        else:
            channel = DmaChannel(DMAChannelDir.S2MM, outgoing.endpoint(rms_tile),
                                 [Bd(panel, acquires=[Acquire(free)], releases=[Release(ready)])])
            workers = [Worker(normalize_replayed, [panel, ready, free, shared.prod(), eps, share_rms], tile=rms_tile)]
        flows.extend((incoming, outgoing))
        dmas.extend((mem_dma, TileDma(rms_tile, [channel])))
    else:
        workers = [Worker(normalize, [raw.cons(), shared.prod(), eps, share_rms], tile=rms_tile)]
    coeffs = [ObjectFifo(packet_type, depth=1, name=f"parameters_{lane}") for lane in range(lanes)]
    private_ports, output_ports = [], []
    for group in range(lanes // 4):
        private_sides, output_sides = [], []
        for side in range(2):
            column = 4 * group + 2 * side
            memtile = Tile(column, 1)
            private = ObjectFifo(group_private_type, depth=1, name=f"private_{group}_{side}")
            output = ObjectFifo(group_output_type, depth=1, name=f"output_{group}_{side}")
            private_ports.append(private.prod(tile=Tile(column, 0)))
            output_ports.append(output.cons(tile=Tile(column, 0)))
            private_sides.append(private.cons().split([i * SIDECAR for i in range(4)], tile=memtile,
                                                       obj_types=[private_type] * 4, depths=[1] * 4))
            output_sides.append(output.prod().join([i * PACKET for i in range(4)], tile=memtile,
                                                    obj_types=[output_type] * 4, depths=[1] * 4))
        for i in range(4):
            lane = 4 * group + i
            tile = prep_tiles[lane]
            keys = ObjectFifo(qk_type, depth=1, name=f"keys_{lane}")
            prep_args = [coeffs[lane].cons(), keys.prod(), Buffer(local_type, tile=tile),
                         Buffer(carry_type, tile=tile), Buffer(rotation_type, tile=tile), copy_params, qk]
            if replay == 2:
                panel = Buffer(shared_type, tile=tile)
                ready, free = Lock(tile, init=0), Lock(tile, init=1)
                dmas.append(TileDma(tile, [DmaChannel(DMAChannelDir.S2MM, outgoing.endpoint(tile),
                                                      [Bd(panel, acquires=[Acquire(free)], releases=[Release(ready)])])]))
                workers.append(Worker(prep_replayed, [panel, ready, free, *prep_args], tile=tile))
            else:
                workers.append(Worker(prep, [shared.cons(), *prep_args], tile=tile))
            for side in range(2):
                tile = Tile(lane, 3 + side)
                workers.append(Worker(consume, [keys.cons(), private_sides[side][i].cons(),
                                                output_sides[side][i].prod(), Buffer(state_type, tile=tile),
                                                recur, read_state], tile=tile))

    bc_tap = TensorAccessPattern((TOKENS, PROJECTION_WIDTH), 6288,
                                  [BLOCKS, 2, STEPS, RANK * WIDTH],
                                  [STEPS * PROJECTION_WIDTH, RANK * WIDTH, PROJECTION_WIDTH, 1])

    def transfer(projected, resident, operands, state, *ports):
        params = ports[:lanes]
        private = ports[lanes:lanes + len(private_ports)]
        first_output = lanes + len(private_ports)
        output = ports[first_output:first_output + len(output_ports)]
        for wave in range(waves):
            for i, fifo in enumerate(output):
                group, side = divmod(i, 2)
                offset = (wave * RECORDS * lanes * 2 + group * 8 + side) * PACKET
                fifo.drain(state, TensorAccessPattern((waves * RECORDS * lanes * 2, PACKET), offset,
                                                       [1, RECORDS, 4, PACKET], [0, lanes * 2 * PACKET, 2 * PACKET, 1]),
                           wait=True)
            if replay == 1 and wave == 0:
                incoming.fill(projected, tap=bc_tap)
            if replay == 0 or (replay == 2 and wave == 0):
                ports[-1].fill(projected, bc_tap)
            for lane, fifo in enumerate(params):
                fifo.fill(resident, TensorAccessPattern((HEADS, PARAMETERS), (wave * lanes + lane) * PARAMETERS,
                                                         [1, 1, 1, PARAMETERS], [0, 0, 0, 1]))
            for i, fifo in enumerate(private):
                group, side = divmod(i, 2)
                offset = (wave * BLOCKS * lanes * 2 + group * 8 + side) * SIDECAR
                fifo.fill(operands, TensorAccessPattern((waves * BLOCKS * lanes * 2, SIDECAR), offset,
                                                        [1, BLOCKS, 4, SIDECAR], [0, lanes * 2 * SIDECAR, 2 * SIDECAR, 1]))

    runtime = Runtime(transfer, [
        np.ndarray[(TOKENS * PROJECTION_WIDTH,), bf],
        np.ndarray[(HEADS * PARAMETERS,), f32],
        np.ndarray[(HEADS * BLOCKS * 2 * SIDECAR,), bf],
        np.ndarray[(HEADS * RECORDS * 2 * PACKET,), f32],
        *[fifo.prod(tile=Tile(lane, 0)) for lane, fifo in enumerate(coeffs)],
        *private_ports, *output_ports,
        *([] if replay == 1 else [raw.prod(tile=shim)]),
    ])
    for flow in flows:
        runtime.add_flow(flow)
    for dma in dmas:
        runtime.add_tile_dma(dma)
    return Program(NPU2(), runtime, workers=workers).resolve_program()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--projection-bundle", type=Path)
    parser.add_argument("--private-library", type=Path)
    parser.add_argument("--parameter-archive", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--artifacts", type=Path, default=SCRIPTS.parent / ".work/mamba-wave-overlap/images")
    parser.add_argument("--compare-replay", choices=("raw", "rms"),
                        help="compare eight lanes with and without MemTile replay")
    args = parser.parse_args()
    if args.compare_replay:
        cases = {"eight_ddr": (8, 0), f"eight_memtile_{args.compare_replay}": (8, 1 if args.compare_replay == "raw" else 2)}
    else:
        cases = {"four_ddr": (4, 0), "eight_ddr": (8, 0)}

    paths = {name: (args.artifacts / f"{name}.xclbin", args.artifacts / f"{name}.txn") for name in cases}

    if args.compile_only:
        args.artifacts.mkdir(parents=True, exist_ok=True)
        with iron.set_current_device(NPU2()):
            for name, (lanes, replay) in cases.items():
                image, txn = paths[name]
                recurrence_bank.specialize(lanes=lanes, epsilon=EPSILON, replay=replay).compile(
                    xclbin_path=image, inst_path=txn)
                print(json.dumps({name: {str(path): sha256(path.read_bytes()).hexdigest() for path in (image, txn)}}))
        return
    if not all((args.capture, args.model, args.projection_bundle, args.private_library, args.parameter_archive)):
        parser.error("capture, model, projection bundle, private library and parameter archive are required")
    if args.threads < 1:
        parser.error("threads must be positive")

    helpers = run_path(str(SCRIPTS / "mamba-block-correlation.py"))
    oracle = run_path(str(SCRIPTS / "mamba-prepare-qk.py"))["routed_state_oracle"]
    native = run_path(str(SCRIPTS / "mamba-private-native.py"))["PrivateProducer"]
    reader = GGUFReader(args.model)
    tensors = {tensor.name: tensor for tensor in reader.tensors}

    @lru_cache(maxsize=None)
    def tensor_f32(name, shape):
        entry = tensors[name]
        data = entry.data.view(bfloat16) if entry.tensor_type == GGMLQuantizationType.BF16 else entry.data
        return data.reshape(shape).astype(np.float32)

    eps = reader.fields["olala.attention.layer_norm_rms_epsilon"]
    epsilon = float(eps.parts[eps.data[0]][0])
    if np.float32(epsilon) != np.float32(EPSILON):
        raise ValueError("the model RMS epsilon differs from the precompiled images")
    hidden = helpers["read_dump"](args.capture, "00_in", (1536, TOKENS, 1, 1)).reshape(TOKENS, 1536)
    constants = np.fromfile(args.parameter_archive / "parameters.f32", dtype="<f4").reshape(HEADS, STATIC)
    expected_static = np.concatenate([
        np.broadcast_to(np.concatenate([tensor_f32(f"blk.0.ssm_{name}_norm.weight", (WIDTH,))
                                        for name in ("b", "c")]), (HEADS, 2 * WIDTH)),
        np.stack([tensor_f32(f"blk.0.ssm_{name}_bias", (HEADS, RANK, WIDTH))
                  for name in ("b", "c")], axis=1).reshape(HEADS, -1),
    ], axis=1)
    np.testing.assert_array_equal(constants.view(np.uint32), expected_static.view(np.uint32))

    with iron.set_current_device(NPU2()):
        programs = {name: NPUKernel(image, txn, num_host_bos=4) for name, (image, txn) in paths.items()}
        bundle = args.projection_bundle
        projection = NPUKernel(bundle / "mamba-flm-128.xclbin", bundle / "mamba-flm-128.txn", num_host_bos=3)
        lhs = iron.tensor(hidden.astype(bfloat16).ravel(), device="npu")
        rhs = iron.tensor(np.fromfile(bundle / "layer-0.bfp16", dtype=np.uint8), device="npu")
        projected = iron.zeros((TOKENS * PROJECTION_WIDTH,), dtype=bfloat16, device="npu")
        params = iron.zeros((HEADS * PARAMETERS,), dtype=np.float32, device="npu")
        operands = iron.zeros((HEADS * BLOCKS * 2 * SIDECAR,), dtype=bfloat16, device="npu")
        state = iron.zeros((HEADS * RECORDS * 2 * PACKET,), dtype=np.float32, device="npu")
        params_view = params.data.reshape(HEADS, PARAMETERS)
        params_view[:, :STATIC] = constants
        producers = {lanes: native(args.private_library, tensor_f32, epsilon, HEADS, lanes, args.threads).bind(
            projected.data.reshape(TOKENS, PROJECTION_WIDTH).view(np.uint16),
            operands.data.reshape(HEADS // lanes, BLOCKS, lanes, 2, SIDECAR).view(np.uint16), params_view)
            for lanes in {lanes for lanes, _ in cases.values()}}
        timings = {name: [] for name in programs}
        outputs = {}
        control, candidate = cases
        for name in (control, candidate, candidate, control):
            lanes, _ = cases[name]
            samples = []
            for i in range(12):
                start = perf_counter_ns()
                _, project_time = projection(lhs, rhs, projected)
                joined = perf_counter_ns()
                projected._sync_from_device()
                producers[lanes]()
                ready = perf_counter_ns()
                _, recurrence_time = programs[name](projected, params, operands, state)
                state._sync_from_device()
                done = perf_counter_ns()
                if i >= 3:
                    samples.append([(joined - start) / 1000, (ready - joined) / 1000,
                                    (done - ready) / 1000, (done - start) / 1000,
                                    project_time.npu_time / 1000, recurrence_time.npu_time / 1000])
            timings[name].append(samples)
            actual = state.numpy().reshape(HEADS // lanes, RECORDS, lanes, 2, PACKET)
            actual = actual.transpose(0, 2, 3, 1, 4).reshape(HEADS * 2, RECORDS * PACKET).copy()
            if name in outputs:
                np.testing.assert_array_equal(actual.view(np.uint32), outputs[name].view(np.uint32))
            outputs[name] = actual
        np.testing.assert_array_equal(outputs[candidate].view(np.uint32), outputs[control].view(np.uint32))
        data = projected.numpy().reshape(TOKENS, PROJECTION_WIDTH).astype(np.float32)
        q, k, v, gate, angles, raw = helpers["fastflow_operands_from_data"](data, tensor_f32, epsilon)
        gates = helpers["prepare_recurrence_operands"](q, k, angles, raw, tensor_f32("blk.0.ssm_dt_bias", (HEADS,)))
        expected = np.concatenate([oracle(q, k, v, gate, gates, tensor_f32, helpers["pack"], head)
                                   for head in range(HEADS)])
        errors = {}
        for name, span in (("readout", slice(0, BLOCKS * PACKET)),
                           ("state", slice(BLOCKS * PACKET, None))):
            errors[name] = max(helpers["relative_l2"](got[span], ref[span])
                               for got, ref in zip(outputs[candidate], expected, strict=True))
            if not np.isfinite(errors[name]) or errors[name] >= .02:
                raise ValueError(f"FP32 oracle error in {name}: {errors[name]}")
        print(json.dumps({"timing_columns_us": ["projection_wall", "private_wall", "recurrence_wall",
                                                  "chain_wall", "projection_hrx", "recurrence_hrx"],
                          "blocks": timings,
                          "median_us": {name: [median(values) for values in zip(*sum(blocks, []))]
                                        for name, blocks in timings.items()},
                          "exact_recurrence": True, "against_fp32": errors}))


if __name__ == "__main__":
    main()
