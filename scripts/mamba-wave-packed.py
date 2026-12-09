"""Compile wave-group recurrence with causal state and Q/K carry in the existing ingress streams."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, ExternalFunction, In, Lock, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from ml_dtypes import bfloat16
import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "src"
LANES, TOKENS, WIDTH, STEPS = 8, 128, 128, 8
RANK, BLOCKS, RECORDS, PACKET = 4, TOKENS // STEPS, (TOKENS + WIDTH) // STEPS, 256
PROJECTION, SIDECAR, STATIC, PHASE = 7680, 3488, 1280, 640
PARAMETERS = STATIC + BLOCKS * PHASE
BC_WORDS = 2 * STEPS * RANK * WIDTH


def recurrence_resources(waves, lanes=LANES, column_offset=0, name=None, trace=False, cycles=False, stage=""):
    if not stage and (lanes not in (2, 4, 6, 8) or not 0 <= column_offset <= LANES - lanes):
        raise ValueError("the recurrence needs two, four, six or eight contiguous columns")
    group_sizes = tuple(min(4, lanes - start) for start in range(0, lanes, 4))
    bf, f32 = np.dtype[bfloat16], np.dtype[np.float32]
    bc_type = np.ndarray[(BC_WORDS,), bf]
    shared_type = np.ndarray[(BC_WORDS + 128,), bf]
    param_type = np.ndarray[(PHASE,), f32]
    local_type = np.ndarray[(STATIC + PHASE,), f32]
    key_type = np.ndarray[(RANK * WIDTH,), bf]
    phase_type = np.ndarray[(WIDTH // 2,), f32]
    qk_type = np.ndarray[((2 * STEPS + 2) * RANK * WIDTH,), bf]
    private_type = np.ndarray[(SIDECAR,), bf]
    state_type = np.ndarray[(WIDTH * 32,), f32]
    output_type = np.ndarray[(PACKET,), f32]
    eps_type = np.ndarray[(1,), f32]
    markers = [
        ExternalFunction(f"mamba_trace_{role}", source_file=str(SOURCE / "mamba_trace_marker.cc"), arg_types=[],
                         compile_flags=[f"-DTRACE_{role.upper()}"])
        for role in ("begin", "end")
    ] if trace else []
    cycle_type = np.ndarray[(16,), np.dtype[np.uint32]]
    cycle_source = str(SOURCE / "mamba_resident_cycles.cc")
    paired_cycles = cycles in ("both", "transport")
    if cycles:
        cycle_flags = ["-O3", "-DCYCLE_TRANSPORT"] if cycles == "transport" else ["-O3"]
        reset_cycles = ExternalFunction("mamba_cycle_reset", source_file=cycle_source, arg_types=[cycle_type],
                                        compile_flags=["-DCYCLE_RESET", *cycle_flags])
        sample_cycle = ExternalFunction("mamba_cycle_sample", source_file=cycle_source,
                                        arg_types=[cycle_type, np.int32], compile_flags=["-DCYCLE_SAMPLE", *cycle_flags])
        publish_cycles = ExternalFunction("mamba_cycle_publish", source_file=cycle_source,
                                          arg_types=[cycle_type, cycle_type, param_type],
                                          compile_flags=["-DCYCLE_PUBLISH", "-O3"])
        publish_qk_cycles = ExternalFunction("mamba_cycle_publish_qk", source_file=cycle_source,
                                             arg_types=[cycle_type, param_type],
                                             compile_flags=["-DCYCLE_PUBLISH_QK", "-O3"])

    local_flags = ["-DLOCAL_QK_PROGRAM"] if stage in ("local", "local-peer", "local-mixer") else []
    qk = ExternalFunction("mamba_prepare_qk", source_file=str(SOURCE / "mamba_prepare_qk.cc"),
                          arg_types=[shared_type, local_type, key_type, phase_type, qk_type],
                          compile_flags=["-O3", "-DRECURRENCE_LAYOUT", "-DCARRY_ROTATION", "-DSHARED_RMS", *local_flags])
    normalize = ExternalFunction("mamba_share_rms", source_file=str(SOURCE / "mamba_prepare_qk.cc"),
                                 arg_types=[bc_type, eps_type, shared_type], compile_flags=["-O3", "-DSHARE_RMS"])
    copy_params = ExternalFunction("mamba_copy_parameters", source_file=str(SOURCE / "mamba_resident_parameters.cc"),
                                   arg_types=[param_type, local_type, np.int32],
                                   compile_flags=["-O3", "-DENABLE_COPY_PARAMETERS"])
    carry_source = str(SOURCE / "mamba_packed_carry.cc")
    unpack = ExternalFunction("mamba_unpack_qk_carry", source_file=carry_source,
                             arg_types=[param_type, key_type, phase_type], compile_flags=["-O3", "-DUNPACK_QK_CARRY"])
    pack = ExternalFunction("mamba_pack_qk_carry", source_file=carry_source,
                            arg_types=[key_type, phase_type, param_type], compile_flags=["-O3", "-DPACK_QK_CARRY"])
    load_state = ExternalFunction("mamba_load_state_chunk", source_file=carry_source,
                                  arg_types=[private_type, state_type, np.int32], compile_flags=["-O3", "-DLOAD_STATE_CHUNK"])
    recurrence_source = str(SOURCE / "mamba_block_correlation.cc")
    recurrence = ExternalFunction(
        "mamba_split_qk", source_file=recurrence_source, arg_types=[qk_type, private_type, state_type, output_type],
        compile_flags=["-O3", *local_flags, "-DCORRELATION_PASSES=1", "-DVALUE_WIDTH=32", "-DMAMBA_BLOCK_STEPS=8",
                       "-DNATIVE_BFP", "-DREUSE_QUERY", "-DCAUSAL_CORRELATION", "-DFUSED_READOUT",
                       "-DINCOMING_STATE", "-DUPDATE_STATE", f"-DPERSISTENT_CHAIN={BLOCKS}", "-DREDUCED_READOUT",
                       "-DSHARED_QUERY", "-DSPLIT_QK_INPUT", "-DSTREAM_READOUT", "-DUPDATE_STATE_REUSE_KEY",
                       "-DSTATE_FROM_INPUT"])
    read_state = ExternalFunction("mamba_stream_state", source_file=recurrence_source,
                                  arg_types=[state_type, output_type, np.int32],
                                  compile_flags=["-O3", "-DVALUE_WIDTH=32", "-DSTREAM_STATE_ONLY",
                                                 "-DMAMBA_BLOCK_STEPS=8"])

    def measured(action, enabled, *args):
        if enabled:
            enabled[0]()
        result = action(*args)
        if enabled:
            enabled[1]()
        return result

    def normalize_block(source, output, epsilon, call, *trace_markers):
        src = measured(source.acquire, trace_markers, 1)
        dst = measured(output.acquire, trace_markers, 1)
        measured(call, trace_markers, src, epsilon, dst)
        source.release(1)
        output.release(1)

    def prepare(source, parameters, result, carry_out, local, key, phase, load, unpack_call, pack_call, run, *diagnostic):
        trace_markers = diagnostic if len(diagnostic) == 2 else ()
        paired = len(diagnostic) == 7
        sampled = paired or len(diagnostic) == 4
        if paired:
            local_cycles, peer_cycles, credit, ready, reset, sample, publish = diagnostic
        elif sampled:
            local_cycles, reset, sample, publish = diagnostic
        if sampled:
            reset(local_cycles)
        for slot in range(2):
            load(parameters.acquire(1), local, slot)
            parameters.release(1)
        unpack_call(parameters.acquire(1), key, phase)
        parameters.release(1)
        for _ in range_(BLOCKS):
            if sampled:
                sample(local_cycles, 16)
            param = measured(parameters.acquire, trace_markers, 1)
            if sampled:
                sample(local_cycles, 0)
            load(param, local, 2)
            parameters.release(1)
            src = measured(source.acquire, trace_markers, 1)
            if sampled:
                sample(local_cycles, 1)
            dst = measured(result.acquire, trace_markers, 1)
            if sampled:
                sample(local_cycles, 2)
            measured(run, trace_markers, src, local, key, phase, dst)
            if sampled:
                sample(local_cycles, 3)
            source.release(1)
            result.release(1)
        payload = carry_out.acquire(1)
        pack_call(key, phase, payload)
        if paired:
            sample(local_cycles, 16)
            ready.acquire()
            publish(local_cycles, peer_cycles, payload)
            credit.release()
        elif sampled:
            sample(local_cycles, 16)
            publish(local_cycles, payload)
        carry_out.release(1)

    def consume(keys, private, output, state, load, run, finish, *diagnostic):
        trace_markers = diagnostic if len(diagnostic) == 2 else ()
        sampled = len(diagnostic) == 5
        if sampled:
            local_cycles, credit, ready, reset, sample = diagnostic
            credit.acquire()
            reset(local_cycles)
        for chunk in range(3):
            load(private.acquire(1), state, chunk)
            private.release(1)
        for _ in range_(BLOCKS):
            if sampled:
                sample(local_cycles, 16)
            key = measured(keys.acquire, trace_markers, 1)
            if sampled:
                sample(local_cycles, 0)
            sidecar = measured(private.acquire, trace_markers, 1)
            if sampled:
                sample(local_cycles, 1)
            dst = measured(output.acquire, trace_markers, 1)
            if sampled:
                sample(local_cycles, 2)
            measured(run, trace_markers, key, sidecar, state, dst)
            if sampled:
                sample(local_cycles, 3)
            keys.release(1)
            private.release(1)
            output.release(1)
        for panel in range(RECORDS - BLOCKS):
            finish(state, output.acquire(1), panel)
            output.release(1)
        if sampled:
            sample(local_cycles, 16)
            ready.release()

    if stage == "qk":
        from runpy import run_path
        build = run_path(str(Path(__file__).with_name("mamba-staged-layout.py")))["prepare_resources"]
        return build(waves, lanes, normalize_block, prepare, normalize, qk, copy_params, unpack, pack)
    if stage == "state":
        from runpy import run_path
        build = run_path(str(Path(__file__).with_name("mamba-staged-layout.py")))["state_resources"]
        return build(waves, lanes, load_state, recurrence, read_state)
    if stage in ("local", "local-peer", "local-mixer"):
        from runpy import run_path
        build = run_path(str(Path(__file__).with_name("mamba-local-qk-layout.py")))["local_resources"]
        if stage == "local-mixer":
            pack = ExternalFunction("mamba_pack_qk_tail", source_file=carry_source,
                                    arg_types=[key_type, phase_type, output_type, np.int32],
                                    compile_flags=["-O3", "-DPACK_QK_TAIL"])
        return build(waves, lanes, normalize, qk, copy_params, unpack, pack, load_state, recurrence, read_state,
                     rms_on_peer=stage == "local-peer", resident_mixer=stage == "local-mixer", name=name)

    raw = ObjectFifo(bc_type, depth=1, name="bc_ddr")
    shared = ObjectFifo(shared_type, depth=1, name="bc_shared")
    rms_tile = Tile(column_offset + 1, 5)
    epsilon = Buffer(eps_type, tile=rms_tile, initial_value=np.array([1e-6], dtype=np.float32))
    workers = [Worker(normalize_block, [raw.cons(), shared.prod(), epsilon, normalize, *markers], tile=rms_tile)]
    coeff_ports, carry_ports, private_ports, output_ports = [], [], [], []
    routes = []
    for group, group_size in enumerate(group_sizes):
        private_cores, output_cores = {}, {}
        sides = (0, 1) if group_size == 4 else (0,)
        for side in sides:
            column = column_offset + 4 * group + 2 * side
            stride = len(sides)
            targets = tuple(range(side, 2 * group_size, stride))
            count = len(targets)
            routes.append((group * 8 + side, count, stride))
            memtile = Tile(column, 1)
            private = ObjectFifo(np.ndarray[(count * SIDECAR,), bf], depth=1, name=f"private_{group}_{side}")
            output = ObjectFifo(np.ndarray[(count * PACKET,), f32], depth=1, name=f"output_{group}_{side}")
            private_ports.append(private.prod(tile=Tile(column, 0)))
            output_ports.append(output.cons(tile=Tile(column, 0)))
            private_cores.update(zip(targets, private.cons().split([i * SIDECAR for i in range(count)], tile=memtile,
                                                                   obj_types=[private_type] * count, depths=[1] * count)))
            output_cores.update(zip(targets, output.prod().join([i * PACKET for i in range(count)], tile=memtile,
                                                                obj_types=[output_type] * count, depths=[1] * count)))
        for i in range(group_size):
            lane = 4 * group + i
            column = column_offset + lane
            tile = Tile(column, 2)
            keys = ObjectFifo(qk_type, depth=1, name=f"keys_{lane}")
            coeff = ObjectFifo(param_type, depth=1, name=f"coeff_{lane}")
            carry = ObjectFifo(param_type, depth=1, name=f"carry_{lane}")
            coeff_ports.append(coeff.prod(tile=Tile(column, 0)))
            carry_ports.append(carry.cons(tile=Tile(column, 0)))
            qk_diagnostic = markers
            if paired_cycles and lane == 0:
                credit = Lock(tile, init=1)
                ready = Lock(tile, init=0)
                rec_cycles = Buffer(cycle_type, tile=tile)
                qk_diagnostic = [Buffer(cycle_type, tile=tile), rec_cycles, credit, ready,
                                 reset_cycles, sample_cycle, publish_cycles]
            elif cycles and lane == 0:
                qk_diagnostic = [Buffer(cycle_type, tile=tile), reset_cycles, sample_cycle, publish_qk_cycles]
            workers.append(Worker(prepare, [shared.cons(), coeff.cons(), keys.prod(), carry.prod(),
                                            Buffer(local_type, tile=tile), Buffer(key_type, tile=tile),
                                            Buffer(phase_type, tile=tile), copy_params, unpack, pack, qk, *qk_diagnostic], tile=tile))
            for side in range(2):
                tile = Tile(column, 3 + side)
                fragment = 2 * i + side
                rec_diagnostic = ([rec_cycles, credit, ready, reset_cycles, sample_cycle]
                                  if paired_cycles and lane == 0 and side == 0 else markers)
                workers.append(Worker(consume, [keys.cons(), private_cores[fragment].cons(), output_cores[fragment].prod(),
                                                Buffer(state_type, tile=tile), load_state, recurrence, read_state, *rec_diagnostic],
                                      tile=tile))

    def transfer(projected, resident, operands, state_in, carry_in, state_out, carry_out, bc, *ports):
        coeff, carry = ports[:lanes], ports[lanes:2 * lanes]
        split = 2 * lanes + len(routes)
        private, output = ports[2 * lanes:split], ports[split:]
        for wave in range(waves):
            for fifo, (first, count, stride) in zip(output, routes):
                offset = (wave * lanes * 2 + first) * RECORDS * PACKET
                fifo.drain(state_out, TensorAccessPattern((waves * lanes * 2 * RECORDS, PACKET), offset,
                                                           [1, RECORDS, count, PACKET],
                                                           [0, PACKET, stride * RECORDS * PACKET, 1]),
                           wait=True)
            for lane, fifo in enumerate(carry):
                fifo.drain(carry_out, TensorAccessPattern((waves * lanes, PHASE), (wave * lanes + lane) * PHASE,
                                                           [1, 1, 1, PHASE], [0, 0, 0, 1]), wait=True)
            for fifo, (first, count, stride) in zip(private, routes):
                offset = ((wave * lanes * 2 + first) * RECORDS + BLOCKS) * PACKET
                for chunk in (0, 1744, 2352):
                    fifo.fill(state_in, TensorAccessPattern((waves * lanes * 2 * RECORDS, PACKET), offset + chunk,
                                                             [1, 1, count, SIDECAR // 2],
                                                             [0, 0, stride * RECORDS * PACKET, 1]))
            bc.fill(projected, TensorAccessPattern((TOKENS, PROJECTION), 6288, [BLOCKS, 2, STEPS, RANK * WIDTH],
                                                   [STEPS * PROJECTION, RANK * WIDTH, PROJECTION, 1]))
            for lane, fifo in enumerate(coeff):
                head = wave * lanes + lane
                fifo.fill(resident, TensorAccessPattern((waves * lanes, PARAMETERS), head * PARAMETERS,
                                                         [1, 1, 1, STATIC], [0, 0, 0, 1]))
                fifo.fill(carry_in, TensorAccessPattern((waves * lanes, PHASE), head * PHASE,
                                                         [1, 1, 1, PHASE], [0, 0, 0, 1]))
                fifo.fill(resident, TensorAccessPattern((waves * lanes, PARAMETERS), head * PARAMETERS + STATIC,
                                                         [1, 1, 1, BLOCKS * PHASE], [0, 0, 0, 1]))
            for fifo, (first, count, stride) in zip(private, routes):
                offset = (wave * BLOCKS * lanes * 2 + first) * SIDECAR
                fifo.fill(operands, TensorAccessPattern((waves * BLOCKS * lanes * 2, SIDECAR), offset,
                                                        [1, BLOCKS, count, SIDECAR],
                                                        [0, lanes * 2 * SIDECAR, stride * SIDECAR, 1]))

    states = np.ndarray[(waves * lanes * 2 * RECORDS * PACKET,), f32]
    carry = np.ndarray[(waves * lanes * PHASE,), f32]
    runtime = Runtime(transfer, [
        np.ndarray[(TOKENS * PROJECTION,), bf],
        np.ndarray[(waves * lanes * PARAMETERS,), f32],
        np.ndarray[(waves * BLOCKS * lanes * 2 * SIDECAR,), bf],
        states, carry, states, carry,
        raw.prod(tile=Tile(column_offset + 1, 0)), *coeff_ports, *carry_ports, *private_ports, *output_ports,
    ], name=name)
    return runtime, workers


@iron.jit(aiecc_flags=["--reclaim-runtime-bds"])
def packed_carry(projected: In, resident: In, operands: In, state_in: In, carry_in: In,
                 state_out: Out, carry_out: Out, *, waves: CompileTime[int]):
    runtime, workers = recurrence_resources(waves)
    return Program(NPU2(), runtime, workers=workers).resolve_program()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waves", type=int, choices=(1, 2, 3, 6), required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    image = args.artifacts / f"packed_w{args.waves}.xclbin"
    txn = image.with_suffix(".txn")
    with iron.set_current_device(NPU2()):
        packed_carry.specialize(waves=args.waves).compile(xclbin_path=image, inst_path=txn)
    print(json.dumps({str(path): sha256(path.read_bytes()).hexdigest() for path in (image, txn)}))
