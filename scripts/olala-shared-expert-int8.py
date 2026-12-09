"""Replay Olala's shared expert with locally requantized INT8 intermediates."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import aie.iron as iron
from aie.dialects.aie import DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (Acquire, Bd, Buffer, CompileTime, DmaChannel, ExternalFunction,
                      Flow, In, Lock, ObjectFifo, Out, Program, Release, Runtime, TileDma, Worker)
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.utils.hostruntime.hrxruntime.context import HRXContext
from gguf import GGMLQuantizationType, GGUFReader
from ml_dtypes import bfloat16
import numpy as np


WIDTH, M_TILE, N_TILE, K_GROUP = 1536, 8, 8, 128
PAYLOAD = WIDTH * M_TILE
STRIDE = PAYLOAD + 64
ACTIV_STRIDE = PAYLOAD + WIDTH // K_GROUP * M_TILE * 4
PANELS = WIDTH // N_TILE
WEIGHT_BYTES = 2 * PANELS * STRIDE
SOURCE = Path(__file__).resolve().parents[1] / "src/olala_shared_expert_int8.cc"


@iron.jit
def shared(a: In, weights: In, out: Out, *, tokens: CompileTime[int], cores: CompileTime[int],
           ddr: CompileTime[bool] = False):
    waves = tokens // (cores * M_TILE)
    nt = np.dtype[np.int8]
    ft = np.dtype[np.float32]
    row_packet = np.ndarray[(ACTIV_STRIDE,), nt]
    weight_packet = np.ndarray[(STRIDE,), nt]
    out_packet = np.ndarray[(M_TILE * N_TILE,), ft]
    activated = np.ndarray[(K_GROUP * M_TILE,), ft]
    position = np.ndarray[(1,), np.dtype[np.int32]]
    inputs = [ObjectFifo(row_packet, name=f"activation_{c}", depth=1) for c in range(cores)]
    source_weight = ObjectFifo(weight_packet, name="weight", depth=2)
    distributed_weight = source_weight.cons().forward(tile=Tile(0, 1))
    outputs = [ObjectFifo(out_packet, name=f"output_{c}", depth=2) for c in range(cores)]
    echoes = [ObjectFifo(row_packet, name=f"hidden_drain_{c}", depth=1) for c in range(cores)] if ddr else []

    def kernel(name, types):
        return ExternalFunction(name, source_file=str(SOURCE), arg_types=types,
                                compile_flags=["-O3", f"-D{name.upper()}"])

    up = kernel("shared_int8_up", [row_packet, weight_packet, activated, position])
    reset = kernel("shared_int8_reset", [position])
    advance = kernel("shared_int8_advance", [position])
    quantize = kernel("shared_int8_quantize", [activated, row_packet, position])
    down = kernel("shared_int8_down", [row_packet, weight_packet, out_packet])

    def core(src, weight, dst, scratch, hidden_storage, panel, group, init, next_panel, run_up, encode, run_down):
        activation = src.acquire(1)
        h = hidden_storage.acquire(1) if ddr else hidden_storage
        init(group)
        for _ in range_(WIDTH // K_GROUP):
            init(panel)
            for _ in range_(K_GROUP // N_TILE):
                run_up(activation, weight.acquire(1), scratch, panel)
                weight.release(1)
                next_panel(panel)
            encode(scratch, h, group)
        src.release(1)
        if ddr:
            hidden_storage.release(1)
            h = src.acquire(1)
        for _ in range_(PANELS):
            run_down(h, weight.acquire(1), dst.acquire(1))
            weight.release(1)
            dst.release(1)
        if ddr:
            src.release(1)

    workers = [Worker(core, [src.cons(), distributed_weight.cons(), dst.prod(), Buffer(type=activated),
                             echoes[c].prod() if ddr else Buffer(type=row_packet), Buffer(type=position),
                             Buffer(type=position), reset, advance, up, quantize, down], tile=Tile(c, 2))
               for c, (src, dst) in enumerate(zip(inputs, outputs, strict=True))]

    def taps(chunk, col):
        return TensorAccessPattern((waves * cores, chunk), col * chunk,
                                   [1, 1, waves, chunk], [0, 0, cores * chunk, 1])

    def transfer(src, w, output, weight, *handles):
        for c in range(cores):
            handles[c + cores].drain(output, taps(M_TILE * WIDTH, c), wait=True)
            handles[c].fill(src, taps(ACTIV_STRIDE, c))
        weight.fill(w, TensorAccessPattern((1, WEIGHT_BYTES), 0,
                                          [1, 1, waves, WEIGHT_BYTES], [0, 0, 0, 1]))

    def transfer_ddr(src, w, output, intermed, weight, *handles):
        a_ports, c_ports, h_ports = handles[:cores], handles[cores:2 * cores], handles[2 * cores:]
        a_taps = TensorAccessPattern.full((waves, cores, ACTIV_STRIDE))
        c_taps = TensorAccessPattern.full((waves, cores, WIDTH * M_TILE))
        weight_tap = TensorAccessPattern.full((WEIGHT_BYTES,))
        # Reuse the activation Shim port to read back the intermediate. No
        # consumer is armed before the producer's TCT confirms DDR visibility.
        for wave in range(waves):
            final = [port.drain(output, c_taps[wave, col], wait=True, managed=False)
                     for col, port in enumerate(c_ports)]
            transfer = [port.drain(intermed, a_taps[wave, col], wait=True, managed=False)
                        for col, port in enumerate(h_ports)]
            for col, port in enumerate(a_ports):
                port.fill(src, a_taps[wave, col], managed=False)
            weight.fill(w, weight_tap, managed=False)
            for task in transfer:
                task.await_()
            for col, port in enumerate(a_ports):
                port.fill(intermed, a_taps[wave, col], managed=False)
            for task in final:
                task.await_()

    tensors = [
        np.ndarray[(tokens // M_TILE * ACTIV_STRIDE,), nt],
        np.ndarray[(WEIGHT_BYTES,), nt],
        np.ndarray[(tokens * WIDTH,), ft],
    ]
    if ddr:
        tensors.append(np.ndarray[(tokens // M_TILE * ACTIV_STRIDE,), nt])
    endpoints = [
        source_weight.prod(tile=Tile(0, 0)),
        *[fifo.prod(tile=Tile(c, 0)) for c, fifo in enumerate(inputs)],
        *[fifo.cons(tile=Tile(c, 0)) for c, fifo in enumerate(outputs)],
        *[fifo.cons(tile=Tile(c, 0)) for c, fifo in enumerate(echoes)],
    ]
    runtime = Runtime(transfer_ddr if ddr else transfer, [*tensors, *endpoints])
    return Program(NPU2(), runtime, workers=workers).resolve_program()


@iron.jit
def shared_m16(a: In, weights: In, out: Out, *, tokens: CompileTime[int], replay_weights: CompileTime[bool],
               down_schedule: CompileTime[str] = "baseline"):
    cores = 8
    pair = 2
    waves = tokens // (cores * pair * M_TILE)
    nt = np.dtype[np.int8]
    ft = np.dtype[np.float32]
    activation_pair = np.ndarray[(pair * ACTIV_STRIDE,), nt]
    weight_packet = np.ndarray[(STRIDE,), nt]
    out_pair = np.ndarray[(pair * M_TILE * N_TILE,), ft]
    cached_scales = down_schedule != "baseline"
    scratch_values = pair * K_GROUP * M_TILE
    if cached_scales:
        scratch_values += pair * (WIDTH // K_GROUP) * M_TILE * N_TILE
    activated_pair = np.ndarray[(scratch_values,), ft]
    position = np.ndarray[(1,), np.dtype[np.int32]]
    weight_repetitions = pair if replay_weights else 1
    source_weight = ObjectFifo(weight_packet, name="weight", depth=2)
    distributed_weight = source_weight.cons().forward(tile=Tile(0, 1))
    outputs = [ObjectFifo(out_pair, name=f"output_{c}", depth=2) for c in range(cores)]

    def kernel(name, types, schedule_flags=()):
        return ExternalFunction(name, source_file=str(SOURCE), arg_types=types,
                                compile_flags=["-O3", f"-D{name.upper()}", *schedule_flags])

    up = kernel("shared_int8_up_m16", [activation_pair, weight_packet, activated_pair, position, np.int32])
    reset = kernel("shared_int8_reset", [position])
    advance = kernel("shared_int8_advance", [position])
    cache_flags = ["-DSHARED_INT8_CACHE_SCALES"] if cached_scales else []
    quantize = kernel("shared_int8_quantize_m16", [activated_pair, activation_pair, position], cache_flags)
    down_types = [activation_pair, weight_packet, out_pair, np.int32]
    if cached_scales:
        down_types.append(activated_pair)
    down = kernel("shared_int8_down_m16", down_types, cache_flags)

    def core(src, ready, credit, weight, dst, scratch, h, panel, group, init, next_panel, run_up, encode, run_down):
        ready.acquire()
        init(group)
        for _ in range_(WIDTH // K_GROUP):
            init(panel)
            for _ in range_(K_GROUP // N_TILE):
                first = weight.acquire(1)
                run_up(src, first, scratch, panel, 0)
                if replay_weights:
                    weight.release(1)
                    second = weight.acquire(1)
                else:
                    second = first
                run_up(src, second, scratch, panel, 1)
                weight.release(1)
                next_panel(panel)
            encode(scratch, h, group)
        credit.release()
        scale_cache = [scratch] if cached_scales else []
        for _ in range_(PANELS):
            result = dst.acquire(1)
            first = weight.acquire(1)
            run_down(h, first, result, 0, *scale_cache)
            if replay_weights:
                weight.release(1)
                second = weight.acquire(1)
            else:
                second = first
            run_down(h, second, result, 1, *scale_cache)
            weight.release(1)
            dst.release(1)

    flows, dmas, workers = [], [], []
    for col in range(cores):
        active, passive = Tile(col, 2), Tile(col, 3)
        src = Buffer(activation_pair, name=f"activation_m16_{col}", tile=passive)
        ready, credit = Lock(passive, init=0), Lock(passive, init=1)
        flow = Flow(Tile(col, 0), passive, name=f"activation_m16_{col}")
        flows.append(flow)
        receive = Bd(src, acquires=[Acquire(credit)], releases=[Release(ready)])
        dmas.append(TileDma(passive, [DmaChannel(DMAChannelDir.S2MM, flow.endpoint(passive), [receive])]))
        workers.append(Worker(core, [src, ready, credit, distributed_weight.cons(), outputs[col].prod(),
                                     Buffer(activated_pair, name=f"scratch_m16_{col}", tile=passive),
                                     Buffer(activation_pair, name=f"hidden_m16_{col}", tile=active),
                                     Buffer(type=position), Buffer(type=position),
                                     reset, advance, up, quantize, down], tile=active))

    def taps(chunk, col):
        return TensorAccessPattern((waves * cores, chunk), col * chunk,
                                   [1, 1, waves, chunk], [0, 0, cores * chunk, 1])

    def transfer(src, w, output, weight, *handles):
        for col, sink in enumerate(handles):
            sink.drain(output, taps(pair * M_TILE * WIDTH, col), wait=True)
            flows[col].fill(src, tap=taps(pair * ACTIV_STRIDE, col))
        num_bytes = WEIGHT_BYTES * weight_repetitions
        weight.fill(w, TensorAccessPattern((1, num_bytes), 0,
                                          [1, 1, waves, num_bytes], [0, 0, 0, 1]))

    runtime = Runtime(transfer, [
        np.ndarray[(tokens // M_TILE * ACTIV_STRIDE,), nt],
        np.ndarray[(WEIGHT_BYTES * weight_repetitions,), nt],
        np.ndarray[(tokens * WIDTH,), ft],
        source_weight.prod(tile=Tile(0, 0)),
        *[fifo.cons(tile=Tile(col, 0)) for col, fifo in enumerate(outputs)],
    ])
    for flow in flows:
        runtime.add_flow(flow)
    for dma in dmas:
        runtime.add_tile_dma(dma)
    return Program(NPU2(), runtime, workers=workers).resolve_program()


def read_capture(path):
    with path.open("rb") as stream:
        width, tokens, a, b = np.fromfile(stream, dtype="<i4", count=4)
        payload = np.fromfile(stream, dtype="<f4")
    if width != WIDTH or (a, b) != (1, 1) or payload.size != width * tokens or not np.isfinite(payload).all():
        raise ValueError(f"{path}: invalid Olala capture")
    return payload.reshape(tokens, width)


def read_weights(path, layer):
    tensors = {tensor.name: tensor for tensor in GGUFReader(path).tensors}
    for role in ("up", "down"):
        tensor = tensors[f"blk.{layer}.ffn_{role}_shexp.weight"]
        if tensor.tensor_type != GGMLQuantizationType.BF16 or tuple(tensor.shape) != (WIDTH, WIDTH):
            raise ValueError(f"{tensor.name}: unexpected Olala weight")
        yield tensor.data.view(bfloat16).astype(np.float32).reshape(WIDTH, WIDTH)


def quantize_rows(data):
    scale = np.max(np.abs(data), axis=1) / np.float32(127)
    scale[scale == 0] = 1
    return np.rint(data / scale[:, None]).clip(-127, 127).astype(np.int8), scale.astype("<f4")


def pack(data, scales, left):
    if left:
        panels = data.reshape(-1, M_TILE, WIDTH // K_GROUP, K_GROUP // N_TILE, N_TILE)
        panels = panels.transpose(0, 2, 3, 1, 4)
    else:
        panels = data.reshape(-1, N_TILE, WIDTH // N_TILE, N_TILE).transpose(0, 2, 3, 1)
    records = np.zeros((len(panels), ACTIV_STRIDE if left else STRIDE), dtype=np.int8)
    records[:, :PAYLOAD] = panels.reshape(len(panels), PAYLOAD)
    records[:, PAYLOAD:PAYLOAD + 32] = scales.reshape(-1, 8).copy().view(np.int8)
    return records.ravel()


def oracle(a8, sa, up8, su, down8, sd):
    acc = a8.astype(np.float64) @ up8.astype(np.float64).T
    up = (acc.astype(np.float32) * su) * sa[:, None]
    hidden = np.maximum(0, up).astype(np.float32) ** 2
    groups = hidden.reshape(len(a8), WIDTH // K_GROUP, K_GROUP)
    peak = np.max(groups, axis=2)
    exponent = np.frexp(peak)[1] - 7
    scales = np.ldexp(np.ones_like(peak), exponent)
    scales = np.where(peak > 127 * scales, scales * 2, scales)
    scales = np.where(peak == 0, np.float32(1), scales)
    raw_codes = np.rint(groups / scales[..., None])
    saturation = int(np.count_nonzero(raw_codes > 127))
    h8 = np.clip(raw_codes, 0, 127).astype(np.int8)
    down = np.zeros((len(a8), WIDTH), dtype=np.float32)
    for group in range(WIDTH // K_GROUP):
        start = group * K_GROUP
        product = h8[:, group, :].astype(np.float64) @ down8[:, start:start + K_GROUP].astype(np.float64).T
        down += product.astype(np.float32) * scales[:, group, None]
    return down * sd, saturation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--cores", type=int, default=8, choices=(1, 2, 4, 8))
    parser.add_argument("--calls", type=int, default=30)
    parser.add_argument("--compile-only", action="store_true")
    comparisons = parser.add_mutually_exclusive_group()
    comparisons.add_argument("--compare-ddr", action="store_true")
    comparisons.add_argument("--compare-reuse-m16", action="store_true",
                             help="compare M16 local reuse with two externally supplied B copies")
    comparisons.add_argument("--compare-m16-down", choices=("cached",),
                             help="compare resident M16 DOWN schedules at the same weight reuse")
    args = parser.parse_args()
    m16 = args.compare_reuse_m16 or args.compare_m16_down is not None
    if args.tokens < 1 or args.tokens % (M_TILE * args.cores) or args.calls < 1:
        parser.error("tokens must be divisible by 8 × cores and calls must be positive")
    if m16 and (args.cores != 8 or args.tokens != 128):
        parser.error("the paired M16 experiment uses 128 real Olala tokens and eight cores")
    x = read_capture(args.capture)
    if len(x) < args.tokens:
        parser.error("capture has fewer real tokens than requested")
    x = x[:args.tokens]
    up, down = read_weights(args.model, args.layer)
    a8, sa = quantize_rows(x)
    up8, su = quantize_rows(up)
    down8, sd = quantize_rows(down)
    ap = pack(a8, sa, left=True)
    bp = np.concatenate((pack(up8, su, left=False), pack(down8, sd, left=False)))
    paired = args.compare_ddr or m16
    variants = (False, True) if paired else (False,)
    artifacts = {}
    for control in variants:
        if m16:
            schedule = args.compare_m16_down if control and args.compare_m16_down else "baseline"
            specialization = shared_m16.specialize(tokens=args.tokens,
                                                    replay_weights=args.compare_reuse_m16 and control,
                                                    down_schedule=schedule)
        else:
            specialization = shared.specialize(tokens=args.tokens, cores=args.cores, ddr=control)
        image, txn = specialization.compile()
        artifacts[control] = {"image": str(image), "txn": str(txn), "image_sha256": sha256(image.read_bytes()).hexdigest(),
                          "txn_sha256": sha256(txn.read_bytes()).hexdigest()}
    if args.compile_only:
        print(json.dumps(artifacts))
        return
    a = iron.tensor(ap, device="npu")
    b = iron.tensor(bp, device="npu")
    repeated = (iron.tensor(np.repeat(bp.reshape(-1, STRIDE), 2, axis=0).ravel(), device="npu")
                if args.compare_reuse_m16 else b)
    ctx = HRXContext.get()
    with ExitStack() as stack:
        handles = {}
        buffers = {}
        samples = {control: [] for control in variants}
        checksum = {}
        for control, artifact in artifacts.items():
            image, txn = Path(artifact["image"]), Path(artifact["txn"])
            executable = ctx.create_executable(image.read_bytes(), txn.read_bytes(), "MLIR_AIE")
            stack.callback(ctx.release_executable, executable)
            ordinal = ctx.lookup_export(executable, "MLIR_AIE")
            output = iron.zeros((args.tokens * WIDTH,), dtype=np.float32, device="npu")
            tensors = [a, repeated if control else b, output]
            if args.compare_ddr and control:
                tensors.append(iron.zeros(ap.shape, dtype=np.int8, device="npu"))
            binding = tuple((tensor.buffer_object(), 0, tensor.nbytes_alloc()) for tensor in tensors)
            for view in binding:
                ctx.flush_range(*view)
            buffers[control] = tensors
            handles[control] = (executable, ordinal, binding)

        def dispatch(control):
            executable, ordinal, binding = handles[control]
            start = perf_counter_ns()
            ctx.flush_range(*binding[0])
            submitted = perf_counter_ns()
            ctx.dispatch(executable, ordinal, binding)
            ctx.synchronize()
            finished = perf_counter_ns()
            ctx.invalidate_range(*binding[2])
            complete = perf_counter_ns()
            return (submitted - start, finished - submitted, complete - finished, complete - start)

        order = (False, True, True, False) if paired else (False,)
        for control in order:
            for _ in range(3):
                dispatch(control)
            samples[control].append([dispatch(control) for _ in range(args.calls)])
            digest = sha256(buffers[control][2].data.tobytes()).hexdigest()
            if control in checksum and checksum[control] != digest:
                raise RuntimeError("shared expert output changed between ABBA blocks")
            checksum[control] = digest
        local = buffers[False][2].data
        if paired:
            np.testing.assert_array_equal(local.view(np.uint32), buffers[True][2].data.view(np.uint32))
        local_rows = M_TILE * 2 if m16 else M_TILE
        observed = local.reshape(-1, PANELS, local_rows, N_TILE).transpose(0, 2, 1, 3).reshape(args.tokens, WIDTH)
    quantized, saturation = oracle(a8, sa, up8, su, down8, sd)
    fp32 = np.maximum(0, x @ up.T) ** 2 @ down.T
    if not np.all(np.isfinite(observed)):
        raise RuntimeError("shared expert output contains nonfinite values")
    against_int8 = float(np.linalg.norm(observed - quantized) / np.linalg.norm(quantized))
    if against_int8 > 4e-4:
        raise RuntimeError(f"AIE vs INT8 oracle relative L2 {against_int8:.6g}")
    work = 4 * args.tokens * WIDTH * WIDTH
    intermediate_bytes = args.tokens // M_TILE * ACTIV_STRIDE
    fields = ("publish_a", "hrx", "invalidate_c", "cpu_readable")

    def summarize(block):
        return {key: median(series) / 1000 for key, series in zip(fields, zip(*block, strict=True), strict=True)}

    for control, blocks in samples.items():
        times = summarize([call for block in blocks for call in block])
        if args.compare_m16_down:
            mode = "m16_" + (args.compare_m16_down if control else "reused")
        elif args.compare_reuse_m16:
            mode = "m16_replayed" if control else "m16_reused"
        else:
            mode = "m8_ddr" if control else "m8_local"
        waves = args.tokens // (args.cores * local_rows)
        b_bytes = WEIGHT_BYTES * waves * (2 if args.compare_reuse_m16 and control else 1)
        print(json.dumps(dict(**artifacts[control], mode=mode, tokens=args.tokens, cores=args.cores,
                              group=K_GROUP, layer=args.layer,
                              calls=sum(map(len, blocks)), capture=str(args.capture), median_us=times,
                              blocks_us=[summarize(block) for block in blocks],
                              useful_tops={key: work / times[key] / 1e6 for key in ("hrx", "cpu_readable")},
                              quantized_l2=against_int8,
                              fp32_l2=float(np.linalg.norm(observed - fp32) / np.linalg.norm(fp32)),
                              oracle_hidden_saturation=saturation,
                              output_sha256=sha256(observed.tobytes()).hexdigest(),
                              local_matches_segmented=args.compare_ddr,
                              outputs_pair_bit_exact=paired, logical_weight_ddr_bytes=b_bytes,
                              logical_weight_ingress_bytes=args.cores * b_bytes,
                              logical_intermediate_ddr_bytes=2 * intermediate_bytes if args.compare_ddr and control else 0)))


if __name__ == "__main__":
    main()
