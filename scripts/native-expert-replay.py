"""Replay Olala's six routed BF16 experts with direct HRX weight bindings."""

import argparse
import ctypes
from hashlib import file_digest, sha256
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from aie.utils.hostruntime.hrxruntime.context import HRXContext
from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
from gguf import GGMLQuantizationType, GGUFReader, dequantize
from ml_dtypes import bfloat16
import numpy as np


COUNT, LATENT, HIDDEN, PAYLOAD = 6, 384, 768, 3072
RECORD_WORDS = PAYLOAD + 32
UP_RECORDS = HIDDEN // (PAYLOAD // LATENT)
DOWN_ROWS = PAYLOAD // HIDDEN
DOWN_RECORDS = LATENT // DOWN_ROWS
EXPERT_WORDS = (UP_RECORDS + DOWN_RECORDS) * RECORD_WORDS
EXPERT_BYTES = EXPERT_WORDS * 2
ROOT = Path(__file__).resolve().parents[1]


@iron.jit
def native_experts(src: In, w0: In, w1: In, w2: In, w3: In, w4: In, w5: In,
                   dst: Out, *, count: CompileTime[int] = COUNT):
    """Keep the original expert kernel and expose an independent weight BO slice per lane."""
    x_type = np.ndarray[(LATENT,), np.dtype[bfloat16]]
    w_type = np.ndarray[(RECORD_WORDS,), np.dtype[bfloat16]]
    h_type = np.ndarray[(HIDDEN,), np.dtype[bfloat16]]
    y_type = np.ndarray[(DOWN_ROWS,), np.dtype[np.float32]]
    inputs = [ObjectFifo(x_type, name=f"x_{i}", depth=1) for i in range(count)]
    weights = [ObjectFifo(w_type, name=f"w_{i}", depth=2) for i in range(count)]
    outputs = [ObjectFifo(y_type, name=f"y_{i}", depth=2) for i in range(count)]
    function = ExternalFunction(
        "expert_ffn", source_file=str(ROOT / "src/expert_ffn.cc"),
        arg_types=[x_type, w_type, h_type, y_type],
        compile_flags=["-O3", f"-DLATENT={LATENT}", f"-DHIDDEN={HIDDEN}", f"-DPAYLOAD={PAYLOAD}"],
    )

    def core(src, w, dst, hidden, scratch, kernel):
        x = src.acquire(1)
        for _ in range_(UP_RECORDS):
            kernel(x, w.acquire(1), hidden, scratch)
            w.release(1)
        for _ in range_(DOWN_RECORDS):
            kernel(x, w.acquire(1), hidden, dst.acquire(1))
            w.release(1)
            dst.release(1)
        src.release(1)

    workers = [
        Worker(core, fn_args=[inputs[i].cons(), weights[i].cons(), outputs[i].prod(),
                               Buffer(type=h_type), Buffer(type=y_type), function], tile=Tile(i, 2))
        for i in range(count)
    ]

    def lane_slice(lane):
        return TensorAccessPattern((count, LATENT), lane * LATENT, [1, 1, 1, LATENT], [0, 0, 0, 1])

    def transfer(src, w0, w1, w2, w3, w4, w5, dst, *handles):
        for i, data in enumerate((w0, w1, w2, w3, w4, w5)):
            handles[i].fill(src, lane_slice(i))
            handles[count + i].fill(data)
        for i in range(count):
            handles[2 * count + i].drain(dst, lane_slice(i), wait=True)

    input_type = np.ndarray[(count * LATENT,), np.dtype[bfloat16]]
    weights_type = np.ndarray[(EXPERT_WORDS,), np.dtype[bfloat16]]
    output_type = np.ndarray[(count * LATENT,), np.dtype[np.float32]]
    runtime = Runtime(
        transfer, [input_type, *([weights_type] * count), output_type]
        + [fifo.prod(tile=Tile(i, 0)) for i, fifo in enumerate(inputs)]
        + [fifo.prod(tile=Tile(i, 0)) for i, fifo in enumerate(weights)]
        + [fifo.cons(tile=Tile(i, 0)) for i, fifo in enumerate(outputs)],
    )
    return Program(NPU2(), runtime, workers=workers).resolve_program()


def read_capture(path, width):
    with path.open("rb") as stream:
        shape = tuple(np.fromfile(stream, dtype="<i4", count=4))
        values = np.fromfile(stream, dtype="<f4")
    if len(shape) != 4 or shape[0] != width or shape[2:] != (1, 1) or values.size != width * shape[1]:
        raise ValueError(f"{path}: invalid capture shape {shape}")
    return values.reshape(shape[1], width)


def digest_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def open_bundle(path):
    manifest = json.loads(path.read_text())
    expected = {"format": "olala-native-expert-v1", "latent": LATENT, "hidden": HIDDEN,
                "expert_bytes": EXPERT_BYTES, "experts": 256, "payload_words": PAYLOAD}
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"unrecognized {key}: {manifest.get(key)!r}")
    weight_path = path.parent / manifest["weights_file"]
    if weight_path.stat().st_size != manifest["experts"] * EXPERT_BYTES:
        raise ValueError("unexpected weight file length")
    if digest_file(weight_path) != manifest["weights_sha256"]:
        raise ValueError("weight file checksum mismatch")
    packed = np.memmap(weight_path, mode="r", dtype="<u2", shape=(manifest["experts"], EXPERT_WORDS))
    records = packed.reshape(manifest["experts"], UP_RECORDS + DOWN_RECORDS, RECORD_WORDS)
    for begin, end, rows, stage in ((0, UP_RECORDS, PAYLOAD // LATENT, 0),
                                     (UP_RECORDS, UP_RECORDS + DOWN_RECORDS, DOWN_ROWS, 1)):
        if np.any(records[:, begin:end, 0] != np.arange(end - begin) * rows):
            raise ValueError("invalid row in native weight records")
        if np.any(records[:, begin:end, 1] != stage):
            raise ValueError("invalid stage in native weight records")
    return manifest, packed


def captured_routes(model, capture, manifest):
    layer = manifest["layer"]
    gguf = GGUFReader(model)
    name = f"blk.{layer}.ffn_latent_down.weight"
    tensor = next(t for t in gguf.tensors if t.name == name)
    weights = dequantize(tensor.data, tensor.tensor_type)
    post_mixer = read_capture(capture / f"post_mixer_{layer:02d}.bin", weights.shape[1])
    raw_ids = read_capture(capture / f"moe_topk_blk{layer:02d}.bin", COUNT)
    if not np.all(np.isfinite(raw_ids)) or not np.all(raw_ids == raw_ids.astype(np.int32)):
        raise ValueError("noninteger route ID")
    ids = raw_ids.astype(np.int32)
    if ids.shape[0] != post_mixer.shape[0] or np.any(ids < 0) or np.any(ids >= manifest["experts"]):
        raise ValueError("capture shapes or route IDs disagree with the weight bundle")
    if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
        raise ValueError("capture contains duplicate routes within a token")
    return (post_mixer @ weights.T).astype(bfloat16), ids


def scalar_reference(packed, ids, activation):
    records = packed[ids].reshape(COUNT, UP_RECORDS + DOWN_RECORDS, RECORD_WORDS)
    up = records[:, :UP_RECORDS, 32:].reshape(COUNT, HIDDEN, LATENT).view(bfloat16).astype(np.float32)
    down = records[:, UP_RECORDS:, 32:].reshape(COUNT, LATENT, HIDDEN).view(bfloat16).astype(np.float32)
    latent = activation.astype(np.float32)
    projected = (up @ latent).astype(bfloat16).astype(np.float32)
    hidden = np.square(np.maximum(projected, 0)).astype(bfloat16).astype(np.float32)
    return (down @ hidden[..., None])[..., 0].astype(bfloat16).astype(np.float32)


def cpu_reference(library_path, model, layer):
    """Use the existing batched GGML BF16 dot harness for both expert projections."""
    library = ctypes.CDLL(str(library_path.resolve()))
    dot = library.dense_down
    pointer = ctypes.c_void_p
    dot.argtypes = [pointer, pointer, pointer, pointer, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    dot.restype = None
    tensors = {t.name: t for t in GGUFReader(model).tensors}
    up, down = [tensors[f"blk.{layer}.ffn_{direction}_exps.weight"] for direction in ("up", "down")]
    if any(t.tensor_type != GGMLQuantizationType.BF16 for t in (up, down)):
        raise ValueError("the CPU comparison requires original BF16 expert weights")
    expanded = np.empty((COUNT, LATENT), dtype=bfloat16)
    hidden = np.empty((COUNT, HIDDEN), dtype=np.float32)
    product = np.empty((COUNT, LATENT), dtype=np.float32)

    def run(activation, ids):
        expanded[:] = activation
        dot(up.data.ctypes.data, expanded.ctypes.data, ids.ctypes.data, hidden.ctypes.data, COUNT, LATENT, HIDDEN)
        activated = hidden.astype(bfloat16).astype(np.float32)
        np.maximum(activated, 0, out=activated)
        np.square(activated, out=activated)
        squared = activated.astype(bfloat16)
        dot(down.data.ctypes.data, squared.ctypes.data, ids.ctypes.data, product.ctypes.data, COUNT, HIDDEN, LATENT)
        return product.astype(bfloat16).astype(np.float32)

    return run


def benchmark(image, instructions, manifest, packed, activations, ids, passes, cpu=None):
    context = HRXContext.get()
    executable = context.create_executable(image, instructions, "MLIR_AIE")
    ordinal = context.lookup_export(executable, "MLIR_AIE")
    try:
        resident = HRXTensor(np.asarray(packed))
        staging = HRXTensor((COUNT, EXPERT_WORDS), dtype=np.uint16)
        inputs = HRXTensor((COUNT * LATENT,), dtype=bfloat16)
        output = HRXTensor((COUNT * LATENT,), dtype=np.float32)
        x = (inputs.buffer_object(), 0, inputs.nbytes_alloc())
        y = (output.buffer_object(), 0, output.nbytes_alloc())
        staging_bindings = [(staging.buffer_object(), lane * EXPERT_BYTES, EXPERT_BYTES)
                            for lane in range(COUNT)]

        def replay(mode, activation, expert_ids):
            start = perf_counter_ns()
            inputs.data.reshape(COUNT, LATENT)[:] = activation
            context.flush_range(*x)
            ready = perf_counter_ns()
            if mode == "staged":
                np.take(packed, expert_ids, axis=0, out=staging.data, mode="clip")
                context.flush_range(staging.buffer_object(), 0, staging.nbytes_alloc())
                bindings = staging_bindings
            else:
                bindings = [(resident.buffer_object(), int(expert) * EXPERT_BYTES, EXPERT_BYTES)
                            for expert in expert_ids]
            weight_ready = perf_counter_ns()
            context.dispatch(executable, ordinal, [x, *bindings, y])
            context.synchronize()
            done = perf_counter_ns()
            output._sync_from_device()
            end = perf_counter_ns()
            durations = (end - start, ready - start, weight_ready - ready, done - weight_ready, end - done)
            return output.data.reshape(COUNT, LATENT).copy(), np.asarray(durations) / 1000

        reference = []
        l2 = []
        l2_cpu = []
        cpu_samples = []
        for activation, expert_ids in zip(activations, ids):
            expected = scalar_reference(packed, expert_ids, activation)
            staged, _ = replay("staged", activation, expert_ids)
            direct, _ = replay("direct", activation, expert_ids)
            np.testing.assert_array_equal(direct.view(np.uint32), staged.view(np.uint32))
            error = float(np.linalg.norm(direct - expected) / max(float(np.linalg.norm(expected)), 1e-12))
            if not np.isfinite(error) or error >= 0.02:
                raise RuntimeError(f"device and CPU numerical reference disagree: {error:g}")
            reference.append(direct.view(np.uint32))
            l2.append(error)
            if cpu:
                first = cpu(activation, expert_ids)
                error = float(np.linalg.norm(direct - first) / max(float(np.linalg.norm(first)), 1e-12))
                if not np.isfinite(error) or error >= 0.02:
                    raise RuntimeError(f"device and GGML BF16 reference disagree: {error:g}")
                l2_cpu.append(error)

        samples = {"staged": [], "direct": []}
        modes = ("staged", "direct", "direct", "staged")
        for _ in range(passes):
            for mode in modes:
                for activation, expert_ids, expected in zip(activations, ids, reference):
                    observed, duration = replay(mode, activation, expert_ids)
                    np.testing.assert_array_equal(observed.view(np.uint32), expected)
                    samples[mode].append(duration)
            if cpu:
                for activation, expert_ids in zip(activations, ids):
                    start = perf_counter_ns()
                    cpu(activation, expert_ids)
                    cpu_samples.append((perf_counter_ns() - start) / 1000)
    finally:
        context.release_executable(executable)

    phase_names = ("total", "activation", "weights", "submit_wait", "output_sync")
    return {
        "image_sha256": sha256(image).hexdigest(),
        "instructions_sha256": sha256(instructions).hexdigest(),
        "weights_sha256": manifest["weights_sha256"],
        "layer": manifest["layer"],
        "captured_tokens": len(ids),
        "route_ids": ids.tolist(),
        "weights_dma_logical_bytes_per_dispatch": COUNT * EXPERT_BYTES,
        "staged_host_copy_bytes_per_dispatch": COUNT * EXPERT_BYTES,
        "weight_archive_bytes": packed.nbytes,
        "validated_exact_against_staged": True,
        "max_relative_l2_vs_numpy_bf16": max(l2),
        "phases_us": {
            mode: {phase: {"median": median(values), "p95": quantiles(values, n=20)[18]}
                   for phase, values in zip(phase_names, np.asarray(rows).T)}
            for mode, rows in samples.items()
        },
        "dispatches_per_mode": {mode: len(rows) + len(ids) for mode, rows in samples.items()},
        **({"cpu_bf16_ggml_dot": {"median_us": median(cpu_samples), "p95_us": quantiles(cpu_samples, n=20)[18],
                                 "max_relative_l2": max(l2_cpu), "trials": len(cpu_samples)}} if cpu else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--cpu-library", type=Path, help="existing bench.so from moe-sparse-down")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=12)
    args = parser.parse_args()
    if not args.compile_only and (None in (args.manifest, args.model, args.capture)
                                  or args.passes < 1 or args.tokens < 2):
        parser.error("replay needs --model, --manifest, --capture, --passes >= 1 and --tokens >= 2")
    with iron.set_current_device(NPU2()):
        xclbin, txn = native_experts.specialize(count=COUNT).compile()
    if args.compile_only:
        print(json.dumps({"image": str(xclbin), "instructions": str(txn)}, indent=2))
        return
    manifest, packed = open_bundle(args.manifest)
    if digest_file(args.model) != manifest["source_sha256"]:
        raise ValueError("GGUF checksum differs from the native archive source")
    activations, ids = captured_routes(args.model, args.capture, manifest)
    if args.tokens > len(ids):
        parser.error("requested tokens exceed capture")
    selected = np.linspace(0, len(ids) - 1, args.tokens, dtype=np.intp)
    cpu = cpu_reference(args.cpu_library, args.model, manifest["layer"]) if args.cpu_library else None
    result = benchmark(Path(xclbin).read_bytes(), Path(txn).read_bytes(), manifest, packed,
                       activations[selected], ids[selected], args.passes, cpu)
    result["source_sha256"] = manifest["source_sha256"]
    result["capture_sha256"] = {
        name: digest_file(args.capture / name)
        for name in (f"post_mixer_{manifest['layer']:02d}.bin", f"moe_topk_blk{manifest['layer']:02d}.bin")
    }
    result["distinct_route_lists"] = len(np.unique(ids[selected], axis=0))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
