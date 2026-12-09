"""Compare read-side INT16 scaling against a complete BF16 Wi intermediate on Olala."""

import argparse
from contextlib import ExitStack
from ctypes import CDLL, c_float, c_int, c_void_p, memmove
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median
from time import perf_counter_ns

from gguf import GGMLQuantizationType, GGUFReader
from ml_dtypes import bfloat16
import numpy as np


TOKENS, K, N, HEADS, RANK, WIDTH = 512, 1536, 7680, 48, 4, 64


def address(array):
    return array.ctypes.data


def symbol(library, name, args):
    function = getattr(CDLL(str(library.resolve())), name)
    function.argtypes = args
    function.restype = c_int
    return function


def artifact(definition, key, bundle):
    # The measured images and immutable transaction snapshots are preferred.
    original = Path(definition[key])
    saved = bundle / "artifacts" / str(definition["output_bits"]) / original.name
    path = saved if saved.is_file() else original
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != definition[key + "_sha256"]:
        raise ValueError(f"{path}: artifact differs from the validated reference")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--olala-weights", type=Path, required=True)
    parser.add_argument("--olala-capture", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="directory of the validated INT16 ABBA")
    parser.add_argument("--unpack-library", type=Path, required=True)
    parser.add_argument("--fused-library", type=Path, required=True)
    parser.add_argument("--phase-library", type=Path, required=True)
    parser.add_argument("--phase-cpus", type=int, nargs="+", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--calls", type=int, default=12)
    parser.add_argument("--tiled", action="store_true", help="pair local M8 INT16 scratch with the materialized control")
    args = parser.parse_args()
    if not 1 <= args.threads <= 6 or args.calls < 1:
        parser.error("use 1–6 CPU threads and at least one measured call per block")

    from aie.iron import tensor
    from aie.utils.hostruntime.hrxruntime.context import HRXContext

    scripts = Path(__file__).parent
    old = run_path(str(scripts / "mamba-int8-projection.py"))
    phase = run_path(str(scripts / "mamba-phase-selective.py"))
    a, _, sa, sb, packed_b = old["load_olala_operands"](args, TOKENS, K, N, 8)
    packed_a = old["pack"](a, sa, True, 128, 64).reshape(2, 4, -1).transpose(1, 0, 2)
    activations = np.fromfile(args.olala_capture, dtype="<f4", offset=16).reshape(TOKENS, K)
    gguf = GGUFReader(args.model)
    entries = {item.name: item for item in gguf.tensors}
    eps = next(float(field.contents()) for key, field in gguf.fields.items()
               if key.endswith("attention.layer_norm_rms_epsilon"))

    def weights(name, shape, dtype=np.float32):
        item = entries[f"blk.0.{name}"]
        if item.tensor_type not in (GGMLQuantizationType.BF16, GGMLQuantizationType.F32):
            raise ValueError(f"{item.name}: expected BF16 or F32")
        native = bfloat16 if item.tensor_type == GGMLQuantizationType.BF16 else np.float32
        return np.ascontiguousarray(item.data.view(native).reshape(shape), dtype=dtype)

    mx, mz, mo = [weights(f"ssm_mimo_{kind}", (HEADS, RANK, WIDTH)) for kind in "xzo"]
    norm = np.stack([weights(f"ssm_{kind}_norm.weight", (128,)) for kind in "bc"])
    dt = weights("ssm_dt_bias", (HEADS,))
    static = weights("ssm_in.weight", (6288, K), bfloat16)
    dynamic = weights("ssm_in_dyn.weight", (1056, K), bfloat16)
    selective_weights = np.concatenate((dynamic[-32:], static[phase["DT_COLUMNS"]])).view(np.uint16)
    selected = np.empty((TOKENS, 80), dtype=np.float32)
    sb_shifted = np.ascontiguousarray(sb * np.float32(256))
    sa = np.ascontiguousarray(sa)
    sb = np.ascontiguousarray(sb)

    unpack = symbol(args.unpack_library, "olala_int8_consumer_unpack", [c_void_p] * 4 + [c_int] * 3)
    consume = symbol(args.fused_library, "olala_int16_consume_wi",
                     [c_void_p] * 7 + [c_float] + [c_void_p] * 6 + [c_int] * 3)
    canonical = np.empty((TOKENS, N), dtype=np.uint16)
    value = np.empty((TOKENS, HEADS, RANK, WIDTH), dtype=np.uint16)
    gate = np.empty_like(value)
    bc = np.empty((TOKENS, 8, 128), dtype=np.float32)
    phase_inputs = np.empty((TOKENS, 32 + 4 * HEADS), dtype=np.float32)
    output = (value, gate, bc, phase_inputs)
    suffix = (address(sa), address(sb_shifted), address(mx), address(mz), address(mo), address(norm), eps,
              address(dt), address(selected), *(address(out) for out in output), 1, args.threads)

    definitions = {d["output_bits"]: d for d in map(json.loads, (args.reference / "tile.json").read_text().splitlines())}
    assert definitions[16]["shift"] == 8
    if definitions[16]["txn_sha256"] != definitions[0]["txn_sha256"]:
        raise ValueError("the reference legs must have identical transactions")
    ctx = HRXContext.get()
    left = tensor(np.ascontiguousarray(packed_a).ravel(), device="npu")
    right = tensor(np.ascontiguousarray(packed_b).ravel(), device="npu")
    snapshot = {}
    blocks = []

    with ExitStack() as stack:
        correct = stack.enter_context(phase["Projection"](args.phase_library, selective_weights, args.phase_cpus))
        handles = {}
        for bits in ((16,) if args.tiled else (0, 16)):
            definition = definitions[bits]
            image = artifact(definition, "image", args.reference)
            instructions = artifact(definition, "txn", args.reference)
            handle = ctx.create_executable(image, instructions, "MLIR_AIE")
            stack.callback(ctx.release_executable, handle)
            ordinal = ctx.lookup_export(handle, "MLIR_AIE")
            c = tensor(np.zeros(TOKENS * N, dtype=np.int16), device="npu")
            binding = [(item.buffer_object(), 0, item.nbytes_alloc()) for item in (left, right, c)]
            for entry in binding:
                ctx.flush_range(*entry)
            handles[bits] = (handle, ordinal, binding, c)

        a_base, a_step = address(activations), 128 * K * activations.itemsize
        p_base, p_step = address(selected), 128 * 80 * selected.itemsize
        cpu_args = {bits: (handle, ordinal, binding, address(c.data))
                    for bits, (handle, ordinal, binding, c) in handles.items()}

        def dispatch(mode):
            bits = 0 if mode == "bf16" else 16
            decoding = {"bf16": 0, "materialized_int16": 0, "fused_int16": 1, "tiled_int16": 2}[mode]
            executable, ordinal, binding, packed = cpu_args[bits]
            start = perf_counter_ns()
            ctx.flush_range(*binding[0])
            published = perf_counter_ns()
            ctx.dispatch(executable, ordinal, binding)
            ctx.synchronize()
            finished = perf_counter_ns()
            ctx.invalidate_range(*binding[-1])
            visible = perf_counter_ns()
            for window in range(4):
                correct.run(a_base + window * a_step)
                memmove(p_base + window * p_step, correct.result_address, p_step)
            corrected = perf_counter_ns()
            if not decoding and unpack(packed, address(sa), address(sb), address(canonical), bits, 8 if bits else 0, 1):
                raise RuntimeError("failed to reconstruct the reference Wi tensor")
            prepared = perf_counter_ns()
            if consume(packed if decoding else address(canonical), *suffix, decoding):
                raise RuntimeError("failed to consume Wi")
            complete = perf_counter_ns()
            return dict(publish=published - start, hrx=finished - published, invalidate=visible - finished,
                        fp32_correction=corrected - visible, unpack_bf16=prepared - corrected,
                        consume=complete - prepared, total=complete - start)

        if args.tiled:
            order = ["materialized_int16", "tiled_int16", "tiled_int16", "materialized_int16"] * 2
        else:
            order = ["bf16", "materialized_int16", "fused_int16", "fused_int16", "materialized_int16", "bf16",
                     "bf16", "fused_int16", "materialized_int16", "materialized_int16", "fused_int16", "bf16"]
        for mode in order:
            dispatch(mode)
            samples = [dispatch(mode) for _ in range(args.calls)]
            blocks.append(dict(mode=mode, calls=args.calls, medians_us={
                key: median(row[key] for row in samples) / 1000 for key in samples[0]
            }))
            bits = 0 if mode == "bf16" else 16
            c = handles[bits][3]
            if sha256(c.data.tobytes()).hexdigest() != definitions[bits]["packed_sha256"]:
                raise RuntimeError(f"{mode}: packed output differs from the validated projection")
            hashes = [sha256(out.tobytes()).hexdigest() for out in output]
            before = snapshot.get(mode)
            if before is None:
                snapshot[mode] = (tuple(out.copy() for out in output), hashes)
            elif hashes != before[1]:
                raise RuntimeError(f"{mode}: consumer output changed between blocks")

    candidate = "tiled_int16" if args.tiled else "fused_int16"
    for fused, staged in zip(snapshot[candidate][0], snapshot["materialized_int16"][0], strict=True):
        np.testing.assert_array_equal(fused, staged)

    def relative(actual, reference):
        dtype = np.float32
        if actual.dtype == np.uint16:
            actual = actual.view(bfloat16)
            reference = reference.view(bfloat16)
        actual, reference = actual.astype(dtype), reference.astype(dtype)
        return float(np.linalg.norm(actual - reference) / np.linalg.norm(reference))

    names = ("V", "gate", "RMS_BC", "corrected_angles_and_coefficients")
    errors = {}
    if "bf16" in snapshot:
        errors = {name: relative(y, x) for name, y, x in
                  zip(names, snapshot[candidate][0], snapshot["bf16"][0], strict=True)}
        phase_bf16, phase_i16 = (snapshot[mode][0][-1] for mode in ("bf16", candidate))
        np.testing.assert_array_equal(phase_bf16[:, :32], phase_i16[:, :32])
        np.testing.assert_array_equal(phase_bf16[:, 32::4], phase_i16[:, 32::4])
    print(json.dumps(dict(shape=[TOKENS, K, N], tiles=32, joins=1, threads=args.threads,
                          c_bytes=TOKENS * N * 2, produced_consumer_bytes=[out.nbytes for out in output],
                          thread_scratch_int16_bytes=8 * N * 2 if args.tiled else 0,
                          same_int16_consumers_bits=True, relative_l2_vs_bf16=errors,
                          fp32_sensitive_outputs=80, a_production_timed=False,
                          recurrence_timed=False, saturations=0, blocks=blocks), indent=2))


if __name__ == "__main__":
    main()
