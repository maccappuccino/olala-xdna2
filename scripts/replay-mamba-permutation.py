"""Reorder layer 0 FastFlowLM panels and check the permutation on Krackan."""

import argparse
from contextlib import ExitStack
import ctypes
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median
import struct
from time import perf_counter_ns

K, N, M = 1536, 7680, 128
BAND, GROUP = 64, 9
BAND_BYTES = K * BAND // 8 * GROUP
LENGTH = N // BAND * BAND_BYTES
BC_START = 6288


def consumer_order():
    # Visit each physical column twice. Column 2*r carries B_r and 2*r+1 C_r.
    vectors = [BC_START + (direction * 4 + rank) * 128
               for rank in range(4) for direction in range(2)]
    bc = [base + half + lane
          for half in (0, BAND) for base in vectors for lane in range(BAND)]
    return bc + list(range(BC_START)) + list(range(BC_START + 1024, N))


def permute_weights(source, columns):
    if len(source) != LENGTH or sorted(columns) != list(range(N)):
        raise ValueError("invalid EBS8 payload or permutation")
    packed = bytearray(LENGTH)
    # Each K8 group carries its own exponent. Move the nine bytes together.
    for out_band in range(N // BAND):
        for out_lane in range(BAND):
            src_band, src_lane = divmod(columns[out_band * BAND + out_lane], BAND)
            for k_tile in range(3):
                for k_slice in range(4):
                    block = (k_tile * 4 + k_slice) * (BAND_BYTES // 12)
                    out = out_band * BAND_BYTES + block + ((out_lane // 8) * 128 + out_lane % 8) * GROUP
                    src = src_band * BAND_BYTES + block + ((src_lane // 8) * 128 + src_lane % 8) * GROUP
                    for k_block in range(16):
                        delta = k_block * 8 * GROUP
                        packed[out + delta:out + delta + GROUP] = source[src + delta:src + delta + GROUP]
    return packed


def compile_panel_drain(output):
    """Keep A, B and GEMM fixed and alter the C descriptors for the two B/C waves."""
    from inspect import getsource
    import shutil
    from textwrap import dedent
    from unittest.mock import patch

    from aie import iron
    from aie.iron.device import NPU2
    from iron.common import Precision
    from iron.operators.flm.gemm import op

    short_layout = run_path(str(Path(__file__).with_name("flm-short-shape.py")))["short_projection_layout"]
    source = dedent(getsource(op.ProjectionGEMM.sequence))
    line = "return C[half, row_blocks, :, mega_col * COLS + c]"
    if source.count(line) != 1:
        raise RuntimeError("FastFlowLM sequence changed around the C descriptor")
    def drain_tap(mega_col, column, first_row, rows, m, n, cols):
        if (m, n, cols) != (M, N, 8):
            raise ValueError(f"unexpected geometry {(m, n, cols)}")
        if mega_col < 2:
            stride = 2 * BAND
            base = column * M * stride + first_row * stride + mega_col * BAND
        else:
            stride = N - 1024
            base = M * 1024 + first_row * stride + ((mega_col - 2) * 8 + column) * BAND
        return op.TensorAccessPattern((M * N,), base, [1, rows, BAND], [0, stride, 1])

    source = source.replace(line, "return drain_tap(mega_col, c, "
                            "(half * n_units + slab.first) * M_CHUNK * HALF * M_TILE, "
                            "slab.units * M_CHUNK * HALF * M_TILE, M, N, COLS)")
    namespace = {}
    with iron.set_current_device(NPU2()), short_layout(4):
        exec(compile(source, op.__file__, "exec"), {**vars(op), "drain_tap": drain_tap}, namespace)
        design_key = op.ProjectionGEMM.design_key

        def keyed(instance):
            name, parameters = design_key(instance)
            return name, parameters + (("olala_bc_panel_drain", True),)

        with (patch.object(op.ProjectionGEMM, "sequence", namespace["sequence"]),
              patch.object(op.ProjectionGEMM, "design_key", keyed)):
            projection = op.ProjectionGEMM(M=M, K=K, N=N, precision=Precision.MEDIUM,
                                          bfp16_b=True, tile_n=BAND, ct_k=128)
            artifacts = projection.compile()
        shutil.copyfile(artifacts.image, output / "bc-panels.xclbin")
        shutil.copyfile(artifacts.insts, output / "bc-panels.txn")


def panel_index(row, column):
    if column < 1024:
        wave, band = divmod(column, 512)
        vector, lane = divmod(band, BAND)
        return (vector * M + row) * 128 + wave * BAND + lane
    return M * 1024 + row * (N - 1024) + column - 1024


def check_local_rms(control, observed):
    import numpy as np
    from ml_dtypes import bfloat16

    reference = np.frombuffer(control, dtype=bfloat16).reshape(M, N)
    result = np.frombuffer(observed, dtype=bfloat16).reshape(M, N)
    np.testing.assert_array_equal(result[:, :512], reference[:, :512])
    np.testing.assert_array_equal(result[:, 1024:], reference[:, 1024:])
    low = reference[:, :512].astype(np.float32).reshape(M, 8, 64)
    high = reference[:, 512:1024].astype(np.float32).reshape(M, 8, 64)
    scale = np.sqrt((np.sum(low * low + high * high, axis=-1, keepdims=True) / 128) + 1e-6)
    expected = (high / scale).astype(bfloat16).astype(np.float32)
    actual = result[:, 512:1024].astype(np.float32).reshape(M, 8, 64)
    np.testing.assert_allclose(actual, expected, rtol=0.009, atol=1e-7)
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def experiment(args, manifest, original, packed, columns):
    from aie.utils.hostruntime.hrxruntime.context import HRXContext

    image, txn = ((args.bundle / f"mamba-flm-128.{ext}").read_bytes() for ext in ("xclbin", "txn"))
    for extension, content in (("xclbin", image), ("txn", txn)):
        if sha256(content).hexdigest() != manifest["programs"]["128"][extension]["sha256"]:
            raise ValueError("M128 program differs from the arena manifest")
    capture = args.capture.read_bytes()
    shape = struct.unpack_from("<4i", capture)
    if shape[0] != K or shape[1] < 2 * M or shape[2:] != (1, 1) or len(capture) != 16 + K * shape[1] * 4:
        raise ValueError("expected two contiguous M128 windows in an Olala capture")
    activation = ctypes.create_string_buffer(capture[16:16 + 2 * M * K * 4])
    library = ctypes.CDLL(str(args.native_library.resolve()))
    prepare = library.causal_mamba_prepare
    prepare.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    prepare.restype = None

    context = HRXContext.get()
    with ExitStack() as stack:
        def allocate(size):
            handle, address = context.allocate_persistent(size)
            stack.callback(context.release_buffer, handle)
            view = memoryview((ctypes.c_ubyte * size).from_address(address)).cast("B")
            return handle, address, view

        weight, _, weight_view = allocate(2 * LENGTH)
        weight_view[:LENGTH] = original
        weight_view[LENGTH:] = packed
        context.flush_range(weight, 0, len(weight_view))
        a_length, c_length = M * K * 2, M * N * 2
        a, a_ptr, _ = allocate(2 * a_length)
        prepare(activation, a_ptr, 2 * M * K)
        context.flush_range(a, 0, 2 * a_length)
        c, _, output = allocate(c_length)
        executable = context.create_executable(image, txn, "MLIR_AIE")
        stack.callback(context.release_executable, executable)
        candidate = executable
        if args.local_waves or args.pruned_waves:
            local = []
            for name in (("rms", "rms-pruned") if args.pruned_waves else ("forward", "rms")):
                program = context.create_executable((args.output / f"{name}.xclbin").read_bytes(),
                                                    (args.output / f"{name}.txn").read_bytes(), "MLIR_AIE")
                stack.callback(context.release_executable, program)
                local.append(program)
        if args.panel_drain:
            candidate = context.create_executable((args.output / "bc-panels.xclbin").read_bytes(),
                                                  (args.output / "bc-panels.txn").read_bytes(), "MLIR_AIE")
            stack.callback(context.release_executable, candidate)
        programs = [(program, context.lookup_export(program, "MLIR_AIE"))
                    for program in (executable, *(local if args.local_waves or args.pruned_waves else (candidate,)))]

        def run(mode, window, weight_mode=None):
            program, ordinal = programs[mode]
            weight_offset = (mode if weight_mode is None else weight_mode) * LENGTH
            start = perf_counter_ns()
            context.dispatch(program, ordinal, [(a, window * a_length, a_length),
                                                (weight, weight_offset, LENGTH), (c, 0, c_length)])
            context.synchronize()
            synced = perf_counter_ns()
            context.invalidate_range(c, 0, c_length)
            return ((synced - start) / 1000, (perf_counter_ns() - start) / 1000)

        samples = [[], []]
        errors = []
        for window in range(2):
            if args.pruned_waves:
                run(1, window, weight_mode=1)
                expected = bytes(output)
                sentinel = b"\xd7" * (512 * 2)
                for row in range(M):
                    start = row * N * 2
                    output[start:start + len(sentinel)] = sentinel
                context.flush_range(c, 0, c_length)
                run(2, window, weight_mode=1)
                for row in range(M):
                    start = row * N * 2
                    mid = start + len(sentinel)
                    end = start + N * 2
                    if output[start:mid] != sentinel or output[mid:end] != expected[mid:end]:
                        raise ValueError(f"window {window}, row {row}: wrong pruned output or changed canary")
                for mode in (0, 1, 1, 0):
                    for _ in range(9):
                        samples[mode].append(run(mode + 1, window, weight_mode=1))
                continue
            if args.local_waves:
                run(0, window, weight_mode=1)
                expected_raw = bytes(output)
                run(1, window, weight_mode=1)
                if output != expected_raw:
                    raise ValueError(f"window {window}: two-row forwarding changed projection bits")
                run(2, window, weight_mode=1)
                errors.append(check_local_rms(expected_raw, output))
                for mode in (0, 1, 1, 0):
                    for _ in range(9):
                        samples[mode].append(run(mode + 1, window, weight_mode=1))
                continue
            run(0, window, weight_mode=int(args.panel_drain))
            control = memoryview(bytes(output)).cast("H")
            run(1, window)
            observed = output.cast("H")
            for row in range(M):
                base = row * N
                for new, old in enumerate(columns):
                    output_index = panel_index(row, new) if args.panel_drain else base + new
                    reference_index = base + (new if args.panel_drain else old)
                    if observed[output_index] != control[reference_index]:
                        raise ValueError(f"window {window}, row {row}, column {old} differs")
            for mode in (0, 1, 1, 0):
                for _ in range(9):
                    samples[mode].append(run(mode, window, weight_mode=1 if args.panel_drain else None))
    labels = ("forward", "rms") if args.local_waves else ("reference", "reordered")
    if args.pruned_waves:
        labels = ("rms_full", "rms_pruned")
    exact_key = "forward_exact_words" if args.local_waves else "exact_words"
    exact_words = 2 * M * (N - 512 if args.pruned_waves else N)
    report = {exact_key: exact_words, "shape": [M, K, N],
            "samples_us_dispatch_sync_visible": dict(zip(labels, samples)),
            "medians_us_dispatch_sync_visible":
                {key: list(map(median, zip(*values)))
                 for key, values in zip(labels, samples)}}
    if errors:
        report["rms_checked_words"] = 2 * M * 512
        report["rms_upper_l2_relative"] = errors
    if args.pruned_waves:
        report["canary_words"] = 2 * M * 512
        report["logical_output_bytes_avoided_per_dispatch"] = M * 512 * 2
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arena", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--compile-panel-drain", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--panel-drain", action="store_true")
    mode.add_argument("--local-waves", action="store_true")
    mode.add_argument("--pruned-waves", action="store_true")
    args = parser.parse_args()
    if any((args.bundle, args.capture, args.native_library)) and not all((args.bundle, args.capture, args.native_library)):
        parser.error("hardware replay requires --bundle, --capture and --native-library")
    manifest = json.loads((args.arena / "manifest.json").read_text())
    layout = manifest["layout"]
    if tuple(layout[key] for key in ("encoding", "input", "output", "k_tile", "ct_k", "n_tile")) != (
            "fastflowlm-bfp16ebs8", K, N, 512, 128, BAND):
        raise ValueError("unsupported Olala arena layout")
    entry = manifest["layers"]["0"]
    with (args.arena / "weights.bin").open("rb") as stream:
        stream.seek(entry["offset_bytes"])
        original = stream.read(entry["length_bytes"])
    if sha256(original).hexdigest() != entry["sha256"]:
        raise ValueError("arena slice does not match manifest")
    columns = consumer_order()
    packed = permute_weights(original, columns)
    inverse = [0] * N
    for new, old in enumerate(columns):
        inverse[old] = new
    if permute_weights(packed, inverse) != original:
        raise ValueError("inverse permutation failed byte parity")
    args.output.mkdir(exist_ok=True)
    if args.compile_panel_drain:
        compile_panel_drain(args.output)
    (args.output / "layer-0.bfp16").write_bytes(packed)
    report = {"layer": 0, "sha256": sha256(packed).hexdigest(),
              "reference_sha256": entry["sha256"], "new_to_old_columns": columns}
    (args.output / "permutation.json").write_text(json.dumps(report) + "\n")
    del report["new_to_old_columns"]
    if args.bundle:
        report.update(experiment(args, manifest, original, packed, columns))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
