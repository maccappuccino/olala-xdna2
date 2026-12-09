"""Measure official IRON and FastFlowLM-port matrix kernels with resident inputs."""

import json
import os
from statistics import median
import sys
from time import monotonic_ns

import aie.iron as iron
from aie.iron.device import NPU2
from aie.utils.hostruntime.hrxruntime.tensor import HRXTensor
from iron.common import Precision
from iron.operators import GEMM
from iron.operators.flm import ProjectionGEMM
from ml_dtypes import bfloat16
import numpy as np


def compare(observed, expected, integer):
    if integer:
        np.testing.assert_array_equal(observed, expected)
        return 0.0
    error = float(np.linalg.norm(observed.astype(np.float32) - expected) / np.linalg.norm(expected))
    if not error < 0.025:
        raise RuntimeError(f"relative L2 exceeding tolerance: {error}")
    return error


def bench(name, op, left, right, prepared_right, integer=False, output_view=None, input_payload=None, segmented_output=False):
    op.compile()
    data = left if input_payload is None else input_payload
    a = HRXTensor(np.ascontiguousarray(data.reshape(op.A.host_shape)))
    b = HRXTensor(np.ascontiguousarray(prepared_right.reshape(op.B.host_shape)))
    out = HRXTensor(op.C.host_shape, dtype=op.C.host_dtype)
    reference_type = np.int32 if integer else np.float32
    check_rows = np.arange(op.M) if segmented_output else slice(0, 8)
    check_columns = np.unique(np.linspace(0, op.N - 1, 128, dtype=int)) if segmented_output else slice(0, 32)
    expected = left[check_rows].astype(reference_type) @ right[:, check_columns].astype(reference_type)
    for _ in range(3):
        op(a, b, out)
    view = output_view or (lambda data: data.reshape(op.M, op.N))
    error = compare(view(out.numpy())[check_rows][:, check_columns], expected, integer)
    start = monotonic_ns()
    samples = []
    while len(samples) < 25 or monotonic_ns() - start < 800_000_000:
        before = monotonic_ns()
        op(a, b, out)
        samples.append(monotonic_ns() - before)
    end = monotonic_ns()
    compare(view(out.numpy())[check_rows][:, check_columns], expected, integer)
    elapsed = median(samples)
    bound = sum(tensor.nbytes_alloc() for tensor in (a, b, out))
    return {"operator": name, "shape": [op.M, op.K, op.N], "resident_bound_bytes": bound,
            "median_us": elapsed / 1000, "useful_teraops_s": 2 * op.M * op.K * op.N / elapsed / 1000,
            "sampled_relative_l2": error, "completed_measured_calls": len(samples),
            "start_ns": start, "end_ns": end}


def main():
    rng = np.random.default_rng(42)
    with iron.set_current_device(NPU2()):
        m, k, n = 512, 1536, 7680
        left = rng.standard_normal((m, k), dtype=np.float32).astype(bfloat16)
        right = rng.standard_normal((k, n), dtype=np.float32).astype(bfloat16)
        operators = [
            ("iron-bf16-olala-shape", GEMM(M=m, K=k, N=n, b_col_maj=True, precision=Precision.HIGHEST), right.T),
            ("iron-bfp16-olala-shape", GEMM(M=m, K=k, N=n, b_col_maj=True, precision=Precision.MEDIUM,
                                          accumulate_f32=True), right.T),
        ]
        for name, op, prepared in operators:
            print(json.dumps(bench(name, op, left, right, prepared)), flush=True)
        del left, right, operators

        edge = 2048
        left = rng.integers(-32, 32, (edge, edge), dtype=np.int8)
        right = rng.integers(-32, 32, (edge, edge), dtype=np.int8)
        op = GEMM(M=edge, K=edge, N=edge, b_col_maj=True, precision=Precision.HIGHEST,
                  input_dtype=np.int8, output_dtype=np.int32)
        print(json.dumps(bench("iron-int8-square", op, left, right, right.T, integer=True)), flush=True)

        left = rng.standard_normal((m, k), dtype=np.float32).astype(bfloat16)
        right = rng.standard_normal((k, n), dtype=np.float32).astype(bfloat16)
        flm = ProjectionGEMM(M=m, K=k, N=n, precision=Precision.MEDIUM, bfp16_b=True)
        print(json.dumps(bench("flm-projection-bfp16", flm, left, right, flm.pack_b(right))), flush=True)


def compare_flm_layouts():
    rng = np.random.default_rng(42)
    m, k, n = 512, 1536, 7680
    left = rng.standard_normal((m, k), dtype=np.float32).astype(bfloat16)
    right = rng.standard_normal((k, n), dtype=np.float32).astype(bfloat16)
    with iron.set_current_device(NPU2()):
        stored = ProjectionGEMM(M=m, K=k, N=n, precision=Precision.MEDIUM, b_col_maj=True)
        packed = ProjectionGEMM(M=m, K=k, N=n, precision=Precision.MEDIUM, bfp16_b=True)
        for label, op, weights in (("flm-bf16-stored", stored, right.T),
                                   ("flm-bfp16-packed", packed, packed.pack_b(right))):
            print(json.dumps(bench(label, op, left, right, weights)), flush=True)


def compare_flm_short(rows=2):
    from pathlib import Path
    from runpy import run_path
    from contextlib import nullcontext

    short_layout = run_path(str(Path(__file__).with_name("flm-short-shape.py")))["short_projection_layout"]
    rng = np.random.default_rng(42)
    short_m, k, n = 128, 1536, 7680
    left = rng.standard_normal((short_m, k), dtype=np.float32).astype(bfloat16)
    right = rng.standard_normal((k, n), dtype=np.float32).astype(bfloat16)
    padded = np.zeros((2 * short_m, k), dtype=bfloat16)
    padded[:short_m] = left
    with iron.set_current_device(NPU2()):
        for label, inputs, context in (
            ("padded-before", padded, nullcontext()),
            ("dedicated-128", left, short_layout(rows)),
            ("padded-after", padded, nullcontext()),
        ):
            with context:
                projection = ProjectionGEMM(M=len(inputs), K=k, N=n, precision=Precision.MEDIUM, bfp16_b=True, ct_k=128)
                row_layout = projection.resolved()
                result = bench(label, projection, inputs, right, projection.pack_b(right))
                result.update(compute_rows=row_layout.rows, tile_n=row_layout.tile_n, ct_k=row_layout.ct_k,
                              useful_teraops_s=2 * short_m * k * n / (result["median_us"] * 1e6))
                print(json.dumps(result), flush=True)


def compare_flm_short_resident():
    from pathlib import Path
    from runpy import run_path
    from tempfile import TemporaryDirectory

    short_layout = run_path(str(Path(__file__).with_name("flm-short-shape.py")))["short_projection_layout"]
    resident_layout = run_path(str(Path(__file__).with_name("flm-pack-a-l1.py")))["packed_a_source"]
    rng = np.random.default_rng(42)
    m, k, n = 128, 1536, 7680
    left = rng.standard_normal((m, k), dtype=np.float32).astype(bfloat16)
    right = rng.standard_normal((k, n), dtype=np.float32).astype(bfloat16)
    with TemporaryDirectory(prefix="flm-short-resident-") as directory, iron.set_current_device(NPU2()):
        with short_layout(4):
            control = ProjectionGEMM(M=m, K=k, N=n, precision=Precision.MEDIUM, bfp16_b=True, ct_k=128)
            print(json.dumps(bench("dedicated-128", control, left, right, control.pack_b(right))), flush=True)
            with resident_layout(Path(directory), resident_m=m):
                projection = ProjectionGEMM(M=m, K=k, N=n, precision=Precision.MEDIUM, bfp16_b=True, ct_k=128)
                tile = projection.resolved()
                tile_m = m // tile.rows
                encoding = left.reshape(tile.rows, tile_m // 8, 8, k // tile.k_tile,
                                        tile.k_tile // tile.ct_k, tile.ct_k // 8, 8)
                encoding = encoding.transpose(0, 3, 4, 1, 5, 2, 6)
                result = bench("dedicated-128-resident", projection, left, right, projection.pack_b(right),
                               input_payload=encoding, segmented_output=True)
                print(json.dumps(result), flush=True)


def tune_flm_projection(deeper_k=False, wider_n=False):
    rng = np.random.default_rng(42)
    m, k, n = 512, 1536, 7680
    left = rng.standard_normal((m, k), dtype=np.float32).astype(bfloat16)
    right = rng.standard_normal((k, n), dtype=np.float32).astype(bfloat16)
    with iron.set_current_device(NPU2()):
        configs = (
            ("control-before", {}),
            ("projection-only", {"epilogue_modes": ()}),
            ("projection-only-two-row-blocks", {"epilogue_modes": (), "m_chunk": 2}),
            ("control-after", {}),
        )
        if deeper_k:
            configs = (configs[0], ("projection-deeper-k", {"ct_k": 256, "tile_ma": 16}), configs[-1])
        if wider_n:
            configs = (configs[0], ("projection-wider-n", {"tile_n": 128}), configs[-1])
        for label, config in configs:
            try:
                op = ProjectionGEMM(M=m, K=k, N=n, precision=Precision.MEDIUM, bfp16_b=True, **config)
                result = bench(label, op, left, right, op.pack_b(right))
                resolved = op.resolved()
                result.update(tile_n=resolved.tile_n, k_tile=resolved.k_tile, ct_k=resolved.ct_k,
                              tile_ma=resolved.tile_ma, m_chunk=resolved.m_chunk,
                              l1_b_depth=resolved.l1_b_depth)
            except (RuntimeError, ValueError) as error:
                if label.startswith("control"):
                    raise
                print(str(error), file=sys.stderr)
                result = {"operator": label, "rejected": type(error).__name__}
            print(json.dumps(result), flush=True)


def compare_flm_packed_a(dma_only=False, linear_output=False, linear_input=False):
    from contextlib import nullcontext
    from hashlib import sha256
    from pathlib import Path
    from runpy import run_path
    from tempfile import TemporaryDirectory

    override = run_path(str(Path(__file__).with_name("flm-pack-a-l1.py")))["packed_a_source"]
    rng = np.random.default_rng(42)
    m, k, n = 512, 1536, 7680
    left = rng.standard_normal((m, k), dtype=np.float32).astype(bfloat16)
    right = rng.standard_normal((k, n), dtype=np.float32).astype(bfloat16)
    with TemporaryDirectory(prefix="flm-pack-a-") as directory, iron.set_current_device(NPU2()):
        variant = "projection-dma-only" if dma_only else "packed-a-l1"
        if linear_output:
            variant = "projection-linear-output"
        if linear_input:
            variant = "projection-linear-input"
        control_hash = None
        for label in ("control-before", variant, "control-after"):
            context = (override(Path(directory), dma_only=dma_only, linear_output=linear_output,
                                linear_input=linear_input)
                       if label == variant else nullcontext())
            with context:
                op = ProjectionGEMM(M=m, K=k, N=n, precision=Precision.MEDIUM, bfp16_b=True)
                digest = sha256(op.compile().image.read_bytes()).hexdigest()
                if label == "control-before":
                    control_hash = digest
                elif (digest == control_hash) != (label == "control-after"):
                    raise RuntimeError(f"{label}: unexpected XCLBIN reuse or drift")
                payload = op.pack_b(right)
                if label == variant and dma_only:
                    result = bench(label, op, left, np.zeros(right.shape, dtype=np.int32), payload, integer=True)
                    del result["useful_teraops_s"]
                elif label == variant and linear_input:
                    resolved = op.resolved()
                    joins = resolved.joins
                    half = resolved.rows // joins
                    m_tile = 64
                    m_chunk = resolved.m_chunk
                    k_tile = resolved.k_tile
                    units = m // (m_tile * m_chunk * resolved.rows)
                    encoded = left.reshape(joins, units, m_chunk, half, m_tile, k // k_tile,
                                           k_tile).transpose(0, 3, 1, 5, 2, 4, 6)
                    result = bench(label, op, left, right, payload, input_payload=encoded)
                elif label == variant and linear_output:
                    resolved = op.resolved()
                    joins = resolved.joins
                    tile_n = resolved.tile_n

                    def decode_output(data):
                        return data.reshape(joins, n // tile_n, m // joins, tile_n).transpose(
                            0, 2, 1, 3
                        ).reshape(m, n)

                    result = bench(label, op, left, right, payload, output_view=decode_output)
                else:
                    result = bench(label, op, left, right, payload)
                result["xclbin_sha256"] = digest
                print(json.dumps(result), flush=True)


def measure_flm_resident_input(m=256, tile_n=None, c_depth=2, dma_only=False, split_drain=0, linear_output=False, m_chunk=1, omit_operand=None, ct_k=None, tile_ma=None, coalesced_drain=False, lane_major=False, coalesced_weights=False, identity_epilogue=False, fill_epilogue=False, raw_blocks=False):
    from pathlib import Path
    from runpy import run_path
    from tempfile import TemporaryDirectory

    override = run_path(str(Path(__file__).with_name("flm-pack-a-l1.py")))["packed_a_source"]
    rng = np.random.default_rng(42)
    k, n = 1536, 7680
    left = rng.standard_normal((m, k), dtype=np.float32).astype(bfloat16)
    right = rng.standard_normal((k, n), dtype=np.float32).astype(bfloat16)
    with TemporaryDirectory(prefix="flm-resident-a-") as directory, iron.set_current_device(NPU2()):
        control = ProjectionGEMM(M=m, K=k, N=n, precision=Precision.MEDIUM, bfp16_b=True)
        print(json.dumps(bench("resident-a-control", control, left, right, control.pack_b(right))), flush=True)
        with override(Path(directory), resident_m=m, resident_c_depth=c_depth, dma_only=dma_only,
                      split_drain=split_drain, linear_output=linear_output, omit_operand=omit_operand,
                      coalesced_drain=coalesced_drain, lane_major=lane_major, coalesced_weights=coalesced_weights,
                      identity_epilogue=identity_epilogue, fill_epilogue=fill_epilogue, raw_blocks=raw_blocks):
            variant = ProjectionGEMM(M=m, K=k, N=n, precision=Precision.MEDIUM, bfp16_b=True, tile_n=tile_n,
                                     m_chunk=m_chunk, ct_k=ct_k, tile_ma=tile_ma)
            tile = variant.resolved()
            if m % (tile.rows * 64 * tile.m_chunk):
                raise ValueError("The fixed-size proof requires complete M blocks")
            units = m // (tile.rows * 64 * tile.m_chunk)
            half = tile.rows // tile.joins
            encoding = left.reshape(tile.joins, units, tile.m_chunk, half, 64 // 8, 8, k // tile.k_tile,
                                    tile.k_tile // tile.ct_k, tile.ct_k // 8, 8)
            encoding = encoding.transpose(0, 3, 1, 6, 7, 2, 4, 8, 5, 9)
            expected_weights = np.zeros((k, n), dtype=np.int32) if dma_only else right
            label = "resident-a-dma-only" if dma_only else "resident-a-memtile"
            output_view = None
            if linear_output:
                def output_view(data):
                    if raw_blocks:
                        return data.reshape(
                            tile.joins, n // tile.tile_n, units * tile.m_chunk, split_drain,
                            half, 64 // split_drain // 8, tile.tile_n // 8, 8, 8
                        ).transpose(0, 2, 4, 3, 5, 7, 1, 6, 8).reshape(m, n)
                    if lane_major:
                        return data.reshape(
                            tile.joins, tile.cols, n // (tile.tile_n * tile.cols), units * tile.m_chunk,
                            split_drain, half, 64 // split_drain, tile.tile_n
                        ).transpose(0, 3, 5, 4, 6, 2, 1, 7).reshape(m, n)
                    return data.reshape(tile.joins, n // tile.tile_n, units * tile.m_chunk, split_drain, half,
                                        64 // split_drain, tile.tile_n).transpose(
                        0, 2, 4, 3, 5, 1, 6).reshape(m, n)
            measured = bench(label, variant, left, expected_weights, variant.pack_b(right),
                             input_payload=encoding, integer=dma_only, segmented_output=split_drain,
                             output_view=output_view)
            if dma_only:
                del measured["useful_teraops_s"]
            if omit_operand:
                measured["omitted_operand"] = omit_operand
            measured.update(l2_b_slots=tile._b_slots, tile_n=tile.tile_n, ct_k=tile.ct_k, m_chunk=tile.m_chunk, tile_ma=tile.tile_ma, l1_b_depth=tile.l1_b_depth)
            print(json.dumps(measured), flush=True)


def compare_flm_native_a(arguments):
    import argparse
    import hashlib
    from pathlib import Path
    from runpy import run_path
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description="Compare native EBS8 A with BF16 A at equal arithmetic")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--pair-streams", action="store_true")
    parser.add_argument("--wide", action="store_true", help="use N128 only for the pair-stream native candidate")
    parser.add_argument("--n96", action="store_true", help="compare two-stream EBS8 N64 and N96 on real Olala data")
    parser.add_argument("--host-boundary", type=Path, metavar="NATIVE_PACKER",
                        help="audit resident N64 with the existing native EBS8 producer")
    parser.add_argument("--grouped-banks", action="store_true", help="compare two contiguous N64 B banks")
    parser.add_argument("--floor", action="store_true", help="retain the N64 A/B/C schedule and omit MACs")
    parser.add_argument("--floor-no-b", action="store_true",
                        help="compare two N64 EBS8 no-MAC paths with and without B transfers")
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--model", type=Path)
    opts = parser.parse_args(arguments)
    if bool(opts.capture) != bool(opts.model):
        parser.error("--capture and --model must be supplied together")
    if opts.wide and not opts.pair_streams:
        parser.error("--wide requires --pair-streams")
    floor = opts.floor or opts.floor_no_b
    if opts.n96 and (opts.wide or floor or not opts.pair_streams or not opts.capture):
        parser.error("--n96 requires --pair-streams and real Olala data")
    if opts.grouped_banks and (opts.n96 or opts.wide or floor or not opts.pair_streams or not opts.capture):
        parser.error("--grouped-banks requires the real two-stream N64 projection")
    if opts.host_boundary and (opts.n96 or opts.grouped_banks or opts.wide or floor or not opts.pair_streams
                               or not opts.capture or opts.compile_only):
        parser.error("--host-boundary requires the real two-stream N64 projection")
    if floor and (opts.wide or not opts.pair_streams):
        parser.error("--floor requires the N64 pair-stream candidate")
    scripts = Path(__file__).parent
    override = run_path(str(scripts / "flm-pack-a-l1.py"))["packed_a_source"]
    packing = run_path(str(scripts / "pack-bfp16-a.py"))
    pack, interleave = packing["pack_ebs8"], packing["interleave_tile_pairs"]
    m, k, n = 512, 1536, 7680
    if not opts.compile_only and opts.capture:
        from gguf import GGMLQuantizationType, GGUFReader

        with opts.capture.open("rb") as stream:
            shape = tuple(np.fromfile(stream, dtype="<i4", count=4))
            activations = np.fromfile(stream, dtype="<f4")
        if shape != (k, m, 1, 1) or activations.size != m * k:
            raise ValueError(f"{opts.capture}: invalid shape or payload")
        left = activations.reshape(m, k).astype(bfloat16)
        tensors = {tensor.name: tensor for tensor in GGUFReader(opts.model).tensors}
        right = np.zeros((n, k), dtype=bfloat16)
        for suffix, start, end in (("ssm_in", 0, 6288), ("ssm_in_dyn", 6288, 7344)):
            tensor = tensors[f"blk.0.{suffix}.weight"]
            if tensor.tensor_type != GGMLQuantizationType.BF16 or tuple(tensor.shape) != (k, end - start):
                raise ValueError(f"{tensor.name}: unexpected type or shape")
            right[start:end] = tensor.data.view(bfloat16).reshape(end - start, k)
        right = right.T
    elif not opts.compile_only:
        rng = np.random.default_rng(42)
        left = rng.standard_normal((m, k), dtype=np.float32).astype(bfloat16)
        right = rng.standard_normal((k, n), dtype=np.float32).astype(bfloat16)

    compiled = []
    with TemporaryDirectory(prefix="flm-native-a-") as directory, iron.set_current_device(NPU2()):
        resident = dict(resident_m=m, resident_c_depth=2, split_drain=4, linear_output=True,
                        coalesced_drain=True, dma_only=floor)
        if opts.host_boundary:
            configurations = ((True, False),)
        elif opts.n96 or opts.grouped_banks:
            configurations = ((True, False), (True, False))
        elif opts.floor_no_b:
            configurations = ((True, False), (True, True))
        else:
            configurations = ((False, False), (True, False))
        for candidate, (native_a, omit_b) in enumerate(configurations):
            name = ("ebs8-pair-streams" if opts.pair_streams else "ebs8") if native_a else "bf16"
            tile_n = 96 if opts.n96 and candidate else 128 if native_a and opts.wide else 64
            if opts.n96 or tile_n != 64:
                name += f"-n{tile_n}"
            grouped = opts.grouped_banks and bool(candidate)
            if opts.grouped_banks:
                name += "-grouped-banks" if grouped else "-control"
            if omit_b:
                name += "-no-b"
            with override(Path(directory) / name, native_a=native_a, pair_streams=native_a and opts.pair_streams,
                          omit_operand="b" if omit_b else None, grouped_banks=grouped, **resident) as operator:
                tile = operator(M=m, K=k, N=n, precision=Precision.MEDIUM, bfp16_b=True,
                                tile_n=tile_n, ct_k=64 if tile_n != 64 else 128,
                                tile_ma=16 if tile_n != 64 else 32).resolved()
                artifacts = tile.compile()
                entry = {"mode": name, "without_mac": floor, "omit_b_transfers": omit_b,
                         "image": str(artifacts.image), "instructions": str(artifacts.insts),
                         "image_sha256": hashlib.sha256(artifacts.image.read_bytes()).hexdigest(),
                         "instructions_sha256": hashlib.sha256(artifacts.insts.read_bytes()).hexdigest(),
                         "logical_bytes": {"a": tile.A.nbytes, "b": 0 if omit_b else tile.B.nbytes,
                                           "c": tile.C.nbytes},
                         "memtile_bytes": {"a_per_active_lane": tile.A.nbytes // tile.rows,
                                           "b_per_column": tile._b_slots * tile.k_tile * tile.tile_n // 8 * 9,
                                           "c_per_column": 2 * 64 * tile.tile_n * tile.rows * 2 // 4},
                         "b_slots_cap": tile._b_slots, "b_slots_used": 2 * tile._b_ring if grouped else tile._b_ring,
                         "n_groups": (n + tile.tile_n * tile.cols - 1) // (tile.tile_n * tile.cols),
                         "tile_n": tile.tile_n, "ct_k": tile.ct_k, "tile_ma": tile.tile_ma,
                         "l1_b_depth": tile.l1_b_depth}
                if opts.compile_only:
                    print(json.dumps(entry), flush=True)
                else:
                    compiled.append((tile, entry))
        if opts.compile_only:
            return

        def pack_order(tile, source=left):
            units, half = m // (tile.rows * 64 * tile.m_chunk), tile.rows // tile.joins
            data = source.reshape(tile.joins, units, tile.m_chunk, half, 8, 8, k // tile.k_tile,
                                  tile.k_tile // tile.ct_k, tile.ct_k // 8, 8)
            return np.ascontiguousarray(data.transpose(0, 3, 1, 6, 7, 2, 4, 8, 5, 9))

        def logical_output(tile, out):
            units, half = m // (tile.rows * 64 * tile.m_chunk), tile.rows // tile.joins
            data = out.numpy().view(np.uint16).reshape(tile.joins, n // tile.tile_n, units * tile.m_chunk,
                                                      4, half, 16, tile.tile_n)
            return data.transpose(0, 2, 4, 3, 5, 1, 6).reshape(m, n)

        if opts.host_boundary:
            [(tile, entry)] = compiled
            entry["capture"] = str(opts.capture)
            packed = tile.pack_b(right).reshape(n // tile.tile_n, k // tile.k_tile, tile.k_tile // tile.ct_k,
                                                tile.tile_n // 8, tile.ct_k // 8, 8, 9)
            operands = (HRXTensor(tile.A.host_shape, dtype=tile.A.host_dtype),
                        HRXTensor(interleave(packed).reshape(tile.B.host_shape)),
                        HRXTensor(tile.C.host_shape, dtype=tile.C.host_dtype))
            audit = run_path(str(scripts / "mamba-gemm-hrx-boundary.py"))["audit"]
            audit(tile, entry, activations.reshape(m, k), operands, logical_output,
                  lambda source: interleave(pack(pack_order(tile, source.astype(bfloat16)))), opts.host_boundary)
            return

        control, variant = compiled[0][0], compiled[1][0]
        geometry = lambda t: (t.rows, t.joins, t.k_tile, t.ct_k, t.tile_ma, t.m_chunk, t.l1_b_depth)
        if (not (opts.wide or opts.n96) and geometry(control) != geometry(variant)) or control._b_ring != variant._b_ring:
            raise ValueError("the candidate must preserve the control's effective compute geometry")

        encoding = pack_order(control)
        native_order = pack_order(variant) if opts.wide or opts.n96 else encoding
        def pack_activations(tile, order):
            costs = []
            for _ in range(10):
                start = monotonic_ns()
                compact = pack(order)
                if opts.pair_streams:
                    compact = interleave(compact)
                costs.append(monotonic_ns() - start)
            return HRXTensor(compact.reshape(tile.A.host_shape)), median(costs) / 1000

        a_native, a_native_cost = pack_activations(variant, native_order)
        a_original_cost = a_native_cost if opts.floor_no_b else 0
        if opts.n96:
            a_original, a_original_cost = pack_activations(control, encoding)
        elif opts.grouped_banks:
            a_original, a_original_cost = a_native, a_native_cost
        else:
            a_original = a_native if opts.floor_no_b else HRXTensor(encoding.reshape(control.A.host_shape))
        a_buffers = (a_original, a_native)
        expected = control.pack_b(right)
        b_original = HRXTensor(np.ascontiguousarray(expected.reshape(control.B.host_shape)))
        b_original_cost = 0
        b_cost = 0
        b_native = b_original
        def pack_weight_order(tile, packed):
            start = monotonic_ns()
            permuted = interleave(packed.reshape(n // tile.tile_n, k // tile.k_tile,
                                                tile.k_tile // tile.ct_k, tile.tile_n // 8, tile.ct_k // 8, 8, 9))
            cost = (monotonic_ns() - start) / 1000
            return HRXTensor(permuted.reshape(tile.B.host_shape)), cost

        if opts.pair_streams:
            candidate_weights = variant.pack_b(right) if opts.wide or opts.n96 else expected
            b_native, b_cost = pack_weight_order(variant, candidate_weights)
        if opts.n96:
            b_original, b_original_cost = pack_weight_order(control, expected)
        elif opts.grouped_banks:
            b_original, b_original_cost = b_native, b_cost
        elif opts.floor_no_b:
            b_original_cost = b_cost
        b_buffers = (b_native if opts.floor_no_b else b_original, b_native)
        outputs = [HRXTensor(t.C.host_shape, dtype=t.C.host_dtype) for t, _ in compiled]
        samples = [[], []]
        blocks = [[], []]
        reference = None

        for mode in (0, 1, 1, 0):
            tile, entry = compiled[mode]
            a, b, out = a_buffers[mode], b_buffers[mode], outputs[mode]
            if opts.n96 or opts.grouped_banks:
                print(f"Starting warmup: {entry['mode']} ({entry['image']}; {entry['instructions']})",
                      file=sys.stderr, flush=True)
            for _ in range(3):
                tile(a, b, out)
            result = logical_output(tile, out)
            if reference is None:
                reference = np.zeros_like(result) if floor else result.copy()
            np.testing.assert_array_equal(result, reference)
            block = []
            hrx = []
            for _ in range(200):
                start = monotonic_ns()
                _, timing = tile(a, b, out)
                block.append(monotonic_ns() - start)
                hrx.append(timing.npu_time)
            samples[mode].extend(block)
            blocks[mode].append({"wall_us": median(block) / 1000, "hrx_us": median(hrx) / 1000,
                                 "wall_p95_us": float(np.quantile(block, 0.95)) / 1000})
            np.testing.assert_array_equal(logical_output(tile, out), reference)
        quality = {}
        if opts.n96 or opts.grouped_banks:
            expected_f32 = left.astype(np.float32) @ right[:, :7344].astype(np.float32)
            observed_f32 = reference.view(bfloat16)[:, :7344].astype(np.float32)
            padded = reference[:, 7344:]
            if np.count_nonzero(padded & 0x7fff):
                raise ValueError("the padded outputs must be zero")
            quality = {"oracle_relative_l2": compare(observed_f32, expected_f32, False),
                       "output_sha256": hashlib.sha256(reference.tobytes()).hexdigest()}
        packing_costs = ((a_original_cost, b_original_cost), (a_native_cost, b_cost))
        for (_, entry), sample, measured_blocks, (a_pack_us, b_pack_us) in zip(
                compiled, samples, blocks, packing_costs, strict=True):
            elapsed = median(sample)
            entry.update(median_us=elapsed / 1000, p95_us=float(np.quantile(sample, 0.95)) / 1000,
                         logical_gigabytes_per_second=sum(entry["logical_bytes"].values()) / elapsed,
                         exact_words=reference.size,
                         calls=len(sample), capture=str(opts.capture) if opts.capture else "synthetic",
                         packing_increment_us=a_pack_us, weight_interleave_offline_us=b_pack_us)
            if not floor:
                entry.update(physical_teraops_s=2 * m * k * n / elapsed / 1000,
                             useful_teraops_s=2 * m * k * (7344 if opts.capture else n) / elapsed / 1000)
            if opts.n96 or opts.grouped_banks:
                entry.update(abba_blocks=measured_blocks, **quality)
            print(json.dumps(entry), flush=True)


def measure_flm_dma_scaling():
    from pathlib import Path
    from runpy import run_path
    from tempfile import TemporaryDirectory

    override = run_path(str(Path(__file__).with_name("flm-pack-a-l1.py")))["packed_a_source"]
    rng = np.random.default_rng(42)
    k, n = 1536, 7680
    right = rng.standard_normal((k, n), dtype=np.float32).astype(bfloat16)
    zero = np.zeros((k, n), dtype=np.int32)
    with TemporaryDirectory(prefix="flm-dma-") as directory, iron.set_current_device(NPU2()):
        with override(Path(directory), dma_only=True):
            for m, m_chunk in ((256, 1), (1024, 1), (512, 2)):
                left = rng.standard_normal((m, k), dtype=np.float32).astype(bfloat16)
                op = ProjectionGEMM(M=m, K=k, N=n, precision=Precision.MEDIUM, bfp16_b=True,
                                    m_chunk=m_chunk)
                result = bench("projection-dma-only", op, left, zero, op.pack_b(right), integer=True)
                del result["useful_teraops_s"]
                result["m_chunk"] = op.resolved().m_chunk
                print(json.dumps(result), flush=True)


def compare_int8_mamba_panels():
    m, k, n = 512, 1536, 7680
    rng = np.random.default_rng(42)
    left = rng.integers(-32, 32, (m, k), dtype=np.int8)
    right = rng.integers(-32, 32, (k, n), dtype=np.int8)
    with iron.set_current_device(NPU2()):
        for label, config in (
            ("mamba-default", {}),
            ("mamba-k128", {"tile_m": 32, "tile_k": 128}),
            ("mamba-k256", {"tile_m": 32, "tile_k": 256, "tile_n": 32}),
        ):
            op = GEMM(M=m, K=k, N=n, b_col_maj=True, precision=Precision.HIGHEST,
                      input_dtype=np.int8, output_dtype=np.int32, **config)
            result = bench(label, op, left, right, right.T, integer=True)
            resolved = op.resolved()
            result.update(tile_m=resolved.tile_m, tile_k=resolved.tile_k, tile_n=resolved.tile_n,
                          cores=resolved.num_aie_columns * resolved.n_aie_rows)
            print(json.dumps(result), flush=True)


def compare_w8_budget(pow2=False, native_reuse=False, overlap=False):
    from pathlib import Path
    from runpy import run_path

    with iron.set_current_device(NPU2()):
        experiment = run_path(str(Path(__file__).with_name("mamba-w8-bfp-bench.py")))
        if native_reuse:
            experiment["measure_native_reuse"](overlap=overlap)
            return
        if not pow2:
            rng = np.random.default_rng(42)
            m, k, n = 512, 1536, 7680
            left = rng.standard_normal((m, k), dtype=np.float32).astype(bfloat16)
            weights = rng.standard_normal((k, n), dtype=np.float32).astype(bfloat16)
            baseline = ProjectionGEMM(M=m, K=k, N=n, precision=Precision.MEDIUM, bfp16_b=True)
            print(json.dumps(bench("flm-bfp16-n7680", baseline, left, weights, baseline.pack_b(weights))), flush=True)
        experiment["measure_decode"](pow2=pow2)


if __name__ == "__main__":
    if os.getenv("OPENBLAS_NUM_THREADS") != "1":
        raise SystemExit("use OPENBLAS_NUM_THREADS=1 to keep the numerical check lightweight")
    if sys.argv[1:] == ["--compare-flm-layouts"]:
        compare_flm_layouts()
    elif sys.argv[1:] == ["--tune-flm-projection"]:
        tune_flm_projection()
    elif sys.argv[1:] == ["--tune-flm-deeper-k"]:
        tune_flm_projection(deeper_k=True)
    elif sys.argv[1:] == ["--tune-flm-wider-n"]:
        tune_flm_projection(wider_n=True)
    elif sys.argv[1:] == ["--flm-dma-m-scale"]:
        measure_flm_dma_scaling()
    elif sys.argv[1:2] == ["--flm-native-a"]:
        compare_flm_native_a(sys.argv[2:])
    elif len(sys.argv) == 3 and sys.argv[1] == "--flm-n64-split-isolate":
        measure_flm_resident_input(m=512, tile_n=64, c_depth=1, split_drain=2,
                                   dma_only=True, omit_operand=sys.argv[2])
    elif sys.argv[1:] == ["--flm-m256-n128-resident-k128"]:
        measure_flm_resident_input(m=256, tile_n=128, c_depth=2, split_drain=4, linear_output=True,
                                   ct_k=128, tile_ma=16)
    elif sys.argv[1:] == ["--flm-m256-n128-resident-floor"]:
        measure_flm_resident_input(m=256, tile_n=128, c_depth=2, split_drain=4, linear_output=True, dma_only=True)
    elif sys.argv[1:] == ["--flm-m256-n128-resident"]:
        measure_flm_resident_input(m=256, tile_n=128, c_depth=2, split_drain=4, linear_output=True)
    elif sys.argv[1:] == ["--flm-n64-raw-drain-floor"]:
        measure_flm_resident_input(m=512, tile_n=64, c_depth=2, split_drain=4, linear_output=True,
                                   dma_only=True, coalesced_drain=True, raw_blocks=True)
    elif sys.argv[1:] == ["--flm-n64-raw-drain"]:
        measure_flm_resident_input(m=512, tile_n=64, c_depth=2, split_drain=4, linear_output=True,
                                   coalesced_drain=True, raw_blocks=True)
    elif sys.argv[1:] == ["--flm-n64-fill-drain"]:
        measure_flm_resident_input(m=512, tile_n=64, c_depth=1, split_drain=2, dma_only=True,
                                   omit_operand="ab", fill_epilogue=True)
    elif sys.argv[1:] == ["--flm-n64-identity-drain"]:
        measure_flm_resident_input(m=512, tile_n=64, c_depth=2, split_drain=4, identity_epilogue=True)
    elif sys.argv[1:] == ["--flm-n64-split-double-strided"]:
        measure_flm_resident_input(m=512, tile_n=64, c_depth=2, split_drain=4)
    elif sys.argv[1:] == ["--flm-short-128-resident"]:
        compare_flm_short_resident()
    elif sys.argv[1:] == ["--flm-short-128-four-rows"]:
        compare_flm_short(rows=4)
    elif sys.argv[1:] == ["--flm-short-128"]:
        compare_flm_short()
    elif sys.argv[1:] in (["--mamba-flm-trace"], ["--mamba-flm-trace-floor"]):
        from pathlib import Path
        from runpy import run_path

        run_trace = run_path(str(Path(__file__).with_name("mamba-flm-trace.py")))["run_projection_trace"]
        run_trace(dma_only=sys.argv[1] == "--mamba-flm-trace-floor")
    elif sys.argv[1:] in (["--mamba-output-probe"], ["--mamba-output-trace"]):
        from pathlib import Path
        from runpy import run_path

        output_probe = run_path(str(Path(__file__).with_name("mamba-output-probe.py")))
        action = "trace_output_join" if sys.argv[1] == "--mamba-output-trace" else "measure_output_paths"
        output_probe[action]()
    elif sys.argv[1:] == ["--flm-n64-coalesced-bc-floor"]:
        measure_flm_resident_input(m=512, tile_n=64, c_depth=2, split_drain=4, linear_output=True,
                                   dma_only=True, coalesced_drain=True, coalesced_weights=True)
    elif sys.argv[1:] == ["--flm-n64-lane-major"]:
        measure_flm_resident_input(m=512, tile_n=64, c_depth=2, split_drain=4, linear_output=True,
                                   coalesced_drain=True, lane_major=True)
    elif sys.argv[1:] == ["--flm-n64-coalesced-floor"]:
        measure_flm_resident_input(m=512, tile_n=64, c_depth=2, split_drain=4, linear_output=True,
                                   dma_only=True, coalesced_drain=True)
    elif sys.argv[1:] == ["--flm-n64-coalesced"]:
        measure_flm_resident_input(m=512, tile_n=64, c_depth=2, split_drain=4, linear_output=True,
                                   coalesced_drain=True)
    elif sys.argv[1:] == ["--flm-n64-split-double"]:
        measure_flm_resident_input(m=512, tile_n=64, c_depth=2, split_drain=4, linear_output=True)
    elif sys.argv[1:] == ["--flm-n64-split-group-m"]:
        measure_flm_resident_input(m=512, tile_n=64, c_depth=1, split_drain=2, m_chunk=2)
    elif sys.argv[1:] == ["--flm-n64-split-linear"]:
        measure_flm_resident_input(m=512, tile_n=64, c_depth=1, split_drain=2, linear_output=True)
    elif sys.argv[1:] == ["--flm-n64-split-floor"]:
        measure_flm_resident_input(m=512, tile_n=64, c_depth=1, split_drain=2, dma_only=True)
    elif sys.argv[1:] == ["--flm-n64-split"]:
        measure_flm_resident_input(m=512, tile_n=64, c_depth=1, split_drain=2)
    elif sys.argv[1:] == ["--flm-resident-floor"]:
        measure_flm_resident_input(m=512, tile_n=48, c_depth=1, dma_only=True)
    elif sys.argv[1:] == ["--flm-resident-input-512-n48"]:
        measure_flm_resident_input(m=512, tile_n=48, c_depth=1)
    elif sys.argv[1:] == ["--flm-resident-input-512-n32"]:
        measure_flm_resident_input(m=512, tile_n=32)
    elif sys.argv[1:] == ["--flm-resident-input-512"]:
        measure_flm_resident_input(m=512)
    elif sys.argv[1:] == ["--flm-resident-input"]:
        measure_flm_resident_input()
    elif sys.argv[1:] == ["--flm-linear-input"]:
        compare_flm_packed_a(linear_input=True)
    elif sys.argv[1:] == ["--flm-linear-output"]:
        compare_flm_packed_a(linear_output=True)
    elif sys.argv[1:] == ["--flm-dma-floor"]:
        compare_flm_packed_a(dma_only=True)
    elif sys.argv[1:] == ["--flm-packed-a"]:
        compare_flm_packed_a()
    elif sys.argv[1:] == ["--int8-mamba-panels"]:
        compare_int8_mamba_panels()
    elif sys.argv[1:] == ["--w8-bfp-budget"]:
        compare_w8_budget()
    elif sys.argv[1:] == ["--w8-bfp-pow2"]:
        compare_w8_budget(pow2=True)
    elif sys.argv[1:] == ["--w8-bfp-native-reuse"]:
        compare_w8_budget(native_reuse=True)
    elif sys.argv[1:] == ["--w8-bfp-overlap"]:
        compare_w8_budget(native_reuse=True, overlap=True)
    else:
        main()
