#!/usr/bin/env python3
"""Build the AIR RMS stage or compare it on the IRON B/C projection output."""

import argparse
import json
from pathlib import Path
from runpy import run_path
from time import perf_counter_ns

ROWS = 128
WIDTH = 1024
WINDOW = 8 * 128
ELEMENTS = ROWS * WIDTH


def emit(object_path, row_major):
    from air import api as air

    shape = [ROWS, WIDTH] if row_major else [ELEMENTS]
    source = air.tensor(shape, air.bf16)
    output = air.tensor(shape, air.bf16)
    normalize = air.extern("mamba_compact_bc", link_with=str(object_path.resolve()))
    with air.launch(name="olala_compact_rms") as launch:
        @launch.body
        def body():
            with air.herd([range(0, ELEMENTS, WINDOW)], name="rms", shape=(4,)) as herd:
                @herd.body
                def kernel(window):
                    if row_major:
                        row = (window // 8) * 8
                        column = (window % 8) * 128
                        region = (slice(row, row + 8), slice(column, column + 128))
                        tile_shape = [8, 128]
                    else:
                        base = window * WINDOW
                        region = slice(base, base + WINDOW)
                        tile_shape = [WINDOW]
                    raw = air.alloc(tile_shape, air.bf16, scope=herd.private())
                    normalized = air.alloc(tile_shape, air.bf16, scope=herd.private())
                    air.ops.load(raw, source[region])
                    normalize(raw, normalized)
                    air.ops.store(normalized, output[region])

    print(launch.build(target="npu2"))


def compare(args):
    import numpy as np
    from aie import iron
    from aie.utils.npukernel import NPUKernel
    from gguf import GGUFReader
    from ml_dtypes import bfloat16

    here = Path(__file__).resolve().parent
    compact = run_path(str(here / "mamba-prepare-qk.py"))
    load_capture = run_path(str(here / "causal-prefill-replay.py"))["load_capture"]
    hidden = load_capture(args.capture, 0)[0].astype(bfloat16)
    model = GGUFReader(args.model)
    weights = compact["pack_compact_weights"](compact["compact_weight_source"](model, 4))
    records = [json.loads(line) for line in args.iron_log.read_text().splitlines() if line.startswith("{")]
    iris = {record["mode"]: record for record in records if "mode" in record}

    def iron_kernel(mode, buffers):
        record = iris[mode]
        return NPUKernel(Path(record["image"]), Path(record["instructions"]), num_host_bos=buffers)

    projection = iron_kernel("raw", 3)
    fused = iron_kernel("local", 3)
    replay = iron_kernel("ddr_replay", 5)
    air_rms = NPUKernel(args.image, args.instructions, num_host_bos=2)
    a = iron.tensor(hidden.ravel(), device="npu")
    b = iron.tensor(weights, device="npu")
    raw = iron.zeros((ELEMENTS,), dtype=bfloat16, device="npu")
    final = iron.zeros((ELEMENTS,), dtype=bfloat16, device="npu")
    tiled = iron.zeros((ELEMENTS,), dtype=bfloat16, device="npu")
    normalized = iron.zeros((ELEMENTS,), dtype=bfloat16, device="npu")

    def pack_windows(values):
        return values.reshape(16, 8, 8, 128).transpose(0, 2, 1, 3).copy().ravel()

    def invoke(kernel, *buffers):
        start = perf_counter_ns()
        _, timing = kernel(*buffers)
        return (timing.npu_time / 1000, (perf_counter_ns() - start) / 1000)

    projection(a, b, raw)
    if not args.row_major or args.packed_control:
        tiled.data[:] = pack_windows(raw.numpy())
    fused(a, b, final)
    expected = final.numpy().view(np.uint16).copy()
    air_input = raw if args.row_major else tiled
    air_expected = expected if args.row_major else pack_windows(expected)
    air_rms(air_input, normalized)
    np.testing.assert_array_equal(air_expected, normalized.numpy().view(np.uint16))

    if args.packed_control:
        packed = NPUKernel(*args.packed_control, num_host_bos=2)
        packed(tiled, normalized)
        np.testing.assert_array_equal(pack_windows(expected), normalized.numpy().view(np.uint16))
        jobs = {
            "air_rms_only_packed": lambda: invoke(packed, tiled, normalized),
            "air_rms_only_row_major": lambda: invoke(air_rms, raw, normalized),
        }
        order = ["air_rms_only_packed", "air_rms_only_row_major"]
    else:
        replay(a, b, raw, raw, final)
        np.testing.assert_array_equal(expected, final.numpy().view(np.uint16))
        air_mode = "air_rms_only_row_major" if args.row_major else "air_rms_only_packed"
        jobs = {
            "iron_local": lambda: invoke(fused, a, b, final),
            "iron_ddr_replay": lambda: invoke(replay, a, b, raw, raw, final),
            air_mode: lambda: invoke(air_rms, air_input, normalized),
        }
        order = list(jobs)
    blocks = []
    for mode in order + order[::-1]:
        for _ in range(3):
            jobs[mode]()
        blocks.append(dict(mode=mode, samples_us=[jobs[mode]() for _ in range(args.samples)]))
    print(json.dumps({"bitwise_words": ELEMENTS, "samples_are_hrx_host_us": True, "blocks": blocks}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    layout = modes.add_parser("emit")
    layout.add_argument("object", type=Path)
    run = modes.add_parser("compare")
    for artifact in ("image", "instructions", "iron_log", "capture", "model"):
        run.add_argument(artifact, type=Path)
    run.add_argument("--samples", type=int, default=9)
    run.add_argument("--packed-control", nargs=2, type=Path, metavar=("IMAGE", "INSTRUCTIONS"))
    for mode in (layout, run):
        mode.add_argument("--row-major", action="store_true")
    args = parser.parse_args()
    if args.mode == "compare" and args.packed_control and not args.row_major:
        parser.error("--packed-control requires --row-major")
    if args.mode == "emit":
        emit(args.object, args.row_major)
    else:
        compare(args)


if __name__ == "__main__":
    main()
