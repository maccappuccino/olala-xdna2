#!/usr/bin/env python3
"""Compare isolated Wi calls, a queued series, and one chained Wi command."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median
from struct import pack, pack_into, unpack_from
from time import CLOCK_MONOTONIC_RAW, clock_gettime_ns

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".work"
REFERENCE = WORK / "int8-wi-bands/artifacts/abba-cursor-bands-cursor"
A_BYTES = 786432
C_BYTES = 7864320
USEFUL_OPS = 2 * 512 * 1536 * 7344
ORDER = ("separate", "queued", "chained", "chained", "queued", "separate")


def offset_command(raw, second):
    if not second:
        return raw[16:]
    changed = bytearray(raw[16:])
    cursor, changes = 0, []
    count, size = unpack_from("<II", raw, 8)
    assert count == 76 and size == len(raw)
    for _ in range(count):
        op = unpack_from("<I", changed, cursor)[0]
        if op == 0x81:
            extent, = unpack_from("<I", changed, cursor + 4)
            assert extent == 48
            arg, = unpack_from("<I", changed, cursor + 32)
            if arg in (0, 2):
                offset, = unpack_from("<Q", changed, cursor + 40)
                pack_into("<Q", changed, cursor + 40, offset + (A_BYTES if arg == 0 else C_BYTES))
                changes.append(arg)
        elif op == 0x01:
            extent, = unpack_from("<I", changed, cursor + 12)
        elif op == 0x00:
            extent, = unpack_from("<I", changed, cursor + 20)
        elif op == 0x03:
            extent, = unpack_from("<I", changed, cursor + 24)
        else:
            assert op == 0x80
            extent, = unpack_from("<I", changed, cursor + 4)
        assert extent in (16, 24, 28, 48)
        cursor += extent
    assert cursor == len(changed) and changes == [0] * 4 + [2] * 8
    return bytes(changed)


def commands(raw, n):
    def wrap(repeats):
        body = b"".join(offset_command(raw, phase) for phase in repeats)
        return raw[:8] + pack("<II", 76 * len(repeats), 16 + len(body)) + body

    return wrap([0]), wrap([1]), wrap([i % 2 for i in range(n)])


def run(image, txns, count, calls, order):
    import numpy as np
    from aie.utils.hostruntime.hrxruntime.context import HRXContext

    wi = runpy.run_path(str(ROOT / "scripts/mamba-int8-projection.py"))
    fixtures = argparse.Namespace(olala_weights=WORK / "native-int8-layer0",
                                  olala_capture=WORK / "results/flm-shared-expert/routes-m512/m_00_00_in.bin")
    a, b, sa, _, w = wi["load_olala_operands"](fixtures, 512, 1536, 7680, 8)
    matrix = np.rint((a.astype(np.float64) @ b.astype(np.float64)) / 256)
    expected = np.clip(matrix, -32768, 32767).astype(np.int16)
    shape = (8, 15, 2, 4, 8, 8, 8, 8)
    expected_rows = expected, np.roll(expected, 64, axis=0)

    def left_codes(matrix, scales):
        packed = wi["pack"](matrix, scales, True, 128).reshape(2, 4, -1).transpose(1, 0, 2)
        return wi["pack_k256_bands"](packed).ravel()

    iron = wi["iron"]
    with iron.set_current_device(wi["NPU2"]()):
        ctx = HRXContext.get()
        left = iron.tensor(np.concatenate([left_codes(a, sa), left_codes(np.roll(a, 64, axis=0), np.roll(sa, 64))]),
                           device="npu")
        weights = iron.tensor(wi["pack_k256_bands"](w).ravel(), device="npu")
        out = iron.zeros((2 * 512 * 7680,), dtype=np.int16, device="npu")
        bindings = [(tensor.buffer_object(), 0, tensor.nbytes_alloc()) for tensor in (left, weights, out)]
        for binding in bindings:
            ctx.flush_range(*binding)
        eids = []
        try:
            for txn in txns:
                eids.append(ctx.create_executable(image, txn, "MLIR_AIE"))
            href = [(eid, ctx.lookup_export(eid, "MLIR_AIE")) for eid in eids]
            for block, mode in enumerate(order):
                times = []
                for i in range(calls + 2):
                    out.data.fill(0x5A5A)
                    ctx.flush_range(*bindings[2])
                    start = clock_gettime_ns(CLOCK_MONOTONIC_RAW)
                    if mode == "chained":
                        ctx.dispatch(*href[2], bindings)
                    else:
                        for index in range(count):
                            ctx.dispatch(*href[index % 2], bindings)
                            if mode == "separate":
                                ctx.synchronize()
                    ctx.synchronize()
                    elapsed = clock_gettime_ns(CLOCK_MONOTONIC_RAW) - start
                    ctx.invalidate_range(*bindings[2])
                    for phase, data in enumerate(out.data.reshape(2, -1)):
                        rendered = data.reshape(shape).transpose(2, 3, 4, 6, 1, 0, 5, 7).reshape(512, 7680)
                        np.testing.assert_array_equal(rendered, expected_rows[phase])
                    if i >= 2:
                        times.append(elapsed)
                        print(json.dumps(dict(block=block, mode=mode, Wi=count, call=i - 2, hrx_raw_ns=elapsed,
                                              exact_int16_codes=2*512*7680)), flush=True)
                print(json.dumps(dict(block=block, mode=mode, Wi=count, median_hrx_us=median(times)/1000,
                                      useful_tops=USEFUL_OPS*count/median(times)/1000)), flush=True)
        finally:
            for eid in reversed(eids):
                ctx.release_executable(eid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--count", default=20, type=int, choices=(4, 12, 20))
    parser.add_argument("--calls", default=8, type=int)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--reverse-order", action="store_true", help="start and end with the chained arm")
    args = parser.parse_args()
    if args.calls < 1:
        parser.error("--calls must be positive")
    image, raw = ((args.reference / name).read_bytes() for name in ("final.xclbin", "insts.bin"))
    txns = commands(raw, args.count)
    assert txns[0] == raw
    print(json.dumps(dict(image=sha256(image).hexdigest(),
                          txn_sha256=[sha256(blob).hexdigest() for blob in txns])), flush=True)
    if not args.check_only:
        order = ORDER if not args.reverse_order else ("chained", "queued", "separate", "separate", "queued", "chained")
        run(image, txns, args.count, args.calls, order)
