#!/usr/bin/env python3
"""Profile AIE2P Wi core stall events up to the same final output marker."""
import argparse
import ctypes
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import runpy
from statistics import median
from struct import pack, unpack_from
from time import CLOCK_MONOTONIC_RAW, clock_gettime_ns

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".work"
IMAGE = WORK / "aie2p-counter-wi"
REFERENCE = WORK / "int8-wi-bands/artifacts/abba-cursor-bands-cursor/insts.bin"
ORACLE = "ebbe44bca91120a12a29ccb90a43f9ec06b47e82d133210330fc4264abcac2a4"
PAD = (7, 14, 1, 0)
TILE = 7 << 25 | 2 << 20
USER0, MARKER, PERF0 = 124, 33, 5
NOMINAL = ("true", "vector", "stall", "memory", "lock", "stream", "cascade", "banks")
CONTROLS = ("stall-zero", "banks-zero")
JOINT = "joint"
GROUP_MASKS = {"stall-zero": 0, "stall-memory": 1, "stall-lock": 8, "stall": 15}
CHANNEL = 13
MASK = 1 << CHANNEL


def events(kind):
    core = {"true": 1, "vector": 37, "stall": 22, "stall-zero": 22,
            "memory": 23, "lock": 26, "stream": 24, "cascade": 25,
            "stall-memory": 22, "stall-lock": 22}
    if kind in core:
        return core[kind], [(0x34508, GROUP_MASKS.get(kind, 0x0F))]
    source = 76 if kind in ("banks", "banks-zero") else 77 + int(kind[-1])
    configs = [(address, MASK) for address in (0x14050, 0x14070, 0x14080, 0x14064)]
    configs += [(0x14010 + 4 * CHANNEL, source), (0x14510, 0 if kind == "banks-zero" else 0xFF)]
    configs += [(address, MASK) for address in (0x34050, 0x34060, 0x34070, 0x34080)]
    return 107 + CHANNEL, configs


def transaction(blob, wi, kind, ordinal):
    count, size = unpack_from("<II", blob, 8)
    assert size == len(blob) and count == 85 and blob[16 + 9 * 24:] == wi[16:]
    if kind == JOINT:
        assert ordinal == 30
        configs = [(0x34508, 9), (0x31580, 30),
                   (0x31500, MARKER * 0x0101 | 22 * 0x01010000),
                   (0x31504, 23 * 0x0101 | 26 * 0x01010000),
                   (0x31508, USER0 << 8 | USER0 << 16 | USER0 << 24),
                   (0x34008, USER0)]
    else:
        event, configs = events(kind)
        configs += [(0x31580, ordinal), (0x31500, MARKER * 0x0101 | USER0 << 16 | PERF0 << 24),
                    (0x31504, event * 0x01010101),
                    (0x31508, USER0 << 8 | USER0 << 16 | PERF0 << 24),
                    (0x34008, USER0)]
    prefix = b"".join(pack("<6I", 0, 0, TILE | reg, 0, value, 24) for reg, value in configs)
    return blob[:8] + pack("<II", count - 2 + len(configs), size - 48 + len(prefix)) + blob[16:16 + 7 * 24] + prefix + wi[16:]


def decode(out, kind, ordinal):
    pad = out.reshape(8, 15, 2, 4, 4096)[PAD][:11]
    words = pad.view("uint16")
    reply = [int(words[i]) | int(words[i + 1]) << 16 for i in range(0, 10, 2)]
    header, markers, duration, total, tail = reply
    assert words[10] == 0x1A2E and header & 31 == 10 and header.bit_count() & 1 and markers == 30, words
    if kind == JOINT:
        union, memory, lock = duration, total, tail
        assert max(memory, lock) <= union <= memory + lock, words
    else:
        assert duration > 0 and total >= tail, words
    window = total - tail
    if kind == "vector":
        assert window == 12288 * ordinal, words
    elif kind in CONTROLS:
        assert window == 0, words
    normalized = out.copy()
    normalized.reshape(8, 15, 2, 4, 4096)[PAD][:11] = 0
    digest = sha256(normalized).hexdigest()
    assert digest == ORACLE, digest
    if kind == JOINT:
        return dict(union=union, memory=memory, lock=lock, overlap=memory + lock - union,
                    memory_only=union-lock, lock_only=union-memory, output_sha256=digest)
    return dict(cycles=duration, event_count=window, total=total, tail=tail, output_sha256=digest)


def run(image, txns, order, calls, ordinal):
    import numpy as np
    from aie.utils.hostruntime.hrxruntime.context import HRXContext

    wi = runpy.run_path(str(ROOT / "scripts/mamba-int8-projection.py"))
    fixtures = argparse.Namespace(olala_weights=WORK / "native-int8-layer0",
                                  olala_capture=WORK / "results/flm-shared-expert/routes-m512/m_00_00_in.bin")
    a, _, scales, _, b = wi["load_olala_operands"](fixtures, 512, 1536, 7680, 8)
    a = wi["pack"](a, scales, True, 128).reshape(2, 4, -1).transpose(1, 0, 2)
    a, b = (wi["pack_k256_bands"](codes).ravel() for codes in (a, b))
    ctx = HRXContext.get()
    with ExitStack() as stack:
        def make_buffer(size):
            obj, pointer = ctx.allocate_persistent(size)
            stack.callback(ctx.release_buffer, obj)
            return (obj, 0, size), np.ctypeslib.as_array((ctypes.c_int8 * size).from_address(pointer))

        bindings, views = zip(*(make_buffer(size) for size in (a.nbytes, b.nbytes, 2 * 512 * 7680)))
        np.copyto(views[0], a)
        np.copyto(views[1], b)
        views[2].fill(0)
        for binding in bindings:
            ctx.flush_range(*binding)
        executables = {}
        for kind, blob in txns.items():
            eid = ctx.create_executable(image, blob, "MLIR_AIE")
            stack.callback(ctx.release_executable, eid)
            executables[kind] = eid, ctx.lookup_export(eid, "MLIR_AIE")
        for block, kind in enumerate(order):
            samples = []
            for i in range(calls + 2):
                ctx.flush_range(*bindings[0])
                start = clock_gettime_ns(CLOCK_MONOTONIC_RAW)
                ctx.dispatch(*executables[kind], bindings)
                ctx.synchronize()
                elapsed = clock_gettime_ns(CLOCK_MONOTONIC_RAW) - start
                ctx.invalidate_range(*bindings[2])
                sample = decode(views[2].view(np.int16), kind, ordinal)
                if i < 2:
                    continue
                sample.update(hrx_raw_ns=elapsed)
                samples.append(sample)
                print(json.dumps(dict(block=block, kind=kind, call=i - 2, **sample)), flush=True)
            keys = ("union", "memory", "lock", "overlap", "memory_only", "lock_only", "hrx_raw_ns") if kind == JOINT else (
                "cycles", "event_count", "tail", "hrx_raw_ns")
            print(json.dumps(dict(block=block, kind=kind,
                                  medians={k: median(s[k] for s in samples) for k in keys})), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, default=IMAGE)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--calls", type=int, default=8)
    parser.add_argument("--ordinal", type=int, choices=(1, 15, 30), default=30)
    parser.add_argument("--kinds", nargs="+", choices=(*NOMINAL, *CONTROLS, "stall-memory", "stall-lock", JOINT, *(f"bank{i}" for i in range(8))),
                        default=(*CONTROLS, *NOMINAL))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.calls < 1:
        parser.error("calls must be positive")
    if JOINT in args.kinds and args.ordinal != 30:
        parser.error("joint events are available only at the final marker")
    image, blob, wi = (p.read_bytes() for p in (args.probe / "final.xclbin",
                                               args.probe / "insts.bin", args.reference))
    txns = {kind: transaction(blob, wi, kind, args.ordinal) for kind in args.kinds}
    print(json.dumps(dict(image=sha256(image).hexdigest(), ordinal=args.ordinal, reference=sha256(wi).hexdigest(),
                          txns={kind: sha256(data).hexdigest() for kind, data in txns.items()})), flush=True)
    if not args.check_only:
        run(image, txns, (*args.kinds, *reversed(args.kinds)), args.calls, args.ordinal)


if __name__ == "__main__":
    main()
