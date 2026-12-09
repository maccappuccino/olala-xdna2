#!/usr/bin/env python3
"""Calibrate Wi AIE2P counter cadence against CLOCK_MONOTONIC_RAW."""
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

from tilecontrol_packet import decode_reply, read_request

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".work"
PROBE = WORK / "aie2p-counter-wi-window/probe"
REFERENCE = WORK / "int8-wi-bands/artifacts/abba-cursor-bands-cursor/insts.bin"
ORACLE = "ebbe44bca91120a12a29ccb90a43f9ec06b47e82d133210330fc4264abcac2a4"
MEMTILE_TXN_HASH = "b800d6e03783683482f5f8b591d525926b14a66961e18da30d4b126f37dd0379"
WI_TXN_HASH = "4dbd6694d8e00229476a4e64aeefd61f3c120a927c7e00eca2410ca6bcd91061"
OBSERVER = 7 << 25 | 1 << 20
USER0, USER1, BD_DONE = 159, 160, 27
COUNTER_0 = 0x91020
CANARY = 0xBADCCAFE
ORDERS = ((1, 4, 12, 20, 20, 12, 4, 1), (12, 1, 20, 4, 4, 20, 1, 12))


def transaction_parts(probe, wi):
    count, size = unpack_from("<II", probe, 8)
    original_count, original_size = unpack_from("<II", wi, 8)
    assert size == len(probe) and original_size == len(wi)
    assert original_count == 76 and probe.count(wi[16:]) == 1
    begin = probe.index(wi[16:])
    assert (begin - 16) % 24 == 0
    prefix_count = (begin - 16) // 24
    for offset in range(16, begin, 24):
        assert unpack_from("<I", probe, offset)[0] == 0 and unpack_from("<I", probe, offset + 20)[0] == 24
    suffix = probe[begin + len(wi) - 16:]
    carry = count - prefix_count - original_count
    return probe[:8], wi[16:], original_count, suffix, carry


def write(register, value):
    return pack("<6I", 0, 0, OBSERVER | register, 0, value, 24)


def counter_sequences(parts):
    _, _, _, suffix, suffix_count = parts
    window = USER0 | USER1 << 8
    counters = ((0x91000, 0), (0x91004, 0), (0x91008, USER0),
                *((COUNTER_0 + 4 * idx, 0) for idx in range(4)),
                (0xA06A0, 0), (0x91000, window | BD_DONE * 0x01010000),
                (0x91004, USER0 * 0x0101 | USER1 * 0x01010000),
                (0x94008, USER0))
    prologue = b"".join(write(*entry) for entry in counters)
    return (prologue, len(counters)), (write(0x94008, USER1) + suffix, suffix_count + 1)


def transaction(parts, repeats, bracket=False):
    header, wi, count, _, _ = parts
    (start, start_count), (stop, stop_count) = counter_sequences(parts)

    def wrap(payload, operations):
        return header + pack("<II", operations, len(payload) + 16) + payload

    if bracket:
        return wrap(start, start_count), wrap(wi * repeats, count * repeats), wrap(stop, stop_count)
    return (wrap(start + wi * repeats + stop, start_count + count * repeats + stop_count),)


def cross_transaction(parts, threshold):
    """Relay one core clock window to the MemTile on two broadcast wires."""
    header, wi, count, suffix, suffix_count = parts
    tile = 7 << 25 | 2 << 20
    mask = (1 << 11) | (1 << 12)
    start, stop = 142 + 11, 142 + 12
    core_start, core_stop, core_compare = 124, 125, 5
    configs = [(tile, addr, mask) for addr in (0x34054, 0x34060, 0x34070, 0x34080)]
    configs += [(tile, addr, value) for addr, value in (
        (0x34010 + 4 * 11, core_start), (0x34010 + 4 * 12, core_compare),
        (0x31500, 0), (0x31508, core_start), (0x31520, 0), (0x31580, threshold),
        (0x31500, core_start | core_stop << 8),
    )]
    configs += [(OBSERVER, addr, mask) for addr in
                (0x94050, 0x94060, 0x94070, 0x94080, 0x94090, 0x940A0, 0x940B0, 0x940C0)]
    configs += [(OBSERVER, addr, value) for addr, value in (
        (0x91000, 0), (0x91004, 0), (0x91008, 0),
        *((COUNTER_0 + 4 * idx, 0) for idx in range(4)),
        (0x91000, start | stop << 8 | stop * 0x01010000),
        (0x91004, start * 0x0101 | USER1 * 0x01010000),
    )]
    configs.append((tile, 0x34008, core_start))
    finish = [(tile, 0x34008, core_stop), (OBSERVER, 0x94008, USER1)]

    def encode(commands):
        return b"".join(pack("<6I", 0, 0, address | reg, 0, value, 24)
                        for address, reg, value in commands)

    payload = encode(configs) + wi + encode(finish) + suffix
    return (header + pack("<II", len(configs) + count + len(finish) + suffix_count,
                          len(payload) + 16) + payload,)


def boundary_transaction(parts, core_enabled):
    """Timestamp end of core (7,2), Shim C7 and the eight waits together."""
    header, wi, count, suffix, trailing_count = parts
    tile, shim = (7 << 25 | row << 20 for row in (2, 0))
    core_mask, shim_mask = 1 << 11, 1 << 13
    configs = [(tile, addr, core_mask) for addr in (0x34054, 0x34060, 0x34070, 0x34080)]
    configs.append((tile, 0x34010 + 4 * 11, 33 if core_enabled else 0))
    configs += [(shim, addr, shim_mask) for addr in
                (0x34050, 0x34060, 0x34074, 0x34080, 0x34090, 0x340A0, 0x340B4, 0x340C0)]
    configs.append((shim, 0x34010 + 4 * 13, 18))
    configs += [(OBSERVER, addr, core_mask | shim_mask) for addr in
                (0x94050, 0x94060, 0x94070, 0x94080, 0x94090, 0x940A0, 0x940B0, 0x940C0)]
    configs += [(OBSERVER, addr, 0) for addr in (0x91000, 0x91004, 0x91008,
                                                0x91020, 0x91024, 0x91028, 0x9102C)]
    windows = (153, 155, USER1)
    controls = tuple(USER0 | end << 8 for end in windows)
    configs += [(OBSERVER, 0x91000, controls[0] | controls[1] << 16),
                (OBSERVER, 0x91004, controls[2] | 153 * 0x01010000),
                (OBSERVER, 0x94008, USER0)]
    prologue = b"".join(pack("<6I", 0, 0, tile | addr, 0, value, 24)
                        for tile, addr, value in configs)
    payload = prologue + wi + write(0x94008, USER1) + suffix
    return (header + pack("<II", len(configs) + count + 1 + trailing_count, len(payload) + 16) + payload,)


def monotonic_ns():
    return clock_gettime_ns(CLOCK_MONOTONIC_RAW)


def run(image, txns, calls, warmup, bracket, cross_domain, boundaries):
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

        bindings, views = zip(*(make_buffer(size) for size in (a.nbytes, b.nbytes, 2 * 512 * 7680, 64, 64)))
        np.copyto(views[0], a)
        np.copyto(views[1], b)
        views[3].view(np.uint32)[:2] = read_request(COUNTER_0, 4, request_id=9, reply_id=10)
        response = views[4].view(np.uint32)
        for binding in bindings[:4]:
            ctx.flush_range(*binding)
        executables = {}
        installed = {}
        for n, sequence in txns.items():
            handles = []
            for txn in sequence:
                if txn not in installed:
                    eid = ctx.create_executable(image, txn, "MLIR_AIE")
                    stack.callback(ctx.release_executable, eid)
                    installed[txn] = eid, ctx.lookup_export(eid, "MLIR_AIE")
                handles.append(installed[txn])
            executables[n] = handles

        if cross_domain:
            orders = ((100000, 400000, 2000000, 400000, 100000),)
        elif boundaries:
            orders = ((1, 0, 0, 1),)
        else:
            orders = ORDERS
        for series, order in enumerate(orders):
            for block, repeats in enumerate(order):
                samples = []
                for i in range(warmup + calls):
                    response.fill(CANARY)
                    ctx.flush_range(*bindings[4])
                    start = monotonic_ns()
                    work = executables[repeats]
                    ctx.dispatch(*work[0], bindings)
                    queued = monotonic_ns()
                    ctx.synchronize()
                    after_start = monotonic_ns()
                    if bracket:
                        ctx.dispatch(*work[1], bindings)
                        ctx.synchronize()
                        before_stop = monotonic_ns()
                        ctx.dispatch(*work[2], bindings)
                        ctx.synchronize()
                    done = monotonic_ns()
                    ctx.invalidate_range(*bindings[2])
                    visible = monotonic_ns()
                    ctx.invalidate_range(*bindings[4])
                    words = response.tolist()
                    for offset in (0, 8):
                        decode_reply(words[offset:offset + 8], 4, reply_id=10, canary=CANARY)
                    cycles, count, starts, ends = words[1:5]
                    assert 0 < cycles < 0x80000000 and words[2:5] == words[10:13], words
                    if boundaries:
                        core, shim, tct, marker = words[1:5]
                        assert marker == repeats and 0 < shim < tct, words
                        if repeats:
                            assert 0 < core < shim and core == words[9], words
                        else:
                            assert words[9] > core > tct, words
                    elif cross_domain and repeats == 2000000:
                        assert count == 0 and words[9] > cycles and (starts, ends) == (1, 1), words
                    else:
                        assert words[9] == cycles and (starts, ends) == (1, 1), words
                        assert count == (1 if cross_domain else 30 * repeats), words
                    digest = sha256(views[2]).hexdigest()
                    assert digest == ORACLE, digest
                    if i >= warmup:
                        sample = dict(cycles=cycles, hrx_raw_ns=done-start, submit_raw_ns=queued-start,
                                      invalidate_raw_ns=visible-done, direct_lower_ghz=cycles/(done-start))
                        if boundaries:
                            sample = dict(hrx_raw_ns=done-start, submit_raw_ns=queued-start,
                                          invalidate_raw_ns=visible-done, core_cycles=core, shim_c7_cycles=shim,
                                          tct_cycles=tct, tct_minus_shim_cycles=tct-shim)
                            if repeats:
                                sample["shim_minus_core_cycles"] = shim-core
                        if bracket:
                            sample.update(start_bracket_ns=after_start-start, stop_bracket_ns=done-before_stop,
                                          work_interval_ns=before_stop-after_start,
                                          upper_effective_ghz=cycles/(before_stop-after_start))
                        samples.append(sample)
                        print(json.dumps(dict(series=series, block=block, repeats=repeats, call=i-warmup,
                                              **({"core_marker": marker} if boundaries else
                                                 {"core_threshold_cycles": repeats, "compare_events": count} if cross_domain else
                                                 {"b_bds": count}),
                                              output_sha256=digest, **sample)), flush=True)
                print(json.dumps(dict(series=series, block=block, repeats=repeats,
                                      medians={k: median(s[k] for s in samples) for k in samples[0]})), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, default=PROBE)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--calls", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--check-only", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--bracket", action="store_true", help="bracket START and STOP in separate dispatches")
    modes.add_argument("--cross-domain", action="store_true", help="compare a core cycle threshold to MemTile cycles")
    modes.add_argument("--boundaries", action="store_true", help="read final core, Shim C7 and TCT in the same dispatch")
    args = parser.parse_args()
    if args.calls < 1 or args.warmup < 0:
        parser.error("calls must be positive and warmup nonnegative")
    archive = (WORK / "aie2p-counter-wi-overlap/probe") if args.boundaries and args.probe == PROBE else args.probe
    image, probe, wi = (p.read_bytes() for p in (archive / "final.xclbin", archive / "insts.bin", args.reference))
    image_hash, probe_hash, wi_hash = (sha256(data).hexdigest() for data in (image, probe, wi))
    assert wi_hash == WI_TXN_HASH and (args.boundaries or probe_hash == MEMTILE_TXN_HASH)
    parts = transaction_parts(probe, wi)
    if args.boundaries:
        txns = {enabled: boundary_transaction(parts, bool(enabled)) for enabled in (1, 0)}
    elif args.cross_domain:
        txns = {n: cross_transaction(parts, n) for n in (100000, 400000, 2000000)}
    else:
        txns = {n: transaction(parts, n, args.bracket) for n in sorted(set(ORDERS[0]))}
    print(json.dumps(dict(image=image_hash, original_wi=wi_hash,
                          bracket=args.bracket, cross_domain=args.cross_domain, boundaries=args.boundaries, transactions={n: [dict(size=len(t), sha256=sha256(t).hexdigest()) for t in seq]
                                                               for n, seq in txns.items()})), flush=True)
    if not args.check_only:
        run(image, txns, args.calls, args.warmup, args.bracket, args.cross_domain, args.boundaries)


if __name__ == "__main__":
    main()
