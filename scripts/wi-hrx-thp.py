#!/usr/bin/env python3
"""Reproduce the fixed Wi K256 INT16 image and inspect its three HRX BOs."""

import argparse
from collections import Counter
from contextlib import ExitStack
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
from statistics import median
from struct import unpack as u64
from time import monotonic, perf_counter_ns, sleep


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / ".work/int8-wi-bands/artifacts/abba-cursor-bands-cursor"
XCLBIN_SHA256 = "878f20aaa9889c03e6362f618cba9619f17db99f8c4a994376c1f185e73b7060"
TXN_SHA256 = "4dbd6694d8e00229476a4e64aeefd61f3c120a927c7e00eca2410ca6bcd91061"
OUTPUT_SHA256 = "ebbe44bca91120a12a29ccb90a43f9ec06b47e82d133210330fc4264abcac2a4"
BF16_SHA256 = "ce042083a70651446620551f875c6b1b2c8590b8fcf7c92f656608529f724afb"
THP = Path("/sys/kernel/mm/transparent_hugepage")
SIZE_2M = 2 * 1024**2
SMAPS_FIELDS = {"KernelPageSize", "MMUPageSize", "Rss", "AnonHugePages",
                "ShmemPmdMapped", "FilePmdMapped", "THPeligible", "VmFlags"}


def policy():
    return {name: (THP / name).read_text().strip() for name in
            ("shmem_enabled", "hugepages-2048kB/shmem_enabled")}


def mapping_for(address, entries):
    mapping = {}
    for line in entries:
        header = re.match(r"^([0-9a-f]+)-([0-9a-f]+) ", line)
        if header:
            if mapping:
                return mapping
            if int(header[1], 16) <= address < int(header[2], 16):
                mapping["vma"] = line
        elif mapping:
            field, _, value = line.partition(":")
            if field in SMAPS_FIELDS:
                mapping[field] = value.strip()
    return mapping


def audit_physical(path):
    """Count complete 2 MiB THPs in a live allocation report, without printing PFNs."""
    allocation = json.loads(path.read_text().splitlines()[0])
    if allocation["stage"] != "allocation":
        raise ValueError("expected the allocation report of a live Wi process")
    page_size = os.sysconf("SC_PAGE_SIZE")
    pages_2m = SIZE_2M // page_size
    with (
        open(f"/proc/{allocation['pid']}/pagemap", "rb", buffering=0) as pagemap,
        open("/proc/kpageflags", "rb", buffering=0) as flags_file,
    ):
        objects = dict(allocation["bos"])
        if allocation.get("context_heap_candidate"):
            objects["context_heap_candidate"] = allocation["context_heap_candidate"]
        for name, bo in objects.items():
            address = int(bo["address"], 16)
            map_info = mapping_for(address, Path(f"/proc/{allocation['pid']}/smaps").read_text().splitlines())
            if map_info.get("vma") != bo["smaps"].get("vma") or not map_info.get("vma"):
                raise RuntimeError(f"{name}: live mapping differs from the allocation report")
            count = (bo["bytes"] + page_size - 1) // page_size
            pagemap.seek(address // page_size * 8)
            entries = u64(f"={count}Q", pagemap.read(count * 8))
            pfns = [entry & ((1 << 55) - 1) for entry in entries if entry >> 63]
            if len(pfns) != count or not all(pfns):
                print(json.dumps(dict(bo=name, status="unobservable", pages=count,
                                      present_entries=len(pfns), nonzero_pfns=sum(bool(pfn) for pfn in pfns),
                                      thp_backed_base_pages=None, full_2m_thp_folios=None)))
                continue
            flags = {}
            for pfn in pfns:
                flags_file.seek(pfn * 8)
                flags[pfn], = u64("=Q", flags_file.read(8))
            head, tail, thp = (1 << bit for bit in (15, 16, 22))
            full = 0
            for index, pfn in enumerate(pfns):
                if pfn % pages_2m or flags[pfn] & (thp | head) != (thp | head):
                    continue
                chunk = pfns[index:index + pages_2m]
                if chunk != list(range(pfn, pfn + pages_2m)):
                    continue
                if all(flags[sub] & (thp | tail) == (thp | tail) for sub in chunk[1:]):
                    flags_file.seek((pfn + pages_2m) * 8)
                    next_flags, = u64("=Q", flags_file.read(8))
                    full += not bool(next_flags & tail)
            print(json.dumps(dict(bo=name, base_page_bytes=page_size, pages=count,
                                  thp_backed_base_pages=sum(bool(flags[pfn] & thp) for pfn in pfns),
                                  full_2m_thp_folios=full)))


def audit_alloc_trace(report_path, trace_path):
    """Attribute allocator orders to the exact HRX BO allocation windows."""
    allocation = next(row for row in map(json.loads, report_path.read_text().splitlines())
                      if row["stage"] == "allocation")
    page_size = os.sysconf("SC_PAGE_SIZE")
    events = []
    for block in re.split(r"\n\s*\n", trace_path.read_text()):
        match = re.search(
            r"\b(\d+)\.(\d{9}):\s+kmem:mm_page_alloc:.*pfn=(0x[0-9a-f]+).*order=(\d+)",
            block,
        )
        if (match and int(match[3], 16) and "drm_gem_get_pages+" in block
                and "shmem_read_folio_gfp+" in block and "shmem_alloc_folio+" in block):
            events.append((int(match[1]) * 10**9 + int(match[2]), int(match[4])))
    for name, bo in allocation["bos"].items():
        counts = Counter(order for stamp, order in events if bo["alloc_start_ns"] <= stamp <= bo["map_end_ns"])
        observed = sum((page_size << order) * count for order, count in counts.items())
        expected = (bo["bytes"] + page_size - 1) // page_size * page_size
        print(json.dumps(dict(bo=name, status="complete" if observed == expected else "unobservable",
                              expected_bytes=expected, observed_bytes=observed,
                              allocation_orders=dict(sorted(counts.items())))))


def measure(args):
    import numpy as np
    from aie.utils.hostruntime.hrxruntime import context as hrx

    start = perf_counter_ns()
    wi = runpy.run_path(str(ROOT / "scripts/mamba-int8-projection.py"))
    assets = argparse.Namespace(
        olala_weights=ROOT / ".work/native-int8-layer0",
        olala_capture=ROOT / ".work/results/flm-shared-expert/routes-m512/m_00_00_in.bin",
    )
    a, _, sa, sb, b_panels = wi["load_olala_operands"](assets, 512, 1536, 7680, 8)
    a_panels = wi["pack"](a, sa, True, 128).reshape(2, 4, -1).transpose(1, 0, 2)
    inputs = [wi["pack_k256_bands"](panels).ravel() for panels in (a_panels, b_panels)]
    host_prepare_ns = perf_counter_ns() - start

    image = (ARTIFACTS / "final.xclbin").read_bytes()
    txn = (ARTIFACTS / "insts.bin").read_bytes()
    if (sha256(image).hexdigest(), sha256(txn).hexdigest()) != (XCLBIN_SHA256, TXN_SHA256):
        raise RuntimeError("the archived Wi image or transaction does not match the reference")
    consumer = ctypes.CDLL(str(ROOT / ".work/int8-consumer/libolala-int8-consumer.so"))
    unpack = consumer.olala_int8_consumer_unpack
    unpack.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
    unpack.restype = ctypes.c_int
    target = np.empty((512, 7680), dtype=np.uint16)

    if args.start_file:
        print(json.dumps(dict(stage="armed", arm=args.arm, pid=os.getpid(), policy=policy())), flush=True)
        deadline = monotonic() + 600
        while not args.start_file.exists() and monotonic() < deadline:
            sleep(0.2)
        if not args.start_file.exists():
            raise TimeoutError("the BO allocation trace was not started")

    initial_policy = policy()
    if args.expect_global and (
        f"[{args.expect_global}]" not in initial_policy["shmem_enabled"]
        or "[within_size]" not in initial_policy["hugepages-2048kB/shmem_enabled"]
    ):
        raise RuntimeError(f"unexpected shmem policy: {initial_policy}")

    start = perf_counter_ns()
    ctx = hrx.HRXContext.get()
    context_ns = perf_counter_ns() - start
    with ExitStack() as stack:
        start = perf_counter_ns()
        exe = ctx.create_executable(image, txn, "MLIR_AIE")
        stack.callback(ctx.release_executable, exe)
        ordinal = ctx.lookup_export(exe, "MLIR_AIE")
        executable_ns = perf_counter_ns() - start
        bindings, views, info = [], [], {}
        for name, data, size in zip(("A", "B", "C"), [*inputs, None],
                                    [*(data.nbytes for data in inputs), target.nbytes], strict=True):
            handle = hrx._handle()
            pointer = ctypes.c_void_p()
            memory = hrx.HRX_MEMORY_TYPE_HOST_VISIBLE | hrx.HRX_MEMORY_TYPE_HOST_CACHED | hrx.HRX_MEMORY_TYPE_DEVICE_VISIBLE
            usage = hrx.HRX_BUFFER_USAGE_DEFAULT | hrx.HRX_BUFFER_USAGE_MAPPING_PERSISTENT
            start = perf_counter_ns()
            hrx._check(hrx.lib.hrx_buffer_allocate(ctx.stream, size, memory, usage, ctypes.byref(handle)),
                       "hrx_buffer_allocate")
            allocation_end = perf_counter_ns()
            stack.callback(ctx.release_buffer, handle)
            start_map = perf_counter_ns()
            hrx._check(hrx.lib.hrx_buffer_map_with_mode(handle, hrx.HRX_MAPPING_MODE_PERSISTENT,
                       hrx.HRX_MAP_READ | hrx.HRX_MAP_WRITE, 0, size, ctypes.byref(pointer)),
                       "hrx_buffer_map_with_mode")
            mapped = perf_counter_ns()
            address = pointer.value
            if address is None:
                raise RuntimeError(f"{name}: HRX returned a null mapping")
            view = np.ctypeslib.as_array((ctypes.c_uint8 * size).from_address(address))
            if data is None:
                view.fill(0)
            else:
                np.copyto(view.view(np.int8), data)
            prepared = perf_counter_ns()
            binding = (handle, 0, size)
            ctx.flush_range(*binding)
            published = perf_counter_ns()
            info[name] = dict(address=hex(address), bytes=size, offset_mod_2M=address % SIZE_2M,
                              alloc_start_ns=start, map_end_ns=mapped,
                              alloc_ns=allocation_end-start, map_ns=mapped-start_map,
                              alloc_map_ns=(allocation_end-start)+(mapped-start_map),
                              populate_ns=prepared-mapped,
                              first_flush_ns=published-prepared)
            bindings.append(binding)
            views.append(view)
        entries = Path("/proc/self/smaps").read_text().splitlines()
        for bo in info.values():
            bo["smaps"] = mapping_for(int(bo["address"], 16), entries)
        heaps = []
        for line in entries:
            extent = re.match(r"^([0-9a-f]+)-([0-9a-f]+) .+ /dev/accel/accel\d+$", line)
            if extent and int(extent[2], 16) - int(extent[1], 16) == 64 * 1024**2:
                address = int(extent[1], 16)
                heaps.append(dict(address=hex(address), bytes=64 * 1024**2,
                                  smaps=mapping_for(address, entries)))
        if initial_policy != policy():
            raise RuntimeError("shmem policy changed during allocation")
        print(json.dumps(dict(stage="allocation", arm=args.arm, pid=os.getpid(), policy=initial_policy,
                              xclbin_sha256=XCLBIN_SHA256, txn_sha256=TXN_SHA256,
                              host_prepare_ns=host_prepare_ns, context_ns=context_ns,
                              executable_ns=executable_ns, bos=info,
                              context_heap_candidate=heaps[0] if len(heaps) == 1 else None)), flush=True)
        if args.hold:
            deadline = monotonic() + args.hold
            while args.release_file and not args.release_file.exists() and monotonic() < deadline:
                sleep(0.2)
            if not args.release_file:
                sleep(args.hold)
            if args.release_file and not args.release_file.exists():
                raise TimeoutError("the live BO audit was not released before its deadline")
        if not args.calls:
            return

        samples = []
        for call in range(args.warmup + args.calls):
            start = perf_counter_ns()
            ctx.flush_range(*bindings[0])
            published = perf_counter_ns()
            ctx.dispatch(exe, ordinal, bindings)
            ctx.synchronize()
            completed = perf_counter_ns()
            ctx.invalidate_range(*bindings[-1])
            visible = perf_counter_ns()
            code = unpack(views[-1].ctypes.data, sa.ctypes.data, sb.ctypes.data, target.ctypes.data, 16, 8, 1)
            consumed = perf_counter_ns()
            if code:
                raise RuntimeError("Wi consumer rejected the result")
            if call >= args.warmup:
                samples.append(dict(flush_a=published-start, hrx=completed-published,
                                    invalidate_c=visible-completed, cpu_readable=visible-start,
                                    consumer=consumed-visible, consumer_ready=consumed-start))
        if sha256(views[-1]).hexdigest() != OUTPUT_SHA256:
            raise RuntimeError("INT16 result mismatch")
        ordered = sha256(target).hexdigest()
        if ordered != BF16_SHA256:
            raise RuntimeError("ordered BF16 result mismatch")
        if initial_policy != policy():
            raise RuntimeError("shmem policy changed during timing")
        print(json.dumps(dict(stage="result", arm=args.arm, calls=len(samples),
                              output_sha256=OUTPUT_SHA256, bf16_sha256=ordered,
                              median_ns={key: median(row[key] for row in samples) for key in samples[0]},
                              samples_ns=samples)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", default="probe")
    parser.add_argument("--calls", type=int, default=40, help="zero only allocates and inspects the BOs")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--hold", type=int, default=0, help="seconds to keep BOs live for a separate PFN audit")
    parser.add_argument("--release-file", type=Path, help="end the live audit when this file appears")
    parser.add_argument("--audit-physical", type=Path, help="read PFN counts from a live allocation report")
    parser.add_argument("--audit-alloc-trace", nargs=2, type=Path, metavar=("REPORT", "PERF_SCRIPT"),
                        help="count shmem order samples during each HRX BO allocation")
    parser.add_argument("--start-file", type=Path, help="wait for this path before opening the HRX context")
    parser.add_argument("--expect-global", choices=("never", "within_size"),
                        help="require the selected global policy and the fixed 2 MiB within_size policy")
    args = parser.parse_args()
    if min(args.calls, args.warmup, args.hold) < 0:
        parser.error("counts and hold duration must be nonnegative")
    if args.release_file and (not args.hold or args.release_file.exists()):
        parser.error("--release-file requires a hold duration and a path that does not exist")
    if args.start_file and args.start_file.exists():
        parser.error("--start-file must not exist before the profiler attaches")
    if args.audit_physical:
        audit_physical(args.audit_physical)
    elif args.audit_alloc_trace:
        audit_alloc_trace(*args.audit_alloc_trace)
    else:
        measure(args)
