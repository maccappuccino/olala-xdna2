#!/usr/bin/env python3
"""Derive the measured Wi A/B slot exchange from a placed reference IR."""
import argparse
from itertools import product
from pathlib import Path
import re


def exchange(text, operand, addr, bank, new_addr, new_bank):
    pattern = (rf'(aie.buffer\(%tile_[0-7]_[2-5]\) \{{address = ){addr} : i32, mem_bank = {bank}'
               rf'( : i32, sym_name = "{operand}_[^"]+__buf0"\}} : memref<4096xi8>)')
    changed, total = re.subn(pattern, rf'\g<1>{new_addr} : i32, mem_bank = {new_bank}\2', text)
    assert total == 32
    return changed


def audit_alias(text):
    assert len(re.findall(r'aie.buffer\(%tile_[0-7]_[2-5]\) \{address = 45056 : i32, mem_bank = 2'
                          r' : i32, sym_name = "c_[^"]+"\} : memref<20480xi8>', text)) == 32
    assert text.count("memref<20480xi8> to memref<4096xi32>") == 32

    def footprint(r, c):
        indices = [1024*r+128*c+offset+i for offset in (0, 64, 512, 576) for i in range(64)]
        return ({49152 + 4*i+k for i in indices for k in range(4)},
                {45056 + 2*i+k for i in indices for k in range(2)})

    order = [(0, c) for c in range(4)] + [(r, 0) for r in range(1, 4)] + list(product(range(1, 4), repeat=2))
    for i, producer in enumerate(order):
        for consumer in order[i:]:
            assert footprint(*producer)[1].isdisjoint(footprint(*consumer)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--overlapped-c", action="store_true", help="audit the five-slot C16/C32 lifetime overlap")
    args = parser.parse_args()
    source = args.reference.read_text()
    if args.overlapped_c:
        audit_alias(source)
    changed = exchange(source, "a", 8960, 0, 28672, 1)
    changed = exchange(changed, "b", 28672, 1, 8960, 0)
    assert sum(a != b for a, b in zip(source.splitlines(), changed.splitlines(), strict=True)) == 64
    args.output.write_text(changed)
