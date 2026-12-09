"""Check an exact INT32 split-K merge over the physical AIE2P cascade."""

import json
from pathlib import Path

import aie.iron as iron
from aie.iron import CascadeFlow, ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.device import NPU2, Tile
import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "src/mamba_int8_cascade.cc"
TILE = 64


@iron.jit
def reduce_partials(a: In, b: In, c: Out):
    part = np.ndarray[(TILE * TILE,), np.dtype[np.int32]]
    lhs, rhs, output = [ObjectFifo(part, depth=1, name=name) for name in ("head", "tail", "output")]
    send = ExternalFunction("mamba_cascade_send", source_file=str(SOURCE), arg_types=[part],
                            compile_flags=["-O3", "-DMAMBA_CASCADE_SEND"])
    merge = ExternalFunction("mamba_cascade_reduce", source_file=str(SOURCE), arg_types=[part, part],
                             compile_flags=["-O3", "-DMAMBA_CASCADE_REDUCE"])

    def head(incoming, put):
        put(incoming.acquire(1))
        incoming.release(1)

    def tail(incoming, result, add):
        add(incoming.acquire(1), result.acquire(1))
        incoming.release(1)
        result.release(1)

    producer = Worker(head, [lhs.cons(), send], tile=Tile(0, 3))
    consumer = Worker(tail, [rhs.cons(), output.prod(), merge], tile=Tile(0, 2))
    CascadeFlow(producer, consumer)

    def transfers(a, b, c, a_fifo, b_fifo, c_fifo):
        a_fifo.fill(a)
        b_fifo.fill(b)
        c_fifo.drain(c, wait=True)

    shim = Tile(0, 0)
    runtime = Runtime(transfers, [part, part, part, lhs.prod(tile=shim), rhs.prod(tile=shim),
                                  output.cons(tile=shim)])
    return Program(NPU2(), runtime, workers=[producer, consumer]).resolve_program()


def main():
    rng = np.random.default_rng(42)
    a = rng.integers(-127, 128, (TILE, 1536), dtype=np.int32)
    b = rng.integers(-127, 128, (1536, TILE), dtype=np.int32)
    parts = [a[:, start:start + 768] @ b[start:start + 768] for start in (0, 768)]
    with iron.set_current_device(NPU2()):
        left, right = [iron.tensor(p.ravel(), device="npu") for p in parts]
        out = iron.zeros((TILE * TILE,), dtype=np.int32, device="npu")
        reduce_partials(left, right, out)
        np.testing.assert_array_equal(out.numpy().reshape(TILE, TILE), a @ b)
    print(json.dumps({"shape": [TILE, 1536, TILE], "split_k": [768, 768],
                      "cascade_bytes": parts[0].nbytes, "exact_outputs": TILE * TILE}))


if __name__ == "__main__":
    main()
