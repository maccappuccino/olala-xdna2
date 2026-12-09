"""Use the full AIE array in two successive phases of Olala recurrence."""

import numpy as np
from ml_dtypes import bfloat16

from aie.helpers.taplib import TensorAccessPattern
from aie.dialects.aie import DMAChannelDir
from aie.iron import (Acquire, Bd, Buffer, DmaChannel, Flow, Lock, ObjectFifo, Release,
                      Runtime, TileDma, Worker)
from aie.iron.controlflow import range_
from aie.iron.device import Tile


BLOCKS, PROJECTION, SIDECAR, STATIC, PHASE = 16, 7680, 3488, 1280, 640
PARAMETERS = STATIC + BLOCKS * PHASE
KEYS, BC, PACKET, RECORDS = 9216, 8192, 256, 32


def bf(words):
    return np.ndarray[(words,), np.dtype[bfloat16]]


def fp(words):
    return np.ndarray[(words,), np.dtype[np.float32]]


def linear(size, offset, length):
    return TensorAccessPattern((1, size), offset, [1, 1, 1, length], [0, 0, 0, 1])


def prepare_resources(waves, lanes, norm_worker, qk_worker, norm, qk, load, unpack, pack):
    if lanes != 8:
        raise ValueError("the shared phase uses eight Q/K actors")
    total = waves * lanes
    raw = ObjectFifo(bf(BC), depth=1, name="raw")
    shared = ObjectFifo(bf(BC + 128), depth=1, name="shared")
    rms_tile = Tile(1, 5)
    eps = Buffer(fp(1), tile=rms_tile, initial_value=np.array([1e-6], np.float32))
    workers = [Worker(norm_worker, [raw.cons(), shared.prod(), eps, norm], tile=rms_tile)]
    inputs, keys, carries = [], [], []
    for col in range(lanes):
        tile = Tile(col, 2)
        shim = Tile(col, 0)
        coeff = ObjectFifo(fp(PHASE), depth=1, name=f"coeff_{col}")
        out = ObjectFifo(bf(KEYS), depth=1, name=f"keys_{col}")
        carry = ObjectFifo(fp(PHASE), depth=1, name=f"carry_{col}")
        inputs.append(coeff.prod(tile=shim))
        keys.append(out.cons(tile=shim))
        carries.append(carry.cons(tile=shim))
        workers.append(Worker(qk_worker, [shared.cons(), coeff.cons(), out.prod(), carry.prod(),
                                          Buffer(fp(STATIC + PHASE), tile=tile), Buffer(bf(512), tile=tile),
                                          Buffer(fp(64), tile=tile), load, unpack, pack, qk], tile=tile))

    def transfer(projected, coeff, carry_in, panels, carry_out, bc_port, *ports):
        inputs, keys, carries = ports[:lanes], ports[lanes:2 * lanes], ports[2 * lanes:]
        for wave in range(waves):
            for col in range(lanes):
                head = wave * lanes + col
                keys[col].drain(panels, linear(total * BLOCKS * KEYS, head * BLOCKS * KEYS, BLOCKS * KEYS),
                                wait=True)
                carries[col].drain(carry_out, linear(total * PHASE, head * PHASE, PHASE), wait=True)
            bc_port.fill(projected, TensorAccessPattern((128, PROJECTION), 6288, [BLOCKS, 2, 8, 512],
                                                        [8 * PROJECTION, 512, PROJECTION, 1]))
            for col in range(lanes):
                head = wave * lanes + col
                inputs[col].fill(coeff, linear(total * PARAMETERS, head * PARAMETERS, STATIC))
                inputs[col].fill(carry_in, linear(total * PHASE, head * PHASE, PHASE))
                inputs[col].fill(coeff, linear(total * PARAMETERS, head * PARAMETERS + STATIC, BLOCKS * PHASE))

    runtime = Runtime(transfer, [bf(128 * PROJECTION), fp(total * PARAMETERS), fp(total * PHASE),
                                 bf(total * BLOCKS * KEYS), fp(total * PHASE), raw.prod(tile=Tile(1, 0)),
                                 *inputs, *keys, *carries])
    return runtime, workers


def state_resources(waves, lanes, load, run, finish):
    if lanes not in (8, 12, 16):
        raise ValueError("an Olala stage supports 8, 12 or 16 heads per wave")
    total = waves * lanes
    workers, key_ports, private_ports, output_ports = [], [], [], []
    flows, dmas = [], []
    heads_per_col = tuple(1 + (col < lanes - 8) for col in range(8))

    def consume(keys, ready, free, peer, primary, private, output, credit, written, state, load, run, finish):
        for chunk in range(3):
            load(private.acquire(1), state, chunk)
            private.release(1)
        for _ in range_(BLOCKS):
            ready.acquire()
            if primary:
                peer.release()
            side = private.acquire(1)
            credit.acquire()
            run(keys, side, state, output)
            free.release()
            private.release(1)
            written.release()
        for panel in range(RECORDS - BLOCKS):
            credit.acquire()
            finish(state, output, panel)
            written.release()

    for col, heads in enumerate(heads_per_col):
        memtile, shim = Tile(col, 1), Tile(col, 0)
        fragments = 2 * heads
        ingress = Flow(shim, memtile)
        key_ports.append(ingress)
        flows.append(ingress)
        ingress_bds, mem_channels = [], []
        private = ObjectFifo(bf(fragments * SIDECAR), depth=1, name=f"private_{col}")
        private_ports.append(private.prod(tile=shim))
        fragments_in = private.cons().split([i * SIDECAR for i in range(fragments)], tile=memtile,
                                            obj_types=[bf(SIDECAR)] * fragments, depths=[1] * fragments)
        for head in range(heads):
            tile = Tile(col, 2 + 2 * head)
            staging = Buffer(bf(KEYS), tile=memtile)
            free, ready = Lock(memtile, init=1), Lock(memtile, init=0)
            ingress_bds.append(Bd(staging, acquires=[Acquire(free)], releases=[Release(ready)]))
            egress = Flow(memtile, tile)
            flows.append(egress)
            mem_channels.append(DmaChannel(DMAChannelDir.MM2S, egress.endpoint(memtile),
                                           [Bd(staging, acquires=[Acquire(ready)], releases=[Release(free)])]))
            qk = Buffer(bf(KEYS), tile=tile)
            free, ready = Lock(tile, init=2), Lock(tile, init=0)
            peer_ready = Lock(tile, init=0)
            outgoing = Flow(tile, shim)
            flows.append(outgoing)
            output_ports.append(outgoing)
            output_bds = []
            for side, worker_tile in enumerate((tile, Tile(col, 3 + 2 * head))):
                packet = Buffer(fp(PACKET), tile=tile)
                credit, written = Lock(tile, init=1), Lock(tile, init=0)
                output_bds.append(Bd(packet, acquires=[Acquire(written)], releases=[Release(credit)]))
                workers.append(Worker(consume, [qk, ready if side == 0 else peer_ready, free, peer_ready, side == 0,
                                                fragments_in[2 * head + side].cons(), packet, credit, written,
                                                Buffer(fp(4096), tile=worker_tile), load, run, finish],
                                      tile=worker_tile))
            dmas.append(TileDma(tile, [
                DmaChannel(DMAChannelDir.S2MM, egress.endpoint(tile),
                           [Bd(qk, acquires=[Acquire(free, 2)], releases=[Release(ready)])]),
                DmaChannel(DMAChannelDir.MM2S, outgoing.endpoint(tile), output_bds),
            ]))
        mem_channels.append(DmaChannel(DMAChannelDir.S2MM, ingress.endpoint(memtile), ingress_bds))
        dmas.append(TileDma(memtile, mem_channels))

    def transfer(panels, operands, state_in, state_out, *ports):
        private = ports
        for wave in range(waves):
            start = wave * lanes
            for flow in output_ports:
                flow.drain(state_out, tap=TensorAccessPattern((total * 2 * RECORDS, PACKET),
                                                               start * 2 * RECORDS * PACKET,
                                                               [1, RECORDS, 2, PACKET],
                                                               [0, PACKET, RECORDS * PACKET, 1]), wait=True)
                start += 1
            start = wave * lanes
            for heads, fifo, qk in zip(heads_per_col, private, key_ports, strict=True):
                offset = (start * 2 * RECORDS + BLOCKS) * PACKET
                for chunk in (0, 1744, 2352):
                    fifo.fill(state_in, TensorAccessPattern((total * 2 * RECORDS, PACKET), offset + chunk,
                                                            [1, 1, heads * 2, SIDECAR // 2],
                                                            [0, 0, RECORDS * PACKET, 1]))
                qk.fill(panels, tap=TensorAccessPattern((total * BLOCKS, KEYS), start * BLOCKS * KEYS,
                                                       [1, BLOCKS, heads, KEYS], [0, KEYS, BLOCKS * KEYS, 1]))
                fifo.fill(operands, TensorAccessPattern((total * BLOCKS, 2 * SIDECAR), start * BLOCKS * 2 * SIDECAR,
                                                        [1, BLOCKS, heads, 2 * SIDECAR],
                                                        [0, 2 * SIDECAR, BLOCKS * 2 * SIDECAR, 1]))
                start += heads

    state = fp(total * 2 * RECORDS * PACKET)
    runtime = Runtime(transfer, [bf(total * BLOCKS * KEYS), bf(total * BLOCKS * 2 * SIDECAR),
                                 state, state, *private_ports])
    for flow in flows:
        runtime.add_flow(flow)
    for dma in dmas:
        runtime.add_tile_dma(dma)
    return runtime, workers
