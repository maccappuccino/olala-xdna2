"""Publish one Q/K panel in shared L1 for each pair of Olala V32 fragments."""

import numpy as np
from ml_dtypes import bfloat16

from aie.dialects.aie import DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (Acquire, Bd, Buffer, DmaChannel, Flow, Lock, ObjectFifo, Packet, Port, Release,
                      Runtime, TileDma, Transport, Worker)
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


def local_resources(waves, lanes, norm, qk, copy, unpack, pack, load, run, finish, rms_on_peer=False,
                    resident_mixer=False, name=None):
    if lanes not in (8, 12):
        raise ValueError("the local panel layout uses four or six two-head columns")
    total = lanes * waves
    columns = range(2, 2 + lanes // 2)
    destinations = [Tile(col, row) for col in columns for row in (3, 5)]
    rms_tile = destinations[-1] if rms_on_peer else Tile(1, 5)
    raw_transport = Transport.dma(packet=Packet(id=2)) if resident_mixer else None
    raw = ObjectFifo(bf(BC), depth=1, name="bc_ddr", transport=raw_transport)
    broadcast = Flow(rms_tile, destinations[:-1] if rms_on_peer else destinations)
    normalized = Buffer(bf(BC + 128), tile=rms_tile)
    rms_credits = 2 if rms_on_peer else 1
    rms_free, rms_ready = Lock(rms_tile, init=rms_credits), Lock(rms_tile, init=0)
    local_ready = Lock(rms_tile, init=0) if rms_on_peer else None
    epsilon = Buffer(fp(1), tile=rms_tile, initial_value=np.array([1e-6], np.float32))

    def rms_worker(source, target, epsilon, free, ready, kernel):
        panel = source.acquire(1)
        free.acquire()
        kernel(panel, epsilon, target)
        ready.release()
        source.release(1)

    def primary(parameters, normalized, bc_free, bc_ready, qk_panel, peer_ready, peer_free, private, output,
                credit, written, state, local, key, phase, carry_out, copy, unpack, pack, qk, load, run, finish):
        for index in range(2):
            copy(parameters.acquire(1), local, index)
            parameters.release(1)
        unpack(parameters.acquire(1), key, phase)
        parameters.release(1)
        for chunk in range(3):
            load(private.acquire(1), state, chunk)
            private.release(1)
        for _ in range_(BLOCKS):
            copy(parameters.acquire(1), local, 2)
            parameters.release(1)
            bc_ready.acquire()
            peer_free.acquire()
            qk(normalized, local, key, phase, qk_panel)
            peer_ready.release()
            bc_free.release()
            side = private.acquire(1)
            credit.acquire()
            run(qk_panel, side, state, output)
            private.release(1)
            written.release()
        if not resident_mixer:
            pack(key, phase, carry_out.acquire(1))
            carry_out.release(1)
        for index in range(RECORDS - BLOCKS):
            credit.acquire()
            finish(state, output, index)
            written.release()
        if resident_mixer:
            for part in range(2):
                credit.acquire()
                pack(key, phase, output, part)
                written.release()

    def secondary(qk_panel, ready, free, private, output, credit, written, state, load, run, finish, *extra):
        for chunk in range(3):
            load(private.acquire(1), state, chunk)
            private.release(1)
        for _ in range_(BLOCKS):
            if rms_on_peer and extra:
                bc, normalized, epsilon, bc_free, broadcast_ready, local_ready, norm = extra
                panel = bc.acquire(1)
                bc_free.acquire(2)
                norm(panel, epsilon, normalized)
                broadcast_ready.release()
                local_ready.release()
                bc.release(1)
            ready.acquire()
            side = private.acquire(1)
            credit.acquire()
            run(qk_panel, side, state, output)
            free.release()
            private.release(1)
            written.release()
        for index in range(RECORDS - BLOCKS):
            credit.acquire()
            finish(state, output, index)
            written.release()
        if resident_mixer:
            key, phase, pack = extra
            for _ in range(2):
                credit.acquire()
                pack(key, phase, output, 2)
                written.release()

    workers = [] if rms_on_peer else [
        Worker(rms_worker, [raw.cons(), normalized, epsilon, rms_free, rms_ready, norm], tile=rms_tile)]
    flows = [broadcast]
    dmas = [TileDma(rms_tile, [DmaChannel(DMAChannelDir.MM2S, broadcast.endpoint(rms_tile),
                                         [Bd(normalized, acquires=[Acquire(rms_ready)], releases=[Release(rms_free)])])])]
    coeff_ports, private_ports, carry_ports, drains = [], [], [], []
    carry_groups = []
    for group in range(0 if resident_mixer else 2):
        size = lanes // 2
        carry = ObjectFifo(fp(size * PHASE), depth=1, name=f"carry_{group}")
        carry_ports.append(carry.cons(tile=Tile(group, 0)))
        carry_groups.extend(carry.prod().join([i * PHASE for i in range(size)], tile=Tile(group, 1),
                                              obj_types=[fp(PHASE)] * size, depths=[1] * size))
    for column in columns:
        memtile, shim = Tile(column, 1), Tile(column, 0)
        params = ObjectFifo(fp(2 * PHASE), depth=1, name=f"params_{column}")
        coeff_ports.append(params.prod(tile=shim))
        coefficients = params.cons().split([0, PHASE], tile=memtile, obj_types=[fp(PHASE)] * 2, depths=[1] * 2)
        private = ObjectFifo(bf(4 * SIDECAR), depth=1, name=f"private_{column}")
        private_ports.append(private.prod(tile=shim))
        fragments = private.cons().split([k * SIDECAR for k in range(4)], tile=memtile,
                                         obj_types=[bf(SIDECAR)] * 4, depths=[1] * 4)
        for head in range(2):
            index = (column - 2) * 2 + head
            owner, peer = Tile(column, 2 + 2 * head), destinations[index]
            rms = []
            if rms_on_peer and peer == rms_tile:
                bc_panel, bc_free, bc_ready = normalized, rms_free, local_ready
                rms = [raw.cons(), normalized, epsilon, rms_free, rms_ready, local_ready, norm]
            else:
                bc_panel = Buffer(bf(BC + 128), tile=peer)
                bc_free, bc_ready = Lock(peer, init=1), Lock(peer, init=0)
                dmas.append(TileDma(peer, [DmaChannel(DMAChannelDir.S2MM, broadcast.endpoint(peer),
                                                    [Bd(bc_panel, acquires=[Acquire(bc_free)], releases=[Release(bc_ready)])])]))
            qk_panel = Buffer(bf(KEYS), tile=owner)
            key = Buffer(bf(512), tile=owner)
            phase = Buffer(fp(64), tile=owner)
            qk_ready, qk_free = Lock(owner, init=0), Lock(owner, init=1)
            outgoing = Flow(owner, shim)
            drains.append(outgoing)
            flows.append(outgoing)
            output_bds = []
            ports = []
            for _ in range(2):
                packet = Buffer(fp(PACKET), tile=owner)
                credit, written = Lock(owner, init=1), Lock(owner, init=0)
                output_bds.append(Bd(packet, acquires=[Acquire(written)], releases=[Release(credit)]))
                ports.append((packet, credit, written))
            dmas.append(TileDma(owner, [DmaChannel(DMAChannelDir.MM2S, outgoing.endpoint(owner), output_bds)]))
            if resident_mixer:
                carry_destination = key  # The two tail packets use the existing fragment DMA.
                extra = [key, phase, pack]
            else:
                carry_destination = carry_groups[index].prod()
                extra = rms
            workers.append(Worker(primary, [
                coefficients[head].cons(), bc_panel, bc_free, bc_ready, qk_panel, qk_ready, qk_free,
                fragments[head * 2].cons(), *ports[0], Buffer(fp(4096), tile=owner),
                Buffer(fp(STATIC + PHASE), tile=owner), key, phase,
                carry_destination, copy, unpack, pack, qk, load, run, finish], tile=owner))
            workers.append(Worker(secondary, [
                qk_panel, qk_ready, qk_free, fragments[head * 2 + 1].cons(),
                *ports[1], Buffer(fp(4096), tile=peer), load, run, finish, *extra], tile=peer))

    def transfer(projected, resident, operands, state_in, carry_in, state_out, carry_out, bc_port, *ports):
        coeff, private, carries = ports[:lanes // 2], ports[lanes // 2:lanes], ports[lanes:]
        for wave in range(waves):
            first = wave * lanes
            for head, flow in enumerate(drains):
                flow.drain(state_out, tap=TensorAccessPattern((total * 2 * RECORDS, PACKET),
                                                               (first + head) * 2 * RECORDS * PACKET,
                                                               [1, RECORDS, 2, PACKET],
                                                               [0, PACKET, RECORDS * PACKET, 1]), wait=True)
                if resident_mixer:
                    # The output DMA alternates the two fragments. Interleave
                    # the two useful tail packets before the dummy packets in DDR.
                    flow.drain(carry_out, tap=TensorAccessPattern((total, 4 * PACKET), (first + head) * 4 * PACKET,
                                                                 [1, 2, 2, PACKET], [0, PACKET, 2 * PACKET, 1]),
                               wait=True)
            for index, port in enumerate(carries):
                port.drain(carry_out, linear(total * PHASE, (first + index * lanes // 2) * PHASE,
                                             lanes * PHASE // 2), wait=True)
            bc_port.fill(projected, TensorAccessPattern((128, PROJECTION), 6288, [BLOCKS, 2, 8, 512],
                                                        [8 * PROJECTION, 512, PROJECTION, 1]),
                         packet=(0, 2) if resident_mixer else None)
            for index, (params, side) in enumerate(zip(coeff, private, strict=True)):
                head = first + 2 * index
                params.fill(resident, TensorAccessPattern((total, PARAMETERS), head * PARAMETERS,
                                                          [1, 2, 2, PHASE], [0, PHASE, PARAMETERS, 1]))
                params.fill(carry_in, linear(total * PHASE, head * PHASE, 2 * PHASE))
                params.fill(resident, TensorAccessPattern((total, PARAMETERS), head * PARAMETERS + STATIC,
                                                          [1, BLOCKS, 2, PHASE], [0, PHASE, PARAMETERS, 1]))
                offset = (head * 2 * RECORDS + BLOCKS) * PACKET
                for chunk in (0, 1744, 2352):
                    side.fill(state_in, TensorAccessPattern((total * 2 * RECORDS, PACKET), offset + chunk,
                                                            [1, 1, 4, SIDECAR // 2],
                                                            [0, 0, RECORDS * PACKET, 1]))
                if resident_mixer:
                    side.fill(operands, TensorAccessPattern((total * BLOCKS, 2 * SIDECAR),
                                                            (first * BLOCKS + 2 * index) * 2 * SIDECAR,
                                                            [1, BLOCKS, 1, 4 * SIDECAR],
                                                            [0, lanes * 2 * SIDECAR, 0, 1]))
                else:
                    side.fill(operands, TensorAccessPattern((total * BLOCKS, 2 * SIDECAR), head * BLOCKS * 2 * SIDECAR,
                                                            [1, BLOCKS, 2, 2 * SIDECAR],
                                                            [0, 2 * SIDECAR, BLOCKS * 2 * SIDECAR, 1]))

    state = fp(total * 2 * RECORDS * PACKET)
    runtime = Runtime(transfer, [
        bf(128 * PROJECTION), fp(total * PARAMETERS), bf(total * BLOCKS * 2 * SIDECAR),
        state, fp(total * PHASE), state, fp(total * (4 * PACKET if resident_mixer else PHASE)),
        raw.prod(tile=Tile(1, 0), port=Port.dma(1) if resident_mixer else None),
        *coeff_ports, *private_ports, *carry_ports,
    ], name=name)
    for flow in flows:
        runtime.add_flow(flow)
    for dma in dmas:
        runtime.add_tile_dma(dma)
    return runtime, workers
