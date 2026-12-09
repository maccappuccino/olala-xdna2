"""Generate separate matched AIE2P probe and no-read control graphs."""
from argparse import ArgumentParser

import numpy as np
from aie.dialects import aie
from aie.dialects.aiex import dma_wait, npu_dma_memcpy_nd, npu_write32, runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.iron.controlflow import range_

COLUMN, ROW = 0, 2
REQUEST, RESPONSE = 9, 10
COUNTER = 0x31520
CONTROL = 0x31500
RESET = 0x31508
EVENT = 33
WORDS = np.ndarray[(4,), np.dtype[np.int32]]
PACKET = np.ndarray[(2,), np.dtype[np.int32]]


def generate(read, event):
    with mlir_mod_ctx() as ctx:
        @aie.device(aie.AIEDevice.npu2)
        def device():
            app = aie.tile(COLUMN, 0)
            core = aie.tile(COLUMN, ROW)
            inp = aie.object_fifo("app_in", app, core, 1, WORDS)
            out = aie.object_fifo("app_out", core, app, 1, WORDS)
            emit = aie.external_func("emit_events", [WORDS, WORDS], link_with="events.o")

            shim = aie.tile(2, 0)
            aie.shim_dma_allocation("request", shim, aie.DMAChannelDir.MM2S, 0)
            aie.shim_dma_allocation("response", shim, aie.DMAChannelDir.S2MM, 0)
            aie.packetflow(REQUEST, shim, aie.WireBundle.DMA, 0,
                           dict(dest=core, port=aie.WireBundle.TileControl, channel=0),
                           keep_pkt_header=True)
            aie.packetflow(RESPONSE, core, aie.WireBundle.TileControl, 0,
                           dict(dest=shim, port=aie.WireBundle.DMA, channel=0),
                           keep_pkt_header=True)

            @aie.core(core, stack_size=768)
            def worker():
                for _ in range_(0xFFFFFFFF):
                    a = inp.acquire(aie.ObjectFifoPort.Consume, 1)
                    b = out.acquire(aie.ObjectFifoPort.Produce, 1)
                    emit(a, b)
                    inp.release(aie.ObjectFifoPort.Consume, 1)
                    out.release(aie.ObjectFifoPort.Produce, 1)

            @runtime_sequence(WORDS, WORDS, PACKET, PACKET)
            def sequence(a, b, request, response):
                npu_write32(CONTROL, 0, column=COLUMN, row=ROW)
                npu_write32(RESET, 0, column=COLUMN, row=ROW)
                npu_write32(COUNTER, 0, column=COLUMN, row=ROW)
                npu_write32(CONTROL, event | (event << 8), column=COLUMN, row=ROW)
                npu_dma_memcpy_nd(metadata=out, bd_id=1, mem=b,
                                  sizes=[1, 1, 1, 4], issue_token=True)
                npu_dma_memcpy_nd(metadata=inp, bd_id=0, mem=a, sizes=[1, 1, 1, 4])
                dma_wait(out)
                if read:
                    npu_dma_memcpy_nd(metadata="response", bd_id=1, mem=response,
                                      sizes=[1, 1, 1, 2], issue_token=True)
                    npu_dma_memcpy_nd(metadata="request", bd_id=0, mem=request,
                                      sizes=[1, 1, 1, 2])
                    dma_wait("response")
        if not ctx.module.operation.verify():
            raise RuntimeError("Invalid probe IR")
        print(ctx.module)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--no-read", action="store_true")
    parser.add_argument("--event", type=int, default=EVENT)
    args = parser.parse_args()
    if not 0 <= args.event < 128:
        parser.error("core event must be a seven-bit ID")
    generate(not args.no_read, args.event)
