"""Read an AIE trace through an explicit host buffer on a diagnostic image."""

from pathlib import Path

def capture(specialized, config, *operands):
    image, instructions = specialized.compile()
    return capture_image(image, instructions, Path(image).parent / "input_with_addresses.mlir", config, *operands)


def capture_image(image, instructions, mlir, config, *operands):
    import aie.iron as iron
    from aie.utils import DefaultNPURuntime
    from aie.utils.npukernel import NPUKernel
    import numpy as np

    trace = iron.zeros((config.trace_size,), dtype=np.int8, device="npu")
    program = NPUKernel(image, instructions, num_host_bos=len(operands) + 1)
    DefaultNPURuntime.load_and_run(program, [*operands, trace])
    words = trace.numpy().view(np.uint32)
    if not np.any(words):
        raise RuntimeError("The explicit HRX trace buffer remained empty")
    config.write_trace(words)
    return config.trace_to_json(str(mlir), str(Path(config.trace_file).with_suffix(".json")))


def summarize(path):
    """Report paired core event durations while excluding partial intervals."""
    from collections import defaultdict
    import json
    from statistics import median

    trace = json.loads(Path(path).read_text())
    first, last = None, None
    pending, durations = {}, defaultdict(list)
    markers, computation = {}, []
    for event in trace:
        if "ts" not in event:
            continue
        time = event["ts"]
        first = time if first is None else min(first, time)
        last = time if last is None else max(last, time)
        name = event["name"]
        core = event.get("pid")
        key = (core, event.get("tid"), name)
        if event["ph"] == "B":
            pending[key] = time
            if name == "INSTR_EVENT_0":
                markers[core] = time
            elif name == "INSTR_EVENT_1" and core in markers:
                computation.append(time - markers.pop(core))
        elif event["ph"] == "E" and key in pending:
            durations[name].append(time - pending.pop(key))
    if computation:
        durations["event0_to_event1"] = computation
    return {
        "span_cycles": last - first if first is not None else 0,
        "events": {
            name: {"count": len(values), "total_cycles": sum(values),
                   "median_cycles": median(values), "max_cycles": max(values)}
            for name, values in durations.items()
        },
    }
