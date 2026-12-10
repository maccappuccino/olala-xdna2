"""Start the historical resident worker for the lifetime of one llama.cpp process."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

WORKER_CPUS = (0, 1, 2, 4)
START_WORKER = """
import os, runpy, sys
os.sched_setaffinity(0, {0, 1, 2, 4})
source = sys.argv.pop(1)
sys.path.insert(0, os.path.dirname(source))
runpy.run_path(source, run_name="__main__")
"""


def stop(process, grace):
    if process.poll() is not None:
        return
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run(prefix, model, command):
    import ml_dtypes  # noqa: F401
    import numpy  # noqa: F401

    if not set(WORKER_CPUS) <= os.sched_getaffinity(0):
        raise RuntimeError("resident profile requires affinity to CPUs 0, 1, 2 and 4")
    share = prefix / "share/olala"
    worker_path = share / "resident/mamba-live-worker.py"
    programs = share / "programs/resident"
    libraries = prefix / "lib"
    transfer = dict(os.environ, HRX_LIBHRX=str(libraries / "libhrx.so.0"), OMP_WAIT_POLICY="PASSIVE",
                    GOMP_SPINCOUNT="0", OMP_PROC_BIND="close", OMP_PLACES="{0},{2},{4},{1}",
                    OPENBLAS_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="llama-xdna2-resident-") as directory:
        address = Path(directory) / "w.sock"
        if len(os.fsencode(address)) >= 108:
            raise RuntimeError("the temporary directory path is too long for the resident worker socket")
        worker = subprocess.Popen(
            [sys.executable, "-IB", "-c", START_WORKER, str(worker_path),
             "--socket", str(address), "--model", model, "--wo-mode", "resident",
             "--wo-artifacts", str(programs), "--projection-batch", "512", "--m512-transfer", "both",
             "--projection-bundle", str(programs / "wi"), "--output-bundle", str(programs / "wo"),
             "--artifacts", str(programs), "--private-library", str(libraries / "libmamba-private.so"),
             "--ggml-library", str(libraries / "libmamba-layer-native.so"),
             "--state-library", str(libraries / "libmamba-live-state.so"),
             "--selective-library", str(libraries / "libmamba-phase-selective.so"),
             "--cpus", "0", "2", "4", "1"],
            stdout=sys.stderr, env=transfer, start_new_session=True,
        )
        engine = None
        interrupted = None

        def forward(signum, _):
            nonlocal interrupted
            interrupted = signum
            if engine is not None and engine.poll() is None:
                engine.send_signal(signum)

        handlers = {sig: signal.signal(sig, forward) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            deadline = time.monotonic() + 25
            while not address.is_socket():
                if interrupted is not None:
                    return 128 + interrupted
                if worker.poll() is not None:
                    raise RuntimeError(f"resident worker exited before readiness ({worker.returncode})")
                if time.monotonic() >= deadline:
                    raise RuntimeError("resident worker did not report readiness")
                time.sleep(0.05)
            env = dict(os.environ, OLALA_XDNA2_EXPERIMENTAL_MAMBA_MIXER=str(address),
                       OLALA_XDNA2_EXPERIMENTAL_MAMBA_LOCAL_WAIT="1",
                       OLALA_XDNA2_EXPERIMENTAL_MAMBA_LARGE_BATCH="512",
                       OLALA_XDNA2_EXPERIMENTAL_MAMBA_NATIVE_PROJECTIONS="1")
            engine = subprocess.Popen(command, env=env)
            if interrupted is not None:
                engine.send_signal(interrupted)
            result = engine.wait()
            return result if result >= 0 else 128 - result
        finally:
            if engine is not None:
                stop(engine, 0)
            stop(worker, 0 if not address.exists() else 1)
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


if __name__ == "__main__":
    try:
        sys.exit(run(Path(sys.argv[1]), sys.argv[2], sys.argv[3:]))
    except ModuleNotFoundError as error:
        sys.exit(f"bf16-resident requires numpy and ml_dtypes in its Python environment: {error}")
    except (OSError, RuntimeError) as error:
        sys.exit(f"bf16-resident: {error}")
