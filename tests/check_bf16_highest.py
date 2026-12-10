"""Small functional checks for BF16 HIGHEST inside an installed bundle."""

from contextlib import contextmanager
import json
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request

COMMAND = "/user/.local/bin/llama-xdna2"
BF16 = "/models/Olala-BF16.gguf"
SAFE2 = "/models/Olala-Safe2.gguf"
OUTPUT = Path("/logs")
COMMON = ["--model", BF16, "--context", "2048", "--reasoning", "disabled",
          "--temperature", "0", "--max-tokens", "16"]
QUESTION = "Quelle est la capitale de la France ?"
COUNTERS = re.compile(r"dispatches \{1: (\d+), 128: (\d+), 256: (\d+), 512: (\d+)\}")


def run(label, *args, input_text="", error=None, timeout=55):
    process = subprocess.run([COMMAND, *args], input=input_text, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    (OUTPUT / f"{label}.log").write_text(process.stdout)
    if error:
        assert process.returncode != 0 and error in process.stdout, process
    else:
        assert process.returncode == 0, process
    return process.stdout


def backend_arguments(backend):
    if backend == "hybrid":
        return ["--backend", backend, "--npu-profile", "bf16-highest"]
    return ["--backend", backend]


def check_dispatch(output, backend):
    matches = COUNTERS.findall(output)
    if backend == "hybrid":
        assert matches and sum(map(int, matches[-1])) >= 29, output
        assert "BF16 IRON HIGHEST" in output, output
    else:
        assert not matches and "CPU execution" in output, output


@contextmanager
def server(label, *args, request_timeout=15):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"

    def request(endpoint, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        return urllib.request.urlopen(urllib.request.Request(
            base + endpoint, data=data, headers={"Content-Type": "application/json"}), timeout=request_timeout)

    with (OUTPUT / f"{label}.log").open("w") as log:
        process = subprocess.Popen([COMMAND, "serve", *args, "--port", str(port)],
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 40
            while True:
                try:
                    with request("/health") as response:
                        assert json.load(response)["status"] == "ok"
                    break
                except OSError:
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise
                    time.sleep(0.1)
            yield request
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    assert process.returncode == 0


def check_bf16_server(backend):
    label = f"bf16-serve-{backend}"
    with server(label, *COMMON, *backend_arguments(backend)) as request:
        with request("/v1/models") as response:
            model = json.load(response)["data"][0]["id"]
        with request("/v1/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": QUESTION}],
            "max_tokens": 16, "stream": True,
        }) as response:
            assert "text/event-stream" in response.headers["Content-Type"]
            output = response.read().decode()
        events = [line[6:].strip() for line in output.splitlines() if line.startswith("data: ")]
        assert events[-1] == "[DONE]" and len(events) > 2, output
        content = "".join(choice["delta"].get("content") or "" for event in events[:-1]
                          for choice in json.loads(event).get("choices", []))
        assert "Paris" in content, output
        (OUTPUT / f"{label}.sse").write_text(output)
    check_dispatch((OUTPUT / f"{label}.log").read_text(), backend)


def check_safe2():
    with server("safe2-serve", "--model", SAFE2, "--backend", "hybrid", "--context", "2048") as request:
        with request("/tokenize", {"content": "La Seine traverse Paris. " * 120}) as response:
            tokens = json.load(response)["tokens"]
        for size in (128, 256, 512):
            with request("/completion", {"prompt": tokens[:size], "n_predict": 2,
                                         "temperature": 0, "cache_prompt": False}) as response:
                reply = json.load(response)
            assert reply["timings"]["prompt_n"] == size and reply["timings"]["predicted_n"] == 2, reply
    summary = COUNTERS.findall((OUTPUT / "safe2-serve.log").read_text())
    assert summary == [("0", "29", "29", "29")], summary


def main():
    backend = sys.argv[1]
    if backend == "cpu":
        info = json.loads(run("bf16-info", "model", "info", "olala:BF16"))
        assert info["id"] == "olala:BF16" and info["compatibility"]["cpu"] == "validated"
        run("bf16-requires-profile", "run", "olala:BF16", "--backend", "hybrid",
            error="use --npu-profile bf16-highest")
        run("bf16-selection-rejects-safe2", "run", "olala:Q8_0", "--backend", "hybrid",
            "--npu-profile", "bf16-highest", error="is incompatible")
        run("cpu-rejects-npu-profile", "run", "olala:BF16", "--backend", "cpu",
            "--npu-profile", "bf16-highest", error="requires --backend hybrid")
        run("doctor-no-npu", "doctor", error="NPU: unavailable")
    for action in ("run", "chat"):
        output = run(f"bf16-{action}-{backend}", action, *COMMON, *backend_arguments(backend),
                     input_text=QUESTION + "\n/exit\n")
        assert "Paris" in output and "Exiting" in output, output
        check_dispatch(output, backend)
    check_bf16_server(backend)
    output = run(f"bf16-bench-{backend}", "bench", *COMMON, *backend_arguments(backend))
    assert "Prompt:" in output and "Generation:" in output, output
    check_dispatch(output, backend)
    if backend == "hybrid":
        check_safe2()
    print(f"PASS BF16 {backend} run/chat/serve/bench")


if __name__ == "__main__":
    main()
