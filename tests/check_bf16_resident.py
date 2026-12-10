"""Short isolated checks of the resident frontends and previous profiles."""

import json
import re
import sys

from check_attention_portable import exact_prefill
from check_bf16_highest import COMMON, COUNTERS, OUTPUT, QUESTION, run, server
from check_bf16_medium import check_stable_profiles

OPTIONS = [*COMMON, "--backend", "hybrid", "--npu-profile", "bf16-resident"]


def counts(output):
    return [record["counts"] for line in output.splitlines() if line.startswith('{"kind": "mamba_live_client",')
            for record in [json.loads(line)]]


def check_resident():
    response = run("resident-run", "run", *OPTIONS, input_text=(
        "Je m’appelle Camille. Salue-moi en une phrase.\n"
        "Quel est mon prénom ? Réponds uniquement par le prénom.\n/exit\n"
    ))
    assert "mamba_live_ready" in response and "Exiting" in response, response
    assert response.count("Prompt:") == 2 and re.search(r"(?m)^> Camille[.!]?\s*$", response), response
    response = run("resident-chat", "chat", *OPTIONS, input_text=QUESTION + "\n/exit\n")
    assert "Paris" in response and "Exiting" in response and "mamba_live_ready" in response, response
    output = run("resident-bench", "bench", *OPTIONS, timeout=130)
    assert "Prompt:" in output and "Generation:" in output, output
    assert any(row["requests"] >= 29 and row["causal_windows"] >= 116 and not row.get("errors")
               for row in counts(output)), output

    with server("resident-serve", *OPTIONS, request_timeout=100) as request:
        exact_prefill(request)
        with request("/v1/chat/completions", {
            "model": "olala:BF16", "messages": [{"role": "user", "content": QUESTION}],
            "max_tokens": 16, "stream": True,
        }) as response:
            assert "text/event-stream" in response.headers["Content-Type"]
            output = response.read().decode()
        events = [line[6:].strip() for line in output.splitlines() if line.startswith("data: ")]
        assert events[-1] == "[DONE]" and len(events) > 2, output
        answer = "".join(choice["delta"].get("content") or "" for event in events[:-1]
                         for choice in json.loads(event)["choices"])
        assert "Paris" in answer, output
        (OUTPUT / "resident-serve.sse").write_text(output)
    output = (OUTPUT / "resident-serve.log").read_text()
    assert any(row["requests"] >= 29 and row["causal_windows"] >= 116 and not row.get("errors")
               for row in counts(output)), output
    print("PASS resident run/chat/serve/bench and clean server shutdown", flush=True)


def check_stable():
    check_stable_profiles()
    with server("medium-stable", *COMMON, "--backend", "hybrid",
                "--npu-profile", "bf16-medium") as request:
        exact_prefill(request)
    output = (OUTPUT / "medium-stable.log").read_text()
    assert "Native XDNA 2 mamba-flm:" in output and COUNTERS.findall(output) == [("0", "0", "0", "29")], output
    print("PASS existing MEDIUM", flush=True)


def check_cpu():
    run("doctor-no-npu", "doctor", error="NPU: unavailable")
    run("resident-without-npu", "run", "olala:BF16", "--backend", "hybrid",
        "--npu-profile", "bf16-resident", error="hybrid XDNA2 unavailable")
    result = run("resident-cpu-control", "chat", *COMMON, "--backend", "cpu",
                 input_text=QUESTION + "\n/exit\n")
    assert "Paris" in result and "CPU execution" in result and "mamba_live_ready" not in result, result
    print("PASS CPU without NPU and explicit resident rejection", flush=True)


if __name__ == "__main__":
    {"cpu": check_cpu, "hybrid": check_resident, "stable": check_stable}[sys.argv[1]]()
