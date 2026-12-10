"""Smoke-check the generic distribution in an isolated Noble userland."""

from importlib.util import find_spec
import json
from pathlib import Path
import re

from check_bf16_highest import OUTPUT, QUESTION, run, server

TINY = "/models/stories15M-q4_0.gguf"
QWEN = "/models/Qwen3.gguf"
SAFE2 = "/models/Olala-Safe2.gguf"
BF16 = "/models/Olala-BF16.gguf"
GENERATION = ["--backend", "cpu", "--context", "1024", "--max-tokens", "16", "--temperature", "0"]


def check_catalog():
    search = run("generic-search", "model", "search", "qwen3")
    assert "qwen3:1.7b-Q8_0" in search, search
    availability = json.loads(run("generic-model-info", "model", "info", "qwen3:1.7b-Q8_0"))["compatibility"]
    assert availability == {"cpu": "validated", "hybrid": "unsupported"}, availability
    run("no-generic-pull", "model", "pull", "olala", "--quantization", "Q4_K_M", "--yes",
        error="no verified download")
    run("generic-import", "model", "import", TINY, "--name", "fixture")
    assert "fixture\t" in run("generic-list", "model", "list")
    run("generic-remove", "model", "remove", "fixture", "--yes")
    assert "fixture\t" not in run("generic-list-removed", "model", "list")


def check_inference():
    qwen = ["--model", QWEN, *GENERATION, "--reasoning", "disabled"]
    conversation = run("generic-run", "run", *qwen, input_text=(
        "Je m’appelle Camille. Salue-moi en une phrase.\n"
        "Quel est mon prénom ? Réponds uniquement par le prénom.\n"
        "/exit\n"
    ))
    assert conversation.count("Prompt:") == 2 and re.search(r"(?m)^> Camille[.!]?\s*$", conversation), conversation
    for label, model in (("safe2", SAFE2), ("bf16", BF16)):
        reply = run(f"generic-chat-{label}", "chat", "--model", model, *GENERATION,
                    "--reasoning", "disabled", input_text=QUESTION + "\n/exit\n")
        assert "Paris" in reply and "Exiting" in reply, reply
    result = run("generic-bench", "bench", *qwen)
    assert "Prompt:" in result and "Generation:" in result, result
    with server("generic-serve", *qwen, request_timeout=30) as request:
        with request("/v1/models") as response:
            alias = json.load(response)["data"][0]["id"]
        assert alias == "qwen3:1.7b-Q8_0", alias
        with request("/v1/chat/completions", {
            "model": alias, "messages": [{"role": "user", "content": QUESTION}],
            "stream": True, "max_tokens": 16,
        }) as response:
            assert "text/event-stream" in response.headers["Content-Type"]
            output = response.read().decode()
        events = [line[6:].strip() for line in output.splitlines() if line.startswith("data: ")]
        assert events[-1] == "[DONE]" and len(events) > 2, output
        answer = "".join(choice["delta"].get("content") or "" for event in events[:-1]
                         for choice in json.loads(event)["choices"])
        assert "Paris" in answer, output
        with request("/v1/chat/completions", {
            "model": alias, "messages": [{"role": "user", "content": "Compte : 1, 2,"}],
            "max_tokens": 1,
        }) as response:
            limited = json.load(response)
        assert limited["usage"]["completion_tokens"] == 1, limited
        assert limited["choices"][0]["finish_reason"] == "length", limited
        (OUTPUT / "generic-serve.sse").write_text(output)


if __name__ == "__main__":
    assert not Path("/dev/accel").exists()
    assert all(find_spec(name) is None for name in ("numpy", "ml_dtypes"))
    doctor = run("generic-doctor", "doctor")
    assert "linux-x86_64-generic" in doctor and "GGML selected libggml-cpu-" in doctor, doctor
    assert "NPU: unavailable" in doctor, doctor
    run("generic-no-hybrid", "run", "--backend", "hybrid", error="hybrid XDNA2 is unavailable")
    check_catalog()
    check_inference()
    print("PASS generic doctor, model, run, chat, serve, bench on Noble", flush=True)
