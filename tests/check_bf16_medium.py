"""Bounded functional checks for the installed BF16 MEDIUM profile."""

import json
import re
import sys

from check_attention_portable import MODELS, check_dispatch, check_olala, exact_prefill
from check_bf16_highest import COMMON, COUNTERS, OUTPUT, QUESTION, run, server


def check_medium(backend):
    label = f"medium-{backend}"
    options = [*COMMON, "--backend", backend]
    if backend == "hybrid":
        options.extend(["--npu-profile", "bf16-medium"])
    output = run(f"{label}-run", "run", *options, input_text=(
        "Je m’appelle Camille. Salue-moi en une phrase.\n"
        "Quel est mon prénom ? Réponds uniquement par le prénom.\n"
        "/exit\n"
    ))
    assert output.count("Prompt:") == 2 and re.search(r"(?m)^> Camille[.!]?\s*$", output), output
    assert "Exiting" in output, output
    output = run(f"{label}-chat", "chat", *options, input_text=QUESTION + "\n/exit\n")
    assert "Paris" in output and "Exiting" in output, output

    with server(f"{label}-serve", *options) as request:
        with request("/v1/models") as response:
            alias = json.load(response)["data"][0]["id"]
        assert alias == "olala:BF16", alias
        with request("/v1/chat/completions", {
            "model": alias, "messages": [{"role": "user", "content": QUESTION}],
            "max_tokens": 16, "stream": True,
        }) as response:
            assert "text/event-stream" in response.headers["Content-Type"]
            output = response.read().decode()
        events = [line[6:].strip() for line in output.splitlines() if line.startswith("data: ")]
        assert events[-1] == "[DONE]" and len(events) > 2, output
        answers = [choice["delta"].get("content") or "" for event in events[:-1]
                   for choice in json.loads(event)["choices"]]
        assert "Paris" in "".join(answers), output
        (OUTPUT / f"{label}-serve.sse").write_text(output)
        with request("/tokenize", {"content": "La Seine traverse Paris. " * 120}) as response:
            tokens = json.load(response)["tokens"]
        for size in (128, 256):
            with request("/completion", {"prompt": tokens[:size], "n_predict": 2,
                                         "temperature": 0, "cache_prompt": False}) as response:
                reply = json.load(response)
            assert reply["timings"]["prompt_n"] == size and reply["timings"]["predicted_n"] == 2, reply
        exact_prefill(request)
    output = (OUTPUT / f"{label}-serve.log").read_text()
    expected = [("0", "0", "0", "29")] if backend == "hybrid" else []
    assert COUNTERS.findall(output) == expected, output
    if backend == "hybrid":
        assert "Native XDNA 2 mamba-flm:" in output, output
    output = run(f"{label}-bench", "bench", *options)
    assert "Prompt:" in output and "Generation:" in output, output
    assert ("Native XDNA 2 mamba-flm:" in output) == (backend == "hybrid"), output
    print(f"PASS BF16 MEDIUM {backend} run/chat/serve/bench", flush=True)


def check_stable_profiles():
    check_olala()
    for projection, (filename, _, profile, layers) in MODELS.items():
        label = f"{projection}-stable"
        with server(label, "--model", f"/models/{filename}.gguf", "--backend", "hybrid",
                    "--npu-profile", profile, "--context", "2048") as request:
            exact_prefill(request)
        check_dispatch(label, projection, layers, "hybrid", blocks=1)
    print("PASS existing Safe2 / HIGHEST / Qwen3 / Ministral", flush=True)


def main():
    backend = sys.argv[1]
    if backend == "cpu":
        run("doctor-no-npu", "doctor", error="NPU: unavailable")
        run("medium-without-npu", "run", "olala:BF16", "--backend", "hybrid",
            "--npu-profile", "bf16-medium", error="hybrid XDNA2 unavailable")
        run("medium-rejects-safe2", "run", "olala:Q8_0", "--backend", "hybrid",
            "--npu-profile", "bf16-medium", error="is incompatible")
    check_medium(backend)
    if backend == "hybrid":
        check_stable_profiles()


if __name__ == "__main__":
    main()
