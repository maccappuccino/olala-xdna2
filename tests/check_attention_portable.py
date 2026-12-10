"""Short isolated checks of the portable attention profiles and Olala dispatches."""

import json
import re
import sys

from check_bf16_highest import BF16, COUNTERS, OUTPUT, QUESTION, check_safe2, run, server

MODELS = {
    "qwen": ("Qwen3", "qwen3:1.7b-Q8_0", "qwen3-qo", 28),
    "ministral": ("Ministral", "ministral-3:8b-Q8_0", "ministral8b-qo", 34),
}


def exact_prefill(request):
    with request("/tokenize", {"content": "La Seine traverse Paris. " * 120}) as response:
        tokens = json.load(response)["tokens"]
    assert len(tokens) >= 512
    with request("/completion", {"prompt": tokens[:512], "n_predict": 2,
                                 "temperature": 0, "cache_prompt": False}) as response:
        reply = json.load(response)
    assert reply["timings"]["prompt_n"] == 512 and reply["timings"]["predicted_n"] == 2, reply


def check_dispatch(label, projection, layers, backend, blocks=None):
    output = (OUTPUT / f"{label}.log").read_text()
    if backend == "cpu":
        assert "Native XDNA 2 " not in output, output
        return
    for operation in ("q", "o"):
        prefix = rf"Native XDNA 2 {projection}-{operation}: {layers} resident layers, "
        matches = re.findall(prefix + COUNTERS.pattern, output)
        assert len(matches) == 1, output
        first, small, medium, full = map(int, matches[0])
        assert (first, small, medium) == (0, 0, 0), output
        assert full == blocks * layers if blocks is not None else full >= layers, output


def check_model(projection, backend):
    filename, model, profile, layers = MODELS[projection]
    label = f"{projection}-{backend}"
    options = ["--model", f"/models/{filename}.gguf", "--backend", backend,
               "--context", "2048", "--temperature", "0", "--max-tokens", "16"]
    if backend == "hybrid":
        options.extend(["--npu-profile", profile])
    if projection == "qwen":
        options.extend(["--reasoning", "disabled"])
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
        assert alias == model, alias
        with request("/v1/chat/completions", {
            "model": alias, "messages": [{"role": "user", "content": QUESTION}],
            "max_tokens": 16, "stream": True, "stream_options": {"include_usage": True},
        }) as response:
            assert "text/event-stream" in response.headers["Content-Type"]
            output = response.read().decode()
        events = [line[6:].strip() for line in output.splitlines() if line.startswith("data: ")]
        assert events[-1] == "[DONE]" and len(events) > 2, output
        frames = [json.loads(event) for event in events[:-1]]
        choices = [choice for frame in frames for choice in frame["choices"]]
        usage = next(frame["usage"] for frame in frames if frame.get("usage"))
        assert 0 < usage["completion_tokens"] <= 16, usage
        assert "Paris" in "".join(choice["delta"].get("content") or "" for choice in choices), output
        assert choices[-1]["finish_reason"] in {"stop", "length"}, output
        (OUTPUT / f"{label}-serve.sse").write_text(output)
        exact_prefill(request)
    check_dispatch(f"{label}-serve", projection, layers, backend, blocks=1 + usage["prompt_tokens"] // 512)

    output = run(f"{label}-bench", "bench", *options)
    assert "Prompt:" in output and "Generation:" in output, output
    check_dispatch(f"{label}-bench", projection, layers, backend)
    print(f"PASS {projection} {backend} run/chat/serve/bench", flush=True)


def check_olala():
    check_safe2()
    with server("bf16-highest-control", "--model", BF16, "--backend", "hybrid",
                "--npu-profile", "bf16-highest", "--context", "2048") as request:
        exact_prefill(request)
    output = (OUTPUT / "bf16-highest-control.log").read_text()
    assert COUNTERS.findall(output) == [("0", "0", "0", "29")], output
    assert "BF16 IRON HIGHEST" in output, output
    print("PASS Olala Safe2 and BF16 HIGHEST", flush=True)


def main():
    backend = sys.argv[1]
    if backend == "cpu":
        run("doctor-no-npu", "doctor", error="NPU: unavailable")
        run("incorrect-profile", "run", MODELS["qwen"][1], "--backend", "hybrid",
            "--npu-profile", MODELS["ministral"][2], error="is incompatible")
        run("ministral-3b-rejected", "run", "ministral-3:3b-Q8_0", "--backend", "hybrid",
            error="hybrid XDNA2 is unsupported")
    for projection in MODELS:
        check_model(projection, backend)
    if backend == "hybrid":
        check_olala()


if __name__ == "__main__":
    main()
