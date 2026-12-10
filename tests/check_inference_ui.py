"""Short functional UI checks, to be run under the Krackan job lock."""

import json
import os
from pathlib import Path
import pty
import re
import select
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


COMMAND, LOCAL_MODEL, OUTPUT = map(Path, sys.argv[1:4])
REF = "olala:Q8_0"
OPTIONS = ["--context", "2048", "--temperature", "0", "--reasoning", "disabled"]


def run(label, *args, input_text="", error=None):
    completed = subprocess.run([COMMAND, *args], input=input_text, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
    (OUTPUT / f"{label}.log").write_text(completed.stdout)
    if error:
        assert completed.returncode and error in completed.stdout, completed
    else:
        assert completed.returncode == 0, completed
    return completed.stdout


def interactive_selection():
    master, slave = pty.openpty()
    process = subprocess.Popen([COMMAND, "chat", "--backend", "cpu", "--max-tokens", "8", *OPTIONS],
                               stdin=slave, stdout=slave, stderr=slave)
    os.close(slave)
    output = bytearray()

    def until(marker):
        deadline = time.monotonic() + 15
        while marker not in output and time.monotonic() < deadline:
            if select.select([master], [], [], 0.1)[0]:
                output.extend(os.read(master, 8192))
        assert marker in output, bytes(output)

    try:
        until(b"Model number:")
        assert b"1. olala:Q8_0 (installed)" in output, bytes(output)
        os.write(master, b"1\n")
        until(b"available commands")
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=10) in (0, 130)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        while select.select([master], [], [], 0)[0]:
            try:
                chunk = os.read(master, 8192)
            except OSError:
                break
            if not chunk:
                break
            output.extend(chunk)
        os.close(master)
        (OUTPUT / "interactive-cpu.log").write_bytes(output)


def http_requests():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"

    def request(endpoint, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        return urllib.request.urlopen(urllib.request.Request(
            base + endpoint, data=data, headers={"Content-Type": "application/json"}), timeout=15)

    def json_call(endpoint, payload=None):
        with request(endpoint, payload) as response:
            return json.load(response)

    with (OUTPUT / "serve-hybrid.log").open("w") as log:
        process = subprocess.Popen([COMMAND, "serve", "--model", REF, "--backend", "hybrid",
                                    "--port", str(port), "--max-tokens", "16", *OPTIONS],
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 20
            while True:
                try:
                    assert json_call("/health")["status"] == "ok"
                    break
                except OSError:
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise
                    time.sleep(0.1)
            assert json_call("/v1/models")["data"][0]["id"] == REF
            try:
                with request("/") as response:
                    homepage = {"status": response.status, "content_type": response.headers.get("Content-Type")}
            except urllib.error.HTTPError as error:
                homepage = {"status": error.code, "content_type": error.headers.get("Content-Type")}

            question = (
                "Lis la fiche suivante et réponds en français sans répéter la question. "
                "La France métropolitaine comprend des régions au climat océanique, continental, "
                "méditerranéen et montagnard. Dans sa partie septentrionale, la Seine traverse "
                "Paris avant de rejoindre la Manche. À l’ouest, la Loire traverse notamment Tours "
                "et Nantes et se jette dans l’Atlantique. Au sud-est, le Rhône rejoint la Méditerranée. "
                "Les préfectures régionales sont réparties sur l’ensemble du territoire. "
                "La capitale de la France est le siège des principales institutions nationales. "
                "Question : quelle est la capitale de la France ?"
            )
            history = [{"role": "user", "content": question}]
            first = json_call("/v1/chat/completions", {"model": REF, "messages": history, "max_tokens": 16})
            answer = first["choices"][0]["message"]["content"]
            assert "Paris" in answer and 0 < first["usage"]["completion_tokens"] <= 16, first
            assert first["timings"]["prompt_n"] >= 96, first
            history += [{"role": "assistant", "content": answer}, {
                "role": "user", "content": "Quel fleuve traverse cette capitale ? Réponds en une phrase."
            }]
            with request("/v1/chat/completions", {"model": REF, "messages": history,
                                                 "max_tokens": 16, "stream": True}) as response:
                assert "text/event-stream" in response.headers["Content-Type"]
                events = [line[6:].strip() for line in response.read().decode().splitlines() if line.startswith("data: ")]
            assert events[-1] == "[DONE]"
            chunks = [json.loads(e) for e in events[:-1]]
            streamed = "".join(choice["delta"].get("content") or "" for event in chunks
                               for choice in event.get("choices", []))
            assert "Seine" in streamed, chunks
            assert len(chunks) > 2
            (OUTPUT / "http-results.json").write_text(json.dumps({
                "homepage": homepage, "first": first, "streamed_text": streamed,
                "stream_events": len(events),
                "stream_timings": [entry["timings"] for entry in chunks if "timings" in entry],
            }, ensure_ascii=False, indent=2) + "\n")
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    assert process.returncode == 0
    log = (OUTPUT / "serve-hybrid.log").read_text()
    assert f"listening on http://127.0.0.1:{port}" in log
    assert "Native XDNA 2 mamba-fused:" in log and "prompt eval time" in log


def hybrid_bench():
    sample = run("bench-hybrid", "bench", "--model", REF, "--backend", "hybrid",
                 "--context", "2048")
    assert re.search(r"(?m)^(?:La )?Seine[.!\s]*$", sample), sample
    assert "Native XDNA 2 mamba-fused:" in sample and "Prompt:" in sample


def main():
    if sys.argv[4:] == ["--bench-only"]:
        hybrid_bench()
        print("PASS bounded hybrid bench")
        return
    run("unsupported-hybrid", "run", "qwen3:1.7b-Q8_0", "--backend", "hybrid",
        error="hybrid XDNA2 is unsupported")
    run("bench-limit", "bench", "--model", REF, "--backend", "cpu", "--max-tokens", "33",
        error="bench is a short check")
    run("missing-model", "run", "--backend", "cpu", error="supply a model on non-interactive input")
    run("reasoning-unavailable", "run", "qwen3:1.7b-Q8_0", "--backend", "cpu", "--reasoning", "high",
        error="does not expose reasoning control")
    chat = run("run-cpu", "run", REF, "--backend", "cpu", "--max-tokens", "16", *OPTIONS, input_text=(
        "Je m’appelle Camille. Salue-moi en une phrase.\n"
        "Quel est mon prénom ? Réponds uniquement par le prénom.\n"
        "/exit\n"
    ))
    assert chat.count("Prompt:") == 2 and re.search(r"(?m)^> Camille\s*$", chat), chat
    interactive_selection()
    reply = run("chat-local-cpu", "chat", "--model", str(LOCAL_MODEL), "--backend", "cpu",
                "--max-tokens", "16", *OPTIONS, input_text="Quelle est la capitale de la France ?\n")
    assert "Paris" in reply and "Exiting" in reply
    http_requests()
    hybrid_bench()
    print("PASS run/chat, HTTP, bounded hybrid bench, compatibility errors and clean shutdown")


if __name__ == "__main__":
    main()
