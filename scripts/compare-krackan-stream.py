"""Measure one existing loopback inference server on Krackan."""

import argparse
import json
import re
import signal
import socket
import subprocess
import time
from pathlib import Path
from runpy import run_path
from threading import Event, Thread

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
parser.add_argument("label")
parser.add_argument("backend", choices=("llama", "flm"))
parser.add_argument("command", nargs=argparse.REMAINDER, help="server command without --port")
args = parser.parse_args()
directory = args.directory.resolve()
label, kind, command = args.label, args.backend, args.command
if (not directory.is_relative_to(root / ".work") or not directory.is_dir()
        or not re.fullmatch(r"[a-z0-9-]+", label) or not command):
    parser.error("provide a directory under .work, a lowercase label and a server command")
if (directory / f"{label}.log").exists():
    parser.error("choose an unused run label")
tool = run_path(str(root / "scripts/bench-xdna-server.py"))
power, = Path("/sys/class/drm/renderD128/device").glob("hwmon/hwmon*/power1_input")
temp, = [p.with_name("temp1_input") for p in Path("/sys/class/hwmon").glob("hwmon*/name") if p.read_text().strip() == "k10temp"]
samples = []
stop = Event()

def sample():
    while True:
        stamp = time.monotonic()
        samples.append((stamp, {"soc_w": int(power.read_text()) / 1e6, "tctl_c": int(temp.read_text()) / 1000}))
        if stop.wait(.05):
            break

def flm_completion(base, prompt, count):
    payload = dict(model="qwen3:1.7b", prompt=prompt, max_tokens=count, temperature=0,
                   stream=True, stream_options={"include_usage": True})
    start = time.monotonic()
    stamps = []
    usage = None
    with tool["request"](base, "/v1/completions", payload) as stream:
        for line in stream:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            data = json.loads(line[5:])
            usage = data.get("usage") or usage
            for choice in data.get("choices", []):
                if choice.get("text") or choice.get("delta", {}).get("content"):
                    stamps.append(time.monotonic())
    return {"start": start, "end": time.monotonic(), "token_times": stamps, "usage": usage}

def run(base, logfile):
    texts = [word + " computer can store a sequence of values. " +
             "A computer can store a sequence of values. " * 54 + "Continue the explanation:"
             for word in ("One", "A", "The", "This")]
    rows = []
    for index, content in enumerate(texts):
        if kind == "flm":
            offset = logfile.stat().st_size
            row = flm_completion(base, content, 32)
            until = time.monotonic() + 2
            while True:
                with logfile.open() as stream:
                    stream.seek(offset)
                    message = stream.read()
                match = re.search(r"Request done: prompt (\d+) tokens \(prefill [\d.]+ s, ([\d.]+) tok/s\), generated (\d+) tokens \(decode [\d.]+ s, ([\d.]+) tok/s\)", message)
                if match or time.monotonic() >= until:
                    break
                time.sleep(.025)
            assert match and (match[1], match[3]) == ("512", "32"), message[-1800:]
            row["prefill"], row["decode"] = float(match[2]), float(match[4])
            usage = row["usage"]
            assert usage and usage["prompt_tokens"] == 512 and usage["completion_tokens"] == 32, row
            cached = usage.get("prompt_tokens_details", {}).get("cached_tokens")
            assert cached == 0, usage
        else:
            prompt = tool["tokens_for"](
                base, content + " Give a specific example. Explain what happens when several values are changed." * 12,
                512, repeat=False)
            row = tool["completion"](base, prompt, 32)
            for key in ("text", "generated"):
                row.pop(key)
            row["prefill"] = row["timings"]["prompt_per_second"]
            row["decode"] = row["timings"]["predicted_per_second"]
        assert row["token_times"], row
        row["sample"] = index
        rows.append(row)
        print(label, index, row["prefill"], row["decode"], len(row["token_times"]), flush=True)
        time.sleep(2)
    return rows

with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
base = f"http://127.0.0.1:{port}"
logfile = directory / f"{label}.log"
with logfile.open("w") as log:
    proc = subprocess.Popen([*command, "--port", str(port)], stdout=log, stderr=subprocess.STDOUT)
    sampler = Thread(target=sample)
    try:
        until = time.monotonic() + 100
        while True:
            if proc.poll() is not None or time.monotonic() >= until:
                raise RuntimeError(f"server unavailable ({proc.poll()}), see {logfile}")
            try:
                with tool["request"](base, "/v1/models" if kind == "flm" else "/health"):
                    break
            except OSError:
                time.sleep(.25)
        sampler.start()
        time.sleep(.10)
        rows = run(base, logfile)
    finally:
        stop.set()
        if sampler.ident is not None:
            sampler.join()
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        (directory / f"{label}.samples.json").write_text(json.dumps(samples) + "\n")

for row in rows:
    a, b = row["start"], row["end"]
    energy = tool["measurement"](samples, "soc_w", a, b)
    assert energy and energy > 0
    times = row["token_times"]
    row.update(seconds=b - a, joules=energy, ttft_s=times[0] - a,
               tpot_s=(times[-1] - times[0]) / 31 if len(times) == 32 else None)
(directory / f"{label}.json").write_text(json.dumps(rows, indent=2) + "\n")
