"""Compare one shared prefill with four independent prefills of the same prompt."""

import argparse
import json
from pathlib import Path
import re
from runpy import run_path
import socket
import subprocess
from tempfile import mkdtemp
from threading import Event, Thread
from time import monotonic, sleep
from urllib.error import URLError
import os

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--prefix-tokens", type=int, default=768, choices=(256, 512, 640, 768))
parser.add_argument("--inspect-logprobs", action="store_true",
                    help="run one pair and capture pre-sampling top-three log probabilities")
args = parser.parse_args()

helpers = run_path("scripts/bench-xdna-server.py")
request, tokenize, measurement = [helpers[key] for key in ("request", "tokens_for", "measurement")]
directory = Path(mkdtemp(prefix="shared-prefill.", dir=".work/results"))
print(directory, flush=True)
corpus = Path(".work/corpus/wiki.test.raw").read_text()
power, = Path("/sys/class/drm/renderD128/device").glob("hwmon/hwmon*/power1_input")
report = []
references = {}

conditions = (False, True) if args.inspect_logprobs else (False, True, True, False)
for run, share in enumerate(conditions):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    logfile = directory / f"{run}.log"
    samples = []
    stop = Event()

    def sample():
        while not stop.is_set():
            samples.append((monotonic(), {"soc_w": int(power.read_text()) * 1e-6}))
            stop.wait(0.05)
        samples.append((monotonic(), {"soc_w": int(power.read_text()) * 1e-6}))
    sampler = Thread(target=sample)
    result = []
    with logfile.open("w") as log:
        proc = subprocess.Popen(["taskset", "-c", "0-5", "bash", "scripts/xdna-server.sh",
                                 "flm", "adaptive128native"], stdout=log, stderr=subprocess.STDOUT,
                                env=os.environ | {"SERVER_PORT": str(port), "SERVER_SLOTS": "4",
                                                   "SERVER_THREADS": "6", "SERVER_TRACE": "1"})
        try:
            deadline = monotonic() + 90
            while monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited, see {logfile}")
                try:
                    with request(base, "/health"):
                        break
                except URLError:
                    sleep(0.15)
            else:
                raise RuntimeError("health timeout")

            def completion(prompt, copies, count, share=True, partial=False):
                body = {"prompt": prompt if partial or share else [prompt] * copies, "n_predict": count,
                        "n_cmpl": copies if share and not partial else 1, "stream": True,
                        "olala_share_prefix": partial and share,
                        "temperature": 0.0, "seed": 42, "cache_prompt": False, "ignore_eos": True,
                        "return_tokens": True}
                if args.inspect_logprobs:
                    body.update(n_probs=3, post_sampling_probs=False)
                responses = {}
                with request(base, "/completion", body) as response:
                    for line in response:
                        if not line.startswith(b"data: ") or line[6:].strip() == b"[DONE]":
                            continue
                        payload = json.loads(line[6:])
                        events = payload if isinstance(payload, list) else [payload]
                        for event in events:
                            if event is None:
                                continue
                            if event.get("error"):
                                raise RuntimeError(event["error"])
                            index = event.get("index", 0)
                            detail = responses.setdefault(index, {"tokens": [], "times": [], "probabilities": []})
                            detail["probabilities"].extend(event.get("completion_probabilities", []))
                            if event.get("stop"):
                                detail["final"] = event
                            else:
                                chunk = event.get("tokens", [])
                                detail["times"].extend([monotonic()] * len(chunk))
                                detail["tokens"].extend(chunk)
                assert len(responses) == copies, responses
                assert all(len(detail["tokens"]) == count and detail["final"]["tokens_predicted"] == count
                           for detail in responses.values()), responses
                return [responses[index] for index in sorted(responses)]

            completion(tokenize(base, corpus[:16384], 512, False), 1, 2)
            prompts = [tokenize(base, corpus[i:i+16384], 768, False) for i in (17000, 35000)]
            partial = args.prefix_tokens < 768
            if partial:
                suffixes = [tokenize(base, corpus[i:i+16384], 768 - args.prefix_tokens, False)[1:]
                            for i in (55000, 73000, 91000, 109000)]
                prompts = [[prompt[:args.prefix_tokens] + suffix + prompt[-1:]
                            for suffix in suffixes] for prompt in prompts]
            sampler.start()
            for index, prompt in enumerate(prompts):
                sleep(0.06)
                start = monotonic()
                replies = completion(prompt, 4, 24, share, partial)
                end = monotonic()
                if index not in references:
                    references[index] = [r["tokens"] for r in replies]
                sleep(0.06)
                energy = measurement(samples, "soc_w", start, end)
                if energy is None or energy <= 0:
                    raise RuntimeError("missing SoC power samples around measurement window")
                result.append({"wall_s": end - start, "soc_j": energy, "generated_tokens": 96,
                               "logical_tokens": 4 * (768 + 24),
                               "ttft_ms": sorted((r["times"][0] - start) * 1000 for r in replies),
                               "matching": sum(r["tokens"] == expected for r, expected in zip(replies, references[index], strict=True)),
                               "output_tokens": [r["tokens"] for r in replies],
                               **({"completion_probabilities": [r["probabilities"] for r in replies]}
                                  if args.inspect_logprobs else {}),
                               "prompt_n_reported": [r["final"]["timings"]["prompt_n"] for r in replies]})
        finally:
            stop.set()
            if sampler.is_alive():
                sampler.join()
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=20)
    evidence = re.findall(r"Native XDNA 2 mamba-flm: .*dispatches.*", logfile.read_text())
    report.append({"sharing": share, "prefix_tokens": args.prefix_tokens, "results": result, "dispatch": evidence})
    (directory / "summary.json").write_text(json.dumps(report, indent=2))
    wall_times = [round(row["wall_s"], 3) for row in result]
    matches = sum(row["matching"] for row in result)
    print(f"shared={share} wall_s={wall_times} matching={matches}/{4 * len(result)}", flush=True)
