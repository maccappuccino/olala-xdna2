"""Benchmark one loopback llama-server with staggered BF16 text requests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
from runpy import run_path
import signal
import socket
from statistics import median
import subprocess
from threading import Event, Thread
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".work"
measurement = run_path(str(ROOT / "scripts/bench-soc.py"))["measurement"]
http = build_opener(ProxyHandler({}))


def request(base, route, payload=None):
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    data = json.dumps(payload).encode() if payload is not None else None
    return http.open(Request(base + route, data=data, headers=headers), timeout=120)


def tokens_for(base, text, count, repeat=True):
    content = (text + "\n") * count if repeat else text
    with request(base, "/tokenize", {"content": content, "add_special": True}) as response:
        tokens = json.load(response)["tokens"]
    if len(tokens) < count or any(not isinstance(token, int) for token in tokens):
        raise RuntimeError("unexpected /tokenize response")
    return tokens[:count]


def completion(base, prompt, count, ready=None, inspect_logprobs=False):
    body = {"prompt": prompt, "n_predict": count, "stream": True, "temperature": 0.0, "seed": 42,
            "cache_prompt": False, "ignore_eos": True, "return_tokens": True}
    if inspect_logprobs:
        body.update(n_probs=3, post_sampling_probs=False)
    start = time.monotonic()
    token_times, generated, text = [], [], []
    probabilities = []
    final = None
    with request(base, "/completion", body) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if not data or data == b"[DONE]":
                continue
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(event["error"])
            if event.get("stop"):
                final = event
                continue
            probabilities.extend(event.get("completion_probabilities", []))
            chunk = event.get("tokens", [])
            if chunk:
                token_times.extend([time.monotonic()] * len(chunk))
                generated.extend(chunk)
                if ready is not None:
                    ready.set()
            text.append(event.get("content", ""))
    end = time.monotonic()
    if final is None or final["tokens_predicted"] != count or not token_times:
        raise RuntimeError(f"incomplete completion: expected {count} decoded tokens")
    if final["tokens_evaluated"] != len(prompt) or final.get("truncated"):
        raise RuntimeError(f"prompt changed: expected {len(prompt)}, server evaluated {final['tokens_evaluated']}")
    if final["timings"]["prompt_n"] != len(prompt):
        raise RuntimeError("prompt caching or replay changed the workload")
    return {"start": start, "end": end, "token_times": token_times, "generated": generated, "decoded_tokens": count,
            "text": "".join(text), "prompt_tokens": len(prompt), "slot": final["id_slot"],
            "timings": final["timings"],
            **({"completion_probabilities": probabilities} if inspect_logprobs else {})}


def percentile(values, p):
    values = sorted(values)
    return values[max(0, math.ceil(len(values) * p) - 1)]


def run_burst(base, prompts, lengths, inspect_logprobs=False):
    ready = [Event(), Event()]
    with ThreadPoolExecutor(max_workers=4) as threads:
        early = [threads.submit(completion, base, prompts[i], lengths[i], ready[i], inspect_logprobs)
                 for i in range(2)]
        deadline = time.monotonic() + 120
        while not all(event.is_set() for event in ready):
            for future in early:
                if future.done():
                    future.result()
            if time.monotonic() >= deadline:
                raise RuntimeError("early requests did not produce tokens")
            time.sleep(0.002)
        late = [threads.submit(completion, base, prompts[i], lengths[i], inspect_logprobs=inspect_logprobs)
                for i in range(2, 4)]
        return [future.result() for future in early + late]


def summarize(bursts, samples):
    measurements = []
    for burst in bursts:
        start = min(r["start"] for r in burst)
        end = max(r["end"] for r in burst)
        generated = sum(r["decoded_tokens"] for r in burst)
        tokens = sum(r["prompt_tokens"] for r in burst) + generated
        energy = measurement(samples, "soc_w", start, end)
        if samples and (energy is None or energy <= 0):
            raise RuntimeError("power samples did not provide positive energy for the burst")
        gaps = [b - a for stream in burst[:2]
                for a, b in zip(stream["token_times"], stream["token_times"][1:])]
        measurements.append({
            "wall_s": end - start,
            "total_tokens_s": tokens / (end - start),
            "generated_tokens_s": generated / (end - start),
            "initial_stream_gap_p95_ms": percentile(gaps, 0.95) * 1000,
            "initial_stream_max_gap_ms": max(gaps) * 1000,
            "late_prompt_ttft_ms": median(r["token_times"][0] - r["start"] for r in burst[2:]) * 1000,
            "late_admitted_during_decode": all(
                late["start"] < early["token_times"][-1] for late in burst[2:] for early in burst[:2]),
            **({"soc_j_per_token": energy / tokens, "soc_tokens_per_j": tokens / energy}
               if energy is not None else {}),
        })
    return {key: median(r[key] for r in measurements)
            for key in measurements[0] if key != "late_admitted_during_decode"} | {
                "overlapping_arrival_bursts": sum(r["late_admitted_during_decode"] for r in measurements)
            }


def process_rss(pid, field="VmHWM"):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1])
    except FileNotFoundError:
        pass
    return 0


def summarize_moe_routes(log_text):
    routes = {}
    for path, tokens, routed, unique, maximum, slab in re.findall(
            r"OLALA_MOE (\w+) weight=\S+ tokens=(\d+) routes=(\d+) unique=(\d+) max=(\d+) slab=(\d+)",
            log_text):
        routed, unique, maximum, slab = map(int, (routed, unique, maximum, slab))
        group = routes.setdefault(path, {}).setdefault(tokens, {
            "ops": 0, "routes": 0, "unique_experts": 0, "max_routes_per_expert": 0,
            "bytes_per_route": 0, "bytes_once_per_expert": 0,
        })
        group["ops"] += 1
        group["routes"] += routed
        group["unique_experts"] += unique
        group["max_routes_per_expert"] = max(group["max_routes_per_expert"], maximum)
        group["bytes_per_route"] += routed * slab
        group["bytes_once_per_expert"] += unique * slab
    return routes


def run_profile(directory, backend, policy, args, power):
    prefix = directory / f"{backend}-{policy}"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, SERVER_PORT=str(port), SERVER_SLOTS="4", SERVER_THREADS=str(args.threads),
               SERVER_TRACE="1")
    for key in ("GOMP_CPU_AFFINITY", "OMP_PROC_BIND", "OMP_PLACES", "OMP_NUM_THREADS"):
        env.pop(key, None)
    samples = []
    stop = Event()
    sampler = None
    with prefix.with_suffix(".log").open("w") as log:
        process = subprocess.Popen(
            ["taskset", "-c", args.cpus, "bash", str(ROOT / "scripts/xdna-server.sh"), backend, policy],
            stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"server exited, see {log.name}")
                try:
                    with request(base, "/health") as response:
                        if response.status == 200:
                            break
                except URLError:
                    time.sleep(0.15)
            else:
                raise RuntimeError(f"health check timed out, see {log.name}")
            texts = [
                "Describe how yeast changes bread dough during fermentation.",
                "Explique la différence entre le climat et la météo.",
                "An engineer describes the difference between throughput and latency.",
                "Un rapport compare plusieurs méthodes de mesure de la consommation énergétique.",
            ]
            prompts = [tokens_for(base, text, 64) for text in texts[:2]]
            if args.prefill_corpus:
                corpus = args.prefill_corpus.read_text(encoding="utf-8")
                middle = len(corpus) // 2
                prompts.extend(tokens_for(base, corpus[start:start + 16384], 768, repeat=False)
                               for start in (0, middle))
            else:
                prompts.extend(tokens_for(base, text, 768) for text in texts[2:])
            warm = tokens_for(base, "Calibration input for a fixed-size warm-up.", 512)
            completion(base, warm, 2)

            def sample():
                while True:
                    if power is not None:
                        samples.append((time.monotonic(), {"soc_w": int(power.read_text()) * 1e-6}))
                    if stop.wait(0.1):
                        if power is not None:
                            samples.append((time.monotonic(), {"soc_w": int(power.read_text()) * 1e-6}))
                        break

            sampler = Thread(target=sample)
            sampler.start()
            bursts = [run_burst(base, prompts, (args.early_tokens, args.early_tokens,
                                                args.late_tokens, args.late_tokens), args.inspect_logprobs)
                      for _ in range(args.repeats)]
            rss = process_rss(process.pid)
            end_rss = process_rss(process.pid, "VmRSS")
        finally:
            stop.set()
            if sampler is not None:
                sampler.join()
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    log_text = prefix.with_suffix(".log").read_text()
    dispatches = re.search(
        r"mamba-fused: (\d+) resident layers, dispatches \{1: (\d+), 128: (\d+), 256: (\d+), 512: (\d+)\}",
        log_text,
    )
    packed_dispatches = re.search(
        r"mamba-flm: (\d+) resident layers, dispatches \{1: (\d+), 128: (\d+), 256: (\d+), 512: (\d+)\}",
        log_text,
    )
    short_dispatches = re.findall(r"Native XDNA 2 mamba-flm: (\d+) M64 dispatches on the M128 image",
                                  log_text)
    mixer_dispatches = re.search(
        r"mamba-flm-out: (\d+) resident layers, dispatches \{1: 0, 128: (\d+), 256: 0, 512: 0\}",
        log_text,
    )
    if env.get("SERVER_FLM_MIXER_BUNDLE") and (not mixer_dispatches or int(mixer_dispatches[2]) == 0):
        raise RuntimeError(f"missing M128 mixer output dispatches, see {prefix}.log")
    shared_chains = re.search(r"Native XDNA 2 shared expert: (\d+) M128 chains", log_text)
    shared_enabled = bool(env.get("SERVER_FLM_SHARED_BUNDLE") and env.get("SERVER_FLM_SHARED_CONTROL") != "1")
    if shared_enabled != bool(shared_chains and int(shared_chains[1])):
        raise RuntimeError(f"unexpected M128 shared expert execution state, see {prefix}.log")
    phases = [(int(decode), int(prefill)) for decode, prefill in
              re.findall(r"OLALA_XDNA2 phase decode=(\d+) prefill=(\d+)", log_text)]
    calls = {}
    for phase, tokens, elapsed in re.findall(
            r"OLALA_XDNA2 phase_call=(\w+) tokens=(\d+) us=(\d+)", log_text):
        sample = calls.setdefault(phase, {}).setdefault(tokens, {"count": 0, "total_us": 0})
        sample["count"] += 1
        sample["total_us"] += int(elapsed)
    if backend == "npu":
        if not dispatches or int(dispatches[1]) != 29 or int(dispatches[2]) != 0:
            raise RuntimeError(f"missing projection evidence, see {prefix}.log")
        if sum(map(int, dispatches.groups()[2:])) <= 29:
            raise RuntimeError("XDNA 2 was only used during warm-up")
        if policy != "stock" and not phases:
            raise RuntimeError("missing separated decode/prefill phases")
    flm_cpu_control = backend == "flm" and env.get("SERVER_FLM_CPU_CONTROL") == "1"
    flm_highest_control = backend == "flm" and env.get("SERVER_FLM_HIGHEST_CONTROL") == "1"
    sparse_layers = sorted(set(map(int, re.findall(r"OLALA_MOE_SPARSE mapped blk\.(\d+)\.", log_text))))
    sparse_decoded = sorted(set(map(int, re.findall(r"OLALA_MOE_SPARSE decoded blk\.(\d+)\.", log_text))))
    release_events = re.findall(r"OLALA_MOE_SPARSE released blk\.(\d+)\..* bytes=(\d+)", log_text)
    released_layers = sorted(set(int(layer) for layer, _ in release_events))
    sparse_released = sum(int(size) for _, size in release_events)
    if env.get("SERVER_MOE_SPARSE_DIR"):
        manifest = (Path(env["SERVER_MOE_SPARSE_DIR"]) / "sidecars.sha256").read_text()
        expected_sparse = sorted(map(int, re.findall(r"  blk\.(\d+)\.ffn_down_exps\.weight\.bf16$", manifest, re.M)))
        if not expected_sparse or sparse_layers != expected_sparse or dispatches or not packed_dispatches:
            raise RuntimeError(f"missing sparse descent or exclusive FastFlowLM evidence, see {prefix}.log")
    if env.get("SERVER_MOE_SPARSE_REPLACE") == "1" and (
        sparse_decoded != sparse_layers or released_layers != sparse_layers or sparse_released == 0
    ):
        raise RuntimeError(f"missing sparse decoding or mapping release evidence, see {prefix}.log")
    sparse_queue = "OLALA_MOE_SPARSE paired queue active" in log_text
    if env.get("OLALA_MOE_SPARSE_PAIR_QUEUE") and not sparse_queue:
        raise RuntimeError(f"missing sparse pair queue evidence, see {prefix}.log")
    if flm_cpu_control and (dispatches or packed_dispatches):
        raise RuntimeError(f"unexpected NPU dispatches in CPU control, see {prefix}.log")
    if flm_highest_control:
        if packed_dispatches or not dispatches or dispatches.groups()[:2] != ("29", "0") or int(dispatches[3]) == 0:
            raise RuntimeError(f"missing unpacked M128 projection evidence, see {prefix}.log")
        if policy != "stock" and not phases:
            raise RuntimeError(f"missing separated decode/prefill phases, see {prefix}.log")
    if backend == "flm" and not flm_cpu_control and not flm_highest_control:
        expected_layers = {"12": 10, "24": 20, "36": 29}[env.get("SERVER_FLM_LAYER_LIMIT") or "36"]
        if not packed_dispatches or int(packed_dispatches[1]) != expected_layers or int(packed_dispatches[2]) != 0:
            raise RuntimeError(f"missing packed projection evidence, see {prefix}.log")
        if policy in ("adaptive128", "adaptive128native", "adaptive256") and sum(map(int, packed_dispatches.groups()[2:])) <= expected_layers:
            raise RuntimeError("FastFlowLM was only used during warm-up")
        if policy != "stock" and not phases:
            raise RuntimeError("missing separated decode/prefill phases")
        if env.get("SERVER_FLM_SHORT128") == "1" and not short_dispatches:
            raise RuntimeError(f"missing packed M64 projection evidence, see {prefix}.log")
    result = summarize(bursts, samples) | {
        "peak_rss_mib": rss / 1024,
        "end_rss_mib": end_rss / 1024,
        "configuration": {
            "cpus": args.cpus,
            "threads": args.threads,
            "decode_threads": env.get("SERVER_DECODE_THREADS"),
            "prefill_corpus": str(args.prefill_corpus) if args.prefill_corpus else None,
            "flm_model": env.get("SERVER_FLM_MODEL") if backend == "flm" else None,
            "fused_moe_max_tokens": env.get("OLALA_FUSED_MOE_MAX_T"),
            "poll": env.get("SERVER_POLL"),
            "mamba_nvb4": env.get("OLALA_MAMBA_NVB4") == "1",
            "flm_short128": env.get("SERVER_FLM_SHORT128") == "1",
            "flm_prefill64": env.get("SERVER_FLM_PREFILL64") == "1",
            "flm_row_major": env.get("SERVER_FLM_ROW_MAJOR") == "1",
            "flm_cpu_control": flm_cpu_control,
            "flm_highest_control": flm_highest_control,
            "flm_layer_limit": env.get("SERVER_FLM_LAYER_LIMIT"),
            "sparse_down_layers": sparse_layers,
            "sparse_down_decode_layers": sparse_decoded,
            "sparse_original_released_bytes": sparse_released,
            "sparse_simd_scan": env.get("OLALA_MOE_SPARSE_SIMD_SCAN") is not None,
            "sparse_pair_queue": sparse_queue,
            "inspect_logprobs": args.inspect_logprobs,
        },
        "mixed_ticks_rendered_as_two_phases": len(phases),
        "mixed_prefill_sizes": sorted({prefill for _, prefill in phases}),
        "phase_calls_including_warmup": calls,
        "hrx_dispatches": list(map(int, dispatches.groups()[1:])) if dispatches else [],
        "hrx_packed_dispatches": list(map(int, packed_dispatches.groups()[1:])) if packed_dispatches else [],
        "hrx_m64_dispatches": sum(map(int, short_dispatches)),
        "hrx_mixer_output_m128_dispatches": int(mixer_dispatches[2]) if mixer_dispatches else 0,
        "hrx_shared_expert_m128_chains": int(shared_chains[1]) if shared_chains else 0,
    }
    if "OLALA_MOE_ROUTE_TRACE" in env:
        routes = summarize_moe_routes(log_text)
        if not routes:
            raise RuntimeError(f"missing MoE routing trace, see {prefix}.log")
        result["moe_routes_including_warmup"] = routes
    prefix.with_suffix(".json").write_text(json.dumps({"bursts": bursts, "power": samples, "summary": result}, indent=2) + "\n")
    return bursts, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--early-tokens", type=int, default=64)
    parser.add_argument("--late-tokens", type=int, default=24)
    parser.add_argument("--cpus", default="0-5")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--profile", action="append", help="run a named backend-policy pair only")
    parser.add_argument("--prefill-corpus", type=Path, help="sample the two long prompts from a local UTF-8 corpus")
    parser.add_argument("--reference", type=Path, help="reuse a CPU result JSON or the CPU results directory from the same workload")
    parser.add_argument("--inspect-logprobs", action="store_true",
                        help="record the top three pre-sampling log probabilities for diagnosis")
    args = parser.parse_args()
    if args.repeats < 1 or args.early_tokens < 2 or args.late_tokens < 1:
        parser.error("invalid burst lengths or repetitions")
    from tempfile import mkdtemp
    directory = Path(mkdtemp(prefix="xdna-server.", dir=WORK / "results"))
    print(directory, flush=True)
    paths = sorted(Path("/sys/class/drm/renderD128/device").glob("hwmon/hwmon*/power1_input"))
    power = paths[0] if len(paths) == 1 and os.access(paths[0], os.R_OK) else None
    reference = None
    if args.reference:
        path = args.reference
        if path.is_dir():
            candidates = (path / "cpu-stock.json", path / "cpu-adaptive.json")
            path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
        reference = json.loads(path.read_text())["bursts"][0]
    profiles = args.profile or ["cpu-stock", "cpu-adaptive", "npu-throughput", "npu-adaptive"]
    allowed = {f"{backend}-{policy}" for backend in ("cpu", "npu", "flm")
               for policy in ("stock", "throughput", "adaptive", "latency")}
    allowed.update(("flm-adaptive128", "flm-adaptive128native", "flm-adaptive256"))
    if set(profiles) - allowed:
        parser.error("unknown --profile")
    report = {}
    for label in profiles:
        backend, policy = label.split("-", 1)
        bursts, result = run_profile(directory, backend, policy, args, power)
        if reference is None:
            reference = bursts[0]
        result["matching_completions"] = sum(
            (r["text"], r["generated"]) == (base["text"], base["generated"])
            for burst in bursts for r, base in zip(burst, reference))
        result["compared_sequences"] = sum(map(len, bursts))
        report[label] = result
        (directory / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"{label}: {result['total_tokens_s']:.2f} tokens/s", flush=True)


if __name__ == "__main__":
    main()
