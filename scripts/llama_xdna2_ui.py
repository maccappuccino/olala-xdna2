"""Public inference commands backed by the qualified llama.cpp binaries."""

import argparse
import json
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import termios

from llama_xdna2_gguf import inspect
from llama_xdna2_models import (
    ModelError, Store, digest, matching, pull, read_catalog, resolve, shard_name,
    split_paths,
)

@dataclass(frozen=True)
class NpuProfile:
    model: str
    label: str
    directory: str = "safe2"
    projections: tuple[str, ...] = ("mamba-fused",)
    batches: tuple[int, ...] = (128, 256, 512)
    bench_passages: int = 1
    work: str = "fused Mamba input projections for eligible 96–512 token prefill batches"


NPU_PROFILES = {
    "safe2": NpuProfile("olala:Q8_0", "Safe2 Q8_0"),
    "bf16-highest": NpuProfile("olala:BF16", "BF16 IRON HIGHEST"),
    "bf16-medium": NpuProfile("olala:BF16", "BF16 FastFlowLM MEDIUM", "medium", ("mamba-flm",), (512,),
                              bench_passages=2, work="fused Mamba input projections for exact 512-token prefill batches"),
    "bf16-resident": NpuProfile("olala:BF16", "BF16 resident mixer 8/24", "resident", (),
                                bench_passages=2,
                                work="resident Mamba Wi, causal recurrence and Wo on eligible 128/256/512-token batches"),
    "qwen3-qo": NpuProfile("qwen3:1.7b-Q8_0", "Qwen3 Q/O M512", "attention", ("qwen-q", "qwen-o"), (512,),
                            bench_passages=4, work="Q/O attention projections for exact 512-token prefill batches"),
    "ministral8b-qo": NpuProfile("ministral-3:8b-Q8_0", "Ministral 8B Q/O M512",
                                "attention", ("ministral-q", "ministral-o"), (512,),
                                work="Q/O attention projections for exact 512-token prefill batches"),
}

BENCH_PROMPT = (
    "Lis ce court texte puis réponds à la question finale en français, par le seul nom du fleuve. "
    "Les grands fleuves d’Europe traversent des régions très différentes. La Loire prend sa "
    "source dans le Massif central puis se dirige vers l’océan Atlantique. Le Rhône prend sa "
    "source dans les Alpes et débouche en Méditerranée. La Seine traverse Paris, puis Rouen, "
    "avant de rejoindre la Manche. Le Rhin traverse ou longe plusieurs pays et atteint la mer "
    "du Nord. Le Danube coule vers l’est, passe par plusieurs capitales et se jette dans la mer "
    "Noire. Certaines de ces voies navigables ont joué un rôle important dans le commerce "
    "entre villes, notamment pour le transport du bois, du blé et des matériaux de construction. "
    "Question : quel est le fleuve qui traverse Paris ?"
)


def positive(value):
    count = int(value)
    if count <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return count


def temperature(value):
    temp = float(value)
    if not math.isfinite(temp) or temp < 0:
        raise argparse.ArgumentTypeError("must be finite and at least zero")
    return temp


def port_number(value):
    port = positive(value)
    if port > 65535:
        raise argparse.ArgumentTypeError("must be between 1 and 65535")
    return port


def add_commands(parent):
    run = parent.add_parser("run", aliases=["chat"], help="start an interactive conversation")
    serve = parent.add_parser("serve", help="start the llama.cpp OpenAI-compatible HTTP API")
    bench = parent.add_parser("bench", help="measure one short prefill and decode")
    for command in (run, serve, bench):
        command.add_argument("reference", nargs="?", help="model reference or local GGUF")
        command.add_argument("--model", help="model reference or local GGUF")
        command.add_argument("--backend", required=True, choices=["cpu", "hybrid"])
        command.add_argument("--npu-profile", choices=NPU_PROFILES,
                             help="hybrid profile (default: safe2; other models require explicit selection)")
        command.add_argument("--context", type=positive, default=4096, help="context size in tokens (default: 4096)")
        command.add_argument("--max-tokens", type=positive,
                             help="generation budget (default: 256, or 8 for bench)")
        command.add_argument("--temperature", type=temperature,
                             help="sampling temperature (default: engine default, or 0 for bench)")
        command.add_argument("--reasoning", choices=["default", "disabled", "enabled", "low", "medium", "high"],
                             help="reasoning control for compatible chat templates")
        command.add_argument("--yes", action="store_true", help="explicitly confirm a missing model download")
    serve.add_argument("--host", default="127.0.0.1", help="HTTP bind address (default: 127.0.0.1)")
    serve.add_argument("--port", type=port_number, default=8080)


def record_entry(record, entries):
    files = record["files"]
    return matching(entries, files[0]["bytes"], files[0]["sha256"]) if len(files) == 1 else None


def choose_model(store, entries, backend, profile):
    if not sys.stdin.isatty():
        raise ModelError("supply a model on non-interactive input (reference or --model GGUF)")
    choices = {}
    for entry in entries.values():
        if entry.get("url") and entry["compatibility"][backend] != "unsupported":
            if backend == "cpu" or (entry["compatibility"][backend] == "validated"
                                    and entry["id"] == NPU_PROFILES[profile].model):
                choices[entry["id"].casefold()] = (entry["id"], "available for download")
    for record in store.records():
        entry = record_entry(record, entries)
        if store.state(record) != "installed":
            continue
        if backend == "hybrid" and (not entry or entry["compatibility"]["hybrid"] != "validated"
                                    or entry["id"] != NPU_PROFILES[profile].model):
            continue
        choices[record["id"].casefold()] = (record["id"], "installed")
    if not choices:
        raise ModelError(f"no selectable model for {backend}; supply a GGUF or a catalog reference")
    choices = list(choices.values())
    print("Select a model (empty input cancels):", file=sys.stderr)
    for index, (name, state) in enumerate(choices, start=1):
        print(f"  {index}. {name} ({state})", file=sys.stderr)
    print("Model number: ", file=sys.stderr, end="", flush=True)
    choice = sys.stdin.readline().strip()
    if not choice.isascii() or not choice.isdecimal() or not 1 <= int(choice) <= len(choices):
        raise ModelError("model selection cancelled or invalid")
    return choices[int(choice) - 1][0]


def check_compatibility(backend, entry, name, profile):
    status = entry["compatibility"][backend] if entry else "unverified"
    if backend == "hybrid" and status != "validated":
        raise ModelError(f"hybrid XDNA2 is {status} for {name}; select an explicitly qualified model or --backend cpu")
    if status == "unsupported":
        raise ModelError(f"{backend} is unsupported for {name}")
    if backend == "hybrid" and entry["id"] != NPU_PROFILES[profile].model:
        supported = [key for key, candidate in NPU_PROFILES.items() if candidate.model == entry["id"]]
        hint = " (use --npu-profile " + " or ".join(supported) + ")" if supported else ""
        raise ModelError(f"NPU profile {profile} is incompatible with {name}{hint}")
    return status


def locate_model(args, store, entries, check_npu, profile):
    if args.model and args.reference:
        raise ModelError("give the model once, as a reference or with --model")
    reference = args.model or args.reference or choose_model(store, entries, args.backend, profile)
    candidate = Path(reference).expanduser()
    if candidate.is_file():
        source = candidate.resolve()
        metadata = inspect(source)
        paths = split_paths(source, metadata)
        if any(not part.is_file() for part in paths):
            raise ModelError("one or more GGUF shards are missing; keep the original split files together")
        entry = None
        if len(paths) == 1 and any(entry.get("bytes") == metadata["bytes"] for entry in entries.values()):
            entry = matching(entries, metadata["bytes"], digest(source))
        status = check_compatibility(args.backend, entry, source.name, profile)
        if args.backend == "hybrid":
            check_npu()
        model_name = entry["id"] if entry else paths[0].stem
        return paths[0], model_name, status
    if "/" in reference or reference.lower().endswith(".gguf"):
        raise ModelError(f"GGUF file unavailable: {candidate}")

    record = store.get(reference)
    entry = record_entry(record, entries) if record else resolve(entries, reference)
    name = record["id"] if record else entry["id"]
    status = check_compatibility(args.backend, entry, name, profile)
    if args.backend == "hybrid":
        check_npu()
    if record is None:
        record = store.get(name)
        if record:
            entry = record_entry(record, entries)
            status = check_compatibility(args.backend, entry, name, profile)
        else:
            pull(store, entry, args.yes)
            record = store.get(name)
    if store.state(record, verify=True) != "installed":
        raise ModelError(f"{name} failed integrity checks; remove its registration and reimport or pull")
    path = store.object_path(record["object"]) / shard_name(0, len(record["files"]))
    return path, name, status


def reasoning_flags(path, level):
    if level in (None, "default"):
        return []
    template = inspect(path)
    if template["reasoning_effort"]:
        if level == "enabled":
            level = "medium"
        return ["--reasoning-effort", level]
    if template["thinking_toggle"] and level in ("enabled", "disabled"):
        return ["--reasoning", "on" if level == "enabled" else "off"]
    raise ModelError(f"the GGUF chat template does not expose reasoning control '{level}'")


def token_limit(args):
    limit = args.max_tokens if args.max_tokens is not None else (8 if args.command == "bench" else 256)
    if args.command == "bench" and (limit > 32 or not 512 <= args.context <= 4096):
        raise ModelError("bench is a short check: use at most 32 generated tokens and a context from 512 to 4096")
    if limit >= args.context:
        raise ModelError("--max-tokens must be smaller than --context")
    return limit


def engine_args(args, release, path, name, limit, profile, generic=False):
    mode = "serve" if args.command == "serve" else "chat"
    if generic:
        binary = "llama-server" if mode == "serve" else "llama-cli"
        command = [str(release / "bin" / binary), "--model", str(path), "--device", "none", "-ngl", "0",
                   "-fa", "on", "-b", "512", "-ub", "512", "--no-repack", "--no-warmup"]
    else:
        command = [str(release / "bin/olala"), mode, "--model", str(path),
                   "--backend", "npu" if args.backend == "hybrid" else "cpu"]
        if args.backend == "hybrid":
            command.extend(["--npu-profile", profile])
        command.append("--")
    command.extend(["--ctx-size", str(args.context), "--n-predict", str(limit)])
    temp = args.temperature
    if args.command == "bench" and temp is None:
        temp = 0
    if temp is not None:
        command.extend(["--temp", str(temp)])
    if args.command == "serve":
        command.extend(["--host", args.host, "--port", str(args.port), "--alias", name, "--parallel", "1"])
    else:
        command.append("--show-timings")
        if not sys.stdin.isatty() or args.command == "bench":
            command.append("--simple-io")
    level = args.reasoning
    if args.command == "bench":
        prompt = BENCH_PROMPT
        if args.backend == "hybrid":
            selected = NPU_PROFILES[profile]
            if (selected.batches == (512,) or selected.bench_passages > 1) and args.context < 1024:
                raise ModelError("the selected NPU profile bench needs --context of at least 1024")
            if selected.bench_passages > 1:
                passage, question = BENCH_PROMPT.split("Question :", 1)
                prompt = (passage + "\n") * selected.bench_passages + "Question :" + question
        command.extend(["--single-turn", "-p", prompt])
        template = inspect(path)
        if level is None and (template["reasoning_effort"] or template["thinking_toggle"]):
            level = "disabled"
    command.extend(reasoning_flags(path, level))
    return command


def native_cli(command, env, capture=False):
    terminal = termios.tcgetattr(sys.stdin) if not capture and sys.stdin.isatty() else None
    with subprocess.Popen(command, env=env, start_new_session=True, text=True,
                          stdin=subprocess.DEVNULL if capture else None,
                          stdout=subprocess.PIPE if capture else None,
                          stderr=subprocess.STDOUT if capture else None) as process:
        try:
            output, _ = process.communicate()
            return (process.returncode if process.returncode >= 0 else 128 - process.returncode), output
        except KeyboardInterrupt:
            # The native CLI cancels generation on the first interrupt. At a
            # blocked input prompt it can need a second interrupt to exit.
            for grace in (0.8, 1.5):
                process.send_signal(signal.SIGINT)
                try:
                    output, _ = process.communicate(timeout=grace)
                    return 130, output
                except subprocess.TimeoutExpired:
                    continue
            process.kill()
            output, _ = process.communicate()
            return 130, output
        finally:
            if terminal is not None:
                termios.tcsetattr(sys.stdin, termios.TCSANOW, terminal)


def resident_counts(output):
    for line in output.splitlines():
        if line.startswith('{"kind": "mamba_live_client",'):
            yield json.loads(line)["counts"]


def bench(command, env, backend, profile):
    code, output = native_cli(command, env, capture=True)
    print(output, end="", flush=True)
    if code:
        return code
    if not re.search(r"Prompt: .*t/s \| Generation: .*t/s", output):
        raise ModelError("the engine did not report prefill/decode timings")
    if backend == "hybrid":
        if profile == "bf16-resident":
            if not any(counts.get("requests", 0) >= 29 and counts.get("causal_windows", 0) >= 116
                       for counts in resident_counts(output)):
                raise ModelError("hybrid check ended without the expected resident mixer dispatches")
        for projection in NPU_PROFILES[profile].projections:
            counters = re.findall(rf"Native XDNA 2 {re.escape(projection)}: .*dispatches "
                                  r"\{1: (\d+), 128: (\d+), 256: (\d+), 512: (\d+)\}", output)
            if not any(int(count) for group in counters for count in group):
                raise ModelError(f"hybrid check ended without an observed XDNA2 dispatch for {projection}")
    return 0


def run(args, release, catalog, cpu_issues, npu_issues, generic=False):
    limit = token_limit(args)
    if generic and args.backend == "hybrid":
        raise ModelError("hybrid XDNA2 is unavailable in the linux-x86_64-generic distribution")
    if args.backend != "hybrid" and args.npu_profile:
        raise ModelError("--npu-profile requires --backend hybrid")
    profile = args.npu_profile or "safe2"
    issues = cpu_issues(release)
    if issues:
        raise ModelError("CPU prerequisites: " + "; ".join(issues))

    def check_npu():
        issues = npu_issues(release)
        if issues:
            raise ModelError("hybrid XDNA2 unavailable: " + "; ".join(issues))
        selected = NPU_PROFILES[profile]
        programs = release / "share/olala/programs" / selected.directory
        if profile == "bf16-resident" and not (programs / "manifest.json").is_file():
            raise ModelError("hybrid XDNA2 resident program manifest missing")
        for projection in selected.projections:
            for tokens in selected.batches:
                for suffix in ("xclbin", "txn"):
                    image = programs / f"{projection}-{tokens}.{suffix}"
                    if not image.is_file():
                        raise ModelError(f"hybrid XDNA2 program missing: {image.name}")

    path, name, status = locate_model(args, Store(), read_catalog(catalog, trusted=True), check_npu, profile)
    command = engine_args(args, release, path, name, limit, profile, generic)
    print(f"Model: {name} | Backend: {'hybrid XDNA2' if args.backend == 'hybrid' else 'CPU'} "
          f"| Model/backend status: {status}", file=sys.stderr, flush=True)
    if args.backend == "hybrid":
        selected = NPU_PROFILES[profile]
        print(f"{selected.label}: XDNA2 runs {selected.work}; other operations and decode run on CPU. "
              "Observed dispatch totals are printed on exit when work was sent to XDNA2.",
              file=sys.stderr, flush=True)
    else:
        print("CPU execution; XDNA2 delegation disabled.", file=sys.stderr, flush=True)
    if args.command == "serve":
        print(f"llama.cpp HTTP API: {args.host}:{args.port}/v1", file=sys.stderr, flush=True)
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("LD_", "LLAMA_ARG_", "OLALA_"))}
    if generic:
        env.pop("GGML_BACKEND_PATH", None)
    if args.command == "bench":
        return bench(command, env, args.backend, profile)
    if args.command != "serve":
        return native_cli(command, env)[0]
    os.execve(command[0], command, env)
