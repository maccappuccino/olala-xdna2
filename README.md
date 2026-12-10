# llama-xdna2

[Français](README.fr.md) · [Download the binary package](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.1-alpha/llama-xdna2-v0.1.1-alpha-ui-linux-x86_64-krackan.tar.gz) · [Verify the release files](docs/telechargements-v0.1.1-alpha.md)

**llama-xdna2** is a local inference engine designed for AMD XDNA 2 on Linux. **Olala**, OVHcloud’s LLM, is the model specifically optimized for this engine. The `olala-xdna2` project is independent of the official llama.cpp project and builds on llama.cpp/GGML through the OVH fork.

**Qualified platform for v0.1.1-alpha** · Krackan, AMD Ryzen AI 5 340, Ubuntu 26.04 x86_64, kernel `7.0.0-48-generic`. Hybrid execution was verified with NPU firmware `1.1.2.64`. **Olala Q8_0 Safe2 is the only qualified model**, on both CPU and hybrid backends.

The [v0.1.1-alpha GitHub release](https://github.com/maccappuccino/olala-xdna2/releases/tag/v0.1.1-alpha) provides the archives, installer, SHA-256 manifest and signature. This is an experimental alpha.

[1. Users](#1-users) · [2. Developers](#2-developers) · [3. Researchers](#3-researchers)

## 1. Users

### Runtime requirements

- Python 3.11 or later for the installer and the `llama-xdna2` command, Bash, and `realpath`.
- x86_64 ELF loader, glibc 2.43 or later, `libstdc++.so.6`, `libgcc_s.so.1`, and `libgomp.so.1`.
- For the hybrid backend, an active `amdxdna` driver, qualified NPU firmware, and read/write access to `/dev/accel/accel0`. The package includes HRX and the Safe2 images.
- Allow about 6.40 GiB in the model store for the Olala Q8_0 Safe2 GGUF. Use `sha256sum` to verify the archive. `curl` is useful for the HTTP example, and the OpenSSL command-line tool is needed only for detached signature verification.

### Verify and install

Obtain the archive and `install-llama-xdna2.py` through a trusted channel and put them in the same folder. From that folder, verify the archive and install to `~/.local`. The commands require neither a Git checkout nor a compiler or sudo.

```bash
archive=llama-xdna2-v0.1.1-alpha-ui-linux-x86_64-krackan.tar.gz
digest=f905100313c08ddf0367b14e63421a4d0ed4e76f378c9e3c84c713bec63782fc
printf '%s  %s\n' "$digest" "$archive" | sha256sum --strict -c - &&
  python3 install-llama-xdna2.py install --archive "$archive" --sha256 "$digest"
export PATH="$HOME/.local/bin:$PATH"

llama-xdna2 --version
llama-xdna2 --help
llama-xdna2 doctor
```

`doctor` reports CPU and NPU availability separately. It exits with `0` when both are available, `2` when only the CPU is available, and `1` when CPU prerequisites are missing. [Installer and signature verification](docs/installateur-v0.1.1-alpha.md)

### First conversation

```bash
llama-xdna2 model pull olala:Q8_0
llama-xdna2 run olala:Q8_0 --backend cpu --reasoning disabled
```

Confirm the download when prompted, then ask a question such as “What is the capital of France?” The answer streams as it is generated. Ask a follow-up or enter `/exit`. If `doctor` confirms NPU access, switch to `--backend hybrid`. When the GGUF is missing, `run` can also offer to download it.

### Choose and manage models

| Command | Purpose |
|---|---|
| `llama-xdna2 model search` | Browse the catalog. Add a term such as `Q5` to filter it. |
| `llama-xdna2 model list` | List installed models. |
| `llama-xdna2 model pull olala:Q8_0` | Download the pinned variant with confirmation, resume support, and integrity checks. |
| `llama-xdna2 model info olala:Q8_0` | Show architecture, quantization, size, checksums, license, and compatibility. |
| `llama-xdna2 model import /path/to/model.gguf` | Add a local GGUF to the store. Use `--name my-model` for a local name. |
| `llama-xdna2 model remove olala:Q8_0` | Remove the model after confirmation. The managed copy is deleted when its last reference is removed. The original imported file stays in place. |

`run` and `chat` are equivalent. Pass a catalog reference, a local model name, or `--model /path/to/model.gguf`. In a terminal, `llama-xdna2 chat --backend cpu` opens the picker. Turns share the same history, and `/clear` resets it. [GGUF model manager guide](docs/gestionnaire-gguf-v0.1.1-alpha.md)

| Option | Effect |
|---|---|
| `--backend cpu\|hybrid` | Select the backend explicitly. Hybrid rejects a model without qualification or an inaccessible NPU. |
| `--context 4096` | Context window including conversation history. The default is 4,096 tokens. |
| `--max-tokens 256` | Per-response generation budget, including reasoning. The defaults are 256 for chat and 8 for the short benchmark. |
| `--temperature 0.3` | Sampling temperature. A temperature of `0` selects greedy sampling. |
| `--reasoning disabled` | `default`, `disabled`, `enabled`, `low`, `medium`, or `high`, depending on the GGUF chat template. |

Safe2 delegates fused Mamba input projections to the NPU for eligible prefill batches of 96 to 512 tokens. The CPU handles short batches, other operations, recurrence, and decoding. The plug-in reports observed dispatches at shutdown when it has sent work to the NPU.

### Portable package compatibility

| Model | CPU | XDNA 2 hybrid |
|---|---|---|
| **Olala Q8_0 Safe2** | **Qualified** | **Qualified on Krackan** |
| Olala BF16, Q5_K_M | Unverified | Unverified |
| Olala Q4_K_M | Unverified | Unverified |
| Qwen3 1.7B Q8_0 | Unverified | Outside the included plug-in’s scope |
| Falcon H1R 7B Q8_0, Q4_K_M | Unverified | Outside the included plug-in’s scope |
| Ministral 3 3B Q8_0 text | Unverified | Outside the included plug-in’s scope |

Olala Q4_K_M has no official GGUF at the pinned revision. Other local GGUF files can be tried on CPU, with their compatibility status shown. [Catalog and pinned revisions](catalog/gguf-v1.json)

### Serve Olala and connect an app

Start the native OpenAI-compatible server. It listens on `127.0.0.1` by default. **The built-in web interface is unavailable in v0.1.1-alpha.**

```bash
llama-xdna2 serve --model olala:Q8_0 --backend hybrid --port 8080 --reasoning disabled
```

In a second terminal:

```bash
curl --fail-with-body --no-buffer http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"olala:Q8_0","messages":[{"role":"user","content":"Quelle est la capitale de la France ?"}],"max_tokens":24,"stream":true}'
```

In an OpenAI-compatible app on the same machine, select **Chat Completions**, set the base URL to `http://127.0.0.1:8080/v1`, and set the model to `olala:Q8_0`. The local configuration above works without an API key. Discover models with `GET /v1/models`. To continue a conversation, send the previous turns in `messages`. Use `"stream": true` for server-sent events. A request can set its own sampling temperature and generation budget. [Inference interface guide](docs/interface-v0.1.1-alpha.md)

### Short benchmark

```bash
llama-xdna2 bench --model olala:Q8_0 --backend hybrid
```

`bench` runs one prompt, generating up to 8 tokens by default with a configurable ceiling of 32. It reports prefill and decode throughput. In hybrid mode it checks that an XDNA 2 dispatch was observed. Use the research protocols below for reproducible scientific results.

### Upgrade or uninstall

To update or reinstall, follow the installation instructions with the selected package and its trusted checksum, using the same prefix. The installer activates the new engine after verification and retains the previous generation.

```bash
python3 install-llama-xdna2.py install --archive "$archive" --sha256 "$digest"
```

To remove the engine:

```bash
python3 install-llama-xdna2.py uninstall
```

To use another prefix, add `--prefix "$HOME/opt/llama-xdna2"` to both `install` and `uninstall`. The command will be in `$HOME/opt/llama-xdna2/bin`. The model store stays at `${XDG_DATA_HOME:-$HOME/.local/share}/llama-xdna2/models/`, independent of the installation prefix and binary version.

## 2. Developers

The source workflow uses the Git repository, the pinned llama.cpp fork, and the pinned compiler SDK. Set up the [build prerequisites](PREREQUISITES.md), then follow the [portable engine report](docs/moteur-portable-v0.1.1-alpha.md) to rebuild the CLI, server, and plug-in against the same GGML build.

```bash
bash scripts/build-portable-safe2.sh .work/rebuild-safe2
```

The [engine report](docs/moteur-portable-v0.1.1-alpha.md) and [third-party notices](THIRD_PARTY_NOTICES.md) document revisions, scripts, Safe2 artifacts, and redistribution terms. Project code is under the [MIT license](LICENSE).

## 3. Researchers

- [Reproduction protocols and commands](docs/protocoles-experimentaux.md) · [Native benchmark methodology](docs/methodologie-bancs-natifs.md) · [Results and profiles](STATUS.md)
- [TileControl guide and minimal probe with an oracle](docs/tilecontrol-aie2p.md#english-guide) · [Wi performance budget and measurement boundaries](docs/budget-wi-aie2p.md)
- [Previous bilingual README, English section](docs/history/README-before-user-guide.md#english) · [v0.1.0-alpha research dossier](docs/v0.1.0-alpha.md) · [Historical Olala/Qwen3 comparison](docs/comparaison-olala-qwen3-krackan.md)

The research notes retain the historical tables, plots, and measurements, along with the scope and limits of each protocol.

[Public v0.1.0-alpha README and research results](docs/history/readme-public-v0.1.0-alpha.en.md) · [Throughput plot](docs/krackan-performance.svg) · [Energy efficiency plot](docs/krackan-energy.svg)
