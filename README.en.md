# llama-xdna2

[Français](README.md) · [Downloads and verification](docs/telechargements-v0.1.2-alpha.md) · [Published v0.1.1-alpha](https://github.com/maccappuccino/olala-xdna2/releases/tag/v0.1.1-alpha)

**llama-xdna2** is a local GGUF inference engine for Linux with a hybrid backend designed for AMD XDNA 2. **Olala**, OVHcloud’s LLM, is the model specifically optimized for this engine. The independent `olala-xdna2` project uses llama.cpp/GGML through the OVH fork.

[Pre-release v0.1.2-alpha](https://github.com/maccappuccino/olala-xdna2/releases/tag/v0.1.2-alpha) · [Generic CPU binary](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.2-alpha/llama-xdna2-v0.1.2-alpha-ui-linux-x86_64-generic.tar.gz) · [Krackan CPU/NPU binary](https://github.com/maccappuccino/olala-xdna2/releases/download/v0.1.2-alpha/llama-xdna2-v0.1.2-alpha-ui-linux-x86_64-krackan.tar.gz)

[1. Users](#1-users) · [2. Developers](#2-developers) · [3. Researchers](#3-researchers)

## 1. Users

### Choose a distribution

| Distribution | Requirements and verified scope |
|---|---|
| `linux-x86_64-generic` · CPU | Linux x86-64, `/proc`, glibc 2.39 or later, `GLIBCXX_3.4.32`. Commands were tested on physical Krackan hardware in an isolated Ubuntu Base 24.04.5 userland with Python 3.12 and no NPU access. Under QEMU user-mode emulation, the engine generated text with `qemu64` without AVX and `Haswell-noTSX` with AVX2 and no AVX-512. |
| `linux-x86_64-krackan` · CPU and XDNA 2 hybrid | Physical Krackan, AMD Ryzen AI 5 340, Ubuntu 26.04 x86-64, kernel `7.0.0-48-generic`, glibc 2.43, Python 3.14, Bash and `realpath`. Hybrid requires the `amdxdna` driver, the verified `1.1.2.64` firmware and read/write access to `/dev/accel/accel0`. HRX and the AIE images are included. |

Both builds use the x86-64 ELF loader, `libstdc++.so.6`, `libgcc_s.so.1` and `libgomp.so.1`. The generic build runs without HRX, an NPU, NumPy or `ml_dtypes`. The QEMU checks cover kernel selection and short generation. Other physical processors remain outside the verified scope. Allow 6.40 GiB for the Safe2 GGUF or 12.66 GiB for Olala BF16, plus memory for the context. [Requirements](PREREQUISITES.md) · [Generic CPU validation](docs/validation-cpu-generic-v0.1.2-alpha.md)

### Verify and install

Put the chosen archive, the installer, `SHA256SUMS`, its signature and the public key in one directory. Compare the key’s SPKI fingerprint with a previously authenticated official channel. These commands use OpenSSL to verify the signature, check the installer and the selected archive, then install to `~/.local` without sudo, a Git checkout or compilation. The [download page](docs/telechargements-v0.1.2-alpha.md) lists all seven release files.

```bash
archive=llama-xdna2-v0.1.2-alpha-ui-linux-x86_64-generic.tar.gz
# archive=llama-xdna2-v0.1.2-alpha-ui-linux-x86_64-krackan.tar.gz

key=llama-xdna2-release-public.pem
expected_spki=ea494f3394a15759830da4d1880eb14c935418aff78317c3eef2b7b5628b1e41
actual_spki=$(openssl pkey -pubin -in "$key" -outform DER | sha256sum | awk '{print $1}')

test "$actual_spki" = "$expected_spki" &&
  openssl dgst -sha256 -verify "$key" -signature SHA256SUMS.sig SHA256SUMS &&
  checksums=$(awk -v archive="$archive" '
    $2 == "install-llama-xdna2.py" { ++installer; print }
    $2 == archive { ++binary; print }
    END { if (installer != 1 || binary != 1) exit 1 }
  ' SHA256SUMS) &&
  printf '%s\n' "$checksums" | sha256sum --strict -c - &&
  python3 install-llama-xdna2.py install --archive "$archive" \
    --checksums SHA256SUMS --signature SHA256SUMS.sig --public-key "$key"
```

`doctor` reports CPU and NPU availability separately. The generic build shows the selected GGML module and exits with `0` when the CPU is ready or `1` when CPU prerequisites fail. The Krackan build exits with `0` when both backends are available, `2` when only the CPU is available and `1` when CPU prerequisites fail.

```bash
export PATH="$HOME/.local/bin:$PATH"
llama-xdna2 --version
llama-xdna2 --help
llama-xdna2 doctor
```

### First conversation

```bash
llama-xdna2 model pull olala:Q8_0
llama-xdna2 run olala:Q8_0 --backend cpu --reasoning disabled
```

Confirm the download when prompted, then ask a question such as “What is the capital of France?” The answer streams as it is generated. Ask a follow-up or enter `/exit`. On the Krackan build, once `doctor` confirms NPU access, switch to `--backend hybrid --npu-profile safe2`. When the GGUF is missing, `run` can also offer to download it.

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
| `--backend cpu\|hybrid` | Select the backend explicitly. Hybrid is available in the Krackan build and checks the model, profile and NPU access. |
| `--context 4096` | Context window including conversation history. The default is 4,096 tokens. |
| `--max-tokens 256` | Per-response generation budget, including reasoning. The defaults are 256 for chat and 8 for the short benchmark. |
| `--temperature 0.3` | Sampling temperature. A temperature of `0` selects greedy sampling. |
| `--reasoning disabled` | `default`, `disabled`, `enabled`, `low`, `medium`, or `high`, depending on the GGUF chat template. |

### Qualified model matrix

| GGUF reference | Generic CPU | Krackan CPU | Krackan hybrid |
|---|---|---|---|
| `olala:Q8_0` · recommended Safe2 | Qualified | Qualified | `safe2` |
| `olala:BF16` | Qualified | Qualified | `bf16-highest`, `bf16-medium`, `bf16-resident` |
| `qwen3:1.7b-Q8_0` | Qualified | Qualified | `qwen3-qo` |
| `ministral-3:8b-Q8_0` · official Instruct text GGUF | Unverified | Qualified | `ministral8b-qo` |
| `ministral-3:3b-Q8_0` · text | Unverified | Unverified | Unavailable |
| `falcon-h1r:7b-Q8_0`, `falcon-h1r:7b-Q4_K_M` | Unverified | Unverified | Unavailable |
| `olala:Q5_K_M`, `olala:Q4_K_M` | Unverified | Unverified | Unavailable |

Qualification applies to the pinned GGUF files and the configurations above. Ministral 3B is a separate entry from the 8B model. Olala Q4_K_M has no official GGUF at the pinned revision. Import a local file to try it on CPU and inspect its compatibility status. [Catalog, pinned sources and evidence](catalog/gguf-v1.json)

### Select an NPU profile

Add `--backend hybrid --npu-profile PROFILE` with the matching GGUF. Safe2 is the default profile when you select `--backend hybrid` alone. The engine rejects unsupported combinations. Token-by-token decoding runs on CPU, along with operations and batches outside the delegation scope.

| Profile | Work delegated for eligible batches |
|---|---|
| `safe2`, `bf16-highest` | Fused Mamba input projections for 96 to 512 tokens, using the 128, 256 and 512 images. |
| `bf16-medium` | Fused Mamba input projections for exact 512-token batches. |
| `bf16-resident` | Mixer Wi and Wo projections and recurrence for 128, 256 or 512 tokens. Recurrence advances in causal windows of 128. |
| `qwen3-qo`, `ministral8b-qo` | Q and O attention projections for exact 512-token batches. |

```bash
llama-xdna2 run olala:BF16 --backend hybrid --npu-profile bf16-highest
llama-xdna2 chat qwen3:1.7b-Q8_0 --backend hybrid --npu-profile qwen3-qo
llama-xdna2 serve --model ministral-3:8b-Q8_0 --backend hybrid --npu-profile ministral8b-qo
```

The `bf16-resident` profile has additional Python dependencies. Install NumPy 2.5.3 and `ml_dtypes` 0.6.0 in a user environment and, if needed, set `LLAMA_XDNA2_RESIDENT_PYTHON` to that interpreter’s absolute path. The worker uses logical CPUs 0, 1, 2 and 4, the affinity tested on Krackan. The first delegated batch packs the Wi and Wo weights in memory. [Resident profile setup commands](docs/validation-bf16-resident-v0.1.2-alpha.md#utilisation)

```bash
python3 -m venv "$HOME/.local/share/llama-xdna2/resident-venv"
"$HOME/.local/share/llama-xdna2/resident-venv/bin/python" -m pip install --only-binary=:all: numpy==2.5.3 ml_dtypes==0.6.0
export LLAMA_XDNA2_RESIDENT_PYTHON="$HOME/.local/share/llama-xdna2/resident-venv/bin/python"
llama-xdna2 run olala:BF16 --backend hybrid --npu-profile bf16-resident
```

### Serve Olala and connect an app

Start the native OpenAI-compatible server. It listens on `127.0.0.1` by default. **The built-in web interface is unavailable in v0.1.2-alpha.**

```bash
llama-xdna2 serve --model olala:Q8_0 --backend cpu --port 8080 --reasoning disabled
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
llama-xdna2 bench --model olala:Q8_0 --backend cpu
llama-xdna2 bench --model olala:BF16 --backend hybrid --npu-profile bf16-medium
```

`bench` runs one prompt, generating up to 8 tokens by default with a configurable ceiling of 32. It reports prefill and decode throughput. In hybrid mode it checks that an XDNA 2 dispatch was observed. The second command uses the Krackan build. MEDIUM, the resident mixer and the Q/O profiles require a benchmark context of at least 1,024 tokens. The research protocols document the historical measurements.

### Upgrade or uninstall

To update or reinstall, repeat the verification and installation procedure above with the selected bundle and the same prefix. The installer activates the new engine after verification and retains the previous generation.

To remove the engine:

```bash
python3 install-llama-xdna2.py uninstall
```

To use another prefix, add `--prefix "$HOME/opt/llama-xdna2"` to both `install` and `uninstall`. The command will be in `$HOME/opt/llama-xdna2/bin`. The model store stays at `${XDG_DATA_HOME:-$HOME/.local/share}/llama-xdna2/models/`, independent of the installation prefix and binary version.

## 2. Developers

The source workflow uses the Git repository, the pinned llama.cpp fork, and the pinned compiler SDK. Set up the [build prerequisites](PREREQUISITES.md), then follow the [portable engine report](docs/moteur-portable-v0.1.1-alpha.md) to rebuild the CLI, server, and plug-in against the same GGML build.

```bash
bash scripts/build-portable-safe2.sh .work/rebuild-krackan
bash scripts/build-portable-generic.sh .work/generic-v0.1.2-alpha build
```

The second script uses the local Ubuntu 24.04 userland described in the [generic CPU report](docs/validation-cpu-generic-v0.1.2-alpha.md). The [third-party notices](THIRD_PARTY_NOTICES.md) and validation reports document redistribution. Project code is under the [MIT license](LICENSE).

## 3. Researchers

- [Reproduction protocols and commands](docs/protocoles-experimentaux.md) · [Native benchmark methodology](docs/methodologie-bancs-natifs.md) · [Results and profiles](STATUS.md)
- [TileControl guide and minimal probe with an oracle](docs/tilecontrol-aie2p.md#english-guide) · [Wi performance budget and measurement boundaries](docs/budget-wi-aie2p.md)
- [Previous bilingual README, English section](docs/history/README-before-user-guide.md#english) · [v0.1.0-alpha research dossier](docs/v0.1.0-alpha.md) · [Historical Olala/Qwen3 comparison](docs/comparaison-olala-qwen3-krackan.md)

The research notes retain the historical tables, plots, and measurements, along with the scope and limits of each protocol.

The following figures come from the research engine on Krackan. With Olala BF16, FastFlowLM MEDIUM reached **383.54 tokens/s for M512 prefill**. The resident 8/24 mixer reached **171.73 tokens/s for 512 + 32** in its matched trial. Each campaign has its own conditions and metrics. The v0.1.2-alpha binary smoke checks establish compatibility and provide no new throughput baseline. [MEDIUM campaign](docs/bfp16-fastflowlm.md#modèle-complet-et-qualité) · [Resident 8/24 mixer campaign](docs/mamba-resident-projections.md)
