# olala-xdna2

[Français](readme-public-v0.1.0-alpha.fr.md)

olala-xdna2 is a community project for running and optimizing language models on AMD XDNA 2 under Linux. It builds on llama.cpp and uses Olala mini 7A1B as its primary optimization target. Qwen3, Falcon H1R and Ministral 3 test how broadly the backend applies. The project is independent of AMD, ROCm and OVHcloud.

- A hybrid CPU/NPU XDNA 2 backend for llama.cpp.
- Prefill optimizations for Olala’s Mamba-3 MIMO MoE architecture.
- Native AIE2P kernels, graph generators and HRX dispatch.
- Reusable TileControl hardware instrumentation that can run without an LLM.
- Open research with pinned builds, matched controls and documented negative results.

## Architecture and reference system

The llama.cpp fork keeps the GGML graph, tokenizer and model state on the host. A backend plugin selects supported prefill projections and dispatches native AIE2P programs to the NPU via HRX. The CPU handles the remaining operations and single-token decoding in the measured hybrid profiles. The separate TileControl tools instrument AIE2P graphs and return counter values through array streams. See the [backend architecture](../xdna-engine.md) and [TileControl guide](../tilecontrol-aie2p.md#english-guide).

The validated system is a Sapphire Edge IA with AMD Ryzen AI 5 340 (Krackan), Radeon 840M and an AMD XDNA 2 NPU with 32 compute tiles and a nominal 50 TOPS rating. Tests use Ubuntu 26.04.1 LTS, the `7.0.0-44-generic` kernel, `amdxdna`, NPU firmware `1.1.2.64`, FastFlow SDK `0.1.0` and FastFlowLM `1.0.14` where applicable. Hardware comparisons use Ubuntu Balanced and NPU Default. The [prerequisites](../../PREREQUISITES.md) give the pinned llama.cpp, IRON, mlir-aie and compiler versions. Hardware validation covers this Krackan platform.

## Native INT8 Wi projection

| Measurement through HRX synchronization | Result |
|---|---:|
| 20 independent projections chained in one command | **30.102 useful INT8 TOPS** |
| One isolated projection | **25.433 useful INT8 TOPS at 454.174 µs** |
| Isolated, CPU-readable INT16 (revalidation) | 20.963 useful INT8 TOPS at 551.020 µs |
| Isolated, including BF16 reconstruction (revalidation) | 10.291 useful INT8 TOPS at 1,122.465 µs |

The two batch orders yielded 30.091 and 30.102 useful INT8 TOPS. The latter reaches **60.20%** of the nominal 50 TOPS. Useful operations count two operations per multiply-accumulate over M512 × K1536 × N7344 and exclude padded columns. Both paths produce INT16 output. The batch returns at the end of the chain. A separate isolated replay measured 465.299 µs through HRX, 551.020 µs through CPU-visible INT16 and 1,122.465 µs through BF16 reconstruction. The [Wi timing budget](../budget-wi-aie2p.md) and [release dossier](../publication-v0.1.0-alpha.md) record those boundaries and the bitwise checks. The model-level measurements below use tokens and SoC energy.

## Inference on Krackan

Each CPU/NPU comparison uses its own CPU reference with the same GGUF. The tables report warm HTTP medians with 512 prompt tokens and 32 generated tokens, six physical CPU cores, Ubuntu Balanced and NPU Default. TTFT is time to first streamed token and TPOT is time per generated token. SoC power and energy use the Radeon driver's `power1_input` sensor and refer to its measurement scope. The benchmark reports sample counts, dispersion and the metering method. [Olala and Qwen3 protocol](../comparaison-olala-qwen3-krackan.md) · [Falcon and Ministral protocol](../falcon-ministral-krackan.md)

### Paired Q8_0 and Safe2 profiles

| Model and backend | Prefill t/s | Decode t/s | Mixed t/s | Tokens/J | J/token | SoC W | TTFT ms | TPOT ms | Mixed change | Tokens/J change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Olala Safe2 CPU | 263.02 | 32.72 | 187.75 | 6.85 | 0.1459 | 27.44 | 1948.4 | 30.56 | — | — |
| Olala Safe2 CPU/NPU | 303.10 | 32.72 | **206.01** | **8.23** | 0.1215 | 25.03 | 1690.7 | 30.55 | **+9.7%** | **+20.1%** |
| Qwen3-1.7B Q8_0 CPU | 232.60 | 30.62 | 169.18 | 5.65 | 0.1769 | 29.94 | 2202.6 | 32.64 | — | — |
| Qwen3-1.7B Q8_0 CPU/NPU | 257.29 | 30.58 | 181.06 | 6.11 | 0.1637 | 29.64 | 1991.6 | 32.67 | +7.0% | +8.0% |
| Falcon H1R 7B Q8_0 CPU | 48.42 | 7.17 | 36.51 | 1.12 | 0.8965 | 32.76 | 10576.9 | 139.40 | — | — |
| Falcon H1R 7B Q8_0 CPU/NPU | 47.65 | 7.19 | 36.11 | 1.10 | 0.9062 | 32.73 | 10747.1 | 138.99 | **−1.1%** | **−1.1%** |
| Ministral 3 8B Instruct Q8_0 CPU | 47.32 | 6.87 | 35.48 | 1.08 | 0.9240 | 32.78 | 10820.2 | 145.61 | — | — |
| Ministral 3 8B Instruct Q8_0 CPU/NPU | 52.07 | 6.86 | 37.91 | 1.17 | 0.8558 | 32.44 | 9835.6 | 145.73 | +6.9% | +8.0% |

### Paired Olala BF16 profiles

| Backend | Prefill t/s | Decode t/s | Mixed t/s | Tokens/J | J/token | SoC W | TTFT ms | TPOT ms | Mixed change | Tokens/J change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 294.93 | 22.28 | 173.71 | 8.50 | 0.1177 | 20.43 | 1737.9 | 44.89 | — | — |
| CPU/NPU IRON HIGHEST | 297.75 | 22.02 | 173.85 | 8.65 | 0.1156 | 20.10 | 1721.6 | 45.37 | +0.1% | +1.8% |
| CPU/NPU FastFlowLM MEDIUM | **343.51** | 22.09 | 188.07 | 9.45 | 0.1058 | 19.88 | 1491.8 | 45.27 | +8.3% | +11.3% |
| CPU/NPU resident mixer 8/24 M512 | 279.87 | 22.08 | 168.19 | **9.97** | 0.1003 | **16.73** | 1830.5 | 45.28 | −3.2% | **+17.3%** |

![Mixed inference throughput for CPU and CPU/NPU](../krackan-performance.svg)

![SoC energy efficiency for CPU and CPU/NPU](../krackan-energy.svg)

Qwen3, Falcon and Ministral use the shared Q/O attention offload path for M512 prefill, with 56, 88 and 68 dispatches per measured request respectively. Safe2 offloads 29 Mamba input projections. Olala has about 6.8 billion parameters with about 1 billion active per token. Qwen3 is a dense 1.7B Transformer. Safe2 uses mostly Q8_0 with selected higher-precision tensors, and the hybrid backend converts weights as needed for its NPU kernels. Each pair keeps its own tokenizer and model weights fixed. Differences in architecture, tokenization, active parameters and delegated operators limit conclusions from absolute cross-model rates. [Model and backend details](../comparaison-olala-qwen3-krackan.md) · [Falcon and Ministral details](../falcon-ministral-krackan.md)

## Compatibility and numerical validation

| Profile | Status on Krackan | Scope |
|---|---|---|
| Olala mini 7A1B Safe2 CPU and CPU/NPU | **Stable** | CPU reference and validated 29-projection hybrid prefill. Mamba recurrence and decoding run on CPU. |
| Qwen3-1.7B Q8_0 CPU and CPU/NPU | CPU reference / **experimental hybrid** | Corrected M512 Q/O path reached maximum sampled L2 errors of 0.344% (Q), 0.439% (O) and 98.235% top-1 agreement over four WikiText-2 blocks. |
| Falcon H1R 7B Q8_0 CPU and CPU/NPU | CPU reference / **hybrid not recommended** | 0.361% maximum sampled L2 error and 98.039% top-1 agreement over two blocks. Hybrid mixed throughput and efficiency both fell. |
| Ministral 3 8B Instruct Q8_0 CPU and CPU/NPU | CPU reference / **experimental hybrid** | 0.395% maximum sampled L2 error and 99.412% top-1 agreement over two blocks. |
| Olala BF16 CPU, IRON HIGHEST, FastFlowLM MEDIUM and resident mixer | CPU reference / **experimental hybrids** | Separate placement and numerical controls for each profile. The resident mixer improves efficiency while reducing mixed throughput in this workload. |
| Olala with NPU Mamba recurrence during decode | **Not recommended** | A separate matched benchmark reached 16.76 t/s with NPU recurrence and 33.76 t/s with CPU recurrence. |

The local projection check uses a 1% sampled L2 threshold in the Qwen3, Falcon and Ministral validations. The logit checks report top-1 agreement and KL divergence separately. Wi bitwise checks cover independent INT16 outputs and the corresponding BF16 reconstruction. FastFlowLM’s separate Qwen3 NPU configuration uses a Q4_1 package and its own frontend. The supported package, GGUF Q8_0 limitations and CPU Q4_1 controls are documented separately. [Safe2 validation](../protocoles-experimentaux.md) · [Qwen3 hybrid validation](../qwen3-hybride-xdna2.md) · [BF16 checks](../bfp16-fastflowlm.md) · [Qwen3 FastFlowLM study](../qwen3-npu-controle.md)

## TileControl hardware instrumentation

The reusable [packet generator](../../scripts/tilecontrol_packet.py) and [minimal example](../../examples/tilecontrol/minimal.py) program AIE2P counters and return register values through the array streams. The guide covers event selection, reply IDs, synchronization, analytical checks, core/MemTile cross-calibration and a host `CLOCK_MONOTONIC_RAW` bracket. The minimal example verifies five known event counts without model weights.

On core (7,2), the Wi window contains a median 604,955.5 cycles, including 368,640 cycles issuing matrix packets, 129,674 cycles issuing other packets and a median of 106,641.5 grouped stall cycles. Simultaneous measurements resolved memory and lock stalls. Memory-module bank conflicts were measured independently. The 20-Wi bracket bounds average counter frequency in its own window. Instantaneous isolated-Wi frequency and individual firmware costs remain unresolved. The guide distinguishes core cycles, Shim drain, synchronization, HRX return and the two host output boundaries. [TileControl methods and commands](../tilecontrol-aie2p.md#english-guide) · [Timing budget](../budget-wi-aie2p.md)

## Install, run and reproduce

Follow the [pinned prerequisites](../../PREREQUISITES.md) to prepare the local toolchain, device access and separately distributed GGUF weights. The [release dossier](../publication-v0.1.0-alpha.md) describes the clean checkout, PDI reconstruction and archived controls. From the repository root, after installation:

```bash
bash scripts/audit.sh
python3 -B scripts/check-accelerators.py npu
bash scripts/native-chat.sh --reasoning-effort low
bash scripts/baseline.sh cpu
bash scripts/native-bench.sh mamba-fused 0 36
```

The last two commands run local benchmark recipes. Use the [HTTP benchmark protocol](../comparaison-olala-qwen3-krackan.md) for the tables above. On a shared Krackan, run measurements serially and use the same lock across checkouts. The following recipe builds and runs the model-independent TileControl probe with the pinned IRON environment.

```bash
export TMPDIR="$PWD/.work/tmp" NPU_CACHE_HOME="$PWD/.work/npu-cache"
mkdir -p "$TMPDIR" "$NPU_CACHE_HOME" .work/results
sdk=.work/iron/bin/python
lock=${OLALA_BENCH_LOCK:-"$PWD/.work/results/decode-state.lock"}
"$sdk" -B examples/tilecontrol/minimal.py build .work/tilecontrol-minimal
flock -w 120 "$lock" "$sdk" -B examples/tilecontrol/minimal.py run .work/tilecontrol-minimal
```

## Roadmap

- Test Olala Q4 and Q5, then mixed 4/5/8/16-bit quantization.
- Explore AIE2P-local decompression and reduce DDR transfers.
- Accelerate decoding and generalize the XDNA 2 backend.
- Explore coordinated scheduling across CPU, NPU and iGPU.
- Target more than 30 useful TOPS for an isolated projection and investigate paths toward 35 useful TOPS.

## Credits and licensing

The project’s own code uses the [MIT license](../../LICENSE). The [third-party notices](../../THIRD_PARTY_NOTICES.md) identify dependency and model terms. Thanks to the llama.cpp and GGML contributors, OVHcloud for Olala and its llama.cpp fork, and the AMD and ROCm contributors whose documentation and tools make native AIE2P programming and observability possible. [llama.cpp](https://github.com/ggml-org/llama.cpp) · [Olala](https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B) · [FastFlow SDK](https://rocm.github.io/FastFlow-SDK/) · [AMD AIE-ML v2 events](https://docs.amd.com/r/en-US/am027-versal-aie-ml-v2/AIE-ML-v2-Events) · [ROCm HRX observability](https://github.com/ROCm/hrx-system/blob/main/docs/reference/amd/xdna/observability.md#returning-counters-through-array-streams)
