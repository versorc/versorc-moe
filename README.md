# VersorC MoE (`versorc-moe`)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![CI](https://github.com/versorc/versorc-moe/actions/workflows/ci.yml/badge.svg)](https://github.com/versorc/versorc-moe/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/versorc/versorc-moe?color=brightgreen)](https://github.com/versorc/versorc-moe/releases/tag/v0.1.0)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25263134.svg)](https://doi.org/10.5281/zenodo.25263134)
[![Rust: 2021](https://img.shields.io/badge/Rust-2021%20Edition-orange.svg)](https://www.rust-lang.org/)
[![Compute: Vulkan 1.3 | AVX2](https://img.shields.io/badge/Compute-Vulkan%201.3%20%7C%20AVX2-red.svg)](crates/versorc-tiering)
[![Math: versorc-math](https://img.shields.io/badge/Math-versorc--math%20v0.2.1-purple.svg)](https://crates.io/crates/versorc-math)
[![API: OpenAI | Anthropic | Ollama](https://img.shields.io/badge/API-OpenAI%20%7C%20Anthropic%20%7C%20Ollama-green.svg)](crates/versorc-cli)
[![Bindings: C-ABI | PyO3](https://img.shields.io/badge/Bindings-C--ABI%20%7C%20PyO3-yellow.svg)](crates/versorc-bridge-ffi)
[![Hugging Face: VersorC](https://img.shields.io/badge/Hugging%20Face-VersorC%20.vrc%20Models-ffd21e.svg)](https://huggingface.co/VersorC)

**VersorC MoE** is a pure-Rust inference engine designed for **Mixture-of-Experts (MoE)** models on consumer and workstation hardware. Built on portable **Vulkan 1.3** compute, it pairs **geometric-algebra weight and KV-cache compression** ([`versorc-math`](https://github.com/versorc/versorc-math)) with **four-tier heterogeneous memory stratification** (discrete GPU VRAM, integrated GPU UMA & zero-copy GTT, host DDR5 staging, and Linux `io_uring` NVMe) so large sparse models run smoothly across everyday GPU setups.

It ships as a single self-contained binary with an ahead-of-time streaming `.gguf` → `.vrc v6` compiler, a 64-byte cache-aligned terminal UI, native Python bindings (`versorc-moe`), and a multi-protocol HTTP server for coding agents (`Hermes`, `Claude Code`, `OpenCode`, `Cline`, `Aider`, `Continue`).

**Run a 30.5B MoE model (`Qwen3-30B-A3B`) at `29.3–31.6 tok/s` decode and `163.2 tok/s` prefill on a 6 GB laptop GPU + 16 GB RAM**—with `0` major page faults, `1.36 GB` host RSS, and valid JSON tool calls in `1.16 s`.

---

## Quickstart (One Command)

### Prerequisites & Platform Support
- **Supported today (`v0.1`):** **Linux `x86_64` / `aarch64`** with a **Vulkan 1.3** GPU driver (NVIDIA, AMD RADV, or Intel ANV), **Rust 1.87+** (`rustup`), and `curl` (or `wget`).
- **Planned (`v0.2`):** Windows (`x86_64`) and macOS (MoltenVK / Metal) support.

### 1. Build from Source
```bash
git clone https://github.com/versorc/versorc-moe.git
cd versorc-moe
cargo build --release --bin versorc-moe --bin versorc-audit
```

### 2. Pull & Run a Pre-Compiled `.vrc v6` Model Immediately
`versorc-moe run` resolves local models or downloads pre-crystallized `.vrc v6` containers directly from [**huggingface.co/VersorC**](https://huggingface.co/VersorC) into `~/.local/share/versorc/models` (with HTTP resume and zero compile wait), or pulls & auto-compiles any public `.gguf` from Hugging Face Hub:

```bash
# List curated pre-compiled .vrc v6 aliases (granite-1b, granite-3b, olmoe-7b, qwen3-30b)
./target/release/versorc-moe pull --list

# Fast 100%-VRAM MoE chat (~164 tok/s on 6 GB GPU, 1.8 GB download)
./target/release/versorc-moe run granite-3b

# 30.5B MoE Dual-GPU Strata chat (18.7-31.1 tok/s on 6 GB GPU + 16 GB RAM, 10.24 GiB .vrc)
./target/release/versorc-moe run qwen3-30b --no-think

# Launch full-screen 64B-aligned DOP Terminal UI or 1-command 64K Hermes Agent session (auto-releases VRAM on exit)
./target/release/versorc-moe run olmoe-7b --tui
./target/release/versorc-moe run granite-3b --hermes --launch   # 100% VRAM + 65,536-token KV (~2.9 GiB VRAM)
./target/release/versorc-moe run qwen3-30b --hermes --launch    # 30.5B MoE + 65,536-token KV (~5.1 GiB VRAM)

# Or pull & auto-compile any third-party Hugging Face GGUF
./target/release/versorc-moe pull hf:<owner>/<repo>/<model.gguf> --prune-gguf
```

### 3. Compile Any Local `.gguf` with Smart Defaults
```bash
# Auto-selects --autonomous, Clifford4-DP4A (4.25 bpw), and Mixed Strata E8-DP4A (2.25 bpw) on VRAM overflow
./target/release/versorc-moe compile path/to/model.gguf

# Override model store directory if desired (default: ~/.local/share/versorc/models + ./models)
export VERSORC_MODELS_PATH=/mnt/nvme/versorc-models
```

---

## Using with Coding Harnesses & Python

### Coding Harnesses (`Hermes Agent`, `Claude Code`, `OpenCode`, `Cline`, `Aider`, `Continue`)
Use `--hermes --launch` for a **single-command managed Hermes Agent session**: VersorC downloads the `.vrc v6` model if needed, boots a real **65,536-token `TurboQuant64` (`4.50 bpw`)** server in the background, configures Hermes automatically, launches Hermes in your terminal, and **stops the server and releases 100% of GPU VRAM on exit**:

```bash
# Single-command managed Hermes session (download + 64K server + auto-config + clean VRAM exit)
./target/release/versorc-moe run granite-3b --hermes --launch    # 163-199 tok/s, 2.9 GiB VRAM
# or for the 30.5B MoE:
./target/release/versorc-moe run qwen3-30b --hermes --launch     # 27-28 tok/s, 5.1 GiB VRAM + iGPU UMA/GTT

# Or run the 64K server standalone and auto-connect Hermes from another terminal:
./target/release/versorc-moe run qwen3-30b --hermes
./target/release/versorc-moe harness connect hermes --port 11434

# Verify all 5 wire protocols live (OpenAI, Anthropic, Ollama, KV prefix cache, tool calls)
./target/release/versorc-moe harness verify --port 11434
./target/release/versorc-moe harness config claude-code --port 11434
```

### Python — OpenAI SDK (Recommended for Agents, LangChain, DSPy, Pydantic-AI)
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="versorc")
resp = client.chat.completions.create(
    model="qwen3-30b-a3b-mixed-c4-e8",
    messages=[{"role": "user", "content": "Write a Rust ring buffer."}],
)
print(resp.choices[0].message.content)
```

### Python — In-Process Native Bindings (`versorc-moe` via Maturin/PyO3)
```bash
cd crates/versorc-py && pip install maturin && maturin develop --release
```
```python
import versorc_moe

engine = versorc_moe.VrcEngine(
    "models/qwen3-30b-a3b-mixed-c4-e8.vrc",
    device="auto",   # Multi-tier Vulkan 1.3 (dGPU VRAM + iGPU UMA/GTT + DDR5 + NVMe)
    ctx_size=4096,   # or 65536 (auto-selects TurboQuant64 KV cache)
    kv_cache="auto",
)
print(engine.chat([{"role": "user", "content": "Hello!"}], max_tokens=128, no_think=True))
print(engine.get_metrics())
```

---

## Empirical Silicon Benchmarks

All measurements below were collected directly on physical consumer laptop silicon using `versorc-audit silicon-roofline` (`VkQueryPool` hardware GPU timestamps, NVML/DRM power & clock sensors, `/proc/self/stat` fault counters, and `/proc/diskstats`):

- **Test Platform:** AMD Ryzen 7 6800H (8C/16T AVX2) · NVIDIA GeForce RTX 4050 Laptop (6 GB GDDR6, `192 GB/s` peak) · AMD Radeon 680M iGPU (RADV REMBRANDT, `48 GB/s` DDR5 UMA + GTT) · 16 GB DDR5 · NVMe Gen4 SSD · Ubuntu Linux · Vulkan 1.3

| Model & Tier Configuration | Params (Total / Active) | Container Size | KV Codec (`ctx`) | Prefill (`tok/s`) | Decode (`tok/s`) | dGPU GDDR6 (`S1a`) | iGPU UMA (`S1b`) | GPU Bubble (`S2`) | `majflt` (`S6a`) | `H3` Tool Call |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Granite-3.1-1B-A400M** *(Full VRAM)* | `1.3B / 400M` | `777 MB` | `Q8` (`4096`) | **`1,491.0`** | **`235.0–325.3`** | `39.0–57.2%` | — | `6.0–18.5%` | **`0`** | — |
| **Granite-3.1-3B-A800M** *(Full VRAM)* | `3.3B / 800M` | `1.8 GB` | `Q8` (`4096`) | **`777.5`** | **`164.2–171.6`** | `46.1%` | — | **`7.4%`** | **`0`** | **`169.0 ms`** |
| **OLMoE-1B-7B** *(Full VRAM `C4-DP4A`)* | `6.9B / 1.3B` | `3.6 GB` | `Q8` (`4096`) | **`675.5`** | **`165.5–171.3`** | **`61.7–65.0%`** | — | **`7.0%`** | **`0`** | **`358.5 ms`** |
| **OLMoE-1B-7B** *(Mixed `C4+E8` Full VRAM)* | `6.9B / 1.3B` | `3.2 GB` | `Q8` (`4096`) | **`648.3`** | **`164.9–174.0`** | **`54.2%`** (`2.78 GB` VRAM) | — | **`4.9%`** | **`0`** | **`239.5 ms`** |
| **OLMoE-1B-7B** *(Long Context in 6 GB)* | `6.9B / 1.3B` | `3.6 GB` | `Q8` (`16384`) | `371–392` | **`153.3`** | `1024/1024` VRAM | — | `< 8%` | **`0`** | — |
| **Qwen3-30B-A3B** *(Dual-GPU Strata `C4+E8`)* | **`30.5B / 3.3B`** | **`10.4 GiB`** | `Q8` (`4096`) | **`163.2`** | **`29.3–31.6`** | **`89.2 GB/s`** (`46.5%`) | **`27.3 GB/s`** (`56.8%`) | **`33.0%`** | **`0`** (`1.36 GB` RSS) | **`1,160 ms`** |
| **Granite-3.1-3B-A800M** *(`--hermes` 64K Agent)* | `3.3B / 800M` | `1.8 GB` | `TQ64` (`65536`) | `171` *(17.4K)* | **`163.0–198.9`** | `2.91 GiB` VRAM | — | — | **`0`** | **`0.73 s`** *(Turn 2 KV hit)* |
| **Qwen3-30B-A3B** *(`--hermes` 64K Agent)* | **`30.5B / 3.3B`** | **`10.4 GiB`** | `TQ64` (`65536`) | `55–72` *(4.8K–11.9K)* | **`27.0–28.3`** *(10.7–11.9 @ 13.7K)* | `5.12 GiB` VRAM | `4,864` UMA+GTT | — | **`0`** *(183 DDR5)* | **`2.77 s`** (`99.3%` KV hit) |

### Highlights from `Qwen3-30B-A3B` (`30.5B` on 6 GB VRAM + 16 GB RAM)
- **Two-Tier Mixed VRAM Packing (`Tier 0`):** RTX 4050 holds **`2,006 / 6,144`** experts (`1,280` `Clifford4-DP4A` + `726` `E8-DP4A` in `3,978.8 MB`, `32.6%`) plus dense attention, LM head, and `Q8` KV-cache (`4096` ctx) at full `2,640 MHz` boost (`89.2 GB/s`).
- **Zero-Copy Dual-Arena iGPU Co-Execution (`Tier 1`):** AMD Radeon 680M executes all remaining **`4,138 / 4,138`** cold `E8-DP4A` experts directly from zero-copy Vulkan memory (`3,049` `DEVICE_LOCAL` UMA + `1,089` `HOST_CACHED` GTT = `5.24 GB`) at **`27.3 GB/s` (`56.8%` DDR5 roofline)** with `0` per-token staging copies and **`56.2 µs/layer`** PCIe activation sync RTT.
- **Online Zipf Promotion (`S5c`):** Live frequency-weighted expert swapping increases VRAM hit-rate by **`+5.7 pp`** (`32.6% → 38.3%`, `32` swaps in `32.2 ms`, `0` thrashing evictions, `0` mmap fallbacks), driving sustained decode acceleration (`1.10×`, `28.6 → 31.6 tok/s`).
- **Harness Readiness (`H1`–`H3`):** `0.7%` `llguidance` grammar overhead (`219 µs/tok`), **`99.6%`** multi-turn KV prefix reuse (`1,186.6 ms → 203.8 ms`, `5.82×` speedup, `0` evictions), and valid JSON tool calls (`{"name":"read_file","arguments":{"path":"Cargo.toml"}}`) in `1.16 s`.
- **Extreme Overflow Path (`Tier 2` & `Tier 3`):** For models larger than combined dGPU VRAM + iGPU UMA/GTT, overflow experts automatically tier into Host DDR5 RAM and Linux `io_uring` 4096B-aligned NVMe reads streaming directly into the iGPU `DP4A` staging ring.

---

## Architecture & Technical Foundations

### 1. Geometric Algebra Compression ([`versorc-math`](https://github.com/versorc/versorc-math))
Outlier channels degrade low-bit integer quantization. VersorC applies orthogonal **Dyadic Walsh-Hadamard Versor** rotations ($R^T R = I$, computed in $O(N \log N)$ additions/subtractions with zero multiplications) to homogenize activation and weight variance before low-bit lattice quantization:

| Codec | Effective Precision | Layout | Target Stratum | Measured Properties |
| :--- | :---: | :--- | :--- | :--- |
| **`Clifford4-Sym-DP4A`** | `4.25 bpw` | 68 B / 128 weights | Tier 0 dGPU VRAM & Dense Attention | Hardware Vulkan `dotPacked4x8` (`SPV_KHR_integer_dot_product`), zero-point free |
| **`E8-DP4A`** | **`2.25 bpw`** | 36 B / 128 weights | Tier 0 Mixed Tail, Tier 1 iGPU UMA/GTT & NVMe | Conway–Sloane $E_8$ Gosset lattice (`cos = 0.9660`, `-47%` footprint vs C4) |
| **`Clifford3-G64`** | `3.25 bpw` | 52 B / 128 weights | Mid-density VRAM / CPU | 3-bit Lloyd-Max centroids per 64-weight group |
| **`KvQ8Block64`** | `8.50 bpw` | 68 B / 64 values | VRAM KV-Cache (`--kv-cache q8`, default) | `-47%` KV VRAM (`cos = 0.99999`), unlocks `16K` context in 6 GB VRAM |
| **`TurboQuantBlock64`** | `4.50 bpw` | 36 B / 64 values | VRAM KV-Cache (`--kv-cache turboquant`) | `-72%` KV VRAM (`cos = 0.9964`), fused FWHT + FlashAttention-2 Q-tiled prefill |

Additional mathematical primitives verified in-process by `versorc-audit module-matrix`: `PlanarSpinorBank` YaRN RoPE (`isometry err = 3.7e-9`), `DyadicWalshVersor` (`isometry err = 1.6e-8`), and `VrcQuire64` exact accumulators (`err = 0.0e0`).

### 2. Four-Tier Physical Memory Hierarchy (`PhysicalTierStore` & Dual-GPU Strata)
```
┌────────────────────────────────────────────────────────────────────────────┐
│ Tier 0 — Discrete GPU VRAM (Vulkan 1.3 Two-Tier Mixed C4 + E8 Arena)      │
│   Dense Attention (Q/K/V/O) · QK-Norm · RoPE · Q8/TQ64 KV-Cache · Routers │
│   LM Head · Hot MoE Experts (Clifford4-DP4A + packed E8-DP4A, Online Zipf)│
├────────────────────────────────────────────────────────────────────────────┤
│ Tier 1 — Integrated GPU Zero-Copy UMA + GTT (Co-Executing Vulkan Compute) │
│   Primary DEVICE_LOCAL UMA + Secondary HOST_CACHED GTT (E8-DP4A 2.25 bpw) │
│   Grouped TILE_M=8 prefill GEMM + overlapped decode with dGPU hot MoE     │
├────────────────────────────────────────────────────────────────────────────┤
│ Tier 2 — Pinned Host DDR5 Pool -> iGPU HW DP4A Staging Ring               │
│   Overflow experts beyond iGPU UMA+GTT caps (with 1.8 GiB OS RAM floor)   │
├────────────────────────────────────────────────────────────────────────────┤
│ Tier 3 — NVMe Gen4 SSD (Linux io_uring Async Batch Reader -> iGPU Ring)   │
│   Extreme overflow experts (> VRAM + UMA + GTT + RAM), 4096B aligned      │
└────────────────────────────────────────────────────────────────────────────┘
```

### 3. Standalone `.vrc v6` Container & Low-RAM Streaming Compiler
- **Self-contained DOP layout:** Embeds BPE vocabulary, sorted merges, `tokenizer.chat_template`, global embeddings/LM head, dense attention layers, per-head `QK-Norm`, router weights, and 4096-byte page-aligned MoE expert tables with parallel IEEE 802.3 CRC32 verification.
- **Layer-by-layer streaming emission:** `VrcAutonomousWriter::write_to_file_streaming` quantizes all experts in a layer in parallel across CPU cores, streams the layer to disk, and immediately drops its buffers—compiling 30.5B / 6,144-expert checkpoints in **`< 2 GiB` peak RAM**.
- **RAM-cached metadata:** `VrcAutonomousModel::open` caches all layer headers and expert offset tables in memory (`~32 KB`), sustaining **`majflt = 0`** across 1B–30.5B models.

---

## Workspace Structure

| Crate | Responsibility |
| :--- | :--- |
| [`crates/versorc-core`](crates/versorc-core) | Zero-copy `.gguf` and `.vrc v6` mmap readers, streaming `.vrc v6` writer, GGML dequantizers (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q6_K`, `Q8_0`), AVX2/FMA SIMD kernels, and 64B-aligned VMM. |
| [`crates/versorc-tiering`](crates/versorc-tiering) | `PhysicalTierStore`, 71 validated Vulkan 1.3 SPIR-V compute shaders (FA2 Q-tiled prefill, Split-K SDPA, `Clifford4`/`E8` DP4A & FP32 GEMV/GEMM, `QK-Norm`), `VramFullModelPipeline`, dual-arena `IgpuUmaColdMoePipeline`, and Linux `io_uring` reader. |
| [`crates/versorc-compiler`](crates/versorc-compiler) | Ahead-of-time `.gguf` → `.vrc v6` streaming compiler supporting single-codec and Mixed-Strata (`--cold-codec` / `--cold-from-layer`) crystallization. |
| [`crates/versorc-runtime`](crates/versorc-runtime) | MoE and dense Transformer orchestration, Dual-GPU overlap, Online Zipf expert rebalancing, KV prefix pool, BPE tokenizer, sampler, and `llguidance` grammar engine. |
| [`crates/versorc-cli`](crates/versorc-cli) | Unified `versorc-moe` binary (`run`, `pull`, `compile`, `chat`, `tui`, `serve`, `harness`, `agent`, `models`, `discover`, `inspect`, `bench`, `profile`, `thermal`, `audit`). |
| [`crates/versorc-audit`](crates/versorc-audit) | 26-stage empirical silicon verification suite, including `silicon-roofline` (`S1`–`S7`, `H1`–`H3`) and `module-matrix`. |
| [`crates/versorc-sys`](crates/versorc-sys) | Linux DRM `sysfs` telemetry, NVML GPU power/clock/temperature sampling, and thermal governor. |
| [`crates/versorc-arx-hash`](crates/versorc-arx-hash) | Deterministic ARX non-cryptographic hashing for KV prefix cache indexing. |
| [`crates/versorc-bridge-ffi`](crates/versorc-bridge-ffi) | C-ABI (`extern "C"`) shared library and zero-copy IPC ring-buffer header ([`tools/versorc_client.h`](tools/versorc_client.h)). |
| [`crates/versorc-py`](crates/versorc-py) | Native Python bindings via PyO3 and Maturin ([`crates/versorc-py/README.md`](crates/versorc-py/README.md)). |

External mathematical core: [`versorc-math`](https://github.com/versorc/versorc-math) (`v0.2.1`, Apache-2.0).

---

## CLI & Verification Commands

Run `versorc-moe --help` or `versorc-moe <subcommand> --help` for full flag documentation.

```bash
# Inspect hardware capabilities & discovered models
./target/release/versorc-moe discover
./target/release/versorc-moe models

# Run full Silicon Roofline & Coding-Harness KPI benchmark (Audit 25)
./target/release/versorc-audit silicon-roofline \
  --vrc models/qwen3-30b-a3b-mixed-c4-e8.vrc \
  --kv-cache q8 --ctx-size 4096 --tokens 32 --no-contention

# Run Module-Associated Unit Test Matrix & Model-Agnostic Evaluator (Audit 26)
./target/release/versorc-audit module-matrix --all-models --kv-cache q8 --ctx-size 2048
```

---

## Technical Documentation

Detailed mathematical derivations, shader specifications, and audit thresholds live in [`explanations/`](explanations/README.md), including:
- [`explanations/07_verification_and_auditing/04_silicon_roofline_and_harness_kpi_thresholds.md`](explanations/07_verification_and_auditing/04_silicon_roofline_and_harness_kpi_thresholds.md) — Silicon Roofline (`S1`–`S7`) & Harness KPI (`H1`–`H3`) specification and baselines.
- [`explanations/01_foundations/01_geometric_algebra_and_clifford.md`](explanations/01_foundations/01_geometric_algebra_and_clifford.md) — Clifford algebra, FWHT rotations, and low-bit quantization foundations.

---

## References & License

- **License:** Licensed under the [Apache License, Version 2.0](LICENSE) (see [NOTICE](NOTICE)).
- **Citation:** See [`CITATION.cff`](CITATION.cff) for BibTeX / Zenodo metadata.
- **Foundational Works:** Conway & Sloane (*Sphere Packings, Lattices and Groups*), Dao (*FlashAttention-2*), Shazeer et al. (*Outrageously Large Neural Networks: The Sparsely-Gated MoE Layer*), Peng et al. (*YaRN*), Muennighoff et al. (*OLMoE*), and Qwen Team (*Qwen3*).
