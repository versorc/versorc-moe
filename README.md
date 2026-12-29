```text
┌───────────────────────────────────────────────────────┐
│                                                       │
│                 ▁▁▁▁             ▁▁▁▁                 │
│                ╲    ╲          ╱    ╱                 │
│                 ╲    ╲        ╱    ╱                  │
│                  ╲    ╲      ╱    ╱                   │
│                   ╲    ╲    ╱    ╱                    │
│                    ╲    ╲  ╱    ╱                     │
│                     ╲▁▁▁▁╲╱    ╱                      │
│                          ╱    ╱                       │
│                         ╱▁▁▁▁╱                        │
│                                                       │
│              ·  V e r s o r C - M o E  ·              │
│                                                       │
└───────────────────────────────────────────────────────┘
```

# VersorC MoE (`versorc-moe`)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![CI](https://github.com/versorc/versorc-moe/actions/workflows/ci.yml/badge.svg)](https://github.com/versorc/versorc-moe/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/versorc-moe?color=orange)](https://crates.io/crates/versorc-moe)
[![PyPI](https://img.shields.io/pypi/v/versorc-moe?color=blue)](https://pypi.org/project/versorc-moe/)
[![Release](https://img.shields.io/github/v/release/versorc/versorc-moe?color=brightgreen)](https://github.com/versorc/versorc-moe/releases)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25263134.svg)](https://doi.org/10.5281/zenodo.25263134)
[![Rust: 2021](https://img.shields.io/badge/Rust-2021%20Edition-orange.svg)](https://www.rust-lang.org/)
[![Compute: Vulkan 1.3 | AVX2](https://img.shields.io/badge/Compute-Vulkan%201.3%20%7C%20AVX2-red.svg)](crates/versorc-moe)
[![Math: versorc-math](https://img.shields.io/badge/Math-versorc--math%20v0.2.1-purple.svg)](https://crates.io/crates/versorc-math)
[![API: OpenAI | Anthropic | Ollama](https://img.shields.io/badge/API-OpenAI%20%7C%20Anthropic%20%7C%20Ollama-green.svg)](crates/versorc-moe/src/serve.rs)
[![Bindings: C-ABI | PyO3](https://img.shields.io/badge/Bindings-C--ABI%20%7C%20PyO3-yellow.svg)](crates/versorc-py)
[![Hugging Face: VersorC](https://img.shields.io/badge/Hugging%20Face-VersorC%20.vrc%20Models-ffd21e.svg)](https://huggingface.co/VersorC)

**VersorC MoE** is a pure-Rust inference engine built for **Mixture-of-Experts (MoE)** models on everyday consumer and workstation hardware. Built on portable **Vulkan 1.3** compute across discrete and integrated GPUs, it combines **geometric-algebra weight and KV-cache compression** ([`versorc-math`](https://crates.io/crates/versorc-math)) with **four-tier heterogeneous memory stratification** (discrete GPU VRAM, integrated GPU UMA & zero-copy GTT, host DDR5 staging, and Linux `io_uring` NVMe) so large sparse models run smoothly even when weights exceed GPU memory.

It ships as a consolidated single crate (`versorc-moe`) with an ahead-of-time streaming `.gguf` → `.vrc v6` compiler, a 64-byte cache-aligned terminal UI with live hardware telemetry, native Python bindings (`pip install versorc-moe`), and a multi-protocol HTTP server for local coding agents (`Hermes Agent`, `Claude Code`, `OpenCode`, `Cline`, `Aider`, `Continue`).

**Run a 30.5B MoE model (`Qwen3-30B-A3B`) at `36.6–38.0 tok/s` in interactive chat/TUI and `27.9 tok/s` decode (`44–48 s` cold TTFT on 19-tool prompts) in 64K Hermes sessions on a 6 GB laptop GPU + 16 GB RAM**—with `0` major page faults, `0` CPU AVX2 fallback on overflow layers, and `73/73` validated Vulkan 1.3 SPIR-V compute shaders.

---

## Quickstart (One Command)

### Prerequisites & Platform Support
- **Supported today (`v0.1.1`):** **Linux `x86_64` / `aarch64`** with a **Vulkan 1.3** GPU driver (NVIDIA, AMD RADV, or Intel ANV), **Rust 1.87+** (`rustup`), and `curl` (or `wget`).
- **Planned:** Windows (`x86_64`) and macOS (MoltenVK / Metal).

### 1. Install
```bash
# Rust CLI & library via crates.io
cargo install versorc-moe

# Python bindings via PyPI
pip install versorc-moe
```

Or build from source:
```bash
git clone https://github.com/versorc/versorc-moe.git
cd versorc-moe
cargo build --release --bin versorc-moe --bin versorc-audit
```

### 2. Four Canonical Modes (Auto-Pulls Pre-Compiled `.vrc v6` Models)
`versorc-moe run` resolves local models or downloads pre-compiled `.vrc v6` containers directly from [**huggingface.co/VersorC**](https://huggingface.co/VersorC) into `~/.local/share/versorc/models` (with HTTP resume and zero compile wait):

```bash
# 1. Interactive Terminal Chat (default mode)
versorc-moe run granite-3b               # 3.3B MoE, 100% VRAM (~185-208 tok/s)
versorc-moe run qwen3-30b --no-think     # 30.5B MoE, Dual-GPU Strata (~36-38 tok/s)

# 2. Full-Screen 64B DOP-TUI (mouse wheel, arrows, proportional scrollbar, live Roofline HUD)
versorc-moe run qwen3-30b --tui
versorc-moe run olmoe-7b  --tui

# 3. One-Command 64K Hermes Agent Session (starts 64K TQ64 server, launches Hermes, releases VRAM on exit)
versorc-moe run granite-3b --hermes
versorc-moe run qwen3-30b  --hermes

# 4. Headless OpenAI / Anthropic / Ollama HTTP Server
versorc-moe run qwen3-30b --serve --port 11434
```

Curated aliases also work directly (`versorc-moe granite-3b --tui`), and any public Hugging Face `.gguf` can be pulled and compiled ahead of time:

```bash
versorc-moe pull --list
versorc-moe pull hf:<owner>/<repo>/<model.gguf> --prune-gguf
versorc-moe compile path/to/model.gguf
```

---

## Curated `.vrc v6` Model Catalog

| Alias | Model | Params (Total / Active) | `.vrc` Size | Recommended Modes |
| :--- | :--- | :---: | :---: | :--- |
| **`granite-1b`** | [IBM Granite-3.1-1B-A400M](https://huggingface.co/VersorC/granite-3.1-1b-a400m-instruct-VRC) | `1.3B / 400M` | `777 MB` | `--chat`, `--tui`, `--serve`, lean `--hermes` *(128K RoPE; 19-tool default saturates 400M)* |
| **`granite-3b`** | [IBM Granite-3.1-3B-A800M](https://huggingface.co/VersorC/granite-3.1-3b-a800m-instruct-VRC) | `3.3B / 800M` | `1.8 GB` | `--chat`, `--tui`, **`--hermes`**, `--serve` (128K RoPE) |
| **`olmoe-7b`** | [AllenAI OLMoE-1B-7B](https://huggingface.co/VersorC/OLMoE-1B-7B-0924-Instruct-VRC) | `6.9B / 1.3B` | `3.6 GB` | `--chat`, `--tui`, `--serve` *(4K native RoPE `theta=10000`)* |
| **`qwen3-30b`** | [Qwen3-30B-A3B](https://huggingface.co/VersorC/Qwen3-30B-A3B-VRC) | **`30.5B / 3.3B`** | **`10.24 GiB`** | `--chat`, `--tui`, **`--hermes`**, `--serve` (Dual-GPU Strata) |

> **Artifact Integrity (`SHA-256`, full-stream verified against Hugging Face LFS OIDs and `VRC6` headers):** See [SHA256SUMS.txt](SHA256SUMS.txt) or re-verify any cached model locally with `versorc-moe pull <alias> --verify`.
>
> - `granite-3.1-1b-a400m-clifford4-dp4a.vrc` (`814,219,264` B): `e410851801926afa5e1a0dda508d27e6bdfb0cd622d4e0fe41d6b5282ee9aeaa`
> - `granite-3.1-3b-clifford4-dp4a.vrc` (`1,912,315,904` B): `cf31081dff5ed2ad7b744478ae0ff6639f03786feb759cdbe32312a0dfe126e9`
> - `olmoe-1b-7b-clifford4-dp4a.vrc` (`3,836,489,728` B): `116d5f57cf78431582568fd825318a42efcba4da46639ba322b040236de879fa`
> - `qwen3-30b-a3b-mixed-c4-e8.vrc` (`10,990,039,040` B): `0fcb71811f461ef1130248018edf1c416cd2fcb1ed6210b4dbe860f48b05b3ad`

> **4K RoPE Protection:** Launching `--hermes` (65,536-token context) against a 4K-native model such as `olmoe-7b` (`rope_theta = 10,000`) fails fast in `< 200 ms` with an explicit diagnostic rather than producing silent RoPE extrapolation collapse (override with `--force` if needed).

---

## Using with Python & Coding Harnesses

### Native Python API (`pip install versorc-moe`)
`versorc_moe` exposes the same Rust/Vulkan runtime, alias resolver, hardware discovery, and 4 launch modes directly in Python:

```python
import versorc_moe

# Real host CPU SIMD + Vulkan 1.3 GPU discovery
print(versorc_moe.discover())

# Curated catalog (granite-1b, granite-3b, olmoe-7b, qwen3-30b)
print([m["alias"] for m in versorc_moe.list_models()])

# In-process inference by alias (auto-downloads pre-compiled .vrc if not cached)
with versorc_moe.VrcEngine("granite-3b", device="auto", ctx_size=4096) as engine:
    print(engine.ask("Explain E8 lattice quantization in 3 bullets.", max_tokens=200))
    print(engine.get_metrics())

# Or launch any of the 4 canonical modes directly from Python
versorc_moe.hermes("qwen3-30b")      # 1-command 64K Hermes session + auto VRAM cleanup
# versorc_moe.tui("granite-3b")
# versorc_moe.chat("granite-3b")
# versorc_moe.serve("qwen3-30b", port=11434)
```

### OpenAI Python SDK & Agentic Harnesses
Start `--serve` (or `--hermes --server-only`) and connect with `openai`, `langchain`, `llamaindex`, `dspy`, `pydantic-ai`, `Claude Code`, `OpenCode`, `Cline`, `Aider`, or `Continue`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="versorc")
resp = client.chat.completions.create(
    model="qwen3-30b-a3b-mixed-c4-e8",
    messages=[{"role": "user", "content": "Write a Rust ring buffer."}],
)
print(resp.choices[0].message.content)
```

```bash
versorc-moe harness list
versorc-moe harness config claude-code --port 11434
versorc-moe harness verify --port 11434
```

---

## Empirical Silicon Benchmarks (`v0.1.1`)

All measurements below were collected on physical consumer laptop hardware using `versorc-audit silicon-roofline` (`VkQueryPool` hardware GPU timestamps, NVML/DRM power & clock sensors, `/proc/self/stat` fault counters) and live SSE 19-tool Hermes payloads:

- **Test Platform:** AMD Ryzen 7 6800H (8C/16T AVX2) · NVIDIA GeForce RTX 4050 Laptop (6 GB VRAM, `192 GB/s` peak) · AMD Radeon 680M iGPU (RADV REMBRANDT, `48 GB/s` DDR5 UMA + GTT) · 16 GB DDR5 · NVMe Gen4 SSD · Ubuntu Linux · Vulkan 1.3

| Model & Tier Configuration | Params (Total / Active) | Container Size | Mode / KV Codec (`ctx`) | Prefill | Decode (`tok/s`) | Key Verified Telemetry |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Granite-3.1-1B-A400M** *(Full VRAM)* | `1.3B / 400M` | `777 MB` | TUI / `Q8` (`4096`) | **`1,282–1,491 t/s`** | **`276.8–280.8`** | `768/768` VRAM · `4.6%` GPU bubble · `majflt = 0` |
| **Granite-3.1-3B-A800M** *(Full VRAM)* | `3.3B / 800M` | `1.8 GB` | Chat / TUI `Q8` (`4096`) | **`777.5 t/s`** | **`184.5–207.9`** | `1280/1280` VRAM · `7.4%` GPU bubble · `majflt = 0` |
| **OLMoE-1B-7B** *(Full VRAM `C4-DP4A`)* | `6.9B / 1.3B` | `3.6 GB` | Chat / TUI `Q8` (`4096`) | **`549–675 t/s`** | **`170.5–175.4`** | `1024/1024` VRAM · `64.2%` VRAM BW · `majflt = 0` |
| **Qwen3-30B-A3B** *(Dual-GPU Strata `C4+E8`)* | **`30.5B / 3.3B`** | **`10.24 GiB`** | Chat / TUI `Q8` (`4096`) | **`163.2 t/s`** | **`36.6–38.0`** | `2006/6144` VRAM + `4138` iGPU UMA/GTT · `77.5%` overlap |
| **Granite-3.1-3B** *(19-Tool `--hermes`)* | `3.3B / 800M` | `1.8 GB` | SSE `TQ64` (`65536`) | **`10.5–15.1 s`** *(5.7K tok)* | **`89.4–121.6`** | Schema compaction `-61%` tokens · native `write_file` call |
| **Qwen3-30B-A3B** *(19-Tool `--hermes`)* | **`30.5B / 3.3B`** | **`10.24 GiB`** | SSE `TQ64` (`65536`) | **`44.2–48.5 s`** *(5.4K tok)* | **`27.9`** *(23.6 @ 13.3K)* | `0` local-mem spills · `0` AVX2 fallback · native `write_file` call |

### Highlights from `v0.1.1`
- **Zero-Spill `TurboQuant64` Vulkan Shaders:** All 4 `TurboQuant64` compute shaders compile with **`0` SPIR-V function-scope array spills** (`73/73` shaders pass `spirv-val --target-env vulkan1.3`), cooperative FP16 shared-memory unpacking, and GQA-grouped Split-K attention (`3.13×` faster long-context SDPA at `13.3K` tokens).
- **Dual-Codec Zero-Copy iGPU GTT Execution (`Tier 1`):** Overflow `Clifford4-DP4A` experts (`L8/L9`, `183` experts) co-execute natively on the integrated GPU via `HOST_CACHED` GTT DP4A alongside `E8-DP4A` cold experts, cutting CPU AVX2 fallback from `~700 ms/chunk` to **`0.0 ms`** and Zipf mmap fallbacks to **`0`**.
- **Schema-Faithful Tool Compaction for Agent Harnesses:** Compacting verbose nested JSON-Schema prose on `>= 4`-tool harnesses trims 19-tool Hermes prompts by **`58–61%`** while preserving every tool, parameter key, type, `enum`, and `required` field—delivering **`3.2–4.8×` faster Turn-1 TTFT** and clean native `tool_calls` streaming on both `granite-3b` and `qwen3-30b`.
- **Hardware-Agnostic DOP-TUI:** Dynamically probes and labels active Vulkan devices (`GPU0`/`GPU1`), supports smooth CSI/SS3/SGR mouse-wheel scrolling with a proportional vertical scrollbar (`░`/`█`), and renders word-boundary-wrapped output at 10 FPS with zero PTY escape leaks.

---

## Architecture & Technical Foundations

### 1. Geometric Algebra Compression ([`versorc-math`](https://crates.io/crates/versorc-math))
Outlier channels degrade low-bit integer quantization. VersorC applies orthogonal **Dyadic Walsh-Hadamard Versor** rotations ($R^T R = I$, computed in $O(N \log N)$ additions/subtractions with zero multiplications) to homogenize activation and weight variance before low-bit lattice quantization:

| Codec | Effective Precision | Layout | Target Stratum | Measured Properties |
| :--- | :---: | :--- | :--- | :--- |
| **`Clifford4-Sym-DP4A`** | `4.25 bpw` | 68 B / 128 weights | Tier 0 dGPU VRAM & Dense Attention | Hardware Vulkan `dotPacked4x8` (`SPV_KHR_integer_dot_product`), zero-point free |
| **`E8-DP4A`** | **`2.25 bpw`** | 36 B / 128 weights | Tier 0 Mixed Tail, Tier 1 iGPU UMA/GTT & NVMe | Conway–Sloane $E_8$ Gosset lattice (`cos = 0.9660`, `-47%` footprint vs C4) |
| **`Clifford3-G64`** | `3.25 bpw` | 52 B / 128 weights | Mid-density VRAM / CPU | 3-bit Lloyd-Max centroids per 64-weight group |
| **`KvQ8Block64`** | `8.50 bpw` | 68 B / 64 values | VRAM KV-Cache (`--kv-cache q8`, default) | `-47%` KV VRAM (`cos = 0.99999`), unlocks `16K` context in 6 GB VRAM |
| **`TurboQuantBlock64`** | `4.50 bpw` | 36 B / 64 values | VRAM KV-Cache (`--kv-cache turboquant`) | `-72%` KV VRAM (`cos = 0.9964`), zero-spill GQA Split-K & cooperative FP16 prefill |

### 2. Four-Tier Physical Memory Hierarchy (`PhysicalTierStore` & Dual-GPU Strata)
```
┌────────────────────────────────────────────────────────────────────────────┐
│ Tier 0 — Discrete GPU VRAM (Vulkan 1.3 Two-Tier Mixed C4 + E8 Arena)      │
│   Dense Attention (Q/K/V/O) · QK-Norm · RoPE · Q8/TQ64 KV-Cache · Routers │
│   LM Head · Hot MoE Experts (Clifford4-DP4A + packed E8-DP4A, Online Zipf)│
├────────────────────────────────────────────────────────────────────────────┤
│ Tier 1 — Integrated GPU Zero-Copy UMA + GTT (Co-Executing Vulkan Compute) │
│   Primary DEVICE_LOCAL UMA + Secondary HOST_CACHED GTT (E8 + C4 overflow) │
│   Grouped TILE_M=8 prefill GEMM + overlapped decode with dGPU hot MoE     │
├────────────────────────────────────────────────────────────────────────────┤
│ Tier 2 — Pinned Host DDR5 Pool -> iGPU HW DP4A Staging Ring               │
│   Overflow experts beyond iGPU UMA+GTT caps (with OS RAM safety floor)    │
├────────────────────────────────────────────────────────────────────────────┤
│ Tier 3 — NVMe Gen4 SSD (Linux io_uring Async Batch Reader -> iGPU Ring)   │
│   Extreme overflow experts (> VRAM + UMA + GTT + RAM), 4096B aligned      │
└────────────────────────────────────────────────────────────────────────────┘
```

### 3. Standalone `.vrc v6` Container & Low-RAM Streaming Compiler
- **Self-contained DOP layout:** Embeds BPE vocabulary, sorted merges, `tokenizer.chat_template`, global embeddings/LM head, dense attention layers, per-head `QK-Norm`, router weights, and 4096-byte page-aligned MoE expert tables with parallel IEEE 802.3 CRC32 verification.
- **Layer-by-layer streaming emission:** `VrcAutonomousWriter::write_to_file_streaming` quantizes each layer in parallel across CPU cores, streams it to disk, and immediately frees its buffers—compiling 30.5B / 6,144-expert checkpoints in **`< 2 GiB` peak RAM**.

---

## Workspace Structure (`v0.1.1`)

| Crate | Publishable | Responsibility |
| :--- | :---: | :--- |
| [`crates/versorc-moe`](crates/versorc-moe) | **crates.io** | Consolidated core engine, `73` Vulkan 1.3 SPIR-V shaders, `.gguf`/`.vrc v6` streaming AOT compiler, multi-tier MoE runtime, DOP-TUI, HTTP server (`OpenAI` / `Anthropic` / `Ollama`), and `versorc-moe` CLI. |
| [`crates/versorc-py`](crates/versorc-py) | **PyPI** | Native Python bindings (`import versorc_moe`) via PyO3 & Maturin (`abi3-py39`). |
| [`crates/versorc-bridge-ffi`](crates/versorc-bridge-ffi) | Internal / C-ABI | C-ABI (`extern "C"`) shared library and zero-copy IPC header ([`tools/versorc_client.h`](tools/versorc_client.h)). |
| [`crates/versorc-audit`](crates/versorc-audit) | Internal / Verification | 26-stage empirical silicon verification suite (`silicon-roofline` `S1`–`S7`, `H1`–`H3`, `module-matrix`). |

External mathematical core: [`versorc-math`](https://crates.io/crates/versorc-math) (`v0.2.1`, Apache-2.0).

---

## Verification & Audit Commands

```bash
# Probe CPU SIMD & Vulkan 1.3 GPUs
versorc-moe discover

# Run Silicon Roofline & Coding-Harness KPI benchmark (Audit 25)
./target/release/versorc-audit silicon-roofline \
  --vrc models/qwen3-30b-a3b-mixed-c4-e8.vrc \
  --kv-cache q8 --ctx-size 4096 --tokens 32 --no-contention

# Run deterministic workspace test suite & PyO3 smoke test
cargo test --locked --workspace --lib --release --features moe
cargo build --locked --release -p versorc-py
python3 crates/versorc-py/tests/test_py_smoke.py
```

---

## Technical Documentation, Citation & License

- **Technical Notes:** Mathematical derivations, shader specs, and audit thresholds live in [`explanations/`](explanations/README.md), including [`04_silicon_roofline_and_harness_kpi_thresholds.md`](explanations/07_verification_and_auditing/04_silicon_roofline_and_harness_kpi_thresholds.md) and [`01_geometric_algebra_and_clifford.md`](explanations/01_foundations/01_geometric_algebra_and_clifford.md).
- **License:** Licensed under the [Apache License, Version 2.0](LICENSE) (see [NOTICE](NOTICE)).
- **Citation:** See [`CITATION.cff`](CITATION.cff) for BibTeX / Zenodo metadata (`DOI: 10.5281/zenodo.25263134`).
- **Foundational Works:** Conway & Sloane (*Sphere Packings, Lattices and Groups*), Dao (*FlashAttention-2*), Shazeer et al. (*Outrageously Large Neural Networks: The Sparsely-Gated MoE Layer*), Peng et al. (*YaRN*), Muennighoff et al. (*OLMoE*), and Qwen Team (*Qwen3*).
