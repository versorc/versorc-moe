# VersorC MoE (`versorc-moe`)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![CI](https://github.com/versorc/versorc-moe/actions/workflows/ci.yml/badge.svg)](https://github.com/versorc/versorc-moe/actions/workflows/ci.yml)
[![Rust: 2021](https://img.shields.io/badge/Rust-2021%20Edition-orange.svg)](https://www.rust-lang.org/)
[![Compute: Vulkan 1.3 | AVX2](https://img.shields.io/badge/Compute-Vulkan%201.3%20%7C%20AVX2-red.svg)](crates/versorc-tiering)
[![Math: versorc-math](https://img.shields.io/badge/Math-versorc--math%20v0.2.0-purple.svg)](https://github.com/versorc/versorc-math)
[![API: OpenAI | Anthropic | Ollama](https://img.shields.io/badge/API-OpenAI%20%7C%20Anthropic%20%7C%20Ollama-green.svg)](crates/versorc-cli)
[![Bindings: C-ABI | PyO3](https://img.shields.io/badge/Bindings-C--ABI%20%7C%20PyO3-yellow.svg)](crates/versorc-bridge-ffi)

**VersorC MoE** is a pure-Rust, vendor-neutral **Vulkan 1.3** inference engine built for **Mixture-of-Experts (MoE)** models on consumer and workstation hardware. It combines **geometric-algebra weight and KV-cache compression** ([`versorc-math`](https://github.com/versorc/versorc-math)) with **multi-tier physical memory stratification** (dGPU VRAM + iGPU UMA DDR5 + Linux `io_uring` NVMe SSD), an ahead-of-time streaming `.gguf` → `.vrc v6` compiler, a 64-byte cache-aligned terminal UI, and a multi-protocol HTTP server for local coding harnesses.

Zero CUDA dependencies. Zero Python runtime dependencies.

---

## Quickstart

### Prerequisites
- **Linux `x86_64`** (primary verified target) with **Rust 1.87+** (`rustup`)
- A **Vulkan 1.3** capable GPU driver (NVIDIA, AMD RADV, or Intel ANV)
- Any supported MoE or dense `.gguf` checkpoint (`Granite-3.1-MoE`, `OLMoE-1B-7B`, `Qwen3-30B-A3B`, `DeepSeek-MoE`, `Qwen2.5`)

### 1. Build from Source
```bash
git clone https://github.com/versorc/versorc-moe.git
cd versorc-moe
cargo build --release --bin versorc-moe --bin versorc-audit
```

### 2. Probe Hardware Topology
```bash
./target/release/versorc-moe discover
```

### 3. Crystallize a GGUF Model into a Standalone `.vrc v6` Container
Single-codec (fits in VRAM, e.g., Granite-3.1-3B or OLMoE-7B):
```bash
./target/release/versorc-moe compile \
  --autonomous --codec clifford4-dp4a \
  -i model.gguf -o models/model-c4.vrc
```

Mixed-Strata (Hot `Clifford4-DP4A` `4.25 bpw` in dGPU VRAM + Cold `E8-DP4A` `2.25 bpw` in iGPU UMA / NVMe, e.g., `Qwen3-30B-A3B` in `< 2 GiB` compile RAM):
```bash
./target/release/versorc-moe compile \
  --autonomous --codec clifford4-dp4a \
  --cold-codec e8-dp4a --cold-from-layer 10 \
  -i Qwen3-30B-A3B-Q4_0.gguf -o models/qwen3-30b-a3b-mixed-c4-e8.vrc
```

### 4. Run Interactive TUI or Connect a Coding Harness
```bash
# Interactive 64B-aligned DOP Terminal UI
./target/release/versorc-moe tui -m models/model-c4.vrc --kv-cache q8 --ctx-size 4096

# Multi-protocol HTTP server (OpenAI + Anthropic + Ollama)
./target/release/versorc-moe serve -m models/model-c4.vrc --kv-cache q8 --ctx-size 4096 --port 11434

# Print drop-in configuration and verify live protocols (Claude Code, OpenCode, Hermes, Cline, Aider, Continue)
./target/release/versorc-moe harness list
./target/release/versorc-moe harness config claude-code --port 11434
./target/release/versorc-moe harness verify --port 11434
```

---

## Empirical Silicon Benchmarks

All measurements below were collected on physical consumer laptop silicon with **zero mock data** using `versorc-audit silicon-roofline` (`VkQueryPool` hardware GPU timestamps, NVML/DRM power sensors, `/proc/self/stat` fault counters, and `/proc/diskstats`):

- **Test Platform:** AMD Ryzen 7 6800H (8C/16T AVX2) · NVIDIA GeForce RTX 4050 Laptop (6 GB GDDR6, `192 GB/s` peak) · AMD Radeon 680M iGPU (RADV REMBRANDT, `48 GB/s` DDR5 UMA) · NVMe Gen4 SSD · Ubuntu Linux · Vulkan 1.3

| Model & Tier Configuration | Params (Total / Active) | Container Size | KV Codec (`ctx`) | Prefill (`tok/s`) | Decode (`tok/s`) | dGPU GDDR6 (`S1a`) | iGPU UMA (`S1b`) | GPU Bubble (`S2`) | `majflt` (`S6a`) | Energy (`tok/J`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Granite-3.1-1B-A400M** *(Full VRAM)* | `1.3B / 400M` | `777 MB` | `Q8` (`4096`) | **`1,491.0`** | **`235.0–325.3`** | `39.0–57.2%` | — | `6.0–18.5%` | **`0`** | **`4.51`** |
| **Granite-3.1-3B-A800M** *(Full VRAM)* | `3.3B / 800M` | `1.8 GB` | `Q8` (`4096`) | **`717.1`** | **`176.7–204.5`** | `50.4–58.8%` | — | **`5.0–6.1%`** | **`0`** | **`3.41`** |
| **OLMoE-1B-7B** *(Full VRAM `C4-DP4A`)* | `6.9B / 1.3B` | `3.6 GB` | `Q8` (`4096`) | **`675.5`** | **`165.5–171.3`** | **`61.7–65.0%`** | — | **`7.0%`** | **`0`** | **`2.89`** |
| **OLMoE-1B-7B** *(Full VRAM `TurboQuant`)* | `6.9B / 1.3B` | `3.6 GB` | `TQ64` (`4096`) | **`592.1`** | **`146.4–163.4`** | `53.7%` | — | **`6.4%`** | **`0`** | **`3.19`** |
| **OLMoE-1B-7B** *(Long Context in 6 GB)* | `6.9B / 1.3B` | `3.6 GB` | `Q8` (`16384`) | `371–392` | **`153.3`** | `1024/1024` VRAM | — | `< 8%` | **`0`** | — |
| **OLMoE-1B-7B** *(Mixed `C4` VRAM + `E8` UMA)* | `6.9B / 1.3B` | `3.2 GB` | `Q8` (`4096`) | **`475.8`** | **`110.4`** | **`56.4%`** | **`24.7 GB/s`** (`51.4%`) | **`14.2%`** | **`0`** | **`2.02`** |
| **OLMoE-1B-7B** *(3-Tier: VRAM + UMA + NVMe)* | `6.9B / 1.3B` | `3.6 GB` | `Q8` (`4096`) | `68.6–98.6` | `31.3–53.4` | `35–48%` | **`26.1 GB/s`** (`54.4%`) | 3-Tier | **`0`** | `1.09` |
| **Qwen3-30B-A3B** *(3-Tier: VRAM + UMA + NVMe)* | **`30.5B / 3.3B`** | **`10.4 GiB`** | `Q8` (`4096`) | **`13.0`** | **`4.1`** (`p50 245.5 ms`) | `6.4%` *(P8 idle)* | **`20.5 GB/s`** (`42.6%`, `11.4 ms`) | `65.3%` | `125` | `0.17` |

### Key Verified Harness Metrics (`H1`–`H3`)
- **Structured Tool-Calling Grammar (`H1`, `llguidance`):** `0.1%–1.3%` overhead (`74–252 µs/tok`), guaranteeing valid JSON tool-call schemas across OpenAI, Anthropic, and Ollama endpoints.
- **KV-Cache Prefix Reuse (`H2`):** `99.6%–99.7%` multi-turn prefix reuse with `0` primary-context evictions (`4.31×` speedup on OLMoE-7B, `5.68×` on Granite-3B, **`7.10×`** on Qwen3-30B-A3B).
- **Time-to-Valid-Tool-Call (`H3`):** **`156.6 ms`** on Granite-3.1-3B (`23` tokens), **`358.5 ms`** on OLMoE-7B (`31` tokens).
- **Out-of-Core 30.5B Stratification (`Qwen3-30B-A3B` on 6 GB VRAM):** `1,280 / 6,144` experts (`L0..L9`, `3.06 GiB`) resident in RTX 4050 VRAM + `2,797` experts (`3.54 GiB`) pinned in Radeon 680M UMA DDR5 + `2,067` experts (`2.62 GiB`) streamed via Linux `io_uring` (`5.22 GiB` read at `663.7 MiB/s` sustained decode; `9.09 GiB` physical flash reads confirmed via `/proc/diskstats`), producing coherent chain-of-thought reasoning with `1.14×` `p99/p50` tail stability.

---

## Architecture & Technical Foundations

### 1. Geometric Algebra Dimensionality Reduction ([`versorc-math`](https://github.com/versorc/versorc-math))
Outlier channels degrade low-bit integer quantization. VersorC applies orthogonal **Dyadic Walsh-Hadamard Versor** rotations ($R^T R = I$, computed in $O(N \log N)$ additions/subtractions with zero multiplications) to homogenize activation and weight variance before low-bit lattice quantization:

| Codec | Effective Precision | Layout | Target Stratum | Measured Properties |
| :--- | :---: | :--- | :--- | :--- |
| **`Clifford4-Sym-DP4A`** | `4.25 bpw` | 68 B / 128 weights | Tier 0 dGPU VRAM & Dense Attention | Hardware Vulkan `dotPacked4x8` (`SPV_KHR_integer_dot_product`), zero-point free |
| **`E8-DP4A`** | **`2.25 bpw`** | 36 B / 128 weights | Tier 1 iGPU UMA & Tier 3 NVMe | Conway–Sloane $E_8$ Gosset lattice (`cos = 0.9660`, `-47%` cold footprint vs C4) |
| **`Clifford3-G64`** | `3.25 bpw` | 52 B / 128 weights | Mid-density VRAM / CPU | 3-bit Lloyd-Max centroids per 64-weight group |
| **`KvQ8Block64`** | `8.50 bpw` | 68 B / 64 values | VRAM KV-Cache (`--kv-cache q8`) | `-47%` KV VRAM (`cos = 0.99999`), unlocks `16K` context in 6 GB VRAM |
| **`TurboQuantBlock64`** | `4.50 bpw` | 36 B / 64 values | VRAM KV-Cache (`--kv-cache turboquant`) | `-72%` KV VRAM (`cos = 0.9964`), fused FWHT + FlashAttention-2 Q-tiled prefill |

Additional mathematical primitives verified in-process by `versorc-audit module-matrix`: `PlanarSpinorBank` YaRN RoPE (`isometry err = 3.7e-9`), `DyadicWalshVersor` (`isometry err = 1.6e-8`), and `VrcQuire64` exact accumulators (`err = 0.0e0`).

### 2. Multi-Tier Physical Memory Hierarchy (`PhysicalTierStore`)
```
┌────────────────────────────────────────────────────────────────────────────┐
│ Tier 0 — Discrete GPU VRAM (Vulkan 1.3 Single-Submit / Pre-Recorded CBs)  │
│   Dense Attention (Q/K/V/O) · QK-Norm · RoPE · Q8/TQ64 KV-Cache · Routers │
│   LM Head · Hot MoE Experts (Clifford4-DP4A, Online Zipf Hot-Set Pinning) │
├────────────────────────────────────────────────────────────────────────────┤
│ Tier 1 — Integrated GPU UMA DDR5 (Co-Executing Vulkan Compute Pipeline)   │
│   Warm/Cold MoE Experts (E8-DP4A 2.25 bpw, Hardware DP4A on RADV/ANV)     │
│   Overlapped concurrently with dGPU hot MoE via Dual-GPU Colibri Split    │
├────────────────────────────────────────────────────────────────────────────┤
│ Tier 3 — NVMe Gen4 SSD (Linux io_uring Async Batch Reader, 4096B Aligned) │
│   Extreme Overflow Experts (> VRAM + UMA), zero-GGUF standalone .vrc v6   │
└────────────────────────────────────────────────────────────────────────────┘
```

### 3. Standalone `.vrc v6` Container & Low-RAM Streaming Compiler
- **Self-contained DOP layout:** Embeds BPE vocabulary, sorted merges, `tokenizer.chat_template`, global embeddings/LM head, dense attention layers, per-head `QK-Norm`, router weights, and 4096-byte page-aligned MoE expert tables with parallel IEEE 802.3 CRC32 verification.
- **Layer-by-layer streaming emission:** `VrcAutonomousWriter::write_to_file_streaming` quantizes all experts in a layer in parallel across CPU cores, streams the layer to disk, and immediately drops its buffers—compiling 30.5B / 6,144-expert checkpoints in **`< 2 GiB` peak RAM** without swap expansion.
- **RAM-cached metadata:** `VrcAutonomousModel::open` caches all layer headers and expert offset tables in memory (`~32 KB`), achieving **`majflt = 0`** across 1B–7B models.

---

## Workspace Structure

| Crate | Responsibility |
| :--- | :--- |
| [`crates/versorc-core`](crates/versorc-core) | Zero-copy `.gguf` and `.vrc v6` mmap readers, streaming `.vrc v6` writer, GGML dequantizers (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K`, `Q6_K`, `Q8_0`), AVX2/FMA SIMD kernels, and 64B-aligned VMM. |
| [`crates/versorc-tiering`](crates/versorc-tiering) | `PhysicalTierStore`, 71 validated Vulkan 1.3 SPIR-V compute shaders (FA2 Q-tiled prefill, Split-K SDPA, `Clifford4`/`E8` DP4A & FP32 GEMV/GEMM, `QK-Norm`), `VramFullModelPipeline`, `IgpuUmaColdMoePipeline`, and Linux `io_uring` reader. |
| [`crates/versorc-compiler`](crates/versorc-compiler) | Ahead-of-time `.gguf` → `.vrc v6` streaming compiler supporting single-codec and Mixed-Strata (`--cold-codec` / `--cold-from-layer`) crystallization. |
| [`crates/versorc-runtime`](crates/versorc-runtime) | MoE and dense Transformer orchestration, Dual-GPU overlap, Online Zipf expert rebalancing, KV prefix pool, BPE tokenizer, sampler, and `llguidance` grammar engine. |
| [`crates/versorc-cli`](crates/versorc-cli) | Unified `versorc-moe` binary (`compile`, `tui`, `serve`, `harness`, `chat`, `agent`, `models`, `discover`, `inspect`, `bench`, `profile`, `thermal`, `audit`). |
| [`crates/versorc-audit`](crates/versorc-audit) | 26-stage empirical silicon verification suite, including `silicon-roofline` (`S1`–`S7`, `H1`–`H3`) and `module-matrix`. |
| [`crates/versorc-sys`](crates/versorc-sys) | Linux DRM `sysfs` telemetry, NVML GPU power/clock/temperature sampling, and thermal governor. |
| [`crates/versorc-arx-hash`](crates/versorc-arx-hash) | Deterministic ARX non-cryptographic hashing for KV prefix cache indexing. |
| [`crates/versorc-bridge-ffi`](crates/versorc-bridge-ffi) | C-ABI (`extern "C"`) shared library and zero-copy IPC ring-buffer header ([`tools/versorc_client.h`](tools/versorc_client.h)). |
| [`crates/versorc-py`](crates/versorc-py) | Native Python bindings via PyO3. |

External mathematical core: [`versorc-math`](https://github.com/versorc/versorc-math) (`v0.2.0`, Apache-2.0).

---

## CLI & Verification Commands

Run `versorc-moe --help` or `versorc-moe <subcommand> --help` for full flag documentation.

```bash
# Inspect hardware capabilities & discovered models
./target/release/versorc-moe discover
./target/release/versorc-moe models

# Run full Silicon Roofline & Coding-Harness KPI benchmark (Audit 25)
./target/release/versorc-audit silicon-roofline \
  --vrc models/olmoe-1b-7b-mixed-c4-e8.vrc \
  --kv-cache q8 --ctx-size 4096 --tokens 64

# Run Module-Associated Unit Test Matrix & Model-Agnostic Evaluator (Audit 26)
./target/release/versorc-audit module-matrix --all-models --kv-cache q8 --ctx-size 2048

# Profile per-token multi-tier latency breakdown
VERSORC_STRATA_PROFILE=1 ./target/release/versorc-audit silicon-roofline \
  --vrc models/qwen3-30b-a3b-mixed-c4-e8.vrc \
  --kv-cache q8 --ctx-size 4096 --tokens 32 --no-contention
```

---

## Current Scope & v0.2 Roadmap

### Verified in Current Release
- Full single-node heterogeneous MoE inference on Linux `x86_64` + Vulkan 1.3 (NVIDIA dGPU + AMD RADV iGPU UMA + AVX2 CPU + Linux `io_uring` NVMe).
- Verified autonomous `.vrc v6` execution across `Granite-3.1-1B-A400M`, `Granite-3.1-3B-A800M`, `OLMoE-1B-7B`, `Qwen3-30B-A3B`, and dense `Qwen2.5-Coder-1.5B`.
- Drop-in coding harness server (`OpenAI`, `Anthropic`, `Ollama`) with streaming SSE, `llguidance` JSON grammar enforcement, and KV prefix caching.
- Single-node standalone build with zero private dependencies; multi-node P2P cluster transport is developed separately and is not bundled in standalone builds.

### Targeted for v0.2 (Driven by Empirical 30.5B Bottleneck Telemetry)
Profiling `Qwen3-30B-A3B` (`30.5B`) across 3 physical tiers identified four concrete levers to scale out-of-core throughput beyond `4.1 tok/s`:
1. **Mixed-Codec VRAM Dispatch (`Clifford4` + `E8` in Tier 0):** Recover `~1.14 GiB` of currently unallocated VRAM slots in mixed containers (+900 experts in dGPU VRAM, `-44%` NVMe reads) and enable Online Zipf promotion across `E8` layers.
2. **Tier-3 `io_uring` → iGPU UMA Staging Ring:** Stream NVMe `E8-DP4A` payloads into a small UMA ring buffer to execute on Radeon 680M hardware `DP4A` (`0.065 ms/expert`) instead of CPU AVX2 (`1.04 ms/expert`, currently `~134 ms/tok`).
3. **Tier-2 Pinned Host DDR5 Pool:** Utilize free host DDR5 RAM between the iGPU UMA heap cap (`~3.5 GB`) and Tier-3 NVMe `io_uring` before spilling to flash.
4. **Cross-Layer Scheduling & dGPU P-State Recovery:** Reduce per-layer PCIe synchronization RTT (`38 × 652 µs`) to keep the discrete GPU out of idle P8 clocks (`505 MHz` / `9.4 W`) during heavy offload.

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
