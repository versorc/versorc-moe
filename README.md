# VersorC MoE (`versorc-moe`)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![CI](https://github.com/versorc/versorc-moe/actions/workflows/ci.yml/badge.svg)](https://github.com/versorc/versorc-moe/actions/workflows/ci.yml)
[![Rust: 2021](https://img.shields.io/badge/Rust-2021%20Edition-orange.svg)](https://www.rust-lang.org/)
[![Compute: Vulkan 1.3 | AVX2](https://img.shields.io/badge/Compute-Vulkan%201.3%20%7C%20AVX2%20SIMD-red.svg)](crates/versorc-runtime)
[![Memory: PhysicalTierStore](https://img.shields.io/badge/Memory-PhysicalTierStore-blue.svg)](crates/versorc-tiering)
[![Distributed: versorc-libdis](https://img.shields.io/badge/Distributed-versorc--libdis%20P2P-purple.svg)](crates/versorc-libdis/README.md)
[![Bindings: C-ABI | PyO3](https://img.shields.io/badge/Bindings-C--ABI%20%7C%20PyO3-yellow.svg)](crates/versorc-bridge-ffi)
[![API: OpenAI | Ollama](https://img.shields.io/badge/Server-OpenAI%20%7C%20Ollama%20HTTP-green.svg)](crates/versorc-cli)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.latest.svg)](CITATION.cff)

`versorc-moe` is a modular Rust workspace for local and distributed Mixture-of-Experts (MoE) and dense Transformer inference. It comprises a cross-platform Vulkan 1.3 and SIMD compute runtime, a four-tier physical memory manager (`PhysicalTierStore`) for out-of-core execution, an ahead-of-time model compiler (`.gguf` to `.vrc`), a peer-to-peer distributed wire protocol (`versorc-libdis`), C/Python language bindings, and an OpenAI/Ollama-compatible HTTP server.

> [!NOTE]
> `versorc-moe` integrates via workspace local path dependencies with the standalone sibling repositories [`00_versorc-math`](../00_versorc-math) (`versorc-math v0.2.0`, `default = []`) and [`03_versorc-libdis`](../03_versorc-libdis) (`versorc-libdis v0.0.1`). `00_versorc-math` provides `Clifford4-Sym-DP4A` (`4.25 bpw`), `E8-DP4A` (`2.25 bpw`, Conway–Sloane Gosset lattice for cold UMA experts), `Clifford3-G64` (`3.25 bpw`), `KvQ8Block64` (`8.50 bpw`) & `TurboQuantBlock64` (`4.50 bpw`) KV-cache codecs, `PlanarSpinorBank` YaRN RoPE, `VrcQuire64` exact accumulators, and `DyadicWalshVersor` FWHT isometries, paired with Vulkan 1.3 SPIR-V compute kernels (including FlashAttention-2 Q-tiled `FP16`/`Q8`/`TurboQuant`, grouped `TILE_M=8` MoE prefill, `QK-Norm per-head`, pre-recorded command buffers, and Linux `io_uring` Tier-3 NVMe streaming) in `crates/versorc-tiering/shaders/`.

---

## 1. Workspace Architecture & Crate Topology

The project is organized as an 11-crate workspace with strict separation between format parsing, memory tiering, hardware telemetry, network transport, compilation, and runtime execution:

```
+---------------------------------------------------------------------------------------------------+
|                                     INTERFACES & HARNESSES                                        |
|   +------------------------+     +-------------------------+     +----------------------------+   |
|   |      versorc-cli       |     |   versorc-bridge-ffi    |     |         versorc-py         |   |
|   | (HTTP Server, DOP-TUI, |     | (C-ABI & Shared-Memory  |     |  (PyO3 Native Python API)  |   |
|   |  Chat REPL, CLI Tools) |     |   MPMC Ring Buffer)     |     |                            |   |
|   +-----------+------------+     +------------+------------+     +--------------+-------------+   |
+---------------|-------------------------------|---------------------------------|-----------------+
                |                               |                                 |
                +-------------------------------+---------------------------------+
                                                |
                                                v
+---------------------------------------------------------------------------------------------------+
|                                  EXECUTION & COMPILATION LAYER                                    |
|   +-------------------------------------------+     +-----------------------------------------+   |
|   |              versorc-runtime              |     |            versorc-compiler             |   |
|   | (Vulkan 1.3 SPIR-V Graph, Sparse Top-K    |     | (AOT .gguf -> .vrc Crystallizer, 64B    |   |
|   |  Router, FP16 KV-Cache, Heterogeneous Pass|     |  Alignment, ILP Knapsack Tier Solver)   |   |
|   +---------------------+---------------------+     +--------------------+--------------------+   |
+-------------------------|------------------------------------------------|------------------------+
                          |                                                |
                          +-----------------------+------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
|                             FOUNDATIONAL & HARDWARE ABSTRACTION LAYER                             |
|   +------------------+  +-------------------+  +------------------+  +------------------------+   |
|   |   versorc-core   |  |  versorc-tiering  |  |  versorc-libdis  |  |      versorc-sys       |   |
|   | (.gguf & .vrc IO,|  | (PhysicalTierStore|  | (VMOE 64-bit P2P |  | (Linux DRM sysfs, NVML |   |
|   |  AVX2/FMA Kernels|  |  VRAM/DRAM/ZRAM/  |  |  Wire Protocol & |  |  Thermal Governor &    |   |
|   |  64B Elastic VMM)|  |  NVMe Lifecycle)  |  |  Socket Mesh)    |  |  Memory Profiler)      |   |
|   +------------------+  +-------------------+  +------------------+  +------------------------+   |
|   +-----------------------------------------+  +----------------------------------------------+   |
|   |            versorc-arx-hash             |  |                versorc-audit                 |   |
|   | (Deterministic ARX-NCO Register Hash)   |  | (20-Stage Silicon Verification & Test Suite) |   |
|   +-----------------------------------------+  +----------------------------------------------+   |
+---------------------------------------------------------------------------------------------------+
```

| Crate | Responsibility & Core Abstractions |
| :--- | :--- |
| [`versorc-core`](crates/versorc-core) | Zero-copy `.gguf` and `.vrc` memory-mapped readers, 64-byte aligned elastic virtual memory manager (VMM), and AVX2/FMA micro-kernels (`VrcAsym64` INT4, `BlockQ4K`, and `Clifford3` 3-bit Lloyd-Max). |
| [`versorc-tiering`](crates/versorc-tiering) | `PhysicalTierStore` multi-strata memory manager orchestrating expert residency across VRAM, pinned DRAM, LZ4-compressed ZRAM, and NVMe via Segmented LRU (SLRU), lookahead prefetching, and Vulkan 1.3 compute pipelines (including `dyadic_fwht` & `clifford3_gemv`). |
| [`versorc-runtime`](crates/versorc-runtime) | Inference engine implementing the full-VRAM Vulkan 1.3 compute pipeline (`VramFullModelPipeline`), multi-tier heterogeneous forward pass (`VrcAsym64` and `Clifford3`), Top-$K$ softmax gating, and FP16 KV-cache. |
| [`versorc-compiler`](crates/versorc-compiler) | Ahead-of-time (AOT) compiler converting `.gguf` weights into 64-byte cache-aligned and 4 KB page-aligned `.vrc` containers, paired with an ILP knapsack solver for memory budget allocation. |
| [`versorc-libdis`](crates/versorc-libdis) | Standalone 64-bit peer-to-peer distributed wire engine (`VMOE` protocol) for sharding MoE expert evaluations across networked nodes over persistent low-latency socket pools. |
| [`versorc-sys`](crates/versorc-sys) | Operating system and hardware telemetry interfaces: Linux DRM `sysfs` counters, NVML thermal governance, hardware memory topology profiler, and experimental geometric clustering utilities. |
| [`versorc-arx-hash`](crates/versorc-arx-hash) | Deterministic Add-Rotate-XOR (ARX) non-cryptographic register hash for parameter indexing and prefix cache addressing. |
| [`versorc-bridge-ffi`](crates/versorc-bridge-ffi) | C-ABI (`extern "C"`) bindings and zero-copy inter-process communication (IPC) ring-buffer interface ([`tools/versorc_client.h`](tools/versorc_client.h)). |
| [`versorc-py`](crates/versorc-py) | Native Python module built on PyO3 and Maturin for integration with NumPy and PyTorch evaluation harnesses. |
| [`versorc-cli`](crates/versorc-cli) | Unified `versorc-moe` binary providing the OpenAI/Ollama HTTP/1.1 server, 64-byte cache-aligned terminal UI (`dop_tui`), interactive REPL, and model resolver. |
| [`versorc-audit`](crates/versorc-audit) | 20-stage empirical verification and benchmarking suite testing numerical parity, cache-line alignment, memory fault counters, and multi-device execution. |

---

## 2. Execution Architecture & Memory Hierarchy

### 2.1 Structural Sparsity & Memory Traffic

In a dense Transformer, 100% of model parameters are read from memory for every generated token. In a Mixture-of-Experts (MoE) architecture, each layer's feed-forward network is partitioned into $E$ independent experts, and the router evaluates only $K$ experts ($K \ll E$) per token. This separates the **total storage footprint ($S_{\text{total}}$)** from the **active compute traffic per token ($S_{\text{active}}$)**:

| Model Architecture | Total Parameters ($N_{\text{total}}$) | Active Parameters / Token ($N_{\text{active}}$) | Sparsity Ratio ($N_{\text{total}} / N_{\text{active}}$) | Total Quantized Footprint ($S_{\text{total}}$) | Active Memory Traffic / Token ($S_{\text{active}}$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen2.5-Coder-1.5B** (Dense) | 1.54B | 1.54B | 1.00x (Dense) | ~1.00 GB | ~1.00 GB |
| **OLMoE-1B-7B** (MoE) | 6.92B | 1.35B | 5.13x (Top-8 / 64) | ~4.00 GB | ~781 MB |
| **DeepSeek-MoE 16B** (MoE) | 16.40B | 2.80B | 5.85x (Top-6 / 64 + 2 Shared) | ~10.50 GB | ~2.10 GB |
| **Qwen3-Coder-Next** (MoE) | 45.16B | ~8.00B | 5.64x (Top-8 / 64) | ~26.50 – 45.16 GB | ~5.20 GB |

### 2.2 Dual-Path Execution Dispatch

At initialization, `versorc-runtime` queries the physical memory topology via `versorc-sys` and selects one of two execution pipelines based on whether the total model footprint ($S_{\text{total}}$) fits within available device-local accelerator memory ($V_{\text{fast}}$):

```
                        +----------------------------------+
                        | Model Initialization (.gguf/.vrc)|
                        +-----------------+----------------+
                                          |
                            Is S_total <= Available VRAM?
                                         / \
                                    YES /   \ NO
                                       v     v
                     +------------------+   +-------------------+
                     |      PATH A      |   |      PATH B       |
                     |  VramFullModel   |   | PhysicalTierStore |
                     |  Single-Submit   |   |   Multi-Strata    |
                     |   Vulkan Graph   |   |  Heterogeneous    |
                     +------------------+   +-------------------+
```

#### Path A: Device-Local Single-Submit Pipeline ($S_{\text{total}} \le V_{\text{fast}}$)

When the entire model and its KV-cache fit inside dedicated VRAM or unified memory, `VramFullModelPipeline` allocates a single device-local arena and records the complete forward pass into a monolithic Vulkan command buffer:

```
+-------------------------------------------------------------------------------------------------------------+
|                                  PATH A: MONOLITHIC SINGLE-SUBMIT VRAM GRAPH                                |
+-------------------------------------------------------------------------------------------------------------+
|                                                                                                             |
|  HOST CPU                     PCIe BUS                                 ACCELERATOR (VRAM / HBM / UMA)       |
|  +--------------------+       (0 intermediate transfers)               +---------------------------------+  |
|  |                    |                                                | DEVICE-LOCAL MEMORY ARENA       |  |
|  | Submit Token ID    | ============= [vkQueueSubmit] ===============> | * Token Embeddings & RMSNorms   |  |
|  | (1 x u32 / 4 Bytes)|                                                | * Contiguous FP16 KV-Cache      |  |
|  |                    |                                                | * Attention Backbones (QKV/O)   |  |
|  |                    |                                                | * Layer Gating Routers          |  |
|  |                    |                                                | * All Expert FFN Weights        |  |
|  |                    |                                                +----------------+----------------+  |
|  |                    |                                                                 |                   |
|  |                    |                                                [Vulkan 1.3 Compute Pipeline]        |
|  |                    |                                                Embedding -> RoPE MHA -> QK-Norm     |
|  |                    |                                                -> Router -> Fused MoE SPIR-V        |
|  |                    |                                                                 |                   |
|  | Read Next Token    | <============ [Readback Logits/ID] ============+----------------+                   |
|  +--------------------+                                                                                     |
+-------------------------------------------------------------------------------------------------------------+
```

- **Zero Host-Device Ping-Pong:** The CPU issues one `vkQueueSubmit` call per token. Layer transitions, attention projections, Top-$K$ expert routing, and fused MoE matrix-vector multiplications execute entirely on the GPU without intermediate CPU readbacks.
- **Bandwidth Roofline:** Decode throughput is governed by accelerator memory bandwidth ($B_{\text{phys}}$) divided by active token traffic ($S_{\text{active}}$):
  $$\text{Throughput} = \frac{B_{\text{phys}}}{S_{\text{active}}}, \qquad B_{\text{equiv\_dense}} = \text{Throughput} \times S_{\text{total}} = B_{\text{phys}} \times \left(\frac{S_{\text{total}}}{S_{\text{active}}}\right)$$

#### Path B: Multi-Strata Heterogeneous Execution ($S_{\text{total}} > V_{\text{fast}}$)

When a model exceeds available VRAM (e.g., running a 26.5 GB or 45 GB MoE model on an 8 GB – 16 GB system), `PhysicalTierStore` distributes weights across four physical memory tiers and coordinates execution across the GPU, CPU SIMD workers, and asynchronous storage I/O without triggering OS swap thrashing:

```
+-------------------------------------------------------------------------------------------------------------+
|                               PATH B: MULTI-STRATA HETEROGENEOUS EXECUTION PIPELINE                         |
+-------------------------------------------------------------------------------------------------------------+
|                                                                                                             |
|  +-------------------------------------------------------------------------------------------------------+  |
|  |                                  FOUR-TIER PHYSICAL MEMORY HIERARCHY                                  |  |
|  +--------------------+-------------------------+----------------------------+---------------------------+  |
|  |   TIER 0: VRAM     |     TIER 1: DRAM        |       TIER 2: ZRAM         |       TIER 3: NVMe        |  |
|  | (Device-Local GPU) |   (Pinned Host RAM)     |     (In-Memory LZ4)        |    (Direct File Mmap)     |  |
|  | * Attention & Norm | * Warm Experts          | * Compressed Standby       | * Cold Expert Weights     |  |
|  | * Layer Routers    | * Pinned Buffer Pool    | * On-the-fly Decompression | * posix_fadvise / uring   |  |
|  | * Hot Experts      | * AVX2/AVX-512 SIMD     | * Reusable Scratchpad      | * MADV_DONTNEED Eviction  |  |
|  +---------+----------+------------+------------+-------------+--------------+-------------+-------------+  |
|            |                       |                          |                            |                |
|            v                       v                          v                            v                |
|  +--------------------+  +--------------------+     +-------------------+        +--------------------+     |
|  | GPU COMPUTE ENGINE |  | CPU WORKER THREADS |     | LZ4 DECOMPRESSOR  |        | ASYNC IO / PREFETCH|     |
|  | (Vulkan 1.3 SPIR-V)|  | (AVX2 Asym64 GEMV) |     | (Worker Pool)     |        | (L+1 Lookahead)    |     |
|  +---------+----------+  +---------+----------+     +---------+---------+        +---------+----------+     |
|            |                       |                          |                            |                |
|            +-----------------------+--------------------------+----------------------------+                |
|                                    |                                                                        |
|                                    v                                                                        |
|  +-------------------------------------------------------------------------------------------------------+  |
|  |                     DETERMINISTIC FLOATING-POINT ACCUMULATION & RESIDUAL MERGE                        |  |
|  |  * Canonical expert sorting guarantees bitwise-identical IEEE 754 summation order across threads      |  |
|  +-------------------------------------------------------------------------------------------------------+  |
+-------------------------------------------------------------------------------------------------------------+
```

1. **Processor Division of Labor:**
   - **GPU (Vulkan 1.3):** Executes embeddings, RMSNorm, RoPE attention, gating routers, `VramFusedMoePipeline` (`VrcAsym64` and `Clifford3` with `dyadic_fwht.comp` + `clifford3_gemv.comp`), and high-frequency "hot" experts pinned in Tier 0 VRAM.
   - **CPU (Rayon / AVX2 SIMD):** Evaluates "warm" experts resident in Tier 1 host DRAM using in-register `VrcAsym64` INT4 (4.50 bpw, 36 B / 64 weights):
     $$\sum_{i} (d \cdot q_i + m) x_i = d \sum_{i} q_i x_i + m \sum_{i} x_i$$
     or `Clifford3` 3-bit Lloyd-Max + `DyadicWalshVersor` FWHT (4.00 bpw, 64 B / 128 weights, `-11.11%` bandwidth vs. `VrcAsym64`).
   - **ZRAM & NVMe Tiers:** Less frequent experts are decompressed on the fly from Tier 2 (LZ4) or streamed from Tier 3 (NVMe).
2. **Early-Draft $L+1$ Lookahead Prefetching:**
   While layer $l$ is computing its forward pass, the engine evaluates a draft routing projection for layer $l+1$ and issues non-blocking `posix_fadvise(..., POSIX_FADV_WILLNEED)` or `io_uring` requests, overlapping storage read latency behind active compute.
3. **Deterministic Floating-Point Accumulation:**
   Parallel evaluation across GPU and CPU threads produces outputs asynchronously. Before summing into the residual stream, expert outputs are sorted by canonical expert index:
   $$\mathbf{y} = \sum_{k \in \text{sorted}(K)} g_k \cdot \mathbf{E}_k(\mathbf{x})$$
   This preserves strict IEEE 754 associativity and reproducible token generation.
4. **Clean Page Eviction (`MADV_DONTNEED`):**
   Evicted cold pages backed by the read-only model file are dropped cleanly via `MADV_DONTNEED` rather than written to kernel swap partitions, preventing disk thrashing.

---

## 3. Model Formats & AOT Compilation (`versorc-core`, `versorc-compiler`)

`versorc-moe` supports two model container formats natively:
1. **Standard `.gguf`:** Directly loads and executes `.gguf` files from Hugging Face, Ollama, or `llama.cpp` without requiring prior conversion.
2. **Canonical `.vrc` v6:** An ahead-of-time (AOT) container produced by `versorc-compiler` (`versorc-moe compile`) that eliminates runtime metadata parsing and aligns all tensor payloads to hardware cache and page boundaries.

```
+-----------------------------------------------------------------------------+
|                        CANONICAL .vrc v6 BINARY LAYOUT                      |
+-----------------------------------------------------------------------------+
| Offset 0x0000: 64-Byte Cache-Line Aligned Master Header                     |
| * Magic: "VRC6" [u8; 4], Architecture ID, Layer/Head/Expert Counts          |
+-----------------------------------------------------------------------------+
| Offset 0x0040: Pre-Crystallized Layer & Tensor Offset Table (64B Aligned)   |
| * Direct O(1) indexing: table[layer_idx][tensor_type][expert_idx] -> offset |
+-----------------------------------------------------------------------------+
| Offset 0x1000 (4 KB Boundary): Page-Aligned Tensor Payloads                |
| * Every tensor starts on a 4,096-byte page & 64-byte cache-line boundary    |
+-----------------------------------------------------------------------------+
```

### Format Comparison

| Property | `.gguf` (Direct Ingestion) | `.vrc` v6 (AOT Crystallized) | Architectural Effect |
| :--- | :--- | :--- | :--- |
| **Workflow** | Run directly without conversion | Generated via `versorc-moe compile` | Immediate usability vs. AOT structural optimization |
| **Header Initialization** | Sequential key-value string parsing (~4.7 ms) | Single `mmap` cast (~9.3 µs) | ~500x faster cold-start open with 0 heap allocations |
| **Page Alignment** | Variable byte offsets | Strict 4,096-byte page alignment | Direct zero-copy virtual memory mapping |
| **Cache-Line Alignment** | Arbitrary payload alignment | Strict 64-byte CPU cache-line alignment | Eliminates SIMD cache-line straddling penalties during CPU streaming |
| **Tensor Lookup** | String dictionary lookup | Direct $O(1)$ offset table indexing | Zero string hashing or linear scan overhead |
| **Tier Placement Plan** | Computed dynamically at startup | Pre-solved via ILP Knapsack in compiler | Embeds optimal VRAM/DRAM/NVMe tier assignments in header |

---

## 4. Compute Backends & Distributed Mesh

### Cross-Platform Vulkan 1.3 (`versorc-runtime`)
GPU compute is implemented directly against the Khronos Vulkan 1.3 API (`ash`) using pre-compiled SPIR-V compute shaders:
- **Multi-Vendor Portability:** Runs on NVIDIA, AMD, Intel Arc, Apple Silicon (via MoltenVK), and Qualcomm Adreno GPUs using standard system Vulkan drivers (`libvulkan`).
- **Multi-Device Enumeration:** Detects discrete GPUs (Wave32/Wave64, Resizable BAR) and integrated APUs (UMA zero-copy buffers) simultaneously.

### Peer-to-Peer Distributed Mesh (`versorc-libdis`)
For clusters or multi-node workstations, [`versorc-libdis`](crates/versorc-libdis/README.md) provides a standalone 64-bit wire protocol (`VMOE`) to shard MoE expert layers across networked machines:
- **Zero-Copy Packet Framing:** Streams hidden activation states to remote worker daemons (`versorc-moe worker`) and gathers weighted expert outputs over persistent TCP socket pools.
- **Fault-Tolerant Routing:** Includes organic bottleneck auditing and automatic fallback if a peer node saturates or disconnects.

---

## 5. Interfaces: HTTP Server, DOP-TUI, C-ABI & Python

### Universal HTTP/1.1 Server (`versorc-cli`)
Implemented in [`crates/versorc-cli/src/serve.rs`](crates/versorc-cli/src/serve.rs) with zero external web-framework bloat:
- **OpenAI API (`/v1/chat/completions`, `/v1/completions`):** Supports Server-Sent Events (SSE) token streaming, sampling controls, Fill-In-the-Middle (FIM) code completion, and real-time **Hermes tool/function call parsing**.
- **Ollama API (`/api/chat`, `/api/generate`, `/api/tags`):** Native NDJSON streaming for compatibility with existing local agent harnesses (Continue.dev, Cursor, Aider, OpenWebUI).
- **KV-Cache Prefix Reuse:** Multi-turn conversations hash and reuse matching prompt prefixes in the KV-cache arena, avoiding redundant prefill computation across turns.

### Data-Oriented Terminal UI (`dop_tui`)
Implemented in [`crates/versorc-cli/src/dop_tui.rs`](crates/versorc-cli/src/dop_tui.rs):
- **64-Byte Cache-Line Cell Layout:** Each terminal cell occupies exactly 8 bytes; 8 cells pack into one 64-byte CPU cache line.
- **Differential Rendering:** Front and back screen buffers are compared as `u64` words, emitting ANSI escape sequences only for modified cells with zero heap allocations during the render loop.

### C-ABI FFI & Python Bindings (`versorc-bridge-ffi`, `versorc-py`)
- **C-ABI & Shared-Memory IPC:** Exposes standard C symbols and a lock-free MPMC ring buffer ([`tools/versorc_client.h`](tools/versorc_client.h)) for embedding into C/C++ applications.
- **Python (`versorc-py`):** PyO3 module exposing runtime execution directly to Python scripts.

---

## 6. CLI Reference & Usage

### Build from Source
```bash
# Default build (dense runtime, C-ABI, PyO3, HTTP server)
cargo build --release

# Full Mixture-of-Experts (MoE) & distributed build
cargo build --release --features moe
```
The unified CLI binary is `./target/release/versorc-moe` and the distributed worker daemon is `./target/release/versorc-moe-worker`.

### Discover Local Models & Hardware Topology
```bash
# Scan local ./models, XDG stores, Ollama blobs, and Hugging Face cache (.gguf and .vrc)
./target/release/versorc-moe models

# Inspect CPU SIMD capabilities, Vulkan 1.3 devices, and thermal sensors
./target/release/versorc-moe discover
```

### Run Interactive Chat or Terminal UI (`.gguf` or `.vrc`)
```bash
# In-terminal chat REPL
./target/release/versorc-moe chat -m ./models/olmoe-1b-7b-0924-instruct-q4_k_m.gguf

# Full-screen Data-Oriented Terminal UI with live hardware telemetry
./target/release/versorc-moe tui -m ./models/olmoe-1b-7b-0924-instruct-q4_k_m.vrc
```

### Launch the OpenAI / Ollama HTTP Server
```bash
./target/release/versorc-moe serve -m ./models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc --port 11434
```
Query the endpoint with any standard client:
```bash
curl http://127.0.0.1:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-coder",
    "messages": [{"role": "user", "content": "Explain sparse Mixture-of-Experts routing."}],
    "stream": true
  }'
```

### Compile `.gguf` to `.vrc` & Inspect Container Layout
```bash
# Compile a GGUF model into a standalone 64B/4KB-aligned .vrc v6 container:
#   --codec clifford4-dp4a (4.25 bpw, recommended — HW INT8 DP4A + Dyadic FWHT)
#   --codec clifford3-g64  (3.25 bpw — ultra-compact for 2-4 GB GPUs)
#   --codec asym64         (4.50 bpw — VrcAsym64 baseline)
./target/release/versorc-moe compile -i ./models/model.gguf -o ./models/model-c4.vrc --autonomous --codec clifford4-dp4a

# Inspect header tables, layer offsets, and byte alignment
./target/release/versorc-moe inspect -m ./models/model-c4.vrc
```

### Strata Engine v2 (Dual-GPU dGPU + iGPU UMA & Modest-GPU TUI)
When an MoE model overflows discrete GPU VRAM, **Strata Engine v2** keeps Attention, FP16 KV-Cache, Router, LM Head, and hot experts in Tier 0 dGPU VRAM while co-executing cold experts on the Integrated GPU UMA (e.g., AMD Radeon 680M RADV @ `32.0 GB/s` direct DDR5, `4.17×` faster than 8-core AVX2) with live Online Zipf hot-expert promotion (`cos = 1.0000000` parity):

```bash
# Launch interactive DOP-TUI with live silicon telemetry & 500-token response window
./target/release/versorc-moe tui -m models/olmoe-1b-7b-clifford4-dp4a.vrc --ctx-size 4096 --max-tokens 500

# Simulate a 2-4 GB GPU by capping VRAM expert slots (e.g., 50% or 25% VRAM residency)
VERSORC_VRAM_MAX_SLOTS=512 ./target/release/versorc-moe tui -m models/olmoe-1b-7b-clifford4-dp4a.vrc --ctx-size 4096
```

### Drop-In Coding Harness Integration (Claude Code, OpenCode, Hermes, Cline, Aider, Continue)
`versorc-moe serve` natively exposes **OpenAI** (`/v1/chat/completions`, `/v1/completions`), **Anthropic** (`/v1/messages`, `/v1/messages/count_tokens` with `cache_read_input_tokens`), and **Ollama** (`/api/chat`, `/api/tags`, `/api/show`) backed by a multi-slot KV Prefix Pool and `llguidance` grammar-constrained tool calling:

```bash
# 1. Start the local engine (OpenAI + Anthropic + Ollama on port 11434)
./target/release/versorc-moe serve -m models/granite-3.1-3b-clifford4-dp4a.vrc --port 11434 --ctx-size 8192

# 2. Print ready-to-use config for your coding harness
./target/release/versorc-moe harness list
./target/release/versorc-moe harness config claude-code --port 11434
./target/release/versorc-moe harness config opencode --port 11434
./target/release/versorc-moe harness config hermes --port 11434

# 3. Verify all 5 harness protocols + live KV prefix cache reuse + grammar-locked tool calling
./target/release/versorc-moe harness verify --port 11434
```

### Launch a Distributed P2P Worker Node
```bash
./target/release/versorc-moe worker -m ./models/qwen3-coder-next.gguf --bind 0.0.0.0:8089
# Or standalone worker binary:
./target/release/versorc-moe-worker --model ./models/qwen3-coder-next.gguf --bind 0.0.0.0:8089
```

---

## 7. Verification & Benchmarking Suite (`versorc-audit` & Workspace Tests)

Deterministic synthetic tests run out-of-the-box with `cargo test --workspace --features moe`. Hardware GPU/weights tests are explicitly tagged with `#[ignore]` and can be invoked when local models or Vulkan GPUs are present:

| Audit Suite | Target Command | Verified Invariants |
| :--- | :--- | :--- |
| **Audit 26: Module-Associated Matrix (Any `.vrc`)** | `./target/release/versorc-audit module-matrix --all-models --kv-cache q8` (or `--vrc <any_model.vrc>`) | Runs real `cargo test --lib` per module across all 8 ecosystem crates (`versorc-math`..`versorc-audit`), executes live in-process math/Vulkan topology probes, and evaluates **any** MoE or Dense `.vrc` container for header/norm integrity, KV memory projections (`FP16`/`Q8`/`TurboQuant`), finite logits, `majflt == 0`, and real prefill/decode `tok/s`. |
| **Audit 25: Hard Silicon Roofline & Harness Bridge** | `./target/release/versorc-audit silicon-roofline --vrc <model.vrc> --kv-cache q8\|turboquant\|f16` | Measures hardware `VkQueryPool` roofline (`S1a`/`S1b`), bubble ratio (`S2`), Dual-GPU overlap (`S3`), tail ITL (`S4`), PCIe RTT / KV share / Zipf ROI (`S5`), `majflt` & host-vs-TDP contention (`S6`), sustained thermals & `tok/J` (`S7`), Tier-3 `io_uring` NVMe MB/s, and harness bridge probes (`H1`–`H3`). |
| **Workspace Deterministic Suite** | `cargo test --locked --workspace --release` / `--features moe` | Unit & integration coverage for VRC containers, grammar engine (`tool_choice: "auto"`), LRU tiering (`PhysicalTierStore`), TCP P2P framing (`versorc-libdis`), C-ABI header syntax (`versorc_client.h`), and synthetic `Clifford3` vs. `Asym64` parity. |
| **Clifford3 E2E & GPU Parity** | `cargo test -p versorc-audit --test audit_vrc_clifford3_e2e` / `cargo test -p versorc-tiering --test tri_attractor_pipeline_and_vault_suite -- --ignored test_vulkan_clifford3` | Verifies CPU AVX2 and Vulkan 1.3 SPIR-V (`dyadic_fwht.spv`, `clifford3_gemv.spv`, `VramFusedMoePipeline`) numerical parity and modulo-64 padding. |
| **Competitive Viability (Audit 20)** | `cargo test -p versorc-audit --test audit_competitive_viability -- --ignored --nocapture` | 9-stage hardware gate (requires local OLMoE `.vrc` & Vulkan GPU): `.vrc` vs `.gguf` open latency, MoE roofline, KV prefix reuse, ITL jitter, zero major page faults, and cosine similarity. |
| **MoE Fusion & Numerical Parity** | `cargo test -p versorc-audit --test audit_vrc_moe_fusion -- --ignored` | Verifies 64-byte container alignment, `VrcAsym64` vs. FP32 cosine parity, and zero heap allocation delta in the forward loop. |
| **Cache-Line Alignment & Straddling** | `cargo test -p versorc-audit --test audit_alignment` | Empirically measures L1/L2 cache-line straddling penalties on unaligned vs. 64-byte aligned tensor blocks. |
| **HTTP Serve & Tool Grammar** | `cargo test -p versorc-cli --tests` | Validates OpenAI/Ollama HTTP handlers (`audit_serve_api`, `server_interop_tests`) and `llguidance` `tool_choice: "auto"` constraints (`tool_choice_auto_grammar`). |

---

## 8. Platform Support & Packaging

| Distribution Channel | Target Package | Status & Mechanism |
| :--- | :--- | :--- |
| **Crates.io** | Workspace crates (`v0.0.1`) | Topological publication order verified via [`scripts/publish_crates.sh check`](scripts/publish_crates.sh). |
| **Arch Linux (AUR)** | `versorc-moe` | Build recipe in [`packaging/PKGBUILD`](packaging/PKGBUILD) (`x86-64-v3` flags and `systemd` service unit). |
| **Python (PyPI)** | `versorc-py` | PyO3 native extension in [`crates/versorc-py`](crates/versorc-py) built via `maturin`. |
| **Linux / Windows / macOS** | Native binaries | Linux native (`io_uring` / `sysfs` gated via `cfg(target_os = "linux")`); portable `memmap2` and Vulkan 1.3 across Windows and macOS. |

---

## 9. References & Citation

### Primary Literature
1. **Mixture-of-Experts & Contextual Sparsity:**
   - Fedus, W., Zoph, B., & Shazeer, N. (2022). *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*. JMLR.
   - Song, L., et al. (2024). *PowerInfer: Fast Large Language Model Serving with A Sparsity-Aware Engine*. SOSP.
   - Liu, Z., et al. (2023). *Déjà Vu: Contextual Sparsity for Efficient LLMs at Inference Time*. ICML.
2. **Quantization & Vector Kernels:**
   - Conway, J. H., & Sloane, N. J. (1999). *Sphere Packings, Lattices and Groups* (3rd ed.). Springer-Verlag.
   - Davis, B., & Blalock, D. (2021). *MADDNESS: Optimal In-Memory Vector Operations without ALU Multiplications*. ICML.
   - Tseng, A. H., et al. (2024). *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*. arXiv:2402.04396.
3. **Memory Hierarchy & Systems Architecture:**
   - Drepper, U. (2007). *What Every Programmer Should Know About Memory*. Red Hat.

### Software Citation
```bibtex
@software{versorc_moe_2026,
  author       = {{VersorC Contributors}},
  title        = {{VersorC MoE: Modular Local and Distributed Mixture-of-Experts Inference Engine}},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v0.0.1},
  doi          = {10.5281/zenodo.latest},
  url          = {https://github.com/versorc/versorc-moe}
}
```
Metadata is maintained in [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json).

---

## 10. License

Licensed under the **Apache License, Version 2.0** (the "License"). You may obtain a copy of the License at [LICENSE](LICENSE) or `http://www.apache.org/licenses/LICENSE-2.0`.

- **Permissions:** Commercial use, modification, distribution, patent use, and private use.
- **Conditions:** Preservation of copyright and license notices; documentation of significant file modifications.
- **Limitations:** Provided "AS IS" without warranties or liability, and does not grant trademark rights.
