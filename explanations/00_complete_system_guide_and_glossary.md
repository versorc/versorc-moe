# Complete System Guide & Technical Glossary (`versorc-moe`)

This document is the single-file reference explaining how `versorc-moe` works end to end, every binary and wire data format it uses, every hardware/GPU concept involved, every mathematical primitive from `versorc-math`, and every verified status boundary versus planned work.

- **Engine version:** `versorc-moe v0.1.1` (license: Apache-2.0)
- **Active math dependency:** `versorc-math = "0.2.1"` (sibling source repo currently at `0.2.2`)
- **Primary architecture companion:** [02_low_level_dataflow_and_versorc_math_architecture.md](file:///...explanations/12_universal_model_generalization/02_low_level_dataflow_and_versorc_math_architecture.md)

---

## 1. Repository & Workspace Structure

Active workspace members declared in [Cargo.toml](file:///...Cargo.toml):

| Crate | Role |
| :--- | :--- |
| `crates/versorc-moe` | Core inference engine, AOT `.vrc v6` compiler, HuggingFace hub puller, Vulkan 1.3 + CPU AVX2 compute runtimes, `llguidance` grammar integration, HTTP server, interactive `chat`, `dop_tui`, and native `agent`. |
| `crates/versorc-py` | Python extension bindings (`PyO3` `0.26`, `abi3`). |
| `crates/versorc-bridge-ffi` | C-ABI shared-library bridge for external host integration and lock-free lifecycle calls. |
| `crates/versorc-audit` | Empirical verification suite (`audit_01` through `audit_26`, excluding `21`), including silicon roofline (`audit_25`), module matrix (`audit_26`), strict tool/grammar checks (`audit_22`, `audit_23`), and real-world evals (`audit_24`). |

*Note:* `crates/versorc-arx-hash` and `crates/versorc-compiler` remain on disk as non-member directories and are not part of the active Cargo workspace.

### Canonical CLI Subcommands ([lib.rs](file:///...crates/versorc-moe/src/lib.rs))
- `run` — Resolves/pulls a model alias or file and launches a mode (`chat` default, `--tui`, `--hermes`, `--serve`).
- `pull` — Downloads models from HuggingFace Hub (`hf:<owner>/<repo>/<file>` or curated alias) or HTTPS URLs into `~/.local/share/versorc/models`, and compiles `.gguf` to `.vrc v6` unless `--no-compile` or already `.vrc`.
- `compile` — Ahead-of-Time (AOT) compiler converting `.gguf` weights into standalone `.vrc v6` containers.
- `serve` — Starts the OpenAI / Anthropic / Ollama compatible HTTP server.
- `tui` — Full-screen 64-byte DOP terminal UI with live Silicon Roofline HUD.
- `chat` — Minimal interactive terminal chat with KV prefix reuse and `/think` toggle.
- `agent` — Native in-process tool-calling workspace (`bash`/`terminal`, `read_file`, `write_file`, `list_dir` confined to the workspace root).
- `models` / `list` — Scans local/system stores for `.vrc` and `.gguf` models.
- `discover` — Probes host CPU SIMD extensions, Vulkan GPUs, subgroup widths, and thermal sensors.
- `bench` — Measures steady-state median forward latency (`ms/tok`) and throughput (`tok/s`).

### Published Curated HuggingFace Models (`https://huggingface.co/VersorC`)
Verified via full-stream `SHA-256` hashing against HuggingFace LFS metadata and `VRC6` header checks (zero disk staging; all public, non-gated, `total_file_bytes == LFS size`):

| Alias | Repo / File | Size (Bytes) | Full Verified LFS SHA-256 | Geometry |
| :--- | :--- | :---: | :--- | :--- |
| `granite-1b` | `VersorC/granite-3.1-1b-a400m-instruct-VRC` / `granite-3.1-1b-a400m-clifford4-dp4a.vrc` | `814,219,264` | `e410851801926afa5e1a0dda508d27e6bdfb0cd622d4e0fe41d6b5282ee9aeaa` | `d=1024, L=24, H=16/8, hd=64, E=32, k=8` |
| `granite-3b` | `VersorC/granite-3.1-3b-a800m-instruct-VRC` / `granite-3.1-3b-clifford4-dp4a.vrc` | `1,912,315,904` | `cf31081dff5ed2ad7b744478ae0ff6639f03786feb759cdbe32312a0dfe126e9` | `d=1536, L=32, H=24/8, hd=64, E=40, k=8` |
| `olmoe-7b` | `VersorC/OLMoE-1B-7B-0924-Instruct-VRC` / `olmoe-1b-7b-clifford4-dp4a.vrc` | `3,836,489,728` | `116d5f57cf78431582568fd825318a42efcba4da46639ba322b040236de879fa` | `d=2048, L=16, H=16/16, hd=128, E=64, k=8` |
| `qwen3-30b` | `VersorC/Qwen3-30B-A3B-VRC` / `qwen3-30b-a3b-mixed-c4-e8.vrc` | `10,990,039,040` | `0fcb71811f461ef1130248018edf1c416cd2fcb1ed6210b4dbe860f48b05b3ad` | `d=2048, L=48, H=32/4, hd=128, E=128, k=8` |

---

## 2. End-to-End Inference Pipeline

1. **Model Loading:** A `.vrc v6` file is memory-mapped (`mmap`) zero-copy. Dense layers, norms, routers, and tokenizer live at aligned 64-byte offsets; MoE expert payloads align to 4096-byte OS page boundaries for direct DMA / `io_uring`. Clean OS page-cache pages can be evicted with `MADV_DONTNEED` / `POSIX_FADV_DONTNEED` after GPU upload to keep RSS low.
2. **Hardware Discovery & Tier Assignment:**
   - Probes host RAM and Vulkan 1.3 devices via `ash`.
   - Reads real subgroup properties (`PhysicalDeviceSubgroupProperties`, `PhysicalDeviceSubgroupSizeControlProperties`, `PhysicalDeviceVulkan13Features`).
   - Pins hot experts into **Tier-0 VRAM** (discrete GPU), cold experts into **Tier-1 iGPU UMA/GTT** (when a second integrated GPU co-executes), overflow experts into **Tier-2 host DDR5**, and ultra-large spills on **Tier-3 NVMe** via `io_uring`.
   - If a GPU cannot satisfy the required subgroup contract (`32` or `64` lanes) or pipeline compilation fails (e.g., register exhaustion), execution falls back explicitly to **CPU AVX2**.
3. **Prompt Formatting & Tokenization:**
   - Uses embedded `tokenizer.chat_template` evaluated through `minijinja` (falling back to official built-in templates for Granite 3.1, ChatML, OLMoE, Llama-3, or raw completion).
   - Encodes text using the `.vrc`-embedded BPE tokenizer with zero external tokenizer files.
4. **Prefill & Prefix Reuse:**
   - Checks active KV cache and `kv_prefix_pool` LRU slots for the longest common token prefix.
   - Processes only newly appended tokens using batched tiled GEMM (`MAX_PREFILL_BATCH = 32` on VRAM full-model path) or token-by-token fallback.
   - `recent_tokens` is cleared during prefill so repetition penalties never penalize prompt content.
5. **Autoregressive Decode Loop:**
   - On each step, runs RMSNorm → QKV projections (rotated via `DyadicWalshVersor`/FWHT for Clifford codecs) → QK-Norm → RoPE → KV-cache store → Scaled Dot-Product Attention (SDPA, optionally Split-K) → O projection → residual add → MoE Router Top-K → active expert SwiGLU (`gate`, `up`, `SiLU`, `down`) → residual reduce → final RMSNorm → LM head logits.
   - Optional `llguidance` grammar masking sets disallowed token logits to `-inf` *only* when the caller explicitly requests `response_format` or forces `tool_choice`.
   - Pure greedy decoding (`temperature <= 0.001 || top_p <= 0.001`) executes exact `argmax` with zero implicit DRY or hidden frequency drift.
   - Appends only newly generated tokens (`next_tok`) to `recent_tokens`.
6. **Output Handling & Tool Recursion:**
   - Strict JSON parsing (`serde_json::from_str` only—no brace auto-closing, Python literal rewriting, verb guessing, or shell mutation).
   - Unknown tool names, schema echoes, and malformed JSON are rejected verbatim so callers/models receive real errors and self-correct over subsequent turns.

---

## 3. Complete Data Formats Specification

### 3.1 Container Formats

| Format | Magic / Version | Purpose & Layout |
| :--- | :--- | :--- |
| **`.vrc v6` (Autonomous)** | `b"VRC6"` (`[86, 82, 67, 54]`), `version = 6` | Standalone zero-copy container bundling tokenizer, chat template, dense layers, global tensors, and MoE expert strata. No external GGUF needed. Defined in [autonomous.rs](file:///...crates/versorc-moe/src/core/vrc/autonomous.rs). |
| **Legacy `.vrc v0`** | `b"VRC\0"` (`[86, 82, 67, 0]`) | Earlier container format requiring a companion GGUF file. Still handled by older `audit_03`/`audit_05` tools (which reject `VRC6`). Defined in [vrc/mod.rs](file:///...crates/versorc-moe/src/core/vrc/mod.rs). |
| **`.gguf`** | GGUF magic | Upstream model weight interchange format (e.g., from HuggingFace / llama.cpp). Used as *input* to `versorc-moe compile`; never required at runtime once compiled to `.vrc v6`. |

#### `.vrc v6` Header & Section Layout
All structs are `#[repr(C)]` with strict alignment checks enforced at compile time:
- **`VrcAutonomousHeader` (128 B, 64 B aligned — 2 cache lines):**
  - *Line 0 (64 B):* `magic` (`VRC6`), `version` (`6`), `flags`, `vocab_size`, `tokenizer_offset`, `global_tensors_offset`, `layer_table_offset`, `moe_strata_offset`, `total_file_bytes`, `header_blake3_prefix` *(currently static sentinel `0x5652_4336_4155_544F` = `"VRC6AUTO"` in existing `VRC6` files; real BLAKE3 digest planned behind a dedicated flag)*.
  - *Line 1 (64 B):* `d_model`, `n_layers`, `n_heads`, `n_kv_heads`, `head_dim`, `ffn_hidden_dim`, `moe_expert_dim`, `n_experts`, `n_experts_active`, `n_shared_experts`, `rope_freq_base`, `rms_norm_eps`, `embedding_scale`, `residual_scale`, `attention_scale`, `logit_scale`.
- **Section 1 — Tokenizer:** `VrcTokenizerHeader` (64 B), 64 B-aligned `string_offsets` (`u32`), `string_pool` (UTF-8 bytes), `VrcBpeMergeEntry` table (16 B each, 16 B aligned), optional `token_scores` (`f32`), optional embedded `chat_template` trailer.
- **Section 2 — Global Tensors:** `VrcGlobalTensorsHeader` (64 B), `token_embd`, `output_norm` (`f32`), `output_weight` (LM head).
- **Section 3 — Dense Layers:** Array of `VrcLayerDenseDescriptor` (64 B each, 64 B aligned) pointing to `attn_norm`, `attn_q`, `attn_k`, `attn_v`, `attn_out`, `ffn_norm`, optional `qk_norm`.
- **Section 4 — MoE Strata (4096 B aligned):** Array of `VrcMoeLayerHeader`, per-layer `VrcExpertEntry` tables (including `cold_payload_offset`, `cold_payload_bytes`, `gate_bytes`, `up_bytes`, `down_bytes`, `format_type`, IEEE `crc32`), router weights, shared expert weights, and 4096 B-aligned expert payloads.

#### `.vrc v6` Autonomous Flags (`header.flags`)
- `bit 0` (`MOE`): Contains MoE strata (Section 4).
- `bit 1` (`QK_NORM`): Attention applies QK normalization.
- `bit 2` (`SHARED_EXP`): Layer includes always-active shared expert(s).
- `bit 3` (`ROPE_NEOX`): NeoX split-half RoPE layout instead of interleaved pairs.
- `bit 4..6` (`ARCH_EXPLICIT` + 2-bit arch ID): `0=DeepSeek`, `1=OLMoE`, `2=GraniteMoE`, `3=Qwen3Next`.
- `bit 7..8` (`NORM_TOPK_EXPLICIT`, `NORM_TOPK_PROB`): Renormalize selected Top-K routing weights to sum to 1.
- `bit 9` (`CLIFFORD3`): Uses rotated Clifford 3-bit packing.
- `bit 10` (`CHAT_TEMPLATE`): Section 1 carries embedded Jinja2 `chat_template`.
- `bit 11` (`CLIFFORD3_G64`): Uses grouped 3.25 bpw Clifford3-G64 packing.
- `bit 12` (`CLIFFORD4_DP4A`): Uses 4.25 bpw Clifford4-Sym-DP4A packing.
- `bit 13` (`E8_DP4A`): Uses 2.25 bpw Gosset E8-DP4A packing.
- `bit 14` (`QK_NORM_PER_HEAD`): Per-head QK normalization.

---

### 3.2 Weight Quantization Formats (`VRC_TENSOR_FORMAT_*`)

| ID | Name | Stride | Effective Bits/Weight (`bpw`) | Notes |
| :---: | :--- | :---: | :---: | :--- |
| `0` | `FP32` | `4 B / elem` | `32.00` | Full single-precision IEEE-754 float (used for norms/routers/reference). |
| `1` | `FP16` | `2 B / elem` | `16.00` | Half-precision IEEE-754 float (used for embeddings/uncompressed blocks). |
| `4` | `INT4` | packed nibbles | `~4.00+` | Legacy 4-bit integer packing. |
| `5` | `ASYM64` | `36 B / 64 w` | `4.50` | Asymmetric 4-bit quantization with per-64-weight scale/zero metadata. |
| `6` | `CLIFFORD3` | `64 B / 128 w` | `4.00` | `Clifford3BitCacheLine64`: FWHT-rotated weights encoded with symmetric 3-bit Lloyd-Max centroids plus line metadata. |
| `7` | `CLIFFORD3-G64` | `52 B / 128 w` (`13 u32`) | `3.25` | Grouped (per-64) rotated 3-bit Clifford encoding (`Clifford3G64Pair128`). |
| `8` | `INT8` | `1 B / elem` (+ scale) | `~8.00+` | Signed 8-bit integer tensor format. |
| `9` | `CLIFFORD4-Sym-DP4A` | `68 B / 128 w` (`17 u32`) | `4.25` | Symmetric 4-bit FWHT-rotated weights (`group_size=64`, `Clifford4Dp4aPair128`) laid out for hardware 4×8-bit integer dot products (`DP4A`) on GPU and `PreparedClifford4Input` on CPU. |
| `10` | `E8-DP4A` | `36 B / 128 w` (`9 u32`) | `2.25` | Gosset $E_8$ lattice vector-quantized weights (`group_size=64`, `E8Dp4aPair128`) sharing the DP4A zero-shuffle input layout with Clifford4. Used for cold strata in mixed `qwen3-30b` models. |

---

### 3.3 KV-Cache Formats

| Mode | Math / Shader Struct | Stride | Effective `bpw` | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `Fp16` | IEEE FP16 pairs | `2 B / elem` | `16.00` | Uncompressed reference KV cache (`kv_cache_store_f16.comp`). |
| `Q8` (default) | `KvQ8Block64` | `68 B / 64 elems` (`17 u32`) | `8.50` | Per-64-element INT8 KV cache with scale (`kv_cache_store_q8.comp`), ~47% VRAM savings vs FP16. |
| `TurboQuant` | `TurboQuantBlock64` / `TurboQuantCacheLine64` | `36 B / 64 elems` (`9 u32`) | `4.50` | FWHT-rotated bit-planar Lloyd-Max + QJL 1-bit residual KV cache (`kv_cache_store_turboquant.comp`), ~72% VRAM savings vs FP16; auto-selected on large contexts (`>=16K`). **Strict shader contract:** `warp32_ballot` requires `gl_SubgroupSize` of `32` or `64` (never `< 32`). |

---

### 3.4 In-Memory Session & Compute Formats

| Format | Size / Alignment | Purpose |
| :--- | :--- | :--- |
| **`DopTokenWord`** | `8 B` (`u64`, 8 words = 1 × 64 B cache line) | Packs `[63..32]=token_id (u32)`, `[31..16]=role_flags (u16)`, `[15..0]=turn_id (u16)`. Flags: `SYSTEM=0x0001`, `USER=0x0002`, `ASSISTANT=0x0004`, `TOOL_CALL=0x0008`, `TOOL_RESULT=0x0010`. |
| **`DopSessionBuffer`** | `#[repr(align(64))]` | Cache-line-aligned contiguous buffer of `DopTokenWord` entries backing `agent` and `dop_tui`. |
| **`PreparedClifford4Input`** | heap struct (`versorc-math`) | Pre-rotated, pre-quantized INT8 activation vector amortized across all rows and experts sharing the same input token. |
| **`SPIR-V` (`.spv`)** | binary 32-bit word stream | Portable intermediate bytecode consumed by Vulkan compute drivers. `versorc-moe` embeds **73** validated `.spv` binaries compiled from **63** GLSL `.comp` sources (`13` pure, `50` subgroup-dependent; 10 extra `.spv` are `fp32` fallback variants of `clifford4`/`e8` shaders). |
| **`Slang` (`.slang`) / `PTX` (`.ptx`) / `.kernel.cu`** | text/IR (in sibling `versorc-math`) | Single-source GPU kernel language compiled AOT to SPIR-V (Vulkan), PTX (CUDA SM 7.5+), and NVRTC fallback bodies. Currently used by `versorc-math` (12 shaders, 1,329 lines), not yet adopted inside `versorc-moe`. |
| **`VkPipelineCache` blob** | vendor-tagged binary *(planned)* | Driver-compiled native GPU ISA cache keyed by `(vendorID, deviceID, driverVersion, pipelineCacheUUID)` to skip shader recompilation on startup. |

---

### 3.5 Wire, Template & Integrity Formats

- **HTTP Endpoints ([serve.rs](file:///...crates/versorc-moe/src/serve.rs)):**
  - *Health / Discovery:* `GET /health`, `GET /v1`, `GET /props`, `GET /v1/props`, `GET /v1/models`, `GET /v1/models/:id`, `GET /api/version`, `GET /api/tags`, `POST /api/show`.
  - *OpenAI-compatible:* `POST /v1/chat/completions`, `POST /v1/completions` (supports `stream: true` SSE).
  - *Anthropic-compatible:* `POST /v1/messages`, `POST /v1/messages/count_tokens` (supports SSE event blocks).
  - *Ollama-compatible:* `POST /api/chat`, `POST /api/generate`.
- **SSE (Server-Sent Events):** Unidirectional HTTP streaming text format (`data: {...}\n\n` / `event: ...`) delivering incremental token deltas.
- **Jinja2 (`chat_template`):** Templating syntax (evaluated via `minijinja`) mapping structured chat messages and tool schemas into exact model prompt tokens.
- **JSON Schema / Lark Grammar:** Formal syntax specifications compiled by `llguidance` + `toktrie` into per-step token bitmasks applied directly to logits.
- **Tool-Call Wire Tags:** Granite native `<|tool_call|>[...]` and Qwen/Hermes XML `<tool_call>{...}</tool_call>` containing strict JSON only.
- **Reasoning Block Tags:** `<think>...</think>` enclosing chain-of-thought reasoning tokens before the visible answer.
- **Integrity Digests:**
  - *SHA-256 (LFS `oid`):* 256-bit cryptographic digest published by HuggingFace Git LFS for artifact verification *(verification in `hub.rs` is planned)*.
  - *IEEE `CRC32`:* 32-bit checksum stored per expert inside `VrcExpertEntry.crc32` *(written during compile; read-time verification during upload is planned)*.
  - *`BLAKE3`:* Fast cryptographic hash (workspace dependency `blake3 = "1.5"`) reserved for container-level verification *(currently `header_blake3_prefix` holds `"VRC6AUTO"` sentinel in legacy `VRC6` files)*.

---

## 4. Glossary of Technologies & Concepts

### 4.1 Hardware, Memory & Tiering
- **Tier-0 VRAM:** Dedicated GPU memory (e.g., GDDR6/HBM) holding the hottest experts, dense layers, KV cache, and LM head for lowest latency.
- **Tier-1 iGPU UMA / GTT:** Integrated GPU memory sharing system RAM. **UMA** (Unified Memory Architecture) lets CPU and iGPU address the same physical DRAM zero-copy; **GTT** (Graphics Translation Table) maps additional host RAM pages for GPU access.
- **Tier-2 Host DDR5 / THP:** System RAM staging warm/cold experts. **THP** (Transparent Huge Pages, 2 MiB) reduces TLB misses.
- **Tier-3 NVMe `io_uring`:** Asynchronous Linux kernel I/O submission/completion ring reading overflow experts directly from SSD without blocking syscall overhead.
- **ReBAR / SAM (Resizable BAR / Smart Access Memory):** PCIe feature exposing full discrete GPU VRAM as a host-mappable aperture instead of the legacy 256 MiB window.
- **DMA (Direct Memory Access):** Hardware copy between host staging buffers and discrete GPU VRAM without burning CPU copy loops.
- **Zero-Copy / `mmap`:** Mapping a file directly into virtual address space so OS pages are read without allocating duplicate heap buffers.
- **`MADV_DONTNEED` / `POSIX_FADV_DONTNEED`:** Kernel hints releasing clean file-backed page-cache pages after tensors are copied to VRAM/pinned RAM.
- **Zipf Locality & SLRU:** Mixture-of-Experts routing follows heavy-tailed (Zipf-like) frequency distributions where a small subset of experts handles most tokens. **SLRU** (Segmented LRU) keeps probationary vs protected lists to avoid thrashing hot VRAM slots during brief topic shifts.
- **AVX2 / FMA / AVX-VNNI:** x86-64 SIMD extensions. **AVX2** = 256-bit integer/float vectors; **FMA** = fused multiply-add; **AVX-VNNI** = 8-bit integer dot-product instructions on modern CPUs (e.g., Intel Alder Lake-N, Zen 4).

### 4.2 Vulkan & GPU Shader Execution
- **Vulkan 1.3 / `ash`:** Cross-vendor low-level GPU API (`ash 0.38` is the Rust binding).
- **Subgroup / Warp / Wavefront:** Lockstep group of GPU shader invocations executing in parallel. NVIDIA calls it a **warp** (`32`), AMD GCN/RDNA **wavefront** (`32` or `64`), Intel **SIMD** width (`8`, `16`, or `32`).
- **`SIMD8` / `SIMD16` / `SIMD32`:** Intel ANV shader compilation widths. Without `requiredSubgroupSize`, drivers may choose `SIMD8`/`SIMD16`, breaking shaders that assume `32` or `64` lanes in `subgroupShuffleXor` / `subgroupBallot`.
- **`subgroupSizeControl` & `REQUIRE_FULL_SUBGROUPS`:** Vulkan 1.3 core features allowing the host to pin `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` (e.g., `32` or `64`) and guarantee every launched subgroup has all lanes active.
- **`SubgroupContractCaps` / `SubgroupRequirement`:** `versorc-moe`'s centralized host contract in [vram_ash.rs](file:///...crates/versorc-moe/src/tiering/vram_ash.rs) (`Any`, `Exact(u32)`, `Wave32Or64`) enforced by `create_compute_pipeline_with_contract`.
- **GRF (General Register File) & Spill/Fill:** Per-thread GPU register budget (e.g., 128 registers on Intel Gen12). **Spills/fills** occur when live values exceed GRFs and overflow to slower memory; severe shortages cause register-allocation compilation failure.
- **DP4A (`VK_KHR_shader_integer_dot_product`):** Hardware instruction computing a 4-element packed 8-bit integer dot product accumulated into a 32-bit integer in one cycle.
- **Mesa ANV / RADV / Lavapipe:** Open-source Vulkan drivers on Linux: **ANV** (Intel), **RADV** (AMD), **Lavapipe** (CPU software Vulkan driver useful for headless CI verification).
- **`VkQueryPool`:** Hardware GPU timestamping mechanism measuring true on-device kernel execution time versus host submission overhead (bubble `S2`).
- **`VK_KHR_pipeline_executable_properties`:** Optional Vulkan extension exposing compiled shader statistics (actual subgroup width, register counts, spills) directly from the driver.
- **Split-K:** Dividing a long KV-cache attention reduction across multiple parallel workgroups, then merging partial log-sum-exp (`LSE`) results in a small reduce shader (`attention_sdpa_reduce_*`).
- **`TILE_M=8`:** Grouped MoE prefill matrix tile processing up to 8 tokens sharing the same routed expert in one weight read.
- **C-ABI / PyO3 / `abi3`:** **C-ABI** = stable C foreign-function calling convention (`versorc-bridge-ffi`); **PyO3** = Rust-to-Python bindings (`versorc-py`); **`abi3`** = Python Stable ABI wheel compatible across multiple CPython 3.x minor versions.

### 4.3 Mathematics & `versorc-math`
- **Clifford Geometric Algebra ($Cl(p,q,r)$):** Algebraic framework unifying scalars, vectors, bivectors, and rotations (**versors/rotors**). Orthogonal transformations preserve norms and inner products exactly.
- **Versor / `DyadicWalshVersor`:** Product of unit vectors acting by sandwich product. `DyadicWalshVersor` implements a deterministic seeded **FWHT** (Fast Walsh-Hadamard Transform) with **Rademacher** ($\pm 1$) sign flips in $O(N \log N)$ time—spreading outlier weight magnitudes evenly across coordinates before low-bit quantization.
- **Isometry:** Transformation preserving vector lengths and dot products ($\langle Rx, Ry \rangle = \langle x, y \rangle$), measured via orthogonality drift (`FWHT_iso`, `YaRN_iso`).
- **Lloyd-Max Quantization:** Optimal scalar quantizer placing reconstruction levels and decision boundaries to minimize mean squared error for a given distribution (Gaussian after FWHT rotation).
- **QJL (Quantized Johnson-Lindenstrauss):** 1-bit randomized sign projection storing residual direction information in `TurboQuant64` to preserve unbiased attention inner products.
- **Gosset $E_8$ Lattice / Conway-Sloane:** Densest sphere packing in 8 dimensions (`240` roots; `E8LatticeCodebook` = 128 centroids, 1 KiB table). Quantizing 8D weight vectors jointly beats independent scalar quantization at ~2 bpw.
- **Eisenstein $A_3$ Lattice:** 3D hexagonal/kissing-number lattice primitive available in `versorc-math`.
- **`PlanarSpinorBank` / RoPE / YaRN:** **RoPE** (Rotary Position Embedding) rotates Q/K pairs by position-dependent angles. `PlanarSpinorBank` generalizes this as $O(N)$ orthogonal 2-versors, including **YaRN** (frequency-dependent scaling to extend context windows).
- **`VrcQuire64` (Quire):** 448-bit exact super-accumulator eliminating floating-point rounding and catastrophic cancellation during summation (`sum_f64_exact`). Useful as an audit/calibration oracle.
- **`VrcBlock64` / `VrcLine64`:** 64-byte cache-line-aligned block-floating-point and Q2.30 fixed-point + SWAR structures in `versorc-math` with anomaly metadata flags (`SATURATED`, `NORM_DRIFT_WARN`, `DOMAIN_ERR`).
- **SP2 / BCSR:** Block Compressed Sparse Row matrix layout for skipping zero blocks efficiently.
- **RMSNorm / QK-Norm:** Root-mean-square layer normalization; **QK-Norm** normalizes queries and keys before attention to stabilize logits.
- **SiLU / SwiGLU:** Gated FFN activation: $\text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)$, followed by $W_{\text{down}}$.
- **SDPA / LSE:** **Scaled Dot-Product Attention** computed online with running maximum and **Log-Sum-Exp** (`LSE`) denominator for numerical stability and Split-K merging.
- **Logits & Sampling:** **Logits** are raw unnormalized next-token scores over the vocabulary. **Greedy** picks `argmax`; **Temperature** rescales entropy; **Top-P (Nucleus)** keeps the smallest token set summing to probability $p$; **Repetition / Frequency / Presence** penalize repeated generated tokens when explicitly requested; **DRY** (Don't Repeat Yourself) penalizes verbatim multi-token continuations (off by default, disabled on greedy).

### 4.4 Inference, Reasoning & Agentic Runtime
- **MoE (Mixture of Experts):** Transformer architecture where each FFN layer holds $E$ specialized experts and a learned **router** selects only **Top-K** (plus optional **shared experts**) per token—giving high parameter capacity at small active FLOPs/bandwidth per token.
- **Prefill vs Decode:** **Prefill** processes the input prompt in parallel (compute/GEMM-bound, determines **TTFT** = Time To First Token). **Decode** emits one token per step (memory-bandwidth-bound, measured by **ITL** = Inter-Token Latency and `tok/s`).
- **KV-Cache & Prefix Pool:** Stores past Keys/Values so decode avoids recomputing history; **KV Prefix Pool** keeps LRU snapshots of common conversation/system prefixes.
- **CoT (Chain-of-Thought) & Autoregressive Recursion:** Generating intermediate reasoning tokens (`<think>...</think>`) and feeding real tool outputs back into subsequent forward passes so the model refines plans and fixes errors itself.
- **`llguidance` / `TokTrie`:** Fast Rust finite-state/CFG engine constraining output tokens strictly to a requested JSON Schema or Lark grammar.
- **Schema Echo:** Small-model failure mode where the model copies raw schema definitions (`{"type": "object", "properties": ...}`) or placeholders (`<function_name>`) instead of calling a tool; rejected by `is_schema_echo_or_dummy`.
- **DOP-TUI:** Data-Oriented Programming terminal UI (`dop_tui.rs`) displaying live chat alongside real-time hardware telemetry and roofline metrics.
- **Hermes:** External local agent harness integrating with `versorc-moe serve` via OpenAI/Anthropic wire endpoints (requires ≥64K advertised context).

### 4.5 Audit Suite (`versorc-audit`) Key KPIs
- **`S1a` / `S1b`:** Effective DRAM/GDDR6/UMA bandwidth utilization vs hardware peak.
- **`S2`:** GPU hardware bubble ratio (`VkQueryPool` active time vs wall time).
- **`S3`:** Host/device overlap splits.
- **`S4a` / `S4b` / `S4r`:** Decode tail latency jitter (`p99/p50`, `ITL p99`, cold-expert jitter).
- **`S5b`:** KV-cache bandwidth fraction at 2K/4K context.
- **`S6a` / `S6b`:** Major page faults / RSS and host/TDP contention.
- **`S7a` / `S7b`:** Sustained-vs-burst stability and energy efficiency (`tok/J`).
- **`H1` / `H2` / `H3`:** Agent-harness gates (`llguidance` mask overhead, KV prefix reuse hit rate, end-to-end tool-call latency).
- **Modules:** `audit_22` (tool/grammar strictness), `audit_23` (agent tool pathologies), `audit_24` (real-world evals), `audit_25` (silicon roofline), `audit_26` (full module & `versorc-math` parity matrix).

---

## 5. Honest Status Matrix: Implemented Now vs Planned

| Area | Implemented & Verified Today | Planned / Not Yet Built |
| :--- | :--- | :--- |
| **Vulkan Subgroup Contract** | Unified `GpuDeviceContext::create_compute_pipeline_with_contract` across all Vulkan pipelines (including migrated `VulkanHotStratumExecutor` & `VulkanInt4Executor`); zero `libc::dlopen("libvulkan.so.1")` calls; `SubgroupContractCaps` + `REQUIRE_FULL_SUBGROUPS`; disk-backed `VkPipelineCache`; `VK_KHR_pipeline_executable_properties` trace output; shared `common_subgroup.glsl` + `manifest.sha256` (`137` entries); CI `vulkan-lavapipe-parity` job; `73/73` `spirv-val` OK; live cold/warm cache & `[VK EXEC]` verified on RTX 4050 + Radeon 680M. | Physical Intel ADL-N (Hi10 Max) run of `VERSORC_TRACE_PIPELINES=1` + `repro/reproduce.sh` to close the 3 GRF-limited shaders. |
| **Sampler & Token Purity** | Hidden `-0.15` frequency drift removed; `dry_multiplier` defaults to `0.0`; pure greedy `argmax`; `recent_tokens` isolated from prompt tokens; `OpenAIChatRequest` exposes `repetition_penalty` & `dry_multiplier` (defaults `1.0` / `0.0`); `SiliconQueue` single-thread worker actor replacing `infer_lock`; `ThinkStreamParser` emitting OpenAI `reasoning_content` / Anthropic `thinking`; `compute_effective_max_gen` removing `.min(4096)`/`.min(512)` caps. | — |
| **Strict Tool Calling** | Eradicated `sanitize_llm_json`, `sanitize_terminal_command`, `recover_tool_json_fields`, truncated-JSON auto-closing, verb/arg guessing, alias rewriting, Markdown→`write_file`, and ```` ```bash ```` extraction; `audit_22` & `audit_23` labels and gates enforce strict behavior; `!backend.is_moe()` guard removed in `dop_tui.rs`; full tool schemas preserved by default (`tools_to_jinja_values_with_options(tools, true)` opt-in compaction). | — |
| **Artifact Integrity** | Full-stream `SHA-256` verification of all 4 HF models (`17,553,063,936` B, zero disk writes, published in `SHA256SUMS.txt` & `README.md`); LFS `SHA-256` + `.sha256` sidecar + `--verify` in `hub.rs`; strict `file_size == total_file_bytes` + non-overlap + in-flight per-expert `CRC32` check in `autonomous.rs::open`; `VRC_FLAG_AUTONOMOUS_BLAKE3_PREFIX` digest for newly compiled containers. | Updating external HuggingFace model-card READMEs (no `HF_TOKEN` present in this environment). |
| **`versorc-math` Reuse** | `DyadicWalshVersor`, `Clifford3-G64`, `Clifford4-Sym-DP4A`, `E8-DP4A`, `PreparedClifford4Input`, legacy 3-bit AVX2 matvec; `f16.rs`, `e8_lattice_decoder.rs`, and `ip_rht.rs` consolidated onto `versorc-math 0.2.1`; single-tensor Pareto benchmark + `TurboQuantBlock64` wire-layout roundtrip test using `VrcQuire64` in `audit_26`. | Optional future `versorc-math 0.2.2` Slang AOT dense-shader bump once Intel ADL-N validation completes. |
