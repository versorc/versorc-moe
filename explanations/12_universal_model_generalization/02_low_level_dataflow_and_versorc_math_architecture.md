# Low-Level Data-Flow Architecture & `versorc-math` Convergence Blueprint

- **Baseline commit:** `f29198c` + local sanitization pass (unified Vulkan `SubgroupContractCaps` factory, pure sampler / isolated `recent_tokens`, strict non-heuristic tool parsing).
- **Pinned math dependency:** `versorc-math = "0.2.1"` in [Cargo.toml](../../Cargo.toml#L17) (local sibling workspace is at `0.2.2`, which adds universal Slang AOT shader modules).
- **Scope:** Concrete, low-level architecture defining how data must flow from remote artifact acquisition to token emission without mocks, silent fallbacks, duplicated backends, or heuristic rewrites—and precisely where proven `versorc-math` primitives belong versus pure systems layers.

---

## 1. End-to-End Target Data Flow

Every byte in `versorc-moe` moves through six strictly owned stages with explicit invariants enforced at each boundary. No downstream stage may silently repair, guess, or re-derive facts belonging to an upstream stage.

```mermaid
flowchart TD
    A["Remote Artifact (HF Hub LFS)<br/>(expected_size, sha256_oid)"] --> B["Atomic Download & Digest Check<br/>(.part -> SHA-256 -> .sha256 sidecar -> rename)"]
    B --> C["VRC Container mmap & Bounds Verifier<br/>(exact file_size, non-overlapping sections, in-flight CRC32)"]
    C --> D["Single Vulkan HAL (ash + VkPipelineCache)<br/>(SubgroupContractCaps: Wave32/64 + REQUIRE_FULL_SUBGROUPS)"]
    D -->|"Contract OK & pipeline builds"| E["GPU Compute Path<br/>(shared common_subgroup.glsl + .comp/.spv hash check)"]
    D -->|"Contract unsupported or GRF compile error"| F["Explicit CPU AVX2 Path<br/>(EngineEvent::BackendFallback reason)"]
    E --> G["Single Silicon-Owning Actor<br/>(bounded RequestCmd queue + AtomicBool cancel)"]
    F --> G
    G --> H["Unified GenerationStream<br/>(ReasoningDelta | ContentDelta | ToolCallComplete | KvCompacted | Finished)"]
    H --> I["Thin Frontends<br/>(serve.rs OpenAI/Anthropic · chat.rs · dop_tui.rs · agent.rs · versorc-py)"]
```

### Boundary Invariants
1. **Acquire → Store:** No `.vrc` enters the local store until byte length and SHA-256 match the upstream LFS object metadata.
2. **Store → Memory:** No section slice is exposed unless aligned, bounded, and non-overlapping; no expert payload reaches VRAM/RAM/iGPU without passing its stored IEEE `CRC32` during copy.
3. **Memory → Compute Pipeline:** No shader executes with an unverified subgroup width. Every pipeline goes through `GpuDeviceContext::create_compute_pipeline_with_contract`; failure degrades explicitly to CPU AVX2 rather than running corrupted `SIMD8`/`SIMD16`.
4. **Compute → Token Stream:** Sampling obeys caller parameters strictly. Greedy (`temperature <= 0.001 || top_p <= 0.001`) executes pure `argmax`. Repetition history tracks generated tokens only—never prompt text.
5. **Token Stream → Frontends:** Frontends format typed `StreamEvent` items. None of them implement separate EOS, `<think>`, or tool-parsing state machines, and none silently rewrite malformed JSON, hallucinated tool names, or shell commands.

---

## 2. Low-Level Subsystem Architecture

### 2.1 Artifact Acquisition & Container Integrity (`hub.rs` + `core/vrc/autonomous.rs`)

**Current concrete gaps:**
- `download_with_resume` ([hub.rs](../../crates/versorc-moe/src/hub.rs#L206-L274)) executes `fs::rename(&part_path, dest_path)` without verifying upstream LFS size or SHA-256.
- `VrcAutonomousWriter` ([autonomous.rs](../../crates/versorc-moe/src/core/vrc/autonomous.rs#L1313)) writes a constant sentinel (`0x5652_4336_4155_544F`, `"VRC6AUTO"`) into `header_blake3_prefix` instead of a content digest.
- `VrcAutonomousWriter` already computes per-expert IEEE `CRC32` ([autonomous.rs:1269](../../crates/versorc-moe/src/core/vrc/autonomous.rs#L1269)), but `VrcAutonomousModel::open` ([autonomous.rs:704-815](../../crates/versorc-moe/src/core/vrc/autonomous.rs#L704-L815)) never validates those CRCs and only rejects `file_size < total_file_bytes` (ignoring trailing garbage or overlapping sections).

**Target implementation (100% compatible with existing published `VRC6` containers):**
1. **Upstream LFS manifest check (`hub.rs`):**
   - For `hf:<owner>/<repo>/<file>`, query `GET https://huggingface.co/api/models/<repo>/tree/main?recursive=true` to extract `(lfs.size, lfs.oid)` before finalizing `.part`.
   - Stream `.part` through SHA-256 in 4 MiB chunks; reject and leave/remove `.part` on size or digest mismatch.
   - Persist a sidecar `<file>.sha256` storing `<oid>  <size>  <mtime_ns>`. Subsequent offline starts skip re-hashing 11+ GB files unless `size`/`mtime_ns` changes or `--verify` is passed.
   - For arbitrary direct HTTPS URLs without LFS metadata, validate at minimum the `VRC6` header (`magic`, `version`, `total_file_bytes == actual_size`, section monotonicity) before rename and log explicitly that cryptographic origin verification was unavailable.
2. **Structural & in-flight payload verification (`autonomous.rs`):**
   - Enforce `file_size as u64 == header.total_file_bytes` (reject truncation *and* trailing bytes).
   - Validate strict monotonicity and non-overlap across sections: `128 <= tokenizer_offset < global_tensors_offset < layer_table_offset < moe_strata_offset < total_file_bytes` (with MoE table checked when `VRC_FLAG_AUTONOMOUS_MOE` is set), plus checked bounds for every `VrcLayerDenseDescriptor` and `VrcExpertEntry`.
   - Verify `compute_crc32_slices(&[gate, up, down]) == entry.crc32` **inside the upload copy loop** when transferring each expert from `mmap` (or `io_uring`) into VRAM/UMA/pinned DRAM. Because those bytes are already resident in L1/L2 cache during copy, extra disk I/O is zero.
3. **Real file-level BLAKE3 digest for newly compiled containers:**
   - Reuse the existing `blake3` workspace dependency ([Cargo.toml](../../crates/versorc-moe/Cargo.toml#L26)).
   - Define a new flag bit (e.g., `VRC_FLAG_AUTONOMOUS_BLAKE3_PREFIX`) so legacy `VRC6` files carrying `"VRC6AUTO"` stay valid while new containers compute a real 64-bit truncated BLAKE3 digest over the file with bytes `56..64` zeroed. (Older containers without that flag rely on the LFS sidecar + per-expert CRC32.)

---

### 2.2 Single Vulkan HAL, Persistent Pipeline Cache & Shader Source Hygiene

**Current concrete gaps:**
- Two separate Vulkan stacks exist: manual `libc::dlopen("libvulkan.so.1")` paths in [core/hal/vulkan.rs](../../crates/versorc-moe/src/core/hal/vulkan.rs#L300) (`:300, 1096, 2682`, with vendor-based `subgroup_size` guessing at `:484`) alongside `ash 0.38` in [tiering/vram_ash.rs](../../crates/versorc-moe/src/tiering/vram_ash.rs#L1096).
- All pipelines currently pass `vk::PipelineCache::null()` ([vram_ash.rs:651](../../crates/versorc-moe/src/tiering/vram_ash.rs#L651)), forcing full driver shader recompilation on every startup.
- Subgroup helpers (`warp32_sum`, `warp32_ballot`, `fwht32_warp`) are duplicated across 50 `.comp` files with no automated `.comp` ↔ `.spv` freshness hash check.
- On Intel Gen12 (`GRF = 128`), `INTEL_DEBUG=cs` reported 3 `SIMD16` register-allocation failures and 6 shaders at `1328–1898` instructions (`220–255` sends), but the summary log strips pipeline names.

**Target implementation:**
1. **Eliminate the duplicate Vulkan loader:**
   - Make `ash` + `SubgroupContractCaps` ([vram_ash.rs](../../crates/versorc-moe/src/tiering/vram_ash.rs)) the sole source of instance creation, device discovery, subgroup capability probing, and compute pipeline creation.
   - Refactor `core/hal/vulkan.rs` discovery queries to read from `ash`-probed capabilities instead of separate `dlopen` instances and vendor-ID tables.
   - Keep `GpuDeviceContext::create_compute_pipeline_with_contract` as the single pipeline creation entrypoint; forbid direct `create_compute_pipelines` calls outside `vram_ash.rs` via a CI grep/lint check.
2. **Disk-backed `VkPipelineCache`:**
   - Store one cache blob per `(vendor_id, device_id, driver_version, spv_manifest_hash)` under `~/.cache/versorc/vk_pipelines/`.
   - Before passing cached bytes to `vkCreatePipelineCache`, validate the official Vulkan cache header (`headerSize >= 32`, `headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE`, exact `vendorID`, `deviceID`, and `pipelineCacheUUID`). On mismatch or corruption, discard and recreate cleanly.
   - Write back via atomic `.tmp` + `rename` after initial pipeline construction finishes.
3. **Driver-native shader introspection (`VK_KHR_pipeline_executable_properties`):**
   - When `VERSORC_TRACE_PIPELINES=1` and the device exposes `VK_KHR_pipeline_executable_properties`, enable `CAPTURE_STATISTICS_KHR` during pipeline creation and emit exact per-shader stats (`debug_name`, compiled `subgroup_size`, GRF/SGPR/VGPR count, spills/fills, instruction count).
   - This directly identifies the exact 3 shaders failing register allocation on Intel ADL-N (or any future driver) without guesswork or parsing stripped `INTEL_DEBUG=cs` dumps.
4. **Shared GLSL subgroup contract + `.comp` ↔ `.spv` lockstep:**
   - Extract `warp32_sum`, `warp32_ballot`, and `fwht32_warp` into `crates/versorc-moe/shaders/common_subgroup.glsl` using `#extension GL_GOOGLE_include_directive : require`.
   - Maintain a deterministic compile script producing both `.spv` binaries and a `shaders/manifest.sha256` recording the hash of every `.comp`, `common_subgroup.glsl`, and output `.spv`.
   - Validate in CI with: (a) `spirv-val --target-env vulkan1.3`, (b) hash check ensuring committed `.spv` artifacts match `.comp` sources, and (c) a headless **Mesa Lavapipe** software Vulkan job running real `f16`/`q8`/`turboquant` numerical parity against CPU (zero mock GPU).

---

### 2.3 Single Silicon-Owning Actor (Replacing Global `infer_lock: Mutex<()>`)

**Current concrete gap:**
- `serve.rs` serializes every HTTP request behind a single `infer_lock: Mutex<()>` ([serve.rs:1242, 3412, 4302, 4822, 5074](../../crates/versorc-moe/src/serve.rs#L1242)), layered over internal backend mutexes inside `InferenceBackend`, with inconsistent disconnect cancellation during decode.

**Target implementation:**
- Move exclusive ownership of the active `InferenceBackend` (and its Vulkan queue handles, KV prefix pool, and pinned host scratch arenas) into **one dedicated worker thread** fed by a bounded `crossbeam_channel` (capacity sized explicitly, returning HTTP `429` / backpressure when saturated).
- Each request submits:
  ```rust
  pub struct GenerationRequest {
      pub prompt_tokens: Vec<u32>,
      pub sampling: SamplingParams,
      pub max_gen_tokens: usize,
      pub stop_sequences: Vec<String>,
      pub grammar: Option<GrammarConstraint>,
      pub cancel: Arc<AtomicBool>,
      pub event_tx: crossbeam_channel::Sender<StreamEvent>,
  }
  ```
- **Benefits:**
  - Eliminates nested lock hierarchies and accidental lock-order deadlocks.
  - Preserves CPU core/NUMA locality and L3 warmth across decode steps.
  - Checks `cancel.load(Ordering::Relaxed)` before every forward pass; when an HTTP client disconnects or a user presses `Esc` in TUI, GPU/CPU compute halts on the very next token boundary.
  - Creates a clean seam for future slot-based continuous batching without modifying HTTP handlers, TUI, or PyO3 bindings.

---

### 2.4 Unified `GenerationStream` State Machine & Deep Reasoning Support

**Current concrete gaps:**
- Four separate decode loops (`serve.rs`, `chat.rs`, `dop_tui.rs`, `agent.rs`) diverge in `max_tokens` caps (`.min(4096)` at [serve.rs:3377, 4234, 5042](../../crates/versorc-moe/src/serve.rs#L3377); `.min(512)` at [serve.rs:4811](../../crates/versorc-moe/src/serve.rs#L4811)), `<think>` retention vs stripping, and tool invocation (`dop_tui.rs` gates tool recursion behind `!backend.is_moe()`).
- `serve.rs` leaks `<think>...</think>` raw inside `content` instead of mapping it to OpenAI `reasoning_content` / Anthropic `thinking` blocks.
- `agent.rs` hardcodes `DopSessionBuffer::with_capacity(4096)` and silently drops the oldest 25% of tokens when full.

**Target implementation:**
- Implement a single pure state machine in `crates/versorc-moe/src/runtime/stream.rs`:
  - **Context-derived token budget:** `effective_max_gen = req.max_tokens.unwrap_or(model_default).min(max_ctx.saturating_sub(prompt_tokens.len()))`. Zero arbitrary `4096`/`512` ceilings.
  - **Incremental UTF-8 + `<think>` + tool-tag parser:** emits typed events with zero dropped characters even when tags split across token boundaries:
    - `StreamEvent::ReasoningDelta(String)` (inside `<think>...</think>`)
    - `StreamEvent::ContentDelta(String)` (visible assistant output)
    - `StreamEvent::ToolCallComplete(ValidatedToolCall)` (strict `serde_json` + exact registered tool name only)
    - `StreamEvent::KvCompacted { dropped_tokens: usize, retained_tokens: usize }`
    - `StreamEvent::Finished { finish_reason: FinishReason, timings: InferenceTimings }`
  - **Unified KV policy for `<think>`:** Configurable (`ThinkHistoryPolicy::{RetainWhileFits, StripOnNewTurn}`). Never silently evict history; emit `KvCompacted` whenever context pruning occurs.
  - **MoE parity in `dop_tui.rs`:** Remove `!backend.is_moe()` guards so MoE and dense models share the exact same recursive tool-call loop, returning real execution/parse errors to the model for genuine autoregressive self-correction.
  - **Configurable tool schema projection (`chat_template.rs`):** Preserve complete tool descriptions and parameter schemas by default; enable schema compaction strictly under `--compact-tools` or when full prompt length would exceed `max_ctx`.
  - **Model-metadata defaults:** Derive default temperature / dialect / reasoning tags from container tokenizer metadata and optional `.vrc` metadata rather than filename substrings (`"granite"`, `"olmoe"`).

---

### 2.5 Typed Observability (`EngineEvent`)

Decouple runtime/core modules from terminal formatting (`println!`/`eprintln!` with ANSI codes). Emit structured `EngineEvent` variants through an optional callback/channel sink:
- `DeviceSelected { name, vendor_id, subgroup_caps, dp4a }`
- `PipelineCompiled { name, subgroup_size, full_subgroups, regs, spills }`
- `BackendFallback { component, from, to, reason }`
- `IntegrityVerified { path, method, bytes }` / `IntegrityFailed { layer, expert, expected_crc, actual_crc }`
- `ZipfRebalanced { promoted, evicted, duration_us }`
- `KvCompacted { dropped_tokens, retained_tokens }`

CLI, DOP-TUI, HTTP server, `versorc-py`, and `versorc-audit` all render or record the exact same objective events without scraping stdout text.

---

### 2.6 Audit Suite Coherence (`versorc-audit`)

- Update legacy printed gate titles in [main.rs](../../crates/versorc-audit/src/main.rs#L484-L562) (`"Python Literal AST Sanitization"` → `"Strict JSON Tool Parsing"`, `"Heuristic Tool & Parameter Recovery"` → `"Strict Registered Tool Validation"`, `"Shell Quote Sanitization & Exit 0"` → `"Verbatim Shell Execution & Exit 0"`).
- Add a CI/audit verifier confirming that published HuggingFace model README specs match the actual `VRC6` header fields read over HTTP range requests (currently none of the 4 remote READMEs contain the literal token `VRC6`).

---

## 3. Leveraging `versorc-math` Across the Data Flow (Verified API Map)

Using proven, audited `versorc-math` primitives inside `versorc-moe` is architecturally sound whenever the problem is **algebraic, lattice-quantization, or exact-reduction math**—even though it strengthens the dependency on `versorc-math`. Below is the verified mapping against `00_versorc-math/src/lib.rs` and `crates/versorc-moe/src/core/math/`.

### 3.1 Already Integrated in `versorc-moe` Hot Paths
| Stage | `versorc-math` API | Current Call Sites |
| :--- | :--- | :--- |
| Activation rotation | `versor::DyadicWalshVersor` | `runtime/deepseek.rs` |
| Weight matvec (`3.25` / `4.25` / `2.25 bpw`) | `quantization::{CLIFFORD3_G64_PAIR_BYTES, matvec_clifford3_g64_bytes_prerotated, CLIFFORD4_DP4A_PAIR_BYTES, PreparedClifford4Input, matvec_clifford4_dp4a_prepared, E8_DP4A_PAIR_BYTES, matvec_e8_dp4a_prepared}` | `core/vrc/autonomous.rs`, `runtime/deepseek.rs`, `compiler/autonomous_compiler.rs` |
| Legacy 3-bit AVX2 matvec | `kernels::matvec_clifford_3bit_bytes_prerotated_avx2` | `core/vrc/autonomous.rs` |

### 3.2 Duplicated Modules in `versorc-moe` to Collapse onto `versorc-math`
| Duplicated File in `versorc-moe` | Equivalent in `versorc-math` | Action |
| :--- | :--- | :--- |
| `core/math/e8_lattice_decoder.rs` | `lattice::E8LatticeCodebook` (`E8_CODEBOOK_SIZE`, `E8_DIMENSION`, `E8_NUM_CENTROIDS`) | Benchmark parity, then re-export/delegate to `versorc-math` and delete duplicate table code. |
| `core/math/f16.rs` | `quantization::{f16_to_f32, f32_to_f16}` | Replace duplicate conversion helpers directly (keeping identical IEEE-754 edge-case behavior verified by unit tests). |
| `core/math/ip_rht.rs` | `versor::DyadicWalshVersor` | Keep one rotation contract so CPU, AOT compiler, and GPU shaders cannot drift on sign conventions or padding. |
| `core/math/avx2_bcsr_gemm.rs` & `jagged_cluster_pool.rs` | `sp2::{bcsr, sp2}` | Evaluate API overlap before retiring; only collapse if block alignment and zero-alloc invariants match identically. |

### 3.3 Proven `versorc-math` Capabilities Not Yet Used in `versorc-moe` Runtime
Currently these are exercised only in [audit_26_module_matrix.rs](../../crates/versorc-audit/src/audit_26_module_matrix.rs#L29-L364):

| Data-Flow Stage | `versorc-math` Module / Type | Concrete Engineering Role |
| :--- | :--- | :--- |
| **KV-Cache CPU fallback & shader parity oracle** | `quantization::{KvQ8Block64, TurboQuantBlock64, TurboQuantCacheLine64}` | Run exact CPU-side `Q8` and `TurboQuant64` encode/decode sharing the exact bit-planar layout of `kv_cache_store_{q8,turboquant}.comp` and `attention_sdpa_{q8,turboquant}.comp`. Provides both faithful CPU fallback memory footprint *and* a bit-level unit-test oracle that catches subgroup ballot truncation (such as `warp32_ballot` on `SIMD8`/`SIMD16`) immediately. |
| **Positional Encoding & Context Extension** | `versor::PlanarSpinorBank` (`from_rope`, `from_rope_yarn`) | Replace ad-hoc scalar `sin/cos` loops in CPU/reference paths (`runtime/attention.rs`, `qwen3next.rs`) with strictly $O(N)$ norm-preserving planar spinors, enabling mathematically consistent YaRN context extension across CPU and shader reference checks. |
| **Exact Reductions & Numerical Ground Truth** | `kernels::VrcQuire64` (`sum_f64_exact`, 448-bit super-accumulator) | Eliminate catastrophic cancellation in **audit and calibration reductions**: Split-K online-softmax LSE checks, long-context RMSNorm variance verification, attention drift tests across 32K–64K contexts, and `versorc-audit` parity scoring. (Keep out of the tight inner GPU decode loop where HW FP32/DP4A dominates throughput.) |
| **Arbitrary-Precision Reference Oracle** | `audit::{oracle, metrics, generators}` *(behind `versorc-math` `audit` feature)* | Enable `versorc-audit` to compare quantized kernels and shaders against `dashu-float` reference precision instead of naïve `f32`/`f64` loops that share the same rounding drift. |
| **Deterministic Fixed-Point Calibration** | `kernels::{VrcBlock64, VrcLine64}` | Evaluate for offline AOT quantization calibration / norm-drift telemetry (`VRC_META_NORM_DRIFT_WARN`, `VRC_META_SATURATED`) in `compiler/` where deterministic error flags are useful. |
| **Incremental Dense Shader Reuse** *(future, requires bump `0.2.1 -> 0.2.2`)* | `gpu::{shaders, universal}` | Single-source Slang AOT SPIR-V + PTX already covers `rmsnorm`, `rope`, `silu_mul`, and `vec_add`. Reuse incrementally for dense primitives once the Vulkan pipeline cache and subgroup contract stabilize—leaving the 50 specialized MoE/DP4A/TurboQuant kernels in GLSL until a CUDA backend is explicitly warranted. |

### 3.4 Where `versorc-math` Does NOT Belong (Strict Separation)
Do not force geometric-algebra crates into pure systems/protocol layers:
- **HTTP/SSE framing, OpenAI/Anthropic schemas, tool validation:** standard Rust + `serde_json` + `llguidance`.
- **External artifact integrity (HF LFS):** standard SHA-256 matching HuggingFace OIDs; internal container digests use the existing `blake3` crate and IEEE `crc32`.
- **GPU driver contracts (`SubgroupContractCaps`, `VkPipelineCache`, `VK_KHR_pipeline_executable_properties`):** `ash` inside `tiering/vram_ash.rs`.
- **Concurrency & cancellation:** dedicated silicon-owning actor thread + bounded channels + `AtomicBool`.

---

## 4. Recommended Implementation Order & Acceptance Criteria

| Phase | Deliverables | Objective Verification Gate |
| :--- | :--- | :--- |
| **Phase A — Integrity & Audit Coherence** | LFS `(size, sha256)` check + `.sha256` sidecar in `hub.rs`; strict `file_size == total_file_bytes` + non-overlap + in-flight `CRC32` verification during upload in `autonomous.rs`; optional BLAKE3 flag for new containers; updated `audit_22`/`audit_23` display labels. | Simulated truncated/flipped byte in temp `.vrc` triggers explicit `VrcError` before GPU upload; valid HF downloads match LFS OID; `audit_22`/`23` pass strictly. |
| **Phase B — Unified Vulkan Lifecycle & Shader Lockstep** | `VkPipelineCache` disk persistence with UUID check; `VK_KHR_pipeline_executable_properties` trace output; retire duplicate `dlopen` discovery in `core/hal/vulkan.rs`; extract `common_subgroup.glsl` + `shaders/manifest.sha256`; CI check forbidding direct `create_compute_pipelines` outside `vram_ash.rs` + headless Mesa Lavapipe parity job. | Cold vs warm startup shows pipeline cache hit; CI fails on `.comp`/`.spv` mismatch; Lavapipe passes GPU-vs-CPU parity on `f16`/`q8`/`turboquant`. |
| **Phase C — `versorc-math` Consolidation** | Replace duplicate `core/math/f16.rs`, `e8_lattice_decoder.rs`, and `ip_rht.rs` with `versorc-math` equivalents; integrate `KvQ8Block64`/`TurboQuantBlock64` as CPU parity oracle; adopt `PlanarSpinorBank` in CPU RoPE/YaRN and `VrcQuire64` in `versorc-audit` numerical checks. | Zero duplicated math tables; bit-exact `TurboQuant64` roundtrip parity (`CPU == Vulkan`); `VrcQuire64` drift check passes in `versorc-audit`. |
| **Phase D — Single Silicon Actor & `GenerationStream`** | Dedicated backend worker thread with cooperative `cancel: AtomicBool`; single `GenerationStream` emitting `ReasoningDelta`/`ContentDelta`/`ToolCallComplete`/`KvCompacted`/`Finished`; remove `.min(4096)`/`.min(512)`; enable MoE recursive tool loop in `dop_tui.rs`; structured `EngineEvent` sink replacing ANSI `println!`. | Long `<think>` streams cleanly into `reasoning_content` (OpenAI) and `thinking` (Anthropic); closing HTTP socket halts GPU decode on the next token; MoE tool recursion works identically in `dop_tui`, `chat`, `agent`, and `serve`. |
| **Phase E — Physical Intel ADL-N Closure & Optional Slang Bump** | Run `VERSORC_TRACE_PIPELINES=1` + `repro/reproduce.sh` on Hi10 Max (Intel N100); optimize register pressure in the exact reported GRF-limited shaders (or validate clean CPU AVX2 fallback); evaluate `versorc-math 0.2.2` bump for dense Slang AOT kernels. | Either `SIMD32` compiles with zero silent corruption and passes greedy `2+2=4` / `Paris.` across `f16`/`q8`/`turboquant`, or pipeline builder cleanly selects CPU AVX2 with structured `BackendFallback` event. |

---

## 5. Anti-Drift Rules to Keep the Architecture Clean
1. **One loader:** No `libc::dlopen("libvulkan.so.1")` outside `ash`.
2. **One pipeline factory:** No `create_compute_pipelines` outside `GpuDeviceContext::create_compute_pipeline_with_contract`.
3. **One decode engine:** No new autoregressive loop in any CLI/HTTP/UI frontend; consume `GenerationStream`.
4. **One math source:** No new local quantization/rotation/lattice tables in `crates/versorc-moe/src/core/math/` if they belong in `versorc-math`.
5. **Zero silent recovery:** Invalid CRCs, broken subgroup contracts, malformed JSON, unknown tool names, and context evictions must emit explicit errors or typed events—never fake repairs.
