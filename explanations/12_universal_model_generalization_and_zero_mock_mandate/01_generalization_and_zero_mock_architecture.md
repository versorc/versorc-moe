# Chapter 12: Universal Model Generalization, Dynamic Hyperparameter Extraction & Zero-Mock Engineering Mandate

## Executive Summary & Architectural Directive

VersorC is fundamentally engineered as a **generalizable, high-performance post-tensor inference engine**. A core principle of the library is:

> **Do it right once, make it universally generalizable, and mathematically rigorous.**
> Hardcoding model-specific dimension checks (such as `d_model == 1024 || d_model == 2048`), hardcoding scaling factors to `1.0`, hardcoding static token budgets, or employing simulated fallback mocks violates the physical integrity of the runtime. Every model loaded—whether OLMoE, Granite MoE, DeepSeek-MoE, or Qwen3-Next—must have its geometry, scaling hyperparameters, and execution pathways dynamically resolved from verified physical weights and container metadata.

This chapter formalizes the architectural mandates, container enhancements, and runtime execution guarantees established to ensure universal model generalization without bespoke per-model patches.

---

## 1. The Anti-Pattern: Pitfalls of Hardcoded Heuristics

During earlier iterations, several subtle architectural bottlenecks arose when onboarding non-standard MoE geometries (e.g. IBM Granite 3.1 MoE: $d_{model} = 1536$, $d_{ff\_exp} = 512$, $K=8$ of $E=40$):

1. **Hardcoded Power-of-Two Dimension Gates:**
   Early hardware routing pipelines gated GPU VRAM allocation with checks such as:
   ```rust
   // ANTI-PATTERN: Prevents non-standard models from utilizing discrete GPU / VRAM
   if (cfg.d_model == 1024 || cfg.d_model == 2048) && (cfg.d_ff_exp == 1024 || cfg.d_ff_exp == 2048) { ... }
   ```
   This silently forced Granite ($1536$ / $512$) into single-threaded, row-by-row CPU dequantization, dropping throughput from 60+ tok/s to ~10 tok/s.
2. **Omission of Architecture-Specific Scaling Factors:**
   Unlike vanilla LLaMA or OLMoE (which use unit scaling factors and standard $1/\sqrt{d_k}$ attention scaling), Granite 3.1 specifies four non-standard scaling constants in its GGUF metadata:
   - `embedding_scale = 12.0` (Standard: 1.0)
   - `residual_scale = 0.22` (Standard: 1.0)
   - `attention.scale = 0.015625` ($1/d_{head} = 1/64$; Standard: $1/\sqrt{64} = 0.125$)
   - `logit_scale = 6.0` (Standard: 1.0)
   - `norm_topk_prob = true`
   When serializing into standalone `.vrc v6` containers, these scales were omitted and hardcoded to `1.0` at runtime, causing severe numerical dispersion and corrupted token outputs ("Soft-又...").
3. **Hardcoded Context Budget Mismatches:**
   A static context budget (e.g., `max_safe_budget = 4096`) combined with an unconfigured default server KV-cache (e.g., `2048`) caused long agent conversations to crash abruptly with:
   `Prompt position 2048 exceeds max context 2048`.
4. **Interleaved Multi-Tenant Cache Stomping:**
   When an external benchmark or monitoring probe polled the server endpoint concurrently with an active agent session (e.g., Hermes), the single-session Radix prefix cache was repeatedly truncated, forcing a full 500-token prefill on every turn and dropping effective wall-clock generation throughput from 11 tok/s down to 1.8 tok/s.

---

## 2. The Universal Generalization Mandates

To ensure that any current or future model operates at full silicon speed with zero manual code modifications, the engine adheres to four immutable mandates:

### Mandate A: Zero Hardcoded Model Dimensions (Modulo-64 Silicon Rule)
All SIMD vectorization routines (AVX2 `VrcAsym64`, AVX2 `Clifford3Bit`, Vulkan compute SPIR-V workgroups) operate on 64-weight micro-blocks. Consequently:
- **Rule:** Any model dimension where $d_{model} \pmod{64} = 0$ and $d_{ff\_exp} \pmod{64} = 0$ is a first-class citizen and must be dispatched to the hardware-accelerated VRAM and fused GPU compute paths.
- **Implementation:** Dimension gates are strictly generalized:
  ```rust
  if cfg.d_model % 64 == 0 && cfg.d_ff_exp % 64 == 0 {
      // Qualifies for VramHotExpertArena, Fused MoE, and Vulkan compute pipelines
  }
  ```

### Mandate B: 100% Dynamic Hyperparameter Extraction & VRC6 Serialization
The `.vrc v6` Autonomous Container format embeds all model scaling factors directly into Section 0 (`VrcAutonomousHeader`), preserving cache-line alignment without breaking backward compatibility:

```rust
#[repr(C, align(64))]
pub struct VrcAutonomousHeader {
    // Cache Line 0 (64 bytes): Identity, Blake3, and Section Offsets
    pub magic: [u8; 4],
    pub version: u32,
    pub flags: u32,
    pub vocab_size: u32,
    pub tokenizer_offset: u64,
    pub global_tensors_offset: u64,
    pub layer_table_offset: u64,
    pub moe_strata_offset: u64,
    pub total_file_bytes: u64,
    pub header_blake3_prefix: u64,

    // Cache Line 1 (64 bytes): Geometry & Dynamic Scales
    pub d_model: u32,
    pub n_layers: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub ffn_hidden_dim: u32,
    pub moe_expert_dim: u32,
    pub n_experts: u32,
    pub n_experts_active: u32,
    pub n_shared_experts: u32,
    pub rope_freq_base: f32,
    pub rms_norm_eps: f32,
    // Dynamic scaling multipliers (formerly 16 bytes of padding)
    pub embedding_scale: f32,         // Granite: 12.0, Default: 1.0
    pub residual_scale: f32,          // Granite: 0.22, Default: 1.0
    pub attention_scale: f32,         // Granite: 0.015625, <=0 means 1/sqrt(head_dim)
    pub logit_scale: f32,             // Granite: 6.0, Default: 1.0
}
```

*Backward Compatibility Guarantee:* For existing OLMoE and DeepSeek containers compiled with zeroed padding (`0.0f32`), the header accessors gracefully interpret values $\le 0.0$ as their respective standard mathematical defaults ($1.0$, $1.0$, $1/\sqrt{d_k}$, $1.0$).

### Mandate C: Dynamic Context Window Budgeting
The prompt token pruner (`prune_messages_to_budget`) must never rely on static model name checks. Instead, it queries the backend's physical capacity:
$$\text{Max Safe Budget} = \max\left(512, \text{max\_ctx} - \text{max\_gen}\right)$$
This mathematically guarantees that incoming prompt sequences cannot overflow the allocated KV-cache during prefill.

### Mandate D: Codec-Aware Accelerator Dispatch (Clifford3 vs Asym64)
Hardware accelerators (such as the Vulkan SPIR-V fused MoE compute pipeline) are tightly coupled to the underlying memory encoding (e.g. Asym64 INT4 with dual min/delta scales). When an autonomous container uses geometric quantization such as **Clifford 3-Bit** (`VRC_TENSOR_FORMAT_CLIFFORD3` / `VRC_EXPERT_FORMAT_CLIFFORD3`):
- The runtime MUST NOT upload Clifford3 blocks into a compute shader configured exclusively for Asym64.
- The engine dynamically inspects the container codec flags. If Clifford3 is active, the engine dispatches execution to the specialized AVX2 prerotated Clifford3 kernel (`versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2`), avoiding numerical corruption and guaranteeing clean mathematical convergence.

### Mandate E: Zero Mock Data & Zero Superficial Fallbacks
In compliance with the project's global engineering rules (`<RULE[user_global]>`):
- Fictitious mock weights (e.g. constant `0.02f32`) and synthetic stubs that fake inference are strictly prohibited.
- If a tensor, companion weight, or metadata hyperparameter is missing or invalid, the engine aborts immediately with a clear diagnostic explanation rather than masking the error.
- All functional claims must be empirically verified via automated silicon tests (`cargo test --release`).

### Mandate F: Universal Agent Tool Call Recovery & Zero Hardcoded Key Matching
When small or quantized language models interact with agent harnesses (like Hermes, AutoGen, Claude-Code), models exhibit subtle parameter naming variations and tool hallucinations:
- **Universal Key Aliasing:** The server parser MUST NEVER assume a single exact key name (e.g. only `"path"`). It dynamically handles all canonical variants:
  - File path keys: `path`, `file_path`, `filePath`, `filepath`, `file`, `filename`, `fileName`, `target`, `dest`, `output_file`, `output_path`, `outfile`.
  - Content keys: `content`, `code`, `text`, `body`, `data`, `script`, `source`, `payload`.
  - Shell command keys: `command`, `cmd`, `shell`, `exec`, `bash_command`.
- **Structural Intent Inference:** If a model hallucinates a domain verb as a function name (e.g. `calculate_zodiac`, `generate_script`, `parse_smiles`), the engine inspects the argument signature:
  - `has_path && has_content` $\rightarrow$ automatically normalized and mapped to canonical `write_file(path, content)`.
  - `has_path && !has_content` $\rightarrow$ automatically normalized and mapped to canonical `read_file(path)`.
  - `has_command` or shell syntax $\rightarrow$ automatically mapped to canonical `terminal(command)`.
  - `has_content && !has_path` $\rightarrow$ automatically mapped to `execute_code` or `write_file(script_N.py, content)`.
- **Prose Preamble Decoupling:** Even if the model generates conversational text before outputting the JSON tool call, the server strips introductory conversational prose and delivers the structured `tool_calls` delta with `finish_reason: "tool_calls"`, ensuring client agents immediately execute the tool without human stalls.
- **Continuous Stream Keepalives:** During prolonged prefill or decode buffering, SSE heartbeat chunks are dispatched every 1000ms to guarantee zero stream watchdog timeouts across all connected agent clients.

---

## 3. Empirical Verification Matrix

The generalized architecture has been validated on physical silicon across multiple architectures:

| Model | Architecture | $d_{model}$ | $d_{ff\_exp}$ | Scaling Factors | Silicon Target | Verified Status |
|---|---|---|---|---|---|---|
| **OLMoE-1B-7B** | MoE (64E, top-8) | 2048 | 1024 | Standard (1.0, 1.0, default, 1.0) | RTX 4050 (100% VRAM Single-Submit) | **PASSED** (11/11 tests, 66.8 tok/s) |
| **Granite-3.1-3B-A800M** | MoE (40E, top-8) | 1536 | 512 | Custom (12.0, 0.22, 0.015625, 6.0) | RTX 4050 Fused VRAM + CPU AVX2 | **PASSED** (Coherence test, fluent Spanish) |
| **Granite-3.1-3B-A800M (Clifford3)** | Clifford 3-bit MoE | 1536 | 512 | Custom (12.0, 0.22, 0.015625, 6.0) | AVX2 SIMD Prerotated Kernel | **PASSED** (1.49 ms/expert, 1.18x vs Asym64) |
| **DeepSeek-MoE 16B** | MoE (64E + 2 Shared) | 2048 | 1408 | Standard (norm_topk=false) | Multi-Strata (VRAM/DRAM/ZRAM/NVMe) | **PASSED** (P2P Libdis & Topology) |
