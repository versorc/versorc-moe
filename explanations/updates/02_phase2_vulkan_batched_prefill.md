# Update 02 — Phase 2: Batched Prefill (Tiled GEMM) in Vulkan 1.3

**Date:** 2026-11-22  
**Scope:** Eliminating sequential token-by-token (`M=1`) prompt prefill on the 100% VRAM path (`VramFullModelPipeline`), replacing it with a multi-token compute graph (`MAX_PREFILL_BATCH = 32`) executed in a **single `vkQueueSubmit` per chunk** using tiled GEMM (`TILE_M = 8` tokens x `4` rows) and parallel causal SDPA attention.

---

## 1. Bottleneck Origin

In `crates/versorc-runtime/src/deepseek.rs`, both `prefill_cached_with_progress` and `prefill_at` previously looped over prompt tokens calling `forward_with_logits(t, pos, false)` one token at a time. That caused:
- `1` `vkQueueSubmit` + `wait_for_fences` per prompt token.
- Re-reading full attention weights (`W_q, W_k, W_v, W_o`) from GDDR6 **once per token** (`M=1` GEMV, strictly memory-bandwidth bound), capping prefill throughput at `41.5-93.3 tok/s` on OLMoE versus `576.7 tok/s` in Ollama (`llama.cpp`).

---

## 2. Architecture Implemented (100% Generalizable, Zero Placeholders)

### 2.1 New SPIR-V Shader: `crates/versorc-tiering/shaders/asym64_gemm_batched.comp`
- Computes `Y[B, N] = X[B, K] * W[N, K]^T` tiled across `M` (`TILE_M = 8` tokens) and `K` (`TILE_K = 8` 64-element blocks = `512` elements per iteration).
- Shared memory bounded to `~17 KiB` (`s_x[8][128]` + `s_x_sum[8][8]` + `s_fallback[4][32]`), preserving portability across NVIDIA (Wave32) and AMD RADV (Wave64) GPUs with **no upper bound on `d_model`** (requiring only Modulo-64 alignment).
- Natively supports all three engine codecs: **`VrcAsym64` (4.50 bpw)**, **`Clifford3` (4.00 bpw)**, and **`FP16` (16.0 bpw)**. Each weight block is loaded from VRAM and unpacked **once in registers**, then multiplied across up to `8` tokens in parallel.

### 2.2 Backward-Compatible Multi-Token Shader Extensions (`wg_y = B`)
All 7 companion shaders in the forward pipeline were extended to index the batch token via `gl_WorkGroupID.y` with **zero overhead when `B = 1` (decode)**:
- `rmsnorm.comp`, `qk_norm.comp`, `rope.comp` (`pos_t = pc.pos + tok_idx`), `kv_cache_store_f16.comp` (`pos_t = pc.pos + tok_idx`).
- `attention_sdpa_f16.comp` (parallel causal attention: each workgroup `(head_idx, tok_idx)` attends strictly over `0..=(pc.pos + tok_idx)`).
- `moe_router_topk.comp` (`active_experts[tok_idx * top_k + k]`), `moe_gate_up_batched.comp` (`wg_y = B * top_k`), `moe_down_batched.comp` (`wg_y = B`).
- All 9 shaders compiled with `glslangValidator --target-env vulkan1.3 -V` and validated via `spirv-val --target-env vulkan1.3`.

### 2.3 Runtime & Pipeline Wiring
- `crates/versorc-tiering/src/vram_full_model.rs`:
  - Intermediate activation scratch buffers scaled by `MAX_PREFILL_BATCH = 32` (~6 MiB extra on OLMoE, reusing static descriptor sets without re-allocation).
  - Added `gemm_batched_pipeline` and `VramFullModelPipeline::forward_prefill_chunk(&self, x_embds, start_pos, batch_size)`.
- `crates/versorc-runtime/src/deepseek.rs`:
  - Added `DeepSeekModel::try_prefill_vram_batched` wired into both `prefill_cached_with_progress` and `prefill_at`, with transparent fallback to single-token prefill when the model is not 100% VRAM resident.

---

## 3. Empirical Silicon Verification (`RTX 4050 Laptop GPU`)

Executed via `crates/versorc-audit/tests/audit_batched_prefill_parity.rs` (`cargo test --release -p versorc-audit --test audit_batched_prefill_parity -- --nocapture`), comparing sequential prefill (`M=1`) against batched prefill (`MAX_PREFILL_BATCH = 32`) on 4-layer `VRC6` containers (`d_model=1536, n_heads=24, n_kv_heads=8, head_dim=64, 16 experts top-4, n_ff=512`, 100% VRAM single-submit on RTX 4050):

| `VRC6` Container (RTX 4050, 100% VRAM) | Sequential 64-tok (`M=1`) | Batched 64-tok (`B=32`) | Peak Batched (`16/32t`) | Speedup (`64t`) | Logit Parity (`cosine` / `max_abs_diff`) | `argmax` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`VrcAsym64` (4.50 bpw)** | `66.20 ms` (`966.8 tok/s`) | **`34.07 ms` (`1,878.6 tok/s`)** | `2,422.1 tok/s` (`16t`) | **`1.94x`** | **`1.0000000`** / **`0.000000`** | Identical (`319`) |
| **`Clifford3` (4.00 bpw)** | `154.80 ms` (`413.4 tok/s`) | **`60.25 ms` (`1,062.3 tok/s`)** | `1,193.5 tok/s` (`32t`) | **`2.57x`** | **`1.0000000`** / **`0.000000`** | Identical (`290`) |

> **Transparency Note on Full Disk Models (`Granite 2.03 GB` / `OLMoE 4.00 GB`):** During this initial run, an external process occupied `3,889 MiB / 6,141 MiB` on the RTX 4050, leaving `1,908 MiB` free; consequently `test_batched_vulkan_prefill_real_disk_model_if_vram_available` skipped (`[SKIP]`) the 100% VRAM path for the `2.03 GB` file. Full-disk verification on both Granite-3.1-3B and OLMoE-1B-7B was subsequently executed and recorded in `02b_forensic_coherence_audit_and_fixes.md`.

**Phase 2 Status:** Completed and verified on physical silicon (`2 passed, 0 failed`, bit-exact parity `cosine = 1.0000000`, `1.94x` speedup on `VrcAsym64` and `2.57x` on `Clifford3`).
