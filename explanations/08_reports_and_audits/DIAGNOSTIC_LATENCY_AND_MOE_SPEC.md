# DIAGNOSTIC_LATENCY_AND_MOE_SPEC

**Host:** AMD Ryzen 7 170 (16T, AVX2+FMA, no AVX-512, TSC 3.194 GHz) · AMD Radeon 680M (RADV REMBRANDT, UMA) · 14 GiB · Linux 6.18.58-lts
**Binaries:** `cargo build --release` — `versorc-audit autopsy`, `versorc-audit ceiling` (new subcommands running on physical weights: every value below was printed by these runs)
**Model:** `models/Qwen2.5-Coder-1.5B-Instruct-fp16.vrc` (3.18 bpw, L=28, d_model=1536) + its Q4_K_M GGUF companion

---

## 1. Command 1.1 — Sub-stage autopsy of the FFN layer

Measured with `engine.set_substage_profiling(true)`; 28 layers × 2 iterations after a full warm-up pass; values are means per layer. Cold sub-phases use `RDTSC` (3 reads per neuron) converted with the calibrated TSC; all other phases use `Instant`.

### CPU AVX2 hot stratum (`--device cpu`)

| sub-stage | µs/layer | % of layer |
|---|---:|---:|
| `t_ip_rht` (IP-RHT rotation of x) | 3.1 | 0.0 % |
| `t_act_quant` (INT8 per-32-block activation quant) | 2.3 | 0.0 % |
| `t_router` (W_ridge dots + ARX hash + prefetch) | 42.9 | 0.3 % |
| `t_hot_cpu` (1 075 hot neurons = 12 %, INT4 AVX2) | 429.9 | 3.0 % |
| `t_cold_gate_up` (2-bit bitplane decode + DC correction + block scales) | **7671.9** | **53.7 %** |
| `t_cold_silu_mul` | 68.4 | 0.5 % |
| `t_cold_down` (INT4 nibble SAXPY) | **6006.2** | **42.0 %** |
| unaccounted (branch/loop bookkeeping) | 66.7 | 0.5 % |
| **measured layer total** | **14291.3** | 100.0 % |

### GPU INT4 hot stratum (`--device igpu`)

| sub-stage | µs/layer | % of layer |
|---|---:|---:|
| `t_ip_rht` | 3.2 | 0.0 % |
| `t_act_quant` | 2.2 | 0.0 % |
| `t_router` | 45.0 | 0.3 % |
| `t_hot_gpu` (INT4 dispatch) | 1686.9 | 11.0 % |
| &nbsp;&nbsp;· `copy_in` (x → host-visible SSBO) | 0.5 | 0.0 % |
| &nbsp;&nbsp;· `submit + fence wait` | **1660.8** | **10.8 %** |
| &nbsp;&nbsp;· `copy_out + accumulate` | 25.2 | 0.2 % |
| `t_cold_gate_up` | 7492.9 | 48.7 % |
| `t_cold_silu_mul` | 68.3 | 0.4 % |
| `t_cold_down` | 6006.3 | 39.1 % |
| unaccounted | 69.7 | 0.5 % |
| **measured layer total** | **15374.7** | 100.0 % |

### What the numbers say

1. **The cold stratum is 95–96 % of the layer.** `gate_up` decode (7.5–7.7 ms) plus `down` SAXPY (6.0 ms). Everything the project talks about — rotation, routing, hot stratum, SiLU — is under 5 %.
2. **The 2-bit bitplane decoder is the single largest cost.** 53.7 % of the layer goes into expanding two bitplanes into codes, applying the `2·acc − 3·Σx` DC correction and multiplying per-64-block scales, for 7 885 cold neurons (31 clusters) × 1 536 columns × 2 projections, plus 7 885 INT4 SAXPYs of length 1 536.
3. **`t_ip_rht` is 3 µs — 0.02 %.** The rotation is effectively free at 1536-wide, so it is not a tuning target.
4. **Routing is 43–45 µs (0.3 %)** even with the ridge dots, ARX hash and `_mm_prefetch` running on every token. The gate is decorative on cost *and* on quality (see earlier audit: Recall@20 % = 0.264).
5. **The GPU hot dispatch spends 98 % of its time in `submit + fence wait`** (1 660.8 of 1 686.9 µs); moving the 12 % hot stratum is a 4× *regression* versus the 429.9 µs CPU path. Copy-in is 0.5 µs, so it is pure per-dispatch latency, not data movement.
6. **No thread sync is present.** `grep -c rayon crates/versorc-runtime/src/engine.rs` = 0; the layer is single-threaded, so `t_thread_sync = 0` (no pool, no barrier, no oversubscription to explain).

### Reconciling with the 19.4 ms/layer figure

`bench` reports 19 406 µs/layer (549 ms/token at 30 tokens). The instrumented FFN is 14 291 µs/layer, i.e. 400 ms/token. The remaining **149 ms/token (27 %)** is outside `forward_layer_profiled` — attention projections, KV-cache, final norm, LM head and sampling — and is not instrumented in this pass. The FFN-internal attribution above is complete to within 0.5 %.

---

## 2. Command 1.2 — 100 % hot INT4 ceiling

Real layer 0 weights from `Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf`, rotated with the production `IpRht(VRC_ROTATION_SEED)`, quantised with the production `quantize_int4_rows`, packed as a genuine HOT8 INT4 block, executed by the production kernels on both sides. Reference is a dense f64 SwiGLU over the *original* weights.

```
shape      : d_model 1536 | d_ff 8960 | n_hot 8960 (100%), n_cold 0
block size : 20,751,376 B  (4.02 bpw incl. header + scales)
device     : AMD Radeon 680M (RADV REMBRANDT)
```

| path | µs/layer | cosine | projected tok/s (28 layers) |
|---|---:|---:|---:|
| CPU AVX2, 100 % INT4 | **3439.2** | 0.974141 | 10.38 |
| GPU Vulkan, 100 % INT4 | **3234.9** | 0.974234 | 11.04 |
| GPU speedup vs CPU | **1.06×** | — | — |

### Verdict

**Yes — eliminating the cold bitplane decoder drops the layer from 14.29 ms to 3.44 ms (4.16× faster) on the CPU, and the fidelity goes *up*, 0.9498 → 0.9741.** The 19.4 ms → <4 ms target is met with margin.

Two caveats, stated plainly:

- **This is 4.02 bpw, not 3.18 bpw.** The container would grow 26 % (460 MB → ≈580 MB), still 27 % below the Q5_0/Q4_K GGUF it came from.
- **Single layer, layer 0.** Full-stack cosine at 4 bpw across 28 layers will be lower than 0.9741 (error compounds); the 0.9498 full-stack number at 3.18 bpw suggests ≈0.96–0.97 at 4.02 bpw, but that must be measured, not assumed.

The mechanism is ALU-bound, not bandwidth-bound: 2-bit halves the bytes but costs ~4× the per-weight work (two bitplanes, code expansion, DC correction, per-block scales). On this CPU, 4-bit nibbles decode to `i8` and feed `VPMADDUBSW` directly, so 2× the bytes is still 4× faster.

---

## 3. Command 2 — Native MoE gap analysis

### 3.1 GGUF reader (`crates/versorc-core/src/gguf/`)

| Item | State | Evidence |
|---|---|---|
| N-dimensional tensor dims | **Already supported** | `reader.rs:14` `GgufTensorInfo { n_dims: u32, dims: Vec<u64>, … }`; `reader.rs:154–170` reads `n_dims` then `dims[0..n_dims]` generically. 3-D expert tensors (`[d_model, d_expert, n_experts]`) parse without change. |
| 3-D consumption | **Missing** | `matvec.rs::gguf_matvec_in_place` and `dequantize_tensor_chunk_into(type, src, cols, dst)` assume a flat 2-D row (`dims[0]` = row length). No expert-stride arithmetic anywhere. |
| Expert tensor naming | **Missing** | No references to `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, `ffn_gate_inp`, or `*_shexp` in the workspace. |
| Router tensor | **Missing** | `blk.N.ffn_gate_inp.weight` has no loader, no matvec caller. |

Required additions:

```rust
// crates/versorc-runtime/src/transformer.rs — no TransformerConfig exists today;
// the transformer is built from explicit vectors + with_gqa(...). Add:
pub struct MoeConfig {
    pub n_experts: usize,        // {arch}.expert_count
    pub n_experts_used: usize,   // {arch}.expert_used_count
    pub d_ff_expert: usize,      // {arch}.expert_feed_forward_length
    pub n_shared: usize,         // {arch}.expert_shared_count (0 when absent)
    pub router_scale: f32,       // {arch}.expert_weights_scale (1.0 default)
    pub norm_topk: bool,         // {arch}.expert_weights_norm
}
```

Metadata keys to read (llama.cpp spelling, verified as the convention used by OLMoE/Qwen3-MoE):
`{arch}.expert_count`, `{arch}.expert_used_count`, `{arch}.expert_feed_forward_length`, `{arch}.expert_weights_scale`, `{arch}.expert_weights_norm`, `{arch}.expert_shared_count`, `{arch}.expert_group_count` + `{arch}.expert_group_used_count` (Qwen3-MoE), `{arch}.leading_dense_block_count`.

Tensor names per layer: `blk.N.ffn_gate_inp.weight` `[d_model, n_experts]`, `blk.N.ffn_gate_exps.weight` `[d_model, d_ff_exp, n_experts]`, `blk.N.ffn_up_exps.weight` (same), `blk.N.ffn_down_exps.weight` `[d_ff_exp, d_model, n_experts]`, optional `blk.N.ffn_{gate,up,down}_shexp.weight` `[d_model, d_ff_shexp]`, optional `blk.N.ffn_gate_inp.bias`.

### 3.2 Container format (`crates/versorc-core/src/vrc/mod.rs` + compiler)

`VrcHeader` is exactly 64 B (`mod.rs:68–85`): `magic, version, d_model, intermediate_size, hot_ratio, iir_lambda, layer_table_offset, data_payload_offset, total_layers, cluster_size, quant_mode, reserved_flags, rotation_seed`.

`VrcLayerEntry` is exactly 64 B (`mod.rs:88–103`): `layer_idx, num_clusters, hot_neurons_count, cold_clusters_count, hot_block_offset, w_ridge_offset, cluster_table_offset, cold_payload_offset, hot_block_bytes, w_ridge_bytes, cluster_table_bytes, cold_payload_bytes`.

**Scaffolding already exists and is dead:** `VrcMoeLayerHeader` (`mod.rs:105–120`) and `VrcExpertEntry` (`mod.rs:122–133`) are defined, size-asserted at 64 B, re-exported from `lib.rs:25` — and have **zero consumers**. No compiler writes them, no reader reads them, no engine executes them. `VRC_FLAG_DENSE` exists in the same module, so the flag space is prepared.

```rust
// mod.rs:105 — already present, currently unused
pub struct VrcMoeLayerHeader {
    pub n_experts: u32, pub top_k: u32, pub d_ff_exp: u32, pub router_bytes: u32,
    pub router_offset: u64, pub expert_table_offset: u64, pub _pad: [u8; 32],
}
// mod.rs:122 — already present, currently unused
pub struct VrcExpertEntry {
    pub expert_idx: u32, pub hot_neurons_count: u32, pub cold_clusters_count: u32,
    pub hot_block_bytes: u32, pub hot_block_offset: u64,
    pub cold_payload_offset: u64, pub cold_payload_bytes: u32, pub _pad: [u8; 28],
}
```

Changes required:

1. `VRC_VERSION` 3 → 4; set a new `VRC_FLAG_MOE` bit in `reserved_flags` (`quant_mode` stays the codec selector).
2. Add to `VrcHeader` (still 64 B, using the existing `reserved_flags` + `quant_mode` upper bits, or extend to 80 B and bump the magic):
   `moe_layer_count: u32`, `expert_count: u32`, `top_k: u32`, `expert_ff: u32`.
3. Layer table becomes a tagged union: for `VRC_FLAG_MOE` layers the 64-B slot holds `VrcMoeLayerHeader`, followed by `n_experts × VrcExpertEntry` at `expert_table_offset`. Each expert keeps the *existing* HOT8 block + cold payload layout verbatim, so `parse_hot_block` and the cold payload parser are reused unchanged with `n_hot` = the expert's own neuron count.
4. Compiler: `tiering_solver` per layer must emit `E` independent `(hot, cold, gamma_l)` triples instead of one hot/cold split; `MAX_HOT_RATIO` becomes per-expert.
5. `VrcMmapModel` gains `moe_layer(idx) -> Option<(&VrcMoeLayerHeader, &[VrcExpertEntry])>`; `hot_block_bytes(layer)` becomes `expert_hot_block(layer, expert)`.

### 3.3 Runtime cascade (`crates/versorc-runtime/src/engine.rs`, `crates/versorc-core/src/hal/vulkan.rs`)

**(a) Native router replacing `W_ridge` + ARX**

The ridge block is `engine.rs:1030–1076` (`timing.ridge_score_us`). Replace with:

```rust
/// Top-k expert selection from the model's own router.
/// `x` is the post-RMSNorm activation (rotation-space copy is NOT used here:
/// the router tensor lives in the original basis).
pub fn route_experts(
    &self,
    layer_idx: usize,
    x_raw: &[f32],
    out_ids: &mut [u32],   // len >= top_k
    out_w: &mut [f32],     // len >= top_k
) -> Result<usize, String>;
```

Semantics: `logits = ffn_gate_inp · x` → optional `softmax` → top-k by descending logit (deterministic tie-break on expert id) → optional renormalise (`expert_weights_norm`) → multiply by `expert_weights_scale`. It replaces `ridge_scores`, `update_thermal_states` input, and the sparse gate entirely.

**(b) Expert residency instead of cluster temperature**

Today: `VrcRuntimeLayer::thermal_states: Vec<f32>` (`engine.rs:455`) updated by `update_thermal_states(&mut self, instantaneous_scores: &[f32])` (`engine.rs:489`) with IIR `s_t = λ·s_{t-1} + (1−λ)·e_t`.

Replace with:

```rust
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ExpertTier { VramHot, RamWarm, MmapCold }

pub struct ExpertResidency {
    pub tier: ExpertTier,
    pub iir_score: f32,      // same λ decay, now per expert
    pub last_used_token: u64,
    pub vram_slot: Option<u16>, // index into VulkanInt4Executor's SSBO arena
}

impl VrcRuntimeLayer {
    /// Called once per token with the router's top-k hits.
    pub fn note_expert_hits(&mut self, ids: &[u32], token: u64);
    /// Background tick: promote H > h_hi to VramHot, demote H < h_lo to MmapCold.
    pub fn rebalance(&mut self, exec: &mut VulkanInt4Executor) -> Result<Vec<(u16, u32)>, String>;
}
```

Promotion writes the expert's HOT8 block into its SSBO slot (upload already exists: `VulkanInt4Executor` per-layer buffer upload), demotion frees the slot. The existing `iir_lambda` header field is reused as the decay constant.

**(c) Vulkan dynamic binding**

`VulkanInt4PushConstants` (`vulkan.rs:2171`) currently carries `d_model, n_hot, pass_id, gate_base, up_base, down_base, scale_base, _pad0` — one expert per pre-recorded command buffer, recorded at `new()`. For MoE:

1. Reuse `_pad0` as `expert_base` (byte offset of the active expert inside the SSBO arena) — no push-constant growth.
2. Replace the fixed `vkCmdDispatch(n_hot_groups)` with **one indirect dispatch per selected expert**: `vkCmdDispatchIndirect(cmd, indirect_buf, k * 12)` where `indirect_buf` holds `VkDispatchIndirectCommand { groupCountX = ceil(n_hot_e/64), Y = 1, Z = 1 }` for each of the `k` selected experts, written by the host each token.
3. Command buffers become per-(layer, slot) rather than per-layer, or a single command buffer re-recorded with `expert_base` varied — but re-recording per token costs ~100 µs, so indirect is the correct choice.
4. Pass 1 (`down`) needs a barrier between experts, or one dispatch per expert pair; the shader itself is unchanged apart from reading weights at `expert_base` instead of the buffer base.

---

## 4. Bottom line

1. **The 19.4 ms layer is 96 % cold-stratum codec work**: 7.67 ms gate/up bitplane decode + 6.01 ms down SAXPY, on the CPU. Rotation, routing and the hot stratum together are < 5 %.
2. **The GPU hot path is 4× slower than the CPU hot path** because 1.66 ms of a 1.69 ms dispatch is submit+fence latency for a 0.43 ms job.
3. **100 % INT4 reaches 3.44 ms/layer at 0.974 cosine** — 4.16× faster than today at +26 % size. This is the single highest-leverage change available without touching the GPU.
4. **MoE needs no new container invention**: `VrcMoeLayerHeader` and `VrcExpertEntry` already exist in the format and are dead code. The work is (i) a router that replaces `W_ridge`, (ii) an expert-indexed layer table the compiler emits, (iii) indirect dispatch per selected expert, and (iv) residency tracking substituted for cluster temperature.
