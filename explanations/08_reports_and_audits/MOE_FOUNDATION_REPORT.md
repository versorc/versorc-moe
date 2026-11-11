# Legacy Purge & MoE Foundation — Report

**Date:** 2026-10-29 · **Build:** `cargo build --release --workspace` → **0 errors, 0 warnings**
**Suite:** `cargo test --workspace` → **184 passed, 0 failed, 6 ignored, exit 0** (was 174; +10 new assertions)
**Dense runtime unchanged:** 3 410.98 µs/layer · 10.5 tok/s · `generate()` still returns `return a + b`

---

## 1. Status

| Task | Delivered | Evidence |
|---|---|---|
| 1. Purge & archive | **Done** — `access_collapse` moved to `core/archive_legacy/`, engine reference feature-gated, archived path still compiles | 0 warnings default; `--features experimental_collapse` builds clean |
| 2. GGUF MoE metadata + 3D tensors | **Done** — `TransformerConfig` parses 6 MoE keys; `expert_shape` / `expert_tensors` / `is_expert_tensor` added | 5 tests, incl. real-GGUF negative case |
| 3. Expert residency types | **Done** — `ExpertTier`, `ExpertMetadata`, `ExpertRegistry` with LRU + budget policy | 4 tests |
| 4. Verification | **Done** — 184 passed, 0 failed; registry test; dense regression check | below |

---

## 2. Task 1 — purge and archival

| item | before | after |
|---|---|---|
| `access_collapse.rs` | `crates/versorc-runtime/src/` | `crates/versorc-core/src/archive_legacy/` (moved, tests travel with it) |
| engine import | `use crate::access_collapse::{collapse_sparse_reads, MemoryBurstRange};` | `#[cfg(feature = "experimental_collapse")] use versorc_core::archive_legacy::access_collapse::{...};` |
| cold-stratum prefetch block | always compiled | wrapped in `#[cfg(feature = "experimental_collapse")] { ... }` |
| `prefetch_cache_line_hint{,_nta}` | used only by that block | gated on the same feature |
| runtime `lib.rs` | `pub mod access_collapse;` + 2 re-exports | removed |
| archive registry | 5 rows | **7 rows**, incl. coalescer and async bridge, each with re-enable path and the measurement that retired it |

The dense path is now free of un-gated references: `engine.rs` mentions the archived module exactly twice, both inside the feature gate. The archived code remains compilable and tested on demand — verified with `cargo build -p versorc-runtime --features experimental_collapse` (0 errors, 0 warnings) — so the lineage is preserved rather than deleted.

Three warnings surfaced during the move and were fixed rather than suppressed: a duplicated `let budget`, and the two now-unused prefetch helpers, all resolved by moving them under the feature gate.

## 3. Task 2 — GGUF MoE topology

### 3.1 `TransformerConfig` (`crates/versorc-runtime/src/transformer.rs`)

```rust
pub struct TransformerConfig {
    pub d_model, n_layers, d_ff,
    pub n_experts,        // {arch}.expert_count
    pub expert_used,      // {arch}.expert_used_count   (top-k)
    pub expert_shared,    // {arch}.expert_shared_count
    pub d_ff_expert,      // {arch}.expert_feed_forward_length
}
TransformerConfig::from_gguf(&reader) -> Self   // absent keys fall back to dense defaults
cfg.is_moe()                                    // n_experts > 0
cfg.expert_bytes(bits_per_weight)               // gate+up+down bank size
```

No `TransformerConfig` existed before this change — the transformer was assembled from loose metadata at load time. This is the struct the directive asked for, and it is what a MoE loader will read.

### 3.2 3-D expert tensors (`crates/versorc-core/src/gguf/`)

```rust
reader.expert_shape("blk.N.ffn_gate_exps.weight") -> Option<(d_model, d_expert, n_experts)>
reader.expert_tensors() -> Vec<(name, shape)>        // sorted, banks only
gguf::is_expert_tensor(name) -> bool                 // "*_exps.weight"
```

The reader already parsed `n_dims`/`dims[]` generically, so no parsing change was needed — what was missing was a typed accessor that distinguishes a 2-D dense projection from a stacked expert bank, and it now does so structurally (`dims.len() >= 3`) instead of by name guessing.

Router tensors (`ffn_gate_inp.weight`) and shared experts (`*_shexp.weight`) are deliberately **not** classified as expert banks: they are per-layer, not per-expert.

### 3.3 Tests

| test | assertion |
|---|---|
| `expert_tensor_names_are_recognised` | `_exps` names match; `ffn_gate`, `ffn_gate_inp`, `token_embd` do not |
| `three_dimensional_dims_map_to_expert_shape` | `[1536, 2048, 64]` → shape and per-expert byte count at 4-bit |
| `dense_container_reports_no_expert_tensors` | against the **real** Qwen2.5-1.5B GGUF: empty bank list, `None` for a bank name |
| `dense_gguf_reports_zero_experts` | real GGUF → `d_model 1536, d_ff 8960, L 28`, `n_experts 0`, `is_moe() == false` |
| `expert_bytes_scales_with_bit_width` | 4-bit and 2-bit bank sizes for a 2048-wide expert |

## 4. Task 3 — expert residency

`crates/versorc-runtime/src/expert_tier.rs`:

```rust
pub enum ExpertTier { VramHot, RamWarm, MmapCold }
pub struct ExpertMetadata { expert_id, tier, size_bytes, last_used_token }
pub struct ExpertRegistry { /* n_experts, per-expert size, VRAM budget */ }
ExpertRegistry::note_hit(id, token) -> Result<Vec<usize>, String>   // evicted ids
ExpertRegistry::evict_idle(token, max_idle) -> Vec<usize>
ExpertRegistry::tier_of / count / resident_bytes
```

Policy: a hit promotes to `VramHot` if the budget allows, evicting the coldest *resident* expert first (never the one being promoted); when the budget cannot fit a single expert the expert stays `RamWarm` rather than thrashing. Demotion is a tier change, never a drop — `tier_of` always answers.

Four tests pin the behaviour: budget-respecting promotion with exactly one eviction, free repeat hits, idle demotion with full addressability afterwards, and an out-of-range id returning `Err`.

## 5. Task 4 — verification

| check | result |
|---|---|
| `cargo build --release --workspace` | **0 errors, 0 warnings** |
| `cargo build -p versorc-runtime --features experimental_collapse` | 0 errors, 0 warnings (archived path intact) |
| `cargo test --workspace` | **184 passed, 0 failed, 6 ignored, exit 0** |
| registry test (`archive_legacy::tests::archived_modules_are_catalogued`) | both archived subsystems present as **module + registry row**, coalescer still callable from its new home |
| dense regression, GPU | 3 410.98 µs/layer, 10.5 tok/s (`bench --device igpu`) |
| dense regression, Python | `VrcEngine.generate("def add(a, b):")` → `"\n    return a + b\n\ndef subtract(a, b"` |

## 6. Limits, stated plainly

1. **No MoE model on this host.** Every MoE test runs against the real dense GGUF and asserts *absence* plus the dims→shape arithmetic. End-to-end expert loading is **NOT_RUN** — there is no `*.gguf` with `ffn_*_exps.weight` here, and fabricating one would violate the zero-mock rule.
2. **The residency registry is not wired to the executor.** No expert is currently uploaded to a Vulkan SSBO slot by `ExpertRegistry`; that needs the indirect-dispatch path described in `DIAGNOSTIC_LATENCY_AND_MOE_SPEC.md` §3.3.
3. **`TransformerConfig` is not yet consumed** by the loader — it reads the same metadata the loader reads, in one typed place, ready for the MoE branch.
4. **`Experimental_collapse` prefetch remains cold-only.** With `n_cold = 0` in the shipped container the branch is unreachable either way.

## 7. Files changed

| file | change |
|---|---|
| `crates/versorc-runtime/src/access_collapse.rs` | **moved out** |
| `crates/versorc-core/src/archive_legacy/access_collapse.rs` | arrived, tests intact |
| `crates/versorc-core/src/archive_legacy/mod.rs` | `pub mod access_collapse`, 7 registry rows, new catalogue test |
| `crates/versorc-runtime/src/engine.rs` | gated import, gated prefetch block, gated prefetch helpers |
| `crates/versorc-runtime/src/lib.rs` | module + re-exports removed; `expert_tier` added |
| `crates/versorc-runtime/src/expert_tier.rs` | **new** — tiers, metadata, LRU registry, 4 tests |
| `crates/versorc-runtime/src/transformer.rs` | `TransformerConfig` + `from_gguf` + 2 tests |
| `crates/versorc-core/src/gguf/reader.rs` | `expert_shape`, `expert_tensors` + 3 tests |
| `crates/versorc-core/src/gguf/mod.rs` | `is_expert_tensor` |
| `crates/versorc-runtime/Cargo.toml` | `experimental_collapse` feature |
| `crates/versorc-audit/tests/audit_suite_integration_tests.rs` | imports the coalescer from its archive home |

## 8. Next step

The MoE foundation is typed but inert: nothing calls `TransformerConfig::is_moe()`, and no expert ever reaches VRAM. The next step that makes it real is the router — `route_experts(layer, x, top_k) -> [(expert_id, weight)]` from `ffn_gate_inp` — followed by `vkCmdDispatchIndirect` per selected expert, at which point `ExpertRegistry::note_hit` becomes the promotion policy rather than a tested library.
