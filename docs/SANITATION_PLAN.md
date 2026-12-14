# Comprehensive Consolidation & Sanitation Plan — `versorc-moe` + `versorc-math`

> **Guiding Principle:** Preserve in full both the systems-engineering runtime implemented in [`Cargo.toml`](../Cargo.toml) (`02_versorc-moe`: Vulkan single-submit Path A execution, `VrcAsym64` INT4, multi-stratum `PhysicalTierStore` Path B, P2P `versorc-libdis`, OpenAI/Ollama server + `llguidance`) and the geometric-algebra dimensionality-reduction architecture consolidated in `00_versorc-math` (`v0.1.2`, commit `652e0ac`, `tag: v0.1.2`: `Clifford3` / `DyadicWalshVersor`), quarantining only empirically refuted prototypes, cross-crate duplicates, and broken contracts.

---

## 0. Synchronized Baseline State (`00_versorc-math` v0.1.2 <-> `02_versorc-moe`)

- **`../00_versorc-math` completed cleanup and baseline release (`v0.1.2`, `652e0ac`, synced with `origin/main`):**
  - [`00_versorc-math/Cargo.toml`](../../00_versorc-math/Cargo.toml) targets `version = "0.1.2"`, `rust-version = "1.87"`, `default = []`, and removed the `std` feature (retaining `serde`, `vulkan`, `python`).
  - `src/kernels/clifford_3bit_avx2.rs` provides UB-free unaligned slice reads (`Clifford3BitCacheLine64::slice_from_bytes` + `matvec_rows_unaligned_bytes_avx2`) and reusable `matvec_clifford_3bit_with_scratch_avx2`.
  - Deprecated `shaders/hot_stratum_e8.{comp,spv}` were retired in `00_versorc-math`, and CI validates `rustfmt`, `clippy -D warnings`, `spirv-val`, feature matrices, and PyO3/NumPy tests.
- **Dependency alignment identified in `02_versorc-moe`:**
  - [`Cargo.toml`](../Cargo.toml#L29) previously requested `versorc-math = { path = "../00_versorc-math", version = "0.1.1", default-features = false, features = ["std"] }`, which needed alignment to `0.1.2+` without the removed `std` feature.

---

## 1. Objective Classification Matrix (5 Buckets)

No module is deleted or quarantined merely for appearing disconnected from a single local benchmark. Classification separates active **`src/` production references** from **`tests/`, experimental `bin/`, and `versorc-audit`**, cross-checked against [`crates/versorc-core/src/archive_legacy/mod.rs`](../crates/versorc-core/src/archive_legacy/mod.rs) and [`explanations/README.md`](../explanations/README.md#L102-L123).

### Bucket A — Active Production Core (Retain and Harden)
- **Autonomous `.vrc` v6 container & dynamic scales (Ch. 12):** [`crates/versorc-core/src/vrc/autonomous.rs`](../crates/versorc-core/src/vrc/autonomous.rs), [`crates/versorc-compiler/src/autonomous_compiler.rs`](../crates/versorc-compiler/src/autonomous_compiler.rs).
- **MoE Path A engine (100% VRAM single-submit Vulkan + FP16 KV):** [`crates/versorc-tiering/src/vram_full_model.rs`](../crates/versorc-tiering/src/vram_full_model.rs), [`vram_fused_moe.rs`](../crates/versorc-tiering/src/vram_fused_moe.rs), [`vram_kv_cache.rs`](../crates/versorc-tiering/src/vram_kv_cache.rs), [`vulkan_dense.rs`](../crates/versorc-tiering/src/vulkan_dense.rs), [`crates/versorc-runtime/src/deepseek.rs`](../crates/versorc-runtime/src/deepseek.rs).
- **GGUF mmap reader & `VrcAsym64` INT4 quantization:** [`crates/versorc-core/src/gguf/mod.rs`](../crates/versorc-core/src/gguf/mod.rs), [`crates/versorc-core/src/hal/simd.rs`](../crates/versorc-core/src/hal/simd.rs), [`crates/versorc-core/src/hal/vulkan.rs`](../crates/versorc-core/src/hal/vulkan.rs).
- **CLI, OpenAI/Ollama Server, Tokenizer, Sampler & Grammar (`llguidance`):** [`crates/versorc-cli/src/lib.rs`](../crates/versorc-cli/src/lib.rs), [`serve.rs`](../crates/versorc-cli/src/serve.rs), [`agent.rs`](../crates/versorc-cli/src/agent.rs), [`chat.rs`](../crates/versorc-cli/src/chat.rs), [`dop_tui.rs`](../crates/versorc-cli/src/dop_tui.rs), [`resolver.rs`](../crates/versorc-cli/src/resolver.rs), [`hardware_telemetry.rs`](../crates/versorc-cli/src/hardware_telemetry.rs), [`model_meta.rs`](../crates/versorc-cli/src/model_meta.rs), [`crates/versorc-runtime/src/lib.rs`](../crates/versorc-runtime/src/lib.rs).

### Bucket B — Essential Multi-Backend Axes (PRESERVE)
These modules implement hardware capabilities beyond single-GPU OLMoE runs:
- **Path B Out-of-Core > VRAM (DeepSeek-MoE 16B / Qwen3-Next 46 GB):** [`crates/versorc-tiering/src/store.rs`](../crates/versorc-tiering/src/store.rs) (`PhysicalTierStore`, `IoUringNvmeDirectReader`), [`tri_attractor.rs`](../crates/versorc-tiering/src/tri_attractor.rs), [`cooling.rs`](../crates/versorc-tiering/src/cooling.rs), [`budget_policy.rs`](../crates/versorc-tiering/src/budget_policy.rs), [`thread_gov.rs`](../crates/versorc-tiering/src/thread_gov.rs), [`crates/versorc-runtime/src/qwen3next.rs`](../crates/versorc-runtime/src/qwen3next.rs), [`expert_placement.rs`](../crates/versorc-runtime/src/expert_placement.rs), [`expert_tier.rs`](../crates/versorc-runtime/src/expert_tier.rs).
- **Hybrid SSM / Gated DeltaNet & GQA Attention:** [`crates/versorc-runtime/src/mamba.rs`](../crates/versorc-runtime/src/mamba.rs), [`architecture.rs`](../crates/versorc-runtime/src/architecture.rs), [`attention.rs`](../crates/versorc-runtime/src/attention.rs), [`kv_cache.rs`](../crates/versorc-runtime/src/kv_cache.rs).
- **Heterogeneous Multi-GPU & UMA Zero-Copy Topology:** [`crates/versorc-tiering/src/vram_ash.rs`](../crates/versorc-tiering/src/vram_ash.rs) (`DualGpuVulkanContext`, `UmaExternalHostArena`).
- **Distributed P2P Layer (`versorc-libdis`):** [`crates/versorc-runtime/src/moe_distributed.rs`](../crates/versorc-runtime/src/moe_distributed.rs), [`crates/versorc-cli/src/bin/versorc-moe-worker.rs`](../crates/versorc-cli/src/bin/versorc-moe-worker.rs), [`crates/versorc-tiering/src/lib.rs`](../crates/versorc-tiering/src/lib.rs) (`arena`, `slot_pool`, `id`).
- **Dense INT4 v4 Engine & C / Python Interop:** [`crates/versorc-runtime/src/transformer.rs`](../crates/versorc-runtime/src/transformer.rs), [`engine.rs`](../crates/versorc-runtime/src/engine.rs), [`crates/versorc-bridge-ffi/src/lib.rs`](../crates/versorc-bridge-ffi/src/lib.rs), [`crates/versorc-py/src/lib.rs`](../crates/versorc-py/src/lib.rs).

### Bucket C — Geometric Algebra Strategic Core (`00_versorc-math` + `Clifford3`) (PRESERVE & WIRE)
- **Core primitives:** `DyadicWalshVersor` ($O(N \log N)$ FWHT additions/subtractions, $R^T R = I$), `Clifford3BitCacheLine64` (Lloyd-Max 3-bit centroids, `4.00 bpw` vs `4.50 bpw` = `-11.11%` footprint), and AVX2/Vulkan `Clifford3` kernels.
- **Integration checklist in `02_versorc-moe`:**
  1. Remove stale `features = ["std"]` dependency on `versorc-math`.
  2. Support `Clifford3` in `dense_ffn()` and `shared_experts()` inside [`crates/versorc-runtime/src/deepseek.rs`](../crates/versorc-runtime/src/deepseek.rs#L1606-L1693).
  3. Reuse preconstructed `DyadicWalshVersor` instances at model load rather than allocating per layer/expert.
  4. Replace `assert_eq!(cols % 128, 0)` in [`autonomous_compiler.rs`](../crates/versorc-compiler/src/autonomous_compiler.rs#L43) with typed `Result` errors or Modulo-64-compatible zero-padding, storing rotation seeds explicitly in `.vrc` v6 headers.
  5. Measure perplexity / KL / Top-K fidelity vs `Asym64` and `FP16` on identical prompts.
  6. Wire Vulkan SPIR-V FWHT + GEMV/GEMM/MoE `Clifford3` shaders in `crates/versorc-tiering`.

### Bucket D — Cross-Crate Duplication (Consolidate in Phase 3)
Outside `versorc-sys` and `versorc-audit`, production only imports **`ThermalHardwareGovernor`** and **`ExecutionTarget`** (`versorc-cli/src/lib.rs`, `dop_tui.rs`). Overlapping legacy `versorc-sys` modules duplicated `versorc-core` and `versorc-tiering`:
- `gguf_mmap_reader.rs` <-> `versorc-core/src/gguf/reader.rs`
- `vmm_elastic.rs` <-> `versorc-core/src/vmm/vmm_elastic.rs`
- `jagged_cluster_pool.rs` <-> `versorc-core/src/math/jagged_cluster_pool.rs`
- `neuron_residence_table.rs` <-> `versorc-core/src/shm/neuron_residence_table.rs`
- `direct_io_streamer.rs` <-> `versorc-core/src/vmm/direct_io.rs`
- `memory_hierarchy_profiler.rs` <-> `versorc-core/src/profiler/hardware_profiler.rs` / `versorc-tiering/src/cooling.rs`

### Bucket E — Refuted / Unwired Prototypes (Quarantine to Legacy in Phase 3)
- Empirically refuted / `deprecated`: [`crates/versorc-core/src/archive_legacy/clifford.rs`](../crates/versorc-core/src/archive_legacy/clifford.rs) (`DualRotor2Bit` `0.7936`, `Polar1Bit`, `Ternary1_58Bit`), [`quant.rs`](../crates/versorc-core/src/quant.rs#L49), [`ridge.rs`](../crates/versorc-compiler/src/ridge.rs), `access_collapse.rs`, deprecated cold shaders `hot_stratum_e8.{comp,spv}`, and prototype modules/binaries moved to `archive_legacy/versorc-sys/`.
- Conditional / auxiliary building blocks kept only after caller audit: `AnalyticRidgeSolver::fit`, `core/math/{avx2_bcsr_gemm, jagged_cluster_pool, lsh_router, e8_lattice_decoder, lut_gemm_avx2, ip_rht}`, and `tiering/{tick, quota, compiler_router, cache_topo, vram_dense_layer}`.

---

## 2. Five-Phase Execution Plan

### Phase 1 — Baseline, `versorc-math v0.1.2` Alignment & Repo Hygiene (COMPLETED)
- [x] Removed stray workspace member `random-number-generator` and kept runtime `.jsonl` logs ignored via [`.gitignore`](../.gitignore#L52-L54).
- [x] Aligned `Cargo.toml` and `Cargo.lock` with `versorc-math` `v0.1.2+` (no `std` feature).
- [x] Aligned [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) and [`scripts/publish_crates.sh`](../scripts/publish_crates.sh) with `rustfmt`, `clippy -D warnings`, `spirv-val --target-env vulkan1.3`, C-ABI checks, and `--locked` packaging.

### Phase 2 — Repair Broken Contracts (Compilation, FFI, CLI, Defaults, Server & `Clifford3`) (COMPLETED)
- [x] Switched default features in [`crates/versorc-runtime/Cargo.toml`](../crates/versorc-runtime/Cargo.toml#L19) to `default = []`.
- [x] Declared `VERSORC_SHM_FALLBACK` in [`tools/versorc_client.h`](../tools/versorc_client.h#L18-L20); restored `crate-type = ["cdylib", "staticlib", "rlib"]` in [`crates/versorc-bridge-ffi/Cargo.toml`](../crates/versorc-bridge-ffi/Cargo.toml#L14-L15).
- [x] Cleaned CLI/compiler defaults (`--hot-ratio 1.0`, separated v4 vs `--autonomous` v6 flags, serialized `arch`, `norm_topk_prob`, `Clifford3`, and `versor_seed` in `.vrc` v6 headers).
- [x] Hardened `serve.rs`: enabled `llguidance` on `tool_choice == "auto"`, disabled implicit mutations by default (opt-in via `--allow-implicit-tool-mutations`), real ISO-8601 timestamps (`model_meta.rs`).
- [x] Wired `Clifford3` across `deepseek.rs`, `autonomous_compiler.rs`, `versorc-py`, shell launch scripts, and `versorc-moe-worker.rs`.

### Phase 3 — Legacy Quarantine & Cross-Crate Deduplication (COMPLETED)
- [x] Quarantined Bucket E artifacts under [`RETIRED`](../crates/versorc-core/src/archive_legacy/mod.rs) and removed global `#![allow(deprecated)]` suppressions.
- [x] Consolidated `versorc-sys` down to the thermal/hardware governor crate (`default = []`, `moe = []`) compatible with `--all-features` and [`packaging/PKGBUILD`](../packaging/PKGBUILD).

### Phase 4 — Honest Test Suite (Zero Silent `SKIP`s) (COMPLETED)
- [x] Replaced silent `[SKIP]` early returns in weight-dependent integration tests with explicit `#[ignore = "requires local weights: <model>"]`, keeping deterministic unit/synthetic checks green in standard `cargo test`.
- [x] Added verification coverage for `cc -fsyntax-only tools/versorc_client.h`, dynamic `cdylib` loading in `versorc-bridge-ffi`, `versorc-py`, `tool_choice: "auto"` + `llguidance`, Path B out-of-core execution, `versorc-libdis` P2P transport, and `FP16`/`Asym64`/`Clifford3` parity.

### Phase 5 — Documentation Synchronization & `Clifford3` GPU Kernels (COMPLETED)
- [x] Synchronized [`README.md`](../README.md), [`CITATION.cff`](../CITATION.cff), [`.zenodo.json`](../.zenodo.json), [`explanations/README.md`](../explanations/README.md), [`packaging/PKGBUILD`](../packaging/PKGBUILD), and [`services/versorc.service`](../services/versorc.service).
- [x] Implemented and verified Vulkan 1.3 SPIR-V `Clifford3` shaders (`dyadic_fwht.comp`, `asym64_gemv_multirow.comp`, `asym64_gemm_batched.comp`, `moe_gate_up_batched.comp`, `moe_down_batched.comp`).

---

## 3. Acceptance Gates ("100% Operational")

1. **Git Hygiene & Portability:** Clean `git status` and reproducible CI from a fresh checkout.
2. **Zero Warnings, Formatting & Clippy Across Feature Matrices:** `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `RUSTFLAGS="-D warnings" cargo check --workspace --all-targets`, plus `spirv-val`.
3. **Publishable Packaging:** Clean `./scripts/publish_crates.sh check`.
4. **C-ABI / FFI / Python Contracts:** Clean `cc -fsyntax-only -x c tools/versorc_client.h`, loadable `versorc-bridge-ffi` `cdylib`, and clean `versorc-py` smoke test.
5. **Deterministic Test Suite:** Clean `cargo test --workspace --release` without silent skips.
6. **Hardware End-to-End Validation:** Clean `discover`, `compile` -> `inspect` -> `bench`/`serve` runs across Dense v4, MoE Path A GPU, MoE Path B Out-of-Core, P2P `versorc-moe-worker`, and `Clifford3`.
7. **Packaging & Service Units:** Consistency across `packaging/PKGBUILD` and [`services/versorc.service`](../services/versorc.service).
