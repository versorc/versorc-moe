# Phase 5: v0.2 Workspace Consolidation & Module Pruning Roadmap (Working Document)

> **Status:** Phase 2 Single-Crate Consolidation (`4 → 1`) **COMPLETED & VERIFIED** on branch `refactor/consolidate-v0.2` (`main` remains untouched at `bedb4f6`, `v0.1.0` preserved at `backup/v0.1.0-tag` / `993b19e`).
> **Purpose:** Consolidate the multi-crate workspace into a single clean publishable crate **`versorc-moe`** on `crates.io` (consuming `versorc-math` externally), prune superseded research prototypes, and keep `versorc-audit`, `versorc-py` (PyPI `versorc-moe`), and `versorc-bridge-ffi` as non-published satellites (`publish = false`).

---

## 1. Safety & Rollback Anchors

| Reference | Commit / Target | Purpose |
| :--- | :--- | :--- |
| `backup/v0.1.0-tag` | `993b19e` | Exact snapshot of published `v0.1.0` GitHub Release & Zenodo DOI (`10.5281/zenodo.25263134`) |
| `main` | `bedb4f6` | Public `main` branch with Zenodo DOI badge, `versorc-math = "0.2.1"` from `crates.io`, and PyPI `abi3-py39` release workflow |
| `refactor/consolidate-v0.2` | `85f777c`+ | Active consolidation branch (Phase 1 verified green) |

To roll back to `main` at any time:
```bash
git checkout main
```

---

## 2. Phase 1 — Completed & Verified (`8 → 4` Publishable Crates)

Completed in commit `85f777c` (`35 files changed, 81 insertions(+), 1981 deletions(-)`):

| Previous Crate | Disposition | New Location | Notes |
| :--- | :--- | :--- | :--- |
| `versorc-arx-hash` | Folded & removed | `crates/versorc-core/src/arx_hash.rs` (`versorc_core::arx_hash`) | Legacy `v4` compiler dependency only; candidate for removal if `v4` path is retired |
| `versorc-sys` | Folded & removed | `crates/versorc-cli/src/sys/` (`versorc_cli::sys`) | Removed superseded standalone binaries (`src/main.rs`, `versorc_monitor.rs`) and dropped external `sysinfo` dependency |
| `versorc-compiler` | Folded & removed | `crates/versorc-cli/src/compiler/` (`versorc_cli::compiler`) | Embedded AOT `.gguf → .vrc v6` compiler directly inside `versorc-moe` |
| `versorc-bridge-ffi` | Decoupled (`publish = false`) | `crates/versorc-bridge-ffi/` | Removed 1-line version string dependency from `versorc-cli`; C-ABI library remains intact and tested via `c_abi_dlopen` |

### Verified Phase 1 CI Results (`85f777c` + Dead-Code Pruning Pass)
- `cargo clippy --locked --workspace --all-targets -- -D warnings` (default & `--features moe`): **0 warnings**
- `cargo test --locked --workspace --lib --release` (default & `--features moe`): **0 failures** across all 7 remaining workspace members
- `c_abi_dlopen` (`--release -- --ignored`): **PASS** (`1 passed, 0 failed`)
- `crates/versorc-py/tests/test_py_smoke.py` (`VersorCMoePySmokeTest`): **4/4 OK**
- Binaries verified: `./target/release/versorc-moe version` (`versorc-moe v0.1.0`) and `./target/release/versorc-audit --help`

### Additional Safe Pruning Completed on `refactor/consolidate-v0.2`
- Removed retired `crates/versorc-core/src/math/lsh_router.rs` (`397 LOC`, 0 active callers) and its re-exports in `crates/versorc-core/src/{lib.rs,math/mod.rs}`.
- Removed legacy scratch benchmark targets `crates/versorc-core/src/bin/{jagged_sliced_gemm_benchmark,lut_gemm_benchmark}.rs` and `crates/versorc-core/benches/lut_gemm_bench.rs` (`~754 LOC` removed).
- Updated stale provenance comments in `crates/versorc-audit/src/crucible/mod.rs`.

---

## 3. Phase 2 — Module Pruning Inventory (Before Final `4 → 1` Fold)

### 3.1 Candidates to Prune or Migrate to `versorc-math` inside `crates/versorc-core/src/` (43 files)

| Module | LOC | Status in Verified `v6` MoE Production Path | Phase 2 Action |
| :--- | ---: | :--- | :--- |
| `archive_legacy/*` (4 files) | 800 | Superseded research prototypes (`DualRotor`, `access_collapse`, `nco_router`) | Move out of active crate (or delete once audited) |
| `arx_hash.rs` | 559 | Used only by legacy `v4` compiler (`vrc_compiler.rs`) & `audit_04` | Retire with legacy `v4` dense path or keep internal |
| `bin/jagged_sliced_gemm_benchmark.rs`, `bin/lut_gemm_benchmark.rs` | 357 | Legacy scratch micro-benchmarks | Remove before `crates.io` publish |
| `math/e8_lattice_decoder.rs` | 375 | Superseded 1 KiB E8 LUT (`cos = 0.694`, replaced by `versorc-math` `E8-DP4A`) | Remove after migrating remaining legacy tests |
| `math/jagged_cluster_pool.rs` | 952 | Legacy BCSR cluster prototype (unused in `v6` MoE) | Retire or gate behind `archive_legacy` |
| `math/lsh_router.rs` | 397 | Retired angular LSH router (unused in `v6` MoE) | Remove |
| `math/lut_gemm_avx2.rs`, `math/avx2_bcsr_gemm.rs` | 448 | Legacy MADDNESS / BCSR AVX2 prototypes | Remove if `v4` dense path is retired |
| `math/activations.rs`, `math/f16.rs`, `math/ip_rht.rs` | 576 | General mathematical primitives | Evaluate migrating reusable primitives into `versorc-math` (`0.2.2+`) |
| `graph/*` (4 files) | 547 | Used only by legacy `v4` clustering (`vrc_compiler.rs`) | Retire with `v4` or keep internal |
| `hal/vulkan.rs` (`VulkanHotStratumExecutor`) | 3,585 | Keep device probe & Vulkan capability helpers; check overlap with `versorc-tiering/src/vram_ash.rs` | Consolidate duplicate raw-Vulkan setup into `ash`-based `vram_ash.rs` |

### 3.2 Core Production Modules to Retain in Final Single-Crate `versorc-moe`

- **From `versorc-core`:** `gguf/*`, `vrc/autonomous.rs`, `vrc/mod.rs`, `quant.rs`, `hal/{dynlib,simd,transport,vulkan}.rs`, `vmm/*`, `shm/neuron_residence_table.rs`, `profiler/hardware_profiler.rs`
- **From `versorc-tiering` (20 files + `shaders/*.spv`):** `vram_full_model.rs`, `vram_ash.rs`, `vram_fused_moe.rs`, `vram_kv_cache.rs`, `vram_dense_layer.rs`, `vulkan_dense.rs`, `tri_attractor.rs`, `igpu_cold_moe.rs`, `store.rs`, `arena.rs`, `budget_policy.rs`, `cooling.rs`, `id.rs`, `quota.rs`, `slot_pool.rs`, `thread_gov.rs`, `tick.rs`, `cache_topo.rs`, `compiler_router.rs`
- **From `versorc-runtime` (16 files):** `deepseek.rs`, `tokenizer.rs`, `sampler.rs`, `grammar.rs`, `expert_placement.rs`, `expert_tier.rs`, `architecture.rs`, `kv_cache.rs`, `attention.rs`, `transformer.rs`, `moe.rs`, `moe_distributed.rs`, `engine.rs`, `qwen3next.rs`, `mamba.rs` *(evaluate gating `qwen3next.rs` / `mamba.rs` behind an optional feature if unused by shipped `.vrc v6` models)*
- **From `versorc-cli` (`versorc-moe`):** `lib.rs`, `serve.rs`, `chat.rs`, `chat_template.rs`, `dop_tui.rs`, `hub.rs`, `harness.rs`, `resolver.rs`, `model_meta.rs`, `hardware_telemetry.rs`, `agent.rs`, `compiler/*`, `sys/*`

---

## 4. Phase 2 Execution Sequence (`4 → 1` Publishable Crate)

Execute strictly in small, independently tested commits on `refactor/consolidate-v0.2`:

1. **Step 2.1 — Prune unused research code in `versorc-core`:**
   - Remove confirmed dead/superseded files (`bin/*.rs`, `archive_legacy/*`, `math/lsh_router.rs`, `math/e8_lattice_decoder.rs`) and update corresponding audit/unit tests.
   - Gate: `cargo clippy --locked --workspace --all-targets -- -D warnings` + `cargo test --locked --workspace --lib --release`.
2. **Step 2.2 — Fold `versorc-core`, `versorc-tiering`, and `versorc-runtime` into `crates/versorc-moe/`:**
   - Layout target:
     ```text
     crates/versorc-moe/
     ├── Cargo.toml            # Single publishable crate (`name = "versorc-moe"`, `version = "0.2.0"`)
     ├── shaders/              # Unified SPIR-V shaders (~1.8 MB total, well under crates.io 10 MiB limit)
     └── src/
         ├── lib.rs            # Re-exports core, tiering, runtime, compiler, sys, serve, cli
         ├── bin/versorc-moe.rs
         ├── core/
         ├── tiering/
         ├── runtime/
         ├── compiler/
         ├── sys/
         └── ...
     ```
   - Update `include_bytes!("../shaders/...")` paths inside `src/tiering/*.rs` → `include_bytes!("../../shaders/...")` (verify `spirv-val` path loop in `.github/workflows/ci.yml`).
   - Update `crates/versorc-py/Cargo.toml`, `crates/versorc-bridge-ffi/Cargo.toml`, and `crates/versorc-audit/Cargo.toml` to depend solely on `versorc-moe = { path = "../versorc-moe" }`.
3. **Step 2.3 — Full Regression & Silicon Verification:**
   - Full CI matrix: hygiene, `spirv-val`, `cc -fsyntax-only`, `clippy --locked` (default + `moe`), `cargo test --locked --workspace --lib --release`, `c_abi_dlopen`, `test_py_smoke.py`.
   - Live silicon verification on `granite-3b --hermes` (`65,536` ctx `TurboQuant64`, `harness verify 5/5`) and `qwen3-30b --hermes` (`65,536` ctx, multi-turn KV prefix cache + tool calls).
   - `cargo publish --dry-run -p versorc-moe` (verify single tarball size < 10 MiB and standalone compilation from `crates.io` `versorc-math`).
4. **Step 2.4 — Merge & Publish `v0.2.0`:**
   - Merge `refactor/consolidate-v0.2` → `main` once GitHub Actions CI passes green.
   - Publish **single crate** `versorc-moe 0.2.0` to `crates.io` (`cargo publish -p versorc-moe`).
   - Tag `v0.2.0` (`git tag -a v0.2.0 ... && git push origin v0.2.0`) to automatically publish:
     - GitHub Release (`versorc-moe-v0.2.0-linux-x86_64.tar.gz` + `abi3-py39` wheel)
     - **PyPI `versorc-moe 0.2.0`** via Trusted Publishing (already registered as pending project on `pypi.org`)
     - **Zenodo v0.2.0** under the existing Concept DOI
   - Add live **`crates.io`** and **`PyPI`** badges to root `README.md`.


---

## 5. Phase 2 Step 2.2 Verification Log (**PASSED on `refactor/consolidate-v0.2`**)

- **Single publishable crate:** `crates/versorc-moe/` (`name = "versorc-moe"`, `version = "0.2.0"`, 73 unified SPIR-V shaders in `crates/versorc-moe/shaders/`, `cargo package --no-verify` = **`1.1 MiB` compressed / `4.6 MiB` uncompressed**, 258 files).
- **Non-published workspace satellites (`publish = false`):** `versorc-audit`, `versorc-py`, `versorc-bridge-ffi`.
- **`spirv-val --target-env vulkan1.3`:** `73/73` shaders PASS.
- **`cargo clippy --locked --workspace --all-targets -- -D warnings` (default & `--features moe`):** `0` warnings.
- **`cargo test --locked --workspace --lib --release`:** `191 passed` (`versorc-moe`), `5 passed` (`versorc-audit`), `5 passed` (`versorc-bridge-ffi`), `0 failed`.
- **`c_abi_dlopen` (`--release -- --ignored`):** `1 passed, 0 failed`.
- **`crates/versorc-py/tests/test_py_smoke.py`:** `4/4 OK`.
- **PyO3 build hygiene:** Removed `"rlib"` from `crates/versorc-py/Cargo.toml` (`crate-type = ["cdylib"]`) to eliminate `libversorc_moe.rlib` filename collision warnings.

### Remaining Before Merging & Tagging `v0.2.0`
1. Optional further pruning of legacy `archive_legacy/*` and `e8_lattice_decoder.rs` (currently retained because `audit_01`, `audit_09`, `audit_acs_l1_microkernel`, and `crucible` still reference them).
2. Live silicon smoke on `granite-3b --hermes` and `qwen3-30b --hermes`, then merge `refactor/consolidate-v0.2` -> `main`, `cargo publish -p versorc-moe`, and `git tag v0.2.0`.
