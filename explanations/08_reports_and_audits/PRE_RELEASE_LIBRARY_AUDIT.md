# Pre-Release Library Cleanliness, Dependency & Deprecation Audit

**Date:** 2026-12-29  
**Baseline Commit:** `8e2964b` (`main`)  
**Workspace Version:** `0.1.1` (all workspace manifests)  
**Upstream Dependency Status:** `Cargo.toml` pins `versorc-math = "0.2.1"`. Latest version published on crates.io as of this audit is `0.2.2` (`0.2.5` is not yet published).

This audit classifies every major subsystem, feature flag, legacy artifact, and cross-workspace caller in `versorc-moe` prior to publishing the next release. **No functions or modules are deleted here**; items are classified so low-value or superseded code can be deprecated gradually without breaking canonical callers.

---

## 1. Publishability & Packaging Verification

Only one crate in the workspace is publishable:

| Crate | Version | `publish` | Role |
| :--- | :---: | :---: | :--- |
| `crates/versorc-moe` | `0.1.1` | **true** | Publishable Rust library + `versorc-moe` CLI binary |
| `crates/versorc-py` | `0.1.1` | `false` | PyO3 `abi3` wheel (`versorc-moe` on PyPI via `maturin`) |
| `crates/versorc-bridge-ffi` | `0.1.1` | `false` | C-ABI `cdylib` (`tools/versorc_client.h`) |
| `crates/versorc-audit` | `0.1.1` | `false` | Internal audit & benchmarking binary |

Empirical `cargo package --locked -p versorc-moe` verification:
- Packaged **`258` files** (`4.6 MiB` uncompressed, **`1.1 MiB`** compressed — well below the `10 MiB` crates.io limit).
- Packaged contents: `138` files under `shaders/` (`manifest.sha256`, `common_subgroup.glsl`, `63` `.comp`, `73` `.spv`), `100` files under `src/`, `15` integration test files under `tests/`, `README.md`, `Cargo.toml`, `Cargo.toml.orig`, `Cargo.lock`, `.cargo_vcs_info.json`.
- Clean compilation check of the unpacked archive passed (`Finished 'dev' profile ... in 19.60s`).
- **Minor packaging observation:** `LICENSE` lives at the repository root and is not bundled inside the `.crate` tarball (SPDX `license = "Apache-2.0"` is present in `crates/versorc-moe/Cargo.toml`). Consider adding a crate-level `LICENSE` copy or `license-file` only if explicitly desired for offline tarball compliance.
- **Shader lockstep:** `63` `.comp` sources and `73` `.spv` binaries; `0` `.comp` lack `.spv`; the `10` `.spv` without standalone `.comp` (`clifford4_fp32_*` ×6 and `e8_fp32_*` ×4) are preprocessor-defined variants actively loaded via `include_bytes!` in `src/tiering/vram_full_model.rs` and `src/tiering/igpu_cold_moe.rs`, and all `73` `.spv` files are referenced and hashed in `shaders/manifest.sha256`.

### `crates/versorc-moe/src` Size Breakdown (`76,831` lines total)

| Directory | Files | Lines |
| :--- | :---: | :---: |
| `src/runtime/` | `18` | `19,577` |
| `src/tiering/` | `20` | `18,844` |
| `src/core/` | `40` | `16,856` |
| Top-level `src/*.rs` (incl. `serve.rs`: `5,968`, `dop_tui.rs`: `3,343`, `lib.rs`: `1,829`) | `11` | `16,989` |
| `src/compiler/` | `5` | `3,257` |
| `src/sys/` | `5` | `1,302` |
| `src/bin/versorc-moe.rs` | `1` | `6` |

---

## 2. External & Internal Canonical Callers

Before marking any module for deprecation, callers were checked across the workspace and sibling repositories:

- **External sibling repositories:**
  - `00_versorc-math`: `0` references to `versorc-moe`.
  - `03_versorc-libdis`: conceptual docstring and wire namespace (`0x0200`) references only; no Cargo dependency.
  - `01_versorc-ai`: `0` matches in `*.toml`/`*.rs`/`*.py` referencing `versorc-moe`.
- **Workspace consumers that MUST remain stable:**
  - `crates/versorc-py/src/lib.rs`: `core::hal::simd::SimdKernelDispatcher::detect`, `core::hal::vulkan::VulkanMemoryHostImporter::{is_vulkan_driver_available, enumerate_devices}`, `hub::{CURATED_MODELS, handle_run, is_curated_alias, resolve_or_pull_model}`, `runtime::{DeviceTarget, sampler::SamplingParams, tokenizer::{Utf8StreamDecoder, VersorCTokenizer}, transformer::TransformerConfig}`, `serve::*`.
  - `crates/versorc-bridge-ffi/src/lib.rs`: `runtime::VrcRuntimeEngine`, and (in unit tests) `core::vrc::{codec_fixture_layer_payload, VrcFileWriter, VrcHeader, VRC_MAGIC, VRC_VERSION}`.

---

## 3. Four-Tier Classification Matrix

### Tier 1 — Canonical Core (Keep & Actively Maintain)

- `src/hub.rs` (`1,095` L), `src/resolver.rs` (`366` L), `src/model_meta.rs` (`310` L), `src/harness.rs` (`611` L), `src/hardware_telemetry.rs` (`737` L), `src/lib.rs` (`1,829` L), `src/bin/versorc-moe.rs` (`6` L).
- `src/serve.rs` (`5,968` L), `src/agent.rs` (`1,090` L), `src/chat.rs` (`355` L), `src/chat_template.rs` (`1,285` L), `src/dop_tui.rs` (`3,343` L).
  - Note: `#[allow(dead_code)]` on `OpenAIChatRequest`, `OpenAICompletionRequest`, `OllamaRequest`, `AnthropicMessagesRequest`, and `AnthropicToolDef` only silences unused optional request fields; all four request structs are actively deserialized in HTTP handlers (`serve.rs:3200-3286`).
- `src/compiler/autonomous_compiler.rs` (`1,217` L), `src/compiler/ridge.rs` (`259` L), `src/compiler/tiering_solver.rs` (`475` L, including opt-in `#[cfg(feature = "math_v025")]` hook).
- `src/core/hal/vulkan.rs` (`ash`-only loader, single `VkPipelineCache`, zero raw `dlopen`), `src/core/hal/simd.rs`, `src/core/vrc/` (`.vrc v6` autonomous container + BLAKE3 prefix + CRC32), `src/tiering/*` (multi-tier VRAM / iGPU UMA+GTT / DDR5 / `io_uring` NVMe).
- `src/runtime/{deepseek,qwen3next,events,stream,sampler,tokenizer,transformer,architecture,engine}.rs`.
- `src/sys/*`.

### Tier 2 — Legacy Compatibility (Keep Alive, Do Not Break Callers Yet)

| Component | Lines | Current Callers | Status / Reason to Keep |
| :--- | :---: | :--- | :--- |
| `src/compiler/vrc_compiler.rs` | `1,285` | `versorc-audit/src/audit_04_puf_resonance.rs` | Legacy `.vrc v0` compiler (superseded by `autonomous_compiler.rs` for `.vrc v6`). Uses `quantize_2bit_rows` under `#[allow(deprecated)]` (`vrc_compiler.rs:1070-1073`), `arx_hash`, and `balanced_cluster_partitioner`. |
| `src/core/vrc/mod.rs:965` (`codec_fixture_layer_payload`) | — | `versorc-bridge-ffi/src/lib.rs:357` (tests) | Already `#[doc(hidden)]` and `#[allow(deprecated)]`; explicitly documented as a container/codec fixture only. |
| `src/runtime/mamba.rs` | `372` | `runtime/{architecture,transformer}.rs`, `versorc-audit/tests/audit_suite_integration_tests.rs` | Wired into hybrid SSM operator enum, though current shipped `.vrc v6` models are MoE attention models. Keep until SSM scope is formally decided. |
| `src/runtime/moe_distributed.rs` | `347` | `runtime/{deepseek,qwen3next,mod}.rs`, `serve.rs`, `versorc-audit/tests/audit_moe_distributed_cluster.rs` | Actively supplies `ExpertShardMap`, `MAX_TOP_K`, and `ParallelDistributedMoEDispatcher` local dispatch. Remote P2P TCP/SHM transport returns the standalone-build error string (`moe_distributed.rs:20`). Keep local shard interface; do not market remote P2P as bundled. |
| `src/core/math/e8_lattice_decoder.rs` | `279` | `runtime/engine.rs`, `jagged_cluster_pool.rs`, `lut_gemm_avx2.rs`, `archive_legacy/mod.rs`, `versorc-audit` | Thin wrapper delegating to `versorc-math`. Retain until `versorc-audit` imports `versorc-math` directly. |
| `src/core/math/ip_rht.rs` | `255` | `runtime/engine.rs`, `core/vrc/mod.rs`, `compiler/vrc_compiler.rs`, `versorc-audit` | Thin wrapper delegating to `versorc-math`. Retain while `engine.rs` and `vrc/mod.rs` depend on it. |
| `src/core/math/lut_gemm_avx2.rs` | `312` | `core/hal/simd.rs:143`, `core/math/jagged_cluster_pool.rs:8` | Provides `maddness_lut_gemm_block_avx2_intrinsic` for `SimdKernelDispatcher`. Keep the intrinsic or move it into `core/hal/simd.rs` before retiring the module. |
| `src/core/hal/vulkan.rs:616,1476` (`#[allow(dead_code)]`) | — | Retained Vulkan `desc_sets` / `layer_sets` handles | Keep if descriptor lifetime must stay alive with `desc_pool`, or document lifetime ownership explicitly. |

### Tier 3 — Deprecation Candidates (Mark Gradually, Retire After Caller Migration)

| Component | Lines | Evidence / Callers | Recommended Action |
| :--- | :---: | :--- | :--- |
| `src/core/quant.rs:48` (`TwoBitRows`) | — | Already `#[deprecated(note = "MOCK / RESEARCH ARTIFACT - INACTIVE")]`. Empirical note: 2-bit bitplane loop consumed `96%` of layer time on Zen 4 SIMD. Silenced via `#[allow(deprecated)]` in `quant.rs`, `vrc/mod.rs:965`, `vrc_compiler.rs:1070-1072`, and `versorc-audit/src/crucible/kernels.rs:25,108,180,375`. | Migrate `vrc_compiler.rs` and `codec_fixture_layer_payload` away from `TwoBitRows` / `quantize_2bit_rows`; keep only in archived audit comparisons or remove in `v0.3.0`. |
| `src/serve.rs:148-260` (`compact_tool_schema`, `schema_to_flat_args`, `tool_priority_rank`, `build_tool_preamble`) | `113` | Four private `#[allow(dead_code)]` helpers left over from plain-text tool schema injection before `minijinja` + `chat_template` migration. | Remove in the next cleanup PR once confirmed no tests rely on `build_tool_preamble`. |
| `src/core/math/jagged_cluster_pool.rs` & `src/core/math/avx2_bcsr_gemm.rs` | `952` + `136` | Only reference each other and `core/math/mod.rs` re-exports (`0` runtime/compiler/audit callers). | Add `#[deprecated]` on `core/math/mod.rs` re-exports in the next minor release; evaluate moving to `versorc-audit` or removing in a major bump. |
| `src/core/vmm/vmm_elastic.rs` | `251` | Only referenced by `core/vmm/mod.rs` and its own unit tests. | Verify whether future dynamic arena work needs it; otherwise deprecate its re-export. |
| `src/core/hal/transport.rs` & `src/core/shm/neuron_residence_table.rs` | `230` + `440` | `hal::transport` has `0` runtime callers outside `core/hal/mod.rs` re-export; doc header states RDMA/TCP cluster transports are design references only. `neuron_residence_table.rs` is only used by `transport.rs` and `core/shm/mod.rs`. | Freeze behind a deprecation note unless the standalone single-node build gains an external cluster transport consumer. |
| `src/core/arx_hash.rs` (`FrequencyModulatedPuf`) | `559` | Only used by legacy `compiler/vrc_compiler.rs` and `versorc-audit` (`audit_04`, `crucible`, `audit_friction_simd`, `crucible_pareto_test`); unused in `.vrc v6`. | Move behind `#[deprecated]` or relocate into `versorc-audit` once `vrc_compiler.rs` is retired. |
| `src/core/graph/balanced_cluster_partitioner.rs` | `278` | Only used by legacy `compiler/vrc_compiler.rs` and `core/graph/mod.rs`. | Deprecate alongside `vrc_compiler.rs`. |
| `src/core/archive_legacy/` (`mod.rs`, `access_collapse.rs`, `clifford.rs`, `nco_router.rs`) | `800` | Referenced only by `versorc-audit` and `experimental_collapse`. `mod.rs:56-97` still contains `6` stale pre-consolidation crate paths (`versorc-runtime`, `crates/versorc-core/src/...`, `versorc-compiler`). | Update stale doc strings first; keep in-tree only if reproducible audit claims require them, otherwise relocate out of the published `.crate` (e.g., to `versorc-audit` or a separate archive branch). |
| Cargo features `experimental_sparsity` & `experimental_collapse` | — | Default `OFF`; only referenced in `core/archive_legacy/mod.rs` and `runtime/engine.rs` (`Recall@20% = 0.264` vs `0.20` chance documented inline at `engine.rs:1006`). | Document as deprecated experimental research flags in `Cargo.toml` comments and remove after `v0.2.x` if unused. |

### Tier 4 — Non-Member Directories & Root Repository Artifacts (Not in `.crate`, Review for Repo Hygiene)

| Path | Size / Status | Notes |
| :--- | :--- | :--- |
| `crates/versorc-arx-hash/src/bin/` | Empty, untracked | Leftover directory from pre-consolidation workspace split; safe to `rmdir`. |
| `crates/versorc-compiler/src/bin/` | Empty, untracked | Leftover directory from pre-consolidation workspace split; safe to `rmdir`. |
| `archive_legacy/versorc-sys/` | `380K`, **git-tracked** (`43` `.rs` files) | Historical pre-consolidation prototypes (`cuda_*`, `poincare_*`, etc.). Keep only if desired for provenance; otherwise move to a git tag and drop from `main`. |
| `Modelfile.olmoe`, `run_benchmark_harness.sh`, `run_chat.sh`, `run_serve.sh`, `run_terminal_session.sh`, `run_tui.sh` | Git-tracked at root | Review whether superseded by `versorc-moe run <alias> [--tui|--serve|--hermes]`. |
| `assets/` (`4` PNGs) & `literature/` (`README.md`) | `2.0M` + `12K`, git-tracked | Documentation assets; unaffected by `.crate` packaging. |
| `target-moe/` | `3.8G`, local build dir | Local build artifact directory (not tracked). |
| `backups/` | `4.0M`, local zip | Pre-sanitation zip snapshot (not tracked). |
| `build/` | `4.0K`, empty | Empty local directory (not tracked). |

---

## 4. Phased Release & Migration Sequence

1. **Wait for upstream `versorc-math 0.2.5` on crates.io** (currently `0.2.2`). Do **not** add `../00_versorc-math` path dependencies (`ci.yml` and `release.yml` both reject them).
2. **Bump `versorc-math` dependency** in root `Cargo.toml` from `"0.2.1"` to `"0.2.5"` and promote/enable `math_v025` as verified.
3. **Apply optional Tier 3 deprecation markers** (non-breaking `#[deprecated]` notes + stale doc path fixes in `core/archive_legacy/mod.rs`; remove dead private helpers in `serve.rs:148-260`).
4. **Bump publishable versions cleanly** in `crates/versorc-moe/Cargo.toml`, `crates/versorc-py/Cargo.toml`, and `crates/versorc-py/pyproject.toml` (and keep `versorc-audit`/`versorc-bridge-ffi` aligned).
5. **Verify `ci.yml` is green**, then push a matching `vX.Y.Z` tag. `.github/workflows/release.yml` automatically enforces manifest path hygiene, tag-version match, `./scripts/verify_shaders.sh`, `cargo test --locked -p versorc-moe --lib --release`, `cargo package --locked -p versorc-moe` (archived into the GitHub Release with `SHA256SUMS.txt`), `manylinux abi3` wheel build, PyPI Trusted Publishing, and crates.io OIDC / `CRATES_IO_TOKEN` publishing.
