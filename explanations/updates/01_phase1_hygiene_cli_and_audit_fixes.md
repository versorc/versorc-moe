# Update 01 — Phase 1: CLI Hygiene, Real Device Telemetry & Audit 20 Strictness

**Date:** 2026-11-22  
**Scope:** Remediation of immediate CLI and audit defects identified during competitive benchmarking, plus creation of the auditable changelog in `explanations/updates/`.

---

## 1. Initial Baseline Diagnosis

During comparative benchmarking against Ollama `0.40.17` (`llama.cpp` runner) on local hardware (`RTX 4050 6 GB` + `AMD Radeon 680M` + `14 GiB RAM`), three concrete hygiene and diagnostic accuracy defects were identified:

1. **Positional argument ignored in `versorc-moe inspect`:** Invoking `versorc-moe inspect <path.vrc>` without `-m`/`--model` dropped the positional argument and fell back to the default model (`olmoe-1b-7b-0924-instruct-q4_k_m.vrc`).
2. **Misleading `ExecutionTarget` label under `-d auto` in `bench` and `profile`:** In `crates/versorc-cli/src/lib.rs`, passing `-d auto` on dense v4 containers when the runtime selected the integrated GPU (`AMD Radeon 680M`) erroneously printed `NVIDIA-dGPU` by assuming any Vulkan executor not explicitly tagged `igpu` was an NVIDIA discrete GPU.
3. **Permissive substring matching in Audit 20 Tool-Calling fidelity test:** In `crates/versorc-audit/src/audit_20_competitive_viability.rs`, `out_str.contains("get_current_weather")` accepted hallucinated tool names such as `"get_current_weather_in_san_francisco"` and copied that boolean directly into `argument_keys_valid` without inspecting JSON argument keys.

---

## 2. Changes Implemented

### 2.1 `crates/versorc-cli/src/lib.rs`
- Added `resolve_execution_target(engine: &VrcRuntimeEngine, requested: DeviceTarget) -> ExecutionTarget` to infer the execution target by inspecting the actual active Vulkan device name (`engine.active_gpu_name()`), removing the hard-coded assumption toward `NvidiaDgpu`.
- Wired `resolve_execution_target` into both `handle_bench` and `handle_profile` for `"auto"` mode.
- Updated `handle_inspect` to accept a non-flag positional path argument when `-m`/`--model` is omitted.

### 2.2 `crates/versorc-audit/src/audit_20_competitive_viability.rs`
- Replaced substring matching in Stage 9 (Tool Calling Fidelity) with strict JSON parsing (`serde_json::Value`), validating:
  - **Exact** match of `"name"` (or `"function.name"`) against `"get_current_weather"`.
  - Real validation of expected argument keys (`"location"` or `"city"`) inside `"arguments"` (handling both JSON objects and serialized JSON strings).

### 2.3 Documentation
- Created `explanations/updates/` with master index `README.md` and linked it from `explanations/README.md`.

---

## 3. Empirical Verification

Executed commands and observed outputs (`exit 0`):

1. **Release compilation:**
   - `cargo build --release -p versorc-cli --bin versorc-moe` -> **OK**.
   - `cargo test --release -p versorc-audit --no-run` -> **OK** (clean build of the full audit battery, including `audit_20_competitive_viability`).
2. **Positional `inspect` check:**
   - `./target/release/versorc-moe inspect models/granite-3.1-3b-a800m-instruct-autonomous.vrc`
   - Outcome: opened `models/granite-3.1-3b-a800m-instruct-autonomous.vrc` (`VRC6`, `VrcAsym64`, `2025.48 MB`, `Layers=32, d_model=1536, 40 routed experts top-8`) instead of falling back to the default model.
3. **Real `-d auto` telemetry check:**
   - `./target/release/versorc-moe bench -m models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc -t 5 -d auto`
   - Observed output:
     - `[Vulkan] Bound INT4 compute executor on AMD Radeon 680M (RADV REMBRANDT)`
     - `[OK] Engine loaded: L=28, d_model=1536. Benchmarking 5 tokens on AMD-iGPU (Radeon 680M UMA)...`
     - `* Execution Target: AMD-iGPU (Radeon 680M UMA)`
     - `* Latency per Layer: 15735.98 µs | Throughput: 2.3 tokens/sec` *(confirming the dense v4 throughput gap remains outside the MoE-focused roadmap).*

**Phase 1 Status:** Completed and verified in source and release binary.
