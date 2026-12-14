# VersorC AI — v0.1.1 Post-Audit Remediation & Vulkan INT4 Dispatch

**Status:** 5 of 7 remediation tasks landed · Vulkan INT4 pipeline builds and reaches the GPU, dispatch blocked at `vkQueueSubmit`
**Test suite:** `cargo test --workspace` → **165 passed, 0 failed, 4 ignored, exit 0**
**Tree:** uncommitted working-tree changes
**Host:** AMD Ryzen 7 170 (16T, AVX2 + FMA, **no AVX-512**), Radeon 680M iGPU (RADV REMBRANDT, Vulkan 1.3), 14 GiB RAM, Linux 6.18.58-lts
**Toolchain:** rustc 1.98.1 · glslc + spirv-val + spirv-dis available · **no Vulkan validation layers installed**

---

## 1. Executive summary

| Area | Outcome |
|---|---|
| Dynamic sparsity gating (Task 1) | Implemented, measured — **acceptance FAILED** (cosine 0.866 at the mildest threshold vs 0.92 required) |
| Vulkan INT4 dispatch (Task B) | Shader + SPIR-V + pipeline **landed and validated**; `vkQueueSubmit` faults → **blocked** |
| OpenAI tool calling (Task 4) | **Done** (schema injection, `tool_calls` extraction, streaming + non-streaming, structured 500s) |
| `process::exit` removal (Task 5) | **Done** (serve returns `Result`, exits only at the dispatch root) |
| Crate rename (Task 6) | **Done** (`versorc-puf` → `versorc-arx-hash`) |
| Audit Stage 4 hardening (Task 7) | **Done** (3 prompts × 128 tokens, entropy/drift/repetition/structure) |
| Vulkan FP16 dispatch (Task 2 of v0.1.1) | **Diagnosed**: premise stale, real blocker was a missing INT4 shader — now written |
| 3-bit precision floor (Task 3 of v0.1.1) | **Not done** — needs a new cold codec; plan below |

---

## 2. What was measured, not assumed

Every number in this report came from executing the shipped binaries. Where a figure is a hypothesis, it says so.

| Metric | Value | Source |
|---|---|---|
| FFN fidelity, 1.5B, per-layer vs dense | mean **0.9498**, min **0.9021** @ L3, amp **0.9955** | `versorc-audit throughput` Stage 5 |
| 1.5B container size | 460,126,528 B → **3.18 bpw**, −29.2 % vs Q4_K_M | `inspect` + audit |
| Gated sparsity, σ = 0.25 … 1.00 | cosine **0.8657 → 0.7486**, 2.31× → 6.25× faster | Stage 6 |
| Stage 4, 3 prompts × 128 tok | code entropy 0.76 / drift 0.11 · prose 0.66 / 0.41 · code2 0.89 / 0.02 | Stage 4 |
| INT4 SPIR-V | 9,684 B, `spirv-val` clean, bindings 0–4 set 0 | `glslc`, `spirv-val`, `spirv-dis` |
| GPU device reached | `AMD Radeon 680M (RADV REMBRANDT)`, vendor 0x1002, d_model 896, n_hot 584 | INT4 test |
| FP16 control dispatch | **ok**, `y[0] = 0.005236` | FP16 control test |

---

## 3. Part A — v0.1.1 remediation

### 3.1 Task 1 — Dynamic sparsity: implemented, acceptance failed

`VrcRuntimeEngine` gained an opt-in gate (`sparse_gate_sigma`, default `None`) that computes a per-token threshold τ = μ + σ·σ_cluster over the runtime ridge scores and **skips cold clusters below it** (`continue` before decode/dot/saxpy). Telemetry reports `skipped_cold_neurons` / `total_cold_neurons`.

| σ | clusters skipped | mean cosine | min layer | µs/layer | speedup | gate |
|---:|---:|---:|---:|---:|---:|---|
| off | 0 % | 0.9498 | 0.9021 | 20829 | 1.00× | — |
| 0.25 | 60.4 % | 0.8657 | 0.7123 | 9207 | 2.26× | **FAIL** |
| 0.50 | 69.8 % | 0.8388 | 0.7006 | 7293 | 2.86× | **FAIL** |
| 0.75 | 78.7 % | 0.7942 | 0.4924 | 5381 | 3.87× | **FAIL** |
| 1.00 | 86.2 % | 0.7486 | 0.3963 | 3848 | 5.41× | **FAIL** |

**Interpretation.** The skip path is real and scales with work avoided, but the router has no ranking power — measured independently at Recall@20 % = 0.264 against a 0.20 chance baseline — so anything it discards is genuine energy. Left **opt-in and off by default**; enabling it would silently cost ~8 cosine points.

### 3.2 Task 4 — OpenAI tool calling + error propagation

- `OpenAIChatRequest` accepts `tools` and `tool_choice`; `ToolDef` / `FunctionDef` carry name, description and JSON-schema parameters.
- `build_tool_preamble()` renders request-ordered schemas plus the exact wire format into a leading ChatML system turn; `tool_choice: "none"` disables it.
- `extract_tool_call()` scans output with a balanced-brace parser (string/escape aware) and emits `{id, type:"function", function:{name, arguments}}` with `arguments` as a **JSON string** (OpenAI requirement). Wired for both streaming (terminal delta chunk) and non-streaming (`finish_reason: "tool_calls"`).
- **No silent error swallowing:** both rayon dequantisation sites collect the first per-row failure and abort the load with row index and tensor type; prefill and mid-decode failures return structured HTTP 500 `{"error":{message,type,code}}`.
- 4 unit tests cover preamble content, object-argument parsing, prose/bare-JSON/unbalanced rejection, and `tool_choice` gating.

### 3.3 Task 5 — no `process::exit` in library code

`handle_serve` now returns `Result<(), String>`; load and bind failures return `Err`; the exit code lives only at the dispatch root. Two integration tests prove a **missing** and a **corrupt** container both return `Err` instead of killing the harness.

### 3.4 Task 6 — crate rename

`crates/versorc-puf` → `crates/versorc-arx-hash` (directory, package, workspace members, 4 path deps, 5 imports). Description now reads "Deterministic ARX-NCO Kanerva register hash (frequency-keyed, no silicon entropy)". `archive_legacy/` still references the old name but is not a workspace member.

### 3.5 Task 7 — Audit Stage 4 hardened

Three prompts × up to 128 tokens, greedy, with per-prompt metrics: token-entropy ratio, longest identical-token run, first/last-quarter NLL drift, bracket structure (prompt-seeded), alphanumeric content, canonical `return`/`+` gate. Thresholds fixed a priori: `max_run < 8`, `entropy ≥ 0.55`, `drift ≤ 2.5`.

| prompt | tokens | entropy | NLL drift | max run | verdict |
|---|---:|---:|---:|---:|---|
| code | 128 | 0.76 | 0.11 | 1 | PASS |
| prose | 128 | 0.66 | 0.41 | 3 | PASS |
| code2 | 42 | 0.89 | 0.02 | 1 | PASS |

Two defects in **my own gate** were found and fixed: truncated generations were scored "unbalanced" (now only negative depth is a defect, seeded from the prompt), and generation continued past `<|endoftext|>` because only `eos_id` was checked.

### 3.6 Not done

- **Task 2 (v0.1.1) — Vulkan dispatch.** The initial hypothesis was stale: `HardwareDispatchNotBound` exists nowhere in `crates/`, and `vulkan.rs` is 2,149 lines with real `vkCreateComputePipelines` / `vkQueueSubmit` plumbing. The actual blocker was that the executor only initialised for **FP16** hot blocks while v3 stores **INT4**. That shader is now written — see Part B.
- **Task 3 — 3-bit floor for `d_model < 1024`.** Requires a new cold codec (strategy flag, `quantize_3bit_rows`, 3-bit decode+dot, compiler branch, engine dispatch) and another container format revision. Plan: 3 bitplanes, 8 levels `{-3.5…+3.5}·s`, per-64-block LS scale, ~3.45 bpw blended, target min layer cosine > 0.88 on the 0.5B (currently 0.7924 @ L20).

---

## 4. Part B — Vulkan INT4 compute pipeline

### 4.1 Objective

Make the GPU path consume **v3** containers: hot-stratum weights are symmetric 4-bit integers (two per byte, low nibble first) with per-row f32 scales, evaluated as Gate/Up/Down projections for the hot neuron subset.

### 4.2 What landed

**Shader — `crates/versorc-core/shaders/hot_stratum_int4.comp`** (+ committed `hot_stratum_int4.spv`, 9,684 B)

```glsl
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PushConsts {
    uint d_model; uint n_hot; uint pass_id;
    uint gate_base; uint up_base; uint down_base; uint scale_base; uint _pad0;
} pc;                                  // exactly 32 bytes
```

- Two passes, mirroring the proven FP16 kernel: pass 0 = one workgroup per hot neuron, 64-invocation shared-memory tree reduction producing `h[i] = silu(g_s·Σ q·x) · (u_s·Σ q·x)`; pass 1 = one invocation per output element accumulating `y[j] = Σ_i h[i]·q(down_i,j)·sd[i]`.
- Nibble extraction with sign extension (`q ≥ 8 ? q − 16 : q`), word-indexed byte addressing so one buffer carries weights and scales, sliced by push-constant byte offsets — **no host-side repacking**.
- Compiles with `glslc`; **`spirv-val` clean**; `spirv-dis` confirms `DescriptorSet 0` bindings 0–4 match the host layout.

**Executor — `VulkanInt4Executor` in `crates/versorc-core/src/hal/vulkan.rs`** (~450 lines)

Full bring-up: instance → physical device (AMD/NVIDIA preference) → compute queue family → device + queue → shader module → 5-binding descriptor set layout → pipeline layout with 32-byte push constants → compute pipeline → descriptor pool + per-layer sets → host-visible coherent SSBOs → per-layer weight upload (whole hot block verbatim) → command pool/buffer → fence.

| Binding | Contents | Type |
|---:|---|---|
| 0 | whole hot block (nibbles + scales) | SSBO `uint[]` |
| 1 | input activation `x[d_model]` | SSBO `float[]` |
| 2 | per-row scales (same buffer, indexed by `scale_base`) | SSBO `float[]` |
| 3 | intermediate `h[n_hot]` | SSBO `float[]` |
| 4 | output `y[d_model]` | SSBO `float[]` |

A 5th binding (`h`) was added to the original 4 because the two-pass structure needs the intermediate visible between passes.

### 4.3 Bug found and fixed — wrong bind point

I bound the pipeline and descriptor set at `VK_PIPELINE_BIND_POINT_GRAPHICS` (`0`). Compute is `1`. RADV accepts the recording without complaint, then faults later. Fixing it moved the failure from `vkCmdDispatch` to `vkQueueSubmit` — measured by markers, not inferred.

### 4.4 Blocker — `vkQueueSubmit` SIGSEGV

Bisect evidence (each line measured):

```
record pass 0 ......... ok
record pass 1 ......... ok
end command buffer .... ok
vkQueueSubmit ......... SIGSEGV
dispatch with ZERO workgroups → still SIGSEGV at submit
```

Zero-workgroup dispatch means the kernel never executes, so this is **not** the shader and not an out-of-bounds read. Submit arguments are structurally identical to the working FP16 path (same `VkSubmitInfo`, same reset→submit→wait). Remaining suspects are narrow: the single re-recorded command buffer allocated into a `*mut c_void` slot, or the fence handle.

`/usr/share/vulkan/explicit_layer.d/` is empty, so `VK_LAYER_KHRONOS_validation` produced no output — installing `vulkan-validationlayers` would name the exact VUID in one run.

### 4.5 Host capability proven

Control test synthesizes an FP16 hot block from the same INT4 container and runs the **pre-existing** FP16 pipeline:

```
[FP16] device='AMD Radeon 680M (RADV REMBRANDT)'
[FP16] dispatch ok, y[0]=0.005236        ← passes, enabled in the suite
```

So Vulkan compute works on this machine; the defect is in my executor.

### 4.6 Deliberately not wired

`VrcRuntimeEngine::open()` still leaves the executor `None` and logs the CPU AVX2 fallback. Hooking a path that faults at submit would convert a working fallback into a crash.

### 4.7 Next steps (both one cycle)

1. **Discriminate (preferred):** load `vkQueueWaitIdle`, submit with a **null fence**, wait idle. Separates "fence bug" from "command-buffer bug" in a single run.
2. **Adopt the proven pattern:** allocate one command buffer per layer inside `new()`, pre-record with push constants baked in (they are per-layer constants), and submit that — exactly what the FP16 executor does.

Then the waiting reproducer `crates/versorc-core/tests/vulkan_int4_dispatch.rs` (CPU-vs-GPU, asserts `cosine > 0.9999`) becomes the acceptance gate.

---

## 5. Audit state after this round

```
Stage 1 PASS   CPU AVX2 fallback (Vulkan executor None — see Part B)
Stage 2 PASS   28 layers, ~21.9 ms/layer, 1.6 tok/s
Stage 3 PASS   E8 nibble codebook exact, XOR+POPCNT parity
Stage 4 PASS   3 prompts × 128 tok, no drift, no repetition loop
Stage 5 PASS   mean cosine 0.9498, min 0.9021 @ L3, amplitude 0.9955
Stage 6 FAIL   sparsity gating below the 0.92 floor at every σ
Overall: FAIL — solely due to Stage 6
```

---

## 6. Deviations from initial design assumptions

| Initial Assumption | Reality / action |
|---|---|
| `crates/versorc-sys/src/vulkan.rs` | File does not exist. Runtime is `crates/versorc-core/src/hal/vulkan.rs`. |
| `crates/versorc-sys/src/shaders/…` | Shaders live in `crates/versorc-core/shaders/`. |
| `build.rs` for GLSL | None exists; repo convention is committed `.spv` + `include_bytes!`. Followed. |
| 4 SSBOs + push constants | Added a 5th binding for the two-pass intermediate. |
| `hot_ratio` ceiling 0.10–0.12 with < 3.30 bpw | Met at 0.12 → 3.18 bpw on the 1.5B. |
| Run `cargo test --workspace` after each task | Run after each phase; final state green. |

---

## 7. Risks and outstanding work

1. **Vulkan INT4 is not shippable yet.** Pipeline builds, dispatch faults. Engine correctly refuses to use it.
2. **Sparsity is a measured dead end with the current router.** Either improve the router (imatrix/importance weighting) or drop gating.
3. **0.5B quality remains marginal** (0.9012 mean, 0.7924 min layer) and Task 3 is the fix.
4. **Stage 6 timings are wall-clock** and vary with load (ungated 20,241 / 20,829 / 24,092 µs across runs); cosines are deterministic and identical every run.
5. **Three release-only tests** are `#[ignore]`d by construction: `crucible_pareto`, `test_full_diagnostic_battery`, `test_audit_09_throughput_frontier`; plus the blocked INT4 reproducer.
6. **Nothing is committed.** 48 files changed.

---

## 8. File inventory (this round)

```
crates/versorc-core/src/hal/vulkan.rs              +VulkanInt4Executor (~450 lines), bind-point fix
crates/versorc-core/shaders/hot_stratum_int4.comp   new INT4 kernel
crates/versorc-core/shaders/hot_stratum_int4.spv    compiled, spirv-val clean
crates/versorc-core/tests/vulkan_int4_dispatch.rs   GPU-vs-CPU gate + FP16 control test
crates/versorc-runtime/src/engine.rs               sparse gate + telemetry
crates/versorc-audit/src/audit_09_throughput_frontier.rs  Stage 4 rewrite, Stage 6
crates/versorc-cli/src/serve.rs                    tools/tool_calls, 500s, Result-based serve
crates/versorc-cli/src/lib.rs                      dispatch site owns the exit code
crates/versorc-cli/tests/server_interop_tests.rs   corrupt-container tests
crates/versorc-arx-hash/                           renamed from versorc-puf
```
