# MoE Integration & Repo-Update Audit

**Date:** 2026-10-29 · **Build:** `cargo build --release --workspace` → **0 errors, 0 warnings**
**Suite:** `cargo test --workspace` → **188 passed, 0 failed, 6 ignored, exit 0** (was 184; +4)
**Report location:** `explanations/08_reports_and_audits/` (the repo was reorganised; this file joins the other 14)

---

## 1. What changed in the repository

| Change | State |
|---|---|
| All prior reports moved to `explanations/08_reports_and_audits/` with an index README | **Present** — 14 reports + `HOMOLOGATION.md` |
| `crates/versorc-sys/src/vulkan_compute_bridge.rs` | **Present, unwired, cannot load its library** |
| `crates/versorc-sys/src/hysteresis_router_2bit.rs` | **Present, unwired, demo-only inputs** |
| New bins `versorc_benchmark`, `versorc_online_test`, `sparsity_stress_test` | **Present, run on synthetic data** |
| Dense INT4 pipeline | **Unchanged** — same numbers as before the update |

### 1.1 The new modules, measured against Zero Mock Data

| Module | Claim | What the code actually does |
|---|---|---|
| `vulkan_compute_bridge.rs` | "ASH / SPIR-V pipeline", `VULKAN_COMPUTE_SO_NAME = "libggml_versorc_compute.so"` | `find / -name 'libggml_versorc_compute.so'` → **no result anywhere on this host**. The bridge dlopen()s a library that does not exist, so no dispatch can occur. |
| `hysteresis_router_2bit.rs` | "self-learning router", online Hebbian updates | Only consumer is `versorc_benchmark`/`versorc_online_test`, which call `initialize_synthetic_profile(seed)` and build `sample_x` from `(i % 13)`; the "active neurons" are literal `vec![7, 21, 44]` with the comment *"Supposing these neurons activated"*. |
| `sparsity_stress_test.rs` | "DeepSeek-R1 14.8B, 48 layers, d_ff 13824" | Runs a trigonometric `simulate_domain_prompt`; that model is not on this host and no weights are read. |
| wiring | "runtime bridging" | `grep -rn 'vulkan_compute_bridge\|HysteresisRouter2Bit'` outside `versorc-sys/` → **0 hits**. Neither module is on any execution path. |

None of this is dishonest code — the modules are documented demos — but as of this commit they are **not part of the engine**, and their printed figures come from synthetic inputs. The dense measurements in the older reports remain the only numbers describing real inference here.

### 1.2 Corrections to the reports index

The new index describes two reports inaccurately; the files themselves are correct:

| File | Index says | Actually contains |
|---|---|---|
| `FRICTION_REMEDIATION_REPORT.md` | "memory thrashing, zero-copy buffers" | 64-byte header alignment (no measurable speedup), Lloyd-Max rejected at −6.8 cosine, 1.44× SIMD measurement |
| `CODEBASE_SILICON_AUDIT.md` | "SIMD vectorization, memory bandwidth, GPU saturation" | a status matrix (Implemented/Partial/Pending/Refuted) of four modules with file:line evidence |

---

## 2. MoE audit matrix

| Directive task | Status | Evidence |
|---|---|---|
| **1a.** Metadata extraction (`expert_count`, `expert_used_count`, `expert_shared_count`, `expert_feed_forward_length`) | **Implemented** | `TransformerConfig::from_gguf` (`crates/versorc-runtime/src/transformer.rs`); parses the four keys plus `block_count`, `embedding_length`, `feed_forward_length` |
| **1b.** 3-D expert tensor mapping | **Implemented, positive case NOT_RUN** | `reader.expert_shape()` / `expert_tensors()` / `is_expert_tensor()`; no GGUF on this host contains `*_exps.weight` |
| **2a.** Native top-k router replacing the ridge router | **Implemented + tested** | `expert_tier::route_topk` — softmax over the selected logits, descending, deterministic tie-break on lower expert id |
| **2b.** Router → `ExpertRegistry` residency, LRU, non-blocking | **Type-level integration + stress-tested; not wired to a forward pass** | `ExpertRegistry::note_hit` / `evict_idle`; the engine has no MoE branch to call it |
| **3.** Vulkan indirect dispatch / dynamic expert binding | **PENDING — blocked** | No expert bank to bind; `hot_stratum_int4.comp` still takes one dense block per layer (`gate_base/up_base/down_base` + `n_hot`) |
| **4.** Python MoE flags and telemetry | **Implemented** | `VrcEngine.get_metrics()` now returns `is_moe`, `n_experts`, `expert_used`, `expert_shared`, `d_ff_expert` |
| **II.1** `audit_moe_topology.rs` | **Implemented** | scans every GGUF in `models/`, asserts config↔tensor consistency, prints `NOT_RUN` when no MoE file exists |
| **II.2** `audit_moe_router.rs` | **Implemented (function-level)** | top-k correctness, normalisation, determinism, four error paths — on real tensor values |
| **II.3** `audit_expert_residency.rs` | **Implemented** | 20 000 routed hits, budget invariant, idle sweep, sub-expert budget |
| **II.4** `audit_moe_e2e.rs` | **NOT_RUN** | requires a MoE GGUF; none present |

---

## 3. Measured results

### 3.1 Topology scan — every GGUF on this host

```
Qwen2.5-0.5B-Instruct-Q4_K_M.gguf : d_model=896  d_ff=4864  L=24 | E=0 top_k=0 shared=0 | banks=0 | is_moe=false
Qwen2.5-Coder-1.5B-...-Q4_K_M.gguf: d_model=1536 d_ff=8960  L=28 | E=0 top_k=0 shared=0 | banks=0 | is_moe=false
Qwen3.5-9B-abliterated-F16.gguf    : d_model=4096 d_ff=12288 L=32 | E=0 top_k=0 shared=0 | banks=0 | is_moe=false
NOT_RUN: no MoE GGUF present; positive case not exercised
```

All three are dense. The 9B Qwen3.5 file — the one the repository's hybrid support targets — carries **no expert banks**, so it is not the MoE variant.

### 3.2 Router (`route_topk`, real embedding rows as the matrix)

```
top-3: [(0, 0.40329427), (7, 0.30301723), (6, 0.29368848)]
```

Selected expert 0 (the row identical to the activation) first, weights sum to 1.000000, descending, identical on a repeat call; wrong `x` length, truncated matrix, `k = 0` and `k > E` all return `Err`.

### 3.3 Residency under load

```
20 000 routed hits | evictions=19 992 | resident=8 388 608 B | vram=8 ram=56 cold=0
```

Budget held at exactly 8 MiB throughout 20 000 promotions, 19 992 evictions, every expert addressable at all times; after `evict_idle` the pool is empty and all 64 experts retained. A budget smaller than one expert leaves it `RamWarm` instead of thrashing.

### 3.4 Python surface

```
moe flags: {'is_moe': False, 'n_experts': 0, 'expert_used': 0, 'expert_shared': 0, 'd_ff_expert': 0}
gen: '\n    return a + b\n\ndef subtract(a'
```

The MoE fields are real reads of the companion GGUF, not constants: they will populate the moment an MoE container is loaded.

### 3.5 Dense pipeline (unchanged by this update)

3 410.98 µs/layer · 10.5 tok/s · cosine 0.9766 · 4.02 bpw · GPU↔CPU parity 1.175e-6.

---

## 4. NOT_RUN, with reasons

| Item | Why |
|---|---|
| MoE end-to-end inference (`audit_moe_e2e`) | no MoE GGUF on the host; the `Huihui-Qwen3-Coder-Next` file named in the directive is absent |
| Router parity against a reference implementation | would require the same model's `ffn_gate_inp.weight` output to compare; no such tensor exists locally |
| Vulkan indirect dispatch per expert | no expert bank to bind, and the shader/dispatch model still assumes one dense block |
| Residency in the hot path | engine has no MoE branch; wiring it against a dense model would prove nothing |

I did not synthesise an MoE file to turn these green. A fabricated `*_exps` container would make every assertion above pass while proving nothing about a real model.

---

## 5. Reconciliation with the earlier reports

| Earlier claim | Still true? |
|---|---|
| 100 % INT4 beats the 2-bit cold stratum (14.29 → 3.27 ms) | **Yes**, unchanged |
| Full-stack cosine 0.9766 at 4.02 bpw | **Yes** |
| Orchestration is 1.7 % of token time (single-submit rejected) | **Yes** — the new bridge module would add another dispatch layer, not remove one |
| Alignment fix gave no measurable speedup | **Yes** |
| Lloyd-Max rejected, 6.8 points worse | **Yes** |
| "No MoE support" | **Partially superseded**: the *types and parsers* now exist and are tested; the *execution path* still does not. The earlier statement should be read as "no MoE execution", which remains correct. |
| "async_bridge and access_collapse are unreferenced" | **Still true** (`access_collapse` now lives in `core/archive_legacy`, gated) |

---

## 6. Next step, blocked on one file

Everything left on the MoE path needs a real MoE GGUF with `blk.N.ffn_{gate,up,down}_exps.weight` + `ffn_gate_inp.weight`. With one present, the remaining work is mechanical and already specified:

1. `TransformerConfig` reports `is_moe = true`; `expert_tensors()` returns the banks (both already implemented).
2. Engine: `route_topk(ffn_gate_inp, x, k)` → per-expert `execute_layer` calls (router done, loop missing).
3. Vulkan: `expert_base` through the unused push-constant slot + `vkCmdDispatchIndirect` per selected expert.
4. `ExpertRegistry::note_hit` called from the routing step (policy already tested).

Placing a MoE model in `models/` is the only prerequisite; `cargo test -p versorc-audit --test audit_moe_topology` will then exercise the positive branch and print the real shapes.
