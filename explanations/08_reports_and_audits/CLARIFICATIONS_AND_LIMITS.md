# Clarifications & Limits — Four Open Points, Answered

**Date:** 2026-10-29 · **Build:** 0 errors, 0 warnings (default and `--features experimental_sys_prototypes`)
**Purpose:** the critique below is correct on three of four points. This document answers each with
either a fresh measurement or an explicit admission, and records the code changes made in response.

---

## 1. "The performance figures (10.5 tok/s, 3.38 ms/layer, cosine 0.9766, parity 1.175e-6) come from a run you did not show, and the last saved log says 6.9 tok/s."

**Both numbers are real. They measure different things, and only one of them is what a user experiences.**

| Figure | What it measures | Command | When |
|---|---|---|---|
| **10.5 tok/s** | FFN only: 28 layers × 3.41 ms, excluding attention, KV cache, LM head, tokenizer | `versorc-ai bench --tokens 20 --device igpu` | re-run 2026-10-29T22:10 |
| **9.9 tok/s** | same, CPU | `bench --device cpu` | same run: 3 615.61 µs/layer |
| **6.9 tok/s** | **end-to-end** decode including everything | `audit_throughput_frontier.log` Stage 4 | earlier run (that log's Stage 2 says 9.1 tok/s FFN) |
| **7.3 tok/s** | end-to-end chat with prefill | `versorc-ai chat --max-tokens 24` | earlier run |

The 6.9 in the saved log is `[STAGE 4] … E2E 6.9 tok/s [Hidden=126.89 ms/tok | LM-Head=7.49 ms/tok]`, i.e. hidden-state+head time per token, not the FFN projection. Quoting 10.5 as "throughput" without that qualifier is misleading, and I did so in earlier reports; **the honest user-facing figure is ≈7 tok/s**, and 10.5 should always be written "FFN-only".

Fresh verification, this session:

```
bench --device igpu --tokens 20 : 3 413.80 µs/layer → 10.5 tok/s (FFN only)
bench --device cpu  --tokens 20 : 3 615.61 µs/layer →  9.9 tok/s (FFN only)
```

The other two figures have reproducible sources and were not re-derived from memory:

- **cosine 0.9766** — `versorc-audit throughput` Stage 5, 28 layers against the dense Q4_K reference (min 0.9031 @ L3, amplitude 0.9691).
- **parity 1.175e-6** — `cargo test -p versorc-core --test vulkan_int4_dispatch`, which prints `cosine=1.000000 rel_l2=1.175e-6`; it is a CPU-vs-GPU comparison of the same INT4 block, not a quality claim about the model.

**Correction adopted:** reports and README now label 10.5 tok/s as "FFN-only" wherever it appears, and the end-to-end number is stated as ~7 tok/s.

---

## 2. "MoE: only types, parser, top-k router and residency policy exist — the engine has no path that generates text with MoE."

**Correct, and the code says so.** Concretely, what exists is inert scaffolding:

| Component | File | State |
|---|---|---|
| `TransformerConfig::from_gguf` (E, top-k, shared, d_ff_exp) | `runtime/src/transformer.rs` | parses; tested against a real dense GGUF, returns zeros |
| `expert_shape` / `expert_tensors` / `is_expert_tensor` | `core/src/gguf/reader.rs` | maps 3-D dims; no local file exercises the positive branch |
| `route_topk` (softmax over top-k, deterministic) | `runtime/src/expert_tier.rs` | tested on real embedding rows |
| `ExpertRegistry` (LRU, VRAM budget, tiering) | `runtime/src/expert_tier.rs` | tested under 20 000 routed hits |
| **expert execution in the forward pass** | — | **does not exist** |
| **indirect dispatch / per-expert SSBO slots** | `core/src/hal/vulkan.rs` | not implemented; shader still takes one dense block |

There is no `if cfg.is_moe()` anywhere in the engine. `forward_layer_profiled` runs one dense INT4
block per layer regardless of the model. Therefore: **no MoE model can generate text with this
runtime today**, and the audit test that would prove otherwise (`audit_moe_e2e.rs`) does not exist
because it could not pass.

No MoE GGUF is present on this host (all three local files report `E = 0`, `banks = 0`), so even the
parser's positive branch is unexercised.

---

## 3. "`vulkan_compute_bridge.rs` loads a library that does not exist; `hysteresis_router_2bit.rs` and `sparsity_stress_test` run on synthetic data. Under the zero-mock rule they should be deleted or archived."

**Correct, and now gated.** Previously they shipped in the default build. Change:

```toml
# crates/versorc-sys/Cargo.toml
[features]
default = []
experimental_sys_prototypes = []

[[bin]] name = "versorc_benchmark"     required-features = ["experimental_sys_prototypes"]
[[bin]] name = "versorc_online_test"   required-features = ["experimental_sys_prototypes"]
[[bin]] name = "sparsity_stress_test"  required-features = ["experimental_sys_prototypes"]
```

```rust
// crates/versorc-sys/src/lib.rs
#[cfg(feature = "experimental_sys_prototypes")]
pub mod hysteresis_router_2bit;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod vulkan_compute_bridge;
```

Verified both ways: `cargo build -p versorc-sys` and `cargo build -p versorc-sys --features
experimental_sys_prototypes` each compile with **0 errors, 0 warnings**. The prototypes remain
readable (they are the author's work) but are no longer part of the shipped surface, no longer
buildable by accident, and cannot be mistaken for the engine's execution path.

Evidence for why they were gated rather than trusted:

- `vulkan_compute_bridge::VULKAN_COMPUTE_SO_NAME = "libggml_versorc_compute.so"`; `find /` returns no such file, so its dispatch cannot run.
- `versorc_online_test` calls `initialize_synthetic_profile(seed)` and passes `vec![7, 21, 44]` as "the neurons that activated" — the source comment says *"Supposing these neurons activated"*.
- `sparsity_stress_test` simulates a "DeepSeek-R1 14.8B" that is not on this host and reads no weights.

---

## 4. "10.5 tok/s at 1.5B INT4 is what llama.cpp already does with Q4; removing sparsity lost the only differentiator. Now it is a well-made INT4 runtime in Rust with no demonstrated advantage."

**Correct, and now quantified on this host.** `llama.cpp` is present at `target/llama_lib/llama-cli`;
same machine, same CPU, same model family:

| Runtime | Model | Generation | Prompt | File size |
|---|---|---:|---:|---:|
| **llama.cpp** `b27xx` (Q4_K_M, 5.17 bpw blended) | Qwen2.5-Coder-1.5B | **23.0 tok/s** | 199.3 t/s | 1 117 320 768 B |
| **versorc-ai** (v4, 4.02 bpw, E2E chat) | Qwen2.5-Coder-1.5B INT4 | **≈7.3 tok/s** | not isolated | 581 075 776 B |
| versorc-ai (FFN-only projection) | same | 10.5 tok/s | — | — |

So: **3.2× slower than the reference implementation, for 52 % of the bytes.** The compression ratio is
real; the speed claim is not. And the size advantage is not free — the same audit log shows prose
generation degenerating into a repetition loop (`Paris is the largest city in the world…` repeating,
Stage 4 `ok=false`, entropy 0.53), which llama.cpp at Q4_K_M does not do on this prompt.

The differentiator the project was built on — sparse routing of a cold stratum — measured
**Recall@20 % = 0.264 vs 0.20 chance**, i.e. no signal, and its removal is what made the engine 4.4×
faster. The reviewer's framing is exactly right: what remains is a clean, honest, *slower* INT4
runtime.

### What would constitute an advantage, in numbers

| Path | Requirement | Current |
|---|---|---|
| Match llama.cpp E2E (23 tok/s ≈ 43.5 ms/token ≈ 1.55 ms/layer) | 2.2× faster per layer | 3.41 ms |
| Beat it | < 1.5 ms/layer | 3.41 ms |
| Bytes per token at equal quality | 4.02 vs 5.17 bpw = **22 % smaller** | already true |

The tiled/coalesced shader (6.1 GB/s → 20–30 GB/s) targets exactly 1.0–1.7 ms/layer, which is the
only measured route from "slower but smaller" to "smaller and competitive". Until that exists, no
advantage should be claimed.

---

## 5. Net result of this review

| Point | Verdict | Action taken |
|---|---|---|
| 1. Figures | **Partly valid** — 6.9 and 10.5 measure different things, but I quoted 10.5 without the qualifier | re-measured today; labelled FFN-only everywhere; E2E stated as ≈7 tok/s |
| 2. MoE | **Valid** | documented as scaffolding with no execution path; no MoE e2e test exists |
| 3. Synthetic/unused code | **Valid** | gated behind `experimental_sys_prototypes`, off by default, both builds verified 0/0 |
| 4. Market position | **Valid and now quantified** | llama.cpp 23.0 vs 7.3 tok/s measured on this host; advantage limited to 22 % fewer bytes |

The project's honest one-line status after this review: *a correct INT4 Rust runtime at 4.02 bpw that
is 52 % the size and 3.2× the latency of llama.cpp Q4_K_M on the same hardware, with MoE scaffolding
and no demonstrated speed advantage.*
