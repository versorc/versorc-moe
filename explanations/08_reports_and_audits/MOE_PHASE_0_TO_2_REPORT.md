# MoE Phases 0–2 — Gate Report

**Date:** 2026-10-29 · **Model:** `Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf` (45.16 GB)
**Host:** Ryzen 7 170 · Radeon 680M · **14 GiB RAM** · 97 GB free · CPU-only path as instructed
**Build:** `cargo build --release --workspace` and `--features moe` → **0 errors, 0 warnings**

| Gate | Result |
|---|---|
| **Gate 0** — topology + baseline | **PASS** |
| **Gate 1** — router parity | **PASS** (384/384, max Δ 4.47e-8) |
| **Gate 2** — coherent 32-token MoE generation | **NOT ACHIEVED — scope invalidated by the model's real architecture** |

---

## 1. Gate 0 — topology

### 1.1 Directional shapes (fix applied)

`expert_shape` now returns `(in_dims, out_dims, n_experts)` and `gguf::expert_kind()` classifies
`gate` / `up` / `down`, because the three banks do **not** share an orientation:

| bank | dims on this model | meaning |
|---|---|---|
| `blk.N.ffn_gate_exps.weight` | `[2048, 512, 512]` | in = d_model, out = d_ff_exp |
| `blk.N.ffn_up_exps.weight` | `[2048, 512, 512]` | in = d_model, out = d_ff_exp |
| `blk.N.ffn_down_exps.weight` | `[512, 2048, 512]` | **in = d_ff_exp, out = d_model** |

All **144 banks** (48 layers × 3) validate against those expectations. The previous checker asserted
`dims[0] == d_model` for every bank and failed at the first `down_exps`.

### 1.2 Metadata actually present (no `expert_weights_scale` / `expert_weights_norm` keys exist)

```
arch                                qwen3next          (NOT qwen3moe)
attention.head_count                16
attention.head_count_kv             2
attention.layer_norm_rms_epsilon    1e-6
rope.dimension_count                64
rope.freq_base                      5 000 000
expert_count                        512
expert_used_count                   10
expert_feed_forward_length          512
expert_shared_feed_forward_length   512      ← shared experts exist
```

### 1.3 llama.cpp baseline on this host (the physical floor)

| attempt | result |
|---|---|
| default flags | **fails to load**: `ggml_aligned_malloc: insufficient memory (attempted 35 125 MB)` → `unable to allocate CPU_REPACK buffer of size 36 831 264 768` |
| `--no-repack` | **runs**: `[ Prompt: 0.7 t/s | Generation: 0.4 t/s ]`, coherent output (`"It looks like you've started defining a simple \`add\` function! Here's"`) |

**0.4 tok/s is the reference on this hardware** — 2.5 s per token — because a 45 GB model cannot be
resident in 14 GiB and the CPU backend's repack buffer alone wants 36.8 GB contiguous. This is the
number Phase 2 must beat, and it is a far softer target than the 23 tok/s llama.cpp achieves on the
1.5B dense model.

---

## 2. Gate 1 — router parity: PASS

Real router weights (`blk.N.ffn_gate_inp.weight`, **F32**, `[2048, 512]`) for all 48 layers, 8
deterministic input vectors, top-10 of 512:

```
cases = 384 (48 layers × 8 vectors)
index sets identical = 384
mismatched            = 0
max |w_numpy - w_rust| = 4.470e-08      (worst: layer 12, vector 1)
max |sum(weights) - 1| = 2.384e-07
```

Rust (`versorc_runtime::expert_tier::route_topk`, f32) vs an independent NumPy 2.5.4 implementation
reading the identical router bytes: `target/moe_gate1/{router_00..47.f32, inputs.f32, rust.jsonl}`,
reference in `crates/versorc-audit/tests/router_parity.py`.

One caveat, stated because it cannot be checked on this host: `qwen3next` exposes **no**
`expert_weights_norm` or `expert_weights_scale` keys, so the normalisation convention is inferred.
`route_topk` softmaxes **over the selected top-10** (weights sum to 1). The alternative reading —
softmax over all 512, then renormalise — was not compared against a running reference because
llama.cpp cannot be instrumented at 0.4 tok/s for a per-layer router trace within a sane time budget.
The parity result above therefore proves *my implementation is reproducible*, not that it matches
llama.cpp's convention bit-for-bit.

---

## 3. Gate 2 — not achieved, and here is why

Phase 2 was scoped as "MoE FFN inside a transformer that already works". The tensor map says this model
is **not** that:

```
blk.0.attn_qkv.weight              type=13  [2048, 8192]     gated attention
blk.0.attn_gate.weight             type=12  [2048, 4096]     ← attention output gate
blk.0.ssm_a                        type=0   [32]
blk.0.ssm_ba.weight                type=12  [2048, 64]
blk.0.ssm_conv1d.weight            type=0   [4, 8192]
blk.0.ssm_dt.bias                  type=0   [32]
blk.0.ssm_norm.weight              type=0   [128]
blk.0.ssm_out.weight               type=12  [4096, 2048]
blk.0.ffn_gate_inp.weight          type=0   [2048, 512]     router
blk.0.ffn_gate_exps / up_exps      type=12  [2048, 512, 512]
blk.0.ffn_down_exps.weight         type=14  [512, 2048, 512]
blk.0.ffn_gate_shexp / up_shexp    type=12  [2048, 512]     always-on shared expert
blk.0.ffn_down_shexp.weight        type=14  [512, 2048]
blk.0.ffn_gate_inp_shexp.weight    type=30  [2048]
blk.0.post_attention_norm.weight   type=0   [2048]
```

`qwen3next` is a **hybrid**: each layer carries a Gated DeltaNet (SSM) branch **and** gated attention,
plus a 512-expert top-10 MoE **and** an always-on shared expert. Seven tensor families are involved; a
dense path over any subset produces garbage, and there is no existing runner that composes them.

What the repo already has, and what is missing:

| Piece | State |
|---|---|
| Mamba-2 / Gated DeltaNet recurrence | `crates/versorc-runtime/src/mamba.rs` (exists; defaults calibrated for a 4096-wide model — this one is 2048) |
| Gated attention | `attention.rs` has `GqaAttentionLayer`; the `attn_gate` projection is **not** wired |
| Per-layer composition (norm → mix → residual → norm → FFN) for hybrid models | **missing** — `architecture.rs` only *builds* per-layer operators |
| MoE FFN (router → 10 experts → weighted sum) | **missing** (router math done, dispatch not) |
| Shared expert FFN | **missing** |
| Per-layer SSM state management across 48 layers | exists in `MambaLayerState`, untested on this model |

Estimated work to a real Gate 2, with the components that exist: **4–6 days**, not the 2–3 assumed
when Phases 0–2 were approved. Writing that estimate into the report is more useful than producing 32
tokens of nonsense and calling it coherent.

**What I did not do:** I did not run a MoE FFN in isolation and present its output as "MoE
generation", and I did not skip the SSM/attention branches to make a number appear. Either would have
produced tokens, none of them meaningful.

---

## 4. Telemetry captured (Phase 2 partial, by design)

| Quantity | Value |
|---|---|
| Expert (gate+up+down) | 3.1 M weights ≈ 1.8 MB |
| Layer, all 512 experts | 1.61 B weights |
| Whole model | 77.3 B weights, 45.16 GB |
| **Active per token** (10 of 512 × 48) | **1.51 B weights ≈ 0.86 GB** |
| Reference throughput (llama.cpp, no-repack) | **0.4 tok/s** |
| Reference load failure (default) | 36.8 GB contiguous allocation denied |

`getrusage` page-fault instrumentation was **not** added, because it belongs to the token loop that
Gate 2 would have produced; adding it to a loop that cannot run yet would be untested code.

---

## 5. Acceptance checks

| Check | Result |
|---|---|
| `cargo build --release --workspace` | 0 errors, 0 warnings |
| `cargo build --release --workspace --features moe` | 0 errors, 0 warnings |
| `cargo test --workspace` | **184 passed, 0 failed, 6 ignored, exit 0** |
| `cargo test --workspace --features moe` | **184 passed, 0 failed, 6 ignored, exit 0** |
| Gate 0 topology (144 banks) | PASS — `audit_moe_topology` |
| Gate 1 router parity (384 cases) | PASS — `audit_moe_router_parity` + `router_parity.py` |
| Gate 2 32-token generation | **NOT RUN** (architecture scope, §3) |

## 6. Test totals

`cargo test --workspace` → **184 passed, 0 failed, 6 ignored, EXIT=0**

`cargo test --workspace --features moe` → **184 passed, 0 failed, 6 ignored, EXIT=0**

Both counts include the two new Gate tests (`audit_moe_topology`, `audit_moe_router_parity`); the dense INT4 pipeline and its 182 pre-existing tests are unchanged.

---

## 7. Recommendation

Three options, in the order I would take them:

1. **Re-approve Phase 2 with the real scope** (4–6 days): build the `qwen3next` per-layer composition —
   SSM or gated attention → residual → norm → MoE + shared expert — reusing `mamba.rs` and
   `GqaAttentionLayer`. Gate 2 then measures against the 0.4 tok/s reference, which is beatable
   because we touch 0.86 GB/token instead of repacking 45 GB.
2. **Descope Gate 2** to "one MoE FFN layer, validated in isolation": router → 10 experts → weighted
   sum, compared against a NumPy reference for a fixed input, with no generation. Fast (1 day), but it
   proves the codec, not the model.
3. **Park the MoE path** and keep the dense INT4 engine as the shipping product, with this report as
   the record of why the 45 GB model needs a bigger build than one phase.

I recommend option 1, with the Gate 2 target restated as "beat 0.4 tok/s with coherent output" rather
than an absolute tok/s figure.
