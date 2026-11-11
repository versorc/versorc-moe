# MoE Phases 0–2 (re-issued directive) — Gate report

**Model:** `Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf` · 45.16 GB · `arch = qwen3next`
**Host:** Ryzen 7 170 · 16 GB-class UMA (14 GiB usable) · CPU only
**Build:** 0 errors, 0 warnings · `--features moe`

This directive re-issued Phases 0–2. Two items were already delivered earlier in the session and are
re-verified here; one was genuinely new (the router convention), and one — the 32-token generation —
is **still blocked**, for a reason that has not changed.

| Gate | Status |
|---|---|
| 0 — topology (144 banks) | **PASS** (already landed; re-run green) |
| 0 — llama.cpp baseline | **PASS** — measured, and it is the most useful number in this report |
| 1 — router parity | **PASS** — 384/384, max Δ 4.47e-8, now with the directive's exact softmax convention |
| 2a — MoE layer on real mmap weights | **PASS (new)** — executes, deterministic, page-fault telemetry |
| 2b — 32-token text generation | **BLOCKED** — needs the hybrid runner (SSM + gated attention) that does not exist |

---

## 1. Task 0 — topology

Already landed: `expert_shape` returns `(in_dims, out_dims, n_experts)` and `expert_kind()`
distinguishes the banks, because they do not share an orientation.

| bank | dims on this model |
|---|---|
| `ffn_gate_exps.weight` / `ffn_up_exps.weight` | `[2048, 512, 512]` |
| `ffn_down_exps.weight` | **`[512, 2048, 512]`** |

**All 144 banks validate** (`audit_moe_topology`). The original checker failed at the first
`down_exps` with `left: 512, right: 2048`.

## 2. Task 0.2 — llama.cpp baseline (the number that reframes the project)

| attempt | result |
|---|---|
| default flags | **cannot load**: `unable to allocate CPU_REPACK buffer of size 36,831,264,768` (36.8 GB contiguous vs 14 GiB) |
| `--no-repack` | **runs**: `[ Prompt: 0.7 t/s | Generation: 0.4 t/s ]`, coherent output |

**0.4 tok/s = 2.5 s per token** is the reference implementation's floor on this hardware, and it needs
a non-default flag to get there at all.

## 3. Task 1 — router, with the directive's convention

The implementation previously softmaxed over the 10 selected logits. It now follows the specified
`qwen3moe` path exactly: **softmax over all 512 logits → take top-10 → renormalise to sum 1.0**
(`crates/versorc-runtime/src/expert_tier.rs`).

Mathematically the two are equivalent — renormalising the top-k of a global softmax is the same as
softmaxing the selected logits — so the verified result is unchanged, which is itself worth knowing:
the convention choice was never the risk, the weights were.

Parity vs independent NumPy 2.5.4, real F32 router weights, all 48 layers × 8 vectors:

```
cases = 384 | index sets identical = 384 | mismatched = 0
max |w_numpy - w_rust| = 4.470e-08        (gate: 1e-5)
max |sum(w) - 1|       = 2.384e-07
```

Artifacts: `target/moe_gate1/` + `crates/versorc-audit/tests/router_parity.py`.

## 4. Task 2a — MoE execution on real weights (new)

`crates/versorc-runtime/src/moe.rs`, behind `--features moe`:

- `MoeShape::from_reader` — L, d_model, E, top_k, d_ff_exp, shared-expert presence from GGUF metadata.
- `expert_view` — 2-D descriptor + zero-copy byte slice per expert, derived from the bank's own
  `(in, out, E)` dims; `per = raw.len() / n_experts`, offset `e * per`. No dequantisation to the heap.
- `moe_ffn` — router → top-k → `Σ wᵢ · downᵢ(SiLU(gateᵢ(x)) ⊙ upᵢ(x))` → always-on shared expert.
  Only the 10 selected experts are ever touched.
- `madvise_random` — `MADV_RANDOM` over every expert bank (page-aligned by rounding the base down).
- `page_faults` — `getrusage(RUSAGE_SELF)` `ru_majflt` / `ru_minflt`.

**Measured on layer 0 of the real 45 GB file:**

```
shape: L=48 d_model=2048 E=512 top_k=10 d_ff_exp=512 shared=true
MADV_RANDOM applied to 144 expert bank ranges

cold (first touch):  72 080.1 µs | majflt 351 | minflt 203
warm:                 4 445.0 µs | majflt   0 | minflt   8 | identical=true
experts: [(135, .166156), (399, .115388), (297, .107266), (130, .093689), (73, .091879),
          (469, .088944), (290, .087417), (473, .086307), (167, .081710), (239, .081243)]
```

- Weights sum to 1.0 (asserted `|Σw − 1| < 1e-5`), output finite and non-trivial.
- **Deterministic**: the warm pass reproduces the cold pass bit-for-bit (`identical=true`).
- Page-fault telemetry does what the directive wanted: 351 major faults on the cold pass (real disk
  reads of the 10 experts × 3 banks), **zero** once they are resident — so the fault counter is
  measuring the thing it claims to measure.

**Extrapolation, clearly labelled as such:** 48 layers × 4.445 ms = **213 ms/token** for the MoE FFN
alone → **4.7 tok/s** for that component, against llama.cpp's 0.4 tok/s for a whole token. The MoE
block is not the problem; it is roughly 12× llama.cpp's entire per-token budget.

## 5. Task 2b — why there is still no 32-token generation

Unchanged from the earlier gate report, and re-verified this round (the tensor inventory is printed by
`audit_moe_metadata`):

```
blk.0.attn_qkv [2048,8192] + attn_gate [2048,4096]     gated attention
blk.0.ssm_a, ssm_ba, ssm_conv1d, ssm_dt, ssm_norm, ssm_out   Gated DeltaNet branch
blk.0.ffn_gate_inp [2048,512]                          router
blk.0.ffn_{gate,up,down}_exps                          512 experts, top-10
blk.0.ffn_{gate,up,down}_shexp + ffn_gate_inp_shexp    shared expert
```

`qwen3next` is a **hybrid**: every layer carries an SSM branch **and** gated attention **and** the MoE
**and** a shared expert. The MoE block is now implemented and verified; the other three are not, and a
token cannot be produced without them. Running the MoE block on a token embedding and calling the
result "generation" would be exactly the kind of dressed-up output the project rules forbid.

Remaining work for 2b: per-layer composition (norm → SSM **or** gated attention → residual → norm →
MoE + shared), reusing `mamba.rs` and `GqaAttentionLayer`, plus `attn_gate` and the SSM parameterisation
for this specific model. Estimate **4–6 days**, unchanged.

## 6. Acceptance summary

| Criterion | Result |
|---|---|
| `cargo build --release --workspace` | 0 errors, 0 warnings |
| `cargo test --workspace` | **184 passed, 0 failed, 6 ignored**, exit 0 (dense path untouched) |
| `cargo test --workspace --features moe` | **185 passed, 0 failed, 6 ignored** (184 dense + the new Gate-2 test) |
| 32-token coherent generation | **NOT RUN** — hybrid runner absent (§5) |
| Router parity ≤1e-5 | **PASS** — 4.47e-8 |
| 144 expert banks structural | **PASS** |
| Page-fault telemetry | **PASS** — 351 majflt cold, 0 warm |

## 7. What is *not* verified

1. **No NumPy end-to-end parity for the MoE layer output.** Slice arithmetic is verified structurally
   (bank length divisible by expert count, offsets monotonic, 2-D dims asserted per expert) and the
   matvec kernels are covered by the existing suite (Q4_K/Q6_K to 4e-5), but the *composition*
   `Σ wᵢ·down(SiLU(gate)·up)` has no independent reference yet. That is the next gate I would add.
2. **No E2E throughput claim.** 213 ms/token is an extrapolation from one layer, not a measured token.
3. **`MADV_RANDOM` effect is unmeasured.** It is applied and accepted by the kernel for 144 ranges; I
   did not run with and without it to quantify the read-ahead it prevents.

Stating these rather than folding them into a green tick is the point of the exercise.
