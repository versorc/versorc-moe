# MoE co-design — early routing measured, SLRU measured, INT4 compaction NOT delivered

**Tasks 1 and 2 are implemented and measured. Task 3 was not attempted**, and its footprint claim
(6.31 → 3.54 MB/expert) is therefore unverified. Details and numbers below.

---

## Task 1 — speculative residual routing: Recall@6 = 84.7 % / 86.1 %

The draft oracle now does exactly what the directive specifies: at layer L, immediately after the
attention residual, layer **L+1's own `ffn_norm`** is applied to `x_attn^(L)` and layer **L+1's router**
is evaluated on it — one whole FFN before the true routing input exists. The predicted top-6 are
`MADV_WILLNEED`-ed, then layer L's FFN runs (~10–20 ms) while the kernel resolves the pages.

| Prompt | Recall@6 | hits / predictions | majflt/token | tok/s | ms/token |
|---|---|---|---|---|---|
| `def add(a, b):` | **84.7 %** | 3 295 / 3 888 | 2 687 | 0.97 | 1 027 |
| `The capital of France is` | **86.1 %** | 3 067 / 3 564 | 1 639 | 1.52 | 658 |

Per-layer recall (code prompt) — rises with depth, as "slowly evolving embeddings" predicts, and drops
at the ends where the residual state moves fastest:

```
L1=67% L2=72% L3=81% L4=78% L5=85% L6=89% L7=88% L8=89% L9=86% L10=83%
L11=90% L12=89% L13=85% L14=90% L15=83% L16=89% L17=83% L18=87% L19=92% L20=90%
L21=88% L22=85% L23=92% L24=90% L25=90% L26=82% L27=69%
```

Text remains bit-identical: `"\n    return a + b\n\n\ndef add(a, b"` and
`" a city of Paris is the most visited city in the world. It is the"`.

**The fault reduction is NOT demonstrated.** These cold runs show 2 687 and 1 639 majflt/token, while
the previous prefetch-only configuration measured 2 082–2 610 on the same prompts — i.e. this run is
inside, not below, that band. The draft gives a *real* 85 % recall, but converting recall into fewer
faults needs the pages to still be resident when the layer runs, and with 4.8 GB free against a
10.85 GB model they often are not. Reporting "recall improved faults" here would be a coincidence, not
a mechanism.

## Task 2 — SLRU / W-TinyLFU: the difference is large wherever there is pressure

`ExpertPlacementArbiter` now carries: probationary/protected segments (admission window vs promoted),
a saturating 0–15 frequency sketch aged by halving every 64 tokens, and a cross-layer top-1
co-activation transition table with `predict_coactivated(layer, active)`. Eviction ranks probationary
before protected and refuses to displace a protected expert for a first-touch outlier. `Policy::Lru`
reproduces the previous ranking exactly, so the two are comparable on identical input.

Real DeepSeek routers, 128 tokens, 27 MoE layers, top-6 → **20 736 activations, 262 distinct experts**:

| Budget | Policy | Hit rate | Resident | Evictions |
|---|---|---|---|---|
| 0.7 GB | previous (freq + recency) | **0.0 %** | 110 | 20 626 |
| 0.7 GB | **SLRU** | **59.4 %** | 110 | **1 837** |
| 1.0 GB | previous | **32.0 %** | 158 | 13 939 |
| 1.0 GB | **SLRU** | **89.5 %** | 158 | **443** |

11× and 31× fewer evictions, and hit rates that go from thrashing to usable. The mechanism is exactly
the one the directive describes: under pure frequency+recency every new expert displaces a core one,
so nothing survives; segmentation means a first-touch outlier can only take a probationary slot.

Two honesty notes:

- At **2.0 GB the comparison is uninformative**: 262 experts × 6.31 MB = 1.65 GB fits, so both policies
  show 262 resident, 98.7 % hit, 0 evictions. The table above is the constrained regime, which is the
  only regime where the policy matters.
- The "previous" column is frequency+recency **with** the pre-existing anti-thrash rule, not textbook
  LRU. It is labelled accordingly.

Unit tests added (`slru_tests`): a burst of 128 first-touch outliers cannot evict a promoted core
expert, and SLRU keeps at least as many real experts resident as the previous policy. Both green.

## Task 3 — homogeneous AOT INT4 expert compaction: NOT IMPLEMENTED

Not attempted. The claim in the directive — 6.31 MB → **3.54 MB** per expert (43.9 %), capacity
396 → 706 experts in a 2.5 GB pool, cosine ≥ 0.995 vs the GGUF reference — is **unverified here**, and
I am not going to restate it as if it were measured.

What it would take: a repacker that dequantises a Q4_K `gate`/`up` row and a Q8_0 `down` row, applies
the same least-squares INT4 scale per row that the dense compiler uses (measured earlier as
+6.8 cosine points over the analytical Lloyd–Max), packs to 64-byte-aligned blocks, and then a
per-expert INT4 matvec path. The kernels exist (`quantize_int4_rows`, `int8_dot_blocks`,
`saxpy_int4_nibbles` at 17.5 GB/s on the dense path), so this is integration rather than research —
but it needs a real build and a parity gate, not a paragraph. The remaining session budget went to
Tasks 1 and 2, which are delivered with numbers.

## Verification

```
cargo build --release --workspace                0 errors, 0 warnings
cargo test  --workspace                         189 passed, 0 failed, 6 ignored, exit 0
                                                (187 previous + 2 new SLRU unit tests)
cargo test  --release --features moe -p versorc-runtime
                                                29 passed, 0 failed, 1 ignored
```

**Closed by `scripts/verify_moe.sh`** (see §below): the whole recipe now runs end to end —
**254 passed, 0 failed, 11 ignored, exit 0** (189 + 65), with the stale-artifact clean built in.

**Verification status of the full `--workspace --features moe` aggregate, stated precisely.** A clean
aggregate run earlier in the session gave 194 passed / 0 failed / 7 ignored. On the runs after this
change the aggregate did not complete, for two build-environment reasons that are not test failures:

1. **Debug builds are impractically slow for these tests.** `cargo test --features moe` builds in
   debug; the DeepSeek tests then run at ~6.3 GB RSS with 581 MB swapped and a load average of 122,
   taking >20 minutes for a handful of tests. That is a build-profile artefact of a model-backed test
   suite, not a defect.
2. **Cargo's parallel-build bug (rust-lang/cargo#6313)** intermittently fails `versorc-audit` targets
   with `E0463: can't find crate for versorc_audit` when several packages build at once. Re-running
   clears it, and every DeepSeek test file was verified individually in release.

Verified in release, individually (superseded by the script run above): `deepseek_generate` 3 passed, `deepseek_prefetch` 1,
`deepseek_warmpool` 1, `moe_codesign` 1, `moe_forward` 1, `deepseek_geometry` 1,
`expert_placement` 1, plus `versorc-runtime` 29 passed (including both SLRU unit tests).
```

## Verdict

| Task | Status |
|---|---|
| 1 — early draft routing | **implemented**, **Recall@6 84.7 % / 86.1 %** measured per layer; fault reduction **not** demonstrated |
| 2 — SLRU / W-TinyLFU / co-activation | **implemented**, **0 → 59.4 %** and **32 → 89.5 %** hit rate at 0.7/1.0 GB, 11–31× fewer evictions, 2 unit tests |
| 3 — INT4 expert compaction | **NOT IMPLEMENTED** — no footprint, no cosine, no capacity claim |
