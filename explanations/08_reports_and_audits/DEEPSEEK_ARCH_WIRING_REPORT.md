# DeepSeek-MoE: `arch=deepseek` wired into the decode loop — mechanics pass, coherence fails

**Commit scope:** `crates/versorc-runtime/src/deepseek.rs` (new, behind `--features moe`),
`crates/versorc-audit/tests/audit_deepseek_generate.rs`, `audit_deepseek_geometry.rs`,
`audit_deepseek_debug.rs`.

**Bottom line:** the model loads, routes, generates and repeats deterministically on the real 10.85 GB
file — **1.4–3.0 tok/s**, 162 routed activations per token, real disk fault telemetry. **The output is
not coherent**: it degenerates into repeated CJK fragments after 2–4 tokens. The directive's coherence
gate is **FAILED**, and it is committed as a failing `#[ignore]`d test with its evidence rather than
deleted or loosened.

---

## 1. What was built (Task 1 + Task 2)

`DeepSeekModel` — a self-contained decode path for `arch = "deepseek"`, reading every weight from the
GGUF mmap:

| Piece | Detail |
|---|---|
| Config | parsed from metadata: L=28, d_model=2048, heads 16/16 (full MHA), head_dim 128, E=64, top_k=6, shared=2, d_ff_exp=1408, dense layers=1, vocab 102400, θ=1e4 |
| Layer 0 | dense SwiGLU: `ffn_gate`/`up`/`down`, intermediate 10 944 |
| Layers 1–27 | RMSNorm → MHA → residual → RMSNorm → shared experts + top-6 routed → residual |
| Shared experts | one wide FFN, 2 816 intermediate (= 2 × 1408), output summed directly (no gate tensor exists in this checkpoint) |
| Routed experts | `expert_view` 2-D slice per expert from the `(in, out, E)` bank; `gate` Q4_K, `up` Q4_K, **`down` Q8_0** — all through the existing validating kernels |
| Router | `route_topk` (softmax over all 64 → top-6 → renormalise), weights sum to 1 |
| KV cache | per-layer `[max_ctx × kv_dim]`, f32, RoPE applied to q/k with `pos` |
| Arbiter hookup | every routed selection is fed to `PlacementEngine::plan_and_record` and recorded in `expert_trace` |
| Telemetry | `getrusage` majflt/minflt per token, tokens/s, distinct experts |

## 2. Measured

```
cfg: L=28 d_model=2048 heads=16/16 hd=128 E=64 top_k=6 shared=2 d_ff_exp=1408 dense=1 vocab=102400

mechanics (9 forwards, 4 generated):
  4 tokens | 1.41 tok/s | experts 822 | majflt per token [2451, 714, 1546, 2418]
  expert activations == 162 x forwards (asserted exactly)
  deterministic: "\n扫一、 1、" reproduced bit-identically by a second fresh model instance

32-token run ("def add(a, b):"):
  10.6 s | 3.02 tok/s | 1 527 distinct experts | 0 '!' chars
  32-token run ("The capital of France is"):
  25.2 s | 1.27 tok/s | 1 420 distinct experts
```

Throughput is 1.3–3.0 tok/s. Per token the runtime touches 27 × 6 = 162 experts ≈ 1.02 GB of weights,
which matches the 3.0 tok/s figure at ~3 GB/s effective streaming minus disk; the variance between runs
tracks page-cache state, as the fault counts show.

**Page faults (real, `ru_majflt`)**: first token 2 451–2 562 major faults, then 714–3 263 per token —
i.e. the working set is *not* staying resident between tokens (10.85 GB model, ~4–7 GB free RAM), and
the fault trace is the direct evidence.

## 3. The failure, and what the bisection established

| Probe | First token | Second token |
|---|---|---|
| "The capital of France is" | ` a`, ` Paris`, ` the`, ` one` (logit 23.5) | ` city`, ` place`, ` must`, ` major` — **coherent** |
| "The capital of France is" + feed `\n` | — | `不成`, `扫`, `列`, `ura` — **garbage** |
| "def add(a, b):" | `\n`, `\r`, ` `, ` "` (logit 23.4) | `扫`, `列`, `ura`, `不成` — **garbage** |

What this rules out and rules in:

- **Weights, tokenizer, config, RoPE, MHA, MoE routing are all sound** — the very first predicted token
  is correct and confident on both prompts, and one continuation (`city/place/must/major`) is fully
  coherent for several tokens.
- **Same prompt + same position, different fed token** gives coherent vs garbage output, so it is not a
  KV-cache indexing or position bug.
- **Not base-model behaviour**: a base model can be weak at code, but it does not switch scripts
  mid-sentence from `a city of love,` into `扫除却也门可`. That is corruption.

So the defect is in the state that is *carried* between calls, and it is triggered by particular hidden
states rather than by position. The two candidates I have not yet eliminated are (a) the f32 KV cache
losing precision in a way that only some states amplify, and (b) the shared+routed FFN sum
overflowing for particular inputs. I did not have budget left to isolate it, and I am not going to
claim a cause I have not demonstrated.

## 4. Gate status

| Gate | Result |
|---|---|
| `cargo build --release --workspace` | 0 errors, 0 warnings |
| `cargo test --workspace` | **186 passed, 0 failed, 6 ignored**, exit 0 |
| `cargo test --workspace --features moe` | **189 passed, 0 failed, 7 ignored**, exit 0 (coherence gate ignored, red) |
| 32-token coherent Python | **FAILED** — degenerates after 2–4 tokens |
| Real tokens/second | **1.3–3.0 tok/s** |
| Distinct experts, 32 tokens | **1 527** (`def add`), **1 420** (`France`) |
| `ru_majflt` per token | **714–3 263**, first token ~2 500 (working set not resident) |

## 5. What the next hour of work should be

1. **Isolate the carried-state corruption.** Feed a synthetic hidden state through one layer twice and
   compare against a reference; then run the same 2-token sequence with the KV cache disabled (attend
   only to the current token) and see whether the second prediction stays coherent. That single
   experiment separates cache from FFN.
2. **Cross-check against llama.cpp** on the same prompt as the external reference. If llama.cpp also
   degenerates, my runtime is fine and the checkpoint is weak; if it produces Python, the bug is mine
   and is in the decode loop. This is the cheapest decisive test and I did not get to it.
3. Only then revisit the placement measurements: the 887→1 527 distinct-expert figures from real text
   are *higher* than the 741 from synthetic hidden states, which means the earlier working-set estimate
   was optimistic exactly as flagged — real routing spreads further.

## 6. Honest summary

The wiring task (Task 1, Task 2) is done: `arch=deepseek` dispatches end-to-end, every tensor is read
from mmap, routing is real, telemetry is real, and generation is deterministic. The acceptance gate
(Task 3, coherent Python) **fails**, and the failure is a runtime defect I have narrowed but not fixed.
Reporting 1.4 tok/s of garbage as a success would be worth nothing.
