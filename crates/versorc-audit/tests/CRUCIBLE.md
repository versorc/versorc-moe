# Silicon Crucible — deterministic Pareto ablation

Decides, with measured numbers, whether the compression stack beats dense Q4_K on a
**real** transformer FFN layer. Three axes, no absolute-time assertions:

- **X** effective bits per weight read (`bpw_effective`, counting codes, scales and metadata)
- **Y** fidelity vs an f64 reference (cosine, relative L2, amplitude ratio)
- **Z** silicon time per FFN (RDTSC cycles + µs)

## Run command

```bash
CRUCIBLE_MODEL_PATH=models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf \
  cargo test -p versorc-audit --release crucible_pareto -- --ignored --nocapture
```

`--release` is mandatory; the test panics in a debug build because cycle counts are
meaningless there.

## Environment

| variable | default | meaning |
|---|---|---|
| `CRUCIBLE_MODEL_PATH` | `../../models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` if present | GGUF to measure. Missing path ⇒ the test **fails**; random weights are never substituted. |
| `CRUCIBLE_LAYER` | `12` | transformer layer whose FFN is measured |
| `CRUCIBLE_ITERS` | `2000` | measured iterations per timing loop (warm-up is fixed at 200) |

## Artefacts

- `target/crucible/inputs.bin` — captured FFN inputs with a FNV-1a content hash header
- `target/crucible/results.json` — every measured point, verdict and table
- `target/crucible/results.md` — the same, human readable

## Determinism

- Inputs come from one fixed corpus (`crucible/model.rs::CORPUS`), tokenized and run through
  the real attention stack. They are cached and hash-verified; changing the corpus
  invalidates the cache automatically.
- No `thread_rng`, no `HashMap` iteration order: vectors are ordered, scores sorted with
  explicit tie-breaks by index, RNG (when needed) is ChaCha8 with documented seeds.
- Every reduction (dot products, metric aggregation) is serial with ascending index order.
- `crucible_determinism_selfcheck` (fast, runs in the normal suite) encodes and applies a
  matrix twice and asserts bit identity. The heavy test additionally re-runs one end-to-end
  path and asserts the output hash matches, printing it.

## Reference definition (important)

`Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` does **not** ship an FP32 copy of these tensors, and its
`ffn_gate`/`ffn_up`/`ffn_down` are stored as **Q5_0 (5.5 bpw)**, not Q4_K (4.5 bpw) — the
harness prints the real `tensor_type` and bpw of each baseline tensor. The reference `y` is
therefore `down(SiLU(gate·x)·(up·x))` evaluated in **f64 over the dequantized weights**, i.e.
the same weights the baseline sees. Consequences:

- the Q4_K/Q5_0 baseline scores cosine 1.0000 by construction;
- every candidate's fidelity is "vs the weights as the baseline stores them", which is the
  honest comparison when no FP32 model is available. Given an FP32 GGUF the numbers would
  shift slightly for all paths.

## Deviations from the original specification

1. The heavy test is `#[ignore]`d. It is release-only by construction, so leaving it in the
   default (debug) suite would guarantee a failure that says nothing about the code.
2. E8 block framing is **128 weights**, because `d_model = 896` is not divisible by 256.
   896 and 4864 both divide by 128.
3. Timing: 2000 iterations on the gate matrix, 500 on the end-to-end FFN and 500 for the
   larger scalar paths, 200 warm-up throughout. Cycle counts are per call.
4. `code-gen correct?` is `NOT_RUN`: checking it requires compiling a `.vrc` container for
   the candidate codec, and the compiler can only emit the production 2-bit/INT4 payload.
   Guessing a cell would violate the no-fabrication rule.
5. AVX-512 `VPOPCNTDQ` is skipped when the CPU does not expose it (this host does not); the
   report says so instead of substituting another kernel.

## Layout

```
crates/versorc-audit/src/crucible/
  mod.rs       metrics, RDTSC timing, pinning, Pareto front, report writers
  model.rs     GGUF loading, config inference, real activation capture + cache
  kernels.rs   candidate codecs (wrappers around the production implementations)
crates/versorc-audit/tests/
  crucible_pareto_test.rs
```

Every candidate delegates to existing production code: `gguf_matvec_in_place` (Q4_K/Q5_0),
`E8LatticeCodebook` (sign codebook + nibble grid), `versorc_core::quant` (2-bit integer with
per-block scales), `CliffordBinarizedMatrix` (DualRotor), `IpRht` (rotation),
`AnalyticRidgeSolver` (W_ridge), `FrequencyModulatedPuf` (ARX-NCO routing). Only the framing —
block scales, rotation application, decode-then-dot — is new, because the repo exposes these
codecs as building blocks rather than as matrix encoders.
