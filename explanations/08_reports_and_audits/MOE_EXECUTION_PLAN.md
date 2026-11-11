# MoE Execution Plan — Probe & Phased Build (awaiting approval)

**Model under test:** `models/Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf` — **45.16 GB**
**Host:** Ryzen 7 170 (16T, AVX2+FMA, no AVX-512) · Radeon 680M (UMA, Vulkan 1.3) · **14 GiB RAM** · 97 GB free disk
**Status:** PLAN ONLY — no code written for this plan yet.

---

## 1. What the file actually contains (measured, not assumed)

Parsed with `versorc_core::gguf::GgufMmapTensorReader` + `TransformerConfig::from_gguf`:

```
arch          : qwen3moe (MoE)
d_model       : 2048
d_ff          : 5120        (dense-block width)
L             : 48 layers
expert_count  : 512         (E)
expert_used   : 10          (top-k)
shared experts: 0
d_ff_expert   : 512
expert banks  : 144         = 48 layers × {gate, up, down}
is_moe        : true
```

Derived capacities:

| Quantity | Value |
|---|---|
| Expert (gate+up+down) | 3.1 M weights ≈ **1.8 MB** at 4.57 bpw |
| One layer, all 512 experts | **1.61 B weights** |
| Whole model | **77.3 B weights**, 45.16 GB on disk |
| **Active per token** (10 of 512) | **1.51 B weights ≈ 0.86 GB** |
| Dense equivalent FFN for this width | 0.2 B — the MoE is 380× that |

**This is the real opportunity and the real hazard:** only 2 % of the weights are touched per token,
but the file is 3.2× larger than system RAM. Every design decision below follows from that.

### 1.1 A defect the recon already exposed

`audit_moe_topology` fails on this file at the first `down_exps` bank:

```
blk.0.ffn_down_exps.weight: d_model mismatch   left: 512   right: 2048
```

`gate_exps`/`up_exps` are `[d_model, d_ff_exp, E]`, but `down_exps` is `[d_ff_exp, d_model, E]`
(ne[0] is the fastest-varying axis, and the down projection's input is `d_ff_exp`). The audit test
assumed all three share `dims[0] == d_model`. One-line fix, but it means **any shape arithmetic must
branch on which of the three tensors it is** — a class of bug I want a test for, not a convention.

---

## 2. Design constraints that shape the plan

| Constraint | Consequence |
|---|---|
| 45.16 GB file, 14 GiB RAM | Cannot be resident. Steady state = **mmap + page cache**, with only the active experts hot. Throughput will be dominated by page faults unless prefetched. |
| top-k = 10 of 512, 48 layers | 480 expert fetches per token × 1.8 MB = **0.86 GB/token**. At ~2 GB/s effective NVMe that is ~430 ms/token *if uncached* — i.e. **≈2 tok/s is the ceiling** without cache reuse. This must be measured, not assumed. |
| 144 banks of 512 experts | Descriptor sets per expert are impossible (73 728). Vulkan needs **indirect dispatch + one buffer per expert range**, or dynamic offsets into one big SSBO. |
| Experts are Q4_K in the GGUF | Phase 3 can execute **directly on Q4_K bytes — zero requantisation, zero quality loss**. Compiling to `.vrc` is an optimisation, not a prerequisite. |
| 97 GB free disk | A 4.02 bpw `.vrc` would be ≈38.8 GB — fits, with 58 GB headroom. |

---

## 3. Phased plan

Each phase ends in a **gate** (a measurement or a test that must pass) before the next starts. No
phase assumes a later one exists.

### Phase 0 — Baseline & fixture (½ day, no engine changes)
1. Run `llama.cpp` (`target/llama_lib/llama-cli`) against this exact GGUF, 8 tokens, fixed prompt,
   `-t 16`, and record generation tok/s, prompt t/s and peak RSS. **This is the reference number.**
   Expect it to be slow (45 GB on 14 GB RAM); a 20-minute timeout is budgeted.
2. Dump the GGUF's per-tensor type map for `blk.0.*` (types, byte offsets, strides) to a fixture file
   so every later step can assert against recorded reality instead of re-deriving.
3. Fix the `down_exps` orientation bug in `audit_moe_topology` (branch on tensor kind) and make the
   full 144-bank scan pass.
**Gate 0:** all 144 banks validated with correct orientation; llama.cpp baseline tok/s recorded.

### Phase 1 — Router on real weights (1 day)
1. Load `blk.N.ffn_gate_inp.weight` (expect `[d_model, E]`) for all 48 layers via mmap.
2. `route_topk(router, E, d_model, x, 10)` — already implemented and unit-tested; wire it to real rows.
3. Independent cross-check: dump logits for one fixed `x` and recompute top-k + softmax in a separate
   Python/numpy script; assert identical indices and weights within 1e-6.
**Gate 1:** router indices match an independent implementation for 8 random `x` vectors across all 48
layers; softmax weights sum to 1 within 1e-6.

### Phase 2 — CPU MoE forward, correct but slow (2–3 days)
Directly from the GGUF mmap; no container, no GPU.
1. Per layer: `route_topk` → fetch each of the 10 experts' `gate/up/down` Q4_K bytes → per-expert GEMV
   (reuse `gguf_matvec_in_place`) → weighted sum → residual.
2. Shared/dense pieces (attention, norms, lm_head) stay on the existing path.
3. Do **not** add residency or prefetch yet — measure the naive cost first.
**Gate 2:** 32 tokens of coherent output on a code prompt; router trace matches Phase 1; tok/s and
page-fault count recorded as the naive baseline.

### Phase 3 — Residency & prefetch (2 days)
1. Wire `ExpertRegistry` (already tested) to `route_topk`: `note_hit` per selected expert, budget from
   `--vram-mb`/RAM tier.
2. Prefetch the next layer's likely experts: layer N's top-k is a weak predictor of N+1 (that is what
   the old ridge router failed at), so instead prefetch **all 10 experts of layer N+1 after routing N**
   — deterministic, no prediction needed, one layer of lookahead.
3. Measure the delta against Gate 2.
**Gate 3:** ≥ 1.5× the Gate-2 throughput with identical output (bit-identical router trace).

### Phase 4 — Container v5 for MoE (2–3 days, optional but likely needed for speed)
1. Per-expert HOT8 INT4 blocks (existing 64-byte header), expert table (`VrcMoeLayerHeader` +
   `VrcExpertEntry` — already defined, currently unused) and a router block per layer.
2. Compile from the GGUF: 77.3 B weights at the measured 1.5B rate (1.16 B in 4.7 s) ⇒ **≈5 min**,
   output ≈38.8 GB.
3. Acceptance: full-stack cosine vs the GGUF reference ≥ 0.97 on the same 32-token prompt.
**Gate 4:** container byte-identical on recompile; cosine ≥ 0.97; size ≤ 40 GB.

### Phase 5 — Vulkan experts (3–4 days, only if Phase 4 shows the CPU is the limit)
1. `expert_base` through the unused push-constant slot; per-expert SSBO slots sized to the residency
   budget; `vkCmdDispatchIndirect` per selected expert (10 dispatches/layer, one submit/layer).
2. Keep the measured facts in view: hot-path dispatch was 0.9 % of layer time on the dense model, and
   86 % was memory drain — on MoE the ratio will differ, and Phase 2/4 numbers decide whether this
   phase is worth starting.
**Gate 5:** GPU path ≥ CPU path at identical router trace, or the phase is abandoned and documented.

### Phase 6 — Python + audit surface (1 day)
`VrcEngine.get_metrics()` already returns MoE fields; add `experts_active`, residency distribution
(`vram/ram/mmap` counts) and per-layer routing histogram. Plus `audit_moe_e2e.rs` that generates
32 tokens and checks coherence.
**Gate 6:** `cargo test --workspace` green; Python produces the same 32 tokens as the CLI for a fixed
prompt (deterministic sampler).

---

## 4. What I need you to decide before I start

| # | Decision | Options | My recommendation |
|---|---|---|---|
| A | **Reference baseline** | run llama.cpp on the 45 GB model first (may take 20+ min and thrash the page cache) | **Yes, Phase 0** — without it there is no target to judge success by |
| B | **Execution substrate for the first working path** | (1) GGUF mmap directly, (2) compile to `.vrc` v5 first | **(1)** — zero quality loss, no 38.8 GB artefact, and it isolates routing bugs from codec bugs |
| C | **Device for the first milestone** | CPU only, or CPU+GPU in parallel | **CPU only** — GPU expert dispatch doubles the failure surface before correctness exists |
| D | **Scope of "done"** | (a) coherent 32-token MoE generation, (b) that plus beating llama.cpp | **(a)**; (b) is a separate decision once Gate 2 measures the ceiling |
| E | **Repo policy** | new modules behind a feature flag until Gate 2 passes, or straight into `engine.rs` | **feature flag** (`--features moe`) so the dense path stays provably untouched |
| F | **Time box** | full plan (~8–10 working days) or Phase 0–2 only (~4 days) | **Phase 0–2 first**, then re-approve after the Gate 2 numbers |

---

## 5. Risks, stated up front

1. **RAM.** 45 GB on 14 GiB means the page cache is doing the work. If the NVMe can't sustain the
   0.86 GB/token, throughput will be **< 1 tok/s** and no amount of kernel work fixes it. This is why
   Phase 0 measures the reference first.
2. **Quality is not guaranteed by the codec.** 4.02 bpw was validated on 1.5B. On a 77B MoE the same
   bit width may or may not hold; Gate 4 requires cosine ≥ 0.97 or the container path is rejected.
3. **The earlier routing work has no predictive power.** A lookahead-from-router scheme is what failed
   before (recall 0.264). The plan avoids prediction entirely: prefetch exactly the experts the router
   already chose for the layer currently executing.
4. **Scope creep into a GPU port.** Phase 5 is deliberately gated behind measured evidence.

---

## 6. Immediate next actions on approval

1. `Phase 0.1` llama.cpp baseline, 8 tokens, timeout 20 min → record tok/s + RSS.
2. `Phase 0.2` tensor fixture dump for `blk.0.*` (types, offsets, strides).
3. `Phase 0.3` fix `down_exps` orientation + make all 144 banks pass.
4. Report Gate 0 with numbers, then Phase 1.
