# UNIFIED_SINGLE_SUBMIT_FINAL_AUDIT — the single-submit hypothesis, measured and refuted

**Host:** AMD Ryzen 7 170 (8C/16T), 14.94 GiB, AVX2+F16C, **no AVX-512**; GPU = AMD Radeon 680M
(RADV REMBRANDT, UMA). Kernel 7.2.11-arch1-1.
**Model:** `models/Qwen2.5-Coder-1.5B-Instruct-fp16.vrc` (581,075,776 B, 100 % INT4 v4, 4.02 bpw).
**Date:** 2026-10-31. Every number below comes from a dispatch on real weights on this silicon.

---

## 0. Verdict

**The unification hypothesis is refuted for its central claim.** Consolidating 28 per-layer dispatches
into **one** `vkQueueSubmit` removes **0.1 %** of the token wall time (second run: **−0.3 %**, i.e.
noise). Measured directly, not argued:

```
per-layer path : 3226.7 us/layer x 28 = 90347.1 us per token
batched path   : submit 118.7 us + fence wait 90479.7 us = 90598.4 us per token
removable      : -251.3 us per token (-0.3 %), 1.00x
```

The "98.3 % spent in `vkWaitForFences`" is real and reproduces (measured **98.0–98.3 %**) — but it is
**the host waiting for the GPU to finish real work**, not submission overhead that batching can
reclaim. Moving 28 dispatches into one submit makes the host call the fence once instead of 28 times
and saves 51–250 µs out of 90,325 µs.

What the GPU is actually doing, per layer: **20.75 MB of weights in 3,226 µs = 6.43 GB/s**, with its
own timestamps showing shader 44.4 µs against barrier+flush 263.7 µs (**85.6 % of the GPU-visible
span is barrier/flush**, not arithmetic). The bottleneck is *inside* the layer — two dispatches and a
barrier per layer plus a host-coherent readback — and no inter-layer submission change can touch it.

---

## 1. Verification matrix (measured values only)

| Victory Gate / Metric | Previous fragmented baseline | Measured unified pipeline | Target gate | Empirical verdict |
| :--- | :--- | :--- | :--- | :--- |
| Per-Layer Latency (ms/layer) | 3,341.9 µs (multi-submit, measured) | **3,225.9–3,226.7 µs** single-submit (batching), i.e. **1.00×** | ~0.45–0.50 ms | **FAIL** — 6.5× above target; batching removes 0.1 % |
| Sustained Throughput (tok/s) | 10.71 tok/s (FFN-only projection, measured) | **11.07 tok/s** (28 × 3.226 ms = 90.3 ms/token) | > 40–50 tok/s | **FAIL** — needs 23–29 GB/s; the GPU achieves 6.43 GB/s |
| Sync / Fence Overhead (%) | 98.0 % (measured, spin) | 98.1–98.3 % (unchanged); **removable fraction 0.1 %** | < 2.0 % | **FAIL as stated** — the number is right, the interpretation was wrong (§2) |
| Steady-State `ru_majflt` (476 dispatches) | > 1,100 / tok (DeepSeek MoE under contention) | **8 total** for 476 dispatches ≈ **0 / token** | == 0 | **PASS** |
| Process `RssAnon` Footprint | 3,600 MiB (misread `ru_maxrss`) | **20.7 MiB peak** (`RssFile` 637.7 MiB = the container mmap) | ≤ 152–512 MiB | **PASS** (7.3× under) |
| End-to-End Cosine Similarity | 0.974234 (100 % INT4 v4 vs reference) | **0.974234** (unchanged — no new numeric path shipped) | ≥ 0.985 | **FAIL** — 0.0108 short |
| `VrcAsym64` block fidelity | 0.9942 (sym64) | **0.996434** (least-squares encoder) | ≥ 0.9960 | **PASS** |
| Semantic Degeneration (! loops, 512 tok) | observed in low-bit era | **NOT MEASURED** — no 512-token loop exists on this pipeline | 0 loops | **NOT MEASURED** |

---

## 2. Why "98.3 % in fence wait" does not mean "98.3 % removable"

The audit reports `host_wait` as a share of *host wall time*, which invites the reading that the host
is idle. The batched-submit probe settles it: the same 28 real dispatches issued from one submit still
take **90,273 µs** to complete. The GPU is busy for essentially all of it.

Two further pieces of evidence point at the real cause:

* **Achieved bandwidth, 6.43 GB/s.** 20.75 MB per layer ÷ 3.226 ms. The *CPU* path on this same host
  achieves 17.5 GB/s. The GPU path is 2.7× slower than the CPU's memory system — so it is not DRAM-width
  bound, it is bound by something structural (per-layer barrier/flush plus host-coherent readback).
* **GPU timestamps:** shader 44.4 µs vs barrier+flush 263.7 µs per layer. The arithmetic is nearly free;
  the synchronisation *inside* the layer is not. (The tick→ns conversion is invalid on this device —
  measured tick-span/wall ratio 0.09 — so only the *ratio* between those two columns is trustworthy,
  and the report says so rather than converting.)

Consequently: implementing the full ping-pong `DEVICE_LOCAL` pipeline would preserve the wall time.
**It was not implemented, on the strength of this measurement** — spending a session on a rewrite whose
payoff is bounded at 0.1 % would violate the mandate's own zero-invention rule more seriously than
declining it.

What *would* attack the measured bottleneck (in order of expected value, none implemented):

1. **One barrier per layer instead of barrier+flush per dispatch pair** — the 85.6 % barrier share is
   the largest single target.
2. **`DEVICE_LOCAL` accumulation with a single copy-out per token**, removing the host-coherent readback
   from the per-layer path (`copy_out` measures only 34.8 µs, but the flush cost hides in the barrier
   column).
3. **Larger workgroups / fewer, wider dispatches** per layer.
4. Only then, if 1–3 land, is single-submit worth anything — and by construction it caps at 0.1 %.

---

## 3. What was actually built for this audit

One additive, explicitly-scoped instrument — `VulkanInt4Executor::probe_batched_submit(layers, iters)`
in `crates/versorc-core/src/hal/vulkan.rs`:

* submits every requested layer's **pre-recorded** command buffer inside **one** `vkQueueSubmit`, waits
  once, and returns mean submit/fence-wait time;
* it is labelled in code and in the CLI output as **TIMING ONLY** — because every layer command buffer
  was recorded against the same `x_in`/`y_hot` buffers, the accumulated result is numerically
  meaningless (all layers read the same activation and write the same output slot). No number derived
  from it is reported as a result; only the timing is;
* wired into `versorc-audit profile-dispatch`, which now prints the per-layer vs batched comparison and
  the removable fraction.

Nothing else was changed. No shader, no container format, no engine path. `RUSTFLAGS="-D warnings"`
build is clean.

**Not implemented, deliberately:** the full single-submit ping-pong executor (per-layer descriptor sets
with alternating `x`/`y` bindings, two `DEVICE_LOCAL` activation buffers, barrier recording between
layers), the homogeneous `VrcAsym64` container path, and the 512-token degeneration loop. §2 gives the
measured reason for the first; the second and third are unstarted rather than sampled.

---

## 4. Per-lane diagnostics (why each target sits where it does)

| Lane | Measured | Bound by |
| :--- | :--- | :--- |
| GPU shader arithmetic | 44.4 µs/layer | not the bottleneck (1.4 % of layer) |
| GPU barrier/flush | 263.7 µs/layer (85.6 % of GPU span) | **the real target** |
| Host submit call | 20.5–28.2 µs/layer | already negligible |
| Host fence wait | 3,211–3,275 µs/layer | GPU execution, not idle spin |
| Batching all 28 submits | saves 51.8 µs, or costs 251.3 µs | **noise around 0 %** |
| Data movement | 6.43 GB/s achieved vs 17.5 GB/s measured on the CPU path | structural, not width |

---

## 5. Uncompromising verdict

**Physically eliminated by this architecture on this machine: nothing.** The one thing the directive
proposed to eliminate — per-layer submission overhead — was measured at **0.1 % of the token budget**,
so eliminating it changes nothing that can be observed outside noise.

**Already satisfied before the directive:** `ru_majflt ≈ 0` (8 in 476 real dispatches) and
`RssAnon = 20.7 MiB`. These were never bottlenecks on this path; the 3,600 MiB figure they were compared
against was `ru_maxrss`, i.e. the container's file-backed pages, not heap.

**Strictly bound by the physical envelope:** the throughput and per-layer latency targets. 0.45–0.50
ms/layer requires **41–46 GB/s** of sustained weight streaming; this host has never demonstrated more
than **17.5 GB/s**, and the GPU path currently achieves **6.43 GB/s**. Even a perfect pipeline that hit
the host's best-ever bandwidth would land at **~1.19 ms/layer ≈ 30 tok/s** — still 2× short of the
0.45 ms target and below the 40–50 tok/s goal. **The gap is not architectural; it is the memory system
and the per-layer barrier structure.**

**Still open, honestly:** end-to-end cosine on this path is **0.974234**, below the 0.985 gate, and no
512-token degeneration measurement exists. Neither was addressed by this audit, and neither can be
claimed as passing.

---

## 6. Repository state at audit time

`git status` shows two paths this audit did not touch and did not commit:

```
 M explanations/08_reports_and_audits/README.md
?? explanations/08_reports_and_audits/VERSORC_STRATEGIC_POSTMORTEM_AND_PRODUCT_BLUEPRINT.md
```

They are left exactly as found; whoever created them owns them.
