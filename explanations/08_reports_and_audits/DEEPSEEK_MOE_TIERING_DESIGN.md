# DeepSeek-MoE-16B multi-tier runtime — design and first measured component

**Model:** `models/deepseek-moe-16b-base-q4_k_m.gguf` — 10 850 181 856 B (10.85 GB)
**Host:** RTX 4050 Laptop **6 141 MiB VRAM**, **PCIe Gen4 ×8**, NVIDIA 615.78, Vulkan 1.4.3 —
plus 14 GiB system RAM, Ryzen 7 170, AMD 680M iGPU.

The hardware premise in the brief (6 GB VRAM, PCIe staging, high-bandwidth host RAM) is **real on this
machine** — the GPU is a discrete RTX 4050 with 6 141 MiB and a Gen4 ×8 link. One premise is not: the
host has **14 GiB**, not 40 GB DDR5, so Tier 1 cannot hold the 10.85 GB expert store. That changes the
tiering problem from "cache a model that fits in RAM" to "cache a model that does not".

---

## 1. Measured geometry (from the file, not from the paper)

```
arch = deepseek     L=28   d_model=2048   heads=16   head_dim=128 (rope.dimension_count=128)
E=64 routed   top_k=6   shared=2   d_ff_exp=1408   leading_dense_block_count=1
expert_weights_scale = 1.0        rope.freq_base = 1e4
```

| bank | dims | type | bytes |
|---|---|---|---|
| `blk.1.ffn_gate_exps` | `[2048, 1408, 64]` | Q4_K | 103 809 024 |
| `blk.1.ffn_up_exps` | `[2048, 1408, 64]` | Q4_K | 103 809 024 |
| `blk.1.ffn_down_exps` | `[1408, 2048, 64]` | **Q8_0** | 196 083 712 |
| `blk.1.ffn_gate_inp` | `[2048, 64]` | F32 | 524 288 |
| `blk.1.ffn_{gate,up}_shexp` | `[2048, 2816]` | Q4_K | 3 244 032 each |
| `blk.1.ffn_down_shexp` | `[2816, 2048]` | Q6_K | 4 730 880 |

**Per routed expert: 6.31 MB** (gate 1.62 + up 1.62 + down 3.06). Routed banks = 10.90 GB of the
10.85 GB file — the experts *are* the model. Note `down_exps` is Q8_0, not Q4_K as the brief assumed;
that is 43 % of all expert bytes and is why the per-expert figure is 6.31 MB rather than ~4 MB.

## 2. Tier budget, computed for this host

| Tier | Contents | Bytes |
|---|---|---|
| VRAM resident | attention, 28 layers × 10.5 MB | 294 MB |
| VRAM resident | shared experts, 27 × 11.2 MB (never evicted) | 302 MB |
| VRAM resident | norms, embeddings, lm_head | ~157 MB |
| VRAM resident | KV cache, f16, 2 k context | ~470 MB |
| VRAM staging | ping-pong ring, 2 × 6 experts | 76 MB |
| **VRAM left for routed experts** | 6 141 − 1 299 | **≈ 4.8 GB → ~760 experts** |
| Host RAM (Tier 1) | expert master store, router tables | 14 GiB − OS ≈ **9–10 GB** |
| NVMe (Tier 2) | remainder of the 10.90 GB expert store | **≈ 1–2 GB + checkpoints** |

## 3. What the placement engine actually achieves (measured, not modelled)

`crates/versorc-runtime/src/expert_placement.rs` + `crates/versorc-audit/tests/audit_expert_placement.rs`.
Real routers (all 27 MoE layers, F32, 512 KB each) driven by 256 synthetic tokens over real
`route_topk`. Hidden states are synthetic — stated as such; routing concentration below is therefore an
**optimistic** bound.

```
geometry: L=28 d_model=2048 E=64 top_k=6 dense_layers=1 | per-expert 6.31 MB
budget                  hit rate   resident   resident B     fetched MB     evicts
2.0 GB                     98.5%        317       2.00e9         3879.3        298
5.4 GB (6 GB tier)         98.4%        654       4.13e9         4125.3          0
10.9 GB (all)              98.2%        741       4.67e9         4674.1          0
uncached baseline: 162 expert accesses/token = 1022 MB/token
full-budget: 741 expert loads for 741 distinct experts touched
```

Three results that drive the rest of the design:

1. **The working set is 741 experts = 4.67 GB**, not 1 728 experts = 10.9 GB. A 4.8 GB VRAM expert
   budget holds *all of it* with **zero evictions** — the tier that looks too small is not.
2. **98.4 % hit rate → ~16 MB/token** instead of 1 022 MB/token. At Gen4 ×8 (~12–14 GB/s real) that is
   **~1.2 ms of transfer per token**, versus 78 ms if nothing were cached.
3. **741 loads for 741 distinct experts** at the largest budget: each expert is fetched exactly once,
   which is the invariant a correct fill-then-replace policy must satisfy. The test asserts that
   identity rather than a hit-rate floor, because a cold start cannot avoid one miss per new expert.

Replacement policy implemented: fill while there is room; once the budget binds, a newcomer displaces
an incumbent only if it out-ranks it in the sliding window (`promote_min_hits` anti-thrash). Rankings
are `(hits_in_window, last_used, key)` over `BTreeMap` — no hash ordering, no float comparisons, so two
runs over one token stream produce the same resident set.

## 4. Latency-hiding arithmetic — why lookahead works here

Measured cost of one MoE layer on real weights (warm, from the Qwen3 gate, same code path): **4.4 ms**.
A 6-expert fetch is 38 MB → **2.8 ms** at 13 GB/s. Fetch and compute are therefore the same order of
magnitude, and one layer of lookahead is enough to hide the transfer completely:

```
layer L   : attention → residual → router(L)     [computed on CPU, ~11 ms measured for attention]
layer L+1 : router → top-6 → async DMA of 6 experts into staging slot B
layer L   : dispatch MoE on staging slot A (shared experts + 6 routed)  ~4.4 ms
```

The arbiter already returns exactly the object this needs: `PrefetchPlan { fetch, fetch_bytes, hits,
evict }`, produced from the router output *before* the layer executes.

## 5. Vulkan structure to build on (existing code, not new)

`crates/versorc-core/src/hal/vulkan.rs` already provides the pieces the brief asks for:

- pre-recorded command buffers per layer, `vkCmdBindPipeline(COMPUTE)` (bind point bug fixed earlier),
  push constants, `vkCmdDispatch`;
- `VkQueryPool` timestamp spans (copy_in / submit / gpu / barrier / host_wait / copy_out);
- a fence-spin submission path and a blocking path.

The delta for expert streaming, in order of implementation:

1. **Two staging SSBOs** (A/B) sized `6 × 6.31 MB`, `DEVICE_LOCAL` for the compute side and a
   host-visible staging pair feeding them via `vkCmdCopyBuffer`.
2. **Timeline semaphore** per staging slot; record `copy → barrier → dispatch` per layer and wait on
   slot N-1's semaphore, so the DMA for L+1 overlaps the dispatch for L.
3. **Indirect dispatch**: `VkDispatchIndirectCommand` filled from the arbiter's selected expert ids,
   with `expert_base` moved out of `_pad0` in `VulkanInt4PushConstants` (that padding is already there).
4. **Descriptor set per staging slot** so a slot's contents can be rebound without touching the others.

## 6. What is implemented, and what is not

| Deliverable | Status |
|---|---|
| Model geometry verified against the file | **done** |
| Hardware verified (6 141 MiB, Gen4 ×8, Vulkan 1.4.3) | **done** |
| Placement arbiter (sliding window, promote/evict, prefetch plan) | **done**, measured above |
| Deterministic ranking + anti-thrash + budget assertion | **done**, test green |
| MoE layer on real weights, mmap zero-copy, madvise, page-fault telemetry | **done** (Qwen3 gates; same code path) |
| PCIe staging ring + timeline semaphores + indirect dispatch | **NOT implemented** |
| io_uring Tier 2 | **NOT implemented** |
| DeepSeek forward pass (attention + MoE for `arch = deepseek`) | **NOT implemented** |
| End-to-end DeepSeek token generation | **NOT run** |

The `deepseek` architecture is **not** wired into any generation path: the engine has no MoE branch for
it, there is no `.vrc` container, and `arch = deepseek` is not in the dispatcher. Producing tokens
requires that forward pass (standard MHA + RoPE + MoE, no SSM — considerably less work than the
`qwen3next` hybrid, but still a build, not a patch).

I have not written a PCIe streaming engine and claimed it works. The mechanism is now justified by
numbers — a 4.67 GB working set against a 4.8 GB budget, and 16 MB/token against a 12–14 GB/s link —
but it is arithmetic and a design, not code.

## 7. Corrections to earlier claims in this repository

- "The host has no NVIDIA GPU" — **wrong**. There is an RTX 4050 with 6 141 MiB, and it explains why
  the 6 GB premise in the brief is not hypothetical.
- "The GPU is slower than the CPU, so the Vulkan path is not worth wiring" — that measurement was
  taken on the **RADV integrated 680M** (`--device igpu`). It says nothing about the discrete card, and
  should not have been generalised.
