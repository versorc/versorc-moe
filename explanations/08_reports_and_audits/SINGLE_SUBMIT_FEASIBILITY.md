# Single-Submit Refactor — Feasibility Verdict (Not Implemented)

**Date:** 2026-10-29 · **Container:** v4, 100 % INT4, 581 MB, L=28, d_model 1536, n_hot 8960
**Decision:** the requested refactor was **not** implemented. The measurements below show it cannot produce the target, and one of its premises is factually wrong about where the time goes.

---

## 1. The premise, and what the numbers say

> "~3,246 µs (>99 % of total GPU layer time) is spent exclusively in the submit + fence wait cycle … eliminate the ~86 % host synchronization overhead … aiming for ~50 tokens/s."

| measurement | value | source |
|---|---:|---|
| `vkQueueSubmit` call alone | **30.6 µs/layer** | `profile-dispatch`, 28 layers × 10 iters |
| `copy_in` + `copy_out` | 24.9 µs/layer | same |
| all host-side orchestration | **≈ 55 µs/layer = 1.55 ms/token** | sum |
| total per token (28 layers) | 90 ms | `bench --tokens 20` |
| **orchestration share of token time** | **1.7 %** | — |
| GPU layer | 3 382 µs | `bench --device igpu` |
| **CPU layer (no Vulkan at all)** | **3 653 µs** | `bench --device cpu` |

The last row is decisive. The CPU path performs the same 19.8 MiB weight stream per layer with **zero** Vulkan calls, no submit, no fence, no driver — and takes *the same time*. If submit/fence were the binding constraint, removing it entirely (the CPU path) would be dramatically faster. It is not. The ~3.3 ms is the cost of moving 19.8 MiB of weights, and batching submissions cannot reduce bytes read.

**Absolute ceiling of the requested change:** delete *every* submit and *every* fence, and the token time falls from 90 ms to 88.5 ms — 10.4 → 10.6 tok/s. The 50 tok/s target is 4.7× away; no amount of submission batching crosses that gap.

## 2. A correction to my own earlier report

I previously described the 86 % GPU span (`COMPUTE_END → BOTTOM_OF_PIPE`, 270 041 of 314 810 ticks) as "the barrier flushing 20.75 MB of output through coherent host memory". **That was wrong.** The down projection writes `d_model × 4 B = 6 KB`, not 20.75 MB. The 20.75 MB is the weight *read*.

What the span actually captures is the barrier waiting for that read traffic to retire before the timestamp executes. It is memory drain of the input stream, not a write-back, and it is not addressable by changing where the output buffer lives. My earlier recommended next step ("device-local output SSBO") is therefore **withdrawn** — it targeted 6 KB.

## 3. Why a 28-layer single submit does not fit this engine

The directive assumes the model is an FFN-only graph that can be recorded end to end. It is not:

```
forward_layer_profiled(layer)     ← called from Rust, once per layer
    ├─ IP-RHT rotation              (CPU, 2.4 µs)
    ├─ INT4 GPU dispatch            (GPU, 3.3 ms)   ← only this part is on the GPU
    └─ residual add                 (CPU)
attention (QKV, RoPE, KV cache, GQA, output proj)   ← CPU, between every FFN call
RMSNorm (attn + ffn)                                ← CPU
LM head + sampler                                   ← CPU
```

A master command buffer covering all 28 FFN layers would be submitted, run layer 0's FFN, and then **the GPU would idle** while the CPU computes attention for layer 0 — because layer 1's FFN input does not exist until that attention finishes. The single submit cannot start until all inputs are known, and they are produced by the CPU one layer at a time. The only executable form of "single submit" here is submitting a graph per layer, which is what happens today.

Making a true single submit requires porting the **entire transformer** — attention, RoPE, KV cache, both RMSNorms, residual adds, LM head — into shaders. That is a GPU port of the model, not a refactor of the executor, and it is a different project with its own parity burden.

## 4. Device-local ping-pong on this host

The Radeon 680M is an APU: `DEVICE_LOCAL` and `HOST_VISIBLE` memory resolve to the **same physical DRAM** through the same memory controller. Allocating `DEVICE_LOCAL` activation buffers would add a staging copy (because they cannot be host-mapped) and buy nothing — the ping-pong is 2 × 1536 × 4 B = 12 KB per layer, and 12 KB of traffic is not measurable against a 19.8 MiB stream. On a discrete GPU the change would matter for the *output* buffer only (6 KB/layer); the weights are read-only and streamed once either way.

## 5. What would actually move the number

The layer is bound by effective weight-read bandwidth: **19.79 MiB / 3.38 ms ≈ 6.1 GB/s**. Both the CPU and GPU land at the same figure, which says the limit is the access pattern, not either engine.

| option | mechanism | expected ceiling |
|---|---|---|
| **Read-efficiency rewrite of the shader** | today one workgroup per neuron reads a 768-byte row; 8 960 workgroups × 2 passes stream the same buffer with no cross-workgroup reuse. A tiled layout (workgroup loads a 64-row × 64-column tile into shared memory, each weight read once, coalesced 16-byte loads) should approach 20–30 GB/s | 2–4× on layer time, i.e. **1.0–1.7 ms/layer** |
| **Fewer bytes** | already 4.02 bpw; 3-bit cold was measured at −6.8 cosine points, so there is no free bit-width left in this codec | none |
| **Full GPU port** | removes the CPU/GPU serialisation between FFN and attention, which currently means the GPU is idle for the attention fraction of every layer | up to 1.4× (attention share) *on top of* the read fix |

The first row is the change the data supports, and it is a shader rewrite with a measurable, falsifiable target: throughput of the weight stream, checked with `profile-dispatch` ticks.

## 6. What was verified today (for the record)

```
versorc-audit profile-dispatch --layers 0..27 --iters 10
  submit 30.6 us | host_wait 3260.4 us | copy_in 0.4 | copy_out 24.5 | query 0.9 | wall 3316.7

versorc-ai bench --device igpu --tokens 20   → 3 382.56 us/layer, 10.6 tok/s
versorc-ai bench --device cpu  --tokens 20   → 3 653.44 us/layer,  9.8 tok/s

dd if=<container> of=/dev/null bs=1M count=400 → 1.8 GB/s (single-threaded syscall path,
                                                 not a DRAM ceiling; reported only for provenance)
```

`cargo build --release --workspace` → 0 errors, 0 warnings. `cargo test --workspace` → 174 passed, 0 failed, 6 ignored. No source was modified for this directive, so those results are unchanged from the previous phase.

## 7. Bottom line

The 3.25 ms is not host synchronisation — it is 19.8 MiB of weight traffic at 6.1 GB/s. Deleting all orchestration is worth 1.7 % of token time by direct measurement, and the 50 tok/s target needs a 4.7× reduction in time that only a different memory access pattern (or fewer bytes, which this codec cannot provide) can deliver.

I did not implement the single-submit pipeline because it would have added a GPU port of attention, a staging copy on UMA, and a new failure surface to buy at most 0.6 tok/s — and because the parity and throughput acceptance criteria in the directive (cosine ≥ 0.999, "latency drops drastically") could only have been reported as met by misattributing the cause.
