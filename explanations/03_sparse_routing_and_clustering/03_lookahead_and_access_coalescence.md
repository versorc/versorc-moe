# Speculative Lookahead Predictor and Memory Access Coalescence

> **STATUS — ARCHIVED — coalescer moved out.** `access_collapse` now lives in `crates/versorc-core/src/archive_legacy/` behind the `experimental_collapse` feature; the prefetch branch that used it is unreachable for a 100 % INT4 container.


## 1. Autoregressive Temporal Locality in LLMs

During sequential autoregressive generation, consecutive tokens exhibit high semantic persistence. A neuron cluster activated at token $t$ has an empirically high probability of remaining active or activating related semantic clusters at token $t+1$.

VersorC exploits this temporal inertia via a **Speculative Lookahead Predictor** combined with **Infinite Impulse Response (IIR) Filtering**.

### 1.1. First-Order IIR Momentum State

For each layer $l$, the runtime maintains an exponential moving average of cluster activation energies:
$$S_{l, t} = \lambda \cdot S_{l, t-1} + (1 - \lambda) \cdot A_{l, t}$$
where:
- $A_{l, t} \in \mathbb{R}^M$ is the vector of raw cluster activations observed at token $t$.
- $\lambda \in [0.70, 0.95]$ is the forgetting factor (default $\lambda = 0.85$).
- $S_{l, t}$ serves as an anticipatory prior for the routing selection at token $t+1$.

### 1.2. Speculative Cache Line Prefetching

Before the CPU begins computing token $t+1$:
1. The top predicted cold clusters according to $S_{l, t}$ are speculatively loaded into the CPU L2/L3 cache hierarchy using hardware prefetch instructions (`_mm_prefetch` with `_MM_HINT_T0`).
2. When the actual token arrives, the required weight superblocks reside already in high-speed cache, reducing memory access latency from ~70 ns (DDR5 DRAM) to ~4 ns (L2 cache).
3. If the prediction is a false positive, the unneeded cache lines are naturally replaced with zero side-effects.

---

## 2. Memory Access Collapse and Non-Temporal Streaming

Standard memory reads pollute the L1 data cache with transient weight tensors that will not be reused until the next token pass.

VersorC enforces **Memory Access Collapse**:
1. **Contiguous Block Packing:** Superblocks are packed such that all 256 neuron rows in a cluster are stored consecutively in physical memory.
2. **Non-Temporal Streaming (`_mm256_stream_si256`):** Down-projection outputs are written directly to system RAM bypassing the cache hierarchy (`NT stores`), preventing cache pollution.
3. **Zero Dynamic Allocation:** All scratchpads, probe buffers, and accumulator arrays are pre-allocated once inside `RuntimeScratchpad` during engine initialization.
