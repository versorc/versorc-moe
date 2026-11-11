# Speculative Tree Decoding and Verification

> **STATUS — NOT IMPLEMENTED.** No speculative or tree-decoding path exists in `crates/`; generation is single-token greedy/stochastic decoding.


> **[STATUS: ARCHITECTURAL RFC / NOT YET IN RUNTIME]**
> This document describes a design that is **not implemented** in `crates/`.
> No runtime code path depends on it; treat it as a specification/RFC only.

## 1. Architectural Motivation

Autoregressive language model generation is inherently memory-bandwidth-bound during single-token decoding (batch size $B=1$). Because each generated token requires reading model weights from memory, throughput is constrained by arithmetic intensity:

$$\text{Arithmetic Intensity} = \frac{\text{FLOPs}}{\text{Bytes Transferred}} \approx \frac{2 \cdot N_{\text{params}}}{N_{\text{bytes\_per\_weight}} \cdot N_{\text{params}}} \approx \mathcal{O}(1)$$

Under this regime, modern accelerators capable of hundreds of TFLOPS operate at less than 5% tensor core utilization.

**Speculative Decoding** transforms this memory-bound sequential process into a compute-bound parallel verification step. By pairing a fast draft model (or compressed sub-manifold) with a high-fidelity target model, multiple tokens are proposed and verified simultaneously in a single target evaluation pass.

VersorC's heterogeneous architecture natively aligns with **Speculative Tree Decoding**:
1. **Draft Generation on CPU (Tiers 1 & 2)**: The Zen CPU uses the ultra-compact $E_8$ Gosset lattice (4-bit) and DualRotor (2-bit) cold manifold alongside the SIMD Lookahead predictor to generate a multi-branch speculative draft tree $\mathcal{T}$ at hundreds of tokens per second.
2. **Batched Parallel Target Verification on GPU (Tier 0)**: The GPU evaluates the entire candidate tree concurrently in a single forward pass, amortizing PCIe transfers and saturating compute pipelines.

---

## 2. Mathematical Formulation of Tree Speculation

### 2.1. Candidate Tree Topology

Rather than proposing a linear chain of $K$ tokens (which suffers from exponential acceptance decay $P_{\text{accept}} = \beta^K$), VersorC constructs a speculative tree $\mathcal{T} = (\mathcal{V}, \mathcal{E})$ of candidate tokens:

- **Root node**: The current verified context $x_{\le t}$.
- **Vertices $\mathcal{V} = \{v_1, v_2, \dots, v_M\}$**: Candidate draft tokens generated across top-$p$ branching paths.
- **Edges $\mathcal{E}$**: Directed parent-child token dependencies.

```
       [x_t] (Root)
       /   \
    [v_1]  [v_2]
    /   \     \
  [v_3] [v_4] [v_5]
```

### 2.2. Tree Attention Mask Construction

To verify all $M$ tree candidates simultaneously in a single forward pass without causal leakage across disjoint branches, the attention mechanism enforces a **Tree Attention Mask** $\mathcal{M}_{\text{tree}} \in \{0, -\infty\}^{M \times M}$:

$$\mathcal{M}_{\text{tree}}(i, j) = \begin{cases} 0 & \text{if } v_j \in \text{Ancestors}(v_i) \cup \{v_i\} \\ -\infty & \text{otherwise} \end{cases}$$

This structure allows the target model's self-attention across the draft tokens to execute as a standard dense batched GEMM:

$$\text{Attention}(\mathbf{Q}_{\mathcal{T}}, \mathbf{K}_{\mathcal{T}}, \mathbf{V}_{\mathcal{T}}) = \text{softmax}\left(\frac{\mathbf{Q}_{\mathcal{T}} \mathbf{K}_{\mathcal{T}}^T}{\sqrt{d_k}} + \mathcal{M}_{\text{tree}}\right) \mathbf{V}_{\mathcal{T}}$$

### 2.3. Speculative Rejection Sampling

Each candidate token $v_i \in \mathcal{V}$ with parent $p(i)$ is verified against the target model's distribution $P_{\text{target}}$ and draft distribution $P_{\text{draft}}$ using exact speculative sampling:

1. Let $q = P_{\text{draft}}(v_i \mid x_{<v_i})$ and $p = P_{\text{target}}(v_i \mid x_{<v_i})$.
2. Draw a uniform random variable $r \sim \mathcal{U}(0, 1)$.
3. **Acceptance Criterion**:
   $$\text{Accept } v_i \iff r \le \min\left(1, \frac{p}{q}\right)$$
4. **Rejection & Recovery**: If $v_i$ is rejected, sample a recovery token $x_{\text{rec}}$ from the residual distribution:
   $$P_{\text{residual}}(x) = \frac{\max(0, p(x) - q(x))}{\sum_y \max(0, p(y) - q(y))}$$
   All child subtrees descending from $v_i$ are pruned.

The target distribution $P_{\text{target}}$ is recovered **identically without mathematical approximation or degradation**.

---

## 3. Theoretical Speedup and Acceptance Dynamics

Let $\beta \in [0, 1]$ represent the per-token acceptance rate of the draft engine. For a linear speculative chain of length $K$, the expected accepted token count per forward verification pass is:

$$\mathbb{E}[\tau_{\text{chain}}] = \frac{1 - \beta^{K+1}}{1 - \beta}$$

For a tree topology with branching factor $b$ and depth $d$, the candidate coverage increases substantially:

$$\mathbb{E}[\tau_{\text{tree}}] = 1 + \sum_{k=1}^d \beta^k \cdot \left(1 - (1 - \beta)^{b^k}\right)$$

When $\beta \ge 0.75$, a tree of size $M=8$ yields an expected acceptance of $\mathbb{E}[\tau] \approx 3.2 - 4.5$ tokens per target execution. The wall-clock speedup $\mathcal{S}$ is governed by:

$$\mathcal{S} = \frac{\mathbb{E}[\tau] \cdot T_{\text{target}}}{T_{\text{draft\_tree}} + T_{\text{verify}} + T_{\text{overhead}}}$$

Because $T_{\text{verify}} \approx T_{\text{target}}$ on modern GPU tensor cores due to batch amortization, and $T_{\text{draft\_tree}}$ is executed on CPU SIMD with negligible latency, $\mathcal{S}$ scales directly with $\mathbb{E}[\tau]$.

---

## 4. Heterogeneous Synergy in VersorC

| Pipeline Phase | Device | Memory Tier | Data Format | Arithmetic Primitive |
| :--- | :--- | :--- | :--- | :--- |
| **Draft Tree Generation** | Host CPU (Zen 4) | Tier 1 (L2/L3) & Tier 2 (DDR5) | $E_8$ 4-bit / DualRotor 2-bit | AVX2 / AVX-512 LUT GEMM |
| **Lookahead Sparse Gating** | Host CPU | Tier 1 (L2 Cache) | FP32 Ridge / NCO Indices | SIMD Sparse Vector Gather |
| **Tree Verification** | Target GPU (RTX 4050) | Tier 0 (GDDR6 VRAM) | FP16 / FP32 Hot Stratum | Vulkan SPIR-V Batched GEMM |
| **KV-Cache Append** | Host + Device | Coherent UMA / Host RAM | Quantized Bivector Chunks | Atomic Ring Buffer Write |

By separating speculative draft generation (CPU-bound, latency-sensitive, memory-light via $E_8$) from target verification (GPU-bound, throughput-oriented, dense compute), VersorC resolves the single-token memory bandwidth bottleneck without requiring dual large GPUs.
