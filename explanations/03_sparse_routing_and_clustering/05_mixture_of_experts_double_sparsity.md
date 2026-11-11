# Mixture of Experts (MoE) Double Sparsity Architecture

> **STATUS — PARTIAL — types and parsers only.** `TransformerConfig` parses the MoE keys, `expert_shape()` maps 3-D banks, `route_topk` and `ExpertRegistry` are implemented and tested — but no MoE model has been executed: no local GGUF carries `ffn_*_exps.weight`, and there is no indirect-dispatch path.


> **[STATUS: ARCHITECTURAL RFC / NOT YET IN RUNTIME]**
> This document describes a design that is **not implemented** in `crates/`.
> No runtime code path depends on it; treat it as a specification/RFC only.

## 1. Architectural Synergy: Structural and Neuronal Double Sparsity

In standard dense Transformers, feed-forward (FFN) layers evaluate the entire neuron manifold for every token. In **Mixture of Experts (MoE)** architectures, model capacity is decoupled from per-token computation: a learned gating network (the router) dynamically directs each token to a sparse subset of specialized sub-networks ("experts"):

- **Structural Sparsity (MoE Level 1)**: For an architecture with $E$ experts, only $K \ll E$ experts (typically $K=2$ out of $E=8$ or $E=64$) are activated per token. The remaining $E - K$ experts remain uncomputed.
- **Neuronal Sparsity (VersorC Level 2)**: Within each activated expert $e \in \text{TopK}$, VersorC applies its asymmetric dual-stratum decomposition:
  - **15% Hot Stratum**: High-frequency neurons permanently resident in local GPU VRAM (**Tier 0**), evaluated via dense FP16/FP32 tensor operations.
  - **85% Cold Manifold**: Compressed by **13.93x** into the Gosset $E_8$ lattice (4-bit down projection) and Clifford DualRotor (2-bit gate/up) stored in host DRAM (**Tier 2**), decompressed on-the-fly in CPU L1d cache via vectorized table lookups (`VPSHUFB`).

```
                    [ Input Token Activation x_t ]
                                   │
                                   ▼
             [ MoE Router Matrix (Dense, resident in L1d) ]
                                   │
                    Top-K Routing Softmax (e.g. K=2 of 8)
                                   │
         ┌─────────────────────────┴─────────────────────────┐
         ▼                                                   ▼
  [ Selected Expert e_1 ]                             [ Selected Expert e_2 ]
  ├── Hot Stratum (15% VRAM): GPU SIMD               ├── Hot Stratum (15% VRAM): GPU SIMD
  └── Cold Manifold (85% DRAM): E8 AVX2               └── Cold Manifold (85% DRAM): E8 AVX2
         │                                                   │
         └─────────────────────────┬─────────────────────────┘
                                   │
                                   ▼
               Weighted Expert Combination: y = Sum(p_e * y_e)
                                   │
                                   ▼
                     [ Next Layer / Residual Sum ]
```

This **Double Sparsity** architecture delivers multiplicative memory and compute reduction: a nominal 30B–50B MoE model executes with the arithmetic cost of a 3B model and the memory footprint of a 4B model, fitting natively inside consumer GPUs (6 GB–8 GB VRAM).

---

## 2. GGUF Tensor Layout for MoE Architectures

Standard dense GGUF models store 2D weight matrices for each layer $l$:
- `blk.L.ffn_gate.weight` ($[d_{\text{ff}}, d_{\text{model}}]$)
- `blk.L.ffn_up.weight` ($[d_{\text{ff}}, d_{\text{model}}]$)
- `blk.L.ffn_down.weight` ($[d_{\text{model}}, d_{\text{ff}}]$)

MoE models (such as Mixtral, Qwen2.5-Coder-MoE, or DeepSeek-V2/V3) store 3D weight tensors grouping all $E$ experts alongside a separate 2D router gate:

| Tensor Identifier | Dimensions | Physical Role in VersorC |
| :--- | :--- | :--- |
| `blk.L.ffn_gate_inp.weight` | $[E, d_{\text{model}}]$ | **MoE Router**: Kept uncompressed in CPU L1d cache ($\le 64\text{ KiB}$). |
| `blk.L.ffn_gate_exps.weight` | $[E, d_{\text{ff\_exp}}, d_{\text{model}}]$ | **Expert Gate Weights**: Decomposed into Hot FP32 (VRAM) + Cold DualRotor (DRAM). |
| `blk.L.ffn_up_exps.weight` | $[E, d_{\text{ff\_exp}}, d_{\text{model}}]$ | **Expert Up Weights**: Decomposed into Hot FP32 (VRAM) + Cold DualRotor (DRAM). |
| `blk.L.ffn_down_exps.weight` | $[E, d_{\text{model}}, d_{\text{ff\_exp}}]$ | **Expert Down Weights**: Decomposed into Hot FP32 (VRAM) + Cold $E_8$ Gosset Nibbles. |

---

## 3. Mathematical Formulation of the MoE Solver and Runtime

### 3.1. Routing and Top-K Selection

For an input vector $\mathbf{x}_t \in \mathbb{R}^{d_{\text{model}}}$, the router computes unnormalized gating logits $s_e$:

$$s_e = \mathbf{w}_{\text{gate\_inp}, e}^T \mathbf{x}_t, \quad \forall e \in \{1, \dots, E\}$$

The active expert set $\mathcal{E}_K \subset \{1, \dots, E\}$ with $|\mathcal{E}_K| = K$ is selected via Top-$K$ filtering:

$$\mathcal{E}_K = \text{TopK}(\{s_1, \dots, s_E\}, K)$$

The normalized routing weights $p_e$ are computed via softmax over the selected set:

$$p_e = \frac{\exp(s_e)}{\sum_{j \in \mathcal{E}_K} \exp(s_j)}, \quad \forall e \in \mathcal{E}_K$$

Unselected experts ($e \notin \mathcal{E}_K$) have $p_e = 0$ and are bypassed entirely with **zero memory transactions and zero floating-point operations**.

### 3.2. Generalized Assignment Problem (GAP) across Experts

In dense models, the ILP Knapsack solver optimizes decision variables $u_{i, l} \in \{0, 1\}$ for neuron $i$ in layer $l$. For MoE architectures, the optimization space expands to $u_{i, l, e} \in \{0, 1\}$ for neuron $i$ in expert $e$ of layer $l$:

$$\max \sum_{l=1}^{L} \sum_{e=1}^{E} \sum_{i=1}^{d_{\text{ff\_exp}}} \pi_{l, e} \cdot I_{i, l, e} \cdot \left( T_{\text{DRAM}}(i, l, e) - T_{\text{VRAM}}(i, l, e) \right) \cdot u_{i, l, e}$$

subject to:
1. **Total Local VRAM Capacity Constraint**:
   $$\sum_{l=1}^{L} \sum_{e=1}^{E} \sum_{i=1}^{d_{\text{ff\_exp}}} u_{i, l, e} \cdot \text{Cost}_{\text{VRAM}}(i) \le C_{\text{VRAM}}$$
2. **Per-Expert Hot Ceiling ($25\%$)**:
   $$\sum_{i=1}^{d_{\text{ff\_exp}}} u_{i, l, e} \le 0.25 \cdot d_{\text{ff\_exp}}, \quad \forall l, \forall e$$
3. **Per-Expert Baseline Quota ($5\%$)**:
   $$\sum_{i=1}^{d_{\text{ff\_exp}}} u_{i, l, e} \ge 0.05 \cdot d_{\text{ff\_exp}}, \quad \forall l, \forall e$$

where:
- $\pi_{l, e} = \mathbb{E}[\mathbb{I}(e \in \mathcal{E}_K)]$ is the empirical prior activation probability of expert $e$ determined across a representative calibration dataset.
- Experts receiving high routing traffic ($\pi_{l, e} \gg 0$) receive higher VRAM quotas, whereas peripheral experts are assigned minimal hot capacity and reside almost entirely compressed in host DRAM.

### 3.3. Layer Output Reconstruction

For each active expert $e \in \mathcal{E}_K$, the output $\mathbf{y}_e$ is evaluated via the dual-stratum pipeline:

$$\mathbf{y}_e = \mathbf{y}_{e, \text{hot}} + \mathbf{y}_{e, \text{cold}}$$

$$\mathbf{y}_{e, \text{hot}} = \sum_{i \in \mathcal{H}_{l, e}} \left( \text{SiLU}(\mathbf{w}_{\text{gate}, i, e}^T \mathbf{x}_t) \cdot (\mathbf{w}_{\text{up}, i, e}^T \mathbf{x}_t) \right) \mathbf{w}_{\text{down}, i, e}$$

$$\mathbf{y}_{e, \text{cold}} = \sum_{c \in \mathcal{C}_{l, e}} \text{MADDNESS\_GEMM}(\mathbf{x}_t, \mathbf{W}_{\text{cold}, c, e}^{(E_8)})$$

The aggregated FFN layer output is the router-weighted sum:

$$\mathbf{y} = \sum_{e \in \mathcal{E}_K} p_e \cdot \mathbf{y}_e$$

---

## 4. Container Format Extensions for MoE

To maintain backward compatibility with existing dense models while supporting MoE architectures, `VrcHeader.reserved_flags` designates the execution topology:

- `VRC_FLAG_DENSE = 0x0000_0000`
- `VRC_FLAG_MOE   = 0x0000_0001`

When `VRC_FLAG_MOE` is set, `VrcLayerEntry` points to an array of $E$ expert descriptors:

```rust
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VrcMoeLayerHeader {
    pub n_experts: u32,
    pub top_k: u32,
    pub d_ff_exp: u32,
    pub router_offset: u64,
    pub router_bytes: u32,
    pub expert_table_offset: u64,
    pub _pad: [u8; 32],
}

#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VrcExpertEntry {
    pub expert_idx: u32,
    pub hot_neurons_count: u32,
    pub cold_clusters_count: u32,
    pub hot_block_offset: u64,
    pub cold_payload_offset: u64,
    pub hot_block_bytes: u32,
    pub cold_payload_bytes: u32,
    pub _pad: [u8; 24],
}
```

---

## 5. Engineering Implementation Roadmap

| Phase | Milestone | Deliverable |
| :--- | :--- | :--- |
| **Phase 1** | **Container Header Extension** | Integrate `VrcMoeLayerHeader` and `VrcExpertEntry` into `versorc-core::vrc` with 64-byte alignment verification. |
| **Phase 2** | **3D GGUF Tensor Parsing** | Extend `versorc-compiler::gguf_parser` to extract `blk.L.ffn_*_exps.weight` slices per expert. |
| **Phase 3** | **Per-Expert GAP Solver** | Update `tiering_solver.rs` to optimize $u_{i, l, e}$ weighted by router prior frequency $\pi_{l, e}$. |
| **Phase 4** | **MoE Dispatcher in Runtime** | Implement `forward_moe_layer` in `versorc-runtime::engine`, executing router evaluation in L1d and dispatching Top-K active experts concurrently. |
| **Phase 5** | **Empirical Validation** | Compile and evaluate a test slice of `Qwen3-Coder-30B-A3B-Instruct-abliterated` confirming double-sparsity acceleration. |
