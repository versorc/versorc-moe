# PowerInfer-Inspired Integer Linear Programming (ILP) Tiering Solver

> **STATUS — PARTIAL — legacy containers only.** The knapsack tiering solver runs when `--hot-ratio < 1.0`; the shipped container sets hot_ratio = 1.0, so tiering is a no-op there.


## 1. Mathematical Formulation of the Dynamic Tiering Problem

Rather than assigning hot neurons using an arbitrary fixed threshold (e.g., top 15% across all layers equally), VersorC implements an Ahead-Of-Time (AOT) **Multidimensional Knapsack / Integer Linear Programming (ILP)** solver inspired by PowerInfer (Song et al., 2024), modified for VersorC's 13.93x asymmetric cold compression.

### 1.1. Decision Variables

For each neuron $i \in \{1, \dots, d_{\text{ff}}\}$ across all transformer layers $l \in \{1, \dots, L\}$:
$$u_{i, l} \in \{0, 1\}$$
where:
- $u_{i, l} = 1$: The neuron is anchored in **Tier 0 (GPU VRAM)** as an uncompressed FP16/FP32 operator.
- $u_{i, l} = 0$: The neuron resides in **Tier 2 (Host DRAM)** as an $E_8P$ / DualRotor compressed operator.

### 1.2. Dynamic Activation Impact Metric ($I_{i, l}$)

The importance of each neuron is determined by its **Dynamic Activation Impact ($I_{i, l}$)** computed over a calibration manifold $\mathcal{M}$ using $N$ post-RMSNorm probes:
$$I_{i, l} = \frac{1}{N} \sum_{k=1}^{N} \left| \text{SiLU}(W_{\text{gate}}[i] \cdot x_k) \cdot (W_{\text{up}}[i] \cdot x_k) \right| \cdot \|W_{\text{down}}[:, i]\|_2$$

This metric combines two physical properties:
1. **Dynamic Energy:** $|\text{SiLU}(W_{\text{gate}} \cdot x) \cdot (W_{\text{up}} \cdot x)|$ measures activation magnitude under realistic token distributions.
2. **Residual Gradient Sensitivity:** $\|W_{\text{down}}[:, i]\|_2$ measures the Euclidean projection power returned into the transformer residual stream.

### 1.3. Objective Function

The objective is to maximize the avoided execution latency on the slower host memory bus:
$$\max \sum_{l=1}^{L} \sum_{i=1}^{d_{\text{ff}}} I_{i, l} \cdot (T_{\text{DRAM}}(i) - T_{\text{VRAM}}(i)) \cdot u_{i, l}$$
subject to:
$$\sum_{l=1}^{L} \sum_{i=1}^{d_{\text{ff}}} (12 \cdot d_{\text{model}}) \cdot u_{i, l} \le M_{\text{VRAM}}^{\text{budget}}$$

---

## 2. The 13.93x Asymmetric Cold Compression Advantage

In vanilla PowerInfer, cold neurons remain stored as dense FP16 weights (12 bytes/dim in SwiGLU). In **VersorC**, cold neurons are compressed to 0.86 bytes/dim ($E_8P$ 4-bit down rows + DualRotor 2-bit gate/up):

```
VRAM (u = 1):  [FP32 Gate (4B)] [FP32 Up (4B)] [FP32 Down (4B)]  = 12.00 bytes/dim
DRAM (u = 0):  [DualRotor (0.25B)] [DualRotor (0.25B)] [E8 (0.50B)] = 0.86 bytes/dim (13.93x less)
```

### 2.1. Layer-Variable Heterogeneous Stratification

Because early transformer layers exhibit dense activation patterns while deeper layers exhibit power-law sparsity:
- **Early Layers (0–4):** The ILP solver allocates more VRAM budget (~20–25% hot neurons), capturing high-frequency general activations.
- **Deeper Layers (18–27):** The ILP solver allocates less VRAM budget (~5–10% hot neurons), leaving sparse semantic neurons in the 13.93x compressed host DRAM.

### 2.2. Heterogeneous Balance Constraints

To preserve the dual-stratum execution topology:
1. **Minimum Quota per Layer:** Each layer is guaranteed at least 5% hot neurons to maintain active GPU execution.
2. **Maximum Ceiling per Layer:** Each layer caps hot neurons at 85% to preserve cold superblocks ($|c| = 256$) for concurrent CPU execution.
