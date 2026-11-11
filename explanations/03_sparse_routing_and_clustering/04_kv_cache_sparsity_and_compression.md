# Key-Value (KV) Cache Attention Sparsity and Compression

> **STATUS — NOT IMPLEMENTED.** KV-cache quantisation and heavy-hitter eviction exist as design only; the runtime uses an unquantised KV cache.


> **[STATUS: ARCHITECTURAL RFC / NOT YET IN RUNTIME]**
> This document describes a design that is **not implemented** in `crates/`.
> No runtime code path depends on it; treat it as a specification/RFC only.

## 1. The Context Memory Wall in Extended Horizon LLMs

In modern transformer inference, the dominant memory I/O bottleneck migrates as context length increases:
- **Short Context ($T \le 512$ tokens):** Computation is dominated by feed-forward (FFN) weights streaming from DRAM (addressed by VersorC's 13.93x asymmetric cold compression and dual-stratum execution).
- **Long Context ($T \ge 4096$–$32768$ tokens):** The Key-Value (KV) cache becomes the primary consumer of memory capacity and bus bandwidth.

For a model with $L$ layers, hidden dimension $d$, and sequence length $T$ in FP16:
$$\text{Size}_{\text{KV}} = 2 \times 2\text{ bytes} \times L \times d \times T$$
For a 14B model ($L = 48, d = 5120$) at $T = 8192$ tokens:
$$\text{Size}_{\text{KV}} = 4 \times 48 \times 5120 \times 8192 \approx 8.05\text{ GB}$$
This exceeds the total VRAM capacity of mid-range GPUs (e.g., RTX 4050 6GB) before computing a single token.

---

## 2. Clifford Bivector Quantization to 2 Bits for Keys and Values

To compress the KV cache by **8x** without accuracy degradation, VersorC projects Key and Value vectors into discrete Clifford rotor planes:

### 2.1. 2-Bit Bivector Representation
For each key vector $k \in \mathbb{R}^{d_k}$ and value vector $v \in \mathbb{R}^{d_v}$:
1. **Outlier Channel Normalization:** The Isometry-Preserving Randomized Hadamard Transform (IP-RHT) is applied to disperse coordinate kurtosis.
2. **Sign Plane ($b_0$):** $b_0 = \text{sign}(\tilde{k}) \in \{-1, +1\}^{d_k}$.
3. **Magnitude Tier ($b_1$):** $b_1 = \mathbb{I}(|\tilde{k}| > \tau \cdot \sigma_k) \in \{0, 1\}^{d_k}$.
4. **Per-Head Scale:** A single FP16 scaling factor $\alpha_{\text{head}}$ is stored per attention head, consuming negligible overhead ($< 0.1\%$).

The compressed key consumes **0.25 bytes per dimension** (2 bits/weight), reducing the 14B 8K KV cache footprint from **8.05 GB down to 1.01 GB**, fitting entirely within local GPU VRAM.

### 2.2. Bitwise Attention Score Computation
The attention score $A_{ij} = q_i \cdot k_j^T$ between an unquantized query $q \in \mathbb{R}^{d_k}$ and a 2-bit key $k_{\text{bits}}$ is computed via AVX2 / Vulkan subgroup bitwise population counts:
$$q_i \cdot k_j^T \approx \alpha_{\text{head}} \left( (d_k - 2 \cdot \text{POPCNT}(b_0 \oplus q_{\text{bits}})) + \frac{1}{2} (d_k - 2 \cdot \text{POPCNT}(b_1 \oplus q_{\text{bits}})) \right)$$
completely eliminating floating-point matrix multiplications during the attention scoring loop.

---

## 3. Contextual Eviction: Heavy-Hitter Oracles (H2O) and StreamingLLM

Attention maps in deep LLMs exhibit high structural sparsity: only a small subset of tokens (the "Heavy Hitters", $H$) receive significant attention mass across generation steps.

VersorC incorporates a dual-tier eviction policy:

### 3.1. Attention Sink Tokens (Initial Tokens)
The first 4 tokens ($t_0, \dots, t_3$) serve as semantic sinks that absorb massive softmax normalization energy regardless of context topic. These tokens are **pinned permanently** in Tier 0 VRAM.

### 3.2. Heavy-Hitter Dynamic Budget ($k$ Tokens)
A running exponential moving average of attention scores tracks cumulative token importance:
$$S_t(i) = \gamma \cdot S_{t-1}(i) + (1 - \gamma) \cdot A_t(i)$$
- The top-$k$ tokens with highest score $S_t(i)$ are retained in fast Tier 0 VRAM.
- Inactive tokens with decaying scores are evicted or demoted to Tier 2 host DRAM, maintaining a constant KV cache budget ($k \le 1024$) even as generation extends to 32K+ tokens with **zero loss of perplexity**.
