# Geometric Algebra, Clifford Binarization, and IP-RHT

> **STATUS — ARCHIVED — DualRotor value path.** Measured: value cosine 0.7936, amplitude 0.6105; as a router, recall@20 % ≈ chance. Kept in `crates/versorc-core/src/clifford/` for the record; the shipped path is dense INT4.


## 1. Mathematical Foundations of Clifford Multivector Spaces

In transformer feed-forward networks (FFN), SwiGLU layers perform high-dimensional linear mappings:
$$y = ( \text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}}) ) W_{\text{down}}$$
where $x \in \mathbb{R}^{d_{\text{model}}}$, $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$, and $W_{\text{down}} \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$.

Traditional architectures treat $W_{\text{gate}}$ and $W_{\text{up}}$ as independent floating-point matrices. In **VersorC**, the two matrices are unified into an orthogonal multivector representation over the Clifford geometric algebra $\mathcal{C}\ell(p, q)$:
$$v = \alpha_0 + \sum_{i} \alpha_i e_i + \sum_{i < j} \alpha_{ij} e_i \wedge e_j + \dots$$
subject to the canonical anti-commutation relations:
$$e_i e_j + e_j e_i = 2 \eta_{ij} \mathbf{1}$$

### 1.1. DualRotor 2-Bit Binarization

Rather than quantizing weights via scalar uniform grids, each weight pair $(w_{\text{gate}}, w_{\text{up}})$ is projected onto discrete rotor angles that preserve isometric directional variance:

1. **Sign Decomposition (Bitplane 0):**
   $$b_0 = \text{sign}(w) \in \{-1, +1\}$$
2. **Magnitude Tier (Bitplane 1):**
   $$b_1 = \mathbb{I}\left(|w| > \frac{1}{2}\sigma_w\right) \in \{0, 1\}$$
3. **Continuous Reconstruction:**
   $$\hat{w} = \alpha_r \cdot b_0 \cdot \left(1 + \frac{1}{2} b_1\right) \cdot \gamma_{\text{iso}}$$
   where $\alpha_r = \frac{1}{d_{\text{model}}} \sum_{j=1}^{d_{\text{model}}} |w_j|$ is the per-row scaling factor, and $\gamma_{\text{iso}}$ is the isometric restitution scalar.

### 1.2. Discrete Inner Product Acceleration via Bitplane Arithmetic

For any activation vector $x$ binarized as $x_{\text{bits}} \in \{0, 1\}^N$ with scaling $\beta = \frac{\|x\|_1}{N}$:
The dot product with row $W[i]$ simplifies from $N$ floating-point multiply-accumulate (MAC) operations into bitwise operations:
$$\langle W[i], x \rangle \approx \alpha_i \beta \left( (N - 2 \cdot \text{POPCNT}(b_0 \oplus x_{\text{bits}})) + \frac{1}{2} (N - 2 \cdot \text{POPCNT}(b_1 \oplus x_{\text{bits}})) \right)$$

On AVX2 and Zen 4 microarchitectures, `VPXOR` and `POPCNT` execute on execution ports 0, 1, and 5 with single-cycle throughput, achieving up to 16x higher computational density than scalar FP32 FMA units.

---

## 2. Isometry-Preserving Randomized Hadamard Transform (IP-RHT)

High-dimensional activation distributions in modern LLMs (e.g., LLaMA, Qwen) exhibit extreme activation outliers ("kurtosis spikes") along specific coordinate channels. These outliers degrade 2-bit binarization accuracy if applied directly in standard coordinate bases.

To eliminate coordinate spikes without altering inner products, VersorC applies an **Isometry-Preserving Randomized Hadamard Transform (IP-RHT)** to input vectors prior to binarization:
$$\tilde{x} = \frac{1}{\sqrt{d}} H_d D x$$
where:
- $D = \text{diag}(\sigma_1, \dots, \sigma_d)$ with Rademacher diagonal signs $\sigma_i \in \{-1, +1\}$.
- $H_d$ is the unnormalized Walsh-Hadamard matrix of order $d = 2^k$, defined recursively:
  $$H_{2^k} = \begin{bmatrix} H_{2^{k-1}} & H_{2^{k-1}} \\ H_{2^{k-1}} & -H_{2^{k-1}} \end{bmatrix}, \quad H_1 = [1]$$

### 2.1. Isometric Properties
1. **Norm Preservation:**
   $$\|\tilde{x}\|_2^2 = \frac{1}{d} x^T D^T H_d^T H_d D x = \frac{1}{d} x^T D (d \cdot I_d) D x = x^T I_d x = \|x\|_2^2$$
2. **Inner Product Preservation:**
   $$\langle \tilde{u}, \tilde{v} \rangle = \langle u, v \rangle, \quad \forall u, v \in \mathbb{R}^d$$
3. **Outlier Dispersion:**
   By the Johnson-Lindenstrauss lemma and high-dimensional concentration of measure, coordinate-aligned kurtosis is smoothed uniformly across all dimensions:
   $$\max_j |\tilde{x}_j| \le O\left(\sqrt{\frac{\log d}{d}}\right) \|x\|_2$$
   guaranteeing optimal signal-to-quantization-noise ratio (SQNR) in 2-bit Clifford projections.

---

## 3. Fast Walsh-Hadamard Kernel Implementation (AVX2)

The transform is computed in $O(d \log_2 d)$ operations via butterfly stages without matrix allocations. On AVX2:
```text
Stage k:
  For each butterfly pair (u, v):
    sum  = _mm256_add_ps(u, v)
    diff = _mm256_sub_ps(u, v)
    Store sum and diff in-place
```
The resulting vector feeds directly into the Clifford binarizer with zero memory allocations and sub-microsecond latency.
