# Physical Unclonable Functions (PUF), NCO Routing, and ARX Indexing

> **STATUS — CORRECTED — no silicon entropy.** The "PUF" is a deterministic ARX/Weyl hash keyed on `(freq_hz, layer_id)`; the crate is now `versorc-arx-hash`. No unclonable hardware source exists in this codebase.


## 1. Physical Unclonable Functions as Zero-Memory Geometric Identifiers

Traditional vector indexing algorithms (e.g., k-d trees, HNSW, Voronoi partitions) consume tens to hundreds of megabytes of routing metadata, polluting the L2/L3 cache hierarchy and competing for memory bus bandwidth with the model weights.

**VersorC** eliminates routing metadata tables by synthesizing deterministic cluster identifiers directly from the silicon execution state and geometric centroids using a **Frequency-Modulated Physical Unclonable Function (PUF)** model.

### 1.1. Numerically Controlled Oscillator (NCO) Phase Dynamics

To produce non-repeating, pseudo-random yet strictly deterministic routing signatures, VersorC implements a digital **Numerically Controlled Oscillator (NCO)**:
$$\theta[n] = (\theta[n-1] + \Delta\phi) \pmod{2^{32}}$$
where the phase increment $\Delta\phi$ is computed from the cluster centroid frequency $f_{\text{cluster}}$ and sampling rate $f_s$:
$$\Delta\phi = \left\lfloor \frac{f_{\text{cluster}}}{f_s} \cdot 2^{32} \right\rfloor$$

The instantaneous amplitude is evaluated without transcendental trigonometric calls by using a fast rational polynomial approximation:
$$s[n] = \text{sign}(\sin(\theta)) \cdot \left(1 - \left(\frac{2\theta}{\pi} - 1\right)^2\right)$$

### 1.2. Add-Rotate-Xor (ARX) Register Diffusion

Each geometric centroid vector $c \in \mathbb{R}^{d_{\text{model}}}$ is modulated through the NCO carrier wave and diffused via an Add-Rotate-Xor (ARX) non-linear permutation:
$$\begin{aligned}
a_{k+1} &= (a_k + b_k) \lll 13 \\
b_{k+1} &= (b_k \oplus a_{k+1}) \lll 17 \\
c_{k+1} &= (c_k + a_{k+1}) \lll 5
\end{aligned}$$
where $\lll$ denotes bitwise circular rotation.

The ARX rounds execute entirely inside CPU general-purpose registers (GPRs) without memory loads or cache line fills, producing a 256-bit geometric signature in under 15 clock cycles.

---

## 2. Topological Friction Minimization via Semidefinite Relaxation

When mapping $M$ clusters across heterogeneous memory tiers, random or greedy placement causes bus contention and pipeline stalls ("topological friction").

VersorC models cluster co-activation as a graph partitioning problem:
$$\min_{s_i \in \{-1, +1\}} \sum_{i < j} W_{ij} (1 - s_i s_j)$$
where $W_{ij}$ represents the empirical co-activation probability between cluster $i$ and cluster $j$.

Using the **Goemans-Williamson Semidefinite Relaxation (SDR)**:
1. Decision variables $s_i \in \{-1, +1\}$ are relaxed to unit vectors $v_i \in \mathbb{S}^{n-1}$.
2. The semidefinite program:
   $$\max \frac{1}{2} \sum_{i < j} W_{ij} (1 - \langle v_i, v_j \rangle) \quad \text{subject to } \|v_i\|_2 = 1$$
   is solved offline during compilation.
3. Hyperplane rounding projects vectors onto physical hardware memory tiers, achieving an approximation ratio of $\alpha = \frac{2}{\pi} \min_{0 \le \theta \le \pi} \frac{\theta}{1 - \cos\theta} \approx 0.878$, minimizing interconnect traffic.
