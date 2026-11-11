# Hyperbolic Poincaré Embeddings and Manifold Coalescence

## 1. Mathematical Formulation of the Poincaré Conformal Ball

In deep transformer representations, intermediate neuron activations naturally exhibit non-Euclidean, tree-like hierarchical clustering. Euclidean metric spaces suffer from severe distortion when embedding continuous trees, requiring exponential dimensions to preserve branch distances.

VersorC projects neuron receptive fields into the **Poincaré Conformal Ball** of constant sectional curvature $K = -1$:
$$\mathbb{B}^d = \{ u \in \mathbb{R}^d : \|u\| < 1 \}$$

### 1.1. Conformal Riemannian Metric Tensor

The metric tensor $g$ on $\mathbb{B}^d$ is conformally equivalent to the Euclidean metric $g^E$:
$$g_u = \lambda_u^2 \, g^E, \quad \text{where } \lambda_u = \frac{2}{1 - \|u\|^2}$$

As a point $u$ approaches the boundary $\partial \mathbb{B}^d$ ($\|u\| \to 1$), the conformal factor $\lambda_u \to \infty$, naturally accommodating the exponential volume growth characteristic of hierarchical trees.

### 1.2. Exact Geodesic Distance

The geodesic distance between two neuron vectors $u, v \in \mathbb{B}^d$ is given by:
$$d_{\mathbb{B}}(u, v) = \text{arcosh}\left(1 + 2 \frac{\|u - v\|^2}{(1 - \|u\|^2)(1 - \|v\|^2)}\right)$$

To maintain IEEE 754 floating-point stability and prevent asymptotes or division by zero, all points are clamped inside an interior boundary:
$$\|u\| \le 1 - \epsilon, \quad \epsilon = 10^{-5}$$

### 1.3. Conformal Exponential Mapping

Mapping from the tangent space at the origin $T_0 \mathbb{B}^d \cong \mathbb{R}^d$ into the Poincaré ball is evaluated using the closed-form exponential map:
$$\exp_0(v) = \tanh\left(\frac{\|v\|}{2}\right) \frac{v}{\|v\| + 10^{-7}}$$

---

## 2. Block-Column Sparse Row (BCSR) Coalescence

During autoregressive token generation ($B = 1$), individual neuron evaluations induce irregular memory access patterns across host DRAM, causing frequent TLB misses and cache-line fragmentation.

VersorC mitigates this via **Balanced Hyperbolic K-Means Clustering**:
1. All $d_{\text{ff}}$ intermediate neurons are clustered into disjoint sets of exact cardinality $|c| = 256$.
2. The weight matrices of each cluster are packed contiguously into **Block-Column Sparse Row (BCSR)** format:
   - 256 neurons $\times$ 32 spatial dimensions = 8,192 weights per superblock.
   - Alignment is strictly locked to 64-byte cache line boundaries.
3. Accessing any neuron in a cluster automatically prefetches the entire 64-byte aligned superblock into the L1d/L2 cache hierarchy, achieving 100% burst bus coalescence.
