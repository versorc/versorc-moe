# Closed-Form Ridge Routing and Calibration Manifold Probes

> **STATUS — RETIRED — router at chance.** Recall@20 % = 0.264 against a 0.20 chance baseline, computed on every token at 43 µs/layer. The gate is disabled by default (`sparse_gate_sigma: None`) and the solver only runs for legacy containers.


## 1. Activation Prediction via Regularized Ridge Regression

Sparse neural routing requires selecting the top-$k$ cold clusters to activate for an incoming input vector $x \in \mathbb{R}^{d_{\text{model}}}$ without evaluating all cold neurons.

VersorC formulates cluster activation routing as a closed-form multivariate linear regression problem:
$$Y \approx X W_{\text{ridge}} + \mathbf{1} b^T$$
where:
- $X \in \mathbb{R}^{N \times d_{\text{model}}}$ contains $N$ activation vectors sampled from the post-RMSNorm manifold.
- $Y \in \mathbb{R}^{N \times M}$ contains the true aggregate activation energies of the $M$ cold clusters:
  $$Y_{n, c} = \sum_{i \in \text{Cluster}_c} \left| \text{SiLU}(W_{\text{gate}}[i] \cdot x_n) \cdot (W_{\text{up}}[i] \cdot x_n) \right|$$
- $W_{\text{ridge}} \in \mathbb{R}^{d_{\text{model}} \times M}$ and $b \in \mathbb{R}^M$ are the routing weights and biases.

### 1.1. Analytic Solution via Exact Cholesky Factorization

Centering $X$ and $Y$ by their column means $\bar{X}$ and $\bar{Y}$:
$$\tilde{X} = X - \mathbf{1} \bar{X}^T, \quad \tilde{Y} = Y - \mathbf{1} \bar{Y}^T$$

The optimal regularized routing matrix minimizes the penalized residual sum of squares:
$$\mathcal{L}(W) = \|\tilde{X} W - \tilde{Y}\|_F^2 + \lambda \|W\|_F^2$$
yielding the normal equations:
$$(\tilde{X}^T \tilde{X} + \lambda I) W_{\text{ridge}} = \tilde{X}^T \tilde{Y}$$

To compute $W_{\text{ridge}}$ with unconditional numerical stability and avoid explicit matrix inversions:
1. Form the positive-definite Gram matrix:
   $$A = \tilde{X}^T \tilde{X} + \lambda I \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$$
2. Compute the lower-triangular **Cholesky decomposition**:
   $$A = L L^T$$
3. For each cluster target column $B_c = (\tilde{X}^T \tilde{Y})_{:, c}$:
   - Solve $L z = B_c$ via forward substitution.
   - Solve $L^T w_c = z$ via back substitution.
4. The routing bias is obtained directly:
   $$b = \bar{Y} - W_{\text{ridge}}^T \bar{X}$$

---

## 2. Full-Rank Activation Subspace Calibration

To guarantee that $A = \tilde{X}^T \tilde{X} + \lambda I$ is well-conditioned and spans the real activation manifold:
1. **Receptive Field Basis:** The first $N/2$ probes are formed by the normalized rows of $W_{\text{gate}}$ and $W_{\text{up}}$.
2. **Subspace Combinations:** Remaining probes are synthesized via random linear combinations of cold neuron receptive fields with tiny isotropic Gaussian jitter ($\sigma = 0.005$) to enforce strict non-singularity.
3. The resulting routing matrix $W_{\text{ridge}}$ is stored in the `.vrc` layer segment:
   $$\text{Size}(W_{\text{ridge}}) = (M \cdot d_{\text{model}} + M) \times 4\text{ bytes}$$
   occupying only $\approx 10\text{ KiB}$ per layer, evaluated in under $1.2\text{ }\mu\text{s}$ at runtime.
