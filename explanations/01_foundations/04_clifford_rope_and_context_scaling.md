# Clifford Multivector Positional Scaling ($C\ell$-RoPE) and Context Extensions

## 1. Mathematical Formulation: RoPE as Clifford Spinor Rotations

In modern autoregressive transformers (e.g., LLaMA, Qwen), Rotary Position Embedding (RoPE; Su et al., 2021) encodes relative token positions $m$ into query and key representations by rotating 2D coordinate pairs:
$$R_{\Theta, m}^d = \text{diag}\left( R_{\theta_1, m}, R_{\theta_2, m}, \dots, R_{\theta_{d/2}, m} \right)$$
where each 2D block rotates by angle $m \theta_i$:
$$R_{\theta_i, m} = \begin{bmatrix} \cos(m \theta_i) & -\sin(m \theta_i) \\ \sin(m \theta_i) & \cos(m \theta_i) \end{bmatrix}, \quad \theta_i = 10000^{-2(i-1)/d}$$

In **VersorC**, rather than treating these rotations as ad-hoc $2 \times 2$ real matrix products or complex numbers, RoPE is formulated within the Clifford geometric algebra $C\ell_{2,0}(\mathbb{R})$.

### 1.1. Rotor Formulation in $C\ell_{2,0}$

In the Clifford plane with orthonormal basis $\{e_1, e_2\}$ satisfying $e_1^2 = e_2^2 = 1$ and $e_1 e_2 = -e_2 e_1$:
The unit bivector $I = e_1 e_2$ acts as the generator of rotations, satisfying $I^2 = -1$.

Any 2D vector $v = v_1 e_1 + v_2 e_2$ at position $m$ is transformed by the geometric **rotor** $R_m$:
$$v'(m) = R_m \, v \, \tilde{R}_m$$
where the rotor $R_m \in \text{Spin}(2)$ is given by Euler's geometric formula:
$$R_m = \exp\left(-\frac{1}{2} m \theta_i I\right) = \cos\left(\frac{m \theta_i}{2}\right) - I \sin\left(\frac{m \theta_i}{2}\right)$$
and $\tilde{R}_m$ is the Clifford reverse.

Because the geometric product distributes across multivector grades, evaluating $R_m \, v \, \tilde{R}_m$ preserves the Euclidean norm $\|v\|_2$ identically while imparting position-dependent phase shifts with **zero floating-point trigonometric calls** when phase is accumulated via the NCO register pipeline.

---

## 2. Context Window Extension: NTK-Aware and YaRN as Conformal Geodesic Deformations

When extending context windows from standard lengths (e.g., $L = 2048$ or $4096$) to expanded horizons ($L' = 8192$ or $32768$), linear interpolation of position indices $m' = m \frac{L}{L'}$ degrades high-frequency resolution, causing catastrophic loss of local syntax.

VersorC interprets context scaling as a **conformal geodesic deformation** on the Poincaré manifold $\mathbb{B}^d$:

### 2.1. Neural Tangent Kernel (NTK)-Aware Scaling

NTK-aware scaling preserves high-frequency local components (small $i$) while stretching low-frequency global components (large $i$). In the Clifford rotor algebra:
$$\theta_i' = 10000^{-2(i-1)/d} \cdot \alpha(i)$$
where the scale factor $\alpha(i)$ interpolates between 1.0 (local geometry, zero distortion) and the global expansion ratio $\kappa = L'/L$:
$$\alpha(i) = \kappa^{-\frac{2(i-1)}{d - 2}}$$

### 2.2. YaRN (Yet another RoPE extensioN) Manifold Partitioning

In the Poincaré ball model, the manifold is partitioned into three distinct wavelength regimes:
1. **Low Wavelength ($\lambda_i < L$):** High-frequency local tokens. Rotor angle is unmodified ($\alpha(i) = 1$). No interpolation occurs.
2. **High Wavelength ($\lambda_i > L'$):** Pure global positional drift. Fully interpolated by $\kappa$.
3. **Critical Transition Zone ($L \le \lambda_i \le L'$):** Ramp function $\gamma(i) = \frac{\lambda_i - L}{L' - L}$ smooths the metric tensor $g_u = \lambda_u^2 g_E$, eliminating curvature singularities across sequence boundaries.

This formulation preserves exact attention dot-product properties across 32K+ token horizons while remaining strictly compatible with the 2-bit DualRotor representation.
