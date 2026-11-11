# Dynamic Runtime Autotuning Feedback Loop

> **STATUS — NOT IMPLEMENTED.** No autotuner exists. Thermal telemetry is read (governor) but does not retune kernels.


> **[STATUS: ARCHITECTURAL RFC / NOT YET IN RUNTIME]**
> This document describes a design that is **not implemented** in `crates/`.
> No runtime code path depends on it; treat it as a specification/RFC only.

## 1. Motivation and Problem Formulation

Static compile-time scheduling assumes constant memory bus latency and uninterrupted compute throughput. In real-world heterogeneous execution, runtime conditions fluctuate dynamically due to:
1. **PCIe Interconnect Contention**: Shared bus saturation between GPU memory transfers, display servers, and peripheral I/O.
2. **Thermal Throttling**: Clock frequency step-downs triggered by CPU/GPU junction temperatures ($T_j > 85^\circ\text{C}$).
3. **Cache Thrashing**: Host L3 cache evictions caused by concurrent background tasks, degrading $E_8$ decompression throughput.

A static configuration of sparse routing parameters results in sub-optimal execution: either over-saturating the interconnect with premature transfers or under-utilizing available memory bandwidth with overly conservative thresholds.

VersorC incorporates a **Closed-Loop Dynamic Autotuning Architecture** that monitors physical telemetry in real-time and dynamically modulates sparse scheduling parameters without recompilation.

---

## 2. Dynamic Control Hyperparameters

The autotuner continuously adapts two fundamental runtime control parameters:

### 2.1. Burst Coalescence Gap ($\theta$)

The parameter $\theta \in \mathbb{N}^+$ governs the temporal window for prefetch clustering and asynchronous NCO routing updates:
- **Low $\theta$ ($\theta \to 1$)**: Maximum responsiveness. Every token step triggers fine-grained sparse cluster prefetching. Ideal when PCIe bandwidth is abundant and memory latency is minimal.
- **High $\theta$ ($\theta > 4$)**: High coalescence. Sparse requests across multiple tokens are batched into contiguous DMA transfers, trading minor routing precision for high bus transfer efficiency.

### 2.2. Temporal IIR Momentum Factor ($\lambda$)

The temporal activation predictor computes the running expected activation vector $\hat{\mathbf{a}}_{t+1}$ using an Infinite Impulse Response (IIR) filter:

$$\hat{\mathbf{a}}_{t+1} = \lambda_t \cdot \hat{\mathbf{a}}_t + (1 - \lambda_t) \cdot \mathbf{a}_t$$

- **Reactive Regime ($\lambda \to 0$)**: The predictor adapts instantaneously to rapid semantic shifts in prompt generation. Requires high memory bandwidth to service frequent cold cluster swaps.
- **Conservative Regime ($\lambda \to 1^-$)**: The predictor dampens transient fluctuations, locking a stable core working set in L2/L3 cache and minimizing page faults across PCIe and DDR5.

---

## 3. Mathematical Closed-Loop Formulation

```
+-------------------------------------------------------------------+
|                     VersorC Heterogeneous Runtime                 |
|                                                                   |
|   +------------------+    Telemetry     +---------------------+   |
|   | Physical Sensors | --------------> | Closed-Loop Monitor |   |
|   |  - GPU Temp / P3 |  s_t in R^4     |  (Zero-Alloc ring)  |   |
|   |  - CPU Temp / L3 |                 +---------------------+   |
|   |  - PCIe Util %   |                            |               |
|   +------------------+                            v               |
|            ^                             +---------------------+  |
|            | Parameter                   |  Lyapunov Controller|  |
|            | Modulation                  |   dTheta_t, dLambda |  |
|            +---------------------------- +---------------------+  |
+-------------------------------------------------------------------+
```

### 3.1. Telemetry State Vector

At each sampling interval $\Delta t = 50\text{ ms}$ (enforced by `ThermalHardwareGovernor`), the runtime gathers an empirical telemetry vector $\mathbf{s}_t \in \mathbb{R}^4$:

$$\mathbf{s}_t = \begin{bmatrix} T_{\text{GPU}}(t) / T_{\text{max}} \\ T_{\text{CPU}}(t) / T_{\text{max}} \\ U_{\text{PCIe}}(t) \\ M_{\text{L3}}(t) \end{bmatrix}$$

where:
- $T_{\text{GPU}}, T_{\text{CPU}}$ are junction temperatures normalized against hardware limits ($T_{\text{max}} \approx 85^\circ\text{C}$).
- $U_{\text{PCIe}} \in [0, 1]$ is the current interconnect bus utilization ratio.
- $M_{\text{L3}} \in [0, 1]$ is the measured L3 cache miss rate from hardware performance counters.

### 3.2. State Space Controller and Error Minimization

Let $e_t$ denote the aggregate pressure error signal relative to safety setpoints $\mathbf{s}^* = [0.80, 0.80, 0.70, 0.15]^T$:

$$e_t = \mathbf{w}^T \max(\mathbf{0}, \mathbf{s}_t - \mathbf{s}^*)$$

where $\mathbf{w} \in \mathbb{R}^4_+$ weights the critical importance of each metric (with bus saturation and thermal runaway prioritized).

The parameter adjustments are governed by a discrete proportional-integral-derivative (PID) control law with anti-windup clamping:

$$\theta_{t+1} = \text{clamp}\left(\theta_t + K_p^\theta e_t + K_i^\theta \sum_{k=0}^t e_k \Delta t + K_d^\theta \frac{e_t - e_{t-1}}{\Delta t}, \; 1, \; \theta_{\text{max}}\right)$$

$$\lambda_{t+1} = \text{clamp}\left(\lambda_t + K_p^\lambda e_t + K_i^\lambda \sum_{k=0}^t e_k \Delta t + K_d^\lambda \frac{e_t - e_{t-1}}{\Delta t}, \; \lambda_{\text{min}}, \; 0.98\right)$$

When pressure $e_t > 0$ increases (indicating thermal throttle or bus congestion):
1. $\theta$ increases: Prefetch requests coalesce into fewer, larger blocks, relieving bus handshake overhead.
2. $\lambda$ increases: Activation tracking stabilizes, eliminating cache line invalidations and preserving steady-state memory residency.

When pressure drops to zero ($e_t \le 0$), the parameters relax exponentially back to baseline values, restoring fine-grained prediction agility.

---

## 4. Stability and Anti-Hunting Guarantees

To prevent parameter hunting (limit cycles where the controller oscillates rapidly between extremes), the system enforces a discrete **Lyapunov Energy Function** $V(t)$:

$$V(t) = \frac{1}{2} e_t^2 + \frac{1}{2} \gamma (\theta_t - \theta^*)^2$$

A parameter update is accepted if and only if $\Delta V(t) = V(t) - V(t-1) < 0$ over moving averaging windows of $W=10$ tokens. A deadband filter suppresses updates when $|e_t| < \epsilon_{\text{threshold}}$, guaranteeing stable asymptotic convergence.

---

## 5. Architectural Implementation Status

| Component | Repository Subsystem | Telemetry Source | Current Status |
| :--- | :--- | :--- | :--- |
| **Telemetry Ingestion** | `versorc-runtime::ThermalHardwareGovernor` | Sysfs (`hwmon`), NVML / sysfs | **Production** (Zero-alloc polling) |
| **IIR Prediction Kernel** | `versorc-puf::MarkovPredictor` | Layer activation vectors | **Production** (Configurable static $\lambda$) |
| **Burst Coalescence** | `versorc-compiler::LookaheadEngine` | Activation clustering | **Production** (Static $\theta$) |
| **Dynamic Closed-Loop PID** | `versorc-runtime::Autotuner` | Closed-loop sensor feedback | **Integration Extension** (Formalized specification) |
