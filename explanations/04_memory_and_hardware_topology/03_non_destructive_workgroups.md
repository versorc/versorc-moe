# Non-Destructive Collaboration Workgroups and Interconnect Isolation

## 1. The Interconnect Bottleneck and Cross-Penalization

In heterogeneous computing (CPU + discrete GPU), naive co-processing attempts to stream weight tensors across the PCIe bus dynamically on every layer. On a PCIe 4.0 x8/x16 bus (15.75–31.5 GB/s):
- Streaming a 50 MB cold slice over PCIe takes ~1.6–3.2 milliseconds.
- This transfer penalty wipes out any GPU acceleration gains, degrading inference speeds from 100+ tok/s down to 10–20 tok/s.

VersorC formally introduces the **Infinite Cross-Penalty Invariant**:
$$P_{\text{cross}}(t) = \infty$$
**Rule:** Weight tensors never cross physical interconnect buses at runtime. All weights remain resident in their assigned tier. Only small activation vectors ($x \in \mathbb{R}^{d_{\text{model}}}$, ~3.5 KiB) and 4-byte atomic flags are transferred across the bus.

---

## 2. Non-Destructive Collaboration Topologies

VersorC defines three pre-calibrated hardware collaboration profiles:

### 2.1. Group A: Disjoint PCIe Pair (Laptop / Workstation dGPU)
- **Silicon Target:** Host CPU (Zen 4, AVX2) + Discrete GPU (NVIDIA RTX 4050 Laptop, 6 GB GDDR6) over PCIe 4.0 x8.
- **Topology:**
  - **Tier 0 (VRAM):** Anchors the top 15% hot neurons in dense FP32.
  - **Tier 2 (Host DRAM):** Stores the 85% cold manifold compressed via $E_8P$ and DualRotor.
- **Data Flow:** Host broadcasts token activation $x$ to GPU VRAM (3.5 KiB) and immediately begins CPU cold computation. Both units compute concurrently; partial outputs are reduced in host DRAM. Zero PCIe weight traffic.

### 2.2. Group B: Symbiotic Triad (APU / iGPU + dGPU Workstation)
- **Silicon Target:** Host CPU (Zen 4) + Integrated iGPU (Radeon 680M, UMA) + Discrete dGPU (RTX 4050).
- **Topology:**
  - **Tier 0 (dGPU GDDR6):** Hot dense neurons.
  - **Tier 1 (iGPU UMA):** Pre-allocated codebook tables and Ridge routing matrix.
  - **Tier 2 (Host DDR5):** Cold compressed superblocks.
- **Benefit:** Offloads the $W_{\text{ridge}}$ routing pass to the iGPU, freeing CPU L1/L2 caches entirely for $E_8$ table lookups.

### 2.3. Group C: Coherent UMA Pair (Unified SoC)
- **Silicon Target:** Apple Silicon (M-Max / M-Ultra) or AMD Strix Halo with unified LPDDR5X (250–800 GB/s).
- **Topology:**
  - A single physical memory pool partitioned into non-conflicting bank channels.
  - CPU and GPU access weight buffers via zero-copy direct physical pointers with zero serialization overhead.
