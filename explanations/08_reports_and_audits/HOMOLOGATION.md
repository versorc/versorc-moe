# ARCHITECTURAL AND TECHNICAL HOMOLOGATION MASTER REPORT
## Repository Synchronization: `02_versorc` $\longleftrightarrow$ `versorc_legacy_core`

**Issue Date:** October 21, 2026  
**Validated Silicon Environment:** AMD Ryzen 7 (Zen 4, AVX2 + FMA, DDR5) + NVIDIA GeForce RTX 4050 Max-Q (6 GB GDDR6)  
**Objective:** Consolidate the decoupled high-performance architecture, resolve the 8 implementation gaps and mock data sites identified during forensic auditing, and provide an exhaustive roadmap to upgrade the repository.

---

## TABLE OF CONTENTS

1. [Architectural Dilemma: AOT Compiler vs. JIT Runtime Router](#1-architectural-dilemma-aot-compiler-vs-jit-runtime-router)
2. [Exact Algorithmic Design Resolving Census Gaps](#2-exact-algorithmic-design-resolving-census-gaps)
   - [A. Offline Algorithm: Centroid Extraction in $\mathbb{B}^4$, Permutation $P$, and Real Hashes](#a-offline-algorithm-centroid-extraction-in-mathb4-permutation-p-and-real-hashes)
   - [B. Mathematical Bridge $E_8 \to \text{Nibbles}$ and AVX2 Micro-Kernel Correction](#b-mathematical-bridge-e_8-to-textnibbles-and-avx2-micro-kernel-correction)
   - [C. Closing the 3 Silicon Hardware Gaps](#c-closing-the-3-silicon-hardware-gaps)
   - [D. FFI Decoupling in `llama_bridge.cpp`](#d-ffi-decoupling-in-llama_bridgecpp)
3. [Cross-Platform Homologation Matrix](#3-cross-platform-homologation-matrix)
4. [Implementation Roadmap and Deployment Guide](#4-implementation-roadmap-and-deployment-guide)

---

## 1. ARCHITECTURAL DILEMMA: AOT COMPILER VS. JIT RUNTIME ROUTER

### 1.1 Pure Router vs. Full Semantic Representation Extractor?

Hardware physics and computer microarchitecture impose an unambiguous conclusion:
* **At Runtime (JIT / Runtime):** The engine must be strictly a blind index router and ultra-fast executor over contiguous pre-digested memory blocks.
* **At Compile Time (AOT / Offline):** The system **must** extract, reorganize, and rewrite the entire semantic and matrix topology of the model.

```mermaid
flowchart TD
    subgraph AOT_Compiler ["AOT / Offline Phase (versorc-compile)"]
        GGUF["Original GGUF Model<br/>(Q4_K, FP16, etc.)"] --> Ingest["O_DIRECT / mmap Ingestion"]
        Ingest --> FWHT["Incoherence Transform<br/>FWHT(s ⊙ w_i)"]
        FWHT --> KMeans["Balanced K-Means (cardinality = 256)<br/>Cosine Similarity"]
        KMeans --> Perm["Permutation Matrix P<br/>(Contiguous Reordering)"]
        Perm --> E8Quant["E8 Lattice Quantization<br/>(8 weights -> 4 nibbles)"]
        E8Quant --> LSHGen["64-bit LSH Hash Computation<br/>and B^4 Projection"]
        LSHGen --> NRTR[".nrtr / Homologated Container<br/>(BCSR-256 Blocks + Pre-computed LUTs)"]
    end

    subgraph JIT_Runtime ["JIT / Runtime Phase (versorc-core + versorc-neuron)"]
        TokenIn["Activation Token x_l"] --> FastFWHT["Fast FWHT + Sign Hash<br/>(< 1 µs on Zen 4 CPU)"]
        FastFWHT --> POPCNT["POPCNT vs Precomputed Hashes<br/>(1 CPU cycle)"]
        POPCNT --> Select["Top-K Selection (15-22% Clusters)<br/>+ _mm_prefetch into L3"]
        Select --> VMM["VmmElasticArena<br/>(2 MB HugePages Paging)"]
        VMM --> VPSHUFB["AVX2 VPSHUFB Micro-Kernel<br/>(0 MACs / LUT Lookup)"]
        VPSHUFB --> Resid["SIMD i16 Accumulation + Residual FFI"]
    end

    NRTR -.->|Direct DMA Load| JIT_Runtime
```

### 1.2 Theoretical Justification of the Strict Boundary

#### The Danger of a Pure Passive Runtime Router
If the runtime attempts to operate over the original GGUF file without offline restructuring:
1. **DDR5 Page Scattering:** Activating sparse dynamic neurons (e.g., indices 12, 98, 405) causes each neuron to reside in arbitrary physical pages and cache lines. The penalty from page faults ($>10\,\mu\text{s}$), TLB misses ($>150\text{ cycles}$), and DDR5 row activation ($t_{\text{RCD}} \approx 14\text{ ns}$) completely eliminates the computational savings of algorithmic sparsity.
2. **Incompatibility with MADDNESS (`VPSHUFB`):** Standard Q4_K_M or FP16 weights lack rotational symmetry. They cannot directly feed 16-byte SIMD lookup tables without scalar decompression, costing dozens of instructions per weight.

#### The Danger of Hot In-Flight Semantic Extraction (JIT)
If the runtime attempts to compute geometry in real time (projections to $\mathbb{B}^4$, K-Means clustering, or $E_8$ projections on every token):
* Billions of floating-point instructions are required per token.
* Inference throughput collapses to $<0.01\text{ tokens/second}$.

#### The Consolidated Architecture:
1. **Offline Binary (`versorc-compile` / `versorc-compiler`):**
   * Reads original weights once.
   * Applies the Fast Walsh-Hadamard Transform (FWHT) with deterministic Rademacher signs to disperse numerical outliers.
   * Executes balanced clustering ($|c| = 256$) and produces the permutation matrix $P$.
   * Physically reorders rows of $W_{\text{gate}}$ and $W_{\text{up}}$, and columns of $W_{\text{down}}$.
   * Encodes into the $E_8$ lattice, decomposing 8 weights into 4 nibbles ($2.0\text{ bits/weight}$) or into `VrcAsym64` ($4.50\text{ bpw}$).
   * Emits the serialized `.vrc` artifact containing contiguous extents and pre-calculated hashes.
2. **Runtime Library (`versorc-core` + `versorc-runtime`):**
   * Semantically agnostic.
   * Maps `.vrc` files via Direct I/O or `mmap(PROT_READ)`.
   * Evaluates token activations using register-level AVX2/FMA and Vulkan SPIR-V kernels with zero allocations in the hot loop.

---

## 2. EXACT ALGORITHMIC DESIGN RESOLVING CENSUS GAPS

The mathematical formulations and Rust/C++ implementations below resolve the 8 discrepancies identified during technical auditing:

---

### A. OFFLINE ALGORITHM: CENTROID EXTRACTION IN $\mathbb{B}^4$, PERMUTATION $P$, AND REAL HASHES
*(Resolves Mock #3 in `PoincareNeuronTree` and Mock #4 in `LshSignRouter`)*

The algorithm processes matrix $W_{\text{gate}} \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$ from the base model:

#### 1. Incoherence Rotation (FWHT + Rademacher)
For each row $w_i$ ($i \in \{0, \dots, d_{\text{ff}} - 1\}$):
$$\tilde{w}_i = \text{FWHT}(s \odot w_i)$$
where $s \in \{-1, +1\}^{d_{\text{model}}}$ is a pseudo-random Rademacher sign vector seeded per layer.

#### 2. Balanced Clustering (Balanced K-Means with $|c| = 256$)
Because the AVX2 micro-kernel processes BCSR blocks of 256 columns:
* Cluster count is fixed to $C = d_{\text{ff}} / 256$.
* K-Means executes with exact cardinality constraints: each cluster $c$ must contain exactly 256 rows.
* Assignment metric is cosine distance in the rotated domain:
  $$\text{sim}(\tilde{w}_i, \mu_c) = \frac{\langle \tilde{w}_i, \mu_c \rangle}{\|\tilde{w}_i\|_2 \|\mu_c\|_2}$$
* The final row ordering yields the permutation vector `perm_indices: Vec<usize>`.

#### 3. Physical Matrix Reordering
Using permutation vector $P$, contiguous tensors are physically reordered in memory:
* Rows of $W_{\text{gate}}$: $W_{\text{gate}}^{\text{perm}} = P \cdot W_{\text{gate}}$
* Rows of $W_{\text{up}}$: $W_{\text{up}}^{\text{perm}} = P \cdot W_{\text{up}}$
* Columns of $W_{\text{down}}$: $W_{\text{down}}^{\text{perm}} = W_{\text{down}} \cdot P^T$

#### 4. Real 64-bit LSH Hash Calculation
For each balanced cluster $c \in \{0, \dots, C-1\}$, its centroid is:
$$\mu_c = \frac{1}{256} \sum_{i \in c} \tilde{w}_i$$
Because FWHT spreads global energy across all coordinates, the first 64 dimensions of the rotated centroid $\mu_c$ yield an unbiased LSH hash:
```rust
pub fn compute_cluster_lsh_hash(centroid_rot: &[f32]) -> u64 {
    let mut hash: u64 = 0;
    for bit in 0..64 {
        if centroid_rot[bit] >= 0.0 {
            hash |= 1u64 << bit;
        }
    }
    hash
}
```

#### 5. Projection to the Poincaré Ball $\mathbb{B}^4$
For hyperbolic routing in `PoincareNeuronTree`, $\mu_c$ is projected to 4 dimensions (via principal components or orthogonal projection $V \in \mathbb{R}^{4 \times d_{\text{model}}}$) yielding $\tilde{v} \in \mathbb{R}^4$, followed by the conformal exponential map into the open unit ball ($\|z_c\|_2 < 1$):
$$z_c = \tanh\left(\frac{\|\tilde{v}\|_2}{2}\right) \frac{\tilde{v}}{\|\tilde{v}\|_2 + \epsilon}$$

---

### B. MATHEMATICAL BRIDGE $E_8 \to \text{Nibbles}$ AND AVX2 MICRO-KERNEL CORRECTION
*(Resolves Mock #1, Mock #6, and Gaps 4.2 / 4.3)*

#### 1. Mapping $E_8$ (16 bits) to MADDNESS (4 bits) without Giant Tables
A point in the lattice $E_8 \subset \frac{1}{2}\mathbb{Z}^8$ encodes 8 continuous coordinates $(w_0, \dots, w_7)$.
Exploiting Cartesian orthogonal decomposition:
$$\mathbb{R}^8 = \mathbb{R}^2 \oplus \mathbb{R}^2 \oplus \mathbb{R}^2 \oplus \mathbb{R}^2$$
Each coordinate pair $(w_{2k}, w_{2k+1})$ ($k \in \{0, 1, 2, 3\}$) inside $E_8$ occupies one of 16 discrete bounded states.
* Each pair $(w_{2k}, w_{2k+1})$ maps to a **4-bit nibble** ($0..15$).
* The 8 weights of $E_8$ are represented in **4 nibbles = 16 bits** ($2.0\text{ bits/weight}$).
* When the rotated activation vector $x_{\text{rot}}$ arrives, for each pair $(x_{2k}, x_{2k+1})$, the 16 possible dot products against the discrete subspace pairs are precomputed, quantized to `i8`, and broadcast across both 128-bit halves of a YMM register (`_mm256_broadcastsi128_si256`).

#### 2. Canonical AVX2 Micro-Kernel with Full 32-Byte Reduction
Prior code only extracted `lo128` and discarded the 16 bytes of `hi128`. The homologated micro-kernel processes all 32 bytes simultaneously and accumulates in parallel:

```rust
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// AVX2 MADDNESS micro-kernel for BCSR blocks: 0 floating-point multiplications.
/// Evaluates 64 nibbles (32 bytes) in parallel using VPSHUFB and accumulates in i16.
#[target_feature(enable = "avx2")]
pub unsafe fn maddness_lut_gemm_block_avx2_fixed(
    lut_duplicated_ymm: __m256i,      // 16-byte LUT duplicated in lo128 and hi128
    packed_bytes_ptr: *const __m256i,  // 64 packed nibbles (32 bytes, 32B aligned)
    acc_i16_lo: &mut __m256i,         // SIMD accumulator (lower 16 i16 lanes)
    acc_i16_hi: &mut __m256i,         // SIMD accumulator (upper 16 i16 lanes)
) {
    let raw_bytes = _mm256_load_si256(packed_bytes_ptr);
    let mask_low = _mm256_set1_epi8(0x0F);

    // 1. Isolate lower nibbles (bits 0..3) and upper nibbles (bits 4..7)
    let nibbles_lo = _mm256_and_si256(raw_bytes, mask_low);
    let nibbles_hi = _mm256_and_si256(_mm256_srli_epi16(raw_bytes, 4), mask_low);

    // 2. Perform 32 parallel lookups per instruction with VPSHUFB (0 MACs)
    let vals_lo_i8 = _mm256_shuffle_epi8(lut_duplicated_ymm, nibbles_lo);
    let vals_hi_i8 = _mm256_shuffle_epi8(lut_duplicated_ymm, nibbles_hi);

    // 3. Full reduction: Unpack and accumulate BOTH lo128 AND hi128
    // Half A: low nibbles
    let lo_128_a = _mm256_castsi256_si128(vals_lo_i8);
    let hi_128_a = _mm256_extracti128_si256(vals_lo_i8, 1);
    *acc_i16_lo = _mm256_add_epi16(*acc_i16_lo, _mm256_cvtepi8_epi16(lo_128_a));
    *acc_i16_hi = _mm256_add_epi16(*acc_i16_hi, _mm256_cvtepi8_epi16(hi_128_a));

    // Half B: high nibbles
    let lo_128_b = _mm256_castsi256_si128(vals_hi_i8);
    let hi_128_b = _mm256_extracti128_si256(vals_hi_i8, 1);
    *acc_i16_lo = _mm256_add_epi16(*acc_i16_lo, _mm256_cvtepi8_epi16(lo_128_b));
    *acc_i16_hi = _mm256_add_epi16(*acc_i16_hi, _mm256_cvtepi8_epi16(hi_128_b));
}
```

---

### C. CLOSING THE 3 SILICON HARDWARE GAPS
*(Resolves Gaps 1.4, 2.4, and 3.4)*

#### 1. Elastic Memory with 2 MB HugePages and Asynchronous Faulting
In [`vmm_elastic.rs`](crates/versorc-core/src/vmm/vmm_elastic.rs), during `expand_committed_bytes()`:
```rust
unsafe {
    // Request 2 MB Transparent HugePages to compact TLB entries
    libc::madvise(ptr, len, libc::MADV_HUGEPAGE);
    // Trigger asynchronous readahead/prefaulting to eliminate hot-loop interrupts
    libc::madvise(ptr, len, libc::MADV_WILLNEED);
}
```

#### 2. Hardware L3 Prefetching for the Next Layer ($l+1$)
In [`lsh_router.rs`](crates/versorc-core/src/math/lsh_router.rs), leveraging temporal inertia:
```rust
#[cfg(target_arch = "x86_64")]
pub unsafe fn prefetch_layer_clusters_l3(
    active_clusters: &[usize],
    next_layer_bcsr_base: *const u8,
    bytes_per_cluster: usize,
) {
    for &cluster_id in active_clusters {
        let cluster_ptr = next_layer_bcsr_base.add(cluster_id * bytes_per_cluster);
        for offset in (0..4096.min(bytes_per_cluster)).step_by(64) {
            std::arch::x86_64::_mm_prefetch(
                (cluster_ptr.add(offset)) as *const i8,
                std::arch::x86_64::_MM_HINT_T2,
            );
        }
    }
}
```

#### 3. Non-Destructive Spin-Wait with `_mm_pause` in `DoorbellChannel`
In [`neuron_residence_table.rs`](crates/versorc-core/src/shm/neuron_residence_table.rs), on the `/dev/shm` IPC channel:
```rust
impl DoorbellChannel {
    /// Non-destructive spin-wait: prevents the waiting thread from monopolizing
    /// execution units of physical CPU cores on SMT architectures (Zen 4).
    #[inline(always)]
    pub fn wait_for_signal(&self, expected_seq: u64) {
        while self.sequence.load(Ordering::Acquire) < expected_seq {
            std::hint::spin_loop(); // Compiles to 'pause' (_mm_pause) on x86_64
        }
    }
}
```

---

### D. FFI DECOUPLING IN `llama_bridge.cpp`
*(Resolves Mock #2)*

To replace the passive stub `std::memcpy(x_out, x_in, ...)` in [`llama_bridge.cpp`](crates/versorc-bridge-ffi/src/lib.rs):

#### 1. Clean C-ABI Export in Rust (`versorc-core`)
```rust
#[no_mangle]
pub unsafe extern "C" fn versorc_eval_sliced_ffn(
    engine_ptr: *mut JaggedSlicedFfnEngine,
    layer_idx: i32,
    x_in: *const f32,
    x_out: *mut f32,
) -> i32 {
    if engine_ptr.is_null() || x_in.is_null() || x_out.is_null() {
        return -1;
    }
    let engine = &mut *engine_ptr;
    let d_model = engine.d_model;
    let input_slice = std::slice::from_raw_parts(x_in, d_model);
    let output_slice = std::slice::from_raw_parts_mut(x_out, d_model);

    engine.forward_layer(layer_idx as usize, input_slice, output_slice);
    0
}
```

#### 2. Invocation in `llama_bridge.cpp` as a Custom GGML Operator
```cpp
extern "C" {
    int32_t versorc_eval_sliced_ffn(void* engine, int32_t layer_idx, const float* x_in, float* x_out);
}

struct VersorcCustomOpData {
    void* engine;
    int32_t layer_idx;
};

static void ggml_versorc_ffn_callback(struct ggml_tensor* dst, const struct ggml_tensor* src, void* userdata) {
    auto* data = static_cast<VersorcCustomOpData*>(userdata);
    const float* in_ptr = (const float*)src->data;
    float* out_ptr = (float*)dst->data;

    versorc_eval_sliced_ffn(data->engine, data->layer_idx, in_ptr, out_ptr);
}
```

---

## 3. CROSS-PLATFORM HOMOLOGATION MATRIX

The table below catalogs the exact correlation between legacy modules in `01_versorc-ai` / `02_versorc` and the current unified architecture:

| Functional Component | Legacy Path in `01_versorc-ai` | Homologated Path in `02_versorc-moe` | Current Architectural Status |
| :--- | :--- | :--- | :--- |
| **Elastic VMM ($W \oplus X$)** | `crates/cnet-sys-drivers/src/vmm_elastic.rs` | `crates/versorc-core/src/vmm/vmm_elastic.rs` | Fully supported with `MADV_HUGEPAGE` & `MADV_WILLNEED`. |
| **Direct I/O DMA Ingestion** | *(Nonexistent in v1)* | `crates/versorc-core/src/vmm/direct_io.rs` | Standardized via `DirectAlignedBuffer` and `O_DIRECT`. |
| **Neuron Residence / SHM** | `crates/cnet-sys-drivers/src/neuron_residence_table.rs` | `crates/versorc-core/src/shm/neuron_residence_table.rs` | Cache-line isolated (`alignas(64)`) with strict ABI assertions. |
| **BCSR AVX2 Micro-Kernel** | `crates/cnet-sys-drivers/src/jagged_cluster_pool.rs` | `crates/versorc-core/src/math/lut_gemm_avx2.rs` | 256-column unrolled kernel with 4 YMM accumulators. |
| **$E_8$ Lattice Decoder** | *(Nonexistent in v1)* | `crates/versorc-core/src/math/e8_lattice_decoder.rs` | Conway & Sloane $D_8 \cup (D_8 + \frac{1}{2}\mathbf{1})$ projection. |
| **LUT GEMM (MADDNESS)** | *(Nonexistent in v1)* | `crates/versorc-core/src/math/lut_gemm_avx2.rs` | Native `VPSHUFB` 0-MAC kernel. |
| **FWHT LSH Router** | *(Nonexistent in v1)* | `crates/versorc-core/src/math/lsh_router.rs` | `LshSignRouter` with hardware L3 prefetching. |
| **Poincaré Tree** | `crates/cnet-sys-drivers/src/poincare_neuron_tree.rs` | `crates/versorc-sys/src/poincare_geometry.rs` | Conformal RSGD on 4D hyperbolic ball. |
| **LLaMA C++ Bridge** | `crates/versorc/src/llama_bridge.cpp` | `crates/versorc-bridge-ffi/` | Clean C-ABI export via `versorc_eval_sliced_ffn`. |
| **HTTP Serving Engine** | `crates/versorc/src/proxy.rs` | `crates/versorc-cli/src/serve.rs` | Production HTTP OpenAI/Ollama compatible server. |
| **MoE Physical Tier Store** | *(Nonexistent in v1)* | `crates/versorc-tiering/src/store.rs` | VRAM Hot -> DRAM Warm -> ZRAM LZ4 -> NVMe Cold. |
| **Unified MoE Container** | *(Nonexistent in v1)* | `crates/versorc-core/src/vrc/` | `.vrc` v5 with 4096B page-aligned contiguous extents. |

---

## 4. IMPLEMENTATION ROADMAP AND DEPLOYMENT GUIDE

To verify and maintain the homologated baseline:

### Step 1: Modular Crate Structure
1. `crates/versorc-core/`: Contains `vmm`, `shm`, `math`, `gguf`, and canonical `vrc`.
2. `crates/versorc-compiler/`: Standalone AOT offline ingest and quantizer.
3. `crates/versorc-tiering/`: Physical hardware strata store, governor, and Vulkan shaders.
4. `crates/versorc-runtime/`: Native inference execution engine (`Qwen3NextModel`, `DeepSeekModel`).

### Step 2: Empirical Silicon Verification
Run the complete workspace verification battery:
```bash
# Unit & integration testing across all workspace crates
cargo test --workspace

# Validate MoE AOT fusion and parity on real DeepSeek weights
cargo test -p versorc-audit --test audit_vrc_moe_fusion -- --nocapture
```
