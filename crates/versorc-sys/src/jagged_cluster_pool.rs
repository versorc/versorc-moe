// ============================================================================
// VERSORC: JAGGED CLUSTER POOL & DYNAMIC MEMORY COMPACTOR
// Elastic Allocation: Replacing Rigid Matrices with Compacted Buffers
// BCSR Sparse Block Implementation and AVX2 Outer-Product Micro-Kernel
// ============================================================================

pub const NUM_LAYERS: usize = 48;
pub const TOTAL_LOGICAL_CLUSTERS: usize = 64;
pub const NEURONS_PER_CLUSTER: usize = 216; // 64 * 216 = 13824 neurons
pub const EMBED_DIM: usize = 5120;

/// Cluster Translation Table (C-TLB) in L1 Cache (64 bytes per layer)
#[derive(Debug, Clone, Copy)]
pub struct ClusterTlb {
    /// Maps Logical Cluster [0..63] -> Physical Slot in VRAM [0..MAX_PHYSICAL_SLOTS] (0xFF = Unloaded)
    pub logical_to_physical: [u8; TOTAL_LOGICAL_CLUSTERS],
    pub physical_slot_count: u8,
}

impl ClusterTlb {
    pub fn new() -> Self {
        Self {
            logical_to_physical: [0xFF; TOTAL_LOGICAL_CLUSTERS],
            physical_slot_count: 0,
        }
    }

    #[inline(always)]
    pub fn translate(&self, logical_id: usize) -> Option<usize> {
        if logical_id < TOTAL_LOGICAL_CLUSTERS {
            let phys = self.logical_to_physical[logical_id];
            if phys != 0xFF {
                return Some(phys as usize);
            }
        }
        None
    }
}

/// Compacted Elastic Memory Pool per Layer
#[derive(Debug, Clone)]
pub struct LayerJaggedPool {
    pub layer_id: usize,
    pub tlb: ClusterTlb,
    /// Real physical slots allocated in VRAM (e.g. 20 slots instead of rigid 64)
    pub max_physical_slots: usize,
    /// Real bytes occupied by this layer
    pub allocated_bytes: usize,
}

impl LayerJaggedPool {
    /// Creates a pool tailored to layer activation profile
    pub fn new(layer_id: usize, active_slot_capacity: usize, bytes_per_cluster: usize) -> Self {
        let capacity = active_slot_capacity.min(TOTAL_LOGICAL_CLUSTERS);
        Self {
            layer_id,
            tlb: ClusterTlb::new(),
            max_physical_slots: capacity,
            allocated_bytes: capacity * bytes_per_cluster,
        }
    }

    /// Allocates physical slots to hot and predicted clusters
    pub fn bind_active_clusters(&mut self, active_cluster_ids: &[usize]) {
        self.tlb = ClusterTlb::new();
        let mut slot = 0u8;
        for &cid in active_cluster_ids {
            if cid < TOTAL_LOGICAL_CLUSTERS && (slot as usize) < self.max_physical_slots {
                self.tlb.logical_to_physical[cid] = slot;
                slot += 1;
            }
        }
        self.tlb.physical_slot_count = slot;
    }
}

/// Global Manager for Compacted Model
pub struct ModelJaggedMemoryManager {
    pub layers: Vec<LayerJaggedPool>,
    pub bytes_per_cluster: usize,
}

impl ModelJaggedMemoryManager {
    pub fn new() -> Self {
        // In 3-bits: 216 neurons * 5120 floats * 3 bits / 8 = 414,720 bytes per cluster (405 KB)
        let bytes_per_cluster = (NEURONS_PER_CLUSTER * EMBED_DIM * 3) / 8;
        let mut layers = Vec::with_capacity(NUM_LAYERS);

        for l in 0..NUM_LAYERS {
            let slots = if l < 5 || l >= 44 { 16 } else { 22 };
            layers.push(LayerJaggedPool::new(l, slots, bytes_per_cluster));
        }

        Self {
            layers,
            bytes_per_cluster,
        }
    }

    /// Computes total memory consumed by compacted vs rigid dense model
    pub fn calculate_memory_stats(&self) -> (f64, f64, f64) {
        let dense_ffn_bytes = NUM_LAYERS * TOTAL_LOGICAL_CLUSTERS * self.bytes_per_cluster;
        let compacted_ffn_bytes: usize = self.layers.iter().map(|l| l.allocated_bytes).sum();
        
        let attention_embeddings_bytes = 2_900_000_000usize; // 2.9 GB fixed (Attention + Embeddings)

        let total_dense_gb = (dense_ffn_bytes + attention_embeddings_bytes) as f64 / 1e9;
        let total_compacted_gb = (compacted_ffn_bytes + attention_embeddings_bytes) as f64 / 1e9;
        let savings_percent = (1.0 - (total_compacted_gb / total_dense_gb)) * 100.0;

        (total_dense_gb, total_compacted_gb, savings_percent)
    }
}

// ============================================================================
// BCSR (BLOCK COMPRESSED SPARSE ROW) STRUCTURE AND AVX2 SIMD KERNELS
// Golub & Van Loan (Matrix Computations, Section 1.1) + Yousef Saad (Sparse Linear Systems)
// ============================================================================

/// Block-Column Major representation of W_down for Autoregressive Inference
/// Each cluster stores a contiguous matrix of size [d_model, cluster_size].
/// Evaluating only active clusters allows hardware stream prefetcher to read
/// 100% contiguous cache lines, avoiding TLB misses and DRAM strides.
#[derive(Debug, Clone)]
pub struct BlockColumnDownProjection {
    pub d_model: usize,
    pub d_ff: usize,
    pub cluster_size: usize,
    pub num_clusters: usize,
    pub block_size_floats: usize,
    /// Data stored in contiguous memory: [num_clusters * d_model * cluster_size]
    pub data: Vec<f32>,
}

impl BlockColumnDownProjection {
    /// Reorganizes a conventional row-major W_down matrix [d_model, d_ff]
    /// into Block-Column Major format (BCSR).
    /// Amortized cost: executes once during model loading.
    pub fn transmute_from_row_major(
        dense_w_down: &[f32],
        d_model: usize,
        d_ff: usize,
        cluster_size: usize,
    ) -> Self {
        assert_eq!(dense_w_down.len(), d_model * d_ff);
        assert_eq!(d_ff % cluster_size, 0, "d_ff must be an exact multiple of cluster_size");

        let num_clusters = d_ff / cluster_size;
        let block_size_floats = d_model * cluster_size;
        let mut data = vec![0.0f32; num_clusters * block_size_floats];

        for c in 0..num_clusters {
            let cluster_base = c * block_size_floats;
            let col_start = c * cluster_size;

            for r in 0..d_model {
                let row_in_block = cluster_base + r * cluster_size;
                let dense_row_offset = r * d_ff + col_start;

                for k in 0..cluster_size {
                    data[row_in_block + k] = dense_w_down[dense_row_offset + k];
                }
            }
        }

        Self {
            d_model,
            d_ff,
            cluster_size,
            num_clusters,
            block_size_floats,
            data,
        }
    }

    /// Obtains contiguous reference to a specific cluster block
    #[inline(always)]
    pub fn get_cluster_block(&self, cluster_id: usize) -> &[f32] {
        let offset = cluster_id * self.block_size_floats;
        &self.data[offset..offset + self.block_size_floats]
    }

    /// Executes down-projection physically skipping dormant clusters.
    /// Z += Sum_{c in active} W_down^(c) * Y^(c)
    pub fn compute_outer_product_saxpy(
        &self,
        y_activations: &[f32],
        active_clusters: &[usize],
        z_out: &mut [f32],
    ) {
        assert_eq!(z_out.len(), self.d_model);
        assert!(y_activations.len() >= self.num_clusters * self.cluster_size);

        #[cfg(target_arch = "x86_64")]
        let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;

        for &cid in active_clusters {
            if cid >= self.num_clusters {
                continue;
            }

            let y_offset = cid * self.cluster_size;
            let cluster_base_offset = cid * self.block_size_floats;

            if has_avx2 && self.cluster_size == 256 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    let y_ptr = y_activations.as_ptr().add(y_offset);
                    let block_ptr = self.data.as_ptr().add(cluster_base_offset);

                    for r in 0..self.d_model {
                        let w_row = block_ptr.add(r * 256);
                        let prod = avx2_dot_product_256(w_row, y_ptr);
                        *z_out.get_unchecked_mut(r) += prod;
                    }
                }
            } else {
                let y_slice = &y_activations[y_offset..y_offset + self.cluster_size];
                let block = &self.data[cluster_base_offset..cluster_base_offset + self.block_size_floats];

                for r in 0..self.d_model {
                    let w_row = &block[r * self.cluster_size..(r + 1) * self.cluster_size];
                    let mut sum = 0.0f32;
                    for k in 0..self.cluster_size {
                        sum += w_row[k] * y_slice[k];
                    }
                    z_out[r] += sum;
                }
            }
        }
    }
}

/// Micro-kernel AVX2 + FMA: Dot product of 256 floats
/// Uses 4 unrolled YMM vector accumulators (12 registers in total)
/// without register spilling to call stack.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn avx2_dot_product_256(a: *const f32, b: *const f32) -> f32 {
    use core::arch::x86_64::*;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    // 256 elements = 8 iterations of 32 floats (4 YMM registers x 8 floats)
    for i in 0..8 {
        let offset = i * 32;
        let va0 = _mm256_loadu_ps(a.add(offset));
        let vb0 = _mm256_loadu_ps(b.add(offset));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

        let va1 = _mm256_loadu_ps(a.add(offset + 8));
        let vb1 = _mm256_loadu_ps(b.add(offset + 8));
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);

        let va2 = _mm256_loadu_ps(a.add(offset + 16));
        let vb2 = _mm256_loadu_ps(b.add(offset + 16));
        acc2 = _mm256_fmadd_ps(va2, vb2, acc2);

        let va3 = _mm256_loadu_ps(a.add(offset + 24));
        let vb3 = _mm256_loadu_ps(b.add(offset + 24));
        acc3 = _mm256_fmadd_ps(va3, vb3, acc3);
    }

    let sum01 = _mm256_add_ps(acc0, acc1);
    let sum23 = _mm256_add_ps(acc2, acc3);
    let sum_all = _mm256_add_ps(sum01, sum23);

    // Horizontal reduction of 8 floats to 1 f32 scalar
    let hi128 = _mm256_extractf128_ps(sum_all, 1);
    let lo128 = _mm256_castps256_ps128(sum_all);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehl_ps(sum128, sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_shuffle_ps(sums, sums, 1);
    let final_val = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(final_val)
}

/// Micro-kernel AVX2 + FMA: Dot product of arbitrary length
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn avx2_dot_product_unrolled(a: *const f32, b: *const f32, len: usize) -> f32 {
    use core::arch::x86_64::*;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let chunks = len / 32;
    let remainder = len % 32;

    for i in 0..chunks {
        let offset = i * 32;
        let va0 = _mm256_loadu_ps(a.add(offset));
        let vb0 = _mm256_loadu_ps(b.add(offset));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

        let va1 = _mm256_loadu_ps(a.add(offset + 8));
        let vb1 = _mm256_loadu_ps(b.add(offset + 8));
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);

        let va2 = _mm256_loadu_ps(a.add(offset + 16));
        let vb2 = _mm256_loadu_ps(b.add(offset + 16));
        acc2 = _mm256_fmadd_ps(va2, vb2, acc2);

        let va3 = _mm256_loadu_ps(a.add(offset + 24));
        let vb3 = _mm256_loadu_ps(b.add(offset + 24));
        acc3 = _mm256_fmadd_ps(va3, vb3, acc3);
    }

    let sum01 = _mm256_add_ps(acc0, acc1);
    let sum23 = _mm256_add_ps(acc2, acc3);
    let sum_all = _mm256_add_ps(sum01, sum23);

    let hi128 = _mm256_extractf128_ps(sum_all, 1);
    let lo128 = _mm256_castps256_ps128(sum_all);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehl_ps(sum128, sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_shuffle_ps(sums, sums, 1);
    let final_val = _mm_add_ss(sums, shuf2);
    let mut total = _mm_cvtss_f32(final_val);

    if remainder > 0 {
        let start = chunks * 32;
        for r in 0..remainder {
            total += *a.add(start + r) * *b.add(start + r);
        }
    }
    total
}

/// SiLU (Swish-1) activation function
#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Jagged Sliced FFN Layer Evaluation Engine
/// Evaluates SwiGLU FFN physically skipping dormant clusters in W_gate, W_up, and W_down.
pub struct JaggedSlicedFfnEngine;

impl JaggedSlicedFfnEngine {
    /// Evaluates complete SwiGLU FFN layer:
    /// 1. Up-projection: W_gate and W_up evaluated only for neurons in active_clusters.
    /// 2. SwiGLU: SiLU(gate) * up in local space.
    /// 3. Down-projection: W_down_bcsr evaluated via outer-product accumulation (Outer-Product SAXPY).
    pub fn compute_sliced_ffn(
        x_in: &[f32],
        w_gate: &[f32],
        w_up: &[f32],
        w_down_bcsr: &BlockColumnDownProjection,
        active_clusters: &[usize],
        d_model: usize,
        d_ff: usize,
        z_out: &mut [f32],
    ) {
        assert_eq!(x_in.len(), d_model);
        assert_eq!(z_out.len(), d_model);
        assert_eq!(w_gate.len(), d_ff * d_model);
        assert_eq!(w_up.len(), d_ff * d_model);

        // Intermediate activation vector initialized to zero
        let mut y_act = vec![0.0f32; d_ff];

        #[cfg(target_arch = "x86_64")]
        let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;

        let cluster_size = w_down_bcsr.cluster_size;

        // --- PHASE 1: SPARSE UP-PROJECTION (W_gate and W_up) ---
        // ONLY rows of active clusters are computed
        for &cid in active_clusters {
            let start_n = cid * cluster_size;
            let end_n = (start_n + cluster_size).min(d_ff);

            for n in start_n..end_n {
                let row_offset = n * d_model;

                let (gate_val, up_val) = if has_avx2 {
                    #[cfg(target_arch = "x86_64")]
                    unsafe {
                        let g_ptr = w_gate.as_ptr().add(row_offset);
                        let u_ptr = w_up.as_ptr().add(row_offset);
                        let x_ptr = x_in.as_ptr();

                        let g = avx2_dot_product_unrolled(g_ptr, x_ptr, d_model);
                        let u = avx2_dot_product_unrolled(u_ptr, x_ptr, d_model);
                        (g, u)
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    (0.0, 0.0)
                } else {
                    let g_row = &w_gate[row_offset..row_offset + d_model];
                    let u_row = &w_up[row_offset..row_offset + d_model];
                    let mut g = 0.0f32;
                    let mut u = 0.0f32;
                    for k in 0..d_model {
                        g += g_row[k] * x_in[k];
                        u += u_row[k] * x_in[k];
                    }
                    (g, u)
                };

                // SwiGLU activation
                y_act[n] = silu(gate_val) * up_val;
            }
        }

        // --- PHASE 2: SPARSE DOWN-PROJECTION (W_down BCSR) ---
        // Z += Sum_{c in active} W_down^(c) * Y^(c)
        z_out.fill(0.0f32);
        w_down_bcsr.compute_outer_product_saxpy(&y_act, active_clusters, z_out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bcsr_transmute_and_outer_product_exactness() {
        let d_model = 64;
        let d_ff = 512;
        let cluster_size = 256;
        let num_clusters = d_ff / cluster_size; // 2 clusters

        // Synthetic deterministic non-trivial W_down matrix
        let mut dense_w_down = vec![0.0f32; d_model * d_ff];
        for r in 0..d_model {
            for c in 0..d_ff {
                dense_w_down[r * d_ff + c] = ((r * 17 + c * 31) % 100) as f32 / 100.0;
            }
        }

        let bcsr = BlockColumnDownProjection::transmute_from_row_major(
            &dense_w_down,
            d_model,
            d_ff,
            cluster_size,
        );

        assert_eq!(bcsr.num_clusters, num_clusters);
        assert_eq!(bcsr.data.len(), d_model * d_ff);

        // Activation vector Y
        let mut y = vec![0.0f32; d_ff];
        for i in 0..d_ff {
            y[i] = ((i * 13) % 50) as f32 / 50.0;
        }

        // Case 1: All clusters active (exact dense result)
        let mut z_dense = vec![0.0f32; d_model];
        for r in 0..d_model {
            let mut sum = 0.0f32;
            for c in 0..d_ff {
                sum += dense_w_down[r * d_ff + c] * y[c];
            }
            z_dense[r] = sum;
        }

        let mut z_bcsr_all = vec![0.0f32; d_model];
        bcsr.compute_outer_product_saxpy(&y, &[0, 1], &mut z_bcsr_all);

        for r in 0..d_model {
            let diff = (z_dense[r] - z_bcsr_all[r]).abs();
            let rel_diff = diff / z_dense[r].abs().max(1.0);
            assert!(
                rel_diff < 1e-4,
                "Error relativo excesivo en fila {}: denso={}, bcsr={}, rel_diff={}",
                r,
                z_dense[r],
                z_bcsr_all[r],
                rel_diff
            );
        }

        // Case 2: Only cluster 0 active (cluster 1 dormant)
        // Result must match multiplying with y[256..512] = 0
        let mut y_sparse = y.clone();
        for i in 256..512 {
            y_sparse[i] = 0.0;
        }

        let mut z_expected_sparse = vec![0.0f32; d_model];
        for r in 0..d_model {
            let mut sum = 0.0f32;
            for c in 0..d_ff {
                sum += dense_w_down[r * d_ff + c] * y_sparse[c];
            }
            z_expected_sparse[r] = sum;
        }

        let mut z_bcsr_sparse = vec![0.0f32; d_model];
        bcsr.compute_outer_product_saxpy(&y, &[0], &mut z_bcsr_sparse);

        for r in 0..d_model {
            let diff = (z_expected_sparse[r] - z_bcsr_sparse[r]).abs();
            let rel_diff = diff / z_expected_sparse[r].abs().max(1.0);
            assert!(
                rel_diff < 1e-4,
                "Error relativo excesivo en fila sparse {}: esperado={}, bcsr={}, rel_diff={}",
                r,
                z_expected_sparse[r],
                z_bcsr_sparse[r],
                rel_diff
            );
        }
    }

    #[test]
    fn test_jagged_sliced_ffn_engine_numerical_soundness() {
        let d_model = 128;
        let d_ff = 512;
        let cluster_size = 256;

        let x_in = vec![0.5f32; d_model];
        let w_gate = vec![0.01f32; d_ff * d_model];
        let w_up = vec![0.02f32; d_ff * d_model];
        let dense_w_down = vec![0.03f32; d_model * d_ff];

        let bcsr_down = BlockColumnDownProjection::transmute_from_row_major(
            &dense_w_down,
            d_model,
            d_ff,
            cluster_size,
        );

        let mut z_out = vec![0.0f32; d_model];
        JaggedSlicedFfnEngine::compute_sliced_ffn(
            &x_in,
            &w_gate,
            &w_up,
            &bcsr_down,
            &[0], // Only cluster 0 active
            d_model,
            d_ff,
            &mut z_out,
        );

        // Verify output is non-trivial and numerically stable
        assert!(z_out[0] > 0.0);
        assert!(!z_out[0].is_nan());
        assert!(!z_out[0].is_infinite());
    }
}
