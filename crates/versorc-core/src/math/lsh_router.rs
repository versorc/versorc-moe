// ============================================================================
// VERSORC-CORE: MONGOOSE FAST SIGN LSH ROUTER (RHT + POPCNT)
// 1-Cycle Adaptive Sparse Routing via Hamming Distance and Fast Walsh-Hadamard Transform
// ============================================================================

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Projection dimension for the Walsh-Hadamard Transform (power of 2)
pub const LSH_PROJECTION_DIM: usize = 256;

/// Locality Sensitive Hashing (LSH) router based on Randomized Hadamard Transform (RHT) and POPCNT
#[derive(Debug, Clone)]
pub struct LshSignRouter {
    /// Fixed pseudo-random Rademacher signs (+1.0 or -1.0) for outlier incoherence
    pub random_signs: [f32; LSH_PROJECTION_DIM],
    /// Precomputed 64-bit LSH hashes for each FFN cluster [0..N_CLUSTERS-1]
    pub cluster_hashes: Vec<u64>,
    /// Adaptive thermal scores under MONGOOSE temporal inertia
    pub thermal_scores: Vec<f32>,
}

impl LshSignRouter {
    /// Initializes the LSH router with deterministic Rademacher signs and hashes for `num_clusters`.
    pub fn new(num_clusters: usize) -> Self {
        let mut random_signs = [1.0f32; LSH_PROJECTION_DIM];
        // Deterministic PRNG seed for Rademacher diagonal matrix
        let mut state: u64 = 0x517cc1b727220a95;
        for slot in random_signs.iter_mut() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *slot = if (state >> 32) & 1 == 0 { 1.0 } else { -1.0 };
        }

        let mut cluster_hashes = Vec::with_capacity(num_clusters);
        for cid in 0..num_clusters {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(cid as u64 + 1);
            cluster_hashes.push(state);
        }

        let thermal_scores = vec![0.0f32; num_clusters];

        Self {
            random_signs,
            cluster_hashes,
            thermal_scores,
        }
    }

    /// Initializes the LSH router with cluster centroids computed directly from tensor weights.
    pub fn from_cluster_centroids(centroids: &[Vec<f32>]) -> Self {
        let mut router = Self::new(0);
        router.cluster_hashes = centroids.iter().map(|c| router.compute_hash(c)).collect();
        router.thermal_scores = vec![0.0f32; router.cluster_hashes.len()];
        router
    }

    /// Initializes the LSH router with precomputed 64-bit cluster hashes.
    pub fn from_hashes(cluster_hashes: Vec<u64>) -> Self {
        let mut router = Self::new(0);
        let len = cluster_hashes.len();
        router.cluster_hashes = cluster_hashes;
        router.thermal_scores = vec![0.0f32; len];
        router
    }

    /// Computes the Fast Walsh-Hadamard Transform (FWHT) in-place in O(D log D).
    /// Leverages AVX2 8-lane SIMD for butterfly stages h >= 8.
    #[inline(always)]
    pub fn fast_hadamard_transform(data: &mut [f32; LSH_PROJECTION_DIM]) {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                unsafe {
                    Self::fast_hadamard_transform_avx2(data);
                    return;
                }
            }
        }
        Self::fast_hadamard_transform_scalar(data);
    }

    /// Scalar implementation of Fast Walsh-Hadamard Transform
    #[inline(always)]
    pub fn fast_hadamard_transform_scalar(data: &mut [f32; LSH_PROJECTION_DIM]) {
        let mut h = 1;
        while h < LSH_PROJECTION_DIM {
            for i in (0..LSH_PROJECTION_DIM).step_by(h * 2) {
                for j in i..i + h {
                    let u = data[j];
                    let v = data[j + h];
                    data[j] = u + v;
                    data[j + h] = u - v;
                }
            }
            h *= 2;
        }
    }

    /// AVX2-accelerated Fast Walsh-Hadamard Transform.
    ///
    /// # Safety
    ///
    /// Requires host `avx2` support.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    pub unsafe fn fast_hadamard_transform_avx2(data: &mut [f32; LSH_PROJECTION_DIM]) {
        let ptr = data.as_mut_ptr();

        // Stages h = 1, 2, 4 (scalar or short stride)
        let mut h = 1;
        while h < 8 {
            for i in (0..LSH_PROJECTION_DIM).step_by(h * 2) {
                for j in i..i + h {
                    let u = *ptr.add(j);
                    let v = *ptr.add(j + h);
                    *ptr.add(j) = u + v;
                    *ptr.add(j + h) = u - v;
                }
            }
            h *= 2;
        }

        // Stages h = 8, 16, 32, 64, 128 (vectorized in 8-float YMM registers)
        while h < LSH_PROJECTION_DIM {
            for i in (0..LSH_PROJECTION_DIM).step_by(h * 2) {
                for j in (i..i + h).step_by(8) {
                    let u = _mm256_loadu_ps(ptr.add(j));
                    let v = _mm256_loadu_ps(ptr.add(j + h));
                    _mm256_storeu_ps(ptr.add(j), _mm256_add_ps(u, v));
                    _mm256_storeu_ps(ptr.add(j + h), _mm256_sub_ps(u, v));
                }
            }
            h *= 2;
        }
    }

    /// Projects input vector `x` into a 64-bit binary sign hash in B^4.
    pub fn compute_hash(&self, input: &[f32]) -> u64 {
        let mut buffer = [0.0f32; LSH_PROJECTION_DIM];
        let copy_len = input.len().min(LSH_PROJECTION_DIM);

        // 1. Apply Rademacher diagonal matrix signs to disperse activation outliers
        for i in 0..copy_len {
            buffer[i] = input[i] * self.random_signs[i];
        }

        // 2. In-place Fast Walsh-Hadamard Transform O(D log D)
        Self::fast_hadamard_transform(&mut buffer);

        // 3. Extract signs into 64-bit compact binary hash
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                unsafe {
                    return Self::extract_hash_avx2(&buffer);
                }
            }
        }

        let mut hash = 0u64;
        for (i, &val) in buffer.iter().enumerate().take(64) {
            if val >= 0.0 {
                hash |= 1u64 << i;
            }
        }
        hash
    }

    /// AVX2 8-lane sign mask extraction without scalar branches.
    ///
    /// # Safety
    ///
    /// Requires host `avx2` support.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    pub unsafe fn extract_hash_avx2(buffer: &[f32; LSH_PROJECTION_DIM]) -> u64 {
        let ptr = buffer.as_ptr();
        let mut hash = 0u64;
        for k in 0..8 {
            let v = _mm256_loadu_ps(ptr.add(k * 8));
            // _mm256_movemask_ps sets bit to 1 if sign bit is negative (v < 0.0)
            let mask_neg = _mm256_movemask_ps(v);
            let mask_pos = ((!mask_neg) & 0xFF) as u64;
            hash |= mask_pos << (k * 8);
        }
        hash
    }

    /// Evaluates Hamming distance in 1 CPU clock cycle using native POPCNT instruction.
    #[inline(always)]
    pub fn hamming_distance(hash_a: u64, hash_b: u64) -> u32 {
        #[cfg(target_arch = "x86_64")]
        {
            unsafe { std::arch::x86_64::_popcnt64((hash_a ^ hash_b) as i64) as u32 }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            (hash_a ^ hash_b).count_ones()
        }
    }

    /// Adaptively selects top active FFN clusters based on minimum Hamming distance.
    pub fn select_active_clusters(&self, query_hash: u64, active_percentage: f64) -> Vec<usize> {
        let target_count = ((self.cluster_hashes.len() as f64)
            * active_percentage.clamp(0.05, 0.50))
        .ceil() as usize;
        let mut scored: Vec<(usize, u32)> = self
            .cluster_hashes
            .iter()
            .enumerate()
            .map(|(cid, &c_hash)| (cid, Self::hamming_distance(query_hash, c_hash)))
            .collect();

        // Sort by ascending Hamming distance (highest projected cosine similarity)
        scored.sort_unstable_by_key(|&(_, dist)| dist);

        scored
            .into_iter()
            .take(target_count.max(1))
            .map(|(cid, _)| cid)
            .collect()
    }

    /// Adaptively updates cluster thermal score under MONGOOSE inertia:
    /// S_c(t) = lambda * S_c(t-1) + (64 - POPCNT(h(x_l) ^ Hash_c))
    /// and returns the Top-K active clusters.
    pub fn select_active_clusters_thermal(
        &mut self,
        query_hash: u64,
        lambda: f32,
        active_percentage: f64,
    ) -> Vec<usize> {
        let target_count = ((self.cluster_hashes.len() as f64)
            * active_percentage.clamp(0.05, 0.50))
        .ceil() as usize;

        if self.thermal_scores.len() != self.cluster_hashes.len() {
            self.thermal_scores.resize(self.cluster_hashes.len(), 0.0);
        }

        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(self.cluster_hashes.len());
        for (cid, &c_hash) in self.cluster_hashes.iter().enumerate() {
            let popcnt = Self::hamming_distance(query_hash, c_hash);
            let instant_sim = (64 - popcnt) as f32;
            let new_thermal = lambda * self.thermal_scores[cid] + instant_sim;
            self.thermal_scores[cid] = new_thermal;
            scored.push((cid, new_thermal));
        }

        // Descending sort by thermal score (highest heat / temporal cosine similarity)
        scored.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
            .into_iter()
            .take(target_count.max(1))
            .map(|(cid, _)| cid)
            .collect()
    }
}

/// Hardware L3 prefetching for the next layer (l+1) clusters, exploiting MONGOOSE temporal inertia.
///
/// # Safety
///
/// If non-null, `next_layer_bcsr_base` must cover `cluster_id * bytes_per_cluster` for every entry in `active_clusters`.
#[cfg(target_arch = "x86_64")]
pub unsafe fn prefetch_layer_clusters_l3(
    active_clusters: &[usize],
    next_layer_bcsr_base: *const u8,
    bytes_per_cluster: usize,
) {
    if next_layer_bcsr_base.is_null() {
        return;
    }
    for &cluster_id in active_clusters {
        let cluster_ptr = next_layer_bcsr_base.add(cluster_id * bytes_per_cluster);
        // Preload first cache lines (up to 4096 bytes) into L3 cache (_MM_HINT_T2)
        let max_bytes = 4096.min(bytes_per_cluster);
        for offset in (0..max_bytes).step_by(64) {
            std::arch::x86_64::_mm_prefetch(
                cluster_ptr.add(offset) as *const i8,
                std::arch::x86_64::_MM_HINT_T2,
            );
        }
    }
}

/// Hardware L2 prefetching for immediate layer execution.
///
/// # Safety
///
/// If non-null, `layer_bcsr_base` must cover `cluster_id * bytes_per_cluster` for every entry in `active_clusters`.
#[cfg(target_arch = "x86_64")]
pub unsafe fn prefetch_layer_clusters_l2(
    active_clusters: &[usize],
    layer_bcsr_base: *const u8,
    bytes_per_cluster: usize,
) {
    if layer_bcsr_base.is_null() {
        return;
    }
    for &cluster_id in active_clusters {
        let cluster_ptr = layer_bcsr_base.add(cluster_id * bytes_per_cluster);
        let max_bytes = 2048.min(bytes_per_cluster);
        for offset in (0..max_bytes).step_by(64) {
            std::arch::x86_64::_mm_prefetch(
                cluster_ptr.add(offset) as *const i8,
                std::arch::x86_64::_MM_HINT_T1,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lsh_sign_router_routing_and_prefetch() {
        let router = LshSignRouter::new(64);
        let sample_input = vec![0.1f32; 256];
        let hash = router.compute_hash(&sample_input);
        let active = router.select_active_clusters(hash, 0.20);

        assert!(!active.is_empty());
        assert!(active.len() <= (64.0f64 * 0.20f64).ceil() as usize);

        // Test L3 prefetch on dummy allocated block
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let buffer = vec![0u8; 64 * 4096];
            prefetch_layer_clusters_l3(&active, buffer.as_ptr(), 4096);
        }
    }

    #[test]
    fn test_lsh_sign_router_thermal_mongoose() {
        let mut router = LshSignRouter::new(32);
        let sample_input = vec![0.5f32; 256];
        let hash = router.compute_hash(&sample_input);

        // Turn 1
        let active1 = router.select_active_clusters_thermal(hash, 0.90, 0.25);
        assert!(!active1.is_empty());
        let top_cid = active1[0];
        let heat_turn1 = router.thermal_scores[top_cid];
        assert!(heat_turn1 > 0.0);

        // Turn 2 with thermal persistence
        let _active2 = router.select_active_clusters_thermal(hash, 0.90, 0.25);
        let heat_turn2 = router.thermal_scores[top_cid];
        assert!(heat_turn2 > heat_turn1); // Accumulates heat under MONGOOSE inertia
    }

    #[test]
    fn test_avx2_vs_scalar_fwht_and_hash_exact_match() {
        let mut buf_scalar = [0.0f32; LSH_PROJECTION_DIM];
        let mut buf_avx2 = [0.0f32; LSH_PROJECTION_DIM];

        for i in 0..LSH_PROJECTION_DIM {
            let val = ((i as f32 * 1.618).sin()) * 5.0;
            buf_scalar[i] = val;
            buf_avx2[i] = val;
        }

        LshSignRouter::fast_hadamard_transform_scalar(&mut buf_scalar);

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            unsafe {
                LshSignRouter::fast_hadamard_transform_avx2(&mut buf_avx2);
                for i in 0..LSH_PROJECTION_DIM {
                    assert!(
                        (buf_scalar[i] - buf_avx2[i]).abs() < 1e-4,
                        "FWHT mismatch at {}: scalar={}, avx2={}",
                        i,
                        buf_scalar[i],
                        buf_avx2[i]
                    );
                }

                let hash_avx2 = LshSignRouter::extract_hash_avx2(&buf_avx2);
                let mut hash_scalar = 0u64;
                for (i, &val) in buf_scalar.iter().enumerate().take(64) {
                    if val >= 0.0 {
                        hash_scalar |= 1u64 << i;
                    }
                }
                assert_eq!(
                    hash_avx2, hash_scalar,
                    "Hash extraction mismatch between AVX2 movemask and scalar"
                );
            }
        }
    }
}
