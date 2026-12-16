// ============================================================================
// VERSORC-CORE: BALANCED CLUSTER PARTITIONER
// Partitions d_ff neurons into K clusters of exact cardinality |c| = 256
// based on SimHash Hamming affinity with 2-opt local search refinement
// ============================================================================

use super::simhash_profiler::SimHash256;

pub const CLUSTER_SIZE: usize = 256;

#[derive(Clone, Debug)]
pub struct BalancedPartitionResult {
    pub cluster_assignments: Vec<usize>,    // [d_ff] -> cluster_id
    pub permutation_indices: Vec<usize>,    // [d_ff] nuevo orden contiguo P
    pub cluster_centroids: Vec<SimHash256>, // [num_clusters]
}

pub struct BalancedPartitioner {
    d_ff: usize,
    num_clusters: usize,
    cluster_size: usize,
}

impl BalancedPartitioner {
    pub fn new(d_ff: usize) -> Self {
        assert_eq!(d_ff % CLUSTER_SIZE, 0, "d_ff must be a multiple of 256");
        Self {
            d_ff,
            num_clusters: d_ff / CLUSTER_SIZE,
            cluster_size: CLUSTER_SIZE,
        }
    }

    pub fn new_flexible(n_items: usize, cluster_size: usize) -> Self {
        let cs = cluster_size.max(1);
        let num_clusters = n_items.div_ceil(cs);
        Self {
            d_ff: n_items,
            num_clusters: num_clusters.max(1),
            cluster_size: cs,
        }
    }

    pub fn partition(&self, signatures: &[SimHash256]) -> BalancedPartitionResult {
        if signatures.is_empty() {
            return BalancedPartitionResult {
                cluster_assignments: Vec::new(),
                permutation_indices: Vec::new(),
                cluster_centroids: Vec::new(),
            };
        }
        assert_eq!(signatures.len(), self.d_ff);
        let k = self.num_clusters;

        // 1. Initialization: Binary K-Means++ for seed centroids
        let mut centroids = Vec::with_capacity(k);
        centroids.push(signatures[0]);

        for _ in 1..k {
            let mut best_candidate = signatures[0];
            let mut max_min_dist = 0u32;

            for sig in signatures.iter() {
                let min_dist_to_existing = centroids
                    .iter()
                    .map(|c| sig.hamming_distance(c))
                    .min()
                    .unwrap_or(0);

                if min_dist_to_existing > max_min_dist {
                    max_min_dist = min_dist_to_existing;
                    best_candidate = *sig;
                }
            }
            centroids.push(best_candidate);
        }

        // 2. Assignment with Quota Constraint
        let mut cluster_counts = vec![0usize; k];
        let mut assignments = vec![usize::MAX; self.d_ff];

        let cluster_capacity = |c: usize| -> usize {
            if c + 1 == k && !self.d_ff.is_multiple_of(self.cluster_size) {
                self.d_ff % self.cluster_size
            } else {
                self.cluster_size
            }
        };

        // Assignment order by 'urgency' (margin over 2nd best choice)
        let mut preferences: Vec<(usize, usize, usize, u32)> = Vec::with_capacity(self.d_ff);

        for (u, sig) in signatures.iter().enumerate() {
            let mut dists: Vec<(usize, u32)> = centroids
                .iter()
                .enumerate()
                .map(|(c_idx, c_sig)| (c_idx, sig.hamming_distance(c_sig)))
                .collect();
            dists.sort_unstable_by_key(|&(_, d)| d);

            let c_best = dists[0].0;
            let c_second = if dists.len() > 1 {
                dists[1].0
            } else {
                dists[0].0
            };
            let delta = if dists.len() > 1 {
                dists[1].1 - dists[0].1
            } else {
                0
            };
            preferences.push((u, c_best, c_second, delta));
        }

        preferences.sort_unstable_by_key(|a| std::cmp::Reverse(a.3));

        for &(u, c_best, c_second, _) in &preferences {
            if cluster_counts[c_best] < cluster_capacity(c_best) {
                assignments[u] = c_best;
                cluster_counts[c_best] += 1;
            } else if cluster_counts[c_second] < cluster_capacity(c_second) {
                assignments[u] = c_second;
                cluster_counts[c_second] += 1;
            } else {
                let mut fallback_cluster = 0;
                let mut min_d = u32::MAX;
                for c in 0..k {
                    if cluster_counts[c] < cluster_capacity(c) {
                        let d = signatures[u].hamming_distance(&centroids[c]);
                        if d < min_d {
                            min_d = d;
                            fallback_cluster = c;
                        }
                    }
                }
                assignments[u] = fallback_cluster;
                cluster_counts[fallback_cluster] += 1;
            }
        }

        // 3. Local 2-Opt swap refinement (swaps that minimize Hamming distances)
        let mut improved = true;
        let mut iterations = 0;

        while improved && iterations < 15 {
            improved = false;
            iterations += 1;

            for u in 0..self.d_ff {
                let c_u = assignments[u];
                let dist_u_curr = signatures[u].hamming_distance(&centroids[c_u]);

                // Try swapping with a sample of neurons in other clusters
                for v in (u + 1..self.d_ff).step_by(7) {
                    let c_v = assignments[v];
                    if c_u == c_v {
                        continue;
                    }

                    let dist_v_curr = signatures[v].hamming_distance(&centroids[c_v]);
                    let dist_u_new = signatures[u].hamming_distance(&centroids[c_v]);
                    let dist_v_new = signatures[v].hamming_distance(&centroids[c_u]);

                    if (dist_u_new + dist_v_new) < (dist_u_curr + dist_v_curr) {
                        assignments[u] = c_v;
                        assignments[v] = c_u;
                        improved = true;
                        break;
                    }
                }
            }

            // Recalculate bitwise majority centroids
            Self::update_majority_centroids(signatures, &assignments, &mut centroids);
        }

        // 4. Construct permutation vector P (contiguous indices per cluster)
        let mut permutation_indices = Vec::with_capacity(self.d_ff);
        for c in 0..k {
            for (u, &assigned_c) in assignments.iter().enumerate() {
                if assigned_c == c {
                    permutation_indices.push(u);
                }
            }
        }

        assert_eq!(permutation_indices.len(), self.d_ff);

        BalancedPartitionResult {
            cluster_assignments: assignments,
            permutation_indices,
            cluster_centroids: centroids,
        }
    }

    fn update_majority_centroids(
        signatures: &[SimHash256],
        assignments: &[usize],
        centroids: &mut [SimHash256],
    ) {
        let k = centroids.len();
        let mut bit_counts = vec![[0u32; 256]; k];

        for (u, &c) in assignments.iter().enumerate() {
            if c >= k {
                continue;
            }
            let sig = &signatures[u];
            for (b, count) in bit_counts[c].iter_mut().enumerate() {
                let w = b / 64;
                let bit = b % 64;
                if (sig.words[w] & (1u64 << bit)) != 0 {
                    *count += 1;
                }
            }
        }

        for c in 0..k {
            let mut words = [0u64; 4];
            for b in 0..256 {
                // If more than 128 of the 256 neurons have bit 1, the centroid sets bit 1
                if bit_counts[c][b] >= 128 {
                    words[b / 64] |= 1u64 << (b % 64);
                }
            }
            centroids[c] = SimHash256 { words };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::graph::simhash_profiler::StreamingSimHashLayer;

    #[test]
    fn test_balanced_partitioner_exact_cardinality() {
        let d_ff = 1024; // 4 clusters of 256
        let num_tokens = 32;
        let mut simhash = StreamingSimHashLayer::new(d_ff, num_tokens, 42);

        let w_down_norms = vec![1.0f32; d_ff];
        for t in 0..num_tokens {
            let mut y = vec![0.0f32; d_ff];
            for (i, slot) in y.iter_mut().enumerate() {
                *slot = ((i * 17 + t * 31) % 100) as f32 / 100.0;
            }
            simhash.update_token_activation(t, &y, &w_down_norms);
        }
        simhash.finalize_signatures();

        let partitioner = BalancedPartitioner::new(d_ff);
        let res = partitioner.partition(&simhash.signatures);

        assert_eq!(res.permutation_indices.len(), d_ff);
        assert_eq!(res.cluster_assignments.len(), d_ff);

        let mut counts = [0usize; 4];
        for &c in &res.cluster_assignments {
            counts[c] += 1;
        }

        for (c, &cnt) in counts.iter().enumerate() {
            assert_eq!(cnt, 256, "Cluster {} has {} neurons, expected 256", c, cnt);
        }

        // Verify permutation is a true permutation of 0..d_ff
        let mut seen = vec![false; d_ff];
        for &idx in &res.permutation_indices {
            assert!(!seen[idx], "Duplicate index in permutation: {}", idx);
            seen[idx] = true;
        }
        assert!(
            seen.iter().all(|&s| s),
            "Not all neurons covered in permutation"
        );
    }
}
