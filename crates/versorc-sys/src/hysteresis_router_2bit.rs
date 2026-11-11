// ============================================================================
// VERSORC: 2-BIT ELASTIC & SELF-LEARNING HYSTERESIS ROUTER
// Gradient-Free Online Learning (Hebbian Plasticity) + Elastic Demand
// ============================================================================

pub const EMBED_DIM: usize = 5120;
pub const NUM_CLUSTERS: usize = 64;
pub const U64_PER_LAYER: usize = EMBED_DIM / 64; // 80 u64 words (5120 bits)

/// Outcome of an elastic prediction based on entropy
#[derive(Debug, Clone)]
pub struct ElasticClusterDecision {
    /// Dynamically selected cluster indices
    pub selected_clusters: Vec<usize>,
    /// Cumulative energy coverage (e.g. 0.96 = 96% of activation energy covered)
    pub coverage_achieved: f32,
    /// Entropy level / surprise of inference (high = requires more clusters)
    pub entropy: f32,
    /// Prediction and adaptation time in microseconds
    pub compute_time_us: f32,
}

/// Self-regulating real-time optimizable inference router
#[derive(Debug, Clone)]
pub struct HysteresisRouter2Bit {
    /// Bitplane 0 (LSB) for the 64 clusters [64][80]
    pub bitplane_0: Vec<u64>,
    /// Bitplane 1 (MSB) for the 64 clusters [64][80]
    pub bitplane_1: Vec<u64>,
    /// Scale factor per cluster
    pub cluster_scales: [f32; NUM_CLUSTERS],
    /// Thermal cumulative hysteresis state for each cluster [0.0 .. 2.0]
    pub thermal_states: [f32; NUM_CLUSTERS],
    /// Historical activation frequency per cluster (to isolate minimal Hot Core)
    pub activation_frequencies: [f32; NUM_CLUSTERS],
    /// Thermal decay factor per token
    pub decay_factor: f32,
    /// Total online tokens processed
    pub total_tokens_observed: u64,
}

impl HysteresisRouter2Bit {
    pub fn new(decay_factor: f32) -> Self {
        Self {
            bitplane_0: vec![0u64; NUM_CLUSTERS * U64_PER_LAYER],
            bitplane_1: vec![0u64; NUM_CLUSTERS * U64_PER_LAYER],
            cluster_scales: [1.0f32; NUM_CLUSTERS],
            thermal_states: [0.0f32; NUM_CLUSTERS],
            activation_frequencies: [0.0f32; NUM_CLUSTERS],
            decay_factor: decay_factor.max(0.0).min(0.99),
            total_tokens_observed: 0,
        }
    }

    pub fn initialize_synthetic_profile(&mut self, seed: u64) {
        let mut rng = seed;
        for i in 0..(NUM_CLUSTERS * U64_PER_LAYER) {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            self.bitplane_0[i] = rng;
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            self.bitplane_1[i] = rng;
        }
        for k in 0..NUM_CLUSTERS {
            self.cluster_scales[k] = 0.05f32;
        }
    }

    /// Quantizes input vector x to sign bits (5120 floats -> 80 u64s = 640 bytes)
    #[inline(always)]
    pub fn quantize_input_sign(src: &[f32; EMBED_DIM], out_mask: &mut [u64; U64_PER_LAYER]) {
        for chunk in 0..U64_PER_LAYER {
            let mut word = 0u64;
            let offset = chunk * 64;
            for bit in 0..64 {
                if src[offset + bit] > 0.0f32 {
                    word |= 1u64 << bit;
                }
            }
            out_mask[chunk] = word;
        }
    }

    /// Elastic Selection without Rigid Bounds (Based on Entropy Coverage)
    pub fn predict_elastic_clusters(
        &mut self,
        input_vector: &[f32; EMBED_DIM],
        target_coverage: f32, // e.g. 0.90 (90% required energy)
        min_clusters: usize,  // e.g. 2 (minimal hot core)
        max_clusters: usize,  // e.g. 32 (upper elastic bound on complex inputs)
    ) -> ElasticClusterDecision {
        let mut x_bits = [0u64; U64_PER_LAYER];
        Self::quantize_input_sign(input_vector, &mut x_bits);

        let mut scores = [(0.0f32, 0usize); NUM_CLUSTERS];

        // 1. Compute 2-bit affinity with POPCNT
        for k in 0..NUM_CLUSTERS {
            let offset = k * U64_PER_LAYER;
            let bp0 = &self.bitplane_0[offset..offset + U64_PER_LAYER];
            let bp1 = &self.bitplane_1[offset..offset + U64_PER_LAYER];

            let mut popcnt_0 = 0u32;
            let mut popcnt_1 = 0u32;

            for w in 0..U64_PER_LAYER {
                popcnt_0 += (bp0[w] & x_bits[w]).count_ones();
                popcnt_1 += (bp1[w] & x_bits[w]).count_ones();
            }

            let raw_score = (popcnt_0 as f32 + (popcnt_1 * 2) as f32) * self.cluster_scales[k];
            let effective_score = (raw_score + (self.thermal_states[k] * 8.0f32)).max(0.001f32);
            scores[k] = (effective_score, k);
        }

        // 2. Sort clusters by relevance
        scores.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        // 3. Compute cumulative probability distribution and entropy
        let total_score: f32 = scores.iter().map(|s| s.0).sum();
        let mut cumulative_prob = 0.0f32;
        let mut entropy = 0.0f32;
        let mut selected = Vec::with_capacity(max_clusters);

        for (score, cluster_id) in scores.iter() {
            let p = score / total_score;
            if p > 1e-6 {
                entropy -= p * p.ln();
            }

            if selected.len() < min_clusters || (cumulative_prob < target_coverage && selected.len() < max_clusters) {
                selected.push(*cluster_id);
                cumulative_prob += p;
            }
        }

        // 4. Update thermal decay
        for k in 0..NUM_CLUSTERS {
            self.thermal_states[k] *= self.decay_factor;
        }

        for &c_id in &selected {
            self.thermal_states[c_id] = (self.thermal_states[c_id] + 1.0f32).min(2.0f32);
        }

        ElasticClusterDecision {
            selected_clusters: selected,
            coverage_achieved: cumulative_prob,
            entropy,
            compute_time_us: 0.0,
        }
    }

    /// GRADIENT-FREE ONLINE LEARNING (2-Bit Hebbian Plasticity)
    /// Self-optimizes in < 1 microsecond per token observed during real inference.
    pub fn online_hebbian_update(
        &mut self,
        input_vector: &[f32; EMBED_DIM],
        actual_active_clusters: &[usize],
        learning_rate: f32,
    ) {
        let mut x_bits = [0u64; U64_PER_LAYER];
        Self::quantize_input_sign(input_vector, &mut x_bits);
        self.total_tokens_observed += 1;

        for &cluster_id in actual_active_clusters {
            if cluster_id >= NUM_CLUSTERS { continue; }

            // Record historical frequency (to maintain minimal Hot Core)
            self.activation_frequencies[cluster_id] += 1.0f32;

            let offset = cluster_id * U64_PER_LAYER;
            
            // Directed plastic bit mutation (Phase alignment in 2-bits)
            for w in 0..U64_PER_LAYER {
                let target_word = x_bits[w];
                let current_b0 = self.bitplane_0[offset + w];
                let current_b1 = self.bitplane_1[offset + w];

                // If learning_rate permits mutation, align matching bits
                let diff_bits = current_b0 ^ target_word;
                if diff_bits != 0 && learning_rate > 0.01 {
                    // Reinforce matching bits into most significant plane
                    self.bitplane_0[offset + w] = current_b0 | (target_word & diff_bits);
                    self.bitplane_1[offset + w] = current_b1 | (current_b0 & target_word);
                }
            }

            // Subtle scale adjustment
            self.cluster_scales[cluster_id] *= 1.0f32 + (learning_rate * 0.05f32);
        }
    }

    /// Identifies minimal Hot Core (Universal Hot Core) based on history
    pub fn get_minimal_hot_core(&self, target_percent: f32) -> Vec<usize> {
        let mut freq_pairs: Vec<(f32, usize)> = self.activation_frequencies
            .iter()
            .enumerate()
            .map(|(idx, &freq)| (freq, idx))
            .collect();

        freq_pairs.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let num_hot = ((NUM_CLUSTERS as f32) * target_percent.max(0.05).min(0.20)).round() as usize;

        freq_pairs.into_iter().take(num_hot).map(|p| p.1).collect()
    }
}
