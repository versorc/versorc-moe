// ============================================================================
// VERSORC-CORE: STREAMING SIMHASH PROFILER
// Online Rademacher sign random projections for neuron co-activation tracking
// ============================================================================

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

pub const SIMHASH_BITS: usize = 256;
pub const SIMHASH_U64_WORDS: usize = SIMHASH_BITS / 64; // 4 palabras u64 = 32 bytes

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(32))]
pub struct SimHash256 {
    pub words: [u64; SIMHASH_U64_WORDS],
}

impl SimHash256 {
    pub const ZERO: Self = Self { words: [0; 4] };

    #[inline(always)]
    pub fn hamming_distance(&self, other: &Self) -> u32 {
        let mut dist = 0u32;
        for i in 0..SIMHASH_U64_WORDS {
            dist += (self.words[i] ^ other.words[i]).count_ones();
        }
        dist
    }
}

pub struct StreamingSimHashLayer {
    pub d_ff: usize,
    pub num_hyperplanes: usize,
    pub num_tokens: usize,
    hyperplanes: Vec<f32>,  // [B, M_tokens] empaquetado
    accumulators: Vec<f32>, // [d_ff, B]
    pub signatures: Vec<SimHash256>,
}

impl StreamingSimHashLayer {
    pub fn new(d_ff: usize, num_tokens: usize, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let num_hyperplanes = SIMHASH_BITS;
        let mut hyperplanes = vec![0.0f32; num_hyperplanes * num_tokens];

        // Generar signos Rademacher {-1.0, +1.0}
        for val in hyperplanes.iter_mut() {
            *val = if rng.gen_bool(0.5) { 1.0 } else { -1.0 };
        }

        Self {
            d_ff,
            num_hyperplanes,
            num_tokens,
            hyperplanes,
            accumulators: vec![0.0f32; d_ff * num_hyperplanes],
            signatures: vec![SimHash256::ZERO; d_ff],
        }
    }

    /// Streaming O(d_ff * B) update per evaluated token
    #[inline]
    pub fn update_token_activation(
        &mut self,
        token_idx: usize,
        y_act: &[f32],
        w_down_norms: &[f32],
    ) {
        if token_idx >= self.num_tokens {
            return;
        }
        debug_assert_eq!(y_act.len(), self.d_ff);
        debug_assert_eq!(w_down_norms.len(), self.d_ff);

        let t_offset = token_idx;

        for u in 0..self.d_ff {
            let magnitude = y_act[u].abs() * w_down_norms[u];
            if magnitude < 1e-7 {
                continue; // Omitir micro-ruido de SwiGLU
            }

            let acc_offset = u * self.num_hyperplanes;
            for b in 0..self.num_hyperplanes {
                let r_val = self.hyperplanes[b * self.num_tokens + t_offset];
                self.accumulators[acc_offset + b] += magnitude * r_val;
            }
        }
    }

    pub fn hyperplanes(&self) -> &[f32] {
        &self.hyperplanes
    }

    pub fn accumulators_mut(&mut self) -> &mut [f32] {
        &mut self.accumulators
    }

    pub fn hyperplanes_and_accumulators_mut(&mut self) -> (&[f32], &mut [f32]) {
        (&self.hyperplanes, &mut self.accumulators)
    }

    /// Direct O(M * B) update over accumulator slice of length B
    #[inline]
    pub fn update_neuron_in_slice(
        hyperplanes: &[f32],
        num_tokens: usize,
        num_hyperplanes: usize,
        acc_slice: &mut [f32],
        y_u_tokens: &[f32],
        w_down_norm: f32,
    ) {
        let limit = num_tokens.min(y_u_tokens.len());
        for (t, &yu) in y_u_tokens.iter().enumerate().take(limit) {
            let magnitude = yu.abs() * w_down_norm;
            if magnitude < 1e-7 {
                continue;
            }
            for b in 0..num_hyperplanes {
                let r_val = hyperplanes[b * num_tokens + t];
                acc_slice[b] += magnitude * r_val;
            }
        }
    }

    /// O(M * B) update per neuron across all M calibration tokens
    #[inline]
    pub fn update_neuron_tokens(
        &mut self,
        neuron_idx: usize,
        y_u_tokens: &[f32],
        w_down_norm: f32,
    ) {
        if neuron_idx >= self.d_ff {
            return;
        }
        let acc_offset = neuron_idx * self.num_hyperplanes;
        let limit = self.num_tokens.min(y_u_tokens.len());

        for (t, &yu) in y_u_tokens.iter().enumerate().take(limit) {
            let magnitude = yu.abs() * w_down_norm;
            if magnitude < 1e-7 {
                continue;
            }
            for b in 0..self.num_hyperplanes {
                let r_val = self.hyperplanes[b * self.num_tokens + t];
                self.accumulators[acc_offset + b] += magnitude * r_val;
            }
        }
    }

    /// Finalizes packed bit signature after processing M tokens
    pub fn finalize_signatures(&mut self) {
        for u in 0..self.d_ff {
            let acc_offset = u * self.num_hyperplanes;
            let mut words = [0u64; SIMHASH_U64_WORDS];

            for b in 0..self.num_hyperplanes {
                if self.accumulators[acc_offset + b] >= 0.0 {
                    let word_idx = b / 64;
                    let bit_idx = b % 64;
                    words[word_idx] |= 1u64 << bit_idx;
                }
            }
            self.signatures[u] = SimHash256 { words };
        }

        // Free temporary floating-point accumulator memory
        self.accumulators.clear();
        self.accumulators.shrink_to_fit();
    }
}
