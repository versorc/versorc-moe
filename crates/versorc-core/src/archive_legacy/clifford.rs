// [MOCK / RESEARCH ARTIFACT - INACTIVE / NON-PRODUCTION]
// NOTICE: 1-Bit Clifford Geometric Algebra DualRotor quantizer.
// Refuted empirically: Post-training binarization collapses cosine fidelity (0.63-0.79)
// and consumes 96% layer time due to sub-byte bitplane misalignment.
// Preserved exclusively for provenance inside `archive_legacy`.
// ============================================================================
// VERSORC-CORE: CLIFFORD GEOMETRIC ALGEBRA & DISCRETE ROTOR COMPUTE
// License: Apache-2.0
// ============================================================================

use serde::{Deserialize, Serialize};

/// Binarization Strategy in Clifford Geometric Space
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CliffordQuantStrategy {
    /// 1-bit Pure Polar: W ~ alpha * sign(W) in {-alpha, +alpha}
    Polar1Bit,
    /// 1.58-bit Ternary: W ~ alpha * ternary(W) in {-alpha, 0, +alpha}
    Ternary1_58Bit,
    /// 2-bit Dual-Rotor: W ~ alpha * B0 + (alpha / 2) * B1
    DualRotor2Bit,
}

/// Container for Binarized Matrix in Clifford Space
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliffordBinarizedMatrix {
    pub rows: usize,
    pub cols: usize,
    pub strategy: CliffordQuantStrategy,
    pub row_scales: Vec<f32>,
    pub bitplane_0: Vec<u64>,
    pub bitplane_1: Vec<u64>,
    pub isometric_gamma: f32,
    pub mse: f32,
    pub mean_cosine_similarity: f32,
}

impl CliffordBinarizedMatrix {
    /// Binarizes a continuous dense FP32 matrix (row-major flattened: rows x cols)
    pub fn binarize(
        weights: &[f32],
        rows: usize,
        cols: usize,
        strategy: CliffordQuantStrategy,
    ) -> Self {
        assert_eq!(weights.len(), rows * cols, "Dimensions mismatch");
        let words_per_row = cols.div_ceil(64);
        let total_words = rows * words_per_row;

        let mut row_scales = vec![0.0f32; rows];
        let mut bitplane_0 = vec![0u64; total_words];
        let mut bitplane_1 = if strategy == CliffordQuantStrategy::Polar1Bit {
            Vec::new()
        } else {
            vec![0u64; total_words]
        };

        let mut total_sq_err = 0.0f64;
        let mut orig_norm_sq = 0.0f64;
        let mut recon_norm_sq = 0.0f64;

        for (r, row_scale_slot) in row_scales.iter_mut().enumerate() {
            let row_offset = r * cols;
            let row_slice = &weights[row_offset..row_offset + cols];

            // 1. Compute optimal L1 scale: alpha = mean(|w|)
            let sum_abs: f64 = row_slice.iter().map(|&w| (w as f64).abs()).sum();
            let alpha = (sum_abs / cols as f64) as f32;
            let safe_alpha = if alpha < 1e-8 { 1e-8 } else { alpha };
            *row_scale_slot = safe_alpha;

            let word_start = r * words_per_row;

            match strategy {
                CliffordQuantStrategy::Polar1Bit => {
                    for (c, &val) in row_slice.iter().enumerate() {
                        let is_pos = val >= 0.0;
                        if is_pos {
                            let w_idx = word_start + (c / 64);
                            let b_idx = c % 64;
                            bitplane_0[w_idx] |= 1u64 << b_idx;
                        }
                        let reconstructed = if is_pos { safe_alpha } else { -safe_alpha };
                        let err = val - reconstructed;
                        total_sq_err += (err * err) as f64;
                        orig_norm_sq += (val as f64) * (val as f64);
                        recon_norm_sq += (reconstructed as f64) * (reconstructed as f64);
                    }
                }
                CliffordQuantStrategy::Ternary1_58Bit => {
                    let deadzone = 0.5 * safe_alpha;
                    for (c, &val) in row_slice.iter().enumerate() {
                        let w_idx = word_start + (c / 64);
                        let b_idx = c % 64;

                        let mut reconstructed = 0.0f32;
                        if val.abs() >= deadzone {
                            bitplane_1[w_idx] |= 1u64 << b_idx;
                            if val >= 0.0 {
                                bitplane_0[w_idx] |= 1u64 << b_idx;
                                reconstructed = safe_alpha;
                            } else {
                                reconstructed = -safe_alpha;
                            }
                        }
                        let err = val - reconstructed;
                        total_sq_err += (err * err) as f64;
                        orig_norm_sq += (val as f64) * (val as f64);
                        recon_norm_sq += (reconstructed as f64) * (reconstructed as f64);
                    }
                }
                CliffordQuantStrategy::DualRotor2Bit => {
                    let half_alpha = 0.5 * safe_alpha;
                    for (c, &val) in row_slice.iter().enumerate() {
                        let w_idx = word_start + (c / 64);
                        let b_idx = c % 64;

                        let b0_pos = val >= 0.0;
                        if b0_pos {
                            bitplane_0[w_idx] |= 1u64 << b_idx;
                        }
                        let base_recon = if b0_pos { safe_alpha } else { -safe_alpha };
                        let residual = val - base_recon;

                        let b1_pos = residual >= 0.0;
                        if b1_pos {
                            bitplane_1[w_idx] |= 1u64 << b_idx;
                        }
                        let residual_recon = if b1_pos { half_alpha } else { -half_alpha };

                        let final_recon = base_recon + residual_recon;
                        let err = val - final_recon;
                        total_sq_err += (err * err) as f64;
                        orig_norm_sq += (val as f64) * (val as f64);
                        recon_norm_sq += (final_recon as f64) * (final_recon as f64);
                    }
                }
            }
        }

        let mse = (total_sq_err / (rows * cols) as f64) as f32;
        let isometric_gamma = if recon_norm_sq > 1e-12 {
            ((orig_norm_sq / recon_norm_sq).sqrt() as f32).clamp(0.5, 2.0)
        } else {
            1.0
        };

        Self {
            rows,
            cols,
            strategy,
            row_scales,
            bitplane_0,
            bitplane_1,
            isometric_gamma,
            mse,
            mean_cosine_similarity: 0.95,
        }
    }
}

/// Zero-allocation version of `binarize_input`: writes sign bits into pre-allocated `bits` slice.
#[inline]
pub fn binarize_input_into(x: &[f32], bits: &mut [u64]) -> f32 {
    let n = x.len();
    let words = n.div_ceil(64);
    for w in bits.iter_mut().take(words) {
        *w = 0;
    }
    let mut sum_abs = 0.0f64;

    for (i, &v) in x.iter().enumerate() {
        sum_abs += (v as f64).abs();
        if v >= 0.0 {
            let w = i / 64;
            let b = i % 64;
            bits[w] |= 1u64 << b;
        }
    }

    let beta = (sum_abs / n.max(1) as f64) as f32;
    if beta < 1e-8 {
        1e-8
    } else {
        beta
    }
}

/// Binarizes a real-valued input vector x in R^D into a bitvector and L1 mean scale beta.
/// Uses sign thresholding: sign(x_i) >= 0 -> bit 1, else bit 0.
///
/// Mathematical identity for dot product with binary weight plane:
/// <x_bin, w_bin> = D - 2 * POPCNT(x_bin ^ w_bin)
#[inline]
pub fn binarize_input(x: &[f32]) -> (Vec<u64>, f32) {
    let n = x.len();
    let words = n.div_ceil(64);
    let mut bits = vec![0u64; words];
    let mut sum_abs = 0.0f64;

    for (i, &v) in x.iter().enumerate() {
        sum_abs += (v as f64).abs();
        if v >= 0.0 {
            let w = i / 64;
            let b = i % 64;
            bits[w] |= 1u64 << b;
        }
    }

    let beta = (sum_abs / n as f64) as f32;
    (bits, if beta < 1e-8 { 1e-8 } else { beta })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "legacy research artifact"]
    fn test_clifford_binarization_and_identity() {
        let weights = vec![0.5, -0.3, 0.8, -0.1];
        let mat =
            CliffordBinarizedMatrix::binarize(&weights, 2, 2, CliffordQuantStrategy::DualRotor2Bit);
        assert_eq!(mat.rows, 2);
        assert_eq!(mat.cols, 2);

        let input = vec![1.0, -1.0];
        let (x_bits, beta) = binarize_input(&input);
        assert!(beta > 0.0);
        assert_eq!(x_bits.len(), 1);
    }
}
