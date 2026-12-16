// ============================================================================
// VERSORC-CORE: CENTRALIZED ACTIVATION & NORMALIZATION KERNELS
// License: Apache-2.0
//
// Single canonical source of truth for `silu`, `rms_norm`, and `softmax_inplace`,
// eliminating duplicated math implementations across runtime, compiler, and audit.
// ============================================================================

/// Scalar SiLU (Swish-1) activation: `x / (1 + exp(-x))`.
#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Computes RMSNorm into `out`: `out[i] = x[i] * inv_rms * weight[i]`.
/// Safely operates over `min(x.len(), weight.len(), out.len())` with zero panics.
#[inline]
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len().min(weight.len()).min(out.len());
    if n == 0 {
        return;
    }
    let mut sum_sq = 0.0f64;
    for &v in &x[..n] {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let inv_rms = (1.0f64 / ((sum_sq / (n as f64)) + (eps as f64)).sqrt()) as f32;
    for i in 0..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

/// Computes in-place RMSNorm: `x[i] = x[i] * inv_rms * weight[i]`.
/// Safely operates over `min(x.len(), weight.len())` with zero panics.
#[inline]
pub fn rms_norm_in_place(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len().min(weight.len());
    if n == 0 {
        return;
    }
    let mut sum_sq = 0.0f64;
    for &v in &x[..n] {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let inv_rms = (1.0f64 / ((sum_sq / (n as f64)) + (eps as f64)).sqrt()) as f32;
    for i in 0..n {
        x[i] = x[i] * inv_rms * weight[i];
    }
}

/// In-place numerically stable softmax over `vals`.
/// Non-finite entries are safely ignored when computing the maximum.
#[inline]
pub fn softmax_inplace(vals: &mut [f32]) {
    if vals.is_empty() {
        return;
    }
    let max_val = vals
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_val.is_finite() {
        let uniform = 1.0 / (vals.len() as f32);
        vals.fill(uniform);
        return;
    }
    let mut sum = 0.0f32;
    for v in vals.iter_mut() {
        let e = (*v - max_val).exp();
        *v = e;
        sum += e;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for v in vals.iter_mut() {
            *v *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_centralized_activations_and_rmsnorm() {
        assert!((silu(0.0) - 0.0).abs() < 1e-6);
        assert!(silu(2.0) > 1.7 && silu(2.0) < 1.8);

        let x = [3.0f32, 4.0];
        let w = [1.0f32, 2.0];
        let mut out = [0.0f32; 2];
        rms_norm(&x, &w, 1e-6, &mut out);
        // rms = sqrt((9 + 16)/2) = sqrt(12.5) = 3.5355339
        let expected0 = 3.0 / 12.5f32.sqrt();
        let expected1 = 4.0 / 12.5f32.sqrt() * 2.0;
        assert!((out[0] - expected0).abs() < 1e-5);
        assert!((out[1] - expected1).abs() < 1e-5);

        // Empty slice safety (no panic / no NaN)
        let mut empty = [];
        rms_norm(&[], &[], 1e-6, &mut empty);
        softmax_inplace(&mut empty);

        let mut probs = [1.0f32, 2.0, 3.0];
        softmax_inplace(&mut probs);
        let total: f32 = probs.iter().sum();
        assert!((total - 1.0).abs() < 1e-6);
    }
}
