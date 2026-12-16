// ============================================================================
// VERSORC-CORE: INCOHERENCE PROCESSING VIA RANDOMIZED HADAMARD TRANSFORM (IP-RHT)
// License: Apache-2.0
//
// Fast Walsh-Hadamard Transform in O(N log N) with Rademacher sign scramblers
// S in {-1, +1}^N. Orthogonally smears activation and weight outliers into an
// isotropic Gaussian distribution, enabling optimal sub-byte & lattice quantization.
//
// Mathematical Invariant:
// R = (1 / sqrt(N)) * H_N * S
// R^T * R = I (Strict Orthonormal Isometry)
// <R(u), R(v)> == <u, v>
// ============================================================================

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Deterministic Rademacher sign generator and Randomized Hadamard Transformer.
#[derive(Debug, Clone)]
pub struct IpRht {
    dim: usize,
    block_size: usize,
    rademacher_signs: Vec<f32>,
    norm_factor: f32,
}

impl IpRht {
    /// Creates an IP-RHT operator for dimension `dim`.
    /// If `dim` is a power of 2, operates globally. If not, operates in block-diagonal
    /// Walsh-Hadamard blocks (e.g. 128-dim blocks for Qwen 896/5120), preserving exact isometry.
    pub fn new(dim: usize, seed: u64) -> Self {
        let block_size = if dim.is_power_of_two() {
            dim
        } else {
            let mut b = 256;
            while b >= 64 {
                if dim.is_multiple_of(b) {
                    break;
                }
                b /= 2;
            }
            assert!(
                b >= 64 && dim.is_multiple_of(b),
                "Dimension {} must be divisible by at least 64",
                dim
            );
            b
        };

        let mut signs = Vec::with_capacity(dim);
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        for _ in 0..dim {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bit = (state >> 33) & 1;
            signs.push(if bit == 0 { 1.0f32 } else { -1.0f32 });
        }

        let norm_factor = 1.0 / (block_size as f32).sqrt();

        Self {
            dim,
            block_size,
            rademacher_signs: signs,
            norm_factor,
        }
    }

    #[inline(always)]
    pub fn dimension(&self) -> usize {
        self.dim
    }

    /// In-place Fast Walsh-Hadamard Transform (FWHT) in O(N log N).
    /// Operates purely via additions and subtractions (0 floating-point multiplications).
    pub fn fwht_in_place(data: &mut [f32]) {
        let n = data.len();
        assert!(n.is_power_of_two(), "Slice length must be a power of 2");

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && n >= 8 {
                unsafe {
                    Self::fwht_avx2(data);
                    return;
                }
            }
        }

        Self::fwht_scalar(data);
    }

    /// Scalar reference FWHT.
    #[inline]
    pub fn fwht_scalar(data: &mut [f32]) {
        let n = data.len();
        let mut h = 1;
        while h < n {
            for i in (0..n).step_by(h * 2) {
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

    /// AVX2-accelerated FWHT utilizing 8-lane SIMD for butterfly stages h >= 8.
    ///
    /// # Safety
    ///
    /// Requires `avx2` support; `data.len()` must be a power of 2 matching the transform block size.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    pub unsafe fn fwht_avx2(data: &mut [f32]) {
        let n = data.len();
        let mut h = 1;

        // Stages with butterfly stride h < 8: scalar loop
        while h < 8 && h < n {
            for i in (0..n).step_by(h * 2) {
                for j in i..i + h {
                    let u = *data.get_unchecked(j);
                    let v = *data.get_unchecked(j + h);
                    *data.get_unchecked_mut(j) = u + v;
                    *data.get_unchecked_mut(j + h) = u - v;
                }
            }
            h *= 2;
        }

        // Stages with butterfly stride h >= 8: 8-way AVX2 SIMD
        while h < n {
            for i in (0..n).step_by(h * 2) {
                let mut j = i;
                let end = i + h;
                while j + 8 <= end {
                    let ptr_u = data.as_mut_ptr().add(j);
                    let ptr_v = data.as_mut_ptr().add(j + h);

                    let u = _mm256_loadu_ps(ptr_u);
                    let v = _mm256_loadu_ps(ptr_v);

                    let sum = _mm256_add_ps(u, v);
                    let diff = _mm256_sub_ps(u, v);

                    _mm256_storeu_ps(ptr_u, sum);
                    _mm256_storeu_ps(ptr_v, diff);

                    j += 8;
                }
                while j < end {
                    let u = *data.get_unchecked(j);
                    let v = *data.get_unchecked(j + h);
                    *data.get_unchecked_mut(j) = u + v;
                    *data.get_unchecked_mut(j + h) = u - v;
                    j += 1;
                }
            }
            h *= 2;
        }
    }

    /// Applies forward IP-RHT: y = (1 / sqrt(B)) * H_B * (S . x).
    /// Isometrically smears outliers across all N coordinates.
    pub fn forward(&self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), self.dim);
        assert_eq!(output.len(), self.dim);

        // 1. Pointwise multiplication by Rademacher signs S
        for i in 0..self.dim {
            output[i] = input[i] * self.rademacher_signs[i];
        }

        // 2. Fast Walsh-Hadamard Transform in-place per block
        for chunk in output.chunks_exact_mut(self.block_size) {
            Self::fwht_in_place(chunk);
            for v in chunk.iter_mut() {
                *v *= self.norm_factor;
            }
        }
    }

    /// Applies inverse IP-RHT: x = S . ((1 / sqrt(B)) * H_B * y).
    /// Exactly recovers original coordinates up to machine precision.
    pub fn inverse(&self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), self.dim);
        assert_eq!(output.len(), self.dim);

        output.copy_from_slice(input);

        // 1. Fast Walsh-Hadamard Transform in-place per block (H = H^T)
        for chunk in output.chunks_exact_mut(self.block_size) {
            Self::fwht_in_place(chunk);
            for v in chunk.iter_mut() {
                *v *= self.norm_factor;
            }
        }

        // 2. Apply Rademacher signs S
        for (slot, &sign) in output[..self.dim]
            .iter_mut()
            .zip(&self.rademacher_signs[..self.dim])
        {
            *slot *= sign;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ip_rht_orthonormal_isometry() {
        let dim = 256;
        let rht = IpRht::new(dim, 0x1234_5678);

        // Generate synthetic vector with a massive outlier
        let mut x = vec![0.0f32; dim];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = (i as f32 * 0.1).sin();
        }
        x[42] = 100.0; // Sharp outlier

        let norm_before: f32 = x.iter().map(|&v| v * v).sum::<f32>().sqrt();

        let mut y = vec![0.0f32; dim];
        rht.forward(&x, &mut y);

        let norm_after: f32 = y.iter().map(|&v| v * v).sum::<f32>().sqrt();

        // Strict isometry check: L2 norm is preserved
        let err = (norm_before - norm_after).abs();
        assert!(err < 1e-4, "L2 norm error {} exceeds threshold", err);

        // Outlier smearing check: the outlier of 100.0 is dispersed across all 256 coordinates
        let max_val = y.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(
            max_val < 15.0,
            "Outlier was not smeared: max_val = {}",
            max_val
        );
    }

    #[test]
    fn test_ip_rht_exact_invertibility() {
        let dim = 128;
        let rht = IpRht::new(dim, 0xDEAD_BEEF);

        let original: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.37).cos() * 5.0).collect();
        let mut transformed = vec![0.0f32; dim];
        let mut reconstructed = vec![0.0f32; dim];

        rht.forward(&original, &mut transformed);
        rht.inverse(&transformed, &mut reconstructed);

        for i in 0..dim {
            let diff = (original[i] - reconstructed[i]).abs();
            assert!(
                diff < 1e-5,
                "Inversion error at [{}]: orig={}, rec={}",
                i,
                original[i],
                reconstructed[i]
            );
        }
    }

    #[test]
    fn test_ip_rht_inner_product_preservation() {
        let dim = 64;
        let rht = IpRht::new(dim, 0xCAFE_BABE);

        let u: Vec<f32> = (0..dim).map(|i| (i as f32).sin()).collect();
        let v: Vec<f32> = (0..dim).map(|i| (i as f32).cos()).collect();

        let mut ru = vec![0.0f32; dim];
        let mut rv = vec![0.0f32; dim];

        rht.forward(&u, &mut ru);
        rht.forward(&v, &mut rv);

        let dot_uv: f32 = u.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
        let dot_rurv: f32 = ru.iter().zip(rv.iter()).map(|(&a, &b)| a * b).sum();

        let diff = (dot_uv - dot_rurv).abs();
        assert!(
            diff < 1e-4,
            "Inner product discrepancy: before={}, after={}",
            dot_uv,
            dot_rurv
        );
    }

    #[test]
    fn test_fwht_scalar_vs_avx2_exact_match() {
        let dim = 512;
        let mut data_scalar: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.13).sin() * 2.5).collect();
        let mut data_avx2 = data_scalar.clone();

        IpRht::fwht_scalar(&mut data_scalar);
        IpRht::fwht_in_place(&mut data_avx2);

        for i in 0..dim {
            let diff = (data_scalar[i] - data_avx2[i]).abs();
            assert!(
                diff < 1e-5,
                "Mismatch between scalar and AVX2 FWHT at [{}]: {} vs {}",
                i,
                data_scalar[i],
                data_avx2[i]
            );
        }
    }

    #[test]
    fn test_ip_rht_non_power_of_two_qwen_896() {
        let dim = 896; // 7 * 128
        let rht = IpRht::new(dim, 0x5555_AAAA);

        let mut x: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.17).sin()).collect();
        x[42] = 50.0; // outlier

        let norm_before: f32 = x.iter().map(|&v| v * v).sum::<f32>().sqrt();

        let mut y = vec![0.0f32; dim];
        let mut rec = vec![0.0f32; dim];
        rht.forward(&x, &mut y);
        rht.inverse(&y, &mut rec);

        let norm_after: f32 = y.iter().map(|&v| v * v).sum::<f32>().sqrt();
        assert!(
            (norm_before - norm_after).abs() < 1e-4,
            "Norm mismatch on 896"
        );

        for i in 0..dim {
            assert!(
                (x[i] - rec[i]).abs() < 1e-4,
                "Inversion error on 896 at [{}]",
                i
            );
        }
    }
}
