// ============================================================================
// VERSORC-CORE: E8 LATTICE DECODER & CONWAY-SLOANE PROJECTION (QuIP# 2-BIT)
// 1 KiB Codebook (E8P) 100% L1d Cache-Resident (Strict 64B Alignment)
// Conway & Sloane Closest Vector Algorithm for E8 = D8 U (D8 + 1/2*1)
// ============================================================================

pub const E8_CODEBOOK_SIZE: usize = 1024; // Exactly 1 KiB
pub const E8_DIMENSION: usize = 8;
pub const E8_NUM_CENTROIDS: usize = E8_CODEBOOK_SIZE / E8_DIMENSION; // 128 centroids of 8 dimensions

/// E8 Lattice (E8P) Codebook of 1 KiB
/// Aligned to 64 bytes to reside in exactly 16 contiguous L1d cache lines
#[repr(C, align(64))]
pub struct E8LatticeCodebook {
    /// 128 centroids x 8 integer coordinates (scaled int8) = 1024 bytes
    pub table: [i8; E8_CODEBOOK_SIZE],
}

// Strict compile-time assertion: Codebook measures exactly 1 KiB
const _: () = assert!(
    std::mem::size_of::<E8LatticeCodebook>() == E8_CODEBOOK_SIZE,
    "E8LatticeCodebook must measure exactly 1024 bytes (1 KiB)"
);

impl E8LatticeCodebook {
    /// Initializes E8P codebook with canonical E8 half-integer roots scaled by 2 (coordinates in {+1, -1}).
    /// Delegates table construction directly to `versorc_math::lattice::E8LatticeCodebook`.
    pub fn new() -> Self {
        let canonical = versorc_math::lattice::E8LatticeCodebook::new();
        Self {
            table: canonical.table,
        }
    }

    /// Projects an arbitrary continuous vector x in R^8 to the closest point in D8 lattice.
    /// Delegates directly to `versorc_math::lattice::E8Lattice::project_to_d8`.
    #[inline(always)]
    pub fn project_to_d8(x: &[f32; E8_DIMENSION]) -> [i32; E8_DIMENSION] {
        versorc_math::lattice::E8Lattice::project_to_d8(x)
    }

    /// Fast Conway & Sloane Closest Vector Algorithm for E8:
    /// Delegates directly to `versorc_math::lattice::E8Lattice::project_to_e8`.
    #[inline(always)]
    pub fn project_to_e8(x: &[f32; E8_DIMENSION]) -> [f32; E8_DIMENSION] {
        versorc_math::lattice::E8Lattice::project_to_e8(x)
    }

    /// Quantizes a continuous R^8 vector to a 16-bit E8 lattice code
    pub fn encode_e8(&self, x: &[f32; E8_DIMENSION], global_scale: f32) -> u16 {
        let inv_scale = if global_scale > 1e-6 {
            1.0 / global_scale
        } else {
            1.0
        };
        let mut scaled_x = [0.0f32; E8_DIMENSION];
        for i in 0..E8_DIMENSION {
            scaled_x[i] = x[i] * inv_scale;
        }

        let e8_pt = Self::project_to_e8(&scaled_x);

        let mut best_centroid = 0usize;
        let mut best_dist = f32::MAX;

        for c in 0..E8_NUM_CENTROIDS {
            let offset = c * E8_DIMENSION;
            let mut dist = 0.0f32;
            for (d, &pt_val) in e8_pt.iter().enumerate() {
                let diff = pt_val - (self.table[offset + d] as f32);
                dist += diff * diff;
            }
            if dist < best_dist {
                best_dist = dist;
                best_centroid = c;
            }
        }

        let scale_nibble = (((scaled_x[0].abs() * 2.0).min(15.0)) as u16) & 0x0F;
        ((best_centroid as u16) & 0x7F) | (scale_nibble << 7)
    }

    /// Decompresses a 16-bit code to an R^8 vector
    #[inline(always)]
    pub fn decode_e8(&self, code: u16, global_scale: f32) -> [f32; E8_DIMENSION] {
        let centroid_idx = (code as usize) & 0x7F;
        let sub_scale = (((code >> 7) & 0x0F) as f32 + 1.0) * (global_scale * 0.125);
        let offset = centroid_idx * E8_DIMENSION;

        let mut output = [0.0f32; E8_DIMENSION];
        for (d, slot) in output.iter_mut().enumerate() {
            *slot = (self.table[offset + d] as f32) * sub_scale;
        }

        output
    }

    /// Fast batch decompression of a 256-weight block (32 16-bit codes)
    pub fn decode_block_256(
        &self,
        codes: &[u16; 32],
        global_scale: f32,
        out_block: &mut [f32; 256],
    ) {
        for (i, &code) in codes.iter().enumerate() {
            let vec8 = self.decode_e8(code, global_scale);
            let out_idx = i * 8;
            out_block[out_idx..out_idx + 8].copy_from_slice(&vec8);
        }
    }

    /// Projects an 8D continuous vector onto the closest vector in the Conway-Sloane half-integer E8 coset (D8 + 1/2*1),
    /// delegating directly to `versorc_math::lattice::E8LatticeCodebook::project_and_encode_to_nibbles`.
    #[inline(always)]
    pub fn project_and_encode_to_nibbles(x: &[f32; E8_DIMENSION], scale: f32) -> [u8; 4] {
        versorc_math::lattice::E8LatticeCodebook::project_and_encode_to_nibbles(x, scale)
    }

    /// Decodes a 4-bit nibble [0..15] back into its 2D constituent weights (w0, w1).
    /// Delegates directly to `versorc_math::lattice::E8LatticeCodebook::decode_nibble`.
    #[inline(always)]
    pub fn decode_nibble(nibble: u8) -> (f32, f32) {
        versorc_math::lattice::E8LatticeCodebook::decode_nibble(nibble)
    }

    /// Decodes 4 4-bit nibbles (2 bytes) back to an 8-dimensional E8 vector.
    /// Delegates directly to `versorc_math::lattice::E8LatticeCodebook::decode_4_nibbles`.
    #[inline(always)]
    pub fn decode_4_nibbles(nibbles: &[u8; 4], scale: f32) -> [f32; E8_DIMENSION] {
        versorc_math::lattice::E8LatticeCodebook::decode_4_nibbles(nibbles, scale)
    }

    /// Fast O(1) centroid identification for E8P codebook
    #[inline(always)]
    pub fn fast_centroid_index(e8_pt: &[f32; E8_DIMENSION]) -> usize {
        let mut idx = 0usize;
        let mut parity = 0;
        let mut min_abs_idx = 0;
        let mut min_abs = e8_pt[0].abs();

        for (d, &val) in e8_pt.iter().enumerate().take(7) {
            if val < 0.0 {
                idx |= 1 << d;
                parity ^= 1;
            }
            if val.abs() < min_abs {
                min_abs = val.abs();
                min_abs_idx = d;
            }
        }
        if e8_pt[7].abs() < min_abs {
            min_abs_idx = 7;
        }
        let sign7 = if e8_pt[7] < 0.0 { 1 } else { 0 };
        parity ^= sign7;

        // If parity is odd, flip the bit of the least confident coordinate
        if parity != 0 && min_abs_idx < 7 {
            idx ^= 1 << min_abs_idx;
        }

        idx & 0x7F
    }
}

impl Default for E8LatticeCodebook {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for E8LatticeCodebook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("E8LatticeCodebook")
            .field("size_bytes", &E8_CODEBOOK_SIZE)
            .field("num_centroids", &E8_NUM_CENTROIDS)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_e8_codebook_size_1kib() {
        assert_eq!(std::mem::size_of::<E8LatticeCodebook>(), 1024);
    }

    #[test]
    fn test_conway_sloane_d8_projection_even_sum() {
        let x = [0.8, 1.2, 0.1, -0.4, 0.9, 1.1, -0.2, 0.3];
        let p = E8LatticeCodebook::project_to_d8(&x);
        let sum: i32 = p.iter().sum();
        assert_eq!(sum % 2, 0, "D8 projection sum must be even");
    }

    #[test]
    fn test_conway_sloane_e8_projection_validity() {
        let x = [1.1, 0.9, -0.8, 0.2, -1.2, 0.4, 0.6, -0.3];
        let p = E8LatticeCodebook::project_to_e8(&x);

        // Verify either all integer with even sum or all half-integer with even sum
        let is_half_int = (p[0] - p[0].floor() - 0.5).abs() < 1e-4;
        if is_half_int {
            let sum_2x: i32 = p.iter().map(|&v| (v * 2.0).round() as i32).sum();
            assert_eq!(sum_2x % 2, 0);
        } else {
            let sum: i32 = p.iter().map(|&v| v.round() as i32).sum();
            assert_eq!(sum % 2, 0);
        }
    }

    #[test]
    fn test_e8_projection_to_4_nibbles() {
        let x = [0.5f32, -0.5, 1.0, 0.0, -1.0, 0.5, 0.0, 0.0];
        let nibbles = E8LatticeCodebook::project_and_encode_to_nibbles(&x, 1.0);
        assert_eq!(nibbles.len(), 4);
        for &nib in &nibbles {
            assert!(nib <= 0x0F, "Nibble must fit in 4 bits: was 0x{:X}", nib);
        }
    }

    #[test]
    fn test_nibble_bijection_roundtrip() {
        for nib in 0u8..16 {
            let (w0, w1) = E8LatticeCodebook::decode_nibble(nib);
            let q0 = ((w0 + 1.5).round() as i32).clamp(0, 3) as u8;
            let q1 = ((w1 + 1.5).round() as i32).clamp(0, 3) as u8;
            let re_encoded = (q0 & 0x03) | ((q1 & 0x03) << 2);
            assert_eq!(re_encoded, nib, "Roundtrip failed for nibble 0x{:X}", nib);
        }
    }

    #[test]
    fn test_decode_4_nibbles_reconstruction() {
        let x = [0.5f32, -0.5, 0.0, 0.0, -1.0, 0.5, 0.0, 0.0];
        let nibbles = E8LatticeCodebook::project_and_encode_to_nibbles(&x, 1.0);
        let reconstructed = E8LatticeCodebook::decode_4_nibbles(&nibbles, 1.0);

        for i in 0..E8_DIMENSION {
            let err = (x[i] - reconstructed[i]).abs();
            assert!(
                err < 1.0,
                "Reconstruction error too high at index {}: original={}, reconstructed={}",
                i,
                x[i],
                reconstructed[i]
            );
        }
    }

    #[test]
    fn test_e8_quantization_realistic_weights() {
        let x = [
            0.012f32, -0.008, 0.015, -0.003, 0.007, -0.011, 0.002, -0.006,
        ];
        let rms = (x.iter().map(|&v| v * v).sum::<f32>() / 8.0).sqrt();
        let scale = rms * 2.0;
        let nibbles = E8LatticeCodebook::project_and_encode_to_nibbles(&x, scale);
        let reconstructed = E8LatticeCodebook::decode_4_nibbles(&nibbles, scale);

        println!("reconstructed = {:?}", reconstructed);
        println!("rms = {}, scale = {}", rms, scale);
        let non_zero = reconstructed.iter().filter(|&&v| v.abs() > 1e-6).count();
        assert!(non_zero > 0, "At least some coordinates must be non-zero");
    }

    #[test]
    fn test_l1d_codebook_cache_alignment() {
        let codebook = E8LatticeCodebook::new();
        let ptr = codebook.table.as_ptr() as usize;
        assert_eq!(
            ptr % 64,
            0,
            "E8LatticeCodebook table must be aligned to 64-byte L1d cache line"
        );
    }
}
