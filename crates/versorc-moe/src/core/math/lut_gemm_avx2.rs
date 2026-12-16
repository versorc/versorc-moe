// ============================================================================
// VERSORC-CORE: MADDNESS LUT GEMM AVX2 MICRO-KERNEL (0 MULTIPLICATIONS)
// Discretized Matrix Evaluation via Byte Permutation VPSHUFB
// Guarantees ZERO VFMADD / VPMADDWD Instructions in the Hot Loop (0 MACs)
// ============================================================================

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const MADDNESS_LUT_ENTRIES: usize = 16;
pub const MADDNESS_BLOCK_SIZE: usize = 32; // 32 bytes processed per YMM cycle

/// Precomputed 16-entry Look-Up Table (LUT) for the input subvector
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
pub struct SubvectorLut {
    /// 16 precomputed int8 projections for 4-bit indices
    pub entries: [i8; MADDNESS_LUT_ENTRIES],
}

impl SubvectorLut {
    /// Precomputes the 16 possible dot products for an input subvector against the E8 2D nibbles.
    /// In Conway-Sloane E8 nibbles, each 4-bit nibble i in [0..15] maps to 2 weights:
    ///   w0 = ((i & 3) as f32) - 1.5
    ///   w1 = (((i >> 2) & 3) as f32) - 1.5
    /// dot[i] = x0 * w0 + x1 * w1 (strictly unbiased symmetric levels {-1.5, -0.5, +0.5, +1.5})
    pub fn build(subvec: &[f32], scale: f32) -> Self {
        let mut entries = [0i8; MADDNESS_LUT_ENTRIES];
        let x0 = if !subvec.is_empty() { subvec[0] } else { 0.0 };
        let x1 = if subvec.len() > 1 { subvec[1] } else { 0.0 };

        for (i, slot) in entries.iter_mut().enumerate() {
            let q0 = (i & 0x03) as f32;
            let q1 = ((i >> 2) & 0x03) as f32;
            let w0 = q0 - 1.5;
            let w1 = q1 - 1.5;
            let dot = x0 * w0 + x1 * w1;
            let quantized = (dot * scale).clamp(-127.0, 127.0) as i8;
            *slot = quantized;
        }
        Self { entries }
    }

    /// Returns the exact unquantized floating-point dot product for nibble index [0..15]
    #[inline(always)]
    pub fn exact_dot(subvec: &[f32], nibble: u8) -> f32 {
        let x0 = if !subvec.is_empty() { subvec[0] } else { 0.0 };
        let x1 = if subvec.len() > 1 { subvec[1] } else { 0.0 };
        let (w0, w1) = crate::core::math::e8_lattice_decoder::E8LatticeCodebook::decode_nibble(nibble);
        x0 * w0 + x1 * w1
    }
}

/// Evaluates matrix dot products without multiplications over 4-bit compressed blocks.
/// Hardware Abstraction Layer: Dispatches to AVX2, ARM NEON, or Scalar Fallback via SimdKernelDispatcher.
/// ZERO multiplication instructions (0 MACs).
#[inline(always)]
pub fn maddness_lut_gemm_block(
    lut: &SubvectorLut,
    weight_indices_low: &[u8; 32],
    weight_indices_high: &[u8; 32],
    accumulator: &mut [i32; 32],
) {
    unsafe {
        crate::core::hal::SimdKernelDispatcher::global().dispatch(
            lut.entries.as_ptr(),
            weight_indices_low.as_ptr(),
            weight_indices_high.as_ptr(),
            accumulator.as_mut_ptr(),
        );
    }
}

/// Backward-compatible alias for maddness_lut_gemm_block.
#[inline(always)]
pub fn maddness_lut_gemm_block_avx2(
    lut: &SubvectorLut,
    weight_indices_low: &[u8; 32],
    weight_indices_high: &[u8; 32],
    accumulator: &mut [i32; 32],
) {
    maddness_lut_gemm_block(lut, weight_indices_low, weight_indices_high, accumulator);
}

/// MADDNESS AVX2 micro-kernel for BCSR blocks: zero floating-point multiplications (0 MACs).
/// Evaluates 64 nibbles (32 bytes) in parallel using VPSHUFB and accumulates in i16.
///
/// # Safety
///
/// Requires `avx2` and `packed_bytes_ptr` valid for 32 readable bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn maddness_lut_gemm_block_avx2_fixed(
    lut_duplicated_ymm: __m256i, // 16-byte LUT replicated across lo128 and hi128
    packed_bytes_ptr: *const __m256i, // 64 packed nibbles (32 bytes)
    acc_i16_lo: &mut __m256i,    // SIMD accumulator (16 lower i16 lanes)
    acc_i16_hi: &mut __m256i,    // SIMD accumulator (16 upper i16 lanes)
) {
    let raw_bytes = _mm256_loadu_si256(packed_bytes_ptr);
    let mask_low = _mm256_set1_epi8(0x0F);

    // 1. Isolate lower nibbles (bits 0..3) and upper nibbles (bits 4..7)
    let nibbles_lo = _mm256_and_si256(raw_bytes, mask_low);
    let nibbles_hi = _mm256_and_si256(_mm256_srli_epi16(raw_bytes, 4), mask_low);

    // 2. Execute 32 parallel lookups per instruction via VPSHUFB (0 MACs)
    let vals_lo_i8 = _mm256_shuffle_epi8(lut_duplicated_ymm, nibbles_lo);
    let vals_hi_i8 = _mm256_shuffle_epi8(lut_duplicated_ymm, nibbles_hi);

    // 3. Complete reduction: Unpack and accumulate both lo128 and hi128
    // Half A: lower nibbles
    let lo_128_a = _mm256_castsi256_si128(vals_lo_i8);
    let hi_128_a = _mm256_extracti128_si256(vals_lo_i8, 1);
    *acc_i16_lo = _mm256_add_epi16(*acc_i16_lo, _mm256_cvtepi8_epi16(lo_128_a));
    *acc_i16_hi = _mm256_add_epi16(*acc_i16_hi, _mm256_cvtepi8_epi16(hi_128_a));

    // Half B: upper nibbles
    let lo_128_b = _mm256_castsi256_si128(vals_hi_i8);
    let hi_128_b = _mm256_extracti128_si256(vals_hi_i8, 1);
    *acc_i16_lo = _mm256_add_epi16(*acc_i16_lo, _mm256_cvtepi8_epi16(lo_128_b));
    *acc_i16_hi = _mm256_add_epi16(*acc_i16_hi, _mm256_cvtepi8_epi16(hi_128_b));
}

/// SIMD AVX2 implementation of MADDNESS using VPSHUFB (0 Multiplications)
/// Complete 32-element reduction without losing high halves.
///
/// # Safety
///
/// Requires `avx2` and valid non-aliasing pointers (`lut_ptr`: 16 `i8`, `indices_*_ptr`: 32 `u8`, `accum_ptr`: 32 `i32`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn maddness_lut_gemm_block_avx2_intrinsic(
    lut_ptr: *const i8,
    indices_low_ptr: *const u8,
    indices_high_ptr: *const u8,
    accum_ptr: *mut i32,
) {
    // 1. Load 16-byte LUT and broadcast across both 128-bit halves of YMM register
    let lut128 = _mm_loadu_si128(lut_ptr as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);

    // 2. Load 32 4-bit indices for the weights
    let idx_low = _mm256_loadu_si256(indices_low_ptr as *const __m256i);
    let idx_high = _mm256_loadu_si256(indices_high_ptr as *const __m256i);

    // Mask to guarantee valid 4-bit nibbles [0..15]
    let mask_nibble = _mm256_set1_epi8(0x0F);
    let clean_idx_low = _mm256_and_si256(idx_low, mask_nibble);
    let clean_idx_high = _mm256_and_si256(idx_high, mask_nibble);

    // 3. PARALLEL 1-CYCLE TABLE LOOKUP (0 MULTIPLICATIONS): VPSHUFB
    let looked_up_low = _mm256_shuffle_epi8(lut256, clean_idx_low);
    let looked_up_high = _mm256_shuffle_epi8(lut256, clean_idx_high);

    // 4. Integer addition of looked up terms (no ALU multiplier execution)
    let sum_bytes = _mm256_add_epi8(looked_up_low, looked_up_high);

    // 5. Complete 32-lane reduction: Unpack both lo128 and hi128 into 32-bit signed integers
    let lo128 = _mm256_castsi256_si128(sum_bytes);
    let hi128 = _mm256_extracti128_si256(sum_bytes, 1);

    // Bytes 0..15 -> 16 x i16 -> 2 x (8 x i32)
    let lo_i16_256 = _mm256_cvtepi8_epi16(lo128);
    let acc_0_7 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(lo_i16_256));
    let acc_8_15 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(lo_i16_256, 1));

    // Bytes 16..31 -> 16 x i16 -> 2 x (8 x i32)
    let hi_i16_256 = _mm256_cvtepi8_epi16(hi128);
    let acc_16_23 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(hi_i16_256));
    let acc_24_31 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(hi_i16_256, 1));

    // Accumulate in 256-bit vectors directly into destination memory
    let p0 = accum_ptr as *mut __m256i;
    let p1 = accum_ptr.add(8) as *mut __m256i;
    let p2 = accum_ptr.add(16) as *mut __m256i;
    let p3 = accum_ptr.add(24) as *mut __m256i;

    _mm256_storeu_si256(p0, _mm256_add_epi32(_mm256_loadu_si256(p0), acc_0_7));
    _mm256_storeu_si256(p1, _mm256_add_epi32(_mm256_loadu_si256(p1), acc_8_15));
    _mm256_storeu_si256(p2, _mm256_add_epi32(_mm256_loadu_si256(p2), acc_16_23));
    _mm256_storeu_si256(p3, _mm256_add_epi32(_mm256_loadu_si256(p3), acc_24_31));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_maddness_avx2_vs_scalar_exact_fidelity() {
        let subvec = [0.1f32, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8];
        let lut = SubvectorLut::build(&subvec, 2.0);

        let mut idx_low = [0u8; 32];
        let mut idx_high = [0u8; 32];
        for i in 0..32 {
            idx_low[i] = ((i * 7 + 3) % 16) as u8;
            idx_high[i] = ((i * 11 + 5) % 16) as u8;
        }

        // 1. Run scalar baseline
        let mut scalar_acc = [100i32; 32];
        for i in 0..32 {
            let val_low = lut.entries[(idx_low[i] & 0x0F) as usize] as i32;
            let val_high = lut.entries[(idx_high[i] & 0x0F) as usize] as i32;
            scalar_acc[i] += val_low + val_high;
        }

        // 2. Run SIMD kernel
        let mut simd_acc = [100i32; 32];
        maddness_lut_gemm_block_avx2(&lut, &idx_low, &idx_high, &mut simd_acc);

        // 3. Verify ALL 32 elements match bit-for-bit (zero dropped lanes)
        for i in 0..32 {
            assert_eq!(
                simd_acc[i], scalar_acc[i],
                "Mismatch at element {}: simd={}, scalar={}",
                i, simd_acc[i], scalar_acc[i]
            );
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_maddness_fixed_kernel_reduction() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        #[target_feature(enable = "avx2")]
        unsafe fn run_avx2() -> ([i16; 16], [i16; 16]) {
            let lut_entries = [1i8, 2, 3, 4, 5, 6, 7, 8, -1, -2, -3, -4, -5, -6, -7, -8];
            let lut128 = _mm_loadu_si128(lut_entries.as_ptr() as *const __m128i);
            let lut256 = _mm256_broadcastsi128_si256(lut128);

            // Packed bytes with low nibbles = 1 and high nibbles = 2 (byte = 0x21)
            #[repr(C, align(32))]
            struct Aligned32([u8; 32]);
            let packed_bytes = Aligned32([0x21u8; 32]);
            let mut acc_lo = _mm256_setzero_si256();
            let mut acc_hi = _mm256_setzero_si256();

            maddness_lut_gemm_block_avx2_fixed(
                lut256,
                packed_bytes.0.as_ptr() as *const __m256i,
                &mut acc_lo,
                &mut acc_hi,
            );

            // Each lane receives lut_entries[1] + lut_entries[2] = 2 + 3 = 5
            let mut lo_arr = [0i16; 16];
            let mut hi_arr = [0i16; 16];
            _mm256_storeu_si256(lo_arr.as_mut_ptr() as *mut __m256i, acc_lo);
            _mm256_storeu_si256(hi_arr.as_mut_ptr() as *mut __m256i, acc_hi);
            (lo_arr, hi_arr)
        }
        let (lo_arr, hi_arr) = unsafe { run_avx2() };
        for i in 0..16 {
            assert_eq!(lo_arr[i], 5, "acc_lo[{}] was {}", i, lo_arr[i]);
            assert_eq!(hi_arr[i], 5, "acc_hi[{}] was {}", i, hi_arr[i]);
        }
    }

    #[test]
    fn test_maddness_avx2_sign_extension_and_negative_accumulation() {
        let mut lut = SubvectorLut { entries: [0i8; 16] };
        for (i, entry) in lut.entries.iter_mut().enumerate() {
            *entry = ((i as i8) - 8) * 15; // range: -120 to +105
        }

        let mut idx_low = [0u8; 32];
        let mut idx_high = [0u8; 32];
        for i in 0..32 {
            idx_low[i] = (i % 16) as u8;
            idx_high[i] = (15 - (i % 16)) as u8;
        }

        let mut scalar_acc = [-500i32; 32];
        for i in 0..32 {
            scalar_acc[i] +=
                lut.entries[idx_low[i] as usize] as i32 + lut.entries[idx_high[i] as usize] as i32;
        }

        let mut simd_acc = [-500i32; 32];
        maddness_lut_gemm_block_avx2(&lut, &idx_low, &idx_high, &mut simd_acc);

        for i in 0..32 {
            assert_eq!(
                simd_acc[i], scalar_acc[i],
                "Mismatch at element {}: simd={}, scalar={}",
                i, simd_acc[i], scalar_acc[i]
            );
        }
    }

    #[test]
    fn test_maddness_lut_e8_decode_nibble_parity() {
        let subvec = [0.42f32, -0.85f32];
        for nib in 0u8..16 {
            let exact = SubvectorLut::exact_dot(&subvec, nib);
            let (w0, w1) = crate::core::math::e8_lattice_decoder::E8LatticeCodebook::decode_nibble(nib);
            let expected = subvec[0] * w0 + subvec[1] * w1;
            let diff = (exact - expected).abs();
            assert!(
                diff < 1e-6,
                "Nibble 0x{:X} parity mismatch: exact={}, expected={}, diff={}",
                nib,
                exact,
                expected,
                diff
            );
        }
    }
}
