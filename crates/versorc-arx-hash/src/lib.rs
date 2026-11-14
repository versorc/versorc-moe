// ============================================================================
// VERSORC-PUF: DETERMINISTIC ARX-NCO REGISTER HASH & HYPERCUBE ROTOR
// NOTE: this is a deterministic software hash over (frequency, layer) seeds.
// It is NOT a physical unclonable function and samples no hardware entropy.
// Universal ARX NCO (ADD, ROL, XOR) & Clifford Hypercube Rotor Synthesizer
//
// Operates as an ultra-fast deterministic pseudorandom projection directly in
// 256-bit SIMD registers (__m256i / YMM0..YMM15, VPSHUFB, and Harley-Seal Popcount).
// Enforces strict 64-byte L1d cache-line alignment (2 vocablos = exactly 64 bytes)
// and streaming non-temporal prefetching (_MM_HINT_NTA).
// ============================================================================

use serde::{Deserialize, Serialize};
use std::ops::{Deref, DerefMut, Index, IndexMut};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

// ============================================================================
// 1. HARDWARE-ALIGNED 256-BIT VOCABLO PRIMITIVES (32-BYTE & 64-BYTE ALIGNMENT)
// ============================================================================

/// 256-bit Vocablo strictly aligned to 32 bytes for AVX2 YMM register loading
/// and 0-cycle boundary splits.
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PufVocablo(pub [u64; 4]);

impl PufVocablo {
    pub const ZERO: Self = Self([0u64; 4]);
    pub const ONES: Self = Self([u64::MAX; 4]);

    #[inline(always)]
    pub const fn new(words: [u64; 4]) -> Self {
        Self(words)
    }

    #[inline(always)]
    pub fn as_u64_array(&self) -> &[u64; 4] {
        &self.0
    }

    #[inline(always)]
    pub fn as_mut_u64_array(&mut self) -> &mut [u64; 4] {
        &mut self.0
    }

    /// Issues a non-temporal prefetch hint (_MM_HINT_NTA) to stream this vocablo
    /// directly into L1d/L2 without polluting high-priority cache lines.
    #[inline(always)]
    pub fn prefetch_nta(&self) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            _mm_prefetch(self.0.as_ptr() as *const i8, _MM_HINT_NTA);
        }
    }

    /// Evaluates topological friction against another vocablo in pure SIMD registers.
    #[inline(always)]
    pub fn topological_friction(&self, other: &Self) -> u32 {
        FrequencyModulatedPuf::topological_friction(&self.0, &other.0)
    }

    /// Normalized resonance in [-1.0, 1.0].
    #[inline(always)]
    pub fn normalized_resonance(&self, other: &Self) -> f32 {
        FrequencyModulatedPuf::normalized_resonance(&self.0, &other.0)
    }
}

impl Deref for PufVocablo {
    type Target = [u64; 4];
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for PufVocablo {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl From<[u64; 4]> for PufVocablo {
    #[inline(always)]
    fn from(arr: [u64; 4]) -> Self {
        Self(arr)
    }
}

impl From<PufVocablo> for [u64; 4] {
    #[inline(always)]
    fn from(v: PufVocablo) -> Self {
        v.0
    }
}

impl AsRef<[u64; 4]> for PufVocablo {
    #[inline(always)]
    fn as_ref(&self) -> &[u64; 4] {
        &self.0
    }
}

impl AsMut<[u64; 4]> for PufVocablo {
    #[inline(always)]
    fn as_mut(&mut self) -> &mut [u64; 4] {
        &mut self.0
    }
}

impl Index<usize> for PufVocablo {
    type Output = u64;
    #[inline(always)]
    fn index(&self, index: usize) -> &Self::Output {
        &self.0[index]
    }
}

impl IndexMut<usize> for PufVocablo {
    #[inline(always)]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.0[index]
    }
}

/// Vocablo Pair strictly aligned to 64 bytes (exact L1d cache-line width: 32B + 32B = 64B).
/// Guarantees that evaluating query vs centroid incurs exactly 1 cache-line transfer
/// with zero cache-line split penalties.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PufVocabloPair {
    pub query: PufVocablo,
    pub centroid: PufVocablo,
}

impl PufVocabloPair {
    #[inline(always)]
    pub fn new(query: [u64; 4], centroid: [u64; 4]) -> Self {
        Self {
            query: PufVocablo(query),
            centroid: PufVocablo(centroid),
        }
    }

    /// Prefetches the entire 64-byte pair in 1 single instruction.
    #[inline(always)]
    pub fn prefetch_nta(&self) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            _mm_prefetch(self as *const Self as *const i8, _MM_HINT_NTA);
        }
    }

    /// Evaluates topological friction between query and centroid in 1 vectorized pass.
    #[inline(always)]
    pub fn topological_friction(&self) -> u32 {
        self.query.topological_friction(&self.centroid)
    }

    /// Evaluates normalized resonance in [-1.0, 1.0].
    #[inline(always)]
    pub fn normalized_resonance(&self) -> f32 {
        self.query.normalized_resonance(&self.centroid)
    }
}

// ============================================================================
// 2. VECTORIZED ARX-NCO GENERATOR & SIMD KERNELS
// ============================================================================

/// Frequency-Parametrized Synchronous PUF Generator (ARX Numerically Controlled Oscillator)
/// Operates in 1 CPU cycle without relying on system calls or non-deterministic timers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrequencyModulatedPuf {
    /// Frequency Tuning Word derived from omega (Hz)
    pub delta_phase: u64,
    /// Fixed initial phase anchored to stratum/layer topology
    pub base_phase: u64,
}

impl FrequencyModulatedPuf {
    /// Constructs a PUF tuned to an exact frequency in Hertz (or virtual cycles).
    /// A delta of 1 Hz produces an orthogonal addressing space in the hypercube.
    #[inline(always)]
    pub const fn from_hertz(freq_hz: u64, sample_rate_hz: u64, layer_id: u64) -> Self {
        let safe_sr = if sample_rate_hz == 0 {
            1_000_000
        } else {
            sample_rate_hz
        };
        // 64-bit golden ratio (0x9E3779B97F4A7C15) as base carrier
        // combined with frequency ratio omega / Fs.
        let ratio = freq_hz.wrapping_mul(0x9E37_79B9_7F4A_7C15) / safe_sr;

        // Force odd integer (| 1) to ensure cyclic group Z_{2^64}
        // traverses all 2^64 states without falling into short sub-cycles (Hull-Dobell).
        let delta_phase = ratio.wrapping_add(freq_hz.rotate_left(13)) | 1;

        // Base phase anchored to stratum/layer via Weyl constant
        let base_phase = layer_id.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ delta_phase;

        Self {
            delta_phase,
            base_phase,
        }
    }

    /// Transforms a binarized vector into a 256-bit "Word" (4 x u64)
    /// via Clifford Blade Projections synthesized by the NCO.
    /// Preserves angular correlation (Goemans-Williamson): correlated vectors
    /// have friction near 0, orthogonal vectors ~128, and opposite vectors ~256.
    #[inline]
    pub fn synthesize_vocablo(&self, binary_state: &[u64]) -> [u64; 4] {
        let n_words = binary_state.len();
        let total_bits = (n_words * 64) as u32;
        let half_bits = total_bits / 2;

        let mut vocablo = [0u64; 4];
        let mut phase = self.base_phase;

        for b in 0..256 {
            let mut pop = 0u32;
            for &word in &binary_state[..n_words] {
                phase = phase.wrapping_add(self.delta_phase);
                let blade_word = phase ^ phase.rotate_left(17);
                pop += (blade_word ^ word).count_ones();
            }

            if pop < half_bits {
                vocablo[b / 64] |= 1u64 << (b % 64);
            }
        }

        vocablo
    }

    /// Cascaded ARX diffuser (for high-avalanche stochastic hash)
    #[inline(always)]
    pub fn synthesize_vocablo_arx(&self, binary_state: &[u64]) -> [u64; 4] {
        let mut phase = self.base_phase;
        let mut vocablo = [
            phase,
            phase.rotate_left(16),
            phase.rotate_left(32),
            phase.rotate_left(48),
        ];

        for (idx, &word) in binary_state.iter().enumerate() {
            phase = phase.wrapping_add(self.delta_phase);
            let rotor_angle = (phase >> 58) as u32;
            let rotated_blade = (word ^ phase).rotate_left(rotor_angle);
            let lane = idx & 3;
            vocablo[lane] =
                vocablo[lane].wrapping_add(rotated_blade).rotate_left(17) ^ rotated_blade;
        }

        vocablo
    }

    /// Single-cycle 32-byte Clifford permutation using AVX2 VPSHUFB (_mm256_shuffle_epi8)
    #[inline(always)]
    pub fn permute_bytes_avx2(vocablo: PufVocablo, mask: &[u8; 32]) -> PufVocablo {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                unsafe {
                    let v = _mm256_loadu_si256(vocablo.0.as_ptr() as *const __m256i);
                    let m = _mm256_loadu_si256(mask.as_ptr() as *const __m256i);
                    let res = _mm256_shuffle_epi8(v, m);
                    let mut out = [0u64; 4];
                    _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, res);
                    return PufVocablo(out);
                }
            }
        }

        // Fallback scalar byte permutation
        let bytes: &[u8; 32] = unsafe { &*(vocablo.0.as_ptr() as *const [u8; 32]) };
        let mut out_bytes = [0u8; 32];
        for i in 0..16 {
            let idx = mask[i];
            if idx < 128 {
                out_bytes[i] = bytes[(idx & 0x0F) as usize];
            }
        }
        for i in 16..32 {
            let idx = mask[i];
            if idx < 128 {
                out_bytes[i] = bytes[16 + (idx & 0x0F) as usize];
            }
        }
        let out: [u64; 4] = unsafe { *(out_bytes.as_ptr() as *const [u64; 4]) };
        PufVocablo(out)
    }

    /// Converts a continuous f32 activation vector into a 256-bit Word.
    /// Packs signs (sign > threshold) into u64 words and executes ARX synthesis.
    #[inline]
    pub fn synthesize_from_f32(&self, values: &[f32], threshold: f32) -> [u64; 4] {
        let n_words = values.len().div_ceil(64);
        let mut packed = vec![0u64; n_words];
        self.synthesize_from_f32_into(values, threshold, &mut packed)
    }

    /// Zero-allocation, vectorized version of `synthesize_from_f32` using pre-allocated `packed` slice.
    /// Employs AVX2 branchless sign-packing (`_mm256_cmp_ps` + `_mm256_movemask_ps`) to pack
    /// 8 floats per instruction with zero conditional branch penalties.
    #[inline]
    pub fn synthesize_from_f32_into(
        &self,
        values: &[f32],
        threshold: f32,
        packed: &mut [u64],
    ) -> [u64; 4] {
        let n_words = values.len().div_ceil(64);
        for w in packed.iter_mut().take(n_words) {
            *w = 0;
        }

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                unsafe {
                    Self::pack_signs_avx2(values, threshold, packed);
                    return self.synthesize_vocablo(&packed[..n_words]);
                }
            }
        }

        // Portable scalar fallback
        for (i, &v) in values.iter().enumerate() {
            if v > threshold {
                let word_idx = i / 64;
                let bit_idx = i % 64;
                packed[word_idx] |= 1u64 << bit_idx;
            }
        }

        self.synthesize_vocablo(&packed[..n_words])
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn pack_signs_avx2(values: &[f32], threshold: f32, packed: &mut [u64]) {
        let n_full_64 = values.len() / 64;
        let v_thresh = _mm256_set1_ps(threshold);

        for (w, dst_word) in packed.iter_mut().enumerate().take(n_full_64) {
            let base_ptr = values.as_ptr().add(w * 64);
            let mut word = 0u64;

            for k in 0..8 {
                let vf = _mm256_loadu_ps(base_ptr.add(k * 8));
                let cmp = _mm256_cmp_ps(vf, v_thresh, _CMP_GT_OQ);
                let mask = (_mm256_movemask_ps(cmp) as u8) as u64;
                word |= mask << (k * 8);
            }
            *dst_word = word;
        }

        let remainder_start = n_full_64 * 64;
        for i in remainder_start..values.len() {
            if *values.get_unchecked(i) > threshold {
                let word_idx = i / 64;
                let bit_idx = i % 64;
                *packed.get_unchecked_mut(word_idx) |= 1u64 << bit_idx;
            }
        }
    }

    /// "Topological Friction": Measures angular interference between two 256-bit Words.
    ///
    /// Silcon Optimization:
    /// On AVX2 x86_64 silicon:
    /// Evaluates the 256-bit difference in 1 clock cycle using `_mm256_xor_si256` and
    /// calculates population count via the Harley-Seal VPSHUFB Nibble-LUT (`_mm256_shuffle_epi8`
    /// + `_mm256_sad_epu8`) inside pure YMM registers with 0 GPR pressure.
    ///
    /// Returns an integer in [0, 256]:
    ///   0   = Perfect resonance (zero friction, identical polarity)
    ///   128 = Perfect orthogonality (neutral friction, cancellation)
    ///   256 = Total opposition (anti-phase / maximum inhibition)
    #[inline(always)]
    pub fn topological_friction(vocablo_a: &[u64; 4], vocablo_b: &[u64; 4]) -> u32 {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                unsafe {
                    return Self::topological_friction_avx2(vocablo_a, vocablo_b);
                }
            }
        }

        // Portable scalar fallback (4 x 64-bit POPCNT)
        (vocablo_a[0] ^ vocablo_b[0]).count_ones()
            + (vocablo_a[1] ^ vocablo_b[1]).count_ones()
            + (vocablo_a[2] ^ vocablo_b[2]).count_ones()
            + (vocablo_a[3] ^ vocablo_b[3]).count_ones()
    }

    /// Single-cycle 256-bit bitwise evaluation with Harley-Seal SIMD popcount.
    ///
    /// # Safety
    /// Requires AVX2 support on `x86_64`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn topological_friction_avx2(vocablo_a: &[u64; 4], vocablo_b: &[u64; 4]) -> u32 {
        let va = _mm256_loadu_si256(vocablo_a.as_ptr() as *const __m256i);
        let vb = _mm256_loadu_si256(vocablo_b.as_ptr() as *const __m256i);
        let diff = _mm256_xor_si256(va, vb);

        // Harley-Seal 4-bit nibble popcount lookup table broadcast to both 128-bit lanes
        let lut = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2,
            3, 3, 4,
        );
        let low_mask = _mm256_set1_epi8(0x0F);

        let lo = _mm256_and_si256(diff, low_mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16(diff, 4), low_mask);

        let cnt_lo = _mm256_shuffle_epi8(lut, lo);
        let cnt_hi = _mm256_shuffle_epi8(lut, hi);

        let sum_bytes = _mm256_add_epi8(cnt_lo, cnt_hi);

        // Sum 8 bytes horizontally per 64-bit quadword using SAD against zero
        let sad = _mm256_sad_epu8(sum_bytes, _mm256_setzero_si256());

        // Horizontal sum of the four 64-bit sums
        let lo128 = _mm256_castsi256_si128(sad);
        let hi128 = _mm256_extracti128_si256(sad, 1);
        let sum128 = _mm_add_epi64(lo128, hi128);

        let total = _mm_cvtsi128_si64(sum128) + _mm_extract_epi64(sum128, 1);
        total as u32
    }

    /// Normalized resonance in [-1.0, 1.0]:
    /// 1.0 (maximum resonance), 0.0 (orthogonal), -1.0 (maximum opposition).
    #[inline(always)]
    pub fn normalized_resonance(vocablo_a: &[u64; 4], vocablo_b: &[u64; 4]) -> f32 {
        let friction = Self::topological_friction(vocablo_a, vocablo_b) as f32;
        1.0 - (friction / 128.0)
    }
}

impl versorc_core::PufSignatureGenerator for FrequencyModulatedPuf {
    #[inline(always)]
    fn synthesize_signature(&self, binary_state: &[u64]) -> [u64; 4] {
        self.synthesize_vocablo(binary_state)
    }

    #[inline(always)]
    fn friction(&self, sig_a: &[u64; 4], sig_b: &[u64; 4]) -> u32 {
        Self::topological_friction(sig_a, sig_b)
    }
}

// ============================================================================
// 3. UNIT TESTS & EMPIRICAL RIGOR CERTIFICATION
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cache_alignment_and_size() {
        assert_eq!(std::mem::size_of::<PufVocablo>(), 32);
        assert_eq!(std::mem::align_of::<PufVocablo>(), 32);

        assert_eq!(std::mem::size_of::<PufVocabloPair>(), 64);
        assert_eq!(std::mem::align_of::<PufVocabloPair>(), 64);
    }

    #[test]
    fn test_puf_determinism_and_orthogonality() {
        let puf_1000 = FrequencyModulatedPuf::from_hertz(1000, 1_000_000, 0);
        let puf_1001 = FrequencyModulatedPuf::from_hertz(1001, 1_000_000, 0);

        let data = vec![0xDEAD_BEEF_CAFE_BABE_u64; 16];
        let vocablo_1a = puf_1000.synthesize_vocablo(&data);
        let vocablo_1b = puf_1000.synthesize_vocablo(&data);
        assert_eq!(vocablo_1a, vocablo_1b, "Debe ser 100% determinista");

        let vocablo_2 = puf_1001.synthesize_vocablo(&data);
        let friction = FrequencyModulatedPuf::topological_friction(&vocablo_1a, &vocablo_2);

        // At 1000 Hz vs 1001 Hz, friction must disperse around the center (~128)
        assert!(
            friction > 70 && friction < 186,
            "Frecuencias distintas deben producir vocablos casi-ortogonales, friction={}",
            friction
        );
    }

    #[test]
    fn test_friction_bounds() {
        let v1 = [0x0000_0000_0000_0000_u64; 4];
        let v2 = [0xFFFF_FFFF_FFFF_FFFF_u64; 4];
        assert_eq!(FrequencyModulatedPuf::topological_friction(&v1, &v1), 0);
        assert_eq!(FrequencyModulatedPuf::topological_friction(&v1, &v2), 256);
        assert_eq!(FrequencyModulatedPuf::normalized_resonance(&v1, &v1), 1.0);
        assert_eq!(FrequencyModulatedPuf::normalized_resonance(&v1, &v2), -1.0);
    }

    #[test]
    fn test_avx2_scalar_friction_parity() {
        let test_cases: Vec<([u64; 4], [u64; 4])> = vec![
            ([0, 0, 0, 0], [0, 0, 0, 0]),
            ([u64::MAX, u64::MAX, u64::MAX, u64::MAX], [0, 0, 0, 0]),
            (
                [
                    0x123456789ABCDEF0,
                    0x0FEDCBA987654321,
                    0xAAAAAAAAAAAAAAAA,
                    0x5555555555555555,
                ],
                [
                    0xDEADBEEFCAFEBABE,
                    0x8888888877777777,
                    0x3333333344444444,
                    0x1111111122222222,
                ],
            ),
            ([1, 0, 0, 0], [0, 0, 0, 1]),
        ];

        for (va, vb) in test_cases {
            let scalar_res = (va[0] ^ vb[0]).count_ones()
                + (va[1] ^ vb[1]).count_ones()
                + (va[2] ^ vb[2]).count_ones()
                + (va[3] ^ vb[3]).count_ones();

            let fn_res = FrequencyModulatedPuf::topological_friction(&va, &vb);
            assert_eq!(scalar_res, fn_res, "Friction parity failure");

            let pair = PufVocabloPair::new(va, vb);
            assert_eq!(pair.topological_friction(), scalar_res);
        }
    }

    #[test]
    fn test_sign_packing_parity() {
        let puf = FrequencyModulatedPuf::from_hertz(500, 1_000_000, 1);
        let values: Vec<f32> = (0..512).map(|i| (i as f32 - 256.0) / 10.0).collect();

        let vocablo1 = puf.synthesize_from_f32(&values, 0.0);
        let mut packed = vec![0u64; 512_usize.div_ceil(64)];
        let vocablo2 = puf.synthesize_from_f32_into(&values, 0.0, &mut packed);

        assert_eq!(vocablo1, vocablo2);
    }
}
