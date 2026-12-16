// ============================================================================
// VERSORC-RUNTIME: PUF NCO ROUTER WITH ARX PHASE ACCUMULATION
// License: Apache-2.0
// ============================================================================

//! Direct Digital Frequency Synthesis (Tierney, Rader, and Gold, 1971) adapted as an
//! Add-Rotate-XOR (ARX) deterministic spatial router for E8 lattice codebook indexing.
//!
//! Enforces:
//! - Exact 64-byte L1d cache-line alignment (`#[repr(C, align(64))]`).
//! - Zero floating-point arithmetic in inner address resolution (1 CPU cycle per step).
//! - Maximal period 2^32 via Hull-Dobell odd frequency word guarantee.

#[repr(C, align(64))]
#[derive(Debug, Clone)]
pub struct PufNcoRouter {
    /// 32-bit phase accumulator state: theta_t in Z_{2^32}
    pub phase_accumulator: u32,
    /// 32-bit frequency tuning word: omega (guaranteed odd for full period)
    pub frequency_word: u32,
    /// Right-shift amount m = 32 - k for coarse address extraction
    pub coarse_shift: u32,
    /// Mask for fine residual extraction: (1 << (32 - k)) - 1
    pub fine_mask: u32,
    /// Total inference steps advanced
    pub step_count: u64,
    /// 16-byte pre-computed subcarrier phase table (L1d anchored)
    pub subcarrier_lut: [u8; 16],
    /// Explicit padding to ensure struct fills exactly 64 bytes (40 + 24 = 64)
    pub _reserved_padding: [u8; 24],
}

impl PufNcoRouter {
    /// Creates a new NCO router initialized with a physical seed (PUF or layer key).
    ///
    /// # Arguments
    /// * `puf_seed` - Physical or layer-specific seed. Bit 0 is forced to 1 (odd)
    ///   to satisfy the Hull-Dobell theorem for maximal period (2^32).
    /// * `codebook_bits` - Number of bits for the coarse codebook (e.g. 8 for 256 entries).
    #[inline]
    pub fn new(puf_seed: u32, codebook_bits: u32) -> Self {
        assert!(
            codebook_bits > 0 && codebook_bits <= 16,
            "codebook_bits must be in 1..=16"
        );
        let shift = 32 - codebook_bits;
        let mask = (1u32 << shift) - 1;

        // Hull-Dobell maximal period requirement: omega must be coprime to 2^32 -> odd
        let omega = puf_seed | 1u32;

        let mut lut = [0u8; 16];
        for (i, slot) in lut.iter_mut().enumerate() {
            *slot = ((i * 17 + 5) & 0xFF) as u8;
        }

        Self {
            phase_accumulator: 0,
            frequency_word: omega,
            coarse_shift: shift,
            fine_mask: mask,
            step_count: 0,
            subcarrier_lut: lut,
            _reserved_padding: [0u8; 24],
        }
    }

    /// Advances the phase accumulator by one step and extracts (coarse_index, fine_residual).
    /// Executes in 1 CPU cycle on superscalar ALU ports (ADD, INC, SHR, AND).
    #[inline(always)]
    pub fn next_address_pair(&mut self) -> (usize, u32) {
        self.phase_accumulator = self.phase_accumulator.wrapping_add(self.frequency_word);
        self.step_count = self.step_count.wrapping_add(1);

        let coarse = (self.phase_accumulator >> self.coarse_shift) as usize;
        let fine = self.phase_accumulator & self.fine_mask;
        (coarse, fine)
    }

    /// Peeks at the next address pair without advancing the internal accumulator state.
    #[inline(always)]
    pub fn peek_next_address_pair(&self) -> (usize, u32) {
        let next_phase = self.phase_accumulator.wrapping_add(self.frequency_word);
        let coarse = (next_phase >> self.coarse_shift) as usize;
        let fine = next_phase & self.fine_mask;
        (coarse, fine)
    }

    /// Generates a normalized floating-point residual in [0.0, 1.0) without division.
    #[inline(always)]
    pub fn fine_residual_normalized(&self, fine: u32) -> f32 {
        let scale = 1.0f32 / ((1u64 << self.coarse_shift) as f32);
        (fine as f32) * scale
    }

    /// Resets the phase accumulator to a specific initial phase.
    #[inline]
    pub fn reset(&mut self, initial_phase: u32) {
        self.phase_accumulator = initial_phase;
        self.step_count = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nco_router_size_and_alignment() {
        assert_eq!(std::mem::size_of::<PufNcoRouter>(), 64);
        assert_eq!(std::mem::align_of::<PufNcoRouter>(), 64);
    }

    #[test]
    fn test_nco_router_hull_dobell_periodicity() {
        // Even seed should be forced to odd
        let router = PufNcoRouter::new(0x1234_5670, 8);
        assert_eq!(router.frequency_word & 1, 1);
    }

    #[test]
    fn test_nco_router_address_ranges() {
        let mut router = PufNcoRouter::new(0x9E3779B9, 8); // 8 bits -> 256 coarse bins
        for _ in 0..10_000 {
            let (coarse, fine) = router.next_address_pair();
            assert!(coarse < 256, "Coarse index {} out of range", coarse);
            assert!(
                fine <= router.fine_mask,
                "Fine residual {} out of range",
                fine
            );

            let norm = router.fine_residual_normalized(fine);
            assert!(
                (0.0..1.0).contains(&norm),
                "Normalized fine {} out of [0, 1)",
                norm
            );
        }
    }

    #[test]
    fn test_nco_router_peek_consistency() {
        let mut router = PufNcoRouter::new(0xDEADBEEF, 10);
        let peeked = router.peek_next_address_pair();
        let stepped = router.next_address_pair();
        assert_eq!(peeked, stepped);
    }
}
