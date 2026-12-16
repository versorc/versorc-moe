// ============================================================================
// VERSORC-CORE: HARDWARE ABSTRACTION LAYER (HAL) - SIMD DISPATCHER
// Dynamic and Static Multi-Target Kernel Dispatcher: x86_64 (AVX2), ARM64 (NEON), Scalar
// Zero-Overhead MADDNESS Matrix Table Evaluation (0 MACs)
// ============================================================================

use std::sync::OnceLock;

/// Signature for 32-byte MADDNESS LUT GEMM evaluation kernel.
/// Evaluates: accumulator[i] += LUT[low[i] & 0x0F] + LUT[high[i] & 0x0F]
pub type MaddnessKernelFn = unsafe fn(
    lut_entries: *const i8,
    indices_low: *const u8,
    indices_high: *const u8,
    accumulator: *mut i32,
);

/// Target SIMD Architecture detected or statically selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdArchitecture {
    /// x86_64 AVX2 using VPSHUFB (_mm256_shuffle_epi8)
    X86Avx2,
    /// ARM64 NEON using Vector Table Lookup (vqtbl1q_s8)
    ArmNeon,
    /// Universal Portable Scalar (Zero Architecture Assumptions)
    GenericScalar,
}

/// Dynamic Dispatcher for SIMD MADDNESS Kernels.
/// Evaluates CPU capabilities once at startup and caches the optimal function pointer.
pub struct SimdKernelDispatcher {
    kernel_fn: MaddnessKernelFn,
    architecture: SimdArchitecture,
    isa_name: &'static str,
}

impl SimdKernelDispatcher {
    /// Detects the highest-performing SIMD extension supported by the running CPU.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                return Self {
                    kernel_fn: maddness_block_avx2,
                    architecture: SimdArchitecture::X86Avx2,
                    isa_name: "x86_64 AVX2 (VPSHUFB 256-bit)",
                };
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return Self {
                    kernel_fn: maddness_block_neon,
                    architecture: SimdArchitecture::ArmNeon,
                    isa_name: "ARM64 NEON (vqtbl1q_s8 128-bit)",
                };
            }
        }

        Self {
            kernel_fn: maddness_block_scalar,
            architecture: SimdArchitecture::GenericScalar,
            isa_name: "Universal Portable Scalar (0-MAC)",
        }
    }

    /// Returns the global cached dispatcher instance.
    #[inline(always)]
    pub fn global() -> &'static Self {
        static INSTANCE: OnceLock<SimdKernelDispatcher> = OnceLock::new();
        INSTANCE.get_or_init(Self::detect)
    }

    /// Dispatches the evaluation of a 32-byte block to the optimal hardware kernel.
    ///
    /// # Safety
    /// Pointers must be valid for at least 32 bytes (16 bytes for lut_entries)
    /// and appropriately aligned to prevent undefined behavior.
    #[inline(always)]
    pub unsafe fn dispatch(
        &self,
        lut_entries: *const i8,
        indices_low: *const u8,
        indices_high: *const u8,
        accumulator: *mut i32,
    ) {
        (self.kernel_fn)(lut_entries, indices_low, indices_high, accumulator);
    }

    #[inline(always)]
    pub fn architecture(&self) -> SimdArchitecture {
        self.architecture
    }

    #[inline(always)]
    pub fn isa_name(&self) -> &'static str {
        self.isa_name
    }
}

// ============================================================================
// HARDWARE KERNEL IMPLEMENTATIONS
// ============================================================================

/// Universal scalar kernel: Evaluates 32 elements using table lookups and integer additions.
/// Guaranteed ZERO floating-point multiplications or ALU multiplication instructions.
///
/// # Safety
///
/// Caller must ensure `lut_entries` is readable for 16 elements and `indices_low`,
/// `indices_high`, and `accumulator` are valid for 32 elements without aliasing.
#[inline]
pub unsafe fn maddness_block_scalar(
    lut_entries: *const i8,
    indices_low: *const u8,
    indices_high: *const u8,
    accumulator: *mut i32,
) {
    for i in 0..32 {
        let idx_low = (*indices_low.add(i) & 0x0F) as usize;
        let idx_high = (*indices_high.add(i) & 0x0F) as usize;
        let val_low = *lut_entries.add(idx_low) as i32;
        let val_high = *lut_entries.add(idx_high) as i32;
        *accumulator.add(i) += val_low + val_high;
    }
}

/// x86_64 AVX2 hardware kernel: Evaluates 32 elements in parallel using VPSHUFB.
///
/// # Safety
///
/// Requires x86_64 `avx2` support and valid pointers for 16 `lut_entries` and 32 index/accumulator elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn maddness_block_avx2(
    lut_entries: *const i8,
    indices_low: *const u8,
    indices_high: *const u8,
    accumulator: *mut i32,
) {
    crate::core::math::lut_gemm_avx2::maddness_lut_gemm_block_avx2_intrinsic(
        lut_entries,
        indices_low,
        indices_high,
        accumulator,
    );
}

/// ARM64 NEON hardware kernel: Evaluates 32 elements using `vqtbl1q_s8` table lookups.
/// Compatible with AWS Graviton 3/4, Ampere Altra, Apple Silicon M1-M4.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn maddness_block_neon(
    lut_entries: *const i8,
    indices_low: *const u8,
    indices_high: *const u8,
    accumulator: *mut i32,
) {
    use std::arch::aarch64::*;

    // 1. Load 16-entry LUT table into NEON 128-bit vector register (16 signed bytes)
    let table = vld1q_s8(lut_entries);
    let mask_low = vdupq_n_u8(0x0F);

    // 2. Process 32 elements in two 16-byte chunks
    for chunk in 0..2 {
        let chunk_offset = chunk * 16;
        let raw_low = vld1q_u8(indices_low.add(chunk_offset));
        let raw_high = vld1q_u8(indices_high.add(chunk_offset));

        // Isolate 4-bit nibbles [0..15]
        let idx_low = vandq_u8(raw_low, mask_low);
        let idx_high = vandq_u8(raw_high, mask_low);

        // Vector Table Lookup: 16 lookups in parallel per instruction with 0 MACs
        let val_low = vqtbl1q_s8(table, idx_low);
        let val_high = vqtbl1q_s8(table, idx_high);

        let sum_i8 = vaddq_s8(val_low, val_high);

        // Widen signed 8-bit to 16-bit
        let sum_i16_lo = vmovl_s8(vget_low_s8(sum_i8));
        let sum_i16_hi = vmovl_s8(vget_high_s8(sum_i8));

        // Widen signed 16-bit to 32-bit and accumulate into memory
        let acc_ptr = accumulator.add(chunk_offset);

        // Elements 0..4
        let acc0 = vld1q_s32(acc_ptr);
        let ext0 = vmovl_s16(vget_low_s16(sum_i16_lo));
        vst1q_s32(acc_ptr, vaddq_s32(acc0, ext0));

        // Elements 4..8
        let acc1 = vld1q_s32(acc_ptr.add(4));
        let ext1 = vmovl_s16(vget_high_s16(sum_i16_lo));
        vst1q_s32(acc_ptr.add(4), vaddq_s32(acc1, ext1));

        // Elements 8..12
        let acc2 = vld1q_s32(acc_ptr.add(8));
        let ext2 = vmovl_s16(vget_low_s16(sum_i16_hi));
        vst1q_s32(acc_ptr.add(8), vaddq_s32(acc2, ext2));

        // Elements 12..16
        let acc3 = vld1q_s32(acc_ptr.add(12));
        let ext3 = vmovl_s16(vget_high_s16(sum_i16_hi));
        vst1q_s32(acc_ptr.add(12), vaddq_s32(acc3, ext3));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scalar_fidelity_against_hardware_dispatch() {
        let mut lut_entries = [0i8; 16];
        for (i, slot) in lut_entries.iter_mut().enumerate() {
            *slot = (i as i8 * 3) - 20; // Tests positive and negative table values
        }

        let mut indices_low = [0u8; 32];
        let mut indices_high = [0u8; 32];
        for i in 0..32 {
            indices_low[i] = ((i * 7 + 3) % 16) as u8;
            indices_high[i] = ((i * 11 + 5) % 16) as u8;
        }

        let mut scalar_acc = [100i32; 32];
        let mut dispatched_acc = [100i32; 32];

        unsafe {
            maddness_block_scalar(
                lut_entries.as_ptr(),
                indices_low.as_ptr(),
                indices_high.as_ptr(),
                scalar_acc.as_mut_ptr(),
            );

            let dispatcher = SimdKernelDispatcher::global();
            dispatcher.dispatch(
                lut_entries.as_ptr(),
                indices_low.as_ptr(),
                indices_high.as_ptr(),
                dispatched_acc.as_mut_ptr(),
            );
        }

        assert_eq!(
            scalar_acc, dispatched_acc,
            "Hardware dispatcher output must match scalar reference exactly"
        );
    }

    #[test]
    fn test_dispatcher_selection_no_mock() {
        let dispatcher = SimdKernelDispatcher::detect();
        assert!(!dispatcher.isa_name().is_empty());

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            assert_eq!(dispatcher.architecture(), SimdArchitecture::X86Avx2);
        }

        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            assert_eq!(dispatcher.architecture(), SimdArchitecture::ArmNeon);
        }
    }
}
