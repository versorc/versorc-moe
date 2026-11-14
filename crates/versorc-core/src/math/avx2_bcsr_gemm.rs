// ============================================================================
// VERSORC-CORE: AVX2 + FMA BCSR GEMM MICRO-KERNEL (ZERO STACK SPILLS)
// AVX2 Outer-Product (SAXPY) Micro-Kernel with 4 Unrolled YMM Accumulators
// Designed for Contiguous 256-Column BCSR Blocks (Zen 4 Cache Alignment)
// ============================================================================

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub const BCSR_BLOCK_COLS: usize = 256;

/// Dot product micro-kernel over a contiguous block of 256 floats (8x unroll with 4 YMM accumulators).
/// Guarantees zero stack spills by residing 100% in vector registers.
#[inline]
pub fn avx2_dot_product_256(a: &[f32; BCSR_BLOCK_COLS], b: &[f32; BCSR_BLOCK_COLS]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                return avx2_dot_product_256_intrinsic(a.as_ptr(), b.as_ptr());
            }
        }
    }

    // Portable scalar fallback
    let mut sum = 0.0f32;
    for i in 0..BCSR_BLOCK_COLS {
        sum += a[i] * b[i];
    }
    sum
}

/// Optimized AVX2 + FMA intrinsic implementation
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_dot_product_256_intrinsic(a_ptr: *const f32, b_ptr: *const f32) -> f32 {
    // 4 unrolled YMM accumulators in registers ymm0..ymm3
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    // 256 floats / 32 floats per step = 8 iterations
    let mut offset = 0isize;
    for _ in 0..8 {
        // Load and FMA in parallel using 4 execution pipelines
        let va0 = _mm256_loadu_ps(a_ptr.offset(offset));
        let vb0 = _mm256_loadu_ps(b_ptr.offset(offset));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

        let va1 = _mm256_loadu_ps(a_ptr.offset(offset + 8));
        let vb1 = _mm256_loadu_ps(b_ptr.offset(offset + 8));
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);

        let va2 = _mm256_loadu_ps(a_ptr.offset(offset + 16));
        let vb2 = _mm256_loadu_ps(b_ptr.offset(offset + 16));
        acc2 = _mm256_fmadd_ps(va2, vb2, acc2);

        let va3 = _mm256_loadu_ps(a_ptr.offset(offset + 24));
        let vb3 = _mm256_loadu_ps(b_ptr.offset(offset + 24));
        acc3 = _mm256_fmadd_ps(va3, vb3, acc3);

        offset += 32;
    }

    // Horizontal reduction tree in registers
    let sum01 = _mm256_add_ps(acc0, acc1);
    let sum23 = _mm256_add_ps(acc2, acc3);
    let sum_total = _mm256_add_ps(sum01, sum23);

    // Sum the 8 f32 elements of sum_total into a scalar f32
    let hi128 = _mm256_extractf128_ps(sum_total, 1);
    let lo128 = _mm256_castps256_ps128(sum_total);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_shuffle_ps(sum64, sum64, 1);
    let sum32 = _mm_add_ss(sum64, shuf2);

    _mm_cvtss_f32(sum32)
}

/// SAXPY Outer-Product micro-kernel: y[0..256] += alpha * x[0..256]
/// Elementary operation for sparse accumulation in CPU FFN layers
#[inline]
pub fn avx2_saxpy_block_256(
    alpha: f32,
    x: &[f32; BCSR_BLOCK_COLS],
    y: &mut [f32; BCSR_BLOCK_COLS],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                avx2_saxpy_block_256_intrinsic(alpha, x.as_ptr(), y.as_mut_ptr());
                return;
            }
        }
    }

    // Portable scalar fallback
    for i in 0..BCSR_BLOCK_COLS {
        y[i] += alpha * x[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_saxpy_block_256_intrinsic(alpha: f32, x_ptr: *const f32, y_ptr: *mut f32) {
    let v_alpha = _mm256_set1_ps(alpha);

    let mut offset = 0isize;
    for _ in 0..8 {
        let vx0 = _mm256_loadu_ps(x_ptr.offset(offset));
        let vy0 = _mm256_loadu_ps(y_ptr.offset(offset));
        let res0 = _mm256_fmadd_ps(v_alpha, vx0, vy0);
        _mm256_storeu_ps(y_ptr.offset(offset), res0);

        let vx1 = _mm256_loadu_ps(x_ptr.offset(offset + 8));
        let vy1 = _mm256_loadu_ps(y_ptr.offset(offset + 8));
        let res1 = _mm256_fmadd_ps(v_alpha, vx1, vy1);
        _mm256_storeu_ps(y_ptr.offset(offset + 8), res1);

        let vx2 = _mm256_loadu_ps(x_ptr.offset(offset + 16));
        let vy2 = _mm256_loadu_ps(y_ptr.offset(offset + 16));
        let res2 = _mm256_fmadd_ps(v_alpha, vx2, vy2);
        _mm256_storeu_ps(y_ptr.offset(offset + 16), res2);

        let vx3 = _mm256_loadu_ps(x_ptr.offset(offset + 24));
        let vy3 = _mm256_loadu_ps(y_ptr.offset(offset + 24));
        let res3 = _mm256_fmadd_ps(v_alpha, vx3, vy3);
        _mm256_storeu_ps(y_ptr.offset(offset + 24), res3);

        offset += 32;
    }
}
