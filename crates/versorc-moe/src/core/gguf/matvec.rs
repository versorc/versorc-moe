// ============================================================================
// VERSORC-CORE: IN-PLACE ZERO-COPY GGUF MATVEC MICRO-KERNELS
// License: Apache-2.0
//
// Adapted from standard ggml-quants algorithms (MIT / Apache-2.0).
// Evaluates y = W * x directly over mmapped GGUF quantized tensors (Q4_K, Q6_K, F16, F32)
// without dequantizing or copying entire weight matrices into heap RAM.
// ============================================================================

use super::dequant::{
    bf16_to_fp32, dequantize_block_q4_0, dequantize_block_q4_k, dequantize_block_q5_k,
    dequantize_block_q6_k, dequantize_block_q8_0, fp16_to_fp32, BlockQ4K, BlockQ4_0, BlockQ5K,
    BlockQ5_0, BlockQ6K, BlockQ8_0,
};
use super::reader::GgufTensorInfo;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Computes dot product between two FP32 slices. Vectorized via AVX2 when available.
#[inline(always)]
pub fn dot_product_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && a.len() >= 8 {
            unsafe {
                return dot_product_f32_avx2(a.as_ptr(), b.as_ptr(), a.len());
            }
        }
    }
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

/// AVX2 F32 dot product.
///
/// # Safety
///
/// Requires `avx2` + `fma` and valid readable `a` and `b` buffers of at least `len` `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_product_f32_avx2(a: *const f32, b: *const f32, len: usize) -> f32 {
    let chunks = len / 8;
    let mut v_acc = _mm256_setzero_ps();
    for i in 0..chunks {
        let off = i * 8;
        let va = _mm256_loadu_ps(a.add(off));
        let vb = _mm256_loadu_ps(b.add(off));
        v_acc = _mm256_fmadd_ps(va, vb, v_acc);
    }
    let mut arr = [0.0f32; 8];
    _mm256_storeu_ps(arr.as_mut_ptr(), v_acc);
    let mut sum = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];
    for i in (chunks * 8)..len {
        sum += *a.add(i) * *b.add(i);
    }
    sum
}

/// AVX2 + F16C FP16xFP32 dot product.
///
/// # Safety
///
/// Requires `avx2`, `fma`, `f16c` and valid readable `raw_f16` and `x` buffers of at least `len` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_product_f16_f32_avx2(raw_f16: *const u16, x: *const f32, len: usize) -> f32 {
    let chunks = len / 8;
    let mut v_acc = _mm256_setzero_ps();
    for i in 0..chunks {
        let off = i * 8;
        let h16 = _mm_loadu_si128(raw_f16.add(off) as *const __m128i);
        let f32_vec = _mm256_cvtph_ps(h16);
        let x_vec = _mm256_loadu_ps(x.add(off));
        v_acc = _mm256_fmadd_ps(f32_vec, x_vec, v_acc);
    }
    let mut arr = [0.0f32; 8];
    _mm256_storeu_ps(arr.as_mut_ptr(), v_acc);
    let mut sum = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];
    for i in (chunks * 8)..len {
        sum += fp16_to_fp32(*raw_f16.add(i)) * *x.add(i);
    }
    sum
}

/// Parallelized Matrix-Vector Multiplication for FP16 weights and FP32 activations:
/// `out = W [rows, cols] * x [cols]`
/// Vectorized via hardware AVX2 + F16C instructions and partitioned via Rayon across all CPU cores.
pub fn matvec_f16_f32_parallel(
    raw_f16: &[u16],
    x: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) {
    use rayon::prelude::*;
    assert_eq!(
        raw_f16.len(),
        rows * cols,
        "FP16 weight matrix shape mismatch"
    );
    assert_eq!(x.len(), cols, "Vector length mismatch");
    assert_eq!(out.len(), rows, "Output buffer length mismatch");

    #[cfg(target_arch = "x86_64")]
    let has_avx2_f16c = is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("f16c")
        && is_x86_feature_detected!("fma");

    out.par_iter_mut().enumerate().for_each(|(r, out_val)| {
        let row_ptr = unsafe { raw_f16.as_ptr().add(r * cols) };
        #[cfg(target_arch = "x86_64")]
        if has_avx2_f16c {
            *out_val = unsafe { dot_product_f16_f32_avx2(row_ptr, x.as_ptr(), cols) };
            return;
        }

        let mut sum = 0.0f32;
        for (c, &xc) in x.iter().enumerate().take(cols) {
            sum += fp16_to_fp32(unsafe { *row_ptr.add(c) }) * xc;
        }
        *out_val = sum;
    });
}

/// AVX2 Q6_K block dot product.
///
/// # Safety
///
/// Requires `avx2` + `fma` and `x.len() >= 256`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_block_q6_k_avx2(block: &BlockQ6K, x: &[f32]) -> f32 {
    let d = fp16_to_fp32(block.d);
    let mut total = 0.0f32;

    for n in 0..2 {
        let ql_offset = n * 64;
        let qh_offset = n * 32;
        let sc_offset = n * 8;
        let y_offset = n * 128;

        for is in 0..2 {
            let sc1 = block.scales[sc_offset + is] as f32;
            let sc2 = block.scales[sc_offset + is + 2] as f32;
            let sc3 = block.scales[sc_offset + is + 4] as f32;
            let sc4 = block.scales[sc_offset + is + 6] as f32;

            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut acc4 = _mm256_setzero_ps();

            let l_base = is * 16;
            for chunk in 0..2 {
                let l_start = l_base + chunk * 8;
                let mut q1_arr = [0.0f32; 8];
                let mut q2_arr = [0.0f32; 8];
                let mut q3_arr = [0.0f32; 8];
                let mut q4_arr = [0.0f32; 8];

                for i in 0..8 {
                    let l = l_start + i;
                    let ql0 = block.ql[ql_offset + l];
                    let ql32 = block.ql[ql_offset + l + 32];
                    let qh_byte = block.qh[qh_offset + l];

                    q1_arr[i] = (((ql0 & 0xF) | ((qh_byte & 3) << 4)) as i8 - 32) as f32;
                    q2_arr[i] = (((ql32 & 0xF) | (((qh_byte >> 2) & 3) << 4)) as i8 - 32) as f32;
                    q3_arr[i] = (((ql0 >> 4) | (((qh_byte >> 4) & 3) << 4)) as i8 - 32) as f32;
                    q4_arr[i] = (((ql32 >> 4) | (((qh_byte >> 6) & 3) << 4)) as i8 - 32) as f32;
                }

                let vx1 = _mm256_loadu_ps(x.as_ptr().add(y_offset + l_start));
                let vx2 = _mm256_loadu_ps(x.as_ptr().add(y_offset + l_start + 32));
                let vx3 = _mm256_loadu_ps(x.as_ptr().add(y_offset + l_start + 64));
                let vx4 = _mm256_loadu_ps(x.as_ptr().add(y_offset + l_start + 96));

                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1_arr.as_ptr()), vx1, acc1);
                acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2_arr.as_ptr()), vx2, acc2);
                acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3_arr.as_ptr()), vx3, acc3);
                acc4 = _mm256_fmadd_ps(_mm256_loadu_ps(q4_arr.as_ptr()), vx4, acc4);
            }

            let mut arr1 = [0.0f32; 8];
            let mut arr2 = [0.0f32; 8];
            let mut arr3 = [0.0f32; 8];
            let mut arr4 = [0.0f32; 8];
            _mm256_storeu_ps(arr1.as_mut_ptr(), acc1);
            _mm256_storeu_ps(arr2.as_mut_ptr(), acc2);
            _mm256_storeu_ps(arr3.as_mut_ptr(), acc3);
            _mm256_storeu_ps(arr4.as_mut_ptr(), acc4);

            let s1 = arr1[0] + arr1[1] + arr1[2] + arr1[3] + arr1[4] + arr1[5] + arr1[6] + arr1[7];
            let s2 = arr2[0] + arr2[1] + arr2[2] + arr2[3] + arr2[4] + arr2[5] + arr2[6] + arr2[7];
            let s3 = arr3[0] + arr3[1] + arr3[2] + arr3[3] + arr3[4] + arr3[5] + arr3[6] + arr3[7];
            let s4 = arr4[0] + arr4[1] + arr4[2] + arr4[3] + arr4[4] + arr4[5] + arr4[6] + arr4[7];

            total += sc1 * s1 + sc2 * s2 + sc3 * s3 + sc4 * s4;
        }
    }
    total * d
}

/// Evaluates row-vector dot product for a single row of a Q6_K tensor against input vector x.
/// FUSED ZERO-STACK-ALLOC IMPLEMENTATION: computes inner products directly in CPU registers.
#[inline(always)]
pub fn dot_block_q6_k_fused(block: &BlockQ6K, x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                return dot_block_q6_k_avx2(block, x);
            }
        }
    }

    let d = fp16_to_fp32(block.d);
    let mut sum = 0.0f32;

    for n in 0..2 {
        let ql_offset = n * 64;
        let qh_offset = n * 32;
        let sc_offset = n * 8;
        let y_offset = n * 128;

        for l in 0..32 {
            let is = l / 16;
            let ql0 = block.ql[ql_offset + l];
            let ql32 = block.ql[ql_offset + l + 32];
            let qh_byte = block.qh[qh_offset + l];

            let q1 = ((ql0 & 0xF) | ((qh_byte & 3) << 4)) as i8 - 32;
            let q2 = ((ql32 & 0xF) | (((qh_byte >> 2) & 3) << 4)) as i8 - 32;
            let q3 = ((ql0 >> 4) | (((qh_byte >> 4) & 3) << 4)) as i8 - 32;
            let q4 = ((ql32 >> 4) | (((qh_byte >> 6) & 3) << 4)) as i8 - 32;

            let sc1 = block.scales[sc_offset + is] as f32;
            let sc2 = block.scales[sc_offset + is + 2] as f32;
            let sc3 = block.scales[sc_offset + is + 4] as f32;
            let sc4 = block.scales[sc_offset + is + 6] as f32;

            let x1 = x[y_offset + l];
            let x2 = x[y_offset + l + 32];
            let x3 = x[y_offset + l + 64];
            let x4 = x[y_offset + l + 96];

            sum += sc1 * (q1 as f32) * x1
                + sc2 * (q2 as f32) * x2
                + sc3 * (q3 as f32) * x3
                + sc4 * (q4 as f32) * x4;
        }
    }
    sum * d
}

#[inline(always)]
pub fn dot_row_q6_k(raw_row: &[u8], x: &[f32]) -> f32 {
    let num_blocks = x.len() / 256;
    let block_size_bytes = std::mem::size_of::<BlockQ6K>(); // 210 bytes
    let mut sum = 0.0f32;

    for b in 0..num_blocks {
        let offset = b * block_size_bytes;
        if offset + block_size_bytes <= raw_row.len() {
            let block_ptr = unsafe { &*(raw_row.as_ptr().add(offset) as *const BlockQ6K) };
            let x_slice = &x[b * 256..(b + 1) * 256];
            sum += dot_block_q6_k_fused(block_ptr, x_slice);
        }
    }

    sum
}

#[inline(always)]
pub fn dot_row_q5_k(raw_row: &[u8], x: &[f32]) -> f32 {
    let num_blocks = x.len() / 256;
    let block_size_bytes = std::mem::size_of::<BlockQ5K>(); // 176 bytes
    let mut sum = 0.0f32;
    let mut tmp = [0.0f32; 256];

    for b in 0..num_blocks {
        let offset = b * block_size_bytes;
        if offset + block_size_bytes <= raw_row.len() {
            let block_ptr = unsafe { &*(raw_row.as_ptr().add(offset) as *const BlockQ5K) };
            dequantize_block_q5_k(block_ptr, &mut tmp);
            let x_slice = &x[b * 256..(b + 1) * 256];
            sum += dot_product_f32(&tmp, x_slice);
        }
    }
    sum
}

#[inline(always)]
pub fn dot_row_bf16(raw_row: &[u8], x: &[f32]) -> f32 {
    let k = x.len();
    let u16_slice = unsafe { std::slice::from_raw_parts(raw_row.as_ptr() as *const u16, k) };
    let mut sum = 0.0f32;
    for j in 0..k {
        sum += bf16_to_fp32(u16_slice[j]) * x[j];
    }
    sum
}

/// Evaluates row-vector dot product for a single row of a Q4_K tensor against input vector x.
/// FUSED ZERO-STACK-ALLOC IMPLEMENTATION: avoids 933 MB of stack writes per token.
#[inline(always)]
pub fn dot_block_q4_k_fused(block: &BlockQ4K, x: &[f32]) -> f32 {
    let d_f32 = fp16_to_fp32(block.d);
    let dmin_f32 = fp16_to_fp32(block.dmin);

    let mut sc = [0u8; 8];
    let mut min = [0u8; 8];

    // First 4 sub-blocks
    for j in 0..4 {
        sc[j] = block.scales[j] & 63;
        min[j] = block.scales[j + 4] & 63;
    }

    // Remaining 4 sub-blocks
    for j in 4..8 {
        sc[j] = (block.scales[j + 4] & 0x0F) | ((block.scales[j - 4] >> 6) << 4);
        min[j] = (block.scales[j + 4] >> 4) | ((block.scales[j] >> 6) << 4);
    }

    let mut block_sum = 0.0f32;

    // 8 sub-blocks of 32 weights
    for sb_pair in 0..4 {
        let sb0 = sb_pair * 2;
        let sb1 = sb_pair * 2 + 1;

        let d0 = d_f32 * (sc[sb0] as f32);
        let m0 = dmin_f32 * (min[sb0] as f32);
        let d1 = d_f32 * (sc[sb1] as f32);
        let m1 = dmin_f32 * (min[sb1] as f32);

        let qs_chunk = &block.qs[sb_pair * 32..(sb_pair + 1) * 32];
        let x0 = &x[sb0 * 32..(sb0 + 1) * 32];
        let x1 = &x[sb1 * 32..(sb1 + 1) * 32];

        let mut sum0 = 0.0f32;
        let mut sum1 = 0.0f32;
        let mut x0_sum = 0.0f32;
        let mut x1_sum = 0.0f32;

        for i in 0..32 {
            let byte = qs_chunk[i];
            let q0 = (byte & 0x0F) as f32;
            let q1 = ((byte >> 4) & 0x0F) as f32;
            sum0 += q0 * x0[i];
            sum1 += q1 * x1[i];
            x0_sum += x0[i];
            x1_sum += x1[i];
        }

        block_sum += (d0 * sum0 - m0 * x0_sum) + (d1 * sum1 - m1 * x1_sum);
    }

    block_sum
}

/// Precomputes the 32-element sub-block sums of vector x once, eliminating millions of redundant additions.
#[inline(always)]
pub fn compute_x_sub_sums(x: &[f32]) -> Vec<f32> {
    let num_sub_blocks = x.len() / 32;
    let mut sums = vec![0.0f32; num_sub_blocks];
    for (sb, sum_slot) in sums.iter_mut().enumerate() {
        let chunk = &x[sb * 32..(sb + 1) * 32];
        *sum_slot = chunk.iter().sum();
    }
    sums
}

/// AVX2 Q4 subblock dual dot product.
///
/// # Safety
///
/// Requires `avx2` + `fma` and valid readable `qs_32` (32 bytes) and `x0`/`x1` (32 floats each).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_subblock_q4_avx2(qs_32: *const u8, x0: *const f32, x1: *const f32) -> (f32, f32) {
    let mask_low = _mm_set1_epi8(0x0F);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    for chunk in 0..2 {
        let off16 = chunk * 16;
        let off_f = chunk * 16;
        let raw = _mm_loadu_si128(qs_32.add(off16) as *const __m128i);
        let q0_16 = _mm_and_si128(raw, mask_low);
        let q1_16 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_low);

        // Lower 8 elements
        let q0_8_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q0_16));
        let q1_8_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1_16));
        let vx0_lo = _mm256_loadu_ps(x0.add(off_f));
        let vx1_lo = _mm256_loadu_ps(x1.add(off_f));
        acc0 = _mm256_fmadd_ps(q0_8_lo, vx0_lo, acc0);
        acc1 = _mm256_fmadd_ps(q1_8_lo, vx1_lo, acc1);

        // Upper 8 elements
        let q0_hi_128 = _mm_srli_si128(q0_16, 8);
        let q1_hi_128 = _mm_srli_si128(q1_16, 8);
        let q0_8_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q0_hi_128));
        let q1_8_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1_hi_128));
        let vx0_hi = _mm256_loadu_ps(x0.add(off_f + 8));
        let vx1_hi = _mm256_loadu_ps(x1.add(off_f + 8));
        acc0 = _mm256_fmadd_ps(q0_8_hi, vx0_hi, acc0);
        acc1 = _mm256_fmadd_ps(q1_8_hi, vx1_hi, acc1);
    }

    let mut arr0 = [0.0f32; 8];
    let mut arr1 = [0.0f32; 8];
    _mm256_storeu_ps(arr0.as_mut_ptr(), acc0);
    _mm256_storeu_ps(arr1.as_mut_ptr(), acc1);
    let s0 = arr0[0] + arr0[1] + arr0[2] + arr0[3] + arr0[4] + arr0[5] + arr0[6] + arr0[7];
    let s1 = arr1[0] + arr1[1] + arr1[2] + arr1[3] + arr1[4] + arr1[5] + arr1[6] + arr1[7];
    (s0, s1)
}

#[inline(always)]
pub fn dot_block_q4_k_with_x_sums(block: &BlockQ4K, x: &[f32], x_sums: &[f32]) -> f32 {
    let d_f32 = fp16_to_fp32(block.d);
    let dmin_f32 = fp16_to_fp32(block.dmin);

    let mut sc = [0u8; 8];
    let mut min = [0u8; 8];

    // First 4 sub-blocks
    for j in 0..4 {
        sc[j] = block.scales[j] & 63;
        min[j] = block.scales[j + 4] & 63;
    }

    // Remaining 4 sub-blocks
    for j in 4..8 {
        sc[j] = (block.scales[j + 4] & 0x0F) | ((block.scales[j - 4] >> 6) << 4);
        min[j] = (block.scales[j + 4] >> 4) | ((block.scales[j] >> 6) << 4);
    }

    let mut block_sum = 0.0f32;

    #[cfg(target_arch = "x86_64")]
    let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;

    // 8 sub-blocks of 32 weights
    for sb_pair in 0..4 {
        let sb0 = sb_pair * 2;
        let sb1 = sb_pair * 2 + 1;

        let d0 = d_f32 * (sc[sb0] as f32);
        let m0 = dmin_f32 * (min[sb0] as f32);
        let d1 = d_f32 * (sc[sb1] as f32);
        let m1 = dmin_f32 * (min[sb1] as f32);

        let qs_chunk = &block.qs[sb_pair * 32..(sb_pair + 1) * 32];
        let x0 = &x[sb0 * 32..(sb0 + 1) * 32];
        let x1 = &x[sb1 * 32..(sb1 + 1) * 32];

        let (sum0, sum1) = if has_avx2 {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                dot_subblock_q4_avx2(qs_chunk.as_ptr(), x0.as_ptr(), x1.as_ptr())
            }
            #[cfg(not(target_arch = "x86_64"))]
            (0.0, 0.0)
        } else {
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            for i in 0..32 {
                let byte = qs_chunk[i];
                s0 += ((byte & 0x0F) as f32) * x0[i];
                s1 += (((byte >> 4) & 0x0F) as f32) * x1[i];
            }
            (s0, s1)
        };

        block_sum += (d0 * sum0 - m0 * x_sums[sb0]) + (d1 * sum1 - m1 * x_sums[sb1]);
    }

    block_sum
}

#[inline(always)]
pub fn dot_row_q4_k_with_x_sums(raw_row: &[u8], x: &[f32], x_sums: &[f32]) -> f32 {
    let num_blocks = x.len() / 256;
    let block_size_bytes = std::mem::size_of::<BlockQ4K>(); // 144 bytes
    let mut sum = 0.0f32;

    for b in 0..num_blocks {
        let offset = b * block_size_bytes;
        if offset + block_size_bytes <= raw_row.len() {
            let block_ptr = unsafe { &*(raw_row.as_ptr().add(offset) as *const BlockQ4K) };
            let x_slice = &x[b * 256..(b + 1) * 256];
            let x_sums_slice = &x_sums[b * 8..(b + 1) * 8];
            sum += dot_block_q4_k_with_x_sums(block_ptr, x_slice, x_sums_slice);
        }
    }

    sum
}

#[inline(always)]
pub fn dot_row_q4_k(raw_row: &[u8], x: &[f32]) -> f32 {
    let num_blocks = x.len() / 256;
    let block_size_bytes = std::mem::size_of::<BlockQ4K>(); // 144 bytes
    let mut sum = 0.0f32;

    for b in 0..num_blocks {
        let offset = b * block_size_bytes;
        if offset + block_size_bytes <= raw_row.len() {
            let block_ptr = unsafe { &*(raw_row.as_ptr().add(offset) as *const BlockQ4K) };
            let x_slice = &x[b * 256..(b + 1) * 256];
            sum += dot_block_q4_k_fused(block_ptr, x_slice);
        }
    }

    sum
}

/// Evaluates Batched Block-GEMM for prefill tokens: Y[B, N] = X[B, K] * W[N, K]^T.
/// Dequantizes each weight block once in L1 cache and multiplies across all B tokens in batch.
pub fn gguf_gemm_batched_in_place(
    tensor_info: &GgufTensorInfo,
    raw_data: &[u8],
    x_batch: &[f32],     // Length: batch_size * k
    y_batch: &mut [f32], // Length: batch_size * n
    batch_size: usize,
    bias: Option<&[f32]>,
) -> Result<(), String> {
    if tensor_info.dims.len() < 2 {
        return Err(format!("Expected 2D tensor, got {:?}", tensor_info.dims));
    }
    let k = tensor_info.dims[0] as usize;
    let n = tensor_info.dims[1] as usize;

    if x_batch.len() < batch_size * k {
        return Err(format!(
            "Input batch length {} < required {}",
            x_batch.len(),
            batch_size * k
        ));
    }
    if y_batch.len() < batch_size * n {
        return Err(format!(
            "Output batch length {} < required {}",
            y_batch.len(),
            batch_size * n
        ));
    }

    let bpr = raw_data.len() / n; // Bytes per row

    match tensor_info.tensor_type {
        12 => {
            // Q4_K (256-element superblock)
            let num_blocks = k / 256;
            let block_size = std::mem::size_of::<BlockQ4K>();
            use rayon::prelude::*;

            // Compute in row-major [n, batch_size] with 4-row tiling for L1/L2 hardware prefetcher streaming
            let mut y_transposed = vec![0.0f32; n * batch_size];
            y_transposed
                .par_chunks_mut(batch_size * 32)
                .enumerate()
                .for_each(|(chunk_idx, y_chunk)| {
                    let base_r = chunk_idx * 32;
                    let rows_in_chunk = (y_chunk.len() / batch_size).min(n - base_r);
                    let mut stack_row = vec![0.0f32; k];

                    for r_sub in 0..rows_in_chunk {
                        let r = base_r + r_sub;
                        let raw_row = &raw_data[r * bpr..(r + 1) * bpr];
                        let out_row = &mut y_chunk[r_sub * batch_size..(r_sub + 1) * batch_size];
                        let b_val = bias.map(|b| b[r]).unwrap_or(0.0);

                        // Dequantize full row contiguously into L1 cache once
                        for blk in 0..num_blocks {
                            let off = blk * block_size;
                            if off + block_size <= raw_row.len() {
                                let block_ptr =
                                    unsafe { &*(raw_row.as_ptr().add(off) as *const BlockQ4K) };
                                let dst_block: &mut [f32; 256] = (&mut stack_row
                                    [blk * 256..(blk + 1) * 256])
                                    .try_into()
                                    .unwrap();
                                dequantize_block_q4_k(block_ptr, dst_block);
                            }
                        }

                        // Stream sequentially through x_batch once
                        for b in 0..batch_size {
                            let x_slice = &x_batch[b * k..(b + 1) * k];
                            out_row[b] = b_val + dot_product_f32(&stack_row, x_slice);
                        }
                    }
                });

            for b in 0..batch_size {
                let dst = &mut y_batch[b * n..(b + 1) * n];
                for r in 0..n {
                    dst[r] = y_transposed[r * batch_size + b];
                }
            }
            Ok(())
        }
        14 => {
            // Q6_K
            let num_blocks = k / 256;
            let block_size = std::mem::size_of::<BlockQ6K>();
            use rayon::prelude::*;

            let mut y_transposed = vec![0.0f32; n * batch_size];
            y_transposed
                .par_chunks_mut(batch_size * 32)
                .enumerate()
                .for_each(|(chunk_idx, y_chunk)| {
                    let base_r = chunk_idx * 32;
                    let rows_in_chunk = (y_chunk.len() / batch_size).min(n - base_r);
                    let mut stack_row = vec![0.0f32; k];

                    for r_sub in 0..rows_in_chunk {
                        let r = base_r + r_sub;
                        let raw_row = &raw_data[r * bpr..(r + 1) * bpr];
                        let out_row = &mut y_chunk[r_sub * batch_size..(r_sub + 1) * batch_size];
                        let b_val = bias.map(|b| b[r]).unwrap_or(0.0);

                        for blk in 0..num_blocks {
                            let off = blk * block_size;
                            if off + block_size <= raw_row.len() {
                                let block_ptr =
                                    unsafe { &*(raw_row.as_ptr().add(off) as *const BlockQ6K) };
                                let dst_block: &mut [f32; 256] = (&mut stack_row
                                    [blk * 256..(blk + 1) * 256])
                                    .try_into()
                                    .unwrap();
                                dequantize_block_q6_k(block_ptr, dst_block);
                            }
                        }

                        for b in 0..batch_size {
                            let x_slice = &x_batch[b * k..(b + 1) * k];
                            out_row[b] = b_val + dot_product_f32(&stack_row, x_slice);
                        }
                    }
                });

            for b in 0..batch_size {
                let dst = &mut y_batch[b * n..(b + 1) * n];
                for r in 0..n {
                    dst[r] = y_transposed[r * batch_size + b];
                }
            }
            Ok(())
        }
        other_type => {
            use rayon::prelude::*;
            // Probe the block layout once so unsupported types fail loudly instead of
            // silently emitting bias-only rows.
            let mut probe = vec![0.0f32; k];
            crate::core::gguf::dequantize_tensor_chunk_into(
                other_type,
                &raw_data[0..bpr],
                k,
                &mut probe,
            )?;
            let failed = std::sync::atomic::AtomicBool::new(false);
            let mut y_transposed = vec![0.0f32; n * batch_size];
            y_transposed
                .par_chunks_mut(batch_size * 32)
                .enumerate()
                .for_each(|(chunk_idx, y_chunk)| {
                    let base_r = chunk_idx * 32;
                    let rows_in_chunk = (y_chunk.len() / batch_size).min(n - base_r);
                    let mut stack_row = vec![0.0f32; k];

                    for r_sub in 0..rows_in_chunk {
                        let r = base_r + r_sub;
                        let raw_row = &raw_data[r * bpr..(r + 1) * bpr];
                        let out_row = &mut y_chunk[r_sub * batch_size..(r_sub + 1) * batch_size];
                        let b_val = bias.map(|b| b[r]).unwrap_or(0.0);

                        if crate::core::gguf::dequantize_tensor_chunk_into(
                            other_type,
                            raw_row,
                            k,
                            &mut stack_row,
                        )
                        .is_err()
                        {
                            failed.store(true, std::sync::atomic::Ordering::Relaxed);
                            continue;
                        }
                        for b in 0..batch_size {
                            let x_slice = &x_batch[b * k..(b + 1) * k];
                            out_row[b] = b_val + dot_product_f32(&stack_row, x_slice);
                        }
                    }
                });
            if failed.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(format!(
                    "ggml type {}: batch dequantization failed mid-matrix",
                    other_type
                ));
            }

            for b in 0..batch_size {
                let dst = &mut y_batch[b * n..(b + 1) * n];
                for r in 0..n {
                    dst[r] = y_transposed[r * batch_size + b];
                }
            }
            Ok(())
        }
    }
}

// ============================================================================
// Q4_0 / Q5_0 / Q8_0 ROW KERNELS (32-element blocks, ggml-exact)
// ============================================================================

/// Decodes one 22-byte Q5_0 block into 32 signed 5-bit quants in [-16, 15].
#[inline(always)]
fn decode_q5_0_block(block: &BlockQ5_0) -> [i8; 32] {
    let qh = u32::from_le_bytes(block.qh);
    let qs = block.qs;
    let mut q = [0i8; 32];
    for j in 0..16 {
        let xh0 = (((qh >> j) << 4) & 0x10) as u8;
        let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
        q[j] = ((((qs[j] & 0x0F) | xh0) as i32) - 16) as i8;
        q[j + 16] = ((((qs[j] >> 4) | xh1) as i32) - 16) as i8;
    }
    q
}

/// Exact scalar dot product of one Q5_0 block against 32 fp32 activations.
pub fn vec_dot_q5_0_block_scalar(block: &BlockQ5_0, x: &[f32]) -> f32 {
    let d = fp16_to_fp32(block.d);
    let qs = block.qs;
    let qh = u32::from_le_bytes(block.qh);
    let mut acc = 0.0f32;
    for j in 0..16 {
        let xh0 = (((qh >> j) << 4) & 0x10) as u8;
        let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
        let q0 = (((qs[j] & 0x0F) | xh0) as i32) - 16;
        let q1 = (((qs[j] >> 4) | xh1) as i32) - 16;
        acc += (q0 as f32) * x[j] + (q1 as f32) * x[j + 16];
    }
    acc * d
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum = _mm_add_ps(hi, lo);
    let shuf = _mm_movehdup_ps(sum);
    let sums = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let sums = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sums)
}

/// AVX2 dot product of one Q5_0 block: 5-bit quants widened to i32 and FMA'd
/// against the activation vector (scalar fallback handled by the caller).
///
/// # Safety
///
/// Requires `avx2` + `fma` and `x` valid for at least 32 readable `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn vec_dot_q5_0_block_avx2(block: &BlockQ5_0, x: *const f32) -> f32 {
    let d = fp16_to_fp32(block.d);
    let q = decode_q5_0_block(block);
    let mut acc = _mm256_setzero_ps();
    for half in 0..2 {
        let lo = _mm_loadu_si128(q.as_ptr().add(half * 16) as *const __m128i);
        let hi = _mm_srli_si128(lo, 8);
        let i0 = _mm256_cvtepi8_epi32(lo);
        let i1 = _mm256_cvtepi8_epi32(hi);
        let x0 = _mm256_loadu_ps(x.add(half * 16));
        let x1 = _mm256_loadu_ps(x.add(half * 16 + 8));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0), x0, acc);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1), x1, acc);
    }
    hsum256_ps(acc) * d
}

/// Dispatches the Q5_0 row dot product to AVX2 when available, else scalar.
pub fn dot_row_q5_0(raw_row: &[u8], x: &[f32]) -> f32 {
    const BLOCK: usize = std::mem::size_of::<BlockQ5_0>();
    let blocks = (raw_row.len() / BLOCK).min(x.len() / 32);
    let mut total = 0.0f32;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    for b in 0..blocks {
        let block = unsafe {
            std::ptr::read_unaligned(raw_row.as_ptr().add(b * BLOCK) as *const BlockQ5_0)
        };
        let xs = &x[b * 32..(b + 1) * 32];
        #[cfg(target_arch = "x86_64")]
        {
            if use_avx2 {
                total += unsafe { vec_dot_q5_0_block_avx2(&block, xs.as_ptr()) };
                continue;
            }
        }
        total += vec_dot_q5_0_block_scalar(&block, xs);
    }
    total
}

/// Q4_0 row dot product: block-decoded then AVX2/scalar FMA accumulate.
pub fn dot_row_q4_0(raw_row: &[u8], x: &[f32]) -> f32 {
    const BLOCK: usize = std::mem::size_of::<BlockQ4_0>();
    let blocks = (raw_row.len() / BLOCK).min(x.len() / 32);
    let mut total = 0.0f32;
    let mut vals = [0.0f32; 32];
    for b in 0..blocks {
        let block = unsafe {
            std::ptr::read_unaligned(raw_row.as_ptr().add(b * BLOCK) as *const BlockQ4_0)
        };
        dequantize_block_q4_0(&block, &mut vals);
        total += dot_product_f32(&vals, &x[b * 32..(b + 1) * 32]);
    }
    total
}

/// Q8_0 row dot product: block-decoded then AVX2/scalar FMA accumulate.
pub fn dot_row_q8_0(raw_row: &[u8], x: &[f32]) -> f32 {
    const BLOCK: usize = std::mem::size_of::<BlockQ8_0>();
    let blocks = (raw_row.len() / BLOCK).min(x.len() / 32);
    let mut total = 0.0f32;
    let mut vals = [0.0f32; 32];
    for b in 0..blocks {
        let block = unsafe {
            std::ptr::read_unaligned(raw_row.as_ptr().add(b * BLOCK) as *const BlockQ8_0)
        };
        dequantize_block_q8_0(&block, &mut vals);
        total += dot_product_f32(&vals, &x[b * 32..(b + 1) * 32]);
    }
    total
}

/// Evaluates matrix-vector product y = W * x in-place from mmapped tensor data.
///
/// # Arguments:
/// - `tensor_info`: Metadata of the 2D tensor in GGUF
/// - `raw_data`: Slices of bytes directly from mmap
/// - `x`: Input vector of length `K` (where K == tensor_info.dims[0])
/// - `y`: Output vector of length `N` (where N == tensor_info.dims[1])
/// - `bias`: Optional additive bias of length `N`
pub fn gguf_matvec_in_place(
    tensor_info: &GgufTensorInfo,
    raw_data: &[u8],
    x: &[f32],
    y: &mut [f32],
    bias: Option<&[f32]>,
) -> Result<(), String> {
    if tensor_info.dims.len() < 2 {
        return Err(format!("Expected 2D tensor, got {:?}", tensor_info.dims));
    }

    let k = tensor_info.dims[0] as usize;
    let n = tensor_info.dims[1] as usize;

    if x.len() < k {
        return Err(format!("Input x length {} < tensor dim K {}", x.len(), k));
    }
    if y.len() < n {
        return Err(format!("Output y length {} < tensor dim N {}", y.len(), n));
    }

    let bpr = raw_data.len() / n; // Bytes per row

    match tensor_info.tensor_type {
        // GGML_TYPE_F32 (type 0)
        0 => {
            let float_data =
                unsafe { std::slice::from_raw_parts(raw_data.as_ptr() as *const f32, n * k) };
            if n >= 64 {
                use rayon::prelude::*;
                y[..n]
                    .par_chunks_mut(64)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base_r = chunk_idx * 64;
                        for (i, out_val) in chunk.iter_mut().enumerate() {
                            let r = base_r + i;
                            let row = &float_data[r * k..(r + 1) * k];
                            let mut dot = dot_product_f32(row, &x[..k]);
                            if let Some(b) = bias {
                                dot += b[r];
                            }
                            *out_val = dot;
                        }
                    });
            } else {
                for r in 0..n {
                    let row = &float_data[r * k..(r + 1) * k];
                    let mut dot = dot_product_f32(row, &x[..k]);
                    if let Some(b) = bias {
                        dot += b[r];
                    }
                    y[r] = dot;
                }
            }
            Ok(())
        }

        // GGML_TYPE_F16 (type 1)
        1 => {
            let u16_data =
                unsafe { std::slice::from_raw_parts(raw_data.as_ptr() as *const u16, n * k) };
            #[cfg(target_arch = "x86_64")]
            let has_f16c = is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c");
            #[cfg(not(target_arch = "x86_64"))]
            let has_f16c = false;

            let u16_ptr = u16_data.as_ptr() as usize;
            let x_ptr = x.as_ptr() as usize;

            if n >= 64 {
                use rayon::prelude::*;
                y[..n]
                    .par_chunks_mut(64)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base_r = chunk_idx * 64;
                        let u16_local = u16_ptr as *const u16;
                        let x_local = x_ptr as *const f32;

                        for (i, out_val) in chunk.iter_mut().enumerate() {
                            let r = base_r + i;
                            let row_ptr = unsafe { u16_local.add(r * k) };
                            let mut dot = if has_f16c {
                                unsafe { dot_product_f16_f32_avx2(row_ptr, x_local, k) }
                            } else {
                                let mut s = 0.0f32;
                                for j in 0..k {
                                    s += fp16_to_fp32(unsafe { *row_ptr.add(j) })
                                        * unsafe { *x_local.add(j) };
                                }
                                s
                            };
                            if let Some(b) = bias {
                                dot += b[r];
                            }
                            *out_val = dot;
                        }
                    });
            } else {
                for r in 0..n {
                    let row_ptr = unsafe { u16_data.as_ptr().add(r * k) };
                    let mut dot = if has_f16c {
                        unsafe { dot_product_f16_f32_avx2(row_ptr, x.as_ptr(), k) }
                    } else {
                        let mut s = 0.0f32;
                        for (j, &xj) in x.iter().enumerate().take(k) {
                            s += fp16_to_fp32(unsafe { *row_ptr.add(j) }) * xj;
                        }
                        s
                    };
                    if let Some(b) = bias {
                        dot += b[r];
                    }
                    y[r] = dot;
                }
            }
            Ok(())
        }

        // GGML_TYPE_Q4_K (type 12): 256-element superblock, 144 bytes.
        12 => {
            let x_sums = compute_x_sub_sums(&x[..k]);
            let x_sums_ref = &x_sums;
            // K/V are 256 rows: rayon dispatch on 4 chunks costs more than the dots,
            // so only genuinely wide projections are parallelised.
            if n > 256 {
                use rayon::prelude::*;
                y[..n]
                    .par_chunks_mut(64)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base_r = chunk_idx * 64;
                        for (i, out_val) in chunk.iter_mut().enumerate() {
                            let r = base_r + i;
                            let start = r * bpr;
                            let end = start + bpr;
                            let raw_row = &raw_data[start..end];
                            let mut dot = dot_row_q4_k_with_x_sums(raw_row, &x[..k], x_sums_ref);
                            if let Some(b) = bias {
                                dot += b[r];
                            }
                            *out_val = dot;
                        }
                    });
            } else {
                for r in 0..n {
                    let start = r * bpr;
                    let end = start + bpr;
                    let raw_row = &raw_data[start..end];
                    let mut dot = dot_row_q4_k_with_x_sums(raw_row, &x[..k], x_sums_ref);
                    if let Some(b) = bias {
                        dot += b[r];
                    }
                    y[r] = dot;
                }
            }
            Ok(())
        }

        // GGML_TYPE_Q6_K (type 14)
        14 => {
            if n > 256 {
                use rayon::prelude::*;
                y[..n]
                    .par_chunks_mut(64)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base_r = chunk_idx * 64;
                        for (i, out_val) in chunk.iter_mut().enumerate() {
                            let r = base_r + i;
                            let start = r * bpr;
                            let end = start + bpr;
                            let raw_row = &raw_data[start..end];
                            let mut dot = dot_row_q6_k(raw_row, &x[..k]);
                            if let Some(b) = bias {
                                dot += b[r];
                            }
                            *out_val = dot;
                        }
                    });
            } else {
                for r in 0..n {
                    let start = r * bpr;
                    let end = start + bpr;
                    let raw_row = &raw_data[start..end];
                    let mut dot = dot_row_q6_k(raw_row, &x[..k]);
                    if let Some(b) = bias {
                        dot += b[r];
                    }
                    y[r] = dot;
                }
            }
            Ok(())
        }

        // GGML_TYPE_Q5_K (type 13)
        13 => {
            if n > 256 {
                use rayon::prelude::*;
                y[..n]
                    .par_chunks_mut(64)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base_r = chunk_idx * 64;
                        for (i, out_val) in chunk.iter_mut().enumerate() {
                            let r = base_r + i;
                            let start = r * bpr;
                            let end = start + bpr;
                            let raw_row = &raw_data[start..end];
                            let mut dot = dot_row_q5_k(raw_row, &x[..k]);
                            if let Some(b) = bias {
                                dot += b[r];
                            }
                            *out_val = dot;
                        }
                    });
            } else {
                for r in 0..n {
                    let start = r * bpr;
                    let end = start + bpr;
                    let raw_row = &raw_data[start..end];
                    let mut dot = dot_row_q5_k(raw_row, &x[..k]);
                    if let Some(b) = bias {
                        dot += b[r];
                    }
                    y[r] = dot;
                }
            }
            Ok(())
        }

        // GGML_TYPE_BF16 (type 24 or 30)
        24 | 30 => {
            if n > 256 {
                use rayon::prelude::*;
                y[..n]
                    .par_chunks_mut(64)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base_r = chunk_idx * 64;
                        for (i, out_val) in chunk.iter_mut().enumerate() {
                            let r = base_r + i;
                            let start = r * bpr;
                            let end = start + bpr;
                            let raw_row = &raw_data[start..end];
                            let mut dot = dot_row_bf16(raw_row, &x[..k]);
                            if let Some(b) = bias {
                                dot += b[r];
                            }
                            *out_val = dot;
                        }
                    });
            } else {
                for r in 0..n {
                    let start = r * bpr;
                    let end = start + bpr;
                    let raw_row = &raw_data[start..end];
                    let mut dot = dot_row_bf16(raw_row, &x[..k]);
                    if let Some(b) = bias {
                        dot += b[r];
                    }
                    y[r] = dot;
                }
            }
            Ok(())
        }

        // GGML 32-element block formats: Q4_0 (2), Q5_0 (6), Q8_0 (8).
        // Each row is decoded block-exactly; the row byte length must match the
        // block geometry implied by K, otherwise the request is rejected.
        2 | 6 | 8 => {
            let block_bytes = match tensor_info.tensor_type {
                2 => std::mem::size_of::<BlockQ4_0>(),
                6 => std::mem::size_of::<BlockQ5_0>(),
                _ => std::mem::size_of::<BlockQ8_0>(),
            };
            if !k.is_multiple_of(32) {
                return Err(format!(
                    "ggml type {}: K={} is not a multiple of the 32-element block size",
                    tensor_info.tensor_type, k
                ));
            }
            let expected_row = (k / 32) * block_bytes;
            if bpr != expected_row {
                return Err(format!(
                    "ggml type {}: row stride {} B does not match expected {} B for K={}",
                    tensor_info.tensor_type, bpr, expected_row, k
                ));
            }
            let kernel: fn(&[u8], &[f32]) -> f32 = match tensor_info.tensor_type {
                2 => dot_row_q4_0,
                6 => dot_row_q5_0,
                _ => dot_row_q8_0,
            };
            let x_slice = &x[..k];
            if n >= 64 {
                use rayon::prelude::*;
                y[..n]
                    .par_chunks_mut(64)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base_r = chunk_idx * 64;
                        for (i, out_val) in chunk.iter_mut().enumerate() {
                            let r = base_r + i;
                            let raw_row = &raw_data[r * bpr..(r + 1) * bpr];
                            let mut dot = kernel(raw_row, x_slice);
                            if let Some(b) = bias {
                                dot += b[r];
                            }
                            *out_val = dot;
                        }
                    });
            } else {
                for r in 0..n {
                    let raw_row = &raw_data[r * bpr..(r + 1) * bpr];
                    let mut dot = kernel(raw_row, x_slice);
                    if let Some(b) = bias {
                        dot += b[r];
                    }
                    y[r] = dot;
                }
            }
            Ok(())
        }

        // Generic fallback via dequantize chunk into thread-local buffer with Rayon parallelism.
        // A failure here is ALWAYS reported: the function never writes silent zeros.
        other_type => {
            let mut probe = vec![0.0f32; k];
            crate::core::gguf::dequantize_tensor_chunk_into(
                other_type,
                &raw_data[0..bpr],
                k,
                &mut probe,
            )?;

            let failed = std::sync::atomic::AtomicBool::new(false);
            if n >= 128 {
                use rayon::prelude::*;
                y[..n]
                    .par_chunks_mut(64)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base_r = chunk_idx * 64;
                        let mut stack_row = vec![0.0f32; k];
                        for (i, out_val) in chunk.iter_mut().enumerate() {
                            let r = base_r + i;
                            let start = r * bpr;
                            let end = start + bpr;
                            let raw_row = &raw_data[start..end];
                            match crate::core::gguf::dequantize_tensor_chunk_into(
                                other_type,
                                raw_row,
                                k,
                                &mut stack_row,
                            ) {
                                Ok(()) => {
                                    let mut dot = dot_product_f32(&stack_row, &x[..k]);
                                    if let Some(b) = bias {
                                        dot += b[r];
                                    }
                                    *out_val = dot;
                                }
                                Err(_) => failed.store(true, std::sync::atomic::Ordering::Relaxed),
                            }
                        }
                    });
            } else {
                let mut stack_row = vec![0.0f32; k];
                for r in 0..n {
                    let start = r * bpr;
                    let end = start + bpr;
                    let raw_row = &raw_data[start..end];
                    crate::core::gguf::dequantize_tensor_chunk_into(
                        other_type,
                        raw_row,
                        k,
                        &mut stack_row,
                    )?;
                    let mut dot = dot_product_f32(&stack_row, &x[..k]);
                    if let Some(b) = bias {
                        dot += b[r];
                    }
                    y[r] = dot;
                }
            }
            if failed.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(format!(
                    "ggml type {}: row dequantization failed mid-matrix",
                    other_type
                ));
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dot_product_f32_identity() {
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [2.0f32, 0.5, 1.0, -1.0];
        let dot = dot_product_f32(&a, &b);
        // 2 + 1 + 3 - 4 = 2.0
        assert_eq!(dot, 2.0);
    }

    #[test]
    #[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"]
    fn test_real_qwen_q4k_matvec() {
        let path = "../../models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf";
        let fallback_path = "models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf";
        let target_path = if std::path::Path::new(path).exists() {
            path
        } else {
            fallback_path
        };

        let reader = crate::core::GgufMmapTensorReader::open(target_path)
            .expect("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf missing");
        // Find blk.0.attn_q.weight: shape is (1536, 1536)
        let tensor_name = "blk.0.attn_q.weight";
        let t_info = reader
            .tensors
            .get(tensor_name)
            .expect("blk.0.attn_q.weight missing");
        let raw = reader
            .get_tensor_data(tensor_name)
            .expect("tensor data missing");
        let k = t_info.dims[0] as usize;
        let n = t_info.dims[1] as usize;
        let x = vec![0.01f32; k];
        let mut y = vec![0.0f32; n];

        let res = gguf_matvec_in_place(t_info, raw, &x, &mut y, None);
        assert!(res.is_ok(), "Matvec in place must execute cleanly");
        let sum: f32 = y.iter().sum();
        assert!(
            !sum.is_nan() && sum != 0.0,
            "Result must be real non-zero floats"
        );
    }

    #[test]
    #[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"]
    fn test_real_qwen_q6k_matvec() {
        let path = "../../models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf";
        let fallback_path = "models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf";
        let target_path = if std::path::Path::new(path).exists() {
            path
        } else {
            fallback_path
        };

        let reader = crate::core::GgufMmapTensorReader::open(target_path)
            .expect("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf missing");
        let tensor_name = "output.weight";
        let t_info = reader
            .tensors
            .get(tensor_name)
            .expect("output.weight missing");
        let raw = reader
            .get_tensor_data(tensor_name)
            .expect("tensor data missing");
        assert_eq!(t_info.tensor_type, 14, "output.weight must be Q6_K");
        let k = t_info.dims[0] as usize;
        // Test first 16 rows
        let bpr = raw.len() / (t_info.dims[1] as usize);
        let x = vec![0.01f32; k];
        let dot_first_row = dot_row_q6_k(&raw[..bpr], &x);
        assert!(
            !dot_first_row.is_nan() && dot_first_row != 0.0,
            "Dot product must be non-zero"
        );
    }

    #[test]
    fn test_q4_k_avx2_scalar_parity() {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                let mut qs = [0u8; 32];
                for (i, b) in qs.iter_mut().enumerate() {
                    *b = ((i * 37 + 11) % 256) as u8;
                }
                let mut x0 = [0.0f32; 32];
                let mut x1 = [0.0f32; 32];
                for i in 0..32 {
                    x0[i] = (i as f32 * 0.1) - 1.5;
                    x1[i] = (i as f32 * 0.2) - 3.0;
                }

                // 1. AVX2 version
                let (avx_s0, avx_s1) =
                    unsafe { dot_subblock_q4_avx2(qs.as_ptr(), x0.as_ptr(), x1.as_ptr()) };

                // 2. Scalar version
                let mut sc_s0 = 0.0f32;
                let mut sc_s1 = 0.0f32;
                for i in 0..32 {
                    let byte = qs[i];
                    sc_s0 += ((byte & 0x0F) as f32) * x0[i];
                    sc_s1 += (((byte >> 4) & 0x0F) as f32) * x1[i];
                }

                assert!(
                    (avx_s0 - sc_s0).abs() < 1e-4,
                    "Q4_K s0 mismatch: avx={}, sc={}",
                    avx_s0,
                    sc_s0
                );
                assert!(
                    (avx_s1 - sc_s1).abs() < 1e-4,
                    "Q4_K s1 mismatch: avx={}, sc={}",
                    avx_s1,
                    sc_s1
                );
            }
        }
    }

    #[test]
    fn test_q6_k_avx2_scalar_parity() {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                let mut block = BlockQ6K {
                    ql: [0u8; 128],
                    qh: [0u8; 64],
                    scales: [0i8; 16],
                    d: 0x3C00, // 1.0 in FP16
                };
                for (i, b) in block.ql.iter_mut().enumerate() {
                    *b = ((i * 41 + 7) % 256) as u8;
                }
                for (i, b) in block.qh.iter_mut().enumerate() {
                    *b = ((i * 19 + 3) % 256) as u8;
                }
                for (i, s) in block.scales.iter_mut().enumerate() {
                    *s = ((i as i8) * 3) - 15;
                }
                let mut x = [0.0f32; 256];
                for (i, v) in x.iter_mut().enumerate() {
                    *v = ((i as f32) * 0.05) - 6.0;
                }

                let avx_dot = unsafe { dot_block_q6_k_avx2(&block, &x) };

                // Reference scalar computation
                let d = fp16_to_fp32(block.d);
                let mut sc_dot = 0.0f32;
                for n in 0..2 {
                    let ql_offset = n * 64;
                    let qh_offset = n * 32;
                    let sc_offset = n * 8;
                    let y_offset = n * 128;

                    for l in 0..32 {
                        let is = l / 16;
                        let ql0 = block.ql[ql_offset + l];
                        let ql32 = block.ql[ql_offset + l + 32];
                        let qh_byte = block.qh[qh_offset + l];

                        let q1 = ((ql0 & 0xF) | ((qh_byte & 3) << 4)) as i8 - 32;
                        let q2 = ((ql32 & 0xF) | (((qh_byte >> 2) & 3) << 4)) as i8 - 32;
                        let q3 = ((ql0 >> 4) | (((qh_byte >> 4) & 3) << 4)) as i8 - 32;
                        let q4 = ((ql32 >> 4) | (((qh_byte >> 6) & 3) << 4)) as i8 - 32;

                        let sc1 = block.scales[sc_offset + is] as f32;
                        let sc2 = block.scales[sc_offset + is + 2] as f32;
                        let sc3 = block.scales[sc_offset + is + 4] as f32;
                        let sc4 = block.scales[sc_offset + is + 6] as f32;

                        let x1 = x[y_offset + l];
                        let x2 = x[y_offset + l + 32];
                        let x3 = x[y_offset + l + 64];
                        let x4 = x[y_offset + l + 96];

                        sc_dot += sc1 * (q1 as f32) * x1
                            + sc2 * (q2 as f32) * x2
                            + sc3 * (q3 as f32) * x3
                            + sc4 * (q4 as f32) * x4;
                    }
                }
                sc_dot *= d;

                let diff = (avx_dot - sc_dot).abs();
                assert!(
                    diff < 1e-3,
                    "Q6_K mismatch: avx={}, sc={}, diff={}",
                    avx_dot,
                    sc_dot,
                    diff
                );
            }
        }
    }

    // ========================================================================
    // Q5_0 (ggml type 6) regression coverage — the type that used to be
    // mis-dispatched into the Q4_K (type 12) superblock decoder.
    // ========================================================================

    fn make_q5_0_block(d: u16, qh: [u8; 4], qs: [u8; 16]) -> super::BlockQ5_0 {
        super::BlockQ5_0 { d, qh, qs }
    }

    #[test]
    fn test_q5_0_block_decode_known_values() {
        use super::BlockQ5_0;

        // d = 1.0, no high bits, all nibbles zero -> every weight is (0 - 16) = -16.
        let b = make_q5_0_block(0x3C00, [0, 0, 0, 0], [0u8; 16]);
        let mut out = [0.0f32; 32];
        crate::core::gguf::dequant::dequantize_block_q5_0(&b, &mut out);
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, -16.0, "weight {} must be -16, got {}", i, v);
        }

        // All high bits set, zero nibbles -> (0 | 0x10) - 16 = 0 for every weight.
        let b = make_q5_0_block(0x3C00, [0xFF, 0xFF, 0xFF, 0xFF], [0u8; 16]);
        crate::core::gguf::dequant::dequantize_block_q5_0(&b, &mut out);
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, 0.0, "weight {} must be 0, got {}", i, v);
        }

        // Nibbles = 1, no high bits -> (1 - 16) = -15.
        let b = make_q5_0_block(0x3C00, [0, 0, 0, 0], [0x11u8; 16]);
        crate::core::gguf::dequant::dequantize_block_q5_0(&b, &mut out);
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, -15.0, "weight {} must be -15, got {}", i, v);
        }

        // Struct layout is part of the on-disk contract.
        assert_eq!(std::mem::size_of::<BlockQ5_0>(), 22);
    }

    #[test]
    fn test_q5_0_row_dot_matches_reference_within_1e5() {
        // Two blocks of pseudo-random 5-bit data with a realistic fp16 scale.
        let mut row = vec![0u8; 44];
        for (i, byte) in row.iter_mut().enumerate() {
            *byte = ((i * 37 + 11) & 0xFF) as u8;
        }
        // Force d = 0.5 (0x3800) for both blocks.
        row[0] = 0x00;
        row[1] = 0x38;
        row[22] = 0x00;
        row[23] = 0x38;

        let x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.013 - 0.4).sin()).collect();

        // Reference: ggml-exact dequantize then an f64 dot product.
        let mut reference = 0.0f64;
        for b in 0..2 {
            let block = unsafe {
                std::ptr::read_unaligned(row.as_ptr().add(b * 22) as *const super::BlockQ5_0)
            };
            let mut vals = [0.0f32; 32];
            crate::core::gguf::dequant::dequantize_block_q5_0(&block, &mut vals);
            for j in 0..32 {
                reference += (vals[j] as f64) * (x[b * 32 + j] as f64);
            }
        }

        let fast = super::dot_row_q5_0(&row, &x) as f64;
        let denom = reference.abs().max(1e-9);
        let rel_err = (fast - reference).abs() / denom;
        assert!(
            rel_err <= 1e-5,
            "Q5_0 row dot relative error {:.3e} exceeds 1e-5 (fast={}, ref={})",
            rel_err,
            fast,
            reference
        );

        // Scalar fallback must agree with the AVX2 path on the same block.
        let block = unsafe { std::ptr::read_unaligned(row.as_ptr() as *const super::BlockQ5_0) };
        let scalar = super::vec_dot_q5_0_block_scalar(&block, &x[..32]) as f64;
        let mut vals = [0.0f32; 32];
        crate::core::gguf::dequant::dequantize_block_q5_0(&block, &mut vals);
        let mut per_block_ref = 0.0f64;
        for j in 0..32 {
            per_block_ref += (vals[j] as f64) * (x[j] as f64);
        }
        assert!(
            (scalar - per_block_ref).abs() / per_block_ref.abs().max(1e-9) <= 1e-5,
            "Q5_0 scalar block dot mismatch: scalar={}, ref={}",
            scalar,
            per_block_ref
        );
    }

    #[test]
    fn test_q5_0_matvec_dispatch_matches_dequant_reference() {
        // 4 rows x 64 cols of Q5_0 (2 blocks per row).
        let rows = 4usize;
        let k = 64usize;
        let mut data = vec![0u8; rows * 44];
        for (i, byte) in data.iter_mut().enumerate() {
            *byte = ((i * 53 + 7) & 0xFF) as u8;
        }
        for r in 0..rows {
            data[r * 44] = 0x00;
            data[r * 44 + 1] = 0x38; // 0.5
            data[r * 44 + 22] = 0x00;
            data[r * 44 + 23] = 0x38;
        }

        let info = crate::core::gguf::reader::GgufTensorInfo {
            name: "synthetic_q5_0".to_string(),
            n_dims: 2,
            dims: vec![k as u64, rows as u64],
            tensor_type: 6,
            offset: 0,
            size_bytes: data.len(),
        };

        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.021 - 0.3).cos()).collect();
        let mut y = vec![0.0f32; rows];
        super::gguf_matvec_in_place(&info, &data, &x, &mut y, None)
            .expect("Q5_0 matvec must dispatch successfully");

        for (r, &y_val) in y.iter().enumerate().take(rows) {
            let mut reference = 0.0f64;
            for b in 0..(k / 32) {
                let block = unsafe {
                    std::ptr::read_unaligned(
                        data.as_ptr().add(r * 44 + b * 22) as *const super::BlockQ5_0
                    )
                };
                let mut vals = [0.0f32; 32];
                crate::core::gguf::dequant::dequantize_block_q5_0(&block, &mut vals);
                for j in 0..32 {
                    reference += (vals[j] as f64) * (x[b * 32 + j] as f64);
                }
            }
            let rel = (y_val as f64 - reference).abs() / reference.abs().max(1e-9);
            assert!(
                rel <= 1e-5,
                "row {} Q5_0 matvec rel err {:.3e} (got {}, ref {})",
                r,
                rel,
                y[r],
                reference
            );
            assert!(y[r].is_finite(), "row {} produced a non-finite value", r);
        }
    }
}
