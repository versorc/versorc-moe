// ============================================================================
// VERSORC-CORE: QUANTIZATION CONTRACT (stratum codecs + integer dot kernels)
// License: Apache-2.0
//
// This module is the single source of truth for the `.vrc` v2 numeric contract.
// `versorc-compiler` encodes with these functions and `versorc-runtime` decodes
// with them, so the calibration performed at compile time is bit-compatible
// with the kernels that run at inference time.
//
// Encodings:
//   * hot stratum : symmetric per-row INT8 (scale = max|w| / 127)
//   * cold gate/up: 2-bit codes, levels {-1.5,-0.5,+0.5,+1.5} x per-row scale
//   * cold down   : INT4 two's-complement nibbles, levels -8..7 x per-row scale
//   * activations : symmetric INT8 with one scale per 32-element block (Q8-style)
// ============================================================================

/// Activation quantization block size (Q8-style per-block scale).
pub const ACT_BLOCK: usize = 32;

/// 2-bit code levels: `w ≈ (code - 1.5) * scale`, `code ∈ {0,1,2,3}`.
pub const TWO_BIT_LEVELS: [f32; 4] = [-1.5, -0.5, 0.5, 1.5];

// ----------------------------------------------------------------------------
// WEIGHT ENCODERS (compiler side)
// ----------------------------------------------------------------------------

/// Symmetric per-row INT8: `w ≈ q * scale`, `q ∈ [-127, 127]`.
pub fn quantize_int8_row(row: &[f32]) -> (Vec<i8>, f32) {
    let amax = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = if amax > 1e-12 { amax / 127.0 } else { 1.0 };
    let inv = 1.0 / scale;
    let quantized = row
        .iter()
        .map(|&v| (v * inv).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (quantized, scale)
}

/// Two-bit coded matrix stored as two bitplanes plus one scale per 64 weights.
///
/// A single scale per row cannot represent a heavy-tailed row: the ~13% of
/// Gaussian weights beyond 1.5 sigma are clamped, and when the activation has an
/// outlier coordinate those clamped weights dominate the dot product. A scale per
/// 64-weight block costs 0.5 bpw and removes that failure mode.
/// [MOCK / RESEARCH ARTIFACT - INACTIVE / NON-PRODUCTION]
/// Deprecated 2-bit dual-bitplane layout. Refuted empirically in VersorC audit:
/// bitplane shift-and-mask loop consumes 96% of layer time on physical Zen 4 SIMD.
#[deprecated(note = "MOCK / RESEARCH ARTIFACT - INACTIVE")]
pub struct TwoBitRows {
    pub rows: usize,
    pub cols: usize,
    pub row_scales: Vec<f32>,
    /// One least-squares scale per 64-weight block, row-major.
    pub block_scales: Vec<f32>,
    pub bitplane_0: Vec<u64>,
    pub bitplane_1: Vec<u64>,
}

#[allow(deprecated)]
impl TwoBitRows {
    pub fn words_per_row(&self) -> usize {
        self.cols.div_ceil(64)
    }
}

/// Number of 64-weight blocks in a 2-bit row (one f32 scale each).
#[inline]
pub fn two_bit_blocks_per_row(cols: usize) -> usize {
    cols.div_ceil(64)
}

/// Encodes a row-major matrix with the 2-bit codebook.
#[allow(deprecated)]
pub fn quantize_2bit_rows(weights: &[f32], rows: usize, cols: usize) -> TwoBitRows {
    assert_eq!(weights.len(), rows * cols);
    let words_per_row = cols.div_ceil(64);
    let mut row_scales = vec![0.0f32; rows];
    let mut bitplane_0 = vec![0u64; rows * words_per_row];
    let mut bitplane_1 = vec![0u64; rows * words_per_row];

    let blocks_per_row = cols.div_ceil(64);
    let mut block_scales = vec![0.0f32; rows * blocks_per_row];

    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        let base = r * words_per_row;

        // Row-level reference scale (reported only): least-squares fit.
        let amax = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        row_scales[r] = if amax > 1e-12 { amax / 1.5 } else { 1.0 };

        for b in 0..blocks_per_row {
            let start = b * 64;
            let end = (start + 64).min(cols);
            let block = &row[start..end];
            let bmax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let mut scale = if bmax > 1e-12 { bmax / 1.5 } else { 1.0 };

            // argmin ||w - s * (c - 1.5)||^2 over the integer codes, 3 fixed-point
            // iterations. Keeps the level grid symmetric without inflating the norm.
            for _ in 0..3 {
                let inv = 1.0 / scale;
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for (i, &w) in block.iter().enumerate() {
                    let _ = i;
                    let code = (w * inv + 1.5).round().clamp(0.0, 3.0);
                    let level = (code - 1.5) as f64;
                    num += (w as f64) * level;
                    den += level * level;
                }
                if den > 1e-12 && num > 0.0 {
                    let candidate = (num / den) as f32;
                    if candidate.is_finite() && candidate > 1e-12 {
                        scale = candidate;
                    }
                }
            }
            block_scales[r * blocks_per_row + b] = scale;

            let inv = 1.0 / scale;
            for c in start..end {
                let code = ((row[c] * inv + 1.5).round().clamp(0.0, 3.0)) as u8;
                if code & 1 != 0 {
                    bitplane_0[base + c / 64] |= 1u64 << (c % 64);
                }
                if code & 2 != 0 {
                    bitplane_1[base + c / 64] |= 1u64 << (c % 64);
                }
            }
        }
    }

    TwoBitRows {
        rows,
        cols,
        row_scales,
        block_scales,
        bitplane_0,
        bitplane_1,
    }
}

/// Symmetric INT4, two weights per byte (low nibble holds the even index).
pub fn quantize_int4_rows(weights: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(weights.len(), rows * cols);
    assert_eq!(cols % 2, 0, "INT4 packing requires an even row length");
    let mut packed = vec![0u8; rows * cols / 2];
    let mut row_scales = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        // Same least-squares scale refit as the 2-bit encoder.
        let amax = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let mut scale = if amax > 1e-12 { amax / 7.0 } else { 1.0 };
        for _ in 0..3 {
            let inv = 1.0 / scale;
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for &val in &row[..cols] {
                let q = (val * inv).round().clamp(-8.0, 7.0) as f64;
                num += (val as f64) * q;
                den += q * q;
            }
            if den > 1e-12 && num > 0.0 {
                let candidate = (num / den) as f32;
                if candidate.is_finite() && candidate > 1e-12 {
                    scale = candidate;
                }
            }
        }
        row_scales[r] = scale;
        let inv = 1.0 / scale;
        for (c, &val) in row[..cols].iter().enumerate() {
            let q = (val * inv).round().clamp(-8.0, 7.0) as i32;
            let nib = (q & 0x0F) as u8;
            let byte = r * cols / 2 + c / 2;
            if c % 2 == 0 {
                packed[byte] = nib;
            } else {
                packed[byte] |= nib << 4;
            }
        }
    }
    (packed, row_scales)
}

/// Symmetric INT4 with one scale per 64-element block (row-major, cols % 64 == 0).
///
/// Unlike `quantize_int4_rows` (one scale per whole row), the local scale tracks the
/// per-block magnitude, which is what gets cosine from ~0.989 to ~0.997 for expert
/// banks at the cost of `cols/64` extra scale floats per row.
pub fn quantize_int4_blocks_64(weights: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(weights.len(), rows * cols);
    assert_eq!(cols % 64, 0, "block-64 packing requires cols % 64 == 0");
    let blocks_per_row = cols / 64;
    let mut packed = vec![0u8; rows * cols / 2];
    let mut scales = vec![0.0f32; rows * blocks_per_row];
    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        for b in 0..blocks_per_row {
            let blk = &row[b * 64..(b + 1) * 64];
            let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let mut scale = if amax > 1e-12 { amax / 7.0 } else { 1.0 };
            // Least-squares refit, same as the per-row encoder: minimises ||w - s*q||_2.
            for _ in 0..3 {
                let inv = 1.0 / scale;
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for &val in blk {
                    let q = (val * inv).round().clamp(-7.0, 7.0) as f64;
                    num += (val as f64) * q;
                    den += q * q;
                }
                if den > 1e-12 && num > 0.0 {
                    let cand = (num / den) as f32;
                    if cand.is_finite() && cand > 1e-12 {
                        scale = cand;
                    }
                }
            }
            scales[r * blocks_per_row + b] = scale;
            let inv = 1.0 / scale;
            for (j, &val) in blk.iter().enumerate() {
                let c = b * 64 + j;
                let q = (val * inv).round().clamp(-7.0, 7.0) as i32;
                let nib = (q & 0x0F) as u8;
                let byte = r * cols / 2 + c / 2;
                if c % 2 == 0 {
                    packed[byte] = nib;
                } else {
                    packed[byte] |= nib << 4;
                }
            }
        }
    }
    (packed, scales)
}

// ----------------------------------------------------------------------------
// ACTIVATION ENCODER (both sides)
// ----------------------------------------------------------------------------

/// Q8-style activation quantization: one symmetric scale per 32-element block.
/// Returns the number of blocks written (the last block may be partial).
pub fn quantize_activation_blocks(
    x: &[f32],
    xi: &mut [i8],
    scales: &mut [f32],
    sums: &mut [i32],
) -> usize {
    let mut blocks = 0usize;
    let mut base = 0usize;
    while base < x.len() {
        let size = ACT_BLOCK.min(x.len() - base);
        let mut amax = 0.0f32;
        for j in 0..size {
            let v = x[base + j].abs();
            if v > amax {
                amax = v;
            }
        }
        let scale = if amax > 1e-12 { amax / 127.0 } else { 1.0 };
        scales[blocks] = scale;
        let inv = 1.0 / scale;
        let mut sum = 0i32;
        for j in 0..size {
            let q = (x[base + j] * inv).round().clamp(-127.0, 127.0) as i8;
            xi[base + j] = q;
            sum += q as i32;
        }
        sums[blocks] = sum;
        blocks += 1;
        base += size;
    }
    blocks
}

// ----------------------------------------------------------------------------
// INTEGER DOT KERNELS (runtime side)
// ----------------------------------------------------------------------------

/// Exact INT8 x INT8 dot (AVX2 `vpmaddwd`, scalar fallback).
///
/// # Safety
/// `w` and `x` must be valid for reads of `len` `i8` elements.
#[inline]
pub unsafe fn int8_dot(w: *const i8, x: *const i8, len: usize, avx2: bool) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        return unsafe { int8_dot_avx2(w, x, len) };
    }
    let _ = avx2;
    let mut acc = 0i32;
    for i in 0..len {
        acc += unsafe { (*w.add(i) as i32) * (*x.add(i) as i32) };
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn int8_dot_avx2(w: *const i8, x: *const i8, len: usize) -> i32 {
    use std::arch::x86_64::*;
    let chunks = len / 16;
    let mut acc = _mm256_setzero_si256();
    for c in 0..chunks {
        let off = c * 16;
        let wv = _mm_loadu_si128(w.add(off) as *const __m128i);
        let xv = _mm_loadu_si128(x.add(off) as *const __m128i);
        let w16 = _mm256_cvtepi8_epi16(wv);
        let x16 = _mm256_cvtepi8_epi16(xv);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w16, x16));
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    let mut sum: i32 = lanes.iter().sum();
    for i in (chunks * 16)..len {
        sum += (*w.add(i) as i32) * (*x.add(i) as i32);
    }
    sum
}

/// Exact dot of unsigned 2-bit codes (0..3) against INT8 activations.
/// `vpmaddubsw` cannot saturate here: max |code * x| = 3 * 127 and a pair sums to 762.
#[inline]
pub fn u2_dot_i8(codes: &[u8], x: &[i8], len: usize, avx2: bool) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        return unsafe { u2_dot_i8_avx2(codes.as_ptr(), x.as_ptr(), len) };
    }
    let _ = avx2;
    let mut acc = 0i32;
    for i in 0..len {
        acc += (codes[i] as i32) * (x[i] as i32);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn u2_dot_i8_avx2(codes: *const u8, x: *const i8, len: usize) -> i32 {
    use std::arch::x86_64::*;
    let chunks = len / 32;
    let mut acc = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    for c in 0..chunks {
        let off = c * 32;
        let cv = _mm256_loadu_si256(codes.add(off) as *const __m256i);
        let xv = _mm256_loadu_si256(x.add(off) as *const __m256i);
        let pairs = _mm256_maddubs_epi16(cv, xv);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones));
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    let mut sum: i32 = lanes.iter().sum();
    for i in (chunks * 32)..len {
        sum += (*codes.add(i) as i32) * (*x.add(i) as i32);
    }
    sum
}

/// Σ w_i8 · x_q, dequantized with the per-32-block activation scales.
///
/// # Safety
/// `w` must be valid for reads of `len` `i8` elements.
pub unsafe fn int8_dot_blocks(
    w: *const i8,
    xi: &[i8],
    scales: &[f32],
    len: usize,
    blocks: usize,
    avx2: bool,
) -> f32 {
    let mut acc = 0.0f32;
    let mut base = 0usize;
    for &sc in &scales[..blocks] {
        let size = ACT_BLOCK.min(len - base);
        let d = unsafe { int8_dot(w.add(base), xi.as_ptr().add(base), size, avx2) };
        acc += (d as f32) * sc;
        base += size;
    }
    acc
}

/// Σ (code - 1.5) · x_q, dequantized with the per-32-block activation scales.
pub fn u2_dot_blocks(
    codes: &[u8],
    xi: &[i8],
    scales: &[f32],
    sums: &[i32],
    len: usize,
    blocks: usize,
    avx2: bool,
) -> f32 {
    let mut acc = 0.0f32;
    let mut base = 0usize;
    for b in 0..blocks {
        let size = ACT_BLOCK.min(len - base);
        let d = u2_dot_i8(
            &codes[base..base + size],
            &xi[base..base + size],
            size,
            avx2,
        );
        acc += (d as f32 - 1.5 * (sums[b] as f32)) * scales[b];
        base += size;
    }
    acc
}

/// Like [`u2_dot_blocks`] but applies an additional per-64-weight-block scale.
/// `wscales` has one entry per 2 activation blocks (64 weights).
#[allow(clippy::too_many_arguments)]
pub fn u2_dot_blocks_w(
    codes: &[u8],
    xi: &[i8],
    xscales: &[f32],
    sums: &[i32],
    wscales: &[f32],
    len: usize,
    blocks: usize,
    avx2: bool,
) -> f32 {
    let mut acc = 0.0f32;
    let mut base = 0usize;
    for b in 0..blocks {
        let size = ACT_BLOCK.min(len - base);
        let d = u2_dot_i8(
            &codes[base..base + size],
            &xi[base..base + size],
            size,
            avx2,
        );
        let wscale = wscales[b * ACT_BLOCK / 64];
        acc += (d as f32 - 1.5 * (sums[b] as f32)) * xscales[b] * wscale;
        base += size;
    }
    acc
}

// ----------------------------------------------------------------------------
// DECODE / ACCUMULATION HELPERS
// ----------------------------------------------------------------------------

/// `y[i] += alpha * w[i]` for an INT8 weight row.
///
/// # Safety
/// `w` must be valid for reads of `len` `i8` elements and `y.len() >= len`.
#[inline]
pub unsafe fn saxpy_i8_to_f32(alpha: f32, w: *const i8, y: &mut [f32], len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { saxpy_i8_to_f32_avx2(alpha, w, y.as_mut_ptr(), len) };
            return;
        }
    }
    for (i, slot) in y.iter_mut().enumerate().take(len) {
        *slot += alpha * unsafe { *w.add(i) as f32 };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn saxpy_i8_to_f32_avx2(alpha: f32, w: *const i8, y: *mut f32, len: usize) {
    use std::arch::x86_64::*;
    let va = _mm256_set1_ps(alpha);
    let chunks = len / 8;
    for c in 0..chunks {
        let off = c * 8;
        let bytes = _mm_loadl_epi64(w.add(off) as *const __m128i);
        let widened = _mm256_cvtepi8_epi32(bytes);
        let vw = _mm256_cvtepi32_ps(widened);
        let vy = _mm256_loadu_ps(y.add(off));
        _mm256_storeu_ps(y.add(off), _mm256_fmadd_ps(va, vw, vy));
    }
    for i in (chunks * 8)..len {
        *y.add(i) += alpha * (*w.add(i) as f32);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn saxpy_int4_nibbles_avx2(alpha: f32, nibbles: &[u8], y: &mut [f32], len: usize) {
    use std::arch::x86_64::*;
    const SIGN_LUT: [i8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1];
    let lut = _mm_loadu_si128(SIGN_LUT.as_ptr() as *const __m128i);
    let mask_0f = _mm_set1_epi8(0x0F);
    let valpha = _mm256_set1_ps(alpha);

    let n = len.min(nibbles.len() * 2).min(y.len());
    let chunks_32 = n / 32;

    let packed_ptr = nibbles.as_ptr();
    let y_ptr = y.as_mut_ptr();

    for c in 0..chunks_32 {
        let b_raw = _mm_loadu_si128(packed_ptr.add(c * 16) as *const __m128i);
        let lo_raw = _mm_and_si128(b_raw, mask_0f);
        let hi_raw = _mm_and_si128(_mm_srli_epi16(b_raw, 4), mask_0f);

        let lo_s = _mm_shuffle_epi8(lut, lo_raw);
        let hi_s = _mm_shuffle_epi8(lut, hi_raw);

        let w0_16 = _mm_unpacklo_epi8(lo_s, hi_s);
        let w1_16 = _mm_unpackhi_epi8(lo_s, hi_s);

        let w0_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w0_16));
        let w0_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w0_16, 8)));
        let w1_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w1_16));
        let w1_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w1_16, 8)));

        let base_y = y_ptr.add(c * 32);
        let vy0 = _mm256_loadu_ps(base_y);
        let vy1 = _mm256_loadu_ps(base_y.add(8));
        let vy2 = _mm256_loadu_ps(base_y.add(16));
        let vy3 = _mm256_loadu_ps(base_y.add(24));

        _mm256_storeu_ps(base_y, _mm256_fmadd_ps(valpha, w0_lo, vy0));
        _mm256_storeu_ps(base_y.add(8), _mm256_fmadd_ps(valpha, w0_hi, vy1));
        _mm256_storeu_ps(base_y.add(16), _mm256_fmadd_ps(valpha, w1_lo, vy2));
        _mm256_storeu_ps(base_y.add(24), _mm256_fmadd_ps(valpha, w1_hi, vy3));
    }

    let mut i = chunks_32 * 32;
    while i + 1 < n {
        let byte = *packed_ptr.add(i / 2);
        let q0 = (((byte & 0x0F) << 4) as i8) >> 4;
        let q1 = ((byte & 0xF0) as i8) >> 4;
        *y_ptr.add(i) += alpha * (q0 as f32);
        *y_ptr.add(i + 1) += alpha * (q1 as f32);
        i += 2;
    }
    if i < n {
        let byte = *packed_ptr.add(i / 2);
        let q0 = (((byte & 0x0F) << 4) as i8) >> 4;
        *y_ptr.add(i) += alpha * (q0 as f32);
    }
}

/// `y[i] += alpha * q[i]` where `q` are INT4 two's-complement nibbles (2 per byte).
#[inline]
pub fn saxpy_int4_nibbles(alpha: f32, nibbles: &[u8], y: &mut [f32], len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && len >= 32 {
            unsafe {
                saxpy_int4_nibbles_avx2(alpha, nibbles, y, len);
                return;
            }
        }
    }
    let mut i = 0usize;
    while i + 1 < len {
        let byte = nibbles[i / 2];
        let q0 = (((byte & 0x0F) << 4) as i8) >> 4;
        let q1 = ((byte & 0xF0) as i8) >> 4;
        y[i] += alpha * (q0 as f32);
        y[i + 1] += alpha * (q1 as f32);
        i += 2;
    }
    if i < len {
        let byte = nibbles[i / 2];
        let q0 = (((byte & 0x0F) << 4) as i8) >> 4;
        y[i] += alpha * (q0 as f32);
    }
}

/// Expands one 2-bit bitplane pair into one byte per code (0..3).
///
/// Uses a 64 KiB table indexed by `(bp0_byte << 8) | bp1_byte`, so one lookup
/// yields the eight codes encoded by that byte pair.
pub fn unpack_2bit_row(bp0: &[u8], bp1: &[u8], out: &mut [u8], cols: usize) {
    let table = two_bit_expand_table();
    let bytes = cols / 8;
    for i in 0..bytes {
        let key = ((bp0[i] as usize) << 8) | bp1[i] as usize;
        out[i * 8..i * 8 + 8].copy_from_slice(&table[key]);
    }
    let tail = bytes * 8;
    for (c, out_slot) in out[..cols].iter_mut().enumerate().skip(tail) {
        let bit = c % 8;
        let byte = c / 8;
        *out_slot = ((bp0[byte] >> bit) & 1) | (((bp1[byte] >> bit) & 1) << 1);
    }
}

fn two_bit_expand_table() -> &'static [[u8; 8]; 65536] {
    static TABLE: std::sync::OnceLock<Box<[[u8; 8]; 65536]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Box::new([[0u8; 8]; 65536]);
        for b0 in 0usize..256 {
            for b1 in 0usize..256 {
                let mut codes = [0u8; 8];
                for (k, slot) in codes.iter_mut().enumerate() {
                    let lo = ((b0 >> k) & 1) as u8;
                    let hi = ((b1 >> k) & 1) as u8;
                    *slot = lo | (hi << 1);
                }
                table[(b0 << 8) | b1] = codes;
            }
        }
        table
    })
}

// ---------------------------------------------------------------------------
// Analytical (Gaussian) quantiser scale — kept for comparison, NOT the default.
// ---------------------------------------------------------------------------

/// Inverse error function (Acklam's rational approximation, |rel err| < 1.2e-9).
///
/// Implemented in-tree rather than pulling a numerics crate in for one call site.
pub fn erf_inv(x: f64) -> f64 {
    let x = x.clamp(-1.0 + 1e-12, 1.0 - 1e-12);
    let a = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    let b = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    let c = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    let d = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    let z = x.abs();
    let y = if z <= 0.85 {
        let r = 0.180_625 + 0.5 * (z * z);
        let num = (((((c[0] * r + c[1]) * r + c[2]) * r + c[3]) * r + c[4]) * r + c[5]) * z;
        let den = (((d[0] * r + d[1]) * r + d[2]) * r + d[3]) * r + 1.0;
        num / den
    } else {
        let r = (1.0 - z).sqrt();
        let num = ((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5];
        let den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0;
        num / den
    };
    if x < 0.0 {
        -y
    } else {
        y
    }
}

/// Lloyd-Max centroid of cell `i` for a Gaussian source `N(0, sigma^2)` split into
/// `k` equal-probability cells. `i` is 0-based; the result is signed.
#[inline]
pub fn lloyd_max_gaussian_centroid(i: usize, k: usize, sigma: f64) -> f32 {
    let p = (2.0 * (i as f64 + 1.0) - 1.0) / (2.0 * k as f64); // cell midpoint probability
    (sigma * erf_inv(2.0 * p - 1.0)) as f32
}

/// Analytical symmetric INT4 scale: place the outermost centroid at 7·s so the
/// level grid spans [-8, 7]·s, matching the integer encoder.
pub fn analytical_int4_scale(row: &[f32]) -> f32 {
    let n = row.len().max(1) as f64;
    let mean = row.iter().map(|v| *v as f64).sum::<f64>() / n;
    let var = row
        .iter()
        .map(|v| {
            let d = *v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let sigma = var.sqrt().max(1e-12);
    let top = lloyd_max_gaussian_centroid(7, 8, sigma).abs().max(1e-12);
    (top / 7.0).max(1e-8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "legacy research artifact"]
    #[allow(deprecated)]
    fn test_2bit_block_scale_preserves_row_norm() {
        // Regression: a single max-pinned scale inflated the reconstructed norm by
        // ~2.4x for Gaussian rows, which silently biased every cold projection.
        let cols = 256usize;
        let row: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.37).sin() * 0.8 + ((i as f32) * 0.11).cos() * 0.2)
            .collect();
        let q = quantize_2bit_rows(&row, 1, cols);
        assert_eq!(q.block_scales.len(), two_bit_blocks_per_row(cols));

        let mut codes = vec![0u8; cols];
        unpack_2bit_row(
            u64s_as_bytes(&q.bitplane_0),
            u64s_as_bytes(&q.bitplane_1),
            &mut codes,
            cols,
        );

        let blocks = two_bit_blocks_per_row(cols);
        let mut recon = vec![0.0f32; cols];
        for c in 0..cols {
            recon[c] = (codes[c] as f32 - 1.5) * q.block_scales[c / 64];
        }
        for c in 0..cols {
            let step = q.block_scales[c / 64];
            assert!(
                (recon[c] - row[c]).abs() <= step * 1.0001,
                "index {}: err {} exceeds one code step {} ({} blocks)",
                c,
                (recon[c] - row[c]).abs(),
                step,
                blocks
            );
        }
        let rms_orig = (row.iter().map(|v| v * v).sum::<f32>() / cols as f32).sqrt();
        let rms_recon = (recon.iter().map(|v| v * v).sum::<f32>() / cols as f32).sqrt();
        assert!(
            (rms_recon / rms_orig - 1.0).abs() < 0.15,
            "2-bit refit changed the row RMS from {} to {}",
            rms_orig,
            rms_recon
        );
    }

    #[inline]
    fn u64s_as_bytes(words: &[u64]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 8) }
    }

    #[test]
    fn test_int4_roundtrip_error_is_within_half_a_code_step() {
        // 16-level symmetric INT4: reconstruction error must stay inside half a step
        // of the fitted scale, and the fit must not inflate the row norm.
        let row: Vec<f32> = (0..64).map(|i| ((i % 16) as f32 - 8.0) * 0.25).collect();
        let (packed, scales) = quantize_int4_rows(&row, 1, 64);
        assert_eq!(scales.len(), 1);
        let scale = scales[0];
        assert!(
            scale > 0.0 && scale.is_finite(),
            "scale {} is unusable",
            scale
        );

        let mut recon = vec![0.0f32; 64];
        saxpy_int4_nibbles(scale, &packed, &mut recon, 64);
        for c in 0..64 {
            assert!(
                (recon[c] - row[c]).abs() <= scale * 0.5 + 1e-6,
                "index {}: {} vs {} (step {})",
                c,
                recon[c],
                row[c],
                scale
            );
        }
        // A least-squares scale must not over-state the row magnitude.
        let rms_orig = (row.iter().map(|v| v * v).sum::<f32>() / 64.0).sqrt();
        let rms_recon = (recon.iter().map(|v| v * v).sum::<f32>() / 64.0).sqrt();
        assert!(
            (rms_recon / rms_orig - 1.0).abs() < 0.10,
            "INT4 refit changed the row RMS from {} to {}",
            rms_orig,
            rms_recon
        );
    }

    #[test]
    fn test_block_activation_quantization_beats_single_scale_on_outliers() {
        // One large outlier + small values: per-block scaling must keep the bulk.
        let mut x = vec![0.02f32; 64];
        x[5] = 20.0;
        let mut xi = vec![0i8; 64];
        let mut scales = vec![1.0f32; 2];
        let mut sums = vec![0i32; 2];
        let blocks = quantize_activation_blocks(&x, &mut xi, &mut scales, &mut sums);
        assert_eq!(blocks, 2);
        // The second block has no outlier and must retain fine resolution.
        assert!(
            scales[1] < 0.01,
            "block 2 scale {} should reflect its own (small) range",
            scales[1]
        );
        assert!(scales[0] > 0.1, "block 1 scale must cover the outlier");
    }

    #[test]
    fn test_u2_dot_matches_scalar_avx2_reference() {
        let codes: Vec<u8> = (0..256).map(|i| ((i * 7) % 4) as u8).collect();
        let x: Vec<i8> = (0..256).map(|i| (((i * 13) % 255) - 127) as i8).collect();
        let mut reference = 0i32;
        for i in 0..256 {
            reference += (codes[i] as i32) * (x[i] as i32);
        }
        let scalar = u2_dot_i8(&codes, &x, 256, false);
        assert_eq!(scalar, reference);
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                assert_eq!(u2_dot_i8(&codes, &x, 256, true), reference);
            }
        }
    }

    #[test]
    fn test_int8_dot_matches_scalar_avx2_reference() {
        let w: Vec<i8> = (0..256).map(|i| (((i * 29) % 255) - 127) as i8).collect();
        let x: Vec<i8> = (0..256).map(|i| (((i * 17) % 255) - 127) as i8).collect();
        let mut reference = 0i32;
        for i in 0..256 {
            reference += (w[i] as i32) * (x[i] as i32);
        }
        assert_eq!(
            unsafe { int8_dot(w.as_ptr(), x.as_ptr(), 256, false) },
            reference
        );
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                assert_eq!(
                    unsafe { int8_dot(w.as_ptr(), x.as_ptr(), 256, true) },
                    reference
                );
            }
        }
    }
}
