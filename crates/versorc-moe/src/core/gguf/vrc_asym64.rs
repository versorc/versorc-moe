// ============================================================================
// VERSORC-CORE: .vrc v5 — ASYMMETRIC 64-ELEMENT INT4 BLOCK (4.50 bpw)
// License: Apache-2.0
// ============================================================================
//! Asymmetric 4-bit blocks whose block length divides the MoE expert geometry exactly.
//!
//! `d_ff_exp = 1408` and `d_model = 2048` are both multiples of 64 (`22` and `32` blocks
//! per row) and of nothing larger that also divides the other (gcd = 128 -> 64 is the
//! largest power-of-two block that keeps **zero padding** with 4-bit nibbles packed 2/byte).
//!
//! Layout per block (exactly 36 bytes, 64 weights, 4.50 bits/weight):
//!
//! | offset | size | field | meaning                                        |
//! |--------|------|-------|------------------------------------------------|
//! | 0      | 2    | `d`   | f16 scale: `(w_max - w_min) / 15`              |
//! | 2      | 2    | `m`   | f16 minimum (the zero-point offset)            |
//! | 4      | 32   | `qs`  | 64 unsigned nibbles, low nibble = even index   |
//!
//! Dequantization is `w_i = d * q_i + m`. The dot product collapses to one FMA per block
//! because the offset term factors out of the sum:
//!
//! ```text
//! sum_i (d*q_i + m) * x_i  =  d * sum_i q_i*x_i  +  m * sum_i x_i
//! ```
//!
//! `sum_i x_i` is per-block and computed once per input row (22 values for `d_ff_exp=1408`),
//! so the weights are never materialised into an intermediate f32 buffer.
//!
//! # Production encoder and the release floor
//!
//! Two encoders exist for the same 36-byte format:
//!
//! * [`quantize_asym64`] — the literal specification (`d = (max-min)/15`, `m = min`).
//! * [`quantize_asym64_refined`] — least squares over `w ~= d*q + m`, **the production path**.
//!
//! They are not interchangeable at the release floor. Measured on DeepSeek-MoE
//! `blk.1.ffn_down_exps.weight` expert 0 against the Q8_0 reference: min-max reaches
//! `0.995982`, refined reaches `0.996434`. The `.vrc` v5 floor is **0.9960**, so only the
//! refined encoder qualifies; `tests/audit_vrc_asym64_parity.rs` asserts both the floor and
//! that the production encoder is at least as good as the specification one.

use rayon::prelude::*;

/// Weights per block. Must divide both `d_ff_exp` and `d_model` with zero remainder.
pub const ASYM64_WEIGHTS: usize = 64;
/// Serialised block size in bytes (`2 + 2 + 32`).
pub const ASYM64_BYTES: usize = 36;
/// Symmetric variant (scale only, no minimum): `2 + 32` = 4.25 bpw, used as the A/B baseline.
pub const SYM64_BYTES: usize = 34;

/// Bits-per-weight of the asymmetric block: 36 * 8 / 64 = 4.50
pub const ASYM64_BPW: f64 = (ASYM64_BYTES as f64 * 8.0) / ASYM64_WEIGHTS as f64;

#[inline]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let x = value.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let mut exp = ((x >> 23) & 0xff) as i32;
    let mut mant = x & 0x007f_ffff;

    if value.is_nan() {
        return sign | 0x7e00;
    }
    if value.is_infinite() {
        return sign | 0x7c00;
    }
    // re-bias 127 -> 15
    exp = exp - 127 + 15;
    if exp >= 0x1f {
        return sign | 0x7c00; // overflow -> inf (a scale this large is a bug upstream)
    }
    let round_half_even = |mant_in: u32, shift: u32| -> u32 {
        let lsb = (mant_in >> (shift - 1)) & 1;
        let rem = mant_in & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        if rem > half || (rem == half && lsb == 1) {
            (mant_in >> shift) + 1
        } else {
            mant_in >> shift
        }
    };
    if exp <= 0 {
        // subnormal (or underflow to zero)
        if exp < -10 {
            return sign;
        }
        mant |= 0x0080_0000; // implicit leading 1
        let shifted = round_half_even(mant, (1 - exp) as u32 + 13);
        return sign | shifted as u16;
    }
    let rounded = round_half_even(mant, 13);
    let bits = ((exp as u32) << 10) + rounded;
    if bits >= 0x7c00 {
        return sign | 0x7c00;
    }
    sign | bits as u16
}

#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x03ff) as f32;
    match exp {
        0 => sign * mant * 2.0f32.powi(-24),
        0x1f => {
            if mant == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + mant / 1024.0) * 2.0f32.powi(exp - 15),
    }
}

/// One 36-byte asymmetric block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrcAsym64Block {
    pub d: u16,
    pub m: u16,
    pub qs: [u8; 32],
}

impl VrcAsym64Block {
    pub const BYTES: usize = ASYM64_BYTES;

    #[inline]
    pub fn scale(&self) -> f32 {
        f16_bits_to_f32(self.d)
    }
    #[inline]
    pub fn min(&self) -> f32 {
        f16_bits_to_f32(self.m)
    }

    /// Quantize 64 contiguous weights. `d == 0` (constant block) is represented exactly:
    /// every nibble is 0 and the value comes from `m` alone.
    pub fn quantize(w: &[f32]) -> Self {
        debug_assert_eq!(w.len(), ASYM64_WEIGHTS);
        let mut w_min = f32::INFINITY;
        let mut w_max = f32::NEG_INFINITY;
        for &v in w {
            if v < w_min {
                w_min = v;
            }
            if v > w_max {
                w_max = v;
            }
        }
        if !w_min.is_finite() || !w_max.is_finite() {
            // Never emit a block that would dequantize to NaN: fall back to zero.
            return Self {
                d: f32_to_f16_bits(0.0),
                m: f32_to_f16_bits(0.0),
                qs: [0u8; 32],
            };
        }
        let mut d = (w_max - w_min) / 15.0;
        if d == 0.0 {
            d = 0.0;
        }
        let d_bits = f32_to_f16_bits(d);
        // Quantize against the *stored* scale, not the pre-rounding one, so the encoder and
        // decoder agree bit-for-bit on the grid.
        let d_q = f16_bits_to_f32(d_bits);
        let m_bits = f32_to_f16_bits(w_min);
        let m_q = f16_bits_to_f32(m_bits);
        let mut qs = [0u8; 32];
        for (i, &v) in w.iter().enumerate() {
            let q = if d_q > 0.0 {
                (((v - m_q) / d_q).round().clamp(0.0, 15.0)) as u8
            } else {
                0
            };
            let byte = i / 2;
            if i % 2 == 0 {
                qs[byte] |= q;
            } else {
                qs[byte] |= q << 4;
            }
        }
        Self {
            d: d_bits,
            m: m_bits,
            qs,
        }
    }

    #[inline]
    pub fn nibble(&self, i: usize) -> u8 {
        let byte = self.qs[i / 2];
        if i.is_multiple_of(2) {
            byte & 0x0f
        } else {
            byte >> 4
        }
    }

    pub fn dequantize(&self, out: &mut [f32]) {
        debug_assert_eq!(out.len(), ASYM64_WEIGHTS);
        let d = self.scale();
        let m = self.min();
        for (i, o) in out.iter_mut().enumerate() {
            *o = d * self.nibble(i) as f32 + m;
        }
    }

    /// Fused dequant-dot: never materialises the 64 f32 weights.
    /// `x_sum` must be `sum(x[0..64])`, precomputed once per input row.
    #[inline]
    pub fn dot(&self, x: &[f32], x_sum: f32) -> f32 {
        debug_assert_eq!(x.len(), ASYM64_WEIGHTS);
        let d = self.scale();
        let m = self.min();
        let mut acc = 0.0f32;
        // process 2 nibbles per byte; the loop is auto-vectorizable (no branches)
        for j in 0..32 {
            let byte = self.qs[j];
            let lo = (byte & 0x0f) as f32;
            let hi = (byte >> 4) as f32;
            acc += lo * x[2 * j];
            acc += hi * x[2 * j + 1];
        }
        d * acc + m * x_sum
    }

    pub fn to_bytes(self) -> [u8; ASYM64_BYTES] {
        let mut out = [0u8; ASYM64_BYTES];
        out[0..2].copy_from_slice(&self.d.to_le_bytes());
        out[2..4].copy_from_slice(&self.m.to_le_bytes());
        out[4..36].copy_from_slice(&self.qs);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Self {
        debug_assert_eq!(bytes.len(), ASYM64_BYTES);
        let mut qs = [0u8; 32];
        qs.copy_from_slice(&bytes[4..36]);
        Self {
            d: u16::from_le_bytes([bytes[0], bytes[1]]),
            m: u16::from_le_bytes([bytes[2], bytes[3]]),
            qs,
        }
    }
}

/// Exact serialised size for `n` weights. Errors instead of silently padding.
pub fn asym64_size(n_weights: usize) -> Result<usize, String> {
    if !n_weights.is_multiple_of(ASYM64_WEIGHTS) {
        return Err(format!(
            "asym64 needs a multiple of {} weights, got {} (padding is not permitted)",
            ASYM64_WEIGHTS, n_weights
        ));
    }
    Ok(n_weights / ASYM64_WEIGHTS * ASYM64_BYTES)
}

/// Quantize a whole tensor slice. Returns `Err` when the length would need padding.
pub fn quantize_asym64(w: &[f32]) -> Result<Vec<u8>, String> {
    let total = asym64_size(w.len())?;
    let mut out = Vec::with_capacity(total);
    for chunk in w.as_chunks::<ASYM64_WEIGHTS>().0 {
        out.extend_from_slice(&VrcAsym64Block::quantize(chunk).to_bytes());
    }
    Ok(out)
}

/// Dequantize into `out` (must already be the right length or it will be resized).
pub fn dequantize_asym64(bytes: &[u8], out: &mut Vec<f32>) {
    let blocks = bytes.len() / ASYM64_BYTES;
    out.clear();
    out.reserve(blocks * ASYM64_WEIGHTS);
    let mut buf = [0.0f32; ASYM64_WEIGHTS];
    for b in 0..blocks {
        let blk = VrcAsym64Block::from_bytes(&bytes[b * ASYM64_BYTES..(b + 1) * ASYM64_BYTES]);
        blk.dequantize(&mut buf);
        out.extend_from_slice(&buf);
    }
}

/// Per-block sums of `x`, computed once per input row and reused by every block in it.
pub fn block_sums(x: &[f32]) -> Vec<f32> {
    x.as_chunks::<ASYM64_WEIGHTS>()
        .0
        .iter()
        .map(|c| c.iter().sum())
        .collect()
}

/// AVX2 dot product over a single 64-weight `VrcAsym64` block.
///
/// # Safety
///
/// Requires `avx2` + `fma`, `qs_ptr` valid for 32 readable bytes, and `x_ptr` valid for 64 readable `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_asym64_block_avx2(qs_ptr: *const u8, x_ptr: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mask_0f = _mm_set1_epi8(0x0F);

    // Process first 16 bytes (32 nibbles -> 32 weights)
    let raw0 = _mm_loadu_si128(qs_ptr as *const __m128i);
    let lo0 = _mm_and_si128(raw0, mask_0f);
    let hi0 = _mm_and_si128(_mm_srli_epi16(raw0, 4), mask_0f);
    let interleaved0_lo = _mm_unpacklo_epi8(lo0, hi0);
    let interleaved0_hi = _mm_unpackhi_epi8(lo0, hi0);

    let w0_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(interleaved0_lo));
    let w0_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(interleaved0_lo, 8)));
    let vx0_lo = _mm256_loadu_ps(x_ptr);
    let vx0_hi = _mm256_loadu_ps(x_ptr.add(8));
    let mut acc0 = _mm256_fmadd_ps(w0_lo, vx0_lo, _mm256_setzero_ps());
    let mut acc1 = _mm256_fmadd_ps(w0_hi, vx0_hi, _mm256_setzero_ps());

    let w1_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(interleaved0_hi));
    let w1_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(interleaved0_hi, 8)));
    let vx1_lo = _mm256_loadu_ps(x_ptr.add(16));
    let vx1_hi = _mm256_loadu_ps(x_ptr.add(24));
    acc0 = _mm256_fmadd_ps(w1_lo, vx1_lo, acc0);
    acc1 = _mm256_fmadd_ps(w1_hi, vx1_hi, acc1);

    // Process second 16 bytes (32 nibbles -> 32 weights)
    let raw1 = _mm_loadu_si128(qs_ptr.add(16) as *const __m128i);
    let lo1 = _mm_and_si128(raw1, mask_0f);
    let hi1 = _mm_and_si128(_mm_srli_epi16(raw1, 4), mask_0f);
    let interleaved1_lo = _mm_unpacklo_epi8(lo1, hi1);
    let interleaved1_hi = _mm_unpackhi_epi8(lo1, hi1);

    let w2_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(interleaved1_lo));
    let w2_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(interleaved1_lo, 8)));
    let vx2_lo = _mm256_loadu_ps(x_ptr.add(32));
    let vx2_hi = _mm256_loadu_ps(x_ptr.add(40));
    acc0 = _mm256_fmadd_ps(w2_lo, vx2_lo, acc0);
    acc1 = _mm256_fmadd_ps(w2_hi, vx2_hi, acc1);

    let w3_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(interleaved1_hi));
    let w3_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(interleaved1_hi, 8)));
    let vx3_lo = _mm256_loadu_ps(x_ptr.add(48));
    let vx3_hi = _mm256_loadu_ps(x_ptr.add(56));
    acc0 = _mm256_fmadd_ps(w3_lo, vx3_lo, acc0);
    acc1 = _mm256_fmadd_ps(w3_hi, vx3_hi, acc1);

    let acc = _mm256_add_ps(acc0, acc1);
    let mut arr = [0.0f32; 8];
    _mm256_storeu_ps(arr.as_mut_ptr(), acc);
    arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7]
}

/// Whole-row fused dot product against a quantized row.
pub fn dot_row_asym64(bytes: &[u8], x: &[f32], x_sums: &[f32]) -> f32 {
    debug_assert_eq!(bytes.len(), x.len() / ASYM64_WEIGHTS * ASYM64_BYTES);
    let n_blocks = x.len() / ASYM64_WEIGHTS;

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let mut acc = 0.0f32;
            for (b, &x_sum) in x_sums.iter().enumerate().take(n_blocks) {
                let off = b * ASYM64_BYTES;
                let d = f16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
                let m = f16_bits_to_f32(u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]));
                let qs_ptr = unsafe { bytes.as_ptr().add(off + 4) };
                let x_ptr = unsafe { x.as_ptr().add(b * ASYM64_WEIGHTS) };
                let inner = unsafe { dot_asym64_block_avx2(qs_ptr, x_ptr) };
                acc += d * inner + m * x_sum;
            }
            return acc;
        }
    }

    let mut acc = 0.0f32;
    for (b, chunk) in x.as_chunks::<ASYM64_WEIGHTS>().0.iter().enumerate() {
        let blk = VrcAsym64Block::from_bytes(&bytes[b * ASYM64_BYTES..(b + 1) * ASYM64_BYTES]);
        acc += blk.dot(chunk, x_sums[b]);
    }
    acc
}

/// Fused MatVec: evaluates y = W * x for an entire matrix stored in VrcAsym64 format.
pub fn matvec_asym64(
    matrix_bytes: &[u8],
    n_rows: usize,
    n_cols: usize,
    x: &[f32],
    x_sums: &[f32],
    out: &mut [f32],
) {
    let row_stride = (n_cols / ASYM64_WEIGHTS) * ASYM64_BYTES;
    debug_assert_eq!(matrix_bytes.len(), n_rows * row_stride);
    debug_assert_eq!(out.len(), n_rows);

    if n_rows >= 128 {
        out.par_chunks_mut(64)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let start_r = chunk_idx * 64;
                for (i, out_val) in chunk.iter_mut().enumerate() {
                    let r = start_r + i;
                    let row = &matrix_bytes[r * row_stride..(r + 1) * row_stride];
                    *out_val = dot_row_asym64(row, x, x_sums);
                }
            });
    } else {
        for r in 0..n_rows {
            let row = &matrix_bytes[r * row_stride..(r + 1) * row_stride];
            out[r] = dot_row_asym64(row, x, x_sums);
        }
    }
}

/// Convenience matvec precomputing block_sums(x) automatically.
pub fn matvec_asym64_auto(
    matrix_bytes: &[u8],
    n_rows: usize,
    n_cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    let x_sums = block_sums(x);
    matvec_asym64(matrix_bytes, n_rows, n_cols, x, &x_sums, out);
}

/// Least-squares refined asymmetric encoder.
///
/// The specified encoder takes `d = (max-min)/15, m = min`, which is exact only when the
/// block is uniformly filled: a single outlier compresses every other level. This variant
/// treats `w_i ~= d*q_i + m` as a linear regression solved for `(d, m)` with `q` fixed,
/// then re-quantizes — the same family as ggml's `make_qkx2_quants`.
///
/// It changes nothing about the 36-byte format; it isolates *encoder* quality from *format*
/// capability, which is what a parity gate needs to distinguish.
pub fn quantize_asym64_refined(w: &[f32], iters: usize) -> Result<Vec<u8>, String> {
    let total = asym64_size(w.len())?;
    let n = ASYM64_WEIGHTS as f32;
    let mut out = Vec::with_capacity(total);
    for chunk in w.as_chunks::<ASYM64_WEIGHTS>().0 {
        let w_min = chunk.iter().cloned().fold(f32::INFINITY, f32::min);
        let w_max = chunk.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut d = (w_max - w_min) / 15.0;
        let mut m = w_min;
        let mut q = [0u8; ASYM64_WEIGHTS];
        for _ in 0..iters.max(1) {
            if !d.is_finite() || d <= 0.0 {
                break;
            }
            for (i, &v) in chunk.iter().enumerate() {
                q[i] = (((v - m) / d).round().clamp(0.0, 15.0)) as u8;
            }
            // least squares for w = d*q + m over the current quantized levels
            let mut sq = 0.0f64;
            let mut sqq = 0.0f64;
            let mut sw = 0.0f64;
            let mut sqw = 0.0f64;
            for i in 0..ASYM64_WEIGHTS {
                let qi = q[i] as f64;
                let wi = chunk[i] as f64;
                sq += qi;
                sqq += qi * qi;
                sw += wi;
                sqw += qi * wi;
            }
            let denom = n as f64 * sqq - sq * sq;
            if denom.abs() < 1e-9 {
                break;
            }
            let nd = (n as f64 * sqw - sq * sw) / denom;
            let nm = (sw - nd * sq) / n as f64;
            if !nd.is_finite() || nd <= 0.0 || !nm.is_finite() {
                break;
            }
            // stop if the solution has converged in f16 storage
            let (cur_d, cur_m) = (f32_to_f16_bits(d), f32_to_f16_bits(m));
            d = nd as f32;
            m = nm as f32;
            if f32_to_f16_bits(d) == cur_d && f32_to_f16_bits(m) == cur_m {
                break;
            }
        }
        // final quantization against the *stored* (f16) scale and minimum
        let d_bits = f32_to_f16_bits(d.max(0.0));
        let m_bits = f32_to_f16_bits(m);
        let d_q = f16_bits_to_f32(d_bits);
        let m_q = f16_bits_to_f32(m_bits);
        let mut qs = [0u8; 32];
        for (i, &v) in chunk.iter().enumerate() {
            let qi = if d_q > 0.0 {
                (((v - m_q) / d_q).round().clamp(0.0, 15.0)) as u8
            } else {
                0
            };
            if i % 2 == 0 {
                qs[i / 2] |= qi;
            } else {
                qs[i / 2] |= qi << 4;
            }
        }
        out.extend_from_slice(
            &VrcAsym64Block {
                d: d_bits,
                m: m_bits,
                qs,
            }
            .to_bytes(),
        );
    }
    Ok(out)
}

/// Symmetric 64-element INT4 (scale only, no minimum): 34 bytes, 4.25 bpw.
/// Present so the asymmetric claim can be compared against the symmetric ceiling on the
/// same data instead of being asserted from a quoted number.
pub fn quantize_sym64(w: &[f32]) -> Result<Vec<u8>, String> {
    if !w.len().is_multiple_of(ASYM64_WEIGHTS) {
        return Err(format!(
            "sym64 needs a multiple of {} weights",
            ASYM64_WEIGHTS
        ));
    }
    let mut out = Vec::with_capacity(w.len() / ASYM64_WEIGHTS * SYM64_BYTES);
    for chunk in w.as_chunks::<ASYM64_WEIGHTS>().0 {
        let amax = chunk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let d = if amax > 0.0 { amax / 7.0 } else { 0.0 };
        let d_bits = f32_to_f16_bits(d);
        let d_q = f16_bits_to_f32(d_bits);
        out.extend_from_slice(&d_bits.to_le_bytes());
        let mut qs = [0u8; 32];
        for (i, &v) in chunk.iter().enumerate() {
            let q = if d_q > 0.0 {
                (v / d_q).round().clamp(-8.0, 7.0) as i8
            } else {
                0
            };
            let nib = (q & 0x0f) as u8;
            if i % 2 == 0 {
                qs[i / 2] |= nib;
            } else {
                qs[i / 2] |= nib << 4;
            }
        }
        out.extend_from_slice(&qs);
    }
    Ok(out)
}

pub fn dequantize_sym64(bytes: &[u8], out: &mut Vec<f32>) {
    let blocks = bytes.len() / SYM64_BYTES;
    out.clear();
    out.reserve(blocks * ASYM64_WEIGHTS);
    for b in 0..blocks {
        let base = b * SYM64_BYTES;
        let d = f16_bits_to_f32(u16::from_le_bytes([bytes[base], bytes[base + 1]]));
        let mut buf = [0.0f32; ASYM64_WEIGHTS];
        for i in 0..ASYM64_WEIGHTS {
            let byte = bytes[base + 2 + i / 2];
            let nib = if i % 2 == 0 { byte & 0x0f } else { byte >> 4 };
            // sign-extend 4-bit two's complement
            let q = if nib & 0x08 != 0 {
                (nib as i32) - 16
            } else {
                nib as i32
            };
            buf[i] = d * q as f32;
        }
        out.extend_from_slice(&buf);
    }
}

/// Cosine similarity, computed in f64 accumulation to keep the verdict independent of
/// the f32 rounding of the vectors themselves.
pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let x = a[i] as f64;
        let y = b[i] as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::math::f16 as versorc_core_f16;

    #[test]
    fn block_is_36_bytes_and_4_5_bpw() {
        assert_eq!(std::mem::size_of::<VrcAsym64Block>(), 36);
        assert_eq!(ASYM64_BYTES, 36);
        assert!((ASYM64_BPW - 4.5).abs() < 1e-12);
        let b = VrcAsym64Block {
            d: 0,
            m: 0,
            qs: [0; 32],
        };
        assert_eq!(b.to_bytes().len(), 36);
        assert_eq!(VrcAsym64Block::from_bytes(&b.to_bytes()), b);
    }

    #[test]
    fn f16_roundtrip_is_exact_for_representable_values_and_monotone() {
        // exactly representable in IEEE-754 half (powers of two, and the f16 max)
        for v in [
            0.0f32,
            1.0,
            -1.0,
            0.5,
            0.25,
            2.0,
            0.0009765625,
            65504.0,
            -65504.0,
        ] {
            let back = f16_bits_to_f32(f32_to_f16_bits(v));
            assert_eq!(back, v, "f16 roundtrip lost {v}");
        }
        // values that are NOT representable must round to the nearest half-precision
        // value: 0.001 -> 0.0010004044 is correct, not a defect. The bound is half an
        // ulp of f16, i.e. 2^-11 relative.
        for v in [0.001f32, 0.1, 1.0 / 3.0, 12345.678, -7.77] {
            let back = f16_bits_to_f32(f32_to_f16_bits(v));
            assert!(back.is_finite());
            let rel = ((back - v) / v).abs();
            assert!(
                rel <= 2f32.powi(-11),
                "{v} -> {back} (rel {rel:e}) exceeds half an f16 ulp"
            );
        }
        // Below the f16 normal minimum (2^-14 = 6.1035e-5) the grid is absolute, so a
        // relative bound is meaningless: IEEE only guarantees half a subnormal ulp (2^-25).
        for v in [1.5e-7f32, -3.0e-8, 6.0e-5] {
            let back = f16_bits_to_f32(f32_to_f16_bits(v));
            let abs_err = (back - v).abs();
            assert!(
                abs_err <= 2f32.powi(-25),
                "subnormal {v:e} -> {back:e} (abs {abs_err:e}) exceeds half a subnormal ulp"
            );
        }
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)).is_infinite());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    }

    /// The repo already ships `crate::core::math::f16`, but its software path truncates
    /// (`mant >> 13`) while the F16C path rounds to nearest even, so it produces different
    /// bits depending on the host CPU. A quantizer must emit identical bytes everywhere,
    /// which is why this module carries its own explicit RNE conversion. This test proves
    /// the two agree on a host with F16C, so the codec is not inventing its own grid.
    #[test]
    fn f16_conversion_agrees_with_the_repo_helper_on_this_host() {
        let mut checked = 0u32;
        for i in 0..4096u32 {
            // walk magnitudes that actually occur as scales and minima
            let v = (i as f32 - 2048.0) / 512.0;
            let mine = f32_to_f16_bits(v);
            let theirs = versorc_core_f16::f32_to_f16(v);
            if std::arch::is_x86_feature_detected!("f16c") {
                assert_eq!(
                    mine, theirs,
                    "RNE mismatch at {v}: {mine:#06x} vs {theirs:#06x}"
                );
                checked += 1;
            }
        }
        if checked > 0 {
            println!("f16 cross-check: {checked} values identical to math::f16 on an F16C host");
        }
    }

    #[test]
    fn geometry_divides_exactly_with_zero_padding() {
        assert_eq!(1408 % ASYM64_WEIGHTS, 0);
        assert_eq!(2048 % ASYM64_WEIGHTS, 0);
        assert_eq!(1408 / ASYM64_WEIGHTS, 22);
        assert_eq!(2048 / ASYM64_WEIGHTS, 32);
        // Expected packed byte size for down_exps projections
        assert_eq!(asym64_size(2048 * 1408).unwrap(), 1_622_016);
        // and the Q8_0 baseline it replaces
        assert_eq!((2048 * 1408 / 32) * 34, 3_063_808);
    }

    #[test]
    fn non_multiple_length_is_rejected_not_padded() {
        assert!(asym64_size(1408).is_ok());
        assert!(asym64_size(1400).is_err());
        assert!(quantize_asym64(&vec![0.0f32; 100]).is_err());
    }

    #[test]
    fn quantize_dequantize_roundtrip_is_close_and_constant_block_is_exact() {
        let w: Vec<f32> = (0..64)
            .map(|i| (i as f32 * 0.37).sin() * 2.5 - 1.25)
            .collect();
        let q = quantize_asym64(&w).unwrap();
        assert_eq!(q.len(), 36);
        let mut back = Vec::new();
        dequantize_asym64(&q, &mut back);
        // a 4-bit block quantizes to a grid one (max-min)/15 step wide, so the honest
        // bound is a per-element one, not a cosine that flatters short blocks
        let w_min = w.iter().cloned().fold(f32::INFINITY, f32::min);
        let w_max = w.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let step = (w_max - w_min) / 15.0;
        let max_err = w
            .iter()
            .zip(&back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= step * 1.001,
            "max err {max_err} exceeds one quantization step {step}"
        );
        let c = cosine(&w, &back);
        assert!(c > 0.995, "cosine after roundtrip {c}");
        let flat = vec![3.25f32; 64];
        let qf = quantize_asym64(&flat).unwrap();
        let mut bf = Vec::new();
        dequantize_asym64(&qf, &mut bf);
        for v in &bf {
            assert!((*v - 3.25).abs() < 1e-3, "constant block {v}");
        }
    }

    #[test]
    fn fused_dot_equals_materialised_dot() {
        let w: Vec<f32> = (0..1408)
            .map(|i| ((i * 7 % 101) as f32 / 50.0) - 1.0)
            .collect();
        let x: Vec<f32> = (0..1408)
            .map(|i| ((i * 13 % 97) as f32 / 40.0) - 1.2)
            .collect();
        let bytes = quantize_asym64(&w).unwrap();
        let sums = block_sums(&x);
        let fused = dot_row_asym64(&bytes, &x, &sums);
        let mut deq = Vec::new();
        dequantize_asym64(&bytes, &mut deq);
        let materialised: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
        let denom = materialised.abs().max(1e-6);
        assert!(
            (fused - materialised).abs() / denom < 1e-5,
            "fused {fused} vs materialised {materialised}"
        );
    }

    #[test]
    fn fused_matvec_asym64_parity() {
        let rows = 4;
        let cols = 128;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 17 % 103) as f32 / 50.0) - 1.0)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 19 % 97) as f32 / 40.0) - 1.2)
            .collect();

        let bytes = quantize_asym64(&w).unwrap();
        let mut out = vec![0.0f32; rows];
        matvec_asym64_auto(&bytes, rows, cols, &x, &mut out);

        for r in 0..rows {
            let row_bytes = &bytes[r * (cols / ASYM64_WEIGHTS * ASYM64_BYTES)
                ..(r + 1) * (cols / ASYM64_WEIGHTS * ASYM64_BYTES)];
            let mut deq = Vec::new();
            dequantize_asym64(row_bytes, &mut deq);
            let expected: f32 = deq.iter().zip(&x).map(|(a, b)| a * b).sum();
            let denom = expected.abs().max(1e-6);
            assert!(
                (out[r] - expected).abs() / denom < 1e-4,
                "row {r}: out {} vs expected {}",
                out[r],
                expected
            );
        }
    }
}
