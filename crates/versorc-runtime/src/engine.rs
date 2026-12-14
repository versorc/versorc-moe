// ============================================================================
// VERSORC-RUNTIME: UNIFIED VRC EXECUTION ENGINE & ASYMMETRIC DISPATCHER
// License: Apache-2.0
// ============================================================================

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::path::Path;

#[cfg(feature = "experimental_collapse")]
use versorc_core::archive_legacy::access_collapse::{collapse_sparse_reads, MemoryBurstRange};
use versorc_core::hal::vulkan::{VulkanHotStratumExecutor, VulkanInt4Executor};
use versorc_core::quant::{
    int8_dot_blocks, quantize_activation_blocks, saxpy_i8_to_f32, saxpy_int4_nibbles,
    u2_dot_blocks_w, unpack_2bit_row, ACT_BLOCK,
};
use versorc_core::vrc::{
    VrcColdPayloadHeader, VrcError, VrcMmapModel, COLD_ENCODING_INT8_2BIT_INT4, HOT_BLOCK_MAGIC,
    HOT_HEADER_BYTES, HOT_LAYOUT_INT4, HOT_LAYOUT_INT8,
};

// ============================================================================
// v2 STRATUM KERNELS: INT8 activations x INT8 (hot) / 2-bit (cold) weights
// ============================================================================

/// Parsed INT8 hot-stratum block (`HOT8` header, per-row f32 scales, i8 rows).
struct HotStratum<'a> {
    n_hot: usize,
    d_model: usize,
    layout: u32,
    gate_scales: &'a [f32],
    up_scales: &'a [f32],
    down_scales: &'a [f32],
    gate: &'a [u8],
    up: &'a [u8],
    down: &'a [u8],
}

impl HotStratum<'_> {
    #[inline]
    fn bytes_per_row(&self) -> usize {
        if self.layout == HOT_LAYOUT_INT4 {
            self.d_model / 2
        } else {
            self.d_model
        }
    }
}

/// Expands an INT4 row (low nibble first) into one i8 per weight.
#[inline]
pub fn unpack_int4_row(src: &[u8], out: &mut [i8], d_model: usize) {
    let half = d_model / 2;
    for i in 0..half {
        let byte = src[i];
        out[2 * i] = (((byte & 0x0F) << 4) as i8) >> 4;
        out[2 * i + 1] = ((byte & 0xF0) as i8) >> 4;
    }
}

fn parse_hot_block(raw: &[u8]) -> Result<HotStratum<'_>, String> {
    if raw.len() < HOT_HEADER_BYTES {
        return Err(format!(
            "hot stratum block is {} B, smaller than the {} B header",
            raw.len(),
            HOT_HEADER_BYTES
        ));
    }
    let read_u32 = |range: std::ops::Range<usize>| -> Result<u32, String> {
        let bytes: [u8; 4] = raw
            .get(range)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| "hot stratum header truncated".to_string())?;
        Ok(u32::from_le_bytes(bytes))
    };
    let magic = read_u32(0..4)?;
    if magic != HOT_BLOCK_MAGIC {
        return Err(format!(
            "hot stratum magic {:?} is not HOT8: this container uses the legacy FP16 layout. \
             Recompile it with the current `versorc-ai compile`.",
            &raw[0..4]
        ));
    }
    let n_hot = read_u32(4..8)? as usize;
    let d_model = read_u32(8..12)? as usize;
    let flags = read_u32(12..16)?;
    if flags != HOT_LAYOUT_INT8 && flags != HOT_LAYOUT_INT4 {
        return Err(format!(
            "hot stratum layout flag {} is not INT8 ({}) or INT4 ({})",
            flags, HOT_LAYOUT_INT8, HOT_LAYOUT_INT4
        ));
    }
    if flags == HOT_LAYOUT_INT4 && !d_model.is_multiple_of(2) {
        return Err(format!(
            "hot stratum is INT4 packed but d_model {} is odd",
            d_model
        ));
    }

    let scales_len = n_hot
        .checked_mul(3)
        .ok_or_else(|| "hot stratum scales_len overflow".to_string())?;
    let scales_bytes = scales_len
        .checked_mul(4)
        .ok_or_else(|| "hot stratum scales_bytes overflow".to_string())?;
    let bytes_per_row = if flags == HOT_LAYOUT_INT4 {
        d_model / 2
    } else {
        d_model
    };
    let stride = n_hot
        .checked_mul(bytes_per_row)
        .ok_or_else(|| "hot stratum stride overflow".to_string())?;
    let data_len = stride
        .checked_mul(3)
        .ok_or_else(|| "hot stratum data_len overflow".to_string())?;
    let data_offset = HOT_HEADER_BYTES
        .checked_add(scales_bytes)
        .ok_or_else(|| "hot stratum data_offset overflow".to_string())?;
    let needed = data_offset
        .checked_add(data_len)
        .ok_or_else(|| "hot stratum total byte size overflow".to_string())?;
    if raw.len() < needed {
        return Err(format!(
            "hot stratum is truncated: {} B < {} B required for n_hot={} d_model={}",
            raw.len(),
            needed,
            n_hot,
            d_model
        ));
    }
    let scales_addr = (raw.as_ptr() as usize)
        .checked_add(HOT_HEADER_BYTES)
        .ok_or_else(|| "hot stratum address overflow".to_string())?;
    if !scales_addr.is_multiple_of(64) {
        return Err(format!(
            "hot stratum payload is not 64-byte aligned (base 0x{:x} + {} B header); \
             recompile the container with the current `versorc-ai compile`",
            raw.as_ptr() as usize,
            HOT_HEADER_BYTES
        ));
    }

    // SAFETY: `raw.len() >= needed` (verified with checked arithmetic) and `scales_addr % 64 == 0`
    // (which satisfies `align_of::<f32>() == 4`), so both slices lie within `raw`.
    let scales_ptr = unsafe { raw.as_ptr().add(HOT_HEADER_BYTES) as *const f32 };
    let data_ptr = unsafe { raw.as_ptr().add(data_offset) };
    unsafe {
        let scales = std::slice::from_raw_parts(scales_ptr, scales_len);
        let data = std::slice::from_raw_parts(data_ptr, data_len);
        Ok(HotStratum {
            n_hot,
            d_model,
            layout: flags,
            gate_scales: &scales[0..n_hot],
            up_scales: &scales[n_hot..2 * n_hot],
            down_scales: &scales[2 * n_hot..3 * n_hot],
            gate: &data[0..stride],
            up: &data[stride..2 * stride],
            down: &data[2 * stride..3 * stride],
        })
    }
}

#[inline(always)]
fn fast_exp(x: f32) -> f32 {
    let x_clamped = x.clamp(-87.0, 87.0);
    let y = x_clamped * std::f32::consts::LOG2_E;
    let n = (y + if y >= 0.0 { 0.5 } else { -0.5 }) as i32;
    let f = y - n as f32;
    const C1: f32 = std::f32::consts::LN_2;
    const C2: f32 = 0.240_226_5;
    const C3: f32 = 0.05550411;
    const C4: f32 = 0.00961813;
    const C5: f32 = 0.00133336;
    let p = 1.0 + f * (C1 + f * (C2 + f * (C3 + f * (C4 + f * C5))));
    let two_n = f32::from_bits(((n + 127) as u32) << 23);
    p * two_n
}

/// Fixed neuron partition for the multithreaded INT4 hot stratum. Fixed (not
/// pool-sized) so results stay bit-identical across runs and machines.
const HOT_CHUNKS: usize = 16;

#[inline(always)]
fn silu(x: f32) -> f32 {
    if x <= -10.0 {
        0.0
    } else if x >= 10.0 {
        x
    } else {
        x / (1.0 + fast_exp(-x))
    }
}

#[inline(always)]
#[cfg(feature = "experimental_collapse")]
unsafe fn prefetch_cache_line_hint(ptr: *const u8, bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        let lines = (bytes + 63) / 64;
        for l in 0..lines {
            _mm_prefetch(ptr.add(l * 64) as *const i8, _MM_HINT_T1);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
        let _ = bytes;
    }
}

#[inline(always)]
#[cfg(feature = "experimental_collapse")]
unsafe fn prefetch_cache_line_hint_nta(ptr: *const u8, bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        let lines = (bytes + 63) / 64;
        for l in 0..lines {
            _mm_prefetch(ptr.add(l * 64) as *const i8, _MM_HINT_NTA);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
        let _ = bytes;
    }
}

/// AVX2 Micro-kernel for W_down (down_mode = 1).
/// Unpacks 2 weights per byte (bits 0..1 = q0, bits 2..3 = q1) and executes exact fused SAXPY.
///
/// # Safety
///
/// Requires x86_64 `avx2` and `fma` CPU features and `packed_bytes.len() * 2 >= y_out.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn saxpy_e8_down_avx2(
    alpha: f32,
    packed_bytes: &[u8], // d_model / 2 bytes
    y_out: &mut [f32],   // d_model floats
) {
    let d_model = y_out.len();
    debug_assert!(packed_bytes.len() * 2 >= d_model);

    // Scale alpha by 0.5 so that levels {-1.5, -0.5, +0.5, +1.5}
    // are exactly represented by odd integers {-3, -1, +1, +3}
    let v_alpha_half = _mm256_set1_ps(alpha * 0.5);

    // 4-level LUT in i8: index 0 -> -3, 1 -> -1, 2 -> +1, 3 -> +3
    let lut_256 = _mm256_setr_epi8(
        -3, -1, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3, -1, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0,
    );

    let mut in_ptr = packed_bytes.as_ptr();
    let mut out_ptr = y_out.as_mut_ptr();

    let chunks = d_model / 32;
    let mask_2bit_128 = _mm_set1_epi8(0x03);

    for _ in 0..chunks {
        let raw_128 = _mm_loadu_si128(in_ptr as *const __m128i);
        // Extract q0 (bits 0..1) and q1 (bits 2..3) with strict 8-bit masking to prevent 16-bit word shift overflow
        let q0 = _mm_and_si128(raw_128, mask_2bit_128);
        let q1 = _mm_and_si128(_mm_srli_epi16(raw_128, 2), mask_2bit_128);

        // Interleave [q0_0, q1_0, q0_1, q1_1, ...] preserving sequential order 0..31
        let unpacked_lo = _mm_unpacklo_epi8(q0, q1);
        let unpacked_hi = _mm_unpackhi_epi8(q0, q1);
        let indices = _mm256_set_m128i(unpacked_hi, unpacked_lo);

        // Translates {0, 1, 2, 3} -> {-3, -1, +1, +3} in 1 cycle via VPSHUFB
        let vals_i8 = _mm256_shuffle_epi8(lut_256, indices);

        let lo_128 = _mm256_castsi256_si128(vals_i8);
        let hi_128 = _mm256_extracti128_si256(vals_i8, 1);

        // Sub-block 0..8
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_128));
        let y0 = _mm256_loadu_ps(out_ptr);
        _mm256_storeu_ps(out_ptr, _mm256_fmadd_ps(v_alpha_half, f0, y0));

        // Sub-block 8..16
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_128, 8)));
        let y1 = _mm256_loadu_ps(out_ptr.add(8));
        _mm256_storeu_ps(out_ptr.add(8), _mm256_fmadd_ps(v_alpha_half, f1, y1));

        // Sub-block 16..24
        let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_128));
        let y2 = _mm256_loadu_ps(out_ptr.add(16));
        _mm256_storeu_ps(out_ptr.add(16), _mm256_fmadd_ps(v_alpha_half, f2, y2));

        // Sub-block 24..32
        let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_128, 8)));
        let y3 = _mm256_loadu_ps(out_ptr.add(24));
        _mm256_storeu_ps(out_ptr.add(24), _mm256_fmadd_ps(v_alpha_half, f3, y3));

        in_ptr = in_ptr.add(16);
        out_ptr = out_ptr.add(32);
    }

    let remainder_start = chunks * 32;
    for idx in remainder_start..d_model {
        let b_idx = idx / 2;
        let is_odd = (idx % 2) != 0;
        let byte = *packed_bytes.get_unchecked(b_idx);
        let q = if is_odd {
            (byte >> 2) & 0x03
        } else {
            byte & 0x03
        };
        let w = (q as f32) - 1.5;
        *y_out.get_unchecked_mut(idx) += alpha * w;
    }
}

/// Dual-dot product AVX2 microkernel: computes dot(x, w_g) and dot(x, w_u) concurrently.
/// Loads x vector once per 8 floats, reducing L1d bandwidth by 2x.
///
/// # Safety
///
/// Requires `avx2` + `fma` and valid readable `x`, `w_g`, `w_u` slices of at least `len` `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f32_dual_avx2(
    x: *const f32,
    w_g: *const f32,
    w_u: *const f32,
    len: usize,
) -> (f32, f32) {
    let chunks = len / 8;
    let mut v_g = _mm256_setzero_ps();
    let mut v_u = _mm256_setzero_ps();
    for i in 0..chunks {
        let off = i * 8;
        let vx = _mm256_loadu_ps(x.add(off));
        let vg = _mm256_loadu_ps(w_g.add(off));
        let vu = _mm256_loadu_ps(w_u.add(off));
        v_g = _mm256_fmadd_ps(vx, vg, v_g);
        v_u = _mm256_fmadd_ps(vx, vu, v_u);
    }
    let mut arr_g = [0.0f32; 8];
    let mut arr_u = [0.0f32; 8];
    _mm256_storeu_ps(arr_g.as_mut_ptr(), v_g);
    _mm256_storeu_ps(arr_u.as_mut_ptr(), v_u);
    let mut g =
        arr_g[0] + arr_g[1] + arr_g[2] + arr_g[3] + arr_g[4] + arr_g[5] + arr_g[6] + arr_g[7];
    let mut u =
        arr_u[0] + arr_u[1] + arr_u[2] + arr_u[3] + arr_u[4] + arr_u[5] + arr_u[6] + arr_u[7];
    for i in (chunks * 8)..len {
        let xi = *x.add(i);
        g += xi * *w_g.add(i);
        u += xi * *w_u.add(i);
    }
    (g, u)
}

/// Single dot product AVX2 microkernel.
///
/// # Safety
///
/// Requires `avx2` + `fma` and valid readable `a` and `b` buffers of at least `len` `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, len: usize) -> f32 {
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

/// Vectorized SAXPY accumulation: y[i] += alpha * w[i] using AVX2 FMA.
///
/// # Safety
///
/// Requires `avx2` + `fma` and valid readable `w` and writable non-overlapping `y` buffers of at least `len` `f32` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn saxpy_f32_avx2(alpha: f32, w: *const f32, y: *mut f32, len: usize) {
    let v_alpha = _mm256_set1_ps(alpha);
    let chunks = len / 8;
    for i in 0..chunks {
        let off = i * 8;
        let vw = _mm256_loadu_ps(w.add(off));
        let vy = _mm256_loadu_ps(y.add(off));
        let vres = _mm256_fmadd_ps(v_alpha, vw, vy);
        _mm256_storeu_ps(y.add(off), vres);
    }
    for i in (chunks * 8)..len {
        *y.add(i) += alpha * *w.add(i);
    }
}

/// Dual-dot product AVX2 + F16C microkernel: computes dot(x, w_g) and dot(x, w_u) from packed FP16 weights.
/// Halves DRAM and cache bus traffic by 2x while expanding directly into 256-bit YMM registers.
///
/// # Safety
///
/// Requires `avx2` + `fma` + `f16c` and valid readable `x`, `w_g`, `w_u` buffers of at least `len` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_f16_dual_avx2(
    x: *const f32,
    w_g: *const u16,
    w_u: *const u16,
    len: usize,
) -> (f32, f32) {
    let chunks = len / 8;
    let mut v_g = _mm256_setzero_ps();
    let mut v_u = _mm256_setzero_ps();
    for i in 0..chunks {
        let off = i * 8;
        let vx = _mm256_loadu_ps(x.add(off));
        let hg = _mm_loadu_si128(w_g.add(off) as *const __m128i);
        let hu = _mm_loadu_si128(w_u.add(off) as *const __m128i);
        let vg = _mm256_cvtph_ps(hg);
        let vu = _mm256_cvtph_ps(hu);
        v_g = _mm256_fmadd_ps(vx, vg, v_g);
        v_u = _mm256_fmadd_ps(vx, vu, v_u);
    }
    let mut arr_g = [0.0f32; 8];
    let mut arr_u = [0.0f32; 8];
    _mm256_storeu_ps(arr_g.as_mut_ptr(), v_g);
    _mm256_storeu_ps(arr_u.as_mut_ptr(), v_u);
    let mut g =
        arr_g[0] + arr_g[1] + arr_g[2] + arr_g[3] + arr_g[4] + arr_g[5] + arr_g[6] + arr_g[7];
    let mut u =
        arr_u[0] + arr_u[1] + arr_u[2] + arr_u[3] + arr_u[4] + arr_u[5] + arr_u[6] + arr_u[7];
    for i in (chunks * 8)..len {
        let xi = *x.add(i);
        g += xi * versorc_core::math::f16::f16_to_f32(*w_g.add(i));
        u += xi * versorc_core::math::f16::f16_to_f32(*w_u.add(i));
    }
    (g, u)
}

/// Vectorized SAXPY accumulation with FP16 weights: y[i] += alpha * w[i] using AVX2 + F16C.
///
/// # Safety
///
/// Requires `avx2` + `fma` + `f16c` and valid readable `w` and writable non-overlapping `y` buffers of at least `len` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn saxpy_f16_avx2(alpha: f32, w: *const u16, y: *mut f32, len: usize) {
    let v_alpha = _mm256_set1_ps(alpha);
    let chunks = len / 8;
    for i in 0..chunks {
        let off = i * 8;
        let hw = _mm_loadu_si128(w.add(off) as *const __m128i);
        let vw = _mm256_cvtph_ps(hw);
        let vy = _mm256_loadu_ps(y.add(off));
        let vres = _mm256_fmadd_ps(v_alpha, vw, vy);
        _mm256_storeu_ps(y.add(off), vres);
    }
    for i in (chunks * 8)..len {
        *y.add(i) += alpha * versorc_core::math::f16::f16_to_f32(*w.add(i));
    }
}

/// Pre-allocated 64-byte-aligned scratchpad for zero-allocation hot-path execution.
#[repr(C, align(64))]
pub struct RuntimeScratchpad {
    pub ridge_scores: Vec<f32>,
    pub hot_hidden: Vec<f32>,
    pub indexed_scores: Vec<(usize, f32)>,
    pub active_clusters: Vec<usize>,
    pub x_bits: Vec<u64>,
    /// Layer input expressed in the container's rotated basis.
    pub x_rot: Vec<f32>,
    /// Scratch used to expand one INT4 hot row into i8 lanes.
    pub hot_row: Vec<i8>,
    /// GPU hot-stratum output, accumulated into the layer output.
    pub hot_out: Vec<f32>,
    /// Per-chunk i8 row scratch for the multithreaded hot stratum.
    hot_rows: Vec<i8>,
    /// Per-chunk partial outputs, folded in chunk order.
    hot_partials: Vec<f32>,
    /// INT8-quantized activation for the current layer (v2 kernels).
    pub x_i8: Vec<i8>,
    /// Per-32-block activation scales (Q8-style).
    pub x_scales: Vec<f32>,
    /// Per-32-block integer activation sums (for the 2-bit DC term).
    pub x_sums: Vec<i32>,
    /// Unpacked 2-bit cold codes for one row (reused, zero-allocation).
    pub codes_buf: Vec<u8>,
    pub lookahead_scores: Vec<(usize, f32)>,
}

impl RuntimeScratchpad {
    pub fn new(d_model: usize, max_hot: usize, max_cold_clusters: usize) -> Self {
        let words_per_row = d_model.div_ceil(64);
        Self {
            ridge_scores: vec![0.0f32; max_cold_clusters],
            hot_hidden: vec![0.0f32; max_hot],
            indexed_scores: vec![(0usize, 0.0f32); max_cold_clusters],
            active_clusters: vec![0usize; max_cold_clusters],
            x_bits: vec![0u64; words_per_row],
            x_rot: vec![0.0f32; d_model],
            hot_row: vec![0i8; d_model],
            hot_out: vec![0.0f32; d_model],
            hot_rows: vec![0i8; HOT_CHUNKS * d_model],
            hot_partials: vec![0.0f32; HOT_CHUNKS * d_model],
            x_i8: vec![0i8; d_model],
            x_scales: vec![1.0f32; d_model.div_ceil(ACT_BLOCK)],
            x_sums: vec![0i32; d_model.div_ceil(ACT_BLOCK)],
            codes_buf: vec![0u8; d_model],
            lookahead_scores: vec![(0usize, 0.0f32); max_cold_clusters],
        }
    }
}

/// State and cache for a single layer during inference.
pub struct VrcRuntimeLayer {
    pub layer_idx: u32,
    pub num_clusters: u32,
    pub hot_neurons_count: u32,
    pub cold_clusters_count: u32,
    pub iir_lambda: f32,
    /// Temporal hysteresis state for each cluster s_t = lambda * s_{t-1} + (1 - lambda) * e_t
    pub thermal_states: Vec<f32>,
}

impl VrcRuntimeLayer {
    pub fn new(
        layer_idx: u32,
        num_clusters: u32,
        hot_neurons_count: u32,
        cold_clusters_count: u32,
        iir_lambda: f32,
    ) -> Self {
        Self {
            layer_idx,
            num_clusters,
            hot_neurons_count,
            cold_clusters_count,
            iir_lambda,
            thermal_states: vec![0.0f32; cold_clusters_count.max(num_clusters) as usize],
        }
    }

    /// Updates IIR state for each cluster given instantaneous excitation e_t
    #[inline]
    pub fn update_thermal_states(&mut self, instantaneous_scores: &[f32]) {
        let lambda = self.iir_lambda;
        let one_minus_lambda = 1.0 - lambda;
        for (i, &e_t) in instantaneous_scores.iter().enumerate() {
            if i < self.thermal_states.len() {
                self.thermal_states[i] = lambda * self.thermal_states[i] + one_minus_lambda * e_t;
            }
        }
    }
}

/// Microsecond timing telemetry breakdown for a single layer forward execution.
#[derive(Debug, Clone, Copy, Default)]
pub struct LayerTimingBreakdown {
    pub ridge_score_us: f64,
    /// Cold neurons skipped by the dynamic sparsity gate this token.
    pub skipped_cold_neurons: u32,
    /// Cold neurons the layer contains.
    pub total_cold_neurons: u32,
    pub lookahead_prefetch_us: f64,
    pub hot_projection_us: f64,
    pub cold_projection_us: f64,
    pub total_us: f64,
}

/// Cycles-per-microsecond helper (serialising-free; only used for ratios).
#[inline(always)]
fn tsc_now() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// Per-layer sub-stage timing breakdown. Only populated while substage
/// profiling is enabled (`set_substage_profiling(true)`); values accumulate
/// across every `forward_layer_profiled` call until `reset_substage_profile`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SubStageProfile {
    pub router_us: f64,
    pub prefetch_us: f64,
    pub ip_rht_us: f64,
    pub act_quant_us: f64,
    pub hot_cpu_us: f64,
    pub hot_gpu_us: f64,
    pub gpu_copy_in_us: f64,
    pub gpu_submit_us: f64,
    pub gpu_host_wait_us: f64,
    pub gpu_shader_us: f64,
    pub gpu_copy_out_us: f64,
    pub cold_gate_up_us: f64,
    pub cold_silu_mul_us: f64,
    pub cold_down_us: f64,
    pub total_us: f64,
}

impl SubStageProfile {
    pub fn add(&mut self, o: &Self) {
        self.router_us += o.router_us;
        self.prefetch_us += o.prefetch_us;
        self.ip_rht_us += o.ip_rht_us;
        self.act_quant_us += o.act_quant_us;
        self.hot_cpu_us += o.hot_cpu_us;
        self.hot_gpu_us += o.hot_gpu_us;
        self.gpu_copy_in_us += o.gpu_copy_in_us;
        self.gpu_submit_us += o.gpu_submit_us;
        self.gpu_host_wait_us += o.gpu_host_wait_us;
        self.gpu_shader_us += o.gpu_shader_us;
        self.gpu_copy_out_us += o.gpu_copy_out_us;
        self.cold_gate_up_us += o.cold_gate_up_us;
        self.cold_silu_mul_us += o.cold_silu_mul_us;
        self.cold_down_us += o.cold_down_us;
        self.total_us += o.total_us;
    }

    /// Scales every field by `1/n` (use to turn accumulated sums into per-layer means).
    pub fn scaled(&self, n: f64) -> Self {
        let k = if n > 0.0 { 1.0 / n } else { 0.0 };
        Self {
            router_us: self.router_us * k,
            prefetch_us: self.prefetch_us * k,
            ip_rht_us: self.ip_rht_us * k,
            act_quant_us: self.act_quant_us * k,
            hot_cpu_us: self.hot_cpu_us * k,
            hot_gpu_us: self.hot_gpu_us * k,
            gpu_copy_in_us: self.gpu_copy_in_us * k,
            gpu_submit_us: self.gpu_submit_us * k,
            gpu_host_wait_us: self.gpu_host_wait_us * k,
            gpu_shader_us: self.gpu_shader_us * k,
            gpu_copy_out_us: self.gpu_copy_out_us * k,
            cold_gate_up_us: self.cold_gate_up_us * k,
            cold_silu_mul_us: self.cold_silu_mul_us * k,
            cold_down_us: self.cold_down_us * k,
            total_us: self.total_us * k,
        }
    }
}

/// Where the hot stratum should execute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceTarget {
    /// CPU AVX2 kernels only.
    Cpu,
    /// Prefer an integrated GPU (UMA shared memory).
    Igpu,
    /// Prefer a discrete GPU.
    Dgpu,
    /// Take the first suitable Vulkan compute device.
    Auto,
}

impl DeviceTarget {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(value: &str) -> Result<Self, String> {
        match value.to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "igpu" => Ok(Self::Igpu),
            "dgpu" => Ok(Self::Dgpu),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "unknown device target '{}' (expected cpu | igpu | dgpu | auto)",
                other
            )),
        }
    }

    fn prefer_nvidia(self) -> bool {
        self == Self::Dgpu
    }
}

impl Default for DeviceTarget {
    /// CPU by default: on UMA hardware the INT4 hot dispatch currently costs more
    /// than it saves (hot stratum is ~12% of FFN work). Opt in with
    /// `DeviceTarget::Auto` / `--device igpu|dgpu`.
    fn default() -> Self {
        Self::Cpu
    }
}

/// Builds an INT4 executor for every layer of a v3 container, or explains why
/// it cannot. Borrowing the model for the duration of the call only.
fn try_create_int4_executor(
    model: &versorc_core::vrc::VrcMmapModel,
    d_model: usize,
    n_hot_per_layer: &[u32],
    prefer_nvidia: bool,
) -> Result<VulkanInt4Executor, String> {
    if n_hot_per_layer.is_empty() {
        return Err("container has no layers".to_string());
    }
    let mut blocks: Vec<(&[u8], u32)> = Vec::with_capacity(n_hot_per_layer.len());
    for (l, &n_hot) in n_hot_per_layer.iter().enumerate() {
        let hb = model
            .hot_block_bytes(l)
            .ok_or_else(|| format!("layer {}: no hot block", l))?;
        if n_hot == 0 || hb.len() < HOT_HEADER_BYTES {
            return Err(format!("layer {}: empty hot stratum", l));
        }
        let flags = u32::from_le_bytes(
            hb[12..16]
                .try_into()
                .map_err(|_| format!("layer {}: truncated hot header", l))?,
        );
        if flags != HOT_LAYOUT_INT4 {
            return Err(format!(
                "layer {}: hot layout flag {} is not INT4 ({})",
                l, flags, HOT_LAYOUT_INT4
            ));
        }
        blocks.push((hb, n_hot));
    }
    VulkanInt4Executor::new(d_model, &blocks, prefer_nvidia)
}

/// Dynamic Runtime Engine executing over a memory-mapped .vrc model container.
pub struct VrcRuntimeEngine {
    pub model: VrcMmapModel,
    pub layers: Vec<VrcRuntimeLayer>,
    d_model: usize,
    intermediate_size: usize,
    scratchpad: RuntimeScratchpad,
    /// IP-RHT input rotation shared with the compiler (identity when seed == 0).
    rht: Option<versorc_core::math::ip_rht::IpRht>,
    /// Dynamic sparsity gate: keep cold clusters with
    /// `ridge_score >= mean + sigma * std` for the current token.
    /// `None` (default) evaluates every cold cluster, which is what the v3
    /// containers were calibrated for.
    sparse_gate_sigma: Option<f32>,
    pub vulkan_executor: Option<VulkanHotStratumExecutor>,
    /// GPU executor for v3 INT4 hot strata (validated against CPU at 1e-6).
    vulkan_int4_executor: Option<VulkanInt4Executor>,
    device_target: DeviceTarget,
    substage_profiling: bool,
    tsc_ghz: f64,
    /// Accumulated sub-stage timings (see [`SubStageProfile`]).
    pub last_substage: SubStageProfile,
}

impl VrcRuntimeEngine {
    /// Loads and memory-maps a .vrc container for execution.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, VrcError> {
        let model = VrcMmapModel::open(path)?;
        if model.is_moe() {
            return Err(VrcError::BoundsViolation(
                "MoE .vrc v5 container cannot be opened with dense VrcRuntimeEngine; use DeepSeekModel::open_with_vrc or MoE backend"
            ));
        }
        let header = model.header();
        let total_layers = model.total_layers();
        let mut layers = Vec::with_capacity(total_layers);
        let mut max_hot = 0usize;
        let mut max_cold_clusters = 0usize;

        for l in 0..total_layers {
            if let Some(entry) = model.layer_entry(l) {
                max_hot = max_hot.max(entry.hot_neurons_count as usize);
                max_cold_clusters = max_cold_clusters.max(entry.cold_clusters_count as usize);
                let layer = VrcRuntimeLayer::new(
                    entry.layer_idx,
                    entry.num_clusters,
                    entry.hot_neurons_count,
                    entry.cold_clusters_count,
                    header.iir_lambda,
                );

                layers.push(layer);
            } else {
                return Err(VrcError::BoundsViolation("Layer entry not found in table"));
            }
        }

        let d_model = header.d_model as usize;
        let scratchpad = RuntimeScratchpad::new(d_model, max_hot.max(1), max_cold_clusters.max(1));

        // Attempt to initialize Vulkan 1.3 Compute Pipeline if layer hot blocks are FP16
        let vulkan_executor = if d_model.is_multiple_of(2) && total_layers > 0 {
            let mut layer_hot_blocks = Vec::with_capacity(total_layers);
            let mut all_fp16 = true;
            for (l, layer_desc) in layers.iter().enumerate().take(total_layers) {
                let n_hot = layer_desc.hot_neurons_count as usize;
                let needed = n_hot * d_model * 3;
                if let Some(hb) = model.hot_block_bytes(l) {
                    if n_hot > 0 && hb.len() >= needed * 2 && hb.len() < needed * 4 {
                        layer_hot_blocks.push((&hb[..needed * 2], n_hot as u32));
                    } else if n_hot == 0 {
                        layer_hot_blocks.push((&[][..], 0u32));
                    } else {
                        all_fp16 = false;
                        break;
                    }
                } else {
                    all_fp16 = false;
                    break;
                }
            }
            let mut layer_cold_blocks = Vec::with_capacity(total_layers);
            for l in 0..total_layers {
                if let Some(cold_raw) = model.cold_payload_bytes(l) {
                    if cold_raw.len() >= std::mem::size_of::<VrcColdPayloadHeader>() {
                        let cold_header = unsafe {
                            std::ptr::read_unaligned(
                                cold_raw.as_ptr() as *const VrcColdPayloadHeader
                            )
                        };
                        if cold_header.n_cold > 0 && cold_header.down_mode == 1 {
                            layer_cold_blocks.push((cold_raw, cold_header.n_cold, cold_header));
                        }
                    }
                }
            }
            let cold_blocks_opt = if layer_cold_blocks.len() == total_layers {
                Some(layer_cold_blocks.as_slice())
            } else {
                None
            };

            if all_fp16 {
                VulkanHotStratumExecutor::new_with_cold(
                    d_model,
                    max_hot.max(1),
                    &layer_hot_blocks,
                    cold_blocks_opt,
                    true,
                )
                .ok()
            } else {
                None
            }
        } else {
            None
        };

        // ---- v3 INT4 hot stratum: real GPU dispatch when a device is available ----
        let n_hot_per_layer: Vec<u32> = layers.iter().map(|l| l.hot_neurons_count).collect();
        let mut vulkan_int4_executor: Option<VulkanInt4Executor> = None;
        let device_target = DeviceTarget::default();
        if device_target != DeviceTarget::Cpu {
            match try_create_int4_executor(
                &model,
                d_model,
                &n_hot_per_layer,
                device_target.prefer_nvidia(),
            ) {
                Ok(exec) => {
                    println!(
                        "[Vulkan] Bound INT4 compute executor on {}",
                        exec.device_name
                    );
                    vulkan_int4_executor = Some(exec);
                }
                Err(e) => {
                    println!(
                        "[Runtime] Running CPU AVX2 fallback path (INT4 GPU executor unavailable: {})",
                        e
                    );
                }
            }
        } else {
            println!("[Runtime] Running CPU AVX2 path (device target: cpu)");
        }

        let rht = if header.rotation_seed != 0 {
            Some(versorc_core::math::ip_rht::IpRht::new(
                d_model,
                header.rotation_seed,
            ))
        } else {
            None
        };

        Ok(Self {
            d_model,
            intermediate_size: header.intermediate_size as usize,
            model,
            layers,
            scratchpad,
            rht,
            sparse_gate_sigma: None,
            vulkan_int4_executor,
            device_target,
            substage_profiling: false,
            tsc_ghz: 0.0,
            last_substage: SubStageProfile::default(),
            vulkan_executor,
        })
    }

    /// Raw HOT8 bytes for one layer, as mapped from the container.
    pub fn hot_block(&self, layer: usize) -> Option<&[u8]> {
        self.model.hot_block_bytes(layer)
    }

    /// Switches execution target at runtime.
    ///
    /// `Cpu` drops any GPU executor. `Igpu`/`Dgpu`/`Auto` rebuild the INT4
    /// executor (or the legacy FP16 one) and return an error only when the
    /// request cannot be honoured at all — an absent device is reported by the
    /// returned bool, never by panicking.
    pub fn set_device_target(&mut self, target: DeviceTarget) -> Result<bool, String> {
        self.device_target = target;
        if target == DeviceTarget::Cpu {
            self.vulkan_int4_executor = None;
            self.vulkan_executor = None;
            return Ok(false);
        }

        let n_hot_per_layer: Vec<u32> = self.layers.iter().map(|l| l.hot_neurons_count).collect();
        match try_create_int4_executor(
            &self.model,
            self.d_model,
            &n_hot_per_layer,
            target.prefer_nvidia(),
        ) {
            Ok(exec) => {
                println!(
                    "[Vulkan] Bound INT4 compute executor on {}",
                    exec.device_name
                );
                self.vulkan_int4_executor = Some(exec);
                Ok(true)
            }
            Err(e) => {
                println!(
                    "[Runtime] Running CPU AVX2 fallback path ({}); falling back to the legacy FP16 executor if available",
                    e
                );
                self.vulkan_int4_executor = None;
                let prefer = match target {
                    DeviceTarget::Dgpu => Some(true),
                    DeviceTarget::Igpu => Some(false),
                    _ => None,
                };
                self.set_vulkan_preference(prefer)?;
                Ok(false)
            }
        }
    }

    pub fn device_target(&self) -> DeviceTarget {
        self.device_target
    }

    /// Name of the active GPU device, if any path is bound to the GPU.
    pub fn active_gpu_name(&self) -> Option<&str> {
        if let Some(exec) = &self.vulkan_int4_executor {
            return Some(&exec.device_name);
        }
        self.vulkan_executor
            .as_ref()
            .map(|e| e.device_name.as_str())
    }

    /// Turns sub-stage timing on/off. Enabling calibrates the TSC frequency
    /// once (10 ms sleep) so cycle counts convert to microseconds.
    pub fn set_substage_profiling(&mut self, on: bool) {
        self.substage_profiling = on;
        if on && self.tsc_ghz <= 0.0 {
            let t0 = std::time::Instant::now();
            let c0 = tsc_now();
            std::thread::sleep(std::time::Duration::from_millis(10));
            let c1 = tsc_now();
            let dt = t0.elapsed().as_secs_f64().max(1e-9);
            self.tsc_ghz = ((c1.wrapping_sub(c0)) as f64 / dt) / 1e9;
        }
    }

    pub fn reset_substage_profile(&mut self) {
        self.last_substage = SubStageProfile::default();
    }

    pub fn tsc_ghz(&self) -> f64 {
        self.tsc_ghz
    }

    /// Mutable handle on the bound INT4 executor (callers must check
    /// [`Self::int4_gpu_active`] first).
    pub fn int4_executor_mut(&mut self) -> Option<&mut VulkanInt4Executor> {
        self.vulkan_int4_executor.as_mut()
    }

    /// True when the INT4 GPU hot path is active for this engine.
    pub fn int4_gpu_active(&self) -> bool {
        self.vulkan_int4_executor.is_some()
    }

    /// Enables or disables dynamic cold-cluster gating.
    ///
    /// `None` evaluates every cold cluster (calibrated behaviour). `Some(sigma)`
    /// keeps only clusters whose ridge score for the current token reaches
    /// `mean + sigma * std`; sigma <= 0 is rejected because it would gate out at
    /// least half of the layer and the container's gamma was never calibrated for
    /// a pruned sum.
    /// Enabled only when the `experimental_sparsity` feature is on: the gate was
    /// retired after measuring Recall@20 % = 0.264 (chance = 0.20) and a cosine
    /// cost of 8-20 points for a 2.2-4.6x speedup.
    pub fn set_sparse_gate(&mut self, sigma: Option<f32>) -> Result<(), String> {
        #[cfg(not(feature = "experimental_sparsity"))]
        {
            let _ = sigma;
            Err(
                "dynamic sparsity gating is archived (feature `experimental_sparsity` disabled); \
                 rebuild with --features experimental_sparsity to re-enable"
                    .to_string(),
            )
        }
        #[cfg(feature = "experimental_sparsity")]
        self.set_sparse_gate_inner(sigma)
    }

    #[cfg(feature = "experimental_sparsity")]
    fn set_sparse_gate_inner(&mut self, sigma: Option<f32>) -> Result<(), String> {
        if let Some(s) = sigma {
            if !s.is_finite() || s <= 0.0 {
                return Err(format!(
                    "sparse gate sigma must be finite and > 0 (got {}); \
                     a zero/negative threshold prunes at least half of every layer",
                    s
                ));
            }
            self.sparse_gate_sigma = Some(s);
        } else {
            self.sparse_gate_sigma = None;
        }
        Ok(())
    }

    /// Current dynamic-gating threshold, if enabled.
    pub fn sparse_gate_sigma(&self) -> Option<f32> {
        self.sparse_gate_sigma
    }

    /// Configures the hardware target for the Hot Stratum:
    /// - `None`: Pure CPU AVX2+F16C
    /// - `Some(true)`: Dedicated GPU (NVIDIA RTX via Vulkan 1.3)
    /// - `Some(false)`: Integrated GPU (AMD Radeon UMA via Vulkan 1.3)
    pub fn set_vulkan_preference(&mut self, prefer_nvidia: Option<bool>) -> Result<(), String> {
        match prefer_nvidia {
            None => {
                self.vulkan_executor = None;
                Ok(())
            }
            Some(pref_nv) => {
                let total_layers = self.layers.len();
                let mut layer_hot_blocks = Vec::with_capacity(total_layers);
                let mut max_hot = 1usize;
                for l in 0..total_layers {
                    let n_hot = self.layers[l].hot_neurons_count as usize;
                    max_hot = max_hot.max(n_hot);
                    let needed = n_hot * self.d_model * 3;
                    if let Some(hb) = self.model.hot_block_bytes(l) {
                        if n_hot > 0 && hb.len() >= needed * 2 && hb.len() < needed * 4 {
                            layer_hot_blocks.push((&hb[..needed * 2], n_hot as u32));
                        } else if n_hot == 0 {
                            layer_hot_blocks.push((&[][..], 0u32));
                        } else {
                            return Err("Model hot_block is not in FP16 format".to_string());
                        }
                    } else {
                        return Err("Missing hot_block in .vrc container".to_string());
                    }
                }

                // Collect cold stratum payloads for Vulkan E8 Gosset Lattice GPU compute
                let mut layer_cold_blocks = Vec::with_capacity(total_layers);
                for l in 0..total_layers {
                    if let Some(cold_raw) = self.model.cold_payload_bytes(l) {
                        if cold_raw.len() >= std::mem::size_of::<VrcColdPayloadHeader>() {
                            let cold_header = unsafe {
                                std::ptr::read_unaligned(
                                    cold_raw.as_ptr() as *const VrcColdPayloadHeader
                                )
                            };
                            if cold_header.n_cold > 0 && cold_header.down_mode == 1 {
                                layer_cold_blocks.push((cold_raw, cold_header.n_cold, cold_header));
                            }
                        }
                    }
                }
                let cold_blocks_opt = if layer_cold_blocks.len() == total_layers {
                    Some(layer_cold_blocks.as_slice())
                } else {
                    None
                };

                let exec = VulkanHotStratumExecutor::new_with_cold(
                    self.d_model,
                    max_hot,
                    &layer_hot_blocks,
                    cold_blocks_opt,
                    pref_nv,
                )?;
                self.vulkan_executor = Some(exec);
                Ok(())
            }
        }
    }

    #[inline(always)]
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    #[inline(always)]
    pub fn intermediate_size(&self) -> usize {
        self.intermediate_size
    }

    #[inline(always)]
    pub fn total_layers(&self) -> usize {
        self.layers.len()
    }

    /// Evaluates a single FFN layer: hot static slice + cold dynamic cluster routing.
    /// Result is accumulated directly into `output` with strictly zero heap allocations.
    pub fn forward_layer(
        &mut self,
        layer_idx: usize,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), String> {
        self.forward_layer_profiled(layer_idx, input, output)
            .map(|_| ())
    }

    /// Evaluates a single FFN layer and returns high-resolution microsecond timing telemetry.
    pub fn forward_layer_profiled(
        &mut self,
        layer_idx: usize,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<LayerTimingBreakdown, String> {
        if layer_idx >= self.layers.len() {
            return Err(format!("Layer index {} out of range", layer_idx));
        }
        if input.len() != self.d_model {
            return Err(format!(
                "Input dimension mismatch: expected {}, got {}",
                self.d_model,
                input.len()
            ));
        }
        if output.len() != self.d_model {
            return Err(format!(
                "Output dimension mismatch: expected {}, got {}",
                self.d_model,
                output.len()
            ));
        }

        let t_start = std::time::Instant::now();
        let mut timing = LayerTimingBreakdown::default();

        let total_layers = self.layers.len();
        let cold_clusters = self.layers[layer_idx].cold_clusters_count as usize;
        let _hot_neurons_count = self.layers[layer_idx].hot_neurons_count as usize;

        // 1. Predictive routing via closed-form W_ridge matrix + bias (zero-alloc via scratchpad)
        let t_r0 = std::time::Instant::now();
        if let Some(w_ridge_raw) = self.model.w_ridge_bytes(layer_idx) {
            let float_count = w_ridge_raw.len() / std::mem::size_of::<f32>();
            if cold_clusters > 0
                && float_count >= cold_clusters * self.d_model
                && cold_clusters <= self.scratchpad.ridge_scores.len()
                && (w_ridge_raw.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>())
            {
                let ridge_f32 = unsafe {
                    std::slice::from_raw_parts(w_ridge_raw.as_ptr() as *const f32, float_count)
                };

                #[cfg(target_arch = "x86_64")]
                let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
                #[cfg(not(target_arch = "x86_64"))]
                let has_avx2 = false;

                for c in 0..cold_clusters {
                    let row = &ridge_f32[c * self.d_model..(c + 1) * self.d_model];
                    let mut dot = if has_avx2 {
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            dot_f32_avx2(row.as_ptr(), input.as_ptr(), self.d_model)
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        0.0f32
                    } else {
                        let mut d = 0.0f32;
                        for j in 0..self.d_model {
                            d += row[j] * input[j];
                        }
                        d
                    };
                    if float_count >= cold_clusters * self.d_model + cold_clusters {
                        let bias = ridge_f32[cold_clusters * self.d_model + c];
                        dot += bias;
                    }
                    self.scratchpad.ridge_scores[c] = dot;
                }
                self.layers[layer_idx]
                    .update_thermal_states(&self.scratchpad.ridge_scores[..cold_clusters]);
            }
        }
        timing.ridge_score_us = t_r0.elapsed().as_secs_f64() * 1_000_000.0;
        if self.substage_profiling {
            self.last_substage.router_us += timing.ridge_score_us;
        }

        // 1.1 Asynchronous Lookahead Prediction and Hardware Prefetch for Layer (l + 1)
        if layer_idx + 1 < total_layers {
            let t_la0 = std::time::Instant::now();
            self.lookahead_prefetch_layer(layer_idx + 1, input);
            timing.lookahead_prefetch_us = t_la0.elapsed().as_secs_f64() * 1_000_000.0;
            if self.substage_profiling {
                self.last_substage.prefetch_us += timing.lookahead_prefetch_us;
            }
        }

        // 2. Hot stratum: symmetric INT8 rows x INT8 activation, integer dot products.
        //    (The v1 FP16 layout is rejected by `parse_hot_block` with an explicit
        //     error telling the user to recompile the container.)
        let t_hot0 = std::time::Instant::now();
        // Q8-style activation quantization: one symmetric scale per 32-element
        // block. A single per-vector scale is destroyed by RMSNorm outliers
        // (max|x| / 127 leaves ~5 effective levels for the bulk of the vector).
        // Rotate into the stored weight basis before quantizing.
        let t_rot = std::time::Instant::now();
        if let Some(rht) = &self.rht {
            rht.forward(input, &mut self.scratchpad.x_rot);
        } else {
            self.scratchpad.x_rot.copy_from_slice(input);
        }
        if self.substage_profiling {
            self.last_substage.ip_rht_us += t_rot.elapsed().as_secs_f64() * 1e6;
        }
        let t_q = std::time::Instant::now();
        let x_blocks = quantize_activation_blocks(
            &self.scratchpad.x_rot,
            &mut self.scratchpad.x_i8,
            &mut self.scratchpad.x_scales,
            &mut self.scratchpad.x_sums,
        );
        if self.substage_profiling {
            self.last_substage.act_quant_us += t_q.elapsed().as_secs_f64() * 1e6;
        }

        #[cfg(target_arch = "x86_64")]
        let int_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let int_avx2 = false;

        // ---- Hot stratum: GPU INT4 kernel when bound, CPU AVX2 otherwise ----
        // The shader consumes the rotation-space activation and the stored INT4
        // rows, so it needs no host-side repacking and no INT8 quantisation.
        let mut ran_on_gpu = false;
        let hot_out_ref = &mut self.scratchpad.hot_out;
        let x_rot_ref = &self.scratchpad.x_rot;
        if let Some(ref mut gpu) = self.vulkan_int4_executor {
            let t_gpu = std::time::Instant::now();
            gpu.execute_layer(layer_idx, x_rot_ref, hot_out_ref)?;
            let lt = gpu.last_timings;
            let gpu_us = t_gpu.elapsed().as_secs_f64() * 1e6;
            for (out, &hot) in output[..self.d_model]
                .iter_mut()
                .zip(&hot_out_ref[..self.d_model])
            {
                *out += hot;
            }
            ran_on_gpu = true;
            if self.substage_profiling {
                self.last_substage.hot_gpu_us += gpu_us;
                self.last_substage.gpu_copy_in_us += lt.copy_in_us;
                self.last_substage.gpu_submit_us += lt.submit_us;
                self.last_substage.gpu_host_wait_us += lt.host_wait_us;
                self.last_substage.gpu_shader_us += lt.gpu_shader_ns as f64 / 1000.0;
                self.last_substage.gpu_copy_out_us += lt.copy_out_us;
            }
        }

        let t_cpu_hot = std::time::Instant::now();
        if !ran_on_gpu {
            if let Some(hot_raw) = self.model.hot_block_bytes(layer_idx) {
                let hot = parse_hot_block(hot_raw)?;
                if hot.d_model != self.d_model {
                    return Err(format!(
                        "layer {}: hot stratum d_model {} != engine d_model {}",
                        layer_idx, hot.d_model, self.d_model
                    ));
                }
                if hot.n_hot > 0 {
                    let mut n_hot = hot.n_hot.min(self.scratchpad.hot_hidden.len());

                    let int4 = hot.layout == HOT_LAYOUT_INT4;
                    let bpr = hot.bytes_per_row();
                    let d_model = self.d_model;

                    // Multithreaded INT4 hot stratum. Neurons are split into HOT_CHUNKS
                    // fixed ranges, each chunk accumulates its own d_model output vector
                    // from the down projection, and the chunks are folded in index order.
                    // Fixed partition boundaries keep the result deterministic (same bits
                    // on every run) instead of letting the thread pool decide the order.
                    if int4 && self.scratchpad.hot_rows.len() >= HOT_CHUNKS * d_model {
                        use rayon::prelude::*;
                        let per = n_hot.div_ceil(HOT_CHUNKS);
                        let (gate_b, up_b, down_b) = (hot.gate, hot.up, hot.down);
                        let (gs, us, ds) = (hot.gate_scales, hot.up_scales, hot.down_scales);
                        let x_i8 = &self.scratchpad.x_i8;
                        let x_scales = &self.scratchpad.x_scales;
                        let hot_rows = &mut self.scratchpad.hot_rows;
                        let hot_partials = &mut self.scratchpad.hot_partials;
                        let hot_hidden = &mut self.scratchpad.hot_hidden;

                        hot_rows
                            .par_chunks_mut(d_model)
                            .zip(hot_partials.par_chunks_mut(d_model))
                            .zip(hot_hidden.par_chunks_mut(per))
                            .enumerate()
                            .for_each(|(c, ((rowbuf, acc), hid))| {
                                let lo = c * per;
                                let hi = ((c + 1) * per).min(n_hot);
                                acc.fill(0.0);
                                if lo >= hi {
                                    return;
                                }
                                for i in lo..hi {
                                    let off = i * bpr;
                                    unpack_int4_row(&gate_b[off..off + bpr], rowbuf, d_model);
                                    let g = unsafe {
                                        int8_dot_blocks(
                                            rowbuf.as_ptr(),
                                            x_i8,
                                            x_scales,
                                            d_model,
                                            x_blocks,
                                            int_avx2,
                                        )
                                    } * gs[i];
                                    unpack_int4_row(&up_b[off..off + bpr], rowbuf, d_model);
                                    let u = unsafe {
                                        int8_dot_blocks(
                                            rowbuf.as_ptr(),
                                            x_i8,
                                            x_scales,
                                            d_model,
                                            x_blocks,
                                            int_avx2,
                                        )
                                    } * us[i];
                                    let h = silu(g) * u;
                                    if i - lo < hid.len() {
                                        hid[i - lo] = h;
                                    }
                                    unpack_int4_row(&down_b[off..off + bpr], rowbuf, d_model);
                                    unsafe {
                                        saxpy_i8_to_f32(h * ds[i], rowbuf.as_ptr(), acc, d_model);
                                    }
                                }
                            });

                        for c in 0..HOT_CHUNKS {
                            let acc = &self.scratchpad.hot_partials[c * d_model..(c + 1) * d_model];
                            for i in 0..d_model {
                                output[i] += acc[i];
                            }
                        }
                        n_hot = 0; // evaluated above; skip the serial loop
                    }

                    for i in 0..n_hot {
                        let off = i * bpr;
                        if int4 {
                            unpack_int4_row(
                                &hot.gate[off..off + bpr],
                                &mut self.scratchpad.hot_row,
                                d_model,
                            );
                            let g_dot = unsafe {
                                int8_dot_blocks(
                                    self.scratchpad.hot_row.as_ptr(),
                                    &self.scratchpad.x_i8,
                                    &self.scratchpad.x_scales,
                                    d_model,
                                    x_blocks,
                                    int_avx2,
                                )
                            };
                            unpack_int4_row(
                                &hot.up[off..off + bpr],
                                &mut self.scratchpad.hot_row,
                                d_model,
                            );
                            let u_dot = unsafe {
                                int8_dot_blocks(
                                    self.scratchpad.hot_row.as_ptr(),
                                    &self.scratchpad.x_i8,
                                    &self.scratchpad.x_scales,
                                    d_model,
                                    x_blocks,
                                    int_avx2,
                                )
                            };
                            let g = g_dot * hot.gate_scales[i];
                            let u = u_dot * hot.up_scales[i];
                            let h = silu(g) * u;
                            self.scratchpad.hot_hidden[i] = h;
                            unpack_int4_row(
                                &hot.down[off..off + bpr],
                                &mut self.scratchpad.hot_row,
                                d_model,
                            );
                            unsafe {
                                saxpy_i8_to_f32(
                                    h * hot.down_scales[i],
                                    self.scratchpad.hot_row.as_ptr(),
                                    output,
                                    d_model,
                                );
                            }
                        } else {
                            let g_dot = unsafe {
                                int8_dot_blocks(
                                    hot.gate[off..off + d_model].as_ptr() as *const i8,
                                    &self.scratchpad.x_i8,
                                    &self.scratchpad.x_scales,
                                    d_model,
                                    x_blocks,
                                    int_avx2,
                                )
                            };
                            let u_dot = unsafe {
                                int8_dot_blocks(
                                    hot.up[off..off + d_model].as_ptr() as *const i8,
                                    &self.scratchpad.x_i8,
                                    &self.scratchpad.x_scales,
                                    d_model,
                                    x_blocks,
                                    int_avx2,
                                )
                            };
                            let g = g_dot * hot.gate_scales[i];
                            let u = u_dot * hot.up_scales[i];
                            let h = silu(g) * u;
                            self.scratchpad.hot_hidden[i] = h;
                            unsafe {
                                saxpy_i8_to_f32(
                                    h * hot.down_scales[i],
                                    hot.down[off..off + d_model].as_ptr() as *const i8,
                                    output,
                                    d_model,
                                );
                            }
                        }
                    }
                }
            }
        } // end CPU hot-stratum fallback
        if self.substage_profiling && !ran_on_gpu {
            self.last_substage.hot_cpu_us += t_cpu_hot.elapsed().as_secs_f64() * 1e6;
        }
        timing.hot_projection_us = t_hot0.elapsed().as_secs_f64() * 1_000_000.0;

        // 3. Cold stratum: every cold neuron is evaluated. The PUF/ridge scores are
        //    still computed for cluster prefetching, but they no longer gate which
        //    neurons contribute: dropping 80% of the FFN was the dominant source of
        //    the previous 0.53 amplitude deficit.
        let t_eval0 = std::time::Instant::now();
        if let Some(cold_raw) = self.model.cold_payload_bytes(layer_idx) {
            let header_size = std::mem::size_of::<VrcColdPayloadHeader>();
            if cold_raw.len() < header_size {
                return Err(format!(
                    "layer {}: cold payload ({} B) is smaller than its header ({} B)",
                    layer_idx,
                    cold_raw.len(),
                    header_size
                ));
            }
            let cold_header = unsafe {
                std::ptr::read_unaligned(cold_raw.as_ptr() as *const VrcColdPayloadHeader)
            };
            if cold_header.strategy != COLD_ENCODING_INT8_2BIT_INT4 {
                return Err(format!(
                    "layer {}: cold payload encoding {} is not supported by this engine \
                     (expected {} = INT8 input / 2-bit gate-up / INT4 down). \
                     Recompile the .vrc container.",
                    layer_idx, cold_header.strategy, COLD_ENCODING_INT8_2BIT_INT4
                ));
            }

            let n_cold = cold_header.n_cold as usize;
            let words_per_row = cold_header.words_per_row as usize;
            let d_model = cold_header.d_model as usize;
            if d_model != self.d_model {
                return Err(format!(
                    "layer {}: cold payload d_model {} != engine d_model {}",
                    layer_idx, d_model, self.d_model
                ));
            }
            if n_cold > 0 && words_per_row > 0 {
                let raw_ptr = cold_raw.as_ptr();
                let bp0_gate = unsafe {
                    std::slice::from_raw_parts(
                        raw_ptr.add(cold_header.gate_bp0_offset as usize),
                        n_cold * words_per_row * 8,
                    )
                };
                let bp1_gate = unsafe {
                    std::slice::from_raw_parts(
                        raw_ptr.add(cold_header.gate_bp1_offset as usize),
                        n_cold * words_per_row * 8,
                    )
                };
                let bp0_up = unsafe {
                    std::slice::from_raw_parts(
                        raw_ptr.add(cold_header.up_bp0_offset as usize),
                        n_cold * words_per_row * 8,
                    )
                };
                let bp1_up = unsafe {
                    std::slice::from_raw_parts(
                        raw_ptr.add(cold_header.up_bp1_offset as usize),
                        n_cold * words_per_row * 8,
                    )
                };
                let down_bytes_per_row = d_model.div_ceil(2);
                let down_raw = unsafe {
                    std::slice::from_raw_parts(
                        raw_ptr.add(cold_header.down_weights_offset as usize),
                        n_cold * down_bytes_per_row,
                    )
                };
                let scales = unsafe {
                    std::slice::from_raw_parts(
                        raw_ptr.add(cold_header.scales_offset as usize) as *const f32,
                        n_cold * 3,
                    )
                };
                let gate_scales = &scales[0..n_cold];
                let up_scales = &scales[n_cold..2 * n_cold];
                let down_scales = &scales[2 * n_cold..3 * n_cold];

                // Per-64-weight-block scales for the 2-bit gate/up rows live directly
                // after the row scales: n_cold*words_per_row floats each.
                let block_scales = unsafe {
                    std::slice::from_raw_parts(
                        raw_ptr.add(cold_header.scales_offset as usize + 3 * n_cold * 4)
                            as *const f32,
                        n_cold * words_per_row * 2,
                    )
                };
                let gate_block_scales = &block_scales[..n_cold * words_per_row];
                let up_block_scales = &block_scales[n_cold * words_per_row..];
                let _ = (gate_scales, up_scales);
                let layer_gamma =
                    if cold_header.layer_gamma.is_finite() && cold_header.layer_gamma > 0.0 {
                        cold_header.layer_gamma
                    } else {
                        return Err(format!(
                            "layer {}: invalid cold restitution gamma {}",
                            layer_idx, cold_header.layer_gamma
                        ));
                    };

                // ---- Dynamic sparsity gate -------------------------------------
                // A cluster is evaluated only when its ridge score for THIS token
                // reaches mean + sigma * std over the layer's clusters. The gate is
                // off unless explicitly enabled: the container's gamma_l was
                // calibrated for the full sum, so pruning changes the objective.
                let cluster_size = n_cold.div_ceil(cold_clusters.max(1)).max(1);
                let gate_threshold: Option<f32> = match self.sparse_gate_sigma {
                    Some(sigma)
                        if cold_clusters > 1
                            && self.model.w_ridge_bytes(layer_idx).is_some()
                            && cold_clusters <= self.scratchpad.ridge_scores.len() =>
                    {
                        let n = cold_clusters as f64;
                        let mean = self
                            .scratchpad
                            .ridge_scores
                            .iter()
                            .take(cold_clusters)
                            .map(|&s| s as f64)
                            .sum::<f64>()
                            / n;
                        let var = self
                            .scratchpad
                            .ridge_scores
                            .iter()
                            .take(cold_clusters)
                            .map(|&s| {
                                let d = s as f64 - mean;
                                d * d
                            })
                            .sum::<f64>()
                            / n;
                        Some((mean + (sigma as f64) * var.sqrt()) as f32)
                    }
                    _ => None,
                };
                timing.total_cold_neurons = n_cold as u32;

                let codes = &mut self.scratchpad.codes_buf[..self.d_model];
                let prof = self.substage_profiling;
                let mut cyc_gu: u64 = 0;
                let mut cyc_sm: u64 = 0;
                let mut cyc_dn: u64 = 0;

                for i in 0..n_cold {
                    if let Some(thr) = gate_threshold {
                        let c = i / cluster_size;
                        if c < cold_clusters && self.scratchpad.ridge_scores[c] < thr {
                            timing.skipped_cold_neurons += 1;
                            continue;
                        }
                    }
                    let c_gu0 = if prof { tsc_now() } else { 0 };
                    let row = i * words_per_row * 8;
                    unpack_2bit_row(
                        &bp0_gate[row..row + words_per_row * 8],
                        &bp1_gate[row..row + words_per_row * 8],
                        codes,
                        self.d_model,
                    );
                    let gate_dot = u2_dot_blocks_w(
                        codes,
                        &self.scratchpad.x_i8,
                        &self.scratchpad.x_scales,
                        &self.scratchpad.x_sums,
                        &gate_block_scales[i * words_per_row..(i + 1) * words_per_row],
                        self.d_model,
                        x_blocks,
                        int_avx2,
                    );
                    let gate_val = gate_dot;

                    unpack_2bit_row(
                        &bp0_up[row..row + words_per_row * 8],
                        &bp1_up[row..row + words_per_row * 8],
                        codes,
                        self.d_model,
                    );
                    let up_dot = u2_dot_blocks_w(
                        codes,
                        &self.scratchpad.x_i8,
                        &self.scratchpad.x_scales,
                        &self.scratchpad.x_sums,
                        &up_block_scales[i * words_per_row..(i + 1) * words_per_row],
                        self.d_model,
                        x_blocks,
                        int_avx2,
                    );
                    let up_val = up_dot;
                    let c_sm0 = if prof { tsc_now() } else { 0 };

                    let act = silu(gate_val) * up_val * layer_gamma;
                    let c_dn0 = if prof { tsc_now() } else { 0 };
                    let alpha = act * down_scales[i];
                    let nib_row = &down_raw[i * down_bytes_per_row..(i + 1) * down_bytes_per_row];
                    saxpy_int4_nibbles(alpha, nib_row, output, self.d_model);
                    if prof {
                        cyc_gu += c_sm0.wrapping_sub(c_gu0);
                        cyc_sm += c_dn0.wrapping_sub(c_sm0);
                        cyc_dn += tsc_now().wrapping_sub(c_dn0);
                    }
                }
                if prof {
                    let ghz = self.tsc_ghz.max(0.1);
                    let scale = 1.0 / (ghz * 1e3);
                    self.last_substage.cold_gate_up_us += cyc_gu as f64 * scale;
                    self.last_substage.cold_silu_mul_us += cyc_sm as f64 * scale;
                    self.last_substage.cold_down_us += cyc_dn as f64 * scale;
                }
            }
        }
        timing.cold_projection_us = t_eval0.elapsed().as_secs_f64() * 1_000_000.0;
        let _ = cold_clusters;

        timing.total_us = t_start.elapsed().as_secs_f64() * 1_000_000.0;
        if self.substage_profiling {
            self.last_substage.total_us += timing.total_us;
        }
        Ok(timing)
    }

    /// Asynchronously issues hardware cache-line prefetches for a target layer (e.g. l + 1)
    /// based on predictive lookahead routing, hiding DDR/VMM retrieval behind current execution.
    pub fn lookahead_prefetch_layer(&mut self, target_layer_idx: usize, current_input: &[f32]) {
        if target_layer_idx >= self.layers.len() {
            return;
        }

        let cold_clusters = self.layers[target_layer_idx].cold_clusters_count as usize;
        if cold_clusters == 0 || cold_clusters > self.scratchpad.lookahead_scores.len() {
            return;
        }

        // 1. Predict cold cluster activation via target layer W_ridge matrix (zero-alloc via scratchpad)
        if let Some(w_ridge_raw) = self.model.w_ridge_bytes(target_layer_idx) {
            let float_count = w_ridge_raw.len() / std::mem::size_of::<f32>();
            if float_count >= cold_clusters * self.d_model {
                let ridge_f32 = unsafe {
                    std::slice::from_raw_parts(w_ridge_raw.as_ptr() as *const f32, float_count)
                };

                #[cfg(target_arch = "x86_64")]
                let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
                #[cfg(not(target_arch = "x86_64"))]
                let has_avx2 = false;

                for c in 0..cold_clusters {
                    let row = &ridge_f32[c * self.d_model..(c + 1) * self.d_model];
                    let mut dot = if has_avx2 {
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            dot_f32_avx2(row.as_ptr(), current_input.as_ptr(), self.d_model)
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        0.0f32
                    } else {
                        let mut d = 0.0f32;
                        for j in 0..self.d_model {
                            d += row[j] * current_input[j];
                        }
                        d
                    };
                    if float_count >= cold_clusters * self.d_model + cold_clusters {
                        dot += ridge_f32[cold_clusters * self.d_model + c];
                    }
                    self.scratchpad.lookahead_scores[c] = (c, dot);
                }

                // Top 20% predicted clusters
                self.scratchpad.lookahead_scores[..cold_clusters].sort_unstable_by(|a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                });

                #[cfg(feature = "experimental_collapse")]
                {
                    let budget = (((cold_clusters as f32) * 0.20).ceil() as usize)
                        .max(1)
                        .min(cold_clusters);
                    // 2. Prefetch 100% of cold superblock segments corresponding to predicted clusters
                    if let Some(cold_raw) = self.model.cold_payload_bytes(target_layer_idx) {
                        let header_size = std::mem::size_of::<VrcColdPayloadHeader>();
                        if cold_raw.len() >= header_size {
                            let cold_header = unsafe {
                                std::ptr::read_unaligned(
                                    cold_raw.as_ptr() as *const VrcColdPayloadHeader
                                )
                            };
                            let n_cold = cold_header.n_cold as usize;
                            let words_per_row = cold_header.words_per_row as usize;
                            let cluster_size = self.model.header().cluster_size as usize;
                            let raw_ptr = cold_raw.as_ptr();
                            let down_row_bytes = if cold_header.down_mode == 1 {
                                (self.d_model / 8) * 4
                            } else {
                                self.d_model * 4
                            };

                            // Coalesce predicted cluster activations into continuous hardware bursts
                            let n_pred = budget.min(64);
                            let mut cluster_indices = [0u32; 64];
                            for k in 0..n_pred {
                                cluster_indices[k] = self.scratchpad.lookahead_scores[k].0 as u32;
                            }
                            cluster_indices[..n_pred].sort_unstable();

                            let mut burst_buf = [MemoryBurstRange::default(); 64];
                            let burst_count = collapse_sparse_reads(
                                &cluster_indices[..n_pred],
                                2,
                                16,
                                &mut burst_buf,
                            );

                            for burst in &burst_buf[..burst_count] {
                                let c_start = burst.block_start as usize * cluster_size;
                                if c_start < n_cold {
                                    let total_burst_neurons = (burst.block_count as usize
                                        * cluster_size)
                                        .min(n_cold - c_start);
                                    let bp_bytes = total_burst_neurons * words_per_row * 8;
                                    let down_bytes = total_burst_neurons * down_row_bytes;
                                    let scale_bytes = total_burst_neurons * 4;

                                    let g0_off = cold_header.gate_bp0_offset as usize
                                        + c_start * words_per_row * 8;
                                    let g1_off = cold_header.gate_bp1_offset as usize
                                        + c_start * words_per_row * 8;
                                    let u0_off = cold_header.up_bp0_offset as usize
                                        + c_start * words_per_row * 8;
                                    let u1_off = cold_header.up_bp1_offset as usize
                                        + c_start * words_per_row * 8;
                                    let down_off = cold_header.down_weights_offset as usize
                                        + c_start * down_row_bytes;
                                    let sc_g_off = cold_header.scales_offset as usize + c_start * 4;
                                    let sc_u_off =
                                        cold_header.scales_offset as usize + (n_cold + c_start) * 4;
                                    let sc_d_off = cold_header.scales_offset as usize
                                        + (2 * n_cold + c_start) * 4;

                                    unsafe {
                                        // If burst is an isolated single-cluster outlier, emit non-temporal streaming hints
                                        let is_orphan = burst.block_count == 1
                                            && (burst.valid_mask.count_ones() == 1);
                                        if is_orphan {
                                            if g0_off + bp_bytes <= cold_raw.len() {
                                                prefetch_cache_line_hint_nta(
                                                    raw_ptr.add(g0_off),
                                                    bp_bytes,
                                                );
                                            }
                                            if g1_off + bp_bytes <= cold_raw.len() {
                                                prefetch_cache_line_hint_nta(
                                                    raw_ptr.add(g1_off),
                                                    bp_bytes,
                                                );
                                            }
                                            if u0_off + bp_bytes <= cold_raw.len() {
                                                prefetch_cache_line_hint_nta(
                                                    raw_ptr.add(u0_off),
                                                    bp_bytes,
                                                );
                                            }
                                            if u1_off + bp_bytes <= cold_raw.len() {
                                                prefetch_cache_line_hint_nta(
                                                    raw_ptr.add(u1_off),
                                                    bp_bytes,
                                                );
                                            }
                                            if down_off + down_bytes <= cold_raw.len() {
                                                prefetch_cache_line_hint_nta(
                                                    raw_ptr.add(down_off),
                                                    down_bytes,
                                                );
                                            }
                                            if sc_g_off + scale_bytes <= cold_raw.len() {
                                                prefetch_cache_line_hint_nta(
                                                    raw_ptr.add(sc_g_off),
                                                    scale_bytes,
                                                );
                                            }
                                            if sc_u_off + scale_bytes <= cold_raw.len() {
                                                prefetch_cache_line_hint_nta(
                                                    raw_ptr.add(sc_u_off),
                                                    scale_bytes,
                                                );
                                            }
                                            if cold_header.down_mode == 1
                                                && sc_d_off + scale_bytes <= cold_raw.len()
                                            {
                                                prefetch_cache_line_hint_nta(
                                                    raw_ptr.add(sc_d_off),
                                                    scale_bytes,
                                                );
                                            }
                                        } else {
                                            if g0_off + bp_bytes <= cold_raw.len() {
                                                prefetch_cache_line_hint(
                                                    raw_ptr.add(g0_off),
                                                    bp_bytes,
                                                );
                                            }
                                            if g1_off + bp_bytes <= cold_raw.len() {
                                                prefetch_cache_line_hint(
                                                    raw_ptr.add(g1_off),
                                                    bp_bytes,
                                                );
                                            }
                                            if u0_off + bp_bytes <= cold_raw.len() {
                                                prefetch_cache_line_hint(
                                                    raw_ptr.add(u0_off),
                                                    bp_bytes,
                                                );
                                            }
                                            if u1_off + bp_bytes <= cold_raw.len() {
                                                prefetch_cache_line_hint(
                                                    raw_ptr.add(u1_off),
                                                    bp_bytes,
                                                );
                                            }
                                            if down_off + down_bytes <= cold_raw.len() {
                                                prefetch_cache_line_hint(
                                                    raw_ptr.add(down_off),
                                                    down_bytes,
                                                );
                                            }
                                            if sc_g_off + scale_bytes <= cold_raw.len() {
                                                prefetch_cache_line_hint(
                                                    raw_ptr.add(sc_g_off),
                                                    scale_bytes,
                                                );
                                            }
                                            if sc_u_off + scale_bytes <= cold_raw.len() {
                                                prefetch_cache_line_hint(
                                                    raw_ptr.add(sc_u_off),
                                                    scale_bytes,
                                                );
                                            }
                                            if cold_header.down_mode == 1
                                                && sc_d_off + scale_bytes <= cold_raw.len()
                                            {
                                                prefetch_cache_line_hint(
                                                    raw_ptr.add(sc_d_off),
                                                    scale_bytes,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use versorc_core::math::e8_lattice_decoder::E8LatticeCodebook;
    use versorc_core::vrc::{VrcFileWriter, VrcHeader, VrcLayerPayload, VRC_MAGIC, VRC_VERSION};

    /// Builds a valid v2 layer payload (INT8 hot stratum + 2-bit/INT4 cold stratum)
    /// for engine-level tests. Values are synthetic but the *layout* is exactly what
    /// `parse_hot_block` and the cold-path decoder expect, so the tests exercise the
    /// real kernels instead of a legacy container shape.
    fn build_layer_payload_v2(
        layer_idx: usize,
        d_model: usize,
        d_ff: usize,
        hot_count: usize,
        cluster_size: usize,
    ) -> VrcLayerPayload {
        // Single shared fixture: real INT4 hot rows, real 2-bit/INT4 cold rows and
        // the per-block scale region the runtime now reads.
        versorc_core::vrc::codec_fixture_layer_payload(
            layer_idx,
            d_model,
            d_ff,
            hot_count,
            cluster_size,
        )
    }

    #[test]
    fn test_runtime_layer_iir_filter_convergence() {
        let mut layer = VrcRuntimeLayer::new(0, 4, 10, 4, 0.80);
        let steady_input = [10.0f32, 20.0, 30.0, 40.0];

        // Apply constant input over multiple time steps
        for _ in 0..50 {
            layer.update_thermal_states(&steady_input);
        }

        for (i, (&actual, &expected)) in layer.thermal_states[..4]
            .iter()
            .zip(&steady_input[..4])
            .enumerate()
        {
            let diff = (actual - expected).abs();
            assert!(
                diff < 1e-3,
                "IIR filter did not converge to steady state at index {}: got {}, expected {}",
                i,
                actual,
                expected
            );
        }
    }

    #[test]
    fn test_runtime_engine_mockfree_execution() {
        let temp_dir = std::env::temp_dir();
        let test_vrc_path = temp_dir.join("test_runtime_engine.vrc");

        let d_model = 64;
        let d_ff = 128;
        let cluster_size = 32;
        let hot_count = 16;

        let mut layer_payloads = Vec::new();
        for l in 0..2 {
            layer_payloads.push(build_layer_payload_v2(
                l,
                d_model,
                d_ff,
                hot_count,
                cluster_size,
            ));
        }

        let header = VrcHeader {
            magic: VRC_MAGIC,
            version: VRC_VERSION,
            d_model: d_model as u32,
            intermediate_size: d_ff as u32,
            hot_ratio: 0.15,
            iir_lambda: 0.85,
            layer_table_offset: 0,
            data_payload_offset: 0,
            total_layers: 2,
            cluster_size: cluster_size as u32,
            quant_mode: 2,
            reserved_flags: 0,
            rotation_seed: versorc_core::vrc::VRC_ROTATION_SEED,
        };

        VrcFileWriter::write_to_file(&test_vrc_path, header, &layer_payloads)
            .expect("write .vrc failed");

        let mut engine = VrcRuntimeEngine::open(&test_vrc_path).expect("open runtime failed");
        assert_eq!(engine.total_layers(), 2);
        assert_eq!(engine.d_model(), d_model);

        let input = vec![0.5f32; d_model];
        let mut output = vec![0.0f32; d_model];

        // Layer 0 forward pass triggers lookahead prefetch for layer 1
        let res = engine.forward_layer(0, &input, &mut output);
        assert!(res.is_ok(), "forward_layer failed: {:?}", res);

        // Check for numerical validity
        for &val in &output {
            assert!(!val.is_nan(), "Output contains NaN");
            assert!(!val.is_infinite(), "Output contains Infinity");
        }

        // Layer 1 forward pass
        let res2 = engine.forward_layer(1, &input, &mut output);
        assert!(res2.is_ok(), "forward_layer 1 failed: {:?}", res2);

        let _ = std::fs::remove_file(test_vrc_path);
    }

    #[test]
    fn test_saxpy_e8_down_avx2_exact_parity() {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                let d_model = 896;
                let n_bytes = d_model / 2;
                let alpha = 0.8375f32;

                // Test with deterministic pseudo-random bytes covering all 2-bit combinations
                let mut packed_bytes = vec![0u8; n_bytes];
                for (i, b) in packed_bytes.iter_mut().enumerate() {
                    *b = ((i * 17 + 3) & 0x0F) as u8;
                }

                let mut y_scalar = vec![0.5f32; d_model];
                let mut y_avx2 = vec![0.5f32; d_model];

                // 1. Reference scalar execution
                for b_idx in 0..n_bytes {
                    let (w0, w1) = E8LatticeCodebook::decode_nibble(packed_bytes[b_idx]);
                    y_scalar[b_idx * 2] += alpha * w0;
                    y_scalar[b_idx * 2 + 1] += alpha * w1;
                }

                // 2. AVX2 fused execution
                unsafe {
                    saxpy_e8_down_avx2(alpha, &packed_bytes, &mut y_avx2);
                }

                // 3. Exact parity check across all dimensions
                for j in 0..d_model {
                    let diff = (y_avx2[j] - y_scalar[j]).abs();
                    assert!(
                        diff < 1e-6,
                        "AVX2 mismatch at index {}: got {}, expected {}, diff {}",
                        j,
                        y_avx2[j],
                        y_scalar[j],
                        diff
                    );
                }
            }
        }
    }

    #[test]
    fn test_hot_stratum_avx2_exact_parity() {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                let d_model = 896;
                let mut x = vec![0.0f32; d_model];
                let mut w_g = vec![0.0f32; d_model];
                let mut w_u = vec![0.0f32; d_model];
                let mut w_d = vec![0.0f32; d_model];

                for i in 0..d_model {
                    x[i] = ((i as f32) * 0.05).sin();
                    w_g[i] = ((i as f32) * 0.03).cos();
                    w_u[i] = ((i as f32) * 0.07).sin();
                    w_d[i] = ((i as f32) * 0.02).cos();
                }

                // 1. Reference scalar
                let mut ref_g = 0.0f32;
                let mut ref_u = 0.0f32;
                for i in 0..d_model {
                    ref_g += x[i] * w_g[i];
                    ref_u += x[i] * w_u[i];
                }

                // 2. AVX2 dual dot
                let (avx_g, avx_u) =
                    unsafe { dot_f32_dual_avx2(x.as_ptr(), w_g.as_ptr(), w_u.as_ptr(), d_model) };

                assert!(
                    (avx_g - ref_g).abs() < 1e-4,
                    "Gate dot mismatch: avx={}, ref={}",
                    avx_g,
                    ref_g
                );
                assert!(
                    (avx_u - ref_u).abs() < 1e-4,
                    "Up dot mismatch: avx={}, ref={}",
                    avx_u,
                    ref_u
                );

                // 3. Single dot AVX2
                let avx_single = unsafe { dot_f32_avx2(x.as_ptr(), w_g.as_ptr(), d_model) };
                assert!((avx_single - ref_g).abs() < 1e-4, "Single dot mismatch");

                // 4. SAXPY AVX2 vs scalar
                let mut y_ref = vec![1.0f32; d_model];
                let mut y_avx = vec![1.0f32; d_model];
                let alpha = 0.42f32;
                for i in 0..d_model {
                    y_ref[i] += alpha * w_d[i];
                }
                unsafe {
                    saxpy_f32_avx2(alpha, w_d.as_ptr(), y_avx.as_mut_ptr(), d_model);
                }
                for i in 0..d_model {
                    let diff = (y_avx[i] - y_ref[i]).abs();
                    assert!(
                        diff < 1e-5,
                        "SAXPY mismatch at {}: avx={}, ref={}",
                        i,
                        y_avx[i],
                        y_ref[i]
                    );
                }
            }
        }
    }

    #[test]
    fn test_forward_layer_profiled_and_error_handling() {
        let d_model = 64;
        let d_ff = 128;
        let hot_count = 16;
        let cluster_size = 32;

        let mut layer_payloads = Vec::new();
        for l in 0..2 {
            layer_payloads.push(build_layer_payload_v2(
                l,
                d_model,
                d_ff,
                hot_count,
                cluster_size,
            ));
        }

        let header = VrcHeader {
            magic: VRC_MAGIC,
            version: VRC_VERSION,
            d_model: d_model as u32,
            intermediate_size: d_ff as u32,
            hot_ratio: 0.15,
            iir_lambda: 0.85,
            layer_table_offset: 0,
            data_payload_offset: 0,
            total_layers: 2,
            cluster_size: cluster_size as u32,
            quant_mode: 2,
            reserved_flags: 0,
            rotation_seed: versorc_core::vrc::VRC_ROTATION_SEED,
        };

        let test_vrc_path = std::env::temp_dir().join("test_forward_profiled.vrc");
        VrcFileWriter::write_to_file(&test_vrc_path, header, &layer_payloads)
            .expect("Failed to write test .vrc file");

        let mut engine = VrcRuntimeEngine::open(&test_vrc_path).expect("Failed to open engine");
        let input = vec![0.1f32; d_model];
        let mut output = vec![0.0f32; d_model];

        // 1. Layer 0 profiling
        let timing0 = engine
            .forward_layer_profiled(0, &input, &mut output)
            .expect("Profiled layer 0 failed");
        assert!(timing0.total_us > 0.0);
        assert!(timing0.lookahead_prefetch_us >= 0.0);

        // 2. Layer 1 profiling (last layer: lookahead prefetch must be 0)
        let timing1 = engine
            .forward_layer_profiled(1, &input, &mut output)
            .expect("Profiled layer 1 failed");
        assert_eq!(timing1.lookahead_prefetch_us, 0.0);

        // 3. Error handling: invalid layer index
        assert!(engine
            .forward_layer_profiled(99, &input, &mut output)
            .is_err());

        // 4. Error handling: input length mismatch
        let bad_input = vec![0.1f32; d_model / 2];
        assert!(engine
            .forward_layer_profiled(0, &bad_input, &mut output)
            .is_err());

        // 5. Error handling: output length mismatch
        let mut bad_output = vec![0.0f32; d_model * 2];
        assert!(engine
            .forward_layer_profiled(0, &input, &mut bad_output)
            .is_err());

        let _ = std::fs::remove_file(test_vrc_path);
    }

    #[test]
    fn test_runtime_engine_variable_per_layer_hot_counts() {
        let temp_dir = std::env::temp_dir();
        let test_vrc_path = temp_dir.join("test_variable_hot.vrc");

        let d_model = 64;
        let d_ff = 128;
        let cluster_size = 32;
        let total_layers = 4;
        // Strictly differentiated per-layer hot counts: H0 > H1 > H2 > H3
        let layer_hot_counts = [32usize, 24usize, 16usize, 8usize];

        let mut layer_payloads = Vec::new();
        for (l, &hc) in layer_hot_counts.iter().enumerate().take(total_layers) {
            layer_payloads.push(build_layer_payload_v2(l, d_model, d_ff, hc, cluster_size));
        }

        let header = VrcHeader {
            magic: VRC_MAGIC,
            version: VRC_VERSION,
            d_model: d_model as u32,
            intermediate_size: d_ff as u32,
            hot_ratio: 0.15,
            iir_lambda: 0.85,
            layer_table_offset: 0,
            data_payload_offset: 0,
            total_layers: total_layers as u32,
            cluster_size: cluster_size as u32,
            quant_mode: 2,
            reserved_flags: 0,
            rotation_seed: versorc_core::vrc::VRC_ROTATION_SEED,
        };

        VrcFileWriter::write_to_file(&test_vrc_path, header, &layer_payloads)
            .expect("Failed to write variable hot .vrc file");

        let mut engine =
            VrcRuntimeEngine::open(&test_vrc_path).expect("Failed to open variable hot engine");
        assert_eq!(engine.total_layers(), 4);

        // Verify each layer strictly read its own independent hot_neurons_count
        assert_eq!(engine.layers[0].hot_neurons_count, 32);
        assert_eq!(engine.layers[1].hot_neurons_count, 24);
        assert_eq!(engine.layers[2].hot_neurons_count, 16);
        assert_eq!(engine.layers[3].hot_neurons_count, 8);

        // Verify pairwise inequality (H0 != H1 != H2 != H3)
        assert_ne!(
            engine.layers[0].hot_neurons_count,
            engine.layers[1].hot_neurons_count
        );
        assert_ne!(
            engine.layers[1].hot_neurons_count,
            engine.layers[2].hot_neurons_count
        );
        assert_ne!(
            engine.layers[2].hot_neurons_count,
            engine.layers[3].hot_neurons_count
        );

        let input = vec![0.1f32; d_model];
        let mut output = vec![0.0f32; d_model];

        // Execute all 4 layers sequentially: scratchpad must adapt to max_hot (32)
        // without buffer overflows or reallocations
        for l in 0..total_layers {
            let res = engine.forward_layer(l, &input, &mut output);
            assert!(
                res.is_ok(),
                "forward_layer failed for layer {}: {:?}",
                l,
                res
            );
            assert!(
                output.iter().all(|x| x.is_finite()),
                "NaN/Inf detected in output of layer {}",
                l
            );
        }

        let _ = std::fs::remove_file(test_vrc_path);
    }

    #[test]
    fn test_parse_hot_block_rejects_overflow_and_truncation() {
        // 1. Too short for header
        let short_buf = vec![0u8; HOT_HEADER_BYTES - 1];
        assert!(parse_hot_block(&short_buf).is_err());

        // 2. Crafted HOT8 header with overflowing n_hot = u32::MAX
        let mut overflow_buf = vec![0u8; HOT_HEADER_BYTES + 64];
        overflow_buf[0..4].copy_from_slice(&HOT_BLOCK_MAGIC.to_le_bytes());
        overflow_buf[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        overflow_buf[8..12].copy_from_slice(&64u32.to_le_bytes());
        overflow_buf[12..16].copy_from_slice(&HOT_LAYOUT_INT4.to_le_bytes());
        assert!(
            parse_hot_block(&overflow_buf).is_err(),
            "Overflowing n_hot must return Err without integer wraparound or panic"
        );
    }
}
