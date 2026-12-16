// ============================================================================
// VERSORC-AUDIT: SILICON CRUCIBLE — candidate weight codecs and their matvecs
// License: Apache-2.0
//
// Every candidate wraps code that already exists in the workspace:
//   Q4K ......... the production GGUF kernel (`gguf_matvec_in_place`)
//   E8Sign ...... `E8LatticeCodebook::{encode_e8, decode_e8}`
//   E8Nibble .... `E8LatticeCodebook::{project_and_encode_to_nibbles, decode_4_nibbles}`
//   Prod2Bit .... `versorc_moe::core::quant::{quantize_2bit_rows, u2_dot_blocks_w}`
//   DualRotor ... `CliffordBinarizedMatrix` (DualRotor2Bit) reconstruction
//
// Only the framing is new (block scale, rotation application, f32 dot after
// decode) because the repo exposes these codecs as building blocks rather than
// as standalone matrix encoders.
//
// Block size is 128 weights: both 896 and 4864 divide by 128, while 896 does not
// divide by 256, so a 256-weight superblock cannot cover d_model here.
// ============================================================================

use versorc_moe::core::archive_legacy::clifford::{CliffordBinarizedMatrix, CliffordQuantStrategy};
use versorc_moe::core::gguf::matvec::gguf_matvec_in_place;
use versorc_moe::core::gguf::reader::GgufTensorInfo;
use versorc_moe::core::math::e8_lattice_decoder::E8LatticeCodebook;
use versorc_moe::core::math::ip_rht::IpRht;
#[allow(deprecated)]
use versorc_moe::core::quant::{quantize_2bit_rows, u2_dot_blocks_w, TwoBitRows};

/// Weights per coded block (16 E8 chunks of 8).
pub const BLOCK: usize = 128;

/// Row-major dense matrix, `rows` x `cols`.
#[derive(Clone)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Mat {
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(rows * cols, data.len(), "matrix shape mismatch");
        Self { rows, cols, data }
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// Copies the selected rows into a new matrix (used by the sparsity sweep).
    pub fn select_rows(&self, rows: &[usize]) -> Mat {
        let mut data = Vec::with_capacity(rows.len() * self.cols);
        for &r in rows {
            data.extend_from_slice(self.row(r));
        }
        Mat::new(rows.len(), self.cols, data)
    }
}

fn mean_abs(row: &[f32]) -> f32 {
    let mut s = 0.0f64;
    for &v in row {
        s += (v as f64).abs();
    }
    (s / row.len().max(1) as f64) as f32
}

/// Sequential f32 dot product, fixed summation order, no reordering.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

// ----------------------------------------------------------------------------
// Candidate paths
// ----------------------------------------------------------------------------

pub struct Candidate {
    pub name: String,
    pub kind: Kind,
    pub rows: usize,
    pub cols: usize,
    /// Bytes the matvec actually reads (codes + scales + codebook-independent).
    pub bytes: usize,
    /// Rotation applied to the input (weights were pre-rotated accordingly).
    pub rht: Option<IpRht>,
}

#[allow(clippy::large_enum_variant)]
pub enum Kind {
    Q4K {
        info: GgufTensorInfo,
        raw: Vec<u8>,
    },
    E8Sign {
        codes: Vec<u16>,
        scales: Vec<f32>,
        book: E8LatticeCodebook,
    },
    E8Nibble {
        nibbles: Vec<u8>,
        scales: Vec<f32>,
    },
    #[allow(deprecated)]
    Prod2Bit {
        rows_data: TwoBitRows,
    },
    DualRotor {
        planes: CliffordBinarizedMatrix,
    },
}

impl Candidate {
    pub fn bpw(&self) -> f64 {
        (self.bytes as f64 * 8.0) / (self.rows * self.cols) as f64
    }

    pub fn scratch_len(&self) -> usize {
        self.cols + 8
    }

    /// Applies the candidate to `x`, writing `y`. `scratch` must be `scratch_len()`.
    pub fn matvec(&self, x: &[f32], y: &mut [f32], scratch: &mut [f32]) {
        let x_ref: &[f32] = match &self.rht {
            Some(rht) => {
                rht.forward(x, &mut scratch[..self.cols]);
                &scratch[..self.cols]
            }
            None => x,
        };
        match &self.kind {
            Kind::Q4K { info, raw } => {
                gguf_matvec_in_place(info, raw, x_ref, y, None)
                    .expect("Q4_K production kernel failed");
            }
            Kind::E8Sign {
                codes,
                scales,
                book,
            } => {
                let blocks = self.cols / BLOCK;
                let mut block = [0.0f32; BLOCK];
                for r in 0..self.rows {
                    let mut acc = 0.0f32;
                    for b in 0..blocks {
                        let s = scales[r * blocks + b];
                        let base = (r * blocks + b) * (BLOCK / 8);
                        for k in 0..BLOCK / 8 {
                            let v = book.decode_e8(codes[base + k], s);
                            block[k * 8..k * 8 + 8].copy_from_slice(&v);
                        }
                        acc += dot_f32(&block, &x_ref[b * BLOCK..(b + 1) * BLOCK]);
                    }
                    y[r] = acc;
                }
            }
            Kind::E8Nibble { nibbles, scales } => {
                let blocks = self.cols / BLOCK;
                let mut block = [0.0f32; BLOCK];
                for r in 0..self.rows {
                    let mut acc = 0.0f32;
                    for b in 0..blocks {
                        let s = scales[r * blocks + b];
                        let base = (r * blocks + b) * (BLOCK / 2);
                        for k in 0..BLOCK / 8 {
                            let mut nb = [0u8; 4];
                            nb.copy_from_slice(&nibbles[base + k * 4..base + k * 4 + 4]);
                            let v = E8LatticeCodebook::decode_4_nibbles(&nb, s);
                            block[k * 8..k * 8 + 8].copy_from_slice(&v);
                        }
                        acc += dot_f32(&block, &x_ref[b * BLOCK..(b + 1) * BLOCK]);
                    }
                    y[r] = acc;
                }
            }
            #[allow(deprecated)]
            Kind::Prod2Bit { rows_data } => {
                // Use the same SIMD level the production runtime uses, so the Z axis
                // compares like with like against the Q4_K/Q5_0 AVX2 kernel.
                #[cfg(target_arch = "x86_64")]
                let avx2 = is_x86_feature_detected!("avx2");
                #[cfg(not(target_arch = "x86_64"))]
                let avx2 = false;
                let blocks = self.cols.div_ceil(32);
                let mut xi = vec![0i8; self.cols];
                let mut xs = vec![1.0f32; blocks];
                let mut xsum = vec![0i32; blocks];
                let nblocks = versorc_moe::core::quant::quantize_activation_blocks(
                    x_ref, &mut xi, &mut xs, &mut xsum,
                );
                let wpr = rows_data.words_per_row();
                let bp0 = u64s_as_bytes(&rows_data.bitplane_0);
                let bp1 = u64s_as_bytes(&rows_data.bitplane_1);
                let mut codes = vec![0u8; self.cols];
                for (r, y_slot) in y.iter_mut().enumerate().take(self.rows) {
                    let w = r * wpr * 8;
                    versorc_moe::core::quant::unpack_2bit_row(
                        &bp0[w..w + wpr * 8],
                        &bp1[w..w + wpr * 8],
                        &mut codes,
                        self.cols,
                    );
                    let ws = &rows_data.block_scales[r * wpr..(r + 1) * wpr];
                    *y_slot =
                        u2_dot_blocks_w(&codes, &xi, &xs, &xsum, ws, self.cols, nblocks, avx2);
                }
            }
            Kind::DualRotor { planes } => {
                let wpr = self.cols.div_ceil(64);
                for (r, y_slot) in y.iter_mut().enumerate().take(self.rows) {
                    let alpha = planes.row_scales[r];
                    let half = 0.5 * alpha;
                    let b0 = &planes.bitplane_0[r * wpr..(r + 1) * wpr];
                    let b1 = &planes.bitplane_1[r * wpr..(r + 1) * wpr];
                    let mut acc = 0.0f32;
                    for c in 0..self.cols {
                        let bit = c % 64;
                        let s0 = if (b0[c / 64] >> bit) & 1 == 1 {
                            1.0
                        } else {
                            -1.0
                        };
                        let s1 = if (b1[c / 64] >> bit) & 1 == 1 {
                            1.0
                        } else {
                            -1.0
                        };
                        acc += (s0 * alpha + s1 * half) * x_ref[c];
                    }
                    *y_slot = acc;
                }
            }
        }
    }
}

fn u64s_as_bytes(words: &[u64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 8) }
}

fn rotation_for(cols: usize, rotated: bool) -> Option<IpRht> {
    if rotated {
        Some(IpRht::new(cols, super::ROTATION_SEED))
    } else {
        None
    }
}

/// Rotates every row of `m` into the IP-RHT basis, so `m' · (R x) == m · x`.
pub fn rotate_rows(m: &Mat, seed: u64) -> Mat {
    let rht = IpRht::new(m.cols, seed);
    let mut out = vec![0.0f32; m.data.len()];
    let mut tmp = vec![0.0f32; m.cols];
    for r in 0..m.rows {
        rht.forward(m.row(r), &mut tmp);
        out[r * m.cols..(r + 1) * m.cols].copy_from_slice(&tmp);
    }
    Mat::new(m.rows, m.cols, out)
}

// ----------------------------------------------------------------------------
// Encoders
// ----------------------------------------------------------------------------

/// Q4_K baseline straight from the GGUF bytes (production kernel, no re-encoding).
pub fn q4k(name: &str, info: GgufTensorInfo, raw: Vec<u8>, rows: usize, cols: usize) -> Candidate {
    let bytes = raw.len();
    Candidate {
        name: name.to_string(),
        kind: Kind::Q4K { info, raw },
        rows,
        cols,
        bytes,
        rht: None,
    }
}

/// Shipped "E8" codebook: one u16 per 8 weights + one f32 per 128-weight block.
///
/// NOTE (measured, not assumed): `E8LatticeCodebook::new()` builds 128 centroids
/// whose coordinates are all ±1 with even negative parity — the 7-bit
/// even-parity sign code of a hypercube, not the E8 root system. The nibble
/// encoder below is a different codec (2-bit-per-coordinate grid). The report
/// says this explicitly; the naming is the repository's, the measurement is ours.
pub fn e8_sign(m: &Mat, rotated: bool) -> Candidate {
    assert_eq!(m.cols % BLOCK, 0, "E8 path requires cols % {} == 0", BLOCK);
    let book = E8LatticeCodebook::new();
    let blocks = m.cols / BLOCK;
    let mut codes = Vec::with_capacity(m.rows * blocks * (BLOCK / 8));
    let mut scales = Vec::with_capacity(m.rows * blocks);

    for r in 0..m.rows {
        let row = m.row(r);
        for b in 0..blocks {
            let block = &row[b * BLOCK..(b + 1) * BLOCK];
            // The codec's per-code sub-scale is (nibble + 1) * g / 8 with
            // nibble = min(2|x0|/g, 15); g = 8 * mean|w| makes the reconstructed
            // magnitude track the row's mean magnitude. Chosen before measuring.
            let g = 8.0 * mean_abs(block).max(1e-8);
            scales.push(g);
            for k in 0..BLOCK / 8 {
                let mut chunk = [0.0f32; 8];
                chunk.copy_from_slice(&block[k * 8..k * 8 + 8]);
                codes.push(book.encode_e8(&chunk, g));
            }
        }
    }

    let bytes = codes.len() * 2 + scales.len() * 4;
    Candidate {
        name: if rotated { "E8Sign+RHT" } else { "E8Sign" }.to_string(),
        kind: Kind::E8Sign {
            codes,
            scales,
            book,
        },
        rows: m.rows,
        cols: m.cols,
        bytes,
        rht: rotation_for(m.cols, rotated),
    }
}

/// 2-bit-per-coordinate grid (nibble) codec: 4 bytes per 8 weights + block scale.
pub fn e8_nibble(m: &Mat, rotated: bool) -> Candidate {
    assert_eq!(
        m.cols % BLOCK,
        0,
        "nibble path requires cols % {} == 0",
        BLOCK
    );
    let blocks = m.cols / BLOCK;
    let mut nibbles = Vec::with_capacity(m.rows * blocks * (BLOCK / 2));
    let mut scales = Vec::with_capacity(m.rows * blocks);

    for r in 0..m.rows {
        let row = m.row(r);
        for b in 0..blocks {
            let block = &row[b * BLOCK..(b + 1) * BLOCK];
            // One scale per block, set to block RMS / 4 so the {-1.5..1.5} grid
            // spans roughly ±6 sigma. Fixed a priori, not tuned to the result.
            let mut ss = 0.0f64;
            for &v in block {
                ss += (v as f64) * (v as f64);
            }
            let rms = (ss / BLOCK as f64).sqrt() as f32;
            let scale = (rms / 4.0).max(1e-8);
            scales.push(scale);
            for k in 0..BLOCK / 8 {
                let mut chunk = [0.0f32; 8];
                chunk.copy_from_slice(&block[k * 8..k * 8 + 8]);
                nibbles.extend_from_slice(&E8LatticeCodebook::project_and_encode_to_nibbles(
                    &chunk, scale,
                ));
            }
        }
    }

    let bytes = nibbles.len() + scales.len() * 4;
    Candidate {
        name: if rotated { "E8Nibble+RHT" } else { "E8Nibble" }.to_string(),
        kind: Kind::E8Nibble { nibbles, scales },
        rows: m.rows,
        cols: m.cols,
        bytes,
        rht: rotation_for(m.cols, rotated),
    }
}

/// Production 2-bit integer codec with per-64-block scales (what the runtime ships).
#[allow(deprecated)]
pub fn prod_2bit(m: &Mat, rotated: bool) -> Candidate {
    let rows_data = quantize_2bit_rows(&m.data, m.rows, m.cols);
    let bytes = rows_data.bitplane_0.len() * 8 * 2
        + rows_data.block_scales.len() * 4
        + rows_data.row_scales.len() * 4;
    Candidate {
        name: if rotated {
            "PROD-2bit+RHT"
        } else {
            "PROD-2bit"
        }
        .to_string(),
        kind: Kind::Prod2Bit { rows_data },
        rows: m.rows,
        cols: m.cols,
        bytes,
        rht: rotation_for(m.cols, rotated),
    }
}

/// DualRotor 2-bit Clifford planes (sign + half-step residual).
pub fn dual_rotor(m: &Mat, rotated: bool) -> Candidate {
    let planes = CliffordBinarizedMatrix::binarize(
        &m.data,
        m.rows,
        m.cols,
        CliffordQuantStrategy::DualRotor2Bit,
    );
    let bytes = planes.bitplane_0.len() * 8 * 2 + planes.row_scales.len() * 4;
    Candidate {
        name: if rotated {
            "DualRotor+RHT"
        } else {
            "DualRotor"
        }
        .to_string(),
        kind: Kind::DualRotor { planes },
        rows: m.rows,
        cols: m.cols,
        bytes,
        rht: rotation_for(m.cols, rotated),
    }
}

/// INT8 per-row codec used for the Q8 hot stratum in Step 4.
pub fn int8_rows(m: &Mat) -> (Vec<i8>, Vec<f32>) {
    let mut q = Vec::with_capacity(m.data.len());
    let mut s = Vec::with_capacity(m.rows);
    for r in 0..m.rows {
        let (row, scale) = versorc_moe::core::quant::quantize_int8_row(m.row(r));
        q.extend_from_slice(&row);
        s.push(scale);
    }
    (q, s)
}

/// Applies INT8 rows produced by [`int8_rows`].
pub fn int8_matvec(q: &[i8], scales: &[f32], cols: usize, x: &[f32], y: &mut [f32]) {
    let blocks = cols.div_ceil(32);
    let mut xi = vec![0i8; cols];
    let mut xs = vec![1.0f32; blocks];
    let mut xsum = vec![0i32; blocks];
    let nblocks = versorc_moe::core::quant::quantize_activation_blocks(x, &mut xi, &mut xs, &mut xsum);
    #[cfg(target_arch = "x86_64")]
    let avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    let rows = y.len();
    for r in 0..rows {
        y[r] = unsafe {
            versorc_moe::core::quant::int8_dot_blocks(
                q.as_ptr().add(r * cols),
                &xi,
                &xs,
                cols,
                nblocks,
                avx2,
            )
        } * scales[r];
    }
}

/// DualRotor planes exposed for the Step-2 routing analysis.
pub fn dual_rotor_planes(m: &Mat) -> CliffordBinarizedMatrix {
    CliffordBinarizedMatrix::binarize(
        &m.data,
        m.rows,
        m.cols,
        CliffordQuantStrategy::DualRotor2Bit,
    )
}
