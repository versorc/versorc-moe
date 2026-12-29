// ============================================================================
// VERSORC-CORE: AUTONOMOUS .VRC v6 CONTAINER SPECIFICATION & ZERO-COPY ENGINE
// License: Apache-2.0
//
// 100% Standalone Data-Oriented Programming (DOP) Container.
// Eliminates GGUF companion file dependencies.
// ============================================================================

use std::fs::OpenOptions;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use rayon::prelude::*;

use super::{
    align_to_4096, align_to_64, compute_crc32_slices, VrcError, VrcExpertEntry, VrcMoeLayerHeader,
    VrcMoeLayerPayload,
};

pub const VRC_MAGIC_V6: [u8; 4] = *b"VRC6";
pub const VRC_VERSION_6: u32 = 6;

pub const VRC_FLAG_AUTONOMOUS_MOE: u32 = 1 << 0;
pub const VRC_FLAG_AUTONOMOUS_QK_NORM: u32 = 1 << 1;
pub const VRC_FLAG_AUTONOMOUS_SHARED_EXP: u32 = 1 << 2;
pub const VRC_FLAG_AUTONOMOUS_ROPE_NEOX: u32 = 1 << 3;
pub const VRC_FLAG_AUTONOMOUS_ARCH_EXPLICIT: u32 = 1 << 4;
pub const VRC_FLAG_AUTONOMOUS_ARCH_SHIFT: u32 = 5;
pub const VRC_FLAG_AUTONOMOUS_ARCH_MASK: u32 = 0b11 << VRC_FLAG_AUTONOMOUS_ARCH_SHIFT;
pub const VRC_AUTONOMOUS_ARCH_DEEPSEEK: u32 = 0;
pub const VRC_AUTONOMOUS_ARCH_OLMOE: u32 = 1;
pub const VRC_AUTONOMOUS_ARCH_GRANITEMOE: u32 = 2;
pub const VRC_AUTONOMOUS_ARCH_QWEN3NEXT: u32 = 3;
pub const VRC_FLAG_AUTONOMOUS_NORM_TOPK_EXPLICIT: u32 = 1 << 7;
pub const VRC_FLAG_AUTONOMOUS_NORM_TOPK_PROB: u32 = 1 << 8;
pub const VRC_FLAG_AUTONOMOUS_CLIFFORD3: u32 = 1 << 9;
pub const VRC_FLAG_AUTONOMOUS_CHAT_TEMPLATE: u32 = 1 << 10;
pub const VRC_FLAG_AUTONOMOUS_CLIFFORD3_G64: u32 = 1 << 11;
pub const VRC_FLAG_AUTONOMOUS_CLIFFORD4_DP4A: u32 = 1 << 12;
pub const VRC_FLAG_AUTONOMOUS_E8_DP4A: u32 = 1 << 13;
pub const VRC_FLAG_AUTONOMOUS_QK_NORM_PER_HEAD: u32 = 1 << 14;
/// Indicates bytes `56..64` hold a real truncated BLAKE3 digest over the file (with `56..64` zeroed).
pub const VRC_FLAG_AUTONOMOUS_BLAKE3_PREFIX: u32 = 1 << 15;

/// Computes the 64-bit little-endian truncated BLAKE3 digest of a `.vrc v6` file
/// with header bytes `56..64` (`header_blake3_prefix`) treated as zero.
pub fn compute_vrc_file_blake3_prefix(path: &Path) -> Result<u64, VrcError> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let mut offset = 0usize;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        if offset < 64 && offset + n > 56 {
            let z_start = 56usize.saturating_sub(offset);
            let z_end = 64usize.saturating_sub(offset).min(n);
            buf[z_start..z_end].fill(0);
        }
        hasher.update(&buf[..n]);
        offset += n;
    }
    let digest = hasher.finalize();
    let mut prefix = [0u8; 8];
    prefix.copy_from_slice(&digest.as_bytes()[..8]);
    Ok(u64::from_le_bytes(prefix))
}

/// Canonical default Dyadic Walsh-Hadamard Versor seed for Clifford-rotated containers.
pub const VRC_CLIFFORD3_DEFAULT_SEED: u64 = 0x5645_5253_4F52_4331;

/// Returns `true` if `fmt` is any Dyadic Walsh-Hadamard Versor rotated format
/// (`Clifford3` = 6, `Clifford3-G64` = 7, `Clifford4-Sym-DP4A` = 9, `E8-DP4A` = 10).
#[inline(always)]
pub const fn is_clifford_format(fmt: u32) -> bool {
    fmt == VRC_TENSOR_FORMAT_CLIFFORD3
        || fmt == VRC_TENSOR_FORMAT_CLIFFORD3_G64
        || fmt == VRC_TENSOR_FORMAT_CLIFFORD4_DP4A
        || fmt == VRC_TENSOR_FORMAT_E8_DP4A
}

/// Computes the byte length of a `Clifford3` packed weight matrix `(rows x cols)`,
/// zero-padding columns from Modulo-64 to a 128-column `Clifford3BitCacheLine64` boundary.
#[inline]
pub const fn clifford3_matrix_bytes(rows: usize, cols: usize) -> usize {
    let padded_cols = cols.div_ceil(128) * 128;
    rows * (padded_cols / 128) * 64
}

/// Computes the byte length of a `Clifford3-G64` (`3.25 bpw`, `52 B / 128 weights`) matrix.
#[inline]
pub const fn clifford3_g64_matrix_bytes(rows: usize, cols: usize) -> usize {
    let padded_cols = cols.div_ceil(128) * 128;
    rows * (padded_cols / 128) * versorc_math::quantization::CLIFFORD3_G64_PAIR_BYTES
}

/// Computes the byte length of a `Clifford4-Sym-DP4A` (`4.25 bpw`, `68 B / 128 weights`) matrix.
#[inline]
pub const fn clifford4_dp4a_matrix_bytes(rows: usize, cols: usize) -> usize {
    let padded_cols = cols.div_ceil(128) * 128;
    rows * (padded_cols / 128) * versorc_math::quantization::CLIFFORD4_DP4A_PAIR_BYTES
}

/// Computes the byte length of a Gosset `E8-DP4A` (`2.25 bpw`, `36 B / 128 weights`) matrix.
#[inline]
pub const fn e8_dp4a_matrix_bytes(rows: usize, cols: usize) -> usize {
    let padded_cols = cols.div_ceil(128) * 128;
    rows * (padded_cols / 128) * versorc_math::quantization::E8_DP4A_PAIR_BYTES
}

/// Computes the packed matrix byte length for any Clifford rotated codec (`6`, `7`, `9`, or `10`).
#[inline]
pub const fn clifford_matrix_bytes_for_format(fmt: u32, rows: usize, cols: usize) -> usize {
    match fmt {
        VRC_TENSOR_FORMAT_CLIFFORD3_G64 => clifford3_g64_matrix_bytes(rows, cols),
        VRC_TENSOR_FORMAT_CLIFFORD4_DP4A => clifford4_dp4a_matrix_bytes(rows, cols),
        VRC_TENSOR_FORMAT_E8_DP4A => e8_dp4a_matrix_bytes(rows, cols),
        _ => clifford3_matrix_bytes(rows, cols),
    }
}

/// Evaluates `y = W * x_rot` over a `Clifford3` packed byte slice, dispatching
/// across Rayon worker threads when `rows >= 128` (matching `matvec_asym64`).
#[inline]
pub fn matvec_clifford3_parallel(
    bytes: &[u8],
    rows: usize,
    padded_cols: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    use rayon::prelude::*;
    assert_eq!(x_rot.len(), padded_cols);
    assert_eq!(out.len(), rows);
    assert_eq!(padded_cols % 128, 0);
    let row_bytes = (padded_cols / 128) * 64;
    let total_bytes = rows * row_bytes;
    assert!(bytes.len() >= total_bytes);
    let used_bytes = &bytes[..total_bytes];

    if rows >= 128 {
        out.par_chunks_mut(64)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let start_r = chunk_idx * 64;
                let chunk_rows = out_chunk.len();
                let byte_slice =
                    &used_bytes[start_r * row_bytes..(start_r + chunk_rows) * row_bytes];
                versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2(
                    byte_slice,
                    chunk_rows,
                    padded_cols,
                    x_rot,
                    out_chunk,
                );
            });
    } else {
        versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2(
            used_bytes,
            rows,
            padded_cols,
            x_rot,
            out,
        );
    }
}

/// Evaluates `y = W * x_rot` over a `Clifford3-G64` (`3.25 bpw`) packed byte slice.
#[inline]
pub fn matvec_clifford3_g64_parallel(
    bytes: &[u8],
    rows: usize,
    padded_cols: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    use rayon::prelude::*;
    assert_eq!(x_rot.len(), padded_cols);
    assert_eq!(out.len(), rows);
    assert_eq!(padded_cols % 128, 0);
    let row_bytes = (padded_cols / 128) * versorc_math::quantization::CLIFFORD3_G64_PAIR_BYTES;
    let total_bytes = rows * row_bytes;
    assert!(bytes.len() >= total_bytes);
    let used_bytes = &bytes[..total_bytes];

    if rows >= 128 {
        out.par_chunks_mut(64)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let start_r = chunk_idx * 64;
                let chunk_rows = out_chunk.len();
                let byte_slice =
                    &used_bytes[start_r * row_bytes..(start_r + chunk_rows) * row_bytes];
                versorc_math::quantization::matvec_clifford3_g64_bytes_prerotated(
                    byte_slice,
                    chunk_rows,
                    padded_cols,
                    x_rot,
                    out_chunk,
                );
            });
    } else {
        versorc_math::quantization::matvec_clifford3_g64_bytes_prerotated(
            used_bytes,
            rows,
            padded_cols,
            x_rot,
            out,
        );
    }
}

/// Evaluates `y = W * x_rot` over a `Clifford4-Sym-DP4A` (`4.25 bpw`) packed byte slice
/// using a pre-quantized AVX2 `PreparedClifford4Input` (quantizes `x_rot` once per call).
#[inline]
pub fn matvec_clifford4_dp4a_prepared_parallel(
    bytes: &[u8],
    rows: usize,
    prep: &versorc_math::quantization::PreparedClifford4Input,
    out: &mut [f32],
) {
    use rayon::prelude::*;
    assert_eq!(out.len(), rows);
    let padded_cols = prep.padded_cols;
    assert_eq!(padded_cols % 128, 0);
    let row_bytes = (padded_cols / 128) * versorc_math::quantization::CLIFFORD4_DP4A_PAIR_BYTES;
    let total_bytes = rows * row_bytes;
    assert!(bytes.len() >= total_bytes);
    let used_bytes = &bytes[..total_bytes];

    if rows >= 128 {
        out.par_chunks_mut(64)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let start_r = chunk_idx * 64;
                let chunk_rows = out_chunk.len();
                let byte_slice =
                    &used_bytes[start_r * row_bytes..(start_r + chunk_rows) * row_bytes];
                versorc_math::quantization::matvec_clifford4_dp4a_prepared(
                    byte_slice,
                    chunk_rows,
                    prep,
                    out_chunk,
                );
            });
    } else {
        versorc_math::quantization::matvec_clifford4_dp4a_prepared(used_bytes, rows, prep, out);
    }
}

/// Evaluates `y = W * x_rot` over a `Clifford4-Sym-DP4A` (`4.25 bpw`) packed byte slice.
#[inline]
pub fn matvec_clifford4_dp4a_parallel(
    bytes: &[u8],
    rows: usize,
    padded_cols: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    assert_eq!(x_rot.len(), padded_cols);
    assert_eq!(padded_cols % 128, 0);
    let prep = versorc_math::quantization::PreparedClifford4Input::from_prerotated(x_rot);
    matvec_clifford4_dp4a_prepared_parallel(bytes, rows, &prep, out);
}

/// Evaluates `y = W * x_rot` over a Gosset `E8-DP4A` (`2.25 bpw`) packed byte slice
/// using a pre-quantized `PreparedClifford4Input` (zero-shuffle layout shared with Clifford4).
#[inline]
pub fn matvec_e8_dp4a_prepared_parallel(
    bytes: &[u8],
    rows: usize,
    prep: &versorc_math::quantization::PreparedClifford4Input,
    out: &mut [f32],
) {
    use rayon::prelude::*;
    assert_eq!(out.len(), rows);
    let padded_cols = prep.padded_cols;
    assert_eq!(padded_cols % 128, 0);
    let row_bytes = (padded_cols / 128) * versorc_math::quantization::E8_DP4A_PAIR_BYTES;
    let total_bytes = rows * row_bytes;
    assert!(bytes.len() >= total_bytes);
    let used_bytes = &bytes[..total_bytes];

    if rows >= 128 {
        out.par_chunks_mut(64)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let start_r = chunk_idx * 64;
                let chunk_rows = out_chunk.len();
                let byte_slice =
                    &used_bytes[start_r * row_bytes..(start_r + chunk_rows) * row_bytes];
                versorc_math::quantization::matvec_e8_dp4a_prepared(
                    byte_slice,
                    chunk_rows,
                    prep,
                    out_chunk,
                );
            });
    } else {
        versorc_math::quantization::matvec_e8_dp4a_prepared(used_bytes, rows, prep, out);
    }
}

/// Evaluates `y = W * x_rot` over a Gosset `E8-DP4A` (`2.25 bpw`) packed byte slice.
#[inline]
pub fn matvec_e8_dp4a_parallel(
    bytes: &[u8],
    rows: usize,
    padded_cols: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    assert_eq!(x_rot.len(), padded_cols);
    assert_eq!(padded_cols % 128, 0);
    let prep = versorc_math::quantization::PreparedClifford4Input::from_prerotated(x_rot);
    matvec_e8_dp4a_prepared_parallel(bytes, rows, &prep, out);
}

/// Unified CPU dispatcher for any Clifford-rotated matrix (`6`, `7`, `9`, or `10`).
#[inline]
pub fn matvec_clifford_any_parallel(
    fmt: u32,
    bytes: &[u8],
    rows: usize,
    padded_cols: usize,
    x_rot: &[f32],
    out: &mut [f32],
) {
    match fmt {
        VRC_TENSOR_FORMAT_CLIFFORD3_G64 => {
            matvec_clifford3_g64_parallel(bytes, rows, padded_cols, x_rot, out)
        }
        VRC_TENSOR_FORMAT_CLIFFORD4_DP4A => {
            matvec_clifford4_dp4a_parallel(bytes, rows, padded_cols, x_rot, out)
        }
        VRC_TENSOR_FORMAT_E8_DP4A => matvec_e8_dp4a_parallel(bytes, rows, padded_cols, x_rot, out),
        _ => matvec_clifford3_parallel(bytes, rows, padded_cols, x_rot, out),
    }
}

/// Format tags for tensors in .vrc v6
pub const VRC_TENSOR_FORMAT_FP32: u32 = 0;
pub const VRC_TENSOR_FORMAT_FP16: u32 = 1;
pub const VRC_TENSOR_FORMAT_INT4: u32 = 4;
pub const VRC_TENSOR_FORMAT_ASYM64: u32 = 5;
pub const VRC_TENSOR_FORMAT_CLIFFORD3: u32 = 6;
pub const VRC_TENSOR_FORMAT_CLIFFORD3_G64: u32 = 7;
pub const VRC_TENSOR_FORMAT_INT8: u32 = 8;
pub const VRC_TENSOR_FORMAT_CLIFFORD4_DP4A: u32 = 9;
pub const VRC_TENSOR_FORMAT_E8_DP4A: u32 = 10;

/// SECTION 0: Autonomous Main Header — Exactly 128 bytes (2 L1 cache lines)
/// Encapsulates complete attention/MoE hyperparameters to eliminate GGUF dependency.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VrcAutonomousHeader {
    // --- Cache Line 0 (64 bytes): Identity & Section Offsets ---
    pub magic: [u8; 4],             // 0..4:   b"VRC6"
    pub version: u32,               // 4..8:   6
    pub flags: u32,                 // 8..12:  Bit 0: MoE, Bit 1: QK-Norm, Bit 2: SharedExp
    pub vocab_size: u32,            // 12..16: Vocabulary size
    pub tokenizer_offset: u64,      // 16..24: Section 1 Offset (4096B/64B aligned)
    pub global_tensors_offset: u64, // 24..32: Section 2 Offset (Embeddings + LM Head)
    pub layer_table_offset: u64,    // 32..40: Section 3 Offset (Attention Descriptors Table)
    pub moe_strata_offset: u64,     // 40..48: Section 4 Offset (MoE Strata 4096B DMA)
    pub total_file_bytes: u64,      // 48..56: Total file size for mmap boundary validation
    pub header_blake3_prefix: u64,  // 56..64: Fast integrity checksum prefix

    // --- Cache Line 1 (64 bytes): Model Geometry & RoPE Parameters ---
    pub d_model: u32,          // 64..68
    pub n_layers: u32,         // 68..72
    pub n_heads: u32,          // 72..76
    pub n_kv_heads: u32,       // 76..80
    pub head_dim: u32,         // 80..84
    pub ffn_hidden_dim: u32,   // 84..88: Dense FFN dimension
    pub moe_expert_dim: u32,   // 88..92: Intermediate hidden dimension per expert
    pub n_experts: u32,        // 92..96: Total routed experts per layer
    pub n_experts_active: u32, // 96..100: Top-K active experts
    pub n_shared_experts: u32, // 100..104: Shared experts (DeepSeek/Qwen)
    pub rope_freq_base: f32,   // 104..108: RoPE frequency base theta (e.g., 10000.0 or 1000000.0)
    pub rms_norm_eps: f32,     // 108..112: RMSNorm epsilon (e.g., 1e-6)
    pub embedding_scale: f32,  // 112..116: Input embedding multiplier (Granite=12.0, default 1.0)
    pub residual_scale: f32, // 116..120: Residual connection multiplier (Granite=0.22, default 1.0)
    pub attention_scale: f32, // 120..124: Attention scale multiplier (Granite=0.015625, <=0 means 1/sqrt(head_dim))
    pub logit_scale: f32,     // 124..128: Final logit divisor (Granite=6.0, default 1.0)
}
const _: () = assert!(std::mem::size_of::<VrcAutonomousHeader>() == 128);

impl VrcAutonomousHeader {
    #[inline(always)]
    pub fn get_embedding_scale(&self) -> f32 {
        if self.embedding_scale > 0.0 {
            self.embedding_scale
        } else {
            1.0
        }
    }

    #[inline(always)]
    pub fn get_residual_scale(&self) -> f32 {
        if self.residual_scale > 0.0 {
            self.residual_scale
        } else {
            1.0
        }
    }

    #[inline(always)]
    pub fn get_attention_scale(&self) -> Option<f32> {
        if self.attention_scale > 0.0 {
            Some(self.attention_scale)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn get_logit_scale(&self) -> f32 {
        if self.logit_scale > 0.0 {
            self.logit_scale
        } else {
            1.0
        }
    }

    /// Returns the explicitly encoded architecture string when present in `flags`.
    /// Older v6 containers without `VRC_FLAG_AUTONOMOUS_ARCH_EXPLICIT` return `None`.
    pub fn explicit_arch_name(&self) -> Option<&'static str> {
        if (self.flags & VRC_FLAG_AUTONOMOUS_ARCH_EXPLICIT) == 0 {
            return None;
        }
        let code = (self.flags & VRC_FLAG_AUTONOMOUS_ARCH_MASK) >> VRC_FLAG_AUTONOMOUS_ARCH_SHIFT;
        Some(match code {
            VRC_AUTONOMOUS_ARCH_OLMOE => "olmoe",
            VRC_AUTONOMOUS_ARCH_GRANITEMOE => "granitemoe",
            VRC_AUTONOMOUS_ARCH_QWEN3NEXT => "qwen",
            _ => "deepseek",
        })
    }

    /// Returns the explicit `norm_topk_prob` boolean when persisted in `flags`.
    pub fn explicit_norm_topk_prob(&self) -> Option<bool> {
        if (self.flags & VRC_FLAG_AUTONOMOUS_NORM_TOPK_EXPLICIT) == 0 {
            return None;
        }
        Some((self.flags & VRC_FLAG_AUTONOMOUS_NORM_TOPK_PROB) != 0)
    }

    #[inline(always)]
    pub fn is_clifford3(&self) -> bool {
        (self.flags & VRC_FLAG_AUTONOMOUS_CLIFFORD3) != 0
    }

    #[inline(always)]
    pub fn is_clifford3_g64(&self) -> bool {
        (self.flags & VRC_FLAG_AUTONOMOUS_CLIFFORD3_G64) != 0
    }

    #[inline(always)]
    pub fn is_clifford4_dp4a(&self) -> bool {
        (self.flags & VRC_FLAG_AUTONOMOUS_CLIFFORD4_DP4A) != 0
    }

    #[inline(always)]
    pub fn is_e8_dp4a(&self) -> bool {
        (self.flags & VRC_FLAG_AUTONOMOUS_E8_DP4A) != 0
    }

    #[inline(always)]
    pub fn is_qk_norm_per_head(&self) -> bool {
        (self.flags & VRC_FLAG_AUTONOMOUS_QK_NORM_PER_HEAD) != 0
    }

    /// Returns `true` if this container uses Dyadic Walsh-Hadamard Versor rotation
    /// (`Clifford3`, `Clifford3-G64`, `Clifford4-Sym-DP4A`, or `E8-DP4A`).
    #[inline(always)]
    pub fn is_clifford_rotated(&self) -> bool {
        (self.flags
            & (VRC_FLAG_AUTONOMOUS_CLIFFORD3
                | VRC_FLAG_AUTONOMOUS_CLIFFORD3_G64
                | VRC_FLAG_AUTONOMOUS_CLIFFORD4_DP4A
                | VRC_FLAG_AUTONOMOUS_E8_DP4A))
            != 0
    }

    /// Returns the primary tensor/expert quant format tag (`5`, `6`, `7`, `9`, or `10`).
    #[inline(always)]
    pub fn default_quant_type(&self) -> u32 {
        if self.is_clifford4_dp4a() {
            VRC_TENSOR_FORMAT_CLIFFORD4_DP4A
        } else if self.is_e8_dp4a() {
            VRC_TENSOR_FORMAT_E8_DP4A
        } else if self.is_clifford3_g64() {
            VRC_TENSOR_FORMAT_CLIFFORD3_G64
        } else if self.is_clifford3() {
            VRC_TENSOR_FORMAT_CLIFFORD3
        } else {
            VRC_TENSOR_FORMAT_ASYM64
        }
    }

    /// Human-readable codec descriptor for CLI / worker telemetry.
    #[inline(always)]
    pub fn codec_display_name(&self) -> &'static str {
        if self.is_clifford4_dp4a() && self.is_e8_dp4a() {
            "Mixed Strata: Clifford4-DP4A (4.25 bpw Hot) + E8-DP4A (2.25 bpw Cold)"
        } else if self.is_clifford4_dp4a() {
            "Clifford4-Sym-DP4A (4.25 bpw, 68B/128w, HW DP4A + Dyadic FWHT)"
        } else if self.is_e8_dp4a() {
            "Gosset E8-DP4A (2.25 bpw, 36B/128w, HW DP4A + Dyadic FWHT)"
        } else if self.is_clifford3_g64() {
            "Clifford3-G64 (3.25 bpw, 52B/128w, Bit-Planar + Dyadic FWHT)"
        } else if self.is_clifford3() {
            "Clifford3 (4.00 bpw, 64B cache-line, Dyadic Walsh-Hadamard Versor)"
        } else {
            "VrcAsym64 (4.50 bpw, 36B blocks)"
        }
    }
}

/// Pre-tokenizer kind encoded in `VrcTokenizerHeader.tokenizer_type` bits `8..15`.
pub const VRC_PRE_TOKENIZER_AUTO: u32 = 0;
pub const VRC_PRE_TOKENIZER_GPT2: u32 = 1;
pub const VRC_PRE_TOKENIZER_REFACT: u32 = 2;
pub const VRC_PRE_TOKENIZER_QWEN2: u32 = 3;
pub const VRC_PRE_TOKENIZER_LLAMA3: u32 = 4;
pub const VRC_PRE_TOKENIZER_DEEPSEEK: u32 = 5;

pub const VRC_TOK_PRE_SHIFT: u32 = 8;
pub const VRC_TOK_PRE_MASK: u32 = 0xFF << VRC_TOK_PRE_SHIFT;
pub const VRC_TOK_ADD_BOS_EXPLICIT: u32 = 1 << 16;
pub const VRC_TOK_ADD_BOS_VALUE: u32 = 1 << 17;

/// SECTION 1: DOP Tokenizer Header — Exactly 64 bytes (1 cache line)
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VrcTokenizerHeader {
    pub string_pool_bytes: u64,     // 0..8
    pub string_offsets_offset: u64, // 8..16:  Offset to [u32; vocab_size + 1]
    pub string_pool_offset: u64,    // 16..24: Offset to [u8; string_pool_bytes]
    pub merges_table_offset: u64,   // 24..32: Offset to [VrcBpeMergeEntry; n_merges]
    pub token_scores_offset: u64, // 32..40: Offset to [f32; vocab_size] (SentencePiece/BPE scores)
    pub vocab_size: u32,          // 40..44
    pub n_merges: u32,            // 44..48
    pub bos_token_id: u32,        // 48..52
    pub eos_token_id: u32,        // 52..56
    pub pad_token_id: u32,        // 56..60
    /// Bits 0..7: base type (0 = BPE, 1 = SPM); bits 8..15: pre-tokenizer kind;
    /// bit 16: add_bos_explicit; bit 17: add_bos_value.
    pub tokenizer_type: u32,      // 60..64
}
const _: () = assert!(std::mem::size_of::<VrcTokenizerHeader>() == 64);

impl VrcTokenizerHeader {
    #[inline(always)]
    pub const fn encode_tokenizer_type(
        base_type: u32,
        pre_kind: u32,
        add_bos: Option<bool>,
    ) -> u32 {
        let mut v = (base_type & 0xFF) | ((pre_kind & 0xFF) << VRC_TOK_PRE_SHIFT);
        if let Some(flag) = add_bos {
            v |= VRC_TOK_ADD_BOS_EXPLICIT;
            if flag {
                v |= VRC_TOK_ADD_BOS_VALUE;
            }
        }
        v
    }

    #[inline(always)]
    pub const fn base_tokenizer_type(&self) -> u32 {
        self.tokenizer_type & 0xFF
    }

    #[inline(always)]
    pub const fn explicit_pre_tokenizer(&self) -> u32 {
        (self.tokenizer_type & VRC_TOK_PRE_MASK) >> VRC_TOK_PRE_SHIFT
    }

    #[inline(always)]
    pub const fn explicit_add_bos(&self) -> Option<bool> {
        if (self.tokenizer_type & VRC_TOK_ADD_BOS_EXPLICIT) == 0 {
            None
        } else {
            Some((self.tokenizer_type & VRC_TOK_ADD_BOS_VALUE) != 0)
        }
    }
}

/// BPE Merge Rule Entry — Exactly 16 bytes (align 16)
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VrcBpeMergeEntry {
    pub token_left: u32,   // 0..4
    pub token_right: u32,  // 4..8
    pub rank: u32,         // 8..12
    pub result_token: u32, // 12..16
}
const _: () = assert!(std::mem::size_of::<VrcBpeMergeEntry>() == 16);

impl VrcBpeMergeEntry {
    #[inline(always)]
    pub fn key(&self) -> u64 {
        ((self.token_left as u64) << 32) | (self.token_right as u64)
    }
}

/// SECTION 2: Global Tensors Header — Exactly 64 bytes (1 cache line)
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VrcGlobalTensorsHeader {
    pub token_embd_offset: u64,    // 0..8:   Offset to Embeddings
    pub token_embd_bytes: u64,     // 8..16:  Length in bytes
    pub output_norm_offset: u64,   // 16..24: Offset to final RMSNorm (FP32)
    pub output_norm_bytes: u64,    // 24..32: Length in bytes
    pub output_weight_offset: u64, // 32..40: Offset to LM Head (output.weight)
    pub output_weight_bytes: u64,  // 40..48: Length in bytes
    pub embd_format: u32,          // 48..52: Embedding format (1 = FP16, 8 = INT8, etc.)
    pub output_format: u32,        // 52..56: Output format (1 = FP16, 5 = VrcAsym64, 8 = INT8)
    pub versor_seed: u64, // 56..64: Clifford3 FWHT versor seed (0 => VRC_CLIFFORD3_DEFAULT_SEED)
}
const _: () = assert!(std::mem::size_of::<VrcGlobalTensorsHeader>() == 64);

impl VrcGlobalTensorsHeader {
    #[inline(always)]
    pub fn resolved_versor_seed(&self) -> u64 {
        if self.versor_seed != 0 {
            self.versor_seed
        } else {
            VRC_CLIFFORD3_DEFAULT_SEED
        }
    }
}

/// Extracts an optional embedded UTF-8 `tokenizer.chat_template` stored at the end of Section 1
/// when `VRC_FLAG_AUTONOMOUS_CHAT_TEMPLATE` is set in `header.flags`.
pub fn extract_chat_template_from_vrc_mmap(
    mmap_slice: &[u8],
    header: &VrcAutonomousHeader,
    tok_header: &VrcTokenizerHeader,
) -> Option<String> {
    if (header.flags & VRC_FLAG_AUTONOMOUS_CHAT_TEMPLATE) == 0 {
        return None;
    }
    let scores_bytes = (tok_header.vocab_size as usize).checked_mul(4)?;
    let scores_end = (tok_header.token_scores_offset as usize).checked_add(scores_bytes)?;
    let tpl_offset = align_to_64(scores_end);
    let gt_offset = (header.global_tensors_offset as usize).min(mmap_slice.len());
    if tpl_offset.checked_add(4)? > gt_offset {
        return None;
    }
    let len_bytes: [u8; 4] = mmap_slice[tpl_offset..tpl_offset + 4].try_into().ok()?;
    let tpl_len = u32::from_le_bytes(len_bytes) as usize;
    if tpl_len == 0 || tpl_offset.checked_add(4)?.checked_add(tpl_len)? > gt_offset {
        return None;
    }
    std::str::from_utf8(&mmap_slice[tpl_offset + 4..tpl_offset + 4 + tpl_len])
        .ok()
        .map(str::to_owned)
}

/// SECTION 3: Per-Layer Dense Descriptor — Exactly 64 bytes (0 hidden padding bytes)
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VrcLayerDenseDescriptor {
    pub attn_norm_offset: u64, // 0..8:   FP32 [d_model]
    pub attn_q_offset: u64,    // 8..16:  VrcAsym64 [n_heads * head_dim, d_model]
    pub attn_k_offset: u64,    // 16..24: VrcAsym64 [n_kv_heads * head_dim, d_model]
    pub attn_v_offset: u64,    // 24..32: VrcAsym64 [n_kv_heads * head_dim, d_model]
    pub attn_out_offset: u64,  // 32..40: VrcAsym64 [d_model, n_heads * head_dim]
    pub ffn_norm_offset: u64,  // 40..48: FP32 [d_model]
    pub qk_norm_offset: u64,   // 48..56: FP32 [head_dim * 2] (0 if not applicable)
    pub layer_idx: u32,        // 56..60: Layer index (0..L)
    pub format_flags: u32,     // 60..64: Layer quantization bitmask
}
const _: () = assert!(std::mem::size_of::<VrcLayerDenseDescriptor>() == 64);

/// In-memory dense layer payload for the AOT compiler.
#[derive(Debug, Clone)]
pub struct VrcAutonomousDenseLayerPayload {
    pub layer_idx: u32,
    pub attn_norm: Vec<f32>,
    pub attn_q: Vec<u8>,
    pub attn_k: Vec<u8>,
    pub attn_v: Vec<u8>,
    pub attn_out: Vec<u8>,
    pub ffn_norm: Vec<f32>,
    pub qk_norm: Vec<f32>,
    pub format_flags: u32,
}

/// Zero-copy memory-mapped model reader for autonomous .vrc v6 containers.
pub struct VrcAutonomousModel {
    region: crate::core::vmm::MmapRegion,
    pub header: VrcAutonomousHeader,
    pub tokenizer_header: VrcTokenizerHeader,
    pub global_tensors: VrcGlobalTensorsHeader,
    /// RAM-cached MoE layer headers (~1 KB) so steady-state routing/Zipf/Tier-3 lookups
    /// never fault file-backed `.vrc` metadata pages (`S6a majflt == 0`).
    moe_layer_headers: Vec<VrcMoeLayerHeader>,
    /// RAM-cached MoE expert descriptors (~32 KB) so `moe_expert_entry` is 100% mmap-free at runtime.
    moe_expert_entries: Vec<Vec<VrcExpertEntry>>,
}

impl VrcAutonomousModel {
    /// Opens and memory-maps an autonomous .vrc v6 file using RAII `MmapRegion`.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, VrcError> {
        let region = crate::core::vmm::MmapRegion::open_readonly(&path, false)?;
        let file_size = region.len();

        if file_size < std::mem::size_of::<VrcAutonomousHeader>() {
            return Err(VrcError::FileTooSmall {
                size: file_size,
                min_required: std::mem::size_of::<VrcAutonomousHeader>(),
            });
        }

        let header: VrcAutonomousHeader = region
            .read_unaligned(0)
            .ok_or(VrcError::BoundsViolation("Failed to read VrcAutonomousHeader"))?;

        if header.magic != VRC_MAGIC_V6 {
            return Err(VrcError::InvalidMagic(header.magic));
        }
        if header.version != VRC_VERSION_6 {
            return Err(VrcError::UnsupportedVersion(header.version));
        }

        // Validate exact container length when total_file_bytes is recorded.
        if header.total_file_bytes > 0 {
            if (file_size as u64) < header.total_file_bytes {
                return Err(VrcError::FileTooSmall {
                    size: file_size,
                    min_required: header.total_file_bytes as usize,
                });
            }
            if (file_size as u64) != header.total_file_bytes {
                return Err(VrcError::BoundsViolation(
                    "File size does not match header.total_file_bytes (unexpected trailing bytes)",
                ));
            }
        }

        // Enforce strict monotonic non-overlapping section ordering.
        if header.tokenizer_offset < 128
            || header.global_tensors_offset <= header.tokenizer_offset
            || header.layer_table_offset <= header.global_tensors_offset
        {
            return Err(VrcError::BoundsViolation(
                "Section offsets are out of order or overlap",
            ));
        }
        if header.flags & VRC_FLAG_AUTONOMOUS_MOE != 0
            && header.moe_strata_offset <= header.layer_table_offset
        {
            return Err(VrcError::BoundsViolation(
                "MoE strata offset overlaps dense layer table",
            ));
        }

        // Validate real BLAKE3 file prefix when present (legacy VRC6AUTO containers remain valid).
        if header.flags & VRC_FLAG_AUTONOMOUS_BLAKE3_PREFIX != 0 {
            let actual_prefix = compute_vrc_file_blake3_prefix(path.as_ref())?;
            if actual_prefix != header.header_blake3_prefix {
                return Err(VrcError::ChecksumMismatch {
                    context: "VRC6 header_blake3_prefix".to_string(),
                    expected: format!("0x{:016x}", header.header_blake3_prefix),
                    actual: format!("0x{:016x}", actual_prefix),
                });
            }
        }

        // Validate 64-byte alignment of sections
        if !header.tokenizer_offset.is_multiple_of(64) {
            return Err(VrcError::InvalidAlignment {
                offset: header.tokenizer_offset,
                expected: 64,
            });
        }
        if !header.global_tensors_offset.is_multiple_of(64) {
            return Err(VrcError::InvalidAlignment {
                offset: header.global_tensors_offset,
                expected: 64,
            });
        }
        if !header.layer_table_offset.is_multiple_of(64) {
            return Err(VrcError::InvalidAlignment {
                offset: header.layer_table_offset,
                expected: 64,
            });
        }
        if header.flags & VRC_FLAG_AUTONOMOUS_MOE != 0
            && !header.moe_strata_offset.is_multiple_of(4096)
        {
            return Err(VrcError::InvalidAlignment {
                offset: header.moe_strata_offset,
                expected: 4096,
            });
        }

        let tok_off = header.tokenizer_offset as usize;
        let tokenizer_header: VrcTokenizerHeader = region
            .read_unaligned(tok_off)
            .ok_or(VrcError::BoundsViolation(
                "Tokenizer header exceeds file boundaries",
            ))?;

        let gt_off = header.global_tensors_offset as usize;
        let global_tensors: VrcGlobalTensorsHeader = region
            .read_unaligned(gt_off)
            .ok_or(VrcError::BoundsViolation(
                "Global tensors header exceeds file boundaries",
            ))?;

        let layer_table_bytes = (header.n_layers as usize)
            .checked_mul(std::mem::size_of::<VrcLayerDenseDescriptor>())
            .ok_or(VrcError::BoundsViolation("Layer table size overflow"))?;
        if (header.layer_table_offset as usize)
            .checked_add(layer_table_bytes)
            .is_none_or(|end| end > file_size)
        {
            return Err(VrcError::BoundsViolation(
                "Layer table exceeds file boundaries",
            ));
        }

        let mut moe_layer_headers = Vec::new();
        let mut moe_expert_entries = Vec::new();
        if header.flags & VRC_FLAG_AUTONOMOUS_MOE != 0 {
            let n_layers = header.n_layers as usize;
            let moe_table_bytes = n_layers
                .checked_mul(std::mem::size_of::<VrcMoeLayerHeader>())
                .ok_or(VrcError::BoundsViolation("MoE layer table size overflow"))?;
            if (header.moe_strata_offset as usize)
                .checked_add(moe_table_bytes)
                .is_none_or(|end| end > file_size)
            {
                return Err(VrcError::BoundsViolation(
                    "MoE layer table exceeds file boundaries",
                ));
            }
            moe_layer_headers.reserve(n_layers);
            moe_expert_entries.reserve(n_layers);
            for l in 0..n_layers {
                let lh_off = (header.moe_strata_offset as usize)
                    + l * std::mem::size_of::<VrcMoeLayerHeader>();
                let lh: VrcMoeLayerHeader = region
                    .read_unaligned(lh_off)
                    .ok_or(VrcError::BoundsViolation("MoE layer header exceeds file"))?;
                if lh.router_bytes > 0
                    && (lh.router_offset as usize)
                        .checked_add(lh.router_bytes as usize)
                        .is_none_or(|end| end > file_size)
                {
                    return Err(VrcError::BoundsViolation(
                        "MoE router tensor exceeds file boundaries",
                    ));
                }
                if lh.shexp_bytes > 0
                    && (lh.shexp_offset as usize)
                        .checked_add(lh.shexp_bytes as usize)
                        .is_none_or(|end| end > file_size)
                {
                    return Err(VrcError::BoundsViolation(
                        "MoE shared expert payload exceeds file boundaries",
                    ));
                }
                let n_exp = lh.n_experts as usize;
                let mut entries = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    let e_off = (lh.expert_table_offset as usize)
                        .checked_add(e * std::mem::size_of::<VrcExpertEntry>())
                        .ok_or(VrcError::BoundsViolation("Expert entry offset overflow"))?;
                    let entry: VrcExpertEntry = region
                        .read_unaligned(e_off)
                        .ok_or(VrcError::BoundsViolation("Expert entry exceeds file"))?;
                    let payload_end = (entry.cold_payload_offset as usize)
                        .checked_add(entry.cold_payload_bytes as usize)
                        .ok_or(VrcError::BoundsViolation("Expert payload offset overflow"))?;
                    if payload_end > file_size {
                        return Err(VrcError::BoundsViolation(
                            "Expert payload exceeds file boundaries",
                        ));
                    }
                    let mat_sum = (entry.gate_bytes as u64)
                        .saturating_add(entry.up_bytes as u64)
                        .saturating_add(entry.down_bytes as u64);
                    if mat_sum > entry.cold_payload_bytes as u64 {
                        return Err(VrcError::BoundsViolation(
                            "Expert gate/up/down sizes exceed cold_payload_bytes",
                        ));
                    }
                    entries.push(entry);
                }
                moe_layer_headers.push(lh);
                moe_expert_entries.push(entries);
            }
        }

        Ok(Self {
            region,
            header,
            tokenizer_header,
            global_tensors,
            moe_layer_headers,
            moe_expert_entries,
        })
    }

    #[inline(always)]
    pub fn raw_mmap_ptr(&self) -> *const u8 {
        self.region.as_ptr()
    }

    #[inline(always)]
    pub fn raw_mmap_len(&self) -> usize {
        self.region.len()
    }

    // --- Tokenizer Slices (DOP zero-heap, bounds & alignment verified) ---

    pub fn tokenizer_string_offsets(&self) -> &[u32] {
        let offset = self.tokenizer_header.string_offsets_offset as usize;
        let count = (self.tokenizer_header.vocab_size as usize).saturating_add(1);
        self.region.slice_aligned::<u32>(offset, count).unwrap_or(&[])
    }

    pub fn tokenizer_string_pool(&self) -> &[u8] {
        let offset = self.tokenizer_header.string_pool_offset as usize;
        let count = self.tokenizer_header.string_pool_bytes as usize;
        self.region.slice_bytes(offset, count).unwrap_or(&[])
    }

    pub fn chat_template(&self) -> Option<String> {
        extract_chat_template_from_vrc_mmap(
            self.region.as_slice(),
            &self.header,
            &self.tokenizer_header,
        )
    }

    pub fn tokenizer_token_str(&self, id: u32) -> Option<&str> {
        let offsets = self.tokenizer_string_offsets();
        let pool = self.tokenizer_string_pool();
        let idx = id as usize;
        if idx.checked_add(1).is_some_and(|next| next < offsets.len()) {
            let start = offsets[idx] as usize;
            let end = offsets[idx + 1] as usize;
            if end <= pool.len() && start <= end {
                return std::str::from_utf8(&pool[start..end]).ok();
            }
        }
        None
    }

    pub fn tokenizer_merges(&self) -> &[VrcBpeMergeEntry] {
        let offset = self.tokenizer_header.merges_table_offset as usize;
        let count = self.tokenizer_header.n_merges as usize;
        self.region
            .slice_aligned::<VrcBpeMergeEntry>(offset, count)
            .unwrap_or(&[])
    }

    pub fn tokenizer_scores(&self) -> &[f32] {
        let offset = self.tokenizer_header.token_scores_offset as usize;
        if offset == 0 {
            return &[];
        }
        let count = self.tokenizer_header.vocab_size as usize;
        self.region.slice_aligned::<f32>(offset, count).unwrap_or(&[])
    }

    // --- Global Tensors Slices ---

    pub fn token_embd_bytes(&self) -> &[u8] {
        let off = self.global_tensors.token_embd_offset as usize;
        let len = self.global_tensors.token_embd_bytes as usize;
        self.region.slice_bytes(off, len).unwrap_or(&[])
    }

    pub fn output_norm_floats(&self) -> &[f32] {
        let off = self.global_tensors.output_norm_offset as usize;
        let count = (self.global_tensors.output_norm_bytes as usize) / 4;
        self.region.slice_aligned::<f32>(off, count).unwrap_or(&[])
    }

    pub fn output_weight_bytes(&self) -> &[u8] {
        let off = self.global_tensors.output_weight_offset as usize;
        let len = self.global_tensors.output_weight_bytes as usize;
        self.region.slice_bytes(off, len).unwrap_or(&[])
    }

    /// Drops clean OS page-cache entries for `[offset .. offset + len]` (`MADV_DONTNEED` +
    /// `POSIX_FADV_DONTNEED` on the interior 4 KiB-aligned subrange) once those tensors have
    /// been uploaded into GPU VRAM / iGPU UMA / pinned host RAM, preventing Linux `kswapd`
    /// from swapping active anonymous runtime pages to zram/swap under multi-model loads.
    pub fn release_cached_range(&self, offset: u64, len: u64) {
        self.region.release_cached_range(offset as usize, len as usize);
    }

    // --- Dense Layer Slices ---

    pub fn layer_descriptor(&self, l: usize) -> Option<&VrcLayerDenseDescriptor> {
        if l >= self.header.n_layers as usize {
            return None;
        }
        let step = l.checked_mul(std::mem::size_of::<VrcLayerDenseDescriptor>())?;
        let off = (self.header.layer_table_offset as usize).checked_add(step)?;
        self.region.ref_aligned::<VrcLayerDenseDescriptor>(off)
    }

    pub fn layer_attn_norm(&self, l: usize) -> Option<&[f32]> {
        let desc = self.layer_descriptor(l)?;
        let off = desc.attn_norm_offset as usize;
        if off == 0 {
            return None;
        }
        self.region
            .slice_aligned::<f32>(off, self.header.d_model as usize)
    }

    pub fn layer_attn_q(&self, l: usize) -> Option<&[u8]> {
        let desc = self.layer_descriptor(l)?;
        let off = desc.attn_q_offset as usize;
        if off == 0 {
            return None;
        }
        let rows = (self.header.n_heads as usize).checked_mul(self.header.head_dim as usize)?;
        let cols = self.header.d_model as usize;
        let bytes = if is_clifford_format(desc.format_flags) {
            clifford_matrix_bytes_for_format(desc.format_flags, rows, cols)
        } else {
            (rows.checked_mul(cols)? / 64).checked_mul(36)?
        };
        self.region.slice_bytes(off, bytes)
    }

    pub fn layer_attn_k(&self, l: usize) -> Option<&[u8]> {
        let desc = self.layer_descriptor(l)?;
        let off = desc.attn_k_offset as usize;
        if off == 0 {
            return None;
        }
        let rows = (self.header.n_kv_heads as usize).checked_mul(self.header.head_dim as usize)?;
        let cols = self.header.d_model as usize;
        let bytes = if is_clifford_format(desc.format_flags) {
            clifford_matrix_bytes_for_format(desc.format_flags, rows, cols)
        } else {
            (rows.checked_mul(cols)? / 64).checked_mul(36)?
        };
        self.region.slice_bytes(off, bytes)
    }

    pub fn layer_attn_v(&self, l: usize) -> Option<&[u8]> {
        let desc = self.layer_descriptor(l)?;
        let off = desc.attn_v_offset as usize;
        if off == 0 {
            return None;
        }
        let rows = (self.header.n_kv_heads as usize).checked_mul(self.header.head_dim as usize)?;
        let cols = self.header.d_model as usize;
        let bytes = if is_clifford_format(desc.format_flags) {
            clifford_matrix_bytes_for_format(desc.format_flags, rows, cols)
        } else {
            (rows.checked_mul(cols)? / 64).checked_mul(36)?
        };
        self.region.slice_bytes(off, bytes)
    }

    pub fn layer_attn_out(&self, l: usize) -> Option<&[u8]> {
        let desc = self.layer_descriptor(l)?;
        let off = desc.attn_out_offset as usize;
        if off == 0 {
            return None;
        }
        let rows = self.header.d_model as usize;
        let cols = (self.header.n_heads as usize).checked_mul(self.header.head_dim as usize)?;
        let bytes = if is_clifford_format(desc.format_flags) {
            clifford_matrix_bytes_for_format(desc.format_flags, rows, cols)
        } else {
            (rows.checked_mul(cols)? / 64).checked_mul(36)?
        };
        self.region.slice_bytes(off, bytes)
    }

    pub fn layer_ffn_norm(&self, l: usize) -> Option<&[f32]> {
        let desc = self.layer_descriptor(l)?;
        let off = desc.ffn_norm_offset as usize;
        if off == 0 {
            return None;
        }
        self.region
            .slice_aligned::<f32>(off, self.header.d_model as usize)
    }

    pub fn layer_qk_norm(&self, l: usize) -> Option<&[f32]> {
        let desc = self.layer_descriptor(l)?;
        let off = desc.qk_norm_offset as usize;
        if off == 0 {
            return None;
        }
        let count = (self.header.n_heads as usize)
            .checked_add(self.header.n_kv_heads as usize)?
            .checked_mul(self.header.head_dim as usize)?;
        self.region.slice_aligned::<f32>(off, count)
    }

    // --- MoE Strata Slices (Section 4) ---

    pub fn moe_layer_header(&self, l: usize) -> Option<&VrcMoeLayerHeader> {
        if self.header.flags & VRC_FLAG_AUTONOMOUS_MOE == 0 {
            return None;
        }
        self.moe_layer_headers.get(l)
    }

    pub fn moe_expert_entry(&self, l: usize, e: usize) -> Option<&VrcExpertEntry> {
        self.moe_expert_entries.get(l)?.get(e)
    }

    pub fn moe_expert_bytes(&self, l: usize, e: usize) -> Option<&[u8]> {
        let entry = self.moe_expert_entry(l, e)?;
        self.region
            .slice_bytes(entry.cold_payload_offset as usize, entry.cold_payload_bytes as usize)
    }

    /// Returns `true` when header bytes `56..64` hold a real truncated BLAKE3 digest.
    #[inline]
    pub fn has_blake3_prefix(&self) -> bool {
        (self.header.flags & VRC_FLAG_AUTONOMOUS_BLAKE3_PREFIX) != 0
    }

    /// Validates an expert's stored IEEE CRC32 against its mapped payload bytes.
    /// Designed to run right during VRAM/UMA/DRAM upload so pages are already hot in L1/L2 cache.
    pub fn verify_expert_crc32(&self, l: usize, e: usize) -> Result<(), VrcError> {
        let entry = self
            .moe_expert_entry(l, e)
            .ok_or(VrcError::BoundsViolation("Expert entry missing for CRC32 check"))?;
        // Pre-hardening VRC6 containers written without VRC_FLAG_AUTONOMOUS_BLAKE3_PREFIX
        // carry 0xFFFF_FFFF as an unpopulated expert CRC32 sentinel. Enforce strictly on
        // all populated entries and on every container carrying VRC_FLAG_AUTONOMOUS_BLAKE3_PREFIX.
        if entry.crc32 == u32::MAX && !self.has_blake3_prefix() {
            return Ok(());
        }
        let bytes = self
            .moe_expert_bytes(l, e)
            .ok_or(VrcError::BoundsViolation("Expert payload missing for CRC32 check"))?;
        let actual = super::compute_crc32(bytes);
        if actual != entry.crc32 {
            return Err(VrcError::ChecksumMismatch {
                context: format!("expert L{} E{} crc32", l, e),
                expected: format!("0x{:08x}", entry.crc32),
                actual: format!("0x{:08x}", actual),
            });
        }
        Ok(())
    }

    pub fn moe_shexp_bytes(&self, l: usize) -> Option<&[u8]> {
        let lh = self.moe_layer_header(l)?;
        if lh.shexp_bytes == 0 {
            return None;
        }
        self.region
            .slice_bytes(lh.shexp_offset as usize, lh.shexp_bytes as usize)
    }

    pub fn moe_router_bytes(&self, l: usize) -> Option<&[u8]> {
        let lh = self.moe_layer_header(l)?;
        if lh.router_bytes == 0 {
            return None;
        }
        self.region
            .slice_bytes(lh.router_offset as usize, lh.router_bytes as usize)
    }
}

/// Serializer for constructing and persisting autonomous .vrc v6 containers with strict DOP alignment.
pub struct VrcAutonomousWriter;

impl VrcAutonomousWriter {
    #[allow(clippy::too_many_arguments)]
    pub fn write_to_file<P: AsRef<Path>>(
        path: P,
        header: VrcAutonomousHeader,
        tok_header: VrcTokenizerHeader,
        string_offsets: &[u32],
        string_pool: &[u8],
        merges: &[VrcBpeMergeEntry],
        token_scores: &[f32],
        global_tensors: VrcGlobalTensorsHeader,
        token_embd: &[u8],
        output_norm: &[f32],
        output_weight: &[u8],
        dense_layers: &[VrcAutonomousDenseLayerPayload],
        moe_layers: Option<&[VrcMoeLayerPayload]>,
    ) -> Result<(), VrcError> {
        Self::write_to_file_with_chat_template(
            path,
            header,
            tok_header,
            string_offsets,
            string_pool,
            merges,
            token_scores,
            None,
            global_tensors,
            token_embd,
            output_norm,
            output_weight,
            dense_layers,
            moe_layers,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_to_file_with_chat_template<P: AsRef<Path>>(
        path: P,
        mut header: VrcAutonomousHeader,
        mut tok_header: VrcTokenizerHeader,
        string_offsets: &[u32],
        string_pool: &[u8],
        merges: &[VrcBpeMergeEntry],
        token_scores: &[f32],
        chat_template: Option<&str>,
        mut global_tensors: VrcGlobalTensorsHeader,
        token_embd: &[u8],
        output_norm: &[f32],
        output_weight: &[u8],
        dense_layers: &[VrcAutonomousDenseLayerPayload],
        moe_layers: Option<&[VrcMoeLayerPayload]>,
    ) -> Result<(), VrcError> {
        let path_ref = path.as_ref();
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path_ref)?;
        let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, file);

        // Section 0: Main Header (128 bytes)
        let header_bytes = 128usize;
        let mut current_offset = align_to_64(header_bytes);

        // Section 1: Tokenizer Header + Slices
        header.tokenizer_offset = current_offset as u64;
        let tok_header_bytes = 64usize;
        current_offset += tok_header_bytes;

        // String offsets
        current_offset = align_to_64(current_offset);
        tok_header.string_offsets_offset = current_offset as u64;
        current_offset += align_to_64(string_offsets.len() * 4);

        // String pool
        current_offset = align_to_64(current_offset);
        tok_header.string_pool_offset = current_offset as u64;
        tok_header.string_pool_bytes = string_pool.len() as u64;
        current_offset += align_to_64(string_pool.len());

        // Merges table
        current_offset = align_to_64(current_offset);
        tok_header.merges_table_offset = current_offset as u64;
        tok_header.n_merges = merges.len() as u32;
        current_offset += align_to_64(std::mem::size_of_val(merges));

        // Token scores
        current_offset = align_to_64(current_offset);
        tok_header.token_scores_offset = current_offset as u64;
        current_offset += align_to_64(token_scores.len() * 4);

        // Optional embedded `tokenizer.chat_template` trailer inside Section 1
        let chat_template_slot = if let Some(tpl) = chat_template.filter(|s| !s.is_empty()) {
            header.flags |= VRC_FLAG_AUTONOMOUS_CHAT_TEMPLATE;
            current_offset = align_to_64(current_offset);
            let off = current_offset;
            current_offset += align_to_64(4 + tpl.len());
            Some((off, tpl.as_bytes()))
        } else {
            None
        };

        // Section 2: Global Tensors
        current_offset = align_to_64(current_offset);
        header.global_tensors_offset = current_offset as u64;
        current_offset += 64; // VrcGlobalTensorsHeader

        // token_embd
        current_offset = align_to_64(current_offset);
        global_tensors.token_embd_offset = current_offset as u64;
        global_tensors.token_embd_bytes = token_embd.len() as u64;
        current_offset += align_to_64(token_embd.len());

        // output_norm
        current_offset = align_to_64(current_offset);
        global_tensors.output_norm_offset = current_offset as u64;
        global_tensors.output_norm_bytes = (output_norm.len() * 4) as u64;
        current_offset += align_to_64(output_norm.len() * 4);

        // output_weight
        current_offset = align_to_64(current_offset);
        global_tensors.output_weight_offset = current_offset as u64;
        global_tensors.output_weight_bytes = output_weight.len() as u64;
        current_offset += align_to_64(output_weight.len());

        // Section 3: Dense Layers Table and Payloads
        current_offset = align_to_64(current_offset);
        header.layer_table_offset = current_offset as u64;
        let n_layers = dense_layers.len();
        let layer_table_bytes = n_layers * std::mem::size_of::<VrcLayerDenseDescriptor>();
        current_offset += align_to_64(layer_table_bytes);

        let mut layer_descriptors = Vec::with_capacity(n_layers);
        for l in dense_layers {
            current_offset = align_to_64(current_offset);
            let attn_norm_off = current_offset as u64;
            current_offset += align_to_64(l.attn_norm.len() * 4);

            current_offset = align_to_64(current_offset);
            let attn_q_off = current_offset as u64;
            current_offset += align_to_64(l.attn_q.len());

            current_offset = align_to_64(current_offset);
            let attn_k_off = current_offset as u64;
            current_offset += align_to_64(l.attn_k.len());

            current_offset = align_to_64(current_offset);
            let attn_v_off = current_offset as u64;
            current_offset += align_to_64(l.attn_v.len());

            current_offset = align_to_64(current_offset);
            let attn_out_off = current_offset as u64;
            current_offset += align_to_64(l.attn_out.len());

            current_offset = align_to_64(current_offset);
            let ffn_norm_off = current_offset as u64;
            current_offset += align_to_64(l.ffn_norm.len() * 4);

            let qk_norm_off = if !l.qk_norm.is_empty() {
                current_offset = align_to_64(current_offset);
                let off = current_offset as u64;
                current_offset += align_to_64(l.qk_norm.len() * 4);
                off
            } else {
                0
            };

            layer_descriptors.push(VrcLayerDenseDescriptor {
                attn_norm_offset: attn_norm_off,
                attn_q_offset: attn_q_off,
                attn_k_offset: attn_k_off,
                attn_v_offset: attn_v_off,
                attn_out_offset: attn_out_off,
                ffn_norm_offset: ffn_norm_off,
                qk_norm_offset: qk_norm_off,
                layer_idx: l.layer_idx,
                format_flags: l.format_flags,
            });
        }

        // Section 4: MoE Strata (if present, aligned to 4096 bytes)
        let mut moe_headers = Vec::new();
        let mut all_expert_entries: Vec<Vec<VrcExpertEntry>> = Vec::new();

        if let Some(moe) = moe_layers {
            header.flags |= VRC_FLAG_AUTONOMOUS_MOE;
            current_offset = align_to_4096(current_offset);
            header.moe_strata_offset = current_offset as u64;

            let moe_layer_table_bytes = moe.len() * std::mem::size_of::<VrcMoeLayerHeader>();
            current_offset += align_to_64(moe_layer_table_bytes);

            for l in moe {
                current_offset = align_to_64(current_offset);
                let n_exp = l.experts.len();
                let expert_table_off = current_offset;
                let expert_table_bytes = n_exp * std::mem::size_of::<VrcExpertEntry>();
                current_offset += align_to_64(expert_table_bytes);

                let router_off = current_offset;
                let router_bytes = l.router_weights.len();
                current_offset += align_to_64(router_bytes);

                let shexp_off = current_offset;
                let shexp_bytes = l.shexp_payload.len();
                current_offset += align_to_64(shexp_bytes);

                let mut expert_entries = Vec::with_capacity(n_exp);
                for exp in &l.experts {
                    current_offset = align_to_4096(current_offset);
                    let cold_off = current_offset;
                    let gate_bytes = exp.gate_asym64.len() as u32;
                    let up_bytes = exp.up_asym64.len() as u32;
                    let down_bytes = exp.down_asym64.len() as u32;
                    let total_expert_bytes = gate_bytes + up_bytes + down_bytes;

                    let expert_crc = compute_crc32_slices(&[
                        &exp.gate_asym64,
                        &exp.up_asym64,
                        &exp.down_asym64,
                    ]);

                    expert_entries.push(VrcExpertEntry {
                        expert_idx: exp.expert_idx,
                        hot_neurons_count: 0,
                        cold_clusters_count: 0,
                        hot_block_bytes: 0,
                        hot_block_offset: 0,
                        cold_payload_offset: cold_off as u64,
                        cold_payload_bytes: total_expert_bytes,
                        crc32: expert_crc,
                        gate_bytes,
                        up_bytes,
                        down_bytes,
                        format_type: exp.format_type,
                        _pad: [0; 8],
                    });

                    current_offset += total_expert_bytes as usize;
                }

                moe_headers.push(VrcMoeLayerHeader {
                    n_experts: l.n_experts,
                    top_k: l.top_k,
                    d_ff_exp: l.d_ff_exp,
                    router_bytes: router_bytes as u32,
                    router_offset: router_off as u64,
                    expert_table_offset: expert_table_off as u64,
                    shexp_offset: shexp_off as u64,
                    shexp_bytes: shexp_bytes as u32,
                    routing_scale: l.routing_scale,
                    norm_topk_prob: if l.norm_topk_prob { 1 } else { 0 },
                    _pad: [0; 12],
                });

                all_expert_entries.push(expert_entries);
            }
        }

        header.total_file_bytes = current_offset as u64;
        header.flags |= VRC_FLAG_AUTONOMOUS_BLAKE3_PREFIX;
        header.header_blake3_prefix = 0;

        // --- Write File Contents sequentially ---
        // 1. Header (128B)
        writer.write_all(bytemuck::bytes_of(&header))?;

        // Padding to Section 1
        pad_to(&mut writer, header.tokenizer_offset as usize)?;

        // 2. Tokenizer Header (64B)
        writer.write_all(bytemuck::bytes_of(&tok_header))?;

        // String offsets
        pad_to(&mut writer, tok_header.string_offsets_offset as usize)?;
        writer.write_all(bytemuck::cast_slice(string_offsets))?;

        // String pool
        pad_to(&mut writer, tok_header.string_pool_offset as usize)?;
        writer.write_all(string_pool)?;

        // Merges table
        pad_to(&mut writer, tok_header.merges_table_offset as usize)?;
        writer.write_all(bytemuck::cast_slice(merges))?;

        // Token scores
        pad_to(&mut writer, tok_header.token_scores_offset as usize)?;
        writer.write_all(bytemuck::cast_slice(token_scores))?;

        if let Some((tpl_off, tpl_bytes)) = chat_template_slot {
            pad_to(&mut writer, tpl_off)?;
            let tpl_len = tpl_bytes.len() as u32;
            writer.write_all(&tpl_len.to_le_bytes())?;
            writer.write_all(tpl_bytes)?;
        }

        // 3. Global Tensors Header (64B)
        pad_to(&mut writer, header.global_tensors_offset as usize)?;
        writer.write_all(bytemuck::bytes_of(&global_tensors))?;

        // token_embd
        pad_to(&mut writer, global_tensors.token_embd_offset as usize)?;
        writer.write_all(token_embd)?;

        // output_norm
        pad_to(&mut writer, global_tensors.output_norm_offset as usize)?;
        writer.write_all(bytemuck::cast_slice(output_norm))?;

        // output_weight
        pad_to(&mut writer, global_tensors.output_weight_offset as usize)?;
        writer.write_all(output_weight)?;

        // 4. Dense Layers Table
        pad_to(&mut writer, header.layer_table_offset as usize)?;
        writer.write_all(bytemuck::cast_slice(&layer_descriptors))?;

        // Dense Layer Payloads
        for (i, l) in dense_layers.iter().enumerate() {
            let desc = &layer_descriptors[i];
            pad_to(&mut writer, desc.attn_norm_offset as usize)?;
            writer.write_all(bytemuck::cast_slice(&l.attn_norm))?;

            pad_to(&mut writer, desc.attn_q_offset as usize)?;
            writer.write_all(&l.attn_q)?;

            pad_to(&mut writer, desc.attn_k_offset as usize)?;
            writer.write_all(&l.attn_k)?;

            pad_to(&mut writer, desc.attn_v_offset as usize)?;
            writer.write_all(&l.attn_v)?;

            pad_to(&mut writer, desc.attn_out_offset as usize)?;
            writer.write_all(&l.attn_out)?;

            pad_to(&mut writer, desc.ffn_norm_offset as usize)?;
            writer.write_all(bytemuck::cast_slice(&l.ffn_norm))?;

            if desc.qk_norm_offset > 0 {
                pad_to(&mut writer, desc.qk_norm_offset as usize)?;
                writer.write_all(bytemuck::cast_slice(&l.qk_norm))?;
            }
        }

        // 5. MoE Strata (if present)
        if let Some(moe) = moe_layers {
            pad_to(&mut writer, header.moe_strata_offset as usize)?;
            writer.write_all(bytemuck::cast_slice(&moe_headers))?;

            for (l_idx, l) in moe.iter().enumerate() {
                let mh = &moe_headers[l_idx];
                let exp_entries = &all_expert_entries[l_idx];

                pad_to(&mut writer, mh.expert_table_offset as usize)?;
                writer.write_all(bytemuck::cast_slice(exp_entries))?;

                pad_to(&mut writer, mh.router_offset as usize)?;
                writer.write_all(&l.router_weights)?;

                pad_to(&mut writer, mh.shexp_offset as usize)?;
                writer.write_all(&l.shexp_payload)?;

                for (e_idx, exp) in l.experts.iter().enumerate() {
                    let ee = &exp_entries[e_idx];
                    pad_to(&mut writer, ee.cold_payload_offset as usize)?;
                    writer.write_all(&exp.gate_asym64)?;
                    writer.write_all(&exp.up_asym64)?;
                    writer.write_all(&exp.down_asym64)?;
                }
            }
        }

        writer.flush()?;
        drop(writer);
        let blake3_prefix = compute_vrc_file_blake3_prefix(path_ref)?;
        let mut patch_file = OpenOptions::new().write(true).open(path_ref)?;
        patch_file.seek(SeekFrom::Start(56))?;
        patch_file.write_all(&blake3_prefix.to_le_bytes())?;
        patch_file.flush()?;
        Ok(())
    }

    /// Streaming `.vrc v6` writer that crystallizes and flushes MoE strata one
    /// layer at a time so compiling 30B–100B+ MoE models stays under `< 2 GiB`
    /// peak heap RAM instead of materializing every quantized expert in memory.
    /// Produces a container byte-for-byte identical to `write_to_file_with_chat_template`.
    #[allow(clippy::too_many_arguments)]
    pub fn write_to_file_streaming<P, F>(
        path: P,
        mut header: VrcAutonomousHeader,
        mut tok_header: VrcTokenizerHeader,
        string_offsets: &[u32],
        string_pool: &[u8],
        merges: &[VrcBpeMergeEntry],
        token_scores: &[f32],
        chat_template: Option<&str>,
        mut global_tensors: VrcGlobalTensorsHeader,
        token_embd: &[u8],
        output_norm: &[f32],
        output_weight: &[u8],
        dense_layers: &[VrcAutonomousDenseLayerPayload],
        n_moe_layers: usize,
        mut produce_moe_layer: F,
    ) -> Result<(), VrcError>
    where
        P: AsRef<Path>,
        F: FnMut(usize) -> Result<VrcMoeLayerPayload, String>,
    {
        let path_ref = path.as_ref();
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path_ref)?;
        let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, file);

        // Section 0: Main Header (128 bytes)
        let header_bytes = 128usize;
        let mut current_offset = align_to_64(header_bytes);

        // Section 1: Tokenizer Header + Slices
        header.tokenizer_offset = current_offset as u64;
        current_offset += 64usize;

        current_offset = align_to_64(current_offset);
        tok_header.string_offsets_offset = current_offset as u64;
        current_offset += align_to_64(string_offsets.len() * 4);

        current_offset = align_to_64(current_offset);
        tok_header.string_pool_offset = current_offset as u64;
        tok_header.string_pool_bytes = string_pool.len() as u64;
        current_offset += align_to_64(string_pool.len());

        current_offset = align_to_64(current_offset);
        tok_header.merges_table_offset = current_offset as u64;
        tok_header.n_merges = merges.len() as u32;
        current_offset += align_to_64(std::mem::size_of_val(merges));

        current_offset = align_to_64(current_offset);
        tok_header.token_scores_offset = current_offset as u64;
        current_offset += align_to_64(token_scores.len() * 4);

        let chat_template_slot = if let Some(tpl) = chat_template.filter(|s| !s.is_empty()) {
            header.flags |= VRC_FLAG_AUTONOMOUS_CHAT_TEMPLATE;
            current_offset = align_to_64(current_offset);
            let off = current_offset;
            current_offset += align_to_64(4 + tpl.len());
            Some((off, tpl.as_bytes()))
        } else {
            None
        };

        // Section 2: Global Tensors
        current_offset = align_to_64(current_offset);
        header.global_tensors_offset = current_offset as u64;
        current_offset += 64;

        current_offset = align_to_64(current_offset);
        global_tensors.token_embd_offset = current_offset as u64;
        global_tensors.token_embd_bytes = token_embd.len() as u64;
        current_offset += align_to_64(token_embd.len());

        current_offset = align_to_64(current_offset);
        global_tensors.output_norm_offset = current_offset as u64;
        global_tensors.output_norm_bytes = (output_norm.len() * 4) as u64;
        current_offset += align_to_64(output_norm.len() * 4);

        current_offset = align_to_64(current_offset);
        global_tensors.output_weight_offset = current_offset as u64;
        global_tensors.output_weight_bytes = output_weight.len() as u64;
        current_offset += align_to_64(output_weight.len());

        // Section 3: Dense Layers Table and Payloads
        current_offset = align_to_64(current_offset);
        header.layer_table_offset = current_offset as u64;
        let n_layers = dense_layers.len();
        let layer_table_bytes = n_layers * std::mem::size_of::<VrcLayerDenseDescriptor>();
        current_offset += align_to_64(layer_table_bytes);

        let mut layer_descriptors = Vec::with_capacity(n_layers);
        for l in dense_layers {
            current_offset = align_to_64(current_offset);
            let attn_norm_off = current_offset as u64;
            current_offset += align_to_64(l.attn_norm.len() * 4);

            current_offset = align_to_64(current_offset);
            let attn_q_off = current_offset as u64;
            current_offset += align_to_64(l.attn_q.len());

            current_offset = align_to_64(current_offset);
            let attn_k_off = current_offset as u64;
            current_offset += align_to_64(l.attn_k.len());

            current_offset = align_to_64(current_offset);
            let attn_v_off = current_offset as u64;
            current_offset += align_to_64(l.attn_v.len());

            current_offset = align_to_64(current_offset);
            let attn_out_off = current_offset as u64;
            current_offset += align_to_64(l.attn_out.len());

            current_offset = align_to_64(current_offset);
            let ffn_norm_off = current_offset as u64;
            current_offset += align_to_64(l.ffn_norm.len() * 4);

            let qk_norm_off = if !l.qk_norm.is_empty() {
                current_offset = align_to_64(current_offset);
                let off = current_offset as u64;
                current_offset += align_to_64(l.qk_norm.len() * 4);
                off
            } else {
                0
            };

            layer_descriptors.push(VrcLayerDenseDescriptor {
                attn_norm_offset: attn_norm_off,
                attn_q_offset: attn_q_off,
                attn_k_offset: attn_k_off,
                attn_v_offset: attn_v_off,
                attn_out_offset: attn_out_off,
                ffn_norm_offset: ffn_norm_off,
                qk_norm_offset: qk_norm_off,
                layer_idx: l.layer_idx,
                format_flags: l.format_flags,
            });
        }

        // Section 4 header reservation (if MoE)
        let moe_layer_table_bytes = if n_moe_layers > 0 {
            header.flags |= VRC_FLAG_AUTONOMOUS_MOE;
            current_offset = align_to_4096(current_offset);
            header.moe_strata_offset = current_offset as u64;
            let table_bytes = n_moe_layers * std::mem::size_of::<VrcMoeLayerHeader>();
            current_offset += align_to_64(table_bytes);
            table_bytes
        } else {
            0
        };

        // --- Write Sections 0..3 sequentially using tracked cursor (zero extra flushes) ---
        let mut pos = 0usize;
        write_tracked(&mut writer, &mut pos, bytemuck::bytes_of(&header))?;

        pad_to_tracked(&mut writer, &mut pos, header.tokenizer_offset as usize)?;
        write_tracked(&mut writer, &mut pos, bytemuck::bytes_of(&tok_header))?;

        pad_to_tracked(&mut writer, &mut pos, tok_header.string_offsets_offset as usize)?;
        write_tracked(&mut writer, &mut pos, bytemuck::cast_slice(string_offsets))?;

        pad_to_tracked(&mut writer, &mut pos, tok_header.string_pool_offset as usize)?;
        write_tracked(&mut writer, &mut pos, string_pool)?;

        pad_to_tracked(&mut writer, &mut pos, tok_header.merges_table_offset as usize)?;
        write_tracked(&mut writer, &mut pos, bytemuck::cast_slice(merges))?;

        pad_to_tracked(&mut writer, &mut pos, tok_header.token_scores_offset as usize)?;
        write_tracked(&mut writer, &mut pos, bytemuck::cast_slice(token_scores))?;

        if let Some((tpl_off, tpl_bytes)) = chat_template_slot {
            pad_to_tracked(&mut writer, &mut pos, tpl_off)?;
            let tpl_len = tpl_bytes.len() as u32;
            write_tracked(&mut writer, &mut pos, &tpl_len.to_le_bytes())?;
            write_tracked(&mut writer, &mut pos, tpl_bytes)?;
        }

        pad_to_tracked(&mut writer, &mut pos, header.global_tensors_offset as usize)?;
        write_tracked(&mut writer, &mut pos, bytemuck::bytes_of(&global_tensors))?;

        pad_to_tracked(&mut writer, &mut pos, global_tensors.token_embd_offset as usize)?;
        write_tracked(&mut writer, &mut pos, token_embd)?;

        pad_to_tracked(&mut writer, &mut pos, global_tensors.output_norm_offset as usize)?;
        write_tracked(&mut writer, &mut pos, bytemuck::cast_slice(output_norm))?;

        pad_to_tracked(&mut writer, &mut pos, global_tensors.output_weight_offset as usize)?;
        write_tracked(&mut writer, &mut pos, output_weight)?;

        pad_to_tracked(&mut writer, &mut pos, header.layer_table_offset as usize)?;
        write_tracked(&mut writer, &mut pos, bytemuck::cast_slice(&layer_descriptors))?;

        for (i, l) in dense_layers.iter().enumerate() {
            let desc = &layer_descriptors[i];
            pad_to_tracked(&mut writer, &mut pos, desc.attn_norm_offset as usize)?;
            write_tracked(&mut writer, &mut pos, bytemuck::cast_slice(&l.attn_norm))?;

            pad_to_tracked(&mut writer, &mut pos, desc.attn_q_offset as usize)?;
            write_tracked(&mut writer, &mut pos, &l.attn_q)?;

            pad_to_tracked(&mut writer, &mut pos, desc.attn_k_offset as usize)?;
            write_tracked(&mut writer, &mut pos, &l.attn_k)?;

            pad_to_tracked(&mut writer, &mut pos, desc.attn_v_offset as usize)?;
            write_tracked(&mut writer, &mut pos, &l.attn_v)?;

            pad_to_tracked(&mut writer, &mut pos, desc.attn_out_offset as usize)?;
            write_tracked(&mut writer, &mut pos, &l.attn_out)?;

            pad_to_tracked(&mut writer, &mut pos, desc.ffn_norm_offset as usize)?;
            write_tracked(&mut writer, &mut pos, bytemuck::cast_slice(&l.ffn_norm))?;

            if desc.qk_norm_offset > 0 {
                pad_to_tracked(&mut writer, &mut pos, desc.qk_norm_offset as usize)?;
                write_tracked(&mut writer, &mut pos, bytemuck::cast_slice(&l.qk_norm))?;
            }
        }

        // --- Section 4: Stream MoE Strata layer-by-layer ---
        let mut moe_headers = Vec::with_capacity(n_moe_layers);
        if n_moe_layers > 0 {
            pad_to_tracked(&mut writer, &mut pos, header.moe_strata_offset as usize)?;
            let placeholder_table = vec![0u8; moe_layer_table_bytes];
            write_tracked(&mut writer, &mut pos, &placeholder_table)?;

            for l_idx in 0..n_moe_layers {
                let layer =
                    produce_moe_layer(l_idx).map_err(|e| VrcError::Io(std::io::Error::other(e)))?;

                current_offset = align_to_64(current_offset);
                let n_exp = layer.experts.len();
                let expert_table_off = current_offset;
                let expert_table_bytes = n_exp * std::mem::size_of::<VrcExpertEntry>();
                current_offset += align_to_64(expert_table_bytes);

                let router_off = current_offset;
                let router_bytes = layer.router_weights.len();
                current_offset += align_to_64(router_bytes);

                let shexp_off = current_offset;
                let shexp_bytes = layer.shexp_payload.len();
                current_offset += align_to_64(shexp_bytes);

                let expert_crcs: Vec<u32> = layer
                    .experts
                    .par_iter()
                    .map(|exp| {
                        compute_crc32_slices(&[
                            &exp.gate_asym64,
                            &exp.up_asym64,
                            &exp.down_asym64,
                        ])
                    })
                    .collect();

                let mut expert_entries = Vec::with_capacity(n_exp);
                for (e_i, exp) in layer.experts.iter().enumerate() {
                    current_offset = align_to_4096(current_offset);
                    let cold_off = current_offset;
                    let gate_bytes = exp.gate_asym64.len() as u32;
                    let up_bytes = exp.up_asym64.len() as u32;
                    let down_bytes = exp.down_asym64.len() as u32;
                    let total_expert_bytes = gate_bytes + up_bytes + down_bytes;

                    expert_entries.push(VrcExpertEntry {
                        expert_idx: exp.expert_idx,
                        hot_neurons_count: 0,
                        cold_clusters_count: 0,
                        hot_block_bytes: 0,
                        hot_block_offset: 0,
                        cold_payload_offset: cold_off as u64,
                        cold_payload_bytes: total_expert_bytes,
                        crc32: expert_crcs[e_i],
                        gate_bytes,
                        up_bytes,
                        down_bytes,
                        format_type: exp.format_type,
                        _pad: [0; 8],
                    });

                    current_offset += total_expert_bytes as usize;
                }

                let mh = VrcMoeLayerHeader {
                    n_experts: layer.n_experts,
                    top_k: layer.top_k,
                    d_ff_exp: layer.d_ff_exp,
                    router_bytes: router_bytes as u32,
                    router_offset: router_off as u64,
                    expert_table_offset: expert_table_off as u64,
                    shexp_offset: shexp_off as u64,
                    shexp_bytes: shexp_bytes as u32,
                    routing_scale: layer.routing_scale,
                    norm_topk_prob: if layer.norm_topk_prob { 1 } else { 0 },
                    _pad: [0; 12],
                };

                pad_to_tracked(&mut writer, &mut pos, mh.expert_table_offset as usize)?;
                write_tracked(&mut writer, &mut pos, bytemuck::cast_slice(&expert_entries))?;

                pad_to_tracked(&mut writer, &mut pos, mh.router_offset as usize)?;
                write_tracked(&mut writer, &mut pos, &layer.router_weights)?;

                pad_to_tracked(&mut writer, &mut pos, mh.shexp_offset as usize)?;
                write_tracked(&mut writer, &mut pos, &layer.shexp_payload)?;

                for (e_idx, exp) in layer.experts.iter().enumerate() {
                    let ee = &expert_entries[e_idx];
                    pad_to_tracked(&mut writer, &mut pos, ee.cold_payload_offset as usize)?;
                    write_tracked(&mut writer, &mut pos, &exp.gate_asym64)?;
                    write_tracked(&mut writer, &mut pos, &exp.up_asym64)?;
                    write_tracked(&mut writer, &mut pos, &exp.down_asym64)?;
                }

                moe_headers.push(mh);
                // `layer` drops right here so quantized expert buffers are freed immediately.
            }
        }

        header.total_file_bytes = current_offset as u64;
        header.flags |= VRC_FLAG_AUTONOMOUS_BLAKE3_PREFIX;
        header.header_blake3_prefix = 0;

        writer.flush()?;
        let mut file = writer.into_inner().map_err(|e| VrcError::Io(e.into_error()))?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(bytemuck::bytes_of(&header))?;
        if n_moe_layers > 0 {
            file.seek(SeekFrom::Start(header.moe_strata_offset))?;
            file.write_all(bytemuck::cast_slice(&moe_headers))?;
        }
        file.flush()?;
        drop(file);
        let blake3_prefix = compute_vrc_file_blake3_prefix(path_ref)?;
        let mut patch_file = OpenOptions::new().write(true).open(path_ref)?;
        patch_file.seek(SeekFrom::Start(56))?;
        patch_file.write_all(&blake3_prefix.to_le_bytes())?;
        patch_file.flush()?;
        Ok(())
    }
}

#[inline]
fn write_tracked<W: Write>(writer: &mut W, pos: &mut usize, data: &[u8]) -> Result<(), VrcError> {
    writer.write_all(data)?;
    *pos += data.len();
    Ok(())
}

#[inline]
fn pad_to_tracked<W: Write>(
    writer: &mut W,
    pos: &mut usize,
    target_offset: usize,
) -> Result<(), VrcError> {
    if target_offset < *pos {
        return Err(VrcError::BoundsViolation(
            "Target offset is behind stream position",
        ));
    }
    let pad_len = target_offset - *pos;
    if pad_len > 0 {
        let zeros = [0u8; 4096];
        let mut rem = pad_len;
        while rem > 0 {
            let chunk = rem.min(zeros.len());
            writer.write_all(&zeros[..chunk])?;
            *pos += chunk;
            rem -= chunk;
        }
    }
    Ok(())
}

#[inline]
fn pad_to<W: Write + Seek>(writer: &mut W, target_offset: usize) -> Result<(), VrcError> {
    let current = writer.stream_position()? as usize;
    if target_offset < current {
        return Err(VrcError::BoundsViolation(
            "Target offset is behind stream position",
        ));
    }
    let pad_len = target_offset - current;
    if pad_len > 0 {
        let zeros = [0u8; 4096];
        let mut rem = pad_len;
        while rem > 0 {
            let chunk = rem.min(zeros.len());
            writer.write_all(&zeros[..chunk])?;
            rem -= chunk;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vrc_autonomous_checked_bounds_and_overflow_rejection() {
        let temp_dir = std::env::temp_dir();
        let file_path = temp_dir.join("test_autonomous_bounds_guard.vrc");

        let header = VrcAutonomousHeader {
            magic: VRC_MAGIC_V6,
            version: VRC_VERSION_6,
            flags: VRC_FLAG_AUTONOMOUS_MOE | VRC_FLAG_AUTONOMOUS_CLIFFORD3,
            vocab_size: 4,
            tokenizer_offset: 0,
            global_tensors_offset: 0,
            layer_table_offset: 0,
            moe_strata_offset: 0,
            total_file_bytes: 0,
            header_blake3_prefix: 0,
            d_model: 128,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 64,
            ffn_hidden_dim: 128,
            moe_expert_dim: 128,
            n_experts: 2,
            n_experts_active: 1,
            n_shared_experts: 0,
            rope_freq_base: 10000.0,
            rms_norm_eps: 1e-5,
            embedding_scale: 1.0,
            residual_scale: 1.0,
            attention_scale: 0.0,
            logit_scale: 1.0,
        };

        let tok_header = VrcTokenizerHeader {
            string_pool_bytes: 4,
            string_offsets_offset: 0,
            string_pool_offset: 0,
            merges_table_offset: 0,
            token_scores_offset: 0,
            vocab_size: 4,
            n_merges: 0,
            bos_token_id: 0,
            eos_token_id: 1,
            pad_token_id: 0,
            tokenizer_type: 0,
        };

        let global_tensors = VrcGlobalTensorsHeader {
            token_embd_offset: 0,
            token_embd_bytes: 0,
            output_norm_offset: 0,
            output_norm_bytes: 0,
            output_weight_offset: 0,
            output_weight_bytes: 0,
            embd_format: VRC_TENSOR_FORMAT_FP16,
            output_format: VRC_TENSOR_FORMAT_CLIFFORD3,
            versor_seed: VRC_CLIFFORD3_DEFAULT_SEED,
        };

        let q_bytes = clifford3_matrix_bytes(128, 128);
        let dense = vec![VrcAutonomousDenseLayerPayload {
            layer_idx: 0,
            attn_norm: vec![1.0; 128],
            attn_q: vec![0x11; q_bytes],
            attn_k: vec![0x22; q_bytes],
            attn_v: vec![0x33; q_bytes],
            attn_out: vec![0x44; q_bytes],
            ffn_norm: vec![1.0; 128],
            qk_norm: Vec::new(),
            format_flags: VRC_TENSOR_FORMAT_CLIFFORD3,
        }];

        let moe = vec![crate::core::vrc::VrcMoeLayerPayload {
            layer_idx: 0,
            n_experts: 2,
            top_k: 1,
            d_ff_exp: 128,
            router_weights: vec![0u8; 2 * 128 * 4],
            shexp_payload: Vec::new(),
            routing_scale: 1.0,
            norm_topk_prob: true,
            experts: vec![
                crate::core::vrc::VrcMoeExpertPayload {
                    expert_idx: 0,
                    gate_asym64: vec![0xAA; q_bytes],
                    up_asym64: vec![0xBB; q_bytes],
                    down_asym64: vec![0xCC; q_bytes],
                    format_type: crate::core::vrc::VRC_EXPERT_FORMAT_CLIFFORD3,
                },
                crate::core::vrc::VrcMoeExpertPayload {
                    expert_idx: 1,
                    gate_asym64: vec![0xDD; q_bytes],
                    up_asym64: vec![0xEE; q_bytes],
                    down_asym64: vec![0xFF; q_bytes],
                    format_type: crate::core::vrc::VRC_EXPERT_FORMAT_CLIFFORD3,
                },
            ],
        }];

        VrcAutonomousWriter::write_to_file(
            &file_path,
            header,
            tok_header,
            &[0, 1, 2, 3, 4],
            b"abcd",
            &[],
            &[0.0; 4],
            global_tensors,
            &vec![0u8; 4 * 128 * 2],
            &vec![1.0f32; 128],
            &vec![0u8; clifford3_matrix_bytes(4, 128)],
            &dense,
            Some(&moe),
        )
        .expect("write autonomous v6");

        let model = VrcAutonomousModel::open(&file_path).expect("open valid v6");
        assert!(model.header.is_clifford3());
        assert_eq!(model.layer_attn_q(0).unwrap().len(), q_bytes);
        assert_eq!(model.moe_expert_bytes(0, 0).unwrap().len(), q_bytes * 3);

        // Craft a header with overflowing / out-of-bounds table offset (aligned to 64B)
        let mut raw_bytes = std::fs::read(&file_path).expect("read raw");
        let bad_off: u64 = !63u64;
        raw_bytes[16..24].copy_from_slice(&bad_off.to_le_bytes()); // tokenizer_offset
        let corrupt_path = temp_dir.join("test_autonomous_overflow.vrc");
        std::fs::write(&corrupt_path, &raw_bytes).expect("write corrupt");

        let res = VrcAutonomousModel::open(&corrupt_path);
        assert!(
            matches!(res, Err(VrcError::BoundsViolation(_))),
            "Expected BoundsViolation on overflowing tokenizer_offset, got {:?}",
            res.err()
        );

        // Verify misaligned attn_norm_offset (not 4-byte aligned for f32) safely returns None instead of UB
        // on a legacy container without the BLAKE3 digest flag.
        let mut misaligned_bytes = std::fs::read(&file_path).expect("read raw");
        let flags_no_b3 = model.header.flags & !VRC_FLAG_AUTONOMOUS_BLAKE3_PREFIX;
        misaligned_bytes[8..12].copy_from_slice(&flags_no_b3.to_le_bytes());
        let layer_table_off = model.header.layer_table_offset as usize;
        // VrcLayerDenseDescriptor: attn_norm_offset is at bytes 0..8
        let bad_norm_off: u64 = (layer_table_off as u64) + 1;
        misaligned_bytes[layer_table_off..layer_table_off + 8]
            .copy_from_slice(&bad_norm_off.to_le_bytes());
        let misaligned_path = temp_dir.join("test_autonomous_misaligned.vrc");
        std::fs::write(&misaligned_path, &misaligned_bytes).expect("write misaligned");
        let m_mis = VrcAutonomousModel::open(&misaligned_path).expect("open misaligned header");
        assert!(
            m_mis.layer_attn_norm(0).is_none(),
            "Misaligned f32 slice offset must return None instead of causing UB"
        );

        let _ = std::fs::remove_file(file_path);
        let _ = std::fs::remove_file(corrupt_path);
        let _ = std::fs::remove_file(misaligned_path);
    }

    #[test]
    fn test_vrc_autonomous_streaming_matches_batch_byte_for_byte() {
        assert_eq!(super::super::compute_crc32(b"123456789"), 0xCBF4_3926);

        let temp_dir = std::env::temp_dir();
        let batch_path = temp_dir.join("test_autonomous_batch_eq.vrc");
        let stream_path = temp_dir.join("test_autonomous_stream_eq.vrc");

        let header = VrcAutonomousHeader {
            magic: VRC_MAGIC_V6,
            version: VRC_VERSION_6,
            flags: VRC_FLAG_AUTONOMOUS_MOE | VRC_FLAG_AUTONOMOUS_CLIFFORD4_DP4A,
            vocab_size: 4,
            tokenizer_offset: 0,
            global_tensors_offset: 0,
            layer_table_offset: 0,
            moe_strata_offset: 0,
            total_file_bytes: 0,
            header_blake3_prefix: 0,
            d_model: 128,
            n_layers: 2,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 64,
            ffn_hidden_dim: 128,
            moe_expert_dim: 128,
            n_experts: 2,
            n_experts_active: 1,
            n_shared_experts: 0,
            rope_freq_base: 10000.0,
            rms_norm_eps: 1e-5,
            embedding_scale: 1.0,
            residual_scale: 1.0,
            attention_scale: 0.0,
            logit_scale: 1.0,
        };
        let tok_header = VrcTokenizerHeader {
            string_pool_bytes: 4,
            string_offsets_offset: 0,
            string_pool_offset: 0,
            merges_table_offset: 0,
            token_scores_offset: 0,
            vocab_size: 4,
            n_merges: 0,
            bos_token_id: 0,
            eos_token_id: 1,
            pad_token_id: 0,
            tokenizer_type: 0,
        };
        let global_tensors = VrcGlobalTensorsHeader {
            token_embd_offset: 0,
            token_embd_bytes: 0,
            output_norm_offset: 0,
            output_norm_bytes: 0,
            output_weight_offset: 0,
            output_weight_bytes: 0,
            embd_format: VRC_TENSOR_FORMAT_FP16,
            output_format: VRC_TENSOR_FORMAT_CLIFFORD4_DP4A,
            versor_seed: VRC_CLIFFORD3_DEFAULT_SEED,
        };
        let q_bytes = clifford_matrix_bytes_for_format(VRC_TENSOR_FORMAT_CLIFFORD4_DP4A, 128, 128);
        let dense: Vec<_> = (0..2)
            .map(|l| VrcAutonomousDenseLayerPayload {
                layer_idx: l,
                attn_norm: vec![1.0; 128],
                attn_q: vec![0x11 + l as u8; q_bytes],
                attn_k: vec![0x22 + l as u8; q_bytes],
                attn_v: vec![0x33 + l as u8; q_bytes],
                attn_out: vec![0x44 + l as u8; q_bytes],
                ffn_norm: vec![1.0; 128],
                qk_norm: vec![1.0; 256],
                format_flags: VRC_TENSOR_FORMAT_CLIFFORD4_DP4A,
            })
            .collect();
        let make_moe_layer = |l: usize| crate::core::vrc::VrcMoeLayerPayload {
            layer_idx: l as u32,
            n_experts: 2,
            top_k: 1,
            d_ff_exp: 128,
            router_weights: vec![0x01 + l as u8; 2 * 128 * 4],
            shexp_payload: Vec::new(),
            routing_scale: 1.0,
            norm_topk_prob: true,
            experts: vec![
                crate::core::vrc::VrcMoeExpertPayload {
                    expert_idx: 0,
                    gate_asym64: vec![0xAA ^ l as u8; q_bytes],
                    up_asym64: vec![0xBB ^ l as u8; q_bytes],
                    down_asym64: vec![0xCC ^ l as u8; q_bytes],
                    format_type: crate::core::vrc::VRC_EXPERT_FORMAT_CLIFFORD4_DP4A,
                },
                crate::core::vrc::VrcMoeExpertPayload {
                    expert_idx: 1,
                    gate_asym64: vec![0xDD ^ l as u8; q_bytes],
                    up_asym64: vec![0xEE ^ l as u8; q_bytes],
                    down_asym64: vec![0xFF ^ l as u8; q_bytes],
                    format_type: crate::core::vrc::VRC_EXPERT_FORMAT_CLIFFORD4_DP4A,
                },
            ],
        };
        let moe = vec![make_moe_layer(0), make_moe_layer(1)];
        let embd = vec![0u8; 4 * 128 * 2];
        let out_norm = vec![1.0f32; 128];
        let out_w = vec![0u8; clifford_matrix_bytes_for_format(VRC_TENSOR_FORMAT_CLIFFORD4_DP4A, 4, 128)];

        VrcAutonomousWriter::write_to_file_with_chat_template(
            &batch_path,
            header,
            tok_header,
            &[0, 1, 2, 3, 4],
            b"abcd",
            &[],
            &[0.0; 4],
            Some("{% for m in messages %}{{ m.content }}{% endfor %}"),
            global_tensors,
            &embd,
            &out_norm,
            &out_w,
            &dense,
            Some(&moe),
        )
        .expect("batch write");

        VrcAutonomousWriter::write_to_file_streaming(
            &stream_path,
            header,
            tok_header,
            &[0, 1, 2, 3, 4],
            b"abcd",
            &[],
            &[0.0; 4],
            Some("{% for m in messages %}{{ m.content }}{% endfor %}"),
            global_tensors,
            &embd,
            &out_norm,
            &out_w,
            &dense,
            2,
            |l| Ok(make_moe_layer(l)),
        )
        .expect("streaming write");

        let b1 = std::fs::read(&batch_path).expect("read batch");
        let b2 = std::fs::read(&stream_path).expect("read stream");
        assert_eq!(b1, b2, "streaming writer must match batch writer byte-for-byte");

        let model = VrcAutonomousModel::open(&stream_path).expect("open streamed v6");
        assert_eq!(model.header.total_file_bytes as usize, b2.len());
        assert_ne!(
            model.header.flags & VRC_FLAG_AUTONOMOUS_BLAKE3_PREFIX,
            0,
            "new VRC6 files must set VRC_FLAG_AUTONOMOUS_BLAKE3_PREFIX"
        );
        assert_eq!(model.moe_expert_bytes(1, 1).unwrap().len(), q_bytes * 3);
        model
            .verify_expert_crc32(1, 1)
            .expect("valid expert CRC32 must pass");

        // Trailing bytes must be rejected strictly.
        let mut with_tail = b2.clone();
        with_tail.push(0xAA);
        std::fs::write(&batch_path, &with_tail).unwrap();
        assert!(VrcAutonomousModel::open(&batch_path).is_err());

        // Flipping 1 byte inside an expert payload must fail both BLAKE3 prefix check and CRC32 check.
        let mut corrupted = b2.clone();
        let entry = model.moe_expert_entry(0, 0).unwrap();
        corrupted[entry.cold_payload_offset as usize] ^= 0x01;
        std::fs::write(&batch_path, &corrupted).unwrap();
        assert!(VrcAutonomousModel::open(&batch_path).is_err());

        // Simulate legacy container without BLAKE3 flag: open succeeds, CRC32 catches bit flip.
        let mut legacy_corrupted = corrupted;
        let orig_flags = u32::from_le_bytes(legacy_corrupted[8..12].try_into().unwrap());
        let legacy_flags = orig_flags & !VRC_FLAG_AUTONOMOUS_BLAKE3_PREFIX;
        legacy_corrupted[8..12].copy_from_slice(&legacy_flags.to_le_bytes());
        std::fs::write(&batch_path, &legacy_corrupted).unwrap();
        let legacy_model =
            VrcAutonomousModel::open(&batch_path).expect("legacy container without BLAKE3 flag opens");
        assert!(legacy_model.verify_expert_crc32(0, 0).is_err());

        // Legacy unpopulated 0xFFFF_FFFF sentinel passes when BLAKE3 flag is absent,
        // but must still fail strictly when BLAKE3 flag is set.
        let mut sentinel = b2.clone();
        let l0_hdr_off = model.header.moe_strata_offset as usize;
        let l0_tbl_off =
            u64::from_le_bytes(sentinel[l0_hdr_off + 24..l0_hdr_off + 32].try_into().unwrap())
                as usize;
        sentinel[l0_tbl_off + 36..l0_tbl_off + 40].copy_from_slice(&u32::MAX.to_le_bytes());
        let new_prefix = {
            std::fs::write(&batch_path, &sentinel).unwrap();
            compute_vrc_file_blake3_prefix(&batch_path).unwrap()
        };
        sentinel[56..64].copy_from_slice(&new_prefix.to_le_bytes());
        std::fs::write(&batch_path, &sentinel).unwrap();
        let signed_sentinel =
            VrcAutonomousModel::open(&batch_path).expect("re-signed sentinel container opens");
        assert!(
            signed_sentinel.verify_expert_crc32(0, 0).is_err(),
            "BLAKE3-flagged containers must strictly reject 0xFFFF_FFFF expert CRC32"
        );
        let s_flags = u32::from_le_bytes(sentinel[8..12].try_into().unwrap())
            & !VRC_FLAG_AUTONOMOUS_BLAKE3_PREFIX;
        sentinel[8..12].copy_from_slice(&s_flags.to_le_bytes());
        std::fs::write(&batch_path, &sentinel).unwrap();
        let legacy_sentinel =
            VrcAutonomousModel::open(&batch_path).expect("legacy sentinel container opens");
        legacy_sentinel
            .verify_expert_crc32(0, 0)
            .expect("legacy container with unpopulated 0xFFFF_FFFF sentinel must remain readable");

        let _ = std::fs::remove_file(batch_path);
        let _ = std::fs::remove_file(stream_path);
    }
}
