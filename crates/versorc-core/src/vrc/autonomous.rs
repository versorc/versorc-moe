// ============================================================================
// VERSORC-CORE: AUTONOMOUS .VRC v6 CONTAINER SPECIFICATION & ZERO-COPY ENGINE
// License: Apache-2.0
//
// 100% Standalone Data-Oriented Programming (DOP) Container.
// Eliminates GGUF companion file dependencies.
// ============================================================================

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Seek, Write};
use std::os::unix::io::AsRawFd;
use std::path::Path;

use super::{
    align_to_4096, align_to_64, VrcError, VrcExpertEntry, VrcMoeLayerHeader, VrcMoeLayerPayload,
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

/// Canonical default Dyadic Walsh-Hadamard Versor seed for `Clifford3` containers.
pub const VRC_CLIFFORD3_DEFAULT_SEED: u64 = 0x5645_5253_4F52_4331;

/// Computes the byte length of a `Clifford3` packed weight matrix `(rows x cols)`,
/// zero-padding columns from Modulo-64 to a 128-column `Clifford3BitCacheLine64` boundary.
#[inline]
pub const fn clifford3_matrix_bytes(rows: usize, cols: usize) -> usize {
    let padded_cols = cols.div_ceil(128) * 128;
    rows * (padded_cols / 128) * 64
}

/// Format tags for tensors in .vrc v6
pub const VRC_TENSOR_FORMAT_FP32: u32 = 0;
pub const VRC_TENSOR_FORMAT_FP16: u32 = 1;
pub const VRC_TENSOR_FORMAT_INT4: u32 = 4;
pub const VRC_TENSOR_FORMAT_ASYM64: u32 = 5;
pub const VRC_TENSOR_FORMAT_CLIFFORD3: u32 = 6;
pub const VRC_TENSOR_FORMAT_INT8: u32 = 8;

/// SECTION 0: Autonomous Main Header — Exactly 128 bytes (2 L1 cache lines)
/// Encapsulates complete attention/MoE hyperparameters to eliminate GGUF dependency.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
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
}

/// SECTION 1: DOP Tokenizer Header — Exactly 64 bytes (1 cache line)
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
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
    pub tokenizer_type: u32,      // 60..64: 0 = BPE (GPT2/Qwen), 1 = SentencePiece/WPM
}
const _: () = assert!(std::mem::size_of::<VrcTokenizerHeader>() == 64);

/// BPE Merge Rule Entry — Exactly 16 bytes (align 16)
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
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
#[derive(Debug, Clone, Copy, PartialEq, Default)]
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

/// SECTION 3: Per-Layer Dense Descriptor — Exactly 64 bytes (0 hidden padding bytes)
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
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
    mmap_ptr: *const u8,
    file_size: usize,
    pub header: VrcAutonomousHeader,
    pub tokenizer_header: VrcTokenizerHeader,
    pub global_tensors: VrcGlobalTensorsHeader,
}

unsafe impl Send for VrcAutonomousModel {}
unsafe impl Sync for VrcAutonomousModel {}

impl VrcAutonomousModel {
    /// Opens and memory-maps an autonomous .vrc v6 file.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, VrcError> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        let file_size = metadata.len() as usize;

        if file_size < std::mem::size_of::<VrcAutonomousHeader>() {
            return Err(VrcError::FileTooSmall {
                size: file_size,
                min_required: std::mem::size_of::<VrcAutonomousHeader>(),
            });
        }

        let fd = file.as_raw_fd();
        let mmap_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                file_size,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };

        if mmap_ptr == libc::MAP_FAILED {
            let errno = unsafe { *libc::__errno_location() };
            return Err(VrcError::MmapFailed(errno));
        }

        let mmap_u8 = mmap_ptr as *const u8;
        let header = unsafe { std::ptr::read_unaligned(mmap_u8 as *const VrcAutonomousHeader) };

        if header.magic != VRC_MAGIC_V6 {
            unsafe { libc::munmap(mmap_ptr, file_size) };
            return Err(VrcError::InvalidMagic(header.magic));
        }
        if header.version != VRC_VERSION_6 {
            unsafe { libc::munmap(mmap_ptr, file_size) };
            return Err(VrcError::UnsupportedVersion(header.version));
        }

        // Validate that mapped file size satisfies total_file_bytes specified in container header
        if header.total_file_bytes > 0 && (file_size as u64) < header.total_file_bytes {
            unsafe { libc::munmap(mmap_ptr, file_size) };
            return Err(VrcError::FileTooSmall {
                size: file_size,
                min_required: header.total_file_bytes as usize,
            });
        }

        // Validate 64-byte alignment of sections
        if header.tokenizer_offset % 64 != 0 {
            unsafe { libc::munmap(mmap_ptr, file_size) };
            return Err(VrcError::InvalidAlignment {
                offset: header.tokenizer_offset,
                expected: 64,
            });
        }
        if header.global_tensors_offset % 64 != 0 {
            unsafe { libc::munmap(mmap_ptr, file_size) };
            return Err(VrcError::InvalidAlignment {
                offset: header.global_tensors_offset,
                expected: 64,
            });
        }
        if header.layer_table_offset % 64 != 0 {
            unsafe { libc::munmap(mmap_ptr, file_size) };
            return Err(VrcError::InvalidAlignment {
                offset: header.layer_table_offset,
                expected: 64,
            });
        }
        if header.flags & VRC_FLAG_AUTONOMOUS_MOE != 0 && header.moe_strata_offset % 4096 != 0 {
            unsafe { libc::munmap(mmap_ptr, file_size) };
            return Err(VrcError::InvalidAlignment {
                offset: header.moe_strata_offset,
                expected: 4096,
            });
        }

        let tokenizer_header = unsafe {
            std::ptr::read_unaligned(
                mmap_u8.add(header.tokenizer_offset as usize) as *const VrcTokenizerHeader
            )
        };
        let global_tensors = unsafe {
            std::ptr::read_unaligned(
                mmap_u8.add(header.global_tensors_offset as usize) as *const VrcGlobalTensorsHeader
            )
        };

        Ok(Self {
            mmap_ptr: mmap_u8,
            file_size,
            header,
            tokenizer_header,
            global_tensors,
        })
    }

    #[inline(always)]
    pub fn raw_mmap_ptr(&self) -> *const u8 {
        self.mmap_ptr
    }

    #[inline(always)]
    pub fn raw_mmap_len(&self) -> usize {
        self.file_size
    }

    // --- Tokenizer Slices (DOP zero-heap) ---

    pub fn tokenizer_string_offsets(&self) -> &[u32] {
        let offset = self.tokenizer_header.string_offsets_offset as usize;
        let count = self.tokenizer_header.vocab_size as usize + 1;
        if offset + count * 4 <= self.file_size {
            unsafe { std::slice::from_raw_parts(self.mmap_ptr.add(offset) as *const u32, count) }
        } else {
            &[]
        }
    }

    pub fn tokenizer_string_pool(&self) -> &[u8] {
        let offset = self.tokenizer_header.string_pool_offset as usize;
        let count = self.tokenizer_header.string_pool_bytes as usize;
        if offset + count <= self.file_size {
            unsafe { std::slice::from_raw_parts(self.mmap_ptr.add(offset), count) }
        } else {
            &[]
        }
    }

    pub fn tokenizer_token_str(&self, id: u32) -> Option<&str> {
        let offsets = self.tokenizer_string_offsets();
        let pool = self.tokenizer_string_pool();
        let idx = id as usize;
        if idx + 1 < offsets.len() {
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
        if offset + count * std::mem::size_of::<VrcBpeMergeEntry>() <= self.file_size {
            unsafe {
                std::slice::from_raw_parts(
                    self.mmap_ptr.add(offset) as *const VrcBpeMergeEntry,
                    count,
                )
            }
        } else {
            &[]
        }
    }

    pub fn tokenizer_scores(&self) -> &[f32] {
        let offset = self.tokenizer_header.token_scores_offset as usize;
        let count = self.tokenizer_header.vocab_size as usize;
        if offset > 0 && offset + count * 4 <= self.file_size {
            unsafe { std::slice::from_raw_parts(self.mmap_ptr.add(offset) as *const f32, count) }
        } else {
            &[]
        }
    }

    // --- Global Tensors Slices ---

    pub fn token_embd_bytes(&self) -> &[u8] {
        let off = self.global_tensors.token_embd_offset as usize;
        let len = self.global_tensors.token_embd_bytes as usize;
        if off + len <= self.file_size {
            unsafe { std::slice::from_raw_parts(self.mmap_ptr.add(off), len) }
        } else {
            &[]
        }
    }

    pub fn output_norm_floats(&self) -> &[f32] {
        let off = self.global_tensors.output_norm_offset as usize;
        let len = self.global_tensors.output_norm_bytes as usize;
        let count = len / 4;
        if off + len <= self.file_size {
            unsafe { std::slice::from_raw_parts(self.mmap_ptr.add(off) as *const f32, count) }
        } else {
            &[]
        }
    }

    pub fn output_weight_bytes(&self) -> &[u8] {
        let off = self.global_tensors.output_weight_offset as usize;
        let len = self.global_tensors.output_weight_bytes as usize;
        if off + len <= self.file_size {
            unsafe { std::slice::from_raw_parts(self.mmap_ptr.add(off), len) }
        } else {
            &[]
        }
    }

    // --- Dense Layer Slices ---

    pub fn layer_descriptor(&self, l: usize) -> Option<&VrcLayerDenseDescriptor> {
        if l >= self.header.n_layers as usize {
            return None;
        }
        let off = self.header.layer_table_offset as usize
            + l * std::mem::size_of::<VrcLayerDenseDescriptor>();
        if off + std::mem::size_of::<VrcLayerDenseDescriptor>() <= self.file_size {
            unsafe { Some(&*(self.mmap_ptr.add(off) as *const VrcLayerDenseDescriptor)) }
        } else {
            None
        }
    }

    pub fn layer_attn_norm(&self, l: usize) -> Option<&[f32]> {
        let desc = self.layer_descriptor(l)?;
        let off = desc.attn_norm_offset as usize;
        let count = self.header.d_model as usize;
        let bytes = count * 4;
        if off > 0 && off + bytes <= self.file_size {
            unsafe {
                Some(std::slice::from_raw_parts(
                    self.mmap_ptr.add(off) as *const f32,
                    count,
                ))
            }
        } else {
            None
        }
    }

    pub fn layer_attn_q(&self, l: usize) -> Option<&[u8]> {
        let desc = self.layer_descriptor(l)?;
        let off = desc.attn_q_offset as usize;
        let rows = (self.header.n_heads * self.header.head_dim) as usize;
        let cols = self.header.d_model as usize;
        let bytes = if desc.format_flags == VRC_TENSOR_FORMAT_CLIFFORD3 {
            clifford3_matrix_bytes(rows, cols)
        } else {
            ((rows * cols) / 64) * 36
        };
        if off > 0 && off + bytes <= self.file_size {
            unsafe { Some(std::slice::from_raw_parts(self.mmap_ptr.add(off), bytes)) }
        } else {
            None
        }
    }

    pub fn layer_attn_k(&self, l: usize) -> Option<&[u8]> {
        let desc = self.layer_descriptor(l)?;
        let off = desc.attn_k_offset as usize;
        let rows = (self.header.n_kv_heads * self.header.head_dim) as usize;
        let cols = self.header.d_model as usize;
        let bytes = if desc.format_flags == VRC_TENSOR_FORMAT_CLIFFORD3 {
            clifford3_matrix_bytes(rows, cols)
        } else {
            ((rows * cols) / 64) * 36
        };
        if off > 0 && off + bytes <= self.file_size {
            unsafe { Some(std::slice::from_raw_parts(self.mmap_ptr.add(off), bytes)) }
        } else {
            None
        }
    }

    pub fn layer_attn_v(&self, l: usize) -> Option<&[u8]> {
        let desc = self.layer_descriptor(l)?;
        let off = desc.attn_v_offset as usize;
        let rows = (self.header.n_kv_heads * self.header.head_dim) as usize;
        let cols = self.header.d_model as usize;
        let bytes = if desc.format_flags == VRC_TENSOR_FORMAT_CLIFFORD3 {
            clifford3_matrix_bytes(rows, cols)
        } else {
            ((rows * cols) / 64) * 36
        };
        if off > 0 && off + bytes <= self.file_size {
            unsafe { Some(std::slice::from_raw_parts(self.mmap_ptr.add(off), bytes)) }
        } else {
            None
        }
    }

    pub fn layer_attn_out(&self, l: usize) -> Option<&[u8]> {
        let desc = self.layer_descriptor(l)?;
        let off = desc.attn_out_offset as usize;
        let rows = self.header.d_model as usize;
        let cols = (self.header.n_heads * self.header.head_dim) as usize;
        let bytes = if desc.format_flags == VRC_TENSOR_FORMAT_CLIFFORD3 {
            clifford3_matrix_bytes(rows, cols)
        } else {
            ((rows * cols) / 64) * 36
        };
        if off > 0 && off + bytes <= self.file_size {
            unsafe { Some(std::slice::from_raw_parts(self.mmap_ptr.add(off), bytes)) }
        } else {
            None
        }
    }

    pub fn layer_ffn_norm(&self, l: usize) -> Option<&[f32]> {
        let desc = self.layer_descriptor(l)?;
        let off = desc.ffn_norm_offset as usize;
        let count = self.header.d_model as usize;
        let bytes = count * 4;
        if off > 0 && off + bytes <= self.file_size {
            unsafe {
                Some(std::slice::from_raw_parts(
                    self.mmap_ptr.add(off) as *const f32,
                    count,
                ))
            }
        } else {
            None
        }
    }

    pub fn layer_qk_norm(&self, l: usize) -> Option<&[f32]> {
        let desc = self.layer_descriptor(l)?;
        let off = desc.qk_norm_offset as usize;
        if off == 0 {
            return None;
        }
        let count =
            ((self.header.n_heads + self.header.n_kv_heads) * self.header.head_dim) as usize;
        let bytes = count * 4;
        if off + bytes <= self.file_size {
            unsafe {
                Some(std::slice::from_raw_parts(
                    self.mmap_ptr.add(off) as *const f32,
                    count,
                ))
            }
        } else {
            None
        }
    }

    // --- MoE Strata Slices (Section 4) ---

    pub fn moe_layer_header(&self, l: usize) -> Option<&VrcMoeLayerHeader> {
        if self.header.flags & VRC_FLAG_AUTONOMOUS_MOE == 0 {
            return None;
        }
        if l >= self.header.n_layers as usize {
            return None;
        }
        let off =
            self.header.moe_strata_offset as usize + l * std::mem::size_of::<VrcMoeLayerHeader>();
        if off + std::mem::size_of::<VrcMoeLayerHeader>() <= self.file_size {
            unsafe { Some(&*(self.mmap_ptr.add(off) as *const VrcMoeLayerHeader)) }
        } else {
            None
        }
    }

    pub fn moe_expert_entry(&self, l: usize, e: usize) -> Option<&VrcExpertEntry> {
        let lh = self.moe_layer_header(l)?;
        if e >= lh.n_experts as usize {
            return None;
        }
        let off = lh.expert_table_offset as usize + e * std::mem::size_of::<VrcExpertEntry>();
        if off + std::mem::size_of::<VrcExpertEntry>() <= self.file_size {
            unsafe { Some(&*(self.mmap_ptr.add(off) as *const VrcExpertEntry)) }
        } else {
            None
        }
    }

    pub fn moe_expert_bytes(&self, l: usize, e: usize) -> Option<&[u8]> {
        let entry = self.moe_expert_entry(l, e)?;
        let off = entry.cold_payload_offset as usize;
        let len = entry.cold_payload_bytes as usize;
        if off + len <= self.file_size {
            unsafe { Some(std::slice::from_raw_parts(self.mmap_ptr.add(off), len)) }
        } else {
            None
        }
    }

    pub fn moe_shexp_bytes(&self, l: usize) -> Option<&[u8]> {
        let lh = self.moe_layer_header(l)?;
        if lh.shexp_bytes == 0 {
            return None;
        }
        let off = lh.shexp_offset as usize;
        let len = lh.shexp_bytes as usize;
        if off + len <= self.file_size {
            unsafe { Some(std::slice::from_raw_parts(self.mmap_ptr.add(off), len)) }
        } else {
            None
        }
    }

    pub fn moe_router_bytes(&self, l: usize) -> Option<&[u8]> {
        let lh = self.moe_layer_header(l)?;
        if lh.router_bytes == 0 {
            return None;
        }
        let off = lh.router_offset as usize;
        let len = lh.router_bytes as usize;
        if off + len <= self.file_size {
            unsafe { Some(std::slice::from_raw_parts(self.mmap_ptr.add(off), len)) }
        } else {
            None
        }
    }
}

impl Drop for VrcAutonomousModel {
    fn drop(&mut self) {
        if !self.mmap_ptr.is_null() && self.file_size > 0 {
            unsafe {
                libc::munmap(self.mmap_ptr as *mut libc::c_void, self.file_size);
            }
        }
    }
}

/// Serializer for constructing and persisting autonomous .vrc v6 containers with strict DOP alignment.
pub struct VrcAutonomousWriter;

impl VrcAutonomousWriter {
    #[allow(clippy::too_many_arguments)]
    pub fn write_to_file<P: AsRef<Path>>(
        path: P,
        mut header: VrcAutonomousHeader,
        mut tok_header: VrcTokenizerHeader,
        string_offsets: &[u32],
        string_pool: &[u8],
        merges: &[VrcBpeMergeEntry],
        token_scores: &[f32],
        mut global_tensors: VrcGlobalTensorsHeader,
        token_embd: &[u8],
        output_norm: &[f32],
        output_weight: &[u8],
        dense_layers: &[VrcAutonomousDenseLayerPayload],
        moe_layers: Option<&[VrcMoeLayerPayload]>,
    ) -> Result<(), VrcError> {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)?;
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

                    let mut crc = !0u32;
                    for &b in exp
                        .gate_asym64
                        .iter()
                        .chain(exp.up_asym64.iter())
                        .chain(exp.down_asym64.iter())
                    {
                        crc ^= b as u32;
                        for _ in 0..8 {
                            let mask = (!((crc & 1) != 0) as u32).wrapping_add(1) & 0xEDB8_8320;
                            crc = (crc >> 1) ^ mask;
                        }
                    }
                    let expert_crc = !crc;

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
        header.header_blake3_prefix = 0x5652_4336_4155_544F; // "VRC6AUTO"

        // --- Write File Contents sequentially ---
        // 1. Header (128B)
        let header_slice = unsafe {
            std::slice::from_raw_parts(
                &header as *const VrcAutonomousHeader as *const u8,
                std::mem::size_of::<VrcAutonomousHeader>(),
            )
        };
        writer.write_all(header_slice)?;

        // Padding to Section 1
        pad_to(&mut writer, header.tokenizer_offset as usize)?;

        // 2. Tokenizer Header (64B)
        let tok_header_slice = unsafe {
            std::slice::from_raw_parts(
                &tok_header as *const VrcTokenizerHeader as *const u8,
                std::mem::size_of::<VrcTokenizerHeader>(),
            )
        };
        writer.write_all(tok_header_slice)?;

        // String offsets
        pad_to(&mut writer, tok_header.string_offsets_offset as usize)?;
        let offsets_bytes = unsafe {
            std::slice::from_raw_parts(
                string_offsets.as_ptr() as *const u8,
                string_offsets.len() * 4,
            )
        };
        writer.write_all(offsets_bytes)?;

        // String pool
        pad_to(&mut writer, tok_header.string_pool_offset as usize)?;
        writer.write_all(string_pool)?;

        // Merges table
        pad_to(&mut writer, tok_header.merges_table_offset as usize)?;
        let merges_bytes = unsafe {
            std::slice::from_raw_parts(merges.as_ptr() as *const u8, std::mem::size_of_val(merges))
        };
        writer.write_all(merges_bytes)?;

        // Token scores
        pad_to(&mut writer, tok_header.token_scores_offset as usize)?;
        let scores_bytes = unsafe {
            std::slice::from_raw_parts(token_scores.as_ptr() as *const u8, token_scores.len() * 4)
        };
        writer.write_all(scores_bytes)?;

        // 3. Global Tensors Header (64B)
        pad_to(&mut writer, header.global_tensors_offset as usize)?;
        let gt_header_slice = unsafe {
            std::slice::from_raw_parts(
                &global_tensors as *const VrcGlobalTensorsHeader as *const u8,
                std::mem::size_of::<VrcGlobalTensorsHeader>(),
            )
        };
        writer.write_all(gt_header_slice)?;

        // token_embd
        pad_to(&mut writer, global_tensors.token_embd_offset as usize)?;
        writer.write_all(token_embd)?;

        // output_norm
        pad_to(&mut writer, global_tensors.output_norm_offset as usize)?;
        let on_bytes = unsafe {
            std::slice::from_raw_parts(output_norm.as_ptr() as *const u8, output_norm.len() * 4)
        };
        writer.write_all(on_bytes)?;

        // output_weight
        pad_to(&mut writer, global_tensors.output_weight_offset as usize)?;
        writer.write_all(output_weight)?;

        // 4. Dense Layers Table
        pad_to(&mut writer, header.layer_table_offset as usize)?;
        let layer_table_slice = unsafe {
            std::slice::from_raw_parts(
                layer_descriptors.as_ptr() as *const u8,
                layer_descriptors.len() * std::mem::size_of::<VrcLayerDenseDescriptor>(),
            )
        };
        writer.write_all(layer_table_slice)?;

        // Dense Layer Payloads
        for (i, l) in dense_layers.iter().enumerate() {
            let desc = &layer_descriptors[i];
            pad_to(&mut writer, desc.attn_norm_offset as usize)?;
            let an_bytes = unsafe {
                std::slice::from_raw_parts(l.attn_norm.as_ptr() as *const u8, l.attn_norm.len() * 4)
            };
            writer.write_all(an_bytes)?;

            pad_to(&mut writer, desc.attn_q_offset as usize)?;
            writer.write_all(&l.attn_q)?;

            pad_to(&mut writer, desc.attn_k_offset as usize)?;
            writer.write_all(&l.attn_k)?;

            pad_to(&mut writer, desc.attn_v_offset as usize)?;
            writer.write_all(&l.attn_v)?;

            pad_to(&mut writer, desc.attn_out_offset as usize)?;
            writer.write_all(&l.attn_out)?;

            pad_to(&mut writer, desc.ffn_norm_offset as usize)?;
            let fn_bytes = unsafe {
                std::slice::from_raw_parts(l.ffn_norm.as_ptr() as *const u8, l.ffn_norm.len() * 4)
            };
            writer.write_all(fn_bytes)?;

            if desc.qk_norm_offset > 0 {
                pad_to(&mut writer, desc.qk_norm_offset as usize)?;
                let qk_bytes = unsafe {
                    std::slice::from_raw_parts(l.qk_norm.as_ptr() as *const u8, l.qk_norm.len() * 4)
                };
                writer.write_all(qk_bytes)?;
            }
        }

        // 5. MoE Strata (if present)
        if let Some(moe) = moe_layers {
            pad_to(&mut writer, header.moe_strata_offset as usize)?;
            let moe_table_slice = unsafe {
                std::slice::from_raw_parts(
                    moe_headers.as_ptr() as *const u8,
                    moe_headers.len() * std::mem::size_of::<VrcMoeLayerHeader>(),
                )
            };
            writer.write_all(moe_table_slice)?;

            for (l_idx, l) in moe.iter().enumerate() {
                let mh = &moe_headers[l_idx];
                let exp_entries = &all_expert_entries[l_idx];

                pad_to(&mut writer, mh.expert_table_offset as usize)?;
                let exp_table_slice = unsafe {
                    std::slice::from_raw_parts(
                        exp_entries.as_ptr() as *const u8,
                        exp_entries.len() * std::mem::size_of::<VrcExpertEntry>(),
                    )
                };
                writer.write_all(exp_table_slice)?;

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
        Ok(())
    }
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
