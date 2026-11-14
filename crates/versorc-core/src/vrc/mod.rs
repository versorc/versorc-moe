#![allow(deprecated)]
// ============================================================================
// VERSORC-CORE: .vrc CONTAINER FORMAT SPECIFICATION & ZERO-COPY MMAP ENGINE
// License: Apache-2.0
//
// 64-Byte Aligned Unified Container Layout:
// [ HEADER: 64 BYTES ALIGNED ]
// ├── Magic Bytes (4B): b"VRC\0"
// ├── Version (4B)
// ├── d_model (4B) | intermediate_size (4B)
// ├── hot_ratio (4B) | iir_lambda (4B)
// └── Layer Table & Data Payload Offsets / Padding (40B)
//
// [ LAYER INDEX / NEURON TABLES: ALIGNED TO 64B ]
// ├── Hot Block Pointers (VRAM)
// ├── Quantized W_ridge Matrix (L2/L3)
// ├── Co-Activation Tables / Cluster Indices (Offsets & Masks)
// └── Compressed Cold Superblocks (E8 / Clifford 2-bit Lattices)
//
// [ DATA PAYLOAD: CONTIGUOUS 64-BYTE ALIGNED CHUNKS ]
// ============================================================================

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::os::unix::io::AsRawFd;
use std::path::Path;

pub mod autonomous;
pub use autonomous::*;

pub const VRC_MAGIC: [u8; 4] = [b'V', b'R', b'C', 0];
/// Container format version.
///
/// v2 changes the FFN payload encoding:
///   * hot stratum  : symmetric per-row INT8 (`HOT8` header + f32 row scales)
///   * cold stratum : 2-bit codes for gate/up, INT4 nibbles for down,
///                    evaluated against an INT8-quantized activation.
/// v3 adds the IP-RHT input rotation: gate/up rows are stored rotated and the
/// runtime rotates the layer input with the same isometry before quantization,
/// which removes the activation outliers that otherwise dominate the 2-bit
/// gate/up dot products.
/// v2 and v1 files are rejected by `VrcMmapModel::open` with `UnsupportedVersion`.
pub const VRC_VERSION: u32 = 4;

/// Fixed seed of the IP-RHT input rotation (`versorc_core::math::ip_rht::IpRht`).
/// Stored in the container header so a reader never guesses it.
pub const VRC_ROTATION_SEED: u64 = 0x5645_5253_4F52_4331;

/// Magic that prefixes an INT8 hot-stratum block (little-endian `b"HOT8"`).
pub const HOT_BLOCK_MAGIC: u32 = u32::from_le_bytes(*b"HOT8");
/// Size of the hot-stratum header: magic, n_hot, d_model, layout flags.
/// Size of the HOT8 block header. Padded to a full cache line so that the
/// payload (per-row scales, then nibble rows) starts at offset ≡ 0 (mod 64):
/// scales are `3 * n_hot * 4` bytes, which is always a multiple of 64 when
/// `n_hot` is even, so both the scales and every weight row land on a line
/// boundary instead of straddling 13 lines out of 12.
pub const HOT_HEADER_BYTES: usize = 64;
/// Layout flag: 1 = per-row symmetric INT8 rows with f32 scales.
pub const HOT_LAYOUT_INT8: u32 = 1;
/// Layout flag: 2 = per-row symmetric INT4 nibbles (two weights per byte) with
/// f32 row scales. 4.0 bpw of payload; used to keep the hot stratum affordable.
pub const HOT_LAYOUT_INT4: u32 = 2;
/// Layout flag currently written by the compiler.
pub const HOT_LAYOUT_CURRENT: u32 = HOT_LAYOUT_INT4;

/// Cold payload encoding stored in `VrcColdPayloadHeader::strategy`.
/// 3 = 2-bit gate/up codes (levels -1.5,-0.5,+0.5,+1.5 x row scale) and
///     INT4 down nibbles (levels -8..7 x row scale), evaluated against INT8 input.
pub const COLD_ENCODING_INT8_2BIT_INT4: u32 = 3;

pub const VRC_FLAG_DENSE: u32 = 0x0000_0000;
pub const VRC_FLAG_MOE: u32 = 0x0000_0001;

/// Expert compression format types in `.vrc` containers.
pub const VRC_EXPERT_FORMAT_FP16: u32 = 1;
pub const VRC_EXPERT_FORMAT_INT4: u32 = 4;
pub const VRC_EXPERT_FORMAT_ASYM64: u32 = 5;
pub const VRC_EXPERT_FORMAT_CLIFFORD3: u32 = 6;

/// Aligned header for .vrc container format (exact 64 bytes).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VrcHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub d_model: u32,
    pub intermediate_size: u32,
    pub hot_ratio: f32,
    pub iir_lambda: f32,
    pub layer_table_offset: u64,
    pub data_payload_offset: u64,
    pub total_layers: u32,
    pub cluster_size: u32,
    pub quant_mode: u32,
    pub reserved_flags: u32,
    /// Seed of the IP-RHT input rotation (0 = identity, no rotation).
    pub rotation_seed: u64,
}

const _: () = assert!(std::mem::size_of::<VrcHeader>() == 64);

/// Aligned layer index entry (exact 64 bytes).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VrcLayerEntry {
    pub layer_idx: u32,
    pub num_clusters: u32,
    pub hot_neurons_count: u32,
    pub cold_clusters_count: u32,
    pub hot_block_offset: u64,
    pub w_ridge_offset: u64,
    pub cluster_table_offset: u64,
    pub cold_payload_offset: u64,
    pub hot_block_bytes: u32,
    pub w_ridge_bytes: u32,
    pub cluster_table_bytes: u32,
    pub cold_payload_bytes: u32,
}

const _: () = assert!(std::mem::size_of::<VrcLayerEntry>() == 64);

/// Aligned header for MoE layer specification (exact 64 bytes).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VrcMoeLayerHeader {
    pub n_experts: u32,
    pub top_k: u32,
    pub d_ff_exp: u32,
    pub router_bytes: u32,
    pub router_offset: u64,
    pub expert_table_offset: u64,
    pub shexp_offset: u64,
    pub shexp_bytes: u32,
    pub routing_scale: f32,
    pub norm_topk_prob: u32,
    pub _pad: [u8; 12],
}

const _: () = assert!(std::mem::size_of::<VrcMoeLayerHeader>() == 64);

/// Aligned descriptor for an individual expert in an MoE layer (exact 64 bytes).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VrcExpertEntry {
    pub expert_idx: u32,
    pub hot_neurons_count: u32,
    pub cold_clusters_count: u32,
    pub hot_block_bytes: u32,
    pub hot_block_offset: u64,
    pub cold_payload_offset: u64,
    pub cold_payload_bytes: u32,
    pub crc32: u32,
    pub gate_bytes: u32,
    pub up_bytes: u32,
    pub down_bytes: u32,
    pub format_type: u32,
    pub _pad: [u8; 8],
}

const _: () = assert!(std::mem::size_of::<VrcExpertEntry>() == 64);

/// Aligned header for compressed cold superblock payload (exact 64 bytes).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VrcColdPayloadHeader {
    pub n_cold: u32,
    pub d_model: u32,
    pub words_per_row: u32,
    pub strategy: u32,
    pub gate_bp0_offset: u32,
    pub gate_bp1_offset: u32,
    pub up_bp0_offset: u32,
    pub up_bp1_offset: u32,
    pub down_weights_offset: u32,
    pub scales_offset: u32,
    pub gate_gamma: f32,
    pub up_gamma: f32,
    pub down_mode: u32,
    pub layer_gamma: f32,
    pub _pad: [u8; 8],
}

const _: () = assert!(std::mem::size_of::<VrcColdPayloadHeader>() == 64);

/// Helper to round an integer up to the next multiple of 64 bytes.
#[inline(always)]
pub const fn align_to_64(val: usize) -> usize {
    (val + 63) & !63
}

/// Helper to round an integer up to the next 4096-byte page boundary (O_DIRECT / NVMe direct I/O).
#[inline(always)]
pub const fn align_to_4096(val: usize) -> usize {
    (val + 4095) & !4095
}

/// Hardware-accelerated / table CRC32 calculation for integrity verification.
pub fn compute_crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (!((crc & 1) != 0) as u32).wrapping_add(1) & 0xEDB8_8320;
            crc = (crc >> 1) ^ mask;
        }
    }
    !crc
}

#[derive(Debug)]
pub enum VrcError {
    Io(io::Error),
    InvalidMagic([u8; 4]),
    UnsupportedVersion(u32),
    FileTooSmall { size: usize, min_required: usize },
    InvalidAlignment { offset: u64, expected: usize },
    MmapFailed(i32),
    BoundsViolation(&'static str),
}

impl std::fmt::Display for VrcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VrcError::Io(e) => write!(f, "IO error: {}", e),
            VrcError::InvalidMagic(m) => write!(f, "Invalid magic bytes: {:?}", m),
            VrcError::UnsupportedVersion(v) => write!(f, "Unsupported format version: {}", v),
            VrcError::FileTooSmall { size, min_required } => {
                write!(f, "File size {} B is smaller than required {} B", size, min_required)
            }
            VrcError::InvalidAlignment { offset, expected } => {
                write!(f, "Offset {} is not aligned to {} bytes", offset, expected)
            }
            VrcError::MmapFailed(code) => write!(f, "mmap failed with errno {}", code),
            VrcError::BoundsViolation(msg) => write!(f, "Bounds violation: {}", msg),
        }
    }
}

impl std::error::Error for VrcError {}

impl From<io::Error> for VrcError {
    fn from(e: io::Error) -> Self {
        VrcError::Io(e)
    }
}

/// Zero-copy memory-mapped representation of a .vrc container.
pub struct VrcMmapModel {
    mmap_ptr: *const u8,
    file_size: usize,
    header: VrcHeader,
    layer_table_ptr: *const VrcLayerEntry,
    total_layers: usize,
}

unsafe impl Send for VrcMmapModel {}
unsafe impl Sync for VrcMmapModel {}

impl VrcMmapModel {
    /// Opens and memory-maps a .vrc file, validating headers and 64-byte offsets.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, VrcError> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        let file_size = metadata.len() as usize;

        if file_size < std::mem::size_of::<VrcHeader>() {
            return Err(VrcError::FileTooSmall {
                size: file_size,
                min_required: std::mem::size_of::<VrcHeader>(),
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

        // Read and validate header
        let header = unsafe { std::ptr::read_unaligned(mmap_u8 as *const VrcHeader) };
        if header.magic != VRC_MAGIC {
            unsafe { libc::munmap(mmap_ptr, file_size) };
            return Err(VrcError::InvalidMagic(header.magic));
        }
        if header.version != VRC_VERSION {
            unsafe { libc::munmap(mmap_ptr, file_size) };
            return Err(VrcError::UnsupportedVersion(header.version));
        }

        if header.layer_table_offset % 64 != 0 {
            unsafe { libc::munmap(mmap_ptr, file_size) };
            return Err(VrcError::InvalidAlignment {
                offset: header.layer_table_offset,
                expected: 64,
            });
        }

        let is_moe = (header.reserved_flags & VRC_FLAG_MOE) != 0;
        let total_layers = header.total_layers as usize;
        let entry_size = if is_moe {
            std::mem::size_of::<VrcMoeLayerHeader>()
        } else {
            std::mem::size_of::<VrcLayerEntry>()
        };
        let layer_table_bytes = total_layers * entry_size;
        let layer_table_end = header.layer_table_offset as usize + layer_table_bytes;

        if layer_table_end > file_size {
            unsafe { libc::munmap(mmap_ptr, file_size) };
            return Err(VrcError::BoundsViolation("Layer table exceeds file boundaries"));
        }

        let layer_table_ptr = unsafe {
            mmap_u8.add(header.layer_table_offset as usize) as *const VrcLayerEntry
        };

        Ok(Self {
            mmap_ptr: mmap_u8,
            file_size,
            header,
            layer_table_ptr,
            total_layers,
        })
    }

    #[inline(always)]
    pub fn header(&self) -> &VrcHeader {
        &self.header
    }

    #[inline(always)]
    pub fn is_moe(&self) -> bool {
        (self.header.reserved_flags & VRC_FLAG_MOE) != 0
    }

    #[inline(always)]
    pub fn raw_mmap_ptr(&self) -> *const u8 {
        self.mmap_ptr
    }

    #[inline(always)]
    pub fn raw_mmap_len(&self) -> usize {
        self.file_size
    }

    #[inline(always)]
    pub fn total_layers(&self) -> usize {
        self.total_layers
    }

    #[inline(always)]
    pub fn layer_entry(&self, layer_idx: usize) -> Option<&VrcLayerEntry> {
        if self.is_moe() {
            return None;
        }
        if layer_idx < self.total_layers {
            unsafe { Some(&*self.layer_table_ptr.add(layer_idx)) }
        } else {
            None
        }
    }

    pub fn hot_block_bytes(&self, layer_idx: usize) -> Option<&[u8]> {
        let entry = self.layer_entry(layer_idx)?;
        if entry.hot_block_bytes == 0 {
            return Some(&[]);
        }
        let off = entry.hot_block_offset as usize;
        let len = entry.hot_block_bytes as usize;
        if off + len <= self.file_size {
            unsafe { Some(std::slice::from_raw_parts(self.mmap_ptr.add(off), len)) }
        } else {
            None
        }
    }

    pub fn w_ridge_bytes(&self, layer_idx: usize) -> Option<&[u8]> {
        let entry = self.layer_entry(layer_idx)?;
        if entry.w_ridge_bytes == 0 {
            return Some(&[]);
        }
        let off = entry.w_ridge_offset as usize;
        let len = entry.w_ridge_bytes as usize;
        if off + len <= self.file_size {
            unsafe { Some(std::slice::from_raw_parts(self.mmap_ptr.add(off), len)) }
        } else {
            None
        }
    }

    pub fn cluster_table_bytes(&self, layer_idx: usize) -> Option<&[u8]> {
        let entry = self.layer_entry(layer_idx)?;
        if entry.cluster_table_bytes == 0 {
            return Some(&[]);
        }
        let off = entry.cluster_table_offset as usize;
        let len = entry.cluster_table_bytes as usize;
        if off + len <= self.file_size {
            unsafe { Some(std::slice::from_raw_parts(self.mmap_ptr.add(off), len)) }
        } else {
            None
        }
    }

    pub fn cold_payload_bytes(&self, layer_idx: usize) -> Option<&[u8]> {
        let entry = self.layer_entry(layer_idx)?;
        if entry.cold_payload_bytes == 0 {
            return Some(&[]);
        }
        let off = entry.cold_payload_offset as usize;
        let len = entry.cold_payload_bytes as usize;
        if off + len <= self.file_size {
            unsafe { Some(std::slice::from_raw_parts(self.mmap_ptr.add(off), len)) }
        } else {
            None
        }
    }

    // --- MoE Structured Accessors ---

    #[inline(always)]
    pub fn moe_layer_header(&self, layer_idx: usize) -> Option<&VrcMoeLayerHeader> {
        if !self.is_moe() || layer_idx >= self.total_layers {
            return None;
        }
        let off = self.header.layer_table_offset as usize
            + layer_idx * std::mem::size_of::<VrcMoeLayerHeader>();
        if off + std::mem::size_of::<VrcMoeLayerHeader>() <= self.file_size {
            unsafe { Some(&*(self.mmap_ptr.add(off) as *const VrcMoeLayerHeader)) }
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn moe_expert_entry(&self, layer_idx: usize, expert_idx: usize) -> Option<&VrcExpertEntry> {
        let layer = self.moe_layer_header(layer_idx)?;
        if expert_idx >= layer.n_experts as usize {
            return None;
        }
        let off = layer.expert_table_offset as usize
            + expert_idx * std::mem::size_of::<VrcExpertEntry>();
        if off + std::mem::size_of::<VrcExpertEntry>() <= self.file_size {
            unsafe { Some(&*(self.mmap_ptr.add(off) as *const VrcExpertEntry)) }
        } else {
            None
        }
    }

    pub fn moe_expert_bytes(&self, layer_idx: usize, expert_idx: usize) -> Option<&[u8]> {
        let expert = self.moe_expert_entry(layer_idx, expert_idx)?;
        let off = expert.cold_payload_offset as usize;
        let len = expert.cold_payload_bytes as usize;
        if off + len <= self.file_size {
            unsafe { Some(std::slice::from_raw_parts(self.mmap_ptr.add(off), len)) }
        } else {
            None
        }
    }

    pub fn moe_router_bytes(&self, layer_idx: usize) -> Option<&[u8]> {
        let layer = self.moe_layer_header(layer_idx)?;
        let off = layer.router_offset as usize;
        let len = layer.router_bytes as usize;
        if len == 0 {
            return Some(&[]);
        }
        if off + len <= self.file_size {
            unsafe { Some(std::slice::from_raw_parts(self.mmap_ptr.add(off), len)) }
        } else {
            None
        }
    }

    pub fn moe_shexp_bytes(&self, layer_idx: usize) -> Option<&[u8]> {
        let layer = self.moe_layer_header(layer_idx)?;
        let off = layer.shexp_offset as usize;
        let len = layer.shexp_bytes as usize;
        if len == 0 {
            return Some(&[]);
        }
        if off + len <= self.file_size {
            unsafe { Some(std::slice::from_raw_parts(self.mmap_ptr.add(off), len)) }
        } else {
            None
        }
    }
}

impl Drop for VrcMmapModel {
    fn drop(&mut self) {
        if !self.mmap_ptr.is_null() {
            unsafe {
                libc::munmap(self.mmap_ptr as *mut libc::c_void, self.file_size);
            }
        }
    }
}

/// In-memory builder payload for writing a layer.
pub struct VrcLayerPayload {
    pub layer_idx: u32,
    pub num_clusters: u32,
    pub hot_neurons_count: u32,
    pub cold_clusters_count: u32,
    pub hot_block: Vec<u8>,
    pub w_ridge: Vec<u8>,
    pub cluster_table: Vec<u8>,
    pub cold_payload: Vec<u8>,
}

/// In-memory builder payload for an individual MoE expert.
pub struct VrcMoeExpertPayload {
    pub expert_idx: u32,
    pub gate_asym64: Vec<u8>,
    pub up_asym64: Vec<u8>,
    pub down_asym64: Vec<u8>,
    pub format_type: u32,
}

/// In-memory builder payload for an entire MoE layer.
pub struct VrcMoeLayerPayload {
    pub layer_idx: u32,
    pub n_experts: u32,
    pub top_k: u32,
    pub d_ff_exp: u32,
    pub router_weights: Vec<u8>,
    pub shexp_payload: Vec<u8>,
    pub routing_scale: f32,
    pub norm_topk_prob: bool,
    pub experts: Vec<VrcMoeExpertPayload>,
}

/// Serializer for constructing and persisting 64-byte aligned .vrc files.
pub struct VrcFileWriter;

impl VrcFileWriter {
    pub fn write_to_file<P: AsRef<Path>>(
        path: P,
        mut header: VrcHeader,
        layers: &[VrcLayerPayload],
    ) -> Result<(), VrcError> {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, file);

        let total_layers = layers.len();
        header.total_layers = total_layers as u32;

        let layer_table_offset = 64usize;
        let layer_table_bytes = total_layers * std::mem::size_of::<VrcLayerEntry>();
        let data_payload_offset = align_to_64(layer_table_offset + layer_table_bytes);

        header.layer_table_offset = layer_table_offset as u64;
        header.data_payload_offset = data_payload_offset as u64;

        // Calculate exact offsets for each layer entry
        let mut current_offset = data_payload_offset;
        let mut entries = Vec::with_capacity(total_layers);

        for l in layers {
            let hot_len_aligned = align_to_64(l.hot_block.len());
            let hot_off = current_offset;
            current_offset += hot_len_aligned;

            let ridge_len_aligned = align_to_64(l.w_ridge.len());
            let ridge_off = current_offset;
            current_offset += ridge_len_aligned;

            let cluster_len_aligned = align_to_64(l.cluster_table.len());
            let cluster_off = current_offset;
            current_offset += cluster_len_aligned;

            let cold_len_aligned = align_to_64(l.cold_payload.len());
            let cold_off = current_offset;
            current_offset += cold_len_aligned;

            entries.push(VrcLayerEntry {
                layer_idx: l.layer_idx,
                num_clusters: l.num_clusters,
                hot_neurons_count: l.hot_neurons_count,
                cold_clusters_count: l.cold_clusters_count,
                hot_block_offset: hot_off as u64,
                w_ridge_offset: ridge_off as u64,
                cluster_table_offset: cluster_off as u64,
                cold_payload_offset: cold_off as u64,
                hot_block_bytes: hot_len_aligned as u32,
                w_ridge_bytes: ridge_len_aligned as u32,
                cluster_table_bytes: cluster_len_aligned as u32,
                cold_payload_bytes: cold_len_aligned as u32,
            });
        }

        // 1. Write Header
        let header_slice = unsafe {
            std::slice::from_raw_parts(
                &header as *const VrcHeader as *const u8,
                std::mem::size_of::<VrcHeader>(),
            )
        };
        writer.write_all(header_slice)?;

        // 2. Write Layer Index Table
        for entry in &entries {
            let entry_slice = unsafe {
                std::slice::from_raw_parts(
                    entry as *const VrcLayerEntry as *const u8,
                    std::mem::size_of::<VrcLayerEntry>(),
                )
            };
            writer.write_all(entry_slice)?;
        }

        // Pad up to data_payload_offset
        let written_so_far = layer_table_offset + layer_table_bytes;
        let pad_to_payload = data_payload_offset - written_so_far;
        if pad_to_payload > 0 {
            let zero_pad = vec![0u8; pad_to_payload];
            writer.write_all(&zero_pad)?;
        }

        // 3. Write Data Payloads sequentially with 64-byte alignment
        let zero_64 = [0u8; 64];
        for (i, l) in layers.iter().enumerate() {
            let entry = &entries[i];

            // hot_block
            writer.write_all(&l.hot_block)?;
            let hot_pad = entry.hot_block_bytes as usize - l.hot_block.len();
            if hot_pad > 0 {
                writer.write_all(&zero_64[..hot_pad])?;
            }

            // w_ridge
            writer.write_all(&l.w_ridge)?;
            let ridge_pad = entry.w_ridge_bytes as usize - l.w_ridge.len();
            if ridge_pad > 0 {
                writer.write_all(&zero_64[..ridge_pad])?;
            }

            // cluster_table
            writer.write_all(&l.cluster_table)?;
            let cluster_pad = entry.cluster_table_bytes as usize - l.cluster_table.len();
            if cluster_pad > 0 {
                writer.write_all(&zero_64[..cluster_pad])?;
            }

            // cold_payload
            writer.write_all(&l.cold_payload)?;
            let cold_pad = entry.cold_payload_bytes as usize - l.cold_payload.len();
            if cold_pad > 0 {
                writer.write_all(&zero_64[..cold_pad])?;
            }
        }

        writer.flush()?;
        Ok(())
    }

    /// Serializer for constructing and persisting MoE .vrc files with 4096B page-aligned contiguous experts.
    pub fn write_moe_to_file<P: AsRef<Path>>(
        path: P,
        mut header: VrcHeader,
        layers: &[VrcMoeLayerPayload],
    ) -> Result<(), VrcError> {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, file);

        let total_layers = layers.len();
        header.total_layers = total_layers as u32;
        header.reserved_flags |= VRC_FLAG_MOE;

        let layer_table_offset = 64usize;
        let layer_table_bytes = total_layers * std::mem::size_of::<VrcMoeLayerHeader>();
        let mut current_offset = align_to_64(layer_table_offset + layer_table_bytes);
        header.layer_table_offset = layer_table_offset as u64;
        header.data_payload_offset = current_offset as u64;

        let mut moe_headers = Vec::with_capacity(total_layers);
        let mut all_expert_entries: Vec<Vec<VrcExpertEntry>> = Vec::with_capacity(total_layers);

        for l in layers {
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

        // 1. Write Header (64 bytes)
        let header_slice = unsafe {
            std::slice::from_raw_parts(
                &header as *const VrcHeader as *const u8,
                std::mem::size_of::<VrcHeader>(),
            )
        };
        writer.write_all(header_slice)?;

        // 2. Write Layer Table ([VrcMoeLayerHeader; total_layers])
        for mh in &moe_headers {
            let s = unsafe {
                std::slice::from_raw_parts(
                    mh as *const VrcMoeLayerHeader as *const u8,
                    std::mem::size_of::<VrcMoeLayerHeader>(),
                )
            };
            writer.write_all(s)?;
        }

        // Pad up to data_payload_offset
        let written_so_far = layer_table_offset + layer_table_bytes;
        let pad_to_payload = header.data_payload_offset as usize - written_so_far;
        if pad_to_payload > 0 {
            let zero_pad = vec![0u8; pad_to_payload];
            writer.write_all(&zero_pad)?;
        }

        let zero_64 = [0u8; 64];

        // 3. Write Layer Bodies
        let mut cur_file_pos = header.data_payload_offset as usize;
        for (l_idx, l) in layers.iter().enumerate() {
            let pad_layer = align_to_64(cur_file_pos) - cur_file_pos;
            if pad_layer > 0 {
                writer.write_all(&zero_64[..pad_layer])?;
                cur_file_pos += pad_layer;
            }
            debug_assert_eq!(cur_file_pos, moe_headers[l_idx].expert_table_offset as usize);

            let entries = &all_expert_entries[l_idx];

            // A. Write expert table
            for entry in entries {
                let es = unsafe {
                    std::slice::from_raw_parts(
                        entry as *const VrcExpertEntry as *const u8,
                        std::mem::size_of::<VrcExpertEntry>(),
                    )
                };
                writer.write_all(es)?;
                cur_file_pos += std::mem::size_of::<VrcExpertEntry>();
            }
            let pad_et = align_to_64(cur_file_pos) - cur_file_pos;
            if pad_et > 0 {
                writer.write_all(&zero_64[..pad_et])?;
                cur_file_pos += pad_et;
            }

            // B. Write router weights
            writer.write_all(&l.router_weights)?;
            cur_file_pos += l.router_weights.len();
            let pad_rw = align_to_64(cur_file_pos) - cur_file_pos;
            if pad_rw > 0 {
                writer.write_all(&zero_64[..pad_rw])?;
                cur_file_pos += pad_rw;
            }

            // C. Write shared expert payload
            writer.write_all(&l.shexp_payload)?;
            cur_file_pos += l.shexp_payload.len();
            let pad_sh = align_to_64(cur_file_pos) - cur_file_pos;
            if pad_sh > 0 {
                writer.write_all(&zero_64[..pad_sh])?;
                cur_file_pos += pad_sh;
            }

            // D. Write experts contiguously aligned to 4096
            for (e_idx, exp) in l.experts.iter().enumerate() {
                let pad_4k = align_to_4096(cur_file_pos) - cur_file_pos;
                if pad_4k > 0 {
                    let zero_page = vec![0u8; pad_4k];
                    writer.write_all(&zero_page)?;
                    cur_file_pos += pad_4k;
                }
                debug_assert_eq!(cur_file_pos, entries[e_idx].cold_payload_offset as usize);

                writer.write_all(&exp.gate_asym64)?;
                writer.write_all(&exp.up_asym64)?;
                writer.write_all(&exp.down_asym64)?;
                cur_file_pos +=
                    exp.gate_asym64.len() + exp.up_asym64.len() + exp.down_asym64.len();
            }
        }

        writer.flush()?;
        Ok(())
    }
}

/// Abstract hardware / algorithmic trait for PUF signature synthesis and friction computation.
pub trait PufSignatureGenerator: Send + Sync {
    /// Generates a 256-bit signature (4 x u64) for a given binary representation.
    fn synthesize_signature(&self, binary_state: &[u64]) -> [u64; 4];

    /// Measures angular friction / Hamming distance between two 256-bit signatures in [0, 256].
    #[inline(always)]
    fn friction(&self, sig_a: &[u64; 4], sig_b: &[u64; 4]) -> u32 {
        let mut sum = 0u32;
        for i in 0..4 {
            sum += (sig_a[i] ^ sig_b[i]).count_ones();
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vrc_struct_sizes_and_alignments() {
        assert_eq!(std::mem::size_of::<VrcHeader>(), 64);
        assert_eq!(std::mem::align_of::<VrcHeader>(), 64);
        assert_eq!(std::mem::size_of::<VrcLayerEntry>(), 64);
        assert_eq!(std::mem::align_of::<VrcLayerEntry>(), 64);
        assert_eq!(std::mem::size_of::<VrcColdPayloadHeader>(), 64);
        assert_eq!(std::mem::align_of::<VrcColdPayloadHeader>(), 64);
        assert_eq!(std::mem::size_of::<VrcMoeLayerHeader>(), 64);
        assert_eq!(std::mem::align_of::<VrcMoeLayerHeader>(), 64);
        assert_eq!(std::mem::size_of::<VrcExpertEntry>(), 64);
        assert_eq!(std::mem::align_of::<VrcExpertEntry>(), 64);
    }

    #[test]
    fn test_vrc_file_write_and_mmap_roundtrip() {
        let temp_dir = std::env::temp_dir();
        let file_path = temp_dir.join("test_roundtrip.vrc");

        let header = VrcHeader {
            magic: VRC_MAGIC,
            version: VRC_VERSION,
            d_model: 896,
            intermediate_size: 4864,
            hot_ratio: 0.15,
            iir_lambda: 0.85,
            layer_table_offset: 0,
            data_payload_offset: 0,
            total_layers: 2,
            cluster_size: 256,
            quant_mode: 0,
            reserved_flags: 0,
            rotation_seed: VRC_ROTATION_SEED,
        };

        let layer0 = VrcLayerPayload {
            layer_idx: 0,
            num_clusters: 19,
            hot_neurons_count: 730,
            cold_clusters_count: 16,
            hot_block: vec![11u8; 128],
            w_ridge: vec![22u8; 256],
            cluster_table: vec![33u8; 64],
            cold_payload: vec![44u8; 512],
        };

        let layer1 = VrcLayerPayload {
            layer_idx: 1,
            num_clusters: 19,
            hot_neurons_count: 730,
            cold_clusters_count: 16,
            hot_block: vec![55u8; 130], // unaligned length -> will be padded to 192
            w_ridge: vec![66u8; 100],   // will be padded to 128
            cluster_table: vec![77u8; 64],
            cold_payload: vec![88u8; 1024],
        };

        let layers = vec![layer0, layer1];
        VrcFileWriter::write_to_file(&file_path, header, &layers).expect("write_to_file failed");

        // Verify zero-copy mmap reader
        let model = VrcMmapModel::open(&file_path).expect("open failed");
        assert_eq!(model.header().magic, VRC_MAGIC);
        assert_eq!(model.header().version, VRC_VERSION);
        assert_eq!(model.header().d_model, 896);
        assert_eq!(model.header().intermediate_size, 4864);
        assert_eq!(model.total_layers(), 2);

        // Verify layer 0
        let entry0 = model.layer_entry(0).expect("layer 0 missing");
        assert_eq!(entry0.layer_idx, 0);
        assert_eq!(entry0.num_clusters, 19);
        assert_eq!(entry0.hot_block_offset % 64, 0);
        assert_eq!(entry0.w_ridge_offset % 64, 0);
        assert_eq!(entry0.cluster_table_offset % 64, 0);
        assert_eq!(entry0.cold_payload_offset % 64, 0);
        assert_eq!(model.hot_block_bytes(0).unwrap()[..128], vec![11u8; 128]);
        assert_eq!(model.w_ridge_bytes(0).unwrap()[..256], vec![22u8; 256]);
        assert_eq!(model.cluster_table_bytes(0).unwrap()[..64], vec![33u8; 64]);
        assert_eq!(model.cold_payload_bytes(0).unwrap()[..512], vec![44u8; 512]);

        // Verify layer 1 (padded)
        let entry1 = model.layer_entry(1).expect("layer 1 missing");
        assert_eq!(entry1.layer_idx, 1);
        assert_eq!(entry1.hot_block_bytes, 192); // 130 padded to 192
        assert_eq!(entry1.w_ridge_bytes, 128);   // 100 padded to 128
        assert_eq!(model.hot_block_bytes(1).unwrap()[..130], vec![55u8; 130]);
        assert_eq!(model.w_ridge_bytes(1).unwrap()[..100], vec![66u8; 100]);

        // Clean up
        let _ = std::fs::remove_file(file_path);
    }

    #[test]
    fn test_vrc_corrupt_and_misaligned_rejection() {
        let temp_dir = std::env::temp_dir();
        let corrupt_path = temp_dir.join("test_corrupt.vrc");

        // 1. Test truncated file (< 64B)
        std::fs::write(&corrupt_path, b"SHORT").unwrap();
        let res_small = VrcMmapModel::open(&corrupt_path);
        assert!(matches!(res_small, Err(VrcError::FileTooSmall { .. })));

        // 2. Test invalid magic
        let mut bad_magic = vec![0u8; 128];
        bad_magic[0..4].copy_from_slice(b"BAD0");
        std::fs::write(&corrupt_path, &bad_magic).unwrap();
        let res_magic = VrcMmapModel::open(&corrupt_path);
        assert!(matches!(res_magic, Err(VrcError::InvalidMagic(_))));

        // 3. Test unsupported version
        let mut bad_version = vec![0u8; 128];
        bad_version[0..4].copy_from_slice(&VRC_MAGIC);
        bad_version[4..8].copy_from_slice(&999u32.to_ne_bytes()); // Version 999
        std::fs::write(&corrupt_path, &bad_version).unwrap();
        let res_ver = VrcMmapModel::open(&corrupt_path);
        assert!(matches!(res_ver, Err(VrcError::UnsupportedVersion(999))));

        // 4. Test unaligned layer table offset (not divisible by 64)
        let mut misaligned = vec![0u8; 128];
        misaligned[0..4].copy_from_slice(&VRC_MAGIC);
        misaligned[4..8].copy_from_slice(&VRC_VERSION.to_ne_bytes());
        misaligned[24..32].copy_from_slice(&65u64.to_ne_bytes()); // Offset 65 (unaligned) at byte 24..32
        std::fs::write(&corrupt_path, &misaligned).unwrap();
        let res_align = VrcMmapModel::open(&corrupt_path);
        assert!(matches!(res_align, Err(VrcError::InvalidAlignment { .. })));

        let _ = std::fs::remove_file(corrupt_path);
    }
}

// ============================================================================
// CODEC FIXTURE (test support, shared by runtime and FFI integration tests)
//
// Builds a *structurally exact* v3 layer payload: the hot stratum is produced by
// the real INT4 encoder and the cold stratum by the real 2-bit/INT4 encoders, so
// a reader exercises the production decoders rather than a hand-rolled byte
// pattern. The source weights are deterministic pseudo-random values: this is a
// container/codec fixture, NOT model math, and it must never stand in for a
// compiled model in a fidelity or throughput claim.
// ============================================================================
#[doc(hidden)]
pub fn codec_fixture_layer_payload(
    layer_idx: usize,
    d_model: usize,
    d_ff: usize,
    hot_count: usize,
    cluster_size: usize,
) -> VrcLayerPayload {
    use crate::quant::{quantize_2bit_rows, quantize_int4_rows};

    assert!(d_model % 2 == 0, "fixture requires an even d_model");
    let cold_count = d_ff.saturating_sub(hot_count);
    let cold_clusters = if cold_count == 0 {
        0
    } else {
        (cold_count + cluster_size - 1) / cluster_size
    };
    let words_per_row = (d_model + 63) / 64;

    // Deterministic weights in [-0.08, 0.08): same values on every run and host.
    let mut state: u64 = 0x243F_6A88_85A3_08D3 ^ (layer_idx as u64).wrapping_mul(0x9E37_79B9);
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.16
    };
    let mut weights = |n: usize| -> Vec<f32> { (0..n).map(|_| next()).collect() };

    // --- hot stratum: real INT4 rows ---
    let hot_gate = weights(hot_count * d_model);
    let hot_up = weights(hot_count * d_model);
    let hot_down = weights(hot_count * d_model);
    let mut hot_block = Vec::new();
    hot_block.extend_from_slice(&HOT_BLOCK_MAGIC.to_le_bytes());
    hot_block.extend_from_slice(&(hot_count as u32).to_le_bytes());
    hot_block.extend_from_slice(&(d_model as u32).to_le_bytes());
    hot_block.extend_from_slice(&HOT_LAYOUT_INT4.to_le_bytes());
    hot_block.resize(HOT_HEADER_BYTES, 0); // 64-byte header: payload starts on a line
    let (gq, gs) = quantize_int4_rows(&hot_gate, hot_count, d_model);
    let (uq, us) = quantize_int4_rows(&hot_up, hot_count, d_model);
    let (dq, ds) = quantize_int4_rows(&hot_down, hot_count, d_model);
    for s in gs.iter().chain(us.iter()).chain(ds.iter()) {
        hot_block.extend_from_slice(&s.to_le_bytes());
    }
    hot_block.extend_from_slice(&gq);
    hot_block.extend_from_slice(&uq);
    hot_block.extend_from_slice(&dq);

    // --- ridge routing matrix ---
    let w_ridge = weights(cold_clusters * d_model + cold_clusters);
    let ridge_bytes = unsafe {
        std::slice::from_raw_parts(w_ridge.as_ptr() as *const u8, w_ridge.len() * 4)
    }
    .to_vec();

    // --- cluster table: one 256-bit signature per cluster ---
    let cluster_table = vec![0x5Au8; cold_clusters.max(1) * 32];

    // --- cold stratum ---
    let header_len = std::mem::size_of::<VrcColdPayloadHeader>();
    let mut cold_payload = vec![0u8; header_len];

    let gate_codes = quantize_2bit_rows(&weights(cold_count * d_model), cold_count, d_model);
    let up_codes = quantize_2bit_rows(&weights(cold_count * d_model), cold_count, d_model);
    let (down_q, down_scales) = quantize_int4_rows(&weights(cold_count * d_model), cold_count, d_model);

    let bp0_off = cold_payload.len();
    cold_payload.extend_from_slice(u64s_as_bytes(&gate_codes.bitplane_0));
    let bp1_off = cold_payload.len();
    cold_payload.extend_from_slice(u64s_as_bytes(&gate_codes.bitplane_1));
    let up0_off = cold_payload.len();
    cold_payload.extend_from_slice(u64s_as_bytes(&up_codes.bitplane_0));
    let up1_off = cold_payload.len();
    cold_payload.extend_from_slice(u64s_as_bytes(&up_codes.bitplane_1));
    let down_off = cold_payload.len();
    cold_payload.extend_from_slice(&down_q);
    let scales_off = cold_payload.len();
    for s in gate_codes
        .row_scales
        .iter()
        .chain(up_codes.row_scales.iter())
        .chain(down_scales.iter())
    {
        cold_payload.extend_from_slice(&s.to_le_bytes());
    }
    // Per-64-weight-block scales: gate then up (the runtime reads exactly this layout).
    for s in gate_codes.block_scales.iter().chain(up_codes.block_scales.iter()) {
        cold_payload.extend_from_slice(&s.to_le_bytes());
    }

    let cold_header = VrcColdPayloadHeader {
        n_cold: cold_count as u32,
        d_model: d_model as u32,
        words_per_row: words_per_row as u32,
        strategy: COLD_ENCODING_INT8_2BIT_INT4,
        gate_bp0_offset: bp0_off as u32,
        gate_bp1_offset: bp1_off as u32,
        up_bp0_offset: up0_off as u32,
        up_bp1_offset: up1_off as u32,
        down_weights_offset: down_off as u32,
        scales_offset: scales_off as u32,
        gate_gamma: 1.0,
        up_gamma: 1.0,
        down_mode: 1,
        layer_gamma: 1.0,
        _pad: [0u8; 8],
    };
    unsafe {
        std::ptr::copy_nonoverlapping(
            &cold_header as *const VrcColdPayloadHeader as *const u8,
            cold_payload.as_mut_ptr(),
            header_len,
        );
    }

    VrcLayerPayload {
        layer_idx: layer_idx as u32,
        num_clusters: cold_clusters.max(1) as u32,
        hot_neurons_count: hot_count as u32,
        cold_clusters_count: cold_clusters as u32,
        hot_block,
        w_ridge: ridge_bytes,
        cluster_table,
        cold_payload,
    }
}

    #[test]
    fn test_vrc_moe_file_write_and_mmap_roundtrip() {
        let temp_dir = std::env::temp_dir();
        let file_path = temp_dir.join("test_moe_roundtrip.vrc");

        let header = VrcHeader {
            magic: VRC_MAGIC,
            version: VRC_VERSION,
            d_model: 2048,
            intermediate_size: 512,
            hot_ratio: 0.15,
            iir_lambda: 0.85,
            layer_table_offset: 0,
            data_payload_offset: 0,
            total_layers: 2,
            cluster_size: 64,
            quant_mode: 5,
            reserved_flags: VRC_FLAG_MOE,
            rotation_seed: 0,
        };

        let mut layers = Vec::new();
        for l in 0..2 {
            let mut experts = Vec::new();
            for e in 0..4 {
                let gate = vec![(e + 1) as u8; 288];
                let up = vec![(e + 2) as u8; 288];
                let down = vec![(e + 3) as u8; 288];
                experts.push(VrcMoeExpertPayload {
                    expert_idx: e as u32,
                    gate_asym64: gate,
                    up_asym64: up,
                    down_asym64: down,
                    format_type: VRC_EXPERT_FORMAT_ASYM64,
                });
            }
            layers.push(VrcMoeLayerPayload {
                layer_idx: l as u32,
                n_experts: 4,
                top_k: 2,
                d_ff_exp: 512,
                router_weights: vec![0xAA; 128],
                shexp_payload: vec![0xBB; 256],
                routing_scale: 1.0,
                norm_topk_prob: true,
                experts,
            });
        }

        VrcFileWriter::write_moe_to_file(&file_path, header, &layers).expect("write_moe");

        let model = VrcMmapModel::open(&file_path).expect("open moe model");
        assert!(model.is_moe());
        assert_eq!(model.total_layers(), 2);

        for l in 0..2 {
            let lh = model.moe_layer_header(l).expect("layer header");
            assert_eq!(lh.n_experts, 4);
            assert_eq!(lh.top_k, 2);
            assert_eq!(lh.d_ff_exp, 512);
            assert_eq!(lh.norm_topk_prob, 1);
            assert_eq!(lh.routing_scale, 1.0);

            let router_bytes = model.moe_router_bytes(l).expect("router bytes");
            assert_eq!(router_bytes.len(), 128);
            assert!(router_bytes.iter().all(|&b| b == 0xAA));

            let shexp_bytes = model.moe_shexp_bytes(l).expect("shexp bytes");
            assert_eq!(shexp_bytes.len(), 256);
            assert!(shexp_bytes.iter().all(|&b| b == 0xBB));

            for e in 0..4 {
                let ee = model.moe_expert_entry(l, e).expect("expert entry");
                assert_eq!(ee.expert_idx, e as u32);
                assert_eq!(ee.cold_payload_offset % 4096, 0); // Must be 4096B page-aligned!
                assert_eq!(ee.format_type, VRC_EXPERT_FORMAT_ASYM64);
                assert_eq!(ee.gate_bytes, 288);
                assert_eq!(ee.up_bytes, 288);
                assert_eq!(ee.down_bytes, 288);
                assert_eq!(ee.cold_payload_bytes, 288 * 3);

                let exp_bytes = model.moe_expert_bytes(l, e).expect("expert bytes");
                assert_eq!(exp_bytes.len(), 288 * 3);
                assert_eq!(compute_crc32(exp_bytes), ee.crc32);
                assert!(exp_bytes[0..288].iter().all(|&b| b == (e + 1) as u8));
                assert!(exp_bytes[288..576].iter().all(|&b| b == (e + 2) as u8));
                assert!(exp_bytes[576..864].iter().all(|&b| b == (e + 3) as u8));
            }
        }

        let _ = std::fs::remove_file(file_path);
    }

#[inline]
fn u64s_as_bytes(words: &[u64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 8) }
}
