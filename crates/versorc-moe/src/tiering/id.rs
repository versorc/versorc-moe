//! Block identity, granularity enforcement, and cryptographic digest.

use bytemuck::{Pod, Zeroable};
use std::fmt;

/// Uniquely identifies a coarse-grained neural compute block.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Pod, Zeroable)]
pub struct BlockId {
    pub layer: u16,
    pub unit: u16,
    pub kind: u8,
    pub _pad: [u8; 3],
}

impl BlockId {
    pub const fn new(layer: u16, unit: u16, kind: BlockKind) -> Self {
        Self {
            layer,
            unit,
            kind: kind as u8,
            _pad: [0; 3],
        }
    }

    pub fn block_kind(&self) -> BlockKind {
        match self.kind {
            0 => BlockKind::RoutedExpert,
            1 => BlockKind::SharedExpert,
            2 => BlockKind::ContiguousColumnTile,
            _ => BlockKind::RoutedExpert,
        }
    }

    /// Strict ISO/IEC 5055 validation of wire discriminant and padding bytes.
    pub fn validate_wire(&self) -> Result<(), String> {
        if self.kind > 2 {
            return Err(format!("invalid BlockKind discriminant: {}", self.kind));
        }
        if self._pad != [0; 3] {
            return Err("non-zero reserved padding in BlockId".into());
        }
        Ok(())
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BlockKind {
    /// Complete MoE Routed Expert (gate + up + down projections).
    RoutedExpert = 0,
    /// Always-active MoE Shared Expert (pinned to Tier 0/1, never cooled).
    SharedExpert = 1,
    /// Contiguous 64B-aligned column tile of N >= 64 neurons (never single scattered rows).
    ContiguousColumnTile = 2,
}

/// 256-bit BLAKE3 content digest of raw quantized weight bytes.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct WeightDigest(pub [u8; 32]);

impl fmt::Debug for WeightDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for b in &self.0[..8] {
            write!(f, "{:02x}", b)?;
        }
        write!(f, "…")
    }
}

impl WeightDigest {
    pub fn of(slices: &[&[u8]]) -> Self {
        let mut hasher = blake3::Hasher::new();
        for s in slices {
            hasher.update(s);
        }
        Self(*hasher.finalize().as_bytes())
    }
}

/// Immutable descriptor verified at load/migration time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockDescriptor {
    pub id: BlockId,
    pub gate_bytes: u32,
    pub up_bytes: u32,
    pub down_bytes: u32,
    /// Guardrail G-05: e.g., 8 (Q8_0) vs 12 (Q4_K) vs 100 (VrcAsym64)
    pub down_ggml_type: u32,
    pub digest: WeightDigest,
}

impl BlockDescriptor {
    /// Guardrail G-02: minimum contiguous block floor (4096 bytes).
    pub const MIN_CONTIGUOUS_BYTES: u64 = 4096;

    pub fn total_bytes(&self) -> u64 {
        self.gate_bytes as u64 + self.up_bytes as u64 + self.down_bytes as u64
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.total_bytes() < Self::MIN_CONTIGUOUS_BYTES {
            return Err(format!(
                "Guardrail G-02 violation: block {:?} is {} B (< 4096 B page floor)",
                self.id,
                self.total_bytes()
            ));
        }
        Ok(())
    }
}

/// 64-byte zero-copy pulse header for wire/IPC and ticket tracking.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Pod, Zeroable)]
pub struct VerifiedExpertPulseHeader {
    pub magic: [u8; 4], // b"VMOE"
    pub msg_type: u16,
    pub flags: u16,
    pub tick_id: u64,
    pub id: BlockId,
    pub weight: f32,
    pub d_model: u32,
    pub digest: [u8; 32],
}

pub const MOE_WIRE_MAGIC: [u8; 4] = *b"VMOE";
/// ISO/IEC 5055 CWE-789 guard: maximum activation dimension permitted over wire/IPC (65,536 floats = 256 KiB).
pub const MAX_WIRE_D_MODEL: u32 = 65_536;

impl VerifiedExpertPulseHeader {
    pub fn new(tick_id: u64, id: BlockId, weight: f32, d_model: u32, digest: WeightDigest) -> Self {
        Self {
            magic: MOE_WIRE_MAGIC,
            msg_type: 1,
            flags: 0,
            tick_id,
            id,
            weight,
            d_model,
            digest: digest.0,
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }

    /// Validates all semantic invariants (magic, finite routing weight, bounded d_model, valid BlockId).
    pub fn validate(&self) -> Result<(), String> {
        if self.magic != MOE_WIRE_MAGIC {
            return Err("invalid magic bytes in header".into());
        }
        self.id.validate_wire()?;
        if !self.weight.is_finite() {
            return Err(format!(
                "non-finite routing weight in pulse header: {}",
                self.weight
            ));
        }
        if self.d_model == 0 || self.d_model > MAX_WIRE_D_MODEL {
            return Err(format!(
                "d_model {} out of safe ISO wire bounds (1..={})",
                self.d_model, MAX_WIRE_D_MODEL
            ));
        }
        Ok(())
    }

    /// Zero-copy aligned borrow with non-panicking alignment check and full semantic validation.
    pub fn from_bytes(bytes: &[u8]) -> Result<&Self, String> {
        let size = std::mem::size_of::<Self>();
        if bytes.len() < size {
            return Err("buffer too short for VerifiedExpertPulseHeader".into());
        }
        let header: &Self = bytemuck::try_from_bytes(&bytes[..size])
            .map_err(|e| format!("unaligned or invalid pulse header buffer: {}", e))?;
        header.validate()?;
        Ok(header)
    }

    /// Alignment-agnostic decode (safe on arbitrary byte offsets from TCP/IPC ring buffers).
    pub fn decode_unaligned(bytes: &[u8]) -> Result<Self, String> {
        let size = std::mem::size_of::<Self>();
        if bytes.len() < size {
            return Err("buffer too short for VerifiedExpertPulseHeader".into());
        }
        let header: Self = bytemuck::pod_read_unaligned(&bytes[..size]);
        header.validate()?;
        Ok(header)
    }
}

/// Heterogeneous processing attractor target in the tri-processor pipeline.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProcessingAttractor {
    DiscreteGpu = 0,   // NVIDIA RTX 4050 ReBAR (GDDR6)
    IntegratedGpu = 1, // AMD Radeon 680M UMA (DDR5 zero-copy)
    HostCpu = 2,       // AMD Ryzen 7 Zen 4 AVX2 / io_uring
}

/// Cache-line aligned Structure-of-Arrays (SoA) table for all MoE experts across layers.
/// Provides O(1) branchless lookups indexed by `(layer_idx * experts_per_layer + expert_idx)`.
/// Fits entirely inside the L3 CPU cache (1.15 MB for 24,576 experts).
#[derive(Debug, Clone, PartialEq)]
pub struct DopExpertTagTable {
    pub num_layers: usize,
    pub experts_per_layer: usize,
    pub total_experts: usize,
    pub current_tiers: Vec<u8>,     // 0=VRAM, 1=DRAM/UMA, 2=ZRAM, 3=NVMe
    pub target_attractors: Vec<u8>, // 0=dGPU, 1=iGPU, 2=Host CPU
    pub ggml_types: Vec<u8>,        // 12=Q4_K, 14=Q6_K
    pub physical_offsets: Vec<u64>, // NVMe file offset or Arena byte offset
    pub byte_lengths: Vec<u32>,     // Length of expert weights in bytes
    pub digests: Vec<[u8; 32]>,     // BLAKE3 cryptographic digest
}

impl DopExpertTagTable {
    pub fn new(num_layers: usize, experts_per_layer: usize) -> Self {
        let total_experts = num_layers * experts_per_layer;
        Self {
            num_layers,
            experts_per_layer,
            total_experts,
            current_tiers: vec![3; total_experts], // Default to 3 (NVMe)
            target_attractors: vec![2; total_experts], // Default to 2 (Host CPU)
            ggml_types: vec![12; total_experts],   // Default to 12 (Q4_K)
            physical_offsets: vec![0; total_experts],
            byte_lengths: vec![0; total_experts],
            digests: vec![[0u8; 32]; total_experts],
        }
    }

    #[inline(always)]
    pub fn index_of(&self, layer: usize, expert: usize) -> Option<usize> {
        if layer < self.num_layers && expert < self.experts_per_layer {
            Some(layer * self.experts_per_layer + expert)
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_expert(
        &mut self,
        layer: usize,
        expert: usize,
        tier: u8,
        attractor: ProcessingAttractor,
        ggml_type: u8,
        offset: u64,
        length: u32,
        digest: [u8; 32],
    ) -> Result<(), String> {
        let idx = self.index_of(layer, expert).ok_or_else(|| {
            format!(
                "Layer {} or expert {} out of bounds (max layers: {}, experts: {})",
                layer, expert, self.num_layers, self.experts_per_layer
            )
        })?;
        self.current_tiers[idx] = tier;
        self.target_attractors[idx] = attractor as u8;
        self.ggml_types[idx] = ggml_type;
        self.physical_offsets[idx] = offset;
        self.byte_lengths[idx] = length;
        self.digests[idx] = digest;
        Ok(())
    }

    #[inline(always)]
    pub fn get_attractor(&self, layer: usize, expert: usize) -> Option<ProcessingAttractor> {
        let idx = self.index_of(layer, expert)?;
        match self.target_attractors[idx] {
            0 => Some(ProcessingAttractor::DiscreteGpu),
            1 => Some(ProcessingAttractor::IntegratedGpu),
            2 => Some(ProcessingAttractor::HostCpu),
            _ => Some(ProcessingAttractor::HostCpu),
        }
    }

    #[inline(always)]
    pub fn get_extent(&self, layer: usize, expert: usize) -> Option<(u64, u32)> {
        let idx = self.index_of(layer, expert)?;
        Some((self.physical_offsets[idx], self.byte_lengths[idx]))
    }

    #[inline(always)]
    pub fn get_digest(&self, layer: usize, expert: usize) -> Option<[u8; 32]> {
        let idx = self.index_of(layer, expert)?;
        Some(self.digests[idx])
    }

    #[inline(always)]
    pub fn update_tier(&mut self, layer: usize, expert: usize, tier: u8) -> Result<(), String> {
        let idx = self
            .index_of(layer, expert)
            .ok_or_else(|| format!("Layer {} or expert {} out of bounds", layer, expert))?;
        self.current_tiers[idx] = tier;
        Ok(())
    }

    #[inline(always)]
    pub fn update_attractor(
        &mut self,
        layer: usize,
        expert: usize,
        attractor: ProcessingAttractor,
    ) -> Result<(), String> {
        let idx = self
            .index_of(layer, expert)
            .ok_or_else(|| format!("Layer {} or expert {} out of bounds", layer, expert))?;
        self.target_attractors[idx] = attractor as u8;
        Ok(())
    }
}
