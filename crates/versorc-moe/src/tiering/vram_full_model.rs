// ============================================================================
// VERSORC-TIERING: 100% VRAM RESIDENT FULL-MODEL SINGLE-SUBMIT PIPELINE
// License: Apache-2.0
//
// Executes the entire 16-layer MoE Transformer forward pass (Attention RMSNorm,
// Q/K/V Multi-Row Asym64 GEMV, Per-Head QK-Norm, RoPE, KV-Cache Store, FlashAttention
// SDPA, Output Projection + Residual Add, FFN RMSNorm, GPU Router + Softmax Top-K,
// Batched Multi-Expert Gate/Up/SiLU/Down, Final RMSNorm, and 50,304-row LM Head)
// inside a SINGLE Vulkan Command Buffer submission per token with ZERO descriptor
// updates and ZERO host-GPU ping-pong.
// ============================================================================

use ash::vk;
use std::sync::Arc;

use crate::tiering::tri_attractor::{
    clifford3_dyadic_block_size, record_dyadic_fwht_dispatches_batched, DyadicFwhtPushConstants,
    TriAttractorPushConstants, DYADIC_FWHT_SPV,
};
use crate::tiering::vram_ash::{GpuDeviceContext, OwnedVkBuffer};
use crate::tiering::vram_dense_layer::{VecAddPushConstants, VEC_ADD_SPV};
use crate::tiering::vram_kv_cache::{AttentionSdpaPushConstants, KvCacheStorePushConstants};

/// Sentinel offset stored in `slot_u32_offsets[layer * n_experts + expert]` indicating
/// that the expert is resident in host DRAM/ZRAM/NVMe rather than the VRAM hot arena.
/// GPU router and MoE shaders recognize `0xFFFF_FFFF` (`u32::MAX`) and skip VRAM evaluation,
/// handing off only the ~8 KiB activation vector for parallel host co-execution.
pub const SLOT_OFFLOAD_SENTINEL: u32 = u32::MAX;
use crate::tiering::vulkan_dense::{
    RmsNormPushConstants, RopePushConstants, SiluMulPushConstants, RMSNORM_SPV, SILU_MUL_SPV,
};

pub static ROPE_DYN_SPV: &[u8] = include_bytes!("../../shaders/rope_dyn.spv");
pub static KV_CACHE_STORE_F16_SPV: &[u8] = include_bytes!("../../shaders/kv_cache_store_f16.spv");
pub static KV_CACHE_STORE_Q8_SPV: &[u8] = include_bytes!("../../shaders/kv_cache_store_q8.spv");
pub static KV_CACHE_STORE_TURBOQUANT_SPV: &[u8] =
    include_bytes!("../../shaders/kv_cache_store_turboquant.spv");
pub static ATTENTION_SDPA_F16_SPV: &[u8] = include_bytes!("../../shaders/attention_sdpa_f16.spv");
pub static ATTENTION_SDPA_Q8_SPV: &[u8] = include_bytes!("../../shaders/attention_sdpa_q8.spv");
pub static ATTENTION_SDPA_TURBOQUANT_SPV: &[u8] =
    include_bytes!("../../shaders/attention_sdpa_turboquant.spv");
pub static ATTENTION_SDPA_SPLITK_F16_SPV: &[u8] =
    include_bytes!("../../shaders/attention_sdpa_splitk_f16.spv");
pub static ATTENTION_SDPA_SPLITK_Q8_SPV: &[u8] =
    include_bytes!("../../shaders/attention_sdpa_splitk_q8.spv");
pub static ATTENTION_SDPA_SPLITK_TURBOQUANT_SPV: &[u8] =
    include_bytes!("../../shaders/attention_sdpa_splitk_turboquant.spv");
pub static ATTENTION_SDPA_REDUCE_F16_SPV: &[u8] =
    include_bytes!("../../shaders/attention_sdpa_reduce_f16.spv");
pub static ATTENTION_SDPA_FWHT_F16_SPV: &[u8] =
    include_bytes!("../../shaders/attention_sdpa_fwht_f16.spv");
pub static ATTENTION_SDPA_REDUCE_FWHT_F16_SPV: &[u8] =
    include_bytes!("../../shaders/attention_sdpa_reduce_fwht_f16.spv");
pub static RMSNORM_FWHT_SPV: &[u8] = include_bytes!("../../shaders/rmsnorm_fwht.spv");
pub static SILU_MUL_FWHT_SPV: &[u8] = include_bytes!("../../shaders/silu_mul_fwht.spv");
pub static QK_NORM_SPV: &[u8] = include_bytes!("../../shaders/qk_norm.spv");
pub static MOE_ROUTER_TOPK_SPV: &[u8] = include_bytes!("../../shaders/moe_router_topk.spv");
pub static ASYM64_GEMV_MULTIROW_SPV: &[u8] = include_bytes!("../../shaders/asym64_gemv_multirow.spv");
pub static CLIFFORD3_GEMV_MULTIROW_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_gemv_multirow.spv");
pub static ASYM64_GEMM_BATCHED_SPV: &[u8] = include_bytes!("../../shaders/asym64_gemm_batched.spv");
pub static MOE_GATE_UP_BATCHED_SPV: &[u8] = include_bytes!("../../shaders/moe_gate_up_batched.spv");
pub static CLIFFORD3_MOE_GATE_UP_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_moe_gate_up_batched.spv");
pub static MOE_DOWN_BATCHED_SPV: &[u8] = include_bytes!("../../shaders/moe_down_batched.spv");
pub static CLIFFORD3_MOE_DOWN_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_moe_down_batched.spv");
pub static MOE_GROUP_SORT_SPV: &[u8] = include_bytes!("../../shaders/moe_group_sort.spv");
pub static MOE_GROUPED_GATE_UP_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/moe_grouped_gate_up_gemm.spv");
pub static MOE_GROUPED_DOWN_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/moe_grouped_down_gemm.spv");
pub static RESIDUAL_REDUCE_TOPK_SPV: &[u8] =
    include_bytes!("../../shaders/residual_reduce_topk.spv");
pub static ATTENTION_PREFILL_F16_SPV: &[u8] =
    include_bytes!("../../shaders/attention_prefill_f16.spv");
pub static ATTENTION_PREFILL_Q8_SPV: &[u8] =
    include_bytes!("../../shaders/attention_prefill_q8.spv");
pub static ATTENTION_PREFILL_TURBOQUANT_SPV: &[u8] =
    include_bytes!("../../shaders/attention_prefill_turboquant.spv");
pub static FWHT_STATIC_MASK_SPV: &[u8] = include_bytes!("../../shaders/fwht_static_mask.spv");
pub static CLIFFORD3_GEMM_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_gemm_batched.spv");
pub static CLIFFORD3_MOE_GROUPED_GATE_UP_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_moe_grouped_gate_up_gemm.spv");
pub static CLIFFORD3_MOE_GROUPED_DOWN_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_moe_grouped_down_gemm.spv");

// Clifford3-G64 (3.25 bpw, quant_type == 7) bit-planar shaders
pub static CLIFFORD3_G64_GEMV_MULTIROW_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_g64_gemv_multirow.spv");
pub static CLIFFORD3_G64_MOE_GATE_UP_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_g64_moe_gate_up_batched.spv");
pub static CLIFFORD3_G64_MOE_DOWN_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_g64_moe_down_batched.spv");
pub static CLIFFORD3_G64_GEMM_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_g64_gemm_batched.spv");
pub static CLIFFORD3_G64_MOE_GROUPED_GATE_UP_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_g64_moe_grouped_gate_up_gemm.spv");
pub static CLIFFORD3_G64_MOE_GROUPED_DOWN_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_g64_moe_grouped_down_gemm.spv");

// Clifford4-Sym-DP4A (4.25 bpw, quant_type == 9) HW DP4A + portable FP32 fallback shaders
pub static CLIFFORD4_DP4A_GEMV_MULTIROW_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_dp4a_gemv_multirow.spv");
pub static CLIFFORD4_DP4A_MOE_GATE_UP_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_dp4a_moe_gate_up_batched.spv");
pub static CLIFFORD4_DP4A_MOE_DOWN_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_dp4a_moe_down_batched.spv");
pub static CLIFFORD4_DP4A_GEMM_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_dp4a_gemm_batched.spv");
pub static CLIFFORD4_DP4A_MOE_GROUPED_GATE_UP_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_dp4a_moe_grouped_gate_up_gemm.spv");
pub static CLIFFORD4_DP4A_MOE_GROUPED_DOWN_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_dp4a_moe_grouped_down_gemm.spv");

pub static CLIFFORD4_FP32_GEMV_MULTIROW_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_fp32_gemv_multirow.spv");
pub static CLIFFORD4_FP32_MOE_GATE_UP_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_fp32_moe_gate_up_batched.spv");
pub static CLIFFORD4_FP32_MOE_DOWN_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_fp32_moe_down_batched.spv");
pub static CLIFFORD4_FP32_GEMM_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_fp32_gemm_batched.spv");
pub static CLIFFORD4_FP32_MOE_GROUPED_GATE_UP_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_fp32_moe_grouped_gate_up_gemm.spv");
pub static CLIFFORD4_FP32_MOE_GROUPED_DOWN_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_fp32_moe_grouped_down_gemm.spv");

// Gosset E8-DP4A (2.25 bpw, quant_type == 10) HW DP4A + portable FP32 fallback shaders
// for Mixed-Strata Tier-0 VRAM co-dispatch alongside Clifford4-DP4A layers.
pub static E8_DP4A_MOE_GATE_UP_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/e8_dp4a_moe_gate_up_batched.spv");
pub static E8_DP4A_MOE_DOWN_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/e8_dp4a_moe_down_batched.spv");
pub static E8_DP4A_MOE_GROUPED_GATE_UP_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/e8_dp4a_moe_grouped_gate_up_gemm.spv");
pub static E8_DP4A_MOE_GROUPED_DOWN_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/e8_dp4a_moe_grouped_down_gemm.spv");

pub static E8_FP32_MOE_GATE_UP_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/e8_fp32_moe_gate_up_batched.spv");
pub static E8_FP32_MOE_DOWN_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/e8_fp32_moe_down_batched.spv");
pub static E8_FP32_MOE_GROUPED_GATE_UP_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/e8_fp32_moe_grouped_gate_up_gemm.spv");
pub static E8_FP32_MOE_GROUPED_DOWN_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/e8_fp32_moe_grouped_down_gemm.spv");

/// Maximum number of prompt tokens processed in a single Vulkan batched prefill submission.
pub const MAX_PREFILL_BATCH: usize = 256;
/// Maximum Split-K partitions for long-context FlashDecoding SDPA.
pub const MAX_SDPA_SPLITS: usize = 64;
/// Sequence position threshold above which single-token decode dispatches 2-pass Split-K SDPA.
pub const SDPA_SPLITK_MIN_POS: usize = 256;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct QkNormPushConstants {
    pub n_heads: u32,
    pub head_dim: u32,
    pub eps: f32,
    pub gamma_offset_f32: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MoeRouterTopkPushConstants {
    pub layer_idx: u32,
    pub d_model: u32,
    pub n_experts: u32,
    pub top_k: u32,
    pub norm_topk_prob: u32,
    pub routed_scale: f32,
    pub gate_u32_len: u32,
    pub up_u32_len: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MoeBatchedPushConstants {
    pub d_model: u32,
    pub n_ff: u32,
    pub top_k: u32,
    pub quant_type: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MoeGroupSortPushConstants {
    pub layer_idx: u32,
    pub batch_size: u32,
    pub n_experts: u32,
    pub top_k: u32,
    pub gate_u32_len: u32,
    pub up_u32_len: u32,
    pub tile_m: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ResidualReduceTopkPushConstants {
    pub d_model: u32,
    pub top_k: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RmsNormFwhtPushConstants {
    pub orig_dim: u32,
    pub padded_dim: u32,
    pub block_size: u32,
    pub gamma_offset_f32: u32,
    pub eps: f32,
    pub norm_factor: f32,
    pub emit_plain: u32,
    pub mask_offset_u32: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SiluMulFwhtPushConstants {
    pub orig_dim: u32,
    pub padded_dim: u32,
    pub block_size: u32,
    pub mask_offset_u32: u32,
    pub norm_factor: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AttentionSdpaFwhtPushConstants {
    pub layer_idx: u32,
    pub pos: u32,
    pub nh: u32,
    pub nkv: u32,
    pub head_dim: u32,
    pub max_seq_len: u32,
    pub scale: f32,
    pub block_size: u32,
    pub mask_offset_u32: u32,
    pub norm_factor: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AttentionSdpaReduceFwhtPushConstants {
    pub nh: u32,
    pub head_dim: u32,
    pub num_splits: u32,
    pub block_size: u32,
    pub mask_offset_u32: u32,
    pub norm_factor: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// Precomputes the static Rademacher sign bitmask matching `DyadicWalshVersor` / `dyadic_fwht.comp`
/// (`bit == 1` denotes `-1.0`, `bit == 0` denotes `+1.0`).
pub(crate) fn build_rademacher_sign_mask(padded_dim: usize, seed: u64) -> Vec<u32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15u64;
    let n_words = padded_dim.div_ceil(32).max(1);
    let mut mask = vec![0u32; n_words];
    for i in 0..padded_dim {
        state = state.wrapping_mul(6364136223846793005u64).wrapping_add(1);
        let neg = ((state >> 33) & 1) as u32;
        mask[i >> 5] |= neg << (i & 31);
    }
    mask
}

/// Physical storage format for the GPU-resident KV-Cache (WS-2 Geometric KV-Cache).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCacheMode {
    /// Standard IEEE-754 FP16 (`2.00 B/elem`, `128 B / 64 elems`).
    Fp16,
    /// Symmetric Q8_0 (`KvQ8Block64`: `1.0625 B/elem`, `68 B / 64 elems`, `-46.9%` VRAM & GDDR6 BW).
    #[default]
    Q8,
    /// Clifford FWHT + 3-bit Lloyd-Max + 1-bit QJL (`TurboQuantBlock64`: `0.5625 B/elem`,
    /// `36 B / 64 elems`, `-71.9%` / `3.56x` VRAM & GDDR6 BW reduction).
    TurboQuant,
}

impl KvCacheMode {
    /// Parses `VERSORC_KV_CACHE` (`q8` [default] | `f16` | `turboquant` | `fwht4`).
    pub fn from_env() -> Self {
        match std::env::var("VERSORC_KV_CACHE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "f16" | "fp16" => Self::Fp16,
            "turboquant" | "tq" | "fwht4" | "q4" => Self::TurboQuant,
            _ => Self::Q8,
        }
    }

    pub fn parse_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Self::Fp16,
            "turboquant" | "tq" | "fwht4" | "q4" => Self::TurboQuant,
            _ => Self::Q8,
        }
    }

    /// Resolves compatibility with `(head_dim, kv_dim)`, falling back cleanly to `Fp16` if unsupported.
    pub fn resolve_for_shape(self, head_dim: usize, kv_dim: usize) -> Self {
        match self {
            Self::Fp16 => Self::Fp16,
            Self::Q8 | Self::TurboQuant => {
                if (head_dim == 64 || head_dim == 128) && kv_dim.is_multiple_of(64) {
                    self
                } else {
                    Self::Fp16
                }
            }
        }
    }

    /// Exact byte footprint of ONE K (or ONE V) vector of length `kv_dim` in this format.
    #[inline(always)]
    pub const fn row_bytes(self, kv_dim: usize) -> usize {
        match self {
            Self::Fp16 => kv_dim * 2,
            Self::Q8 => (kv_dim / 64) * 68,
            Self::TurboQuant => (kv_dim / 64) * 36,
        }
    }

    #[inline(always)]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Fp16 => "FP16 (16.0 bpw)",
            Self::Q8 => "Q8_0 (8.50 bpw, -47% KV)",
            Self::TurboQuant => "TurboQuant64-FWHT (4.50 bpw, -72% KV)",
        }
    }
}

#[derive(Debug, Clone)]
pub struct FullModelGpuConfig {
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub n_ff_exp: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub is_neox: bool,
    pub norm_topk_prob: bool,
    pub routed_scale: f32,
    pub has_qk_norm: bool,
    /// When `true`, `qk_norm` normalizes each attention head of dimension `head_dim`
    /// independently (Qwen3-MoE); when `false`, normalizes the full `q_dim`/`kv_dim` vector (OLMoE).
    pub qk_norm_per_head: bool,
    pub kv_cache_mode: KvCacheMode,
    pub gate_u32_len: u32,
    pub up_u32_len: u32,
    pub lm_head_quant_type: u32,
    pub layer_quant_type: u32,
    pub is_clifford3: bool,
    pub versor_seed: u64,
    pub attention_scale: Option<f32>,
    pub residual_scale: f32,
    /// Optional layer index where Mixed-Strata `E8-DP4A` (`quant_type == 10`) routed experts begin,
    /// allowing Tier-0 dGPU VRAM to pack `E8` experts into empty VRAM headroom alongside `Clifford4`.
    pub e8_start_layer: Option<usize>,
    pub e8_gate_u32_len: u32,
    pub e8_up_u32_len: u32,
    pub e8_expert_bytes: u64,
}

pub struct LayerDenseOffsets {
    pub wq_offset_u32: u32,
    pub wk_offset_u32: u32,
    pub wv_offset_u32: u32,
    pub wo_offset_u32: u32,
    pub attn_norm_offset_f32: u32,
    pub ffn_norm_offset_f32: u32,
    pub q_norm_offset_f32: u32,
    pub k_norm_offset_f32: u32,
}

/// Hardware-clocked per-token silicon performance sample captured when `silicon_profiling` is enabled.
/// Zero overhead when disabled (single relaxed atomic check per token).
#[derive(Debug, Clone, Default)]
pub struct SiliconTokenSample {
    pub pos: usize,
    pub wall_total_ns: u64,
    /// Total discrete GPU hardware execution time (`VkQueryPool` timestamps) across all submits.
    pub dgpu_shader_ns: u64,
    /// Discrete GPU hardware time for pre-split attention+router submits on partial layers.
    pub dgpu_pre_split_hw_ns: u64,
    /// Host wall time for pre-split `submit_and_wait` on partial layers (`wall - hw` = PCIe sync RTT).
    pub dgpu_pre_split_wall_ns: u64,
    /// Discrete GPU hardware time for hot VRAM MoE (`cmd_b`) on partial layers.
    pub dgpu_hot_moe_hw_ns: u64,
    /// Integrated GPU hardware execution time (`VkQueryPool` timestamps on UMA device) for cold misses.
    pub igpu_shader_ns: u64,
    /// Host wall time spent evaluating cold misses (iGPU UMA or CPU AVX2) across partial layers.
    pub cold_host_wall_ns: u64,
    /// Host wall time spent on cold misses specifically on co-executed layers (`vram_hits > 0 && n_cold > 0`).
    pub overlap_cold_wall_ns: u64,
    /// Total overlapped wall window across co-executed partial layers (`vram_hits > 0 && n_cold > 0`).
    pub overlap_wall_ns: u64,
    /// Time spent waiting on `fence_b` after cold evaluation completed.
    pub overlap_wait_ns: u64,
    pub partial_layers: u32,
    /// Number of partial-layer splits where 0 cold misses occurred (now merged into primary `cmd` with 0 extra submit).
    pub wasted_zero_cold_splits: u32,
    pub vram_hits: u32,
    pub cold_misses: u32,
    pub max_cold_misses_in_layer: u32,
    /// Histogram of cold misses per partial layer (`index = min(n_cold, 15)`).
    pub cold_misses_hist: [u32; 16],
    /// Exact FP16 KV-cache bytes read across all layers at `pos`.
    pub kv_read_bytes: u64,
    /// Exact active weight + KV bytes read by the discrete GPU during this token.
    pub active_bytes_dgpu: u64,
    /// Exact active cold-expert weight bytes read by iGPU UMA / CPU during this token.
    pub active_bytes_cold: u64,
    /// Number of cold misses executed specifically on iGPU UMA (excluding Tier-3 NVMe/CPU fallback).
    pub uma_cold_hits: u32,
    /// Exact weight bytes read by iGPU UMA during this token (`uma_cold_hits * cold_expert_bytes`).
    pub active_bytes_uma: u64,
    /// Exact weight bytes streamed from Tier-3 NVMe `io_uring` during this token.
    pub active_bytes_nvme: u64,
    /// Host wall time spent inside the final `submit_and_wait` (for S6b record vs fence-wait attribution).
    pub tail_submit_wait_ns: u64,
    /// Discrete GPU hardware time (`VkQueryPool`) of the final submit.
    pub tail_dgpu_hw_ns: u64,
}

pub struct VramFullModelPipeline {
    pub device: Arc<GpuDeviceContext>,
    pub cfg: FullModelGpuConfig,
    pub layer_offsets: Vec<LayerDenseOffsets>,
    pub lm_head_offset_u32: u32,
    pub output_norm_offset_f32: u32,

    // Immutable DEVICE_LOCAL weight buffers
    pub dense_weights_buf: vk::Buffer,
    pub dense_weights_mem: vk::DeviceMemory,
    pub norms_buf: vk::Buffer,
    pub norms_mem: vk::DeviceMemory,
    pub routers_buf: vk::Buffer,
    pub routers_mem: vk::DeviceMemory,
    pub slot_table_buf: vk::Buffer,
    pub slot_table_mem: vk::DeviceMemory,

    // Persistent DEVICE_LOCAL KV-Cache buffer
    pub kv_buffer: vk::Buffer,
    pub kv_memory: vk::DeviceMemory,
    pub kv_total_bytes: u64,

    // Persistent DEVICE_LOCAL intermediate activation buffers
    pub normed_buf: vk::Buffer,
    pub normed_mem: vk::DeviceMemory,
    pub normed_rot_buf: vk::Buffer,
    pub normed_rot_mem: vk::DeviceMemory,
    pub q_buf: vk::Buffer,
    pub q_mem: vk::DeviceMemory,
    pub k_buf: vk::Buffer,
    pub k_mem: vk::DeviceMemory,
    pub v_buf: vk::Buffer,
    pub v_mem: vk::DeviceMemory,
    pub ctx_buf: vk::Buffer,
    pub ctx_mem: vk::DeviceMemory,
    pub ctx_rot_buf: vk::Buffer,
    pub ctx_rot_mem: vk::DeviceMemory,
    pub gate_buf: vk::Buffer,
    pub gate_mem: vk::DeviceMemory,
    pub up_buf: vk::Buffer,
    pub up_mem: vk::DeviceMemory,
    pub act_buf: vk::Buffer,
    pub act_mem: vk::DeviceMemory,
    pub act_rot_buf: vk::Buffer,
    pub act_rot_mem: vk::DeviceMemory,
    pub active_experts_buf: vk::Buffer,
    pub active_experts_mem: vk::DeviceMemory,
    /// RAII device-local partial accumulator buffer for 2-pass Split-K FlashDecoding SDPA.
    pub sdpa_splitk_buf: OwnedVkBuffer,
    /// RAII device-local scratch buffers for grouped MoE prefill GEMM (`TILE_M = 16`).
    pub moe_down_out_buf: OwnedVkBuffer,
    pub moe_group_pairs_buf: OwnedVkBuffer,
    pub moe_group_tiles_buf: OwnedVkBuffer,
    pub moe_group_meta_buf: OwnedVkBuffer,
    /// Precomputed static Rademacher sign bitmask (`[d_mask, q_mask, ff_mask]`) for fused FWHT.
    pub rademacher_mask_buf: vk::Buffer,
    pub rademacher_mask_mem: vk::DeviceMemory,
    pub rademacher_mask_d_off: u32,
    pub rademacher_mask_q_off: u32,
    pub rademacher_mask_ff_off: u32,
    pub c3_dense_aligned: bool,
    pub c3_moe_aligned: bool,
    /// Per-layer offload flags (true when at least one expert in layer `l` uses `SLOT_OFFLOAD_SENTINEL`).
    /// Dynamically updated by `update_slot_table` during online Zipf rebalancing.
    pub layer_has_offload: parking_lot::RwLock<Vec<bool>>,
    /// True when any layer has offloaded experts (activates Async Dual-GPU/Host overlap path).
    pub has_offloaded_experts: bool,

    // Host-Visible / ReBAR boundary buffers (only ~210 KB + ~516 KB hybrid handoff!)
    pub x_buf: vk::Buffer,
    pub x_mem: vk::DeviceMemory,
    pub x_ptr: *mut u8,
    pub logits_buf: vk::Buffer,
    pub logits_mem: vk::DeviceMemory,
    pub logits_ptr: *mut u8,
    pub trace_ids_buf: vk::Buffer,
    pub trace_ids_mem: vk::DeviceMemory,
    pub trace_ids_ptr: *mut u8,
    /// RAII host-mapped staging buffers for zero-weight-copy Partial-VRAM activation handoff.
    pub host_normed_buf: OwnedVkBuffer,
    pub host_active_exp_buf: OwnedVkBuffer,
    pub host_moe_add_buf: OwnedVkBuffer,
    /// Tiny 64-byte host-mapped GPU position buffer (`pos_buf[0] = pos as u32`) read by
    /// dynamic-pos shaders when `pc.pos == u32::MAX`, enabling pre-recorded reusable decode graphs.
    pub pos_buf: OwnedVkBuffer,

    // Compute Pipelines & Layouts
    pub rmsnorm_layout: vk::DescriptorSetLayout,
    pub rmsnorm_pipe_layout: vk::PipelineLayout,
    pub rmsnorm_pipeline: vk::Pipeline,

    pub qk_norm_layout: vk::DescriptorSetLayout,
    pub qk_norm_pipe_layout: vk::PipelineLayout,
    pub qk_norm_pipeline: vk::Pipeline,

    pub rope_layout: vk::DescriptorSetLayout,
    pub rope_pipe_layout: vk::PipelineLayout,
    pub rope_pipeline: vk::Pipeline,

    pub kv_store_layout: vk::DescriptorSetLayout,
    pub kv_store_pipe_layout: vk::PipelineLayout,
    pub kv_store_pipeline: vk::Pipeline,

    pub sdpa_layout: vk::DescriptorSetLayout,
    pub sdpa_pipe_layout: vk::PipelineLayout,
    pub sdpa_pipeline: vk::Pipeline,

    pub sdpa_splitk_layout: vk::DescriptorSetLayout,
    pub sdpa_splitk_pipe_layout: vk::PipelineLayout,
    pub sdpa_splitk_pipeline: vk::Pipeline,

    pub sdpa_reduce_layout: vk::DescriptorSetLayout,
    pub sdpa_reduce_pipe_layout: vk::PipelineLayout,
    pub sdpa_reduce_pipeline: vk::Pipeline,

    pub gemv_layout: vk::DescriptorSetLayout,
    pub gemv_pipe_layout: vk::PipelineLayout,
    pub gemv_pipeline: vk::Pipeline,

    pub gemm_batched_layout: vk::DescriptorSetLayout,
    pub gemm_batched_pipe_layout: vk::PipelineLayout,
    pub gemm_batched_pipeline: vk::Pipeline,

    pub router_layout: vk::DescriptorSetLayout,
    pub router_pipe_layout: vk::PipelineLayout,
    pub router_pipeline: vk::Pipeline,

    pub moe_gate_up_layout: vk::DescriptorSetLayout,
    pub moe_gate_up_pipe_layout: vk::PipelineLayout,
    pub moe_gate_up_pipeline: vk::Pipeline,

    pub silu_layout: vk::DescriptorSetLayout,
    pub silu_pipe_layout: vk::PipelineLayout,
    pub silu_pipeline: vk::Pipeline,

    pub moe_down_layout: vk::DescriptorSetLayout,
    pub moe_down_pipe_layout: vk::PipelineLayout,
    pub moe_down_pipeline: vk::Pipeline,

    pub fwht_layout: vk::DescriptorSetLayout,
    pub fwht_pipe_layout: vk::PipelineLayout,
    pub fwht_pipeline: vk::Pipeline,

    // Fused Clifford3 Compute Pipelines (zero intermediate FWHT dispatches/barriers + uvec4 LUT)
    pub rmsnorm_fwht_layout: vk::DescriptorSetLayout,
    pub rmsnorm_fwht_pipe_layout: vk::PipelineLayout,
    pub rmsnorm_fwht_pipeline: vk::Pipeline,

    pub silu_fwht_layout: vk::DescriptorSetLayout,
    pub silu_fwht_pipe_layout: vk::PipelineLayout,
    pub silu_fwht_pipeline: vk::Pipeline,

    pub sdpa_fwht_layout: vk::DescriptorSetLayout,
    pub sdpa_fwht_pipe_layout: vk::PipelineLayout,
    pub sdpa_fwht_pipeline: vk::Pipeline,

    pub sdpa_reduce_fwht_layout: vk::DescriptorSetLayout,
    pub sdpa_reduce_fwht_pipe_layout: vk::PipelineLayout,
    pub sdpa_reduce_fwht_pipeline: vk::Pipeline,

    pub c3_gemv_layout: vk::DescriptorSetLayout,
    pub c3_gemv_pipe_layout: vk::PipelineLayout,
    pub c3_gemv_pipeline: vk::Pipeline,

    pub c3_moe_gate_up_layout: vk::DescriptorSetLayout,
    pub c3_moe_gate_up_pipe_layout: vk::PipelineLayout,
    pub c3_moe_gate_up_pipeline: vk::Pipeline,

    pub c3_moe_down_layout: vk::DescriptorSetLayout,
    pub c3_moe_down_pipe_layout: vk::PipelineLayout,
    pub c3_moe_down_pipeline: vk::Pipeline,

    // High-Throughput Cold Prefill Pipelines (P2: Grouped MoE GEMM + Q-Tiled SDPA)
    pub moe_group_sort_layout: vk::DescriptorSetLayout,
    pub moe_group_sort_pipe_layout: vk::PipelineLayout,
    pub moe_group_sort_pipeline: vk::Pipeline,

    pub moe_grouped_gate_up_layout: vk::DescriptorSetLayout,
    pub moe_grouped_gate_up_pipe_layout: vk::PipelineLayout,
    pub moe_grouped_gate_up_pipeline: vk::Pipeline,

    pub moe_grouped_down_layout: vk::DescriptorSetLayout,
    pub moe_grouped_down_pipe_layout: vk::PipelineLayout,
    pub moe_grouped_down_pipeline: vk::Pipeline,

    pub residual_reduce_topk_layout: vk::DescriptorSetLayout,
    pub residual_reduce_topk_pipe_layout: vk::PipelineLayout,
    pub residual_reduce_topk_pipeline: vk::Pipeline,

    pub sdpa_prefill_layout: vk::DescriptorSetLayout,
    pub sdpa_prefill_pipe_layout: vk::PipelineLayout,
    pub sdpa_prefill_pipeline: vk::Pipeline,

    pub fwht_static_mask_layout: vk::DescriptorSetLayout,
    pub fwht_static_mask_pipe_layout: vk::PipelineLayout,
    pub fwht_static_mask_pipeline: vk::Pipeline,

    pub c3_gemm_batched_layout: vk::DescriptorSetLayout,
    pub c3_gemm_batched_pipe_layout: vk::PipelineLayout,
    pub c3_gemm_batched_pipeline: vk::Pipeline,

    pub c3_moe_grouped_gate_up_layout: vk::DescriptorSetLayout,
    pub c3_moe_grouped_gate_up_pipe_layout: vk::PipelineLayout,
    pub c3_moe_grouped_gate_up_pipeline: vk::Pipeline,

    pub c3_moe_grouped_down_layout: vk::DescriptorSetLayout,
    pub c3_moe_grouped_down_pipe_layout: vk::PipelineLayout,
    pub c3_moe_grouped_down_pipeline: vk::Pipeline,

    // Optional Mixed-Strata E8-DP4A MoE Pipelines (built only when `cfg.e8_start_layer.is_some()`)
    pub e8_moe_gate_up: Option<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline)>,
    pub e8_moe_down: Option<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline)>,
    pub e8_moe_grouped_gate_up: Option<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline)>,
    pub e8_moe_grouped_down: Option<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline)>,

    pub vec_add_layout: vk::DescriptorSetLayout,
    pub vec_add_pipe_layout: vk::PipelineLayout,
    pub vec_add_pipeline: vk::Pipeline,

    // Pre-bound static Descriptor Sets (0 updates at runtime)
    pub descriptor_pool: vk::DescriptorPool,
    pub ds_rmsnorm_x_to_normed: vk::DescriptorSet,
    pub ds_rmsnorm_fwht_x: vk::DescriptorSet,
    pub ds_qk_norm_q: vk::DescriptorSet,
    pub ds_qk_norm_k: vk::DescriptorSet,
    pub ds_gemv_q: vk::DescriptorSet,
    pub ds_gemv_k: vk::DescriptorSet,
    pub ds_gemv_v: vk::DescriptorSet,
    pub ds_rope_q: vk::DescriptorSet,
    pub ds_rope_k: vk::DescriptorSet,
    pub ds_kv_store: vk::DescriptorSet,
    pub ds_sdpa: vk::DescriptorSet,
    pub ds_sdpa_fwht: vk::DescriptorSet,
    pub ds_sdpa_splitk: vk::DescriptorSet,
    pub ds_sdpa_reduce: vk::DescriptorSet,
    pub ds_sdpa_reduce_fwht: vk::DescriptorSet,
    pub ds_gemv_o: vk::DescriptorSet,
    pub ds_router: vk::DescriptorSet,
    pub ds_moe_gate_up: vk::DescriptorSet,
    pub ds_moe_silu: vk::DescriptorSet,
    pub ds_moe_silu_fwht: vk::DescriptorSet,
    pub ds_moe_down: vk::DescriptorSet,
    pub ds_gemv_lm_head: vk::DescriptorSet,
    pub ds_fwht_normed: vk::DescriptorSet,
    pub ds_fwht_ctx: vk::DescriptorSet,
    pub ds_fwht_act: vk::DescriptorSet,
    pub ds_moe_group_sort: vk::DescriptorSet,
    pub ds_moe_grouped_gate_up: vk::DescriptorSet,
    pub ds_moe_grouped_down: vk::DescriptorSet,
    pub ds_residual_reduce_topk: vk::DescriptorSet,
    pub ds_fwht_static_ctx: vk::DescriptorSet,
    pub ds_vec_add_host_to_x: vk::DescriptorSet,

    // Execution Queue Synchronization (dual cmd/fence for async GPU+Host overlap,
    // plus 4 pre-recorded reusable Full-VRAM decode command buffers: [direct/splitk x unprof/prof])
    pub command_pool: vk::CommandPool,
    pub command_buffer: vk::CommandBuffer,
    pub fence: vk::Fence,
    pub command_buffer_b: vk::CommandBuffer,
    pub fence_b: vk::Fence,
    pub cmd_prerecord: [vk::CommandBuffer; 4],
    prerecord_ready: parking_lot::Mutex<[bool; 4]>,
    prerecord_enabled: bool,

    // Exact byte footprints & opt-in hardware VkQueryPool silicon profiler
    pub dense_weights_bytes: u64,
    pub routers_bytes: u64,
    pub expert_bytes: u64,
    cold_expert_bytes: std::sync::atomic::AtomicU64,
    timestamp_pool: Option<vk::QueryPool>,
    silicon_profiling: std::sync::atomic::AtomicBool,
    silicon_samples: parking_lot::Mutex<Vec<SiliconTokenSample>>,
}

unsafe impl Send for VramFullModelPipeline {}
unsafe impl Sync for VramFullModelPipeline {}

impl VramFullModelPipeline {
    /// Uploads a byte slice into a pure `DEVICE_LOCAL` buffer using a 16 MiB staging chunk transfer.
    fn upload_device_local_bytes(
        device: &Arc<GpuDeviceContext>,
        cmd_pool: vk::CommandPool,
        cmd_buf: vk::CommandBuffer,
        fence: vk::Fence,
        data: &[u8],
    ) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
        let total_size = data.len().max(64) as u64;
        let is_uma_igpu = device.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
        let (dst_buf, dst_mem, mapped_opt) = device
            .allocate_device_local_buffer(total_size, is_uma_igpu && device.supports_rebar)?;

        if data.is_empty() {
            return Ok((dst_buf, dst_mem));
        }

        if let Some(dst_ptr) = mapped_opt {
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), dst_ptr, data.len());
                device.device.unmap_memory(dst_mem);
            }
            return Ok((dst_buf, dst_mem));
        }

        let staging_cap = (16 * 1024 * 1024usize).min(data.len());
        let mut stg =
            OwnedVkBuffer::new_host_visible_staging(Arc::clone(device), staging_cap as u64)?;
        let stg_buf = stg.buffer;

        let mut offset = 0usize;
        while offset < data.len() {
            let chunk_len = (data.len() - offset).min(staging_cap);
            {
                let dst_slice = stg
                    .as_mapped_slice_mut()
                    .ok_or_else(|| "Failed to map staging buffer".to_string())?;
                dst_slice[..chunk_len].copy_from_slice(&data[offset..offset + chunk_len]);
            }
            unsafe {
                device
                    .device
                    .reset_command_buffer(cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| format!("reset_command_buffer: {}", e))?;

                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                device
                    .device
                    .begin_command_buffer(cmd_buf, &begin)
                    .map_err(|e| format!("begin_command_buffer: {}", e))?;

                let region = vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(offset as u64)
                    .size(chunk_len as u64);
                device
                    .device
                    .cmd_copy_buffer(cmd_buf, stg_buf, dst_buf, &[region]);

                device
                    .device
                    .end_command_buffer(cmd_buf)
                    .map_err(|e| format!("end_command_buffer: {}", e))?;

                device.submit_and_wait(cmd_buf, fence, u64::MAX)?;
            }
            offset += chunk_len;
        }

        let _ = cmd_pool;
        drop(stg);

        Ok((dst_buf, dst_mem))
    }

    fn build_pipeline(
        device: &Arc<GpuDeviceContext>,
        bindings: &[vk::DescriptorSetLayoutBinding],
        pc_size: usize,
        spv_bytes: &[u8],
        req: crate::tiering::vram_ash::SubgroupRequirement,
        debug_name: &str,
    ) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline), String> {
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
        let desc_layout = unsafe {
            device
                .device
                .create_descriptor_set_layout(&layout_info, None)
                .map_err(|e| format!("create_descriptor_set_layout '{}': {}", debug_name, e))?
        };

        let pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(pc_size as u32);
        let pipe_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&desc_layout))
            .push_constant_ranges(std::slice::from_ref(&pc_range));
        let pipe_layout = unsafe {
            device
                .device
                .create_pipeline_layout(&pipe_layout_info, None)
                .map_err(|e| format!("create_pipeline_layout '{}': {}", debug_name, e))?
        };

        let pipeline = device.create_compute_pipeline_with_contract(
            spv_bytes,
            pipe_layout,
            None,
            req,
            debug_name,
        )?;

        Ok((desc_layout, pipe_layout, pipeline))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create(
        device: Arc<GpuDeviceContext>,
        mut cfg: FullModelGpuConfig,
        arena_buf: vk::Buffer,
        dense_weights_blob: &[u8],
        norms_blob: &[f32],
        routers_blob: &[f32],
        slot_u32_offsets: &[u32],
        layer_offsets: Vec<LayerDenseOffsets>,
        lm_head_offset_u32: u32,
        output_norm_offset_f32: u32,
    ) -> Result<Self, String> {
        if cfg.kv_cache_mode != KvCacheMode::Fp16
            && ((cfg.head_dim != 64 && cfg.head_dim != 128)
                || !(cfg.n_kv_heads * cfg.head_dim).is_multiple_of(64))
        {
            eprintln!(
                "[KV-CACHE WARN] Mode {:?} requires head_dim in {{64,128}} and kv_dim % 64 == 0 (got head_dim={}, kv_dim={}); falling back to FP16",
                cfg.kv_cache_mode,
                cfg.head_dim,
                cfg.n_kv_heads * cfg.head_dim
            );
            cfg.kv_cache_mode = KvCacheMode::Fp16;
        }
        // 1. Command Pool, Buffer, Fence
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(device.compute_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe {
            device
                .device
                .create_command_pool(&pool_info, None)
                .map_err(|e| format!("create_command_pool: {}", e))?
        };
        let cmd_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(6);
        let cmd_bufs = unsafe {
            device
                .device
                .allocate_command_buffers(&cmd_alloc)
                .map_err(|e| format!("allocate_command_buffers: {}", e))?
        };
        let command_buffer = cmd_bufs[0];
        let command_buffer_b = cmd_bufs[1];
        let cmd_prerecord = [cmd_bufs[2], cmd_bufs[3], cmd_bufs[4], cmd_bufs[5]];
        let fence = unsafe {
            device
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("create_fence: {}", e))?
        };
        let fence_b = unsafe {
            device
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("create_fence_b: {}", e))?
        };
        let timestamp_pool =
            device.create_timestamp_query_pool((4 + cfg.n_layers * 2).max(16) as u32);
        let dense_weights_bytes = dense_weights_blob.len() as u64;
        let routers_bytes = (routers_blob.len() as u64) * 4;
        let down_bytes: u64 = match cfg.layer_quant_type {
            6 => (cfg.d_model as u64) * (cfg.n_ff_exp.div_ceil(128) as u64) * 64,
            7 => (cfg.d_model as u64) * (cfg.n_ff_exp.div_ceil(128) as u64) * 52,
            9 => (cfg.d_model as u64) * (cfg.n_ff_exp.div_ceil(128) as u64) * 68,
            _ => (cfg.d_model as u64) * (cfg.n_ff_exp.div_ceil(64) as u64) * 36,
        };
        let expert_bytes =
            (cfg.gate_u32_len as u64) * 4 + (cfg.up_u32_len as u64) * 4 + down_bytes;

        // 2. Upload Immutable Weight Buffers to pure DEVICE_LOCAL GDDR6
        let (dense_weights_buf, dense_weights_mem) = Self::upload_device_local_bytes(
            &device,
            command_pool,
            command_buffer,
            fence,
            dense_weights_blob,
        )?;
        let (norms_buf, norms_mem) = Self::upload_device_local_bytes(
            &device,
            command_pool,
            command_buffer,
            fence,
            bytemuck::cast_slice(norms_blob),
        )?;
        let (routers_buf, routers_mem) = Self::upload_device_local_bytes(
            &device,
            command_pool,
            command_buffer,
            fence,
            bytemuck::cast_slice(routers_blob),
        )?;
        let (slot_table_buf, slot_table_mem) = Self::upload_device_local_bytes(
            &device,
            command_pool,
            command_buffer,
            fence,
            bytemuck::cast_slice(slot_u32_offsets),
        )?;

        // 3. Allocate Persistent Compressed KV-Cache in pure DEVICE_LOCAL GDDR6
        //    (FP16: 2.00 B/elem | Q8_0: 1.0625 B/elem | TurboQuant64-FWHT: 0.5625 B/elem)
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let resolved_kv_mode = cfg.kv_cache_mode.resolve_for_shape(cfg.head_dim, kv_dim);
        let mut cfg = cfg;
        cfg.kv_cache_mode = resolved_kv_mode;
        let kv_row_bytes = cfg.kv_cache_mode.row_bytes(kv_dim);
        let kv_total_bytes = (cfg.n_layers * 2 * cfg.max_seq_len * kv_row_bytes) as u64;
        let (kv_buffer, kv_memory, _) =
            device.allocate_device_local_buffer(kv_total_bytes, false)?;

        // 4. Allocate Intermediate Activation Buffers in pure DEVICE_LOCAL GDDR6
        // Sized for MAX_PREFILL_BATCH tokens so both B=1 decode and B>1 batched prefill
        // run inside the same static descriptor sets with zero re-allocation.
        let batch_cap = MAX_PREFILL_BATCH as u64;
        let d_bytes = (cfg.d_model * 4) as u64 * batch_cap;
        let d_rot_bytes = (cfg.d_model.div_ceil(128) * 128 * 4) as u64 * batch_cap;
        let q_bytes = (q_dim * 4) as u64 * batch_cap;
        let q_rot_bytes = (q_dim.div_ceil(128) * 128 * 4) as u64 * batch_cap;
        let kv_vec_bytes = (kv_dim * 4) as u64 * batch_cap;
        let moe_inter_bytes = (cfg.top_k * cfg.n_ff_exp * 4) as u64 * batch_cap;
        let moe_inter_rot_bytes =
            (cfg.top_k * (cfg.n_ff_exp.div_ceil(128) * 128) * 4) as u64 * batch_cap;
        let active_exp_bytes = (cfg.top_k * 16) as u64 * batch_cap; // uvec4 per active expert

        let (normed_buf, normed_mem, _) = device.allocate_device_local_buffer(d_bytes, false)?;
        let (normed_rot_buf, normed_rot_mem, _) =
            device.allocate_device_local_buffer(d_rot_bytes, false)?;
        let (q_buf, q_mem, _) = device.allocate_device_local_buffer(q_bytes, false)?;
        let (k_buf, k_mem, _) = device.allocate_device_local_buffer(kv_vec_bytes, false)?;
        let (v_buf, v_mem, _) = device.allocate_device_local_buffer(kv_vec_bytes, false)?;
        let (ctx_buf, ctx_mem, _) = device.allocate_device_local_buffer(q_bytes, false)?;
        let (ctx_rot_buf, ctx_rot_mem, _) =
            device.allocate_device_local_buffer(q_rot_bytes, false)?;
        let (gate_buf, gate_mem, _) =
            device.allocate_device_local_buffer(moe_inter_bytes, false)?;
        let (up_buf, up_mem, _) = device.allocate_device_local_buffer(moe_inter_bytes, false)?;
        let (act_buf, act_mem, _) = device.allocate_device_local_buffer(moe_inter_bytes, false)?;
        let (act_rot_buf, act_rot_mem, _) =
            device.allocate_device_local_buffer(moe_inter_rot_bytes, false)?;
        let (active_experts_buf, active_experts_mem, _) =
            device.allocate_device_local_buffer(active_exp_bytes, false)?;
        let sdpa_splitk_bytes =
            (cfg.n_heads * MAX_SDPA_SPLITS * (cfg.head_dim.div_ceil(4) + 1) * 16).max(256) as u64;
        let sdpa_splitk_buf =
            OwnedVkBuffer::new_device_local(Arc::clone(&device), sdpa_splitk_bytes, false)?;
        let moe_down_out_bytes = ((cfg.top_k * cfg.d_model * 4) as u64 * batch_cap).max(64);
        let moe_down_out_buf =
            OwnedVkBuffer::new_device_local(Arc::clone(&device), moe_down_out_bytes, false)?;
        let max_pairs = (MAX_PREFILL_BATCH * cfg.top_k).max(16);
        let moe_group_pairs_bytes = ((max_pairs * 4).max(64)) as u64;
        let moe_group_pairs_buf =
            OwnedVkBuffer::new_device_local(Arc::clone(&device), moe_group_pairs_bytes, false)?;
        let max_tiles_cap = (max_pairs / 8 + cfg.n_experts).min(max_pairs).max(1);
        let moe_group_tiles_bytes = ((max_tiles_cap * 16).max(64)) as u64;
        let moe_group_tiles_buf =
            OwnedVkBuffer::new_device_local(Arc::clone(&device), moe_group_tiles_bytes, false)?;
        let moe_group_meta_buf = OwnedVkBuffer::new_device_local(Arc::clone(&device), 64, false)?;

        // Precompute concatenated static Rademacher sign bitmask [mask_d, mask_q, mask_ff]
        // for zero-PRNG fused FWHT kernels (eliminating 64-bit jump-ahead LCG overhead).
        let d_padded = cfg.d_model.div_ceil(128) * 128;
        let q_padded = q_dim.div_ceil(128) * 128;
        let ff_padded = cfg.n_ff_exp.div_ceil(128) * 128;
        let mask_d = build_rademacher_sign_mask(d_padded, cfg.versor_seed);
        let mask_q = build_rademacher_sign_mask(q_padded, cfg.versor_seed);
        let mask_ff = build_rademacher_sign_mask(ff_padded, cfg.versor_seed);
        let rademacher_mask_d_off = 0u32;
        let rademacher_mask_q_off = mask_d.len() as u32;
        let rademacher_mask_ff_off = (mask_d.len() + mask_q.len()) as u32;
        let mut rademacher_blob = Vec::with_capacity(mask_d.len() + mask_q.len() + mask_ff.len());
        rademacher_blob.extend_from_slice(&mask_d);
        rademacher_blob.extend_from_slice(&mask_q);
        rademacher_blob.extend_from_slice(&mask_ff);
        let (rademacher_mask_buf, rademacher_mask_mem) = Self::upload_device_local_bytes(
            &device,
            command_pool,
            command_buffer,
            fence,
            bytemuck::cast_slice(&rademacher_blob),
        )?;

        let needs_uvec4_align = cfg.layer_quant_type == 6;
        let c3_dense_aligned = !needs_uvec4_align
            || layer_offsets.iter().all(|lo| {
                ((lo.wq_offset_u32 | lo.wk_offset_u32 | lo.wv_offset_u32 | lo.wo_offset_u32) & 3)
                    == 0
            });
        let c3_moe_aligned = !needs_uvec4_align
            || (((cfg.gate_u32_len | cfg.up_u32_len) & 3) == 0
                && slot_u32_offsets
                    .iter()
                    .all(|&o| o == SLOT_OFFLOAD_SENTINEL || (o & 3) == 0));

        let mut layer_has_offload = vec![false; cfg.n_layers];
        if cfg.n_experts > 0 {
            for (l, flag) in layer_has_offload.iter_mut().enumerate() {
                let start = l * cfg.n_experts;
                let end = (start + cfg.n_experts).min(slot_u32_offsets.len());
                if start < end {
                    *flag = slot_u32_offsets[start..end].contains(&SLOT_OFFLOAD_SENTINEL);
                }
            }
        }
        let has_offloaded_experts = layer_has_offload.iter().any(|&f| f);

        // 5. Allocate Host-Mapped Boundary Buffers (x_buf in ReBAR, logits_buf & trace_ids_buf in HOST_CACHED RAM for fast GPU->Host DMA push)
        let logits_bytes = (cfg.vocab_size * 4) as u64;
        let trace_bytes = (cfg.n_layers * cfg.top_k * 4) as u64;

        let (x_buf, x_mem, x_ptr_opt) = device.allocate_device_local_buffer(d_bytes, true)?;
        let x_ptr = x_ptr_opt.ok_or_else(|| "Failed to map x_buf".to_string())?;

        let (logits_buf, logits_mem, logits_ptr_opt) =
            device.allocate_host_visible_staging_buffer(logits_bytes)?;
        let logits_ptr = logits_ptr_opt.ok_or_else(|| "Failed to map logits_buf".to_string())?;

        let (trace_ids_buf, trace_ids_mem, trace_ptr_opt) =
            device.allocate_host_visible_staging_buffer(trace_bytes)?;
        let trace_ids_ptr =
            trace_ptr_opt.ok_or_else(|| "Failed to map trace_ids_buf".to_string())?;

        let host_normed_buf =
            OwnedVkBuffer::new_host_visible_staging(Arc::clone(&device), d_rot_bytes.max(64))?;
        let host_active_exp_buf =
            OwnedVkBuffer::new_host_visible_staging(Arc::clone(&device), active_exp_bytes.max(64))?;
        let host_moe_add_buf =
            OwnedVkBuffer::new_host_visible_staging(Arc::clone(&device), d_bytes.max(64))?;
        let pos_buf = OwnedVkBuffer::new_host_visible_staging(Arc::clone(&device), 64)?;

        // 6. Build All Compute Pipelines (selecting KV-Cache FP16 / Q8_0 / TurboQuant64 shaders)
        let (kv_store_spv, sdpa_spv, sdpa_splitk_spv) = match cfg.kv_cache_mode {
            KvCacheMode::Fp16 => (
                KV_CACHE_STORE_F16_SPV,
                ATTENTION_SDPA_F16_SPV,
                ATTENTION_SDPA_SPLITK_F16_SPV,
            ),
            KvCacheMode::Q8 => (
                KV_CACHE_STORE_Q8_SPV,
                ATTENTION_SDPA_Q8_SPV,
                ATTENTION_SDPA_SPLITK_Q8_SPV,
            ),
            KvCacheMode::TurboQuant => (
                KV_CACHE_STORE_TURBOQUANT_SPV,
                ATTENTION_SDPA_TURBOQUANT_SPV,
                ATTENTION_SDPA_SPLITK_TURBOQUANT_SPV,
            ),
        };
        let sb = |binding: u32| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };

        let sg_wave = crate::tiering::vram_ash::SubgroupRequirement::Wave32Or64;
        let sg_any = crate::tiering::vram_ash::SubgroupRequirement::Any;
        let kv_store_req = match cfg.kv_cache_mode {
            KvCacheMode::TurboQuant => sg_wave,
            KvCacheMode::Fp16 | KvCacheMode::Q8 => sg_any,
        };

        let (rmsnorm_layout, rmsnorm_pipe_layout, rmsnorm_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2)],
            std::mem::size_of::<RmsNormPushConstants>(),
            RMSNORM_SPV,
            sg_wave,
            "rmsnorm",
        )?;
        let (qk_norm_layout, qk_norm_pipe_layout, qk_norm_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1)],
            std::mem::size_of::<QkNormPushConstants>(),
            QK_NORM_SPV,
            sg_wave,
            "qk_norm",
        )?;
        let (rope_layout, rope_pipe_layout, rope_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1)],
            std::mem::size_of::<RopePushConstants>(),
            ROPE_DYN_SPV,
            sg_any,
            "rope_dyn",
        )?;
        let (kv_store_layout, kv_store_pipe_layout, kv_store_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2), sb(3)],
            std::mem::size_of::<KvCacheStorePushConstants>(),
            kv_store_spv,
            kv_store_req,
            "kv_cache_store",
        )?;
        let (sdpa_layout, sdpa_pipe_layout, sdpa_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2), sb(3)],
            std::mem::size_of::<AttentionSdpaPushConstants>(),
            sdpa_spv,
            sg_wave,
            "attention_sdpa",
        )?;
        let (sdpa_splitk_layout, sdpa_splitk_pipe_layout, sdpa_splitk_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2), sb(3)],
                std::mem::size_of::<AttentionSdpaPushConstants>(),
                sdpa_splitk_spv,
                sg_wave,
                "attention_sdpa_splitk",
            )?;
        let (sdpa_reduce_layout, sdpa_reduce_pipe_layout, sdpa_reduce_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1)],
                std::mem::size_of::<AttentionSdpaPushConstants>(),
                ATTENTION_SDPA_REDUCE_F16_SPV,
                sg_any,
                "attention_sdpa_reduce_f16",
            )?;
        let (gemv_layout, gemv_pipe_layout, gemv_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2)],
            std::mem::size_of::<TriAttractorPushConstants>(),
            ASYM64_GEMV_MULTIROW_SPV,
            sg_wave,
            "asym64_gemv_multirow",
        )?;
        let (gemm_batched_layout, gemm_batched_pipe_layout, gemm_batched_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2)],
                std::mem::size_of::<TriAttractorPushConstants>(),
                ASYM64_GEMM_BATCHED_SPV,
                sg_wave,
                "asym64_gemm_batched",
            )?;
        let (router_layout, router_pipe_layout, router_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2), sb(3), sb(4)],
            std::mem::size_of::<MoeRouterTopkPushConstants>(),
            MOE_ROUTER_TOPK_SPV,
            sg_wave,
            "moe_router_topk",
        )?;
        let (moe_gate_up_layout, moe_gate_up_pipe_layout, moe_gate_up_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2), sb(3), sb(4)],
                std::mem::size_of::<MoeBatchedPushConstants>(),
                MOE_GATE_UP_BATCHED_SPV,
                sg_wave,
                "moe_gate_up_batched",
            )?;
        let (silu_layout, silu_pipe_layout, silu_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2)],
            std::mem::size_of::<SiluMulPushConstants>(),
            SILU_MUL_SPV,
            sg_any,
            "silu_mul",
        )?;
        let (moe_down_layout, moe_down_pipe_layout, moe_down_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2), sb(3)],
            std::mem::size_of::<MoeBatchedPushConstants>(),
            MOE_DOWN_BATCHED_SPV,
            sg_wave,
            "moe_down_batched",
        )?;
        let (fwht_layout, fwht_pipe_layout, fwht_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1)],
            std::mem::size_of::<DyadicFwhtPushConstants>(),
            DYADIC_FWHT_SPV,
            sg_any,
            "dyadic_fwht",
        )?;
        let (rmsnorm_fwht_layout, rmsnorm_fwht_pipe_layout, rmsnorm_fwht_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2), sb(3), sb(4)],
                std::mem::size_of::<RmsNormFwhtPushConstants>(),
                RMSNORM_FWHT_SPV,
                sg_wave,
                "rmsnorm_fwht",
            )?;
        let (silu_fwht_layout, silu_fwht_pipe_layout, silu_fwht_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2), sb(3)],
            std::mem::size_of::<SiluMulFwhtPushConstants>(),
            SILU_MUL_FWHT_SPV,
            sg_wave,
            "silu_mul_fwht",
        )?;
        let (sdpa_fwht_layout, sdpa_fwht_pipe_layout, sdpa_fwht_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2), sb(3), sb(4)],
            std::mem::size_of::<AttentionSdpaFwhtPushConstants>(),
            ATTENTION_SDPA_FWHT_F16_SPV,
            sg_wave,
            "attention_sdpa_fwht_f16",
        )?;
        let (sdpa_reduce_fwht_layout, sdpa_reduce_fwht_pipe_layout, sdpa_reduce_fwht_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2)],
                std::mem::size_of::<AttentionSdpaReduceFwhtPushConstants>(),
                ATTENTION_SDPA_REDUCE_FWHT_F16_SPV,
                sg_wave,
                "attention_sdpa_reduce_fwht_f16",
            )?;
        let use_dp4a = device.supports_integer_dot_product;
        let (
            sel_c3_gemv_spv,
            sel_c3_moe_gu_spv,
            sel_c3_moe_down_spv,
            sel_c3_gemm_spv,
            sel_c3_grp_gu_spv,
            sel_c3_grp_down_spv,
        ) = match cfg.layer_quant_type {
            7 => (
                CLIFFORD3_G64_GEMV_MULTIROW_SPV,
                CLIFFORD3_G64_MOE_GATE_UP_BATCHED_SPV,
                CLIFFORD3_G64_MOE_DOWN_BATCHED_SPV,
                CLIFFORD3_G64_GEMM_BATCHED_SPV,
                CLIFFORD3_G64_MOE_GROUPED_GATE_UP_GEMM_SPV,
                CLIFFORD3_G64_MOE_GROUPED_DOWN_GEMM_SPV,
            ),
            9 if use_dp4a => (
                CLIFFORD4_DP4A_GEMV_MULTIROW_SPV,
                CLIFFORD4_DP4A_MOE_GATE_UP_BATCHED_SPV,
                CLIFFORD4_DP4A_MOE_DOWN_BATCHED_SPV,
                CLIFFORD4_DP4A_GEMM_BATCHED_SPV,
                CLIFFORD4_DP4A_MOE_GROUPED_GATE_UP_GEMM_SPV,
                CLIFFORD4_DP4A_MOE_GROUPED_DOWN_GEMM_SPV,
            ),
            9 => (
                CLIFFORD4_FP32_GEMV_MULTIROW_SPV,
                CLIFFORD4_FP32_MOE_GATE_UP_BATCHED_SPV,
                CLIFFORD4_FP32_MOE_DOWN_BATCHED_SPV,
                CLIFFORD4_FP32_GEMM_BATCHED_SPV,
                CLIFFORD4_FP32_MOE_GROUPED_GATE_UP_GEMM_SPV,
                CLIFFORD4_FP32_MOE_GROUPED_DOWN_GEMM_SPV,
            ),
            _ => (
                CLIFFORD3_GEMV_MULTIROW_SPV,
                CLIFFORD3_MOE_GATE_UP_BATCHED_SPV,
                CLIFFORD3_MOE_DOWN_BATCHED_SPV,
                CLIFFORD3_GEMM_BATCHED_SPV,
                CLIFFORD3_MOE_GROUPED_GATE_UP_GEMM_SPV,
                CLIFFORD3_MOE_GROUPED_DOWN_GEMM_SPV,
            ),
        };
        let (c3_gemv_layout, c3_gemv_pipe_layout, c3_gemv_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2)],
            std::mem::size_of::<TriAttractorPushConstants>(),
            sel_c3_gemv_spv,
            sg_wave,
            "primary_gemv_multirow",
        )?;
        let (c3_moe_gate_up_layout, c3_moe_gate_up_pipe_layout, c3_moe_gate_up_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2), sb(3), sb(4)],
                std::mem::size_of::<MoeBatchedPushConstants>(),
                sel_c3_moe_gu_spv,
                sg_wave,
                "primary_moe_gate_up_batched",
            )?;
        let (c3_moe_down_layout, c3_moe_down_pipe_layout, c3_moe_down_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2), sb(3)],
                std::mem::size_of::<MoeBatchedPushConstants>(),
                sel_c3_moe_down_spv,
                sg_wave,
                "primary_moe_down_batched",
            )?;
        let (moe_group_sort_layout, moe_group_sort_pipe_layout, moe_group_sort_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2), sb(3), sb(4)],
                std::mem::size_of::<MoeGroupSortPushConstants>(),
                MOE_GROUP_SORT_SPV,
                sg_any,
                "moe_group_sort",
            )?;
        let (
            moe_grouped_gate_up_layout,
            moe_grouped_gate_up_pipe_layout,
            moe_grouped_gate_up_pipeline,
        ) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2), sb(3), sb(4), sb(5), sb(6)],
            std::mem::size_of::<MoeBatchedPushConstants>(),
            MOE_GROUPED_GATE_UP_GEMM_SPV,
            sg_wave,
            "moe_grouped_gate_up_gemm",
        )?;
        let (moe_grouped_down_layout, moe_grouped_down_pipe_layout, moe_grouped_down_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2), sb(3), sb(4), sb(5), sb(6)],
                std::mem::size_of::<MoeBatchedPushConstants>(),
                MOE_GROUPED_DOWN_GEMM_SPV,
                sg_wave,
                "moe_grouped_down_gemm",
            )?;
        let (
            residual_reduce_topk_layout,
            residual_reduce_topk_pipe_layout,
            residual_reduce_topk_pipeline,
        ) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1)],
            std::mem::size_of::<ResidualReduceTopkPushConstants>(),
            RESIDUAL_REDUCE_TOPK_SPV,
            sg_any,
            "residual_reduce_topk",
        )?;
        let sel_sdpa_prefill_spv = match cfg.kv_cache_mode {
            KvCacheMode::Fp16 => ATTENTION_PREFILL_F16_SPV,
            KvCacheMode::Q8 => ATTENTION_PREFILL_Q8_SPV,
            KvCacheMode::TurboQuant => ATTENTION_PREFILL_TURBOQUANT_SPV,
        };
        let (sdpa_prefill_layout, sdpa_prefill_pipe_layout, sdpa_prefill_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2), sb(3)],
                std::mem::size_of::<AttentionSdpaPushConstants>(),
                sel_sdpa_prefill_spv,
                sg_wave,
                "attention_prefill",
            )?;
        let (fwht_static_mask_layout, fwht_static_mask_pipe_layout, fwht_static_mask_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2)],
                std::mem::size_of::<SiluMulFwhtPushConstants>(),
                FWHT_STATIC_MASK_SPV,
                sg_wave,
                "fwht_static_mask",
            )?;
        let (c3_gemm_batched_layout, c3_gemm_batched_pipe_layout, c3_gemm_batched_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2)],
                std::mem::size_of::<TriAttractorPushConstants>(),
                sel_c3_gemm_spv,
                sg_wave,
                "primary_gemm_batched",
            )?;
        let (
            c3_moe_grouped_gate_up_layout,
            c3_moe_grouped_gate_up_pipe_layout,
            c3_moe_grouped_gate_up_pipeline,
        ) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2), sb(3), sb(4), sb(5), sb(6)],
            std::mem::size_of::<MoeBatchedPushConstants>(),
            sel_c3_grp_gu_spv,
            sg_wave,
            "primary_moe_grouped_gate_up_gemm",
        )?;
        let (
            c3_moe_grouped_down_layout,
            c3_moe_grouped_down_pipe_layout,
            c3_moe_grouped_down_pipeline,
        ) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2), sb(3), sb(4), sb(5), sb(6)],
            std::mem::size_of::<MoeBatchedPushConstants>(),
            sel_c3_grp_down_spv,
            sg_wave,
            "primary_moe_grouped_down_gemm",
        )?;
        let (vec_add_layout, vec_add_pipe_layout, vec_add_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1)],
            std::mem::size_of::<VecAddPushConstants>(),
            VEC_ADD_SPV,
            sg_any,
            "vec_add",
        )?;
        let (e8_moe_gate_up, e8_moe_down, e8_moe_grouped_gate_up, e8_moe_grouped_down) =
            if cfg.e8_start_layer.is_some() {
                let (e8_gu_spv, e8_dn_spv, e8_ggu_spv, e8_gdn_spv) = if use_dp4a {
                    (
                        E8_DP4A_MOE_GATE_UP_BATCHED_SPV,
                        E8_DP4A_MOE_DOWN_BATCHED_SPV,
                        E8_DP4A_MOE_GROUPED_GATE_UP_GEMM_SPV,
                        E8_DP4A_MOE_GROUPED_DOWN_GEMM_SPV,
                    )
                } else {
                    (
                        E8_FP32_MOE_GATE_UP_BATCHED_SPV,
                        E8_FP32_MOE_DOWN_BATCHED_SPV,
                        E8_FP32_MOE_GROUPED_GATE_UP_GEMM_SPV,
                        E8_FP32_MOE_GROUPED_DOWN_GEMM_SPV,
                    )
                };
                (
                    Some(Self::build_pipeline(
                        &device,
                        &[sb(0), sb(1), sb(2), sb(3), sb(4)],
                        std::mem::size_of::<MoeBatchedPushConstants>(),
                        e8_gu_spv,
                        sg_wave,
                        "e8_moe_gate_up_batched",
                    )?),
                    Some(Self::build_pipeline(
                        &device,
                        &[sb(0), sb(1), sb(2), sb(3)],
                        std::mem::size_of::<MoeBatchedPushConstants>(),
                        e8_dn_spv,
                        sg_wave,
                        "e8_moe_down_batched",
                    )?),
                    Some(Self::build_pipeline(
                        &device,
                        &[sb(0), sb(1), sb(2), sb(3), sb(4), sb(5), sb(6)],
                        std::mem::size_of::<MoeBatchedPushConstants>(),
                        e8_ggu_spv,
                        sg_wave,
                        "e8_moe_grouped_gate_up_gemm",
                    )?),
                    Some(Self::build_pipeline(
                        &device,
                        &[sb(0), sb(1), sb(2), sb(3), sb(4), sb(5), sb(6)],
                        std::mem::size_of::<MoeBatchedPushConstants>(),
                        e8_gdn_spv,
                        sg_wave,
                        "e8_moe_grouped_down_gemm",
                    )?),
                )
            } else {
                (None, None, None, None)
            };

        // 7. Allocate and Permanently Bind All Descriptor Sets
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(168)];
        let dpool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(48)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe {
            device
                .device
                .create_descriptor_pool(&dpool_info, None)
                .map_err(|e| format!("create_descriptor_pool: {}", e))?
        };

        let layouts = [
            rmsnorm_layout,              // 0: ds_rmsnorm_x_to_normed
            qk_norm_layout,              // 1: ds_qk_norm_q
            qk_norm_layout,              // 2: ds_qk_norm_k
            gemv_layout,                 // 3: ds_gemv_q
            gemv_layout,                 // 4: ds_gemv_k
            gemv_layout,                 // 5: ds_gemv_v
            rope_layout,                 // 6: ds_rope_q
            rope_layout,                 // 7: ds_rope_k
            kv_store_layout,             // 8: ds_kv_store
            sdpa_layout,                 // 9: ds_sdpa
            gemv_layout,                 // 10: ds_gemv_o
            router_layout,               // 11: ds_router
            moe_gate_up_layout,          // 12: ds_moe_gate_up
            silu_layout,                 // 13: ds_moe_silu
            moe_down_layout,             // 14: ds_moe_down
            gemv_layout,                 // 15: ds_gemv_lm_head
            fwht_layout,                 // 16: ds_fwht_normed
            fwht_layout,                 // 17: ds_fwht_ctx
            fwht_layout,                 // 18: ds_fwht_act
            sdpa_splitk_layout,          // 19: ds_sdpa_splitk
            sdpa_reduce_layout,          // 20: ds_sdpa_reduce
            rmsnorm_fwht_layout,         // 21: ds_rmsnorm_fwht_x
            sdpa_fwht_layout,            // 22: ds_sdpa_fwht
            sdpa_reduce_fwht_layout,     // 23: ds_sdpa_reduce_fwht
            silu_fwht_layout,            // 24: ds_moe_silu_fwht
            moe_group_sort_layout,       // 25: ds_moe_group_sort
            moe_grouped_gate_up_layout,  // 26: ds_moe_grouped_gate_up
            moe_grouped_down_layout,     // 27: ds_moe_grouped_down
            residual_reduce_topk_layout, // 28: ds_residual_reduce_topk
            fwht_static_mask_layout,     // 29: ds_fwht_static_ctx
            vec_add_layout,              // 30: ds_vec_add_host_to_x
        ];
        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&layouts);
        let sets = unsafe {
            device
                .device
                .allocate_descriptor_sets(&ds_alloc)
                .map_err(|e| format!("allocate_descriptor_sets: {}", e))?
        };

        let ds_rmsnorm_x_to_normed = sets[0];
        let ds_qk_norm_q = sets[1];
        let ds_qk_norm_k = sets[2];
        let ds_gemv_q = sets[3];
        let ds_gemv_k = sets[4];
        let ds_gemv_v = sets[5];
        let ds_rope_q = sets[6];
        let ds_rope_k = sets[7];
        let ds_kv_store = sets[8];
        let ds_sdpa = sets[9];
        let ds_gemv_o = sets[10];
        let ds_router = sets[11];
        let ds_moe_gate_up = sets[12];
        let ds_moe_silu = sets[13];
        let ds_moe_down = sets[14];
        let ds_gemv_lm_head = sets[15];
        let ds_fwht_normed = sets[16];
        let ds_fwht_ctx = sets[17];
        let ds_fwht_act = sets[18];
        let ds_sdpa_splitk = sets[19];
        let ds_sdpa_reduce = sets[20];
        let ds_rmsnorm_fwht_x = sets[21];
        let ds_sdpa_fwht = sets[22];
        let ds_sdpa_reduce_fwht = sets[23];
        let ds_moe_silu_fwht = sets[24];
        let ds_moe_group_sort = sets[25];
        let ds_moe_grouped_gate_up = sets[26];
        let ds_moe_grouped_down = sets[27];
        let ds_residual_reduce_topk = sets[28];
        let ds_fwht_static_ctx = sets[29];
        let ds_vec_add_host_to_x = sets[30];

        let bind_set = |dst_set: vk::DescriptorSet, bufs: &[vk::Buffer]| {
            let infos: Vec<vk::DescriptorBufferInfo> = bufs
                .iter()
                .map(|&b| {
                    vk::DescriptorBufferInfo::default()
                        .buffer(b)
                        .offset(0)
                        .range(vk::WHOLE_SIZE)
                })
                .collect();
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(dst_set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(info))
                })
                .collect();
            unsafe {
                device.device.update_descriptor_sets(&writes, &[]);
            }
        };

        let gemv_in_normed = if cfg.is_clifford3 {
            normed_rot_buf
        } else {
            normed_buf
        };
        let gemv_in_ctx = if cfg.is_clifford3 {
            ctx_rot_buf
        } else {
            ctx_buf
        };
        let moe_in_act = if cfg.is_clifford3 {
            act_rot_buf
        } else {
            act_buf
        };
        let lm_in_normed = if matches!(cfg.lm_head_quant_type, 6 | 7 | 9) {
            normed_rot_buf
        } else {
            normed_buf
        };

        bind_set(ds_rmsnorm_x_to_normed, &[x_buf, norms_buf, normed_buf]);
        bind_set(ds_qk_norm_q, &[q_buf, norms_buf]);
        bind_set(ds_qk_norm_k, &[k_buf, norms_buf]);
        bind_set(ds_gemv_q, &[dense_weights_buf, gemv_in_normed, q_buf]);
        bind_set(ds_gemv_k, &[dense_weights_buf, gemv_in_normed, k_buf]);
        bind_set(ds_gemv_v, &[dense_weights_buf, gemv_in_normed, v_buf]);
        bind_set(ds_rope_q, &[q_buf, pos_buf.buffer]);
        bind_set(ds_rope_k, &[k_buf, pos_buf.buffer]);
        bind_set(ds_kv_store, &[k_buf, v_buf, kv_buffer, pos_buf.buffer]);
        bind_set(ds_sdpa, &[q_buf, kv_buffer, ctx_buf, pos_buf.buffer]);
        bind_set(
            ds_sdpa_splitk,
            &[q_buf, kv_buffer, sdpa_splitk_buf.buffer, pos_buf.buffer],
        );
        bind_set(ds_sdpa_reduce, &[sdpa_splitk_buf.buffer, ctx_buf]);
        bind_set(ds_gemv_o, &[dense_weights_buf, gemv_in_ctx, x_buf]);
        bind_set(
            ds_router,
            &[
                routers_buf,
                normed_buf,
                slot_table_buf,
                active_experts_buf,
                trace_ids_buf,
            ],
        );
        bind_set(
            ds_moe_gate_up,
            &[
                arena_buf,
                gemv_in_normed,
                active_experts_buf,
                gate_buf,
                up_buf,
            ],
        );
        bind_set(ds_moe_silu, &[gate_buf, up_buf, act_buf]);
        bind_set(
            ds_moe_down,
            &[arena_buf, moe_in_act, active_experts_buf, x_buf],
        );
        bind_set(
            ds_gemv_lm_head,
            &[dense_weights_buf, lm_in_normed, logits_buf],
        );
        bind_set(ds_fwht_normed, &[normed_buf, normed_rot_buf]);
        bind_set(ds_fwht_ctx, &[ctx_buf, ctx_rot_buf]);
        bind_set(ds_fwht_act, &[act_buf, act_rot_buf]);
        bind_set(
            ds_rmsnorm_fwht_x,
            &[
                x_buf,
                norms_buf,
                normed_buf,
                normed_rot_buf,
                rademacher_mask_buf,
            ],
        );
        bind_set(
            ds_sdpa_fwht,
            &[q_buf, kv_buffer, ctx_rot_buf, rademacher_mask_buf, pos_buf.buffer],
        );
        bind_set(
            ds_sdpa_reduce_fwht,
            &[sdpa_splitk_buf.buffer, ctx_rot_buf, rademacher_mask_buf],
        );
        bind_set(
            ds_moe_silu_fwht,
            &[gate_buf, up_buf, act_rot_buf, rademacher_mask_buf],
        );
        bind_set(
            ds_moe_group_sort,
            &[
                active_experts_buf,
                slot_table_buf,
                moe_group_pairs_buf.buffer,
                moe_group_tiles_buf.buffer,
                moe_group_meta_buf.buffer,
            ],
        );
        bind_set(
            ds_moe_grouped_gate_up,
            &[
                arena_buf,
                gemv_in_normed,
                moe_group_pairs_buf.buffer,
                moe_group_tiles_buf.buffer,
                moe_group_meta_buf.buffer,
                gate_buf,
                up_buf,
            ],
        );
        bind_set(
            ds_moe_grouped_down,
            &[
                arena_buf,
                moe_in_act,
                active_experts_buf,
                moe_group_pairs_buf.buffer,
                moe_group_tiles_buf.buffer,
                moe_group_meta_buf.buffer,
                moe_down_out_buf.buffer,
            ],
        );
        bind_set(ds_residual_reduce_topk, &[moe_down_out_buf.buffer, x_buf]);
        bind_set(
            ds_fwht_static_ctx,
            &[ctx_buf, ctx_rot_buf, rademacher_mask_buf],
        );
        bind_set(ds_vec_add_host_to_x, &[host_moe_add_buf.buffer, x_buf]);

        Ok(Self {
            device,
            cfg,
            layer_offsets,
            lm_head_offset_u32,
            output_norm_offset_f32,
            dense_weights_buf,
            dense_weights_mem,
            norms_buf,
            norms_mem,
            routers_buf,
            routers_mem,
            slot_table_buf,
            slot_table_mem,
            kv_buffer,
            kv_memory,
            kv_total_bytes,
            normed_buf,
            normed_mem,
            normed_rot_buf,
            normed_rot_mem,
            q_buf,
            q_mem,
            k_buf,
            k_mem,
            v_buf,
            v_mem,
            ctx_buf,
            ctx_mem,
            ctx_rot_buf,
            ctx_rot_mem,
            gate_buf,
            gate_mem,
            up_buf,
            up_mem,
            act_buf,
            act_mem,
            act_rot_buf,
            act_rot_mem,
            active_experts_buf,
            active_experts_mem,
            sdpa_splitk_buf,
            moe_down_out_buf,
            moe_group_pairs_buf,
            moe_group_tiles_buf,
            moe_group_meta_buf,
            rademacher_mask_buf,
            rademacher_mask_mem,
            rademacher_mask_d_off,
            rademacher_mask_q_off,
            rademacher_mask_ff_off,
            c3_dense_aligned,
            c3_moe_aligned,
            layer_has_offload: parking_lot::RwLock::new(layer_has_offload),
            has_offloaded_experts,
            x_buf,
            x_mem,
            x_ptr,
            logits_buf,
            logits_mem,
            logits_ptr,
            trace_ids_buf,
            trace_ids_mem,
            trace_ids_ptr,
            host_normed_buf,
            host_active_exp_buf,
            host_moe_add_buf,
            pos_buf,
            rmsnorm_layout,
            rmsnorm_pipe_layout,
            rmsnorm_pipeline,
            qk_norm_layout,
            qk_norm_pipe_layout,
            qk_norm_pipeline,
            rope_layout,
            rope_pipe_layout,
            rope_pipeline,
            kv_store_layout,
            kv_store_pipe_layout,
            kv_store_pipeline,
            sdpa_layout,
            sdpa_pipe_layout,
            sdpa_pipeline,
            sdpa_splitk_layout,
            sdpa_splitk_pipe_layout,
            sdpa_splitk_pipeline,
            sdpa_reduce_layout,
            sdpa_reduce_pipe_layout,
            sdpa_reduce_pipeline,
            gemv_layout,
            gemv_pipe_layout,
            gemv_pipeline,
            gemm_batched_layout,
            gemm_batched_pipe_layout,
            gemm_batched_pipeline,
            router_layout,
            router_pipe_layout,
            router_pipeline,
            moe_gate_up_layout,
            moe_gate_up_pipe_layout,
            moe_gate_up_pipeline,
            silu_layout,
            silu_pipe_layout,
            silu_pipeline,
            moe_down_layout,
            moe_down_pipe_layout,
            moe_down_pipeline,
            fwht_layout,
            fwht_pipe_layout,
            fwht_pipeline,
            rmsnorm_fwht_layout,
            rmsnorm_fwht_pipe_layout,
            rmsnorm_fwht_pipeline,
            silu_fwht_layout,
            silu_fwht_pipe_layout,
            silu_fwht_pipeline,
            sdpa_fwht_layout,
            sdpa_fwht_pipe_layout,
            sdpa_fwht_pipeline,
            sdpa_reduce_fwht_layout,
            sdpa_reduce_fwht_pipe_layout,
            sdpa_reduce_fwht_pipeline,
            c3_gemv_layout,
            c3_gemv_pipe_layout,
            c3_gemv_pipeline,
            c3_moe_gate_up_layout,
            c3_moe_gate_up_pipe_layout,
            c3_moe_gate_up_pipeline,
            c3_moe_down_layout,
            c3_moe_down_pipe_layout,
            c3_moe_down_pipeline,
            moe_group_sort_layout,
            moe_group_sort_pipe_layout,
            moe_group_sort_pipeline,
            moe_grouped_gate_up_layout,
            moe_grouped_gate_up_pipe_layout,
            moe_grouped_gate_up_pipeline,
            moe_grouped_down_layout,
            moe_grouped_down_pipe_layout,
            moe_grouped_down_pipeline,
            residual_reduce_topk_layout,
            residual_reduce_topk_pipe_layout,
            residual_reduce_topk_pipeline,
            sdpa_prefill_layout,
            sdpa_prefill_pipe_layout,
            sdpa_prefill_pipeline,
            fwht_static_mask_layout,
            fwht_static_mask_pipe_layout,
            fwht_static_mask_pipeline,
            c3_gemm_batched_layout,
            c3_gemm_batched_pipe_layout,
            c3_gemm_batched_pipeline,
            c3_moe_grouped_gate_up_layout,
            c3_moe_grouped_gate_up_pipe_layout,
            c3_moe_grouped_gate_up_pipeline,
            c3_moe_grouped_down_layout,
            c3_moe_grouped_down_pipe_layout,
            c3_moe_grouped_down_pipeline,
            e8_moe_gate_up,
            e8_moe_down,
            e8_moe_grouped_gate_up,
            e8_moe_grouped_down,
            vec_add_layout,
            vec_add_pipe_layout,
            vec_add_pipeline,
            descriptor_pool,
            ds_rmsnorm_x_to_normed,
            ds_rmsnorm_fwht_x,
            ds_qk_norm_q,
            ds_qk_norm_k,
            ds_gemv_q,
            ds_gemv_k,
            ds_gemv_v,
            ds_rope_q,
            ds_rope_k,
            ds_kv_store,
            ds_sdpa,
            ds_sdpa_fwht,
            ds_sdpa_splitk,
            ds_sdpa_reduce,
            ds_sdpa_reduce_fwht,
            ds_gemv_o,
            ds_router,
            ds_moe_gate_up,
            ds_moe_silu,
            ds_moe_silu_fwht,
            ds_moe_down,
            ds_gemv_lm_head,
            ds_fwht_normed,
            ds_fwht_ctx,
            ds_fwht_act,
            ds_moe_group_sort,
            ds_moe_grouped_gate_up,
            ds_moe_grouped_down,
            ds_residual_reduce_topk,
            ds_fwht_static_ctx,
            ds_vec_add_host_to_x,
            command_pool,
            command_buffer,
            fence,
            command_buffer_b,
            fence_b,
            cmd_prerecord,
            prerecord_ready: parking_lot::Mutex::new([false; 4]),
            prerecord_enabled: !has_offloaded_experts
                && !std::env::var("VERSORC_DISABLE_PRERECORD")
                    .is_ok_and(|v| !v.is_empty() && v != "0"),
            dense_weights_bytes,
            routers_bytes,
            expert_bytes,
            cold_expert_bytes: std::sync::atomic::AtomicU64::new(expert_bytes),
            timestamp_pool,
            silicon_profiling: std::sync::atomic::AtomicBool::new(false),
            silicon_samples: parking_lot::Mutex::new(Vec::new()),
        })
    }

    /// Enables or disables hardware `VkQueryPool` timestamping and per-token `SiliconTokenSample` recording.
    pub fn set_silicon_profiling(&self, enabled: bool) {
        self.silicon_profiling
            .store(enabled, std::sync::atomic::Ordering::Relaxed);
        self.prerecord_ready.lock().fill(false);
        if !enabled {
            self.silicon_samples.lock().clear();
        }
    }

    /// Returns exact VRAM KV-cache footprint per sequence token (K + V across all layers).
    #[inline]
    pub fn kv_bytes_per_tok(&self) -> usize {
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        self.cfg.n_layers * 2 * self.cfg.kv_cache_mode.row_bytes(kv_dim)
    }

    /// Returns whether pre-recorded reusable decode command buffers are enabled.
    #[inline]
    pub fn is_prerecord_enabled(&self) -> bool {
        self.prerecord_enabled
    }

    /// Overrides the cold-expert byte footprint used by `S1b` UMA roofline accounting
    /// (needed for HOBBIT / mixed-strata containers where cold experts use a narrower codec like E8-DP4A).
    #[inline]
    pub fn set_cold_expert_bytes(&self, bytes: u64) {
        if bytes > 0 {
            self.cold_expert_bytes
                .store(bytes, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Drains all captured `SiliconTokenSample` entries since the last drain.
    pub fn drain_silicon_samples(&self) -> Vec<SiliconTokenSample> {
        std::mem::take(&mut *self.silicon_samples.lock())
    }

    /// Attaches the measured iGPU hardware shader nanoseconds onto the most recently captured token sample.
    pub fn attach_last_igpu_shader_ns(&self, ns: u64) {
        if ns == 0 {
            return;
        }
        let mut guard = self.silicon_samples.lock();
        if let Some(last) = guard.last_mut() {
            last.igpu_shader_ns = ns;
        }
    }

    /// Attaches exact per-tier cold attribution (`iGPU UMA` hardware time + UMA hits + `Tier-3 NVMe io_uring` bytes)
    /// onto the most recently captured token sample so `S1b` measures UMA bandwidth strictly without NVMe inflation.
    pub fn attach_last_cold_tier_metrics(&self, igpu_ns: u64, uma_hits: u32, nvme_bytes: u64) {
        if igpu_ns == 0 && uma_hits == 0 && nvme_bytes == 0 {
            return;
        }
        let cold_exp_b = self
            .cold_expert_bytes
            .load(std::sync::atomic::Ordering::Relaxed);
        let mut guard = self.silicon_samples.lock();
        if let Some(last) = guard.last_mut() {
            last.igpu_shader_ns = igpu_ns;
            last.uma_cold_hits = uma_hits;
            last.active_bytes_uma = (uma_hits as u64) * cold_exp_b;
            last.active_bytes_nvme = nvme_bytes;
        }
    }

    /// Returns how many layers currently have at least one offloaded DRAM expert.
    pub fn partial_layer_count(&self) -> usize {
        self.layer_has_offload.read().iter().filter(|&&f| f).count()
    }

    /// Updates `slot_table_buf` in `DEVICE_LOCAL` VRAM (e.g. after online Zipf hot-expert swaps)
    /// and refreshes `layer_has_offload` so any layer promoted to 100%-VRAM skips host syncs.
    pub fn update_slot_table(&self, slot_u32_offsets: &[u32]) -> Result<(), String> {
        let bytes: &[u8] = bytemuck::cast_slice(slot_u32_offsets);
        if bytes.is_empty() {
            return Ok(());
        }
        let mut stg =
            OwnedVkBuffer::new_host_visible_staging(Arc::clone(&self.device), bytes.len() as u64)?;
        if let Some(dst) = stg.as_mapped_slice_mut() {
            dst[..bytes.len()].copy_from_slice(bytes);
        } else {
            return Err("Failed to map slot_table staging buffer".to_string());
        }
        let dev = &self.device.device;
        let cmd = self.command_buffer;
        unsafe {
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {}", e))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            dev.begin_command_buffer(cmd, &begin)
                .map_err(|e| format!("begin_command_buffer: {}", e))?;
            let region = vk::BufferCopy::default().size(bytes.len() as u64);
            dev.cmd_copy_buffer(cmd, stg.buffer, self.slot_table_buf, &[region]);
            dev.end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer: {}", e))?;
            self.device.submit_and_wait(cmd, self.fence, 5_000_000_000)?;
        }
        if self.cfg.n_experts > 0 {
            let mut flags = self.layer_has_offload.write();
            for (l, flag) in flags.iter_mut().enumerate() {
                let start = l * self.cfg.n_experts;
                let end = (start + self.cfg.n_experts).min(slot_u32_offsets.len());
                *flag = start < end && slot_u32_offsets[start..end].contains(&SLOT_OFFLOAD_SENTINEL);
            }
        }
        self.prerecord_ready.lock().fill(false);
        Ok(())
    }

    /// Executes the entire Transformer + MoE + LM Head in a single Vulkan command buffer submission.
    pub fn forward_full_token(
        &self,
        x_embd: &[f32],
        pos: usize,
        compute_logits: bool,
        out_logits: &mut [f32],
        out_trace_ids: &mut [u32],
    ) -> Result<(), String> {
        self.forward_full_token_with_splitk_override(
            x_embd,
            pos,
            compute_logits,
            out_logits,
            out_trace_ids,
            None,
        )
    }

    /// Executes single-token decode with optional explicit Split-K FlashDecoding override
    /// (`None` = automatic Split-K for `pos >= SDPA_SPLITK_MIN_POS`, `Some(false)` = force single-pass).
    pub fn forward_full_token_with_splitk_override(
        &self,
        x_embd: &[f32],
        pos: usize,
        compute_logits: bool,
        out_logits: &mut [f32],
        out_trace_ids: &mut [u32],
        splitk_override: Option<bool>,
    ) -> Result<(), String> {
        self.forward_full_token_hybrid(
            x_embd,
            pos,
            compute_logits,
            out_logits,
            out_trace_ids,
            splitk_override,
            |_, _, _, _| {},
        )
    }

    /// Executes single-token decode across 100%-VRAM or Partial-VRAM (Strata Engine v2) graphs.
    ///
    /// When `!self.has_offloaded_experts`, the entire model runs in a single Vulkan submit with
    /// zero host synchronization. When any layer has experts offloaded to DRAM (`SLOT_OFFLOAD_SENTINEL`),
    /// Attention, KV-cache, Router, Hot VRAM Experts, and LM Head stay 100% on the dGPU while
    /// cold misses are computed concurrently on the host/iGPU (`submit_async` overlap)
    /// passing only the ~8 KiB normalized activation vector instead of megabytes of weights.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_full_token_hybrid<F>(
        &self,
        x_embd: &[f32],
        pos: usize,
        compute_logits: bool,
        out_logits: &mut [f32],
        out_trace_ids: &mut [u32],
        splitk_override: Option<bool>,
        mut eval_cold_experts: F,
    ) -> Result<(), String>
    where
        F: FnMut(usize, &[f32], &[(usize, f32)], &mut [f32]),
    {
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let n_ff = self.cfg.n_ff_exp;
        let top_k = self.cfg.top_k;
        let n_experts = self.cfg.n_experts;

        if x_embd.len() < d {
            return Err("x_embd length < d_model".to_string());
        }
        if pos >= self.cfg.max_seq_len {
            return Err(format!(
                "pos {} >= max_seq_len {}",
                pos, self.cfg.max_seq_len
            ));
        }

        // Copy token embedding (8 KiB) into mapped x_buf + 4-byte dynamic `pos` into pos_buf
        unsafe {
            std::ptr::copy_nonoverlapping(
                x_embd.as_ptr() as *const u8,
                self.x_ptr,
                d * std::mem::size_of::<f32>(),
            );
            if let Some(pos_bytes) = self.pos_buf.as_mapped_slice() {
                let p_ptr = pos_bytes.as_ptr() as *mut u32;
                *p_ptr = pos as u32;
            }
        }

        let dev = &self.device.device;
        let use_splitk = splitk_override.unwrap_or(pos >= SDPA_SPLITK_MIN_POS) && pos >= 1;
        static PROFILE_STRATA: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *PROFILE_STRATA.get_or_init(|| {
            std::env::var("VERSORC_STRATA_PROFILE")
                .is_ok_and(|v| !v.is_empty() && v != "0")
        });
        static PROFILE_STAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let stage_prof = *PROFILE_STAGE.get_or_init(|| {
            std::env::var("VERSORC_STAGE_PROFILE")
                .is_ok_and(|v| !v.is_empty() && v != "0")
        });
        let allow_prerecord =
            self.prerecord_enabled && !self.has_offloaded_experts && !stage_prof;
        let prerecord_slot = ((use_splitk as usize) << 1) | (compute_logits as usize);
        let mut cmd = if allow_prerecord {
            self.cmd_prerecord[prerecord_slot]
        } else {
            self.command_buffer
        };
        let gemv_in_normed_buf = if self.cfg.is_clifford3 {
            self.normed_rot_buf
        } else {
            self.normed_buf
        };
        let silicon_prof = self
            .silicon_profiling
            .load(std::sync::atomic::Ordering::Relaxed);
        let record_ts = (silicon_prof || stage_prof) && self.timestamp_pool.is_some();
        let t_tok_start = if prof || silicon_prof || stage_prof {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut prof_sdpa_hw_ns = 0u64;
        let mut sdpa_batch_start = 0usize;
        let mut prof_gpu_pre_ns = 0u64;
        let mut prof_gpu_pre_hw_ns = 0u64;
        let mut prof_dgpu_shader_ns = 0u64;
        let mut prof_dgpu_hot_moe_hw_ns = 0u64;
        let mut prof_host_cold_ns = 0u64;
        let mut prof_overlap_cold_ns = 0u64;
        let mut prof_overlap_wall_ns = 0u64;
        let mut prof_gpu_overlap_wait_ns = 0u64;
        let mut prof_partial_layers = 0u32;
        let mut prof_zero_cold_splits = 0u32;
        let mut prof_cold_count = 0usize;
        let mut prof_vram_count = 0usize;
        let mut prof_vram_e8_count = 0usize;
        let mut prof_max_cold_in_layer = 0u32;
        let mut prof_cold_hist = [0u32; 16];

        let compute_barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);

        let needs_record = if allow_prerecord {
            !self.prerecord_ready.lock()[prerecord_slot]
        } else {
            true
        };
        let pos_pc: u32 = if allow_prerecord {
            u32::MAX
        } else {
            pos as u32
        };

        unsafe {
            if !needs_record {
                if silicon_prof {
                    prof_vram_count = self.cfg.n_layers * top_k;
                    if let Some(s) = self.cfg.e8_start_layer {
                        prof_vram_e8_count = self.cfg.n_layers.saturating_sub(s) * top_k;
                    }
                }
            } else {
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {}", e))?;

            let begin_flags = if allow_prerecord {
                vk::CommandBufferUsageFlags::empty()
            } else {
                vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
            };
            let begin = vk::CommandBufferBeginInfo::default().flags(begin_flags);
            dev.begin_command_buffer(cmd, &begin)
                .map_err(|e| format!("begin_command_buffer: {}", e))?;

            if record_ts {
                if let Some(pool) = self.timestamp_pool {
                    let reset_cnt = if stage_prof {
                        (4 + self.cfg.n_layers * 2) as u32
                    } else {
                        2
                    };
                    dev.cmd_reset_query_pool(cmd, pool, 0, reset_cnt);
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
                }
            }

            // Host-write barrier for x_buf + pos_buf
            let host_in_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::HOST_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[host_in_barrier],
                &[],
                &[],
            );

            let wg_q = (q_dim as u32).div_ceil(4);
            let wg_kv = (kv_dim as u32).div_ceil(4);
            let wg_d = (d as u32).div_ceil(4);
            let wg_rope_q = ((nh * (hd / 2)) as u32).div_ceil(64);
            let wg_rope_k = ((nkv * (hd / 2)) as u32).div_ceil(64);
            let wg_kv_store = match self.cfg.kv_cache_mode {
                KvCacheMode::Fp16 => ((kv_dim / 2) as u32).div_ceil(64),
                KvCacheMode::Q8 | KvCacheMode::TurboQuant => (kv_dim / 64) as u32,
            };
            let wg_nff = (n_ff as u32).div_ceil(4);
            let wg_silu = ((top_k * n_ff) as u32).div_ceil(64);
            let sdpa_scale = self
                .cfg
                .attention_scale
                .unwrap_or_else(|| 1.0f32 / (hd as f32).sqrt());
            let layer_quant_type: u32 = if self.cfg.layer_quant_type != 0 {
                self.cfg.layer_quant_type
            } else if self.cfg.is_clifford3 {
                6
            } else {
                5
            };
            let d_padded = d.div_ceil(128) * 128;
            let q_padded = q_dim.div_ceil(128) * 128;
            let ff_padded = n_ff.div_ceil(128) * 128;
            let gemv_d_cols = if self.cfg.is_clifford3 { d_padded } else { d } as u32;
            let gemv_q_cols = if self.cfg.is_clifford3 {
                q_padded
            } else {
                q_dim
            } as u32;
            let moe_ff_cols = if self.cfg.is_clifford3 {
                ff_padded
            } else {
                n_ff
            } as u32;
            let block_d = clifford3_dyadic_block_size(d_padded);
            let block_q = clifford3_dyadic_block_size(q_padded);
            let block_ff = clifford3_dyadic_block_size(ff_padded);
            let norm_d = 1.0f32 / (block_d as f32).sqrt();
            let norm_q = 1.0f32 / (block_q as f32).sqrt();
            let norm_ff = 1.0f32 / (block_ff as f32).sqrt();
            let fuse_rmsnorm_d = self.cfg.is_clifford3 && block_d <= 2048;
            let fuse_silu_ff = self.cfg.is_clifford3 && block_ff <= 2048;
            let fuse_sdpa_ctx_base = self.cfg.is_clifford3
                && q_padded == q_dim
                && block_q <= 2048
                && block_q.is_multiple_of(hd)
                && q_dim.is_multiple_of(block_q);
            let can_fuse_splitk_fwht = fuse_sdpa_ctx_base;
            let can_fuse_direct_fwht =
                fuse_sdpa_ctx_base && self.cfg.kv_cache_mode == KvCacheMode::Fp16;
            let (qkn_q_heads, qkn_q_dim, qkn_k_heads, qkn_k_dim) = if self.cfg.qk_norm_per_head {
                (nh as u32, hd as u32, nkv as u32, hd as u32)
            } else {
                (1u32, q_dim as u32, 1u32, kv_dim as u32)
            };
            let c3_gemv_unlimited = self.cfg.layer_quant_type == 9;
            let use_c3_dense_qkv = self.cfg.is_clifford3
                && (c3_gemv_unlimited || d_padded <= 2048)
                && self.c3_dense_aligned;
            let use_c3_dense_o = self.cfg.is_clifford3
                && (c3_gemv_unlimited || q_padded <= 2048)
                && self.c3_dense_aligned;
            let use_c3_moe_gu = self.cfg.is_clifford3 && d_padded <= 2048 && self.c3_moe_aligned;
            let use_c3_moe_down = self.cfg.is_clifford3 && ff_padded <= 2048 && self.c3_moe_aligned;
            let (qkv_pipe, qkv_layout) = if use_c3_dense_qkv {
                (self.c3_gemv_pipeline, self.c3_gemv_pipe_layout)
            } else {
                (self.gemv_pipeline, self.gemv_pipe_layout)
            };
            let (o_pipe, o_layout) = if use_c3_dense_o {
                (self.c3_gemv_pipeline, self.c3_gemv_pipe_layout)
            } else {
                (self.gemv_pipeline, self.gemv_pipe_layout)
            };
            let (moe_gu_pipe, moe_gu_layout) = if use_c3_moe_gu {
                (self.c3_moe_gate_up_pipeline, self.c3_moe_gate_up_pipe_layout)
            } else {
                (self.moe_gate_up_pipeline, self.moe_gate_up_pipe_layout)
            };
            let (moe_down_pipe, moe_down_layout) = if use_c3_moe_down {
                (self.c3_moe_down_pipeline, self.c3_moe_down_pipe_layout)
            } else {
                (self.moe_down_pipeline, self.moe_down_pipe_layout)
            };

            for l in 0..self.cfg.n_layers {
                let lo = &self.layer_offsets[l];
                let is_e8_layer = self.cfg.e8_start_layer.is_some_and(|s| l >= s)
                    && self.e8_moe_gate_up.is_some()
                    && self.e8_moe_down.is_some();
                let (l_gate_u32, l_up_u32, l_quant_type) = if is_e8_layer {
                    (self.cfg.e8_gate_u32_len, self.cfg.e8_up_u32_len, 10u32)
                } else {
                    (self.cfg.gate_u32_len, self.cfg.up_u32_len, layer_quant_type)
                };
                let (l_moe_gu_pipe, l_moe_gu_layout) = if is_e8_layer {
                    let (_, pl, pipe) = self.e8_moe_gate_up.unwrap();
                    (pipe, pl)
                } else {
                    (moe_gu_pipe, moe_gu_layout)
                };
                let (l_moe_down_pipe, l_moe_down_layout) = if is_e8_layer {
                    let (_, pl, pipe) = self.e8_moe_down.unwrap();
                    (pipe, pl)
                } else {
                    (moe_down_pipe, moe_down_layout)
                };

                // 1. Attention Pre-RMSNorm: x_buf -> normed_buf (or fused -> normed_rot_buf for Clifford3)
                if fuse_rmsnorm_d {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_fwht_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_fwht_pipe_layout,
                        0,
                        &[self.ds_rmsnorm_fwht_x],
                        &[],
                    );
                    let pc_an = RmsNormFwhtPushConstants {
                        orig_dim: d as u32,
                        padded_dim: d_padded as u32,
                        block_size: block_d as u32,
                        gamma_offset_f32: lo.attn_norm_offset_f32,
                        eps: self.cfg.eps,
                        norm_factor: norm_d,
                        emit_plain: 0,
                        mask_offset_u32: self.rademacher_mask_d_off,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.rmsnorm_fwht_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_an),
                    );
                    dev.cmd_dispatch(cmd, 1, 1, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );
                } else {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_pipe_layout,
                        0,
                        &[self.ds_rmsnorm_x_to_normed],
                        &[],
                    );
                    let pc_an = RmsNormPushConstants {
                        d_model: d as u32,
                        eps: self.cfg.eps,
                        _pad0: lo.attn_norm_offset_f32,
                        _pad1: 0,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.rmsnorm_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_an),
                    );
                    dev.cmd_dispatch(cmd, 1, 1, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );

                    if self.cfg.is_clifford3 {
                        record_dyadic_fwht_dispatches_batched(
                            &self.device,
                            cmd,
                            self.fwht_pipe_layout,
                            self.fwht_pipeline,
                            self.ds_fwht_normed,
                            d,
                            d_padded,
                            self.cfg.versor_seed,
                            1,
                        );
                        dev.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[compute_barrier],
                            &[],
                            &[],
                        );
                    }
                }

                // 2. Concurrent Q, K, V Projections: normed_buf/normed_rot_buf -> q_buf, k_buf, v_buf
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, qkv_pipe);

                // Q
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    qkv_layout,
                    0,
                    &[self.ds_gemv_q],
                    &[],
                );
                let pc_q = TriAttractorPushConstants {
                    d_model: gemv_d_cols,
                    n_rows: q_dim as u32,
                    quant_type: layer_quant_type,
                    routing_weight: 1.0,
                    out_offset: 0,
                    weights_offset_u32: lo.wq_offset_u32,
                    accumulate: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    qkv_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_q),
                );
                dev.cmd_dispatch(cmd, wg_q, 1, 1);

                // K
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    qkv_layout,
                    0,
                    &[self.ds_gemv_k],
                    &[],
                );
                let pc_k = TriAttractorPushConstants {
                    d_model: gemv_d_cols,
                    n_rows: kv_dim as u32,
                    quant_type: layer_quant_type,
                    routing_weight: 1.0,
                    out_offset: 0,
                    weights_offset_u32: lo.wk_offset_u32,
                    accumulate: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    qkv_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_k),
                );
                dev.cmd_dispatch(cmd, wg_kv, 1, 1);

                // V
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    qkv_layout,
                    0,
                    &[self.ds_gemv_v],
                    &[],
                );
                let pc_v = TriAttractorPushConstants {
                    d_model: gemv_d_cols,
                    n_rows: kv_dim as u32,
                    quant_type: layer_quant_type,
                    routing_weight: 1.0,
                    out_offset: 0,
                    weights_offset_u32: lo.wv_offset_u32,
                    accumulate: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    qkv_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_v),
                );
                dev.cmd_dispatch(cmd, wg_kv, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 3. QK-Norm (in-place on q_buf and k_buf; supports both OLMoE full-vector & Qwen3 per-head)
                if self.cfg.has_qk_norm {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.qk_norm_pipeline,
                    );

                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.qk_norm_pipe_layout,
                        0,
                        &[self.ds_qk_norm_q],
                        &[],
                    );
                    let pc_qkn_q = QkNormPushConstants {
                        n_heads: qkn_q_heads,
                        head_dim: qkn_q_dim,
                        eps: self.cfg.eps,
                        gamma_offset_f32: lo.q_norm_offset_f32,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.qk_norm_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_qkn_q),
                    );
                    dev.cmd_dispatch(cmd, qkn_q_heads, 1, 1);

                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.qk_norm_pipe_layout,
                        0,
                        &[self.ds_qk_norm_k],
                        &[],
                    );
                    let pc_qkn_k = QkNormPushConstants {
                        n_heads: qkn_k_heads,
                        head_dim: qkn_k_dim,
                        eps: self.cfg.eps,
                        gamma_offset_f32: lo.k_norm_offset_f32,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.qk_norm_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_qkn_k),
                    );
                    dev.cmd_dispatch(cmd, qkn_k_heads, 1, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );
                }

                // 4. RoPE (in-place on q_buf and k_buf)
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.rope_pipeline);

                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.rope_pipe_layout,
                    0,
                    &[self.ds_rope_q],
                    &[],
                );
                let pc_rope_q = RopePushConstants {
                    pos: pos_pc,
                    n_heads: nh as u32,
                    head_dim: hd as u32,
                    rope_theta: self.cfg.rope_theta,
                    is_neox: if self.cfg.is_neox { 1 } else { 0 },
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.rope_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_rope_q),
                );
                dev.cmd_dispatch(cmd, wg_rope_q, 1, 1);

                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.rope_pipe_layout,
                    0,
                    &[self.ds_rope_k],
                    &[],
                );
                let pc_rope_k = RopePushConstants {
                    pos: pos_pc,
                    n_heads: nkv as u32,
                    head_dim: hd as u32,
                    rope_theta: self.cfg.rope_theta,
                    is_neox: if self.cfg.is_neox { 1 } else { 0 },
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.rope_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_rope_k),
                );
                dev.cmd_dispatch(cmd, wg_rope_k, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 5. KV-Cache Store: k_buf, v_buf -> kv_buffer[l, pos]
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.kv_store_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.kv_store_pipe_layout,
                    0,
                    &[self.ds_kv_store],
                    &[],
                );
                let pc_store = KvCacheStorePushConstants {
                    layer_idx: l as u32,
                    pos: pos_pc,
                    kv_dim: kv_dim as u32,
                    max_seq_len: self.cfg.max_seq_len as u32,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.kv_store_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_store),
                );
                dev.cmd_dispatch(cmd, wg_kv_store, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 6. FlashAttention SDPA: q_buf, kv_buffer -> ctx_buf (or fused -> ctx_rot_buf for Clifford3)
                // Automatically uses 2-pass Split-K FlashDecoding for long contexts (pos >= 256)
                // to saturate all GPU SMs and GDDR6 memory bandwidth.
                if stage_prof {
                    if let Some(pool) = self.timestamp_pool {
                        dev.cmd_write_timestamp(
                            cmd,
                            vk::PipelineStageFlags::TOP_OF_PIPE,
                            pool,
                            (4 + l * 2) as u32,
                        );
                    }
                }
                let did_fuse_ctx_fwht = if use_splitk {
                    let num_splits = if allow_prerecord {
                        let target = if self.cfg.max_seq_len >= 8192 {
                            if self.cfg.kv_cache_mode == KvCacheMode::TurboQuant {
                                64u32
                            } else {
                                32u32
                            }
                        } else {
                            8u32
                        };
                        target.min(MAX_SDPA_SPLITS as u32)
                    } else {
                        ((pos + 1) / 128).clamp(2, MAX_SDPA_SPLITS) as u32
                    };
                    let pc_sdpa = AttentionSdpaPushConstants {
                        layer_idx: l as u32,
                        pos: pos_pc,
                        nh: nh as u32,
                        nkv: nkv as u32,
                        head_dim: hd as u32,
                        max_seq_len: self.cfg.max_seq_len as u32,
                        scale: sdpa_scale,
                        _pad0: num_splits,
                    };
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.sdpa_splitk_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.sdpa_splitk_pipe_layout,
                        0,
                        &[self.ds_sdpa_splitk],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cmd,
                        self.sdpa_splitk_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_sdpa),
                    );
                    let splitk_wg_x = if self.cfg.kv_cache_mode == KvCacheMode::TurboQuant {
                        let heads_per_kv = (nh / nkv.max(1)).max(1);
                        let q_groups = heads_per_kv.div_ceil(8);
                        (nkv * q_groups) as u32
                    } else {
                        nh as u32
                    };
                    dev.cmd_dispatch(cmd, splitk_wg_x, num_splits, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );

                    if can_fuse_splitk_fwht {
                        dev.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.sdpa_reduce_fwht_pipeline,
                        );
                        dev.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.sdpa_reduce_fwht_pipe_layout,
                            0,
                            &[self.ds_sdpa_reduce_fwht],
                            &[],
                        );
                        let pc_rf = AttentionSdpaReduceFwhtPushConstants {
                            nh: nh as u32,
                            head_dim: hd as u32,
                            num_splits,
                            block_size: block_q as u32,
                            mask_offset_u32: self.rademacher_mask_q_off,
                            norm_factor: norm_q,
                            _pad0: 0,
                            _pad1: 0,
                        };
                        dev.cmd_push_constants(
                            cmd,
                            self.sdpa_reduce_fwht_pipe_layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            bytemuck::bytes_of(&pc_rf),
                        );
                        dev.cmd_dispatch(cmd, (q_dim / block_q) as u32, 1, 1);
                        true
                    } else {
                        dev.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.sdpa_reduce_pipeline,
                        );
                        dev.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.sdpa_reduce_pipe_layout,
                            0,
                            &[self.ds_sdpa_reduce],
                            &[],
                        );
                        dev.cmd_push_constants(
                            cmd,
                            self.sdpa_reduce_pipe_layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            bytemuck::bytes_of(&pc_sdpa),
                        );
                        dev.cmd_dispatch(cmd, nh as u32, 1, 1);
                        false
                    }
                } else if can_fuse_direct_fwht {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.sdpa_fwht_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.sdpa_fwht_pipe_layout,
                        0,
                        &[self.ds_sdpa_fwht],
                        &[],
                    );
                    let pc_sf = AttentionSdpaFwhtPushConstants {
                        layer_idx: l as u32,
                        pos: pos_pc,
                        nh: nh as u32,
                        nkv: nkv as u32,
                        head_dim: hd as u32,
                        max_seq_len: self.cfg.max_seq_len as u32,
                        scale: sdpa_scale,
                        block_size: block_q as u32,
                        mask_offset_u32: self.rademacher_mask_q_off,
                        norm_factor: norm_q,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.sdpa_fwht_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_sf),
                    );
                    dev.cmd_dispatch(cmd, (q_dim / block_q) as u32, 1, 1);
                    true
                } else {
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.sdpa_pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.sdpa_pipe_layout,
                        0,
                        &[self.ds_sdpa],
                        &[],
                    );
                    let pc_sdpa = AttentionSdpaPushConstants {
                        layer_idx: l as u32,
                        pos: pos_pc,
                        nh: nh as u32,
                        nkv: nkv as u32,
                        head_dim: hd as u32,
                        max_seq_len: self.cfg.max_seq_len as u32,
                        scale: sdpa_scale,
                        _pad0: 0,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.sdpa_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_sdpa),
                    );
                    dev.cmd_dispatch(cmd, nh as u32, 1, 1);
                    false
                };

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );
                if stage_prof {
                    if let Some(pool) = self.timestamp_pool {
                        dev.cmd_write_timestamp(
                            cmd,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            pool,
                            (4 + l * 2 + 1) as u32,
                        );
                    }
                }

                if self.cfg.is_clifford3 && !did_fuse_ctx_fwht {
                    if block_q <= 2048 {
                        dev.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.fwht_static_mask_pipeline,
                        );
                        dev.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.fwht_static_mask_pipe_layout,
                            0,
                            &[self.ds_fwht_static_ctx],
                            &[],
                        );
                        let pc_fwht = SiluMulFwhtPushConstants {
                            orig_dim: q_dim as u32,
                            padded_dim: q_padded as u32,
                            block_size: block_q as u32,
                            mask_offset_u32: self.rademacher_mask_q_off,
                            norm_factor: norm_q,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        };
                        dev.cmd_push_constants(
                            cmd,
                            self.fwht_static_mask_pipe_layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            bytemuck::bytes_of(&pc_fwht),
                        );
                        dev.cmd_dispatch(cmd, (q_padded / block_q) as u32, 1, 1);
                    } else {
                        record_dyadic_fwht_dispatches_batched(
                            &self.device,
                            cmd,
                            self.fwht_pipe_layout,
                            self.fwht_pipeline,
                            self.ds_fwht_ctx,
                            q_dim,
                            q_padded,
                            self.cfg.versor_seed,
                            1,
                        );
                    }
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );
                }

                // 7. Output Projection O + Residual Add: x_buf += W_o * ctx_buf/ctx_rot_buf
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, o_pipe);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    o_layout,
                    0,
                    &[self.ds_gemv_o],
                    &[],
                );
                let pc_o = TriAttractorPushConstants {
                    d_model: gemv_q_cols,
                    n_rows: d as u32,
                    quant_type: layer_quant_type,
                    routing_weight: self.cfg.residual_scale,
                    out_offset: 0,
                    weights_offset_u32: lo.wo_offset_u32,
                    accumulate: 1,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    o_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_o),
                );
                dev.cmd_dispatch(cmd, wg_d, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 8. FFN Pre-RMSNorm: x_buf -> normed_buf (and fused normed_rot_buf for Clifford3)
                if fuse_rmsnorm_d {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_fwht_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_fwht_pipe_layout,
                        0,
                        &[self.ds_rmsnorm_fwht_x],
                        &[],
                    );
                    let pc_fn = RmsNormFwhtPushConstants {
                        orig_dim: d as u32,
                        padded_dim: d_padded as u32,
                        block_size: block_d as u32,
                        gamma_offset_f32: lo.ffn_norm_offset_f32,
                        eps: self.cfg.eps,
                        norm_factor: norm_d,
                        emit_plain: 1,
                        mask_offset_u32: self.rademacher_mask_d_off,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.rmsnorm_fwht_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_fn),
                    );
                    dev.cmd_dispatch(cmd, 1, 1, 1);
                } else {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_pipe_layout,
                        0,
                        &[self.ds_rmsnorm_x_to_normed],
                        &[],
                    );
                    let pc_fn = RmsNormPushConstants {
                        d_model: d as u32,
                        eps: self.cfg.eps,
                        _pad0: lo.ffn_norm_offset_f32,
                        _pad1: 0,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.rmsnorm_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_fn),
                    );
                    dev.cmd_dispatch(cmd, 1, 1, 1);
                }

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 9. GPU Router GEMV + Softmax + Top-K Selection (uses unrotated normed_buf)
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.router_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.router_pipe_layout,
                    0,
                    &[self.ds_router],
                    &[],
                );
                let pc_router = MoeRouterTopkPushConstants {
                    layer_idx: l as u32,
                    d_model: d as u32,
                    n_experts: n_experts as u32,
                    top_k: top_k as u32,
                    norm_topk_prob: if self.cfg.norm_topk_prob { 1 } else { 0 },
                    routed_scale: self.cfg.routed_scale * self.cfg.residual_scale,
                    gate_u32_len: l_gate_u32,
                    up_u32_len: l_up_u32,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.router_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_router),
                );
                dev.cmd_dispatch(cmd, 1, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                if self.cfg.is_clifford3 && !fuse_rmsnorm_d {
                    record_dyadic_fwht_dispatches_batched(
                        &self.device,
                        cmd,
                        self.fwht_pipe_layout,
                        self.fwht_pipeline,
                        self.ds_fwht_normed,
                        d,
                        d_padded,
                        self.cfg.versor_seed,
                        1,
                    );
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );
                }

                // Strata Engine v2 (Partial-VRAM Async Dual-GPU/Host Overlap):
                // If layer `l` has offloaded DRAM experts, pause cmd_a right after Router+FWHT,
                // copy only the ~8 KiB activation + 128 B routing table to host RAM, kick GPU
                // hot experts asynchronously on cmd_b, evaluate cold DRAM misses concurrently on
                // host, and fuse `host_moe_add_buf` into `x_buf` at the start of the next cmd_a.
                let is_partial_layer = self.layer_has_offload.read()[l];
                let mut cold_misses_buf: [(usize, f32); 32] = [(0, 0.0); 32];
                let mut n_cold: usize = 0;
                let mut run_gpu_moe = true;

                if is_partial_layer {
                    let norm_copy_bytes = (gemv_d_cols as u64) * 4;
                    let ae_copy_bytes = (top_k as u64) * 16;
                    let pre_xfer = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[pre_xfer],
                        &[],
                        &[],
                    );
                    let r_norm = vk::BufferCopy::default().size(norm_copy_bytes);
                    dev.cmd_copy_buffer(
                        cmd,
                        gemv_in_normed_buf,
                        self.host_normed_buf.buffer,
                        &[r_norm],
                    );
                    let r_ae = vk::BufferCopy::default().size(ae_copy_bytes);
                    dev.cmd_copy_buffer(
                        cmd,
                        self.active_experts_buf,
                        self.host_active_exp_buf.buffer,
                        &[r_ae],
                    );
                    let post_xfer = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ);
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[post_xfer],
                        &[],
                        &[],
                    );
                    if record_ts {
                        if let Some(pool) = self.timestamp_pool {
                            dev.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                                pool,
                                1,
                            );
                        }
                    }
                    dev.end_command_buffer(cmd)
                        .map_err(|e| format!("end_command_buffer (partial attn): {}", e))?;
                    let t_pre = if prof || silicon_prof || stage_prof {
                        Some(std::time::Instant::now())
                    } else {
                        None
                    };
                    self.device.submit_and_wait(cmd, self.fence, 5_000_000_000)?;
                    if let Some(t0) = t_pre {
                        prof_gpu_pre_ns += t0.elapsed().as_nanos() as u64;
                    }
                    if record_ts {
                        if let Some(pool) = self.timestamp_pool {
                            let hw_ns = self.device.read_timestamp_delta_ns(pool, 0);
                            prof_dgpu_shader_ns += hw_ns;
                            prof_gpu_pre_hw_ns += hw_ns;
                            if stage_prof {
                                for k in sdpa_batch_start..=l {
                                    prof_sdpa_hw_ns += self
                                        .device
                                        .read_timestamp_delta_ns(pool, (4 + k * 2) as u32);
                                }
                                sdpa_batch_start = l + 1;
                            }
                        }
                    }

                    let mut vram_hits = 0usize;
                    if let Some(ae_bytes) = self.host_active_exp_buf.as_mapped_slice() {
                        let ae_u32: &[u32] = bytemuck::cast_slice(&ae_bytes[..ae_copy_bytes as usize]);
                        for k in 0..top_k {
                            let base = k * 4;
                            if ae_u32[base] == SLOT_OFFLOAD_SENTINEL {
                                if n_cold < cold_misses_buf.len() {
                                    cold_misses_buf[n_cold] =
                                        (ae_u32[base + 1] as usize, f32::from_bits(ae_u32[base + 3]));
                                    n_cold += 1;
                                }
                            } else {
                                vram_hits += 1;
                            }
                        }
                    }
                    if prof || silicon_prof {
                        prof_partial_layers += 1;
                        if n_cold == 0 {
                            prof_zero_cold_splits += 1;
                        }
                        prof_cold_count += n_cold;
                        prof_vram_count += vram_hits;
                        if is_e8_layer {
                            prof_vram_e8_count += vram_hits;
                        }
                        prof_max_cold_in_layer = prof_max_cold_in_layer.max(n_cold as u32);
                        prof_cold_hist[n_cold.min(15)] += 1;
                    }

                    run_gpu_moe = vram_hits > 0;
                    if n_cold == 0 {
                        // WS-1B Zero-Split Fast Path: 0 cold misses on this partial layer!
                        // Re-open primary `cmd` directly so Gate/Up/SiLU/Down merges seamlessly
                        // with Layer `l+1` (eliminating an extra vkQueueSubmit + vkWaitForFences).
                        cmd = self.command_buffer;
                        dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                            .map_err(|e| format!("reset_command_buffer (zero-cold): {}", e))?;
                        let begin_zc = vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                        dev.begin_command_buffer(cmd, &begin_zc)
                            .map_err(|e| format!("begin_command_buffer (zero-cold): {}", e))?;
                        if record_ts {
                            if let Some(pool) = self.timestamp_pool {
                                dev.cmd_reset_query_pool(cmd, pool, 0, 2);
                                dev.cmd_write_timestamp(
                                    cmd,
                                    vk::PipelineStageFlags::TOP_OF_PIPE,
                                    pool,
                                    0,
                                );
                            }
                        }
                    } else if run_gpu_moe {
                        cmd = self.command_buffer_b;
                        dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                            .map_err(|e| format!("reset_command_buffer_b: {}", e))?;
                        let begin_b = vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                        dev.begin_command_buffer(cmd, &begin_b)
                            .map_err(|e| format!("begin_command_buffer_b: {}", e))?;
                        if record_ts {
                            if let Some(pool) = self.timestamp_pool {
                                dev.cmd_reset_query_pool(cmd, pool, 2, 2);
                                dev.cmd_write_timestamp(
                                    cmd,
                                    vk::PipelineStageFlags::TOP_OF_PIPE,
                                    pool,
                                    2,
                                );
                            }
                        }
                    }
                } else if silicon_prof {
                    prof_vram_count += top_k;
                    if is_e8_layer {
                        prof_vram_e8_count += top_k;
                    }
                }

                // 10. Batched Multi-Expert Gate + Up Projections (all VRAM-resident top_k experts)
                if run_gpu_moe {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, l_moe_gu_pipe);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    l_moe_gu_layout,
                    0,
                    &[self.ds_moe_gate_up],
                    &[],
                );
                let pc_moe_gu = MoeBatchedPushConstants {
                    d_model: gemv_d_cols,
                    n_ff: n_ff as u32,
                    top_k: top_k as u32,
                    quant_type: l_quant_type,
                };
                dev.cmd_push_constants(
                    cmd,
                    l_moe_gu_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_moe_gu),
                );
                dev.cmd_dispatch(cmd, wg_nff, top_k as u32, 2);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 11. Batched SwiGLU Activation (fused with FWHT -> act_rot_buf for Clifford3)
                if fuse_silu_ff {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.silu_fwht_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.silu_fwht_pipe_layout,
                        0,
                        &[self.ds_moe_silu_fwht],
                        &[],
                    );
                    let pc_silu_fwht = SiluMulFwhtPushConstants {
                        orig_dim: n_ff as u32,
                        padded_dim: ff_padded as u32,
                        block_size: block_ff as u32,
                        mask_offset_u32: self.rademacher_mask_ff_off,
                        norm_factor: norm_ff,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.silu_fwht_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_silu_fwht),
                    );
                    dev.cmd_dispatch(cmd, (ff_padded / block_ff) as u32, top_k as u32, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );
                } else {
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.silu_pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.silu_pipe_layout,
                        0,
                        &[self.ds_moe_silu],
                        &[],
                    );
                    let pc_silu = SiluMulPushConstants {
                        num_elements: (top_k * n_ff) as u32,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.silu_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_silu),
                    );
                    dev.cmd_dispatch(cmd, wg_silu, 1, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );

                    if self.cfg.is_clifford3 {
                        record_dyadic_fwht_dispatches_batched(
                            &self.device,
                            cmd,
                            self.fwht_pipe_layout,
                            self.fwht_pipeline,
                            self.ds_fwht_act,
                            n_ff,
                            ff_padded,
                            self.cfg.versor_seed,
                            top_k as u32,
                        );
                        dev.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[compute_barrier],
                            &[],
                            &[],
                        );
                    }
                }

                // 12. Batched Multi-Expert Down Projection + Fused Residual Add into x_buf
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, l_moe_down_pipe);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    l_moe_down_layout,
                    0,
                    &[self.ds_moe_down],
                    &[],
                );
                let pc_moe_down = MoeBatchedPushConstants {
                    d_model: d as u32,
                    n_ff: moe_ff_cols,
                    top_k: top_k as u32,
                    quant_type: l_quant_type,
                };
                dev.cmd_push_constants(
                    cmd,
                    l_moe_down_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_moe_down),
                );
                dev.cmd_dispatch(cmd, wg_d, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );
                } // end if run_gpu_moe

                if is_partial_layer && n_cold > 0 {
                    let is_coexec = run_gpu_moe;
                    let t_overlap = if silicon_prof && is_coexec {
                        Some(std::time::Instant::now())
                    } else {
                        None
                    };
                    // Kick GPU hot VRAM experts asynchronously so host/iGPU computes cold misses in parallel!
                    if run_gpu_moe {
                        if record_ts {
                            if let Some(pool) = self.timestamp_pool {
                                dev.cmd_write_timestamp(
                                    cmd,
                                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                                    pool,
                                    3,
                                );
                            }
                        }
                        dev.end_command_buffer(cmd)
                            .map_err(|e| format!("end_command_buffer_b: {}", e))?;
                        self.device.submit_async(cmd, self.fence_b)?;
                    }

                    let t_hc = if prof || silicon_prof || stage_prof {
                        Some(std::time::Instant::now())
                    } else {
                        None
                    };
                    let norm_floats = gemv_d_cols as usize;
                    if let (Some(norm_bytes), Some(add_bytes)) = (
                        self.host_normed_buf.as_mapped_slice(),
                        self.host_moe_add_buf.as_mapped_slice(),
                    ) {
                        let norm_slice: &[f32] =
                            bytemuck::cast_slice(&norm_bytes[..norm_floats * 4]);
                        let add_mut: &mut [f32] = std::slice::from_raw_parts_mut(
                            add_bytes.as_ptr() as *mut f32,
                            d,
                        );
                        add_mut.fill(0.0);
                        eval_cold_experts(l, norm_slice, &cold_misses_buf[..n_cold], add_mut);
                    }
                    if let Some(t0) = t_hc {
                        let hc_ns = t0.elapsed().as_nanos() as u64;
                        prof_host_cold_ns += hc_ns;
                        if is_coexec {
                            prof_overlap_cold_ns += hc_ns;
                        }
                    }

                    if run_gpu_moe {
                        let t_wb = if prof || silicon_prof || stage_prof {
                            Some(std::time::Instant::now())
                        } else {
                            None
                        };
                        self.device.wait_fence(self.fence_b, 5_000_000_000)?;
                        if let Some(t0) = t_wb {
                            prof_gpu_overlap_wait_ns += t0.elapsed().as_nanos() as u64;
                        }
                        if record_ts {
                            if let Some(pool) = self.timestamp_pool {
                                let hw_ns = self.device.read_timestamp_delta_ns(pool, 2);
                                prof_dgpu_shader_ns += hw_ns;
                                prof_dgpu_hot_moe_hw_ns += hw_ns;
                            }
                        }
                    }
                    if let Some(t0) = t_overlap {
                        prof_overlap_wall_ns += t0.elapsed().as_nanos() as u64;
                    }

                    // Re-open primary command buffer for residual merge + subsequent layers/LM head
                    cmd = self.command_buffer;
                    dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                        .map_err(|e| format!("reset_command_buffer (post-partial): {}", e))?;
                    let begin_next = vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                    dev.begin_command_buffer(cmd, &begin_next)
                        .map_err(|e| format!("begin_command_buffer (post-partial): {}", e))?;
                    if record_ts {
                        if let Some(pool) = self.timestamp_pool {
                            dev.cmd_reset_query_pool(cmd, pool, 0, 2);
                            dev.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::TOP_OF_PIPE,
                                pool,
                                0,
                            );
                        }
                    }

                    {
                        dev.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::HOST,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[host_in_barrier],
                            &[],
                            &[],
                        );
                        dev.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.vec_add_pipeline,
                        );
                        dev.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.vec_add_pipe_layout,
                            0,
                            &[self.ds_vec_add_host_to_x],
                            &[],
                        );
                        let pc_add = VecAddPushConstants {
                            num_elements: d as u32,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        };
                        dev.cmd_push_constants(
                            cmd,
                            self.vec_add_pipe_layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            bytemuck::bytes_of(&pc_add),
                        );
                        dev.cmd_dispatch(cmd, (d as u32).div_ceil(64), 1, 1);
                        dev.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[compute_barrier],
                            &[],
                            &[],
                        );
                    }
                }
            }

            if compute_logits {
                // 13. Final Output RMSNorm: x_buf -> normed_buf (or fused -> normed_rot_buf)
                let lm_is_clifford = matches!(self.cfg.lm_head_quant_type, 6 | 7 | 9);
                let fuse_lm_rmsnorm = lm_is_clifford && block_d <= 2048;
                let use_c3_lm = lm_is_clifford
                    && (self.cfg.lm_head_quant_type == 9 || d_padded <= 2048)
                    && (self.cfg.lm_head_quant_type != 6 || (self.lm_head_offset_u32 & 3) == 0);
                let lm_cols = if fuse_lm_rmsnorm {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_fwht_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_fwht_pipe_layout,
                        0,
                        &[self.ds_rmsnorm_fwht_x],
                        &[],
                    );
                    let pc_on = RmsNormFwhtPushConstants {
                        orig_dim: d as u32,
                        padded_dim: d_padded as u32,
                        block_size: block_d as u32,
                        gamma_offset_f32: self.output_norm_offset_f32,
                        eps: self.cfg.eps,
                        norm_factor: norm_d,
                        emit_plain: 0,
                        mask_offset_u32: self.rademacher_mask_d_off,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.rmsnorm_fwht_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_on),
                    );
                    dev.cmd_dispatch(cmd, 1, 1, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );
                    d_padded as u32
                } else {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_pipe_layout,
                        0,
                        &[self.ds_rmsnorm_x_to_normed],
                        &[],
                    );
                    let pc_on = RmsNormPushConstants {
                        d_model: d as u32,
                        eps: self.cfg.eps,
                        _pad0: self.output_norm_offset_f32,
                        _pad1: 0,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.rmsnorm_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_on),
                    );
                    dev.cmd_dispatch(cmd, 1, 1, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );

                    if lm_is_clifford {
                        record_dyadic_fwht_dispatches_batched(
                            &self.device,
                            cmd,
                            self.fwht_pipe_layout,
                            self.fwht_pipeline,
                            self.ds_fwht_normed,
                            d,
                            d_padded,
                            self.cfg.versor_seed,
                            1,
                        );
                        dev.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[compute_barrier],
                            &[],
                            &[],
                        );
                        d_padded as u32
                    } else {
                        d as u32
                    }
                };

                // 14. LM Head Projection (vocab_size x d_model): normed_buf/normed_rot_buf -> logits_buf
                let (lm_pipe, lm_layout) = if use_c3_lm {
                    (self.c3_gemv_pipeline, self.c3_gemv_pipe_layout)
                } else {
                    (self.gemv_pipeline, self.gemv_pipe_layout)
                };
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, lm_pipe);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    lm_layout,
                    0,
                    &[self.ds_gemv_lm_head],
                    &[],
                );
                let pc_lm = TriAttractorPushConstants {
                    d_model: lm_cols,
                    n_rows: self.cfg.vocab_size as u32,
                    quant_type: self.cfg.lm_head_quant_type,
                    routing_weight: 1.0,
                    out_offset: 0,
                    weights_offset_u32: self.lm_head_offset_u32,
                    accumulate: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    lm_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_lm),
                );
                let wg_vocab = (self.cfg.vocab_size as u32).div_ceil(4);
                dev.cmd_dispatch(cmd, wg_vocab, 1, 1);
            }

            // Host-read barrier for logits_buf and trace_ids_buf
            let host_out_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[host_out_barrier],
                &[],
                &[],
            );

            if record_ts {
                if let Some(pool) = self.timestamp_pool {
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 1);
                }
            }

            dev.end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer: {}", e))?;

            if allow_prerecord {
                self.prerecord_ready.lock()[prerecord_slot] = true;
            }
            } // end if needs_record

            // Single submit + single fence wait for the entire forward pass under `queue_lock`.
            let t_tail = if prof || silicon_prof || stage_prof {
                Some(std::time::Instant::now())
            } else {
                None
            };
            self.device.submit_and_wait(cmd, self.fence, 5_000_000_000)?;
            let tail_submit_wait_ns = t_tail.map(|t0| t0.elapsed().as_nanos() as u64).unwrap_or(0);
            let mut tail_dgpu_hw_ns = 0u64;
            if record_ts {
                if let Some(pool) = self.timestamp_pool {
                    tail_dgpu_hw_ns = self.device.read_timestamp_delta_ns(pool, 0);
                    prof_dgpu_shader_ns += tail_dgpu_hw_ns;
                    if stage_prof {
                        for k in sdpa_batch_start..self.cfg.n_layers {
                            prof_sdpa_hw_ns += self
                                .device
                                .read_timestamp_delta_ns(pool, (4 + k * 2) as u32);
                        }
                    }
                }
            }
            if silicon_prof {
                if let Some(t_all) = t_tok_start {
                    let wall_total_ns = t_all.elapsed().as_nanos() as u64;
                    let kv_read_bytes = (self.cfg.n_layers as u64)
                        * 2
                        * (self.cfg.kv_cache_mode.row_bytes(kv_dim) as u64)
                        * ((pos + 1) as u64);
                    let dense_read = if compute_logits {
                        self.dense_weights_bytes
                    } else {
                        (self.lm_head_offset_u32 as u64) * 4
                    } + self.routers_bytes;
                    let vram_primary_hits = prof_vram_count.saturating_sub(prof_vram_e8_count);
                    let e8_exp_b = if self.cfg.e8_expert_bytes > 0 {
                        self.cfg.e8_expert_bytes
                    } else {
                        self.expert_bytes
                    };
                    let active_bytes_dgpu = dense_read
                        + kv_read_bytes
                        + (vram_primary_hits as u64) * self.expert_bytes
                        + (prof_vram_e8_count as u64) * e8_exp_b;
                    let cold_exp_b = self
                        .cold_expert_bytes
                        .load(std::sync::atomic::Ordering::Relaxed);
                    let active_bytes_cold = (prof_cold_count as u64) * cold_exp_b;
                    self.silicon_samples.lock().push(SiliconTokenSample {
                        pos,
                        wall_total_ns,
                        dgpu_shader_ns: prof_dgpu_shader_ns,
                        dgpu_pre_split_hw_ns: prof_gpu_pre_hw_ns,
                        dgpu_pre_split_wall_ns: prof_gpu_pre_ns,
                        dgpu_hot_moe_hw_ns: prof_dgpu_hot_moe_hw_ns,
                        igpu_shader_ns: 0,
                        cold_host_wall_ns: prof_host_cold_ns,
                        overlap_cold_wall_ns: prof_overlap_cold_ns,
                        overlap_wall_ns: prof_overlap_wall_ns,
                        overlap_wait_ns: prof_gpu_overlap_wait_ns,
                        partial_layers: prof_partial_layers,
                        wasted_zero_cold_splits: prof_zero_cold_splits,
                        vram_hits: prof_vram_count as u32,
                        cold_misses: prof_cold_count as u32,
                        max_cold_misses_in_layer: prof_max_cold_in_layer,
                        cold_misses_hist: prof_cold_hist,
                        kv_read_bytes,
                        active_bytes_dgpu,
                        active_bytes_cold,
                        uma_cold_hits: 0,
                        active_bytes_uma: 0,
                        active_bytes_nvme: 0,
                        tail_submit_wait_ns,
                        tail_dgpu_hw_ns,
                    });
                }
            }
            if stage_prof {
                if let Some(t_all) = t_tok_start {
                    let total_ms = t_all.elapsed().as_secs_f64() * 1e3;
                    let dgpu_hw_ms = prof_dgpu_shader_ns as f64 * 1e-6;
                    let sdpa_hw_ms = prof_sdpa_hw_ns as f64 * 1e-6;
                    let hot_moe_hw_ms = prof_dgpu_hot_moe_hw_ns as f64 * 1e-6;
                    let tail_hw_ms = tail_dgpu_hw_ns as f64 * 1e-6;
                    let dense_other_hw_ms = (dgpu_hw_ms - sdpa_hw_ms - hot_moe_hw_ms - tail_hw_ms).max(0.0);
                    let pre_wall_ms = prof_gpu_pre_ns as f64 * 1e-6;
                    let pre_hw_ms = prof_gpu_pre_hw_ns as f64 * 1e-6;
                    let host_cold_ms = prof_host_cold_ns as f64 * 1e-6;
                    let ov_wait_ms = prof_gpu_overlap_wait_ns as f64 * 1e-6;
                    let pcie_rec_ms = (total_ms - pre_hw_ms - host_cold_ms - ov_wait_ms - tail_hw_ms).max(0.0);
                    if pos % 8 == 7 || pos < 4 {
                        eprintln!(
                            "[STAGE_DECODE pos={:5}] total={:6.2}ms | dgpu_hw={:5.2}ms (SDPA={:5.2}ms [{:4.1}%], dense_other={:5.2}ms, hot_moe={:4.2}ms, tail={:4.2}ms) | pre_wall={:5.2}ms | host_cold={:5.2}ms | ov_wait={:4.2}ms | sync_rec_ovh={:5.2}ms",
                            pos,
                            total_ms,
                            dgpu_hw_ms,
                            sdpa_hw_ms,
                            100.0 * sdpa_hw_ms / total_ms.max(1e-6),
                            dense_other_hw_ms,
                            hot_moe_hw_ms,
                            tail_hw_ms,
                            pre_wall_ms,
                            host_cold_ms,
                            ov_wait_ms,
                            pcie_rec_ms,
                        );
                    }
                }
            }
            if prof {
                if let (Some(t0), Some(t_all)) = (t_tail, t_tok_start) {
                    let tail_ms = t0.elapsed().as_secs_f64() * 1e3;
                    let total_ms = t_all.elapsed().as_secs_f64() * 1e3;
                    if pos % 8 == 7 || pos < 4 {
                        eprintln!(
                            "[STRATA_PROF pos={:3}] total={:.2}ms | gpu_pre={:.2}ms | host_cold={:.2}ms ({} misses, {} vram) | gpu_overlap_wait={:.2}ms | gpu_tail={:.2}ms",
                            pos,
                            total_ms,
                            prof_gpu_pre_ns as f64 * 1e-6,
                            prof_host_cold_ns as f64 * 1e-6,
                            prof_cold_count,
                            prof_vram_count,
                            prof_gpu_overlap_wait_ns as f64 * 1e-6,
                            tail_ms,
                        );
                    }
                }
            }

            if compute_logits && out_logits.len() >= self.cfg.vocab_size {
                std::ptr::copy_nonoverlapping(
                    self.logits_ptr as *const f32,
                    out_logits.as_mut_ptr(),
                    self.cfg.vocab_size,
                );
            }

            let n_trace = self.cfg.n_layers * self.cfg.top_k;
            if out_trace_ids.len() >= n_trace {
                std::ptr::copy_nonoverlapping(
                    self.trace_ids_ptr as *const u32,
                    out_trace_ids.as_mut_ptr(),
                    n_trace,
                );
            }
        }

        Ok(())
    }

    /// Executes a batched causal prefill chunk (`1 <= batch_size <= MAX_PREFILL_BATCH`) across
    /// all layers inside a SINGLE Vulkan command buffer submission.
    ///
    /// Uses `asym64_gemm_batched` (TILE_M = 8 tokens x 4 rows, K-tiled) for Q/K/V/O projections
    /// so each quantized weight block is fetched once from VRAM per 8 tokens, and dispatches
    /// RMSNorm, QK-Norm, RoPE, FP16 KV-Store, Causal FlashAttention SDPA, Router Top-K, and
    /// MoE Gate/Up/SiLU/Down concurrently across all tokens in the chunk.
    pub fn forward_prefill_chunk(
        &self,
        x_embds: &[f32],
        start_pos: usize,
        batch_size: usize,
    ) -> Result<(), String> {
        self.forward_prefill_chunk_hybrid(x_embds, start_pos, batch_size, |_, _, _, _, _| {})
    }

    /// Executes a batched causal prefill chunk (`1 <= batch_size <= MAX_PREFILL_BATCH`) across
    /// 100%-VRAM or Partial-VRAM (Strata Engine v2) graphs, overlapping GPU `TILE_M=8` grouped
    /// GEMM for VRAM-hot experts with host grouped evaluation for DRAM-offloaded misses.
    pub fn forward_prefill_chunk_hybrid<F>(
        &self,
        x_embds: &[f32],
        start_pos: usize,
        batch_size: usize,
        mut eval_cold_batch: F,
    ) -> Result<(), String>
    where
        F: FnMut(usize, usize, &[f32], &[[u32; 4]], &mut [f32]),
    {
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let n_ff = self.cfg.n_ff_exp;
        let top_k = self.cfg.top_k;
        let n_experts = self.cfg.n_experts;

        if batch_size == 0 || batch_size > MAX_PREFILL_BATCH {
            return Err(format!(
                "batch_size {} out of range 1..={}",
                batch_size, MAX_PREFILL_BATCH
            ));
        }
        if x_embds.len() < batch_size * d {
            return Err(format!(
                "x_embds length {} < batch_size * d_model ({})",
                x_embds.len(),
                batch_size * d
            ));
        }
        if start_pos + batch_size > self.cfg.max_seq_len {
            return Err(format!(
                "prefill range {}..{} exceeds max_seq_len {}",
                start_pos,
                start_pos + batch_size,
                self.cfg.max_seq_len
            ));
        }

        // Copy all `batch_size` token embeddings into host-mapped x_buf in one contiguous transfer
        unsafe {
            std::ptr::copy_nonoverlapping(
                x_embds.as_ptr() as *const u8,
                self.x_ptr,
                batch_size * d * std::mem::size_of::<f32>(),
            );
        }

        let dev = &self.device.device;
        let mut cmd = self.command_buffer;
        let gemv_in_normed_buf = if self.cfg.is_clifford3 {
            self.normed_rot_buf
        } else {
            self.normed_buf
        };
        let batch_u32 = batch_size as u32;
        let batch_tiles = batch_u32.div_ceil(8);
        let sdpa_gqa_tiles = ((batch_size * (nh / nkv.max(1))) as u32).div_ceil(16);
        let tiled_workgroups = (nkv as u32).saturating_mul(sdpa_gqa_tiles);
        let seq_len_est = start_pos.saturating_add(batch_size);
        // Keep Q-tiled FA2 prefill for large/cold batches where it saturates the GPU and
        // amortizes KV reads; for short incremental turns deep in long context, dispatch
        // multi-warp per-(head, token) SDPA (`nh * batch_size` workgroups, 1 final barrier)
        // instead of stalling on a handful of long serial KV loops.
        let use_tiled_prefill_sdpa = batch_size >= 4
            && !(seq_len_est >= 2048
                && tiled_workgroups < 64
                && nh * batch_size >= (tiled_workgroups as usize) * 4)
            && nh.is_multiple_of(nkv)
            && match self.cfg.kv_cache_mode {
                KvCacheMode::Fp16 => hd <= 128,
                KvCacheMode::Q8 | KvCacheMode::TurboQuant => hd == 64 || hd == 128,
            };
        let use_grouped_moe = batch_size >= 4 && n_experts <= 256;
        let max_moe_tiles = ((batch_size * top_k) / 8 + n_experts)
            .min(batch_size * top_k)
            .max(1) as u32;
        let wg_res_reduce = ((d / 4) as u32).div_ceil(64);

        let compute_barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        static PROFILE_STAGE_PF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let stage_prof = *PROFILE_STAGE_PF.get_or_init(|| {
            std::env::var("VERSORC_STAGE_PROFILE")
                .is_ok_and(|v| !v.is_empty() && v != "0")
        });
        let record_ts = stage_prof && self.timestamp_pool.is_some();
        let t_chunk_start = if stage_prof {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut pf_dgpu_pre_hw_ns = 0u64;
        let mut pf_dgpu_pre_wall_ns = 0u64;
        let mut pf_sdpa_hw_ns = 0u64;
        let mut pf_dgpu_moe_hw_ns = 0u64;
        let mut pf_host_cold_ns = 0u64;
        let mut pf_ov_wait_ns = 0u64;
        let mut pf_sdpa_batch_start = 0usize;

        unsafe {
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {}", e))?;

            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            dev.begin_command_buffer(cmd, &begin)
                .map_err(|e| format!("begin_command_buffer: {}", e))?;

            if record_ts {
                if let Some(pool) = self.timestamp_pool {
                    dev.cmd_reset_query_pool(cmd, pool, 0, (4 + self.cfg.n_layers * 2) as u32);
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
                }
            }

            let host_in_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::HOST_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[host_in_barrier],
                &[],
                &[],
            );

            let wg_d = (d as u32).div_ceil(4);
            let wg_q_8 = (q_dim as u32).div_ceil(8);
            let wg_kv_8 = (kv_dim as u32).div_ceil(8);
            let wg_d_8 = (d as u32).div_ceil(8);
            let wg_nff_8 = (n_ff as u32).div_ceil(8);
            let wg_rope_q = ((nh * (hd / 2)) as u32).div_ceil(64);
            let wg_rope_k = ((nkv * (hd / 2)) as u32).div_ceil(64);
            let wg_kv_store = match self.cfg.kv_cache_mode {
                KvCacheMode::Fp16 => ((kv_dim / 2) as u32).div_ceil(64),
                KvCacheMode::Q8 | KvCacheMode::TurboQuant => (kv_dim / 64) as u32,
            };
            let wg_nff = (n_ff as u32).div_ceil(4);
            let total_silu_elems = (batch_size * top_k * n_ff) as u32;
            let wg_silu = total_silu_elems.div_ceil(64);
            let sdpa_scale = self
                .cfg
                .attention_scale
                .unwrap_or_else(|| 1.0f32 / (hd as f32).sqrt());
            let layer_quant_type: u32 = if self.cfg.layer_quant_type != 0 {
                self.cfg.layer_quant_type
            } else if self.cfg.is_clifford3 {
                6
            } else {
                5
            };
            let d_padded = d.div_ceil(128) * 128;
            let q_padded = q_dim.div_ceil(128) * 128;
            let ff_padded = n_ff.div_ceil(128) * 128;
            let gemv_d_cols = if self.cfg.is_clifford3 { d_padded } else { d } as u32;
            let gemv_q_cols = if self.cfg.is_clifford3 {
                q_padded
            } else {
                q_dim
            } as u32;
            let moe_ff_cols = if self.cfg.is_clifford3 {
                ff_padded
            } else {
                n_ff
            } as u32;
            let block_d = clifford3_dyadic_block_size(d_padded);
            let block_q = clifford3_dyadic_block_size(q_padded);
            let block_ff = clifford3_dyadic_block_size(ff_padded);
            let norm_d = 1.0f32 / (block_d as f32).sqrt();
            let norm_q = 1.0f32 / (block_q as f32).sqrt();
            let norm_ff = 1.0f32 / (block_ff as f32).sqrt();
            let fuse_rmsnorm_d = self.cfg.is_clifford3 && block_d <= 2048;
            let fuse_silu_ff = self.cfg.is_clifford3 && block_ff <= 2048;
            let fuse_sdpa_ctx = self.cfg.is_clifford3
                && self.cfg.kv_cache_mode == KvCacheMode::Fp16
                && q_padded == q_dim
                && block_q <= 2048
                && block_q.is_multiple_of(hd)
                && q_dim.is_multiple_of(block_q);
            let (qkn_q_heads, qkn_q_dim, qkn_k_heads, qkn_k_dim) = if self.cfg.qk_norm_per_head {
                (nh as u32, hd as u32, nkv as u32, hd as u32)
            } else {
                (1u32, q_dim as u32, 1u32, kv_dim as u32)
            };
            let use_c3_moe_gu = self.cfg.is_clifford3 && d_padded <= 2048 && self.c3_moe_aligned;
            let use_c3_moe_down = self.cfg.is_clifford3 && ff_padded <= 2048 && self.c3_moe_aligned;
            let (moe_gu_pipe, moe_gu_layout) = if use_c3_moe_gu {
                (self.c3_moe_gate_up_pipeline, self.c3_moe_gate_up_pipe_layout)
            } else {
                (self.moe_gate_up_pipeline, self.moe_gate_up_pipe_layout)
            };
            let (moe_down_pipe, moe_down_layout) = if use_c3_moe_down {
                (self.c3_moe_down_pipeline, self.c3_moe_down_pipe_layout)
            } else {
                (self.moe_down_pipeline, self.moe_down_pipe_layout)
            };
            let (dense_gemm_pipe, dense_gemm_layout) =
                if self.cfg.is_clifford3 && self.c3_dense_aligned {
                    (
                        self.c3_gemm_batched_pipeline,
                        self.c3_gemm_batched_pipe_layout,
                    )
                } else {
                    (self.gemm_batched_pipeline, self.gemm_batched_pipe_layout)
                };
            let (grp_gu_pipe, grp_gu_layout) = if self.cfg.is_clifford3 && self.c3_moe_aligned {
                (
                    self.c3_moe_grouped_gate_up_pipeline,
                    self.c3_moe_grouped_gate_up_pipe_layout,
                )
            } else {
                (
                    self.moe_grouped_gate_up_pipeline,
                    self.moe_grouped_gate_up_pipe_layout,
                )
            };
            let (grp_down_pipe, grp_down_layout) = if self.cfg.is_clifford3 && self.c3_moe_aligned {
                (
                    self.c3_moe_grouped_down_pipeline,
                    self.c3_moe_grouped_down_pipe_layout,
                )
            } else {
                (
                    self.moe_grouped_down_pipeline,
                    self.moe_grouped_down_pipe_layout,
                )
            };

            for l in 0..self.cfg.n_layers {
                let lo = &self.layer_offsets[l];
                let is_e8_layer = self.cfg.e8_start_layer.is_some_and(|s| l >= s)
                    && self.e8_moe_gate_up.is_some()
                    && self.e8_moe_down.is_some()
                    && self.e8_moe_grouped_gate_up.is_some()
                    && self.e8_moe_grouped_down.is_some();
                let (l_gate_u32, l_up_u32, l_quant_type) = if is_e8_layer {
                    (self.cfg.e8_gate_u32_len, self.cfg.e8_up_u32_len, 10u32)
                } else {
                    (self.cfg.gate_u32_len, self.cfg.up_u32_len, layer_quant_type)
                };
                let (l_moe_gu_pipe, l_moe_gu_layout) = if is_e8_layer {
                    let (_, pl, pipe) = self.e8_moe_gate_up.unwrap();
                    (pipe, pl)
                } else {
                    (moe_gu_pipe, moe_gu_layout)
                };
                let (l_moe_down_pipe, l_moe_down_layout) = if is_e8_layer {
                    let (_, pl, pipe) = self.e8_moe_down.unwrap();
                    (pipe, pl)
                } else {
                    (moe_down_pipe, moe_down_layout)
                };
                let (l_grp_gu_pipe, l_grp_gu_layout) = if is_e8_layer {
                    let (_, pl, pipe) = self.e8_moe_grouped_gate_up.unwrap();
                    (pipe, pl)
                } else {
                    (grp_gu_pipe, grp_gu_layout)
                };
                let (l_grp_down_pipe, l_grp_down_layout) = if is_e8_layer {
                    let (_, pl, pipe) = self.e8_moe_grouped_down.unwrap();
                    (pipe, pl)
                } else {
                    (grp_down_pipe, grp_down_layout)
                };

                // 1. Batched Attention Pre-RMSNorm: x_buf[B, d] -> normed_buf / normed_rot_buf
                if fuse_rmsnorm_d {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_fwht_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_fwht_pipe_layout,
                        0,
                        &[self.ds_rmsnorm_fwht_x],
                        &[],
                    );
                    let pc_an = RmsNormFwhtPushConstants {
                        orig_dim: d as u32,
                        padded_dim: d_padded as u32,
                        block_size: block_d as u32,
                        gamma_offset_f32: lo.attn_norm_offset_f32,
                        eps: self.cfg.eps,
                        norm_factor: norm_d,
                        emit_plain: 0,
                        mask_offset_u32: self.rademacher_mask_d_off,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.rmsnorm_fwht_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_an),
                    );
                    dev.cmd_dispatch(cmd, 1, batch_u32, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );
                } else {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_pipe_layout,
                        0,
                        &[self.ds_rmsnorm_x_to_normed],
                        &[],
                    );
                    let pc_an = RmsNormPushConstants {
                        d_model: d as u32,
                        eps: self.cfg.eps,
                        _pad0: lo.attn_norm_offset_f32,
                        _pad1: 0,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.rmsnorm_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_an),
                    );
                    dev.cmd_dispatch(cmd, 1, batch_u32, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );

                    if self.cfg.is_clifford3 {
                        record_dyadic_fwht_dispatches_batched(
                            &self.device,
                            cmd,
                            self.fwht_pipe_layout,
                            self.fwht_pipeline,
                            self.ds_fwht_normed,
                            d,
                            d_padded,
                            self.cfg.versor_seed,
                            batch_u32,
                        );
                        dev.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[compute_barrier],
                            &[],
                            &[],
                        );
                    }
                }

                // 2. Concurrent Batched Q, K, V Projections via tiled GEMM (TILE_M = 8)
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, dense_gemm_pipe);

                // Q
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    dense_gemm_layout,
                    0,
                    &[self.ds_gemv_q],
                    &[],
                );
                let pc_q = TriAttractorPushConstants {
                    d_model: gemv_d_cols,
                    n_rows: q_dim as u32,
                    quant_type: layer_quant_type,
                    routing_weight: 1.0,
                    out_offset: 0,
                    weights_offset_u32: lo.wq_offset_u32,
                    accumulate: 0,
                    _pad2: batch_u32,
                };
                dev.cmd_push_constants(
                    cmd,
                    dense_gemm_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_q),
                );
                dev.cmd_dispatch(cmd, wg_q_8, batch_tiles, 1);

                // K
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    dense_gemm_layout,
                    0,
                    &[self.ds_gemv_k],
                    &[],
                );
                let pc_k = TriAttractorPushConstants {
                    d_model: gemv_d_cols,
                    n_rows: kv_dim as u32,
                    quant_type: layer_quant_type,
                    routing_weight: 1.0,
                    out_offset: 0,
                    weights_offset_u32: lo.wk_offset_u32,
                    accumulate: 0,
                    _pad2: batch_u32,
                };
                dev.cmd_push_constants(
                    cmd,
                    dense_gemm_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_k),
                );
                dev.cmd_dispatch(cmd, wg_kv_8, batch_tiles, 1);

                // V
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    dense_gemm_layout,
                    0,
                    &[self.ds_gemv_v],
                    &[],
                );
                let pc_v = TriAttractorPushConstants {
                    d_model: gemv_d_cols,
                    n_rows: kv_dim as u32,
                    quant_type: layer_quant_type,
                    routing_weight: 1.0,
                    out_offset: 0,
                    weights_offset_u32: lo.wv_offset_u32,
                    accumulate: 0,
                    _pad2: batch_u32,
                };
                dev.cmd_push_constants(
                    cmd,
                    dense_gemm_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_v),
                );
                dev.cmd_dispatch(cmd, wg_kv_8, batch_tiles, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 3. Optional Batched QK-Norm (supports both OLMoE full-vector & Qwen3 per-head)
                if self.cfg.has_qk_norm {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.qk_norm_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.qk_norm_pipe_layout,
                        0,
                        &[self.ds_qk_norm_q],
                        &[],
                    );
                    let pc_qkn_q = QkNormPushConstants {
                        n_heads: qkn_q_heads,
                        head_dim: qkn_q_dim,
                        eps: self.cfg.eps,
                        gamma_offset_f32: lo.q_norm_offset_f32,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.qk_norm_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_qkn_q),
                    );
                    dev.cmd_dispatch(cmd, qkn_q_heads, batch_u32, 1);

                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.qk_norm_pipe_layout,
                        0,
                        &[self.ds_qk_norm_k],
                        &[],
                    );
                    let pc_qkn_k = QkNormPushConstants {
                        n_heads: qkn_k_heads,
                        head_dim: qkn_k_dim,
                        eps: self.cfg.eps,
                        gamma_offset_f32: lo.k_norm_offset_f32,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.qk_norm_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_qkn_k),
                    );
                    dev.cmd_dispatch(cmd, qkn_k_heads, batch_u32, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );
                }

                // 4. Batched RoPE (pos = start_pos + tok_idx)
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.rope_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.rope_pipe_layout,
                    0,
                    &[self.ds_rope_q],
                    &[],
                );
                let pc_rope_q = RopePushConstants {
                    pos: start_pos as u32,
                    n_heads: nh as u32,
                    head_dim: hd as u32,
                    rope_theta: self.cfg.rope_theta,
                    is_neox: if self.cfg.is_neox { 1 } else { 0 },
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.rope_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_rope_q),
                );
                dev.cmd_dispatch(cmd, wg_rope_q, batch_u32, 1);

                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.rope_pipe_layout,
                    0,
                    &[self.ds_rope_k],
                    &[],
                );
                let pc_rope_k = RopePushConstants {
                    pos: start_pos as u32,
                    n_heads: nkv as u32,
                    head_dim: hd as u32,
                    rope_theta: self.cfg.rope_theta,
                    is_neox: if self.cfg.is_neox { 1 } else { 0 },
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.rope_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_rope_k),
                );
                dev.cmd_dispatch(cmd, wg_rope_k, batch_u32, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 5. Batched FP16 KV-Cache Store: positions start_pos..start_pos+batch_size
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.kv_store_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.kv_store_pipe_layout,
                    0,
                    &[self.ds_kv_store],
                    &[],
                );
                let pc_store = KvCacheStorePushConstants {
                    layer_idx: l as u32,
                    pos: start_pos as u32,
                    kv_dim: kv_dim as u32,
                    max_seq_len: self.cfg.max_seq_len as u32,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.kv_store_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_store),
                );
                dev.cmd_dispatch(cmd, wg_kv_store, batch_u32, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 6. Batched Causal FlashAttention SDPA: each tok_idx attends to 0..=(start_pos + tok_idx)
                if record_ts {
                    if let Some(pool) = self.timestamp_pool {
                        dev.cmd_write_timestamp(
                            cmd,
                            vk::PipelineStageFlags::TOP_OF_PIPE,
                            pool,
                            (4 + l * 2) as u32,
                        );
                    }
                }
                if use_tiled_prefill_sdpa {
                    // FlashAttention-2 Q-tiled prefill (Br=16, Bc=32): 16x less KV VRAM bandwidth!
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.sdpa_prefill_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.sdpa_prefill_pipe_layout,
                        0,
                        &[self.ds_sdpa],
                        &[],
                    );
                    let pc_sdpa = AttentionSdpaPushConstants {
                        layer_idx: l as u32,
                        pos: start_pos as u32,
                        nh: nh as u32,
                        nkv: nkv as u32,
                        head_dim: hd as u32,
                        max_seq_len: self.cfg.max_seq_len as u32,
                        scale: sdpa_scale,
                        _pad0: batch_u32,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.sdpa_prefill_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_sdpa),
                    );
                    dev.cmd_dispatch(cmd, nkv as u32, sdpa_gqa_tiles, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );

                    if self.cfg.is_clifford3 {
                        if block_q <= 2048 {
                            dev.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.fwht_static_mask_pipeline,
                            );
                            dev.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.fwht_static_mask_pipe_layout,
                                0,
                                &[self.ds_fwht_static_ctx],
                                &[],
                            );
                            let pc_fwht = SiluMulFwhtPushConstants {
                                orig_dim: q_dim as u32,
                                padded_dim: q_padded as u32,
                                block_size: block_q as u32,
                                mask_offset_u32: self.rademacher_mask_q_off,
                                norm_factor: norm_q,
                                _pad0: 0,
                                _pad1: 0,
                                _pad2: 0,
                            };
                            dev.cmd_push_constants(
                                cmd,
                                self.fwht_static_mask_pipe_layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                bytemuck::bytes_of(&pc_fwht),
                            );
                            dev.cmd_dispatch(cmd, (q_padded / block_q) as u32, batch_u32, 1);
                        } else {
                            record_dyadic_fwht_dispatches_batched(
                                &self.device,
                                cmd,
                                self.fwht_pipe_layout,
                                self.fwht_pipeline,
                                self.ds_fwht_ctx,
                                q_dim,
                                q_padded,
                                self.cfg.versor_seed,
                                batch_u32,
                            );
                        }
                        dev.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[compute_barrier],
                            &[],
                            &[],
                        );
                    }
                } else if fuse_sdpa_ctx {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.sdpa_fwht_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.sdpa_fwht_pipe_layout,
                        0,
                        &[self.ds_sdpa_fwht],
                        &[],
                    );
                    let pc_sf = AttentionSdpaFwhtPushConstants {
                        layer_idx: l as u32,
                        pos: start_pos as u32,
                        nh: nh as u32,
                        nkv: nkv as u32,
                        head_dim: hd as u32,
                        max_seq_len: self.cfg.max_seq_len as u32,
                        scale: sdpa_scale,
                        block_size: block_q as u32,
                        mask_offset_u32: self.rademacher_mask_q_off,
                        norm_factor: norm_q,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.sdpa_fwht_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_sf),
                    );
                    dev.cmd_dispatch(cmd, (q_dim / block_q) as u32, batch_u32, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );
                } else {
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.sdpa_pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.sdpa_pipe_layout,
                        0,
                        &[self.ds_sdpa],
                        &[],
                    );
                    let pc_sdpa = AttentionSdpaPushConstants {
                        layer_idx: l as u32,
                        pos: start_pos as u32,
                        nh: nh as u32,
                        nkv: nkv as u32,
                        head_dim: hd as u32,
                        max_seq_len: self.cfg.max_seq_len as u32,
                        scale: sdpa_scale,
                        _pad0: 0,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.sdpa_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_sdpa),
                    );
                    dev.cmd_dispatch(cmd, nh as u32, batch_u32, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );

                    if self.cfg.is_clifford3 {
                        if block_q <= 2048 {
                            dev.cmd_bind_pipeline(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.fwht_static_mask_pipeline,
                            );
                            dev.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                self.fwht_static_mask_pipe_layout,
                                0,
                                &[self.ds_fwht_static_ctx],
                                &[],
                            );
                            let pc_fwht = SiluMulFwhtPushConstants {
                                orig_dim: q_dim as u32,
                                padded_dim: q_padded as u32,
                                block_size: block_q as u32,
                                mask_offset_u32: self.rademacher_mask_q_off,
                                norm_factor: norm_q,
                                _pad0: 0,
                                _pad1: 0,
                                _pad2: 0,
                            };
                            dev.cmd_push_constants(
                                cmd,
                                self.fwht_static_mask_pipe_layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                bytemuck::bytes_of(&pc_fwht),
                            );
                            dev.cmd_dispatch(cmd, (q_padded / block_q) as u32, batch_u32, 1);
                        } else {
                            record_dyadic_fwht_dispatches_batched(
                                &self.device,
                                cmd,
                                self.fwht_pipe_layout,
                                self.fwht_pipeline,
                                self.ds_fwht_ctx,
                                q_dim,
                                q_padded,
                                self.cfg.versor_seed,
                                batch_u32,
                            );
                        }
                        dev.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[compute_barrier],
                            &[],
                            &[],
                        );
                    }
                }

                if record_ts {
                    if let Some(pool) = self.timestamp_pool {
                        dev.cmd_write_timestamp(
                            cmd,
                            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                            pool,
                            (4 + l * 2 + 1) as u32,
                        );
                    }
                }

                // 7. Batched Output Projection O + Residual Add via tiled GEMM (TILE_M = 8)
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, dense_gemm_pipe);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    dense_gemm_layout,
                    0,
                    &[self.ds_gemv_o],
                    &[],
                );
                let pc_o = TriAttractorPushConstants {
                    d_model: gemv_q_cols,
                    n_rows: d as u32,
                    quant_type: layer_quant_type,
                    routing_weight: self.cfg.residual_scale,
                    out_offset: 0,
                    weights_offset_u32: lo.wo_offset_u32,
                    accumulate: 1,
                    _pad2: batch_u32,
                };
                dev.cmd_push_constants(
                    cmd,
                    dense_gemm_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_o),
                );
                dev.cmd_dispatch(cmd, wg_d_8, batch_tiles, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 8. Batched FFN Pre-RMSNorm: x_buf[B, d] -> normed_buf[B, d] (and fused normed_rot_buf)
                if fuse_rmsnorm_d {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_fwht_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_fwht_pipe_layout,
                        0,
                        &[self.ds_rmsnorm_fwht_x],
                        &[],
                    );
                    let pc_fn = RmsNormFwhtPushConstants {
                        orig_dim: d as u32,
                        padded_dim: d_padded as u32,
                        block_size: block_d as u32,
                        gamma_offset_f32: lo.ffn_norm_offset_f32,
                        eps: self.cfg.eps,
                        norm_factor: norm_d,
                        emit_plain: 1,
                        mask_offset_u32: self.rademacher_mask_d_off,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.rmsnorm_fwht_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_fn),
                    );
                    dev.cmd_dispatch(cmd, 1, batch_u32, 1);
                } else {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.rmsnorm_pipe_layout,
                        0,
                        &[self.ds_rmsnorm_x_to_normed],
                        &[],
                    );
                    let pc_fn = RmsNormPushConstants {
                        d_model: d as u32,
                        eps: self.cfg.eps,
                        _pad0: lo.ffn_norm_offset_f32,
                        _pad1: 0,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.rmsnorm_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_fn),
                    );
                    dev.cmd_dispatch(cmd, 1, batch_u32, 1);
                }

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 9. Batched GPU Router GEMV + Softmax + Top-K Selection (1 workgroup per token)
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.router_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.router_pipe_layout,
                    0,
                    &[self.ds_router],
                    &[],
                );
                let pc_rt = MoeRouterTopkPushConstants {
                    layer_idx: l as u32,
                    d_model: d as u32,
                    n_experts: n_experts as u32,
                    top_k: top_k as u32,
                    norm_topk_prob: if self.cfg.norm_topk_prob { 1 } else { 0 },
                    routed_scale: self.cfg.routed_scale * self.cfg.residual_scale,
                    gate_u32_len: l_gate_u32,
                    up_u32_len: l_up_u32,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.router_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_rt),
                );
                dev.cmd_dispatch(cmd, 1, batch_u32, 1);

                if self.cfg.is_clifford3 && !fuse_rmsnorm_d {
                    record_dyadic_fwht_dispatches_batched(
                        &self.device,
                        cmd,
                        self.fwht_pipe_layout,
                        self.fwht_pipeline,
                        self.ds_fwht_normed,
                        d,
                        d_padded,
                        self.cfg.versor_seed,
                        batch_u32,
                    );
                }

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // Strata Engine v2 (Batched Prefill Partial-VRAM Overlap):
                let is_partial_layer = self.layer_has_offload.read()[l];
                let mut n_cold_pairs: usize = 0;
                let mut run_gpu_moe = true;

                if is_partial_layer {
                    let norm_copy_bytes = (batch_size as u64) * (gemv_d_cols as u64) * 4;
                    let ae_copy_bytes = (batch_size as u64) * (top_k as u64) * 16;
                    let pre_xfer = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[pre_xfer],
                        &[],
                        &[],
                    );
                    let r_norm = vk::BufferCopy::default().size(norm_copy_bytes);
                    dev.cmd_copy_buffer(
                        cmd,
                        gemv_in_normed_buf,
                        self.host_normed_buf.buffer,
                        &[r_norm],
                    );
                    let r_ae = vk::BufferCopy::default().size(ae_copy_bytes);
                    dev.cmd_copy_buffer(
                        cmd,
                        self.active_experts_buf,
                        self.host_active_exp_buf.buffer,
                        &[r_ae],
                    );
                    let post_xfer = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::HOST_READ);
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[post_xfer],
                        &[],
                        &[],
                    );
                    if record_ts {
                        if let Some(pool) = self.timestamp_pool {
                            dev.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                                pool,
                                1,
                            );
                        }
                    }
                    dev.end_command_buffer(cmd)
                        .map_err(|e| format!("end_command_buffer (prefill partial attn): {}", e))?;
                    let t_pre = if stage_prof {
                        Some(std::time::Instant::now())
                    } else {
                        None
                    };
                    self.device
                        .submit_and_wait(cmd, self.fence, 30_000_000_000)?;
                    if let Some(t0) = t_pre {
                        pf_dgpu_pre_wall_ns += t0.elapsed().as_nanos() as u64;
                    }
                    if record_ts {
                        if let Some(pool) = self.timestamp_pool {
                            pf_dgpu_pre_hw_ns += self.device.read_timestamp_delta_ns(pool, 0);
                            for k in pf_sdpa_batch_start..=l {
                                pf_sdpa_hw_ns += self
                                    .device
                                    .read_timestamp_delta_ns(pool, (4 + k * 2) as u32);
                            }
                            pf_sdpa_batch_start = l + 1;
                        }
                    }

                    let mut vram_hits = 0usize;
                    let total_pairs = batch_size * top_k;
                    if let Some(ae_bytes) = self.host_active_exp_buf.as_mapped_slice() {
                        let ae_arr: &[[u32; 4]] =
                            bytemuck::cast_slice(&ae_bytes[..ae_copy_bytes as usize]);
                        for entry in ae_arr.iter().take(total_pairs) {
                            if entry[0] == SLOT_OFFLOAD_SENTINEL {
                                n_cold_pairs += 1;
                            } else {
                                vram_hits += 1;
                            }
                        }
                    }

                    run_gpu_moe = vram_hits > 0;
                    if run_gpu_moe {
                        cmd = self.command_buffer_b;
                        dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                            .map_err(|e| format!("reset_command_buffer_b (prefill): {}", e))?;
                        let begin_b = vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                        dev.begin_command_buffer(cmd, &begin_b)
                            .map_err(|e| format!("begin_command_buffer_b (prefill): {}", e))?;
                        if record_ts {
                            if let Some(pool) = self.timestamp_pool {
                                dev.cmd_reset_query_pool(cmd, pool, 2, 2);
                                dev.cmd_write_timestamp(
                                    cmd,
                                    vk::PipelineStageFlags::TOP_OF_PIPE,
                                    pool,
                                    2,
                                );
                            }
                        }
                        if use_grouped_moe && n_cold_pairs > 0 {
                            let down_fill_bytes = ((batch_size * top_k * d * 4) as u64)
                                .min(self.moe_down_out_buf.size);
                            dev.cmd_fill_buffer(
                                cmd,
                                self.moe_down_out_buf.buffer,
                                0,
                                down_fill_bytes,
                                0,
                            );
                            let fill_barrier = vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                                .dst_access_mask(
                                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                                );
                            dev.cmd_pipeline_barrier(
                                cmd,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(),
                                &[fill_barrier],
                                &[],
                                &[],
                            );
                        }
                    }
                }

                // 10. Batched Multi-Token Multi-Expert Gate + Up Projections
                if run_gpu_moe {
                if use_grouped_moe {
                    // 10a. GPU Expert Bucket-Sort + TILE_M=16 Tile Descriptor Generation
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.moe_group_sort_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.moe_group_sort_pipe_layout,
                        0,
                        &[self.ds_moe_group_sort],
                        &[],
                    );
                    let pc_sort = MoeGroupSortPushConstants {
                        layer_idx: l as u32,
                        batch_size: batch_u32,
                        n_experts: n_experts as u32,
                        top_k: top_k as u32,
                        gate_u32_len: l_gate_u32,
                        up_u32_len: l_up_u32,
                        tile_m: 8,
                        _pad0: 0,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.moe_group_sort_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_sort),
                    );
                    dev.cmd_dispatch(cmd, 1, 1, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );

                    // 10b. Grouped TILE_M=8 Gate + Up GEMM (reads each expert weight block ONCE per 8 tokens)
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, l_grp_gu_pipe);
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        l_grp_gu_layout,
                        0,
                        &[self.ds_moe_grouped_gate_up],
                        &[],
                    );
                    let pc_moe_gu = MoeBatchedPushConstants {
                        d_model: gemv_d_cols,
                        n_ff: n_ff as u32,
                        top_k: top_k as u32,
                        quant_type: l_quant_type,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        l_grp_gu_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_moe_gu),
                    );
                    dev.cmd_dispatch(cmd, wg_nff_8, max_moe_tiles, 2);
                } else {
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, l_moe_gu_pipe);
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        l_moe_gu_layout,
                        0,
                        &[self.ds_moe_gate_up],
                        &[],
                    );
                    let pc_moe_gu = MoeBatchedPushConstants {
                        d_model: gemv_d_cols,
                        n_ff: n_ff as u32,
                        top_k: top_k as u32,
                        quant_type: l_quant_type,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        l_moe_gu_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_moe_gu),
                    );
                    dev.cmd_dispatch(cmd, wg_nff, (batch_size * top_k) as u32, 2);
                }

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 11. Batched SiLU(gate) * up -> act_buf (or fused -> act_rot_buf)
                if fuse_silu_ff {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.silu_fwht_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.silu_fwht_pipe_layout,
                        0,
                        &[self.ds_moe_silu_fwht],
                        &[],
                    );
                    let pc_silu_fwht = SiluMulFwhtPushConstants {
                        orig_dim: n_ff as u32,
                        padded_dim: ff_padded as u32,
                        block_size: block_ff as u32,
                        mask_offset_u32: self.rademacher_mask_ff_off,
                        norm_factor: norm_ff,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.silu_fwht_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_silu_fwht),
                    );
                    dev.cmd_dispatch(
                        cmd,
                        (ff_padded / block_ff) as u32,
                        (batch_size * top_k) as u32,
                        1,
                    );

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );
                } else {
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.silu_pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.silu_pipe_layout,
                        0,
                        &[self.ds_moe_silu],
                        &[],
                    );
                    let pc_silu = SiluMulPushConstants {
                        num_elements: total_silu_elems,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.silu_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_silu),
                    );
                    dev.cmd_dispatch(cmd, wg_silu, 1, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );

                    if self.cfg.is_clifford3 {
                        record_dyadic_fwht_dispatches_batched(
                            &self.device,
                            cmd,
                            self.fwht_pipe_layout,
                            self.fwht_pipeline,
                            self.ds_fwht_act,
                            n_ff,
                            ff_padded,
                            self.cfg.versor_seed,
                            (batch_size * top_k) as u32,
                        );
                        dev.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[compute_barrier],
                            &[],
                            &[],
                        );
                    }
                }

                // 12. Batched Multi-Token Multi-Expert Down + Residual Add into x_buf[B, d]
                if use_grouped_moe {
                    // 12a. Grouped TILE_M=8 Down GEMM -> race-free moe_down_out_buf
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, l_grp_down_pipe);
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        l_grp_down_layout,
                        0,
                        &[self.ds_moe_grouped_down],
                        &[],
                    );
                    let pc_moe_down = MoeBatchedPushConstants {
                        d_model: d as u32,
                        n_ff: moe_ff_cols,
                        top_k: top_k as u32,
                        quant_type: l_quant_type,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        l_grp_down_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_moe_down),
                    );
                    dev.cmd_dispatch(cmd, wg_d_8, max_moe_tiles, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );

                    // 12b. Deterministic k=0..top_k-1 Residual Reduction into x_buf[B, d]
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.residual_reduce_topk_pipeline,
                    );
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.residual_reduce_topk_pipe_layout,
                        0,
                        &[self.ds_residual_reduce_topk],
                        &[],
                    );
                    let pc_red = ResidualReduceTopkPushConstants {
                        d_model: d as u32,
                        top_k: top_k as u32,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.residual_reduce_topk_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_red),
                    );
                    dev.cmd_dispatch(cmd, wg_res_reduce, batch_u32, 1);
                } else {
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, l_moe_down_pipe);
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        l_moe_down_layout,
                        0,
                        &[self.ds_moe_down],
                        &[],
                    );
                    let pc_moe_down = MoeBatchedPushConstants {
                        d_model: d as u32,
                        n_ff: moe_ff_cols,
                        top_k: top_k as u32,
                        quant_type: l_quant_type,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        l_moe_down_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_moe_down),
                    );
                    dev.cmd_dispatch(cmd, wg_d, batch_u32, 1);
                }

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );
                } // end if run_gpu_moe

                if is_partial_layer {
                    if run_gpu_moe {
                        if record_ts {
                            if let Some(pool) = self.timestamp_pool {
                                dev.cmd_write_timestamp(
                                    cmd,
                                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                                    pool,
                                    3,
                                );
                            }
                        }
                        dev.end_command_buffer(cmd)
                            .map_err(|e| format!("end_command_buffer_b (prefill): {}", e))?;
                        self.device.submit_async(cmd, self.fence_b)?;
                    }

                    if n_cold_pairs > 0 {
                        let t_hc = if stage_prof {
                            Some(std::time::Instant::now())
                        } else {
                            None
                        };
                        let norm_floats = batch_size * (gemv_d_cols as usize);
                        let ae_bytes_len = batch_size * top_k * 16;
                        if let (Some(norm_bytes), Some(ae_bytes), Some(add_bytes)) = (
                            self.host_normed_buf.as_mapped_slice(),
                            self.host_active_exp_buf.as_mapped_slice(),
                            self.host_moe_add_buf.as_mapped_slice(),
                        ) {
                            let norm_slice: &[f32] =
                                bytemuck::cast_slice(&norm_bytes[..norm_floats * 4]);
                            let ae_slice: &[[u32; 4]] =
                                bytemuck::cast_slice(&ae_bytes[..ae_bytes_len]);
                            let add_mut: &mut [f32] = std::slice::from_raw_parts_mut(
                                add_bytes.as_ptr() as *mut f32,
                                batch_size * d,
                            );
                            add_mut.fill(0.0);
                            eval_cold_batch(l, batch_size, norm_slice, ae_slice, add_mut);
                        }
                        if let Some(t0) = t_hc {
                            pf_host_cold_ns += t0.elapsed().as_nanos() as u64;
                        }
                    }

                    if run_gpu_moe {
                        let t_wb = if stage_prof {
                            Some(std::time::Instant::now())
                        } else {
                            None
                        };
                        self.device.wait_fence(self.fence_b, 30_000_000_000)?;
                        if let Some(t0) = t_wb {
                            pf_ov_wait_ns += t0.elapsed().as_nanos() as u64;
                        }
                        if record_ts {
                            if let Some(pool) = self.timestamp_pool {
                                pf_dgpu_moe_hw_ns += self.device.read_timestamp_delta_ns(pool, 2);
                            }
                        }
                    }

                    cmd = self.command_buffer;
                    dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                        .map_err(|e| format!("reset_command_buffer (prefill post-partial): {}", e))?;
                    let begin_next = vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                    dev.begin_command_buffer(cmd, &begin_next)
                        .map_err(|e| format!("begin_command_buffer (prefill post-partial): {}", e))?;
                    if record_ts {
                        if let Some(pool) = self.timestamp_pool {
                            dev.cmd_reset_query_pool(cmd, pool, 0, 2);
                            dev.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::TOP_OF_PIPE,
                                pool,
                                0,
                            );
                        }
                    }

                    if n_cold_pairs > 0 {
                        dev.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::HOST,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[host_in_barrier],
                            &[],
                            &[],
                        );
                        dev.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.vec_add_pipeline,
                        );
                        dev.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            self.vec_add_pipe_layout,
                            0,
                            &[self.ds_vec_add_host_to_x],
                            &[],
                        );
                        let total_add = (batch_size * d) as u32;
                        let pc_add = VecAddPushConstants {
                            num_elements: total_add,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        };
                        dev.cmd_push_constants(
                            cmd,
                            self.vec_add_pipe_layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            bytemuck::bytes_of(&pc_add),
                        );
                        dev.cmd_dispatch(cmd, total_add.div_ceil(64), 1, 1);
                        dev.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[compute_barrier],
                            &[],
                            &[],
                        );
                    }
                }
            }

            if record_ts {
                if let Some(pool) = self.timestamp_pool {
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 1);
                }
            }
            dev.end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer: {}", e))?;

            let t_end_sub = if stage_prof {
                Some(std::time::Instant::now())
            } else {
                None
            };
            self.device.submit_and_wait(cmd, self.fence, 30_000_000_000)?;
            if let Some(t0) = t_end_sub {
                pf_dgpu_pre_wall_ns += t0.elapsed().as_nanos() as u64;
            }
            if record_ts {
                if let Some(pool) = self.timestamp_pool {
                    pf_dgpu_pre_hw_ns += self.device.read_timestamp_delta_ns(pool, 0);
                    for k in pf_sdpa_batch_start..self.cfg.n_layers {
                        pf_sdpa_hw_ns += self
                            .device
                            .read_timestamp_delta_ns(pool, (4 + k * 2) as u32);
                    }
                }
            }
            if stage_prof {
                if let Some(t0) = t_chunk_start {
                    let total_ms = t0.elapsed().as_secs_f64() * 1e3;
                    let pre_hw = pf_dgpu_pre_hw_ns as f64 * 1e-6;
                    let pre_wall = pf_dgpu_pre_wall_ns as f64 * 1e-6;
                    let sdpa_hw = pf_sdpa_hw_ns as f64 * 1e-6;
                    let moe_hw = pf_dgpu_moe_hw_ns as f64 * 1e-6;
                    let cold_ms = pf_host_cold_ns as f64 * 1e-6;
                    let ov_ms = pf_ov_wait_ns as f64 * 1e-6;
                    let dense_other = (pre_hw - sdpa_hw).max(0.0);
                    let tok_s = (batch_size as f64) / (total_ms * 1e-3).max(1e-6);
                    if start_pos == 0 || start_pos % 2048 < batch_size || batch_size < MAX_PREFILL_BATCH {
                        eprintln!(
                            "[STAGE_PREFILL pos={:5}+{:2}] total={:6.1}ms ({:5.1} t/s) | dgpu_pre_hw={:6.1}ms (SDPA_PF={:6.1}ms [{:4.1}%], dense={:5.1}ms) | dgpu_moe_hw={:5.1}ms | host_cold={:6.1}ms | ov_wait={:4.1}ms | pre_wall={:6.1}ms",
                            start_pos,
                            batch_size,
                            total_ms,
                            tok_s,
                            pre_hw,
                            sdpa_hw,
                            100.0 * sdpa_hw / total_ms.max(1e-6),
                            dense_other,
                            moe_hw,
                            cold_ms,
                            ov_ms,
                            pre_wall,
                        );
                    }
                }
            }
        }

        Ok(())
    }

    /// Computes exact byte size of a packed KV prefix snapshot covering `[0..seq_len)` across all layers.
    #[inline]
    pub fn kv_prefix_snapshot_bytes(&self, seq_len: usize) -> usize {
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        self.cfg.n_layers * 2 * seq_len * self.cfg.kv_cache_mode.row_bytes(kv_dim)
    }

    /// Copies the active KV prefix `[0..seq_len)` across all layers from `DEVICE_LOCAL` VRAM
    /// into a tightly packed host buffer using bounded RAII staging DMA (zero extra persistent VRAM).
    pub fn snapshot_kv_prefix(&self, seq_len: usize) -> Result<Vec<u8>, String> {
        if seq_len == 0 {
            return Ok(Vec::new());
        }
        if seq_len > self.cfg.max_seq_len {
            return Err(format!(
                "snapshot_kv_prefix seq_len {} exceeds max_seq_len {}",
                seq_len, self.cfg.max_seq_len
            ));
        }

        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let row_bytes = self.cfg.kv_cache_mode.row_bytes(kv_dim);
        let full_slab_bytes = (self.cfg.max_seq_len * row_bytes) as u64;
        let prefix_slab_bytes = (seq_len * row_bytes) as u64;
        let layer_packed_bytes = (2 * prefix_slab_bytes) as usize;
        let total_bytes = self.cfg.n_layers * layer_packed_bytes;

        let max_stg_bytes = (32 * 1024 * 1024usize).max(layer_packed_bytes);
        let layers_per_chunk = (max_stg_bytes / layer_packed_bytes).clamp(1, self.cfg.n_layers);
        let stg_bytes = (layers_per_chunk * layer_packed_bytes) as u64;

        let stg = OwnedVkBuffer::new_host_visible_staging(Arc::clone(&self.device), stg_bytes)?;
        let mut out = vec![0u8; total_bytes];
        let dev = &self.device.device;
        let cmd = self.command_buffer;

        let mut layer_start = 0usize;
        while layer_start < self.cfg.n_layers {
            let chunk_layers = (self.cfg.n_layers - layer_start).min(layers_per_chunk);
            let mut regions = Vec::with_capacity(chunk_layers * 2);
            for local_l in 0..chunk_layers {
                let l = layer_start + local_l;
                let kv_layer_base = (l as u64) * 2 * full_slab_bytes;
                let stg_layer_base = (local_l as u64) * 2 * prefix_slab_bytes;
                // K[l, 0..seq_len)
                regions.push(
                    vk::BufferCopy::default()
                        .src_offset(kv_layer_base)
                        .dst_offset(stg_layer_base)
                        .size(prefix_slab_bytes),
                );
                // V[l, 0..seq_len)
                regions.push(
                    vk::BufferCopy::default()
                        .src_offset(kv_layer_base + full_slab_bytes)
                        .dst_offset(stg_layer_base + prefix_slab_bytes)
                        .size(prefix_slab_bytes),
                );
            }

            unsafe {
                dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| format!("reset_command_buffer: {}", e))?;
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                dev.begin_command_buffer(cmd, &begin)
                    .map_err(|e| format!("begin_command_buffer: {}", e))?;
                dev.cmd_copy_buffer(cmd, self.kv_buffer, stg.buffer, &regions);
                dev.end_command_buffer(cmd)
                    .map_err(|e| format!("end_command_buffer: {}", e))?;
                self.device.submit_and_wait(cmd, self.fence, 10_000_000_000)?;
            }

            let copy_len = chunk_layers * layer_packed_bytes;
            let dst_off = layer_start * layer_packed_bytes;
            let src_slice = stg
                .as_mapped_slice()
                .ok_or_else(|| "Staging buffer not host-mapped".to_string())?;
            out[dst_off..dst_off + copy_len].copy_from_slice(&src_slice[..copy_len]);
            layer_start += chunk_layers;
        }

        Ok(out)
    }

    /// Restores a packed FP16 KV prefix snapshot `[0..seq_len)` from host DRAM back into
    /// `DEVICE_LOCAL` VRAM in batched DMA transfers.
    pub fn restore_kv_prefix(&self, seq_len: usize, snapshot: &[u8]) -> Result<(), String> {
        if seq_len == 0 {
            return Ok(());
        }
        if seq_len > self.cfg.max_seq_len {
            return Err(format!(
                "restore_kv_prefix seq_len {} exceeds max_seq_len {}",
                seq_len, self.cfg.max_seq_len
            ));
        }
        let expected_bytes = self.kv_prefix_snapshot_bytes(seq_len);
        if snapshot.len() != expected_bytes {
            return Err(format!(
                "restore_kv_prefix snapshot len {} != expected {}",
                snapshot.len(),
                expected_bytes
            ));
        }

        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let row_bytes = self.cfg.kv_cache_mode.row_bytes(kv_dim);
        let full_slab_bytes = (self.cfg.max_seq_len * row_bytes) as u64;
        let prefix_slab_bytes = (seq_len * row_bytes) as u64;
        let layer_packed_bytes = (2 * prefix_slab_bytes) as usize;

        let max_stg_bytes = (32 * 1024 * 1024usize).max(layer_packed_bytes);
        let layers_per_chunk = (max_stg_bytes / layer_packed_bytes).clamp(1, self.cfg.n_layers);
        let stg_bytes = (layers_per_chunk * layer_packed_bytes) as u64;

        let mut stg =
            OwnedVkBuffer::new_host_visible_staging(Arc::clone(&self.device), stg_bytes)?;
        let stg_buf = stg.buffer;
        let dev = &self.device.device;
        let cmd = self.command_buffer;

        let mut layer_start = 0usize;
        while layer_start < self.cfg.n_layers {
            let chunk_layers = (self.cfg.n_layers - layer_start).min(layers_per_chunk);
            let copy_len = chunk_layers * layer_packed_bytes;
            let src_off = layer_start * layer_packed_bytes;
            {
                let dst_slice = stg
                    .as_mapped_slice_mut()
                    .ok_or_else(|| "Staging buffer not host-mapped".to_string())?;
                dst_slice[..copy_len].copy_from_slice(&snapshot[src_off..src_off + copy_len]);
            }

            let mut regions = Vec::with_capacity(chunk_layers * 2);
            for local_l in 0..chunk_layers {
                let l = layer_start + local_l;
                let kv_layer_base = (l as u64) * 2 * full_slab_bytes;
                let stg_layer_base = (local_l as u64) * 2 * prefix_slab_bytes;
                regions.push(
                    vk::BufferCopy::default()
                        .src_offset(stg_layer_base)
                        .dst_offset(kv_layer_base)
                        .size(prefix_slab_bytes),
                );
                regions.push(
                    vk::BufferCopy::default()
                        .src_offset(stg_layer_base + prefix_slab_bytes)
                        .dst_offset(kv_layer_base + full_slab_bytes)
                        .size(prefix_slab_bytes),
                );
            }

            unsafe {
                dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| format!("reset_command_buffer: {}", e))?;
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                dev.begin_command_buffer(cmd, &begin)
                    .map_err(|e| format!("begin_command_buffer: {}", e))?;
                dev.cmd_copy_buffer(cmd, stg_buf, self.kv_buffer, &regions);
                dev.end_command_buffer(cmd)
                    .map_err(|e| format!("end_command_buffer: {}", e))?;
                self.device.submit_and_wait(cmd, self.fence, 10_000_000_000)?;
            }

            layer_start += chunk_layers;
        }

        Ok(())
    }
}

impl Drop for VramFullModelPipeline {
    fn drop(&mut self) {
        unsafe {
            let dev = &self.device.device;
            let _ = dev.device_wait_idle();

            if let Some(pool) = self.timestamp_pool {
                dev.destroy_query_pool(pool, None);
            }
            dev.destroy_fence(self.fence, None);
            dev.destroy_fence(self.fence_b, None);
            dev.free_command_buffers(
                self.command_pool,
                &[
                    self.command_buffer,
                    self.command_buffer_b,
                    self.cmd_prerecord[0],
                    self.cmd_prerecord[1],
                    self.cmd_prerecord[2],
                    self.cmd_prerecord[3],
                ],
            );
            dev.destroy_command_pool(self.command_pool, None);

            dev.destroy_descriptor_pool(self.descriptor_pool, None);

            for &(buf, mem) in &[
                (self.dense_weights_buf, self.dense_weights_mem),
                (self.norms_buf, self.norms_mem),
                (self.routers_buf, self.routers_mem),
                (self.slot_table_buf, self.slot_table_mem),
                (self.kv_buffer, self.kv_memory),
                (self.normed_buf, self.normed_mem),
                (self.normed_rot_buf, self.normed_rot_mem),
                (self.q_buf, self.q_mem),
                (self.k_buf, self.k_mem),
                (self.v_buf, self.v_mem),
                (self.ctx_buf, self.ctx_mem),
                (self.ctx_rot_buf, self.ctx_rot_mem),
                (self.gate_buf, self.gate_mem),
                (self.up_buf, self.up_mem),
                (self.act_buf, self.act_mem),
                (self.act_rot_buf, self.act_rot_mem),
                (self.active_experts_buf, self.active_experts_mem),
                (self.rademacher_mask_buf, self.rademacher_mask_mem),
            ] {
                dev.destroy_buffer(buf, None);
                dev.free_memory(mem, None);
            }

            dev.unmap_memory(self.x_mem);
            dev.destroy_buffer(self.x_buf, None);
            dev.free_memory(self.x_mem, None);

            dev.unmap_memory(self.logits_mem);
            dev.destroy_buffer(self.logits_buf, None);
            dev.free_memory(self.logits_mem, None);

            dev.unmap_memory(self.trace_ids_mem);
            dev.destroy_buffer(self.trace_ids_buf, None);
            dev.free_memory(self.trace_ids_mem, None);

            for &(pipe, playout, dlayout) in &[
                (
                    self.rmsnorm_pipeline,
                    self.rmsnorm_pipe_layout,
                    self.rmsnorm_layout,
                ),
                (
                    self.qk_norm_pipeline,
                    self.qk_norm_pipe_layout,
                    self.qk_norm_layout,
                ),
                (self.rope_pipeline, self.rope_pipe_layout, self.rope_layout),
                (
                    self.kv_store_pipeline,
                    self.kv_store_pipe_layout,
                    self.kv_store_layout,
                ),
                (self.sdpa_pipeline, self.sdpa_pipe_layout, self.sdpa_layout),
                (
                    self.sdpa_splitk_pipeline,
                    self.sdpa_splitk_pipe_layout,
                    self.sdpa_splitk_layout,
                ),
                (
                    self.sdpa_reduce_pipeline,
                    self.sdpa_reduce_pipe_layout,
                    self.sdpa_reduce_layout,
                ),
                (self.gemv_pipeline, self.gemv_pipe_layout, self.gemv_layout),
                (
                    self.gemm_batched_pipeline,
                    self.gemm_batched_pipe_layout,
                    self.gemm_batched_layout,
                ),
                (
                    self.router_pipeline,
                    self.router_pipe_layout,
                    self.router_layout,
                ),
                (
                    self.moe_gate_up_pipeline,
                    self.moe_gate_up_pipe_layout,
                    self.moe_gate_up_layout,
                ),
                (self.silu_pipeline, self.silu_pipe_layout, self.silu_layout),
                (
                    self.moe_down_pipeline,
                    self.moe_down_pipe_layout,
                    self.moe_down_layout,
                ),
                (self.fwht_pipeline, self.fwht_pipe_layout, self.fwht_layout),
                (
                    self.rmsnorm_fwht_pipeline,
                    self.rmsnorm_fwht_pipe_layout,
                    self.rmsnorm_fwht_layout,
                ),
                (
                    self.silu_fwht_pipeline,
                    self.silu_fwht_pipe_layout,
                    self.silu_fwht_layout,
                ),
                (
                    self.sdpa_fwht_pipeline,
                    self.sdpa_fwht_pipe_layout,
                    self.sdpa_fwht_layout,
                ),
                (
                    self.sdpa_reduce_fwht_pipeline,
                    self.sdpa_reduce_fwht_pipe_layout,
                    self.sdpa_reduce_fwht_layout,
                ),
                (
                    self.c3_gemv_pipeline,
                    self.c3_gemv_pipe_layout,
                    self.c3_gemv_layout,
                ),
                (
                    self.c3_moe_gate_up_pipeline,
                    self.c3_moe_gate_up_pipe_layout,
                    self.c3_moe_gate_up_layout,
                ),
                (
                    self.c3_moe_down_pipeline,
                    self.c3_moe_down_pipe_layout,
                    self.c3_moe_down_layout,
                ),
                (
                    self.moe_group_sort_pipeline,
                    self.moe_group_sort_pipe_layout,
                    self.moe_group_sort_layout,
                ),
                (
                    self.moe_grouped_gate_up_pipeline,
                    self.moe_grouped_gate_up_pipe_layout,
                    self.moe_grouped_gate_up_layout,
                ),
                (
                    self.moe_grouped_down_pipeline,
                    self.moe_grouped_down_pipe_layout,
                    self.moe_grouped_down_layout,
                ),
                (
                    self.residual_reduce_topk_pipeline,
                    self.residual_reduce_topk_pipe_layout,
                    self.residual_reduce_topk_layout,
                ),
                (
                    self.sdpa_prefill_pipeline,
                    self.sdpa_prefill_pipe_layout,
                    self.sdpa_prefill_layout,
                ),
                (
                    self.fwht_static_mask_pipeline,
                    self.fwht_static_mask_pipe_layout,
                    self.fwht_static_mask_layout,
                ),
                (
                    self.c3_gemm_batched_pipeline,
                    self.c3_gemm_batched_pipe_layout,
                    self.c3_gemm_batched_layout,
                ),
                (
                    self.c3_moe_grouped_gate_up_pipeline,
                    self.c3_moe_grouped_gate_up_pipe_layout,
                    self.c3_moe_grouped_gate_up_layout,
                ),
                (
                    self.c3_moe_grouped_down_pipeline,
                    self.c3_moe_grouped_down_pipe_layout,
                    self.c3_moe_grouped_down_layout,
                ),
                (
                    self.vec_add_pipeline,
                    self.vec_add_pipe_layout,
                    self.vec_add_layout,
                ),
            ] {
                dev.destroy_pipeline(pipe, None);
                dev.destroy_pipeline_layout(playout, None);
                dev.destroy_descriptor_set_layout(dlayout, None);
            }
            for (dlayout, playout, pipe) in [
                self.e8_moe_gate_up,
                self.e8_moe_down,
                self.e8_moe_grouped_gate_up,
                self.e8_moe_grouped_down,
            ]
            .into_iter()
            .flatten()
            {
                dev.destroy_pipeline(pipe, None);
                dev.destroy_pipeline_layout(playout, None);
                dev.destroy_descriptor_set_layout(dlayout, None);
            }
        }
    }
}
