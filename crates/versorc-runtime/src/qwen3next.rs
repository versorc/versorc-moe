//! Native execution engine for Qwen3-Next MoE models (`arch = "qwen3next"`),
//! specifically fine-grained 46 GB models (e.g., Huihui-Qwen3-Coder-Next-abliterated).
//!
//! Architecture invariants:
//! - 48 layers total.
//! - Sequence Topology: 3:1 interleaving:
//!   - 36 Layers (l % 4 != 3): Mamba-2 Gated DeltaNet SSM (conv1d k=4, recurrent matrix update).
//!   - 12 Layers (l % 4 == 3): GQA Full Attention (16 Q heads, 2 KV heads, head_dim 256, partial RoPE 64).
//! - MoE Topology across all 48 layers:
//!   - 512 Routed Experts per layer (24,576 total experts).
//!   - Top-10 active routed experts per layer (480 active experts per token ~ 844.8 MB working set).
//!   - 1 Shared Expert per layer gated by sigmoid(w_shexp_gate * x).
//! - Integrated with VersorC `PhysicalTierStore` (VRAM Hot -> DRAM Warm -> ZRAM LZ4 -> NVMe Cold).
#![cfg(feature = "moe")]

use std::sync::Arc;
use std::time::Instant;

use versorc_core::gguf::dequant::dequantize_tensor_chunk_into;
use versorc_core::gguf::matvec::gguf_matvec_in_place;
use versorc_core::gguf::{block_sums, matvec_asym64, GgufMmapTensorReader, GgufTensorInfo};
use versorc_core::vrc::{VrcAutonomousModel, VRC_EXPERT_FORMAT_ASYM64};
use versorc_tiering::{
    probe_host_memory_telemetry, BlockDescriptor, BlockId, BlockKind, DeviceTierBudgets,
    DopExpertTagTable, GgufDirectBackingReader, NvmeExtent, PhysicalTierStore, ProcessingAttractor,
    ThermalCoolingGovernor, TriAttractorLayerVault, WeightDigest,
};

use crate::deepseek::GenerateStats;
use crate::tokenizer::VersorCTokenizer;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline(always)]
fn fast_exp_f32(x: f32) -> f32 {
    let x_clamped = x.clamp(-87.0, 87.0);
    let y = x_clamped * std::f32::consts::LOG2_E;
    let n = (y + if y >= 0.0 { 0.5 } else { -0.5 }) as i32;
    let f = y - n as f32;
    let p = 1.0 + f * (std::f32::consts::LN_2 + f * 0.240_226_5);
    let two_n = f32::from_bits(((n + 127) as u32) << 23);
    p * two_n
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    if x <= -8.0 {
        return 0.0;
    }
    if x >= 8.0 {
        return x;
    }
    let denom = 1.0 + fast_exp_f32(-x);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sse") {
            unsafe {
                let v_d = _mm_set_ss(denom);
                let v_rcp = _mm_rcp_ss(v_d);
                let mut rcp = 0.0f32;
                _mm_store_ss(&mut rcp, v_rcp);
                let rcp_ref = rcp * (2.0 - denom * rcp);
                return x * rcp_ref;
            }
        }
    }
    x / denom
}

/// Vectorized SwiGLU activation: `dst[i] = silu(gate[i]) * up[i]`
#[inline(always)]
fn silu_mul_slice(gate: &[f32], up: &[f32], dst: &mut [f32]) {
    let n = gate.len().min(up.len()).min(dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                silu_mul_slice_avx2(gate, up, dst);
            }
            return;
        }
    }
    for i in 0..n {
        dst[i] = silu(gate[i]) * up[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_slice_avx2(gate: &[f32], up: &[f32], dst: &mut [f32]) {
    let n = gate.len().min(up.len()).min(dst.len());
    let chunks = n / 8;
    let c_log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let c_poly_c1 = _mm256_set1_ps(std::f32::consts::LN_2);
    let c_poly_c2 = _mm256_set1_ps(0.240_226_5);
    let c_one = _mm256_set1_ps(1.0);
    let c_two = _mm256_set1_ps(2.0);
    let c_clamp_min = _mm256_set1_ps(-87.0);
    let c_clamp_max = _mm256_set1_ps(87.0);

    for i in 0..chunks {
        let off = i * 8;
        let vx = _mm256_loadu_ps(gate.as_ptr().add(off));
        let vu = _mm256_loadu_ps(up.as_ptr().add(off));
        let vneg_x = _mm256_xor_ps(vx, _mm256_set1_ps(-0.0));
        let v_clamped = _mm256_max_ps(c_clamp_min, _mm256_min_ps(c_clamp_max, vneg_x));
        let vy = _mm256_mul_ps(v_clamped, c_log2e);
        let vn_int = _mm256_cvtps_epi32(_mm256_round_ps(
            vy,
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        ));
        let vn_float = _mm256_cvtepi32_ps(vn_int);
        let vf = _mm256_sub_ps(vy, vn_float);
        let vp = _mm256_fmadd_ps(vf, _mm256_fmadd_ps(vf, c_poly_c2, c_poly_c1), c_one);
        let v_exp_bits = _mm256_slli_epi32(_mm256_add_epi32(vn_int, _mm256_set1_epi32(127)), 23);
        let v_two_n = _mm256_castsi256_ps(v_exp_bits);
        let vexp = _mm256_mul_ps(vp, v_two_n);
        let vdenom = _mm256_add_ps(c_one, vexp);
        let vy0 = _mm256_rcp_ps(vdenom);
        let vy1 = _mm256_mul_ps(vy0, _mm256_fnmadd_ps(vdenom, vy0, c_two));
        let vsilu = _mm256_mul_ps(vx, vy1);
        let vres = _mm256_mul_ps(vsilu, vu);
        _mm256_storeu_ps(dst.as_mut_ptr().add(off), vres);
    }
    for i in (chunks * 8)..n {
        dst[i] = silu(gate[i]) * up[i];
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    if x > 20.0 {
        1.0
    } else if x < -20.0 {
        0.0
    } else {
        1.0 / (1.0 + fast_exp_f32(-x))
    }
}

#[inline(always)]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        fast_exp_f32(x)
    } else {
        (1.0 + fast_exp_f32(x)).ln()
    }
}

/// Root Mean Square Layer Normalization.
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let mean_sq = sum_sq / (x.len() as f32) + eps;
    let inv = 1.0 / mean_sq.sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

/// Head-wise RMSNorm normalizing chunks of dimension `head_dim`.
pub fn head_rms_norm(x: &mut [f32], w: &[f32], n_heads: usize, head_dim: usize, eps: f32) {
    for h in 0..n_heads {
        let chunk = &mut x[h * head_dim..(h + 1) * head_dim];
        let mut sum_sq = 0.0f32;
        for &v in chunk.iter() {
            sum_sq += v * v;
        }
        let inv = 1.0 / (sum_sq / (head_dim as f32) + eps).sqrt();
        for i in 0..head_dim {
            chunk[i] = chunk[i] * inv * w[i];
        }
    }
}

/// Partial Rotary Position Embedding (RoPE) rotating only the first `rot_dim` coordinates
/// of each head (64 dimensions), leaving the remainder (64..256) invariant.
/// Angle table is precomputed once per position, and rotated using AVX2 SIMD FMA.
pub fn apply_partial_rope(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rot_dim: usize,
    pos: usize,
    freq_base: f32,
) {
    let half = rot_dim / 2;
    if half == 0 || n_heads == 0 {
        return;
    }

    // Stack buffer for precomputed rotation angles at position `pos`.
    // In Qwen3-Next, rot_dim = 64 (half = 32), requiring only 256 bytes in L1 stack.
    let mut cos_buf = [0.0f32; 64];
    let mut sin_buf = [0.0f32; 64];
    let limit = half.min(64);
    for i in 0..limit {
        let theta = pos as f32 / freq_base.powf((2 * i) as f32 / rot_dim as f32);
        cos_buf[i] = theta.cos();
        sin_buf[i] = theta.sin();
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && limit == 32
        {
            unsafe {
                apply_partial_rope_avx2_32(x, n_heads, head_dim, &cos_buf, &sin_buf);
            }
            return;
        }
    }

    for h in 0..n_heads {
        let head = &mut x[h * head_dim..h * head_dim + rot_dim];
        for i in 0..limit {
            let cos_th = cos_buf[i];
            let sin_th = sin_buf[i];
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos_th - x1 * sin_th;
            head[i + half] = x0 * sin_th + x1 * cos_th;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_partial_rope_avx2_32(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    cos_buf: &[f32; 64],
    sin_buf: &[f32; 64],
) {
    let cos_ptr = cos_buf.as_ptr();
    let sin_ptr = sin_buf.as_ptr();
    let vc0 = _mm256_loadu_ps(cos_ptr);
    let vc1 = _mm256_loadu_ps(cos_ptr.add(8));
    let vc2 = _mm256_loadu_ps(cos_ptr.add(16));
    let vc3 = _mm256_loadu_ps(cos_ptr.add(24));
    let vs0 = _mm256_loadu_ps(sin_ptr);
    let vs1 = _mm256_loadu_ps(sin_ptr.add(8));
    let vs2 = _mm256_loadu_ps(sin_ptr.add(16));
    let vs3 = _mm256_loadu_ps(sin_ptr.add(24));

    for h in 0..n_heads {
        let base = h * head_dim;
        let p0 = x.as_mut_ptr().add(base);
        let p1 = x.as_mut_ptr().add(base + 32);

        // Chunk 0 (0..8)
        let vx0_0 = _mm256_loadu_ps(p0);
        let vx1_0 = _mm256_loadu_ps(p1);
        let out0_0 = _mm256_fmsub_ps(vx0_0, vc0, _mm256_mul_ps(vx1_0, vs0));
        let out1_0 = _mm256_fmadd_ps(vx0_0, vs0, _mm256_mul_ps(vx1_0, vc0));
        _mm256_storeu_ps(p0, out0_0);
        _mm256_storeu_ps(p1, out1_0);

        // Chunk 1 (8..16)
        let vx0_1 = _mm256_loadu_ps(p0.add(8));
        let vx1_1 = _mm256_loadu_ps(p1.add(8));
        let out0_1 = _mm256_fmsub_ps(vx0_1, vc1, _mm256_mul_ps(vx1_1, vs1));
        let out1_1 = _mm256_fmadd_ps(vx0_1, vs1, _mm256_mul_ps(vx1_1, vc1));
        _mm256_storeu_ps(p0.add(8), out0_1);
        _mm256_storeu_ps(p1.add(8), out1_1);

        // Chunk 2 (16..24)
        let vx0_2 = _mm256_loadu_ps(p0.add(16));
        let vx1_2 = _mm256_loadu_ps(p1.add(16));
        let out0_2 = _mm256_fmsub_ps(vx0_2, vc2, _mm256_mul_ps(vx1_2, vs2));
        let out1_2 = _mm256_fmadd_ps(vx0_2, vs2, _mm256_mul_ps(vx1_2, vc2));
        _mm256_storeu_ps(p0.add(16), out0_2);
        _mm256_storeu_ps(p1.add(16), out1_2);

        // Chunk 3 (24..32)
        let vx0_3 = _mm256_loadu_ps(p0.add(24));
        let vx1_3 = _mm256_loadu_ps(p1.add(24));
        let out0_3 = _mm256_fmsub_ps(vx0_3, vc3, _mm256_mul_ps(vx1_3, vs3));
        let out1_3 = _mm256_fmadd_ps(vx0_3, vs3, _mm256_mul_ps(vx1_3, vc3));
        _mm256_storeu_ps(p0.add(24), out0_3);
        _mm256_storeu_ps(p1.add(24), out1_3);
    }
}

/// Static hyperparameters extracted from a `qwen3next` GGUF file.
#[derive(Debug, Clone)]
pub struct Qwen3NextConfig {
    pub n_layers: usize,
    pub d_model: usize,
    pub vocab: usize,
    pub eps: f32,
    // Attention hyperparameters (layers where l % 4 == 3)
    pub n_attn_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rot_dim: usize,
    pub rope_theta: f32,
    // SSM hyperparameters (layers where l % 4 != 3)
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_d_conv: usize,
    pub ssm_n_groups: usize,
    pub ssm_num_v_heads: usize,
    pub ssm_dt_rank: usize,
    pub ssm_qkv_dim: usize,
    // MoE hyperparameters
    pub n_experts: usize,
    pub top_k: usize,
    pub d_ff_exp: usize,
    pub d_ff_shexp: usize,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
}

impl Qwen3NextConfig {
    pub fn from_reader(r: &GgufMmapTensorReader) -> Result<Self, String> {
        let arch = r.get_architecture().unwrap_or_default();
        if arch != "qwen3next" {
            return Err(format!("arch is '{}', expected 'qwen3next'", arch));
        }
        let m = |k: &str| -> Result<usize, String> {
            r.get_u32_meta(&format!("{}.{}", arch, k))
                .map(|v| v as usize)
                .ok_or_else(|| format!("missing metadata {}.{}", arch, k))
        };

        let n_layers = m("block_count").unwrap_or(48);
        let d_model = m("embedding_length").unwrap_or(2048);
        let n_attn_heads = m("attention.head_count").unwrap_or(16);
        let n_kv_heads = m("attention.head_count_kv").unwrap_or(2);
        let head_dim = 256;
        let rot_dim = m("rope.dimension_count").unwrap_or(64);
        let rope_theta = r
            .get_f32_meta(&format!("{}.rope.freq_base", arch))
            .unwrap_or(5_000_000.0);
        let eps = r
            .get_f32_meta(&format!("{}.attention.layer_norm_rms_epsilon", arch))
            .unwrap_or(1e-6);

        let n_experts = m("expert_count").unwrap_or(512);
        let top_k = m("expert_used_count").unwrap_or(10);
        let d_ff_exp = m("expert_feed_forward_length").unwrap_or(512);
        let d_ff_shexp = m("expert_shared_feed_forward_length").unwrap_or(512);

        let vocab = r
            .tensors
            .get("token_embd.weight")
            .map(|t| t.dims[1] as usize)
            .unwrap_or(151936);

        let add_bos = r
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .map(|v| format!("{:?}", v).contains("true"))
            .unwrap_or(false);
        let bos_id = if add_bos {
            r.get_u32_meta("tokenizer.ggml.bos_token_id")
        } else {
            None
        };
        let eos_id = r
            .get_u32_meta("tokenizer.ggml.eos_token_id")
            .or(Some(151645));

        Ok(Self {
            n_layers,
            d_model,
            vocab,
            eps,
            n_attn_heads,
            n_kv_heads,
            head_dim,
            rot_dim,
            rope_theta,
            ssm_d_inner: 4096,
            ssm_d_state: 128,
            ssm_d_conv: 4,
            ssm_n_groups: 16,
            ssm_num_v_heads: 32,
            ssm_dt_rank: 32,
            ssm_qkv_dim: 8192,
            n_experts,
            top_k,
            d_ff_exp,
            d_ff_shexp,
            bos_id,
            eos_id,
        })
    }
}

/// Rolling 1D convolution buffer and recurrent state matrix per SSM layer.
#[repr(C, align(64))]
pub struct SsmState {
    pub conv_history: Vec<f32>, // [d_conv, qkv_dim] = [4, 8192] = 32,768 floats
    pub conv_cursor: usize,
    pub ssm_state: Vec<f32>, // [num_v_heads, d_state, d_state] = [32, 128, 128] = 524,288 floats
}

impl SsmState {
    pub fn new(d_conv: usize, qkv_dim: usize, num_v_heads: usize, d_state: usize) -> Self {
        Self {
            conv_history: vec![0.0f32; d_conv * qkv_dim],
            conv_cursor: 0,
            ssm_state: vec![0.0f32; num_v_heads * d_state * d_state],
        }
    }

    pub fn reset(&mut self) {
        self.conv_history.fill(0.0);
        self.conv_cursor = 0;
        self.ssm_state.fill(0.0);
    }
}

/// Cache for Key and Value activations for Attention layers ($l % 4 == 3$).
pub struct KvCache {
    pub k: Vec<f32>, // [max_ctx * n_kv_heads * head_dim]
    pub v: Vec<f32>,
    pub kv_dim: usize,
}

impl KvCache {
    pub fn new(max_ctx: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        let kv_dim = n_kv_heads * head_dim;
        Self {
            k: vec![0.0f32; max_ctx * kv_dim],
            v: vec![0.0f32; max_ctx * kv_dim],
            kv_dim,
        }
    }
}

/// Stage-level latency telemetry in milliseconds for a single forward pass.
#[derive(Debug, Clone, Copy, Default)]
pub struct StageTelemetry {
    pub ssm_ms: f64,
    pub attn_ms: f64,
    pub router_ms: f64,
    pub expert_read_ms: f64,
    pub expert_compute_ms: f64,
    pub shexp_ms: f64,
    pub lm_head_ms: f64,
    pub total_ms: f64,
}

/// Tensor metadata and per-expert byte stride for MoE layers.
#[derive(Debug, Clone)]
pub struct LayerMoETensors {
    pub gate_info: GgufTensorInfo,
    pub up_info: GgufTensorInfo,
    pub down_info: GgufTensorInfo,
    pub g_per: usize,
    pub u_per: usize,
    pub d_per: usize,
    pub is_vrc_asym64: bool,
}

/// Dedicated per-attractor scratchpad enabling zero-allocation parallel MoE evaluation.
#[derive(Debug, Clone, Default)]
pub struct ExpertScratchpad {
    pub raw_bytes: Vec<u8>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub act: Vec<f32>,
    pub down: Vec<f32>,
}

impl ExpertScratchpad {
    pub fn new(max_expert_bytes: usize, d_ff: usize, d_model: usize) -> Self {
        Self {
            raw_bytes: vec![0u8; max_expert_bytes],
            gate: vec![0.0f32; d_ff],
            up: vec![0.0f32; d_ff],
            act: vec![0.0f32; d_ff],
            down: vec![0.0f32; d_model],
        }
    }
}

/// Distribution and coverage statistics for MoE expert routing.
#[derive(Debug, Clone, Default)]
pub struct ExpertActivationDistribution {
    pub total_expert_evaluations: u64,
    pub unique_experts_activated: usize,
    pub top10_pct_coverage: f64,
    pub top20_pct_coverage: f64,
    pub top30_pct_coverage: f64,
}

/// Full Qwen3-Next MoE Model Runtime.
pub struct Qwen3NextModel {
    pub reader: Arc<GgufMmapTensorReader>,
    pub vrc_autonomous: Option<Arc<VrcAutonomousModel>>,
    pub cfg: Qwen3NextConfig,
    pub tokenizer: VersorCTokenizer,
    pub tier_store: Option<Arc<PhysicalTierStore>>,
    pub tier_governor: Option<ThermalCoolingGovernor>,
    pub dgpu_pipeline: Option<Arc<versorc_tiering::VulkanTriAttractorPipeline>>,
    pub igpu_pipeline: Option<Arc<versorc_tiering::VulkanTriAttractorPipeline>>,
    pub strata_budget: versorc_tiering::StrataCapacityBudget,
    pub expert_activations: Arc<Vec<std::sync::atomic::AtomicU64>>,
    pub expert_trace: Vec<(usize, usize)>,
    pub max_ctx: usize,
    pub logits: Vec<f32>,
    pub stage_telemetry: StageTelemetry,
    pub recent_tokens: Vec<u32>,

    // Layer-specific states
    pub ssm_states: Vec<Option<SsmState>>, // Index 0..48 (Some for l%4 != 3)
    pub kv_caches: Vec<Option<KvCache>>,   // Index 0..48 (Some for l%4 == 3)

    // Per-token scratchpad buffers (Zero heap allocations in forward pass)
    buf_x: Vec<f32>,
    buf_normed: Vec<f32>,
    buf_post_normed: Vec<f32>,
    // SSM scratchpads
    buf_ssm_qkv: Vec<f32>,
    buf_ssm_conv: Vec<f32>,
    buf_ssm_ba: Vec<f32>,
    buf_ssm_gate: Vec<f32>,
    buf_ssm_out: Vec<f32>,
    buf_v_hat: Vec<f32>,
    buf_delta: Vec<f32>,
    // Attention scratchpads
    buf_q: Vec<f32>,
    buf_q_gate: Vec<f32>,
    buf_q_fused: Vec<f32>,
    buf_attn_scores: Vec<f32>,
    buf_k: Vec<f32>,
    buf_v: Vec<f32>,
    buf_attn_ctx: Vec<f32>,
    buf_attn_out: Vec<f32>,
    // MoE scratchpads
    buf_router_logits: Vec<f32>,
    buf_router_probs: Vec<(usize, f32)>,
    buf_draft_norm: Vec<f32>,
    buf_draft_logits: Vec<f32>,
    buf_draft_probs: Vec<(usize, f32)>,
    buf_moe_out: Vec<f32>,
    buf_shexp_gate: Vec<f32>,
    buf_shexp_up: Vec<f32>,
    buf_shexp_act: Vec<f32>,
    buf_shexp_out: Vec<f32>,
    buf_sinp_w: Vec<f32>,
    scratch_dgpu: ExpertScratchpad,
    scratch_igpu: ExpertScratchpad,
    scratch_cpu: ExpertScratchpad,
    pub layer_moe_tensors: Vec<LayerMoETensors>,
    pub tag_table: DopExpertTagTable,
    pub vault: TriAttractorLayerVault,
    pub remote_dispatcher: Option<crate::moe_distributed::ParallelDistributedMoEDispatcher>,
}

impl Qwen3NextModel {
    /// Loads a `qwen3next` GGUF model and connects it to the physical strata tiers.
    pub fn open(
        path: &str,
        max_ctx: usize,
        explicit_dram_budget: Option<usize>,
        explicit_zram_budget: Option<usize>,
    ) -> Result<Self, String> {
        let reader = Arc::new(GgufMmapTensorReader::open(path).map_err(|e| e.to_string())?);
        let cfg = Qwen3NextConfig::from_reader(&reader)?;
        let tokenizer = VersorCTokenizer::from_gguf_reader(&reader)
            .ok_or_else(|| "tokenizer vocabulary missing from GGUF".to_string())?;

        // Initialize layer states
        let mut ssm_states = Vec::with_capacity(cfg.n_layers);
        let mut kv_caches = Vec::with_capacity(cfg.n_layers);

        for l in 0..cfg.n_layers {
            if l % 4 == 3 {
                // Attention Layer
                ssm_states.push(None);
                kv_caches.push(Some(KvCache::new(max_ctx, cfg.n_kv_heads, cfg.head_dim)));
            } else {
                // SSM Layer
                ssm_states.push(Some(SsmState::new(
                    cfg.ssm_d_conv,
                    cfg.ssm_qkv_dim,
                    cfg.ssm_num_v_heads,
                    cfg.ssm_d_state,
                )));
                kv_caches.push(None);
            }
        }

        // Proportional Multi-Strata Budget Policy (α = 0.80) with dynamic Vulkan memory budget
        let host_avail = versorc_tiering::ProportionalBudgetPolicy::read_host_mem_available();
        let dual_vulkan = versorc_tiering::DualGpuVulkanContext::init(0.80).ok();
        let vram_budget_bytes = dual_vulkan
            .as_ref()
            .and_then(|ctx| ctx.dgpu.as_ref())
            .map(|d| d.heap_budget_bytes)
            .unwrap_or(0);

        let budget_policy = versorc_tiering::ProportionalBudgetPolicy::default();
        let slot_size = 2 * 1024 * 1024; // 2 MiB per Qwen3-Next expert slot
        let strata_budget = budget_policy.calculate_strata_budgets(
            host_avail,
            vram_budget_bytes,
            explicit_dram_budget,
            slot_size,
        );

        let host_telem = probe_host_memory_telemetry();
        let zram_usable_bytes = (host_telem.zram_disksize_bytes as f64 * 0.80) as u64;
        let tier_budgets = DeviceTierBudgets {
            vram_budget_bytes: strata_budget.vram_hot_bytes as u64,
            dram_budget_bytes: strata_budget.dram_warm_bytes as u64,
            zram_budget_bytes: zram_usable_bytes.max(strata_budget.zram_cool_physical_bytes as u64),
        };
        let mut tier_governor = ThermalCoolingGovernor::new(tier_budgets, 16, 2);

        let dram_cap = strata_budget.dram_warm_bytes;
        let zram_cap = explicit_zram_budget.unwrap_or(tier_budgets.zram_budget_bytes as usize);

        // Level 1: VRAM Hot Expert Arena & Vulkan Tri-Attractor Pipelines
        let (dgpu_pipeline, igpu_pipeline) =
            if let Ok(dual_ctx) = versorc_tiering::DualGpuVulkanContext::init(0.75) {
                let d_pipe = if let Some(ref dgpu) = dual_ctx.dgpu {
                    match versorc_tiering::VulkanTriAttractorPipeline::create(Arc::clone(dgpu)) {
                        Ok(p) => Some(Arc::new(p)),
                        Err(_) => None,
                    }
                } else {
                    None
                };
                let i_pipe = if let Some(ref igpu) = dual_ctx.igpu {
                    match versorc_tiering::VulkanTriAttractorPipeline::create(Arc::clone(igpu)) {
                        Ok(p) => Some(Arc::new(p)),
                        Err(_) => None,
                    }
                } else {
                    None
                };
                (d_pipe, i_pipe)
            } else {
                (None, None)
            };
        let vram_arena_opt: Option<Arc<versorc_tiering::VramHotExpertArena>> = None;

        // Level 4: Initialize IoUringNvmeDirectReader if on Linux, otherwise fallback to direct mmap
        #[cfg(target_os = "linux")]
        let backing_reader: Arc<dyn versorc_tiering::NvmeBackingReader> = {
            if let Ok(uring) = versorc_tiering::IoUringNvmeDirectReader::open(path, 64) {
                Arc::new(uring)
            } else {
                Arc::new(unsafe {
                    GgufDirectBackingReader::from_raw_mmap(
                        reader.raw_mmap_ptr(),
                        reader.raw_mmap_len(),
                    )
                })
            }
        };

        #[cfg(not(target_os = "linux"))]
        let backing_reader: Arc<dyn versorc_tiering::NvmeBackingReader> = Arc::new(unsafe {
            GgufDirectBackingReader::from_raw_mmap(reader.raw_mmap_ptr(), reader.raw_mmap_len())
        });

        let tier_store = PhysicalTierStore::with_vram_and_backing(
            vram_arena_opt,
            dram_cap,
            zram_cap,
            Some(backing_reader),
        )
        .ok()
        .map(Arc::new);

        // Discover per-layer MoE tensor metadata and register all 24,576 expert blocks into PhysicalTierStore
        let mut layer_moe_tensors = Vec::with_capacity(cfg.n_layers);
        let mut tag_table = DopExpertTagTable::new(cfg.n_layers, cfg.n_experts);
        let vault = TriAttractorLayerVault::new(cfg.d_model);

        for l in 0..cfg.n_layers {
            let g_name = format!("blk.{}.ffn_gate_exps.weight", l);
            let u_name = format!("blk.{}.ffn_up_exps.weight", l);
            let d_name = format!("blk.{}.ffn_down_exps.weight", l);

            let g = reader
                .tensors
                .get(&g_name)
                .ok_or_else(|| format!("Missing {}", g_name))?;
            let u = reader
                .tensors
                .get(&u_name)
                .ok_or_else(|| format!("Missing {}", u_name))?;
            let d = reader
                .tensors
                .get(&d_name)
                .ok_or_else(|| format!("Missing {}", d_name))?;

            let g_per = g.size_bytes / cfg.n_experts;
            let u_per = u.size_bytes / cfg.n_experts;
            let d_per = d.size_bytes / cfg.n_experts;

            let gate_info = GgufTensorInfo {
                name: format!("blk.{}.ffn_gate_exps", l),
                n_dims: 2,
                dims: vec![g.dims[0], g.dims[1]],
                tensor_type: g.tensor_type,
                offset: 0,
                size_bytes: g_per,
            };
            let up_info = GgufTensorInfo {
                name: format!("blk.{}.ffn_up_exps", l),
                n_dims: 2,
                dims: vec![u.dims[0], u.dims[1]],
                tensor_type: u.tensor_type,
                offset: 0,
                size_bytes: u_per,
            };
            let down_info = GgufTensorInfo {
                name: format!("blk.{}.ffn_down_exps", l),
                n_dims: 2,
                dims: vec![d.dims[0], d.dims[1]],
                tensor_type: d.tensor_type,
                offset: 0,
                size_bytes: d_per,
            };

            let is_vrc_asym64 = g.tensor_type == VRC_EXPERT_FORMAT_ASYM64;

            layer_moe_tensors.push(LayerMoETensors {
                gate_info,
                up_info,
                down_info,
                g_per,
                u_per,
                d_per,
                is_vrc_asym64,
            });

            for e in 0..cfg.n_experts {
                let id = BlockId::new(l as u16, e as u16, BlockKind::RoutedExpert);
                let g_off = reader.data_offset + g.offset + (e * g_per) as u64;
                let u_off = reader.data_offset + u.offset + (e * u_per) as u64;
                let d_off = reader.data_offset + d.offset + (e * d_per) as u64;

                let desc = BlockDescriptor {
                    id,
                    gate_bytes: g_per as u32,
                    up_bytes: u_per as u32,
                    down_bytes: d_per as u32,
                    down_ggml_type: d.tensor_type,
                    digest: WeightDigest([0; 32]), // Skip hashing 46 GB at startup
                };
                let extents = vec![
                    NvmeExtent {
                        offset: g_off,
                        len: g_per,
                    },
                    NvmeExtent {
                        offset: u_off,
                        len: u_per,
                    },
                    NvmeExtent {
                        offset: d_off,
                        len: d_per,
                    },
                ];

                if let Some(ref store) = tier_store {
                    let _ = store.register_nvme_cold_block(desc, extents);
                    tier_governor.register_block(
                        id,
                        (g_per + u_per + d_per) as u64,
                        versorc_tiering::MemoryTier::NvmeCold,
                    );
                }

                let _ = tag_table.set_expert(
                    l,
                    e,
                    3,
                    ProcessingAttractor::HostCpu,
                    d.tensor_type as u8,
                    g_off,
                    (g_per + u_per + d_per) as u32,
                    [0u8; 32],
                );
            }
        }

        if let Some(ref store) = tier_store {
            for l in 0..cfg.n_layers {
                for e in 0..cfg.n_experts {
                    let id = BlockId::new(l as u16, e as u16, BlockKind::RoutedExpert);
                    let attr = store.get_attractor(&id);
                    let tier = match attr {
                        ProcessingAttractor::DiscreteGpu => 0,
                        ProcessingAttractor::IntegratedGpu => 1,
                        ProcessingAttractor::HostCpu => 3,
                    };
                    if let Some(idx) = tag_table.index_of(l, e) {
                        tag_table.current_tiers[idx] = tier;
                        tag_table.target_attractors[idx] = attr as u8;
                    }
                }
            }
        }

        let d = cfg.d_model;
        let d_ff_exp = cfg.d_ff_exp;
        let exp_scratch_len = layer_moe_tensors
            .iter()
            .map(|m| m.g_per + m.u_per + m.d_per)
            .max()
            .unwrap_or((2048 * 512 + 2048 * 512 + 512 * 2048) * 2);

        let total_experts = cfg.n_layers * cfg.n_experts;
        let mut expert_activations_vec = Vec::with_capacity(total_experts);
        for _ in 0..total_experts {
            expert_activations_vec.push(std::sync::atomic::AtomicU64::new(0));
        }
        let expert_activations = Arc::new(expert_activations_vec);

        Ok(Self {
            reader,
            vrc_autonomous: None,
            cfg,
            tokenizer,
            tier_store,
            tier_governor: Some(tier_governor),
            dgpu_pipeline,
            igpu_pipeline,
            strata_budget,
            expert_activations,
            expert_trace: Vec::new(),
            max_ctx,
            logits: vec![0.0f32; 151936],
            stage_telemetry: StageTelemetry::default(),
            ssm_states,
            kv_caches,
            buf_x: vec![0.0f32; d],
            buf_normed: vec![0.0f32; d],
            buf_post_normed: vec![0.0f32; d],
            buf_ssm_qkv: vec![0.0f32; 8192],
            buf_ssm_conv: vec![0.0f32; 8192],
            buf_ssm_ba: vec![0.0f32; 64],
            buf_ssm_gate: vec![0.0f32; 4096],
            buf_ssm_out: vec![0.0f32; 4096],
            buf_v_hat: vec![0.0f32; 128],
            buf_delta: vec![0.0f32; 128],
            buf_q: vec![0.0f32; 4096],
            buf_q_gate: vec![0.0f32; 4096],
            buf_q_fused: vec![0.0f32; 8192],
            buf_attn_scores: vec![0.0f32; max_ctx],
            buf_k: vec![0.0f32; 512],
            buf_v: vec![0.0f32; 512],
            buf_attn_ctx: vec![0.0f32; 4096],
            buf_attn_out: vec![0.0f32; d],
            buf_router_logits: vec![0.0f32; 512],
            buf_router_probs: vec![(0usize, 0.0f32); 512],
            buf_draft_norm: vec![0.0f32; d],
            buf_draft_logits: vec![0.0f32; 512],
            buf_draft_probs: vec![(0usize, 0.0f32); 512],
            recent_tokens: Vec::with_capacity(128),
            buf_moe_out: vec![0.0f32; d],
            buf_shexp_gate: vec![0.0f32; d_ff_exp],
            buf_shexp_up: vec![0.0f32; d_ff_exp],
            buf_shexp_act: vec![0.0f32; d_ff_exp],
            buf_shexp_out: vec![0.0f32; d],
            buf_sinp_w: vec![0.0f32; d],
            scratch_dgpu: ExpertScratchpad::new(exp_scratch_len, d_ff_exp, d),
            scratch_igpu: ExpertScratchpad::new(exp_scratch_len, d_ff_exp, d),
            scratch_cpu: ExpertScratchpad::new(exp_scratch_len, d_ff_exp, d),
            layer_moe_tensors,
            tag_table,
            vault,
            remote_dispatcher: None,
        })
    }

    /// Opens an autonomous .vrc v6 container without touching GGUF.
    /// Loads vocabulary, geometry, embeddings, attention and MoE strata directly from mmap.
    pub fn open_autonomous(vrc_path: &str, max_ctx: usize) -> Result<Self, String> {
        let vrc = Arc::new(
            versorc_core::vrc::VrcAutonomousModel::open(vrc_path).map_err(|e| {
                format!(
                    "Failed to open autonomous .vrc model container '{}': {}",
                    vrc_path, e
                )
            })?,
        );
        let h = &vrc.header;

        let cfg = Qwen3NextConfig {
            n_layers: h.n_layers as usize,
            d_model: h.d_model as usize,
            vocab: h.vocab_size as usize,
            eps: if h.rms_norm_eps > 0.0 {
                h.rms_norm_eps
            } else {
                1e-6
            },
            n_attn_heads: h.n_heads as usize,
            n_kv_heads: h.n_kv_heads as usize,
            head_dim: if h.head_dim > 0 {
                h.head_dim as usize
            } else {
                256
            },
            rot_dim: 64,
            rope_theta: if h.rope_freq_base > 0.0 {
                h.rope_freq_base
            } else {
                10000.0
            },
            ssm_d_inner: (h.d_model as usize) * 2,
            ssm_d_state: 128,
            ssm_d_conv: 4,
            ssm_n_groups: 1,
            ssm_num_v_heads: 32,
            ssm_dt_rank: 16,
            ssm_qkv_dim: 4096,
            n_experts: h.n_experts as usize,
            top_k: h.n_experts_active as usize,
            d_ff_exp: h.moe_expert_dim as usize,
            d_ff_shexp: h.ffn_hidden_dim as usize,
            bos_id: if vrc.tokenizer_header.bos_token_id > 0 {
                Some(vrc.tokenizer_header.bos_token_id)
            } else {
                None
            },
            eos_id: if vrc.tokenizer_header.eos_token_id > 0 {
                Some(vrc.tokenizer_header.eos_token_id)
            } else {
                None
            },
        };

        let mmap_slice =
            unsafe { std::slice::from_raw_parts(vrc.raw_mmap_ptr(), vrc.raw_mmap_len()) };
        let tokenizer = VersorCTokenizer::from_vrc_mmap(mmap_slice, &vrc.header)
            .map_err(|e| format!("Failed to initialize tokenizer from vrc mmap: {}", e))?;

        let mut ssm_states = Vec::with_capacity(cfg.n_layers);
        let mut kv_caches = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            ssm_states.push(None);
            kv_caches.push(Some(KvCache::new(max_ctx, cfg.n_kv_heads, cfg.head_dim)));
        }

        let reader = Arc::new(GgufMmapTensorReader::empty());
        let strata_budget = versorc_tiering::StrataCapacityBudget::default();
        let total_experts = cfg.n_layers * cfg.n_experts;
        let mut expert_activations_vec = Vec::with_capacity(total_experts);
        for _ in 0..total_experts {
            expert_activations_vec.push(std::sync::atomic::AtomicU64::new(0));
        }
        let expert_activations = Arc::new(expert_activations_vec);

        let d = cfg.d_model;
        let d_ff_exp = cfg.d_ff_exp;
        let vocab = cfg.vocab;
        let n_attn_heads = cfg.n_attn_heads;
        let n_kv_heads = cfg.n_kv_heads;
        let head_dim = cfg.head_dim;
        let n_experts = cfg.n_experts;
        let exp_scratch_len = 8 * 1024 * 1024;
        let tag_table = DopExpertTagTable::new(cfg.n_layers, cfg.n_experts);
        let vault = TriAttractorLayerVault::new(cfg.d_model);

        let (dgpu_pipeline, igpu_pipeline) =
            if let Ok(dual_ctx) = versorc_tiering::DualGpuVulkanContext::init(0.75) {
                let d_pipe = if let Some(ref dgpu) = dual_ctx.dgpu {
                    match versorc_tiering::VulkanTriAttractorPipeline::create(Arc::clone(dgpu)) {
                        Ok(p) => Some(Arc::new(p)),
                        Err(_) => None,
                    }
                } else {
                    None
                };
                let i_pipe = if let Some(ref igpu) = dual_ctx.igpu {
                    match versorc_tiering::VulkanTriAttractorPipeline::create(Arc::clone(igpu)) {
                        Ok(p) => Some(Arc::new(p)),
                        Err(_) => None,
                    }
                } else {
                    None
                };
                (d_pipe, i_pipe)
            } else {
                (None, None)
            };

        Ok(Self {
            reader,
            vrc_autonomous: Some(vrc),
            cfg,
            tokenizer,
            tier_store: None,
            tier_governor: None,
            dgpu_pipeline,
            igpu_pipeline,
            strata_budget,
            expert_activations,
            expert_trace: Vec::new(),
            max_ctx,
            logits: vec![0.0f32; vocab],
            stage_telemetry: StageTelemetry::default(),
            ssm_states,
            kv_caches,
            buf_x: vec![0.0f32; d],
            buf_normed: vec![0.0f32; d],
            buf_post_normed: vec![0.0f32; d],
            buf_ssm_qkv: vec![0.0f32; 8192],
            buf_ssm_conv: vec![0.0f32; 8192],
            buf_ssm_ba: vec![0.0f32; 64],
            buf_ssm_gate: vec![0.0f32; 4096],
            buf_ssm_out: vec![0.0f32; 4096],
            buf_v_hat: vec![0.0f32; 128],
            buf_delta: vec![0.0f32; 128],
            buf_q: vec![0.0f32; (n_attn_heads * head_dim).max(4096)],
            buf_q_gate: vec![0.0f32; (n_attn_heads * head_dim).max(4096)],
            buf_q_fused: vec![0.0f32; (n_attn_heads * head_dim * 2).max(8192)],
            buf_attn_scores: vec![0.0f32; max_ctx],
            buf_k: vec![0.0f32; (n_kv_heads * head_dim).max(512)],
            buf_v: vec![0.0f32; (n_kv_heads * head_dim).max(512)],
            buf_attn_ctx: vec![0.0f32; (n_attn_heads * head_dim).max(4096)],
            buf_attn_out: vec![0.0f32; d],
            buf_router_logits: vec![0.0f32; n_experts.max(512)],
            buf_router_probs: vec![(0usize, 0.0f32); n_experts.max(512)],
            buf_draft_norm: vec![0.0f32; d],
            buf_draft_logits: vec![0.0f32; n_experts.max(512)],
            buf_draft_probs: vec![(0usize, 0.0f32); n_experts.max(512)],
            recent_tokens: Vec::with_capacity(128),
            buf_moe_out: vec![0.0f32; d],
            buf_shexp_gate: vec![0.0f32; d_ff_exp.max(2816)],
            buf_shexp_up: vec![0.0f32; d_ff_exp.max(2816)],
            buf_shexp_act: vec![0.0f32; d_ff_exp.max(2816)],
            buf_shexp_out: vec![0.0f32; d],
            buf_sinp_w: vec![0.0f32; d],
            scratch_dgpu: ExpertScratchpad::new(exp_scratch_len, d_ff_exp, d),
            scratch_igpu: ExpertScratchpad::new(exp_scratch_len, d_ff_exp, d),
            scratch_cpu: ExpertScratchpad::new(exp_scratch_len, d_ff_exp, d),
            layer_moe_tensors: Vec::new(),
            tag_table,
            vault,
            remote_dispatcher: None,
        })
    }

    /// Attaches a remote distributed MoE dispatcher (powered by `versorc-libdis`).
    pub fn with_remote_dispatcher(
        mut self,
        dispatcher: crate::moe_distributed::ParallelDistributedMoEDispatcher,
    ) -> Self {
        self.remote_dispatcher = Some(dispatcher);
        self
    }

    /// Access to underlying `PhysicalTierStore`.
    pub fn tier_store(&self) -> Option<&Arc<PhysicalTierStore>> {
        self.tier_store.as_ref()
    }

    /// Resets all recurrent SSM states and Attention KV caches for a new session.
    pub fn reset_cache(&mut self) {
        for s in self.ssm_states.iter_mut().flatten() {
            s.reset();
        }
        for k in self.kv_caches.iter_mut().flatten() {
            k.k.fill(0.0);
            k.v.fill(0.0);
        }
        self.expert_trace.clear();
        self.recent_tokens.clear();
    }

    /// Empirical pool hit rate from PhysicalTierStore.
    pub fn pool_hit_rate(&self) -> f64 {
        if let Some(store) = &self.tier_store {
            let tel = store.telemetry();
            let hits = tel.hits_dram_warm + tel.hits_vram_hot + tel.hits_zram_cool;
            let total = hits + tel.hits_nvme_cold;
            if total > 0 {
                hits as f64 / total as f64
            } else {
                1.0
            }
        } else {
            1.0
        }
    }

    pub fn pool_hits(&self) -> u64 {
        self.tier_store
            .as_ref()
            .map(|s| {
                let t = s.telemetry();
                t.hits_dram_warm + t.hits_vram_hot + t.hits_zram_cool
            })
            .unwrap_or(0)
    }

    pub fn pool_fetches(&self) -> u64 {
        self.tier_store
            .as_ref()
            .map(|s| s.telemetry().hits_nvme_cold)
            .unwrap_or(0)
    }

    /// Greedy argmax over output logits.
    pub fn argmax(&self) -> u32 {
        let mut best = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in self.logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best = i as u32;
            }
        }
        best
    }

    /// Prefills the prompt tokens into KV cache and SSM states.
    /// Prefills `tokens` starting at `start_pos`. Returns the next token position.
    pub fn prefill_at(&mut self, tokens: &[u32], start_pos: usize) -> Result<usize, String> {
        let mut pos = start_pos;
        for &t in tokens {
            if pos >= self.max_ctx {
                return Err(format!(
                    "Prompt length {} at start_pos {} exceeds max context {}",
                    tokens.len(),
                    start_pos,
                    self.max_ctx
                ));
            }
            self.forward(t, pos)?;
            self.recent_tokens.push(t);
            pos += 1;
        }
        if self.recent_tokens.len() > 128 {
            let excess = self.recent_tokens.len() - 128;
            self.recent_tokens.drain(0..excess);
        }
        Ok(pos)
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<usize, String> {
        self.prefill_at(tokens, 0)
    }

    /// Prefills tokens reusing cache if available.
    pub fn prefill_cached(&mut self, tokens: &[u32]) -> Result<(usize, usize), String> {
        self.reset_cache();
        let target_len = tokens.len().saturating_sub(1);
        if target_len > 0 {
            let pos = self.prefill_at(&tokens[..target_len], 0)?;
            Ok((pos, 0))
        } else {
            Ok((0, 0))
        }
    }

    /// Single autoregressive generation step with optional grammar constraint.
    pub fn step_generate_constrained(
        &mut self,
        token: u32,
        pos: usize,
        params: &crate::sampler::SamplingParams,
        rng_unit: f32,
        constraint: Option<&mut crate::grammar::GrammarConstraint>,
    ) -> Result<(u32, bool), String> {
        if pos >= self.max_ctx {
            return Err(format!(
                "Position {} exceeds max context {}",
                pos, self.max_ctx
            ));
        }
        self.forward(token, pos)?;
        let (next_tok, should_stop) = crate::sampler::sample_token_constrained(
            &mut self.logits,
            &self.recent_tokens,
            params,
            rng_unit,
            constraint,
        );
        self.recent_tokens.push(next_tok);
        if self.recent_tokens.len() > 128 {
            let excess = self.recent_tokens.len() - 128;
            self.recent_tokens.drain(0..excess);
        }
        Ok((next_tok, should_stop))
    }

    /// Single autoregressive generation step.
    pub fn step_generate(
        &mut self,
        token: u32,
        pos: usize,
        params: &crate::sampler::SamplingParams,
        rng_unit: f32,
    ) -> Result<u32, String> {
        self.step_generate_constrained(token, pos, params, rng_unit, None)
            .map(|(t, _)| t)
    }

    /// Evaluates Attention GQA block for layer `l` (where `l % 4 == 3`).
    fn forward_attention(&mut self, l: usize, pos: usize) -> Result<(), String> {
        let nh = self.cfg.n_attn_heads; // 16
        let nkv = self.cfg.n_kv_heads; // 2
        let hd = self.cfg.head_dim; // 256
        let rot = self.cfg.rot_dim; // 64
        let eps = self.cfg.eps;

        if let Some(ref vrc) = self.vrc_autonomous {
            let normed_sums = block_sums(&self.buf_normed);
            let q_bytes = vrc.layer_attn_q(l).ok_or("Missing layer attn_q in vrc")?;
            let k_bytes = vrc.layer_attn_k(l).ok_or("Missing layer attn_k in vrc")?;
            let v_bytes = vrc.layer_attn_v(l).ok_or("Missing layer attn_v in vrc")?;

            matvec_asym64(
                q_bytes,
                nh * hd,
                self.cfg.d_model,
                &self.buf_normed,
                &normed_sums,
                &mut self.buf_q[..nh * hd],
            );
            matvec_asym64(
                k_bytes,
                nkv * hd,
                self.cfg.d_model,
                &self.buf_normed,
                &normed_sums,
                &mut self.buf_k[..nkv * hd],
            );
            matvec_asym64(
                v_bytes,
                nkv * hd,
                self.cfg.d_model,
                &self.buf_normed,
                &normed_sums,
                &mut self.buf_v[..nkv * hd],
            );

            if let Some(qk_norm) = vrc.layer_qk_norm(l) {
                if qk_norm.len() >= 2 * hd {
                    head_rms_norm(&mut self.buf_q, &qk_norm[..hd], nh, hd, eps);
                    head_rms_norm(&mut self.buf_k, &qk_norm[hd..2 * hd], nkv, hd, eps);
                }
            }

            apply_partial_rope(&mut self.buf_q, nh, hd, rot, pos, self.cfg.rope_theta);
            apply_partial_rope(&mut self.buf_k, nkv, hd, rot, pos, self.cfg.rope_theta);

            let kv_dim = nkv * hd;
            if let Some(ref mut kv_cache) = self.kv_caches[l] {
                let offset = pos * kv_dim;
                if offset + kv_dim <= kv_cache.k.len() {
                    kv_cache.k[offset..offset + kv_dim].copy_from_slice(&self.buf_k[..kv_dim]);
                    kv_cache.v[offset..offset + kv_dim].copy_from_slice(&self.buf_v[..kv_dim]);
                }

                let scale = 1.0 / (hd as f32).sqrt();
                let heads_per_kv = nh / nkv;

                for h in 0..nh {
                    let kv_h = h / heads_per_kv;
                    let q_slice = &self.buf_q[h * hd..(h + 1) * hd];

                    let mut max_s = f32::NEG_INFINITY;
                    for p in 0..=pos {
                        let k_cached =
                            &kv_cache.k[p * kv_dim + kv_h * hd..p * kv_dim + (kv_h + 1) * hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q_slice[d] * k_cached[d];
                        }
                        let s = dot * scale;
                        self.buf_attn_scores[p] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }

                    let mut sum_exp = 0.0f32;
                    for p in 0..=pos {
                        let e = (self.buf_attn_scores[p] - max_s).exp();
                        self.buf_attn_scores[p] = e;
                        sum_exp += e;
                    }
                    let inv_sum = 1.0 / sum_exp.max(1e-12);

                    let ctx_chunk = &mut self.buf_attn_ctx[h * hd..(h + 1) * hd];
                    ctx_chunk.fill(0.0);

                    for p in 0..=pos {
                        let weight = self.buf_attn_scores[p] * inv_sum;
                        let v_cached =
                            &kv_cache.v[p * kv_dim + kv_h * hd..p * kv_dim + (kv_h + 1) * hd];
                        for d in 0..hd {
                            ctx_chunk[d] += weight * v_cached[d];
                        }
                    }
                }
            }

            let out_bytes = vrc
                .layer_attn_out(l)
                .ok_or("Missing layer attn_out in vrc")?;
            let ctx_sums = block_sums(&self.buf_attn_ctx[..nh * hd]);
            matvec_asym64(
                out_bytes,
                self.cfg.d_model,
                nh * hd,
                &self.buf_attn_ctx[..nh * hd],
                &ctx_sums,
                &mut self.buf_attn_out[..self.cfg.d_model],
            );

            for i in 0..self.cfg.d_model {
                self.buf_x[i] += self.buf_attn_out[i];
            }
            return Ok(());
        }

        // 1. MatVec for Q + Gate: [2048 -> 8192]
        // Note: In qwen3next, attn_q.weight outputs [2 * head_dim, n_heads] = [512, 16] interleaved per head:
        // For head h in 0..16, Q[h] is q_fused[h * 512 .. h * 512 + 256] and Gate[h] is q_fused[h * 512 + 256 .. (h + 1) * 512].
        let q_name = format!("blk.{}.attn_q.weight", l);
        let q_info = self
            .reader
            .tensors
            .get(&q_name)
            .ok_or("Missing attn_q tensor")?;
        let q_data = self
            .reader
            .get_tensor_data(&q_name)
            .ok_or("Missing attn_q data")?;
        gguf_matvec_in_place(
            q_info,
            q_data,
            &self.buf_normed,
            &mut self.buf_q_fused,
            None,
        )?;

        for h in 0..nh {
            let src_base = h * 2 * hd;
            let dst_base = h * hd;
            self.buf_q[dst_base..dst_base + hd]
                .copy_from_slice(&self.buf_q_fused[src_base..src_base + hd]);
            self.buf_q_gate[dst_base..dst_base + hd]
                .copy_from_slice(&self.buf_q_fused[src_base + hd..src_base + 2 * hd]);
        }

        // 2. MatVec for K: [2048 -> 512]
        let k_name = format!("blk.{}.attn_k.weight", l);
        let k_info = self
            .reader
            .tensors
            .get(&k_name)
            .ok_or("Missing attn_k tensor")?;
        let k_data = self
            .reader
            .get_tensor_data(&k_name)
            .ok_or("Missing attn_k data")?;
        gguf_matvec_in_place(k_info, k_data, &self.buf_normed, &mut self.buf_k, None)?;

        // 3. MatVec for V: [2048 -> 512]
        let v_name = format!("blk.{}.attn_v.weight", l);
        let v_info = self
            .reader
            .tensors
            .get(&v_name)
            .ok_or("Missing attn_v tensor")?;
        let v_data = self
            .reader
            .get_tensor_data(&v_name)
            .ok_or("Missing attn_v data")?;
        gguf_matvec_in_place(v_info, v_data, &self.buf_normed, &mut self.buf_v, None)?;

        // 4. Head-wise RMSNorm on Q and K
        let q_norm_raw = self
            .reader
            .get_tensor_data(&format!("blk.{}.attn_q_norm.weight", l))
            .ok_or("Missing attn_q_norm")?;
        let q_norm_w: &[f32] =
            unsafe { std::slice::from_raw_parts(q_norm_raw.as_ptr() as *const f32, 256) };
        head_rms_norm(&mut self.buf_q, q_norm_w, nh, hd, eps);

        let k_norm_raw = self
            .reader
            .get_tensor_data(&format!("blk.{}.attn_k_norm.weight", l))
            .ok_or("Missing attn_k_norm")?;
        let k_norm_w: &[f32] =
            unsafe { std::slice::from_raw_parts(k_norm_raw.as_ptr() as *const f32, 256) };
        head_rms_norm(&mut self.buf_k, k_norm_w, nkv, hd, eps);

        // 5. Partial RoPE (first 64 dimensions rotated)
        apply_partial_rope(&mut self.buf_q, nh, hd, rot, pos, self.cfg.rope_theta);
        apply_partial_rope(&mut self.buf_k, nkv, hd, rot, pos, self.cfg.rope_theta);

        // 6. Append to KV cache
        let kv_dim = nkv * hd; // 512
        if let Some(ref mut kv_cache) = self.kv_caches[l] {
            let offset = pos * kv_dim;
            if offset + kv_dim <= kv_cache.k.len() {
                kv_cache.k[offset..offset + kv_dim].copy_from_slice(&self.buf_k);
                kv_cache.v[offset..offset + kv_dim].copy_from_slice(&self.buf_v);
            }

            // 7. Compute GQA Attention Scores and Context
            let scale = 1.0 / (hd as f32).sqrt(); // 1 / 16 = 0.0625
            let heads_per_kv = nh / nkv; // 16 / 2 = 8

            for h in 0..nh {
                let kv_h = h / heads_per_kv;
                let q_slice = &self.buf_q[h * hd..(h + 1) * hd];

                let mut max_s = f32::NEG_INFINITY;

                for p in 0..=pos {
                    let k_cached =
                        &kv_cache.k[p * kv_dim + kv_h * hd..p * kv_dim + (kv_h + 1) * hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q_slice[d] * k_cached[d];
                    }
                    let s = dot * scale;
                    self.buf_attn_scores[p] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }

                let mut sum_exp = 0.0f32;
                for p in 0..=pos {
                    let e = (self.buf_attn_scores[p] - max_s).exp();
                    self.buf_attn_scores[p] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp.max(1e-12);

                let ctx_chunk = &mut self.buf_attn_ctx[h * hd..(h + 1) * hd];
                ctx_chunk.fill(0.0);

                for p in 0..=pos {
                    let weight = self.buf_attn_scores[p] * inv_sum;
                    let v_cached =
                        &kv_cache.v[p * kv_dim + kv_h * hd..p * kv_dim + (kv_h + 1) * hd];
                    for d in 0..hd {
                        ctx_chunk[d] += weight * v_cached[d];
                    }
                }
            }
        }

        // 8. Output Gating with sigmoid(q_gate)
        for i in 0..4096 {
            self.buf_attn_ctx[i] *= sigmoid(self.buf_q_gate[i]);
        }

        // 9. Out projection: [4096 -> 2048]
        let out_name = format!("blk.{}.attn_output.weight", l);
        let out_info = self
            .reader
            .tensors
            .get(&out_name)
            .ok_or("Missing attn_output tensor")?;
        let out_data = self
            .reader
            .get_tensor_data(&out_name)
            .ok_or("Missing attn_output data")?;
        gguf_matvec_in_place(
            out_info,
            out_data,
            &self.buf_attn_ctx,
            &mut self.buf_attn_out,
            None,
        )?;

        // 10. Residual add into hidden state
        for i in 0..self.cfg.d_model {
            self.buf_x[i] += self.buf_attn_out[i];
        }

        Ok(())
    }

    /// Evaluates Mamba-2 / Gated DeltaNet SSM block for layer `l` (where `l % 4 != 3`).
    fn forward_ssm(&mut self, l: usize) -> Result<(), String> {
        let qkv_dim = self.cfg.ssm_qkv_dim; // 8192
        let d_inner = self.cfg.ssm_d_inner; // 4096
        let d_state = self.cfg.ssm_d_state; // 128
        let d_conv = self.cfg.ssm_d_conv; // 4
        let n_groups = self.cfg.ssm_n_groups; // 16
        let num_v_heads = self.cfg.ssm_num_v_heads; // 32
        let v_per_k_group = num_v_heads / n_groups; // 2

        // 1. MatVec for fused QKV: [2048 -> 8192] (Q5_K)
        let qkv_name = format!("blk.{}.attn_qkv.weight", l);
        let qkv_info = self
            .reader
            .tensors
            .get(&qkv_name)
            .ok_or("Missing attn_qkv")?;
        let qkv_data = self
            .reader
            .get_tensor_data(&qkv_name)
            .ok_or("Missing attn_qkv data")?;
        gguf_matvec_in_place(
            qkv_info,
            qkv_data,
            &self.buf_normed,
            &mut self.buf_ssm_qkv,
            None,
        )?;

        // 2. MatVec for SSM Output Gate: [2048 -> 4096] (Q4_K)
        let gate_name = format!("blk.{}.attn_gate.weight", l);
        let gate_info = self
            .reader
            .tensors
            .get(&gate_name)
            .ok_or("Missing attn_gate")?;
        let gate_data = self
            .reader
            .get_tensor_data(&gate_name)
            .ok_or("Missing attn_gate data")?;
        gguf_matvec_in_place(
            gate_info,
            gate_data,
            &self.buf_normed,
            &mut self.buf_ssm_gate,
            None,
        )?;

        // 3. MatVec for Discretization BA: [2048 -> 64] (Q4_K)
        let ba_name = format!("blk.{}.ssm_ba.weight", l);
        let ba_info = self.reader.tensors.get(&ba_name).ok_or("Missing ssm_ba")?;
        let ba_data = self
            .reader
            .get_tensor_data(&ba_name)
            .ok_or("Missing ssm_ba data")?;
        gguf_matvec_in_place(
            ba_info,
            ba_data,
            &self.buf_normed,
            &mut self.buf_ssm_ba,
            None,
        )?;

        // Fetch ssm_a and ssm_dt.bias
        let a_raw = self
            .reader
            .get_tensor_data(&format!("blk.{}.ssm_a", l))
            .ok_or("Missing ssm_a")?;
        let ssm_a: &[f32] = unsafe { std::slice::from_raw_parts(a_raw.as_ptr() as *const f32, 32) };

        let dt_bias_raw = self
            .reader
            .get_tensor_data(&format!("blk.{}.ssm_dt.bias", l))
            .ok_or("Missing ssm_dt.bias")?;
        let ssm_dt_bias: &[f32] =
            unsafe { std::slice::from_raw_parts(dt_bias_raw.as_ptr() as *const f32, 32) };

        // 4. Causal 1D Depthwise Convolution across 8192 channels
        let conv_raw = self
            .reader
            .get_tensor_data(&format!("blk.{}.ssm_conv1d.weight", l))
            .ok_or("Missing ssm_conv1d")?;
        let conv_w: &[f32] = unsafe {
            std::slice::from_raw_parts(conv_raw.as_ptr() as *const f32, conv_raw.len() / 4)
        };

        let state = self.ssm_states[l]
            .as_mut()
            .ok_or("SSM state missing for layer")?;
        let slot_offset = state.conv_cursor * qkv_dim;
        state.conv_history[slot_offset..slot_offset + qkv_dim].copy_from_slice(&self.buf_ssm_qkv);

        for c in 0..qkv_dim {
            let mut acc = 0.0f32;
            for i in 0..d_conv {
                let lag = d_conv - 1 - i;
                let hist_idx = (state.conv_cursor + d_conv - lag) % d_conv;
                let val = state.conv_history[hist_idx * qkv_dim + c];
                let weight = conv_w[c * d_conv + i];
                acc += val * weight;
            }
            self.buf_ssm_conv[c] = silu(acc);
        }
        state.conv_cursor = (state.conv_cursor + 1) % d_conv;

        // 5. Slice Q (2048), K (2048), V (4096) and apply per-head L2 Normalization on Q and K
        let q_dim = n_groups * d_state; // 2048
        let k_dim = n_groups * d_state; // 2048
        let eps = self.cfg.eps;

        for g in 0..n_groups {
            let q_chunk = &mut self.buf_ssm_conv[g * d_state..(g + 1) * d_state];
            let mut sum_sq_q = 0.0f32;
            for &val in q_chunk.iter() {
                sum_sq_q += val * val;
            }
            let inv_norm_q = 1.0 / (sum_sq_q + eps).sqrt();
            for val in q_chunk.iter_mut() {
                *val *= inv_norm_q;
            }

            let k_chunk = &mut self.buf_ssm_conv[q_dim + g * d_state..q_dim + (g + 1) * d_state];
            let mut sum_sq_k = 0.0f32;
            for &val in k_chunk.iter() {
                sum_sq_k += val * val;
            }
            let inv_norm_k = 1.0 / (sum_sq_k + eps).sqrt();
            for val in k_chunk.iter_mut() {
                *val *= inv_norm_k;
            }
        }

        let q_slice = &self.buf_ssm_conv[0..q_dim];
        let k_slice = &self.buf_ssm_conv[q_dim..q_dim + k_dim];
        let v_slice = &self.buf_ssm_conv[q_dim + k_dim..q_dim + k_dim + d_inner];

        // 6. Gated DeltaNet Recurrent Step across all 32 value heads
        // Note: In qwen3next, ssm_ba.weight outputs [2 * (dt_rank / n_groups), n_groups] = [4, 16] interleaved per group:
        // For group g in 0..16 and sub-head s in 0..2 (h = g * 2 + s):
        // beta_raw[h] = buf_ssm_ba[g * 4 + s], alpha_raw[h] = buf_ssm_ba[g * 4 + 2 + s].
        let q_scale = 1.0 / (d_state as f32).sqrt();

        for h in 0..num_v_heads {
            let g = h / v_per_k_group;
            let s = h % v_per_k_group;

            let beta_val = self.buf_ssm_ba[g * (2 * v_per_k_group) + s];
            let alpha_val = self.buf_ssm_ba[g * (2 * v_per_k_group) + v_per_k_group + s];
            let dt_bias_val = ssm_dt_bias[h];
            let a_val = ssm_a[h];

            let dt = softplus(alpha_val + dt_bias_val);
            let decay = (dt * a_val).exp().clamp(0.0, 1.0);
            let write_gate = sigmoid(beta_val);

            let q_g = &q_slice[g * d_state..(g + 1) * d_state];
            let k_g = &k_slice[g * d_state..(g + 1) * d_state];
            let v_h = &v_slice[h * d_state..(h + 1) * d_state];

            let state_offset = h * d_state * d_state;
            let ssm_h = &mut state.ssm_state[state_offset..state_offset + d_state * d_state];

            // A. Decay existing memory: S_h <- decay * S_h
            for val in ssm_h.iter_mut() {
                *val *= decay;
            }

            // B. Memory prediction: v_hat = S_h^T * k_g
            self.buf_v_hat.fill(0.0);
            for i in 0..d_state {
                let k_i = k_g[i];
                let row = &ssm_h[i * d_state..(i + 1) * d_state];
                for (hat, &r) in self.buf_v_hat[..d_state].iter_mut().zip(row) {
                    *hat += k_i * r;
                }
            }

            // C. Gated prediction error: delta = write_gate * (v_h - v_hat)
            for (d, (&vh, &vhat)) in self.buf_delta[..d_state]
                .iter_mut()
                .zip(v_h[..d_state].iter().zip(&self.buf_v_hat[..d_state]))
            {
                *d = write_gate * (vh - vhat);
            }

            // D. Outer-product rank-1 update: S_h <- S_h + k_g (x) delta
            for i in 0..d_state {
                let k_i = k_g[i];
                let row = &mut ssm_h[i * d_state..(i + 1) * d_state];
                for (r, &d) in row[..d_state].iter_mut().zip(&self.buf_delta[..d_state]) {
                    *r += k_i * d;
                }
            }

            // E. Readout: y_h = S_h^T * (q_g * scale)
            let out_h = &mut self.buf_ssm_out[h * d_state..(h + 1) * d_state];
            out_h.fill(0.0);
            for i in 0..d_state {
                let scaled_q_i = q_g[i] * q_scale;
                let row = &ssm_h[i * d_state..(i + 1) * d_state];
                for j in 0..d_state {
                    out_h[j] += scaled_q_i * row[j];
                }
            }
        }

        // 7. Per-head RMSNorm on SSM outputs (ssm_norm.weight of length 128)
        let ssm_norm_raw = self
            .reader
            .get_tensor_data(&format!("blk.{}.ssm_norm.weight", l))
            .ok_or("Missing ssm_norm")?;
        let ssm_norm_w: &[f32] =
            unsafe { std::slice::from_raw_parts(ssm_norm_raw.as_ptr() as *const f32, 128) };
        head_rms_norm(
            &mut self.buf_ssm_out,
            ssm_norm_w,
            num_v_heads,
            d_state,
            self.cfg.eps,
        );

        // 8. Elementwise gating with SiLU(attn_gate)
        for i in 0..d_inner {
            self.buf_ssm_out[i] *= silu(self.buf_ssm_gate[i]);
        }

        // 9. Out projection: [4096 -> 2048] (Q4_K)
        let ssm_out_name = format!("blk.{}.ssm_out.weight", l);
        let ssm_out_info = self
            .reader
            .tensors
            .get(&ssm_out_name)
            .ok_or("Missing ssm_out")?;
        let ssm_out_data = self
            .reader
            .get_tensor_data(&ssm_out_name)
            .ok_or("Missing ssm_out data")?;
        gguf_matvec_in_place(
            ssm_out_info,
            ssm_out_data,
            &self.buf_ssm_out,
            &mut self.buf_attn_out,
            None,
        )?;

        // 10. Residual add
        for i in 0..self.cfg.d_model {
            self.buf_x[i] += self.buf_attn_out[i];
        }

        Ok(())
    }

    /// Evaluates MoE Top-10 Routed Experts + Shared Expert for layer `l`.
    fn forward_moe(&mut self, l: usize) -> Result<(), String> {
        let d = self.cfg.d_model;
        let n_exp = self.cfg.n_experts; // 512
        let top_k = self.cfg.top_k; // 10
        let d_ff = self.cfg.d_ff_exp; // 512

        // 1. MoE Router MatVec: [2048 -> 512] (F32)
        let t_router_start = Instant::now();
        if let Some(ref vrc) = self.vrc_autonomous {
            let r_bytes = vrc
                .moe_router_bytes(l)
                .ok_or("Missing router in autonomous vrc")?;
            let rows_n = self.cfg.n_experts;
            let router: &[f32] =
                unsafe { std::slice::from_raw_parts(r_bytes.as_ptr() as *const f32, rows_n * d) };
            for e in 0..rows_n {
                let mut sum = 0.0f32;
                let row = &router[e * d..(e + 1) * d];
                for (&r, &p) in row.iter().zip(&self.buf_post_normed[..d]) {
                    sum += r * p;
                }
                self.buf_router_logits[e] = sum;
            }
        } else {
            let r_name = format!("blk.{}.ffn_gate_inp.weight", l);
            let r_info = self
                .reader
                .tensors
                .get(&r_name)
                .ok_or("Missing ffn_gate_inp")?;
            let r_data = self
                .reader
                .get_tensor_data(&r_name)
                .ok_or("Missing ffn_gate_inp data")?;
            gguf_matvec_in_place(
                r_info,
                r_data,
                &self.buf_post_normed,
                &mut self.buf_router_logits,
                None,
            )?;
        }

        // 2. Softmax over 512 router logits
        let mut max_l = f32::NEG_INFINITY;
        for &v in &self.buf_router_logits {
            if v > max_l {
                max_l = v;
            }
        }
        let mut sum_exp = 0.0f32;
        for i in 0..n_exp {
            let p = (self.buf_router_logits[i] - max_l).exp();
            self.buf_router_probs[i] = (i, p);
            sum_exp += p;
        }
        let inv_sum = 1.0 / sum_exp.max(1e-12);
        for p in self.buf_router_probs.iter_mut() {
            p.1 *= inv_sum;
        }

        // Sort Top-K
        self.buf_router_probs
            .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut active_probs = [(0usize, 0.0f32); 16];
        let k = top_k.min(16);
        active_probs[..k].copy_from_slice(&self.buf_router_probs[..k]);

        // Renormalize Top-K weights
        let top_sum: f32 = active_probs[..k].iter().map(|(_, w)| *w).sum();
        let inv_top = 1.0 / top_sum.max(1e-12);
        for p in active_probs[..k].iter_mut() {
            p.1 *= inv_top;
        }
        self.stage_telemetry.router_ms += t_router_start.elapsed().as_secs_f64() * 1000.0;

        // Track empirical activation frequency (Task T-0.2)
        for &(expert, _) in &active_probs[..k] {
            let global_idx = l * self.cfg.n_experts + expert;
            if global_idx < self.expert_activations.len() {
                self.expert_activations[global_idx]
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            self.expert_trace.push((l, expert));
        }

        self.buf_moe_out.fill(0.0);
        self.vault.reset_lanes();

        // 3. Evaluate Top-10 Routed Experts through PhysicalTierStore & 3 Heterogeneous Attractors
        let (g_per, u_per, d_per, is_vrc_asym64, moe_gate_info, moe_up_info, moe_down_info) =
            if let Some(moe_info) = self.layer_moe_tensors.get(l) {
                (
                    moe_info.g_per,
                    moe_info.u_per,
                    moe_info.d_per,
                    moe_info.is_vrc_asym64,
                    Some(&moe_info.gate_info),
                    Some(&moe_info.up_info),
                    Some(&moe_info.down_info),
                )
            } else {
                (0, 0, 0, true, None, None, None)
            };

        let tier_store_opt = self.tier_store.clone();

        // 3.1 Advance thermal cooling tick & dynamic promotion/demotion on active blocks
        let active_block_ids: Vec<BlockId> = active_probs[..k]
            .iter()
            .map(|&(expert, _)| BlockId::new(l as u16, expert as u16, BlockKind::RoutedExpert))
            .collect();

        if let Some(ref mut gov) = self.tier_governor {
            let transitions = gov.advance_tick(&active_block_ids);
            if let Some(ref store) = tier_store_opt {
                for tr in transitions {
                    if tr.to > tr.from {
                        let _ = store.demote_block(tr.id, tr.to);
                    }
                    let (layer, expert) = (tr.id.layer as usize, tr.id.unit as usize);
                    if let Some(idx) = self.tag_table.index_of(layer, expert) {
                        self.tag_table.current_tiers[idx] = tr.to as u8;
                        self.tag_table.target_attractors[idx] = store.get_attractor(&tr.id) as u8;
                    }
                }
            }
        }

        // 3.2 Partition Top-K tasks across the physical hardware attractors + remote worker mesh
        let mut dgpu_tasks: Vec<(usize, f32)> = Vec::new();
        let mut igpu_tasks: Vec<(usize, f32)> = Vec::new();
        let mut cpu_tasks: Vec<(usize, f32)> = Vec::new();
        let mut remote_tasks: Vec<(usize, f32)> = Vec::new();

        for &(expert, w) in &active_probs[..k] {
            if let Some(ref disp) = self.remote_dispatcher {
                if !disp.shard_map.is_local(l, expert) {
                    remote_tasks.push((expert, w));
                    continue;
                }
            }
            let attractor = if let Some(ref store) = tier_store_opt {
                let id = BlockId::new(l as u16, expert as u16, BlockKind::RoutedExpert);
                store.get_attractor(&id)
            } else {
                self.tag_table
                    .get_attractor(l, expert)
                    .unwrap_or(ProcessingAttractor::HostCpu)
            };
            match attractor {
                ProcessingAttractor::DiscreteGpu => dgpu_tasks.push((expert, w)),
                ProcessingAttractor::IntegratedGpu => igpu_tasks.push((expert, w)),
                ProcessingAttractor::HostCpu => cpu_tasks.push((expert, w)),
            }
        }

        // 3.3 Multi-lane concurrent parallel dispatch into isolated 4096B page-aligned vaults
        let post_normed = &self.buf_post_normed;
        let post_normed_sums = block_sums(post_normed);
        let reader = &self.reader;
        let store_ref = tier_store_opt.as_deref();

        let (dgpu_scratch, igpu_scratch, cpu_scratch) = (
            &mut self.scratch_dgpu,
            &mut self.scratch_igpu,
            &mut self.scratch_cpu,
        );

        let (dgpu_lane, igpu_lane, cpu_lane, remote_lane) = self.vault.get_all_lanes_mut();
        let disp_opt = self.remote_dispatcher.take();
        let vrc_opt = self.vrc_autonomous.as_deref();

        let eval_worker = |tasks: &[(usize, f32)],
                           scratch: &mut ExpertScratchpad,
                           lane: &mut [f32]|
         -> Result<(f64, f64), String> {
            if tasks.is_empty() {
                return Ok((0.0, 0.0));
            }
            let mut read_ms = 0.0;
            let mut comp_ms = 0.0;
            let expert_bytes = g_per + u_per + d_per;

            for &(expert, w) in tasks {
                if let Some(vrc) = vrc_opt {
                    let t_c = Instant::now();
                    if let Some(bytes) = vrc.moe_expert_bytes(l, expert) {
                        if let Some(entry) = vrc.moe_expert_entry(l, expert) {
                            let g_len = entry.gate_bytes as usize;
                            let u_len = entry.up_bytes as usize;
                            let d_len = entry.down_bytes as usize;
                            let g_bytes = &bytes[0..g_len];
                            let u_bytes = &bytes[g_len..g_len + u_len];
                            let d_bytes = &bytes[g_len + u_len..g_len + u_len + d_len];

                            matvec_asym64(
                                g_bytes,
                                d_ff,
                                d,
                                post_normed,
                                &post_normed_sums,
                                &mut scratch.gate[..d_ff],
                            );
                            matvec_asym64(
                                u_bytes,
                                d_ff,
                                d,
                                post_normed,
                                &post_normed_sums,
                                &mut scratch.up[..d_ff],
                            );
                            silu_mul_slice(
                                &scratch.gate[..d_ff],
                                &scratch.up[..d_ff],
                                &mut scratch.act[..d_ff],
                            );
                            let act_sums = block_sums(&scratch.act[..d_ff]);
                            matvec_asym64(
                                d_bytes,
                                d,
                                d_ff,
                                &scratch.act[..d_ff],
                                &act_sums,
                                &mut scratch.down[..d],
                            );

                            for (l_val, &d_val) in lane[..d].iter_mut().zip(&scratch.down[..d]) {
                                *l_val += w * d_val;
                            }
                            comp_ms += t_c.elapsed().as_secs_f64() * 1000.0;
                            continue;
                        }
                    }
                }
                if let Some(store) = store_ref {
                    let id = BlockId::new(l as u16, expert as u16, BlockKind::RoutedExpert);
                    let t_r = Instant::now();
                    let _ = store.read_expert(id, &mut scratch.raw_bytes[..expert_bytes])?;
                    read_ms += t_r.elapsed().as_secs_f64() * 1000.0;

                    let t_c = Instant::now();
                    let g_bytes = &scratch.raw_bytes[0..g_per];
                    let u_bytes = &scratch.raw_bytes[g_per..g_per + u_per];
                    let d_bytes = &scratch.raw_bytes[g_per + u_per..g_per + u_per + d_per];

                    if is_vrc_asym64 {
                        matvec_asym64(
                            g_bytes,
                            d_ff,
                            d,
                            post_normed,
                            &post_normed_sums,
                            &mut scratch.gate[..d_ff],
                        );
                        matvec_asym64(
                            u_bytes,
                            d_ff,
                            d,
                            post_normed,
                            &post_normed_sums,
                            &mut scratch.up[..d_ff],
                        );
                        silu_mul_slice(
                            &scratch.gate[..d_ff],
                            &scratch.up[..d_ff],
                            &mut scratch.act[..d_ff],
                        );
                        let act_sums = block_sums(&scratch.act[..d_ff]);
                        matvec_asym64(
                            d_bytes,
                            d,
                            d_ff,
                            &scratch.act[..d_ff],
                            &act_sums,
                            &mut scratch.down[..d],
                        );
                    } else if let (Some(gi), Some(ui), Some(di)) =
                        (moe_gate_info, moe_up_info, moe_down_info)
                    {
                        gguf_matvec_in_place(
                            gi,
                            g_bytes,
                            post_normed,
                            &mut scratch.gate[..d_ff],
                            None,
                        )?;
                        gguf_matvec_in_place(
                            ui,
                            u_bytes,
                            post_normed,
                            &mut scratch.up[..d_ff],
                            None,
                        )?;
                        silu_mul_slice(
                            &scratch.gate[..d_ff],
                            &scratch.up[..d_ff],
                            &mut scratch.act[..d_ff],
                        );
                        gguf_matvec_in_place(
                            di,
                            d_bytes,
                            &scratch.act[..d_ff],
                            &mut scratch.down[..d],
                            None,
                        )?;
                    }
                    comp_ms += t_c.elapsed().as_secs_f64() * 1000.0;
                } else {
                    let g_name = format!("blk.{}.ffn_gate_exps.weight", l);
                    let u_name = format!("blk.{}.ffn_up_exps.weight", l);
                    let d_name = format!("blk.{}.ffn_down_exps.weight", l);

                    let g_raw = reader
                        .get_tensor_data(&g_name)
                        .ok_or("Missing gate exps data")?;
                    let u_raw = reader
                        .get_tensor_data(&u_name)
                        .ok_or("Missing up exps data")?;
                    let d_raw = reader
                        .get_tensor_data(&d_name)
                        .ok_or("Missing down exps data")?;

                    let g_bytes = &g_raw[expert * g_per..(expert + 1) * g_per];
                    let u_bytes = &u_raw[expert * u_per..(expert + 1) * u_per];
                    let d_bytes = &d_raw[expert * d_per..(expert + 1) * d_per];

                    let t_c = Instant::now();
                    if is_vrc_asym64 {
                        matvec_asym64(
                            g_bytes,
                            d_ff,
                            d,
                            post_normed,
                            &post_normed_sums,
                            &mut scratch.gate[..d_ff],
                        );
                        matvec_asym64(
                            u_bytes,
                            d_ff,
                            d,
                            post_normed,
                            &post_normed_sums,
                            &mut scratch.up[..d_ff],
                        );
                        silu_mul_slice(
                            &scratch.gate[..d_ff],
                            &scratch.up[..d_ff],
                            &mut scratch.act[..d_ff],
                        );
                        let act_sums = block_sums(&scratch.act[..d_ff]);
                        matvec_asym64(
                            d_bytes,
                            d,
                            d_ff,
                            &scratch.act[..d_ff],
                            &act_sums,
                            &mut scratch.down[..d],
                        );
                    } else if let (Some(gi), Some(ui), Some(di)) =
                        (moe_gate_info, moe_up_info, moe_down_info)
                    {
                        gguf_matvec_in_place(
                            gi,
                            g_bytes,
                            post_normed,
                            &mut scratch.gate[..d_ff],
                            None,
                        )?;
                        gguf_matvec_in_place(
                            ui,
                            u_bytes,
                            post_normed,
                            &mut scratch.up[..d_ff],
                            None,
                        )?;
                        silu_mul_slice(
                            &scratch.gate[..d_ff],
                            &scratch.up[..d_ff],
                            &mut scratch.act[..d_ff],
                        );
                        gguf_matvec_in_place(
                            di,
                            d_bytes,
                            &scratch.act[..d_ff],
                            &mut scratch.down[..d],
                            None,
                        )?;
                    }
                    comp_ms += t_c.elapsed().as_secs_f64() * 1000.0;
                }

                for (l_val, &d_val) in lane[..d].iter_mut().zip(&scratch.down[..d]) {
                    *l_val += w * d_val;
                }
            }
            Ok((read_ms, comp_ms))
        };

        // Multi-lane concurrent parallel worker execution:
        // Rayon overlaps local compute (dGPU, iGPU, Host CPU) with remote mesh RPC dispatch into remote_lane
        let (local_res, (remote_res, disp_restored)) = rayon::join(
            || -> Result<(f64, f64), String> {
                let mut lane0_res: Result<(f64, f64), String> = Ok((0.0, 0.0));
                let mut lane1_res: Result<(f64, f64), String> = Ok((0.0, 0.0));
                let mut lane2_res: Result<(f64, f64), String> = Ok((0.0, 0.0));

                std::thread::scope(|s| {
                    let h0 = if !dgpu_tasks.is_empty() {
                        Some(s.spawn(|| eval_worker(&dgpu_tasks, dgpu_scratch, dgpu_lane)))
                    } else {
                        None
                    };

                    let h1 = if !igpu_tasks.is_empty() {
                        Some(s.spawn(|| eval_worker(&igpu_tasks, igpu_scratch, igpu_lane)))
                    } else {
                        None
                    };

                    lane2_res = eval_worker(&cpu_tasks, cpu_scratch, cpu_lane);

                    if let Some(h) = h0 {
                        lane0_res = h.join().unwrap_or_else(|_| Err("Worker lane 0 panic".into()));
                    }
                    if let Some(h) = h1 {
                        lane1_res = h.join().unwrap_or_else(|_| Err("Worker lane 1 panic".into()));
                    }
                });

                let (read0, comp0) = lane0_res?;
                let (read1, comp1) = lane1_res?;
                let (read2, comp2) = lane2_res?;
                Ok((read0.max(read1).max(read2), comp0.max(comp1).max(comp2)))
            },
            move || -> (Result<f32, String>, Option<crate::moe_distributed::ParallelDistributedMoEDispatcher>) {
                let mut disp = disp_opt;
                let res = if !remote_tasks.is_empty() {
                    if let Some(ref mut d_engine) = disp {
                        d_engine.dispatch_remote_into_lane(l, post_normed, &remote_tasks, remote_lane)
                    } else {
                        remote_lane[..d].fill(0.0);
                        Ok(0.0)
                    }
                } else {
                    remote_lane[..d].fill(0.0);
                    Ok(0.0)
                };
                (res, disp)
            },
        );

        self.remote_dispatcher = disp_restored;

        let (read_max, comp_max) = local_res?;
        let failed_remote_w = remote_res?;

        self.stage_telemetry.expert_read_ms += read_max;
        self.stage_telemetry.expert_compute_ms += comp_max;

        // Keep DOP SoA tag table synchronized with post-read physical tier promotions
        if let Some(ref store) = tier_store_opt {
            for &(expert, _) in &active_probs[..k] {
                let id = BlockId::new(l as u16, expert as u16, BlockKind::RoutedExpert);
                if let Some(idx) = self.tag_table.index_of(l, expert) {
                    let post_attr = store.get_attractor(&id);
                    self.tag_table.target_attractors[idx] = post_attr as u8;
                    if let Some(post_tier) = store.get_tier(&id) {
                        self.tag_table.current_tiers[idx] = post_tier as u8;
                    }
                }
            }
        }

        // Parallel AVX2 lane reduction across all 4 accumulator lanes (dGPU, iGPU, Host CPU, Remote Mesh)
        self.vault.reduce_lanes_simd();

        // Bounded deadline fallback: if any remote worker timed out or dropped,
        // re-normalize surviving local Top-K weights so generation never stalls indefinitely.
        if failed_remote_w > 0.0 && failed_remote_w < 1.0 {
            let factor = 1.0 / (1.0 - failed_remote_w);
            versorc_tiering::scale_slice_simd(&mut self.vault.y_reduced[..d], factor);
        }

        self.buf_moe_out.copy_from_slice(&self.vault.y_reduced);

        // 4. Shared Expert: SwiGLU with sigmoid(w_shexp_gate * x)
        let t_shexp = Instant::now();
        if let Some(ref vrc) = self.vrc_autonomous {
            if let Some(shexp) = vrc.moe_shexp_bytes(l) {
                if !shexp.is_empty() {
                    let g_stride = (d / versorc_core::gguf::vrc_asym64::ASYM64_WEIGHTS)
                        * versorc_core::gguf::vrc_asym64::ASYM64_BYTES;
                    let g_len = d_ff * g_stride;
                    let u_len = g_len;
                    let d_stride = (d_ff / versorc_core::gguf::vrc_asym64::ASYM64_WEIGHTS)
                        * versorc_core::gguf::vrc_asym64::ASYM64_BYTES;
                    let d_len = d * d_stride;
                    if shexp.len() >= g_len + u_len + d_len {
                        let g_bytes = &shexp[0..g_len];
                        let u_bytes = &shexp[g_len..g_len + u_len];
                        let d_bytes = &shexp[g_len + u_len..g_len + u_len + d_len];

                        matvec_asym64(
                            g_bytes,
                            d_ff,
                            d,
                            &self.buf_post_normed,
                            &post_normed_sums,
                            &mut self.buf_shexp_gate[..d_ff],
                        );
                        matvec_asym64(
                            u_bytes,
                            d_ff,
                            d,
                            &self.buf_post_normed,
                            &post_normed_sums,
                            &mut self.buf_shexp_up[..d_ff],
                        );
                        silu_mul_slice(
                            &self.buf_shexp_gate[..d_ff],
                            &self.buf_shexp_up[..d_ff],
                            &mut self.buf_shexp_act[..d_ff],
                        );
                        let shexp_act_sums = block_sums(&self.buf_shexp_act[..d_ff]);
                        matvec_asym64(
                            d_bytes,
                            d,
                            d_ff,
                            &self.buf_shexp_act[..d_ff],
                            &shexp_act_sums,
                            &mut self.buf_shexp_out[..d],
                        );

                        for i in 0..d {
                            self.buf_x[i] += self.buf_moe_out[i] + self.buf_shexp_out[i];
                        }
                        self.stage_telemetry.shexp_ms += t_shexp.elapsed().as_secs_f64() * 1000.0;
                        return Ok(());
                    }
                }
            }
            for i in 0..d {
                self.buf_x[i] += self.buf_moe_out[i];
            }
            return Ok(());
        }

        let sg_name = format!("blk.{}.ffn_gate_shexp.weight", l);
        let su_name = format!("blk.{}.ffn_up_shexp.weight", l);
        let sd_name = format!("blk.{}.ffn_down_shexp.weight", l);

        let sg_info = self
            .reader
            .tensors
            .get(&sg_name)
            .ok_or("Missing ffn_gate_shexp")?;
        let sg_data = self
            .reader
            .get_tensor_data(&sg_name)
            .ok_or("Missing ffn_gate_shexp data")?;
        let su_info = self
            .reader
            .tensors
            .get(&su_name)
            .ok_or("Missing ffn_up_shexp")?;
        let su_data = self
            .reader
            .get_tensor_data(&su_name)
            .ok_or("Missing ffn_up_shexp data")?;
        let sd_info = self
            .reader
            .tensors
            .get(&sd_name)
            .ok_or("Missing ffn_down_shexp")?;
        let sd_data = self
            .reader
            .get_tensor_data(&sd_name)
            .ok_or("Missing ffn_down_shexp data")?;

        if sg_info.tensor_type == VRC_EXPERT_FORMAT_ASYM64 {
            matvec_asym64(
                sg_data,
                d_ff,
                d,
                &self.buf_post_normed,
                &post_normed_sums,
                &mut self.buf_shexp_gate[..d_ff],
            );
            matvec_asym64(
                su_data,
                d_ff,
                d,
                &self.buf_post_normed,
                &post_normed_sums,
                &mut self.buf_shexp_up[..d_ff],
            );
            silu_mul_slice(
                &self.buf_shexp_gate[..d_ff],
                &self.buf_shexp_up[..d_ff],
                &mut self.buf_shexp_act[..d_ff],
            );
            let shexp_act_sums = block_sums(&self.buf_shexp_act[..d_ff]);
            matvec_asym64(
                sd_data,
                d,
                d_ff,
                &self.buf_shexp_act[..d_ff],
                &shexp_act_sums,
                &mut self.buf_shexp_out[..d],
            );
        } else {
            gguf_matvec_in_place(
                sg_info,
                sg_data,
                &self.buf_post_normed,
                &mut self.buf_shexp_gate,
                None,
            )?;
            gguf_matvec_in_place(
                su_info,
                su_data,
                &self.buf_post_normed,
                &mut self.buf_shexp_up,
                None,
            )?;
            silu_mul_slice(
                &self.buf_shexp_gate[..d_ff],
                &self.buf_shexp_up[..d_ff],
                &mut self.buf_shexp_act[..d_ff],
            );
            gguf_matvec_in_place(
                sd_info,
                sd_data,
                &self.buf_shexp_act,
                &mut self.buf_shexp_out,
                None,
            )?;
        }

        // Gate multiplier for shared expert: sigmoid(dot(w_gate_inp, x))
        let sinp_raw = self
            .reader
            .get_tensor_data(&format!("blk.{}.ffn_gate_inp_shexp.weight", l))
            .ok_or("Missing ffn_gate_inp_shexp")?;
        // Dequantize BF16 (type 30) row of length 2048 into pre-allocated buf_sinp_w
        dequantize_tensor_chunk_into(30, sinp_raw, d, &mut self.buf_sinp_w)?;

        let mut gate_dot = 0.0f32;
        for i in 0..d {
            gate_dot += self.buf_sinp_w[i] * self.buf_post_normed[i];
        }
        let shexp_scale = sigmoid(gate_dot);

        // 5. Residual accumulation: x = x + moe_out + shexp_scale * shexp_out
        for i in 0..d {
            self.buf_x[i] += self.buf_moe_out[i] + shexp_scale * self.buf_shexp_out[i];
        }
        self.stage_telemetry.shexp_ms += t_shexp.elapsed().as_secs_f64() * 1000.0;

        Ok(())
    }

    /// Single token forward pass through all layers.
    pub fn forward(&mut self, token: u32, pos: usize) -> Result<(), String> {
        let d = self.cfg.d_model;
        let t_forward_start = Instant::now();
        self.stage_telemetry = StageTelemetry::default();

        // 1. Embedding lookup
        if let Some(ref vrc) = self.vrc_autonomous {
            let raw_emb = vrc.token_embd_bytes();
            let bpr = d * 2; // FP16
            let rows = vrc.header.vocab_size as usize;
            let tid = (token as usize).min(rows.saturating_sub(1));
            let chunk = &raw_emb[tid * bpr..(tid + 1) * bpr];
            dequantize_tensor_chunk_into(1, chunk, d, &mut self.buf_x)?;
        } else {
            let emb_info = self
                .reader
                .tensors
                .get("token_embd.weight")
                .ok_or("Missing token_embd.weight")?;
            let emb_raw = self
                .reader
                .get_tensor_data("token_embd.weight")
                .ok_or("Missing token_embd data")?;
            let rows = emb_info.dims[1] as usize;
            let tid = (token as usize).min(rows.saturating_sub(1));
            let bpr = emb_raw.len() / rows;

            dequantize_tensor_chunk_into(
                emb_info.tensor_type,
                &emb_raw[tid * bpr..(tid + 1) * bpr],
                d,
                &mut self.buf_x,
            )?;
        }

        // 2. Forward through layers
        for l in 0..self.cfg.n_layers {
            // A. Pre-sequence LayerNorm
            if let Some(ref vrc) = self.vrc_autonomous {
                let an_w = vrc
                    .layer_attn_norm(l)
                    .ok_or("Missing layer attn_norm in vrc")?;
                rms_norm(&self.buf_x, an_w, self.cfg.eps, &mut self.buf_normed);
            } else {
                let attn_norm_raw = self
                    .reader
                    .get_tensor_data(&format!("blk.{}.attn_norm.weight", l))
                    .ok_or("Missing attn_norm")?;
                let attn_norm_w: &[f32] =
                    unsafe { std::slice::from_raw_parts(attn_norm_raw.as_ptr() as *const f32, d) };
                rms_norm(&self.buf_x, attn_norm_w, self.cfg.eps, &mut self.buf_normed);
            }

            // B. Dispatch Sequence Operator: Attention vs SSM
            if self.vrc_autonomous.is_some() || l % 4 == 3 {
                let t_attn = Instant::now();
                self.forward_attention(l, pos)?;
                self.stage_telemetry.attn_ms += t_attn.elapsed().as_secs_f64() * 1000.0;
            } else {
                let t_ssm = Instant::now();
                self.forward_ssm(l)?;
                self.stage_telemetry.ssm_ms += t_ssm.elapsed().as_secs_f64() * 1000.0;
            }

            // C. Pre-FFN Post-Attention LayerNorm
            if let Some(ref vrc) = self.vrc_autonomous {
                let post_norm_w = vrc
                    .layer_ffn_norm(l)
                    .ok_or("Missing layer ffn_norm in vrc")?;
                rms_norm(
                    &self.buf_x,
                    post_norm_w,
                    self.cfg.eps,
                    &mut self.buf_post_normed,
                );
            } else {
                let post_norm_raw = self
                    .reader
                    .get_tensor_data(&format!("blk.{}.post_attention_norm.weight", l))
                    .ok_or("Missing post_attention_norm")?;
                let post_norm_w: &[f32] =
                    unsafe { std::slice::from_raw_parts(post_norm_raw.as_ptr() as *const f32, d) };
                rms_norm(
                    &self.buf_x,
                    post_norm_w,
                    self.cfg.eps,
                    &mut self.buf_post_normed,
                );
            }

            // Lookahead L+1 prefetch: Slowly Evolving Embeddings draft routing.
            // Asynchronously advises kernel NVMe page cache to readahead top-K experts for layer L+1.
            if let Some(ref store) = self.tier_store {
                if l + 1 < self.cfg.n_layers {
                    let next_l = l + 1;
                    let next_norm_key = format!("blk.{}.post_attention_norm.weight", next_l);
                    let next_r_key = format!("blk.{}.ffn_gate_inp.weight", next_l);
                    if let (Some(next_norm_raw), Some(next_r_info), Some(next_r_data)) = (
                        self.reader.get_tensor_data(&next_norm_key),
                        self.reader.tensors.get(&next_r_key),
                        self.reader.get_tensor_data(&next_r_key),
                    ) {
                        let next_norm_w: &[f32] = unsafe {
                            std::slice::from_raw_parts(next_norm_raw.as_ptr() as *const f32, d)
                        };
                        rms_norm(
                            &self.buf_x,
                            next_norm_w,
                            self.cfg.eps,
                            &mut self.buf_draft_norm,
                        );
                        if gguf_matvec_in_place(
                            next_r_info,
                            next_r_data,
                            &self.buf_draft_norm,
                            &mut self.buf_draft_logits,
                            None,
                        )
                        .is_ok()
                        {
                            let n_exp = self.cfg.n_experts;
                            for i in 0..n_exp {
                                self.buf_draft_probs[i] = (i, self.buf_draft_logits[i]);
                            }
                            self.buf_draft_probs.sort_unstable_by(|a, b| {
                                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            let top_k = self.cfg.top_k.min(n_exp);
                            for &(expert_idx, _) in self.buf_draft_probs.iter().take(top_k) {
                                let id = BlockId::new(
                                    next_l as u16,
                                    expert_idx as u16,
                                    BlockKind::RoutedExpert,
                                );
                                store.prefetch_expert(id);
                            }
                        }
                    }
                }
            }

            // D. MoE Top-10 Routed + Shared Expert Block
            self.forward_moe(l)?;
        }

        // 3. Final Output Norm & 4. LM Head Projection
        if let Some(ref vrc) = self.vrc_autonomous {
            let on_w = vrc.output_norm_floats();
            rms_norm(&self.buf_x, on_w, self.cfg.eps, &mut self.buf_normed);

            let t_lm = Instant::now();
            let n_vocab = vrc.header.vocab_size as usize;
            if self.logits.len() < n_vocab {
                self.logits.resize(n_vocab, 0.0);
            }
            let out_bytes = vrc.output_weight_bytes();
            let embd_format = vrc.global_tensors.output_format;
            if embd_format == versorc_core::vrc::VRC_TENSOR_FORMAT_ASYM64 {
                let normed_sums = versorc_core::gguf::block_sums(&self.buf_normed);
                versorc_core::gguf::matvec_asym64(
                    out_bytes,
                    n_vocab,
                    d,
                    &self.buf_normed,
                    &normed_sums,
                    &mut self.logits[..n_vocab],
                );
            } else if embd_format == versorc_core::vrc::VRC_TENSOR_FORMAT_FP16 {
                let u16_slice = unsafe {
                    std::slice::from_raw_parts(out_bytes.as_ptr() as *const u16, n_vocab * d)
                };
                versorc_core::gguf::matvec_f16_f32_parallel(
                    u16_slice,
                    &self.buf_normed,
                    &mut self.logits[..n_vocab],
                    n_vocab,
                    d,
                );
            } else {
                return Err("Unsupported output.weight format in autonomous vrc".into());
            }
            self.stage_telemetry.lm_head_ms = t_lm.elapsed().as_secs_f64() * 1000.0;
            self.stage_telemetry.total_ms = t_forward_start.elapsed().as_secs_f64() * 1000.0;
            return Ok(());
        }

        let out_norm_raw = self
            .reader
            .get_tensor_data("output_norm.weight")
            .ok_or("Missing output_norm")?;
        let out_norm_w: &[f32] =
            unsafe { std::slice::from_raw_parts(out_norm_raw.as_ptr() as *const f32, d) };
        rms_norm(&self.buf_x, out_norm_w, self.cfg.eps, &mut self.buf_normed);

        let t_lm = Instant::now();
        let lm_head_info = self
            .reader
            .tensors
            .get("output.weight")
            .ok_or("Missing output.weight")?;
        let lm_head_data = self
            .reader
            .get_tensor_data("output.weight")
            .ok_or("Missing output.weight data")?;
        gguf_matvec_in_place(
            lm_head_info,
            lm_head_data,
            &self.buf_normed,
            &mut self.logits,
            None,
        )?;
        self.stage_telemetry.lm_head_ms = t_lm.elapsed().as_secs_f64() * 1000.0;
        self.stage_telemetry.total_ms = t_forward_start.elapsed().as_secs_f64() * 1000.0;

        Ok(())
    }

    /// Autoregressive token generation.
    pub fn generate(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
    ) -> Result<GenerateStats, String> {
        let mut tokens = self.tokenizer.encode(prompt);
        if let Some(bos) = self.cfg.bos_id {
            if tokens.first().copied() != Some(bos) {
                tokens.insert(0, bos);
            }
        }

        let prompt_len = tokens.len();
        let t0 = Instant::now();

        // Reset recurrent SSM states
        for s in self.ssm_states.iter_mut().flatten() {
            s.reset();
        }

        // Prefill prompt tokens
        for (pos, &token) in tokens.iter().enumerate() {
            self.forward(token, pos)?;
        }

        let mut generated_text = String::new();
        let mut cur_pos = prompt_len;

        // Autoregressive generation loop
        for step in 0..max_tokens {
            versorc_tiering::active_thermal_pace_check(step, 4)?;
            let next_tok = if temperature <= 0.01 {
                // Greedy argmax
                let mut best_i = 0;
                let mut best_v = f32::NEG_INFINITY;
                for (i, &v) in self.logits.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
                best_i as u32
            } else {
                let mut rng = crate::sampler::FastRng::from_entropy(cur_pos as u64);
                crate::sampler::sample_top_p(&self.logits, temperature, 0.9, rng.next_f32())
            };

            let is_eos =
                next_tok == 151643 || next_tok == 151645 || Some(next_tok) == self.cfg.eos_id;
            if is_eos {
                break;
            }

            let tok_str = self.tokenizer.decode(&[next_tok]);
            generated_text.push_str(&tok_str);

            self.forward(next_tok, cur_pos)?;
            cur_pos += 1;
        }

        let dur = t0.elapsed().as_secs_f64();
        let num_gen = cur_pos.saturating_sub(prompt_len);

        Ok(GenerateStats {
            tokens: num_gen,
            seconds: dur,
            prompt_tokens: prompt_len,
            distinct_experts: 0,
            expert_activations: num_gen * self.cfg.n_layers * self.cfg.top_k,
            majflt_per_token: vec![],
            minflt_per_token: vec![],
            text: generated_text,
            tier_transitions: 0,
        })
    }

    /// Returns the calculated proportional multi-strata budget.
    pub fn strata_budget(&self) -> &versorc_tiering::StrataCapacityBudget {
        &self.strata_budget
    }

    /// Computes empirical activation locality distribution across all 24,576 experts (Task T-0.2).
    pub fn activation_distribution(&self) -> ExpertActivationDistribution {
        let mut counts: Vec<u64> = self
            .expert_activations
            .iter()
            .map(|a| a.load(std::sync::atomic::Ordering::Relaxed))
            .collect();
        let total: u64 = counts.iter().sum();
        if total == 0 {
            return ExpertActivationDistribution::default();
        }
        counts.sort_unstable_by(|a, b| b.cmp(a));
        let unique = counts.iter().filter(|&&c| c > 0).count();
        let n = counts.len();
        let top10_count: u64 = counts[..n / 10].iter().sum();
        let top20_count: u64 = counts[..n / 5].iter().sum();
        let top30_count: u64 = counts[..n * 3 / 10].iter().sum();
        ExpertActivationDistribution {
            total_expert_evaluations: total,
            unique_experts_activated: unique,
            top10_pct_coverage: top10_count as f64 / total as f64,
            top20_pct_coverage: top20_count as f64 / total as f64,
            top30_pct_coverage: top30_count as f64 / total as f64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_partial_rope_and_qk_norm() {
        let n_heads = 2;
        let head_dim = 256;
        let rot_dim = 64;
        let freq_base = 5_000_000.0;
        let pos = 5;

        let mut x = vec![1.0f32; n_heads * head_dim];
        for (i, val) in x.iter_mut().enumerate() {
            *val = (i % 50) as f32 + 1.0;
        }
        let original = x.clone();

        apply_partial_rope(&mut x, n_heads, head_dim, rot_dim, pos, freq_base);

        // Coordinates 0..64 must have changed (rotated)
        for h in 0..n_heads {
            let offset = h * head_dim;
            let mut diff = 0.0f32;
            for i in 0..rot_dim {
                diff += (x[offset + i] - original[offset + i]).abs();
            }
            assert!(diff > 1e-4, "Head {} rotated coordinates should differ", h);

            // Coordinates 64..256 must remain identical
            for i in rot_dim..head_dim {
                assert_eq!(
                    x[offset + i],
                    original[offset + i],
                    "Head {} unrotated coordinate {} must match original",
                    h,
                    i
                );
            }
        }

        // Test Head-wise RMSNorm
        let w = vec![1.0f32; head_dim];
        head_rms_norm(&mut x, &w, n_heads, head_dim, 1e-6);
        for h in 0..n_heads {
            let chunk = &x[h * head_dim..(h + 1) * head_dim];
            let sum_sq: f32 = chunk.iter().map(|&v| v * v).sum();
            let rms = (sum_sq / head_dim as f32).sqrt();
            assert!(
                (rms - 1.0).abs() < 1e-4,
                "Head {} RMS should be close to 1.0, got {}",
                h,
                rms
            );
        }
    }

    #[test]
    fn test_ssm_conv1d_causal_ring_buffer() {
        let d_conv = 4;
        let qkv_dim = 16;
        let num_v_heads = 2;
        let d_state = 8;

        let mut state = SsmState::new(d_conv, qkv_dim, num_v_heads, d_state);
        assert_eq!(state.conv_history.len(), d_conv * qkv_dim);
        assert_eq!(state.ssm_state.len(), num_v_heads * d_state * d_state);

        // Feed 4 steps
        for step in 0..10 {
            let offset = state.conv_cursor * qkv_dim;
            for c in 0..qkv_dim {
                state.conv_history[offset + c] = (step * 100 + c) as f32;
            }
            state.conv_cursor = (state.conv_cursor + 1) % d_conv;
        }

        assert!(state.conv_cursor < d_conv);
        state.reset();
        assert_eq!(state.conv_cursor, 0);
        assert!(state.conv_history.iter().all(|&v| v == 0.0));
        assert!(state.ssm_state.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_qwen3next_512_expert_slice_indexing() {
        let candidate_paths = [
            "models/Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf",
            "../../models/Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf",
        ];
        let gguf_path = match candidate_paths
            .iter()
            .find(|p| std::path::Path::new(p).exists())
        {
            Some(p) => *p,
            None => {
                eprintln!("SKIP: Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf missing");
                return;
            }
        };

        let reader = GgufMmapTensorReader::open(gguf_path).expect("open gguf");
        let g = reader
            .tensors
            .get("blk.0.ffn_gate_exps.weight")
            .expect("gate exps present");
        assert_eq!(g.dims, vec![2048, 512, 512]);
        assert_eq!(g.tensor_type, 12); // Q4_K

        let per_expert = g.size_bytes / 512;
        assert_eq!(g.size_bytes % 512, 0);
        // Each expert slice in Q4_K must be a multiple of super-block size (144 bytes)
        assert_eq!(per_expert % 144, 0);

        let d = reader
            .tensors
            .get("blk.0.ffn_down_exps.weight")
            .expect("down exps present");
        assert_eq!(d.dims, vec![512, 2048, 512]);
        assert_eq!(d.tensor_type, 14); // Q6_K
        let per_down = d.size_bytes / 512;
        assert_eq!(d.size_bytes % 512, 0);
        // Q6_K super-block is 210 bytes
        assert_eq!(per_down % 210, 0);
    }
}
