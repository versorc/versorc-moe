//! DeepSeek-MoE (`arch = "deepseek"`) decode path.
//!
//! Canonical transformer: 1 dense layer then `L-1` MoE layers, each with pre-attention
//! RMSNorm, multi-head attention (full MHA on this checkpoint, 16/16 heads), post-attention
//! RMSNorm, 2 shared experts always active, and `top_k` of `E` routed experts.
//!
//! Everything reads straight from the GGUF mmap; only activations and the KV cache live
//! on the heap.
#![cfg(feature = "moe")]

use std::sync::Arc;
use std::time::Instant;

use crate::core::gguf::dequant::dequantize_tensor_chunk_into;
use crate::core::gguf::matvec::gguf_matvec_in_place;
use crate::core::gguf::{GgufMmapTensorReader, GgufTensorInfo};

use crate::runtime::expert_placement::{ExpertKey, PlacementConfig, PlacementEngine};
use crate::runtime::moe::{madvise_willneed, mlock_bytes, page_faults, touch_pages, MoeShape, PageFaults};
use crate::runtime::moe_distributed::{ExpertShardMap, ParallelDistributedMoEDispatcher};
use crate::runtime::tokenizer::VersorCTokenizer;

/// Static description of a `deepseek` checkpoint.
#[derive(Debug, Clone)]
pub struct DeepSeekConfig {
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub n_experts: usize,
    pub top_k: usize,
    pub d_ff_exp: usize,
    pub d_ff_dense: usize,
    pub n_shared: usize,
    pub n_dense_layers: usize,
    pub vocab: usize,
    /// `expert_weights_scale` (a.k.a. routed_scaling_factor); 1.0 on this file.
    pub routed_scale: f32,
    pub arch: String,
    pub norm_topk_prob: bool,
    /// `tokenizer.ggml.bos_token_id` — prepended when `add_bos_token` is true.
    pub bos_id: Option<u32>,
    /// Scaling multiplier applied to input embeddings (Granite MoE uses 12.0).
    pub embedding_scale: f32,
    /// Scaling multiplier applied to residual connections (Granite MoE uses 0.22).
    pub residual_scale: f32,
    /// Scaling multiplier applied to attention scores before softmax (Granite MoE uses 0.015625).
    pub attention_scale: Option<f32>,
    /// Divisor applied to final logits (Granite MoE uses 6.0).
    pub logit_scale: f32,
}

impl DeepSeekConfig {
    pub fn from_reader(r: &GgufMmapTensorReader) -> Result<Self, String> {
        let arch = r.get_architecture().unwrap_or_default();
        if arch != "deepseek" && arch != "olmoe" && arch != "granitemoe" {
            return Err(format!(
                "arch is {}, expected deepseek, olmoe or granitemoe",
                arch
            ));
        }
        let m = |k: &str| -> Result<usize, String> {
            r.get_u32_meta(&format!("{}.{}", arch, k))
                .map(|v| v as usize)
                .ok_or_else(|| format!("missing metadata {}.{}", arch, k))
        };
        let n_heads = m("attention.head_count")?;
        let emb_len = m("embedding_length")?;
        let head_dim = r
            .get_u32_meta(&format!("{}.rope.dimension_count", arch))
            .map(|v| v as usize)
            .unwrap_or_else(|| emb_len / n_heads);
        let embedding_scale = r
            .get_f32_meta(&format!("{}.embedding_scale", arch))
            .unwrap_or(1.0);
        let residual_scale = r
            .get_f32_meta(&format!("{}.residual_scale", arch))
            .unwrap_or(1.0);
        let attention_scale = r.get_f32_meta(&format!("{}.attention.scale", arch));
        let logit_scale = r
            .get_f32_meta(&format!("{}.logit_scale", arch))
            .unwrap_or(1.0);
        let norm_topk_prob = if arch == "granitemoe" {
            true
        } else {
            r.metadata
                .get(&format!("{}.norm_topk_prob", arch))
                .or_else(|| r.metadata.get("deepseek.norm_topk_prob"))
                .or_else(|| r.metadata.get("norm_topk_prob"))
                .and_then(|v| match v {
                    crate::core::GgufMetadataValue::Bool(b) => Some(*b),
                    _ => None,
                })
                .unwrap_or(false)
        };
        Ok(DeepSeekConfig {
            n_layers: m("block_count")?,
            d_model: emb_len,
            n_heads,
            n_kv_heads: r
                .get_u32_meta(&format!("{}.attention.head_count_kv", arch))
                .map(|v| v as usize)
                .unwrap_or(n_heads),
            head_dim,
            rope_theta: r
                .get_f32_meta(&format!("{}.rope.freq_base", arch))
                .unwrap_or(10_000.0),
            eps: r
                .get_f32_meta(&format!("{}.attention.layer_norm_rms_epsilon", arch))
                .unwrap_or(1e-5),
            n_experts: m("expert_count")?,
            top_k: m("expert_used_count")?,
            d_ff_exp: r
                .get_u32_meta(&format!("{}.expert_feed_forward_length", arch))
                .or_else(|| r.get_u32_meta(&format!("{}.feed_forward_length", arch)))
                .map(|v| v as usize)
                .ok_or_else(|| {
                    format!(
                        "missing metadata {}.expert_feed_forward_length or feed_forward_length",
                        arch
                    )
                })?,
            d_ff_dense: r
                .tensors
                .get("blk.0.ffn_gate.weight")
                .map(|t| t.dims[1] as usize)
                .unwrap_or(0),
            n_shared: r
                .get_u32_meta(&format!("{}.expert_shared_count", arch))
                .map(|v| v as usize)
                .unwrap_or(0),
            n_dense_layers: r
                .get_u32_meta(&format!("{}.leading_dense_block_count", arch))
                .map(|v| v as usize)
                .unwrap_or(0),
            vocab: r
                .tensors
                .get("token_embd.weight")
                .map(|t| t.dims[1] as usize)
                .unwrap_or(0),
            routed_scale: r
                .get_f32_meta(&format!("{}.expert_weights_scale", arch))
                .unwrap_or(1.0),
            arch: arch.to_string(),
            norm_topk_prob,
            bos_id: {
                let add_bos = r
                    .metadata
                    .get("tokenizer.ggml.add_bos_token")
                    .map(|v| format!("{:?}", v).contains("true"))
                    .unwrap_or(false);
                if add_bos {
                    r.get_u32_meta("tokenizer.ggml.bos_token_id")
                } else {
                    None
                }
            },
            embedding_scale,
            residual_scale,
            attention_scale,
            logit_scale,
        })
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

/// Per-token telemetry for the coherence gate.
#[derive(Debug, Clone, Default)]
pub struct GenerateStats {
    pub tokens: usize,
    pub seconds: f64,
    pub prompt_tokens: usize,
    pub distinct_experts: usize,
    pub expert_activations: usize,
    pub majflt_per_token: Vec<i64>,
    pub minflt_per_token: Vec<i64>,
    pub text: String,
    pub tier_transitions: u64,
}

/// What the warm-up actually achieved (measured, not assumed).
#[derive(Debug, Clone, Default)]
pub struct WarmStats {
    pub critical_bytes: u64,
    pub expert_bytes: u64,
    pub locked_bytes: u64,
    pub mlock_error: Option<String>,
    pub experts_touched: usize,
}

/// Maximum number of inactive conversation KV prefix snapshots retained in host DRAM.
pub const MAX_KV_PREFIX_SLOTS: usize = 4;
/// Upper host-RAM budget for inactive KV prefix snapshots (768 MiB).
pub const MAX_KV_PREFIX_POOL_BYTES: usize = 768 * 1024 * 1024;
/// Minimum active prefix length worth snapshotting before a divergent prompt truncates KV state.
pub const MIN_KV_SNAPSHOT_TOKENS: usize = 16;

#[derive(Clone)]
pub enum KvSnapshotPayload {
    /// Packed FP16 KV prefix downloaded via batched DMA from `VramFullModelPipeline`.
    VramF16(Vec<u8>),
    /// Packed FP32 K/V layer prefixes copied from CPU `k_cache` / `v_cache`.
    CpuF32 {
        k_layers: Vec<Vec<f32>>,
        v_layers: Vec<Vec<f32>>,
    },
}

#[derive(Clone)]
pub struct KvPrefixSlot {
    pub tokens: Vec<u32>,
    pub payload: KvSnapshotPayload,
    pub bytes: usize,
    pub last_used_tick: u64,
}

#[inline]
fn ds_nokv_enabled() -> bool {
    static NOKV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NOKV.get_or_init(|| std::env::var("VERSORC_DS_NOKV").is_ok())
}

#[inline]
fn ds_diag_enabled() -> bool {
    static DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DIAG.get_or_init(|| std::env::var("VERSORC_DS_DIAG").is_ok())
}

#[inline]
fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[cfg(target_os = "linux")]
type NvmeTier3Ctx<'a> = (
    &'a crate::tiering::IoUringNvmeDirectReader,
    &'a parking_lot::Mutex<Vec<Vec<u8>>>,
    &'a std::sync::atomic::AtomicU64,
    &'a std::sync::atomic::AtomicU64,
);

pub struct DeepSeekModel {
    pub reader: Arc<GgufMmapTensorReader>,
    pub vrc_model: Option<Arc<crate::core::vrc::VrcMmapModel>>,
    pub vrc_autonomous: Option<Arc<crate::core::vrc::VrcAutonomousModel>>,
    pub cfg: DeepSeekConfig,
    pub tokenizer: VersorCTokenizer,
    pub placement: Option<PlacementEngine>,
    pub k_cache: Vec<Vec<f32>>,
    pub v_cache: Vec<Vec<f32>>,
    pub max_ctx: usize,
    pub logits: Vec<f32>,
    /// (layer, expert) for every routed activation, for the working-set measurement.
    pub expert_trace: Vec<(usize, usize)>,
    /// Issue `MADV_WILLNEED` for the experts the previous token selected (predictive
    /// lookahead) and for the current layer's selection before computing it.
    pub prefetch: bool,
    /// SLRU pool telemetry: resident hits vs misses-that-needed-fetch, per activation.
    pub pool_hits: u64,
    pub pool_fetches: u64,
    /// Routing from the previous token, indexed by layer.
    prev_routing: Vec<Vec<usize>>,
    /// Early-draft predictions per layer (task 1) and their hit/total counters.
    draft_pred: Vec<Vec<usize>>,
    recall_hits: Vec<u64>,
    recall_total: Vec<u64>,
    pub prefetch_calls: u64,
    /// Parallel and distributed MoE dispatcher for local multi-threading and remote workers.
    pub dispatcher: Option<ParallelDistributedMoEDispatcher>,
    /// Multi-tier thermal cooling governor (VramHot -> DramWarm -> ZramCool -> NvmeCold).
    pub tier_governor: Option<crate::tiering::ThermalCoolingGovernor>,
    pub tier_transitions: u64,
    pub tier_store: Option<Arc<crate::tiering::PhysicalTierStore>>,
    pub gpu_pipeline: Option<Arc<crate::tiering::VulkanTriAttractorPipeline>>,
    pub igpu_pipeline: Option<Arc<crate::tiering::VulkanTriAttractorPipeline>>,
    pub fused_moe_pipeline: Option<Arc<crate::tiering::VramFusedMoePipeline>>,
    pub full_model_pipeline: Option<Arc<crate::tiering::VramFullModelPipeline>>,
    /// Heterogeneous Dual-GPU Strata Engine v2: Integrated GPU UMA cold-expert pipeline
    /// (e.g. AMD Radeon 680M @ ~32 GB/s direct DDR5 co-executing with discrete GPU).
    pub igpu_cold_moe: Option<Arc<crate::tiering::IgpuUmaColdMoePipeline>>,
    /// Optional secondary mixed-codec zero-copy GTT pipeline on the same iGPU
    /// (e.g., `Clifford4-DP4A` overflow layers L8/L9 when primary iGPU UMA holds `E8-DP4A`).
    pub igpu_cold_moe_alt: Option<Arc<crate::tiering::IgpuUmaColdMoePipeline>>,
    /// Tier-2 Pinned Host DDR5 Cold-Expert Pool (indexed by `l * n_experts + e`).
    /// Holds overflow experts that exceed Tier-1 iGPU UMA heap caps in fast host DDR5 RAM
    /// before spilling to Tier-3 NVMe `io_uring`, streamed directly into the iGPU DP4A staging ring.
    pub ram_tier2_experts: Vec<Option<Vec<u8>>>,
    pub ram_tier2_count: usize,
    pub ram_tier2_bytes: usize,
    /// Tier-3 NVMe Cold-Expert Reader (`io_uring` async batch reads, zero mmap `majflt`).
    #[cfg(target_os = "linux")]
    pub nvme_tier3_reader: Option<Arc<crate::tiering::IoUringNvmeDirectReader>>,
    #[cfg(target_os = "linux")]
    nvme_tier3_scratch: parking_lot::Mutex<Vec<Vec<u8>>>,
    pub nvme_tier3_reads: std::sync::atomic::AtomicU64,
    pub nvme_tier3_bytes: std::sync::atomic::AtomicU64,
    pub gpu_budget: Option<crate::tiering::DiscreteGpuBudget>,
    pub recent_tokens: Vec<u32>,
    pub kv_tokens: Vec<u32>,
    pub expert_scratch: Vec<u8>,
    pub q_norms: Vec<Option<Vec<f32>>>,
    pub k_norms: Vec<Option<Vec<f32>>>,
    // Pre-allocated per-forward workspace buffers (zero allocation per token)
    pub buf_x: Vec<f32>,
    pub buf_normed: Vec<f32>,
    pub buf_q: Vec<f32>,
    pub buf_k: Vec<f32>,
    pub buf_v: Vec<f32>,
    pub buf_ctx: Vec<f32>,
    pub buf_proj: Vec<f32>,
    pub buf_ffn: Vec<f32>,
    pub buf_y_shared: Vec<f32>,
    pub buf_y_moe: Vec<f32>,
    pub buf_trace_ids: Vec<u32>,
    pub buf_scores: Vec<f32>,
    pub buf_vram_out: Vec<f32>,
    pub buf_exp_out: Vec<f32>,
    pub buf_gate: Vec<f32>,
    pub buf_up: Vec<f32>,
    pub buf_act: Vec<f32>,
    pub buf_vram_sel: Vec<(usize, f32)>,
    pub buf_dram_sel: Vec<(usize, f32)>,
    pub buf_chunk_embds: Vec<f32>,
    /// Multi-slot LRU host-DRAM KV prefix pool preventing sidecar prompts from thrashing
    /// active long-context agent conversations (0 extra persistent VRAM).
    pub kv_prefix_pool: Vec<KvPrefixSlot>,
    pub kv_prefix_pool_bytes: usize,
    pub kv_slot_tick: u64,
    pub kv_slot_restore_hits: u64,
    pub is_clifford3: bool,
    pub layer_quant_type: u32,
    pub versor_seed: u64,
    pub versor_d: Option<versorc_math::versor::DyadicWalshVersor>,
    pub versor_attn_ctx: Option<versorc_math::versor::DyadicWalshVersor>,
    pub versor_ff_exp: Option<versorc_math::versor::DyadicWalshVersor>,
    pub versor_ff_dense: Option<versorc_math::versor::DyadicWalshVersor>,
    pub versor_ff_shexp: Option<versorc_math::versor::DyadicWalshVersor>,
    /// Strata Engine v2 Online Zipf hot-expert frequency tracker (`n_layers * n_experts`).
    pub zipf_expert_freq: Vec<u32>,
    pub zipf_tokens_seen: usize,
    pub zipf_next_rebalance: usize,
    pub zipf_swaps_total: u64,
    pub zipf_rebalance_cycles: u64,
    pub zipf_swap_total_ns: u64,
    pub zipf_thrash_evictions: u64,
    pub zipf_ever_promoted: std::collections::HashSet<(usize, usize)>,
    /// Token count (`zipf_tokens_seen`) at which each expert was last promoted to VRAM (SLRU tenure guard).
    pub zipf_promoted_at: Vec<usize>,
    /// Number of Zipf swaps that had to fall back to `.vrc` mmap instead of VRAM/UMA RAM-to-RAM DMA.
    pub zipf_mmap_fallbacks: u64,
    /// Anonymous-RAM copy of `token_embd.weight` when GPU full-model graph is active (guarantees 0 `majflt`).
    pub token_embd_ram: Vec<u8>,
    pub kv_prefix_evictions: u64,
}

/// Hardware & memory-tier summary exposed by `DeepSeekBackend` for Silicon Roofline auditing.
#[derive(Debug, Clone, Default)]
pub struct SiliconHardwareSummary {
    pub dgpu_name: String,
    pub igpu_name: Option<String>,
    pub has_offloaded_experts: bool,
    pub vram_slots: usize,
    pub total_experts: usize,
    pub cold_experts: usize,
    pub partial_layers: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub n_ff_exp: usize,
    pub top_k: usize,
    pub layer_quant_type: u32,
    pub dense_weights_bytes: u64,
    pub routers_bytes: u64,
    pub expert_bytes: u64,
    pub kv_cache_mode: String,
    pub kv_bytes_per_tok: usize,
    pub dgpu_timestamp_valid_bits: u32,
    pub igpu_timestamp_valid_bits: u32,
    pub zipf_rebalance_cycles: u64,
    pub zipf_swaps_total: u64,
    pub zipf_swap_total_ns: u64,
    pub zipf_thrash_evictions: u64,
    pub zipf_mmap_fallbacks: u64,
    pub kv_prefix_evictions: u64,
    pub ram_tier2_experts: usize,
    pub ram_tier2_bytes: usize,
    pub nvme_tier3_reads: u64,
    pub nvme_tier3_bytes: u64,
}

/// MoE routing: softmax over ALL experts, take top-k, and optionally renormalise probabilities.
/// DeepSeek-MoE has norm_topk_prob = false; OLMoE and Mixtral have norm_topk_prob = true.
pub fn route_topk_raw(
    router_rows: &[f32],
    n_experts: usize,
    d_model: usize,
    x: &[f32],
    k: usize,
) -> Result<Vec<(usize, f32)>, String> {
    route_topk_with_norm(router_rows, n_experts, d_model, x, k, false)
}

pub fn route_topk_with_norm(
    router_rows: &[f32],
    n_experts: usize,
    d_model: usize,
    x: &[f32],
    k: usize,
    norm_topk_prob: bool,
) -> Result<Vec<(usize, f32)>, String> {
    if x.len() != d_model {
        return Err(format!("x has {} values, expected {}", x.len(), d_model));
    }
    let mut logits: Vec<(usize, f32)> = (0..n_experts)
        .map(|e| {
            let row = &router_rows[e * d_model..(e + 1) * d_model];
            let dot: f32 = row.iter().zip(x).map(|(w, v)| w * v).sum();
            (e, dot)
        })
        .collect();
    let max = logits
        .iter()
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = logits.iter().map(|(e, v)| (*e, (v - max).exp())).collect();
    let total: f32 = probs.iter().map(|(_, p)| *p).sum();
    if !total.is_finite() || total <= 0.0 {
        return Err("router softmax degenerate".into());
    }
    for p in probs.iter_mut() {
        p.1 /= total;
    }
    probs.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    probs.truncate(k);
    if norm_topk_prob {
        let top_sum: f32 = probs.iter().map(|(_, p)| *p).sum();
        if top_sum > 0.0 && top_sum.is_finite() {
            for p in probs.iter_mut() {
                p.1 /= top_sum;
            }
        }
    }
    logits.clear();
    Ok(probs)
}

use crate::core::math::{rms_norm, rms_norm_in_place, silu};

fn build_versor_if_clifford3(
    enabled: bool,
    cols: usize,
    seed: u64,
) -> Option<versorc_math::versor::DyadicWalshVersor> {
    if !enabled || cols == 0 || !cols.is_multiple_of(64) {
        return None;
    }
    let padded = cols.div_ceil(128) * 128;
    Some(versorc_math::versor::DyadicWalshVersor::new(padded, seed))
}

fn clifford3_rotate_input(
    src: &[f32],
    versor: Option<&versorc_math::versor::DyadicWalshVersor>,
    seed: u64,
) -> Vec<f32> {
    let cols = src.len();
    let padded = cols.div_ceil(128) * 128;
    let mut rot = vec![0.0f32; padded];
    rot[..cols].copy_from_slice(src);
    if let Some(v) = versor {
        if v.dimension() == padded {
            v.apply_in_place(&mut rot);
            return rot;
        }
    }
    versorc_math::versor::DyadicWalshVersor::new(padded, seed).apply_in_place(&mut rot);
    rot
}

#[allow(clippy::too_many_arguments)]
fn eval_packed_swiglu_vrc(
    shexp: &[u8],
    n_ff: usize,
    d: usize,
    h: &[f32],
    format_type: u32,
    versor_seed: u64,
    versor_d: Option<&versorc_math::versor::DyadicWalshVersor>,
    versor_ff: Option<&versorc_math::versor::DyadicWalshVersor>,
    out: &mut [f32],
) -> bool {
    if shexp.is_empty() || n_ff == 0 || d == 0 {
        return false;
    }
    if crate::core::vrc::is_clifford_format(format_type) {
        let g_len = crate::core::vrc::clifford_matrix_bytes_for_format(format_type, n_ff, d);
        let u_len = g_len;
        let d_len = crate::core::vrc::clifford_matrix_bytes_for_format(format_type, d, n_ff);
        if g_len == 0 || d_len == 0 || shexp.len() < g_len + u_len + d_len {
            return false;
        }
        let g_bytes = &shexp[0..g_len];
        let u_bytes = &shexp[g_len..g_len + u_len];
        let d_bytes = &shexp[g_len + u_len..g_len + u_len + d_len];
        let d_padded = d.div_ceil(128) * 128;
        let ff_padded = n_ff.div_ceil(128) * 128;
        let h_rot = clifford3_rotate_input(h, versor_d, versor_seed);
        let mut gate = vec![0.0f32; n_ff];
        let mut up = vec![0.0f32; n_ff];
        crate::core::vrc::matvec_clifford_any_parallel(
            format_type,
            g_bytes,
            n_ff,
            d_padded,
            &h_rot,
            &mut gate,
        );
        crate::core::vrc::matvec_clifford_any_parallel(
            format_type,
            u_bytes,
            n_ff,
            d_padded,
            &h_rot,
            &mut up,
        );
        let mut act = vec![0.0f32; n_ff];
        for i in 0..n_ff {
            act[i] = silu(gate[i]) * up[i];
        }
        let act_rot = clifford3_rotate_input(&act, versor_ff, versor_seed);
        out.fill(0.0);
        crate::core::vrc::matvec_clifford_any_parallel(
            format_type,
            d_bytes,
            d,
            ff_padded,
            &act_rot,
            out,
        );
        return true;
    }

    let g_stride = (d / crate::core::gguf::vrc_asym64::ASYM64_WEIGHTS)
        * crate::core::gguf::vrc_asym64::ASYM64_BYTES;
    let g_len = n_ff * g_stride;
    let u_len = g_len;
    let d_stride = (n_ff / crate::core::gguf::vrc_asym64::ASYM64_WEIGHTS)
        * crate::core::gguf::vrc_asym64::ASYM64_BYTES;
    let d_len = d * d_stride;
    if shexp.len() < g_len + u_len + d_len {
        return false;
    }
    let g_bytes = &shexp[0..g_len];
    let u_bytes = &shexp[g_len..g_len + u_len];
    let d_bytes = &shexp[g_len + u_len..g_len + u_len + d_len];
    let h_sums = crate::core::gguf::block_sums(h);
    let mut gate = vec![0.0f32; n_ff];
    let mut up = vec![0.0f32; n_ff];
    crate::core::gguf::matvec_asym64(g_bytes, n_ff, d, h, &h_sums, &mut gate);
    crate::core::gguf::matvec_asym64(u_bytes, n_ff, d, h, &h_sums, &mut up);
    let mut act = vec![0.0f32; n_ff];
    for i in 0..n_ff {
        act[i] = silu(gate[i]) * up[i];
    }
    out.fill(0.0);
    let act_sums = crate::core::gguf::block_sums(&act);
    crate::core::gguf::matvec_asym64(d_bytes, d, n_ff, &act, &act_sums, out);
    true
}

#[inline]
#[cfg(target_arch = "x86_64")]
unsafe fn dot_f32_128_avx2(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut sum2 = _mm256_setzero_ps();
    let mut sum3 = _mm256_setzero_ps();

    for i in 0..4 {
        let va0 = _mm256_loadu_ps(a.add(i * 32));
        let vb0 = _mm256_loadu_ps(b.add(i * 32));
        sum0 = _mm256_fmadd_ps(va0, vb0, sum0);

        let va1 = _mm256_loadu_ps(a.add(i * 32 + 8));
        let vb1 = _mm256_loadu_ps(b.add(i * 32 + 8));
        sum1 = _mm256_fmadd_ps(va1, vb1, sum1);

        let va2 = _mm256_loadu_ps(a.add(i * 32 + 16));
        let vb2 = _mm256_loadu_ps(b.add(i * 32 + 16));
        sum2 = _mm256_fmadd_ps(va2, vb2, sum2);

        let va3 = _mm256_loadu_ps(a.add(i * 32 + 24));
        let vb3 = _mm256_loadu_ps(b.add(i * 32 + 24));
        sum3 = _mm256_fmadd_ps(va3, vb3, sum3);
    }
    let s01 = _mm256_add_ps(sum0, sum1);
    let s23 = _mm256_add_ps(sum2, sum3);
    let s = _mm256_add_ps(s01, s23);

    let hi = _mm256_extractf128_ps(s, 1);
    let lo = _mm256_castps256_ps128(s);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sum64 = _mm_add_ps(sum128, shuf);
    let hi64 = _mm_movehl_ps(sum64, sum64);
    let res = _mm_add_ss(sum64, hi64);
    _mm_cvtss_f32(res)
}

#[inline]
#[cfg(target_arch = "x86_64")]
unsafe fn saxpy_f32_128_avx2(dst: *mut f32, src: *const f32, p: f32) {
    use std::arch::x86_64::*;
    let vp = _mm256_set1_ps(p);
    for i in 0..16 {
        let v_src = _mm256_loadu_ps(src.add(i * 8));
        let v_dst = _mm256_loadu_ps(dst.add(i * 8));
        let res = _mm256_fmadd_ps(vp, v_src, v_dst);
        _mm256_storeu_ps(dst.add(i * 8), res);
    }
}

#[inline]
#[cfg(target_arch = "x86_64")]
unsafe fn dot_f32_64_avx2(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut sum2 = _mm256_setzero_ps();
    let mut sum3 = _mm256_setzero_ps();

    for i in 0..2 {
        let va0 = _mm256_loadu_ps(a.add(i * 32));
        let vb0 = _mm256_loadu_ps(b.add(i * 32));
        sum0 = _mm256_fmadd_ps(va0, vb0, sum0);

        let va1 = _mm256_loadu_ps(a.add(i * 32 + 8));
        let vb1 = _mm256_loadu_ps(b.add(i * 32 + 8));
        sum1 = _mm256_fmadd_ps(va1, vb1, sum1);

        let va2 = _mm256_loadu_ps(a.add(i * 32 + 16));
        let vb2 = _mm256_loadu_ps(b.add(i * 32 + 16));
        sum2 = _mm256_fmadd_ps(va2, vb2, sum2);

        let va3 = _mm256_loadu_ps(a.add(i * 32 + 24));
        let vb3 = _mm256_loadu_ps(b.add(i * 32 + 24));
        sum3 = _mm256_fmadd_ps(va3, vb3, sum3);
    }
    let s01 = _mm256_add_ps(sum0, sum1);
    let s23 = _mm256_add_ps(sum2, sum3);
    let s = _mm256_add_ps(s01, s23);

    let hi = _mm256_extractf128_ps(s, 1);
    let lo = _mm256_castps256_ps128(s);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sum64 = _mm_add_ps(sum128, shuf);
    let hi64 = _mm_movehl_ps(sum64, sum64);
    let res = _mm_add_ss(sum64, hi64);
    _mm_cvtss_f32(res)
}

#[inline]
#[cfg(target_arch = "x86_64")]
unsafe fn saxpy_f32_64_avx2(dst: *mut f32, src: *const f32, p: f32) {
    use std::arch::x86_64::*;
    let vp = _mm256_set1_ps(p);
    for i in 0..8 {
        let v_src = _mm256_loadu_ps(src.add(i * 8));
        let v_dst = _mm256_loadu_ps(dst.add(i * 8));
        let res = _mm256_fmadd_ps(vp, v_src, v_dst);
        _mm256_storeu_ps(dst.add(i * 8), res);
    }
}

impl DeepSeekModel {
    pub fn open(path: &str, max_ctx: usize, with_placement: bool) -> Result<Self, String> {
        Self::open_with_strata_budgets(path, max_ctx, with_placement, None, None, None)
    }

    pub fn open_with_shard_map(
        path: &str,
        max_ctx: usize,
        with_placement: bool,
        shard_map: Option<ExpertShardMap>,
    ) -> Result<Self, String> {
        Self::open_with_strata_budgets(path, max_ctx, with_placement, shard_map, None, None)
    }

    pub fn open_with_strata_budgets(
        path: &str,
        max_ctx: usize,
        with_placement: bool,
        shard_map: Option<ExpertShardMap>,
        explicit_dram_budget: Option<usize>,
        explicit_zram_budget: Option<usize>,
    ) -> Result<Self, String> {
        Self::open_with_vrc_and_strata_budgets(
            path,
            None,
            max_ctx,
            with_placement,
            shard_map,
            explicit_dram_budget,
            explicit_zram_budget,
        )
    }

    pub fn open_with_vrc(
        gguf_path: &str,
        vrc_path: Option<&str>,
        max_ctx: usize,
        with_placement: bool,
        shard_map: Option<ExpertShardMap>,
        explicit_dram_budget: Option<usize>,
        explicit_zram_budget: Option<usize>,
    ) -> Result<Self, String> {
        Self::open_with_vrc_and_strata_budgets(
            gguf_path,
            vrc_path,
            max_ctx,
            with_placement,
            shard_map,
            explicit_dram_budget,
            explicit_zram_budget,
        )
    }

    /// Opens an autonomous .vrc v6 container without touching GGUF.
    /// Loads vocabulary, geometry, embeddings, attention and MoE strata directly from mmap.
    pub fn open_autonomous(
        vrc_path: &str,
        max_ctx: usize,
        with_placement: bool,
    ) -> Result<Self, String> {
        let vrc = Arc::new(
            crate::core::vrc::VrcAutonomousModel::open(vrc_path).map_err(|e| {
                format!(
                    "Failed to open autonomous .vrc model container '{}': {}",
                    vrc_path, e
                )
            })?,
        );
        let h = &vrc.header;

        let first_moe_hdr = vrc.moe_layer_header(0);
        let cfg = DeepSeekConfig {
            n_layers: h.n_layers as usize,
            d_model: h.d_model as usize,
            n_heads: h.n_heads as usize,
            n_kv_heads: h.n_kv_heads as usize,
            head_dim: h.head_dim as usize,
            rope_theta: h.rope_freq_base,
            eps: h.rms_norm_eps,
            n_experts: h.n_experts as usize,
            top_k: h.n_experts_active as usize,
            d_ff_exp: h.moe_expert_dim as usize,
            d_ff_dense: h.ffn_hidden_dim as usize,
            n_shared: h.n_shared_experts as usize,
            n_dense_layers: 0,
            vocab: h.vocab_size as usize,
            routed_scale: first_moe_hdr.map(|mh| mh.routing_scale).unwrap_or(1.0),
            arch: if let Some(explicit_arch) = h.explicit_arch_name() {
                explicit_arch.to_string()
            } else if (h.flags & crate::core::vrc::VRC_FLAG_AUTONOMOUS_ROPE_NEOX) != 0 {
                "olmoe".to_string()
            } else if h.n_shared_experts == 0 {
                "granitemoe".to_string()
            } else {
                "deepseek".to_string()
            },
            norm_topk_prob: if let Some(explicit_norm) = h.explicit_norm_topk_prob() {
                explicit_norm
            } else if (h.flags & crate::core::vrc::VRC_FLAG_AUTONOMOUS_ROPE_NEOX) != 0 {
                false
            } else {
                first_moe_hdr
                    .map(|mh| mh.norm_topk_prob != 0)
                    .unwrap_or(true)
            },
            bos_id: if vrc.tokenizer_header.bos_token_id > 0 {
                Some(vrc.tokenizer_header.bos_token_id)
            } else {
                None
            },
            embedding_scale: h.get_embedding_scale(),
            residual_scale: h.get_residual_scale(),
            attention_scale: h.get_attention_scale(),
            logit_scale: h.get_logit_scale(),
        };

        let mmap_slice =
            unsafe { std::slice::from_raw_parts(vrc.raw_mmap_ptr(), vrc.raw_mmap_len()) };
        let tokenizer = VersorCTokenizer::from_vrc_mmap(mmap_slice, &vrc.header)
            .map_err(|e| format!("Failed to initialize tokenizer from vrc mmap: {}", e))?;
        let mut cfg = cfg;
        cfg.bos_id = tokenizer.bos_id;

        let reader = Arc::new(GgufMmapTensorReader::empty());
        let kv_dim = cfg.kv_dim();

        let placement = if with_placement {
            let mut m = PlacementEngine::new(PlacementConfig::default());
            for l in cfg.n_dense_layers..cfg.n_layers {
                let per = vrc
                    .moe_expert_entry(l, 0)
                    .map(|e| e.cold_payload_bytes as usize)
                    .unwrap_or(4_866_048);
                for e in 0..cfg.n_experts {
                    m.register(ExpertKey::new(l, e), per);
                }
            }
            Some(m)
        } else {
            None
        };

        let q_dim = cfg.n_heads * cfg.head_dim;
        let k_dim = cfg.n_kv_heads * cfg.head_dim;
        let per_head_qkn = h.is_qk_norm_per_head();
        let q_norms: Vec<Option<Vec<f32>>> = (0..cfg.n_layers)
            .map(|l| {
                vrc.layer_qk_norm(l).map(|s| {
                    let take = if per_head_qkn { cfg.head_dim } else { q_dim };
                    s[..take.min(s.len())].to_vec()
                })
            })
            .collect();
        let k_norms: Vec<Option<Vec<f32>>> = (0..cfg.n_layers)
            .map(|l| {
                vrc.layer_qk_norm(l).map(|s| {
                    let take = if per_head_qkn { cfg.head_dim } else { k_dim };
                    if s.len() >= q_dim + take {
                        s[q_dim..q_dim + take].to_vec()
                    } else if s.len() > q_dim {
                        s[q_dim..].to_vec()
                    } else {
                        Vec::new()
                    }
                })
            })
            .collect();

        let d = cfg.d_model;
        let n_layers = cfg.n_layers;
        let buf_x = vec![0.0f32; d];
        let buf_normed = vec![0.0f32; d];
        let buf_q = vec![0.0f32; d];
        let buf_k = vec![0.0f32; kv_dim];
        let buf_v = vec![0.0f32; kv_dim];
        let buf_ctx = vec![0.0f32; d];
        let buf_proj = vec![0.0f32; d];
        let buf_ffn = vec![0.0f32; d];
        let buf_y_shared = vec![0.0f32; d];
        let buf_y_moe = vec![0.0f32; d];

        let gpu_probe = crate::tiering::probe_discrete_gpu_vram(0.75).ok();
        let pinned_shexp_bytes = if cfg.n_shared > 0 {
            (cfg.n_layers as u64) * 11_200_000
        } else {
            0
        };
        let tier_budgets =
            crate::tiering::DeviceTierBudgets::from_physical_telemetry(0.75, pinned_shexp_bytes);
        let half_life_ticks = ((cfg.n_layers as u64) * 32).max(512);
        let mut tier_governor =
            crate::tiering::ThermalCoolingGovernor::new(tier_budgets, half_life_ticks, 2);

        // In autonomous .vrc mode, non-VRAM weights are already memory mapped zero-copy from the .vrc container.
        // We set minimal DRAM/ZRAM heap budgets (64 MB) to prevent allocating gigabytes of duplicate anonymous pages.
        let dram_cap = 64 * 1024 * 1024;
        let zram_cap = 64 * 1024 * 1024;

        let backing_reader = Arc::new(unsafe {
            crate::tiering::GgufDirectBackingReader::from_raw_mmap(
                vrc.raw_mmap_ptr(),
                vrc.raw_mmap_len(),
            )
        });

        let slot_size = vrc
            .moe_expert_entry(cfg.n_dense_layers, 0)
            .map(|e| e.cold_payload_bytes as usize)
            .unwrap_or(4_866_048);
        let detected_quant_type = vrc
            .moe_expert_entry(cfg.n_dense_layers, 0)
            .map(|e| e.format_type)
            .or_else(|| vrc.layer_descriptor(0).map(|d| d.format_flags))
            .unwrap_or_else(|| h.default_quant_type());
        let is_clifford3_container = h.is_clifford_rotated()
            || crate::core::vrc::is_clifford_format(detected_quant_type);

        // Detect Mixed-Strata Clifford4 + E8 containers (e.g. L0..L9 Clifford4, L10..L47 E8-DP4A)
        // so Tier-0 dGPU VRAM can compactly pack E8 experts into unused VRAM headroom instead of
        // wasting 1+ GiB of empty Clifford4 slots.
        let mut mixed_e8_info: Option<(usize, usize, u32, u32, u64)> = None; // (start_layer, e8_slot_size, gate_u32, up_u32, e8_bytes)
        if detected_quant_type != 10 && cfg.n_layers > cfg.n_dense_layers {
            let first_e8 = (cfg.n_dense_layers..cfg.n_layers).find(|&l| {
                vrc.moe_expert_entry(l, 0)
                    .is_some_and(|e| e.format_type == 10)
            });
            if let Some(s) = first_e8 {
                let all_pre_match = (cfg.n_dense_layers..s).all(|l| {
                    (0..cfg.n_experts).all(|e| {
                        vrc.moe_expert_entry(l, e)
                            .is_some_and(|en| en.format_type == detected_quant_type)
                    })
                });
                let all_post_e8 = (s..cfg.n_layers).all(|l| {
                    (0..cfg.n_experts).all(|e| {
                        vrc.moe_expert_entry(l, e)
                            .is_some_and(|en| en.format_type == 10)
                    })
                });
                if all_pre_match && all_post_e8 {
                    if let Some(en) = vrc.moe_expert_entry(s, 0) {
                        let e8_bytes = (en.gate_bytes + en.up_bytes + en.down_bytes) as u64;
                        let e8_slot_sz = (e8_bytes as usize).div_ceil(256) * 256;
                        if e8_slot_sz > 0 {
                            mixed_e8_info = Some((
                                s,
                                e8_slot_sz,
                                en.gate_bytes / 4,
                                en.up_bytes / 4,
                                e8_bytes,
                            ));
                        }
                    }
                }
            }
        }
        let mut vram_has_packed_e8 = false;

        type VulkanMoEPipelineBundle = (
            Option<Arc<crate::tiering::VramHotExpertArena>>,
            Option<Arc<crate::tiering::VulkanTriAttractorPipeline>>,
            Option<Arc<crate::tiering::VulkanTriAttractorPipeline>>,
            Option<Arc<crate::tiering::VramFusedMoePipeline>>,
        );
        let gpu_disabled = std::env::var("VERSORC_DISABLE_GPU")
            .is_ok_and(|v| !v.is_empty() && v != "0");
        let kv_cache_mode = crate::tiering::KvCacheMode::from_env();
        let (vram_arena, gpu_pipeline, igpu_pipeline, fused_moe_pipeline): VulkanMoEPipelineBundle =
            if !gpu_disabled && cfg.d_model.is_multiple_of(64) && cfg.d_ff_exp.is_multiple_of(64) {
                if let Ok(dual_ctx) = crate::tiering::DualGpuVulkanContext::init(0.75) {
                    let primary_gpu = dual_ctx.dgpu.as_ref().or(dual_ctx.igpu.as_ref());
                    let (arena_opt, d_pipe, fused_pipe) = if let Some(dgpu) = primary_gpu {
                        let raw_budget = gpu_probe
                            .as_ref()
                            .map(|b| b.tier0_budget_bytes as usize)
                            .unwrap_or_else(|| {
                                let dev_budget =
                                    dgpu.heap_budget_bytes.max(dgpu.total_device_local_bytes);
                                ((dev_budget as f64 * 0.75) as usize).max(512 * 1024 * 1024)
                            });
                        // Reserve VRAM headroom for Full-Model Graph (dense attention + LM head + FP16 KV cache + scratchpads)
                        // so Partial-VRAM Strata Engine v2 never starves the GPU graph on OOM.
                        let budget = if cfg.n_dense_layers == 0 && cfg.n_shared == 0 {
                            let dense_est: usize = (0..cfg.n_layers)
                                .map(|l| {
                                    vrc.layer_attn_q(l).map_or(0, |s| s.len())
                                        + vrc.layer_attn_k(l).map_or(0, |s| s.len())
                                        + vrc.layer_attn_v(l).map_or(0, |s| s.len())
                                        + vrc.layer_attn_out(l).map_or(0, |s| s.len())
                                })
                                .sum::<usize>()
                                + vrc.output_weight_bytes().len()
                                + (cfg.n_layers * (4 * cfg.d_model + cfg.n_experts * cfg.d_model)
                                    + cfg.d_model)
                                    * 4;
                            let kv_est = cfg.n_layers
                                * 2
                                * max_ctx.max(512)
                                * kv_cache_mode.row_bytes(kv_dim);
                            let graph_reserve = dense_est + kv_est + 96 * 1024 * 1024;
                            let avail_heap = gpu_probe
                                .as_ref()
                                .map(|b| b.heap_budget_bytes as usize)
                                .unwrap_or_else(|| {
                                    dgpu.heap_budget_bytes.max(dgpu.total_device_local_bytes)
                                        as usize
                                });
                            let usable = ((avail_heap as f64 * 0.88) as usize)
                                .saturating_sub(graph_reserve);
                            raw_budget.min(usable)
                        } else {
                            raw_budget
                        };
                        let total_model_experts =
                            (cfg.n_layers - cfg.n_dense_layers) * cfg.n_experts;
                        let vram_max_slots_override = std::env::var("VERSORC_VRAM_MAX_SLOTS")
                            .ok()
                            .and_then(|s| s.parse::<usize>().ok());
                        // Respect Vulkan `maxStorageBufferRange` (~4 GiB - 1) on a single SSBO.
                        let max_ssbo_bytes: usize = 3_980 * 1024 * 1024;
                        let effective_budget = budget.min(max_ssbo_bytes);

                        let mut arena_opt = None;
                        if let Some((e8_start, e8_slot_sz, _, _, _)) = mixed_e8_info {
                            let tier_a_req = (e8_start - cfg.n_dense_layers) * cfg.n_experts;
                            let tier_a_bytes = tier_a_req * slot_size;
                            let total_e8_experts = (cfg.n_layers - e8_start) * cfg.n_experts;
                            let cap_allows_tier_b = vram_max_slots_override
                                .is_none_or(|cap| cap > tier_a_req);
                            if effective_budget > tier_a_bytes + e8_slot_sz && cap_allows_tier_b {
                                let rem_bytes = effective_budget.saturating_sub(tier_a_bytes);
                                let mut tier_b_slots =
                                    (rem_bytes / e8_slot_sz).min(total_e8_experts);
                                if let Some(cap) = vram_max_slots_override {
                                    tier_b_slots = tier_b_slots.min(cap.saturating_sub(tier_a_req));
                                }
                                while tier_b_slots > 0 {
                                    let vram_cap =
                                        tier_a_bytes + tier_b_slots * e8_slot_sz;
                                    match crate::tiering::VramHotExpertArena::new_two_tier(
                                        Arc::clone(dgpu),
                                        tier_a_req,
                                        slot_size,
                                        tier_b_slots,
                                        e8_slot_sz,
                                    ) {
                                        Ok(arena) => {
                                            println!(
                                                "\x1b[38;2;0;225;255m[VRAM HARDWARE FAST-PATH] Pinned {:.1} MB two-tier VRAM arena ({} primary @ {} B + {} E8 @ {} B) on {}\x1b[0m",
                                                vram_cap as f64 / 1_048_576.0,
                                                tier_a_req,
                                                slot_size,
                                                tier_b_slots,
                                                e8_slot_sz,
                                                dgpu.device_name
                                            );
                                            arena_opt = Some(Arc::new(arena));
                                            vram_has_packed_e8 = true;
                                            break;
                                        }
                                        Err(e) => {
                                            eprintln!(
                                                "\x1b[33m[WARN] Two-tier VRAM allocation for {:.1} MB failed ({}), backing off E8 slots...\x1b[0m",
                                                vram_cap as f64 / 1_048_576.0,
                                                e
                                            );
                                            tier_b_slots = (tier_b_slots * 3) / 4;
                                        }
                                    }
                                }
                            }
                        }

                        if arena_opt.is_none() {
                            let mut safe_slots = (effective_budget / slot_size.max(1024))
                                .min(total_model_experts);
                            if let Some(cap) = vram_max_slots_override {
                                safe_slots = safe_slots.min(cap);
                            } else if safe_slots == 0
                                && total_model_experts > 0
                                && effective_budget >= slot_size
                            {
                                safe_slots = 1;
                            }
                            let min_slots = total_model_experts.clamp(1, 16).min(safe_slots).max(1);
                            while safe_slots >= min_slots && safe_slots > 0 {
                                let vram_cap = safe_slots * slot_size;
                                match crate::tiering::VramHotExpertArena::new(
                                    Arc::clone(dgpu),
                                    vram_cap,
                                    slot_size,
                                ) {
                                    Ok(arena) => {
                                        println!("\x1b[38;2;0;225;255m[VRAM HARDWARE FAST-PATH] Pinned {:.1} MB VRAM arena ({} slots, {} B/slot) on {}\x1b[0m",
                                    vram_cap as f64 / 1_048_576.0,
                                    arena.total_slots,
                                    slot_size,
                                    dgpu.device_name
                                );
                                        arena_opt = Some(Arc::new(arena));
                                        break;
                                    }
                                    Err(e) => {
                                        eprintln!("\x1b[33m[WARN] VRAM allocation for {:.1} MB failed ({}), backing off by 25%...\x1b[0m",
                                    vram_cap as f64 / 1_048_576.0, e
                                );
                                        safe_slots = (safe_slots * 3) / 4;
                                    }
                                }
                            }
                        }

                        let pipe = match crate::tiering::VulkanTriAttractorPipeline::create(
                            Arc::clone(dgpu),
                        ) {
                            Ok(p) => {
                                println!("\x1b[38;2;0;225;255m[GPU COMPUTE READY] Vulkan compute pipeline active on {} (Wave {})\x1b[0m",
                            dgpu.device_name,
                            p.wave_size
                        );
                                Some(Arc::new(p))
                            }
                            Err(e) => {
                                eprintln!("\x1b[33m[WARN] Vulkan compute pipeline creation failed: {}\x1b[0m", e);
                                None
                            }
                        };

                        let fused = if let Some(ref arena) = arena_opt {
                            match crate::tiering::VramFusedMoePipeline::create(
                                Arc::clone(dgpu),
                                arena.buffer,
                            ) {
                                Ok(p) => {
                                    println!("\x1b[38;2;0;225;255m[FUSED MOE READY] VRAM fused multi-expert pipeline active on {}\x1b[0m", dgpu.device_name);
                                    Some(Arc::new(p))
                                }
                                Err(e) => {
                                    eprintln!("\x1b[33m[WARN] Fused MoE pipeline creation failed: {}\x1b[0m", e);
                                    None
                                }
                            }
                        } else {
                            None
                        };

                        (arena_opt, pipe, fused)
                    } else {
                        (None, None, None)
                    };

                    let i_pipe = if let Some(ref igpu) = dual_ctx.igpu {
                        match crate::tiering::VulkanTriAttractorPipeline::create(Arc::clone(igpu))
                        {
                            Ok(p) => Some(Arc::new(p)),
                            Err(_) => None,
                        }
                    } else {
                        None
                    };

                    (arena_opt, d_pipe, i_pipe, fused_pipe)
                } else {
                    (None, None, None, None)
                }
            } else {
                (None, None, None, None)
            };

        let tier_store = crate::tiering::PhysicalTierStore::with_vram_and_backing(
            vram_arena,
            dram_cap,
            zram_cap,
            Some(backing_reader),
        )
        .ok()
        .map(Arc::new);

        let has_mixed_expert_formats = (cfg.n_dense_layers..cfg.n_layers).any(|l| {
            (0..cfg.n_experts).any(|e| {
                vrc.moe_expert_entry(l, e)
                    .is_some_and(|en| en.format_type != detected_quant_type)
            })
        });
        let placement_mode = std::env::var("VERSORC_VRAM_PLACEMENT")
            .unwrap_or_else(|_| {
                if has_mixed_expert_formats {
                    "sequential".to_string()
                } else {
                    "clustered".to_string()
                }
            })
            .to_ascii_lowercase();

        // Pre-compute whether the unified GPU full-model graph will be constructed so we do NOT
        // duplicate 1+ GB of cold experts inside `tier_store`'s CPU `ThpDramArena` (cold experts
        // will be pinned directly in Radeon 680M UMA or evaluated from `.vrc` if no iGPU exists).
        let out_fmt_early = vrc.global_tensors.output_format;
        let will_build_full_graph = gpu_pipeline.is_some()
            && cfg.n_dense_layers == 0
            && cfg.n_shared == 0
            && (out_fmt_early == crate::core::vrc::VRC_TENSOR_FORMAT_ASYM64
                || out_fmt_early == crate::core::vrc::VRC_TENSOR_FORMAT_FP16
                || crate::core::vrc::is_clifford_format(out_fmt_early));

        if let Some(ref store) = tier_store {
            store.update_dynamic_capacities(tier_budgets.dram_budget_bytes as usize, 0);
            let vram_cap_slots = store.vram_total_slots();
            let total_moe_exp = (cfg.n_layers - cfg.n_dense_layers) * cfg.n_experts;
            let n_moe_layers = cfg.n_layers.saturating_sub(cfg.n_dense_layers).max(1);
            let balanced = placement_mode == "balanced" && vram_cap_slots < total_moe_exp;
            let clustered = placement_mode == "clustered" && vram_cap_slots < total_moe_exp;
            let balanced_base = vram_cap_slots / n_moe_layers;
            let balanced_rem = vram_cap_slots % n_moe_layers;

            // WS-1B Clustered Placement: maximize 100%-VRAM full layers (0 splits!) while keeping
            // ~31% hot VRAM slots in each partial layer so Online Zipf pins top routed experts and
            // RTX 4050 hot MoE overlaps cleanly with Radeon 680M UMA cold misses.
            let total_cold = total_moe_exp.saturating_sub(vram_cap_slots);
            let max_cold_per_partial = ((cfg.n_experts * 11) / 16).max(1);
            let n_partial_clustered = if clustered && total_cold > 0 {
                total_cold.div_ceil(max_cold_per_partial).clamp(1, n_moe_layers)
            } else {
                0
            };
            let n_full_clustered = n_moe_layers.saturating_sub(n_partial_clustered);
            let rem_vram_for_partial = vram_cap_slots.saturating_sub(n_full_clustered * cfg.n_experts);
            let partial_base = rem_vram_for_partial
                .checked_div(n_partial_clustered)
                .unwrap_or(0);
            let partial_rem = rem_vram_for_partial
                .checked_rem(n_partial_clustered)
                .unwrap_or(0);

            for l in cfg.n_dense_layers..cfg.n_layers {
                let l_moe = l - cfg.n_dense_layers;
                let layer_quota = if balanced {
                    balanced_base + usize::from(l_moe < balanced_rem)
                } else if clustered {
                    if l_moe < n_full_clustered {
                        cfg.n_experts
                    } else {
                        let p_idx = l_moe - n_full_clustered;
                        partial_base + usize::from(p_idx < partial_rem)
                    }
                } else {
                    cfg.n_experts
                };
                for e in 0..cfg.n_experts {
                    if let (Some(entry), Some(slice)) =
                        (vrc.moe_expert_entry(l, e), vrc.moe_expert_bytes(l, e))
                    {
                        if l == 0 && e == 0 && entry.crc32 == u32::MAX && !vrc.has_blake3_prefix() {
                            eprintln!(
                                "[INIT] Legacy VRC6 container has unpopulated expert CRC32 (0xFFFFFFFF); relying on SHA-256 / LFS verification."
                            );
                        }
                        if let Err(crc_err) = vrc.verify_expert_crc32(l, e) {
                            return Err(format!("Corrupt VRC expert detected during load: {}", crc_err));
                        }
                        let id = crate::tiering::BlockId::new(
                            l as u16,
                            e as u16,
                            crate::tiering::BlockKind::RoutedExpert,
                        );
                        let off = entry.cold_payload_offset;
                        let len = slice.len();
                        // HOBBIT / Mixed-Strata guard: pin primary codec experts plus E8-DP4A
                        // experts when two-tier packed VRAM E8 dispatch is active.
                        let format_matches_vram = entry.format_type == detected_quant_type
                            || (vram_has_packed_e8
                                && mixed_e8_info.is_some_and(|(s, _, _, _, _)| l >= s)
                                && entry.format_type == 10);
                        let pin_vram = format_matches_vram
                            && if balanced || clustered {
                                e < layer_quota && store.vram_hot_blocks() < vram_cap_slots
                            } else {
                                store.vram_hot_blocks() < vram_cap_slots
                            };
                        let digest = if will_build_full_graph && !pin_vram {
                            crate::tiering::WeightDigest([0u8; 32])
                        } else {
                            crate::tiering::WeightDigest::of(&[slice])
                        };

                        let desc = crate::tiering::BlockDescriptor {
                            id,
                            gate_bytes: entry.gate_bytes,
                            up_bytes: entry.up_bytes,
                            down_bytes: entry.down_bytes,
                            down_ggml_type: entry.format_type,
                            digest,
                        };
                        if will_build_full_graph && !pin_vram {
                            let _ = store.register_nvme_cold_block(
                                desc,
                                vec![crate::tiering::NvmeExtent { offset: off, len }],
                            );
                            tier_governor.register_block(
                                id,
                                len as u64,
                                crate::tiering::MemoryTier::DramWarm,
                            );
                        } else {
                            let target_tier = if pin_vram {
                                crate::tiering::MemoryTier::VramHot
                            } else {
                                crate::tiering::MemoryTier::DramWarm
                            };
                            let _ = store.ingest_block_with_nvme_offset(desc, slice, target_tier, off);
                            tier_governor.register_block(id, len as u64, target_tier);
                        }
                    }
                }
            }
        }

        let full_model_pipeline = if let (Some(ref store), Some(ref g_pipe)) =
            (&tier_store, &gpu_pipeline)
        {
            let total_exp = (cfg.n_layers - cfg.n_dense_layers) * cfg.n_experts;
            let out_fmt = vrc.global_tensors.output_format;
            let vram_hot = store.vram_hot_blocks();
            // Strata Engine v2: enable the unified GPU graph for BOTH 100%-VRAM and Partial-VRAM
            // MoE models (keeping Attention, KV-cache, Router, LM Head, and all hot experts in VRAM,
            // while overlapping DRAM-resident misses on the host with zero weight-paging over PCIe).
            let graph_eligible = cfg.n_dense_layers == 0
                && cfg.n_shared == 0
                && vram_hot > 0
                && (out_fmt == crate::core::vrc::VRC_TENSOR_FORMAT_ASYM64
                    || out_fmt == crate::core::vrc::VRC_TENSOR_FORMAT_FP16
                    || crate::core::vrc::is_clifford_format(out_fmt));

            if graph_eligible {
                let mut dense_weights_blob: Vec<u8> = Vec::with_capacity(212 * 1024 * 1024);
                let mut norms_blob: Vec<f32> =
                    Vec::with_capacity(cfg.n_layers * 4 * cfg.d_model + cfg.d_model);
                let mut routers_blob: Vec<f32> =
                    Vec::with_capacity(cfg.n_layers * cfg.n_experts * cfg.d_model);
                let mut slot_u32_offsets: Vec<u32> = Vec::with_capacity(total_exp);
                let mut layer_offsets = Vec::with_capacity(cfg.n_layers);
                let mut arena_buf_handle = None;
                let mut build_ok = true;

                let has_qk_norm =
                    q_norms.iter().all(|q| q.is_some()) && k_norms.iter().all(|k| k.is_some());
                let qk_norm_per_head = has_qk_norm
                    && q_norms[0]
                        .as_ref()
                        .is_some_and(|qn| qn.len() == cfg.head_dim)
                    && k_norms[0]
                        .as_ref()
                        .is_some_and(|kn| kn.len() == cfg.head_dim);

                for l in 0..cfg.n_layers {
                    let (
                        Some(wq),
                        Some(wk),
                        Some(wv),
                        Some(wo),
                        Some(an),
                        Some(fn_w),
                        Some(r_bytes),
                    ) = (
                        vrc.layer_attn_q(l),
                        vrc.layer_attn_k(l),
                        vrc.layer_attn_v(l),
                        vrc.layer_attn_out(l),
                        vrc.layer_attn_norm(l),
                        vrc.layer_ffn_norm(l),
                        vrc.moe_router_bytes(l),
                    )
                    else {
                        build_ok = false;
                        break;
                    };

                    let wq_offset_u32 = (dense_weights_blob.len() / 4) as u32;
                    dense_weights_blob.extend_from_slice(wq);
                    let wk_offset_u32 = (dense_weights_blob.len() / 4) as u32;
                    dense_weights_blob.extend_from_slice(wk);
                    let wv_offset_u32 = (dense_weights_blob.len() / 4) as u32;
                    dense_weights_blob.extend_from_slice(wv);
                    let wo_offset_u32 = (dense_weights_blob.len() / 4) as u32;
                    dense_weights_blob.extend_from_slice(wo);

                    let attn_norm_offset_f32 = norms_blob.len() as u32;
                    norms_blob.extend_from_slice(an);
                    let ffn_norm_offset_f32 = norms_blob.len() as u32;
                    norms_blob.extend_from_slice(fn_w);

                    let q_norm_offset_f32 = norms_blob.len() as u32;
                    if let Some(ref qn) = q_norms[l] {
                        if qn.len() == cfg.head_dim {
                            for _ in 0..cfg.n_heads {
                                norms_blob.extend_from_slice(qn);
                            }
                        } else if qn.len() >= q_dim {
                            norms_blob.extend_from_slice(&qn[..q_dim]);
                        } else {
                            norms_blob.resize(norms_blob.len() + q_dim, 1.0);
                        }
                    } else {
                        norms_blob.resize(norms_blob.len() + q_dim, 1.0);
                    }

                    let k_norm_offset_f32 = norms_blob.len() as u32;
                    if let Some(ref kn) = k_norms[l] {
                        if kn.len() == cfg.head_dim {
                            for _ in 0..cfg.n_kv_heads {
                                norms_blob.extend_from_slice(kn);
                            }
                        } else if kn.len() >= k_dim {
                            norms_blob.extend_from_slice(&kn[..k_dim]);
                        } else {
                            norms_blob.resize(norms_blob.len() + k_dim, 1.0);
                        }
                    } else {
                        norms_blob.resize(norms_blob.len() + k_dim, 1.0);
                    }

                    let r_floats: &[f32] = unsafe {
                        std::slice::from_raw_parts(
                            r_bytes.as_ptr() as *const f32,
                            cfg.n_experts * cfg.d_model,
                        )
                    };
                    routers_blob.extend_from_slice(r_floats);

                    for e in 0..cfg.n_experts {
                        let id = crate::tiering::BlockId::new(
                            l as u16,
                            e as u16,
                            crate::tiering::BlockKind::RoutedExpert,
                        );
                        if let Some((abuf, byte_off, _)) = store.get_vram_slot_info(&id) {
                            arena_buf_handle = Some(abuf);
                            slot_u32_offsets.push((byte_off / 4) as u32);
                        } else {
                            slot_u32_offsets.push(crate::tiering::SLOT_OFFLOAD_SENTINEL);
                        }
                    }

                    layer_offsets.push(crate::tiering::LayerDenseOffsets {
                        wq_offset_u32,
                        wk_offset_u32,
                        wv_offset_u32,
                        wo_offset_u32,
                        attn_norm_offset_f32,
                        ffn_norm_offset_f32,
                        q_norm_offset_f32,
                        k_norm_offset_f32,
                    });
                }

                let lm_head_offset_u32 = (dense_weights_blob.len() / 4) as u32;
                dense_weights_blob.extend_from_slice(vrc.output_weight_bytes());

                let output_norm_offset_f32 = norms_blob.len() as u32;
                norms_blob.extend_from_slice(vrc.output_norm_floats());

                // Pick gate/up u32 lengths from the first VRAM-resident expert (supports HOBBIT
                // mixed-precision containers where DRAM cold experts may use a narrower codec).
                let vram_entry_sample = (0..cfg.n_layers)
                    .flat_map(|l| (0..cfg.n_experts).map(move |e| (l, e)))
                    .find(|&(l, e)| {
                        slot_u32_offsets
                            .get(l * cfg.n_experts + e)
                            .is_some_and(|&o| o != crate::tiering::SLOT_OFFLOAD_SENTINEL)
                    })
                    .and_then(|(l, e)| vrc.moe_expert_entry(l, e))
                    .or_else(|| vrc.moe_expert_entry(0, 0));
                let gate_u32_len = vram_entry_sample.map(|e| e.gate_bytes / 4).unwrap_or(0);
                let up_u32_len = vram_entry_sample.map(|e| e.up_bytes / 4).unwrap_or(0);

                if let Some(arena_buf) = arena_buf_handle.filter(|_| build_ok && gate_u32_len > 0) {
                    let (e8_start_layer, e8_gate_u32_len, e8_up_u32_len, e8_expert_bytes) =
                        if vram_has_packed_e8 {
                            if let Some((s, _, g32, u32l, b)) = mixed_e8_info {
                                (Some(s), g32, u32l, b)
                            } else {
                                (None, 0, 0, 0)
                            }
                        } else {
                            (None, 0, 0, 0)
                        };
                    let full_cfg = crate::tiering::FullModelGpuConfig {
                        n_layers: cfg.n_layers,
                        d_model: cfg.d_model,
                        n_heads: cfg.n_heads,
                        n_kv_heads: cfg.n_kv_heads,
                        head_dim: cfg.head_dim,
                        n_experts: cfg.n_experts,
                        top_k: cfg.top_k,
                        n_ff_exp: cfg.d_ff_exp,
                        vocab_size: cfg.vocab,
                        max_seq_len: max_ctx.max(512),
                        eps: cfg.eps,
                        rope_theta: cfg.rope_theta,
                        is_neox: cfg.arch == "olmoe" || cfg.arch == "qwen",
                        norm_topk_prob: cfg.norm_topk_prob,
                        routed_scale: cfg.routed_scale,
                        has_qk_norm,
                        qk_norm_per_head,
                        gate_u32_len,
                        up_u32_len,
                        lm_head_quant_type: out_fmt,
                        layer_quant_type: detected_quant_type,
                        is_clifford3: is_clifford3_container,
                        versor_seed: vrc.global_tensors.resolved_versor_seed(),
                        attention_scale: cfg.attention_scale,
                        residual_scale: cfg.residual_scale,
                        kv_cache_mode,
                        e8_start_layer,
                        e8_gate_u32_len,
                        e8_up_u32_len,
                        e8_expert_bytes,
                    };
                    match crate::tiering::VramFullModelPipeline::create(
                        Arc::clone(&g_pipe.device),
                        full_cfg,
                        arena_buf,
                        &dense_weights_blob,
                        &norms_blob,
                        &routers_blob,
                        &slot_u32_offsets,
                        layer_offsets,
                        lm_head_offset_u32,
                        output_norm_offset_f32,
                    ) {
                        Ok(fp) => {
                            let emb_slice = vrc.token_embd_bytes();
                            let mut prefault_acc = 0u8;
                            for page in emb_slice.chunks(4096) {
                                prefault_acc = prefault_acc.wrapping_add(page[0]);
                            }
                            std::hint::black_box(prefault_acc);
                            let pinned_mb = (dense_weights_blob.len()
                                + norms_blob.len() * 4
                                + routers_blob.len() * 4)
                                as f64
                                / 1_048_576.0;
                            if fp.has_offloaded_experts {
                                let dram_cold = total_exp.saturating_sub(vram_hot);
                                let partial_layers = fp.partial_layer_count();
                                println!(
                                    "\x1b[38;2;0;225;255m[STRATA v2 PARTIAL-VRAM GRAPH READY] {}/{} experts in VRAM ({:.1}%), {} in Async Dual-GPU/Host Overlap ({}/{} partial layers, placement={}, {:.1} MB dense + LM head pinned, codec={}, kv={:?}, DP4A={}) on {}\x1b[0m",
                                    vram_hot,
                                    total_exp,
                                    (vram_hot as f64 / total_exp.max(1) as f64) * 100.0,
                                    dram_cold,
                                    partial_layers,
                                    cfg.n_layers,
                                    placement_mode,
                                    pinned_mb,
                                    h.codec_display_name(),
                                    fp.cfg.kv_cache_mode,
                                    g_pipe.device.supports_integer_dot_product,
                                    g_pipe.device.device_name
                                );
                            } else {
                                println!(
                                    "\x1b[38;2;0;225;255m[FULL-MODEL GPU GRAPH READY] 100% VRAM Single-Submit Pipeline active ({:.1} MB dense + LM head pinned, codec={}, kv={:?}, prerecord={}, DP4A={}) on {}\x1b[0m",
                                    pinned_mb,
                                    h.codec_display_name(),
                                    fp.cfg.kv_cache_mode,
                                    if fp.is_prerecord_enabled() { "ON" } else { "OFF" },
                                    g_pipe.device.supports_integer_dot_product,
                                    g_pipe.device.device_name
                                );
                            }
                            Some(Arc::new(fp))
                        }
                        Err(e) => {
                            eprintln!("\x1b[33m[WARN] Full-model GPU pipeline creation failed ({}), using hybrid path\x1b[0m", e);
                            None
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let igpu_offload_disabled = std::env::var("VERSORC_DISABLE_IGPU_OFFLOAD")
            .is_ok_and(|v| !v.is_empty() && v != "0");
        let igpu_cold_moe = if let (Some(ref fp), Some(ref i_pipe), Some(ref store)) =
            (&full_model_pipeline, &igpu_pipeline, &tier_store)
        {
            if fp.has_offloaded_experts
                && !igpu_offload_disabled
                && i_pipe.device.physical_device != fp.device.physical_device
            {
                let mut cold_experts: Vec<(usize, usize)> = Vec::new();
                for l in cfg.n_dense_layers..cfg.n_layers {
                    for e in 0..cfg.n_experts {
                        let id = crate::tiering::BlockId::new(
                            l as u16,
                            e as u16,
                            crate::tiering::BlockKind::RoutedExpert,
                        );
                        if store.get_vram_slot_info(&id).is_none() {
                            cold_experts.push((l, e));
                        }
                    }
                }
                let cold_sample = cold_experts
                    .last()
                    .and_then(|&(l, e)| vrc.moe_expert_entry(l, e));
                if let Some(sample) = cold_sample {
                    let cold_bytes_per_exp =
                        (sample.gate_bytes + sample.up_bytes + sample.down_bytes) as usize;
                    fp.set_cold_expert_bytes(cold_bytes_per_exp as u64);
                    let cold_slot_size = cold_bytes_per_exp.div_ceil(256) * 256;
                    // Release clean file page-cache pages for VRAM-pinned experts before sizing UMA + GTT.
                    #[cfg(target_os = "linux")]
                    for l in cfg.n_dense_layers..cfg.n_layers {
                        for e in 0..cfg.n_experts {
                            let id = crate::tiering::BlockId::new(
                                l as u16,
                                e as u16,
                                crate::tiering::BlockKind::RoutedExpert,
                            );
                            if store.get_vram_slot_info(&id).is_some() {
                                if let Some(en) = vrc.moe_expert_entry(l, e) {
                                    vrc.release_cached_range(
                                        en.cold_payload_offset,
                                        en.cold_payload_bytes as u64,
                                    );
                                }
                            }
                        }
                    }

                    // Primary DEVICE_LOCAL UMA heap (respecting single-SSBO 4 GiB limit)
                    let max_ssbo_uma: usize = 3_880 * 1024 * 1024;
                    let igpu_budget =
                        ((i_pipe.device.heap_budget_bytes as f64 * 0.80) as usize).min(max_ssbo_uma);
                    let uma_cap_override = std::env::var("VERSORC_MAX_UMA_SLOTS")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok());
                    let matching_cold_count = cold_experts
                        .iter()
                        .filter(|&&(l, e)| {
                            vrc.moe_expert_entry(l, e)
                                .is_some_and(|en| en.format_type == sample.format_type)
                        })
                        .count();
                    let staging_reserve = cfg.top_k.clamp(1, 16).max(16);
                    let uma_budget_slots = (igpu_budget / cold_slot_size.max(1024))
                        .saturating_sub(staging_reserve);
                    let mut max_uma_slots = matching_cold_count.min(uma_budget_slots);
                    if let Some(cap) = uma_cap_override {
                        max_uma_slots = max_uma_slots.min(cap);
                    }

                    // Secondary zero-copy GTT arena (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`)
                    // captures remaining cold experts on iGPU HW DP4A with ZERO per-token memcpy!
                    let disable_gtt_ext = std::env::var("VERSORC_DISABLE_IGPU_GTT_EXT")
                        .is_ok_and(|v| !v.is_empty() && v != "0");
                    let max_ext_slots = if !disable_gtt_ext
                        && uma_cap_override.is_none()
                        && matching_cold_count > max_uma_slots
                    {
                        let remaining = matching_cold_count - max_uma_slots;
                        let gtt_heap_budget =
                            (i_pipe.device.host_visible_gtt_heap_bytes() as f64 * 0.85) as usize;
                        let mem_avail_bytes: usize = std::fs::read_to_string("/proc/meminfo")
                            .ok()
                            .and_then(|s| {
                                s.lines()
                                    .find(|ln| ln.starts_with("MemAvailable:"))
                                    .and_then(|ln| ln.split_whitespace().nth(1))
                                    .and_then(|kb| kb.parse::<usize>().ok())
                                    .map(|kb| kb * 1024)
                            })
                            .unwrap_or(0);
                        let primary_alloc_bytes =
                            (max_uma_slots + staging_reserve) * cold_slot_size;
                        let os_floor = 1800 * 1024 * 1024 + vrc.token_embd_bytes().len();
                        let ram_headroom =
                            mem_avail_bytes.saturating_sub(os_floor + primary_alloc_bytes);
                        let ext_budget = gtt_heap_budget.min(ram_headroom).min(max_ssbo_uma);
                        if ext_budget >= 64 * 1024 * 1024 {
                            remaining.min(ext_budget / cold_slot_size.max(1024))
                        } else {
                            0
                        }
                    } else {
                        0
                    };

                    if max_uma_slots > 0 {
                        let uma_cfg = crate::tiering::IgpuUmaColdMoeConfig {
                            n_layers: cfg.n_layers,
                            n_experts: cfg.n_experts,
                            d_model: cfg.d_model,
                            n_ff_exp: cfg.d_ff_exp,
                            top_k: cfg.top_k,
                            quant_type: sample.format_type,
                            is_clifford3: crate::core::vrc::is_clifford_format(sample.format_type),
                            versor_seed: vrc.global_tensors.resolved_versor_seed(),
                            gate_u32_len: sample.gate_bytes / 4,
                            up_u32_len: sample.up_bytes / 4,
                            slot_size_bytes: cold_slot_size,
                            max_slots: max_uma_slots,
                            max_ext_slots,
                            use_gtt_primary: false,
                        };
                        match crate::tiering::IgpuUmaColdMoePipeline::create(
                            Arc::clone(&i_pipe.device),
                            uma_cfg,
                        ) {
                            Ok(pipe) => {
                                // Install whole layers cleanly inside primary UMA or secondary GTT
                                // so every layer executes in ONE Vulkan submit with zero arena splits.
                                let total_cap = max_uma_slots + max_ext_slots;
                                let mut installed = 0usize;
                                for l in cfg.n_dense_layers..cfg.n_layers {
                                    if installed >= total_cap {
                                        break;
                                    }
                                    let layer_cold: Vec<usize> = cold_experts
                                        .iter()
                                        .filter_map(|&(cl, ce)| {
                                            if cl == l
                                                && vrc.moe_expert_entry(cl, ce).is_some_and(|en| {
                                                    en.format_type == sample.format_type
                                                })
                                            {
                                                Some(ce)
                                            } else {
                                                None
                                            }
                                        })
                                        .collect();
                                    if layer_cold.is_empty() {
                                        continue;
                                    }
                                    let prefer_ext = layer_cold.len() > pipe.primary_free_slots()
                                        && layer_cold.len() <= pipe.ext_free_slots();
                                    for e in layer_cold {
                                        if installed >= total_cap {
                                            break;
                                        }
                                        if let (Some(en), Some(bytes)) = (
                                            vrc.moe_expert_entry(l, e),
                                            vrc.moe_expert_bytes(l, e),
                                        ) {
                                            if let Err(crc_err) = vrc.verify_expert_crc32(l, e) {
                                                return Err(format!(
                                                    "Corrupt VRC expert detected during iGPU upload: {}",
                                                    crc_err
                                                ));
                                            }
                                            let ok = if prefer_ext {
                                                pipe.install_expert_in_ext(l, e, bytes)
                                                    .unwrap_or(false)
                                            } else {
                                                pipe.install_expert(l, e, bytes).unwrap_or(false)
                                            };
                                            if ok {
                                                installed += 1;
                                                #[cfg(target_os = "linux")]
                                                vrc.release_cached_range(
                                                    en.cold_payload_offset,
                                                    en.cold_payload_bytes as u64,
                                                );
                                            }
                                        }
                                    }
                                }
                                let cold_codec_name = match sample.format_type {
                                    10 => "E8-DP4A (2.25 bpw)",
                                    9 => "Clifford4-DP4A (4.25 bpw)",
                                    7 => "Clifford3-G64 (3.25 bpw)",
                                    6 => "Clifford3 (4.00 bpw)",
                                    _ => "VrcAsym64 (4.50 bpw)",
                                };
                                let prim_res = pipe.resident_primary_experts();
                                let ext_res = pipe.resident_ext_experts();
                                if ext_res > 0 {
                                    println!(
                                        "\x1b[38;2;0;255;180m[STRATA v2 DUAL-GPU UMA+GTT READY] {}/{} cold experts zero-copy on {} ({} UMA + {} GTT, {:.1} MB, codec={}, DP4A={}) — Co-executing with {}\x1b[0m",
                                        installed,
                                        cold_experts.len(),
                                        i_pipe.device.device_name,
                                        prim_res,
                                        ext_res,
                                        (installed * cold_slot_size) as f64 / 1_048_576.0,
                                        cold_codec_name,
                                        i_pipe.device.supports_integer_dot_product,
                                        fp.device.device_name
                                    );
                                } else {
                                    println!(
                                        "\x1b[38;2;0;255;180m[STRATA v2 DUAL-GPU UMA READY] {}/{} cold experts pinned in {} UMA DDR5 ({:.1} MB, codec={}, DP4A={}) — Co-executing with {}\x1b[0m",
                                        installed,
                                        cold_experts.len(),
                                        i_pipe.device.device_name,
                                        (installed * cold_slot_size) as f64 / 1_048_576.0,
                                        cold_codec_name,
                                        i_pipe.device.supports_integer_dot_product,
                                        fp.device.device_name
                                    );
                                }
                                Some(Arc::new(pipe))
                            }
                            Err(e) => {
                                eprintln!(
                                    "\x1b[33m[WARN] iGPU UMA cold-expert pipeline init failed ({}), using host AVX2\x1b[0m",
                                    e
                                );
                                None
                            }
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // Mixed-Codec Overflow GTT Pipeline on the same iGPU:
        // When a mixed-strata container (e.g., Clifford4-DP4A hot layers + E8-DP4A cold layers)
        // overflows hot-codec experts under long context (e.g., 64K KV cache), host those
        // overflow experts in a zero-copy GTT arena on the iGPU with their native DP4A shaders
        // instead of falling back to CPU AVX2 or tripping mmap major page faults.
        let igpu_cold_moe_alt = if let (Some(ref fp), Some(ref i_pipe), Some(ref store), Some(ref prim_igpu)) =
            (&full_model_pipeline, &igpu_pipeline, &tier_store, &igpu_cold_moe)
        {
            if fp.has_offloaded_experts
                && !igpu_offload_disabled
                && i_pipe.device.physical_device != fp.device.physical_device
            {
                let prim_fmt = prim_igpu.cfg.quant_type;
                let mut alt_cold: Vec<(usize, usize)> = Vec::new();
                for l in cfg.n_dense_layers..cfg.n_layers {
                    for e in 0..cfg.n_experts {
                        let id = crate::tiering::BlockId::new(
                            l as u16,
                            e as u16,
                            crate::tiering::BlockKind::RoutedExpert,
                        );
                        if store.get_vram_slot_info(&id).is_none()
                            && !prim_igpu.is_resident(l, e)
                            && vrc
                                .moe_expert_entry(l, e)
                                .is_some_and(|en| en.format_type != prim_fmt)
                        {
                            alt_cold.push((l, e));
                        }
                    }
                }
                if let Some(alt_sample) = alt_cold
                    .first()
                    .and_then(|&(l, e)| vrc.moe_expert_entry(l, e))
                {
                    let alt_fmt = alt_sample.format_type;
                    let alt_matching: Vec<(usize, usize)> = alt_cold
                        .into_iter()
                        .filter(|&(l, e)| {
                            vrc.moe_expert_entry(l, e)
                                .is_some_and(|en| en.format_type == alt_fmt)
                        })
                        .collect();
                    let alt_bytes_per_exp =
                        (alt_sample.gate_bytes + alt_sample.up_bytes + alt_sample.down_bytes)
                            as usize;
                    let alt_slot_size = alt_bytes_per_exp.div_ceil(256) * 256;
                    let max_ssbo_alt: usize = 3_880 * 1024 * 1024;
                    let gtt_heap_budget =
                        (i_pipe.device.host_visible_gtt_heap_bytes() as f64 * 0.85) as usize;
                    let mem_avail_bytes: usize = std::fs::read_to_string("/proc/meminfo")
                        .ok()
                        .and_then(|s| {
                            s.lines()
                                .find(|ln| ln.starts_with("MemAvailable:"))
                                .and_then(|ln| ln.split_whitespace().nth(1))
                                .and_then(|kb| kb.parse::<usize>().ok())
                                .map(|kb| kb * 1024)
                        })
                        .unwrap_or(0);
                    let os_floor = 1800 * 1024 * 1024 + vrc.token_embd_bytes().len();
                    let ram_headroom = mem_avail_bytes.saturating_sub(os_floor);
                    let alt_budget = gtt_heap_budget.min(ram_headroom).min(max_ssbo_alt);
                    let staging_reserve = cfg.top_k.clamp(1, 8);
                    let max_alt_slots = if alt_budget >= (staging_reserve + 1) * alt_slot_size {
                        alt_matching
                            .len()
                            .min((alt_budget / alt_slot_size).saturating_sub(staging_reserve))
                    } else {
                        0
                    };
                    if max_alt_slots > 0 {
                        let alt_cfg = crate::tiering::IgpuUmaColdMoeConfig {
                            n_layers: cfg.n_layers,
                            n_experts: cfg.n_experts,
                            d_model: cfg.d_model,
                            n_ff_exp: cfg.d_ff_exp,
                            top_k: cfg.top_k,
                            quant_type: alt_fmt,
                            is_clifford3: crate::core::vrc::is_clifford_format(alt_fmt),
                            versor_seed: vrc.global_tensors.resolved_versor_seed(),
                            gate_u32_len: alt_sample.gate_bytes / 4,
                            up_u32_len: alt_sample.up_bytes / 4,
                            slot_size_bytes: alt_slot_size,
                            max_slots: max_alt_slots,
                            max_ext_slots: 0,
                            use_gtt_primary: true,
                        };
                        match crate::tiering::IgpuUmaColdMoePipeline::create(
                            Arc::clone(&i_pipe.device),
                            alt_cfg,
                        ) {
                            Ok(alt_pipe) => {
                                let mut installed_alt = 0usize;
                                for &(l, e) in alt_matching.iter().take(max_alt_slots) {
                                    if let (Some(en), Some(bytes)) =
                                        (vrc.moe_expert_entry(l, e), vrc.moe_expert_bytes(l, e))
                                    {
                                        if let Err(crc_err) = vrc.verify_expert_crc32(l, e) {
                                            return Err(format!(
                                                "Corrupt VRC expert detected during iGPU mixed-codec upload: {}",
                                                crc_err
                                            ));
                                        }
                                        if alt_pipe.install_expert(l, e, bytes).unwrap_or(false) {
                                            installed_alt += 1;
                                            #[cfg(target_os = "linux")]
                                            vrc.release_cached_range(
                                                en.cold_payload_offset,
                                                en.cold_payload_bytes as u64,
                                            );
                                        }
                                    }
                                }
                                let alt_codec_name = match alt_fmt {
                                    10 => "E8-DP4A (2.25 bpw)",
                                    9 => "Clifford4-DP4A (4.25 bpw)",
                                    7 => "Clifford3-G64 (3.25 bpw)",
                                    6 => "Clifford3 (4.00 bpw)",
                                    _ => "VrcAsym64 (4.50 bpw)",
                                };
                                println!(
                                    "\x1b[38;2;0;230;200m[STRATA v2 DUAL-GPU MIXED-CODEC GTT READY] {}/{} overflow experts zero-copy on {} ({:.1} MB, codec={}, DP4A={}) — Eliminating CPU AVX2 fallback\x1b[0m",
                                    installed_alt,
                                    alt_matching.len(),
                                    i_pipe.device.device_name,
                                    (installed_alt * alt_slot_size) as f64 / 1_048_576.0,
                                    alt_codec_name,
                                    i_pipe.device.supports_integer_dot_product,
                                );
                                Some(Arc::new(alt_pipe))
                            }
                            Err(e) => {
                                eprintln!(
                                    "\x1b[33m[WARN] iGPU mixed-codec GTT pipeline init failed ({}), falling back to Tier-2 DDR5\x1b[0m",
                                    e
                                );
                                None
                            }
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // Tier-2 Pinned Host DDR5 Expert Pool:
        // Captures cold experts that overflow Tier-1 iGPU UMA heap caps (e.g. RADV ~3.5 GB cap)
        // in fast anonymous Host DDR5 RAM while enforcing a strict 1.8 GiB OS headroom floor,
        // so overflow experts stream directly into the iGPU HW DP4A staging ring instead of SSD/CPU.
        let mut ram_tier2_experts: Vec<Option<Vec<u8>>> = Vec::new();
        let mut ram_tier2_count = 0usize;
        let mut ram_tier2_bytes = 0usize;
        if let Some(ref fp) = full_model_pipeline {
            if fp.has_offloaded_experts {
                let ram_cap_override = std::env::var("VERSORC_MAX_RAM_EXPERTS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok());
                let disable_tier2 = ram_cap_override == Some(0);
                if !disable_tier2 {
                    // Release clean file page-cache pages for VRAM/UMA experts before probing MemAvailable.
                    #[cfg(target_os = "linux")]
                    {
                        for l in cfg.n_dense_layers..cfg.n_layers {
                            for e in 0..cfg.n_experts {
                                let id = crate::tiering::BlockId::new(
                                    l as u16,
                                    e as u16,
                                    crate::tiering::BlockKind::RoutedExpert,
                                );
                                let in_vram = tier_store
                                    .as_ref()
                                    .is_some_and(|s| s.get_vram_slot_info(&id).is_some());
                                let in_uma = igpu_cold_moe
                                    .as_ref()
                                    .is_some_and(|ig| ig.is_resident(l, e))
                                    || igpu_cold_moe_alt
                                        .as_ref()
                                        .is_some_and(|ig| ig.is_resident(l, e));
                                if in_vram || in_uma {
                                    if let Some(en) = vrc.moe_expert_entry(l, e) {
                                        vrc.release_cached_range(
                                            en.cold_payload_offset,
                                            en.cold_payload_bytes as u64,
                                        );
                                    }
                                }
                            }
                        }
                    }

                    let mut overflow_list: Vec<(usize, usize)> = Vec::new();
                    for l in cfg.n_dense_layers..cfg.n_layers {
                        for e in 0..cfg.n_experts {
                            let id = crate::tiering::BlockId::new(
                                l as u16,
                                e as u16,
                                crate::tiering::BlockKind::RoutedExpert,
                            );
                            let in_vram = tier_store
                                .as_ref()
                                .is_some_and(|s| s.get_vram_slot_info(&id).is_some());
                            let in_uma = igpu_cold_moe
                                .as_ref()
                                .is_some_and(|ig| ig.is_resident(l, e))
                                || igpu_cold_moe_alt
                                    .as_ref()
                                    .is_some_and(|ig| ig.is_resident(l, e));
                            if !in_vram && !in_uma {
                                overflow_list.push((l, e));
                            }
                        }
                    }

                    if !overflow_list.is_empty() {
                        let mem_avail_bytes: usize = std::fs::read_to_string("/proc/meminfo")
                            .ok()
                            .and_then(|s| {
                                s.lines()
                                    .find(|ln| ln.starts_with("MemAvailable:"))
                                    .and_then(|ln| ln.split_whitespace().nth(1))
                                    .and_then(|kb| kb.parse::<usize>().ok())
                                    .map(|kb| kb * 1024)
                            })
                            .unwrap_or(0);
                        // Keep a strict 1.8 GiB OS/token_embd safety margin.
                        let os_floor = 1800 * 1024 * 1024 + vrc.token_embd_bytes().len();
                        let tier2_budget = mem_avail_bytes.saturating_sub(os_floor);
                        let max_ram_slots = ram_cap_override.unwrap_or(overflow_list.len());
                        if tier2_budget > 64 * 1024 * 1024 && max_ram_slots > 0 {
                            ram_tier2_experts = vec![None; cfg.n_layers * cfg.n_experts];
                            for &(l, e) in &overflow_list {
                                if ram_tier2_count >= max_ram_slots {
                                    break;
                                }
                                if let (Some(en), Some(slice)) =
                                    (vrc.moe_expert_entry(l, e), vrc.moe_expert_bytes(l, e))
                                {
                                    if ram_tier2_bytes + slice.len() > tier2_budget {
                                        break;
                                    }
                                    ram_tier2_experts[l * cfg.n_experts + e] = Some(slice.to_vec());
                                    ram_tier2_bytes += slice.len();
                                    ram_tier2_count += 1;
                                    #[cfg(target_os = "linux")]
                                    vrc.release_cached_range(
                                        en.cold_payload_offset,
                                        en.cold_payload_bytes as u64,
                                    );
                                }
                            }
                            if ram_tier2_count > 0 {
                                println!(
                                    "\x1b[38;2;100;210;255m[STRATA v2 TIER-2 HOST DDR5 READY] {}/{} overflow experts pinned in Host DDR5 RAM ({:.1} MB) -> iGPU DP4A staging ring\x1b[0m",
                                    ram_tier2_count,
                                    overflow_list.len(),
                                    ram_tier2_bytes as f64 / 1_048_576.0
                                );
                            }
                        }
                    }
                }
            }
        }

        // WS-3 Tier-3 NVMe `io_uring` Cold-Expert Streaming Backend:
        // Activated automatically whenever cold experts overflow Tier-1 iGPU UMA + Tier-2 Host DDR5
        // (or explicitly via `VERSORC_FORCE_NVME_TIER3=1`), reading 4096B-aligned `.vrc v6`
        // payloads via async `io_uring` batch reads directly into the iGPU staging ring (0 mmap majflt).
        #[cfg(target_os = "linux")]
        let nvme_tier3_reader: Option<Arc<crate::tiering::IoUringNvmeDirectReader>> =
            if let Some(ref fp) = full_model_pipeline {
                let total_exp = (cfg.n_layers - cfg.n_dense_layers) * cfg.n_experts;
                let vram_hot = tier_store
                    .as_ref()
                    .map(|s| s.vram_hot_blocks())
                    .unwrap_or(0);
                let expected_cold = total_exp.saturating_sub(vram_hot);
                let uma_resident = igpu_cold_moe
                    .as_ref()
                    .map(|i| i.resident_experts())
                    .unwrap_or(0)
                    + igpu_cold_moe_alt
                        .as_ref()
                        .map(|i| i.resident_experts())
                        .unwrap_or(0);
                let nvme_overflow = expected_cold.saturating_sub(uma_resident + ram_tier2_count);
                let force_nvme = std::env::var("VERSORC_FORCE_NVME_TIER3")
                    .is_ok_and(|v| !v.is_empty() && v != "0");
                let disable_nvme = std::env::var("VERSORC_DISABLE_NVME_TIER3")
                    .is_ok_and(|v| !v.is_empty() && v != "0");
                if fp.has_offloaded_experts && !disable_nvme && (nvme_overflow > 0 || force_nvme) {
                    match crate::tiering::IoUringNvmeDirectReader::open(vrc_path, 64) {
                        Ok(reader) => {
                            println!(
                                "\x1b[38;2;255;190;0m[STRATA v2 TIER-3 NVME IO_URING READY] {} experts overflow UMA+DDR5 -> async Linux io_uring batch reader active (0 mmap majflt) on {}\x1b[0m",
                                nvme_overflow, vrc_path
                            );
                            Some(Arc::new(reader))
                        }
                        Err(e) => {
                            eprintln!(
                                "\x1b[33m[WARN] Tier-3 NVMe io_uring init failed ({}), using mmap host fallback\x1b[0m",
                                e
                            );
                            None
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            };

        // WS-1A Zero-majflt & Low-RSS Memory Hygiene:
        // 1. Pin `token_embd.weight` in anonymous heap RAM (`token_embd_ram`) when GPU graph is active
        //    so steady-state decode NEVER faults a file-backed `.vrc` page on rare token IDs.
        // 2. Skip allocating the unused 1+ GB CPU FP32 `k_cache`/`v_cache` when the GPU graph owns
        //    its own VRAM FP16 KV cache (lazily allocated only if the CPU path ever runs).
        // 3. Drop file-backed page-cache pressure for weight payloads already resident in dGPU VRAM
        //    and iGPU UMA via interior page-aligned `MADV_DONTNEED`, preserving all headers/tables.
        let token_embd_ram = if full_model_pipeline.is_some() {
            vrc.token_embd_bytes().to_vec()
        } else {
            Vec::new()
        };

        #[cfg(target_os = "linux")]
        if let Some(ref fp) = full_model_pipeline {
            let expected_cold = ((cfg.n_layers - cfg.n_dense_layers) * cfg.n_experts)
                .saturating_sub(
                    tier_store
                        .as_ref()
                        .map(|s| s.vram_hot_blocks())
                        .unwrap_or(0),
                );
            let total_uma_resident = igpu_cold_moe
                .as_ref()
                .map(|i| i.resident_experts())
                .unwrap_or(0)
                + igpu_cold_moe_alt
                    .as_ref()
                    .map(|i| i.resident_experts())
                    .unwrap_or(0);
            let all_cold_in_uma = !fp.has_offloaded_experts || total_uma_resident >= expected_cold;
            if all_cold_in_uma || ram_tier2_count > 0 || nvme_tier3_reader.is_some() {
                vrc.release_cached_range(
                    vrc.global_tensors.token_embd_offset,
                    vrc.global_tensors.token_embd_bytes,
                );
                vrc.release_cached_range(
                    vrc.global_tensors.output_weight_offset,
                    vrc.global_tensors.output_weight_bytes,
                );
                for l in cfg.n_dense_layers..cfg.n_layers {
                    for e in 0..cfg.n_experts {
                        if let Some(entry) = vrc.moe_expert_entry(l, e) {
                            vrc.release_cached_range(
                                entry.cold_payload_offset,
                                entry.cold_payload_bytes as u64,
                            );
                        }
                    }
                }
            }
            if !token_embd_ram.is_empty() {
                unsafe {
                    let _ = libc::madvise(
                        token_embd_ram.as_ptr() as *mut libc::c_void,
                        token_embd_ram.len(),
                        libc::MADV_WILLNEED,
                    );
                }
                let mut touch = 0u8;
                for pg in token_embd_ram.chunks(4096) {
                    touch = touch.wrapping_add(pg[0]);
                }
                std::hint::black_box(touch);
            }
        }

        let (k_cache, v_cache) = if full_model_pipeline.is_some() {
            (Vec::new(), Vec::new())
        } else {
            let kc = vec![vec![0.0f32; max_ctx * kv_dim]; cfg.n_layers];
            let vc = kc.clone();
            (kc, vc)
        };

        let buf_trace_ids = vec![0u32; cfg.n_layers * cfg.top_k];
        let versor_seed = vrc.global_tensors.resolved_versor_seed();
        let is_clifford3 = is_clifford3_container;
        let versor_d = build_versor_if_clifford3(is_clifford3, cfg.d_model, versor_seed);
        let versor_attn_ctx =
            build_versor_if_clifford3(is_clifford3, cfg.n_heads * cfg.head_dim, versor_seed);
        let versor_ff_exp = build_versor_if_clifford3(is_clifford3, cfg.d_ff_exp, versor_seed);
        let versor_ff_dense = build_versor_if_clifford3(is_clifford3, cfg.d_ff_dense, versor_seed);
        let versor_ff_shexp = build_versor_if_clifford3(
            is_clifford3,
            cfg.d_ff_exp * cfg.n_shared.max(1),
            versor_seed,
        );

        let init_d_model = cfg.d_model;
        let init_d_ff_exp = cfg.d_ff_exp;
        let init_top_k = cfg.top_k;
        let n_experts_init = cfg.n_experts;

        Ok(Self {
            logits: vec![0.0f32; cfg.vocab],
            reader,
            vrc_model: None,
            vrc_autonomous: Some(vrc),
            cfg,
            tokenizer,
            placement,
            k_cache,
            v_cache,
            max_ctx,
            expert_trace: Vec::new(),
            prefetch: false,
            pool_hits: 0,
            pool_fetches: 0,
            prev_routing: vec![Vec::new(); n_layers],
            draft_pred: vec![Vec::new(); n_layers],
            recall_hits: vec![0; n_layers],
            recall_total: vec![0; n_layers],
            prefetch_calls: 0,
            dispatcher: None,
            tier_governor: Some(tier_governor),
            tier_transitions: 0,
            tier_store,
            gpu_pipeline,
            igpu_pipeline,
            fused_moe_pipeline,
            full_model_pipeline,
            igpu_cold_moe,
            igpu_cold_moe_alt,
            ram_tier2_experts,
            ram_tier2_count,
            ram_tier2_bytes,
            #[cfg(target_os = "linux")]
            nvme_tier3_reader,
            #[cfg(target_os = "linux")]
            nvme_tier3_scratch: parking_lot::Mutex::new(Vec::new()),
            nvme_tier3_reads: std::sync::atomic::AtomicU64::new(0),
            nvme_tier3_bytes: std::sync::atomic::AtomicU64::new(0),
            gpu_budget: gpu_probe,
            recent_tokens: Vec::new(),
            kv_tokens: Vec::new(),
            expert_scratch: vec![0u8; 8 * 1024 * 1024],
            q_norms,
            k_norms,
            buf_x,
            buf_normed,
            buf_q,
            buf_k,
            buf_v,
            buf_ctx,
            buf_proj,
            buf_ffn,
            buf_y_shared,
            buf_y_moe,
            buf_trace_ids,
            buf_scores: vec![0.0f32; max_ctx.max(1)],
            buf_vram_out: vec![0.0f32; init_d_model],
            buf_exp_out: vec![0.0f32; init_d_model],
            buf_gate: vec![0.0f32; init_d_ff_exp.max(1)],
            buf_up: vec![0.0f32; init_d_ff_exp.max(1)],
            buf_act: vec![0.0f32; init_d_ff_exp.max(1)],
            buf_vram_sel: Vec::with_capacity(init_top_k),
            buf_dram_sel: Vec::with_capacity(init_top_k),
            buf_chunk_embds: vec![0.0f32; crate::tiering::vram_full_model::MAX_PREFILL_BATCH * init_d_model],
            kv_prefix_pool: Vec::with_capacity(MAX_KV_PREFIX_SLOTS),
            kv_prefix_pool_bytes: 0,
            kv_slot_tick: 0,
            kv_slot_restore_hits: 0,
            is_clifford3,
            layer_quant_type: detected_quant_type,
            versor_seed,
            versor_d,
            versor_attn_ctx,
            versor_ff_exp,
            versor_ff_dense,
            versor_ff_shexp,
            zipf_expert_freq: vec![0u32; n_layers * n_experts_init],
            zipf_tokens_seen: 0,
            zipf_next_rebalance: 64,
            zipf_swaps_total: 0,
            zipf_rebalance_cycles: 0,
            zipf_swap_total_ns: 0,
            zipf_thrash_evictions: 0,
            zipf_ever_promoted: std::collections::HashSet::new(),
            zipf_promoted_at: vec![0usize; n_layers * n_experts_init],
            zipf_mmap_fallbacks: 0,
            token_embd_ram,
            kv_prefix_evictions: 0,
        })
    }

    pub fn open_with_vrc_and_strata_budgets(
        path: &str,
        vrc_path: Option<&str>,
        max_ctx: usize,
        with_placement: bool,
        shard_map: Option<ExpertShardMap>,
        explicit_dram_budget: Option<usize>,
        explicit_zram_budget: Option<usize>,
    ) -> Result<Self, String> {
        let reader = Arc::new(GgufMmapTensorReader::open(path).map_err(|e| e.to_string())?);
        let cfg = DeepSeekConfig::from_reader(&reader)?;
        let tokenizer = VersorCTokenizer::from_gguf_reader(&reader)
            .ok_or_else(|| "tokenizer vocabulary missing from GGUF".to_string())?;

        let vrc_model = if let Some(vp) = vrc_path {
            let vrc = crate::core::vrc::VrcMmapModel::open(vp)
                .map_err(|e| format!("Failed to open .vrc model container '{}': {}", vp, e))?;
            if !vrc.is_moe() {
                return Err(format!(
                    "Container '{}' is not a .vrc v5 MoE container (missing VRC_FLAG_MOE)",
                    vp
                ));
            }
            if vrc.total_layers() != cfg.n_layers {
                return Err(format!(
                    "Layer count mismatch: .vrc container has {} layers, GGUF has {}",
                    vrc.total_layers(),
                    cfg.n_layers
                ));
            }
            Some(Arc::new(vrc))
        } else {
            None
        };

        let kv_dim = cfg.kv_dim();
        let k_cache = vec![vec![0.0f32; max_ctx * kv_dim]; cfg.n_layers];
        let v_cache = k_cache.clone();

        let placement = if with_placement {
            let mut m = PlacementEngine::new(PlacementConfig::default());
            for l in cfg.n_dense_layers..cfg.n_layers {
                let per = if let Some(ref vrc) = vrc_model {
                    vrc.moe_expert_entry(l, 0)
                        .map(|e| e.cold_payload_bytes as usize)
                        .unwrap_or(4_866_048)
                } else {
                    Self::expert_bytes(&reader, l)?
                };
                for e in 0..cfg.n_experts {
                    m.register(ExpertKey::new(l, e), per);
                }
            }
            Some(m)
        } else {
            None
        };

        let shape = MoeShape {
            n_layers: cfg.n_layers,
            d_model: cfg.d_model,
            n_experts: cfg.n_experts,
            top_k: cfg.top_k,
            d_ff_expert: cfg.d_ff_exp,
            has_shared_expert: cfg.n_shared > 0,
        };

        let dispatcher =
            shard_map.map(|map| ParallelDistributedMoEDispatcher::new(reader.clone(), shape, map));

        let d = cfg.d_model;
        let buf_x = vec![0.0f32; d];
        let buf_normed = vec![0.0f32; d];
        let buf_q = vec![0.0f32; d];
        let buf_k = vec![0.0f32; kv_dim];
        let buf_v = vec![0.0f32; kv_dim];
        let buf_ctx = vec![0.0f32; d];
        let buf_proj = vec![0.0f32; d];
        let buf_ffn = vec![0.0f32; d];
        let buf_y_shared = vec![0.0f32; d];
        let buf_y_moe = vec![0.0f32; d];

        let cfg_n_layers = cfg.n_layers;

        let gpu_probe = crate::tiering::probe_discrete_gpu_vram(0.75).ok();
        let pinned_shexp_bytes = if cfg.n_shared > 0 {
            (cfg.n_layers as u64) * 11_200_000
        } else {
            0
        };
        let tier_budgets =
            crate::tiering::DeviceTierBudgets::from_physical_telemetry(0.75, pinned_shexp_bytes);
        let half_life_ticks = ((cfg.n_layers as u64) * 32).max(512);
        let mut tier_governor =
            crate::tiering::ThermalCoolingGovernor::new(tier_budgets, half_life_ticks, 2);

        let mut q_norms = Vec::with_capacity(cfg.n_layers);
        let mut k_norms = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let q_name = format!("blk.{}.attn_q_norm.weight", l);
            let qn = reader.tensors.get(&q_name).and_then(|t_info| {
                let raw = reader.get_tensor_data(&q_name)?;
                let mut w = vec![0.0f32; cfg.d_model];
                dequantize_tensor_chunk_into(t_info.tensor_type, raw, cfg.d_model, &mut w).ok()?;
                Some(w)
            });
            let k_name = format!("blk.{}.attn_k_norm.weight", l);
            let kn = reader.tensors.get(&k_name).and_then(|t_info| {
                let raw = reader.get_tensor_data(&k_name)?;
                let mut w = vec![0.0f32; kv_dim];
                dequantize_tensor_chunk_into(t_info.tensor_type, raw, kv_dim, &mut w).ok()?;
                Some(w)
            });
            q_norms.push(qn);
            k_norms.push(kn);
        }

        for l in 0..cfg.n_layers {
            let exp_bytes = if let Some(ref vrc) = vrc_model {
                vrc.moe_expert_entry(l, 0)
                    .map(|e| e.cold_payload_bytes as u64)
                    .unwrap_or(4_866_048)
            } else {
                Self::expert_bytes(&reader, l).unwrap_or(6_312_728) as u64
            };
            for e in 0..cfg.n_experts {
                let id = crate::tiering::BlockId::new(
                    l as u16,
                    e as u16,
                    crate::tiering::BlockKind::RoutedExpert,
                );
                tier_governor.register_block(id, exp_bytes, crate::tiering::MemoryTier::DramWarm);
            }
            if cfg.n_shared > 0 {
                let s_id = crate::tiering::BlockId::new(
                    l as u16,
                    0,
                    crate::tiering::BlockKind::SharedExpert,
                );
                let s_bytes = if let Some(ref vrc) = vrc_model {
                    vrc.moe_shexp_bytes(l)
                        .map(|b| b.len() as u64)
                        .unwrap_or(9_732_096)
                } else {
                    reader
                        .tensors
                        .get(&format!("blk.{}.ffn_gate_shexp.weight", l))
                        .map(|t| t.size_bytes as u64 * 3)
                        .unwrap_or(11_200_000)
                };
                tier_governor.register_block(s_id, s_bytes, crate::tiering::MemoryTier::VramHot);
            }
        }

        let dram_cap = explicit_dram_budget
            .unwrap_or_else(|| (tier_budgets.dram_budget_bytes as usize).max(64 * 1024 * 1024));
        let zram_cap = explicit_zram_budget
            .unwrap_or_else(|| (tier_budgets.zram_budget_bytes as usize).max(64 * 1024 * 1024));

        let backing_reader = if let Some(ref vrc) = vrc_model {
            Arc::new(unsafe {
                crate::tiering::GgufDirectBackingReader::from_raw_mmap(
                    vrc.raw_mmap_ptr(),
                    vrc.raw_mmap_len(),
                )
            })
        } else {
            Arc::new(unsafe {
                crate::tiering::GgufDirectBackingReader::from_raw_mmap(
                    reader.raw_mmap_ptr(),
                    reader.raw_mmap_len(),
                )
            })
        };

        let slot_size = if let Some(ref vrc) = vrc_model {
            vrc.moe_expert_entry(cfg.n_dense_layers, 0)
                .map(|e| e.cold_payload_bytes as usize)
                .unwrap_or(4_866_048)
        } else {
            Self::expert_bytes(&reader, cfg.n_dense_layers).unwrap_or(6_312_728)
        };

        type VulkanMoEPipelineBundle = (
            Option<Arc<crate::tiering::VramHotExpertArena>>,
            Option<Arc<crate::tiering::VulkanTriAttractorPipeline>>,
            Option<Arc<crate::tiering::VulkanTriAttractorPipeline>>,
            Option<Arc<crate::tiering::VramFusedMoePipeline>>,
        );
        let gpu_disabled = std::env::var("VERSORC_DISABLE_GPU")
            .is_ok_and(|v| !v.is_empty() && v != "0");
        let (vram_arena, gpu_pipeline, igpu_pipeline, fused_moe_pipeline): VulkanMoEPipelineBundle =
            if !gpu_disabled && vrc_model.is_some() && cfg.d_model % 64 == 0 && cfg.d_ff_exp % 64 == 0 {
                if let Ok(dual_ctx) = crate::tiering::DualGpuVulkanContext::init(0.75) {
                    let (arena, pipe, fused_pipe) = if let Some(ref dgpu) = dual_ctx.dgpu {
                        let budget = gpu_probe
                            .as_ref()
                            .map(|b| b.tier0_budget_bytes as usize)
                            .unwrap_or(512 * 1024 * 1024);
                        let total_model_experts =
                            (cfg.n_layers - cfg.n_dense_layers) * cfg.n_experts;
                        let safe_slots = (budget / slot_size.max(1024))
                            .min(total_model_experts)
                            .max(2);
                        let vram_cap = safe_slots * slot_size;
                        let arena = match crate::tiering::VramHotExpertArena::new(
                            Arc::clone(dgpu),
                            vram_cap,
                            slot_size,
                        ) {
                            Ok(arena) => {
                                println!("\x1b[38;2;0;225;255m[VRAM HARDWARE FAST-PATH] Pinned {:.1} MB VRAM arena ({} slots, {} B/slot) on {}\x1b[0m",
                                vram_cap as f64 / 1_048_576.0,
                                arena.total_slots,
                                slot_size,
                                dgpu.device_name
                            );
                                Some(Arc::new(arena))
                            }
                            Err(e) => {
                                eprintln!(
                                    "\x1b[33m[WARN] VRAM arena allocation failed: {}\x1b[0m",
                                    e
                                );
                                None
                            }
                        };

                        let pipe = match crate::tiering::VulkanTriAttractorPipeline::create(
                            Arc::clone(dgpu),
                        ) {
                            Ok(p) => {
                                println!("\x1b[38;2;0;225;255m[GPU COMPUTE READY] Vulkan compute pipeline active on {} (Wave {})\x1b[0m",
                                dgpu.device_name,
                                p.wave_size
                            );
                                Some(Arc::new(p))
                            }
                            Err(e) => {
                                eprintln!("\x1b[33m[WARN] Vulkan compute pipeline creation failed: {}\x1b[0m", e);
                                None
                            }
                        };

                        let fused = if let Some(ref a) = arena {
                            match crate::tiering::VramFusedMoePipeline::create(
                                Arc::clone(dgpu),
                                a.buffer,
                            ) {
                                Ok(p) => {
                                    println!("\x1b[38;2;0;225;255m[FUSED MOE READY] VRAM fused multi-expert pipeline active on {}\x1b[0m", dgpu.device_name);
                                    Some(Arc::new(p))
                                }
                                Err(e) => {
                                    eprintln!("\x1b[33m[WARN] Fused MoE pipeline creation failed: {}\x1b[0m", e);
                                    None
                                }
                            }
                        } else {
                            None
                        };

                        (arena, pipe, fused)
                    } else {
                        (None, None, None)
                    };

                    let i_pipe = if let Some(ref igpu) = dual_ctx.igpu {
                        match crate::tiering::VulkanTriAttractorPipeline::create(Arc::clone(igpu))
                        {
                            Ok(p) => Some(Arc::new(p)),
                            Err(_) => None,
                        }
                    } else {
                        None
                    };

                    (arena, pipe, i_pipe, fused_pipe)
                } else {
                    (None, None, None, None)
                }
            } else {
                (None, None, None, None)
            };

        let tier_store = crate::tiering::PhysicalTierStore::with_vram_and_backing(
            vram_arena,
            dram_cap,
            zram_cap,
            Some(backing_reader),
        )
        .ok()
        .map(Arc::new);

        if let Some(ref store) = tier_store {
            let vram_cap_slots = store.vram_total_slots();
            if let Some(ref vrc) = vrc_model {
                for l in cfg.n_dense_layers..cfg.n_layers {
                    for e in 0..cfg.n_experts {
                        if let (Some(entry), Some(slice)) =
                            (vrc.moe_expert_entry(l, e), vrc.moe_expert_bytes(l, e))
                        {
                            let id = crate::tiering::BlockId::new(
                                l as u16,
                                e as u16,
                                crate::tiering::BlockKind::RoutedExpert,
                            );
                            let off = entry.cold_payload_offset;
                            let len = slice.len();
                            let digest = crate::tiering::WeightDigest::of(&[slice]);

                            let desc = crate::tiering::BlockDescriptor {
                                id,
                                gate_bytes: entry.gate_bytes,
                                up_bytes: entry.up_bytes,
                                down_bytes: entry.down_bytes,
                                down_ggml_type: entry.format_type,
                                digest,
                            };
                            let target_tier = if store.vram_hot_blocks() < vram_cap_slots {
                                crate::tiering::MemoryTier::VramHot
                            } else {
                                crate::tiering::MemoryTier::DramWarm
                            };
                            let _ =
                                store.ingest_block_with_nvme_offset(desc, slice, target_tier, off);
                            tier_governor.register_block(id, len as u64, target_tier);
                        }
                    }
                }
            } else {
                for l in cfg.n_dense_layers..cfg.n_layers {
                    let g_name = format!("blk.{}.ffn_gate_exps.weight", l);
                    let u_name = format!("blk.{}.ffn_up_exps.weight", l);
                    let d_name = format!("blk.{}.ffn_down_exps.weight", l);

                    if let (Some(g), Some(u), Some(d)) = (
                        reader.tensors.get(&g_name),
                        reader.tensors.get(&u_name),
                        reader.tensors.get(&d_name),
                    ) {
                        let g_per = g.size_bytes / cfg.n_experts;
                        let u_per = u.size_bytes / cfg.n_experts;
                        let d_per = d.size_bytes / cfg.n_experts;

                        for e in 0..cfg.n_experts {
                            let id = crate::tiering::BlockId::new(
                                l as u16,
                                e as u16,
                                crate::tiering::BlockKind::RoutedExpert,
                            );
                            let g_off = reader.data_offset + g.offset + (e * g_per) as u64;
                            let u_off = reader.data_offset + u.offset + (e * u_per) as u64;
                            let d_off = reader.data_offset + d.offset + (e * d_per) as u64;

                            let desc = crate::tiering::BlockDescriptor {
                                id,
                                gate_bytes: g_per as u32,
                                up_bytes: u_per as u32,
                                down_bytes: d_per as u32,
                                down_ggml_type: d.tensor_type,
                                digest: crate::tiering::WeightDigest([0; 32]),
                            };
                            let extents = vec![
                                crate::tiering::NvmeExtent {
                                    offset: g_off,
                                    len: g_per,
                                },
                                crate::tiering::NvmeExtent {
                                    offset: u_off,
                                    len: u_per,
                                },
                                crate::tiering::NvmeExtent {
                                    offset: d_off,
                                    len: d_per,
                                },
                            ];

                            let _ = store.register_nvme_cold_block(desc, extents);
                        }
                    }
                }
            }
        }

        let mut max_exp_bytes = 0usize;
        for l in cfg.n_dense_layers..cfg.n_layers {
            let bytes = if let Some(ref vrc) = vrc_model {
                vrc.moe_expert_entry(l, 0)
                    .map(|e| e.cold_payload_bytes as usize)
                    .unwrap_or(4_866_048)
            } else {
                Self::expert_bytes(&reader, l).unwrap_or(6_312_728)
            };
            if bytes > max_exp_bytes {
                max_exp_bytes = bytes;
            }
        }
        if max_exp_bytes == 0 {
            max_exp_bytes = 8 * 1024 * 1024;
        }
        let expert_scratch = vec![0u8; max_exp_bytes + 4096];
        let buf_trace_ids = vec![0u32; cfg_n_layers * cfg.top_k];

        let total_routed_experts = (cfg.n_layers - cfg.n_dense_layers) * cfg.n_experts;
        let all_experts_in_vram = tier_store.as_ref().is_some_and(|s| {
            s.vram_hot_blocks() >= total_routed_experts && total_routed_experts > 0
        });
        let all_experts_resident = all_experts_in_vram
            || vrc_model
                .as_ref()
                .is_some_and(|v| v.raw_mmap_len() <= dram_cap);

        let is_clifford3 = vrc_model.as_ref().is_some_and(|v| {
            cfg.n_layers > cfg.n_dense_layers
                && v.moe_expert_entry(cfg.n_dense_layers, 0)
                    .is_some_and(|e| crate::core::vrc::is_clifford_format(e.format_type))
        });
        let detected_quant_type = vrc_model
            .as_ref()
            .and_then(|v| v.moe_expert_entry(cfg.n_dense_layers, 0))
            .map(|e| e.format_type)
            .unwrap_or(crate::core::VRC_EXPERT_FORMAT_ASYM64);
        let versor_seed = crate::core::vrc::VRC_CLIFFORD3_DEFAULT_SEED;
        let versor_d = build_versor_if_clifford3(is_clifford3, cfg.d_model, versor_seed);
        let versor_attn_ctx =
            build_versor_if_clifford3(is_clifford3, cfg.n_heads * cfg.head_dim, versor_seed);
        let versor_ff_exp = build_versor_if_clifford3(is_clifford3, cfg.d_ff_exp, versor_seed);
        let versor_ff_dense = build_versor_if_clifford3(is_clifford3, cfg.d_ff_dense, versor_seed);
        let versor_ff_shexp = build_versor_if_clifford3(
            is_clifford3,
            cfg.d_ff_exp * cfg.n_shared.max(1),
            versor_seed,
        );

        let init_d_model = cfg.d_model;
        let init_d_ff_exp = cfg.d_ff_exp;
        let init_top_k = cfg.top_k;

        Ok(Self {
            logits: vec![0.0f32; cfg.vocab],
            reader,
            vrc_model,
            vrc_autonomous: None,
            cfg,
            tokenizer,
            placement,
            k_cache,
            v_cache,
            max_ctx,
            expert_trace: Vec::new(),
            prefetch: !all_experts_resident,
            pool_hits: 0,
            pool_fetches: 0,
            prev_routing: vec![Vec::new(); cfg_n_layers],
            draft_pred: vec![Vec::new(); cfg_n_layers],
            recall_hits: vec![0; cfg_n_layers],
            recall_total: vec![0; cfg_n_layers],
            prefetch_calls: 0,
            dispatcher,
            tier_governor: if all_experts_resident {
                None
            } else {
                Some(tier_governor)
            },
            tier_transitions: 0,
            tier_store,
            gpu_pipeline,
            igpu_pipeline,
            fused_moe_pipeline,
            full_model_pipeline: None,
            igpu_cold_moe: None,
            igpu_cold_moe_alt: None,
            ram_tier2_experts: Vec::new(),
            ram_tier2_count: 0,
            ram_tier2_bytes: 0,
            #[cfg(target_os = "linux")]
            nvme_tier3_reader: None,
            #[cfg(target_os = "linux")]
            nvme_tier3_scratch: parking_lot::Mutex::new(Vec::new()),
            nvme_tier3_reads: std::sync::atomic::AtomicU64::new(0),
            nvme_tier3_bytes: std::sync::atomic::AtomicU64::new(0),
            gpu_budget: gpu_probe,
            recent_tokens: Vec::with_capacity(128),
            kv_tokens: Vec::new(),
            expert_scratch,
            q_norms,
            k_norms,
            buf_x,
            buf_normed,
            buf_q,
            buf_k,
            buf_v,
            buf_ctx,
            buf_proj,
            buf_ffn,
            buf_y_shared,
            buf_y_moe,
            buf_trace_ids,
            buf_scores: vec![0.0f32; max_ctx.max(1)],
            buf_vram_out: vec![0.0f32; init_d_model],
            buf_exp_out: vec![0.0f32; init_d_model],
            buf_gate: vec![0.0f32; init_d_ff_exp.max(1)],
            buf_up: vec![0.0f32; init_d_ff_exp.max(1)],
            buf_act: vec![0.0f32; init_d_ff_exp.max(1)],
            buf_vram_sel: Vec::with_capacity(init_top_k),
            buf_dram_sel: Vec::with_capacity(init_top_k),
            buf_chunk_embds: vec![0.0f32; crate::tiering::vram_full_model::MAX_PREFILL_BATCH * init_d_model],
            kv_prefix_pool: Vec::with_capacity(MAX_KV_PREFIX_SLOTS),
            kv_prefix_pool_bytes: 0,
            kv_slot_tick: 0,
            kv_slot_restore_hits: 0,
            is_clifford3,
            layer_quant_type: detected_quant_type,
            versor_seed,
            versor_d,
            versor_attn_ctx,
            versor_ff_exp,
            versor_ff_dense,
            versor_ff_shexp,
            zipf_expert_freq: Vec::new(),
            zipf_tokens_seen: 0,
            zipf_next_rebalance: usize::MAX,
            zipf_swaps_total: 0,
            zipf_rebalance_cycles: 0,
            zipf_swap_total_ns: 0,
            zipf_thrash_evictions: 0,
            zipf_ever_promoted: std::collections::HashSet::new(),
            zipf_promoted_at: Vec::new(),
            zipf_mmap_fallbacks: 0,
            token_embd_ram: Vec::new(),
            kv_prefix_evictions: 0,
        })
    }

    /// Strata Engine v2 — Online Zipf Hot-Expert Promotion (MoE-Infinity adaptive placement).
    ///
    /// Promotes frequently activated DRAM/iGPU experts into Tier 0 dGPU VRAM, evicting the
    /// coldest VRAM experts back to iGPU UMA DDR5 (or host mmap DRAM) with hysteresis so
    /// hot experts stay pinned without thrashing. Updates `VramFullModelPipeline::slot_table_buf`
    /// and `layer_has_offload` live with zero model reload.
    pub fn rebalance_vram_zipf(&mut self) -> usize {
        static ZIPF_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ZIPF_ENABLED.get_or_init(|| {
            std::env::var("VERSORC_ZIPF_REBALANCE")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true)
        });
        if !enabled {
            self.zipf_next_rebalance = self.zipf_tokens_seen.saturating_add(128);
            return 0;
        }
        let (Some(ref full_pipe), Some(ref store), Some(ref vrc)) = (
            &self.full_model_pipeline,
            &self.tier_store,
            &self.vrc_autonomous,
        ) else {
            return 0;
        };
        if !full_pipe.has_offloaded_experts || self.zipf_expert_freq.is_empty() {
            return 0;
        }

        let n_layers = self.cfg.n_layers;
        let n_experts = self.cfg.n_experts;
        let vram_fmt = full_pipe.cfg.layer_quant_type;
        let e8_start = full_pipe.cfg.e8_start_layer;
        let layer_vram_fmt = |l: usize| -> u32 {
            if e8_start.is_some_and(|s| l >= s) {
                10
            } else {
                vram_fmt
            }
        };
        let scope = std::env::var("VERSORC_ZIPF_SCOPE")
            .unwrap_or_else(|_| "clustered".to_string())
            .to_ascii_lowercase();
        let max_swaps = 32usize;
        // SLRU protected-segment tenure guard: once an expert earns VRAM promotion, protect it
        // for `min_tenure = 512` tokens AND require 2x + 6 heat margin before ever evicting a
        // previously-promoted expert (eliminates Zipf thrashing across 1,000+ token generations).
        let min_tenure = 512usize;
        let cur_tok_seen = self.zipf_tokens_seen;
        let layer_offload_flags = full_pipe.layer_has_offload.read().clone();

        let is_evict_protected = |l: usize, e: usize| -> bool {
            let idx = l * n_experts + e;
            let promoted_at = self.zipf_promoted_at.get(idx).copied().unwrap_or(0);
            promoted_at > 0 && cur_tok_seen.saturating_sub(promoted_at) < min_tenure
        };
        let meets_hysteresis = |l_out: usize, e_out: usize, f_in: u32, f_out: u32| -> bool {
            if self.zipf_ever_promoted.contains(&(l_out, e_out)) {
                // Only demote a previously-promoted expert if it went completely cold vs a very hot newcomer
                f_out == 0 && f_in >= 12
            } else {
                // Require clear heat advantage: at least 1.5x + 3 hits above initial static victim (and >= 4 hits)
                f_in >= 4 && f_in >= f_out.saturating_add(f_out / 2).saturating_add(3)
            }
        };

        let mut swap_pairs: Vec<((usize, usize), (usize, usize))> = Vec::new(); // ((evict_l, evict_e), (promote_l, promote_e))

        if scope == "per_layer" {
            for l in self.cfg.n_dense_layers..n_layers {
                if !layer_offload_flags.get(l).copied().unwrap_or(false) {
                    continue;
                }
                let mut in_vram: Vec<(usize, u32)> = Vec::new();
                let mut in_dram: Vec<(usize, u32)> = Vec::new();
                for e in 0..n_experts {
                    let Some(entry) = vrc.moe_expert_entry(l, e) else {
                        continue;
                    };
                    if entry.format_type != layer_vram_fmt(l) {
                        continue;
                    }
                    let freq = self.zipf_expert_freq[l * n_experts + e];
                    let id = crate::tiering::BlockId::new(
                        l as u16,
                        e as u16,
                        crate::tiering::BlockKind::RoutedExpert,
                    );
                    if store.get_vram_slot_info(&id).is_some() {
                        if !is_evict_protected(l, e) {
                            in_vram.push((e, freq));
                        }
                    } else {
                        in_dram.push((e, freq));
                    }
                }
                in_vram.sort_by_key(|&(_, f)| f); // coldest first
                in_dram.sort_by_key(|a| std::cmp::Reverse(a.1)); // hottest first
                for (&(e_out, f_out), &(e_in, f_in)) in in_vram.iter().zip(in_dram.iter()) {
                    if meets_hysteresis(l, e_out, f_in, f_out) {
                        swap_pairs.push(((l, e_out), (l, e_in)));
                    } else if !self.zipf_ever_promoted.contains(&(l, e_out)) {
                        break;
                    }
                }
            }
            swap_pairs.truncate(max_swaps);
        } else {
            // WS-1B Clustered Zipf (default): NEVER break 100%-VRAM full layers into partial layers
            // when the partial-offload zone already holds swappable VRAM slots. If a caller explicitly
            // used `sequential` placement leaving 0 VRAM slots in offloaded layers, fall back to global
            // eviction so Zipf promotion can still occur.
            let mut protect_full_layers = scope != "global";
            let mut in_vram: Vec<(usize, usize, u32)> = Vec::new();
            let mut in_dram: Vec<(usize, usize, u32)> = Vec::new();
            loop {
                in_vram.clear();
                in_dram.clear();
                for l in self.cfg.n_dense_layers..n_layers {
                    if protect_full_layers && !layer_offload_flags.get(l).copied().unwrap_or(false) {
                        continue;
                    }
                    for e in 0..n_experts {
                        let Some(entry) = vrc.moe_expert_entry(l, e) else {
                            continue;
                        };
                        let target_fmt = if e8_start.is_some() { 10 } else { vram_fmt };
                        if entry.format_type != target_fmt {
                            continue;
                        }
                        let freq = self.zipf_expert_freq[l * n_experts + e];
                        let id = crate::tiering::BlockId::new(
                            l as u16,
                            e as u16,
                            crate::tiering::BlockKind::RoutedExpert,
                        );
                        if store.get_vram_slot_info(&id).is_some() {
                            if !is_evict_protected(l, e) {
                                in_vram.push((l, e, freq));
                            }
                        } else {
                            in_dram.push((l, e, freq));
                        }
                    }
                }
                if protect_full_layers && in_vram.is_empty() && !in_dram.is_empty() {
                    protect_full_layers = false;
                    continue;
                }
                break;
            }
            in_vram.sort_by_key(|&(_, _, f)| f); // coldest first
            in_dram.sort_by_key(|a| std::cmp::Reverse(a.2)); // hottest first
            for (&(l_out, e_out, f_out), &(l_in, e_in, f_in)) in
                in_vram.iter().zip(in_dram.iter())
            {
                if swap_pairs.len() >= max_swaps {
                    break;
                }
                if meets_hysteresis(l_out, e_out, f_in, f_out) {
                    swap_pairs.push(((l_out, e_out), (l_in, e_in)));
                } else if !self.zipf_ever_promoted.contains(&(l_out, e_out)) {
                    break;
                }
            }
        }

        let t_swap_start = Instant::now();
        let mut swaps_done = 0usize;
        // WS-1A Zero-majflt Swap Path: transfer resident bytes directly between RTX 4050 VRAM
        // (`read_vram_slot` DMA) and Radeon 680M UMA (`read_expert` coherent memcpy) without
        // touching cold `.vrc` mmap pages synchronously on disk!
        let mut evict_buf: Vec<u8> = Vec::new();
        let mut promote_buf: Vec<u8> = Vec::new();
        for ((l_out, e_out), (l_in, e_in)) in swap_pairs {
            let (Some(in_entry), Some(out_entry)) = (
                vrc.moe_expert_entry(l_in, e_in),
                vrc.moe_expert_entry(l_out, e_out),
            ) else {
                continue;
            };
            if in_entry.format_type != out_entry.format_type {
                continue;
            }
            let in_len = (in_entry.gate_bytes + in_entry.up_bytes + in_entry.down_bytes) as usize;
            let out_len = (out_entry.gate_bytes + out_entry.up_bytes + out_entry.down_bytes) as usize;
            if in_len == 0 || out_len == 0 {
                continue;
            }
            let evict_id = crate::tiering::BlockId::new(
                l_out as u16,
                e_out as u16,
                crate::tiering::BlockKind::RoutedExpert,
            );
            let promote_id = crate::tiering::BlockId::new(
                l_in as u16,
                e_in as u16,
                crate::tiering::BlockKind::RoutedExpert,
            );

            // 1. Read incoming hot expert directly from codec-matching iGPU UMA/GTT (0 disk faults),
            //    else Tier-2 pinned Host DDR5, else Tier-3 io_uring, else mmap
            promote_buf.resize(in_len, 0);
            let target_igpu = self
                .igpu_cold_moe_alt
                .as_ref()
                .filter(|p| p.cfg.quant_type == in_entry.format_type)
                .or_else(|| {
                    self.igpu_cold_moe
                        .as_ref()
                        .filter(|p| p.cfg.quant_type == in_entry.format_type)
                });
            let got_promote_from_uma = if let Some(igpu) = target_igpu {
                igpu.read_expert(l_in, e_in, &mut promote_buf).unwrap_or(false)
            } else {
                false
            };
            let idx_in_tier2 = l_in * n_experts + e_in;
            let got_promote_from_ram = if !got_promote_from_uma {
                if let Some(bytes) = self
                    .ram_tier2_experts
                    .get(idx_in_tier2)
                    .and_then(|o| o.as_deref())
                {
                    if bytes.len() == in_len {
                        promote_buf.copy_from_slice(bytes);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };
            if !got_promote_from_uma && !got_promote_from_ram {
                #[cfg(target_os = "linux")]
                let got_from_nvme = if let Some(ref nvme) = self.nvme_tier3_reader {
                    use crate::tiering::NvmeBackingReader;
                    if nvme
                        .read_nvme_range(in_entry.cold_payload_offset, in_len, &mut promote_buf)
                        .is_ok()
                    {
                        self.nvme_tier3_reads
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        self.nvme_tier3_bytes
                            .fetch_add(in_len as u64, std::sync::atomic::Ordering::Relaxed);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                #[cfg(not(target_os = "linux"))]
                let got_from_nvme = false;

                if !got_from_nvme {
                    if let Some(mmap_bytes) = vrc.moe_expert_bytes(l_in, e_in) {
                        if mmap_bytes.len() == in_len {
                            promote_buf.copy_from_slice(mmap_bytes);
                            self.zipf_mmap_fallbacks += 1;
                        } else {
                            continue;
                        }
                    } else {
                        continue;
                    }
                }
            }

            // 2. Read outgoing cold expert directly from dGPU VRAM via DMA staging (0 disk faults)
            let idx_out_tier2 = l_out * n_experts + e_out;
            let need_evict_bytes =
                target_igpu.is_some() || idx_out_tier2 < self.ram_tier2_experts.len();
            if need_evict_bytes {
                evict_buf.resize(out_len, 0);
                if store.read_vram_slot(evict_id, &mut evict_buf).is_err() {
                    if let Some(mmap_bytes) = vrc.moe_expert_bytes(l_out, e_out) {
                        if mmap_bytes.len() == out_len {
                            evict_buf.copy_from_slice(mmap_bytes);
                            self.zipf_mmap_fallbacks += 1;
                        } else {
                            continue;
                        }
                    } else {
                        continue;
                    }
                }
            }

            // 3. Atomically overwrite VRAM slot with `promote_buf` and install `evict_buf` into
            //    the codec-matching iGPU UMA/GTT arena (or Tier-2 DDR5 pool)
            if store
                .swap_vram_slot(evict_id, promote_id, &promote_buf)
                .is_ok()
            {
                if self.zipf_ever_promoted.contains(&(l_out, e_out)) {
                    self.zipf_thrash_evictions += 1;
                }
                self.zipf_ever_promoted.insert((l_in, e_in));
                let idx_in = l_in * n_experts + e_in;
                if idx_in < self.zipf_promoted_at.len() {
                    self.zipf_promoted_at[idx_in] = cur_tok_seen.max(1);
                }
                if let Some(igpu) = target_igpu {
                    igpu.evict_expert(l_in, e_in);
                    let _ = igpu.install_expert(l_out, e_out, &evict_buf);
                } else if idx_out_tier2 < self.ram_tier2_experts.len() {
                    if idx_in_tier2 < self.ram_tier2_experts.len() {
                        self.ram_tier2_experts[idx_in_tier2] = None;
                    }
                    self.ram_tier2_experts[idx_out_tier2] = Some(evict_buf.clone());
                }
                swaps_done += 1;
            }
        }

        if swaps_done > 0 {
            let mut slot_u32_offsets = Vec::with_capacity(n_layers * n_experts);
            for l in 0..n_layers {
                for e in 0..n_experts {
                    let id = crate::tiering::BlockId::new(
                        l as u16,
                        e as u16,
                        crate::tiering::BlockKind::RoutedExpert,
                    );
                    if let Some((_, byte_off, _)) = store.get_vram_slot_info(&id) {
                        slot_u32_offsets.push((byte_off / 4) as u32);
                    } else {
                        slot_u32_offsets.push(crate::tiering::SLOT_OFFLOAD_SENTINEL);
                    }
                }
            }
            let _ = full_pipe.update_slot_table(&slot_u32_offsets);
            self.zipf_rebalance_cycles += 1;
            self.zipf_swaps_total += swaps_done as u64;
            self.zipf_swap_total_ns += t_swap_start.elapsed().as_nanos() as u64;
            self.tier_transitions += swaps_done as u64;
        }

        // Gentle exponential decay so online placement tracks domain shifts cleanly
        for f in self.zipf_expert_freq.iter_mut() {
            *f = (*f * 3) / 4;
        }
        self.zipf_next_rebalance = self.zipf_tokens_seen.saturating_add(128);
        swaps_done
    }

    /// Enables or disables hardware `VkQueryPool` timestamping and per-token silicon sampling.
    pub fn set_silicon_profiling(&mut self, enabled: bool) {
        if let Some(ref full_pipe) = self.full_model_pipeline {
            full_pipe.set_silicon_profiling(enabled);
        }
        if let Some(ref igpu) = self.igpu_cold_moe {
            igpu.set_silicon_profiling(enabled);
        }
        if let Some(ref igpu_alt) = self.igpu_cold_moe_alt {
            igpu_alt.set_silicon_profiling(enabled);
        }
    }

    /// Drains all captured `SiliconTokenSample` records from the GPU pipeline.
    pub fn drain_silicon_samples(
        &mut self,
    ) -> Vec<crate::tiering::vram_full_model::SiliconTokenSample> {
        if let Some(ref full_pipe) = self.full_model_pipeline {
            full_pipe.drain_silicon_samples()
        } else {
            Vec::new()
        }
    }

    /// Returns a snapshot of physical hardware geometry, tiering placement, and Zipf/KV stats.
    pub fn silicon_hardware_summary(&self) -> SiliconHardwareSummary {
        let total_experts = self.cfg.n_layers * self.cfg.n_experts;
        if let Some(ref fp) = self.full_model_pipeline {
            let vram_slots = self
                .tier_store
                .as_ref()
                .map(|s| s.vram_hot_blocks())
                .unwrap_or(total_experts);
            let cold_experts = total_experts.saturating_sub(vram_slots);
            SiliconHardwareSummary {
                dgpu_name: fp.device.device_name.clone(),
                igpu_name: self
                    .igpu_cold_moe
                    .as_ref()
                    .map(|i| i.device.device_name.clone()),
                has_offloaded_experts: fp.has_offloaded_experts,
                vram_slots,
                total_experts,
                cold_experts,
                partial_layers: fp.partial_layer_count(),
                d_model: fp.cfg.d_model,
                n_layers: fp.cfg.n_layers,
                n_kv_heads: fp.cfg.n_kv_heads,
                head_dim: fp.cfg.head_dim,
                n_ff_exp: fp.cfg.n_ff_exp,
                top_k: fp.cfg.top_k,
                layer_quant_type: fp.cfg.layer_quant_type,
                dense_weights_bytes: fp.dense_weights_bytes,
                routers_bytes: fp.routers_bytes,
                expert_bytes: fp.expert_bytes,
                kv_cache_mode: format!("{:?}", fp.cfg.kv_cache_mode),
                kv_bytes_per_tok: fp.kv_bytes_per_tok(),
                dgpu_timestamp_valid_bits: fp.device.timestamp_valid_bits,
                igpu_timestamp_valid_bits: self
                    .igpu_cold_moe
                    .as_ref()
                    .map(|i| i.device.timestamp_valid_bits)
                    .unwrap_or(0),
                zipf_rebalance_cycles: self.zipf_rebalance_cycles,
                zipf_swaps_total: self.zipf_swaps_total,
                zipf_swap_total_ns: self.zipf_swap_total_ns,
                zipf_thrash_evictions: self.zipf_thrash_evictions,
                zipf_mmap_fallbacks: self.zipf_mmap_fallbacks,
                kv_prefix_evictions: self.kv_prefix_evictions,
                ram_tier2_experts: self.ram_tier2_count,
                ram_tier2_bytes: self.ram_tier2_bytes,
                nvme_tier3_reads: self
                    .nvme_tier3_reads
                    .load(std::sync::atomic::Ordering::Relaxed),
                nvme_tier3_bytes: self
                    .nvme_tier3_bytes
                    .load(std::sync::atomic::Ordering::Relaxed),
            }
        } else {
            SiliconHardwareSummary {
                dgpu_name: "CPU-Only".to_string(),
                total_experts,
                cold_experts: total_experts,
                d_model: self.cfg.d_model,
                n_layers: self.cfg.n_layers,
                n_kv_heads: self.cfg.n_kv_heads,
                head_dim: self.cfg.head_dim,
                n_ff_exp: self.cfg.d_ff_exp,
                top_k: self.cfg.top_k,
                kv_cache_mode: "Fp32Cpu".to_string(),
                kv_bytes_per_tok: self.cfg.n_layers * 2 * self.cfg.n_kv_heads * self.cfg.head_dim * 4,
                zipf_rebalance_cycles: self.zipf_rebalance_cycles,
                zipf_swaps_total: self.zipf_swaps_total,
                zipf_swap_total_ns: self.zipf_swap_total_ns,
                zipf_thrash_evictions: self.zipf_thrash_evictions,
                zipf_mmap_fallbacks: self.zipf_mmap_fallbacks,
                kv_prefix_evictions: self.kv_prefix_evictions,
                ram_tier2_experts: self.ram_tier2_count,
                ram_tier2_bytes: self.ram_tier2_bytes,
                nvme_tier3_reads: self
                    .nvme_tier3_reads
                    .load(std::sync::atomic::Ordering::Relaxed),
                nvme_tier3_bytes: self
                    .nvme_tier3_bytes
                    .load(std::sync::atomic::Ordering::Relaxed),
                ..Default::default()
            }
        }
    }

    /// Attaches a shard dispatcher for partitioned MoE routing.
    pub fn with_remote_dispatcher(mut self, dispatcher: ParallelDistributedMoEDispatcher) -> Self {
        self.dispatcher = Some(dispatcher);
        self
    }

    /// Attaches an `ExpertShardMap` to an autonomous `.vrc` v6 model.
    pub fn with_autonomous_shard_map(
        mut self,
        shard_map: crate::runtime::moe_distributed::ExpertShardMap,
        auth_key: Option<[u8; 32]>,
    ) -> Result<Self, String> {
        let vrc = self.vrc_autonomous.as_ref().cloned().ok_or_else(|| {
            "with_autonomous_shard_map requires an autonomous .vrc v6 model".to_string()
        })?;
        let mut disp = crate::runtime::moe_distributed::ParallelDistributedMoEDispatcher::new_autonomous(
            vrc, shard_map,
        );
        if let Some(key) = auth_key {
            disp = disp.with_auth_key(key);
        }
        self.dispatcher = Some(disp);
        Ok(self)
    }

    /// Bytes of one routed expert (gate + up + down), from the bank lengths.
    pub fn expert_bytes(r: &GgufMmapTensorReader, layer: usize) -> Result<usize, String> {
        let mut total = 0usize;
        for w in ["gate", "up", "down"] {
            let name = format!("blk.{}.ffn_{}_exps.weight", layer, w);
            let t = r
                .tensors
                .get(&name)
                .ok_or_else(|| format!("{} missing", name))?;
            let per = t.size_bytes / t.dims[2] as usize;
            total += per;
        }
        Ok(total)
    }

    fn tensor(&self, name: &str) -> Result<(&GgufTensorInfo, &[u8]), String> {
        let info = self
            .reader
            .tensors
            .get(name)
            .ok_or_else(|| format!("{} missing", name))?;
        let raw = self
            .reader
            .get_tensor_data(name)
            .ok_or_else(|| format!("{} has no mmap data", name))?;
        Ok((info, raw))
    }

    fn matvec(&self, name: &str, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        let (info, raw) = self.tensor(name)?;
        gguf_matvec_in_place(info, raw, x, out, None)
    }

    /// 2-D view + byte slice of expert `e` inside a stacked bank.
    fn expert_view<'a>(
        &'a self,
        bank: &str,
        expert: usize,
    ) -> Result<(GgufTensorInfo, &'a [u8]), String> {
        let (info, raw) = self.tensor(bank)?;
        if info.dims.len() < 3 {
            return Err(format!("{}: expected 3 dims", bank));
        }
        let n_experts = info.dims[2] as usize;
        if expert >= n_experts {
            return Err(format!("{}: expert {} of {}", bank, expert, n_experts));
        }
        let per = raw.len() / n_experts;
        Ok((
            GgufTensorInfo {
                name: format!("{}#{}", bank, expert),
                n_dims: 2,
                dims: vec![info.dims[0], info.dims[1]],
                tensor_type: info.tensor_type,
                offset: info.offset,
                size_bytes: per,
            },
            &raw[expert * per..(expert + 1) * per],
        ))
    }

    /// SLRU pool hit rate across all routed activations this session.
    pub fn pool_hit_rate(&self) -> f64 {
        let total = self.pool_hits + self.pool_fetches;
        if total == 0 {
            0.0
        } else {
            self.pool_hits as f64 / total as f64
        }
    }

    /// Access to the physical multi-strata tier store (DRAM, ZRAM, NVMe Cold).
    pub fn tier_store(&self) -> Option<&Arc<crate::tiering::PhysicalTierStore>> {
        self.tier_store.as_ref()
    }

    /// Overall Recall@k of the early-draft oracle, and per-layer counts.
    pub fn draft_recall(&self) -> (u64, u64) {
        (
            self.recall_hits.iter().sum(),
            self.recall_total.iter().sum(),
        )
    }

    pub fn draft_recall_per_layer(&self) -> Vec<(usize, u64, u64)> {
        (0..self.cfg.n_layers)
            .map(|l| (l, self.recall_hits[l], self.recall_total[l]))
            .collect()
    }

    /// Faults the always-used path into RAM and pre-touches the most frequent experts.
    ///
    /// `mlock` is attempted too, but RLIMIT_MEMLOCK on this host is 8 MB, so only a
    /// small prefix gets locked; the rest of the residency comes from eager fault-in,
    /// which is bounded by available RAM and therefore measured rather than promised.
    pub fn warm_up(&mut self, expert_pool_bytes: usize) -> Result<WarmStats, String> {
        if let Some(ref vrc) = self.vrc_autonomous {
            let mut stats = WarmStats::default();
            let slice =
                unsafe { std::slice::from_raw_parts(vrc.raw_mmap_ptr(), vrc.raw_mmap_len()) };
            stats.critical_bytes = touch_pages(slice);
            stats.expert_bytes = stats.critical_bytes;
            return Ok(stats);
        }

        let reader = self.reader.clone();
        let mut stats = WarmStats::default();

        let mut critical: Vec<String> = vec!["token_embd.weight".into(), "output.weight".into()];
        for l in 0..self.cfg.n_layers {
            for t in ["attn_q", "attn_k", "attn_v", "attn_output"] {
                critical.push(format!("blk.{}.{}.weight", l, t));
            }
            critical.push(format!("blk.{}.attn_norm.weight", l));
            critical.push(format!("blk.{}.ffn_norm.weight", l));
            critical.push(format!("blk.{}.ffn_gate_inp.weight", l));
            let dense = l < self.cfg.n_dense_layers;
            for t in ["gate", "up", "down"] {
                critical.push(if dense {
                    format!("blk.{}.ffn_{}.weight", l, t)
                } else {
                    format!("blk.{}.ffn_{}_shexp.weight", l, t)
                });
            }
        }

        for name in &critical {
            if let Some(bytes) = reader.get_tensor_data(name) {
                stats.critical_bytes += touch_pages(bytes);
                if stats.mlock_error.is_none() {
                    match mlock_bytes(bytes) {
                        Ok(()) => stats.locked_bytes += bytes.len() as u64,
                        Err(e) => stats.mlock_error = Some(e),
                    }
                }
            }
        }

        // Experts ordered by how often they were actually selected.
        let mut freq: std::collections::BTreeMap<(usize, usize), usize> = Default::default();
        for (l, e) in &self.expert_trace {
            *freq.entry((*l, *e)).or_insert(0) += 1;
        }
        let mut ranked: Vec<((usize, usize), usize)> = freq.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut chosen: Vec<(usize, usize)> = ranked.into_iter().map(|(k, _)| k).collect();
        if chosen.is_empty() {
            for l in self.cfg.n_dense_layers..self.cfg.n_layers {
                for e in 0..self.cfg.n_experts {
                    chosen.push((l, e));
                }
            }
        }

        for (l, e) in chosen {
            if stats.expert_bytes as usize >= expert_pool_bytes {
                break;
            }
            if let Some(ref vrc) = self.vrc_model {
                if let Some(bytes) = vrc.moe_expert_bytes(l, e) {
                    stats.expert_bytes += touch_pages(bytes);
                    stats.experts_touched += 1;
                }
            } else {
                for w in ["gate", "up", "down"] {
                    let name = format!("blk.{}.ffn_{}_exps.weight", l, w);
                    if let Ok((_, bytes)) = self.expert_view(&name, e) {
                        stats.expert_bytes += touch_pages(bytes);
                        stats.experts_touched += 1;
                    }
                }
            }
        }
        Ok(stats)
    }

    /// Issues `MADV_WILLNEED` (or `store.prefetch_expert`) over the byte ranges of the given experts.
    fn prefetch_experts(&mut self, l: usize, ids: &[usize]) {
        if !self.prefetch || ids.is_empty() {
            return;
        }
        for &e in ids {
            if let Some(ref store) = self.tier_store {
                let id = crate::tiering::BlockId::new(
                    l as u16,
                    e as u16,
                    crate::tiering::BlockKind::RoutedExpert,
                );
                store.prefetch_expert(id);
                self.prefetch_calls += 1;
            } else if let Some(ref vrc) = self.vrc_model {
                if let Some(bytes) = vrc.moe_expert_bytes(l, e) {
                    if madvise_willneed(bytes).is_ok() {
                        self.prefetch_calls += 1;
                    }
                }
            } else {
                for w in ["gate", "up", "down"] {
                    let name = format!("blk.{}.ffn_{}_exps.weight", l, w);
                    if let Ok((_, bytes)) = self.expert_view(&name, e) {
                        if madvise_willneed(bytes).is_ok() {
                            self.prefetch_calls += 1;
                        }
                    }
                }
            }
        }
    }

    fn rope(&self, v: &mut [f32], n_heads: usize, pos: usize) {
        let hd = self.cfg.head_dim;
        let half = hd / 2;
        let is_neox = self.cfg.arch == "olmoe" || self.cfg.arch == "qwen";
        for h in 0..n_heads {
            let base = h * hd;
            if is_neox {
                for i in 0..half {
                    let inv = 1.0 / self.cfg.rope_theta.powf((2 * i) as f32 / hd as f32);
                    let theta = pos as f32 * inv;
                    let (s, c) = theta.sin_cos();
                    let a = v[base + i];
                    let b = v[base + i + half];
                    v[base + i] = a * c - b * s;
                    v[base + i + half] = a * s + b * c;
                }
            } else {
                for i in 0..half {
                    let inv = 1.0 / self.cfg.rope_theta.powf((2 * i) as f32 / hd as f32);
                    let theta = pos as f32 * inv;
                    let (s, c) = theta.sin_cos();
                    let a = v[base + 2 * i];
                    let b = v[base + 2 * i + 1];
                    v[base + 2 * i] = a * c - b * s;
                    v[base + 2 * i + 1] = a * s + b * c;
                }
            }
        }
    }

    /// Dense SwiGLU FFN of layer 0.
    fn dense_ffn(&self, l: usize, h: &[f32], out: &mut [f32]) -> Result<(), String> {
        let n_ff = self.cfg.d_ff_dense;
        let d = self.cfg.d_model;
        let shexp_opt = if let Some(ref vrc) = self.vrc_autonomous {
            vrc.moe_shexp_bytes(l)
        } else if let Some(ref vrc) = self.vrc_model {
            vrc.moe_shexp_bytes(l)
        } else {
            None
        };
        if let Some(shexp) = shexp_opt {
            let layer_fmt = self
                .vrc_autonomous
                .as_ref()
                .and_then(|v| v.layer_descriptor(l))
                .map(|desc| desc.format_flags)
                .unwrap_or(self.layer_quant_type);
            if eval_packed_swiglu_vrc(
                shexp,
                n_ff,
                d,
                h,
                layer_fmt,
                self.versor_seed,
                self.versor_d.as_ref(),
                self.versor_ff_dense.as_ref(),
                out,
            ) {
                return Ok(());
            }
        }

        let mut gate = vec![0.0f32; n_ff];
        let mut up = vec![0.0f32; n_ff];
        self.matvec(&format!("blk.{}.ffn_gate.weight", l), h, &mut gate)?;
        self.matvec(&format!("blk.{}.ffn_up.weight", l), h, &mut up)?;
        let mut act = vec![0.0f32; n_ff];
        for i in 0..n_ff {
            act[i] = silu(gate[i]) * up[i];
        }
        out.fill(0.0);
        self.matvec(&format!("blk.{}.ffn_down.weight", l), &act, out)
    }

    /// Shared experts of a MoE layer (both are one wide FFN on this checkpoint).
    fn shared_experts(&self, l: usize, h: &[f32], out: &mut [f32]) -> Result<(), String> {
        let d = self.cfg.d_model;
        let shexp_opt = if let Some(ref vrc) = self.vrc_autonomous {
            vrc.moe_shexp_bytes(l)
        } else if let Some(ref vrc) = self.vrc_model {
            vrc.moe_shexp_bytes(l)
        } else {
            None
        };
        if let Some(shexp) = shexp_opt {
            let n_ff = self.cfg.d_ff_exp * self.cfg.n_shared.max(1);
            let layer_fmt = self
                .vrc_autonomous
                .as_ref()
                .and_then(|v| v.layer_descriptor(l))
                .map(|desc| desc.format_flags)
                .unwrap_or(self.layer_quant_type);
            if eval_packed_swiglu_vrc(
                shexp,
                n_ff,
                d,
                h,
                layer_fmt,
                self.versor_seed,
                self.versor_d.as_ref(),
                self.versor_ff_shexp.as_ref(),
                out,
            ) {
                return Ok(());
            }
        }

        let (g_info, _) = self.tensor(&format!("blk.{}.ffn_gate_shexp.weight", l))?;
        let n_ff = g_info.dims[1] as usize;
        let mut gate = vec![0.0f32; n_ff];
        let mut up = vec![0.0f32; n_ff];
        self.matvec(&format!("blk.{}.ffn_gate_shexp.weight", l), h, &mut gate)?;
        self.matvec(&format!("blk.{}.ffn_up_shexp.weight", l), h, &mut up)?;
        let mut act = vec![0.0f32; n_ff];
        for i in 0..n_ff {
            act[i] = silu(gate[i]) * up[i];
        }
        out.fill(0.0);
        self.matvec(&format!("blk.{}.ffn_down_shexp.weight", l), &act, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_dram_experts_parallel(
        l: usize,
        h: &[f32],
        h_sums: &[f32],
        dram_selected: &[(usize, f32)],
        store_opt: &Option<Arc<crate::tiering::PhysicalTierStore>>,
        vrc_autonomous: &Option<Arc<crate::core::vrc::VrcAutonomousModel>>,
        vrc_model: &Option<Arc<crate::core::vrc::VrcMmapModel>>,
        n_ff: usize,
        d: usize,
        versor_seed: u64,
        versor_d: Option<&versorc_math::versor::DyadicWalshVersor>,
        versor_ff: Option<&versorc_math::versor::DyadicWalshVersor>,
    ) -> Vec<f32> {
        use rayon::prelude::*;
        let t_dram_batch = std::time::Instant::now();

        let is_clifford3 = dram_selected.first().is_some_and(|&(expert, _)| {
            if let Some(ref vrc) = vrc_autonomous {
                vrc.moe_expert_entry(l, expert)
                    .is_some_and(|e| crate::core::vrc::is_clifford_format(e.format_type))
            } else if let Some(ref vrc) = vrc_model {
                vrc.moe_expert_entry(l, expert)
                    .is_some_and(|e| crate::core::vrc::is_clifford_format(e.format_type))
            } else {
                false
            }
        });

        let h_rot = if is_clifford3 {
            clifford3_rotate_input(h, versor_d, versor_seed)
        } else {
            Vec::new()
        };
        let d_padded = d.div_ceil(128) * 128;
        let ff_padded = n_ff.div_ceil(128) * 128;

        let dram_accum: Vec<f32> = dram_selected
            .par_iter()
            .map(|&(expert, w)| {
                let mut local_out = vec![0.0f32; d];
                let (g_len, u_len, d_len, format_type, bytes_opt) =
                    if let Some(ref vrc) = vrc_autonomous {
                        if let (Some(entry), Some(bytes)) = (
                            vrc.moe_expert_entry(l, expert),
                            vrc.moe_expert_bytes(l, expert),
                        ) {
                            (
                                entry.gate_bytes as usize,
                                entry.up_bytes as usize,
                                entry.down_bytes as usize,
                                entry.format_type,
                                Some(bytes),
                            )
                        } else {
                            (0, 0, 0, 0, None)
                        }
                    } else if let Some(ref vrc) = vrc_model {
                        if let (Some(entry), Some(bytes)) = (
                            vrc.moe_expert_entry(l, expert),
                            vrc.moe_expert_bytes(l, expert),
                        ) {
                            (
                                entry.gate_bytes as usize,
                                entry.up_bytes as usize,
                                entry.down_bytes as usize,
                                entry.format_type,
                                Some(bytes),
                            )
                        } else {
                            (0, 0, 0, 0, None)
                        }
                    } else {
                        (0, 0, 0, 0, None)
                    };

                if let Some(bytes) = bytes_opt {
                    if bytes.len() >= g_len + u_len + d_len {
                        let mut gate = vec![0.0f32; n_ff];
                        let mut up = vec![0.0f32; n_ff];
                        let mut act = vec![0.0f32; n_ff];

                        let g_bytes = &bytes[0..g_len];
                        let u_bytes = &bytes[g_len..g_len + u_len];
                        let d_bytes = &bytes[g_len + u_len..g_len + u_len + d_len];

                        if crate::core::vrc::is_clifford_format(format_type) {
                            crate::core::vrc::matvec_clifford_any_parallel(
                                format_type,
                                g_bytes,
                                n_ff,
                                d_padded,
                                &h_rot,
                                &mut gate,
                            );
                            crate::core::vrc::matvec_clifford_any_parallel(
                                format_type,
                                u_bytes,
                                n_ff,
                                d_padded,
                                &h_rot,
                                &mut up,
                            );
                            for i in 0..n_ff {
                                act[i] = silu(gate[i]) * up[i];
                            }
                            let act_rot = clifford3_rotate_input(&act, versor_ff, versor_seed);
                            crate::core::vrc::matvec_clifford_any_parallel(
                                format_type,
                                d_bytes,
                                d,
                                ff_padded,
                                &act_rot,
                                &mut local_out,
                            );
                        } else {
                            crate::core::gguf::matvec_asym64(
                                g_bytes, n_ff, d, h, h_sums, &mut gate,
                            );
                            crate::core::gguf::matvec_asym64(u_bytes, n_ff, d, h, h_sums, &mut up);
                            for i in 0..n_ff {
                                act[i] = silu(gate[i]) * up[i];
                            }
                            let act_sums = crate::core::gguf::block_sums(&act);
                            crate::core::gguf::matvec_asym64(
                                d_bytes,
                                d,
                                n_ff,
                                &act,
                                &act_sums,
                                &mut local_out,
                            );
                        }
                        for val in local_out.iter_mut() {
                            *val *= w;
                        }
                    }
                }
                local_out
            })
            .reduce(
                || vec![0.0f32; d],
                |mut acc, next| {
                    for i in 0..d {
                        acc[i] += next[i];
                    }
                    acc
                },
            );

        if let Some(ref store) = store_opt {
            let per_expert = t_dram_batch.elapsed() / (dram_selected.len().max(1) as u32);
            for _ in 0..dram_selected.len() {
                store.record_dram_hit(per_expert);
            }
        }
        dram_accum
    }

    /// Fills iGPU UMA staging slots for overflow cold experts from Tier-2 Host DDR5 RAM
    /// (zero-syscall direct `memcpy`) or Tier-3 NVMe `io_uring` (direct batch read into mapped UMA).
    /// Returns a per-request boolean mask indicating which experts matched `expected_quant_type` and were staged.
    fn stage_overflow_experts_into_uma(
        l: usize,
        n_experts: usize,
        expected_quant_type: u32,
        reqs: &[(usize, *mut u8, usize)],
        ram_tier2: &[Option<Vec<u8>>],
        vrc: &crate::core::vrc::VrcAutonomousModel,
        #[cfg(target_os = "linux")] nvme_tier3: Option<(
            &crate::tiering::IoUringNvmeDirectReader,
            &std::sync::atomic::AtomicU64,
            &std::sync::atomic::AtomicU64,
        )>,
    ) -> Vec<bool> {
        let mut ok_mask = vec![false; reqs.len()];
        #[cfg(target_os = "linux")]
        let mut nvme_batch: Vec<(usize, u64, usize, *mut u8)> = Vec::new();
        let layer_base = l * n_experts;

        for (idx, &(e, dst_ptr, stride)) in reqs.iter().enumerate() {
            let Some(entry) = vrc.moe_expert_entry(l, e) else {
                continue;
            };
            if entry.format_type != expected_quant_type {
                continue;
            }
            let need = (entry.gate_bytes + entry.up_bytes + entry.down_bytes) as usize;
            if need == 0 || need > stride {
                continue;
            }
            if let Some(bytes) = ram_tier2.get(layer_base + e).and_then(|o| o.as_deref()) {
                if bytes.len() >= need {
                    unsafe {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst_ptr, need);
                    }
                    ok_mask[idx] = true;
                    continue;
                }
            }
            #[cfg(target_os = "linux")]
            if nvme_tier3.is_some() {
                nvme_batch.push((idx, entry.cold_payload_offset, need, dst_ptr));
                continue;
            }
            if let Some(bytes) = vrc.moe_expert_bytes(l, e) {
                if bytes.len() >= need {
                    unsafe {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst_ptr, need);
                    }
                    ok_mask[idx] = true;
                }
            }
        }

        #[cfg(target_os = "linux")]
        if let (Some((nvme, reads_ctr, bytes_ctr)), false) = (nvme_tier3, nvme_batch.is_empty()) {
            let raw_reqs: Vec<(u64, usize, *mut u8)> = nvme_batch
                .iter()
                .map(|&(_, off, len, ptr)| (off, len, ptr))
                .collect();
            if nvme.submit_batch_reads(&raw_reqs).is_ok() {
                let mut tot_bytes = 0u64;
                for &(idx, _, len, _) in &nvme_batch {
                    ok_mask[idx] = true;
                    tot_bytes += len as u64;
                }
                reads_ctr.fetch_add(nvme_batch.len() as u64, std::sync::atomic::Ordering::Relaxed);
                bytes_ctr.fetch_add(tot_bytes, std::sync::atomic::Ordering::Relaxed);
            }
        }

        ok_mask
    }

    /// Strata Engine v2 (Single-Token Cold DRAM Evaluator):
    /// Evaluates offloaded DRAM experts directly from the zero-copy mmap VRC container using
    /// pre-rotated (Clifford) or plain (Asym64) normed activations DMA'd from the GPU graph.
    ///
    /// - Reuses ONE pre-quantized AVX2 `PreparedClifford4Input` (or `block_sums` for Asym64)
    ///   across all cold misses in the layer.
    /// - Supports mixed-precision HOBBIT containers per expert (`entry.format_type`).
    /// - Accumulates deterministically into `host_out[..d]` (which is pre-zeroed by caller).
    #[allow(clippy::too_many_arguments)]
    fn eval_cold_experts_prerotated(
        l: usize,
        n_experts: usize,
        norm_slice: &[f32],
        cold_misses: &[(usize, f32)],
        ram_tier2: &[Option<Vec<u8>>],
        vrc: &crate::core::vrc::VrcAutonomousModel,
        #[cfg(target_os = "linux")] nvme_tier3: Option<NvmeTier3Ctx<'_>>,
        is_clifford3: bool,
        n_ff: usize,
        d: usize,
        versor_seed: u64,
        versor_ff: Option<&versorc_math::versor::DyadicWalshVersor>,
        host_out: &mut [f32],
    ) {
        use rayon::prelude::*;
        if cold_misses.is_empty() {
            return;
        }
        let d_padded = d.div_ceil(128) * 128;
        let ff_padded = n_ff.div_ceil(128) * 128;

        let needs_c4_prep = is_clifford3
            && cold_misses.iter().any(|&(e, _)| {
                vrc.moe_expert_entry(l, e).is_some_and(|en| {
                    en.format_type == crate::core::VRC_EXPERT_FORMAT_CLIFFORD4_DP4A
                        || en.format_type == crate::core::VRC_EXPERT_FORMAT_E8_DP4A
                })
            });
        let prep_c4_h = if needs_c4_prep {
            Some(versorc_math::quantization::PreparedClifford4Input::from_prerotated(
                &norm_slice[..d_padded],
            ))
        } else {
            None
        };
        let h_sums = if !is_clifford3 {
            Some(crate::core::gguf::block_sums(&norm_slice[..d]))
        } else {
            None
        };

        // Tier-3 NVMe async `io_uring` batch fetch into pre-allocated zero-minflt scratch slots:
        // reads all missed expert payloads in ONE `io_uring_enter` syscall without faulting
        // file-backed mmap pages (`majflt == 0`) AND without per-token mmap/munmap (`minflt ~ 0`).
        #[cfg(target_os = "linux")]
        let mut scratch_guard = nvme_tier3.map(|(_, pool, _, _)| pool.lock());
        #[cfg(target_os = "linux")]
        let mut nvme_slot_lens: Vec<Option<usize>> = vec![None; cold_misses.len()];
        #[cfg(target_os = "linux")]
        if let (Some((nvme, _, reads_ctr, bytes_ctr)), Some(ref mut pool)) =
            (nvme_tier3, &mut scratch_guard)
        {
            if pool.len() < cold_misses.len() {
                pool.resize_with(cold_misses.len(), Vec::new);
            }
            let mut reqs: Vec<(u64, usize, *mut u8)> = Vec::with_capacity(cold_misses.len());
            let mut total_req_bytes = 0u64;
            for (idx, &(expert, _)) in cold_misses.iter().enumerate() {
                if ram_tier2
                    .get(l * n_experts + expert)
                    .and_then(|o| o.as_deref())
                    .is_some()
                {
                    continue;
                }
                if let Some(entry) = vrc.moe_expert_entry(l, expert) {
                    let need = (entry.gate_bytes + entry.up_bytes + entry.down_bytes) as usize;
                    if pool[idx].len() < need {
                        pool[idx].resize(need, 0);
                    }
                    reqs.push((entry.cold_payload_offset, need, pool[idx].as_mut_ptr()));
                    total_req_bytes += need as u64;
                    nvme_slot_lens[idx] = Some(need);
                }
            }
            if !reqs.is_empty() && nvme.submit_batch_reads(&reqs).is_ok() {
                reads_ctr.fetch_add(reqs.len() as u64, std::sync::atomic::Ordering::Relaxed);
                bytes_ctr.fetch_add(total_req_bytes, std::sync::atomic::Ordering::Relaxed);
            } else {
                nvme_slot_lens.fill(None);
            }
        }
        #[cfg(target_os = "linux")]
        let pool_ref: Option<&[Vec<u8>]> = scratch_guard.as_deref().map(|v| v.as_slice());

        // When only 1..=3 cold experts miss VRAM, let each expert fan out across all Rayon cores;
        // when >= 4 cold experts miss (e.g. a sequential-overflow layer with 8 misses), run
        // experts in parallel AND let Gate/Up join across threads without over-fragmenting rows.
        let use_inner_par = cold_misses.len() <= 4;

        let eval_one = |(idx, &(expert, w)): (usize, &(usize, f32))| -> Vec<f32> {
            let mut local_out = vec![0.0f32; d];
            let Some(entry) = vrc.moe_expert_entry(l, expert) else {
                return local_out;
            };
            let tier2_opt = ram_tier2
                .get(l * n_experts + expert)
                .and_then(|o| o.as_deref());
            #[cfg(target_os = "linux")]
            let bytes_opt: Option<&[u8]> = tier2_opt
                .or_else(|| {
                    nvme_slot_lens
                        .get(idx)
                        .copied()
                        .flatten()
                        .and_then(|need| pool_ref.and_then(|p| p.get(idx)).map(|b| &b[..need]))
                })
                .or_else(|| vrc.moe_expert_bytes(l, expert));
            #[cfg(not(target_os = "linux"))]
            let bytes_opt: Option<&[u8]> = {
                let _ = idx;
                tier2_opt.or_else(|| vrc.moe_expert_bytes(l, expert))
            };
            let Some(bytes) = bytes_opt else {
                return local_out;
            };
            let g_len = entry.gate_bytes as usize;
            let u_len = entry.up_bytes as usize;
            let d_len = entry.down_bytes as usize;
            if bytes.len() < g_len + u_len + d_len {
                return local_out;
            }
            let g_bytes = &bytes[0..g_len];
            let u_bytes = &bytes[g_len..g_len + u_len];
            let d_bytes = &bytes[g_len + u_len..g_len + u_len + d_len];
            let fmt = entry.format_type;

            let mut gate = vec![0.0f32; n_ff];
            let mut up = vec![0.0f32; n_ff];
            let mut act = vec![0.0f32; n_ff];

            if fmt == crate::core::VRC_EXPERT_FORMAT_E8_DP4A {
                if let Some(ref prep_h) = prep_c4_h {
                    if use_inner_par {
                        crate::core::vrc::matvec_e8_dp4a_prepared_parallel(
                            g_bytes, n_ff, prep_h, &mut gate,
                        );
                        crate::core::vrc::matvec_e8_dp4a_prepared_parallel(
                            u_bytes, n_ff, prep_h, &mut up,
                        );
                    } else if cold_misses.len() >= 6 {
                        versorc_math::quantization::matvec_e8_dp4a_prepared(
                            g_bytes, n_ff, prep_h, &mut gate,
                        );
                        versorc_math::quantization::matvec_e8_dp4a_prepared(
                            u_bytes, n_ff, prep_h, &mut up,
                        );
                    } else {
                        rayon::join(
                            || {
                                versorc_math::quantization::matvec_e8_dp4a_prepared(
                                    g_bytes, n_ff, prep_h, &mut gate,
                                )
                            },
                            || {
                                versorc_math::quantization::matvec_e8_dp4a_prepared(
                                    u_bytes, n_ff, prep_h, &mut up,
                                )
                            },
                        );
                    }
                    for i in 0..n_ff {
                        act[i] = silu(gate[i]) * up[i];
                    }
                    let act_rot = clifford3_rotate_input(&act, versor_ff, versor_seed);
                    let prep_act =
                        versorc_math::quantization::PreparedClifford4Input::from_prerotated(
                            &act_rot,
                        );
                    if use_inner_par {
                        crate::core::vrc::matvec_e8_dp4a_prepared_parallel(
                            d_bytes,
                            d,
                            &prep_act,
                            &mut local_out,
                        );
                    } else {
                        versorc_math::quantization::matvec_e8_dp4a_prepared(
                            d_bytes,
                            d,
                            &prep_act,
                            &mut local_out,
                        );
                    }
                }
            } else if fmt == crate::core::VRC_EXPERT_FORMAT_CLIFFORD4_DP4A {
                if let Some(ref prep_h) = prep_c4_h {
                    if use_inner_par {
                        crate::core::vrc::matvec_clifford4_dp4a_prepared_parallel(
                            g_bytes, n_ff, prep_h, &mut gate,
                        );
                        crate::core::vrc::matvec_clifford4_dp4a_prepared_parallel(
                            u_bytes, n_ff, prep_h, &mut up,
                        );
                    } else if cold_misses.len() >= 6 {
                        versorc_math::quantization::matvec_clifford4_dp4a_prepared(
                            g_bytes, n_ff, prep_h, &mut gate,
                        );
                        versorc_math::quantization::matvec_clifford4_dp4a_prepared(
                            u_bytes, n_ff, prep_h, &mut up,
                        );
                    } else {
                        rayon::join(
                            || {
                                versorc_math::quantization::matvec_clifford4_dp4a_prepared(
                                    g_bytes, n_ff, prep_h, &mut gate,
                                )
                            },
                            || {
                                versorc_math::quantization::matvec_clifford4_dp4a_prepared(
                                    u_bytes, n_ff, prep_h, &mut up,
                                )
                            },
                        );
                    }
                    for i in 0..n_ff {
                        act[i] = silu(gate[i]) * up[i];
                    }
                    let act_rot = clifford3_rotate_input(&act, versor_ff, versor_seed);
                    let prep_act =
                        versorc_math::quantization::PreparedClifford4Input::from_prerotated(
                            &act_rot,
                        );
                    if use_inner_par {
                        crate::core::vrc::matvec_clifford4_dp4a_prepared_parallel(
                            d_bytes,
                            d,
                            &prep_act,
                            &mut local_out,
                        );
                    } else {
                        versorc_math::quantization::matvec_clifford4_dp4a_prepared(
                            d_bytes,
                            d,
                            &prep_act,
                            &mut local_out,
                        );
                    }
                }
            } else if crate::core::vrc::is_clifford_format(fmt) {
                let h_rot = &norm_slice[..d_padded];
                if use_inner_par {
                    crate::core::vrc::matvec_clifford_any_parallel(
                        fmt, g_bytes, n_ff, d_padded, h_rot, &mut gate,
                    );
                    crate::core::vrc::matvec_clifford_any_parallel(
                        fmt, u_bytes, n_ff, d_padded, h_rot, &mut up,
                    );
                } else {
                    rayon::join(
                        || {
                            crate::core::vrc::matvec_clifford_any_parallel(
                                fmt, g_bytes, n_ff, d_padded, h_rot, &mut gate,
                            )
                        },
                        || {
                            crate::core::vrc::matvec_clifford_any_parallel(
                                fmt, u_bytes, n_ff, d_padded, h_rot, &mut up,
                            )
                        },
                    );
                }
                for i in 0..n_ff {
                    act[i] = silu(gate[i]) * up[i];
                }
                let act_rot = clifford3_rotate_input(&act, versor_ff, versor_seed);
                crate::core::vrc::matvec_clifford_any_parallel(
                    fmt,
                    d_bytes,
                    d,
                    ff_padded,
                    &act_rot,
                    &mut local_out,
                );
            } else if let Some(ref sums) = h_sums {
                let h = &norm_slice[..d];
                crate::core::gguf::matvec_asym64(g_bytes, n_ff, d, h, sums, &mut gate);
                crate::core::gguf::matvec_asym64(u_bytes, n_ff, d, h, sums, &mut up);
                for i in 0..n_ff {
                    act[i] = silu(gate[i]) * up[i];
                }
                let act_sums = crate::core::gguf::block_sums(&act);
                crate::core::gguf::matvec_asym64(d_bytes, d, n_ff, &act, &act_sums, &mut local_out);
            }

            for val in local_out.iter_mut() {
                *val *= w;
            }
            local_out
        };

        let partials: Vec<Vec<f32>> = if cold_misses.len() == 1 {
            vec![eval_one((0, &cold_misses[0]))]
        } else {
            cold_misses.par_iter().enumerate().map(eval_one).collect()
        };

        // Deterministic accumulation order matching router Top-K order
        for p in &partials {
            for i in 0..d {
                host_out[i] += p[i];
            }
        }
    }

    /// Strata Engine v2 (Batched Prefill Cold DRAM Evaluator):
    /// Groups offloaded `(tok_idx, weight)` pairs by `expert_id` so each DRAM expert's weights
    /// are streamed from DDR5 into L2/L3 cache ONCE across all tokens in the batch selecting it.
    /// Returns the total number of cold `(tok, k)` expert evaluations performed.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn eval_cold_batch_prerotated(
        l: usize,
        batch_size: usize,
        top_k: usize,
        n_experts: usize,
        norm_slice: &[f32],
        active_experts: &[[u32; 4]],
        ram_tier2: &[Option<Vec<u8>>],
        vrc: &crate::core::vrc::VrcAutonomousModel,
        #[cfg(target_os = "linux")] nvme_tier3: Option<(
            &crate::tiering::IoUringNvmeDirectReader,
            &std::sync::atomic::AtomicU64,
            &std::sync::atomic::AtomicU64,
        )>,
        is_clifford3: bool,
        n_ff: usize,
        d: usize,
        versor_seed: u64,
        versor_ff: Option<&versorc_math::versor::DyadicWalshVersor>,
        host_add_out: &mut [f32],
    ) -> u64 {
        use rayon::prelude::*;
        let d_padded = d.div_ceil(128) * 128;
        let ff_padded = n_ff.div_ceil(128) * 128;
        let norm_stride = if is_clifford3 { d_padded } else { d };

        let mut expert_buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_experts];
        let mut tok_has_cold = vec![false; batch_size];
        let mut cold_count = 0u64;

        for (t, has_cold) in tok_has_cold.iter_mut().enumerate().take(batch_size) {
            let base = t * top_k;
            for k in 0..top_k {
                let entry = active_experts[base + k];
                if entry[0] == crate::tiering::SLOT_OFFLOAD_SENTINEL {
                    let e = entry[1] as usize;
                    let w = f32::from_bits(entry[3]);
                    if e < n_experts {
                        expert_buckets[e].push((t, w));
                        *has_cold = true;
                        cold_count += 1;
                    }
                }
            }
        }

        if cold_count == 0 {
            return 0;
        }

        let groups: Vec<(usize, Vec<(usize, f32)>)> = expert_buckets
            .into_iter()
            .enumerate()
            .filter(|(_, v)| !v.is_empty())
            .collect();

        // Pre-prepare per-token inputs ONCE across all cold experts
        let prep_c4_per_tok: Vec<Option<versorc_math::quantization::PreparedClifford4Input>> =
            if is_clifford3 {
                (0..batch_size)
                    .into_par_iter()
                    .map(|t| {
                        if tok_has_cold[t] {
                            let sl = &norm_slice[t * norm_stride..(t + 1) * norm_stride];
                            Some(
                                versorc_math::quantization::PreparedClifford4Input::from_prerotated(
                                    sl,
                                ),
                            )
                        } else {
                            None
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };

        let h_sums_per_tok: Vec<Option<Vec<f32>>> = if !is_clifford3 {
            (0..batch_size)
                .map(|t| {
                    if tok_has_cold[t] {
                        let sl = &norm_slice[t * norm_stride..t * norm_stride + d];
                        Some(crate::core::gguf::block_sums(sl))
                    } else {
                        None
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        let use_inner_par = groups.len() < 8;

        #[cfg(target_os = "linux")]
        let nvme_group_payloads: Vec<Option<Vec<u8>>> = if let Some((nvme, reads_ctr, bytes_ctr)) =
            nvme_tier3
        {
            let mut bufs: Vec<Option<Vec<u8>>> = Vec::with_capacity(groups.len());
            let mut reqs: Vec<(u64, usize, *mut u8)> = Vec::with_capacity(groups.len());
            let mut total_req_bytes = 0u64;
            for (expert, _) in &groups {
                if ram_tier2
                    .get(l * n_experts + *expert)
                    .and_then(|o| o.as_deref())
                    .is_some()
                {
                    bufs.push(None);
                    continue;
                }
                if let Some(entry) = vrc.moe_expert_entry(l, *expert) {
                    let need = (entry.gate_bytes + entry.up_bytes + entry.down_bytes) as usize;
                    let mut buf = vec![0u8; need];
                    reqs.push((entry.cold_payload_offset, need, buf.as_mut_ptr()));
                    total_req_bytes += need as u64;
                    bufs.push(Some(buf));
                } else {
                    bufs.push(None);
                }
            }
            if !reqs.is_empty() && nvme.submit_batch_reads(&reqs).is_ok() {
                reads_ctr.fetch_add(reqs.len() as u64, std::sync::atomic::Ordering::Relaxed);
                bytes_ctr.fetch_add(total_req_bytes, std::sync::atomic::Ordering::Relaxed);
                bufs
            } else {
                vec![None; groups.len()]
            }
        } else {
            vec![None; groups.len()]
        };

        // Evaluate each unique cold expert in parallel across Ryzen cores, streaming its
        // weights once across all tokens in `tok_weights`.
        let per_group_contribs: Vec<Vec<(usize, Vec<f32>)>> = groups
            .par_iter()
            .enumerate()
            .map(|(g_idx, (expert, tok_weights))| {
                let Some(entry) = vrc.moe_expert_entry(l, *expert) else {
                    return Vec::new();
                };
                let tier2_opt = ram_tier2
                    .get(l * n_experts + *expert)
                    .and_then(|o| o.as_deref());
                #[cfg(target_os = "linux")]
                let bytes_opt: Option<&[u8]> = tier2_opt
                    .or_else(|| nvme_group_payloads.get(g_idx).and_then(|o| o.as_deref()))
                    .or_else(|| vrc.moe_expert_bytes(l, *expert));
                #[cfg(not(target_os = "linux"))]
                let bytes_opt: Option<&[u8]> = {
                    let _ = g_idx;
                    tier2_opt.or_else(|| vrc.moe_expert_bytes(l, *expert))
                };
                let Some(bytes) = bytes_opt else {
                    return Vec::new();
                };
                let g_len = entry.gate_bytes as usize;
                let u_len = entry.up_bytes as usize;
                let d_len = entry.down_bytes as usize;
                if bytes.len() < g_len + u_len + d_len {
                    return Vec::new();
                }
                let g_bytes = &bytes[0..g_len];
                let u_bytes = &bytes[g_len..g_len + u_len];
                let d_bytes = &bytes[g_len + u_len..g_len + u_len + d_len];
                let fmt = entry.format_type;

                let mut gate = vec![0.0f32; n_ff];
                let mut up = vec![0.0f32; n_ff];
                let mut act = vec![0.0f32; n_ff];
                let mut contribs = Vec::with_capacity(tok_weights.len());

                for &(t, w) in tok_weights {
                    let mut local_out = vec![0.0f32; d];
                    if fmt == crate::core::VRC_EXPERT_FORMAT_E8_DP4A {
                        if let Some(Some(ref prep_h)) = prep_c4_per_tok.get(t) {
                            if use_inner_par {
                                crate::core::vrc::matvec_e8_dp4a_prepared_parallel(
                                    g_bytes, n_ff, prep_h, &mut gate,
                                );
                                crate::core::vrc::matvec_e8_dp4a_prepared_parallel(
                                    u_bytes, n_ff, prep_h, &mut up,
                                );
                            } else {
                                versorc_math::quantization::matvec_e8_dp4a_prepared(
                                    g_bytes, n_ff, prep_h, &mut gate,
                                );
                                versorc_math::quantization::matvec_e8_dp4a_prepared(
                                    u_bytes, n_ff, prep_h, &mut up,
                                );
                            }
                            for i in 0..n_ff {
                                act[i] = silu(gate[i]) * up[i];
                            }
                            let act_rot = clifford3_rotate_input(&act, versor_ff, versor_seed);
                            let prep_act =
                                versorc_math::quantization::PreparedClifford4Input::from_prerotated(
                                    &act_rot,
                                );
                            if use_inner_par {
                                crate::core::vrc::matvec_e8_dp4a_prepared_parallel(
                                    d_bytes,
                                    d,
                                    &prep_act,
                                    &mut local_out,
                                );
                            } else {
                                versorc_math::quantization::matvec_e8_dp4a_prepared(
                                    d_bytes,
                                    d,
                                    &prep_act,
                                    &mut local_out,
                                );
                            }
                        }
                    } else if fmt == crate::core::VRC_EXPERT_FORMAT_CLIFFORD4_DP4A {
                        if let Some(Some(ref prep_h)) = prep_c4_per_tok.get(t) {
                            if use_inner_par {
                                crate::core::vrc::matvec_clifford4_dp4a_prepared_parallel(
                                    g_bytes, n_ff, prep_h, &mut gate,
                                );
                                crate::core::vrc::matvec_clifford4_dp4a_prepared_parallel(
                                    u_bytes, n_ff, prep_h, &mut up,
                                );
                            } else {
                                versorc_math::quantization::matvec_clifford4_dp4a_prepared(
                                    g_bytes, n_ff, prep_h, &mut gate,
                                );
                                versorc_math::quantization::matvec_clifford4_dp4a_prepared(
                                    u_bytes, n_ff, prep_h, &mut up,
                                );
                            }
                            for i in 0..n_ff {
                                act[i] = silu(gate[i]) * up[i];
                            }
                            let act_rot = clifford3_rotate_input(&act, versor_ff, versor_seed);
                            let prep_act =
                                versorc_math::quantization::PreparedClifford4Input::from_prerotated(
                                    &act_rot,
                                );
                            if use_inner_par {
                                crate::core::vrc::matvec_clifford4_dp4a_prepared_parallel(
                                    d_bytes,
                                    d,
                                    &prep_act,
                                    &mut local_out,
                                );
                            } else {
                                versorc_math::quantization::matvec_clifford4_dp4a_prepared(
                                    d_bytes,
                                    d,
                                    &prep_act,
                                    &mut local_out,
                                );
                            }
                        }
                    } else if crate::core::vrc::is_clifford_format(fmt) {
                        let h_rot = &norm_slice[t * norm_stride..(t + 1) * norm_stride];
                        crate::core::vrc::matvec_clifford_any_parallel(
                            fmt, g_bytes, n_ff, d_padded, h_rot, &mut gate,
                        );
                        crate::core::vrc::matvec_clifford_any_parallel(
                            fmt, u_bytes, n_ff, d_padded, h_rot, &mut up,
                        );
                        for i in 0..n_ff {
                            act[i] = silu(gate[i]) * up[i];
                        }
                        let act_rot = clifford3_rotate_input(&act, versor_ff, versor_seed);
                        crate::core::vrc::matvec_clifford_any_parallel(
                            fmt,
                            d_bytes,
                            d,
                            ff_padded,
                            &act_rot,
                            &mut local_out,
                        );
                    } else if let Some(Some(ref sums)) = h_sums_per_tok.get(t) {
                        let h = &norm_slice[t * norm_stride..t * norm_stride + d];
                        crate::core::gguf::matvec_asym64(g_bytes, n_ff, d, h, sums, &mut gate);
                        crate::core::gguf::matvec_asym64(u_bytes, n_ff, d, h, sums, &mut up);
                        for i in 0..n_ff {
                            act[i] = silu(gate[i]) * up[i];
                        }
                        let act_sums = crate::core::gguf::block_sums(&act);
                        crate::core::gguf::matvec_asym64(
                            d_bytes,
                            d,
                            n_ff,
                            &act,
                            &act_sums,
                            &mut local_out,
                        );
                    }
                    for val in local_out.iter_mut() {
                        *val *= w;
                    }
                    contribs.push((t, local_out));
                }
                contribs
            })
            .collect();

        // Deterministic accumulation into `host_add_out[tok_idx * d .. (tok_idx + 1) * d]`
        for grp in &per_group_contribs {
            for (t, vec_out) in grp {
                let dst = &mut host_add_out[t * d..(t + 1) * d];
                for i in 0..d {
                    dst[i] += vec_out[i];
                }
            }
        }

        cold_count
    }

    fn vrc_expert_entry_layout(
        vrc_autonomous: &Option<Arc<crate::core::vrc::VrcAutonomousModel>>,
        vrc_model: &Option<Arc<crate::core::vrc::VrcMmapModel>>,
        l: usize,
        expert: usize,
    ) -> (u64, u64, u64, u32) {
        if let Some(ref vrc) = vrc_autonomous {
            if let Some(entry) = vrc.moe_expert_entry(l, expert) {
                return (
                    entry.gate_bytes as u64,
                    entry.up_bytes as u64,
                    entry.down_bytes as u64,
                    entry.format_type,
                );
            }
        } else if let Some(ref vrc) = vrc_model {
            if let Some(entry) = vrc.moe_expert_entry(l, expert) {
                return (
                    entry.gate_bytes as u64,
                    entry.up_bytes as u64,
                    entry.down_bytes as u64,
                    entry.format_type,
                );
            }
        }
        (0, 0, 0, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_vram_experts(
        l: usize,
        h: &[f32],
        vram_selected: &[(usize, f32)],
        store_opt: &Option<Arc<crate::tiering::PhysicalTierStore>>,
        gpu_pipeline: &Option<Arc<crate::tiering::VulkanTriAttractorPipeline>>,
        fused_moe_pipeline: &Option<Arc<crate::tiering::VramFusedMoePipeline>>,
        vrc_autonomous: &Option<Arc<crate::core::vrc::VrcAutonomousModel>>,
        vrc_model: &Option<Arc<crate::core::vrc::VrcMmapModel>>,
        n_ff: usize,
        d: usize,
        versor_seed: u64,
        vram_out: &mut [f32],
    ) {
        // Fast-path: batch all resident experts of the layer into a single Vulkan command buffer
        if let (Some(store), Some(fused_pipe)) = (store_opt, fused_moe_pipeline) {
            let mut fused_items: Vec<(u64, f32)> = Vec::with_capacity(vram_selected.len());
            let mut g_len = 0u64;
            let mut u_len = 0u64;
            let mut d_len = 0u64;
            let mut fused_quant_type = 0u32;
            let mut uniform_format = true;

            for &(expert, w) in vram_selected {
                let id = crate::tiering::BlockId::new(
                    l as u16,
                    expert as u16,
                    crate::tiering::BlockKind::RoutedExpert,
                );
                if let Some((_vram_buf, vram_offset, _vram_len)) = store.get_vram_slot_info(&id) {
                    let (gl, ul, dl, fmt) =
                        Self::vrc_expert_entry_layout(vrc_autonomous, vrc_model, l, expert);
                    let q_type = if fmt == crate::core::VRC_EXPERT_FORMAT_CLIFFORD3 {
                        6
                    } else {
                        5
                    };
                    if g_len == 0 {
                        g_len = gl;
                        u_len = ul;
                        d_len = dl;
                        fused_quant_type = q_type;
                    } else if fused_quant_type != q_type {
                        uniform_format = false;
                    }
                    fused_items.push((vram_offset, w));
                }
            }

            if !fused_items.is_empty() && g_len > 0 && uniform_format {
                let t_vram = std::time::Instant::now();
                match fused_pipe.execute_layer_fused_quant(
                    h,
                    &fused_items,
                    g_len,
                    u_len,
                    d_len,
                    d,
                    n_ff,
                    fused_quant_type,
                    versor_seed,
                    vram_out,
                ) {
                    Ok(()) => {
                        let total_dur = t_vram.elapsed();
                        let per_exp = total_dur / fused_items.len() as u32;
                        for _ in 0..fused_items.len() {
                            store.record_vram_hit(per_exp);
                        }
                        return;
                    }
                    Err(e) => {
                        eprintln!("[WARN] GPU VRAM Fused MoE failed ({}), falling back to individual dispatches", e);
                    }
                }
            }
        }

        if let (Some(store), Some(gpu_pipe)) = (store_opt, gpu_pipeline) {
            let mut h_rot_cached: Option<Vec<f32>> = None;
            let d_padded = d.div_ceil(128) * 128;
            let ff_padded = n_ff.div_ceil(128) * 128;

            for &(expert, w) in vram_selected {
                let id = crate::tiering::BlockId::new(
                    l as u16,
                    expert as u16,
                    crate::tiering::BlockKind::RoutedExpert,
                );
                if let Some((vram_buf, vram_offset, _vram_len)) = store.get_vram_slot_info(&id) {
                    let t_vram = std::time::Instant::now();
                    let (g_len, u_len, d_len, fmt) =
                        Self::vrc_expert_entry_layout(vrc_autonomous, vrc_model, l, expert);

                    if g_len > 0 {
                        let is_c3 = fmt == crate::core::VRC_EXPERT_FORMAT_CLIFFORD3;
                        let quant_type = if is_c3 { 6 } else { 5 };
                        let in_cols = if is_c3 { d_padded } else { d };
                        let ff_cols = if is_c3 { ff_padded } else { n_ff };

                        let h_vec: &[f32] = if is_c3 {
                            if h_rot_cached.is_none() {
                                let mut rot = vec![0.0f32; d_padded];
                                if let Err(e) =
                                    gpu_pipe.dispatch_clifford3_fwht(h, d, versor_seed, &mut rot)
                                {
                                    eprintln!("[WARN] GPU Clifford3 FWHT(h) failed: {}", e);
                                    continue;
                                }
                                h_rot_cached = Some(rot);
                            }
                            h_rot_cached.as_deref().unwrap_or(h)
                        } else {
                            h
                        };

                        let mut gate = vec![0.0f32; n_ff];
                        if let Err(e) = gpu_pipe.dispatch_vram_slot_gemv_quant(
                            vram_buf,
                            vram_offset,
                            g_len,
                            h_vec,
                            &mut gate,
                            in_cols,
                            n_ff,
                            1.0,
                            quant_type,
                        ) {
                            eprintln!("[WARN] GPU VRAM Gate GEMV failed: {}", e);
                        } else {
                            let mut up = vec![0.0f32; n_ff];
                            if let Err(e) = gpu_pipe.dispatch_vram_slot_gemv_quant(
                                vram_buf,
                                vram_offset + g_len,
                                u_len,
                                h_vec,
                                &mut up,
                                in_cols,
                                n_ff,
                                1.0,
                                quant_type,
                            ) {
                                eprintln!("[WARN] GPU VRAM Up GEMV failed: {}", e);
                            } else {
                                let mut act = vec![0.0f32; n_ff];
                                for i in 0..n_ff {
                                    act[i] = silu(gate[i]) * up[i];
                                }

                                let act_rot_opt = if is_c3 {
                                    let mut act_rot = vec![0.0f32; ff_padded];
                                    if let Err(e) = gpu_pipe.dispatch_clifford3_fwht(
                                        &act,
                                        n_ff,
                                        versor_seed,
                                        &mut act_rot,
                                    ) {
                                        eprintln!("[WARN] GPU Clifford3 FWHT(act) failed: {}", e);
                                        continue;
                                    }
                                    Some(act_rot)
                                } else {
                                    None
                                };
                                let act_vec = act_rot_opt.as_deref().unwrap_or(&act);

                                if let Err(e) = gpu_pipe.dispatch_vram_slot_gemv_quant(
                                    vram_buf,
                                    vram_offset + g_len + u_len,
                                    d_len,
                                    act_vec,
                                    vram_out,
                                    ff_cols,
                                    d,
                                    w,
                                    quant_type,
                                ) {
                                    eprintln!("[WARN] GPU VRAM Down GEMV failed: {}", e);
                                } else {
                                    store.record_vram_hit(t_vram.elapsed());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// `sum_i w_i * down_i(SiLU(gate_i(h)) * up_i(h))` over the routed top-k.
    /// Reuses pre-allocated scratchpad buffers (`buf_vram_sel`, `buf_dram_sel`, `buf_vram_out`,
    /// `buf_exp_out`, `buf_gate`, `buf_up`, `buf_act`) to avoid per-layer heap churn.
    fn routed_experts(
        &mut self,
        l: usize,
        h: &[f32],
        selected: &[(usize, f32)],
        out: &mut [f32],
    ) -> Result<(), String> {
        let d = self.cfg.d_model;
        let n_ff = self.cfg.d_ff_exp;
        out.fill(0.0);
        let store_opt = self.tier_store.clone();
        let h_sums = crate::core::gguf::block_sums(h);

        if self.vrc_autonomous.is_some() || self.vrc_model.is_some() {
            let mut vram_selected = std::mem::take(&mut self.buf_vram_sel);
            let mut dram_selected = std::mem::take(&mut self.buf_dram_sel);
            let mut vram_out = std::mem::take(&mut self.buf_vram_out);
            vram_selected.clear();
            dram_selected.clear();
            if vram_out.len() != d {
                vram_out.resize(d, 0.0);
            } else {
                vram_out.fill(0.0);
            }

            let hybrid_gpu_supported = !matches!(
                self.layer_quant_type,
                crate::core::VRC_TENSOR_FORMAT_CLIFFORD3_G64
                    | crate::core::VRC_TENSOR_FORMAT_CLIFFORD4_DP4A
            );
            if let (Some(_), Some(s)) = (
                self.gpu_pipeline.as_ref().filter(|_| hybrid_gpu_supported),
                &store_opt,
            ) {
                for &(expert, w) in selected {
                    let id = crate::tiering::BlockId::new(
                        l as u16,
                        expert as u16,
                        crate::tiering::BlockKind::RoutedExpert,
                    );
                    if s.get_tier(&id) == Some(crate::tiering::MemoryTier::VramHot) {
                        vram_selected.push((expert, w));
                    } else {
                        dram_selected.push((expert, w));
                    }
                }
            } else {
                dram_selected.extend_from_slice(selected);
            }

            if !vram_selected.is_empty() && !dram_selected.is_empty() {
                // Async Overlap Concurrency: Overlap GPU VRAM dispatches and host/iGPU parallel kernels
                let ((), dram_out) = rayon::join(
                    || {
                        Self::eval_vram_experts(
                            l,
                            h,
                            &vram_selected,
                            &store_opt,
                            &self.gpu_pipeline,
                            &self.fused_moe_pipeline,
                            &self.vrc_autonomous,
                            &self.vrc_model,
                            n_ff,
                            d,
                            self.versor_seed,
                            &mut vram_out,
                        );
                    },
                    || {
                        Self::eval_dram_experts_parallel(
                            l,
                            h,
                            &h_sums,
                            &dram_selected,
                            &store_opt,
                            &self.vrc_autonomous,
                            &self.vrc_model,
                            n_ff,
                            d,
                            self.versor_seed,
                            self.versor_d.as_ref(),
                            self.versor_ff_exp.as_ref(),
                        )
                    },
                );
                for i in 0..d {
                    out[i] = vram_out[i] + dram_out[i];
                }
            } else if !vram_selected.is_empty() {
                Self::eval_vram_experts(
                    l,
                    h,
                    &vram_selected,
                    &store_opt,
                    &self.gpu_pipeline,
                    &self.fused_moe_pipeline,
                    &self.vrc_autonomous,
                    &self.vrc_model,
                    n_ff,
                    d,
                    self.versor_seed,
                    &mut vram_out,
                );
                out.copy_from_slice(&vram_out);
            } else if !dram_selected.is_empty() {
                let dram_out = Self::eval_dram_experts_parallel(
                    l,
                    h,
                    &h_sums,
                    &dram_selected,
                    &store_opt,
                    &self.vrc_autonomous,
                    &self.vrc_model,
                    n_ff,
                    d,
                    self.versor_seed,
                    self.versor_d.as_ref(),
                    self.versor_ff_exp.as_ref(),
                );
                out.copy_from_slice(&dram_out);
            }

            self.buf_vram_sel = vram_selected;
            self.buf_dram_sel = dram_selected;
            self.buf_vram_out = vram_out;
            return Ok(());
        }

        // Pure GGUF Fallback (for non-VRC legacy models) — reuses pre-allocated scratchpads
        let mut exp_out = std::mem::take(&mut self.buf_exp_out);
        let mut gate = std::mem::take(&mut self.buf_gate);
        let mut up = std::mem::take(&mut self.buf_up);
        let mut act = std::mem::take(&mut self.buf_act);
        if exp_out.len() != d {
            exp_out.resize(d, 0.0);
        }
        if gate.len() != n_ff {
            gate.resize(n_ff, 0.0);
        }
        if up.len() != n_ff {
            up.resize(n_ff, 0.0);
        }
        if act.len() != n_ff {
            act.resize(n_ff, 0.0);
        }

        let res = (|| -> Result<(), String> {
            for &(expert, w) in selected {
                let (g_info, _) =
                    self.expert_view(&format!("blk.{}.ffn_gate_exps.weight", l), expert)?;
                let (u_info, _) =
                    self.expert_view(&format!("blk.{}.ffn_up_exps.weight", l), expert)?;
                let (d_info, _) =
                    self.expert_view(&format!("blk.{}.ffn_down_exps.weight", l), expert)?;

                let is_vrc = g_info.tensor_type == crate::core::vrc::VRC_EXPERT_FORMAT_ASYM64;

                let g_len = g_info.size_bytes;
                let u_len = u_info.size_bytes;
                let d_len = d_info.size_bytes;

                gate.fill(0.0);
                up.fill(0.0);
                exp_out.fill(0.0);

                if let Some(ref store) = store_opt {
                    let id = crate::tiering::BlockId::new(
                        l as u16,
                        expert as u16,
                        crate::tiering::BlockKind::RoutedExpert,
                    );
                    let _ = store.read_expert(id, &mut self.expert_scratch)?;

                    let g_bytes = &self.expert_scratch[0..g_len];
                    let u_bytes = &self.expert_scratch[g_len..g_len + u_len];
                    let d_bytes = &self.expert_scratch[g_len + u_len..g_len + u_len + d_len];

                    if is_vrc {
                        crate::core::gguf::matvec_asym64(g_bytes, n_ff, d, h, &h_sums, &mut gate);
                        crate::core::gguf::matvec_asym64(u_bytes, n_ff, d, h, &h_sums, &mut up);
                        for i in 0..n_ff {
                            act[i] = silu(gate[i]) * up[i];
                        }
                        let act_sums = crate::core::gguf::block_sums(&act);
                        crate::core::gguf::matvec_asym64(
                            d_bytes,
                            d,
                            n_ff,
                            &act,
                            &act_sums,
                            &mut exp_out,
                        );
                    } else {
                        gguf_matvec_in_place(&g_info, g_bytes, h, &mut gate, None)?;
                        gguf_matvec_in_place(&u_info, u_bytes, h, &mut up, None)?;
                        for i in 0..n_ff {
                            act[i] = silu(gate[i]) * up[i];
                        }
                        gguf_matvec_in_place(&d_info, d_bytes, &act, &mut exp_out, None)?;
                    }
                } else {
                    let (_, g_bytes) =
                        self.expert_view(&format!("blk.{}.ffn_gate_exps.weight", l), expert)?;
                    let (_, u_bytes) =
                        self.expert_view(&format!("blk.{}.ffn_up_exps.weight", l), expert)?;
                    let (_, d_bytes) =
                        self.expert_view(&format!("blk.{}.ffn_down_exps.weight", l), expert)?;

                    if is_vrc {
                        crate::core::gguf::matvec_asym64(g_bytes, n_ff, d, h, &h_sums, &mut gate);
                        crate::core::gguf::matvec_asym64(u_bytes, n_ff, d, h, &h_sums, &mut up);
                        for i in 0..n_ff {
                            act[i] = silu(gate[i]) * up[i];
                        }
                        let act_sums = crate::core::gguf::block_sums(&act);
                        crate::core::gguf::matvec_asym64(
                            d_bytes,
                            d,
                            n_ff,
                            &act,
                            &act_sums,
                            &mut exp_out,
                        );
                    } else {
                        gguf_matvec_in_place(&g_info, g_bytes, h, &mut gate, None)?;
                        gguf_matvec_in_place(&u_info, u_bytes, h, &mut up, None)?;
                        for i in 0..n_ff {
                            act[i] = silu(gate[i]) * up[i];
                        }
                        gguf_matvec_in_place(&d_info, d_bytes, &act, &mut exp_out, None)?;
                    }
                }

                for i in 0..d {
                    out[i] += w * exp_out[i];
                }
            }
            Ok(())
        })();

        self.buf_exp_out = exp_out;
        self.buf_gate = gate;
        self.buf_up = up;
        self.buf_act = act;
        res
    }

    /// Full forward for one token at `pos`; leaves the result in `self.logits`.
    pub fn forward(&mut self, token: u32, pos: usize) -> Result<(), String> {
        self.forward_with_logits(token, pos, true)
    }

    /// Forward pass for one token at `pos`. When `compute_logits` is false (e.g. intermediate
    /// prompt prefill tokens), skips the final output_norm and 50,304-row LM Head projection.
    pub fn forward_with_logits(
        &mut self,
        token: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<(), String> {
        let d = self.cfg.d_model;
        let kv_dim = self.cfg.kv_dim();
        let n_layers = self.cfg.n_layers;
        let hd = self.cfg.head_dim;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;

        // Maintain physical 1:1 KV cache token map
        if pos <= self.kv_tokens.len() {
            self.kv_tokens.truncate(pos);
        } else {
            self.kv_tokens.resize(pos, 0);
        }
        self.kv_tokens.push(token);

        // 100% VRAM & Strata v2 Partial-VRAM Full-Model Fast Path
        let mut fast_path_rebalance = false;
        let mut fast_path_done = false;
        if self.gpu_pipeline.is_some()
            && self.fused_moe_pipeline.is_some()
            && self.dispatcher.is_none()
            && !ds_nokv_enabled()
        {
            if let (Some(ref full_pipe), Some(ref vrc)) =
                (&self.full_model_pipeline, &self.vrc_autonomous)
            {
                if pos < full_pipe.cfg.max_seq_len {
                    let raw_emb = if !self.token_embd_ram.is_empty() {
                        self.token_embd_ram.as_slice()
                    } else {
                        vrc.token_embd_bytes()
                    };
                    let bpr = d * 2; // FP16
                    let rows = vrc.header.vocab_size as usize;
                    let tid = (token as usize).min(rows.saturating_sub(1));
                    let chunk = &raw_emb[tid * bpr..(tid + 1) * bpr];
                    dequantize_tensor_chunk_into(1, chunk, d, &mut self.buf_x)?;
                    if self.cfg.embedding_scale != 1.0 {
                        for v in self.buf_x.iter_mut() {
                            *v *= self.cfg.embedding_scale;
                        }
                    }

                    if compute_logits && self.logits.len() != rows {
                        self.logits.resize(rows, 0.0);
                    }

                    let t_gpu = Instant::now();
                    let mut dram_hits_total = 0u64;
                    let mut dram_dur_total = std::time::Duration::ZERO;
                    if full_pipe.has_offloaded_experts {
                        let is_c3 = full_pipe.cfg.is_clifford3;
                        let n_ff_exp = self.cfg.d_ff_exp;
                        let v_seed = self.versor_seed;
                        let v_ff = self.versor_ff_exp.as_ref();
                        let igpu_cold = self.igpu_cold_moe.as_deref();
                        let igpu_alt = self.igpu_cold_moe_alt.as_deref();
                        let ram_tier2 = self.ram_tier2_experts.as_slice();
                        let n_experts_cfg = self.cfg.n_experts;
                        #[cfg(target_os = "linux")]
                        let nvme_tier3 = self.nvme_tier3_reader.as_deref().map(|r| {
                            (
                                r,
                                &self.nvme_tier3_scratch,
                                &self.nvme_tier3_reads,
                                &self.nvme_tier3_bytes,
                            )
                        });
                        #[cfg(target_os = "linux")]
                        let nvme_stage = self.nvme_tier3_reader.as_deref().map(|r| {
                            (r, &self.nvme_tier3_reads, &self.nvme_tier3_bytes)
                        });
                        let mut fallback_misses: Vec<(usize, f32)> = Vec::with_capacity(16);
                        let mut uma_hits_tok: u32 = 0;
                        static PROFILE_STAGE_DEC: std::sync::OnceLock<bool> =
                            std::sync::OnceLock::new();
                        let stage_prof_dec = *PROFILE_STAGE_DEC.get_or_init(|| {
                            std::env::var("VERSORC_STAGE_PROFILE")
                                .is_ok_and(|v| !v.is_empty() && v != "0")
                        });
                        let mut st_igpu_ns: u64 = 0;
                        let mut st_cpu_fb_ns: u64 = 0;
                        let mut st_staged_hits: u32 = 0;
                        let mut st_cpu_fb_hits: u32 = 0;
                        let mut st_cpu_fb_layer_mask: u64 = 0;
                        let nvme_bytes_start = self
                            .nvme_tier3_bytes
                            .load(std::sync::atomic::Ordering::Relaxed);
                        full_pipe.forward_full_token_hybrid(
                            &self.buf_x,
                            pos,
                            compute_logits,
                            &mut self.logits,
                            &mut self.buf_trace_ids,
                            None,
                            |l, norm_slice, cold_misses, host_out| {
                                let t_cold = Instant::now();
                                let layer_fmt = vrc
                                    .moe_expert_entry(l, 0)
                                    .map(|en| en.format_type)
                                    .unwrap_or(0);
                                let active_igpu = match (igpu_cold, igpu_alt) {
                                    (_, Some(alt)) if alt.cfg.quant_type == layer_fmt => Some(alt),
                                    (Some(prim), _) => Some(prim),
                                    (None, Some(alt)) => Some(alt),
                                    (None, None) => None,
                                };
                                if let Some(igpu_pipe) = active_igpu {
                                    let igpu_qtype = igpu_pipe.cfg.quant_type;
                                    let t_ig = if stage_prof_dec {
                                        Some(Instant::now())
                                    } else {
                                        None
                                    };
                                    let res_ig = igpu_pipe.eval_cold_token_with_staging(
                                        l,
                                        norm_slice,
                                        cold_misses,
                                        host_out,
                                        &mut fallback_misses,
                                        |reqs| {
                                            Self::stage_overflow_experts_into_uma(
                                                l,
                                                n_experts_cfg,
                                                igpu_qtype,
                                                reqs,
                                                ram_tier2,
                                                vrc,
                                                #[cfg(target_os = "linux")]
                                                nvme_stage,
                                            )
                                        },
                                    );
                                    if let Some(t0) = t_ig {
                                        st_igpu_ns += t0.elapsed().as_nanos() as u64;
                                    }
                                    match res_ig {
                                        Ok((n_uma, n_staged)) => {
                                            uma_hits_tok += (n_uma + n_staged) as u32;
                                            st_staged_hits += n_staged as u32;
                                            if !fallback_misses.is_empty() {
                                                let t_fb = if stage_prof_dec {
                                                    Some(Instant::now())
                                                } else {
                                                    None
                                                };
                                                Self::eval_cold_experts_prerotated(
                                                    l,
                                                    n_experts_cfg,
                                                    norm_slice,
                                                    &fallback_misses,
                                                    ram_tier2,
                                                    vrc,
                                                    #[cfg(target_os = "linux")]
                                                    nvme_tier3,
                                                    is_c3,
                                                    n_ff_exp,
                                                    d,
                                                    v_seed,
                                                    v_ff,
                                                    host_out,
                                                );
                                                if let Some(t0) = t_fb {
                                                    st_cpu_fb_ns += t0.elapsed().as_nanos() as u64;
                                                    st_cpu_fb_hits += fallback_misses.len() as u32;
                                                    if l < 64 {
                                                        st_cpu_fb_layer_mask |= 1u64 << l;
                                                    }
                                                }
                                            }
                                        }
                                        Err(_) => {
                                            let t_fb = if stage_prof_dec {
                                                Some(Instant::now())
                                            } else {
                                                None
                                            };
                                            Self::eval_cold_experts_prerotated(
                                                l,
                                                n_experts_cfg,
                                                norm_slice,
                                                cold_misses,
                                                ram_tier2,
                                                vrc,
                                                #[cfg(target_os = "linux")]
                                                nvme_tier3,
                                                is_c3,
                                                n_ff_exp,
                                                d,
                                                v_seed,
                                                v_ff,
                                                host_out,
                                            );
                                            if let Some(t0) = t_fb {
                                                st_cpu_fb_ns += t0.elapsed().as_nanos() as u64;
                                                st_cpu_fb_hits += cold_misses.len() as u32;
                                                if l < 64 {
                                                    st_cpu_fb_layer_mask |= 1u64 << l;
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    Self::eval_cold_experts_prerotated(
                                        l,
                                        n_experts_cfg,
                                        norm_slice,
                                        cold_misses,
                                        ram_tier2,
                                        vrc,
                                        #[cfg(target_os = "linux")]
                                        nvme_tier3,
                                        is_c3,
                                        n_ff_exp,
                                        d,
                                        v_seed,
                                        v_ff,
                                        host_out,
                                    );
                                }
                                dram_hits_total += cold_misses.len() as u64;
                                dram_dur_total += t_cold.elapsed();
                            },
                        )?;
                        let nvme_bytes_tok = self
                            .nvme_tier3_bytes
                            .load(std::sync::atomic::Ordering::Relaxed)
                            .saturating_sub(nvme_bytes_start);
                        let igpu_ns = igpu_cold
                            .map(|p| p.take_accumulated_gpu_shader_ns())
                            .unwrap_or(0)
                            + igpu_alt
                                .map(|p| p.take_accumulated_gpu_shader_ns())
                                .unwrap_or(0);
                        if stage_prof_dec && (pos % 8 == 7 || pos < 4) {
                            let fb_layers: Vec<usize> = (0..64)
                                .filter(|&bit| (st_cpu_fb_layer_mask & (1u64 << bit)) != 0)
                                .collect();
                            eprintln!(
                                "[STAGE_COLD_DEC pos={:5}] igpu_wall={:5.2}ms (igpu_hw={:5.2}ms, uma={}, staged={}) | cpu_avx2_fb={:5.2}ms (hits={}, layers={:?})",
                                pos,
                                st_igpu_ns as f64 * 1e-6,
                                igpu_ns as f64 * 1e-6,
                                uma_hits_tok.saturating_sub(st_staged_hits),
                                st_staged_hits,
                                st_cpu_fb_ns as f64 * 1e-6,
                                st_cpu_fb_hits,
                                fb_layers,
                            );
                        }
                        full_pipe.attach_last_cold_tier_metrics(
                            igpu_ns,
                            uma_hits_tok,
                            nvme_bytes_tok,
                        );
                    } else {
                        full_pipe.forward_full_token(
                            &self.buf_x,
                            pos,
                            compute_logits,
                            &mut self.logits,
                            &mut self.buf_trace_ids,
                        )?;
                    }
                    let gpu_dur = t_gpu.elapsed();

                    if compute_logits && self.cfg.logit_scale != 1.0 && self.cfg.logit_scale > 0.0 {
                        let inv_logit_scale = 1.0 / self.cfg.logit_scale;
                        for l in self.logits.iter_mut() {
                            *l *= inv_logit_scale;
                        }
                    }

                    let total_active = (n_layers * self.cfg.top_k) as u64;
                    let vram_hits = total_active.saturating_sub(dram_hits_total);
                    if let Some(ref store) = self.tier_store {
                        if vram_hits > 0 {
                            let per_exp = gpu_dur / (vram_hits as u32);
                            store.record_vram_hits_batch(vram_hits, per_exp);
                        }
                        if dram_hits_total > 0 {
                            let per_cold = dram_dur_total / (dram_hits_total as u32);
                            for _ in 0..dram_hits_total {
                                store.record_dram_hit(per_cold);
                            }
                        }
                    }
                    self.pool_hits += total_active;

                    let n_experts = self.cfg.n_experts;
                    let has_freq = self.zipf_expert_freq.len() >= n_layers * n_experts;
                    for l in 0..n_layers {
                        let base = l * self.cfg.top_k;
                        for k in 0..self.cfg.top_k {
                            let e = self.buf_trace_ids[base + k] as usize;
                            self.expert_trace.push((l, e));
                            if has_freq && e < n_experts {
                                let idx = l * n_experts + e;
                                self.zipf_expert_freq[idx] =
                                    self.zipf_expert_freq[idx].saturating_add(1);
                            }
                        }
                    }
                    if full_pipe.has_offloaded_experts {
                        self.zipf_tokens_seen += 1;
                        if self.zipf_tokens_seen >= self.zipf_next_rebalance {
                            fast_path_rebalance = true;
                        }
                    }
                    fast_path_done = true;
                }
            }
        }
        if fast_path_done {
            if fast_path_rebalance {
                let _ = self.rebalance_vram_zipf();
            }
            return Ok(());
        }

        // Reuse pre-allocated scratchpad buffers (zero heap allocation in steady-state decode)
        let mut x = std::mem::take(&mut self.buf_x);
        let mut normed = std::mem::take(&mut self.buf_normed);
        let mut q = std::mem::take(&mut self.buf_q);
        let mut k = std::mem::take(&mut self.buf_k);
        let mut v = std::mem::take(&mut self.buf_v);
        let mut ctx = std::mem::take(&mut self.buf_ctx);
        let mut proj = std::mem::take(&mut self.buf_proj);
        let mut ffn = std::mem::take(&mut self.buf_ffn);
        let mut y_shared = std::mem::take(&mut self.buf_y_shared);
        let mut y_moe = std::mem::take(&mut self.buf_y_moe);
        let mut scores = std::mem::take(&mut self.buf_scores);

        let q_dim = nh * hd;
        if x.len() != d { x.resize(d, 0.0); } else { x.fill(0.0); }
        if normed.len() != d { normed.resize(d, 0.0); }
        if q.len() != q_dim { q.resize(q_dim, 0.0); }
        if k.len() != kv_dim { k.resize(kv_dim, 0.0); }
        if v.len() != kv_dim { v.resize(kv_dim, 0.0); }
        if ctx.len() != q_dim { ctx.resize(q_dim, 0.0); }
        if proj.len() != d { proj.resize(d, 0.0); }
        if ffn.len() != d { ffn.resize(d, 0.0); }
        if y_shared.len() != d { y_shared.resize(d, 0.0); }
        if y_moe.len() != d { y_moe.resize(d, 0.0); }
        if scores.len() < pos + 1 {
            scores.resize(pos + 1, 0.0);
        }

        let res = (|| -> Result<(), String> {
        // 1. embedding row
        if let Some(ref vrc) = self.vrc_autonomous {
            let raw_emb = vrc.token_embd_bytes();
            let bpr = d * 2; // FP16
            let rows = vrc.header.vocab_size as usize;
            let tid = (token as usize).min(rows.saturating_sub(1));
            let chunk = &raw_emb[tid * bpr..(tid + 1) * bpr];
            dequantize_tensor_chunk_into(1, chunk, d, &mut x)?;
        } else {
            let (emb_info, emb_raw) = self.tensor("token_embd.weight")?;
            let rows = emb_info.dims[1] as usize;
            let tid = (token as usize).min(rows.saturating_sub(1));
            let bpr = emb_raw.len() / rows;
            dequantize_tensor_chunk_into(
                emb_info.tensor_type,
                &emb_raw[tid * bpr..(tid + 1) * bpr],
                d,
                &mut x,
            )?;
        }

        if self.cfg.embedding_scale != 1.0 {
            for val in x.iter_mut() {
                *val *= self.cfg.embedding_scale;
            }
        }

        if self.prefetch {
            for l in self.cfg.n_dense_layers..n_layers {
                let ids = self.prev_routing[l].clone();
                self.prefetch_experts(l, &ids);
            }
        }

        let has_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let nokv = ds_nokv_enabled();
        let diag = ds_diag_enabled();
        let scores_active = &mut scores[..=pos];
        for l in 0..n_layers {
            // ---- attention
            if let Some(ref vrc) = self.vrc_autonomous {
                let an_w = vrc
                    .layer_attn_norm(l)
                    .ok_or("Missing layer attn_norm in vrc")?;
                rms_norm(&x, an_w, self.cfg.eps, &mut normed);

                let q_bytes = vrc.layer_attn_q(l).ok_or("Missing layer attn_q in vrc")?;
                let k_bytes = vrc.layer_attn_k(l).ok_or("Missing layer attn_k in vrc")?;
                let v_bytes = vrc.layer_attn_v(l).ok_or("Missing layer attn_v in vrc")?;

                let attn_fmt = vrc
                    .layer_descriptor(l)
                    .map(|desc| desc.format_flags)
                    .unwrap_or(self.layer_quant_type);
                if crate::core::vrc::is_clifford_format(attn_fmt) {
                    let normed_rot =
                        clifford3_rotate_input(&normed, self.versor_d.as_ref(), self.versor_seed);
                    let d_padded = d.div_ceil(128) * 128;
                    crate::core::vrc::matvec_clifford_any_parallel(
                        attn_fmt,
                        q_bytes,
                        nh * hd,
                        d_padded,
                        &normed_rot,
                        &mut q,
                    );
                    crate::core::vrc::matvec_clifford_any_parallel(
                        attn_fmt,
                        k_bytes,
                        nkv * hd,
                        d_padded,
                        &normed_rot,
                        &mut k,
                    );
                    crate::core::vrc::matvec_clifford_any_parallel(
                        attn_fmt,
                        v_bytes,
                        nkv * hd,
                        d_padded,
                        &normed_rot,
                        &mut v,
                    );
                } else {
                    let normed_sums = crate::core::gguf::block_sums(&normed);
                    crate::core::gguf::matvec_asym64(
                        q_bytes,
                        nh * hd,
                        d,
                        &normed,
                        &normed_sums,
                        &mut q,
                    );
                    crate::core::gguf::matvec_asym64(
                        k_bytes,
                        nkv * hd,
                        d,
                        &normed,
                        &normed_sums,
                        &mut k,
                    );
                    crate::core::gguf::matvec_asym64(
                        v_bytes,
                        nkv * hd,
                        d,
                        &normed,
                        &normed_sums,
                        &mut v,
                    );
                }
            } else {
                let (_, an) = self.tensor(&format!("blk.{}.attn_norm.weight", l))?;
                let an_w = self.dequant_norm(an, d)?;
                rms_norm(&x, &an_w, self.cfg.eps, &mut normed);

                self.matvec(&format!("blk.{}.attn_q.weight", l), &normed, &mut q)?;
                self.matvec(&format!("blk.{}.attn_k.weight", l), &normed, &mut k)?;
                self.matvec(&format!("blk.{}.attn_v.weight", l), &normed, &mut v)?;
            }

            if let Some(ref qn) = self.q_norms[l] {
                if qn.len() == hd {
                    for h in 0..nh {
                        rms_norm_in_place(&mut q[h * hd..(h + 1) * hd], qn, self.cfg.eps);
                    }
                } else if qn.len() >= q.len() {
                    let q_len = q.len();
                    rms_norm_in_place(&mut q, &qn[..q_len], self.cfg.eps);
                }
            }
            if let Some(ref kn) = self.k_norms[l] {
                if kn.len() == hd {
                    for h in 0..nkv {
                        rms_norm_in_place(&mut k[h * hd..(h + 1) * hd], kn, self.cfg.eps);
                    }
                } else if kn.len() >= k.len() {
                    let k_len = k.len();
                    rms_norm_in_place(&mut k, &kn[..k_len], self.cfg.eps);
                }
            }

            self.rope(&mut q, nh, pos);
            self.rope(&mut k, nkv, pos);

            if self.k_cache.len() < self.cfg.n_layers {
                self.k_cache = vec![vec![0.0f32; self.max_ctx * kv_dim]; self.cfg.n_layers];
                self.v_cache = vec![vec![0.0f32; self.max_ctx * kv_dim]; self.cfg.n_layers];
            }
            let kc = &mut self.k_cache[l];
            let vc = &mut self.v_cache[l];
            kc[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
            vc[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);

            ctx.fill(0.0);
            let scale = self
                .cfg
                .attention_scale
                .unwrap_or_else(|| 1.0 / (hd as f32).sqrt());
            let attend_to = if nokv { pos } else { 0 };
            let gqa_ratio = (nh / nkv).max(1);
            for h in 0..nh {
                let kvh = h / gqa_ratio;
                let qb = h * hd;
                for (rel_t, score_slot) in scores_active[attend_to..=pos].iter_mut().enumerate() {
                    let t = attend_to + rel_t;
                    let kb = t * kv_dim + kvh * hd;
                    #[cfg(target_arch = "x86_64")]
                    let s = if has_avx2_fma && hd == 128 {
                        unsafe { dot_f32_128_avx2(q.as_ptr().add(qb), kc.as_ptr().add(kb)) }
                    } else if has_avx2_fma && hd == 64 {
                        unsafe { dot_f32_64_avx2(q.as_ptr().add(qb), kc.as_ptr().add(kb)) }
                    } else {
                        let mut sum = 0.0f32;
                        for i in 0..hd {
                            sum += q[qb + i] * kc[kb + i];
                        }
                        sum
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let s = {
                        let mut sum = 0.0f32;
                        for i in 0..hd {
                            sum += q[qb + i] * kc[kb + i];
                        }
                        sum
                    };
                    *score_slot = s * scale;
                }
                for s in scores_active.iter_mut().take(attend_to) {
                    *s = f32::NEG_INFINITY;
                }
                let mx = scores_active.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in scores_active.iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let inv = 1.0 / sum;
                for (rel_t, &score) in scores_active[attend_to..=pos].iter().enumerate() {
                    let t = attend_to + rel_t;
                    let p = score * inv;
                    let vb = t * kv_dim + kvh * hd;
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2_fma && hd == 128 {
                        unsafe {
                            saxpy_f32_128_avx2(ctx.as_mut_ptr().add(qb), vc.as_ptr().add(vb), p)
                        };
                    } else if has_avx2_fma && hd == 64 {
                        unsafe {
                            saxpy_f32_64_avx2(ctx.as_mut_ptr().add(qb), vc.as_ptr().add(vb), p)
                        };
                    } else {
                        for i in 0..hd {
                            ctx[qb + i] += p * vc[vb + i];
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    for i in 0..hd {
                        ctx[qb + i] += p * vc[vb + i];
                    }
                }
            }

            if let Some(ref vrc) = self.vrc_autonomous {
                let out_bytes = vrc
                    .layer_attn_out(l)
                    .ok_or("Missing layer attn_out in vrc")?;
                let out_fmt = vrc
                    .layer_descriptor(l)
                    .map(|desc| desc.format_flags)
                    .unwrap_or(self.layer_quant_type);
                if crate::core::vrc::is_clifford_format(out_fmt) {
                    let ctx_rot = clifford3_rotate_input(
                        &ctx,
                        self.versor_attn_ctx.as_ref(),
                        self.versor_seed,
                    );
                    let ctx_padded = (nh * hd).div_ceil(128) * 128;
                    crate::core::vrc::matvec_clifford_any_parallel(
                        out_fmt, out_bytes, d, ctx_padded, &ctx_rot, &mut proj,
                    );
                } else {
                    let ctx_sums = crate::core::gguf::block_sums(&ctx);
                    crate::core::gguf::matvec_asym64(
                        out_bytes,
                        d,
                        nh * hd,
                        &ctx,
                        &ctx_sums,
                        &mut proj,
                    );
                }
            } else {
                self.matvec(&format!("blk.{}.attn_output.weight", l), &ctx, &mut proj)?;
            }
            for i in 0..d {
                x[i] += proj[i] * self.cfg.residual_scale;
            }

            // ---- FFN
            if let Some(ref vrc) = self.vrc_autonomous {
                let fn_w = vrc
                    .layer_ffn_norm(l)
                    .ok_or("Missing layer ffn_norm in vrc")?;
                rms_norm(&x, fn_w, self.cfg.eps, &mut normed);
            } else {
                let (_, fnw) = self.tensor(&format!("blk.{}.ffn_norm.weight", l))?;
                let fn_w = self.dequant_norm(fnw, d)?;
                rms_norm(&x, &fn_w, self.cfg.eps, &mut normed);
            }

            if diag && (l == 0 || l == 14 || l == 27) {
                let n: f32 = x.iter().map(|val| val * val).sum::<f32>().sqrt();
                eprintln!("  [diag] pos {} layer {} |x|_2 = {:.4}", pos, l, n);
            }
            if self.prefetch && l + 1 < n_layers {
                let next = l + 1;
                let draft_state = match self.tensor(&format!("blk.{}.ffn_norm.weight", next)) {
                    Ok((_, raw)) => match self.dequant_norm(raw, d) {
                        Ok(w) => {
                            let mut tmp = vec![0.0f32; d];
                            rms_norm(&x, &w, self.cfg.eps, &mut tmp);
                            Some(tmp)
                        }
                        Err(_) => None,
                    },
                    Err(_) => None,
                };
                if let Some(state) = draft_state {
                    if let Ok((r_info, r_raw)) =
                        self.tensor(&format!("blk.{}.ffn_gate_inp.weight", next))
                    {
                        let rows_n = r_info.dims[1] as usize;
                        let router: &[f32] = unsafe {
                            std::slice::from_raw_parts(r_raw.as_ptr() as *const f32, rows_n * d)
                        };
                        if let Ok(draft) = route_topk_with_norm(
                            router,
                            rows_n,
                            d,
                            &state,
                            self.cfg.top_k,
                            self.cfg.norm_topk_prob,
                        ) {
                            let ids: Vec<usize> = draft.iter().map(|(e, _)| *e).collect();
                            self.prefetch_experts(next, &ids);
                            self.draft_pred[next] = ids;
                        }
                    }
                }
            }

            if l < self.cfg.n_dense_layers {
                self.dense_ffn(l, &normed, &mut ffn)?;
                for i in 0..d {
                    x[i] += ffn[i] * self.cfg.residual_scale;
                }
            } else {
                y_shared.fill(0.0);
                if self.cfg.n_shared > 0 {
                    self.shared_experts(l, &normed, &mut y_shared)?;
                }

                let selected = if let Some(ref vrc) = self.vrc_autonomous {
                    let r_bytes = vrc
                        .moe_router_bytes(l)
                        .ok_or("Missing router in autonomous vrc")?;
                    let rows_n = self.cfg.n_experts;
                    let router: &[f32] = unsafe {
                        std::slice::from_raw_parts(r_bytes.as_ptr() as *const f32, rows_n * d)
                    };
                    route_topk_with_norm(
                        router,
                        rows_n,
                        d,
                        &normed,
                        self.cfg.top_k,
                        self.cfg.norm_topk_prob,
                    )?
                } else if let Some(ref vrc) = self.vrc_model {
                    if let Some(r_bytes) = vrc.moe_router_bytes(l) {
                        if !r_bytes.is_empty() {
                            let rows_n = self.cfg.n_experts;
                            let router: &[f32] = unsafe {
                                std::slice::from_raw_parts(
                                    r_bytes.as_ptr() as *const f32,
                                    rows_n * d,
                                )
                            };
                            route_topk_with_norm(
                                router,
                                rows_n,
                                d,
                                &normed,
                                self.cfg.top_k,
                                self.cfg.norm_topk_prob,
                            )?
                        } else {
                            let router_name = format!("blk.{}.ffn_gate_inp.weight", l);
                            let (r_info, r_raw) = self.tensor(&router_name)?;
                            let rows_n = r_info.dims[1] as usize;
                            let router: &[f32] = unsafe {
                                std::slice::from_raw_parts(r_raw.as_ptr() as *const f32, rows_n * d)
                            };
                            route_topk_with_norm(
                                router,
                                rows_n,
                                d,
                                &normed,
                                self.cfg.top_k,
                                self.cfg.norm_topk_prob,
                            )?
                        }
                    } else {
                        let router_name = format!("blk.{}.ffn_gate_inp.weight", l);
                        let (r_info, r_raw) = self.tensor(&router_name)?;
                        let rows_n = r_info.dims[1] as usize;
                        let router: &[f32] = unsafe {
                            std::slice::from_raw_parts(r_raw.as_ptr() as *const f32, rows_n * d)
                        };
                        route_topk_with_norm(
                            router,
                            rows_n,
                            d,
                            &normed,
                            self.cfg.top_k,
                            self.cfg.norm_topk_prob,
                        )?
                    }
                } else {
                    let router_name = format!("blk.{}.ffn_gate_inp.weight", l);
                    let (r_info, r_raw) = self.tensor(&router_name)?;
                    let rows_n = r_info.dims[1] as usize;
                    let router: &[f32] = unsafe {
                        std::slice::from_raw_parts(r_raw.as_ptr() as *const f32, rows_n * d)
                    };
                    route_topk_with_norm(
                        router,
                        rows_n,
                        d,
                        &normed,
                        self.cfg.top_k,
                        self.cfg.norm_topk_prob,
                    )?
                };

                let ids: Vec<usize> = selected.iter().map(|(e, _)| *e).collect();
                self.prev_routing[l].clear();
                self.prev_routing[l].extend_from_slice(&ids);
                if self.draft_pred[l].len() == ids.len() {
                    let hits = self.draft_pred[l]
                        .iter()
                        .filter(|d_id| ids.contains(d_id))
                        .count() as u64;
                    self.recall_hits[l] += hits;
                    self.recall_total[l] += ids.len() as u64;
                }
                let plan = self.placement.as_mut().map(|p| {
                    let keys: Vec<(ExpertKey, f32)> = selected
                        .iter()
                        .map(|(e, w)| (ExpertKey::new(l, *e), *w))
                        .collect();
                    p.plan_and_record(pos as u64, &keys)
                });
                self.prefetch_experts(l, &ids);
                if let Some(ref p) = plan {
                    self.pool_hits += p.hits.len() as u64;
                    self.pool_fetches += p.fetch.len() as u64;
                }

                if let Some(ref mut gov) = self.tier_governor {
                    let block_ids: Vec<crate::tiering::BlockId> = ids
                        .iter()
                        .map(|&e| {
                            crate::tiering::BlockId::new(
                                l as u16,
                                e as u16,
                                crate::tiering::BlockKind::RoutedExpert,
                            )
                        })
                        .collect();
                    let transitions = gov.advance_tick(&block_ids);
                    self.tier_transitions += transitions.len() as u64;

                    if self.vrc_autonomous.is_none() {
                        if let Some(ref store) = self.tier_store {
                            for tr in &transitions {
                                let _ = store.demote_block(tr.id, tr.to);
                            }
                        }
                    }
                }

                y_moe.fill(0.0);

                let mut local_selected: [(usize, f32); crate::runtime::moe_distributed::MAX_TOP_K] =
                    [(0, 0.0); crate::runtime::moe_distributed::MAX_TOP_K];
                let mut n_local = 0;
                let mut remote_selected: [(usize, f32); crate::runtime::moe_distributed::MAX_TOP_K] =
                    [(0, 0.0); crate::runtime::moe_distributed::MAX_TOP_K];
                let mut n_remote = 0;

                let has_remote = if let Some(ref disp) = self.dispatcher {
                    for &(expert, w) in &selected {
                        if !disp.shard_map.is_local(l, expert) {
                            if n_remote < crate::runtime::moe_distributed::MAX_TOP_K {
                                remote_selected[n_remote] = (expert, w);
                                n_remote += 1;
                            }
                        } else if n_local < crate::runtime::moe_distributed::MAX_TOP_K {
                            local_selected[n_local] = (expert, w);
                            n_local += 1;
                        }
                    }
                    n_remote > 0
                } else {
                    false
                };

                let normed_ref: &[f32] = &normed;

                if has_remote {
                    let disp_opt = self.dispatcher.take();
                    let (local_res, (remote_res, disp_restored)) = rayon::join(
                        || {
                            self.routed_experts(
                                l,
                                normed_ref,
                                &local_selected[..n_local],
                                &mut y_moe,
                            )
                        },
                        move || {
                            let mut disp = disp_opt;
                            let res = if let Some(ref mut d_engine) = disp {
                                d_engine.dispatch_remote(
                                    l,
                                    normed_ref,
                                    &remote_selected[..n_remote],
                                )
                            } else {
                                Ok(0.0)
                            };
                            (res, disp)
                        },
                    );
                    self.dispatcher = disp_restored;
                    local_res?;
                    let failed_remote_w = remote_res?;

                    if let Some(ref disp) = self.dispatcher {
                        for (dst, &src) in y_moe.iter_mut().zip(disp.remote_lane[..d].iter()) {
                            *dst += src;
                        }
                    }

                    if failed_remote_w > 0.0 && failed_remote_w < 1.0 {
                        let factor = 1.0 / (1.0 - failed_remote_w);
                        crate::tiering::scale_slice_simd(&mut y_moe, factor);
                    }
                } else {
                    self.routed_experts(l, normed_ref, &selected, &mut y_moe)?;
                }

                for i in 0..d {
                    x[i] +=
                        (y_shared[i] + self.cfg.routed_scale * y_moe[i]) * self.cfg.residual_scale;
                }

                self.expert_trace
                    .extend(selected.iter().map(|(e, _)| (l, *e)));
            }
        }

        if !compute_logits {
            return Ok(());
        }

        // ---- final norm + lm head
        if let Some(ref vrc) = self.vrc_autonomous {
            let on_w = vrc.output_norm_floats();
            rms_norm(&x, on_w, self.cfg.eps, &mut normed);

            let n_vocab = vrc.header.vocab_size as usize;
            if self.logits.len() != n_vocab {
                self.logits.resize(n_vocab, 0.0);
            }
            let out_bytes = vrc.output_weight_bytes();
            let embd_format = vrc.global_tensors.output_format;
            if embd_format == crate::core::vrc::VRC_TENSOR_FORMAT_ASYM64 {
                let normed_sums = crate::core::gguf::block_sums(&normed);
                crate::core::gguf::matvec_asym64(
                    out_bytes,
                    n_vocab,
                    d,
                    &normed,
                    &normed_sums,
                    &mut self.logits,
                );
            } else if crate::core::vrc::is_clifford_format(embd_format) {
                let normed_rot =
                    clifford3_rotate_input(&normed, self.versor_d.as_ref(), self.versor_seed);
                let d_padded = d.div_ceil(128) * 128;
                crate::core::vrc::matvec_clifford_any_parallel(
                    embd_format,
                    out_bytes,
                    n_vocab,
                    d_padded,
                    &normed_rot,
                    &mut self.logits,
                );
            } else if embd_format == crate::core::vrc::VRC_TENSOR_FORMAT_FP16 {
                let u16_slice: &[u16] = bytemuck::try_cast_slice(out_bytes)
                    .map_err(|e| format!("FP16 output.weight alignment/size error: {}", e))?;
                if u16_slice.len() < n_vocab * d {
                    return Err("FP16 output.weight truncated in autonomous vrc".into());
                }
                crate::core::gguf::matvec_f16_f32_parallel(
                    &u16_slice[..n_vocab * d],
                    &normed,
                    &mut self.logits,
                    n_vocab,
                    d,
                );
            } else {
                return Err("Unsupported output.weight format in autonomous vrc".into());
            }
            if self.cfg.logit_scale != 1.0 {
                for l in self.logits.iter_mut() {
                    *l /= self.cfg.logit_scale;
                }
            }
            return Ok(());
        }

        let (_, on) = self.tensor("output_norm.weight")?;
        let on_w = self.dequant_norm(on, d)?;
        rms_norm(&x, &on_w, self.cfg.eps, &mut normed);
        let out_name = if self.reader.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let (out_info, _) = self.tensor(out_name)?;
        let n_vocab = out_info.dims[1] as usize;
        let mut logits = std::mem::take(&mut self.logits);
        if logits.len() != n_vocab {
            logits.resize(n_vocab, 0.0);
        } else {
            logits.fill(0.0);
        }
        let mat_res = self.matvec(out_name, &normed, &mut logits);
        if mat_res.is_ok() && self.cfg.logit_scale != 1.0 {
            for l in logits.iter_mut() {
                *l /= self.cfg.logit_scale;
            }
        }
        self.logits = logits;
        mat_res
        })();

        self.buf_x = x;
        self.buf_normed = normed;
        self.buf_q = q;
        self.buf_k = k;
        self.buf_v = v;
        self.buf_ctx = ctx;
        self.buf_proj = proj;
        self.buf_ffn = ffn;
        self.buf_y_shared = y_shared;
        self.buf_y_moe = y_moe;
        self.buf_scores = scores;
        res
    }

    fn dequant_norm(&self, raw: &[u8], d: usize) -> Result<Vec<f32>, String> {
        let mut w = vec![0.0f32; d];
        dequantize_tensor_chunk_into(0, raw, d, &mut w)?;
        Ok(w)
    }

    pub fn argmax(&self) -> u32 {
        let mut best = 0u32;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in self.logits.iter().enumerate() {
            if v > bv {
                bv = v;
                best = i as u32;
            }
        }
        best
    }

    /// Greedy generation; returns the decoded text plus the telemetry the gate needs.
    pub fn generate(&mut self, prompt: &str, n_tokens: usize) -> Result<GenerateStats, String> {
        let mut ids = self.tokenizer.encode(prompt);
        if ids.is_empty() {
            return Err("prompt encoded to zero tokens".into());
        }
        // The checkpoint declares add_bos_token = true; feeding raw text without BOS
        // is off-distribution for the first position.
        if let Some(bos) = self.cfg.bos_id {
            if ids.first() != Some(&bos) {
                ids.insert(0, bos);
            }
        }
        let mut pos = 0usize;
        for (idx, &t) in ids.iter().enumerate() {
            self.forward_with_logits(t, pos, idx + 1 == ids.len())?;
            pos += 1;
        }

        let mut out_ids: Vec<u32> = Vec::with_capacity(n_tokens);
        let mut majflt = Vec::with_capacity(n_tokens);
        let mut minflt = Vec::with_capacity(n_tokens);
        let t0 = Instant::now();
        let mut cur = self.argmax();
        for step in 0..n_tokens {
            crate::tiering::active_thermal_pace_check(step, 4)?;
            let before = page_faults();
            self.forward(cur, pos)?;
            let after = page_faults();
            let d: PageFaults = after.delta(before);
            majflt.push(d.majflt);
            minflt.push(d.minflt);
            pos += 1;
            out_ids.push(cur);
            cur = self.argmax();
            if pos + 1 >= self.max_ctx {
                break;
            }
        }
        let seconds = t0.elapsed().as_secs_f64();

        let mut distinct: std::collections::BTreeSet<(usize, usize)> = Default::default();
        for k in &self.expert_trace {
            distinct.insert(*k);
        }

        Ok(GenerateStats {
            tokens: out_ids.len(),
            seconds,
            prompt_tokens: ids.len(),
            distinct_experts: distinct.len(),
            expert_activations: self.expert_trace.len(),
            majflt_per_token: majflt,
            minflt_per_token: minflt,
            text: self.tokenizer.decode(&out_ids),
            tier_transitions: self.tier_transitions,
        })
    }

    /// Returns `(active_slots, bytes_used, total_restore_hits)` for the multi-slot KV prefix pool.
    pub fn kv_prefix_pool_stats(&self) -> (usize, usize, u64) {
        (
            self.kv_prefix_pool.len(),
            self.kv_prefix_pool_bytes,
            self.kv_slot_restore_hits,
        )
    }

    fn save_active_kv_to_pool(&mut self) {
        let seq_len = self.kv_tokens.len();
        if seq_len < MIN_KV_SNAPSHOT_TOKENS {
            return;
        }
        let use_vram = self.full_model_pipeline.is_some()
            && self.gpu_pipeline.is_some()
            && self.fused_moe_pipeline.is_some()
            && self.dispatcher.is_none()
            && !ds_nokv_enabled();

        let (payload, bytes) = if use_vram {
            let Some(ref full_pipe) = self.full_model_pipeline else {
                return;
            };
            if seq_len > full_pipe.cfg.max_seq_len {
                return;
            }
            let est = full_pipe.kv_prefix_snapshot_bytes(seq_len);
            if est > MAX_KV_PREFIX_POOL_BYTES {
                return;
            }
            match full_pipe.snapshot_kv_prefix(seq_len) {
                Ok(buf) => {
                    let len = buf.len();
                    (KvSnapshotPayload::VramF16(buf), len)
                }
                Err(e) => {
                    eprintln!("[WARN] KV prefix VRAM snapshot skipped: {}", e);
                    return;
                }
            }
        } else {
            let kv_dim = self.cfg.kv_dim();
            let per_layer_elems = seq_len * kv_dim;
            let est = self.cfg.n_layers * 2 * per_layer_elems * std::mem::size_of::<f32>();
            if est > MAX_KV_PREFIX_POOL_BYTES {
                return;
            }
            let mut k_layers = Vec::with_capacity(self.cfg.n_layers);
            let mut v_layers = Vec::with_capacity(self.cfg.n_layers);
            for l in 0..self.cfg.n_layers {
                if self.k_cache[l].len() < per_layer_elems
                    || self.v_cache[l].len() < per_layer_elems
                {
                    return;
                }
                k_layers.push(self.k_cache[l][..per_layer_elems].to_vec());
                v_layers.push(self.v_cache[l][..per_layer_elems].to_vec());
            }
            (KvSnapshotPayload::CpuF32 { k_layers, v_layers }, est)
        };

        // Deduplicate existing slot with identical tokens or strictly shorter prefix of current tokens
        let mut idx = 0;
        while idx < self.kv_prefix_pool.len() {
            let existing = &self.kv_prefix_pool[idx];
            let dominated = existing.tokens.len() <= self.kv_tokens.len()
                && self.kv_tokens.starts_with(&existing.tokens);
            if dominated {
                self.kv_prefix_pool_bytes =
                    self.kv_prefix_pool_bytes.saturating_sub(existing.bytes);
                self.kv_prefix_pool.swap_remove(idx);
            } else {
                idx += 1;
            }
        }

        // Enforce slot count and RAM ceiling via LRU eviction
        while self.kv_prefix_pool.len() >= MAX_KV_PREFIX_SLOTS
            || (self.kv_prefix_pool_bytes + bytes > MAX_KV_PREFIX_POOL_BYTES
                && !self.kv_prefix_pool.is_empty())
        {
            if let Some((lru_idx, _)) = self
                .kv_prefix_pool
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used_tick)
            {
                let evicted = self.kv_prefix_pool.swap_remove(lru_idx);
                self.kv_prefix_pool_bytes =
                    self.kv_prefix_pool_bytes.saturating_sub(evicted.bytes);
                self.kv_prefix_evictions += 1;
            } else {
                break;
            }
        }

        self.kv_slot_tick += 1;
        self.kv_prefix_pool_bytes += bytes;
        self.kv_prefix_pool.push(KvPrefixSlot {
            tokens: self.kv_tokens.clone(),
            payload,
            bytes,
            last_used_tick: self.kv_slot_tick,
        });
    }

    fn restore_kv_slot_from_pool(&mut self, slot_idx: usize) -> Result<(), String> {
        let Some(slot) = self.kv_prefix_pool.get(slot_idx) else {
            return Err("invalid KV prefix slot index".to_string());
        };
        let seq_len = slot.tokens.len();
        match &slot.payload {
            KvSnapshotPayload::VramF16(bytes) => {
                let full_pipe = self
                    .full_model_pipeline
                    .as_ref()
                    .ok_or_else(|| "VRAM full-model pipeline unavailable for KV restore".to_string())?;
                full_pipe.restore_kv_prefix(seq_len, bytes)?;
            }
            KvSnapshotPayload::CpuF32 { k_layers, v_layers } => {
                let kv_dim = self.cfg.kv_dim();
                let elems = seq_len * kv_dim;
                for l in 0..self.cfg.n_layers {
                    if self.k_cache[l].len() < elems || self.v_cache[l].len() < elems {
                        return Err("CPU KV cache capacity smaller than snapshot".to_string());
                    }
                    self.k_cache[l][..elems].copy_from_slice(&k_layers[l][..elems]);
                    self.v_cache[l][..elems].copy_from_slice(&v_layers[l][..elems]);
                }
            }
        }
        self.kv_slot_tick += 1;
        self.kv_slot_restore_hits += 1;
        let restored_tokens = self.kv_prefix_pool[slot_idx].tokens.clone();
        self.kv_prefix_pool[slot_idx].last_used_tick = self.kv_slot_tick;
        self.kv_tokens = restored_tokens;
        Ok(())
    }

    /// Resets KV cache, multi-slot prefix pool, and trace counters for a fresh conversation.
    pub fn reset_cache(&mut self) {
        for k in &mut self.k_cache {
            k.fill(0.0);
        }
        for v in &mut self.v_cache {
            v.fill(0.0);
        }
        self.expert_trace.clear();
        for r in &mut self.prev_routing {
            r.clear();
        }
        for r in &mut self.draft_pred {
            r.clear();
        }
        self.recent_tokens.clear();
        self.kv_tokens.clear();
        self.kv_prefix_pool.clear();
        self.kv_prefix_pool_bytes = 0;
    }

    /// Prefills `tokens` reusing any matching prefix already present in `self.kv_tokens`
    /// or cached inside the multi-slot LRU `kv_prefix_pool` (Radix/Prefix Caching).
    /// Returns `(next_pos, reused_prefix_count)`.
    pub fn prefill_cached(&mut self, tokens: &[u32]) -> Result<(usize, usize), String> {
        self.prefill_cached_with_progress(tokens, |_, _| true)
    }

    /// Prefills `tokens` reusing active KV cache or restoring the best matching slot from
    /// `kv_prefix_pool`, invoking `on_progress(processed, total)` periodically.
    pub fn prefill_cached_with_progress<F>(
        &mut self,
        tokens: &[u32],
        mut on_progress: F,
    ) -> Result<(usize, usize), String>
    where
        F: FnMut(usize, usize) -> bool,
    {
        if tokens.is_empty() {
            return Ok((0, 0));
        }
        let target_prefill_len = tokens.len().saturating_sub(1);
        if target_prefill_len == 0 {
            if self.kv_tokens.len() >= MIN_KV_SNAPSHOT_TOKENS {
                self.save_active_kv_to_pool();
            }
            self.kv_tokens.clear();
            self.recent_tokens.clear();
            return Ok((0, 0));
        }

        let target_slice = &tokens[..target_prefill_len];

        // 1. Measure active prefix match and best pooled-slot prefix match
        let active_common = common_prefix_len(&self.kv_tokens, target_slice);
        let best_pooled = self
            .kv_prefix_pool
            .iter()
            .enumerate()
            .map(|(i, slot)| (i, common_prefix_len(&slot.tokens, target_slice)))
            .max_by_key(|&(_, len)| len);

        let should_restore = best_pooled.is_some_and(|(_, best_len)| best_len > active_common);
        let active_diverged = self.kv_tokens.len() >= MIN_KV_SNAPSHOT_TOKENS
            && active_common + MIN_KV_SNAPSHOT_TOKENS <= self.kv_tokens.len();

        // Protect the target restore slot from LRU eviction while saving the active conversation
        if let Some((target_idx, _)) = best_pooled.filter(|&(_, len)| len > active_common) {
            self.kv_slot_tick += 1;
            self.kv_prefix_pool[target_idx].last_used_tick = self.kv_slot_tick;
        }

        // Snapshot active conversation before overwriting it with a divergent or pooled prefix
        if should_restore || active_diverged {
            self.save_active_kv_to_pool();
        }

        let common_prefix = if should_restore {
            // Re-locate best matching slot after potential pool upsert/eviction
            if let Some((slot_idx, best_len)) = self
                .kv_prefix_pool
                .iter()
                .enumerate()
                .map(|(i, slot)| (i, common_prefix_len(&slot.tokens, target_slice)))
                .max_by_key(|&(_, len)| len)
                .filter(|&(_, len)| len > active_common)
            {
                if self.restore_kv_slot_from_pool(slot_idx).is_ok() {
                    best_len
                } else {
                    active_common
                }
            } else {
                active_common
            }
        } else {
            active_common
        };

        // 2. Truncate kv_tokens to the common prefix
        self.kv_tokens.truncate(common_prefix);

        // 3. Keep repetition history strictly scoped to newly generated tokens (not prompt text).
        self.recent_tokens.clear();

        // 4. Prefill only newly appended tokens (batched Vulkan GEMM path when VRAM full-model is active)
        let mut pos = common_prefix;
        let new_tokens = &tokens[common_prefix..target_prefill_len];
        if let Some(new_pos) = self.try_prefill_vram_batched(
            new_tokens,
            pos,
            target_prefill_len,
            &mut on_progress,
        )? {
            pos = new_pos;
        } else {
            for &t in new_tokens {
                if pos >= self.max_ctx {
                    return Err(format!(
                        "Prompt position {} exceeds max context {}",
                        pos, self.max_ctx
                    ));
                }
                self.forward_with_logits(t, pos, false)?;
                pos += 1;
                if !on_progress(pos, target_prefill_len) {
                    return Err("Prefill cancelled".to_string());
                }
            }
        }

        if self.recent_tokens.len() > 256 {
            let excess = self.recent_tokens.len() - 256;
            self.recent_tokens.drain(0..excess);
        }

        Ok((pos, common_prefix))
    }

    /// Batched Vulkan prefill helper: processes prompt chunks of up to `MAX_PREFILL_BATCH` (32)
    /// tokens per single `vkQueueSubmit` using tiled GEMM (`asym64_gemm_batched.comp`) and
    /// concurrent causal SDPA / MoE dispatches. Returns `Ok(None)` if the VRAM full-model fast
    /// path is unavailable, allowing seamless fallback to token-by-token prefill.
    fn try_prefill_vram_batched<F>(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        total_target: usize,
        on_progress: &mut F,
    ) -> Result<Option<usize>, String>
    where
        F: FnMut(usize, usize) -> bool,
    {
        if tokens.len() <= 1
            || self.gpu_pipeline.is_none()
            || self.fused_moe_pipeline.is_none()
            || self.dispatcher.is_some()
            || ds_nokv_enabled()
        {
            return Ok(None);
        }

        let (full_pipe, vrc) = match (&self.full_model_pipeline, &self.vrc_autonomous) {
            (Some(fp), Some(v)) => (fp.clone(), v.clone()),
            _ => return Ok(None),
        };

        if start_pos + tokens.len() > self.max_ctx
            || start_pos + tokens.len() > full_pipe.cfg.max_seq_len
        {
            return Err(format!(
                "Prompt length {} at start_pos {} exceeds max context {} (vram max {})",
                tokens.len(),
                start_pos,
                self.max_ctx,
                full_pipe.cfg.max_seq_len
            ));
        }

        // Maintain physical 1:1 KV cache token map up to start_pos
        if start_pos <= self.kv_tokens.len() {
            self.kv_tokens.truncate(start_pos);
        } else {
            self.kv_tokens.resize(start_pos, 0);
        }

        let d = self.cfg.d_model;
        let bpr = d * 2; // FP16 embeddings
        let rows = vrc.header.vocab_size as usize;
        let raw_emb = if !self.token_embd_ram.is_empty() {
            self.token_embd_ram.as_slice()
        } else {
            vrc.token_embd_bytes()
        };
        let max_batch = crate::tiering::vram_full_model::MAX_PREFILL_BATCH;
        let needed_chunk = max_batch * d;
        if self.buf_chunk_embds.len() < needed_chunk {
            self.buf_chunk_embds.resize(needed_chunk, 0.0);
        }
        let mut pos = start_pos;

        for chunk in tokens.chunks(max_batch) {
            let b = chunk.len();
            for (i, &tok) in chunk.iter().enumerate() {
                let tid = (tok as usize).min(rows.saturating_sub(1));
                let emb_slice = &raw_emb[tid * bpr..(tid + 1) * bpr];
                let dst = &mut self.buf_chunk_embds[i * d..(i + 1) * d];
                dequantize_tensor_chunk_into(1, emb_slice, d, dst)?;
                if self.cfg.embedding_scale != 1.0 {
                    for v in dst.iter_mut() {
                        *v *= self.cfg.embedding_scale;
                    }
                }
            }

            let t_gpu = Instant::now();
            let mut dram_hits_total = 0u64;
            let mut dram_dur_total = std::time::Duration::ZERO;
            if full_pipe.has_offloaded_experts {
                let is_c3 = full_pipe.cfg.is_clifford3;
                let n_ff_exp = self.cfg.d_ff_exp;
                let top_k = self.cfg.top_k;
                let n_experts = self.cfg.n_experts;
                let v_seed = self.versor_seed;
                let v_ff = self.versor_ff_exp.as_ref();
                let igpu_cold = self.igpu_cold_moe.as_deref();
                let igpu_alt = self.igpu_cold_moe_alt.as_deref();
                let ram_tier2 = self.ram_tier2_experts.as_slice();
                #[cfg(target_os = "linux")]
                let nvme_tier3 = self.nvme_tier3_reader.as_deref().map(|r| {
                    (r, &self.nvme_tier3_reads, &self.nvme_tier3_bytes)
                });
                let zipf_freq = &mut self.zipf_expert_freq;
                let mut fallback_ae: Vec<[u32; 4]> = Vec::new();
                static PROFILE_STAGE_PF_COLD: std::sync::OnceLock<bool> =
                    std::sync::OnceLock::new();
                let stage_prof_pf = *PROFILE_STAGE_PF_COLD.get_or_init(|| {
                    std::env::var("VERSORC_STAGE_PROFILE")
                        .is_ok_and(|v| !v.is_empty() && v != "0")
                });
                let mut pf_igpu_ns: u64 = 0;
                let mut pf_cpu_fb_ns: u64 = 0;
                let mut pf_uma_pairs: u64 = 0;
                let mut pf_staged_pairs: u64 = 0;
                let mut pf_fb_pairs: u64 = 0;
                let mut pf_fb_mask: u64 = 0;
                full_pipe.forward_prefill_chunk_hybrid(
                    &self.buf_chunk_embds[..b * d],
                    pos,
                    b,
                    |l, batch_n, norm_slice, ae_slice, host_add_out| {
                        let t_cold = Instant::now();
                        let layer_fmt = vrc
                            .moe_expert_entry(l, 0)
                            .map(|en| en.format_type)
                            .unwrap_or(0);
                        let active_igpu = match (igpu_cold, igpu_alt) {
                            (_, Some(alt)) if alt.cfg.quant_type == layer_fmt => Some(alt),
                            (Some(prim), _) => Some(prim),
                            (None, Some(alt)) => Some(alt),
                            (None, None) => None,
                        };
                        let misses = if let Some(igpu_pipe) = active_igpu {
                            let igpu_qtype = igpu_pipe.cfg.quant_type;
                            let t_ig = if stage_prof_pf {
                                Some(Instant::now())
                            } else {
                                None
                            };
                            let res_ig = igpu_pipe.eval_cold_batch_with_staging(
                                l,
                                batch_n,
                                norm_slice,
                                ae_slice,
                                host_add_out,
                                &mut fallback_ae,
                                |reqs| {
                                    Self::stage_overflow_experts_into_uma(
                                        l,
                                        n_experts,
                                        igpu_qtype,
                                        reqs,
                                        ram_tier2,
                                        &vrc,
                                        #[cfg(target_os = "linux")]
                                        nvme_tier3,
                                    )
                                },
                            );
                            if let Some(t0) = t_ig {
                                pf_igpu_ns += t0.elapsed().as_nanos() as u64;
                            }
                            match res_ig {
                                Ok((uma_cnt, staged_cnt, fb_cnt)) => {
                                    pf_uma_pairs += uma_cnt;
                                    pf_staged_pairs += staged_cnt;
                                    if fb_cnt > 0 {
                                        let t_fb = if stage_prof_pf {
                                            Some(Instant::now())
                                        } else {
                                            None
                                        };
                                        let _ = Self::eval_cold_batch_prerotated(
                                            l,
                                            batch_n,
                                            top_k,
                                            n_experts,
                                            norm_slice,
                                            &fallback_ae,
                                            ram_tier2,
                                            &vrc,
                                            #[cfg(target_os = "linux")]
                                            nvme_tier3,
                                            is_c3,
                                            n_ff_exp,
                                            d,
                                            v_seed,
                                            v_ff,
                                            host_add_out,
                                        );
                                        if let Some(t0) = t_fb {
                                            pf_cpu_fb_ns += t0.elapsed().as_nanos() as u64;
                                            pf_fb_pairs += fb_cnt;
                                            if l < 64 {
                                                pf_fb_mask |= 1u64 << l;
                                            }
                                        }
                                    }
                                    uma_cnt + staged_cnt + fb_cnt
                                }
                                Err(_) => Self::eval_cold_batch_prerotated(
                                    l,
                                    batch_n,
                                    top_k,
                                    n_experts,
                                    norm_slice,
                                    ae_slice,
                                    ram_tier2,
                                    &vrc,
                                    #[cfg(target_os = "linux")]
                                    nvme_tier3,
                                    is_c3,
                                    n_ff_exp,
                                    d,
                                    v_seed,
                                    v_ff,
                                    host_add_out,
                                ),
                            }
                        } else {
                            Self::eval_cold_batch_prerotated(
                                l,
                                batch_n,
                                top_k,
                                n_experts,
                                norm_slice,
                                ae_slice,
                                ram_tier2,
                                &vrc,
                                #[cfg(target_os = "linux")]
                                nvme_tier3,
                                is_c3,
                                n_ff_exp,
                                d,
                                v_seed,
                                v_ff,
                                host_add_out,
                            )
                        };
                        dram_hits_total += misses;
                        dram_dur_total += t_cold.elapsed();
                        // Track cold miss frequencies during prefill so Zipf promotes hot prompt experts
                        if zipf_freq.len() >= (l + 1) * n_experts {
                            let layer_base = l * n_experts;
                            for entry in ae_slice.iter().take(batch_n * top_k) {
                                if entry[0] == crate::tiering::SLOT_OFFLOAD_SENTINEL {
                                    let e = entry[1] as usize;
                                    if e < n_experts {
                                        let idx = layer_base + e;
                                        zipf_freq[idx] = zipf_freq[idx].saturating_add(1);
                                    }
                                }
                            }
                        }
                    },
                )?;
                if stage_prof_pf && (pos == 0 || pos % 2048 < b || b < max_batch) {
                    let fb_layers: Vec<usize> = (0..64)
                        .filter(|&bit| (pf_fb_mask & (1u64 << bit)) != 0)
                        .collect();
                    eprintln!(
                        "[STAGE_COLD_PF  pos={:5}+{:2}] igpu_wall={:6.1}ms (uma={}, staged={}) | cpu_avx2_fb={:6.1}ms (pairs={}, layers={:?})",
                        pos,
                        b,
                        pf_igpu_ns as f64 * 1e-6,
                        pf_uma_pairs,
                        pf_staged_pairs,
                        pf_cpu_fb_ns as f64 * 1e-6,
                        pf_fb_pairs,
                        fb_layers,
                    );
                }
                self.zipf_tokens_seen += b;
            } else {
                full_pipe.forward_prefill_chunk(&self.buf_chunk_embds[..b * d], pos, b)?;
            }
            let gpu_dur = t_gpu.elapsed();

            self.kv_tokens.extend_from_slice(chunk);

            let total_active = (b * self.cfg.n_layers * self.cfg.top_k) as u64;
            let vram_hits = total_active.saturating_sub(dram_hits_total);
            if let Some(ref store) = self.tier_store {
                if vram_hits > 0 {
                    let per_exp = gpu_dur / (vram_hits as u32);
                    store.record_vram_hits_batch(vram_hits, per_exp);
                }
                if dram_hits_total > 0 {
                    let per_cold = dram_dur_total / (dram_hits_total as u32);
                    for _ in 0..dram_hits_total {
                        store.record_dram_hit(per_cold);
                    }
                }
            }
            self.pool_hits += total_active;

            pos += b;
            if !on_progress(pos, total_target) {
                return Err("Prefill cancelled".to_string());
            }
        }

        if full_pipe.has_offloaded_experts && self.zipf_tokens_seen >= self.zipf_next_rebalance {
            let _ = self.rebalance_vram_zipf();
        }

        Ok(Some(pos))
    }

    /// Prefills `tokens` starting at `start_pos` without evaluating the LM Head (`compute_logits = false`).
    /// Used when the caller will subsequently pass the next token into `step_generate`.
    pub fn prefill_at(&mut self, tokens: &[u32], start_pos: usize) -> Result<usize, String> {
        let mut pos = start_pos;
        if let Some(new_pos) = self.try_prefill_vram_batched(
            tokens,
            start_pos,
            start_pos + tokens.len(),
            &mut |_, _| true,
        )? {
            pos = new_pos;
        } else {
            for &t in tokens.iter() {
                if pos >= self.max_ctx {
                    return Err(format!(
                        "Prompt length {} at start_pos {} exceeds max context {}",
                        tokens.len(),
                        start_pos,
                        self.max_ctx
                    ));
                }
                self.forward_with_logits(t, pos, false)?;
                pos += 1;
            }
        }
        Ok(pos)
    }

    /// Prefills the prompt tokens into the KV cache, leaving the last token's logits ready.
    /// Returns the next token position.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<usize, String> {
        self.prefill_at(tokens, 0)
    }

    /// Single autoregressive generation step with optional grammar constraint.
    pub fn step_generate_constrained(
        &mut self,
        token: u32,
        pos: usize,
        params: &crate::runtime::sampler::SamplingParams,
        rng_unit: f32,
        constraint: Option<&mut crate::runtime::grammar::GrammarConstraint>,
    ) -> Result<(u32, bool), String> {
        if pos >= self.max_ctx {
            return Err(format!(
                "Position {} exceeds max context {}",
                pos, self.max_ctx
            ));
        }
        self.forward(token, pos)?;
        let (next_tok, should_stop) = crate::runtime::sampler::sample_token_constrained(
            &mut self.logits,
            &self.recent_tokens,
            params,
            rng_unit,
            constraint,
        );
        self.recent_tokens.push(next_tok);
        if self.recent_tokens.len() > 256 {
            let excess = self.recent_tokens.len() - 256;
            self.recent_tokens.drain(0..excess);
        }
        Ok((next_tok, should_stop))
    }

    /// Single autoregressive generation step. Forwards `token` at `pos`, then samples
    /// the next token using `params` with repetition penalty applied across recent history.
    pub fn step_generate(
        &mut self,
        token: u32,
        pos: usize,
        params: &crate::runtime::sampler::SamplingParams,
        rng_unit: f32,
    ) -> Result<u32, String> {
        self.step_generate_constrained(token, pos, params, rng_unit, None)
            .map(|(t, _)| t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_route_topk_with_norm_false() {
        let n_experts = 8;
        let d_model = 4;
        let router_rows = vec![
            1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.2,
            0.2, 0.2, 0.2, 0.8, -0.2, 0.0, 0.0, 0.1, 0.0, 0.9, 0.0, -0.5, -0.5, 0.0, 0.0,
        ];
        let x = vec![1.0, 0.5, 0.0, 0.0];
        let top2_raw =
            route_topk_with_norm(&router_rows, n_experts, d_model, &x, 2, false).unwrap();
        assert_eq!(top2_raw.len(), 2);
        // Raw probabilities must sum to less than 1.0 (since 6 experts were excluded)
        let sum_raw: f32 = top2_raw.iter().map(|(_, p)| *p).sum();
        assert!(sum_raw < 0.99);
        assert!(sum_raw > 0.0);
    }

    #[test]
    fn test_route_topk_with_norm_true() {
        let n_experts = 8;
        let d_model = 4;
        let router_rows = vec![
            1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.2,
            0.2, 0.2, 0.2, 0.8, -0.2, 0.0, 0.0, 0.1, 0.0, 0.9, 0.0, -0.5, -0.5, 0.0, 0.0,
        ];
        let x = vec![1.0, 0.5, 0.0, 0.0];
        let top2_norm =
            route_topk_with_norm(&router_rows, n_experts, d_model, &x, 2, true).unwrap();
        assert_eq!(top2_norm.len(), 2);
        // Renormalized probabilities must sum to 1.0
        let sum_norm: f32 = top2_norm.iter().map(|(_, p)| *p).sum();
        assert!((sum_norm - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_rms_norm_in_place_parity() {
        let x = vec![0.5, -1.2, 3.4, -0.8, 2.1, 0.0, -0.1, 1.5];
        let w = vec![1.0, 0.9, 1.1, 0.8, 1.2, 1.0, 0.95, 1.05];
        let eps = 1e-5;

        let mut out_ref = vec![0.0f32; x.len()];
        rms_norm(&x, &w, eps, &mut out_ref);

        let mut out_inplace = x.clone();
        rms_norm_in_place(&mut out_inplace, &w, eps);

        for (a, b) in out_ref.iter().zip(out_inplace.iter()) {
            assert!((a - b).abs() < 1e-7);
        }
    }

    #[test]
    fn test_qk_norm_attention_stability() {
        // High magnitude query and key vectors (simulating unnormalized projections)
        let mut q = vec![15.0; 128];
        let mut k = vec![15.0; 128];
        let q_norm_w = vec![1.0; 128];
        let k_norm_w = vec![1.0; 128];

        // Before QK norm: dot product is huge
        let dot_unnorm: f32 = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
        let logit_unnorm = dot_unnorm / (128.0f32).sqrt();
        assert!(logit_unnorm > 2000.0); // Extreme logit that saturates softmax

        // Apply QK-Norm
        rms_norm_in_place(&mut q, &q_norm_w, 1e-5);
        rms_norm_in_place(&mut k, &k_norm_w, 1e-5);

        // After QK norm: dot product is bounded and stable
        let dot_norm: f32 = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
        let logit_norm = dot_norm / (128.0f32).sqrt();
        assert!((logit_norm - (128.0f32).sqrt()).abs() < 0.1); // Scaled within healthy numerical range
    }

    #[test]
    fn test_open_autonomous_ingests_non_zero_blake3_digest_and_verifies_tier_promotion() {
        use crate::core::vrc::{
            clifford3_matrix_bytes, VrcAutonomousDenseLayerPayload, VrcAutonomousHeader,
            VrcAutonomousWriter, VrcBpeMergeEntry, VrcGlobalTensorsHeader, VrcLayerDenseDescriptor,
            VrcMoeExpertPayload, VrcMoeLayerPayload, VrcTokenizerHeader,
            VRC_CLIFFORD3_DEFAULT_SEED, VRC_EXPERT_FORMAT_CLIFFORD3, VRC_FLAG_AUTONOMOUS_CLIFFORD3,
            VRC_FLAG_AUTONOMOUS_MOE, VRC_MAGIC_V6, VRC_TENSOR_FORMAT_CLIFFORD3,
            VRC_TENSOR_FORMAT_FP16, VRC_VERSION_6,
        };

        let temp_dir = std::env::temp_dir();
        let vrc_path = temp_dir.join("test_autonomous_blake3_digest.vrc");

        let d_model = 128u32;
        let n_layers = 1u32;
        let n_heads = 2u32;
        let n_kv_heads = 2u32;
        let head_dim = 64u32;
        let moe_expert_dim = 128u32;
        let n_experts = 2u32;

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
            d_model,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn_hidden_dim: 128,
            moe_expert_dim,
            n_experts,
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

        let mat_bytes = clifford3_matrix_bytes(128, 128);
        let dense = vec![VrcAutonomousDenseLayerPayload {
            layer_idx: 0,
            attn_norm: vec![1.0; 128],
            attn_q: vec![0x11; mat_bytes],
            attn_k: vec![0x22; mat_bytes],
            attn_v: vec![0x33; mat_bytes],
            attn_out: vec![0x44; mat_bytes],
            ffn_norm: vec![1.0; 128],
            qk_norm: Vec::new(),
            format_flags: VRC_TENSOR_FORMAT_CLIFFORD3,
        }];

        let moe = vec![VrcMoeLayerPayload {
            layer_idx: 0,
            n_experts: 2,
            top_k: 1,
            d_ff_exp: 128,
            router_weights: vec![0u8; 2 * 128 * 4],
            shexp_payload: Vec::new(),
            routing_scale: 1.0,
            norm_topk_prob: true,
            experts: vec![
                VrcMoeExpertPayload {
                    expert_idx: 0,
                    gate_asym64: vec![0xA1; mat_bytes],
                    up_asym64: vec![0xB2; mat_bytes],
                    down_asym64: vec![0xC3; mat_bytes],
                    format_type: VRC_EXPERT_FORMAT_CLIFFORD3,
                },
                VrcMoeExpertPayload {
                    expert_idx: 1,
                    gate_asym64: vec![0xD4; mat_bytes],
                    up_asym64: vec![0xE5; mat_bytes],
                    down_asym64: vec![0xF6; mat_bytes],
                    format_type: VRC_EXPERT_FORMAT_CLIFFORD3,
                },
            ],
        }];

        let merges: Vec<VrcBpeMergeEntry> = Vec::new();
        let _ = std::mem::size_of::<VrcLayerDenseDescriptor>();
        VrcAutonomousWriter::write_to_file(
            &vrc_path,
            header,
            tok_header,
            &[0, 1, 2, 3, 4],
            b"abcd",
            &merges,
            &[0.0; 4],
            global_tensors,
            &vec![0u8; 4 * 128 * 2],
            &vec![1.0f32; 128],
            &vec![0u8; clifford3_matrix_bytes(4, 128)],
            &dense,
            Some(&moe),
        )
        .expect("write v6");

        let model = DeepSeekModel::open_autonomous(vrc_path.to_str().unwrap(), 32, false)
            .expect("open_autonomous");
        let store = model.tier_store().expect("tier_store present");
        let id0 = crate::tiering::BlockId::new(0, 0, crate::tiering::BlockKind::RoutedExpert);

        // Demote expert 0 to ZRAM (Tier 2) and read it back to trigger BLAKE3 digest verification
        let raw_exp0 = model
            .vrc_autonomous
            .as_ref()
            .unwrap()
            .moe_expert_bytes(0, 0)
            .unwrap();
        let expected_digest = crate::tiering::WeightDigest::of(&[raw_exp0]);
        assert_ne!(
            expected_digest,
            crate::tiering::WeightDigest([0u8; 32]),
            "BLAKE3 digest of expert 0 must be non-zero"
        );

        let desc0 = crate::tiering::BlockDescriptor {
            id: id0,
            gate_bytes: mat_bytes as u32,
            up_bytes: mat_bytes as u32,
            down_bytes: mat_bytes as u32,
            down_ggml_type: VRC_EXPERT_FORMAT_CLIFFORD3,
            digest: expected_digest,
        };
        store
            .ingest_block(desc0, raw_exp0, crate::tiering::MemoryTier::ZramCool)
            .expect("ingest ZramCool");

        let mut out_buf = vec![0u8; raw_exp0.len()];
        let n = store
            .read_expert(id0, &mut out_buf)
            .expect("read_expert from ZramCool with BLAKE3 check");
        assert_eq!(n, raw_exp0.len());
        assert_eq!(&out_buf[..], raw_exp0);

        let _ = std::fs::remove_file(vrc_path);
    }

    #[test]
    fn test_vram_full_model_pipeline_clifford3_vs_cpu_parity() {
        use crate::core::gguf::f32_to_f16_bits;
        use crate::core::vrc::{
            VrcAutonomousDenseLayerPayload, VrcAutonomousHeader, VrcAutonomousWriter,
            VrcBpeMergeEntry, VrcGlobalTensorsHeader, VrcMoeExpertPayload, VrcMoeLayerPayload,
            VrcTokenizerHeader, VRC_CLIFFORD3_DEFAULT_SEED, VRC_EXPERT_FORMAT_CLIFFORD3,
            VRC_FLAG_AUTONOMOUS_CLIFFORD3, VRC_FLAG_AUTONOMOUS_MOE,
            VRC_FLAG_AUTONOMOUS_NORM_TOPK_EXPLICIT, VRC_FLAG_AUTONOMOUS_NORM_TOPK_PROB,
            VRC_MAGIC_V6, VRC_TENSOR_FORMAT_CLIFFORD3, VRC_TENSOR_FORMAT_FP16, VRC_VERSION_6,
        };
        use versorc_math::quantization::Clifford3BitCacheLine64;
        use versorc_math::versor::DyadicWalshVersor;

        let d_model = 128usize;
        let d_ff = 128usize;
        let n_experts = 4usize;
        let top_k = 2usize;
        let vocab_size = 16usize;
        let seed = VRC_CLIFFORD3_DEFAULT_SEED;

        let pack_c3 = |weights: &[f32], rows: usize, cols: usize| -> Vec<u8> {
            let versor = DyadicWalshVersor::new(cols, seed);
            let mut row_buf = vec![0.0f32; cols];
            let mut lines = Vec::with_capacity(rows * (cols / 128));
            for src_row in weights.chunks_exact(cols) {
                row_buf.copy_from_slice(src_row);
                versor.apply_in_place(&mut row_buf);
                for chunk in row_buf.as_chunks::<128>().0 {
                    lines.push(Clifford3BitCacheLine64::pack_128(chunk));
                }
            }
            Clifford3BitCacheLine64::slice_as_bytes(&lines).to_vec()
        };

        let make_weights = |rows: usize, cols: usize, offset: usize| -> Vec<f32> {
            (0..(rows * cols))
                .map(|i| (((i + offset) as f32) * 0.071).sin() * 0.06)
                .collect()
        };

        let temp_dir = std::env::temp_dir();
        let vrc_path = temp_dir.join(format!(
            "test_vram_full_model_clifford3_parity_{}.vrc",
            std::process::id()
        ));

        let header = VrcAutonomousHeader {
            magic: VRC_MAGIC_V6,
            version: VRC_VERSION_6,
            flags: VRC_FLAG_AUTONOMOUS_MOE
                | VRC_FLAG_AUTONOMOUS_CLIFFORD3
                | VRC_FLAG_AUTONOMOUS_NORM_TOPK_EXPLICIT
                | VRC_FLAG_AUTONOMOUS_NORM_TOPK_PROB,
            vocab_size: vocab_size as u32,
            tokenizer_offset: 0,
            global_tensors_offset: 0,
            layer_table_offset: 0,
            moe_strata_offset: 0,
            total_file_bytes: 0,
            header_blake3_prefix: 0,
            d_model: d_model as u32,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 64,
            ffn_hidden_dim: d_ff as u32,
            moe_expert_dim: d_ff as u32,
            n_experts: n_experts as u32,
            n_experts_active: top_k as u32,
            n_shared_experts: 0,
            rope_freq_base: 10000.0,
            rms_norm_eps: 1e-5,
            embedding_scale: 1.0,
            residual_scale: 1.0,
            attention_scale: 0.0,
            logit_scale: 1.0,
        };

        let tok_header = VrcTokenizerHeader {
            string_pool_bytes: vocab_size as u64,
            string_offsets_offset: 0,
            string_pool_offset: 0,
            merges_table_offset: 0,
            token_scores_offset: 0,
            vocab_size: vocab_size as u32,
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
            versor_seed: seed,
        };

        let dense = vec![VrcAutonomousDenseLayerPayload {
            layer_idx: 0,
            attn_norm: vec![1.0; d_model],
            attn_q: pack_c3(&make_weights(d_model, d_model, 11), d_model, d_model),
            attn_k: pack_c3(&make_weights(d_model, d_model, 22), d_model, d_model),
            attn_v: pack_c3(&make_weights(d_model, d_model, 33), d_model, d_model),
            attn_out: pack_c3(&make_weights(d_model, d_model, 44), d_model, d_model),
            ffn_norm: vec![1.0; d_model],
            qk_norm: Vec::new(),
            format_flags: VRC_TENSOR_FORMAT_CLIFFORD3,
        }];

        let router_f32: Vec<f32> = (0..(n_experts * d_model))
            .map(|i| ((i as f32) * 0.13).cos() * 0.2)
            .collect();
        let router_bytes: Vec<u8> = router_f32.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut experts = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            experts.push(VrcMoeExpertPayload {
                expert_idx: e as u32,
                gate_asym64: pack_c3(&make_weights(d_ff, d_model, 100 + e * 30), d_ff, d_model),
                up_asym64: pack_c3(&make_weights(d_ff, d_model, 110 + e * 30), d_ff, d_model),
                down_asym64: pack_c3(&make_weights(d_model, d_ff, 120 + e * 30), d_model, d_ff),
                format_type: VRC_EXPERT_FORMAT_CLIFFORD3,
            });
        }

        let moe = vec![VrcMoeLayerPayload {
            layer_idx: 0,
            n_experts: n_experts as u32,
            top_k: top_k as u32,
            d_ff_exp: d_ff as u32,
            router_weights: router_bytes,
            shexp_payload: Vec::new(),
            routing_scale: 1.0,
            norm_topk_prob: true,
            experts,
        }];

        let mut emb_bytes = Vec::with_capacity(vocab_size * d_model * 2);
        for i in 0..(vocab_size * d_model) {
            let v = ((i as f32) * 0.053).sin() * 0.4;
            emb_bytes.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        let lm_head_bytes = pack_c3(&make_weights(vocab_size, d_model, 500), vocab_size, d_model);
        let str_offsets: Vec<u32> = (0..=(vocab_size as u32)).collect();
        let str_pool = vec![b'a'; vocab_size];
        let merges: Vec<VrcBpeMergeEntry> = Vec::new();
        let scores = vec![0.0f32; vocab_size];

        VrcAutonomousWriter::write_to_file(
            &vrc_path,
            header,
            tok_header,
            &str_offsets,
            &str_pool,
            &merges,
            &scores,
            global_tensors,
            &emb_bytes,
            &vec![1.0f32; d_model],
            &lm_head_bytes,
            &dense,
            Some(&moe),
        )
        .expect("write v6 clifford3 for full-model GPU test");

        let mut model_gpu = DeepSeekModel::open_autonomous(vrc_path.to_str().unwrap(), 32, false)
            .expect("open_autonomous");
        let has_full_gpu = model_gpu.full_model_pipeline.is_some();
        println!(
            "[Test VramFullModelPipeline Clifford3] full_model_pipeline active = {}",
            has_full_gpu
        );

        model_gpu.forward(2, 0).expect("forward gpu");
        let logits_gpu = model_gpu.logits.clone();
        let trace_gpu = model_gpu.expert_trace.clone();

        // Force CPU fallback on a second instance and compare exact parity
        let mut model_cpu = DeepSeekModel::open_autonomous(vrc_path.to_str().unwrap(), 32, false)
            .expect("open_autonomous cpu");
        model_cpu.full_model_pipeline = None;
        model_cpu.fused_moe_pipeline = None;
        model_cpu.gpu_pipeline = None;
        model_cpu.igpu_pipeline = None;

        model_cpu.forward(2, 0).expect("forward cpu");
        let logits_cpu = model_cpu.logits.clone();
        let trace_cpu = model_cpu.expert_trace.clone();

        assert_eq!(
            trace_gpu, trace_cpu,
            "GPU vs CPU routed expert IDs must match"
        );
        let cos = crate::core::gguf::vrc_asym64::cosine(&logits_gpu, &logits_cpu);
        let max_err = logits_gpu
            .iter()
            .zip(logits_cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "[Test VramFullModelPipeline Clifford3] cos={:.6}, max_err={:.6}",
            cos, max_err
        );
        // Default GPU pipeline uses Q8_0 KV-cache (vs FP32 CPU reference), so allow Q8 tolerance while enforcing >0.99995 cosine parity.
        let max_err_tol = if model_gpu
            .full_model_pipeline
            .as_ref()
            .is_some_and(|fp| fp.cfg.kv_cache_mode == crate::tiering::KvCacheMode::Fp16)
        {
            1e-3
        } else {
            5e-3
        };
        assert!(
            cos > 0.99995 && max_err < max_err_tol,
            "Full-model GPU Clifford3 parity failed: cos={}, max_err={} (tol={})",
            cos,
            max_err,
            max_err_tol
        );

        let _ = std::fs::remove_file(vrc_path);
    }

    #[test]
    fn test_kv_prefix_pool_cpu_roundtrip_and_lru_eviction() {
        use crate::core::gguf::{f32_to_f16_bits, quantize_asym64_refined};
        use crate::core::vrc::{
            VrcAutonomousDenseLayerPayload, VrcAutonomousHeader, VrcAutonomousWriter,
            VrcBpeMergeEntry, VrcGlobalTensorsHeader, VrcMoeExpertPayload, VrcMoeLayerPayload,
            VrcTokenizerHeader, VRC_EXPERT_FORMAT_ASYM64, VRC_FLAG_AUTONOMOUS_MOE,
            VRC_FLAG_AUTONOMOUS_NORM_TOPK_EXPLICIT, VRC_FLAG_AUTONOMOUS_NORM_TOPK_PROB,
            VRC_MAGIC_V6, VRC_TENSOR_FORMAT_ASYM64, VRC_TENSOR_FORMAT_FP16, VRC_VERSION_6,
        };

        let tmp = std::env::temp_dir();
        let vrc_path = tmp.join(format!(
            "versorc_kv_pool_cpu_test_{}.vrc",
            std::process::id()
        ));

        let d_model = 128usize;
        let n_heads = 2usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;
        let d_ff = 128usize;
        let n_experts = 4usize;
        let top_k = 2usize;
        let vocab_size = 64usize;

        let make_weights = |rows: usize, cols: usize, offset: usize| -> Vec<f32> {
            (0..(rows * cols))
                .map(|i| (((i + offset) as f32) * 0.037).sin() * 0.25)
                .collect()
        };
        let pack_asym = |w: &[f32], cols: usize| -> Vec<u8> {
            let mut out = Vec::new();
            for row in w.chunks_exact(cols) {
                out.extend_from_slice(&quantize_asym64_refined(row, 1).expect("asym64 quant"));
            }
            out
        };

        let header = VrcAutonomousHeader {
            magic: VRC_MAGIC_V6,
            version: VRC_VERSION_6,
            flags: VRC_FLAG_AUTONOMOUS_MOE
                | VRC_FLAG_AUTONOMOUS_NORM_TOPK_EXPLICIT
                | VRC_FLAG_AUTONOMOUS_NORM_TOPK_PROB,
            n_layers: 1,
            d_model: d_model as u32,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            ffn_hidden_dim: d_ff as u32,
            moe_expert_dim: d_ff as u32,
            n_experts: n_experts as u32,
            n_experts_active: top_k as u32,
            n_shared_experts: 0,
            vocab_size: vocab_size as u32,
            header_blake3_prefix: 0,
            rope_freq_base: 10000.0,
            rms_norm_eps: 1e-5,
            tokenizer_offset: 0,
            global_tensors_offset: 0,
            layer_table_offset: 0,
            moe_strata_offset: 0,
            total_file_bytes: 0,
            embedding_scale: 1.0,
            residual_scale: 1.0,
            attention_scale: 0.0,
            logit_scale: 1.0,
        };
        let tok_header = VrcTokenizerHeader {
            vocab_size: vocab_size as u32,
            n_merges: 0,
            string_pool_bytes: vocab_size as u64,
            string_offsets_offset: 0,
            string_pool_offset: 0,
            merges_table_offset: 0,
            token_scores_offset: 0,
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
            output_format: VRC_TENSOR_FORMAT_ASYM64,
            versor_seed: 0,
        };
        let dense = vec![VrcAutonomousDenseLayerPayload {
            layer_idx: 0,
            attn_norm: vec![1.0; d_model],
            attn_q: pack_asym(&make_weights(d_model, d_model, 1), d_model),
            attn_k: pack_asym(&make_weights(d_model, d_model, 2), d_model),
            attn_v: pack_asym(&make_weights(d_model, d_model, 3), d_model),
            attn_out: pack_asym(&make_weights(d_model, d_model, 4), d_model),
            ffn_norm: vec![1.0; d_model],
            qk_norm: Vec::new(),
            format_flags: VRC_TENSOR_FORMAT_ASYM64,
        }];
        let router_f32: Vec<f32> = (0..(n_experts * d_model))
            .map(|i| ((i as f32) * 0.11).cos() * 0.2)
            .collect();
        let router_bytes: Vec<u8> = router_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut experts = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            experts.push(VrcMoeExpertPayload {
                expert_idx: e as u32,
                gate_asym64: pack_asym(&make_weights(d_ff, d_model, 10 + e * 7), d_model),
                up_asym64: pack_asym(&make_weights(d_ff, d_model, 20 + e * 7), d_model),
                down_asym64: pack_asym(&make_weights(d_model, d_ff, 30 + e * 7), d_ff),
                format_type: VRC_EXPERT_FORMAT_ASYM64,
            });
        }
        let moe = vec![VrcMoeLayerPayload {
            layer_idx: 0,
            n_experts: n_experts as u32,
            top_k: top_k as u32,
            d_ff_exp: d_ff as u32,
            router_weights: router_bytes,
            shexp_payload: Vec::new(),
            routing_scale: 1.0,
            norm_topk_prob: true,
            experts,
        }];
        let mut emb_bytes = Vec::with_capacity(vocab_size * d_model * 2);
        for i in 0..(vocab_size * d_model) {
            let v = ((i as f32) * 0.041).sin() * 0.35;
            emb_bytes.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        let lm_head_bytes = pack_asym(&make_weights(vocab_size, d_model, 99), d_model);
        let str_offsets: Vec<u32> = (0..=(vocab_size as u32)).collect();
        let str_pool = vec![b'x'; vocab_size];
        let merges: Vec<VrcBpeMergeEntry> = Vec::new();
        let scores = vec![0.0f32; vocab_size];

        VrcAutonomousWriter::write_to_file(
            &vrc_path,
            header,
            tok_header,
            &str_offsets,
            &str_pool,
            &merges,
            &scores,
            global_tensors,
            &emb_bytes,
            &vec![1.0f32; d_model],
            &lm_head_bytes,
            &dense,
            Some(&moe),
        )
        .expect("write synthetic vrc for cpu kv pool test");

        let mut model =
            DeepSeekModel::open_autonomous(vrc_path.to_str().unwrap(), 64, false).expect("open");
        // Force deterministic CPU path to exercise CpuF32 KV snapshots and LRU eviction
        model.full_model_pipeline = None;
        model.fused_moe_pipeline = None;
        model.gpu_pipeline = None;
        model.igpu_pipeline = None;

        let conv_a: Vec<u32> = (0..25u32).map(|i| 2 + (i % 15)).collect();
        let conv_b: Vec<u32> = (0..21u32).map(|i| 20 + (i % 15)).collect();

        // 1. Prefill conv_a (24 prefix tokens + 1 final probe)
        let (pos_a, reused_a) = model.prefill_cached(&conv_a).expect("prefill conv_a");
        assert_eq!((pos_a, reused_a), (24, 0));
        model
            .forward_with_logits(conv_a[24], 24, true)
            .expect("probe conv_a");
        let logits_a_ref = model.logits.clone();

        // 2. Interleave divergent conv_b -> conv_a must be snapshotted into pool
        let (pos_b, reused_b) = model.prefill_cached(&conv_b).expect("prefill conv_b");
        assert_eq!((pos_b, reused_b), (20, 0));
        let (slots_after_b, bytes_after_b, hits_after_b) = model.kv_prefix_pool_stats();
        assert_eq!(slots_after_b, 1);
        assert!(bytes_after_b > 0);
        assert_eq!(hits_after_b, 0);

        // 3. Return to conv_a -> must restore all 24 prefix tokens from pool with zero recompute
        let (pos_a2, reused_a2) = model.prefill_cached(&conv_a).expect("restore conv_a");
        assert_eq!((pos_a2, reused_a2), (24, 24));
        let (slots_after_restore, _, hits_after_restore) = model.kv_prefix_pool_stats();
        assert_eq!(slots_after_restore, 2); // conv_a and conv_b both stored
        assert_eq!(hits_after_restore, 1);

        model
            .forward_with_logits(conv_a[24], 24, true)
            .expect("probe restored conv_a");
        assert_eq!(
            model.logits, logits_a_ref,
            "CPU KV prefix restore must produce bitwise-identical logits"
        );

        // 4. Push 5 additional distinct conversations -> verify LRU caps pool at MAX_KV_PREFIX_SLOTS (4)
        for c in 0..5u32 {
            let conv: Vec<u32> = (0..19u32)
                .map(|i| ((c * 7 + i + 3) % (vocab_size as u32 - 2)) + 2)
                .collect();
            let _ = model.prefill_cached(&conv).expect("prefill distinct conv");
        }
        let (slots_final, bytes_final, _) = model.kv_prefix_pool_stats();
        assert!(
            slots_final <= MAX_KV_PREFIX_SLOTS,
            "KV prefix pool exceeded MAX_KV_PREFIX_SLOTS ({}): {}",
            MAX_KV_PREFIX_SLOTS,
            slots_final
        );
        assert!(bytes_final <= MAX_KV_PREFIX_POOL_BYTES);

        // 5. Explicitly verify oldest-slot restore protection when pool is at capacity (4 slots)
        let oldest_tokens = model
            .kv_prefix_pool
            .iter()
            .min_by_key(|s| s.last_used_tick)
            .expect("pool non-empty")
            .tokens
            .clone();
        let mut oldest_query = oldest_tokens.clone();
        oldest_query.push(5);
        let (_, reused_oldest) = model
            .prefill_cached(&oldest_query)
            .expect("restore oldest slot at capacity");
        assert_eq!(
            reused_oldest,
            oldest_tokens.len(),
            "Target restore slot must not be evicted before restoration when pool is full"
        );

        let _ = std::fs::remove_file(vrc_path);
    }
}
