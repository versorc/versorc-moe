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

use versorc_core::gguf::dequant::dequantize_tensor_chunk_into;
use versorc_core::gguf::matvec::gguf_matvec_in_place;
use versorc_core::gguf::{GgufMmapTensorReader, GgufTensorInfo};

use crate::expert_placement::{ExpertKey, PlacementConfig, PlacementEngine};
use crate::moe::{madvise_willneed, mlock_bytes, page_faults, touch_pages, MoeShape, PageFaults};
use crate::moe_distributed::{ExpertShardMap, ParallelDistributedMoEDispatcher};
use crate::tokenizer::VersorCTokenizer;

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
                    versorc_core::GgufMetadataValue::Bool(b) => Some(*b),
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

pub struct DeepSeekModel {
    pub reader: Arc<GgufMmapTensorReader>,
    pub vrc_model: Option<Arc<versorc_core::vrc::VrcMmapModel>>,
    pub vrc_autonomous: Option<Arc<versorc_core::vrc::VrcAutonomousModel>>,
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
    pub tier_governor: Option<versorc_tiering::ThermalCoolingGovernor>,
    pub tier_transitions: u64,
    pub tier_store: Option<Arc<versorc_tiering::PhysicalTierStore>>,
    pub gpu_pipeline: Option<Arc<versorc_tiering::VulkanTriAttractorPipeline>>,
    pub igpu_pipeline: Option<Arc<versorc_tiering::VulkanTriAttractorPipeline>>,
    pub fused_moe_pipeline: Option<Arc<versorc_tiering::VramFusedMoePipeline>>,
    pub full_model_pipeline: Option<Arc<versorc_tiering::VramFullModelPipeline>>,
    pub gpu_budget: Option<versorc_tiering::DiscreteGpuBudget>,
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
    pub is_clifford3: bool,
    pub versor_seed: u64,
    pub versor_d: Option<versorc_math::versor::DyadicWalshVersor>,
    pub versor_attn_ctx: Option<versorc_math::versor::DyadicWalshVersor>,
    pub versor_ff_exp: Option<versorc_math::versor::DyadicWalshVersor>,
    pub versor_ff_dense: Option<versorc_math::versor::DyadicWalshVersor>,
    pub versor_ff_shexp: Option<versorc_math::versor::DyadicWalshVersor>,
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

fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut ms = 0.0f32;
    for &v in x {
        ms += v * v;
    }
    ms = ms / x.len() as f32 + eps;
    let inv = 1.0 / ms.sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

fn rms_norm_in_place(x: &mut [f32], w: &[f32], eps: f32) {
    let mut ms = 0.0f32;
    for &v in x.iter() {
        ms += v * v;
    }
    ms = ms / x.len() as f32 + eps;
    let inv = 1.0 / ms.sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * inv * w[i];
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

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
    is_clifford3: bool,
    versor_seed: u64,
    versor_d: Option<&versorc_math::versor::DyadicWalshVersor>,
    versor_ff: Option<&versorc_math::versor::DyadicWalshVersor>,
    out: &mut [f32],
) -> bool {
    if shexp.is_empty() || n_ff == 0 || d == 0 {
        return false;
    }
    if is_clifford3 {
        let g_len = versorc_core::vrc::clifford3_matrix_bytes(n_ff, d);
        let u_len = g_len;
        let d_len = versorc_core::vrc::clifford3_matrix_bytes(d, n_ff);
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
        versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2(
            g_bytes, n_ff, d_padded, &h_rot, &mut gate,
        );
        versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2(
            u_bytes, n_ff, d_padded, &h_rot, &mut up,
        );
        let mut act = vec![0.0f32; n_ff];
        for i in 0..n_ff {
            act[i] = silu(gate[i]) * up[i];
        }
        let act_rot = clifford3_rotate_input(&act, versor_ff, versor_seed);
        out.fill(0.0);
        versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2(
            d_bytes, d, ff_padded, &act_rot, out,
        );
        return true;
    }

    let g_stride = (d / versorc_core::gguf::vrc_asym64::ASYM64_WEIGHTS)
        * versorc_core::gguf::vrc_asym64::ASYM64_BYTES;
    let g_len = n_ff * g_stride;
    let u_len = g_len;
    let d_stride = (n_ff / versorc_core::gguf::vrc_asym64::ASYM64_WEIGHTS)
        * versorc_core::gguf::vrc_asym64::ASYM64_BYTES;
    let d_len = d * d_stride;
    if shexp.len() < g_len + u_len + d_len {
        return false;
    }
    let g_bytes = &shexp[0..g_len];
    let u_bytes = &shexp[g_len..g_len + u_len];
    let d_bytes = &shexp[g_len + u_len..g_len + u_len + d_len];
    let h_sums = versorc_core::gguf::block_sums(h);
    let mut gate = vec![0.0f32; n_ff];
    let mut up = vec![0.0f32; n_ff];
    versorc_core::gguf::matvec_asym64(g_bytes, n_ff, d, h, &h_sums, &mut gate);
    versorc_core::gguf::matvec_asym64(u_bytes, n_ff, d, h, &h_sums, &mut up);
    let mut act = vec![0.0f32; n_ff];
    for i in 0..n_ff {
        act[i] = silu(gate[i]) * up[i];
    }
    out.fill(0.0);
    let act_sums = versorc_core::gguf::block_sums(&act);
    versorc_core::gguf::matvec_asym64(d_bytes, d, n_ff, &act, &act_sums, out);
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
            versorc_core::vrc::VrcAutonomousModel::open(vrc_path).map_err(|e| {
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
            } else if (h.flags & versorc_core::vrc::VRC_FLAG_AUTONOMOUS_ROPE_NEOX) != 0 {
                "olmoe".to_string()
            } else if h.n_shared_experts == 0 {
                "granitemoe".to_string()
            } else {
                "deepseek".to_string()
            },
            norm_topk_prob: if let Some(explicit_norm) = h.explicit_norm_topk_prob() {
                explicit_norm
            } else if (h.flags & versorc_core::vrc::VRC_FLAG_AUTONOMOUS_ROPE_NEOX) != 0 {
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
        let q_norms: Vec<Option<Vec<f32>>> = (0..cfg.n_layers)
            .map(|l| {
                vrc.layer_qk_norm(l)
                    .map(|s| s[..q_dim.min(s.len())].to_vec())
            })
            .collect();
        let k_norms: Vec<Option<Vec<f32>>> = (0..cfg.n_layers)
            .map(|l| {
                vrc.layer_qk_norm(l).map(|s| {
                    if s.len() >= q_dim + k_dim {
                        s[q_dim..q_dim + k_dim].to_vec()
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

        let gpu_probe = versorc_tiering::probe_discrete_gpu_vram(0.75).ok();
        let pinned_shexp_bytes = if cfg.n_shared > 0 {
            (cfg.n_layers as u64) * 11_200_000
        } else {
            0
        };
        let tier_budgets =
            versorc_tiering::DeviceTierBudgets::from_physical_telemetry(0.75, pinned_shexp_bytes);
        let half_life_ticks = ((cfg.n_layers as u64) * 32).max(512);
        let mut tier_governor =
            versorc_tiering::ThermalCoolingGovernor::new(tier_budgets, half_life_ticks, 2);

        // In autonomous .vrc mode, non-VRAM weights are already memory mapped zero-copy from the .vrc container.
        // We set minimal DRAM/ZRAM heap budgets (64 MB) to prevent allocating gigabytes of duplicate anonymous pages.
        let dram_cap = 64 * 1024 * 1024;
        let zram_cap = 64 * 1024 * 1024;

        let backing_reader = Arc::new(unsafe {
            versorc_tiering::GgufDirectBackingReader::from_raw_mmap(
                vrc.raw_mmap_ptr(),
                vrc.raw_mmap_len(),
            )
        });

        let slot_size = vrc
            .moe_expert_entry(cfg.n_dense_layers, 0)
            .map(|e| e.cold_payload_bytes as usize)
            .unwrap_or(4_866_048);
        let is_clifford3_container = vrc
            .moe_expert_entry(cfg.n_dense_layers, 0)
            .is_some_and(|e| e.format_type == versorc_core::VRC_EXPERT_FORMAT_CLIFFORD3)
            || vrc
                .layer_descriptor(0)
                .is_some_and(|d| d.format_flags == versorc_core::VRC_TENSOR_FORMAT_CLIFFORD3);

        type VulkanMoEPipelineBundle = (
            Option<Arc<versorc_tiering::VramHotExpertArena>>,
            Option<Arc<versorc_tiering::VulkanTriAttractorPipeline>>,
            Option<Arc<versorc_tiering::VulkanTriAttractorPipeline>>,
            Option<Arc<versorc_tiering::VramFusedMoePipeline>>,
        );
        let (vram_arena, gpu_pipeline, igpu_pipeline, fused_moe_pipeline): VulkanMoEPipelineBundle =
            if cfg.d_model.is_multiple_of(64) && cfg.d_ff_exp.is_multiple_of(64) {
                if let Ok(dual_ctx) = versorc_tiering::DualGpuVulkanContext::init(0.75) {
                    let (arena_opt, d_pipe, fused_pipe) = if let Some(ref dgpu) = dual_ctx.dgpu {
                        let budget = gpu_probe
                            .as_ref()
                            .map(|b| b.tier0_budget_bytes as usize)
                            .unwrap_or(512 * 1024 * 1024);
                        let total_model_experts =
                            (cfg.n_layers - cfg.n_dense_layers) * cfg.n_experts;
                        let mut safe_slots = (budget / slot_size.max(1024))
                            .min(total_model_experts)
                            .max(2);
                        let mut arena_opt = None;
                        while safe_slots >= 16 {
                            let vram_cap = safe_slots * slot_size;
                            match versorc_tiering::VramHotExpertArena::new(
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

                        let pipe = match versorc_tiering::VulkanTriAttractorPipeline::create(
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
                            match versorc_tiering::VramFusedMoePipeline::create(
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
                        match versorc_tiering::VulkanTriAttractorPipeline::create(Arc::clone(igpu))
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

        let tier_store = versorc_tiering::PhysicalTierStore::with_vram_and_backing(
            vram_arena,
            dram_cap,
            zram_cap,
            Some(backing_reader),
        )
        .ok()
        .map(Arc::new);

        if let Some(ref store) = tier_store {
            store.update_dynamic_capacities(tier_budgets.dram_budget_bytes as usize, 0);
            let vram_cap_slots = store.vram_total_slots();
            for l in cfg.n_dense_layers..cfg.n_layers {
                for e in 0..cfg.n_experts {
                    if let Some(entry) = vrc.moe_expert_entry(l, e) {
                        let id = versorc_tiering::BlockId::new(
                            l as u16,
                            e as u16,
                            versorc_tiering::BlockKind::RoutedExpert,
                        );
                        let off = entry.cold_payload_offset;
                        let len = entry.cold_payload_bytes as usize;
                        let slice = unsafe {
                            std::slice::from_raw_parts(vrc.raw_mmap_ptr().add(off as usize), len)
                        };
                        let digest = versorc_tiering::WeightDigest([0u8; 32]);

                        let desc = versorc_tiering::BlockDescriptor {
                            id,
                            gate_bytes: entry.gate_bytes,
                            up_bytes: entry.up_bytes,
                            down_bytes: entry.down_bytes,
                            down_ggml_type: entry.format_type,
                            digest,
                        };
                        let target_tier = if store.vram_hot_blocks() < vram_cap_slots {
                            versorc_tiering::MemoryTier::VramHot
                        } else {
                            versorc_tiering::MemoryTier::DramWarm
                        };
                        let _ = store.ingest_block_with_nvme_offset(desc, slice, target_tier, off);
                        tier_governor.register_block(id, len as u64, target_tier);
                    }
                }
            }
        }

        let full_model_pipeline = if let (Some(ref store), Some(ref g_pipe)) =
            (&tier_store, &gpu_pipeline)
        {
            let total_exp = (cfg.n_layers - cfg.n_dense_layers) * cfg.n_experts;
            let out_fmt = vrc.global_tensors.output_format;
            let all_vram = !is_clifford3_container
                && cfg.n_dense_layers == 0
                && cfg.n_shared == 0
                && store.vram_hot_blocks() == total_exp
                && (out_fmt == versorc_core::vrc::VRC_TENSOR_FORMAT_ASYM64
                    || out_fmt == versorc_core::vrc::VRC_TENSOR_FORMAT_FP16);

            if all_vram {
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
                        let id = versorc_tiering::BlockId::new(
                            l as u16,
                            e as u16,
                            versorc_tiering::BlockKind::RoutedExpert,
                        );
                        if let Some((abuf, byte_off, _)) = store.get_vram_slot_info(&id) {
                            arena_buf_handle = Some(abuf);
                            slot_u32_offsets.push((byte_off / 4) as u32);
                        } else {
                            build_ok = false;
                            break;
                        }
                    }
                    if !build_ok {
                        break;
                    }

                    layer_offsets.push(versorc_tiering::LayerDenseOffsets {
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

                let entry0 = vrc.moe_expert_entry(0, 0);
                let gate_u32_len = entry0.map(|e| e.gate_bytes / 4).unwrap_or(0);
                let up_u32_len = entry0.map(|e| e.up_bytes / 4).unwrap_or(0);

                let is_standard_scales = (cfg.embedding_scale - 1.0).abs() < 1e-4
                    && (cfg.residual_scale - 1.0).abs() < 1e-4
                    && cfg.attention_scale.is_none()
                    && (cfg.logit_scale - 1.0).abs() < 1e-4;

                if let Some(arena_buf) =
                    arena_buf_handle.filter(|_| is_standard_scales && build_ok && gate_u32_len > 0)
                {
                    let full_cfg = versorc_tiering::FullModelGpuConfig {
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
                        gate_u32_len,
                        up_u32_len,
                        lm_head_quant_type: out_fmt,
                    };
                    match versorc_tiering::VramFullModelPipeline::create(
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
                            println!(
                                "\x1b[38;2;0;225;255m[FULL-MODEL GPU GRAPH READY] 100% VRAM Single-Submit Pipeline active ({:.1} MB dense + LM head pinned) on {}\x1b[0m",
                                (dense_weights_blob.len() + norms_blob.len() * 4 + routers_blob.len() * 4) as f64 / 1_048_576.0,
                                g_pipe.device.device_name
                            );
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

        let kc = vec![vec![0.0f32; max_ctx * kv_dim]; cfg.n_layers];
        let vc = kc.clone();
        let (k_cache, v_cache) = (kc, vc);

        let buf_trace_ids = vec![0u32; cfg.n_layers * cfg.top_k];
        let versor_seed = vrc.global_tensors.resolved_versor_seed();
        let is_clifford3 = h.is_clifford3() || is_clifford3_container;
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
            is_clifford3,
            versor_seed,
            versor_d,
            versor_attn_ctx,
            versor_ff_exp,
            versor_ff_dense,
            versor_ff_shexp,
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
            let vrc = versorc_core::vrc::VrcMmapModel::open(vp)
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

        let gpu_probe = versorc_tiering::probe_discrete_gpu_vram(0.75).ok();
        let pinned_shexp_bytes = if cfg.n_shared > 0 {
            (cfg.n_layers as u64) * 11_200_000
        } else {
            0
        };
        let tier_budgets =
            versorc_tiering::DeviceTierBudgets::from_physical_telemetry(0.75, pinned_shexp_bytes);
        let half_life_ticks = ((cfg.n_layers as u64) * 32).max(512);
        let mut tier_governor =
            versorc_tiering::ThermalCoolingGovernor::new(tier_budgets, half_life_ticks, 2);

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
                let id = versorc_tiering::BlockId::new(
                    l as u16,
                    e as u16,
                    versorc_tiering::BlockKind::RoutedExpert,
                );
                tier_governor.register_block(id, exp_bytes, versorc_tiering::MemoryTier::DramWarm);
            }
            if cfg.n_shared > 0 {
                let s_id = versorc_tiering::BlockId::new(
                    l as u16,
                    0,
                    versorc_tiering::BlockKind::SharedExpert,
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
                tier_governor.register_block(s_id, s_bytes, versorc_tiering::MemoryTier::VramHot);
            }
        }

        let dram_cap = explicit_dram_budget
            .unwrap_or_else(|| (tier_budgets.dram_budget_bytes as usize).max(64 * 1024 * 1024));
        let zram_cap = explicit_zram_budget
            .unwrap_or_else(|| (tier_budgets.zram_budget_bytes as usize).max(64 * 1024 * 1024));

        let backing_reader = if let Some(ref vrc) = vrc_model {
            Arc::new(unsafe {
                versorc_tiering::GgufDirectBackingReader::from_raw_mmap(
                    vrc.raw_mmap_ptr(),
                    vrc.raw_mmap_len(),
                )
            })
        } else {
            Arc::new(unsafe {
                versorc_tiering::GgufDirectBackingReader::from_raw_mmap(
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
            Option<Arc<versorc_tiering::VramHotExpertArena>>,
            Option<Arc<versorc_tiering::VulkanTriAttractorPipeline>>,
            Option<Arc<versorc_tiering::VulkanTriAttractorPipeline>>,
            Option<Arc<versorc_tiering::VramFusedMoePipeline>>,
        );
        let (vram_arena, gpu_pipeline, igpu_pipeline, fused_moe_pipeline): VulkanMoEPipelineBundle =
            if vrc_model.is_some() && cfg.d_model % 64 == 0 && cfg.d_ff_exp % 64 == 0 {
                if let Ok(dual_ctx) = versorc_tiering::DualGpuVulkanContext::init(0.75) {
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
                        let arena = match versorc_tiering::VramHotExpertArena::new(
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

                        let pipe = match versorc_tiering::VulkanTriAttractorPipeline::create(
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
                            match versorc_tiering::VramFusedMoePipeline::create(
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
                        match versorc_tiering::VulkanTriAttractorPipeline::create(Arc::clone(igpu))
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

        let tier_store = versorc_tiering::PhysicalTierStore::with_vram_and_backing(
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
                        if let Some(entry) = vrc.moe_expert_entry(l, e) {
                            let id = versorc_tiering::BlockId::new(
                                l as u16,
                                e as u16,
                                versorc_tiering::BlockKind::RoutedExpert,
                            );
                            let off = entry.cold_payload_offset;
                            let len = entry.cold_payload_bytes as usize;
                            let slice = unsafe {
                                std::slice::from_raw_parts(
                                    vrc.raw_mmap_ptr().add(off as usize),
                                    len,
                                )
                            };
                            let digest = versorc_tiering::WeightDigest::of(&[slice]);

                            let desc = versorc_tiering::BlockDescriptor {
                                id,
                                gate_bytes: entry.gate_bytes,
                                up_bytes: entry.up_bytes,
                                down_bytes: entry.down_bytes,
                                down_ggml_type: entry.format_type,
                                digest,
                            };
                            let target_tier = if store.vram_hot_blocks() < vram_cap_slots {
                                versorc_tiering::MemoryTier::VramHot
                            } else {
                                versorc_tiering::MemoryTier::DramWarm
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
                            let id = versorc_tiering::BlockId::new(
                                l as u16,
                                e as u16,
                                versorc_tiering::BlockKind::RoutedExpert,
                            );
                            let g_off = reader.data_offset + g.offset + (e * g_per) as u64;
                            let u_off = reader.data_offset + u.offset + (e * u_per) as u64;
                            let d_off = reader.data_offset + d.offset + (e * d_per) as u64;

                            let desc = versorc_tiering::BlockDescriptor {
                                id,
                                gate_bytes: g_per as u32,
                                up_bytes: u_per as u32,
                                down_bytes: d_per as u32,
                                down_ggml_type: d.tensor_type,
                                digest: versorc_tiering::WeightDigest([0; 32]),
                            };
                            let extents = vec![
                                versorc_tiering::NvmeExtent {
                                    offset: g_off,
                                    len: g_per,
                                },
                                versorc_tiering::NvmeExtent {
                                    offset: u_off,
                                    len: u_per,
                                },
                                versorc_tiering::NvmeExtent {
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
                    .is_some_and(|e| e.format_type == versorc_core::VRC_EXPERT_FORMAT_CLIFFORD3)
        });
        let versor_seed = versorc_core::vrc::VRC_CLIFFORD3_DEFAULT_SEED;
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
            is_clifford3,
            versor_seed,
            versor_d,
            versor_attn_ctx,
            versor_ff_exp,
            versor_ff_dense,
            versor_ff_shexp,
        })
    }

    /// Attaches a remote distributed MoE dispatcher (powered by `versorc-libdis`).
    pub fn with_remote_dispatcher(mut self, dispatcher: ParallelDistributedMoEDispatcher) -> Self {
        self.dispatcher = Some(dispatcher);
        self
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
    pub fn tier_store(&self) -> Option<&Arc<versorc_tiering::PhysicalTierStore>> {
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
                let id = versorc_tiering::BlockId::new(
                    l as u16,
                    e as u16,
                    versorc_tiering::BlockKind::RoutedExpert,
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
            let layer_clifford3 = self.is_clifford3
                || self
                    .vrc_autonomous
                    .as_ref()
                    .and_then(|v| v.layer_descriptor(l))
                    .is_some_and(|desc| {
                        desc.format_flags == versorc_core::VRC_TENSOR_FORMAT_CLIFFORD3
                    });
            if eval_packed_swiglu_vrc(
                shexp,
                n_ff,
                d,
                h,
                layer_clifford3,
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
            let layer_clifford3 = self.is_clifford3
                || self
                    .vrc_autonomous
                    .as_ref()
                    .and_then(|v| v.layer_descriptor(l))
                    .is_some_and(|desc| {
                        desc.format_flags == versorc_core::VRC_TENSOR_FORMAT_CLIFFORD3
                    });
            if eval_packed_swiglu_vrc(
                shexp,
                n_ff,
                d,
                h,
                layer_clifford3,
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
        store_opt: &Option<Arc<versorc_tiering::PhysicalTierStore>>,
        vrc_autonomous: &Option<Arc<versorc_core::vrc::VrcAutonomousModel>>,
        vrc_model: &Option<Arc<versorc_core::vrc::VrcMmapModel>>,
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
                    .is_some_and(|e| e.format_type == versorc_core::VRC_EXPERT_FORMAT_CLIFFORD3)
            } else if let Some(ref vrc) = vrc_model {
                vrc.moe_expert_entry(l, expert)
                    .is_some_and(|e| e.format_type == versorc_core::VRC_EXPERT_FORMAT_CLIFFORD3)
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

                        if format_type == versorc_core::VRC_EXPERT_FORMAT_CLIFFORD3 {
                            versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2(
                                g_bytes, n_ff, d_padded, &h_rot, &mut gate,
                            );
                            versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2(
                                u_bytes, n_ff, d_padded, &h_rot, &mut up,
                            );
                            for i in 0..n_ff {
                                act[i] = silu(gate[i]) * up[i];
                            }
                            let act_rot = clifford3_rotate_input(&act, versor_ff, versor_seed);
                            versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2(
                                d_bytes,
                                d,
                                ff_padded,
                                &act_rot,
                                &mut local_out,
                            );
                        } else {
                            versorc_core::gguf::matvec_asym64(
                                g_bytes, n_ff, d, h, h_sums, &mut gate,
                            );
                            versorc_core::gguf::matvec_asym64(u_bytes, n_ff, d, h, h_sums, &mut up);
                            for i in 0..n_ff {
                                act[i] = silu(gate[i]) * up[i];
                            }
                            let act_sums = versorc_core::gguf::block_sums(&act);
                            versorc_core::gguf::matvec_asym64(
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

    fn vrc_expert_entry_layout(
        vrc_autonomous: &Option<Arc<versorc_core::vrc::VrcAutonomousModel>>,
        vrc_model: &Option<Arc<versorc_core::vrc::VrcMmapModel>>,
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
        store_opt: &Option<Arc<versorc_tiering::PhysicalTierStore>>,
        gpu_pipeline: &Option<Arc<versorc_tiering::VulkanTriAttractorPipeline>>,
        fused_moe_pipeline: &Option<Arc<versorc_tiering::VramFusedMoePipeline>>,
        vrc_autonomous: &Option<Arc<versorc_core::vrc::VrcAutonomousModel>>,
        vrc_model: &Option<Arc<versorc_core::vrc::VrcMmapModel>>,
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
                let id = versorc_tiering::BlockId::new(
                    l as u16,
                    expert as u16,
                    versorc_tiering::BlockKind::RoutedExpert,
                );
                if let Some((_vram_buf, vram_offset, _vram_len)) = store.get_vram_slot_info(&id) {
                    let (gl, ul, dl, fmt) =
                        Self::vrc_expert_entry_layout(vrc_autonomous, vrc_model, l, expert);
                    let q_type = if fmt == versorc_core::VRC_EXPERT_FORMAT_CLIFFORD3 {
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
                let id = versorc_tiering::BlockId::new(
                    l as u16,
                    expert as u16,
                    versorc_tiering::BlockKind::RoutedExpert,
                );
                if let Some((vram_buf, vram_offset, _vram_len)) = store.get_vram_slot_info(&id) {
                    let t_vram = std::time::Instant::now();
                    let (g_len, u_len, d_len, fmt) =
                        Self::vrc_expert_entry_layout(vrc_autonomous, vrc_model, l, expert);

                    if g_len > 0 {
                        let is_c3 = fmt == versorc_core::VRC_EXPERT_FORMAT_CLIFFORD3;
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
        let h_sums = versorc_core::gguf::block_sums(h);

        if self.vrc_autonomous.is_some() || self.vrc_model.is_some() {
            // Partition routed experts into VRAM and DRAM sets
            let (vram_selected, dram_selected) =
                if let (Some(_), Some(s)) = (&self.gpu_pipeline, &store_opt) {
                    selected.iter().cloned().partition(|&(expert, _)| {
                        let id = versorc_tiering::BlockId::new(
                            l as u16,
                            expert as u16,
                            versorc_tiering::BlockKind::RoutedExpert,
                        );
                        s.get_tier(&id) == Some(versorc_tiering::MemoryTier::VramHot)
                    })
                } else {
                    (Vec::new(), selected.to_vec())
                };

            let mut vram_out = vec![0.0f32; d];

            let dram_out: Vec<f32> = if !vram_selected.is_empty() && !dram_selected.is_empty() {
                // Colibri Concurrency: Overlap GPU VRAM dispatches and CPU DRAM parallel kernels
                let ((), res_dram) = rayon::join(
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
                res_dram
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
                vec![0.0f32; d]
            } else {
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
            };

            for i in 0..d {
                out[i] = vram_out[i] + dram_out[i];
            }
            return Ok(());
        }

        // Pure GGUF Fallback (for non-VRC legacy models)
        let mut exp_out = vec![0.0f32; d];
        for &(expert, w) in selected {
            let (g_info, _) =
                self.expert_view(&format!("blk.{}.ffn_gate_exps.weight", l), expert)?;
            let (u_info, _) = self.expert_view(&format!("blk.{}.ffn_up_exps.weight", l), expert)?;
            let (d_info, _) =
                self.expert_view(&format!("blk.{}.ffn_down_exps.weight", l), expert)?;

            let is_vrc = g_info.tensor_type == versorc_core::vrc::VRC_EXPERT_FORMAT_ASYM64;

            let g_len = g_info.size_bytes;
            let u_len = u_info.size_bytes;
            let d_len = d_info.size_bytes;

            let mut gate = vec![0.0f32; n_ff];
            let mut up = vec![0.0f32; n_ff];

            if let Some(ref store) = store_opt {
                let id = versorc_tiering::BlockId::new(
                    l as u16,
                    expert as u16,
                    versorc_tiering::BlockKind::RoutedExpert,
                );
                let _ = store.read_expert(id, &mut self.expert_scratch)?;

                let g_bytes = &self.expert_scratch[0..g_len];
                let u_bytes = &self.expert_scratch[g_len..g_len + u_len];
                let d_bytes = &self.expert_scratch[g_len + u_len..g_len + u_len + d_len];

                if is_vrc {
                    versorc_core::gguf::matvec_asym64(g_bytes, n_ff, d, h, &h_sums, &mut gate);
                    versorc_core::gguf::matvec_asym64(u_bytes, n_ff, d, h, &h_sums, &mut up);
                    let mut act = vec![0.0f32; n_ff];
                    for i in 0..n_ff {
                        act[i] = silu(gate[i]) * up[i];
                    }
                    let act_sums = versorc_core::gguf::block_sums(&act);
                    versorc_core::gguf::matvec_asym64(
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

                    let mut act = vec![0.0f32; n_ff];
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
                    versorc_core::gguf::matvec_asym64(g_bytes, n_ff, d, h, &h_sums, &mut gate);
                    versorc_core::gguf::matvec_asym64(u_bytes, n_ff, d, h, &h_sums, &mut up);
                    let mut act = vec![0.0f32; n_ff];
                    for i in 0..n_ff {
                        act[i] = silu(gate[i]) * up[i];
                    }
                    let act_sums = versorc_core::gguf::block_sums(&act);
                    versorc_core::gguf::matvec_asym64(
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

                    let mut act = vec![0.0f32; n_ff];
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

        // 100% VRAM Single-Submit Full-Model Fast Path
        if self.gpu_pipeline.is_some()
            && self.fused_moe_pipeline.is_some()
            && self.dispatcher.is_none()
            && std::env::var("VERSORC_DS_NOKV").is_err()
        {
            if let (Some(ref full_pipe), Some(ref vrc)) =
                (&self.full_model_pipeline, &self.vrc_autonomous)
            {
                if pos < full_pipe.cfg.max_seq_len {
                    let raw_emb = vrc.token_embd_bytes();
                    let bpr = d * 2; // FP16
                    let rows = vrc.header.vocab_size as usize;
                    let tid = (token as usize).min(rows.saturating_sub(1));
                    let chunk = &raw_emb[tid * bpr..(tid + 1) * bpr];
                    dequantize_tensor_chunk_into(1, chunk, d, &mut self.buf_x)?;

                    if compute_logits && self.logits.len() != rows {
                        self.logits.resize(rows, 0.0);
                    }

                    let t_gpu = Instant::now();
                    full_pipe.forward_full_token(
                        &self.buf_x,
                        pos,
                        compute_logits,
                        &mut self.logits,
                        &mut self.buf_trace_ids,
                    )?;
                    let gpu_dur = t_gpu.elapsed();

                    let total_active = (n_layers * self.cfg.top_k) as u64;
                    if let Some(ref store) = self.tier_store {
                        let per_exp = gpu_dur / (total_active.max(1) as u32);
                        store.record_vram_hits_batch(total_active, per_exp);
                    }
                    self.pool_hits += total_active;

                    for l in 0..n_layers {
                        let base = l * self.cfg.top_k;
                        for k in 0..self.cfg.top_k {
                            let e = self.buf_trace_ids[base + k] as usize;
                            self.expert_trace.push((l, e));
                        }
                    }

                    return Ok(());
                }
            }
        }

        // 1. embedding row
        let mut x = vec![0.0f32; d];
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
            for v in x.iter_mut() {
                *v *= self.cfg.embedding_scale;
            }
        }

        // Predictive lookahead: routing for layer L depends on layer L-1's output, so a
        // true one-layer lookahead is impossible in a sequential decoder. What is
        // available is the previous token's routing, which is sticky across adjacent
        // tokens (the arbiter measures ~98% reuse). Kick those pages off now so the
        // per-layer miss later is a minor fault, not a disk read.
        if self.prefetch {
            for l in self.cfg.n_dense_layers..n_layers {
                let ids = self.prev_routing[l].clone();
                self.prefetch_experts(l, &ids);
            }
        }

        let mut normed = vec![0.0f32; d];
        let mut q = vec![0.0f32; d];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut ctx = vec![0.0f32; d];
        let mut proj = vec![0.0f32; d];
        let mut ffn = vec![0.0f32; d];
        let mut y_moe = vec![0.0f32; d];
        let mut scores = vec![0.0f32; pos + 1];

        let has_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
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

                let is_attn_clifford3 = self.is_clifford3
                    || vrc.layer_descriptor(l).is_some_and(|desc| {
                        desc.format_flags == versorc_core::VRC_TENSOR_FORMAT_CLIFFORD3
                    });
                if is_attn_clifford3 {
                    let normed_rot =
                        clifford3_rotate_input(&normed, self.versor_d.as_ref(), self.versor_seed);
                    let d_padded = d.div_ceil(128) * 128;
                    versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2(
                        q_bytes,
                        nh * hd,
                        d_padded,
                        &normed_rot,
                        &mut q,
                    );
                    versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2(
                        k_bytes,
                        nkv * hd,
                        d_padded,
                        &normed_rot,
                        &mut k,
                    );
                    versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2(
                        v_bytes,
                        nkv * hd,
                        d_padded,
                        &normed_rot,
                        &mut v,
                    );
                } else {
                    let normed_sums = versorc_core::gguf::block_sums(&normed);
                    versorc_core::gguf::matvec_asym64(
                        q_bytes,
                        nh * hd,
                        d,
                        &normed,
                        &normed_sums,
                        &mut q,
                    );
                    versorc_core::gguf::matvec_asym64(
                        k_bytes,
                        nkv * hd,
                        d,
                        &normed,
                        &normed_sums,
                        &mut k,
                    );
                    versorc_core::gguf::matvec_asym64(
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

            let kc = &mut self.k_cache[l];
            let vc = &mut self.v_cache[l];
            kc[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
            vc[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);

            ctx.fill(0.0);
            let scale = self
                .cfg
                .attention_scale
                .unwrap_or_else(|| 1.0 / (hd as f32).sqrt());
            let attend_to = if std::env::var("VERSORC_DS_NOKV").is_ok() {
                pos
            } else {
                0
            };
            let gqa_ratio = (nh / nkv).max(1);
            for h in 0..nh {
                let kvh = h / gqa_ratio;
                let qb = h * hd;
                for (rel_t, score_slot) in scores[attend_to..=pos].iter_mut().enumerate() {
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
                for s in scores.iter_mut().take(attend_to) {
                    *s = f32::NEG_INFINITY;
                }
                let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let inv = 1.0 / sum;
                for (rel_t, &score) in scores[attend_to..=pos].iter().enumerate() {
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
                let is_out_clifford3 = self.is_clifford3
                    || vrc.layer_descriptor(l).is_some_and(|desc| {
                        desc.format_flags == versorc_core::VRC_TENSOR_FORMAT_CLIFFORD3
                    });
                if is_out_clifford3 {
                    let ctx_rot = clifford3_rotate_input(
                        &ctx,
                        self.versor_attn_ctx.as_ref(),
                        self.versor_seed,
                    );
                    let ctx_padded = (nh * hd).div_ceil(128) * 128;
                    versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2(
                        out_bytes, d, ctx_padded, &ctx_rot, &mut proj,
                    );
                } else {
                    let ctx_sums = versorc_core::gguf::block_sums(&ctx);
                    versorc_core::gguf::matvec_asym64(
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

            if std::env::var("VERSORC_DS_DIAG").is_ok() && (l == 0 || l == 14 || l == 27) {
                let n: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
                eprintln!("  [diag] pos {} layer {} |x|_2 = {:.4}", pos, l, n);
            }
            if self.prefetch && l + 1 < n_layers {
                // Draft oracle (Slowly Evolving Embeddings): layer L+1's router is
                // evaluated on x_attn^(L) normalised by layer L+1's own ffn_norm, i.e.
                // one full FFN before the true routing input exists. The prediction is
                // approximate; Recall@6 below measures how approximate, per layer.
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
                let mut y_shared = vec![0.0f32; d];
                if self.cfg.n_shared > 0 {
                    self.shared_experts(l, &normed, &mut y_shared)?;
                }

                let router_name = format!("blk.{}.ffn_gate_inp.weight", l);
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
                self.prev_routing[l] = ids.clone();
                // Recall@k of the early draft against the exact selection.
                if self.draft_pred[l].len() == ids.len() {
                    let hits = self.draft_pred[l]
                        .iter()
                        .filter(|d| ids.contains(d))
                        .count() as u64;
                    self.recall_hits[l] += hits;
                    self.recall_total[l] += ids.len() as u64;
                }
                // SLRU decides residency: resident experts are evaluated directly; only
                // non-resident ones get a disk hint. plan_and_record returns both lists.
                let plan = self.placement.as_mut().map(|p| {
                    let keys: Vec<(ExpertKey, f32)> = selected
                        .iter()
                        .map(|(e, w)| (ExpertKey::new(l, *e), *w))
                        .collect();
                    p.plan_and_record(pos as u64, &keys)
                });
                // Measured: gating WILLNEED on logical residency regressed faults
                // (4729 vs ~2687 majflt/tok) because an arbiter-"resident" expert is
                // not a physically-resident page on this RAM-starved host. Keep the
                // blanket hint (all six) but record the logical hit/fetch split.
                self.prefetch_experts(l, &ids);
                if let Some(ref p) = plan {
                    self.pool_hits += p.hits.len() as u64;
                    self.pool_fetches += p.fetch.len() as u64;
                }

                if let Some(ref mut gov) = self.tier_governor {
                    let block_ids: Vec<versorc_tiering::BlockId> = ids
                        .iter()
                        .map(|&e| {
                            versorc_tiering::BlockId::new(
                                l as u16,
                                e as u16,
                                versorc_tiering::BlockKind::RoutedExpert,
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

                let mut local_selected: [(usize, f32); crate::moe_distributed::MAX_TOP_K] =
                    [(0, 0.0); crate::moe_distributed::MAX_TOP_K];
                let mut n_local = 0;
                let mut remote_selected: [(usize, f32); crate::moe_distributed::MAX_TOP_K] =
                    [(0, 0.0); crate::moe_distributed::MAX_TOP_K];
                let mut n_remote = 0;

                let has_remote = if let Some(ref disp) = self.dispatcher {
                    for &(expert, w) in &selected {
                        if !disp.shard_map.is_local(l, expert) {
                            if n_remote < crate::moe_distributed::MAX_TOP_K {
                                remote_selected[n_remote] = (expert, w);
                                n_remote += 1;
                            }
                        } else if n_local < crate::moe_distributed::MAX_TOP_K {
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
                        versorc_libdis::saxpy_accumulate_dispatched(
                            1.0,
                            &disp.remote_lane[..d],
                            &mut y_moe,
                        );
                    }

                    if failed_remote_w > 0.0 && failed_remote_w < 1.0 {
                        let factor = 1.0 / (1.0 - failed_remote_w);
                        versorc_tiering::scale_slice_simd(&mut y_moe, factor);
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
            if embd_format == versorc_core::vrc::VRC_TENSOR_FORMAT_ASYM64 {
                let normed_sums = versorc_core::gguf::block_sums(&normed);
                versorc_core::gguf::matvec_asym64(
                    out_bytes,
                    n_vocab,
                    d,
                    &normed,
                    &normed_sums,
                    &mut self.logits,
                );
            } else if embd_format == versorc_core::vrc::VRC_TENSOR_FORMAT_FP16 {
                let u16_slice = unsafe {
                    std::slice::from_raw_parts(out_bytes.as_ptr() as *const u16, n_vocab * d)
                };
                versorc_core::gguf::matvec_f16_f32_parallel(
                    u16_slice,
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
        let mut logits = vec![0.0f32; n_vocab];
        self.matvec(out_name, &normed, &mut logits)?;
        if self.cfg.logit_scale != 1.0 {
            for l in logits.iter_mut() {
                *l /= self.cfg.logit_scale;
            }
        }
        self.logits = logits;
        Ok(())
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
            versorc_tiering::active_thermal_pace_check(step, 4)?;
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

    /// Resets KV cache and trace counters for a fresh conversation.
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
    }

    /// Prefills `tokens` reusing any matching prefix already present in `self.kv_tokens`.
    /// Skips re-computation of tokens already loaded in KV-cache (Radix/Prefix Caching).
    /// Returns `(next_pos, reused_prefix_count)`.
    pub fn prefill_cached(&mut self, tokens: &[u32]) -> Result<(usize, usize), String> {
        self.prefill_cached_with_progress(tokens, |_, _| true)
    }

    /// Prefills `tokens` reusing prefix cache, invoking `on_progress(processed, total)` periodically.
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
            self.kv_tokens.clear();
            self.recent_tokens.clear();
            return Ok((0, 0));
        }

        // 1. Calculate common prefix with current KV-cache
        let max_common = target_prefill_len.min(self.kv_tokens.len());
        let common_prefix = self.kv_tokens[..max_common]
            .iter()
            .zip(&tokens[..max_common])
            .take_while(|(a, b)| a == b)
            .count();

        // 2. Truncate kv_tokens to the common prefix
        self.kv_tokens.truncate(common_prefix);

        // 3. Populate recent_tokens with the most recent context up to common_prefix
        self.recent_tokens.clear();
        let history_start = common_prefix.saturating_sub(256);
        self.recent_tokens
            .extend_from_slice(&tokens[history_start..common_prefix]);

        // 4. Prefill only newly appended tokens
        let mut pos = common_prefix;
        for &t in &tokens[common_prefix..target_prefill_len] {
            if pos >= self.max_ctx {
                return Err(format!(
                    "Prompt position {} exceeds max context {}",
                    pos, self.max_ctx
                ));
            }
            self.forward_with_logits(t, pos, false)?;
            self.recent_tokens.push(t);
            pos += 1;
            if !on_progress(pos, target_prefill_len) {
                return Err("Prefill cancelled".to_string());
            }
        }

        if self.recent_tokens.len() > 256 {
            let excess = self.recent_tokens.len() - 256;
            self.recent_tokens.drain(0..excess);
        }

        Ok((pos, common_prefix))
    }

    /// Prefills `tokens` starting at `start_pos` without evaluating the LM Head (`compute_logits = false`).
    /// Used when the caller will subsequently pass the next token into `step_generate`.
    pub fn prefill_at(&mut self, tokens: &[u32], start_pos: usize) -> Result<usize, String> {
        let mut pos = start_pos;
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
            self.recent_tokens.push(t);
            pos += 1;
        }
        if self.recent_tokens.len() > 256 {
            let excess = self.recent_tokens.len() - 256;
            self.recent_tokens.drain(0..excess);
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
        self.recent_tokens.push(token);
        if self.recent_tokens.len() > 256 {
            let excess = self.recent_tokens.len() - 256;
            self.recent_tokens.drain(0..excess);
        }
        self.forward(token, pos)?;
        let (next_tok, should_stop) = crate::sampler::sample_token_constrained(
            &mut self.logits,
            &self.recent_tokens,
            params,
            rng_unit,
            constraint,
        );
        Ok((next_tok, should_stop))
    }

    /// Single autoregressive generation step. Forwards `token` at `pos`, then samples
    /// the next token using `params` with repetition penalty applied across recent history.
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
}
