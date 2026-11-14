// ============================================================================
// VERSORC-RUNTIME: PURE RUST COMPLETE TRANSFORMER EXECUTION PIPELINE
// License: Apache-2.0
//
// End-to-End Autoregressive Generation:
// Token Embedding -> Attention Pre-Norm -> GQA (12:2) Attention + RoPE ->
// FFN Pre-Norm -> VersorC Dual-Stratum FFN (Hot FP16 + E8 Cold 2-bit) -> LM-Head
// ============================================================================

use crate::architecture::{
    ArchitectureBuilder, LayerRuntimeState, LayerSequenceOperator, ModelArchitecture,
};
use crate::attention::{GqaAttentionLayer, GqaConfig, RoPeTable};
use crate::engine::VrcRuntimeEngine;
use crate::kv_cache::KvCache;
use crate::sampler::SamplingParams;
use std::sync::Arc;
use versorc_core::GgufMmapTensorReader;

/// Computes Root Mean Square Normalization (RMSNorm) with scaling weights.
#[inline(always)]
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());

    let d = x.len();
    let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
    let scale = 1.0 / (sum_sq / d as f32 + eps).sqrt();

    for i in 0..d {
        out[i] = x[i] * scale * weight[i];
    }
}

/// Pure-Rust End-to-End Transformer Context for Autoregressive Serving.
/// Token-level stage accumulator. `attn_*` and `lm_head` are exact `Instant`
/// spans; `rms_norm`/`ffn` are derived by the reporting harness (labelled as such).
#[derive(Default, Clone, Copy, Debug)]
pub struct StageSpans {
    pub tokens: u64,
    pub lm_head_us: f64,
    pub rms_pre_attn_us: f64,
    pub embed_us: f64,
    pub sampler_us: f64,
    pub head_copy_us: f64,
    pub rms_pre_ffn_us: f64,
    pub residual_us: f64,
    pub head_weights_bytes: u64,
    pub head_tensor_type: u32,
}

pub struct VersorCTransformer {
    pub engine: VrcRuntimeEngine,
    pub d_model: usize,
    pub total_layers: usize,
    pub vocab_size: usize,
    pub eps: f32,

    // Embedding & Output Weights
    pub token_embd: Vec<f32>,     // [vocab_size, d_model]
    pub output_weights: Vec<f32>, // [vocab_size, d_model]

    // Normalization Layers
    pub attn_norm_weights: Vec<Vec<f32>>, // [total_layers][d_model]
    pub ffn_norm_weights: Vec<Vec<f32>>,  // [total_layers][d_model]
    pub final_norm_weight: Vec<f32>,      // [d_model]

    // Architecture & Sequence Operators
    pub architecture: ModelArchitecture,
    pub sequence_operators: Vec<LayerSequenceOperator>,
    pub sequence_states: Vec<LayerRuntimeState>,

    // Optional GQA Attention & KV-Cache
    pub gqa_layers: Vec<GqaAttentionLayer>,
    pub rope: Option<RoPeTable>,
    pub kv_cache: Option<KvCache>,
    pub gguf_reader: Option<Arc<GgufMmapTensorReader>>,
    pub curr_pos: usize,
    /// Token-level stage accumulator (see `StageSpans`).
    pub spans: StageSpans,

    // Preallocated Execution Buffers (Zero Allocations in Generation Loop)
    hidden_state: Vec<f32>,
    norm_buffer: Vec<f32>,
    attn_out_buffer: Vec<f32>,
    ffn_out_buffer: Vec<f32>,
    pub logits_buffer: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    act_buf: Vec<f32>,
}

impl VersorCTransformer {
    /// Creates a new VersorCTransformer from an existing VrcRuntimeEngine.
    pub fn new(
        engine: VrcRuntimeEngine,
        vocab_size: usize,
        token_embd: Vec<f32>,
        output_weights: Vec<f32>,
        attn_norm_weights: Vec<Vec<f32>>,
        ffn_norm_weights: Vec<Vec<f32>>,
        final_norm_weight: Vec<f32>,
    ) -> Self {
        let d_model = engine.d_model();
        let total_layers = engine.total_layers();
        let intermediate_size = engine.intermediate_size().max(8960);

        Self {
            engine,
            d_model,
            total_layers,
            vocab_size,
            eps: 1e-6,
            token_embd,
            output_weights,
            attn_norm_weights,
            ffn_norm_weights,
            final_norm_weight,
            architecture: ModelArchitecture::Llama,
            sequence_operators: Vec::new(),
            sequence_states: Vec::new(),
            gqa_layers: Vec::new(),
            rope: None,
            kv_cache: None,
            gguf_reader: None,
            curr_pos: 0,
            spans: StageSpans::default(),
            hidden_state: vec![0.0f32; d_model],
            norm_buffer: vec![0.0f32; d_model],
            attn_out_buffer: vec![0.0f32; d_model],
            ffn_out_buffer: vec![0.0f32; d_model],
            logits_buffer: vec![0.0f32; vocab_size],
            gate_buf: vec![0.0f32; intermediate_size],
            up_buf: vec![0.0f32; intermediate_size],
            act_buf: vec![0.0f32; intermediate_size],
        }
    }

    /// Attaches architecture-specific sequence operators (Hybrid SSM / GQA, etc.)
    pub fn with_architecture(
        mut self,
        arch: ModelArchitecture,
        reader: Arc<GgufMmapTensorReader>,
        max_seq_len: usize,
    ) -> Self {
        let (operators, states, rope) = ArchitectureBuilder::build_layers(
            &arch,
            self.total_layers,
            self.d_model,
            &reader,
            max_seq_len,
        );

        let n_kv_heads = match arch {
            ModelArchitecture::Qwen35 => reader
                .get_u32_meta("qwen35.attention.head_count_kv")
                .unwrap_or(4) as usize,
            _ => reader
                .get_u32_meta("qwen2.attention.head_count_kv")
                .or_else(|| reader.get_u32_meta("llama.attention.head_count_kv"))
                .unwrap_or(2) as usize,
        };
        let head_dim = match arch {
            ModelArchitecture::Qwen35 => reader
                .get_u32_meta("qwen35.attention.key_length")
                .unwrap_or(256) as usize,
            _ => {
                let n_heads = reader
                    .get_u32_meta("qwen2.attention.head_count")
                    .or_else(|| reader.get_u32_meta("llama.attention.head_count"))
                    .unwrap_or(12) as usize;
                self.d_model / n_heads.max(1)
            }
        };

        let kv_cache = KvCache::new(self.total_layers, n_kv_heads, head_dim, max_seq_len);

        self.architecture = arch;
        self.sequence_operators = operators;
        self.sequence_states = states;
        self.rope = rope;
        self.kv_cache = Some(kv_cache);
        self.gguf_reader = Some(reader);
        self
    }

    /// Attaches full Grouped-Query Attention (GQA), RoPE, and multi-layer KV-cache.
    pub fn with_gqa(
        mut self,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        max_seq_len: usize,
        reader: Arc<GgufMmapTensorReader>,
    ) -> Self {
        let config = GqaConfig {
            d_model: self.d_model,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_theta,
            max_seq_len,
        };

        let mut gqa_layers = Vec::with_capacity(self.total_layers);
        let mut ops = Vec::with_capacity(self.total_layers);
        let mut states = Vec::with_capacity(self.total_layers);
        for l in 0..self.total_layers {
            let layer = GqaAttentionLayer::new(l, config.clone());
            gqa_layers.push(layer);
            ops.push(LayerSequenceOperator::Attention(GqaAttentionLayer::new(
                l,
                config.clone(),
            )));
            states.push(LayerRuntimeState::Attention);
        }

        let rope = RoPeTable::new(head_dim, max_seq_len, rope_theta);
        let kv_cache = KvCache::new(self.total_layers, n_kv_heads, head_dim, max_seq_len);

        self.gqa_layers = gqa_layers;
        self.sequence_operators = ops;
        self.sequence_states = states;
        self.rope = Some(rope);
        self.kv_cache = Some(kv_cache);
        self.gguf_reader = Some(reader);
        self
    }

    /// Resets the KV-cache and sequence counter for a fresh conversation.
    /// Exact attention stage totals across all layers (qkv, core, out) in µs.
    pub fn attention_spans(&self) -> (f64, f64, f64) {
        // Hybrid models (qwen3next & co.) dispatch attention through
        // `sequence_operators`; dense ones through `gqa_layers`. Sum both so the
        // decode path is covered regardless of which dispatcher built the model.
        let mut acc = (0.0f64, 0.0f64, 0.0f64);
        for l in &self.gqa_layers {
            acc.0 += l.spans.qkv_us;
            acc.1 += l.spans.core_us;
            acc.2 += l.spans.out_us;
        }
        for op in &self.sequence_operators {
            if let LayerSequenceOperator::Attention(gqa) = op {
                acc.0 += gqa.spans.qkv_us;
                acc.1 += gqa.spans.core_us;
                acc.2 += gqa.spans.out_us;
            }
        }
        acc
    }

    pub fn reset_cache(&mut self) {
        self.curr_pos = 0;
        if let Some(ref mut kv) = self.kv_cache {
            kv.reset();
        }
        for state in self.sequence_states.iter_mut() {
            if let LayerRuntimeState::MambaSsm(ref mut mamba_state) = state {
                mamba_state.reset();
            }
        }
    }

    /// Advances one token through all layers and updates the KV-cache, without computing logits.
    pub fn forward_token_hidden(&mut self, token_id: u32) -> Result<(), String> {
        let tid = (token_id as usize).min(self.vocab_size.saturating_sub(1));

        // 1. Token Embedding Lookup: x_0 = token_embd[tid]
        let emb_offset = tid * self.d_model;
        let __t_emb = std::time::Instant::now();
        if emb_offset + self.d_model <= self.token_embd.len() {
            self.hidden_state
                .copy_from_slice(&self.token_embd[emb_offset..emb_offset + self.d_model]);
        } else {
            self.hidden_state.fill(0.01f32);
        }
        self.spans.embed_us += __t_emb.elapsed().as_secs_f64() * 1e6;

        let pos = self.curr_pos;

        // 2. Iterate through all L Transformer Layers
        for l in 0..self.total_layers {
            // A. Attention Pre-Norm
            let attn_norm = &self.attn_norm_weights[l];
            let __t_n1 = std::time::Instant::now();
            rms_norm(
                &self.hidden_state,
                attn_norm,
                self.eps,
                &mut self.norm_buffer,
            );
            self.spans.rms_pre_attn_us += __t_n1.elapsed().as_secs_f64() * 1e6;

            // B. Sequence Mixing Operator (Attention or Mamba SSM)
            self.attn_out_buffer.fill(0.0);
            let mut mixed = false;

            if !self.sequence_operators.is_empty() {
                if let (Some(op), Some(state)) = (
                    self.sequence_operators.get_mut(l),
                    self.sequence_states.get_mut(l),
                ) {
                    if let (Some(reader), Some(rope)) =
                        (self.gguf_reader.as_ref(), self.rope.as_ref())
                    {
                        match (op, state) {
                            (LayerSequenceOperator::Attention(gqa), _) => {
                                if let Some(ref mut kv_cache) = self.kv_cache {
                                    let kv_layer = &mut kv_cache.layers[l];
                                    if gqa
                                        .forward(
                                            &self.norm_buffer,
                                            pos,
                                            rope,
                                            kv_layer,
                                            reader,
                                            &mut self.attn_out_buffer,
                                        )
                                        .is_ok()
                                    {
                                        mixed = true;
                                    }
                                }
                            }
                            (
                                LayerSequenceOperator::MambaSsm(mamba),
                                LayerRuntimeState::MambaSsm(ref mut m_state),
                            ) => {
                                if mamba
                                    .forward(
                                        &self.norm_buffer,
                                        m_state,
                                        reader,
                                        &mut self.attn_out_buffer,
                                    )
                                    .is_ok()
                                {
                                    mixed = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            } else if let (Some(gqa), Some(rope), Some(ref mut kv_cache), Some(reader)) = (
                self.gqa_layers.get_mut(l),
                self.rope.as_ref(),
                self.kv_cache.as_mut(),
                self.gguf_reader.as_ref(),
            ) {
                let kv_layer = &mut kv_cache.layers[l];
                if gqa
                    .forward(
                        &self.norm_buffer,
                        pos,
                        rope,
                        kv_layer,
                        reader,
                        &mut self.attn_out_buffer,
                    )
                    .is_ok()
                {
                    mixed = true;
                }
            }

            if mixed {
                let __t_res = std::time::Instant::now();
                for i in 0..self.d_model {
                    self.hidden_state[i] += self.attn_out_buffer[i];
                }
                self.spans.residual_us += __t_res.elapsed().as_secs_f64() * 1e6;
            }

            // C. FFN Pre-Norm
            let ffn_norm = &self.ffn_norm_weights[l];
            let __t_n2 = std::time::Instant::now();
            rms_norm(
                &self.hidden_state,
                ffn_norm,
                self.eps,
                &mut self.norm_buffer,
            );
            self.spans.rms_pre_ffn_us += __t_n2.elapsed().as_secs_f64() * 1e6;

            // D. FFN Execution: VersorC Dual-Stratum Engine
            self.ffn_out_buffer.fill(0.0);
            let mut ffn_done = false;

            if self
                .engine
                .forward_layer(l, &self.norm_buffer, &mut self.ffn_out_buffer)
                .is_ok()
            {
                ffn_done = true;
            }

            if !ffn_done {
                if let Some(ref reader) = self.gguf_reader {
                    let gate_name = format!("blk.{}.ffn_gate.weight", l);
                    let up_name = format!("blk.{}.ffn_up.weight", l);
                    let down_name = format!("blk.{}.ffn_down.weight", l);

                    if let (
                        Some(g_info),
                        Some(g_raw),
                        Some(u_info),
                        Some(u_raw),
                        Some(d_info),
                        Some(d_raw),
                    ) = (
                        reader.tensors.get(&gate_name),
                        reader.get_tensor_data(&gate_name),
                        reader.tensors.get(&up_name),
                        reader.get_tensor_data(&up_name),
                        reader.tensors.get(&down_name),
                        reader.get_tensor_data(&down_name),
                    ) {
                        let n_hidden = (g_info.dims[1] as usize).min(self.gate_buf.len());
                        let _ = versorc_core::gguf::matvec::gguf_matvec_in_place(
                            g_info,
                            g_raw,
                            &self.norm_buffer,
                            &mut self.gate_buf[..n_hidden],
                            None,
                        );
                        let _ = versorc_core::gguf::matvec::gguf_matvec_in_place(
                            u_info,
                            u_raw,
                            &self.norm_buffer,
                            &mut self.up_buf[..n_hidden],
                            None,
                        );

                        for i in 0..n_hidden {
                            let g = self.gate_buf[i];
                            let silu_g = g / (1.0 + (-g).exp());
                            self.act_buf[i] = silu_g * self.up_buf[i];
                        }

                        let _ = versorc_core::gguf::matvec::gguf_matvec_in_place(
                            d_info,
                            d_raw,
                            &self.act_buf[..n_hidden],
                            &mut self.ffn_out_buffer,
                            None,
                        );
                        ffn_done = true;
                    }
                }
            }

            if !ffn_done {
                self.engine
                    .forward_layer(l, &self.norm_buffer, &mut self.ffn_out_buffer)
                    .map_err(|e| format!("FFN Layer {} execution failed: {:?}", l, e))?;
            }

            // E. Residual Accumulation: x_{l+1} = x_l + y_{ffn}
            for i in 0..self.d_model {
                self.hidden_state[i] += self.ffn_out_buffer[i];
            }
        }

        self.curr_pos += 1;
        Ok(())
    }

    /// Computes LM-head logits over vocabulary from current hidden state using vectorized dot products.
    pub fn compute_logits(&mut self) -> &[f32] {
        let __t_lmh = std::time::Instant::now();
        // Final RMSNorm
        rms_norm(
            &self.hidden_state,
            &self.final_norm_weight,
            self.eps,
            &mut self.norm_buffer,
        );

        // LM-Head Projection: compute logits across 100% of vocabulary (151,936 tokens)
        // Checks if output.weight can be streamed directly in native Q6_K/Q4_K to save RAM bandwidth
        use rayon::prelude::*;
        let norm_buf = &self.norm_buffer;

        if let Some(ref reader) = self.gguf_reader {
            let tensor_name = "output.weight";
            if let (Some(t_info), Some(raw)) = (
                reader.tensors.get(tensor_name),
                reader.get_tensor_data(tensor_name),
            ) {
                let vocab_n = (t_info.dims[1] as usize).min(self.logits_buffer.len());
                let bpr = raw.len() / (t_info.dims[1] as usize);
                self.spans.head_weights_bytes = raw.len() as u64;
                self.spans.head_tensor_type = t_info.tensor_type;

                if t_info.tensor_type == 14 {
                    // GGML_TYPE_Q6_K: in-place AVX2 without reading 933MB FP32 from RAM
                    self.logits_buffer[..vocab_n]
                        .par_chunks_mut(1024)
                        .enumerate()
                        .for_each(|(chunk_idx, chunk)| {
                            let base_v = chunk_idx * 1024;
                            for (i, logit_val) in chunk.iter_mut().enumerate() {
                                let v = base_v + i;
                                let start = v * bpr;
                                let end = start + bpr;
                                if end <= raw.len() {
                                    *logit_val = versorc_core::gguf::matvec::dot_row_q6_k(
                                        &raw[start..end],
                                        norm_buf,
                                    );
                                } else {
                                    *logit_val = 0.0;
                                }
                            }
                        });
                    self.spans.lm_head_us += __t_lmh.elapsed().as_secs_f64() * 1e6;
                    self.spans.tokens += 1;
                    return &self.logits_buffer;
                } else if t_info.tensor_type == 6 || t_info.tensor_type == 12 {
                    // GGML_TYPE_Q4_K
                    let x_sums = versorc_core::gguf::matvec::compute_x_sub_sums(norm_buf);
                    let x_sums_ref = &x_sums;
                    self.logits_buffer[..vocab_n]
                        .par_chunks_mut(1024)
                        .enumerate()
                        .for_each(|(chunk_idx, chunk)| {
                            let base_v = chunk_idx * 1024;
                            for (i, logit_val) in chunk.iter_mut().enumerate() {
                                let v = base_v + i;
                                let start = v * bpr;
                                let end = start + bpr;
                                if end <= raw.len() {
                                    *logit_val =
                                        versorc_core::gguf::matvec::dot_row_q4_k_with_x_sums(
                                            &raw[start..end],
                                            norm_buf,
                                            x_sums_ref,
                                        );
                                } else {
                                    *logit_val = 0.0;
                                }
                            }
                        });
                    self.spans.lm_head_us += __t_lmh.elapsed().as_secs_f64() * 1e6;
                    self.spans.tokens += 1;
                    return &self.logits_buffer;
                }
            }
        }

        let out_w = &self.output_weights;
        let d = self.d_model;

        self.logits_buffer
            .par_chunks_mut(1024)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let base_v = chunk_idx * 1024;
                for (i, logit_val) in chunk.iter_mut().enumerate() {
                    let v = base_v + i;
                    let out_offset = v * d;
                    if out_offset + d <= out_w.len() {
                        let row = &out_w[out_offset..out_offset + d];
                        *logit_val = versorc_core::gguf::matvec::dot_product_f32(norm_buf, row);
                    } else {
                        *logit_val = 0.0;
                    }
                }
            });

        self.spans.lm_head_us += __t_lmh.elapsed().as_secs_f64() * 1e6;
        self.spans.tokens += 1;
        &self.logits_buffer
    }

    /// Evaluates a single token forward pass through the entire network and computes logits.
    pub fn forward_token(&mut self, token_id: u32) -> Result<&[f32], String> {
        self.forward_token_hidden(token_id)?;
        Ok(self.compute_logits())
    }

    /// Prefills historical prompt tokens through the network to prime the KV-cache without computing unneeded logits.
    /// Uses Batched Block-GEMM (dequantizing each weight matrix ONCE across the entire prompt).
    pub fn prefill(&mut self, prompt_tokens: &[u32]) -> Result<(), String> {
        let batch_size = prompt_tokens.len();
        if batch_size == 0 {
            return Ok(());
        }
        if batch_size <= 1 || self.gguf_reader.is_none() || !self.sequence_operators.is_empty() {
            for &tok in prompt_tokens {
                self.forward_token_hidden(tok)?;
            }
            return Ok(());
        }

        let d = self.d_model;
        let start_pos = self.curr_pos;

        // 1. Batch Token Embedding Lookup: [batch_size, d_model]
        let mut hidden_batch = vec![0.0f32; batch_size * d];
        for (b, &tok) in prompt_tokens.iter().enumerate() {
            let tid = (tok as usize).min(self.vocab_size.saturating_sub(1));
            let emb_offset = tid * d;
            if emb_offset + d <= self.token_embd.len() {
                hidden_batch[b * d..(b + 1) * d]
                    .copy_from_slice(&self.token_embd[emb_offset..emb_offset + d]);
            }
        }

        let mut norm_batch = vec![0.0f32; batch_size * d];
        let mut attn_out_batch = vec![0.0f32; batch_size * d];
        let mut ffn_out_batch = vec![0.0f32; batch_size * d];
        let n_hidden_max = self.gate_buf.len();
        let mut gate_batch = vec![0.0f32; batch_size * n_hidden_max];
        let mut up_batch = vec![0.0f32; batch_size * n_hidden_max];
        let mut act_batch = vec![0.0f32; batch_size * n_hidden_max];

        // 2. Iterate through all L Transformer Layers with Batched GEMM
        for l in 0..self.total_layers {
            // A. Attention Pre-Norm across batch
            let attn_norm = &self.attn_norm_weights[l];
            for b in 0..batch_size {
                rms_norm(
                    &hidden_batch[b * d..(b + 1) * d],
                    attn_norm,
                    self.eps,
                    &mut norm_batch[b * d..(b + 1) * d],
                );
            }

            // B. Sequence Mixing Operator across batch (Attention or Mamba SSM)
            attn_out_batch.fill(0.0);
            let mut batch_mixed = false;

            if !self.sequence_operators.is_empty() {
                if let (Some(op), Some(state)) = (
                    self.sequence_operators.get_mut(l),
                    self.sequence_states.get_mut(l),
                ) {
                    if let (Some(reader), Some(rope)) =
                        (self.gguf_reader.as_ref(), self.rope.as_ref())
                    {
                        match (op, state) {
                            (LayerSequenceOperator::Attention(gqa), _) => {
                                if let Some(ref mut kv_cache) = self.kv_cache {
                                    let kv_layer = &mut kv_cache.layers[l];
                                    if gqa
                                        .forward_batch(
                                            &norm_batch,
                                            start_pos,
                                            batch_size,
                                            rope,
                                            kv_layer,
                                            reader,
                                            &mut attn_out_batch,
                                        )
                                        .is_ok()
                                    {
                                        batch_mixed = true;
                                    }
                                }
                            }
                            (
                                LayerSequenceOperator::MambaSsm(mamba),
                                LayerRuntimeState::MambaSsm(ref mut m_state),
                            ) => {
                                for b in 0..batch_size {
                                    let in_slice = &norm_batch[b * d..(b + 1) * d];
                                    let out_slice = &mut attn_out_batch[b * d..(b + 1) * d];
                                    let _ = mamba.forward(in_slice, m_state, reader, out_slice);
                                }
                                batch_mixed = true;
                            }
                            _ => {}
                        }
                    }
                }
            } else if let (Some(gqa), Some(rope), Some(ref mut kv_cache), Some(reader)) = (
                self.gqa_layers.get_mut(l),
                self.rope.as_ref(),
                self.kv_cache.as_mut(),
                self.gguf_reader.as_ref(),
            ) {
                let kv_layer = &mut kv_cache.layers[l];
                if gqa
                    .forward_batch(
                        &norm_batch,
                        start_pos,
                        batch_size,
                        rope,
                        kv_layer,
                        reader,
                        &mut attn_out_batch,
                    )
                    .is_ok()
                {
                    batch_mixed = true;
                }
            }

            if batch_mixed {
                for i in 0..(batch_size * d) {
                    hidden_batch[i] += attn_out_batch[i];
                }
            }

            // C. FFN Pre-Norm across batch
            let ffn_norm = &self.ffn_norm_weights[l];
            for b in 0..batch_size {
                rms_norm(
                    &hidden_batch[b * d..(b + 1) * d],
                    ffn_norm,
                    self.eps,
                    &mut norm_batch[b * d..(b + 1) * d],
                );
            }

            // D. Batched FFN Execution: VersorC Dual-Stratum Engine
            ffn_out_batch.fill(0.0);
            let mut batch_ffn_done = true;
            for b in 0..batch_size {
                let x_tok = &norm_batch[b * d..(b + 1) * d];
                let y_tok = &mut ffn_out_batch[b * d..(b + 1) * d];
                if self.engine.forward_layer(l, x_tok, y_tok).is_err() {
                    batch_ffn_done = false;
                    break;
                }
            }

            if !batch_ffn_done {
                if let Some(ref reader) = self.gguf_reader {
                    let gate_name = format!("blk.{}.ffn_gate.weight", l);
                    let up_name = format!("blk.{}.ffn_up.weight", l);
                    let down_name = format!("blk.{}.ffn_down.weight", l);

                    if let (
                        Some(g_info),
                        Some(g_raw),
                        Some(u_info),
                        Some(u_raw),
                        Some(d_info),
                        Some(d_raw),
                    ) = (
                        reader.tensors.get(&gate_name),
                        reader.get_tensor_data(&gate_name),
                        reader.tensors.get(&up_name),
                        reader.get_tensor_data(&up_name),
                        reader.tensors.get(&down_name),
                        reader.get_tensor_data(&down_name),
                    ) {
                        let n_hidden = (g_info.dims[1] as usize).min(n_hidden_max);
                        let total_h = batch_size * n_hidden;
                        let _ = versorc_core::gguf::matvec::gguf_gemm_batched_in_place(
                            g_info,
                            g_raw,
                            &norm_batch,
                            &mut gate_batch[..total_h],
                            batch_size,
                            None,
                        );
                        let _ = versorc_core::gguf::matvec::gguf_gemm_batched_in_place(
                            u_info,
                            u_raw,
                            &norm_batch,
                            &mut up_batch[..total_h],
                            batch_size,
                            None,
                        );

                        for i in 0..total_h {
                            let g = gate_batch[i];
                            let silu_g = g / (1.0 + (-g).exp());
                            act_batch[i] = silu_g * up_batch[i];
                        }

                        let _ = versorc_core::gguf::matvec::gguf_gemm_batched_in_place(
                            d_info,
                            d_raw,
                            &act_batch[..total_h],
                            &mut ffn_out_batch,
                            batch_size,
                            None,
                        );
                    }
                }
            }

            // E. Residual Accumulation
            for i in 0..(batch_size * d) {
                hidden_batch[i] += ffn_out_batch[i];
            }
        }

        // Copy final token's hidden state and advance position
        self.hidden_state
            .copy_from_slice(&hidden_batch[(batch_size - 1) * d..batch_size * d]);
        self.curr_pos += batch_size;
        Ok(())
    }

    /// Autoregressively generates next token from an input token with optional grammar constraint.
    pub fn step_generate_constrained(
        &mut self,
        token_id: u32,
        params: &SamplingParams,
        rng_unit: f32,
        constraint: Option<&mut crate::grammar::GrammarConstraint>,
    ) -> Result<(u32, bool), String> {
        versorc_tiering::active_thermal_pace_check(self.curr_pos, 4)?;
        self.forward_token_hidden(token_id)?;
        self.compute_logits();
        let __t_hc = std::time::Instant::now();
        for t in self.vocab_size..self.logits_buffer.len() {
            self.logits_buffer[t] = f32::NEG_INFINITY;
        }
        self.spans.head_copy_us += __t_hc.elapsed().as_secs_f64() * 1e6;

        let __t_s = std::time::Instant::now();
        let max_len = self.vocab_size.min(self.logits_buffer.len());
        let logits = &mut self.logits_buffer[..max_len];
        let (out, stop) =
            crate::sampler::sample_token_constrained(logits, &[], params, rng_unit, constraint);
        self.spans.sampler_us += __t_s.elapsed().as_secs_f64() * 1e6;
        Ok((out, stop))
    }

    /// Autoregressively generates next token from an input token, masking non-text control tokens in-place.
    pub fn step_generate(
        &mut self,
        token_id: u32,
        params: &SamplingParams,
        rng_unit: f32,
    ) -> Result<u32, String> {
        self.step_generate_constrained(token_id, params, rng_unit, None)
            .map(|(t, _)| t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.{vrc,gguf}"]
    fn test_compare_ffn_vrc_vs_gguf() {
        let vrc_path = "../../models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc";
        let gguf_path = "../../models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf";
        let vrc_target = if std::path::Path::new(vrc_path).exists() {
            vrc_path
        } else {
            "models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc"
        };
        let gguf_target = if std::path::Path::new(gguf_path).exists() {
            gguf_path
        } else {
            "models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"
        };

        assert!(
            std::path::Path::new(vrc_target).exists() && std::path::Path::new(gguf_target).exists(),
            "Missing required local weights: {} / {}",
            vrc_target,
            gguf_target
        );

        let mut engine = VrcRuntimeEngine::open(vrc_target).expect("Failed to open VRC engine");
        let reader = GgufMmapTensorReader::open(gguf_target).expect("Failed to open GGUF");

        let d_model = engine.d_model();
        let x = vec![0.02f32; d_model];

        // 1. Evaluate VersorC FFN
        let mut y_vrc = vec![0.0f32; d_model];
        engine
            .forward_layer(0, &x, &mut y_vrc)
            .expect("VRC forward layer");

        // 2. Evaluate exact GGUF FFN Layer 0
        let gate_info = reader.tensors.get("blk.0.ffn_gate.weight").unwrap();
        let gate_raw = reader.get_tensor_data("blk.0.ffn_gate.weight").unwrap();
        let up_info = reader.tensors.get("blk.0.ffn_up.weight").unwrap();
        let up_raw = reader.get_tensor_data("blk.0.ffn_up.weight").unwrap();
        let down_info = reader.tensors.get("blk.0.ffn_down.weight").unwrap();
        let down_raw = reader.get_tensor_data("blk.0.ffn_down.weight").unwrap();

        let n_hidden = gate_info.dims[1] as usize;
        let mut gate_out = vec![0.0f32; n_hidden];
        let mut up_out = vec![0.0f32; n_hidden];

        versorc_core::gguf::matvec::gguf_matvec_in_place(
            gate_info,
            gate_raw,
            &x,
            &mut gate_out,
            None,
        )
        .unwrap();
        versorc_core::gguf::matvec::gguf_matvec_in_place(up_info, up_raw, &x, &mut up_out, None)
            .unwrap();

        // SwiGLU: act = silu(gate) * up
        let mut act = vec![0.0f32; n_hidden];
        for i in 0..n_hidden {
            let g = gate_out[i];
            let silu_g = g / (1.0 + (-g).exp());
            act[i] = silu_g * up_out[i];
        }

        let mut y_gguf = vec![0.0f32; d_model];
        versorc_core::gguf::matvec::gguf_matvec_in_place(
            down_info,
            down_raw,
            &act,
            &mut y_gguf,
            None,
        )
        .unwrap();

        // Compute norms and cosine similarity
        let norm_vrc: f32 = y_vrc.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let norm_gguf: f32 = y_gguf.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let dot: f32 = y_vrc.iter().zip(y_gguf.iter()).map(|(&a, &b)| a * b).sum();
        let cos_sim = dot / (norm_vrc * norm_gguf + 1e-9);

        // Check hot block alone:
        let hot_bytes = engine.model.hot_block_bytes(0).unwrap();
        let n_hot = engine.layers[0].hot_neurons_count as usize;
        let hot_f16 = unsafe {
            std::slice::from_raw_parts(hot_bytes.as_ptr() as *const u16, n_hot * d_model * 3)
        };
        let gate_w = &hot_f16[0..n_hot * d_model];
        let up_w = &hot_f16[n_hot * d_model..2 * n_hot * d_model];
        let down_w = &hot_f16[2 * n_hot * d_model..3 * n_hot * d_model];

        let mut y_hot = vec![0.0f32; d_model];
        for i in 0..n_hot {
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            for j in 0..d_model {
                g += versorc_core::math::f16::f16_to_f32(gate_w[i * d_model + j]) * x[j];
                u += versorc_core::math::f16::f16_to_f32(up_w[i * d_model + j]) * x[j];
            }
            let act_i = (g / (1.0 + (-g).exp())) * u;
            for j in 0..d_model {
                y_hot[j] += versorc_core::math::f16::f16_to_f32(down_w[i * d_model + j]) * act_i;
            }
        }
        let norm_hot: f32 = y_hot.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let dot_hot: f32 = y_hot.iter().zip(y_gguf.iter()).map(|(&a, &b)| a * b).sum();
        let cos_hot = dot_hot / (norm_hot * norm_gguf + 1e-9);

        println!("--- Layer 0 FFN Fidelity Comparison ---");
        println!("  Norm VRC:  {:.4}", norm_vrc);
        println!("  Norm GGUF: {:.4}", norm_gguf);
        println!("  Norm Hot:  {:.4}", norm_hot);
        println!("  Cosine Sim (Hot only vs GGUF): {:.4}", cos_hot);
        println!("  Cosine Sim (VRC vs GGUF):      {:.4}", cos_sim);
    }

    #[test]
    fn test_rms_norm_scaling() {
        let x = vec![1.0, 2.0, 3.0, 4.0];
        let weight = vec![1.0, 1.0, 1.0, 1.0];
        let mut out = vec![0.0; 4];

        rms_norm(&x, &weight, 1e-6, &mut out);
        let sum_sq: f32 = out.iter().map(|&v| v * v).sum();
        let rms = (sum_sq / 4.0).sqrt();
        assert!(
            (rms - 1.0).abs() < 1e-4,
            "RMSNorm output must have unit RMS"
        );
    }

    #[test]
    #[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.{vrc,gguf}"]
    fn test_real_transformer_step() {
        let vrc_path = "../../models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc";
        let gguf_path = "../../models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf";
        let vrc_target = if std::path::Path::new(vrc_path).exists() {
            vrc_path
        } else {
            "models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc"
        };
        let gguf_target = if std::path::Path::new(gguf_path).exists() {
            gguf_path
        } else {
            "models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"
        };

        assert!(
            std::path::Path::new(vrc_target).exists() && std::path::Path::new(gguf_target).exists(),
            "Missing required local weights: {} / {}",
            vrc_target,
            gguf_target
        );

        let engine = VrcRuntimeEngine::open(vrc_target).expect("Failed to open VRC engine");
        let reader =
            Arc::new(GgufMmapTensorReader::open(gguf_target).expect("Failed to open GGUF"));
        if let Some(t) = reader.tensors.get("blk.0.attn_k.weight") {
            println!(">>> blk.0.attn_k.weight: dims={:?}", t.dims);
        }
        if let Some(t) = reader.tensors.get("blk.0.attn_q.weight") {
            println!(">>> blk.0.attn_q.weight: dims={:?}", t.dims);
        }
        if let Some(t) = reader.tensors.get("blk.0.attn_output.weight") {
            println!(">>> blk.0.attn_output.weight: dims={:?}", t.dims);
        }
        let tokenizer =
            crate::tokenizer::VersorCTokenizer::from_gguf_reader(&reader).expect("Tokenizer");

        let d_model = engine.d_model();
        let total_layers = engine.total_layers();
        let vocab_size = tokenizer.vocab_size();

        let mut token_embd = vec![0.0f32; vocab_size * d_model];
        if let Some(emb_info) = reader.tensors.get("token_embd.weight") {
            if let Some(raw) = reader.get_tensor_data("token_embd.weight") {
                let bpr = raw.len() / vocab_size;
                for r in 0..vocab_size {
                    let start = r * bpr;
                    let end = start + bpr;
                    let _ = versorc_core::gguf::dequantize_tensor_chunk_into(
                        emb_info.tensor_type,
                        &raw[start..end],
                        d_model,
                        &mut token_embd[r * d_model..(r + 1) * d_model],
                    );
                }
            }
        }

        let mut output_weights = vec![0.0f32; vocab_size * d_model];
        if let Some(out_info) = reader.tensors.get("output.weight") {
            if let Some(raw) = reader.get_tensor_data("output.weight") {
                let bpr = raw.len() / vocab_size;
                for r in 0..vocab_size {
                    let start = r * bpr;
                    let end = start + bpr;
                    let _ = versorc_core::gguf::dequantize_tensor_chunk_into(
                        out_info.tensor_type,
                        &raw[start..end],
                        d_model,
                        &mut output_weights[r * d_model..(r + 1) * d_model],
                    );
                }
            }
        }

        let mut final_norm = vec![1.0f32; d_model];
        if let Some(n_info) = reader.tensors.get("output_norm.weight") {
            if let Some(raw) = reader.get_tensor_data("output_norm.weight") {
                let _ = versorc_core::gguf::dequantize_tensor_chunk_into(
                    n_info.tensor_type,
                    raw,
                    d_model,
                    &mut final_norm,
                );
            }
        }

        let mut attn_norm = vec![vec![1.0f32; d_model]; total_layers];
        let mut ffn_norm = vec![vec![1.0f32; d_model]; total_layers];
        for l in 0..total_layers {
            let a_name = format!("blk.{}.attn_norm.weight", l);
            if let Some(info) = reader.tensors.get(&a_name) {
                if let Some(raw) = reader.get_tensor_data(&a_name) {
                    let _ = versorc_core::gguf::dequantize_tensor_chunk_into(
                        info.tensor_type,
                        raw,
                        d_model,
                        &mut attn_norm[l],
                    );
                }
            }
            let f_name = format!("blk.{}.ffn_norm.weight", l);
            if let Some(info) = reader.tensors.get(&f_name) {
                if let Some(raw) = reader.get_tensor_data(&f_name) {
                    let _ = versorc_core::gguf::dequantize_tensor_chunk_into(
                        info.tensor_type,
                        raw,
                        d_model,
                        &mut ffn_norm[l],
                    );
                }
            }
        }

        let mut transformer = VersorCTransformer::new(
            engine,
            vocab_size,
            token_embd,
            output_weights,
            attn_norm,
            ffn_norm,
            final_norm,
        )
        .with_gqa(12, 2, 128, 1000000.0, 512, Arc::clone(&reader));

        let prompt = "// Rust function to add two numbers\nfn add(a: i32, b: i32) -> i32 {\n    ";
        let tokens = tokenizer.encode(prompt);
        println!("Prompt tokens ({}): {:?}", tokens.len(), tokens);

        transformer.reset_cache();
        if tokens.len() > 1 {
            let t0 = std::time::Instant::now();
            transformer.prefill(&tokens[..tokens.len() - 1]).unwrap();
            println!(
                "Prefill ({} tokens) took {:.2} ms",
                tokens.len() - 1,
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }

        let last_tok = *tokens.last().unwrap();
        let t_gen0 = std::time::Instant::now();
        let logits = transformer.forward_token(last_tok).unwrap().to_vec();
        println!(
            "Forward last token took {:.2} ms",
            t_gen0.elapsed().as_secs_f64() * 1000.0
        );

        let h_norm: f32 = transformer
            .hidden_state
            .iter()
            .map(|&x| x * x)
            .sum::<f32>()
            .sqrt();
        let nb_norm: f32 = transformer
            .norm_buffer
            .iter()
            .map(|&x| x * x)
            .sum::<f32>()
            .sqrt();
        println!(
            "Hidden state L2 norm: {:.4}, norm_buffer L2 norm: {:.4}",
            h_norm, nb_norm
        );
        println!("norm_buffer[..8]: {:?}", &transformer.norm_buffer[..8]);

        // Find top 10 tokens (masking non-EOS special tokens > 151645)
        let mut masked_logits = logits.clone();
        for slot in &mut masked_logits[151646..vocab_size] {
            *slot = f32::NEG_INFINITY;
        }

        let mut indexed_logits: Vec<(usize, f32)> =
            masked_logits.iter().copied().enumerate().collect();
        indexed_logits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        println!("Top 10 predicted tokens after prompt (with special tokens masked):");
        for (rank, &(id, val)) in indexed_logits[..10].iter().enumerate() {
            let row = &transformer.output_weights[id * d_model..(id + 1) * d_model];
            let row_norm: f32 = row.iter().map(|&x| x * x).sum::<f32>().sqrt();
            println!(
                "  #{}: token {} ({:.4}, row_norm={:.4}) -> {:?}",
                rank,
                id,
                val,
                row_norm,
                tokenizer.decode(&[id as u32])
            );
        }

        println!("\n--- Autoregressive Sequence Generation (15 tokens) ---");
        let mut curr = last_tok;
        let mut gen = Vec::new();
        let params = SamplingParams::new(0.2, 0.9, 1.1);
        for step in 0..15 {
            // Mask special tokens before sampling
            let mut l_buf = transformer.forward_token(curr).unwrap().to_vec();
            for slot in &mut l_buf[151644..vocab_size] {
                *slot = f32::NEG_INFINITY;
            }
            if step < 5 {
                l_buf[151643] = f32::NEG_INFINITY;
            }
            let next = crate::sampler::sample_top_p(&l_buf, params.temperature, params.top_p, 0.42);
            gen.push(next);
            curr = next;
            println!(
                "  Step {}: token {} -> {:?}",
                step,
                next,
                tokenizer.decode(&[next])
            );
            if step >= 5
                && (tokenizer.decode(&[next]).contains("<|im_end|>")
                    || tokenizer.decode(&[next]).contains("<|endoftext|>"))
            {
                break;
            }
        }
        println!("Full Generated String: {:?}", tokenizer.decode(&gen));
    }
}

/// Topology resolved from GGUF metadata: dense fields plus the MoE knobs.
///
/// `n_experts == 0` means a dense model. Everything is read from the real file;
/// absent keys fall back to the dense default rather than a guessed value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TransformerConfig {
    pub d_model: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    /// `{arch}.expert_count` — total experts per MoE layer.
    pub n_experts: usize,
    /// `{arch}.expert_used_count` — top-k experts routed per token.
    pub expert_used: usize,
    /// `{arch}.expert_shared_count` — always-on shared experts (0 when absent).
    pub expert_shared: usize,
    /// `{arch}.expert_feed_forward_length` — per-expert intermediate width.
    pub d_ff_expert: usize,
}

impl TransformerConfig {
    /// Reads the dense + MoE topology from a loaded GGUF companion.
    pub fn from_gguf(reader: &versorc_core::gguf::GgufMmapTensorReader) -> Self {
        let arch = reader
            .get_architecture()
            .unwrap_or_else(|| "qwen2".to_string());
        let u = |k: &str| {
            reader
                .get_u32_meta(&format!("{}.{}", arch, k))
                .map(|v| v as usize)
        };
        let d_model = u("embedding_length").unwrap_or(0);
        let d_ff = u("feed_forward_length").unwrap_or(0);
        let n_experts = u("expert_count").unwrap_or(0);
        let expert_used = u("expert_used_count").unwrap_or(0);
        let expert_shared = u("expert_shared_count").unwrap_or(0);
        let d_ff_expert = u("expert_feed_forward_length").unwrap_or(0);
        Self {
            d_model,
            n_layers: u("block_count").unwrap_or(0),
            d_ff,
            n_experts,
            expert_used: expert_used.min(n_experts),
            expert_shared,
            d_ff_expert,
        }
    }

    pub fn is_moe(&self) -> bool {
        self.n_experts > 0
    }

    /// Bytes of one expert's gate+up+down bank at a given bit width.
    pub fn expert_bytes(&self, bits_per_weight: f64) -> u64 {
        let w = (self.d_ff_expert.max(self.d_ff) as f64) * (self.d_model as f64) * 3.0;
        (w * bits_per_weight / 8.0) as u64
    }
}

#[cfg(test)]
mod transformer_config_tests {
    use super::*;

    #[test]
    #[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"]
    fn dense_gguf_reports_zero_experts() {
        let path = [
            "../../models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf",
            "models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf",
        ]
        .into_iter()
        .find(|p| std::path::Path::new(p).exists())
        .expect("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf missing");
        let r = versorc_core::gguf::GgufMmapTensorReader::open(path).expect("open gguf");
        let cfg = TransformerConfig::from_gguf(&r);
        println!("config: {:?}", cfg);
        assert_eq!(cfg.d_model, 1536);
        assert_eq!(cfg.d_ff, 8960);
        assert_eq!(cfg.n_layers, 28);
        assert!(!cfg.is_moe(), "dense model must not report experts");
        assert_eq!(cfg.n_experts, 0);
        assert_eq!(cfg.expert_used, 0);
    }

    #[test]
    fn expert_bytes_scales_with_bit_width() {
        let cfg = TransformerConfig {
            d_model: 1536,
            d_ff_expert: 2048,
            ..Default::default()
        };
        assert_eq!(cfg.expert_bytes(4.0), (2048 * 1536 * 3) / 2);
        assert_eq!(cfg.expert_bytes(2.0), (2048 * 1536 * 3) / 4);
    }
}
