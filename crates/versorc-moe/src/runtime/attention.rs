// ============================================================================
// VERSORC-RUNTIME: UNIVERSAL GQA (GROUPED-QUERY ATTENTION) + ROPE ENGINE
// License: Apache-2.0
//
// Adapted from Candle qwen2 / llama (Apache-2.0 / MIT).
// Provides vectorized Grouped-Query Attention with Rotary Position Embeddings (RoPE),
// numerically stable online Softmax, and zero allocations in the evaluation loop.
// ============================================================================

use crate::runtime::kv_cache::KvLayerCache;
use crate::core::gguf::matvec::gguf_matvec_in_place;
use crate::core::GgufMmapTensorReader;

/// Configuration parameters for Grouped-Query Attention.
#[derive(Debug, Clone)]
pub struct GqaConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub max_seq_len: usize,
}

/// Precomputed RoPE cosine and sine tables.
#[derive(Debug, Clone)]
pub struct RoPeTable {
    pub cos: Vec<f32>, // [max_seq_len, head_dim / 2]
    pub sin: Vec<f32>, // [max_seq_len, head_dim / 2]
    pub head_dim: usize,
    pub max_seq_len: usize,
}

impl RoPeTable {
    pub fn new(head_dim: usize, max_seq_len: usize, theta: f32) -> Self {
        let half_dim = head_dim / 2;
        let mut cos = vec![0.0f32; max_seq_len * half_dim];
        let mut sin = vec![0.0f32; max_seq_len * half_dim];

        for pos in 0..max_seq_len {
            for i in 0..half_dim {
                let freq = 1.0 / (theta.powf((2 * i) as f32 / head_dim as f32));
                let val = (pos as f32) * freq;
                let idx = pos * half_dim + i;
                cos[idx] = val.cos();
                sin[idx] = val.sin();
            }
        }

        Self {
            cos,
            sin,
            head_dim,
            max_seq_len,
        }
    }

    /// In-place Rotary Position Embedding rotation on a slice of head_dim floats.
    #[inline(always)]
    pub fn apply_rope_in_place(&self, v: &mut [f32], pos: usize) {
        debug_assert!(v.len() >= self.head_dim);
        let half_dim = self.head_dim / 2;
        let p = pos.min(self.max_seq_len - 1);
        let off = p * half_dim;

        for i in 0..half_dim {
            let c = self.cos[off + i];
            let s = self.sin[off + i];
            let x0 = v[i];
            let x1 = v[i + half_dim];
            v[i] = x0 * c - x1 * s;
            v[i + half_dim] = x0 * s + x1 * c;
        }
    }
}

/// Single-layer GQA Attention weights references and scratchpad buffers.
/// Per-stage attention timings, accumulated across calls (microseconds).
#[derive(Default, Clone, Copy, Debug)]
pub struct AttnSpans {
    pub qkv_us: f64,
    pub core_us: f64,
    pub out_us: f64,
}

pub struct GqaAttentionLayer {
    pub layer_idx: usize,
    pub config: GqaConfig,
    /// Stage timings (qkv / core / out), accumulated.
    pub spans: AttnSpans,

    // GGUF tensor names
    q_name: String,
    k_name: String,
    v_name: String,
    o_name: String,
    q_norm_name: String,
    k_norm_name: String,

    // Pre-allocated execution scratchpads (Zero Allocations in forward)
    raw_q_buf: Vec<f32>,    // Holds up to 2 * q_dim when gated Q is active
    q_buf: Vec<f32>,        // [n_heads * head_dim]
    k_buf: Vec<f32>,        // [n_kv_heads * head_dim]
    v_buf: Vec<f32>,        // [n_kv_heads * head_dim]
    attn_out_buf: Vec<f32>, // [n_heads * head_dim]
    scores_buf: Vec<f32>,   // [max_seq_len]
}

impl GqaAttentionLayer {
    pub fn new(layer_idx: usize, config: GqaConfig) -> Self {
        let q_dim = config.n_heads * config.head_dim;
        let kv_dim = config.n_kv_heads * config.head_dim;
        Self {
            layer_idx,
            q_name: format!("blk.{}.attn_q.weight", layer_idx),
            k_name: format!("blk.{}.attn_k.weight", layer_idx),
            v_name: format!("blk.{}.attn_v.weight", layer_idx),
            o_name: format!("blk.{}.attn_output.weight", layer_idx),
            q_norm_name: format!("blk.{}.attn_q_norm.weight", layer_idx),
            k_norm_name: format!("blk.{}.attn_k_norm.weight", layer_idx),
            raw_q_buf: vec![0.0f32; q_dim * 2],
            q_buf: vec![0.0f32; q_dim],
            k_buf: vec![0.0f32; kv_dim],
            v_buf: vec![0.0f32; kv_dim],
            attn_out_buf: vec![0.0f32; q_dim],
            scores_buf: vec![0.0f32; config.max_seq_len],
            config,
            spans: AttnSpans::default(),
        }
    }

    /// Evaluates multi-head GQA forward pass for one token at `pos`.
    pub fn forward(
        &mut self,
        norm_input: &[f32],
        pos: usize,
        rope: &RoPeTable,
        kv_cache: &mut KvLayerCache,
        reader: &GgufMmapTensorReader,
        output_residual: &mut [f32],
    ) -> Result<(), String> {
        let d_head = self.config.head_dim;
        let n_heads = self.config.n_heads;
        let n_kv_heads = self.config.n_kv_heads;
        let q_dim = n_heads * d_head;
        let gqa_ratio = n_heads / n_kv_heads;
        let scale = 1.0 / (d_head as f32).sqrt();

        // 1. In-place GGUF MatVec for Q, K, V projections from mmapped weights
        let q_info = reader
            .tensors
            .get(&self.q_name)
            .ok_or("Missing attn_q tensor")?;
        let q_data = reader
            .get_tensor_data(&self.q_name)
            .ok_or("Missing attn_q data")?;
        let q_bias = reader
            .get_tensor_data(&format!("blk.{}.attn_q.bias", self.layer_idx))
            .map(|raw| unsafe {
                std::slice::from_raw_parts(raw.as_ptr() as *const f32, raw.len() / 4)
            });

        let out_q_len = if q_info.dims.len() >= 2 {
            q_info.dims[1] as usize
        } else {
            q_dim
        };
        let target_raw_len = out_q_len.min(self.raw_q_buf.len());
        let __t_qkv = std::time::Instant::now();
        gguf_matvec_in_place(
            q_info,
            q_data,
            norm_input,
            &mut self.raw_q_buf[..target_raw_len],
            q_bias,
        )?;

        let has_gate = out_q_len >= 2 * q_dim;
        self.q_buf.copy_from_slice(&self.raw_q_buf[..q_dim]);

        let k_info = reader
            .tensors
            .get(&self.k_name)
            .ok_or("Missing attn_k tensor")?;
        let k_data = reader
            .get_tensor_data(&self.k_name)
            .ok_or("Missing attn_k data")?;
        let k_bias = reader
            .get_tensor_data(&format!("blk.{}.attn_k.bias", self.layer_idx))
            .map(|raw| unsafe {
                std::slice::from_raw_parts(raw.as_ptr() as *const f32, raw.len() / 4)
            });
        gguf_matvec_in_place(k_info, k_data, norm_input, &mut self.k_buf, k_bias)?;

        let v_info = reader
            .tensors
            .get(&self.v_name)
            .ok_or("Missing attn_v tensor")?;
        let v_data = reader
            .get_tensor_data(&self.v_name)
            .ok_or("Missing attn_v data")?;
        let v_bias = reader
            .get_tensor_data(&format!("blk.{}.attn_v.bias", self.layer_idx))
            .map(|raw| unsafe {
                std::slice::from_raw_parts(raw.as_ptr() as *const f32, raw.len() / 4)
            });
        gguf_matvec_in_place(v_info, v_data, norm_input, &mut self.v_buf, v_bias)?;
        self.spans.qkv_us += __t_qkv.elapsed().as_secs_f64() * 1e6;
        let __t_core = std::time::Instant::now();

        // 2. Optional Q & K RMSNorm (for architectures like OLMoE, Qwen 3.5, and Gemma 2)
        if let Some(_qn_info) = reader.tensors.get(&self.q_norm_name) {
            if let Some(qn_raw) = reader.get_tensor_data(&self.q_norm_name) {
                let qn_weights: &[f32] = unsafe {
                    std::slice::from_raw_parts(qn_raw.as_ptr() as *const f32, qn_raw.len() / 4)
                };
                let q_total_dim = n_heads * d_head;
                if qn_weights.len() >= q_total_dim {
                    let sum_sq: f32 = self.q_buf[..q_total_dim].iter().map(|&x| x * x).sum();
                    let norm_scale = 1.0 / (sum_sq / q_total_dim as f32 + 1e-6).sqrt();
                    for (dst, &w) in self.q_buf[..q_total_dim]
                        .iter_mut()
                        .zip(&qn_weights[..q_total_dim])
                    {
                        *dst = *dst * norm_scale * w;
                    }
                } else {
                    let norm_dim = qn_weights.len().min(d_head);
                    for h in 0..n_heads {
                        let head = &mut self.q_buf[h * d_head..h * d_head + norm_dim];
                        let sum_sq: f32 = head.iter().map(|&x| x * x).sum();
                        let norm_scale = 1.0 / (sum_sq / norm_dim as f32 + 1e-6).sqrt();
                        for i in 0..norm_dim {
                            head[i] = head[i] * norm_scale * qn_weights[i];
                        }
                    }
                }
            }
        }

        if let Some(_kn_info) = reader.tensors.get(&self.k_norm_name) {
            if let Some(kn_raw) = reader.get_tensor_data(&self.k_norm_name) {
                let kn_weights: &[f32] = unsafe {
                    std::slice::from_raw_parts(kn_raw.as_ptr() as *const f32, kn_raw.len() / 4)
                };
                let k_total_dim = n_kv_heads * d_head;
                if kn_weights.len() >= k_total_dim {
                    let sum_sq: f32 = self.k_buf[..k_total_dim].iter().map(|&x| x * x).sum();
                    let norm_scale = 1.0 / (sum_sq / k_total_dim as f32 + 1e-6).sqrt();
                    for (dst, &w) in self.k_buf[..k_total_dim]
                        .iter_mut()
                        .zip(&kn_weights[..k_total_dim])
                    {
                        *dst = *dst * norm_scale * w;
                    }
                } else {
                    let norm_dim = kn_weights.len().min(d_head);
                    for h in 0..n_kv_heads {
                        let head = &mut self.k_buf[h * d_head..h * d_head + norm_dim];
                        let sum_sq: f32 = head.iter().map(|&x| x * x).sum();
                        let norm_scale = 1.0 / (sum_sq / norm_dim as f32 + 1e-6).sqrt();
                        for i in 0..norm_dim {
                            head[i] = head[i] * norm_scale * kn_weights[i];
                        }
                    }
                }
            }
        }

        // 3. Apply RoPE to each Q head and each K head
        for h in 0..n_heads {
            let q_slice = &mut self.q_buf[h * d_head..(h + 1) * d_head];
            rope.apply_rope_in_place(q_slice, pos);
        }
        for h in 0..n_kv_heads {
            let k_slice = &mut self.k_buf[h * d_head..(h + 1) * d_head];
            rope.apply_rope_in_place(k_slice, pos);
        }

        // 3. Append K and V heads to KV-Cache
        for h in 0..n_kv_heads {
            let k_slice = &self.k_buf[h * d_head..(h + 1) * d_head];
            let v_slice = &self.v_buf[h * d_head..(h + 1) * d_head];
            kv_cache.append_kv(h, k_slice, v_slice, pos);
        }

        let seq_len = kv_cache.seq_len;

        // 4. Multi-head GQA dot products and Softmax accumulation
        for h in 0..n_heads {
            let kv_h = h / gqa_ratio;
            let q_slice = &self.q_buf[h * d_head..(h + 1) * d_head];

            // Compute attention scores for all positions t in 0..seq_len
            let mut max_score = f32::NEG_INFINITY;
            for (t, slot) in self.scores_buf.iter_mut().enumerate().take(seq_len) {
                let k_t = kv_cache.get_k(kv_h, t);
                let score = crate::core::gguf::matvec::dot_product_f32(q_slice, k_t) * scale;
                *slot = score;
                if score > max_score {
                    max_score = score;
                }
            }

            // Numerically stable Softmax
            let mut sum_exp = 0.0f32;
            for slot in self.scores_buf.iter_mut().take(seq_len) {
                let exp_val = (*slot - max_score).exp();
                *slot = exp_val;
                sum_exp += exp_val;
            }
            let inv_sum = 1.0 / sum_exp.max(1e-9);

            // Accumulate weighted V context
            let head_out = &mut self.attn_out_buf[h * d_head..(h + 1) * d_head];
            head_out.fill(0.0);
            for (t, &score) in self.scores_buf.iter().enumerate().take(seq_len) {
                let weight = score * inv_sum;
                let v_t = kv_cache.get_v(kv_h, t);
                for i in 0..d_head {
                    head_out[i] += weight * v_t[i];
                }
            }
        }

        // 5. Gated Attention sigmoid gating (when Q was fused with gate)
        if has_gate {
            let gate_slice = &self.raw_q_buf[q_dim..2 * q_dim];
            for (out, &g) in self.attn_out_buf[..q_dim].iter_mut().zip(gate_slice) {
                let sig = 1.0 / (1.0 + (-g).exp());
                *out *= sig;
            }
        }

        // 6. Output projection W_O * attn_out_buf -> output_residual
        let o_info = reader
            .tensors
            .get(&self.o_name)
            .ok_or("Missing attn_output tensor")?;
        let o_data = reader
            .get_tensor_data(&self.o_name)
            .ok_or("Missing attn_output data")?;
        self.spans.core_us += __t_core.elapsed().as_secs_f64() * 1e6;
        let __t_out = std::time::Instant::now();
        gguf_matvec_in_place(o_info, o_data, &self.attn_out_buf, output_residual, None)?;
        self.spans.out_us += __t_out.elapsed().as_secs_f64() * 1e6;

        Ok(())
    }

    /// Evaluates batched multi-head GQA forward pass for `batch_size` tokens starting at `start_pos`.
    /// Dequantizes Q, K, V, and O weight matrices ONLY ONCE across the entire batch.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch(
        &mut self,
        norm_batch: &[f32],
        start_pos: usize,
        batch_size: usize,
        rope: &RoPeTable,
        kv_cache: &mut KvLayerCache,
        reader: &GgufMmapTensorReader,
        output_batch: &mut [f32],
    ) -> Result<(), String> {
        let d_head = self.config.head_dim;
        let n_heads = self.config.n_heads;
        let n_kv_heads = self.config.n_kv_heads;
        let q_dim = n_heads * d_head;
        let kv_dim = n_kv_heads * d_head;
        let gqa_ratio = n_heads / n_kv_heads;
        let scale = 1.0 / (d_head as f32).sqrt();

        let mut q_batch = vec![0.0f32; batch_size * q_dim];
        let mut k_batch = vec![0.0f32; batch_size * kv_dim];
        let mut v_batch = vec![0.0f32; batch_size * kv_dim];
        let mut attn_out_batch = vec![0.0f32; batch_size * q_dim];

        // 1. Batched GEMM for Q, K, V projections
        let q_info = reader
            .tensors
            .get(&self.q_name)
            .ok_or("Missing attn_q tensor")?;
        let q_data = reader
            .get_tensor_data(&self.q_name)
            .ok_or("Missing attn_q data")?;
        let q_bias = reader
            .get_tensor_data(&format!("blk.{}.attn_q.bias", self.layer_idx))
            .map(|raw| unsafe {
                std::slice::from_raw_parts(raw.as_ptr() as *const f32, raw.len() / 4)
            });
        crate::core::gguf::matvec::gguf_gemm_batched_in_place(
            q_info,
            q_data,
            norm_batch,
            &mut q_batch,
            batch_size,
            q_bias,
        )?;

        let k_info = reader
            .tensors
            .get(&self.k_name)
            .ok_or("Missing attn_k tensor")?;
        let k_data = reader
            .get_tensor_data(&self.k_name)
            .ok_or("Missing attn_k data")?;
        let k_bias = reader
            .get_tensor_data(&format!("blk.{}.attn_k.bias", self.layer_idx))
            .map(|raw| unsafe {
                std::slice::from_raw_parts(raw.as_ptr() as *const f32, raw.len() / 4)
            });
        crate::core::gguf::matvec::gguf_gemm_batched_in_place(
            k_info,
            k_data,
            norm_batch,
            &mut k_batch,
            batch_size,
            k_bias,
        )?;

        let v_info = reader
            .tensors
            .get(&self.v_name)
            .ok_or("Missing attn_v tensor")?;
        let v_data = reader
            .get_tensor_data(&self.v_name)
            .ok_or("Missing attn_v data")?;
        let v_bias = reader
            .get_tensor_data(&format!("blk.{}.attn_v.bias", self.layer_idx))
            .map(|raw| unsafe {
                std::slice::from_raw_parts(raw.as_ptr() as *const f32, raw.len() / 4)
            });
        crate::core::gguf::matvec::gguf_gemm_batched_in_place(
            v_info,
            v_data,
            norm_batch,
            &mut v_batch,
            batch_size,
            v_bias,
        )?;

        // 2. Causal RoPE, KV-Cache append, and GQA Softmax in L1 Cache
        for b in 0..batch_size {
            let pos = start_pos + b;
            let q_tok = &mut q_batch[b * q_dim..(b + 1) * q_dim];
            let k_tok = &mut k_batch[b * kv_dim..(b + 1) * kv_dim];
            let v_tok = &v_batch[b * kv_dim..(b + 1) * kv_dim];
            let attn_out_tok = &mut attn_out_batch[b * q_dim..(b + 1) * q_dim];

            for h in 0..n_heads {
                rope.apply_rope_in_place(&mut q_tok[h * d_head..(h + 1) * d_head], pos);
            }
            for h in 0..n_kv_heads {
                rope.apply_rope_in_place(&mut k_tok[h * d_head..(h + 1) * d_head], pos);
                kv_cache.append_kv(
                    h,
                    &k_tok[h * d_head..(h + 1) * d_head],
                    &v_tok[h * d_head..(h + 1) * d_head],
                    pos,
                );
            }

            let seq_len = kv_cache.seq_len;
            for h in 0..n_heads {
                let kv_h = h / gqa_ratio;
                let q_slice = &q_tok[h * d_head..(h + 1) * d_head];

                let mut max_score = f32::NEG_INFINITY;
                for (t, slot) in self.scores_buf.iter_mut().enumerate().take(seq_len) {
                    let k_t = kv_cache.get_k(kv_h, t);
                    let score = crate::core::gguf::matvec::dot_product_f32(q_slice, k_t) * scale;
                    *slot = score;
                    if score > max_score {
                        max_score = score;
                    }
                }

                let mut sum_exp = 0.0f32;
                for slot in self.scores_buf.iter_mut().take(seq_len) {
                    let exp_val = (*slot - max_score).exp();
                    *slot = exp_val;
                    sum_exp += exp_val;
                }
                let inv_sum = 1.0 / sum_exp.max(1e-9);

                let head_out = &mut attn_out_tok[h * d_head..(h + 1) * d_head];
                head_out.fill(0.0);
                for (t, &score) in self.scores_buf.iter().enumerate().take(seq_len) {
                    let weight = score * inv_sum;
                    let v_t = kv_cache.get_v(kv_h, t);
                    for i in 0..d_head {
                        head_out[i] += weight * v_t[i];
                    }
                }
            }
        }

        // 3. Batched Output Projection W_O
        let o_info = reader
            .tensors
            .get(&self.o_name)
            .ok_or("Missing attn_output tensor")?;
        let o_data = reader
            .get_tensor_data(&self.o_name)
            .ok_or("Missing attn_output data")?;
        crate::core::gguf::matvec::gguf_gemm_batched_in_place(
            o_info,
            o_data,
            &attn_out_batch,
            output_batch,
            batch_size,
            None,
        )?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rope_orthogonality() {
        let rope = RoPeTable::new(128, 16, 10000.0);
        let mut v = vec![1.0f32; 128];
        let norm_before: f32 = v.iter().map(|&x| x * x).sum();
        rope.apply_rope_in_place(&mut v, 5);
        let norm_after: f32 = v.iter().map(|&x| x * x).sum();
        assert!(
            (norm_before - norm_after).abs() < 1e-4,
            "RoPE must preserve vector Euclidean norm"
        );
    }

    #[test]
    #[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"]
    fn test_real_qwen1_5b_gqa_layer() {
        let path = "../../models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf";
        let fallback_path = "models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf";
        let target_path = if std::path::Path::new(path).exists() {
            path
        } else {
            fallback_path
        };

        let reader = GgufMmapTensorReader::open(target_path)
            .expect("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf missing for GQA test");
        {
            let config = GqaConfig {
                d_model: 1536,
                n_heads: 12,
                n_kv_heads: 2,
                head_dim: 128,
                rope_theta: 1000000.0,
                max_seq_len: 128,
            };
            let mut layer = GqaAttentionLayer::new(0, config.clone());
            let rope = RoPeTable::new(config.head_dim, config.max_seq_len, config.rope_theta);
            let mut kv_layer =
                KvLayerCache::new(config.n_kv_heads, config.head_dim, config.max_seq_len, 4);

            let input = vec![0.02f32; 1536];
            let mut out = vec![0.0f32; 1536];

            let res = layer.forward(&input, 0, &rope, &mut kv_layer, &reader, &mut out);
            assert!(
                res.is_ok(),
                "GQA forward layer must succeed: {:?}",
                res.err()
            );
            assert_eq!(kv_layer.seq_len, 1);
            let sum: f32 = out.iter().map(|&x| x.abs()).sum();
            assert!(
                sum > 0.0,
                "Output residual must contain valid non-zero values"
            );
        }
    }
}
