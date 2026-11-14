// ============================================================================
// VERSORC-COMPILER: AUTONOMOUS .VRC v6 AOT COMPILER (DOP)
// License: Apache-2.0
//
// Crystals stand-alone .vrc v6 containers directly from GGUF files.
// Eliminates all GGUF companion dependencies at runtime.
// ============================================================================

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;

use versorc_core::gguf::{
    dequantize_tensor_chunk_into, f32_to_f16_bits, is_expert_tensor, quantize_asym64_refined,
    GgufMmapTensorReader,
};
use versorc_core::vrc::{
    clifford3_matrix_bytes, VrcAutonomousDenseLayerPayload, VrcAutonomousHeader,
    VrcAutonomousWriter, VrcBpeMergeEntry, VrcGlobalTensorsHeader, VrcMoeExpertPayload,
    VrcMoeLayerPayload, VrcTokenizerHeader, VRC_AUTONOMOUS_ARCH_DEEPSEEK,
    VRC_AUTONOMOUS_ARCH_GRANITEMOE, VRC_AUTONOMOUS_ARCH_OLMOE, VRC_AUTONOMOUS_ARCH_QWEN3NEXT,
    VRC_CLIFFORD3_DEFAULT_SEED, VRC_EXPERT_FORMAT_ASYM64, VRC_EXPERT_FORMAT_CLIFFORD3,
    VRC_FLAG_AUTONOMOUS_ARCH_EXPLICIT, VRC_FLAG_AUTONOMOUS_ARCH_SHIFT,
    VRC_FLAG_AUTONOMOUS_CLIFFORD3, VRC_FLAG_AUTONOMOUS_MOE, VRC_FLAG_AUTONOMOUS_NORM_TOPK_EXPLICIT,
    VRC_FLAG_AUTONOMOUS_NORM_TOPK_PROB, VRC_FLAG_AUTONOMOUS_QK_NORM, VRC_FLAG_AUTONOMOUS_ROPE_NEOX,
    VRC_FLAG_AUTONOMOUS_SHARED_EXP, VRC_MAGIC_V6, VRC_TENSOR_FORMAT_ASYM64,
    VRC_TENSOR_FORMAT_CLIFFORD3, VRC_TENSOR_FORMAT_FP16, VRC_VERSION_6,
};
use versorc_math::quantization::Clifford3BitCacheLine64;
use versorc_math::versor::DyadicWalshVersor;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VrcCodecMode {
    Asym64,
    Clifford3,
}

fn quantize_clifford3_matrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    seed: u64,
) -> Result<Vec<u8>, String> {
    if weights.len() != rows * cols {
        return Err(format!(
            "Clifford3 matrix length {} != rows ({}) * cols ({})",
            weights.len(),
            rows,
            cols
        ));
    }
    if cols == 0 || !cols.is_multiple_of(64) {
        return Err(format!(
            "Clifford3 requires non-zero column dimension divisible by 64 (got cols={})",
            cols
        ));
    }

    let padded_cols = cols.div_ceil(128) * 128;
    let lines_per_row = padded_cols / 128;
    let versor = DyadicWalshVersor::new(padded_cols, seed);
    let mut row_buf = vec![0.0f32; padded_cols];
    let mut lines = Vec::with_capacity(rows * lines_per_row);

    for src_row in weights.chunks_exact(cols) {
        row_buf[..cols].copy_from_slice(src_row);
        if padded_cols > cols {
            row_buf[cols..].fill(0.0);
        }
        versor.apply_in_place(&mut row_buf);
        for block in row_buf.as_chunks::<128>().0 {
            lines.push(Clifford3BitCacheLine64::pack_128(block));
        }
    }

    let expected_bytes = clifford3_matrix_bytes(rows, cols);
    let packed = Clifford3BitCacheLine64::slice_as_bytes(&lines);
    debug_assert_eq!(packed.len(), expected_bytes);
    Ok(packed.to_vec())
}

pub struct VrcAutonomousCompiler;

impl VrcAutonomousCompiler {
    /// Compiles a source GGUF model into a standalone, autonomous .vrc v6 DOP container (default Asym64 fallback).
    pub fn compile<P: AsRef<Path>, Q: AsRef<Path>>(
        input_gguf: P,
        output_vrc: Q,
    ) -> Result<(), String> {
        Self::compile_with_codec(input_gguf, output_vrc, VrcCodecMode::Asym64)
    }

    /// Compiles a source GGUF model using the specified codec (Asym64 v5 or Clifford 3-bit v6).
    pub fn compile_with_codec<P: AsRef<Path>, Q: AsRef<Path>>(
        input_gguf: P,
        output_vrc: Q,
        codec_mode: VrcCodecMode,
    ) -> Result<(), String> {
        let t_start = Instant::now();
        let input_path_str = input_gguf.as_ref().to_string_lossy().to_string();

        println!("-------------------------------------------------------------------------------");
        println!("VERSORC AUTONOMOUS AOT COMPILER: CRYSTALLIZING GGUF TO .VRC v6 STANDALONE");
        println!("100% Data-Oriented Zero-Copy Manifold (Zero Runtime GGUF Dependencies)");
        println!("  * Codec Mode: {:?}", codec_mode);
        println!("-------------------------------------------------------------------------------");
        println!("  * Input GGUF:   {}", input_path_str);
        println!("  * Output .vrc:  {}", output_vrc.as_ref().display());

        let gguf = GgufMmapTensorReader::open(&input_path_str)
            .map_err(|e| format!("Failed to open GGUF file {}: {:?}", input_path_str, e))?;

        // 1. Detect Architecture and Dimensions
        let arch_string = gguf
            .get_architecture()
            .unwrap_or_else(|| "deepseek".to_string());
        let arch = arch_string.as_str();
        let (inferred_layers, inferred_d_model, inferred_d_ff) = gguf.infer_model_architecture();

        let mut total_layers = inferred_layers;
        for name in gguf.tensors.keys() {
            if let Some(pos) = name.find("blk.") {
                let rest = &name[pos + 4..];
                if let Some(dot) = rest.find('.') {
                    if let Ok(layer_idx) = rest[..dot].parse::<usize>() {
                        total_layers = total_layers.max(layer_idx + 1);
                    }
                }
            }
        }

        let m_u32 = |k: &str| -> Option<u32> {
            gguf.get_u32_meta(&format!("{}.{}", arch, k))
                .or_else(|| gguf.get_u32_meta(k))
        };
        let m_f32 = |k: &str| -> Option<f32> {
            gguf.get_f32_meta(&format!("{}.{}", arch, k))
                .or_else(|| gguf.get_f32_meta(k))
        };

        let d_model = m_u32("embedding_length").unwrap_or(inferred_d_model as u32);
        let n_heads = m_u32("attention.head_count").unwrap_or(16);
        let n_kv_heads = m_u32("attention.head_count_kv").unwrap_or(n_heads);
        let head_dim = m_u32("rope.dimension_count").unwrap_or(d_model / n_heads);
        let ffn_hidden_dim = m_u32("feed_forward_length").unwrap_or(inferred_d_ff as u32);
        let moe_expert_dim = m_u32("expert_feed_forward_length").unwrap_or(ffn_hidden_dim);

        let n_experts = m_u32("expert_count").unwrap_or_else(|| {
            // Count from tensors if missing in metadata
            let mut max_e = 0;
            for (k, info) in &gguf.tensors {
                if is_expert_tensor(k) && info.dims.len() >= 3 {
                    max_e = max_e.max(info.dims[2] as u32);
                }
            }
            max_e
        });

        let n_experts_active = m_u32("expert_used_count").unwrap_or(n_experts.min(6));
        let has_shexp = gguf.tensors.keys().any(|k| k.contains("shexp"));
        let n_shared_experts = if has_shexp { 1 } else { 0 };

        let rope_freq_base = m_f32("rope.freq_base").unwrap_or(10_000.0);
        let rms_norm_eps = m_f32("attention.layer_norm_rms_epsilon")
            .or_else(|| m_f32("attention.layer_norm_epsilon"))
            .unwrap_or(1e-5);

        let embedding_scale = m_f32("embedding_scale").unwrap_or(1.0);
        let residual_scale = m_f32("residual_scale").unwrap_or(1.0);
        let attention_scale = m_f32("attention.scale").unwrap_or(0.0);
        let logit_scale = m_f32("logit_scale").unwrap_or(1.0);

        let routing_scale = m_f32("expert_weights_scale")
            .or_else(|| gguf.get_f32_meta("deepseek.expert_weights_scale"))
            .or_else(|| gguf.get_f32_meta("expert_weights_scale"))
            .unwrap_or(1.0);

        let norm_topk_prob = if arch == "granitemoe" {
            true
        } else if arch == "olmoe" {
            false
        } else {
            gguf.metadata
                .get(&format!("{}.norm_topk_prob", arch))
                .or_else(|| gguf.metadata.get("deepseek.norm_topk_prob"))
                .or_else(|| gguf.metadata.get("norm_topk_prob"))
                .and_then(|v| match v {
                    versorc_core::GgufMetadataValue::Bool(b) => Some(*b),
                    _ => None,
                })
                .unwrap_or(false)
        };

        let has_qk_norm = gguf.tensors.contains_key("blk.0.attn_q_norm.weight");

        println!(
            "  * Architecture: L={}, d_model={}, n_heads={} (KV={}), head_dim={}",
            total_layers, d_model, n_heads, n_kv_heads, head_dim
        );
        println!("  * Dynamic Scales: emb={:.2}, res={:.2}, attn={}, logit={:.2}, routing_scale={:.2}, norm_topk={}",
            embedding_scale, residual_scale,
            if attention_scale > 0.0 { format!("{:.6}", attention_scale) } else { "default".to_string() },
            logit_scale, routing_scale, norm_topk_prob
        );
        if n_experts > 0 {
            println!(
                "  * MoE Strata:   {} routed experts (top-{} active), shared={}",
                n_experts, n_experts_active, n_shared_experts
            );
        }

        // 2. Extract and Crystallize Tokenizer (Vocab, Merges, Scores)
        println!("  * Extracting BPE vocabulary and merge tables...");
        let tokens = gguf
            .get_string_array("tokenizer.ggml.tokens")
            .ok_or_else(|| "Missing tokenizer.ggml.tokens in GGUF metadata".to_string())?;
        let vocab_size = tokens.len() as u32;

        let merges_raw = gguf
            .get_string_array("tokenizer.ggml.merges")
            .unwrap_or_default();
        let scores_raw = gguf.get_f32_array("tokenizer.ggml.scores");
        let token_scores = if let Some(s) = scores_raw {
            if s.len() == vocab_size as usize {
                s
            } else {
                vec![0.0f32; vocab_size as usize]
            }
        } else {
            vec![0.0f32; vocab_size as usize]
        };

        let bos_token_id = gguf
            .get_u32_meta("tokenizer.ggml.bos_token_id")
            .unwrap_or(1);
        let eos_token_id = gguf
            .get_u32_meta("tokenizer.ggml.eos_token_id")
            .unwrap_or(2);
        let pad_token_id = gguf
            .get_u32_meta("tokenizer.ggml.padding_token_id")
            .unwrap_or(0);

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut string_offsets = Vec::with_capacity(tokens.len() + 1);
        let mut string_pool = Vec::new();

        for (id, token) in tokens.iter().enumerate() {
            token_to_id.insert(token.clone(), id as u32);
            string_offsets.push(string_pool.len() as u32);
            string_pool.extend_from_slice(token.as_bytes());
        }
        string_offsets.push(string_pool.len() as u32);

        let mut bpe_merges = Vec::with_capacity(merges_raw.len());
        for (rank, merge_rule) in merges_raw.into_iter().enumerate() {
            let mut parts = merge_rule.split_whitespace();
            if let (Some(p1), Some(p2)) = (parts.next(), parts.next()) {
                if let (Some(&left), Some(&right)) = (token_to_id.get(p1), token_to_id.get(p2)) {
                    let combined = format!("{}{}", p1, p2);
                    let result_token = token_to_id.get(&combined).copied().unwrap_or(0);
                    bpe_merges.push(VrcBpeMergeEntry {
                        token_left: left,
                        token_right: right,
                        rank: rank as u32,
                        result_token,
                    });
                }
            }
        }

        // Sort merges lexicographically by (left << 32 | right) for O(log M) binary search
        bpe_merges.sort_by_key(|e| e.key());
        println!(
            "  * Crystallized {} tokens, {} sorted BPE merges",
            vocab_size,
            bpe_merges.len()
        );

        // 3. Extract and Quantize Global Tensors (Embeddings, Output Norm, LM Head)
        println!("  * Crystallizing Global Tensors (Embeddings & LM Head)...");
        let emb_name = "token_embd.weight";
        let emb_info = gguf
            .tensors
            .get(emb_name)
            .ok_or_else(|| format!("Missing {}", emb_name))?;
        let emb_raw = gguf
            .get_tensor_data(emb_name)
            .ok_or_else(|| format!("No data for {}", emb_name))?;
        let emb_elements = (vocab_size * d_model) as usize;
        let mut emb_f32 = vec![0.0f32; emb_elements];
        dequantize_tensor_chunk_into(emb_info.tensor_type, emb_raw, emb_elements, &mut emb_f32)?;

        // Store Embeddings in FP16 (loss-free 2.0 bytes per parameter)
        let mut token_embd_payload = Vec::with_capacity(emb_elements * 2);
        for &val in &emb_f32 {
            let bits = f32_to_f16_bits(val);
            token_embd_payload.extend_from_slice(&bits.to_le_bytes());
        }

        // Output RMSNorm
        let on_name = "output_norm.weight";
        let on_info = gguf
            .tensors
            .get(on_name)
            .ok_or_else(|| format!("Missing {}", on_name))?;
        let on_raw = gguf
            .get_tensor_data(on_name)
            .ok_or_else(|| format!("No data for {}", on_name))?;
        let mut output_norm = vec![0.0f32; d_model as usize];
        dequantize_tensor_chunk_into(
            on_info.tensor_type,
            on_raw,
            d_model as usize,
            &mut output_norm,
        )?;

        // LM Head (output.weight)
        let out_name = "output.weight";
        let output_weight_payload = if let (Some(out_info), Some(out_raw)) =
            (gguf.tensors.get(out_name), gguf.get_tensor_data(out_name))
        {
            let mut out_f32 = vec![0.0f32; emb_elements];
            dequantize_tensor_chunk_into(
                out_info.tensor_type,
                out_raw,
                emb_elements,
                &mut out_f32,
            )?;
            let mut payload = Vec::with_capacity(emb_elements * 2);
            for &val in &out_f32 {
                let bits = f32_to_f16_bits(val);
                payload.extend_from_slice(&bits.to_le_bytes());
            }
            payload
        } else {
            // Tied weights fallback to embeddings
            token_embd_payload.clone()
        };

        let versor_seed = VRC_CLIFFORD3_DEFAULT_SEED;
        let global_tensors = VrcGlobalTensorsHeader {
            token_embd_offset: 0,
            token_embd_bytes: token_embd_payload.len() as u64,
            output_norm_offset: 0,
            output_norm_bytes: (output_norm.len() * 4) as u64,
            output_weight_offset: 0,
            output_weight_bytes: output_weight_payload.len() as u64,
            embd_format: VRC_TENSOR_FORMAT_FP16,
            output_format: VRC_TENSOR_FORMAT_FP16,
            versor_seed: if codec_mode == VrcCodecMode::Clifford3 {
                versor_seed
            } else {
                0
            },
        };

        let codec_label = match codec_mode {
            VrcCodecMode::Asym64 => "VrcAsym64",
            VrcCodecMode::Clifford3 => "Clifford3",
        };

        // 4. Extract and Quantize Dense Layer Tensors (Parallelized over layers)
        println!(
            "  * Crystallizing {} Dense Attention Layers into {}...",
            total_layers, codec_label
        );
        let dense_layers: Result<Vec<VrcAutonomousDenseLayerPayload>, String> = (0..total_layers)
            .into_par_iter()
            .map(|l| {
                // Pre-attention RMSNorm (FP32)
                let an_name = format!("blk.{}.attn_norm.weight", l);
                let an_info = gguf
                    .tensors
                    .get(&an_name)
                    .ok_or_else(|| format!("Missing {}", an_name))?;
                let an_raw = gguf
                    .get_tensor_data(&an_name)
                    .ok_or_else(|| format!("No data for {}", an_name))?;
                let mut attn_norm = vec![0.0f32; d_model as usize];
                dequantize_tensor_chunk_into(
                    an_info.tensor_type,
                    an_raw,
                    d_model as usize,
                    &mut attn_norm,
                )?;

                // Attention Q, K, V, Out
                let q_name = format!("blk.{}.attn_q.weight", l);
                let q_info = gguf
                    .tensors
                    .get(&q_name)
                    .ok_or_else(|| format!("Missing {}", q_name))?;
                let q_raw = gguf
                    .get_tensor_data(&q_name)
                    .ok_or_else(|| format!("No data for {}", q_name))?;
                let q_elements = (n_heads * head_dim * d_model) as usize;
                let mut q_f32 = vec![0.0f32; q_elements];
                dequantize_tensor_chunk_into(q_info.tensor_type, q_raw, q_elements, &mut q_f32)?;

                let k_name = format!("blk.{}.attn_k.weight", l);
                let k_info = gguf
                    .tensors
                    .get(&k_name)
                    .ok_or_else(|| format!("Missing {}", k_name))?;
                let k_raw = gguf
                    .get_tensor_data(&k_name)
                    .ok_or_else(|| format!("No data for {}", k_name))?;
                let k_elements = (n_kv_heads * head_dim * d_model) as usize;
                let mut k_f32 = vec![0.0f32; k_elements];
                dequantize_tensor_chunk_into(k_info.tensor_type, k_raw, k_elements, &mut k_f32)?;

                let v_name = format!("blk.{}.attn_v.weight", l);
                let v_info = gguf
                    .tensors
                    .get(&v_name)
                    .ok_or_else(|| format!("Missing {}", v_name))?;
                let v_raw = gguf
                    .get_tensor_data(&v_name)
                    .ok_or_else(|| format!("No data for {}", v_name))?;
                let v_elements = (n_kv_heads * head_dim * d_model) as usize;
                let mut v_f32 = vec![0.0f32; v_elements];
                dequantize_tensor_chunk_into(v_info.tensor_type, v_raw, v_elements, &mut v_f32)?;

                let out_name = format!("blk.{}.attn_output.weight", l);
                let out_info = gguf
                    .tensors
                    .get(&out_name)
                    .ok_or_else(|| format!("Missing {}", out_name))?;
                let out_raw = gguf
                    .get_tensor_data(&out_name)
                    .ok_or_else(|| format!("No data for {}", out_name))?;
                let out_elements = (d_model * n_heads * head_dim) as usize;
                let mut out_f32 = vec![0.0f32; out_elements];
                dequantize_tensor_chunk_into(
                    out_info.tensor_type,
                    out_raw,
                    out_elements,
                    &mut out_f32,
                )?;

                let (attn_q, attn_k, attn_v, attn_out, format_flags) = match codec_mode {
                    VrcCodecMode::Asym64 => (
                        quantize_asym64_refined(&q_f32, 2)?,
                        quantize_asym64_refined(&k_f32, 2)?,
                        quantize_asym64_refined(&v_f32, 2)?,
                        quantize_asym64_refined(&out_f32, 2)?,
                        VRC_TENSOR_FORMAT_ASYM64,
                    ),
                    VrcCodecMode::Clifford3 => (
                        quantize_clifford3_matrix(
                            &q_f32,
                            (n_heads * head_dim) as usize,
                            d_model as usize,
                            versor_seed,
                        )?,
                        quantize_clifford3_matrix(
                            &k_f32,
                            (n_kv_heads * head_dim) as usize,
                            d_model as usize,
                            versor_seed,
                        )?,
                        quantize_clifford3_matrix(
                            &v_f32,
                            (n_kv_heads * head_dim) as usize,
                            d_model as usize,
                            versor_seed,
                        )?,
                        quantize_clifford3_matrix(
                            &out_f32,
                            d_model as usize,
                            (n_heads * head_dim) as usize,
                            versor_seed,
                        )?,
                        VRC_TENSOR_FORMAT_CLIFFORD3,
                    ),
                };

                // Pre-FFN RMSNorm (FP32)
                let fn_name = if gguf
                    .tensors
                    .contains_key(&format!("blk.{}.ffn_norm.weight", l))
                {
                    format!("blk.{}.ffn_norm.weight", l)
                } else if gguf
                    .tensors
                    .contains_key(&format!("blk.{}.post_attention_norm.weight", l))
                {
                    format!("blk.{}.post_attention_norm.weight", l)
                } else {
                    return Err(format!(
                        "Missing ffn_norm or post_attention_norm for layer {}",
                        l
                    ));
                };
                let fn_info = gguf
                    .tensors
                    .get(&fn_name)
                    .ok_or_else(|| format!("Missing {}", fn_name))?;
                let fn_raw = gguf
                    .get_tensor_data(&fn_name)
                    .ok_or_else(|| format!("No data for {}", fn_name))?;
                let mut ffn_norm = vec![0.0f32; d_model as usize];
                dequantize_tensor_chunk_into(
                    fn_info.tensor_type,
                    fn_raw,
                    d_model as usize,
                    &mut ffn_norm,
                )?;

                // QK-Norms (if present)
                let mut qk_norm = Vec::new();
                let qn_name = format!("blk.{}.attn_q_norm.weight", l);
                let kn_name = format!("blk.{}.attn_k_norm.weight", l);
                if let (Some(qn_info), Some(qn_raw), Some(kn_info), Some(kn_raw)) = (
                    gguf.tensors.get(&qn_name),
                    gguf.get_tensor_data(&qn_name),
                    gguf.tensors.get(&kn_name),
                    gguf.get_tensor_data(&kn_name),
                ) {
                    let qn_count = (n_heads * head_dim) as usize;
                    let kn_count = (n_kv_heads * head_dim) as usize;
                    let mut qn_f32 = vec![0.0f32; qn_count];
                    let mut kn_f32 = vec![0.0f32; kn_count];
                    dequantize_tensor_chunk_into(
                        qn_info.tensor_type,
                        qn_raw,
                        qn_count,
                        &mut qn_f32,
                    )?;
                    dequantize_tensor_chunk_into(
                        kn_info.tensor_type,
                        kn_raw,
                        kn_count,
                        &mut kn_f32,
                    )?;
                    qk_norm.extend_from_slice(&qn_f32);
                    qk_norm.extend_from_slice(&kn_f32);
                }

                Ok(VrcAutonomousDenseLayerPayload {
                    layer_idx: l as u32,
                    attn_norm,
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_out,
                    ffn_norm,
                    qk_norm,
                    format_flags,
                })
            })
            .collect();

        let dense_layers = dense_layers?;

        // 5. Extract and Quantize MoE Strata (if present)
        let moe_layers: Option<Vec<VrcMoeLayerPayload>> = if n_experts > 0 {
            println!(
                "  * Crystallizing {} MoE Strata Layers into 4096B Page-Aligned {}...",
                total_layers, codec_label
            );
            let layers: Result<Vec<VrcMoeLayerPayload>, String> = (0..total_layers)
                .into_par_iter()
                .map(|l| {
                    let router_name = if gguf
                        .tensors
                        .contains_key(&format!("blk.{}.ffn_gate_inp.weight", l))
                    {
                        format!("blk.{}.ffn_gate_inp.weight", l)
                    } else if gguf
                        .tensors
                        .contains_key(&format!("blk.{}.ffn_gate_exps.weight", l))
                        && gguf
                            .tensors
                            .contains_key(&format!("blk.{}.ffn_gate.weight", l))
                    {
                        format!("blk.{}.ffn_gate.weight", l)
                    } else {
                        String::new()
                    };

                    let router_weights = if !router_name.is_empty() {
                        if let (Some(r_info), Some(r_raw)) = (
                            gguf.tensors.get(&router_name),
                            gguf.get_tensor_data(&router_name),
                        ) {
                            let total_el = (r_info.dims[0] * r_info.dims[1]) as usize;
                            let mut r_f32 = vec![0.0f32; total_el];
                            dequantize_tensor_chunk_into(
                                r_info.tensor_type,
                                r_raw,
                                total_el,
                                &mut r_f32,
                            )?;
                            let r_u8 = unsafe {
                                std::slice::from_raw_parts(
                                    r_f32.as_ptr() as *const u8,
                                    total_el * 4,
                                )
                            };
                            r_u8.to_vec()
                        } else {
                            Vec::new()
                        }
                    } else {
                        Vec::new()
                    };

                    // Shared expert (if present) or dense FFN (for leading dense layer)
                    let (sg_name, su_name, sd_name) = if gguf
                        .tensors
                        .contains_key(&format!("blk.{}.ffn_gate_shexp.weight", l))
                    {
                        (
                            format!("blk.{}.ffn_gate_shexp.weight", l),
                            format!("blk.{}.ffn_up_shexp.weight", l),
                            format!("blk.{}.ffn_down_shexp.weight", l),
                        )
                    } else {
                        (
                            format!("blk.{}.ffn_gate.weight", l),
                            format!("blk.{}.ffn_up.weight", l),
                            format!("blk.{}.ffn_down.weight", l),
                        )
                    };
                    let shexp_payload = if let (
                        Some(g_info),
                        Some(g_raw),
                        Some(u_info),
                        Some(u_raw),
                        Some(d_info),
                        Some(d_raw),
                    ) = (
                        gguf.tensors.get(&sg_name),
                        gguf.get_tensor_data(&sg_name),
                        gguf.tensors.get(&su_name),
                        gguf.get_tensor_data(&su_name),
                        gguf.tensors.get(&sd_name),
                        gguf.get_tensor_data(&sd_name),
                    ) {
                        let g_len = (g_info.dims[0] * g_info.dims[1]) as usize;
                        let mut g_f32 = vec![0.0f32; g_len];
                        dequantize_tensor_chunk_into(g_info.tensor_type, g_raw, g_len, &mut g_f32)?;

                        let u_len = (u_info.dims[0] * u_info.dims[1]) as usize;
                        let mut u_f32 = vec![0.0f32; u_len];
                        dequantize_tensor_chunk_into(u_info.tensor_type, u_raw, u_len, &mut u_f32)?;

                        let d_len = (d_info.dims[0] * d_info.dims[1]) as usize;
                        let mut d_f32 = vec![0.0f32; d_len];
                        dequantize_tensor_chunk_into(d_info.tensor_type, d_raw, d_len, &mut d_f32)?;

                        let (g_asym, u_asym, d_asym) = match codec_mode {
                            VrcCodecMode::Asym64 => (
                                quantize_asym64_refined(&g_f32, 2)?,
                                quantize_asym64_refined(&u_f32, 2)?,
                                quantize_asym64_refined(&d_f32, 2)?,
                            ),
                            VrcCodecMode::Clifford3 => (
                                quantize_clifford3_matrix(
                                    &g_f32,
                                    g_info.dims[1] as usize,
                                    g_info.dims[0] as usize,
                                    versor_seed,
                                )?,
                                quantize_clifford3_matrix(
                                    &u_f32,
                                    u_info.dims[1] as usize,
                                    u_info.dims[0] as usize,
                                    versor_seed,
                                )?,
                                quantize_clifford3_matrix(
                                    &d_f32,
                                    d_info.dims[1] as usize,
                                    d_info.dims[0] as usize,
                                    versor_seed,
                                )?,
                            ),
                        };

                        let mut p = Vec::with_capacity(g_asym.len() + u_asym.len() + d_asym.len());
                        p.extend_from_slice(&g_asym);
                        p.extend_from_slice(&u_asym);
                        p.extend_from_slice(&d_asym);
                        p
                    } else {
                        Vec::new()
                    };

                    // Routed experts
                    let gate_name = format!("blk.{}.ffn_gate_exps.weight", l);
                    let up_name = format!("blk.{}.ffn_up_exps.weight", l);
                    let down_name = format!("blk.{}.ffn_down_exps.weight", l);

                    let mut experts = Vec::with_capacity(n_experts as usize);
                    if let (Some(g_info), Some(u_info), Some(d_info)) = (
                        gguf.tensors.get(&gate_name),
                        gguf.tensors.get(&up_name),
                        gguf.tensors.get(&down_name),
                    ) {
                        let gate_elements = (d_model * moe_expert_dim) as usize;
                        let mut g_buf = vec![0.0f32; gate_elements];
                        let mut u_buf = vec![0.0f32; gate_elements];
                        let mut d_buf = vec![0.0f32; gate_elements];

                        for e in 0..n_experts as usize {
                            let (g_raw, g_off, g_len) = gguf
                                .expert_slice(&gate_name, e)
                                .ok_or_else(|| format!("Missing expert {} in {}", e, gate_name))?;
                            dequantize_tensor_chunk_into(
                                g_info.tensor_type,
                                &g_raw[g_off..g_off + g_len],
                                gate_elements,
                                &mut g_buf,
                            )?;

                            let (u_raw, u_off, u_len) = gguf
                                .expert_slice(&up_name, e)
                                .ok_or_else(|| format!("Missing expert {} in {}", e, up_name))?;
                            dequantize_tensor_chunk_into(
                                u_info.tensor_type,
                                &u_raw[u_off..u_off + u_len],
                                gate_elements,
                                &mut u_buf,
                            )?;

                            let (d_raw, d_off, d_len) = gguf
                                .expert_slice(&down_name, e)
                                .ok_or_else(|| format!("Missing expert {} in {}", e, down_name))?;
                            dequantize_tensor_chunk_into(
                                d_info.tensor_type,
                                &d_raw[d_off..d_off + d_len],
                                gate_elements,
                                &mut d_buf,
                            )?;

                            let (gate_asym64, up_asym64, down_asym64, format_type) =
                                match codec_mode {
                                    VrcCodecMode::Asym64 => (
                                        quantize_asym64_refined(&g_buf, 2)?,
                                        quantize_asym64_refined(&u_buf, 2)?,
                                        quantize_asym64_refined(&d_buf, 2)?,
                                        VRC_EXPERT_FORMAT_ASYM64,
                                    ),
                                    VrcCodecMode::Clifford3 => (
                                        quantize_clifford3_matrix(
                                            &g_buf,
                                            moe_expert_dim as usize,
                                            d_model as usize,
                                            versor_seed,
                                        )?,
                                        quantize_clifford3_matrix(
                                            &u_buf,
                                            moe_expert_dim as usize,
                                            d_model as usize,
                                            versor_seed,
                                        )?,
                                        quantize_clifford3_matrix(
                                            &d_buf,
                                            d_model as usize,
                                            moe_expert_dim as usize,
                                            versor_seed,
                                        )?,
                                        VRC_EXPERT_FORMAT_CLIFFORD3,
                                    ),
                                };

                            experts.push(VrcMoeExpertPayload {
                                expert_idx: e as u32,
                                gate_asym64,
                                up_asym64,
                                down_asym64,
                                format_type,
                            });
                        }
                    }

                    Ok(VrcMoeLayerPayload {
                        layer_idx: l as u32,
                        n_experts,
                        top_k: n_experts_active,
                        d_ff_exp: moe_expert_dim,
                        router_weights,
                        shexp_payload,
                        routing_scale,
                        norm_topk_prob,
                        experts,
                    })
                })
                .collect();
            Some(layers?)
        } else {
            None
        };

        // 6. Write Unified .vrc v6 Container
        let mut flags = 0u32;
        if n_experts > 0 {
            flags |= VRC_FLAG_AUTONOMOUS_MOE;
        }
        if has_qk_norm {
            flags |= VRC_FLAG_AUTONOMOUS_QK_NORM;
        }
        if has_shexp {
            flags |= VRC_FLAG_AUTONOMOUS_SHARED_EXP;
        }
        let is_neox = arch == "olmoe"
            || arch == "olmo"
            || arch == "qwen"
            || arch == "qwen2"
            || arch == "stablelm";
        if is_neox {
            flags |= VRC_FLAG_AUTONOMOUS_ROPE_NEOX;
        }
        let arch_code = match arch {
            "olmoe" | "olmo" => VRC_AUTONOMOUS_ARCH_OLMOE,
            "granitemoe" | "granite" => VRC_AUTONOMOUS_ARCH_GRANITEMOE,
            "qwen3next" | "qwen3moe" | "qwen" | "qwen2" => VRC_AUTONOMOUS_ARCH_QWEN3NEXT,
            _ => VRC_AUTONOMOUS_ARCH_DEEPSEEK,
        };
        flags |= VRC_FLAG_AUTONOMOUS_ARCH_EXPLICIT | (arch_code << VRC_FLAG_AUTONOMOUS_ARCH_SHIFT);
        flags |= VRC_FLAG_AUTONOMOUS_NORM_TOPK_EXPLICIT;
        if norm_topk_prob {
            flags |= VRC_FLAG_AUTONOMOUS_NORM_TOPK_PROB;
        }
        if codec_mode == VrcCodecMode::Clifford3 {
            flags |= VRC_FLAG_AUTONOMOUS_CLIFFORD3;
        }

        let header = VrcAutonomousHeader {
            magic: VRC_MAGIC_V6,
            version: VRC_VERSION_6,
            flags,
            vocab_size,
            tokenizer_offset: 0,
            global_tensors_offset: 0,
            layer_table_offset: 0,
            moe_strata_offset: 0,
            total_file_bytes: 0,
            header_blake3_prefix: 0x5652_4336_4155_544F,
            d_model,
            n_layers: total_layers as u32,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn_hidden_dim,
            moe_expert_dim,
            n_experts,
            n_experts_active,
            n_shared_experts,
            rope_freq_base,
            rms_norm_eps,
            embedding_scale,
            residual_scale,
            attention_scale,
            logit_scale,
        };

        let tok_header = VrcTokenizerHeader {
            string_pool_bytes: string_pool.len() as u64,
            string_offsets_offset: 0,
            string_pool_offset: 0,
            merges_table_offset: 0,
            token_scores_offset: 0,
            vocab_size,
            n_merges: bpe_merges.len() as u32,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            tokenizer_type: 0,
        };

        println!(
            "  * Serializing 64B & 4096B page-aligned standalone .vrc v6 container to disk..."
        );
        VrcAutonomousWriter::write_to_file(
            output_vrc.as_ref(),
            header,
            tok_header,
            &string_offsets,
            &string_pool,
            &bpe_merges,
            &token_scores,
            global_tensors,
            &token_embd_payload,
            &output_norm,
            &output_weight_payload,
            &dense_layers,
            moe_layers.as_deref(),
        )
        .map_err(|e| format!("Failed to write autonomous .vrc file: {:?}", e))?;

        let elapsed = t_start.elapsed().as_secs_f64();
        println!("-------------------------------------------------------------------------------");
        println!(
            "SUCCESS: Standalone .vrc v6 autonomous container crystallized in {:.2} s",
            elapsed
        );
        println!("  * Output artifact: {}", output_vrc.as_ref().display());
        println!("  * Zero GGUF dependency: Can be loaded directly by open_autonomous");
        println!("-------------------------------------------------------------------------------");
        Ok(())
    }
}
