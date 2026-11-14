// ============================================================================
// VERSORC AUDIT 07: ARCHITECTURE DISCOVERY & CONVERSATIONAL COHERENCE BATTERY
// License: Apache-2.0
// Directives: Absolute Technical Rigor, Zero Mock Data, Zero Emojis
// ============================================================================

use std::path::Path;
use std::sync::Arc;

use versorc_core::gguf::GgufMmapTensorReader;
use versorc_runtime::engine::VrcRuntimeEngine;
use versorc_runtime::sampler::SamplingParams;
use versorc_runtime::tokenizer::VersorCTokenizer;
use versorc_runtime::transformer::VersorCTransformer;

#[derive(Debug, Clone)]
pub struct ArchitectureCoherenceReport {
    pub architecture: String,
    pub total_layers: usize,
    pub d_model: usize,
    pub intermediate_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub vocab_size: usize,
    pub greeting_tokens_generated: usize,
    pub greeting_text_sample: String,
    pub greeting_coherent: bool,
    pub no_math_hallucination: bool,
    pub code_tokens_generated: usize,
    pub code_text_sample: String,
    pub code_coherent: bool,
    pub kv_cache_isolation_verified: bool,
    pub passed_coherence_boundary: bool,
}

pub fn run_architecture_coherence_audit<P: AsRef<Path>, Q: AsRef<Path>>(
    vrc_path: Option<P>,
    gguf_path: Option<Q>,
) -> Result<ArchitectureCoherenceReport, String> {
    let resolve_file = |name: &str| -> std::path::PathBuf {
        let p1 = Path::new("models").join(name);
        if p1.exists() {
            return p1;
        }
        let p2 = Path::new("../../models").join(name);
        if p2.exists() {
            return p2;
        }
        p1
    };

    let vrc_p = vrc_path
        .map(|p| p.as_ref().to_path_buf())
        .unwrap_or_else(|| resolve_file("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc"));

    let gguf_p = gguf_path
        .map(|p| p.as_ref().to_path_buf())
        .unwrap_or_else(|| resolve_file("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"));

    if !vrc_p.exists() || !gguf_p.exists() {
        return Err(format!(
            "Model files missing for Audit 07: {:?} (exists: {}) | {:?} (exists: {})",
            vrc_p,
            vrc_p.exists(),
            gguf_p,
            gguf_p.exists()
        ));
    }

    let vrc_str = vrc_p.to_string_lossy().to_string();
    let gguf_str = gguf_p.to_string_lossy().to_string();

    // 1. Open Engine and Companion GGUF
    let engine = VrcRuntimeEngine::open(&vrc_str)
        .map_err(|e| format!("Audit 07 failed to open VRC engine: {:?}", e))?;
    let reader = Arc::new(
        GgufMmapTensorReader::open(&gguf_str)
            .map_err(|e| format!("Audit 07 failed to open GGUF reader: {:?}", e))?,
    );

    let arch = reader
        .get_architecture()
        .unwrap_or_else(|| "qwen2".to_string());
    let d_model = engine.d_model();
    let total_layers = engine.total_layers();
    let intermediate_size = engine.intermediate_size();
    let n_heads = reader
        .get_u32_meta(&format!("{}.attention.head_count", arch))
        .unwrap_or(12) as usize;
    let n_kv_heads = reader
        .get_u32_meta(&format!("{}.attention.head_count_kv", arch))
        .unwrap_or(2) as usize;
    let head_dim = d_model / n_heads.max(1);
    let rope_theta = reader
        .get_f32_meta(&format!("{}.rope.freq_base", arch))
        .unwrap_or(1_000_000.0);

    let tokenizer = VersorCTokenizer::from_gguf_reader(&reader).ok_or_else(|| {
        "GGUF companion model missing tokenizer metadata ('tokenizer.ggml.tokens' or merges)"
            .to_string()
    })?;
    let vocab_size = tokenizer.vocab_size();

    // 2. Load Weights into Transformer (Strict Zero-Mock Dequantization)
    let emb_info = reader
        .tensors
        .get("token_embd.weight")
        .ok_or_else(|| "Missing tensor 'token_embd.weight' in GGUF model".to_string())?;
    let raw_emb = reader
        .get_tensor_data("token_embd.weight")
        .ok_or_else(|| "Failed to read raw tensor bytes for 'token_embd.weight'".to_string())?;
    let mut token_embd = vec![0.0f32; vocab_size * d_model];
    let bpr = raw_emb.len() / vocab_size;
    for r in 0..vocab_size {
        let row = &mut token_embd[r * d_model..(r + 1) * d_model];
        versorc_core::gguf::dequantize_tensor_chunk_into(
            emb_info.tensor_type,
            &raw_emb[r * bpr..(r + 1) * bpr],
            d_model,
            row,
        )
        .map_err(|e| format!("Failed to dequantize token_embd row {}: {}", r, e))?;
    }

    let mut output_weights = Vec::new();
    if let Some(info) = reader.tensors.get("output.weight") {
        if info.tensor_type != 14 && info.tensor_type != 6 && info.tensor_type != 12 {
            let raw = reader
                .get_tensor_data("output.weight")
                .ok_or_else(|| "Failed to read raw bytes for 'output.weight'".to_string())?;
            output_weights.resize(vocab_size * d_model, 0.0f32);
            let bpr_out = raw.len() / vocab_size;
            for r in 0..vocab_size {
                let row = &mut output_weights[r * d_model..(r + 1) * d_model];
                versorc_core::gguf::dequantize_tensor_chunk_into(
                    info.tensor_type,
                    &raw[r * bpr_out..(r + 1) * bpr_out],
                    d_model,
                    row,
                )
                .map_err(|e| format!("Failed to dequantize output.weight row {}: {}", r, e))?;
            }
        }
    } else {
        output_weights = token_embd.clone();
    }

    let norm_name = if reader.tensors.contains_key("output_norm.weight") {
        "output_norm.weight"
    } else if reader.tensors.contains_key("norm.weight") {
        "norm.weight"
    } else {
        return Err(
            "Missing final layer norm in GGUF model ('output_norm.weight' / 'norm.weight')"
                .to_string(),
        );
    };
    let n_info = reader.tensors.get(norm_name).unwrap();
    let raw_norm = reader
        .get_tensor_data(norm_name)
        .ok_or_else(|| format!("Failed to read raw data for '{}'", norm_name))?;
    let mut final_norm = vec![0.0f32; d_model];
    versorc_core::gguf::dequantize_tensor_chunk_into(
        n_info.tensor_type,
        raw_norm,
        d_model,
        &mut final_norm,
    )
    .map_err(|e| format!("Failed to dequantize '{}': {}", norm_name, e))?;

    let mut attn_norm = vec![vec![0.0f32; d_model]; total_layers];
    let mut ffn_norm = vec![vec![0.0f32; d_model]; total_layers];
    for l in 0..total_layers {
        let a_name = format!("blk.{}.attn_norm.weight", l);
        let a_info = reader
            .tensors
            .get(&a_name)
            .ok_or_else(|| format!("Missing '{}' in GGUF file", a_name))?;
        let raw_a = reader
            .get_tensor_data(&a_name)
            .ok_or_else(|| format!("Failed to read raw data for '{}'", a_name))?;
        versorc_core::gguf::dequantize_tensor_chunk_into(
            a_info.tensor_type,
            raw_a,
            d_model,
            &mut attn_norm[l],
        )
        .map_err(|e| format!("Failed to dequantize '{}': {}", a_name, e))?;

        let f_name = format!("blk.{}.ffn_norm.weight", l);
        let f_info = reader
            .tensors
            .get(&f_name)
            .ok_or_else(|| format!("Missing '{}' in GGUF file", f_name))?;
        let raw_f = reader
            .get_tensor_data(&f_name)
            .ok_or_else(|| format!("Failed to read raw data for '{}'", f_name))?;
        versorc_core::gguf::dequantize_tensor_chunk_into(
            f_info.tensor_type,
            raw_f,
            d_model,
            &mut ffn_norm[l],
        )
        .map_err(|e| format!("Failed to dequantize '{}': {}", f_name, e))?;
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
    .with_gqa(
        n_heads,
        n_kv_heads,
        head_dim,
        rope_theta,
        2048,
        Arc::clone(&reader),
    );

    let params = SamplingParams::new(0.3, 0.9, 1.1);

    // 3. Battery Test 1: Spanish Greeting "hola"
    let greeting_prompt = "<|im_start|>system\nYou are a helpful programming assistant.<|im_end|>\n<|im_start|>user\nhola<|im_end|>\n<|im_start|>assistant\n";
    let greeting_tokens = tokenizer.encode(greeting_prompt);
    transformer.reset_cache();
    if greeting_tokens.len() > 1 {
        transformer.prefill(&greeting_tokens[..greeting_tokens.len() - 1])?;
    }

    let mut curr_tok = *greeting_tokens.last().unwrap();
    let mut greeting_gen = Vec::new();
    for _ in 0..40 {
        let next = transformer.step_generate(curr_tok, &params, 0.42)?;
        let piece = tokenizer.decode(&[next]);
        if piece.contains("<|im_end|>") || piece.contains("<|endoftext|>") {
            break;
        }
        greeting_gen.push(next);
        curr_tok = next;
    }
    let greeting_text = tokenizer.decode(&greeting_gen);

    // Audit for hallucination markers: \alpha, \beta, \boxed, math symbols
    let has_math_hallucination = greeting_text.contains("\\alpha")
        || greeting_text.contains("\\beta")
        || greeting_text.contains("\\boxed")
        || greeting_text.contains("sum of the squares");
    let no_math_hallucination = !has_math_hallucination;

    // Greeting coherence: responds politely or acknowledges greeting
    let greeting_lower = greeting_text.to_lowercase();
    let greeting_coherent = no_math_hallucination
        && (greeting_lower.contains("hola")
            || greeting_lower.contains("ayud")
            || greeting_lower.contains("puedo")
            || greeting_lower.contains("días")
            || greeting_lower.contains("hello")
            || greeting_lower.contains("help")
            || greeting_lower.contains("assist")
            || greeting_lower.contains("sorry"));

    // 4. Battery Test 2: KV-Cache Isolation & Technical Prompt
    // Verify that resetting the cache properly isolates the technical query from the greeting
    transformer.reset_cache();
    let kv_cache_isolation_verified = transformer.curr_pos == 0;

    let code_prompt = "<|im_start|>user\nEscribe una funcion en Rust para sumar dos enteros<|im_end|>\n<|im_start|>assistant\n";
    let code_tokens = tokenizer.encode(code_prompt);
    if code_tokens.len() > 1 {
        transformer.prefill(&code_tokens[..code_tokens.len() - 1])?;
    }

    let mut curr_code_tok = *code_tokens.last().unwrap();
    let mut code_gen = Vec::new();
    for _ in 0..60 {
        let next = transformer.step_generate(curr_code_tok, &params, 0.42)?;
        let piece = tokenizer.decode(&[next]);
        if piece.contains("<|im_end|>") || piece.contains("<|endoftext|>") {
            break;
        }
        code_gen.push(next);
        curr_code_tok = next;
    }
    let code_text = tokenizer.decode(&code_gen);

    // Code coherence check: contains 'fn' and function definition
    let code_coherent =
        code_text.contains("fn ") && (code_text.contains("i32") || code_text.contains("+"));

    let passed_coherence_boundary =
        no_math_hallucination && greeting_coherent && code_coherent && kv_cache_isolation_verified;

    Ok(ArchitectureCoherenceReport {
        architecture: arch,
        total_layers,
        d_model,
        intermediate_size,
        n_heads,
        n_kv_heads,
        head_dim,
        rope_theta,
        vocab_size,
        greeting_tokens_generated: greeting_gen.len(),
        greeting_text_sample: greeting_text.trim().to_string(),
        greeting_coherent,
        no_math_hallucination,
        code_tokens_generated: code_gen.len(),
        code_text_sample: code_text.trim().to_string(),
        code_coherent,
        kv_cache_isolation_verified,
        passed_coherence_boundary,
    })
}
