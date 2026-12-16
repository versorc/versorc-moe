// ============================================================================
// VERSORC-AUDIT: EMPIRICAL KL-DIVERGENCE & TOP-1 PARITY ACROSS VRC v6/v7 CODECS
// License: Apache-2.0
//
// Evaluates real Granite-3.1-3B-A800M containers on CPU against the source
// `granite-3.1-3b-a800m-instruct-Q4_K_M.gguf` logits across a multi-token
// prompt (measuring exact KL(P_gguf || P_vrc), cosine similarity, Top-1
// argmax agreement, and Top-5 overlap). Zero mock data, zero GPU contention.
// ============================================================================

use std::path::Path;
use versorc_moe::runtime::deepseek::DeepSeekModel;

fn softmax_f64(logits: &[f32]) -> Vec<f64> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &x in logits {
        let e = ((x as f64) - max_v).exp();
        probs.push(e);
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-30);
    for p in probs.iter_mut() {
        *p *= inv;
    }
    probs
}

fn kl_divergence(p_ref: &[f64], p_cand: &[f64]) -> f64 {
    let mut kl = 0.0f64;
    for (&p, &q) in p_ref.iter().zip(p_cand.iter()) {
        if p > 1e-12 {
            let q_safe = q.max(1e-12);
            kl += p * (p / q_safe).ln();
        }
    }
    kl
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

fn top_k_ids(logits: &[f32], k: usize) -> Vec<usize> {
    let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    pairs.into_iter().take(k).map(|(i, _)| i).collect()
}

fn resolve_path(rel: &str) -> Option<String> {
    for prefix in ["", "../../"] {
        let p = format!("{}{}", prefix, rel);
        if Path::new(&p).exists() {
            return Some(p);
        }
    }
    None
}

#[test]
fn test_granite_v7_codecs_empirical_kl_divergence_vs_gguf() {
    let Some(gguf_path) = resolve_path("models/granite-3.1-3b-a800m-instruct-Q4_K_M.gguf") else {
        eprintln!("[SKIP] Granite GGUF not present on disk.");
        return;
    };

    let candidates: &[(&str, &str)] = &[
        (
            "VrcAsym64 (4.50 bpw)",
            "models/granite-3.1-3b-a800m-instruct-autonomous.vrc",
        ),
        (
            "Clifford3 v1 (4.00 bpw)",
            "models/granite-3.1-3b-a800m-instruct-clifford3.vrc",
        ),
        (
            "Clifford3 v2 2-step ALS (4.00 bpw)",
            "models/granite-3.1-3b-clifford3-v2.vrc",
        ),
        (
            "Clifford3-G64 2-step ALS (3.25 bpw)",
            "models/granite-3.1-3b-clifford3-g64.vrc",
        ),
        (
            "Clifford4-Sym-DP4A 2-step ALS (4.25 bpw)",
            "models/granite-3.1-3b-clifford4-dp4a.vrc",
        ),
    ];

    let existing: Vec<(&str, String)> = candidates
        .iter()
        .filter_map(|&(label, rel)| resolve_path(rel).map(|p| (label, p)))
        .collect();
    if existing.is_empty() {
        eprintln!("[SKIP] No Granite .vrc containers found.");
        return;
    }

    let prompt_text = "Write a Python function `rle_encode(s)` that performs run-length encoding on a string and returns a list of (char, count) tuples.";

    let mut ref_model =
        DeepSeekModel::open_with_vrc(&gguf_path, None, 128, false, None, None, None)
            .expect("open GGUF reference");
    let tokens = ref_model.tokenizer.encode(prompt_text);
    assert!(tokens.len() >= 8, "Expected >= 8 prompt tokens");
    let eval_len = tokens.len().min(12);
    let eval_tokens = &tokens[..eval_len];

    let mut ref_logits_steps: Vec<Vec<f32>> = Vec::with_capacity(eval_len);
    let mut ref_probs_steps: Vec<Vec<f64>> = Vec::with_capacity(eval_len);
    for (pos, &tok) in eval_tokens.iter().enumerate() {
        ref_model
            .forward_with_logits(tok, pos, true)
            .expect("GGUF ref forward");
        ref_probs_steps.push(softmax_f64(&ref_model.logits));
        ref_logits_steps.push(ref_model.logits.clone());
    }
    drop(ref_model);

    println!("\n==========================================================================================================");
    println!("  EMPIRICAL CODEC FIDELITY MATRIX vs GGUF Q4_K_M (Granite-3.1-3B-A800M, {} prompt tokens, CPU FP32)", eval_len);
    println!("----------------------------------------------------------------------------------------------------------");
    println!(
        "  {:<42} | {:>8} | {:>9} | {:>9} | {:>7} | {:>7}",
        "Codec", "Size MB", "Mean KL", "Mean Cos", "Top-1", "Top-5"
    );
    println!("----------------------------------------------------------------------------------------------------------");

    for (label, path) in existing {
        let size_mb = std::fs::metadata(&path).map(|m| m.len() as f64 / 1_048_576.0).unwrap_or(0.0);
        let mut model = DeepSeekModel::open_autonomous(&path, 128, false).expect("open vrc");
        model.full_model_pipeline = None;
        model.gpu_pipeline = None;
        model.fused_moe_pipeline = None;

        let mut kl_sum = 0.0f64;
        let mut cos_sum = 0.0f64;
        let mut top1_hits = 0usize;
        let mut top5_hits = 0usize;

        for (pos, &tok) in eval_tokens.iter().enumerate() {
            model
                .forward_with_logits(tok, pos, true)
                .expect("vrc forward");
            let p_cand = softmax_f64(&model.logits);
            kl_sum += kl_divergence(&ref_probs_steps[pos], &p_cand);
            cos_sum += cosine_f32(&ref_logits_steps[pos], &model.logits);
            let ref_top5 = top_k_ids(&ref_logits_steps[pos], 5);
            let cand_top1 = top_k_ids(&model.logits, 1)[0];
            if cand_top1 == ref_top5[0] {
                top1_hits += 1;
            }
            if ref_top5.contains(&cand_top1) {
                top5_hits += 1;
            }
        }

        let mean_kl = kl_sum / eval_len as f64;
        let mean_cos = cos_sum / eval_len as f64;
        println!(
            "  {:<42} | {:>7.1}  | {:>9.5} | {:>9.6} | {:>2}/{:<2} ({:>3.0}%) | {:>2}/{:<2}",
            label,
            size_mb,
            mean_kl,
            mean_cos,
            top1_hits,
            eval_len,
            100.0 * top1_hits as f64 / eval_len as f64,
            top5_hits,
            eval_len
        );
    }
    println!("==========================================================================================================");
}
