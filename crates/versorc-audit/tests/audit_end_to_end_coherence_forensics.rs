// ============================================================================
// VERSORC-AUDIT: END-TO-END COHERENCE & 4-WAY FORENSIC DIAGNOSTIC SUITE
// License: Apache-2.0
//
// Isolates the EXACT link in the inference chain where coherence degrades:
//   (A) GGUF Original on CPU        (Ground Truth)
//   (B) VRC v6 Container on CPU     (A vs B => isolates .vrc packaging / compiler)
//   (C) VRC v6 on GPU Sequential    (B vs C => isolates VramFullModelPipeline B=1)
//   (D) VRC v6 on GPU Batched       (C vs D => isolates forward_prefill_chunk B>1)
//
// Also audits header hyperparameters, tokenizer roundtrip, chat templates,
// Top-5 logit distributions, and 24-token greedy text generation on real prompts.
// ============================================================================

use std::path::Path;
use versorc_runtime::deepseek::DeepSeekModel;

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let x = a[i] as f64;
        let y = b[i] as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let d = na.sqrt() * nb.sqrt();
    if d > 0.0 { dot / d } else { 0.0 }
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn top_k_tokens(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    pairs.truncate(k);
    pairs
}

fn greedy_generate_from_logits(
    model: &mut DeepSeekModel,
    first_logits: &[f32],
    start_pos: usize,
    n_tokens: usize,
) -> (Vec<u32>, String) {
    let mut out = Vec::with_capacity(n_tokens);
    let mut tok = top_k_tokens(first_logits, 1)[0].0 as u32;
    let mut pos = start_pos;
    for _ in 0..n_tokens {
        if Some(tok) == model.tokenizer.eos_id {
            break;
        }
        out.push(tok);
        if model.forward_with_logits(tok, pos, true).is_err() {
            break;
        }
        pos += 1;
        tok = top_k_tokens(&model.logits, 1)[0].0 as u32;
    }
    let text = model.tokenizer.decode(&out);
    (out, text)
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

fn run_4way_forensics(
    name: &str,
    gguf_rel: &str,
    vrc_rel: &str,
    prompt_formatted: &str,
    gen_len: usize,
) {
    println!("\n================================================================================");
    println!("  FORENSIC COHERENCE AUDIT: {}", name);
    println!("================================================================================");

    let Some(gguf_path) = resolve_path(gguf_rel) else {
        println!("[SKIP] Missing GGUF: {}", gguf_rel);
        return;
    };
    let Some(vrc_path) = resolve_path(vrc_rel) else {
        println!("[SKIP] Missing VRC: {}", vrc_rel);
        return;
    };

    // --- Stage 1: Open GGUF CPU & VRC6 (sequentially to avoid double VRAM reservation) ---
    let mut m_gguf = DeepSeekModel::open(&gguf_path, 512, false).expect("open gguf cpu");
    let gguf_cfg_str = format!(
        "{:?} | bos={:?} eos={:?}",
        m_gguf.cfg, m_gguf.tokenizer.bos_id, m_gguf.tokenizer.eos_id
    );
    let mut ids_gguf = m_gguf.tokenizer.encode(prompt_formatted);
    if let Some(b) = m_gguf.tokenizer.bos_id {
        if ids_gguf.first() != Some(&b) {
            ids_gguf.insert(0, b);
        }
    }
    let n = ids_gguf.len();
    assert!(n >= 2);

    // (A) GGUF CPU Ground Truth
    for (pos, &tok) in ids_gguf[..n - 1].iter().enumerate() {
        m_gguf.forward_with_logits(tok, pos, false).expect("gguf prefill");
    }
    m_gguf.forward_with_logits(ids_gguf[n - 1], n - 1, true).expect("gguf last");
    let logits_a = m_gguf.logits.clone();
    let (_, text_a) = greedy_generate_from_logits(&mut m_gguf, &logits_a, n, gen_len);
    let fmt_top5 = |l: &[f32]| -> String {
        top_k_tokens(l, 5)
            .into_iter()
            .map(|(id, v)| format!("{}({:?}:{:.2})", id, m_gguf.tokenizer.decode(&[id as u32]), v))
            .collect::<Vec<_>>()
            .join(", ")
    };

    // (B) VRC6 CPU-only (disable GPU fast-path via env so it never competes for VRAM)
    std::env::set_var("VERSORC_DS_NOKV", "1");
    let (vrc_cfg_str, ids_vrc, vrc_roundtrip, logits_b, text_b) = {
        let mut m_vrc_cpu =
            DeepSeekModel::open_autonomous(&vrc_path, 512, false).expect("open vrc cpu");
        let cfg_s = format!(
            "{:?} | bos={:?} eos={:?}",
            m_vrc_cpu.cfg, m_vrc_cpu.tokenizer.bos_id, m_vrc_cpu.tokenizer.eos_id
        );
        let mut ids_v = m_vrc_cpu.tokenizer.encode(prompt_formatted);
        if let Some(b) = m_vrc_cpu.tokenizer.bos_id {
            if ids_v.first() != Some(&b) {
                ids_v.insert(0, b);
            }
        }
        let rt = m_vrc_cpu.tokenizer.decode(&ids_v);
        for (pos, &tok) in ids_gguf[..n - 1].iter().enumerate() {
            m_vrc_cpu.forward_with_logits(tok, pos, false).expect("vrc cpu prefill");
        }
        m_vrc_cpu.forward_with_logits(ids_gguf[n - 1], n - 1, true).expect("vrc cpu last");
        let lb = m_vrc_cpu.logits.clone();
        let (_, tb) = greedy_generate_from_logits(&mut m_vrc_cpu, &lb, n, gen_len);
        (cfg_s, ids_v, rt, lb, tb)
    };
    std::env::remove_var("VERSORC_DS_NOKV");

    // (C) & (D) VRC6 100% VRAM GPU (Sequential M=1 vs Batched B>1)
    let mut m_vrc_gpu = DeepSeekModel::open_autonomous(&vrc_path, 512, true).expect("open vrc gpu");
    let gpu_full_active = m_vrc_gpu.full_model_pipeline.is_some();

    println!("[1] HEADER / CONFIG COMPARISON (GGUF vs VRC6):");
    println!("  GGUF cfg: {}", gguf_cfg_str);
    println!("  VRC6 cfg: {}", vrc_cfg_str);
    println!("  GPU full_model_pipeline active: {}", gpu_full_active);

    println!("\n[2] TOKENIZER AUDIT:");
    println!("  Prompt: {:?}", prompt_formatted);
    println!("  GGUF ids ({}): {:?}", ids_gguf.len(), ids_gguf);
    println!("  VRC6 ids ({}): {:?}", ids_vrc.len(), ids_vrc);
    println!("  Tokenizers identical: {}", ids_gguf == ids_vrc);
    println!("  VRC6 decode roundtrip: {:?}", vrc_roundtrip);

    // (C) VRC6 GPU Sequential (M=1)
    m_vrc_gpu.reset_cache();
    for (pos, &tok) in ids_gguf[..n - 1].iter().enumerate() {
        m_vrc_gpu.forward_with_logits(tok, pos, false).expect("vrc gpu seq prefill");
    }
    m_vrc_gpu.forward_with_logits(ids_gguf[n - 1], n - 1, true).expect("vrc gpu seq last");
    let logits_c = m_vrc_gpu.logits.clone();
    let (_, text_c) = greedy_generate_from_logits(&mut m_vrc_gpu, &logits_c, n, gen_len);

    // (D) VRC6 GPU Batched (prefill_at -> forward_prefill_chunk)
    m_vrc_gpu.reset_cache();
    m_vrc_gpu.prefill_at(&ids_gguf[..n - 1], 0).expect("vrc gpu batched prefill");
    m_vrc_gpu.forward_with_logits(ids_gguf[n - 1], n - 1, true).expect("vrc gpu batched last");
    let logits_d = m_vrc_gpu.logits.clone();
    let (_, text_d) = greedy_generate_from_logits(&mut m_vrc_gpu, &logits_d, n, gen_len);

    let cos_ab = cosine(&logits_a, &logits_b);
    let cos_bc = cosine(&logits_b, &logits_c);
    let cos_cd = cosine(&logits_c, &logits_d);
    let cos_ac = cosine(&logits_a, &logits_c);
    let cos_ad = cosine(&logits_a, &logits_d);

    println!("\n[3] 4-WAY LOGIT PARITY MATRIX (Prompt len = {} tokens):", n);
    println!("  A (GGUF CPU) vs B (VRC6 CPU)     [Packaging/Quant] : cosine={:.6} | max_diff={:.5}", cos_ab, max_diff(&logits_a, &logits_b));
    println!("  B (VRC6 CPU) vs C (GPU Seq M=1)  [Vulkan B=1 Pipe] : cosine={:.6} | max_diff={:.5}", cos_bc, max_diff(&logits_b, &logits_c));
    println!("  C (GPU Seq)  vs D (GPU Batched)  [Batched Prefill] : cosine={:.6} | max_diff={:.5}", cos_cd, max_diff(&logits_c, &logits_d));
    println!("  A (GGUF CPU) vs C (GPU Seq M=1)  [E2E Sequential]  : cosine={:.6} | max_diff={:.5}", cos_ac, max_diff(&logits_a, &logits_c));
    println!("  A (GGUF CPU) vs D (GPU Batched)  [E2E Batched]     : cosine={:.6} | max_diff={:.5}", cos_ad, max_diff(&logits_a, &logits_d));

    println!("\n[4] TOP-5 NEXT-TOKEN LOGITS:");
    println!("  (A) GGUF CPU    : {}", fmt_top5(&logits_a));
    println!("  (B) VRC6 CPU    : {}", fmt_top5(&logits_b));
    println!("  (C) GPU Seq M=1 : {}", fmt_top5(&logits_c));
    println!("  (D) GPU Batched : {}", fmt_top5(&logits_d));

    println!("\n[5] GREEDY GENERATION ({} tokens):", gen_len);
    println!("  (A) GGUF CPU    : {:?}", text_a);
    println!("  (B) VRC6 CPU    : {:?}", text_b);
    println!("  (C) GPU Seq M=1 : {:?}", text_c);
    println!("  (D) GPU Batched : {:?}", text_d);
    println!("================================================================================\n");

    assert!(gpu_full_active, "[{}] Expected 100% VRAM full_model_pipeline active", name);
    assert!(
        cos_cd >= 0.9999,
        "[{}] Batched prefill diverged from sequential GPU: cosine={:.6}",
        name,
        cos_cd
    );
    assert!(
        cos_ad >= 0.97,
        "[{}] E2E Batched GPU diverged from GGUF CPU ground truth: cosine={:.6}",
        name,
        cos_ad
    );
    assert_eq!(
        top_k_tokens(&logits_c, 1)[0].0,
        top_k_tokens(&logits_d, 1)[0].0,
        "[{}] Next-token argmax diverged between Sequential and Batched GPU!",
        name
    );
}

#[test]
#[ignore = "requires local weights: granite & olmoe"]
fn test_forensic_coherence_granite_and_olmoe() {
    let granite_prompt = "<|start_of_role|>user<|end_of_role|>hi, can you tell me what is the color of the sunset ?<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>";
    run_4way_forensics(
        "Granite-3.1-3B-A800M-Instruct (Asym64)",
        "models/granite-3.1-3b-a800m-instruct-Q4_K_M.gguf",
        "models/granite-3.1-3b-a800m-instruct-autonomous.vrc",
        granite_prompt,
        24,
    );

    let olmoe_prompt = "<|user|>\nhi, can you tell me what is the color of the sunset ?\n<|assistant|>\n";
    run_4way_forensics(
        "OLMoE-1B-7B-0924-Instruct (Asym64)",
        "models/olmoe-1b-7b-0924-instruct-q4_k_m.gguf",
        "models/olmoe-1b-7b-0924-instruct-q4_k_m.vrc",
        olmoe_prompt,
        24,
    );
}
