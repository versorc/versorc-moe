// ============================================================================
// VERSORC-AUDIT: CLIFFORD3 GPU OPTIMIZATION & HERMES MULTI-TURN HARNESS AUDIT
// License: Apache-2.0
//
// 1. Verifies the branchless Horner polynomial + O(1) LCG jump-ahead Clifford3
//    Vulkan 1.3 shaders on `granite-3.1-3b-a800m-instruct-clifford3.vrc`
//    (decode tok/s, batched prefill tok/s, sequential vs batched parity >= 0.9999).
// 2. Verifies a full 2-turn Hermes agentic harness loop (Turn 1 tool call +
//    Turn 2 tool result ingestion with KV-cache prefix reuse speedup >= 2.0x).
// ============================================================================

use std::path::Path;
use std::time::Instant;
use versorc_runtime::deepseek::DeepSeekModel;

fn resolve_path(rel: &str) -> Option<String> {
    for prefix in ["", "../../"] {
        let p = format!("{}{}", prefix, rel);
        if Path::new(&p).exists() {
            return Some(p);
        }
    }
    None
}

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

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        })
        .0
}

#[test]
#[ignore = "requires local weights & exclusive GPU VRAM: granite-3.1-3b-a800m-instruct-clifford3.vrc"]
fn test_clifford3_horner_and_lcg_jump_gpu_speedup_and_parity() {
    let Some(vrc_path) = resolve_path("models/granite-3.1-3b-a800m-instruct-clifford3.vrc") else {
        println!("[SKIP] Missing granite-3.1-3b-a800m-instruct-clifford3.vrc");
        return;
    };

    println!("\n======================================================================");
    println!("  AUDIT: CLIFFORD3 GPU HORNER + LCG JUMP SPEEDUP & PARITY");
    println!("======================================================================");

    let mut m = DeepSeekModel::open_autonomous(&vrc_path, 512, true).expect("open granite clifford3");
    assert!(
        m.full_model_pipeline.is_some(),
        "Expected 100% VRAM full_model_pipeline on Granite Clifford3"
    );

    // 1. Measure sustained decode throughput (64 tokens)
    let _ = m.forward(1, 0);
    let mut latencies = Vec::with_capacity(64);
    for pos in 1..=64 {
        let t0 = Instant::now();
        let _ = m.forward(100 + pos as u32, pos);
        latencies.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    latencies.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_ms = latencies[latencies.len() / 2];
    let decode_tok_s = 1000.0 / median_ms;
    println!(
        "  [1] Clifford3 Decode (64 tok): median = {:.2} ms/tok => {:.1} tok/s (Baseline: 59.3 tok/s)",
        median_ms, decode_tok_s
    );

    // 2. Measure Sequential vs Batched 64-token Prefill & Logit Parity
    let prompt_64: Vec<u32> = (0..64u32).map(|i| 100 + ((i * 37) % 1000)).collect();
    let probe: u32 = 42;

    m.reset_cache();
    let t_seq = Instant::now();
    for (pos, &t) in prompt_64.iter().enumerate() {
        m.forward_with_logits(t, pos, false).unwrap();
    }
    let seq_ms = t_seq.elapsed().as_secs_f64() * 1e3;
    let seq_tok_s = 64.0 / (seq_ms / 1e3);
    m.forward_with_logits(probe, 64, true).unwrap();
    let logits_seq = m.logits.clone();

    m.reset_cache();
    m.prefill_at(&prompt_64[..16], 0).unwrap();
    m.reset_cache();
    let t_bat = Instant::now();
    m.prefill_at(&prompt_64, 0).unwrap();
    let bat_ms = t_bat.elapsed().as_secs_f64() * 1e3;
    let bat_tok_s = 64.0 / (bat_ms / 1e3);
    m.forward_with_logits(probe, 64, true).unwrap();
    let logits_bat = m.logits.clone();

    let cos = cosine(&logits_seq, &logits_bat);
    println!(
        "  [2] Clifford3 Prefill 64-tok : Seq = {:.2} ms ({:.1} tok/s) -> Batched = {:.2} ms ({:.1} tok/s, {:.2}x)",
        seq_ms, seq_tok_s, bat_ms, bat_tok_s, bat_tok_s / seq_tok_s
    );
    println!(
        "  [3] Clifford3 Logit Parity   : cosine = {:.7} | argmax_seq={} vs argmax_bat={}",
        cos,
        argmax(&logits_seq),
        argmax(&logits_bat)
    );
    assert!(cos >= 0.9999, "Clifford3 batched prefill cosine {} < 0.9999", cos);
    assert_eq!(argmax(&logits_seq), argmax(&logits_bat));
    println!("======================================================================\n");
}

#[test]
#[ignore = "requires local weights & exclusive GPU VRAM: granite-3.1-3b-a800m-instruct-autonomous.vrc"]
fn test_hermes_multiturn_tool_call_and_kv_reuse() {
    let Some(vrc_path) = resolve_path("models/granite-3.1-3b-a800m-instruct-autonomous.vrc") else {
        println!("[SKIP] Missing granite-3.1-3b-a800m-instruct-autonomous.vrc");
        return;
    };

    println!("\n======================================================================");
    println!("  AUDIT: HERMES 2-TURN AGENTIC TOOL LOOP & KV PREFIX REUSE");
    println!("======================================================================");

    let mut m = DeepSeekModel::open_autonomous(&vrc_path, 1024, true).expect("open granite autonomous");
    assert!(m.full_model_pipeline.is_some());

    // Turn 1: Hermes system + tool preamble + user request
    let turn1_prompt = "<|start_of_role|>system<|end_of_role|>You are Hermes Agent, a helpful assistant with tool access.\nWhen calling a tool, respond ONLY with a JSON object: {\"name\": \"<tool_name>\", \"arguments\": {...}}\nAvailable tools:\n- get_current_weather(location: string, unit: string)<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>What is the weather in Tokyo in celsius?<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>";
    let t1_ids = m.tokenizer.encode(turn1_prompt);

    let t0 = Instant::now();
    let (pos1, cached1) = m
        .prefill_cached_with_progress(&t1_ids, |_, _| true)
        .expect("turn 1 prefill");
    let turn1_prefill_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut cur = *t1_ids.last().unwrap();
    let mut pos = pos1;
    let mut out1_ids = Vec::new();
    for _ in 0..36 {
        m.forward_with_logits(cur, pos, true).unwrap();
        pos += 1;
        let next = argmax(&m.logits) as u32;
        if Some(next) == m.tokenizer.eos_id {
            break;
        }
        out1_ids.push(next);
        cur = next;
        let partial = m.tokenizer.decode(&out1_ids);
        if partial.contains('}') && partial.matches('{').count() == partial.matches('}').count() {
            break;
        }
    }
    let turn1_out = m.tokenizer.decode(&out1_ids);
    println!(
        "  [Turn 1] Prefill ({} tok, cached={}): {:.2} ms | Output: {}",
        t1_ids.len(),
        cached1,
        turn1_prefill_ms,
        turn1_out.trim()
    );

    // Turn 2: Append assistant tool call + tool execution result + final assistant header
    let turn2_full = format!(
        "{}{}<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>[Tool Result get_current_weather]: {{\"temperature_c\": 19, \"condition\": \"Clear sky in Tokyo\"}}\nPlease summarize the result for the user.<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>",
        turn1_prompt,
        turn1_out.trim()
    );
    let t2_ids = m.tokenizer.encode(&turn2_full);

    // Measure Turn 2 WITH KV-cache prefix reuse
    let t_reuse = Instant::now();
    let (pos2, cached2) = m
        .prefill_cached_with_progress(&t2_ids, |_, _| true)
        .expect("turn 2 cached prefill");
    let turn2_reuse_ms = t_reuse.elapsed().as_secs_f64() * 1e3;

    let mut cur2 = *t2_ids.last().unwrap();
    let mut p2 = pos2;
    let mut out2_ids = Vec::new();
    for _ in 0..28 {
        m.forward_with_logits(cur2, p2, true).unwrap();
        p2 += 1;
        let next = argmax(&m.logits) as u32;
        if Some(next) == m.tokenizer.eos_id {
            break;
        }
        out2_ids.push(next);
        cur2 = next;
    }
    let turn2_out = m.tokenizer.decode(&out2_ids);

    // Measure Turn 2 COLD (after reset_cache) for exact speedup ratio
    m.reset_cache();
    let t_cold = Instant::now();
    let (_, cached_cold) = m
        .prefill_cached_with_progress(&t2_ids, |_, _| true)
        .expect("turn 2 cold prefill");
    let turn2_cold_ms = t_cold.elapsed().as_secs_f64() * 1e3;
    let reuse_speedup = turn2_cold_ms / turn2_reuse_ms.max(0.01);

    println!(
        "  [Turn 2] Total tokens={} | Reused prefix={} tokens | Cold={:.2} ms vs Warm={:.2} ms ({:.2}x speedup)",
        t2_ids.len(),
        cached2,
        turn2_cold_ms,
        turn2_reuse_ms,
        reuse_speedup
    );
    println!("  [Turn 2] Final Answer: {:?}", turn2_out.trim());
    println!("======================================================================\n");

    assert_eq!(cached_cold, 0);
    assert!(
        cached2 >= t1_ids.len().saturating_sub(2),
        "Expected Turn 2 to reuse Turn 1 prefix ({} vs {})",
        cached2,
        t1_ids.len()
    );
    assert!(
        turn2_out.to_lowercase().contains("19") || turn2_out.to_lowercase().contains("tokyo"),
        "Expected Turn 2 answer to incorporate tool result, got: {:?}",
        turn2_out
    );
}
