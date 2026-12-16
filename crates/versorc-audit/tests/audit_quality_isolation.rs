#![cfg(feature = "moe")]
//! Isolates quality degradation: fused GPU vs pure CPU, identical real prompt, greedy decoding.
use versorc_moe::runtime::deepseek::DeepSeekModel;

const P: &str = "models/olmoe-1b-7b-0924-instruct-q4_k_m.vrc";

fn path() -> Option<String> {
    for p in [P, "../../models/olmoe-1b-7b-0924-instruct-q4_k_m.vrc"] {
        if std::path::Path::new(p).exists() {
            return Some(p.into());
        }
    }
    None
}

fn run(m: &mut DeepSeekModel, ids: &[u32], n: usize) -> (Vec<Vec<f32>>, Vec<u32>) {
    let mut all = Vec::new();
    let mut pos = 0;
    for &t in ids {
        m.forward(t, pos).unwrap();
        all.push(m.logits.clone());
        pos += 1;
    }
    let mut out = Vec::new();
    for _ in 0..n {
        let nx = m.argmax();
        out.push(nx);
        m.forward(nx, pos).unwrap();
        all.push(m.logits.clone());
        pos += 1;
    }
    (all, out)
}

fn tui_like(p: &str, prompt: &str, params: versorc_moe::runtime::sampler::SamplingParams) -> String {
    let mut m = DeepSeekModel::open_autonomous(p, 512, true).unwrap();
    let mut ids = m.tokenizer.encode(prompt);
    if let Some(b) = m.cfg.bos_id {
        if ids.first() != Some(&b) {
            ids.insert(0, b);
        }
    }
    let n = ids.len();
    m.prefill_at(&ids[..n - 1], 0).unwrap();
    let mut cur = ids[n - 1];
    let mut out = Vec::new();
    let mut rng = 0x853c49e6748fea9b_u64;
    for pos in (n - 1)..(n - 1 + 60) {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((rng >> 33) as f32) / (1u64 << 31) as f32;
        let t = m.step_generate(cur, pos, &params, u).unwrap();
        if Some(t) == m.tokenizer.eos_id {
            break;
        }
        out.push(t);
        cur = t;
    }
    m.tokenizer.decode(&out)
}

#[test]
#[ignore = "requires local weights: olmoe-1b-7b-0924-instruct-q4_k_m.vrc"]
fn sampler_isolation_spanish() {
    use versorc_moe::runtime::sampler::SamplingParams;
    let p = path().expect("olmoe-1b-7b-0924-instruct-q4_k_m.vrc missing");
    let prompt_es = "<|user|>\ncomo se forma una laguna\n<|assistant|>\n";
    let prompt_en = "<|user|>\nHow is a lake formed?\n<|assistant|>\n";
    let prompt_flea = "<|user|>\nWhat is the danger of a flea?\n<|assistant|>\n";

    let t02 = SamplingParams::new(0.2, 0.9, 1.1);
    let t07 = SamplingParams::new(0.7, 0.9, 1.1);

    println!("\n=== ENGLISH: How is a lake formed? (T=0.2) ===");
    println!("{}", tui_like(&p, prompt_en, t02));

    println!("\n=== ENGLISH: What is the danger of a flea? (T=0.2) ===");
    println!("{}", tui_like(&p, prompt_flea, t02));

    println!("\n=== SPANISH: como se forma una laguna (T=0.2) ===");
    println!("{}", tui_like(&p, prompt_es, t02));

    println!("\n=== SPANISH: como se forma una laguna (T=0.7) ===");
    println!("{}", tui_like(&p, prompt_es, t07));
}

#[test]
#[ignore = "requires local weights: olmoe-1b-7b-0924-instruct-q4_k_m.vrc"]
fn quality_gpu_vs_cpu() {
    let p = path().expect("olmoe-1b-7b-0924-instruct-q4_k_m.vrc missing");
    let prompt = "<|user|>\nWhat is the capital of France?\n<|assistant|>\n";
    let mut cpu = DeepSeekModel::open_autonomous(&p, 256, true).unwrap();
    let kv_dim = cpu.cfg.kv_dim();
    cpu.k_cache = vec![vec![0.0f32; 256 * kv_dim]; cpu.cfg.n_layers];
    cpu.v_cache = cpu.k_cache.clone();
    let mut ids = cpu.tokenizer.encode(prompt);
    if let Some(b) = cpu.cfg.bos_id {
        if ids.first() != Some(&b) {
            ids.insert(0, b);
        }
    }
    println!("ids={:?}\nroundtrip={:?}", ids, cpu.tokenizer.decode(&ids));
    cpu.gpu_pipeline = None;
    cpu.fused_moe_pipeline = None;
    cpu.full_model_pipeline = None;
    let (lc, oc) = run(&mut cpu, &ids, 24);
    println!("CPU : {:?}", cpu.tokenizer.decode(&oc));
    drop(cpu);

    let mut gpu = DeepSeekModel::open_autonomous(&p, 256, true).unwrap();
    let (lg, og) = run(&mut gpu, &ids, 24);
    println!("GPU : {:?}", gpu.tokenizer.decode(&og));

    for (i, (a, b)) in lc.iter().zip(&lg).enumerate().take(ids.len() + 4) {
        let e = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        println!("pos {:>2} max|dlogit| = {:.4e}", i, e);
    }
}

#[test]
#[ignore = "requires local weights: olmoe-1b-7b-0924-instruct-q4_k_m.vrc"]
fn multiturn_kv_cache_stability() {
    use versorc_moe::runtime::sampler::SamplingParams;
    let p = path().expect("olmoe-1b-7b-0924-instruct-q4_k_m.vrc missing");
    let mut m = DeepSeekModel::open_autonomous(&p, 4096, true).unwrap();
    let kv_dim = m.cfg.kv_dim();
    if m.full_model_pipeline.is_none() {
        m.k_cache = vec![vec![0.0f32; 4096 * kv_dim]; m.cfg.n_layers];
        m.v_cache = m.k_cache.clone();
    }
    let params = SamplingParams::new(0.2, 0.9, 1.1);

    let prompts = [
        "wich are the best cleaning products to remove oil",
        "like what ?",
        "wich products ?",
    ];

    let mut session_tokens: Vec<u32> = Vec::new();
    let mut kv_cache_pos: usize = 0;

    for (turn_idx, user_msg) in prompts.iter().enumerate() {
        let user_turn_str = format!("<|user|>\n{}\n<|assistant|>\n", user_msg);
        let mut user_turn_tokens = m.tokenizer.encode(&user_turn_str);
        if session_tokens.is_empty() {
            if let Some(bos) = m.tokenizer.bos_id {
                if user_turn_tokens.first() != Some(&bos) {
                    user_turn_tokens.insert(0, bos);
                }
            }
        }
        session_tokens.extend_from_slice(&user_turn_tokens);

        let t_prefill = std::time::Instant::now();
        if session_tokens.len() > 1 && kv_cache_pos < session_tokens.len() - 1 {
            let new_slice = &session_tokens[kv_cache_pos..session_tokens.len() - 1];
            m.prefill_at(new_slice, kv_cache_pos).unwrap();
            kv_cache_pos = session_tokens.len() - 1;
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut curr_tok = *session_tokens.last().unwrap_or(&1);
        let mut generated_text = String::new();
        let mut gen_tokens = 0usize;
        let mut rng_state = 0x853c49e6748fea9b_u64.wrapping_add(session_tokens.len() as u64);

        let t_decode = std::time::Instant::now();
        for _ in 0..128 {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let rng_unit = ((rng_state >> 33) as f32) / (1u64 << 31) as f32;
            let next_tok = m
                .step_generate(curr_tok, kv_cache_pos, &params, rng_unit)
                .unwrap();
            kv_cache_pos += 1;

            let piece = m.tokenizer.decode(&[next_tok]);
            let is_eos = m.tokenizer.eos_id.map(|e| e == next_tok).unwrap_or(false)
                || piece.contains("<|endoftext|>")
                || piece.contains("<|user|>");

            session_tokens.push(next_tok);
            curr_tok = next_tok;

            if is_eos {
                let nl = m.tokenizer.encode("\n");
                session_tokens.extend_from_slice(&nl);
                break;
            }
            gen_tokens += 1;
            if generated_text.is_empty() && piece.trim().is_empty() {
                continue;
            }
            generated_text.push_str(&piece);
        }
        let decode_s = t_decode.elapsed().as_secs_f64();
        let tok_s = gen_tokens as f64 / decode_s.max(1e-6);
        println!(
            "\n=== TURN #{} (kv_cache_pos={}, session_tokens={}, prefill={:.1}ms, decode={:.1} tok/s) ===\nYou: {}\nAgent: {}",
            turn_idx + 1,
            kv_cache_pos,
            session_tokens.len(),
            prefill_ms,
            tok_s,
            user_msg,
            generated_text.trim()
        );
        assert!(generated_text.trim().len() > 20);
    }
}
