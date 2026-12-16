#![cfg(feature = "moe")]
use versorc_moe::runtime::deepseek::DeepSeekModel;
use versorc_moe::runtime::sampler::SamplingParams;

#[test]
#[ignore = "requires local weights: granite-3.1-3b-a800m-instruct-autonomous.vrc"]
fn test_granite_autonomous_coherence() {
    let candidates = [
        "models/granite-3.1-3b-a800m-instruct-autonomous.vrc",
        "../../models/granite-3.1-3b-a800m-instruct-autonomous.vrc",
    ];
    let p = candidates
        .iter()
        .find(|p| std::path::Path::new(p).exists())
        .copied()
        .expect("Granite autonomous container not found in models/");

    let mut m = DeepSeekModel::open_autonomous(p, 512, true).expect("open granite autonomous");
    println!("Granite Model Config:");
    println!("  arch: {}", m.cfg.arch);
    println!("  d_model: {}", m.cfg.d_model);
    println!("  embedding_scale: {}", m.cfg.embedding_scale);
    println!("  residual_scale: {}", m.cfg.residual_scale);
    println!("  attention_scale: {:?}", m.cfg.attention_scale);
    println!("  logit_scale: {}", m.cfg.logit_scale);
    println!("  norm_topk_prob: {}", m.cfg.norm_topk_prob);

    assert_eq!(m.cfg.embedding_scale, 12.0);
    assert_eq!(m.cfg.residual_scale, 0.22);
    assert_eq!(m.cfg.attention_scale, Some(0.015625));
    assert_eq!(m.cfg.logit_scale, 6.0);
    assert!(m.cfg.norm_topk_prob);

    let prompt = "<|start_of_role|>user<|end_of_role|>Hello, what is your name and what were you trained for?<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>";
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
    let params = SamplingParams::new(0.2, 0.9, 1.1);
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

    let decoded = m.tokenizer.decode(&out);
    println!("\n=== GRANITE AUTONOMOUS GENERATION ===");
    println!("Prompt: {}", prompt);
    println!("Response:\n{}", decoded);

    assert!(
        !decoded.trim().is_empty(),
        "Generated text should not be empty"
    );
    // Ensure no corrupted/random unicode garbage
    assert!(
        !decoded.contains("Soft-"),
        "Should not contain previous garbled text pathology"
    );
}

#[test]
#[ignore = "requires local weights: granite-3.1-3b-a800m-instruct-clifford3.vrc"]
fn test_granite_clifford3_coherence() {
    let candidates = [
        "models/granite-3.1-3b-a800m-instruct-clifford3.vrc",
        "../../models/granite-3.1-3b-a800m-instruct-clifford3.vrc",
    ];
    let p = candidates
        .iter()
        .find(|p| std::path::Path::new(p).exists())
        .copied()
        .expect("Granite clifford3 container not found in models/");

    let mut m = DeepSeekModel::open_autonomous(p, 512, true).expect("open granite clifford3");
    let prompt = "<|start_of_role|>user<|end_of_role|>Hello<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>";
    let mut ids = m.tokenizer.encode(prompt);
    if let Some(b) = m.cfg.bos_id {
        if ids.first() != Some(&b) {
            ids.insert(0, b);
        }
    }
    let n = ids.len();
    let res = m.prefill_at(&ids[..n - 1], 0);
    println!("Clifford3 prefill result: {:?}", res);
    assert!(res.is_ok(), "Prefill failed: {:?}", res);

    let mut cur = ids[n - 1];
    let mut out = Vec::new();
    let params = SamplingParams::new(0.2, 0.9, 1.1);
    let mut rng = 0x853c49e6748fea9b_u64;

    for pos in (n - 1)..(n - 1 + 40) {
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

    let decoded = m.tokenizer.decode(&out);
    println!("\n=== GRANITE CLIFFORD3 GENERATION ===");
    println!("Response:\n{}", decoded);
    assert!(
        !decoded.trim().is_empty(),
        "Generated text should not be empty"
    );
}
