#![cfg(feature = "moe")]
//! Gate 2 — MoE execution on real expert weights from the 45 GB GGUF mmap.
use std::path::Path;
use std::time::Instant;
use versorc_moe::core::gguf::GgufMmapTensorReader;
use versorc_moe::runtime::moe::{madvise_expert_banks, moe_ffn, page_faults, MoeShape};

const GGUF: &str = "../../models/Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf";

fn lcg_x(d: usize) -> Vec<f32> {
    let mut s = 0x0BAD_C0DE_1234_5678u64;
    (0..d)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * 2.0
        })
        .collect()
}

#[test]
#[ignore = "requires local weights: Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf"]
fn gate2_layer0_moe_forward_real_weights() {
    assert!(Path::new(GGUF).exists(), "{} missing", GGUF);
    let reader = GgufMmapTensorReader::open(GGUF).expect("open gguf");
    let shape = MoeShape::from_reader(&reader).expect("MoE shape");
    println!(
        "shape: L={} d_model={} E={} top_k={} d_ff_exp={} shared={}",
        shape.n_layers,
        shape.d_model,
        shape.n_experts,
        shape.top_k,
        shape.d_ff_expert,
        shape.has_shared_expert
    );

    let ranges = madvise_expert_banks(&reader, &shape).expect("madvise");
    println!("MADV_RANDOM applied to {} expert bank ranges", ranges);

    let x = lcg_x(shape.d_model);
    let before = page_faults();
    let t0 = Instant::now();
    let r = moe_ffn(&reader, &shape, 0, &x).expect("moe layer 0");
    let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
    let after = page_faults();
    let d = after.delta(before);

    println!(
        "layer 0: {} experts | {:.1} us | majflt {} | minflt {}",
        r.experts.len(),
        elapsed_us,
        d.majflt,
        d.minflt
    );
    println!(
        "experts: {:?}",
        r.experts
            .iter()
            .map(|(e, w)| (*e, (*w * 1e6).round() / 1e6))
            .collect::<Vec<_>>()
    );

    let wsum: f32 = r.experts.iter().map(|(_, w)| *w).sum();
    assert_eq!(r.experts.len(), shape.top_k, "expert count");
    assert!(
        (wsum - 1.0).abs() < 1e-5,
        "weights must sum to 1, got {}",
        wsum
    );
    assert!(r.out.iter().all(|v| v.is_finite()), "non-finite output");
    let norm: f32 = r.out.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(norm > 1e-3, "output norm {} too small", norm);

    // Second pass: everything hot, should be dramatically faster and fault-free.
    let b2 = page_faults();
    let t1 = Instant::now();
    let r2 = moe_ffn(&reader, &shape, 0, &x).expect("moe layer 0 (warm)");
    let hot_us = t1.elapsed().as_secs_f64() * 1e6;
    let d2 = page_faults().delta(b2);
    println!(
        "layer 0 warm: {:.1} us | majflt {} | minflt {} | identical={}",
        hot_us,
        d2.majflt,
        d2.minflt,
        r.out == r2.out
    );

    let out_dir = Path::new("../../target/moe_gate2");
    std::fs::create_dir_all(out_dir).unwrap();
    let bytes = |v: &[f32]| unsafe {
        std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4).to_vec()
    };
    std::fs::write(out_dir.join("x.f32"), bytes(&x)).unwrap();
    std::fs::write(out_dir.join("out.f32"), bytes(&r.out)).unwrap();
    std::fs::write(
        out_dir.join("experts.txt"),
        r.experts
            .iter()
            .map(|(e, w)| format!("{} {:.9}", e, w))
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .unwrap();
    println!("artifacts: target/moe_gate2/{{x.f32,out.f32,experts.txt}}");
}
