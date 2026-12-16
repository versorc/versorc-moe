//! High-Resolution Stage Profiler for Qwen3-Next 46 GB Token Latency.
#![cfg(feature = "moe")]

use std::path::Path;
use std::time::Instant;
use versorc_moe::runtime::qwen3next::Qwen3NextModel;

const MODEL_PATH: &str = "../../models/Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf";

#[test]
#[ignore = "requires local weights: Huihui-Qwen3-Coder-Next-abliterated.Q4_K_M.gguf"]
fn profile_detailed_breakdown() {
    assert!(Path::new(MODEL_PATH).exists(), "{} missing", MODEL_PATH);

    println!("\n========================================================");
    println!("=== HIGH-RESOLUTION EMPIRICAL STAGE PROFILE: 46 GB MoE ==");
    println!("========================================================");
    let mut model = Qwen3NextModel::open(
        MODEL_PATH,
        512,
        Some(1536 * 1024 * 1024),
        Some(0), // 0 ZRAM -> Direct NVMe demotion (no software LZ4)
    )
    .expect("open model");

    for step in 0..3 {
        let t0 = Instant::now();
        model.forward(100 + step as u32, step).expect("forward");
        let wall = t0.elapsed().as_secs_f64();
        let s = model.stage_telemetry;

        println!("\n--- TOKEN {} (Wall Time: {:.3} s) ---", step, wall);
        println!(
            "  * SSM Recurrence (36 layers):     {:7.2} ms ({:4.1}%)",
            s.ssm_ms,
            s.ssm_ms / (s.total_ms * 0.01)
        );
        println!(
            "  * GQA Attention (12 layers):       {:7.2} ms ({:4.1}%)",
            s.attn_ms,
            s.attn_ms / (s.total_ms * 0.01)
        );
        println!(
            "  * MoE Router (48 layers):          {:7.2} ms ({:4.1}%)",
            s.router_ms,
            s.router_ms / (s.total_ms * 0.01)
        );
        println!(
            "  * Expert Reads (480 experts):      {:7.2} ms ({:4.1}%)",
            s.expert_read_ms,
            s.expert_read_ms / (s.total_ms * 0.01)
        );
        println!(
            "  * Expert Compute (1,440 matvecs):  {:7.2} ms ({:4.1}%)",
            s.expert_compute_ms,
            s.expert_compute_ms / (s.total_ms * 0.01)
        );
        println!(
            "  * Shared Expert (48 layers):       {:7.2} ms ({:4.1}%)",
            s.shexp_ms,
            s.shexp_ms / (s.total_ms * 0.01)
        );
        println!(
            "  * LM Head [2048 -> 151k]:          {:7.2} ms ({:4.1}%)",
            s.lm_head_ms,
            s.lm_head_ms / (s.total_ms * 0.01)
        );
        println!("  * Stage Sum Recorded:              {:7.2} ms", s.total_ms);
    }
}
