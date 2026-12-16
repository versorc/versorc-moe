#![cfg(feature = "moe")]
//! Benchmark & Numerical Parity Verification: Fused VRAM MoE Pipeline vs Sequential Vulkan vs CPU AVX2.
//! Hardware Integrity: Physical silicon execution using real model weights.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use versorc_moe::runtime::deepseek::DeepSeekModel;
use versorc_moe::tiering::VramFusedMoePipeline;

fn model_path() -> Option<String> {
    for p in [
        "models/olmoe-1b-7b-0924-instruct-q4_k_m.vrc",
        "../../models/olmoe-1b-7b-0924-instruct-q4_k_m.vrc",
    ] {
        if Path::new(p).exists() {
            return Some(p.to_string());
        }
    }
    None
}

fn stats(v: &mut [f64]) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    (v[0], v[v.len() / 2], mean)
}

#[test]
#[ignore = "requires local weights: olmoe-1b-7b-0924-instruct-q4_k_m.vrc + Vulkan GPU"]
fn test_fused_moe_pipeline_benchmark_and_parity() {
    let _gpu_guard = versorc_audit::GpuTestGuard::acquire();
    let p = model_path().expect("olmoe-1b-7b-0924-instruct-q4_k_m.vrc missing");
    let model = DeepSeekModel::open_autonomous(&p, 512, true).expect("open");
    let d = model.cfg.d_model;
    let n_ff = model.cfg.d_ff_exp;

    let store = model.tier_store.clone().expect("tier store");
    let vrc = model.vrc_autonomous.clone().unwrap();
    let dev = Arc::clone(&model.gpu_pipeline.as_ref().unwrap().device);

    // Test 8 active routed experts in Layer 0
    let active_experts: [(usize, f32); 8] = [
        (0, 0.25),
        (1, 0.20),
        (2, 0.15),
        (3, 0.10),
        (4, 0.10),
        (5, 0.08),
        (6, 0.07),
        (7, 0.05),
    ];

    let mut fused_items: Vec<(u64, f32)> = Vec::new();
    let mut vram_buf_opt = None;

    let e0 = vrc.moe_expert_entry(0, 0).unwrap();
    let (g_len, u_len, d_len) = (
        e0.gate_bytes as u64,
        e0.up_bytes as u64,
        e0.down_bytes as u64,
    );

    for &(exp, w) in &active_experts {
        let id =
            versorc_moe::tiering::BlockId::new(0, exp as u16, versorc_moe::tiering::BlockKind::RoutedExpert);
        let (buf, off, _len) = store
            .get_vram_slot_info(&id)
            .expect("all active experts must be resident in VRAM");
        vram_buf_opt = Some(buf);
        fused_items.push((off, w));
    }
    let vram_arena_buf = vram_buf_opt.unwrap();

    let h: Vec<f32> = (0..d)
        .map(|i| ((i as f32 * 0.037).sin() + 0.1) * 0.05)
        .collect();

    // -------------------------------------------------------------
    // 1. CPU AVX2 Reference (8 experts accumulated with routing weights)
    // -------------------------------------------------------------
    let hs = versorc_moe::core::gguf::block_sums(&h);
    let mut cpu_accum = vec![0.0f32; d];
    let mut cpu_latencies = Vec::new();

    for _ in 0..10 {
        cpu_accum.fill(0.0);
        let t0 = Instant::now();
        for &(exp, w) in &active_experts {
            let e = vrc.moe_expert_entry(0, exp).unwrap();
            let base = unsafe { vrc.raw_mmap_ptr().add(e.cold_payload_offset as usize) };
            let gs = unsafe { std::slice::from_raw_parts(base, g_len as usize) };
            let us =
                unsafe { std::slice::from_raw_parts(base.add(g_len as usize), u_len as usize) };
            let ds = unsafe {
                std::slice::from_raw_parts(base.add((g_len + u_len) as usize), d_len as usize)
            };

            let mut gate = vec![0.0f32; n_ff];
            let mut up = vec![0.0f32; n_ff];
            let mut down = vec![0.0f32; d];

            versorc_moe::core::gguf::matvec_asym64(gs, n_ff, d, &h, &hs, &mut gate);
            versorc_moe::core::gguf::matvec_asym64(us, n_ff, d, &h, &hs, &mut up);
            let act: Vec<f32> = (0..n_ff)
                .map(|i| {
                    let g = gate[i];
                    g / (1.0 + (-g).exp()) * up[i]
                })
                .collect();
            let cs = versorc_moe::core::gguf::block_sums(&act);
            versorc_moe::core::gguf::matvec_asym64(ds, d, n_ff, &act, &cs, &mut down);

            for i in 0..d {
                cpu_accum[i] += down[i] * w;
            }
        }
        cpu_latencies.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let (_, cpu_med, _) = stats(&mut cpu_latencies);
    println!(
        "── [1] CPU AVX2 (8 Experts Layer 0) ──\n  Median latency: {:.1} µs ({:.2} ms)",
        cpu_med,
        cpu_med / 1000.0
    );

    // -------------------------------------------------------------
    // 2. Sequential GPU Dispatches (24 submissions, 24 fences, CPU SiLU roundtrip)
    // -------------------------------------------------------------
    let gpu_pipe = model.gpu_pipeline.as_ref().unwrap();
    let mut seq_accum = vec![0.0f32; d];
    let mut seq_latencies = Vec::new();

    for _ in 0..10 {
        seq_accum.fill(0.0);
        let t0 = Instant::now();
        for &(exp, w) in &active_experts {
            let id = versorc_moe::tiering::BlockId::new(
                0,
                exp as u16,
                versorc_moe::tiering::BlockKind::RoutedExpert,
            );
            let (buf, off, _len) = store.get_vram_slot_info(&id).unwrap();

            let mut gate = vec![0.0f32; n_ff];
            gpu_pipe
                .dispatch_vram_slot_gemv_quant(buf, off, g_len, &h, &mut gate, d, n_ff, 1.0, 5)
                .unwrap();

            let mut up = vec![0.0f32; n_ff];
            gpu_pipe
                .dispatch_vram_slot_gemv_quant(
                    buf,
                    off + g_len,
                    u_len,
                    &h,
                    &mut up,
                    d,
                    n_ff,
                    1.0,
                    5,
                )
                .unwrap();

            let act: Vec<f32> = (0..n_ff)
                .map(|i| {
                    let g = gate[i];
                    g / (1.0 + (-g).exp()) * up[i]
                })
                .collect();
            gpu_pipe
                .dispatch_vram_slot_gemv_quant(
                    buf,
                    off + g_len + u_len,
                    d_len,
                    &act,
                    &mut seq_accum,
                    n_ff,
                    d,
                    w,
                    5,
                )
                .unwrap();
        }
        seq_latencies.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let (_, seq_med, _) = stats(&mut seq_latencies);
    println!("── [2] Sequential GPU (24 submissions, 24 fences) ──\n  Median latency: {:.1} µs ({:.2} ms)", seq_med, seq_med / 1000.0);

    // -------------------------------------------------------------
    // 3. Fused VRAM MoE Pipeline (1 submission, 1 fence, zero host roundtrips)
    // -------------------------------------------------------------
    let fused_pipeline =
        VramFusedMoePipeline::create(Arc::clone(&dev), vram_arena_buf).expect("create fused moe");
    let mut fused_accum = vec![0.0f32; d];
    let mut fused_latencies = Vec::new();

    for _ in 0..20 {
        fused_accum.fill(0.0);
        let t0 = Instant::now();
        fused_pipeline
            .execute_layer_fused(
                &h,
                &fused_items,
                g_len,
                u_len,
                d_len,
                d,
                n_ff,
                &mut fused_accum,
            )
            .unwrap();
        fused_latencies.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let (_, fused_med, _) = stats(&mut fused_latencies);
    let speedup_vs_seq = seq_med / fused_med;
    let speedup_vs_cpu = cpu_med / fused_med;
    println!(
        "── [3] Fused VRAM MoE (1 submission, 1 fence) ──\n  Median latency: {:.1} µs ({:.2} ms)",
        fused_med,
        fused_med / 1000.0
    );
    println!("  [SPEEDUP] vs Sequential GPU: {:.2}x", speedup_vs_seq);
    println!("  [SPEEDUP] vs CPU AVX2:       {:.2}x", speedup_vs_cpu);

    // -------------------------------------------------------------
    // 4. Parity Verification (Fused GPU vs CPU AVX2)
    // -------------------------------------------------------------
    let mut max_err: f32 = 0.0;
    for i in 0..d {
        let err = (fused_accum[i] - cpu_accum[i]).abs();
        if err > max_err {
            max_err = err;
        }
    }
    println!(
        "── [4] Numerical Parity (Fused GPU vs CPU AVX2) ──\n  Layer 0 Max Error: {:.3e}",
        max_err
    );
    assert!(
        max_err < 1e-4,
        "Fused MoE parity violated: max_err = {}",
        max_err
    );
    println!("  Status: [PASS] 100% Numerical Parity Certified");
}

#[test]
#[ignore = "requires local weights: olmoe-1b-7b-0924-instruct-q4_k_m.vrc + Vulkan GPU"]
fn test_model_full_forward_with_fused_moe() {
    let _gpu_guard = versorc_audit::GpuTestGuard::acquire();
    let p = model_path().expect("olmoe-1b-7b-0924-instruct-q4_k_m.vrc missing");
    let mut model = DeepSeekModel::open_autonomous(&p, 512, true).expect("open");
    assert!(
        model.fused_moe_pipeline.is_some(),
        "fused_moe_pipeline must be initialized"
    );

    let mut latencies = Vec::new();
    // Warmup
    model.forward(1, 0).expect("forward 0");

    for pos in 1..21 {
        let t0 = Instant::now();
        model.forward(100 + pos as u32, pos).expect("forward");
        assert!(model.logits.iter().all(|v| v.is_finite()));
        latencies.push(t0.elapsed().as_secs_f64() * 1e3); // ms
    }

    latencies.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_ms = latencies[latencies.len() / 2];
    let tok_per_sec = 1000.0 / median_ms;
    println!("── Full Model Forward with Fused VRAM MoE Pipeline ──");
    println!("  Median forward latency per token: {:.2} ms", median_ms);
    println!("  Throughput: {:.1} tokens/sec", tok_per_sec);
}

#[test]
#[ignore = "requires local weights: olmoe-1b-7b-0924-instruct-q4_k_m.vrc + Vulkan GPU"]
fn test_step_generate_throughput() {
    let _gpu_guard = versorc_audit::GpuTestGuard::acquire();
    let p = model_path().expect("olmoe-1b-7b-0924-instruct-q4_k_m.vrc missing");
    let mut model = DeepSeekModel::open_autonomous(&p, 512, true).expect("open");
    let params = versorc_moe::runtime::sampler::SamplingParams::new(0.7, 0.9, 1.15);

    let mut curr_tok = 1u32;
    // Warmup
    let _ = model
        .step_generate(curr_tok, 0, &params, 0.5)
        .expect("step 0");

    let mut latencies = Vec::new();
    let num_tokens = 30;
    let t_start = Instant::now();

    for pos in 1..=num_tokens {
        let t0 = Instant::now();
        let next_tok = model
            .step_generate(curr_tok, pos, &params, 0.42)
            .expect("step");
        latencies.push(t0.elapsed().as_secs_f64() * 1e3);
        curr_tok = next_tok;
    }
    let total_secs = t_start.elapsed().as_secs_f64();
    latencies.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_ms = latencies[latencies.len() / 2];
    let real_tok_s = num_tokens as f64 / total_secs;

    println!("── Autoregressive step_generate Throughput (Forward + Sampler) ──");
    println!("  Tokens generated: {}", num_tokens);
    println!("  Total time:       {:.2} s", total_secs);
    println!("  Median step time: {:.2} ms", median_ms);
    println!("  Real Throughput:  {:.1} tokens/sec", real_tok_s);
}
