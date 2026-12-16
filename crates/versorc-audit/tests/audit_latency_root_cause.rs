#![cfg(feature = "moe")]
//! Benchmark & Parity Verification: Baseline vs Optimized Vulkan Asym64 GEMV Shader.
//! Hardware Integrity: Physical silicon execution using real GGUF/VRC model weights.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use versorc_moe::runtime::deepseek::DeepSeekModel;
use versorc_moe::tiering::tri_attractor::{
    VulkanTriAttractorPipeline, TRI_ATTRACTOR_GEMV_OPT_SPV, TRI_ATTRACTOR_GEMV_SPV,
};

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
fn test_optimized_asym64_gemv_benchmark_and_parity() {
    let p = model_path().expect("olmoe-1b-7b-0924-instruct-q4_k_m.vrc missing");
    let model = DeepSeekModel::open_autonomous(&p, 512, true).expect("open");
    let d = model.cfg.d_model;
    let n_ff = model.cfg.d_ff_exp;

    let store = model.tier_store.clone().expect("tier store");
    let vrc = model.vrc_autonomous.clone().unwrap();
    let id = versorc_moe::tiering::BlockId::new(0, 0, versorc_moe::tiering::BlockKind::RoutedExpert);
    let (buf, off, _len) = store
        .get_vram_slot_info(&id)
        .expect("expert L0E0 must be VRAM resident");
    let e = vrc.moe_expert_entry(0, 0).unwrap();
    let (g_len, u_len, d_len) = (e.gate_bytes as u64, e.up_bytes as u64, e.down_bytes as u64);

    let dev = Arc::clone(&model.gpu_pipeline.as_ref().unwrap().device);
    let gpu_baseline = Arc::new(
        VulkanTriAttractorPipeline::create_with_spv(Arc::clone(&dev), TRI_ATTRACTOR_GEMV_SPV)
            .expect("baseline pipe"),
    );
    let gpu_opt = Arc::new(
        VulkanTriAttractorPipeline::create_with_spv(Arc::clone(&dev), TRI_ATTRACTOR_GEMV_OPT_SPV)
            .expect("opt pipe"),
    );

    let h: Vec<f32> = (0..d)
        .map(|i| ((i as f32 * 0.037).sin() + 0.1) * 0.05)
        .collect();

    // -------------------------------------------------------------
    // 1. CPU AVX2 Reference
    // -------------------------------------------------------------
    let base = unsafe { vrc.raw_mmap_ptr().add(e.cold_payload_offset as usize) };
    let gs = unsafe { std::slice::from_raw_parts(base, g_len as usize) };
    let us = unsafe { std::slice::from_raw_parts(base.add(g_len as usize), u_len as usize) };
    let ds =
        unsafe { std::slice::from_raw_parts(base.add((g_len + u_len) as usize), d_len as usize) };
    let hs = versorc_moe::core::gguf::block_sums(&h);
    let mut cpu_gate = vec![0.0f32; n_ff];
    let mut cpu_up = vec![0.0f32; n_ff];
    let mut cpu_out = vec![0.0f32; d];

    let t0 = Instant::now();
    versorc_moe::core::gguf::matvec_asym64(gs, n_ff, d, &h, &hs, &mut cpu_gate);
    versorc_moe::core::gguf::matvec_asym64(us, n_ff, d, &h, &hs, &mut cpu_up);
    let cpu_act: Vec<f32> = (0..n_ff)
        .map(|i| {
            let g = cpu_gate[i];
            g / (1.0 + (-g).exp()) * cpu_up[i]
        })
        .collect();
    let cs = versorc_moe::core::gguf::block_sums(&cpu_act);
    versorc_moe::core::gguf::matvec_asym64(ds, d, n_ff, &cpu_act, &cs, &mut cpu_out);
    let cpu_us = t0.elapsed().as_secs_f64() * 1e6;
    println!(
        "── [1] CPU AVX2 Baseline ──\n  Total expert latency: {:.1} µs",
        cpu_us
    );

    // -------------------------------------------------------------
    // 2. Baseline GPU Shader Execution
    // -------------------------------------------------------------
    let mut base_gate = vec![0.0f32; n_ff];
    let mut base_up = vec![0.0f32; n_ff];
    let mut base_out = vec![0.0f32; d];
    let mut b_tg = Vec::new();
    let mut b_tu = Vec::new();
    let mut b_td = Vec::new();

    for _ in 0..50 {
        base_gate.fill(0.0);
        base_up.fill(0.0);
        base_out.fill(0.0);
        let t0 = Instant::now();
        gpu_baseline
            .dispatch_vram_slot_gemv_quant(buf, off, g_len, &h, &mut base_gate, d, n_ff, 1.0, 5)
            .unwrap();
        b_tg.push(t0.elapsed().as_secs_f64() * 1e6);

        let t0 = Instant::now();
        gpu_baseline
            .dispatch_vram_slot_gemv_quant(
                buf,
                off + g_len,
                u_len,
                &h,
                &mut base_up,
                d,
                n_ff,
                1.0,
                5,
            )
            .unwrap();
        b_tu.push(t0.elapsed().as_secs_f64() * 1e6);

        let act: Vec<f32> = (0..n_ff)
            .map(|i| {
                let g = base_gate[i];
                g / (1.0 + (-g).exp()) * base_up[i]
            })
            .collect();
        let t0 = Instant::now();
        gpu_baseline
            .dispatch_vram_slot_gemv_quant(
                buf,
                off + g_len + u_len,
                d_len,
                &act,
                &mut base_out,
                n_ff,
                d,
                1.0,
                5,
            )
            .unwrap();
        b_td.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let bg = stats(&mut b_tg);
    let bu = stats(&mut b_tu);
    let bd = stats(&mut b_td);
    let base_total = bg.1 + bu.1 + bd.1;
    println!("── [2] GPU Baseline (Old Shader) ──\n  gate: {:.1} µs | up: {:.1} µs | down: {:.1} µs | Total: {:.1} µs", bg.1, bu.1, bd.1, base_total);

    // -------------------------------------------------------------
    // 3. Optimized GPU Shader Execution
    // -------------------------------------------------------------
    let mut opt_gate = vec![0.0f32; n_ff];
    let mut opt_up = vec![0.0f32; n_ff];
    let mut opt_out = vec![0.0f32; d];
    let mut o_tg = Vec::new();
    let mut o_tu = Vec::new();
    let mut o_td = Vec::new();

    for _ in 0..50 {
        opt_gate.fill(0.0);
        opt_up.fill(0.0);
        opt_out.fill(0.0);
        let t0 = Instant::now();
        gpu_opt
            .dispatch_vram_slot_gemv_quant(buf, off, g_len, &h, &mut opt_gate, d, n_ff, 1.0, 5)
            .unwrap();
        o_tg.push(t0.elapsed().as_secs_f64() * 1e6);

        let t0 = Instant::now();
        gpu_opt
            .dispatch_vram_slot_gemv_quant(
                buf,
                off + g_len,
                u_len,
                &h,
                &mut opt_up,
                d,
                n_ff,
                1.0,
                5,
            )
            .unwrap();
        o_tu.push(t0.elapsed().as_secs_f64() * 1e6);

        let act: Vec<f32> = (0..n_ff)
            .map(|i| {
                let g = opt_gate[i];
                g / (1.0 + (-g).exp()) * opt_up[i]
            })
            .collect();
        let t0 = Instant::now();
        gpu_opt
            .dispatch_vram_slot_gemv_quant(
                buf,
                off + g_len + u_len,
                d_len,
                &act,
                &mut opt_out,
                n_ff,
                d,
                1.0,
                5,
            )
            .unwrap();
        o_td.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let og = stats(&mut o_tg);
    let ou = stats(&mut o_tu);
    let od = stats(&mut o_td);
    let opt_total = og.1 + ou.1 + od.1;
    let speedup = base_total / opt_total;
    println!("── [3] GPU Optimized Shader ──\n  gate: {:.1} µs | up: {:.1} µs | down: {:.1} µs | Total: {:.1} µs", og.1, ou.1, od.1, opt_total);
    println!(
        "  Speedup vs Baseline: {:.2}x ({:.1} µs vs {:.1} µs)",
        speedup, opt_total, base_total
    );

    // -------------------------------------------------------------
    // 4. Parity Verification
    // -------------------------------------------------------------
    let maxerr = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let err_gate = maxerr(&opt_gate, &cpu_gate);
    let err_up = maxerr(&opt_up, &cpu_up);
    let err_down = maxerr(&opt_out, &cpu_out);
    println!("── [4] Numerical Parity (GPU Opt vs CPU AVX2) ──");
    println!("  Gate max error: {:.3e}", err_gate);
    println!("  Up max error:   {:.3e}", err_up);
    println!("  Down max error: {:.3e}", err_down);

    assert!(err_gate < 1e-4, "Gate parity failed: {}", err_gate);
    assert!(err_up < 1e-4, "Up parity failed: {}", err_up);
    assert!(err_down < 1e-4, "Down parity failed: {}", err_down);
    println!("  Status: [PASS] 100% Numerical Parity Certified");
}

#[test]
#[ignore = "requires local weights: olmoe-1b-7b-0924-instruct-q4_k_m.vrc"]
fn test_forward_stage_breakdown() {
    let p = model_path().expect("olmoe-1b-7b-0924-instruct-q4_k_m.vrc missing");
    let mut model = DeepSeekModel::open_autonomous(&p, 512, true).expect("open");
    let d = model.cfg.d_model;
    let vrc = model.vrc_autonomous.clone().unwrap();
    // Warmup
    let _ = model.forward(1, 0);

    let h = vec![0.1f32; d];
    let hs = versorc_moe::core::gguf::block_sums(&h);
    let mut q = vec![0.0f32; d];
    let mut k = vec![0.0f32; d];
    let mut v = vec![0.0f32; d];
    let mut out = vec![0.0f32; d];

    // Measure Attention components for 1 layer
    let q_bytes = vrc.layer_attn_q(0).unwrap();
    let k_bytes = vrc.layer_attn_k(0).unwrap();
    let v_bytes = vrc.layer_attn_v(0).unwrap();
    let o_bytes = vrc.layer_attn_out(0).unwrap();
    let nh = model.cfg.n_heads;
    let nkv = model.cfg.n_kv_heads;
    let hd = model.cfg.head_dim;

    let t0 = Instant::now();
    for _ in 0..100 {
        versorc_moe::core::gguf::matvec_asym64(q_bytes, nh * hd, d, &h, &hs, &mut q);
        versorc_moe::core::gguf::matvec_asym64(k_bytes, nkv * hd, d, &h, &hs, &mut k);
        versorc_moe::core::gguf::matvec_asym64(v_bytes, nkv * hd, d, &h, &hs, &mut v);
        versorc_moe::core::gguf::matvec_asym64(o_bytes, d, nh * hd, &q, &hs, &mut out);
    }
    let per_layer_attn_gemv_us = t0.elapsed().as_secs_f64() * 1e6 / 100.0;

    // Measure LM Head ($50304 \times 2048$)
    let n_vocab = vrc.header.vocab_size as usize;
    let out_bytes = vrc.output_weight_bytes();
    let mut logits = vec![0.0f32; n_vocab];
    let t0 = Instant::now();
    for _ in 0..20 {
        versorc_moe::core::gguf::matvec_asym64(out_bytes, n_vocab, d, &h, &hs, &mut logits);
    }
    let lm_head_ms = t0.elapsed().as_secs_f64() * 1e3 / 20.0;

    println!("── Stage Latency Breakdown (Per Token, 16 Layers) ──");
    println!(
        "  Dense Attention GEMVs (16 layers): {:.2} ms ({:.1} µs/layer)",
        (per_layer_attn_gemv_us * 16.0) / 1000.0,
        per_layer_attn_gemv_us
    );
    println!(
        "  Fused VRAM MoE (16 layers @ ~780µs): {:.2} ms",
        16.0 * 0.78
    );
    println!(
        "  LM Head Projection (50,304 x 2048):  {:.2} ms",
        lm_head_ms
    );
    let total_est = (per_layer_attn_gemv_us * 16.0) / 1000.0 + 16.0 * 0.78 + lm_head_ms;
    println!("  Total Estimated Kernel Time:         {:.2} ms", total_est);

    // Measure actual VramFullModelPipeline single-submit latency (with and without LM Head)
    let mut t_prefill = Vec::new();
    let mut t_decode = Vec::new();
    for i in 0..30 {
        let t0 = Instant::now();
        model
            .forward_with_logits(100 + i, 1 + i as usize, false)
            .unwrap();
        t_prefill.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    for i in 0..30 {
        let t0 = Instant::now();
        model
            .forward_with_logits(200 + i, 31 + i as usize, true)
            .unwrap();
        t_decode.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let sp = stats(&mut t_prefill);
    let sd = stats(&mut t_decode);
    println!("── Actual Full-Model GPU Graph Latency (RTX 4050) ──");
    println!("  Prefill token (16 layers, no LM Head): min={:.2} ms | med={:.2} ms | mean={:.2} ms ({:.1} tok/s)", sp.0, sp.1, sp.2, 1000.0 / sp.1);
    println!("  Decode token  (16 layers + LM Head):   min={:.2} ms | med={:.2} ms | mean={:.2} ms ({:.1} tok/s)", sd.0, sd.1, sd.2, 1000.0 / sd.1);
    println!(
        "  Implied LM Head FP16 GPU time:         {:.2} ms",
        sd.1 - sp.1
    );
}
