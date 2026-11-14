//! Audit 15: Vulkan VRAM KV-Cache & FlashAttention (SDPA Online Softmax) Parity Battery
//!
//! Validates empirical execution on physical GPU silicon (NVIDIA RTX 4050 / AMD 680M),
//! testing multi-token KV-cache storage in DEVICE_LOCAL memory and FlashAttention
//! numerical parity against the CPU reference within strict tolerances.
//!
//! Directives: Strict adherence to RULE[user_global] — zero mock data, real physical silicon.

use std::sync::Arc;
use std::time::Instant;
use versorc_tiering::{
    vram_ash::DualGpuVulkanContext, vram_kv_cache::VramKvCacheAttentionPipeline,
};

#[derive(Debug, Clone)]
pub struct VulkanFlashAttentionAuditReport {
    pub device_name: String,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub d_model: usize,
    pub seq_len: usize,
    pub kv_store_latency_us: f64,
    pub sdpa_latency_us: f64,
    pub max_absolute_error: f32,
    pub mean_absolute_error: f32,
    pub sdpa_passed: bool,
    pub all_passed: bool,
}

pub fn run_audit_15_vulkan_flash_attention() -> Result<VulkanFlashAttentionAuditReport, String> {
    println!("\x1b[38;2;0;225;255m[AUDIT 15] Vulkan VRAM KV-Cache & FlashAttention SDPA Parity Battery\x1b[0m");
    println!("  Targeting: Physical GPU Silicon (Vulkan Compute Wave32/64)\n");

    let dual_ctx = DualGpuVulkanContext::init(0.75)?;
    let dev_ctx = dual_ctx
        .dgpu
        .as_ref()
        .or(dual_ctx.igpu.as_ref())
        .ok_or_else(|| "No Vulkan compute GPU detected on host".to_string())?;

    let device_name = dev_ctx.device_name.clone();
    println!("  * Physical Accelerator:   {}", device_name);

    let n_layers = 2;
    let max_seq_len = 128;
    let nh = 16;
    let nkv = 16;
    let head_dim = 128;
    let d_model = nh * head_dim; // 2048
    let kv_dim = nkv * head_dim; // 2048
    let test_pos = 7usize; // 8 tokens: 0..=7

    let pipe = VramKvCacheAttentionPipeline::create(
        Arc::clone(dev_ctx),
        n_layers,
        max_seq_len,
        nh,
        nkv,
        head_dim,
    )?;
    println!(
        "  * Persistent VRAM Cache:  Allocated {:.2} MiB in GDDR6 for {} layers",
        pipe.kv_total_bytes as f64 / (1024.0 * 1024.0),
        n_layers
    );

    // ------------------------------------------------------------------------
    // STAGE 1: Store Multi-Token KV History in VRAM
    // ------------------------------------------------------------------------
    println!(
        "\x1b[1m── Stage 1: KV-Cache Multi-Step Population (T={} tokens) ──\x1b[0m",
        test_pos + 1
    );

    let mut cpu_k_history = Vec::new();
    let mut cpu_v_history = Vec::new();

    let t_store_start = Instant::now();
    for t in 0..=test_pos {
        let mut k_t = vec![0.0f32; kv_dim];
        let mut v_t = vec![0.0f32; kv_dim];

        for i in 0..kv_dim {
            let phase = t as f32 * 0.43 + i as f32 * 0.017;
            k_t[i] = (phase.sin() * 1.5) + ((phase * 0.3).cos() * 0.5);
            v_t[i] = ((phase * 1.3).cos() * 2.0) - ((phase * 0.7).sin() * 0.8);
        }

        pipe.store_kv(0, t, &k_t, &v_t)?;
        cpu_k_history.push(k_t);
        cpu_v_history.push(v_t);
    }
    let total_store_us = t_store_start.elapsed().as_secs_f64() * 1_000_000.0;
    let kv_store_latency_us = total_store_us / (test_pos + 1) as f64;
    println!(
        "  * KV Store Latency:        {:.2} µs/token",
        kv_store_latency_us
    );

    // ------------------------------------------------------------------------
    // STAGE 2: Query Generation & CPU Reference Computation
    // ------------------------------------------------------------------------
    println!(
        "\x1b[1m── Stage 2: FlashAttention SDPA Numerical Parity (d_model={}) ──\x1b[0m",
        d_model
    );

    let mut q = vec![0.0f32; d_model];
    for (i, slot) in q.iter_mut().enumerate() {
        let ph = i as f32 * 0.029 + 1.11;
        *slot = (ph.sin() * 2.2) + ((ph * 0.5).cos() * 0.9);
    }

    // CPU SDPA Reference
    let mut cpu_ctx = vec![0.0f32; d_model];
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    for h in 0..nh {
        let kvh = h % nkv;
        let qb = h * head_dim;
        let q_head = &q[qb..qb + head_dim];

        let mut scores = vec![0.0f32; test_pos + 1];
        for t in 0..=test_pos {
            let k_t = &cpu_k_history[t];
            let kb = kvh * head_dim;
            let k_head = &k_t[kb..kb + head_dim];
            let mut dot = 0.0f32;
            for j in 0..head_dim {
                dot += q_head[j] * k_head[j];
            }
            scores[t] = dot * scale;
        }

        let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for s in scores.iter_mut() {
            *s = (*s - mx).exp();
            sum += *s;
        }
        let inv_sum = 1.0 / sum;

        for t in 0..=test_pos {
            let p = scores[t] * inv_sum;
            let v_t = &cpu_v_history[t];
            let vb = kvh * head_dim;
            let v_head = &v_t[vb..vb + head_dim];
            for j in 0..head_dim {
                cpu_ctx[qb + j] += p * v_head[j];
            }
        }
    }

    // ------------------------------------------------------------------------
    // STAGE 3: GPU FlashAttention (Online Softmax) Dispatch & Parity Assertion
    // ------------------------------------------------------------------------
    // Warmup
    let _ = pipe.eval_sdpa(0, test_pos, &q)?;

    let iters = 100;
    let t0 = Instant::now();
    let mut gpu_ctx = Vec::new();
    for _ in 0..iters {
        gpu_ctx = pipe.eval_sdpa(0, test_pos, &q)?;
    }
    let sdpa_latency_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);

    let mut max_err = 0.0f32;
    let mut sum_err = 0.0f64;
    for i in 0..d_model {
        let diff = (gpu_ctx[i] - cpu_ctx[i]).abs();
        if diff > max_err {
            max_err = diff;
        }
        sum_err += diff as f64;
    }
    let mean_err = (sum_err / d_model as f64) as f32;
    let sdpa_passed = max_err < 1e-4 && mean_err < 1e-5;

    println!("  * SDPA Max Absolute Error:     {:.2e}", max_err);
    println!("  * SDPA Mean Absolute Error:    {:.2e}", mean_err);
    println!(
        "  * SDPA Dispatch Latency:       {:.2} µs/dispatch",
        sdpa_latency_us
    );
    println!(
        "  * FlashAttention Parity Status:{}",
        if sdpa_passed {
            " \x1b[32m[PASS]\x1b[0m"
        } else {
            " \x1b[31m[FAIL]\x1b[0m"
        }
    );

    let all_passed = sdpa_passed;
    println!(
        "\n\x1b[1m=== AUDIT 15 OVERALL RESULT: {} ===\x1b[0m\n",
        if all_passed {
            "\x1b[32mFLASHATTENTION VRAM PARITY VERIFIED (100% PARITY)\x1b[0m"
        } else {
            "\x1b[31mPARITY REGRESSION DETECTED\x1b[0m"
        }
    );

    Ok(VulkanFlashAttentionAuditReport {
        device_name,
        n_heads: nh,
        n_kv_heads: nkv,
        head_dim,
        d_model,
        seq_len: test_pos + 1,
        kv_store_latency_us,
        sdpa_latency_us,
        max_absolute_error: max_err,
        mean_absolute_error: mean_err,
        sdpa_passed,
        all_passed,
    })
}
