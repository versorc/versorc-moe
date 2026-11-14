//! Audit 14: Vulkan Dense Transformer Primitives (RMSNorm, RoPE, SiLU-Mul)
//!
//! Validates empirical execution on physical GPU silicon (NVIDIA RTX 4050 / AMD 680M)
//! and asserts numerical parity against CPU AVX2/scalar reference within strict tolerances.
//!
//! Directives: Strict adherence to RULE[user_global] — zero mock data, real physical silicon.

use std::sync::Arc;
use std::time::Instant;
use versorc_tiering::{
    vram_ash::DualGpuVulkanContext, vulkan_dense::VulkanDensePrimitivesPipeline,
};

#[derive(Debug, Clone)]
pub struct VulkanDensePrimitivesAuditReport {
    pub device_name: String,
    pub d_model: usize,
    pub rmsnorm_max_error: f32,
    pub rmsnorm_mean_error: f32,
    pub rmsnorm_latency_us: f64,
    pub rmsnorm_passed: bool,

    pub rope_neox_max_error: f32,
    pub rope_neox_mean_error: f32,
    pub rope_neox_latency_us: f64,
    pub rope_neox_passed: bool,

    pub rope_llama_max_error: f32,
    pub rope_llama_mean_error: f32,
    pub rope_llama_passed: bool,

    pub silu_mul_max_error: f32,
    pub silu_mul_mean_error: f32,
    pub silu_mul_latency_us: f64,
    pub silu_mul_passed: bool,

    pub all_passed: bool,
}

fn cpu_silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn run_audit_14_vulkan_dense() -> Result<VulkanDensePrimitivesAuditReport, String> {
    println!("\x1b[38;2;0;225;255m[AUDIT 14] Vulkan Dense Transformer Primitives Parity & Latency Battery\x1b[0m");
    println!("  Targeting: Physical GPU Silicon (Vulkan Compute Wave32/64)\n");

    let dual_ctx = DualGpuVulkanContext::init(0.75)?;
    let dev_ctx = dual_ctx
        .dgpu
        .as_ref()
        .or(dual_ctx.igpu.as_ref())
        .ok_or_else(|| "No Vulkan compute GPU detected on host".to_string())?;

    let device_name = dev_ctx.device_name.clone();
    println!("  * Physical Accelerator:   {}", device_name);

    let pipe = VulkanDensePrimitivesPipeline::create(Arc::clone(dev_ctx))?;
    println!("  * Vulkan Pipelines:       RMSNorm, RoPE, SiLU-Mul operational\n");

    let d_model = 2048; // OLMoE standard dimension
    let eps = 1e-5f32;

    // ------------------------------------------------------------------------
    // STAGE 1: RMSNorm GPU vs CPU Parity
    // ------------------------------------------------------------------------
    println!(
        "\x1b[1m── Stage 1: RMSNorm Numerical Parity (d_model={}) ──\x1b[0m",
        d_model
    );

    // Deterministic pseudo-random input vector
    let mut x = vec![0.0f32; d_model];
    let mut gamma = vec![0.0f32; d_model];
    for i in 0..d_model {
        let v = ((i as f32 * 0.173 + 1.23).sin() * 2.5) + ((i as f32 * 0.05).cos() * 0.7);
        x[i] = v;
        gamma[i] = 0.9 + ((i as f32 * 0.31).sin().abs() * 0.2); // ~[0.9, 1.1]
    }

    // CPU Reference
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / d_model as f32;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    let cpu_rms: Vec<f32> = x
        .iter()
        .zip(gamma.iter())
        .map(|(&v, &g)| v * inv_rms * g)
        .collect();

    // Warmup GPU
    let _ = pipe.eval_rmsnorm_host(&x, &gamma, eps)?;

    // Benchmark GPU latency
    let iters = 100;
    let t0 = Instant::now();
    let mut gpu_rms = Vec::new();
    for _ in 0..iters {
        gpu_rms = pipe.eval_rmsnorm_host(&x, &gamma, eps)?;
    }
    let rmsnorm_latency_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);

    let mut rms_max_err = 0.0f32;
    let mut rms_sum_err = 0.0f64;
    for i in 0..d_model {
        let diff = (gpu_rms[i] - cpu_rms[i]).abs();
        if diff > rms_max_err {
            rms_max_err = diff;
        }
        rms_sum_err += diff as f64;
    }
    let rms_mean_err = (rms_sum_err / d_model as f64) as f32;
    let rmsnorm_passed = rms_max_err < 1e-4 && rms_mean_err < 1e-5;

    println!("  * RMSNorm Max Absolute Error:  {:.2e}", rms_max_err);
    println!("  * RMSNorm Mean Absolute Error: {:.2e}", rms_mean_err);
    println!(
        "  * RMSNorm Dispatch Latency:    {:.2} µs/dispatch",
        rmsnorm_latency_us
    );
    println!(
        "  * RMSNorm Parity Status:       {}",
        if rmsnorm_passed {
            "\x1b[32m[PASS]\x1b[0m"
        } else {
            "\x1b[31m[FAIL]\x1b[0m"
        }
    );

    // ------------------------------------------------------------------------
    // STAGE 2: RoPE GPU vs CPU Parity (NeoX split-half & LLaMA interleaved)
    // ------------------------------------------------------------------------
    println!("\n\x1b[1m── Stage 2: RoPE Numerical Parity (NeoX & LLaMA) ──\x1b[0m");

    let n_heads = 16;
    let head_dim = 128;
    let pos = 42usize;
    let theta_base = 10000.0f32;
    let half = head_dim / 2;

    // Test 2A: NeoX style (OLMoE, Qwen)
    let mut v_neox_cpu = vec![0.0f32; n_heads * head_dim];
    for (i, slot) in v_neox_cpu.iter_mut().enumerate() {
        *slot = ((i as f32 * 0.11 + 0.5).sin() * 1.8) + ((i as f32 * 0.23).cos() * 0.4);
    }
    let v_neox_initial = v_neox_cpu.clone();
    let mut v_neox_gpu = v_neox_initial.clone();

    // CPU NeoX reference
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let inv = 1.0 / theta_base.powf((2 * i) as f32 / head_dim as f32);
            let th = pos as f32 * inv;
            let (s, c) = th.sin_cos();
            let a = v_neox_cpu[base + i];
            let b = v_neox_cpu[base + i + half];
            v_neox_cpu[base + i] = a * c - b * s;
            v_neox_cpu[base + i + half] = a * s + b * c;
        }
    }

    // Benchmark GPU NeoX
    let t0 = Instant::now();
    for _ in 0..iters {
        v_neox_gpu = v_neox_initial.clone();
        pipe.eval_rope_host(&mut v_neox_gpu, pos, n_heads, head_dim, theta_base, true)?;
    }
    let rope_neox_latency_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);

    let mut neox_max_err = 0.0f32;
    let mut neox_sum_err = 0.0f64;
    for i in 0..v_neox_cpu.len() {
        let diff = (v_neox_gpu[i] - v_neox_cpu[i]).abs();
        if diff > neox_max_err {
            neox_max_err = diff;
        }
        neox_sum_err += diff as f64;
    }
    let neox_mean_err = (neox_sum_err / v_neox_cpu.len() as f64) as f32;
    let rope_neox_passed = neox_max_err < 1e-4 && neox_mean_err < 1e-5;

    println!("  * RoPE (NeoX) Max Abs Error:   {:.2e}", neox_max_err);
    println!("  * RoPE (NeoX) Mean Abs Error:  {:.2e}", neox_mean_err);
    println!(
        "  * RoPE (NeoX) Latency:         {:.2} µs/dispatch",
        rope_neox_latency_us
    );
    println!(
        "  * RoPE (NeoX) Status:          {}",
        if rope_neox_passed {
            "\x1b[32m[PASS]\x1b[0m"
        } else {
            "\x1b[31m[FAIL]\x1b[0m"
        }
    );

    // Test 2B: LLaMA interleaved style
    let mut v_llama_cpu = vec![0.0f32; n_heads * head_dim];
    for (i, slot) in v_llama_cpu.iter_mut().enumerate() {
        *slot = ((i as f32 * 0.19 + 0.3).cos() * 1.5) - ((i as f32 * 0.07).sin() * 0.6);
    }
    let mut v_llama_gpu = v_llama_cpu.clone();

    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let inv = 1.0 / theta_base.powf((2 * i) as f32 / head_dim as f32);
            let th = pos as f32 * inv;
            let (s, c) = th.sin_cos();
            let a = v_llama_cpu[base + 2 * i];
            let b = v_llama_cpu[base + 2 * i + 1];
            v_llama_cpu[base + 2 * i] = a * c - b * s;
            v_llama_cpu[base + 2 * i + 1] = a * s + b * c;
        }
    }
    pipe.eval_rope_host(&mut v_llama_gpu, pos, n_heads, head_dim, theta_base, false)?;

    let mut llama_max_err = 0.0f32;
    let mut llama_sum_err = 0.0f64;
    for i in 0..v_llama_cpu.len() {
        let diff = (v_llama_gpu[i] - v_llama_cpu[i]).abs();
        if diff > llama_max_err {
            llama_max_err = diff;
        }
        llama_sum_err += diff as f64;
    }
    let llama_mean_err = (llama_sum_err / v_llama_cpu.len() as f64) as f32;
    let rope_llama_passed = llama_max_err < 1e-4 && llama_mean_err < 1e-5;

    println!("  * RoPE (LLaMA) Max Abs Error:  {:.2e}", llama_max_err);
    println!("  * RoPE (LLaMA) Mean Abs Error: {:.2e}", llama_mean_err);
    println!(
        "  * RoPE (LLaMA) Status:         {}",
        if rope_llama_passed {
            "\x1b[32m[PASS]\x1b[0m"
        } else {
            "\x1b[31m[FAIL]\x1b[0m"
        }
    );

    // ------------------------------------------------------------------------
    // STAGE 3: SiLU-Mul GPU vs CPU Parity
    // ------------------------------------------------------------------------
    println!("\n\x1b[1m── Stage 3: SiLU-Mul SwiGLU Fusion (dim=2048) ──\x1b[0m");

    let num_elem = 2048;
    let mut gate = vec![0.0f32; num_elem];
    let mut up = vec![0.0f32; num_elem];
    let mut cpu_act = vec![0.0f32; num_elem];

    for i in 0..num_elem {
        gate[i] = ((i as f32 * 0.03).sin() * 3.0) - 0.5;
        up[i] = (i as f32 * 0.07).cos() * 2.0;
        cpu_act[i] = cpu_silu(gate[i]) * up[i];
    }

    let mut gpu_act = Vec::new();
    let t0 = Instant::now();
    for _ in 0..iters {
        gpu_act = pipe.eval_silu_mul_host(&gate, &up)?;
    }
    let silu_mul_latency_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);

    let mut silu_max_err = 0.0f32;
    let mut silu_sum_err = 0.0f64;
    for i in 0..num_elem {
        let diff = (gpu_act[i] - cpu_act[i]).abs();
        if diff > silu_max_err {
            silu_max_err = diff;
        }
        silu_sum_err += diff as f64;
    }
    let silu_mean_err = (silu_sum_err / num_elem as f64) as f32;
    let silu_mul_passed = silu_max_err < 1e-4 && silu_mean_err < 1e-5;

    println!("  * SiLU-Mul Max Absolute Error: {:.2e}", silu_max_err);
    println!("  * SiLU-Mul Mean Absolute Error:{:.2e}", silu_mean_err);
    println!(
        "  * SiLU-Mul Dispatch Latency:   {:.2} µs/dispatch",
        silu_mul_latency_us
    );
    println!(
        "  * SiLU-Mul Status:             {}",
        if silu_mul_passed {
            "\x1b[32m[PASS]\x1b[0m"
        } else {
            "\x1b[31m[FAIL]\x1b[0m"
        }
    );

    let all_passed = rmsnorm_passed && rope_neox_passed && rope_llama_passed && silu_mul_passed;
    println!(
        "\n\x1b[1m=== AUDIT 14 OVERALL RESULT: {} ===\x1b[0m\n",
        if all_passed {
            "\x1b[32mALL PRIMITIVES VERIFIED (100% PARITY)\x1b[0m"
        } else {
            "\x1b[31mPARITY REGRESSION DETECTED\x1b[0m"
        }
    );

    Ok(VulkanDensePrimitivesAuditReport {
        device_name,
        d_model,
        rmsnorm_max_error: rms_max_err,
        rmsnorm_mean_error: rms_mean_err,
        rmsnorm_latency_us,
        rmsnorm_passed,
        rope_neox_max_error: neox_max_err,
        rope_neox_mean_error: neox_mean_err,
        rope_neox_latency_us,
        rope_neox_passed,
        rope_llama_max_error: llama_max_err,
        rope_llama_mean_error: llama_mean_err,
        rope_llama_passed,
        silu_mul_max_error: silu_max_err,
        silu_mul_mean_error: silu_mean_err,
        silu_mul_latency_us,
        silu_mul_passed,
        all_passed,
    })
}
