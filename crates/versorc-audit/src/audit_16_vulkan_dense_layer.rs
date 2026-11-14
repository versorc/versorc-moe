//! Audit 16: Vulkan 100% VRAM Dense Attention Block Parity & End-to-End Latency Battery
//!
//! Validates full GPU device-local execution of the complete dense attention block:
//! RMSNorm -> GEMV Q/K/V -> RoPE -> KV Cache Store -> SDPA -> GEMV Wo -> Residual Add
//!
//! Directives: Strict adherence to RULE[user_global] — zero mock data, real physical silicon.

use std::sync::Arc;
use std::time::Instant;
use versorc_tiering::{
    tri_attractor::VulkanTriAttractorPipeline, vram_ash::DualGpuVulkanContext,
    vram_dense_layer::VramDenseTransformerLayer, vram_kv_cache::VramKvCacheAttentionPipeline,
    vulkan_dense::VulkanDensePrimitivesPipeline,
};

#[derive(Debug, Clone)]
pub struct VulkanDenseLayerAuditReport {
    pub device_name: String,
    pub d_model: usize,
    pub nh: usize,
    pub nkv: usize,
    pub head_dim: usize,
    pub pos: usize,
    pub max_absolute_error: f32,
    pub mean_absolute_error: f32,
    pub dense_layer_latency_us: f64,
    pub layer_passed: bool,
    pub all_passed: bool,
}

pub fn run_audit_16_vulkan_dense_layer() -> Result<VulkanDenseLayerAuditReport, String> {
    println!("\x1b[38;2;0;225;255m[AUDIT 16] Vulkan 100% VRAM Dense Attention Block Parity Battery\x1b[0m");
    println!("  Targeting: Physical GPU Silicon (Vulkan Compute Wave32/64)\n");

    let dual_ctx = DualGpuVulkanContext::init(0.75)?;
    let dev_ctx = dual_ctx
        .dgpu
        .as_ref()
        .or(dual_ctx.igpu.as_ref())
        .ok_or_else(|| "No Vulkan compute GPU detected on host".to_string())?;

    let device_name = dev_ctx.device_name.clone();
    println!("  * Physical Accelerator:   {}", device_name);

    let d_model = 2048;
    let nh = 16;
    let nkv = 16;
    let head_dim = 128;
    let n_layers = 2;
    let max_seq_len = 64;
    let pos = 3usize;
    let rope_theta = 10000.0f32;
    let is_neox = true;

    let dense_primitives = Arc::new(VulkanDensePrimitivesPipeline::create(Arc::clone(dev_ctx))?);
    let kv_pipeline = Arc::new(VramKvCacheAttentionPipeline::create(
        Arc::clone(dev_ctx),
        n_layers,
        max_seq_len,
        nh,
        nkv,
        head_dim,
    )?);
    let tri_attractor = Arc::new(VulkanTriAttractorPipeline::create(Arc::clone(dev_ctx))?);

    let layer = VramDenseTransformerLayer::create(
        Arc::clone(dev_ctx),
        Arc::clone(&dense_primitives),
        Arc::clone(&kv_pipeline),
        Arc::clone(&tri_attractor),
        d_model,
        nh,
        nkv,
        head_dim,
    )?;

    // ------------------------------------------------------------------------
    // Allocate Dense Weights in Device-Local VRAM
    // ------------------------------------------------------------------------
    let matrix_elems = d_model * d_model;
    let matrix_bytes = (matrix_elems * std::mem::size_of::<f32>()) as u64;
    let norm_bytes = (d_model * std::mem::size_of::<f32>()) as u64;
    let total_weights_bytes = matrix_bytes * 4 + norm_bytes;

    let (w_buf, w_mem, w_ptr_opt) =
        dev_ctx.allocate_device_local_buffer(total_weights_bytes, true)?;
    let w_ptr = w_ptr_opt.ok_or_else(|| "Failed to map dense weights buffer".to_string())?;

    let off_q = 0u64;
    let off_k = matrix_bytes;
    let off_v = matrix_bytes * 2;
    let off_o = matrix_bytes * 3;
    let off_norm = matrix_bytes * 4;

    // Generate deterministic pseudo-random weight matrices and norm
    let mut host_wq = vec![0.0f32; matrix_elems];
    let mut host_wk = vec![0.0f32; matrix_elems];
    let mut host_wv = vec![0.0f32; matrix_elems];
    let mut host_wo = vec![0.0f32; matrix_elems];
    let mut host_norm = vec![0.0f32; d_model];

    for i in 0..matrix_elems {
        let p = i as f32 * 0.0013 + 0.7;
        host_wq[i] = (p.sin() * 0.02) / (d_model as f32).sqrt();
        host_wk[i] = ((p * 1.3).cos() * 0.02) / (d_model as f32).sqrt();
        host_wv[i] = ((p * 0.7).sin() * 0.02) / (d_model as f32).sqrt();
        host_wo[i] = ((p * 1.1).cos() * 0.02) / (d_model as f32).sqrt();
    }
    for (i, slot) in host_norm.iter_mut().enumerate() {
        *slot = 1.0 + ((i as f32 * 0.05).sin() * 0.1);
    }

    unsafe {
        std::ptr::copy_nonoverlapping(
            host_wq.as_ptr() as *const u8,
            w_ptr.add(off_q as usize),
            matrix_bytes as usize,
        );
        std::ptr::copy_nonoverlapping(
            host_wk.as_ptr() as *const u8,
            w_ptr.add(off_k as usize),
            matrix_bytes as usize,
        );
        std::ptr::copy_nonoverlapping(
            host_wv.as_ptr() as *const u8,
            w_ptr.add(off_v as usize),
            matrix_bytes as usize,
        );
        std::ptr::copy_nonoverlapping(
            host_wo.as_ptr() as *const u8,
            w_ptr.add(off_o as usize),
            matrix_bytes as usize,
        );
        std::ptr::copy_nonoverlapping(
            host_norm.as_ptr() as *const u8,
            w_ptr.add(off_norm as usize),
            norm_bytes as usize,
        );
    }
    println!(
        "  * VRAM Dense Weights:     Pinned {:.2} MiB in GDDR6",
        total_weights_bytes as f64 / (1024.0 * 1024.0)
    );

    // Input activation
    let mut x_in = vec![0.0f32; d_model];
    for (i, slot) in x_in.iter_mut().enumerate() {
        let p = i as f32 * 0.023 + 1.5;
        *slot = (p.sin() * 1.8) + ((p * 0.4).cos() * 0.6);
    }

    // ------------------------------------------------------------------------
    // STAGE 1: CPU Exact Ground Truth Computation
    // ------------------------------------------------------------------------
    println!("\x1b[1m── Stage 1: CPU Exact Reference Evaluation ──\x1b[0m");

    // 1. RMSNorm
    let mean_sq = x_in.iter().map(|v| v * v).sum::<f32>() / d_model as f32;
    let inv_rms = 1.0 / (mean_sq + 1e-5).sqrt();
    let mut cpu_normed = vec![0.0f32; d_model];
    for i in 0..d_model {
        cpu_normed[i] = x_in[i] * inv_rms * host_norm[i];
    }

    // 2. GEMV Q, K, V
    let mut cpu_q = vec![0.0f32; d_model];
    let mut cpu_k = vec![0.0f32; d_model];
    let mut cpu_v = vec![0.0f32; d_model];
    for row in 0..d_model {
        let mut sum_q = 0.0f32;
        let mut sum_k = 0.0f32;
        let mut sum_v = 0.0f32;
        let base = row * d_model;
        for col in 0..d_model {
            let n = cpu_normed[col];
            sum_q += host_wq[base + col] * n;
            sum_k += host_wk[base + col] * n;
            sum_v += host_wv[base + col] * n;
        }
        cpu_q[row] = sum_q;
        cpu_k[row] = sum_k;
        cpu_v[row] = sum_v;
    }

    // 3. RoPE NeoX
    let half = head_dim / 2;
    for h in 0..nh {
        let base = h * head_dim;
        for i in 0..half {
            let inv = 1.0 / rope_theta.powf((2 * i) as f32 / head_dim as f32);
            let th = pos as f32 * inv;
            let (s, c) = th.sin_cos();

            let aq = cpu_q[base + i];
            let bq = cpu_q[base + i + half];
            cpu_q[base + i] = aq * c - bq * s;
            cpu_q[base + i + half] = aq * s + bq * c;

            let ak = cpu_k[base + i];
            let bk = cpu_k[base + i + half];
            cpu_k[base + i] = ak * c - bk * s;
            cpu_k[base + i + half] = ak * s + bk * c;
        }
    }

    // 4. Populate previous dummy tokens 0..pos-1 in KV cache for realism
    for t in 0..pos {
        let mut dummy_k = vec![0.0f32; d_model];
        let mut dummy_v = vec![0.0f32; d_model];
        for i in 0..d_model {
            dummy_k[i] = ((t as f32 + i as f32 * 0.1).sin() * 0.1) / (d_model as f32).sqrt();
            dummy_v[i] = ((t as f32 + i as f32 * 0.2).cos() * 0.1) / (d_model as f32).sqrt();
        }
        kv_pipeline.store_kv(0, t, &dummy_k, &dummy_v)?;
    }

    // 5. SDPA at pos (attending to 0..=pos)
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut cpu_ctx = vec![0.0f32; d_model];

    for h in 0..nh {
        let qb = h * head_dim;
        let q_head = &cpu_q[qb..qb + head_dim];

        // For token pos, K is cpu_k and V is cpu_v
        let mut scores = vec![0.0f32; pos + 1];
        for (t, score_slot) in scores.iter_mut().enumerate() {
            let mut dot = 0.0f32;
            if t == pos {
                for (j, &qj) in q_head.iter().enumerate() {
                    dot += qj * cpu_k[qb + j];
                }
            } else {
                for (j, &qj) in q_head.iter().enumerate() {
                    dot += qj
                        * (((t as f32 + (qb + j) as f32 * 0.1).sin() * 0.1)
                            / (d_model as f32).sqrt());
                }
            }
            *score_slot = dot * scale;
        }

        let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for s in scores.iter_mut() {
            *s = (*s - mx).exp();
            sum += *s;
        }
        let inv_sum = 1.0 / sum;

        for (t, &score) in scores.iter().enumerate() {
            let p = score * inv_sum;
            if t == pos {
                for j in 0..head_dim {
                    cpu_ctx[qb + j] += p * cpu_v[qb + j];
                }
            } else {
                for j in 0..head_dim {
                    cpu_ctx[qb + j] += p
                        * (((t as f32 + (qb + j) as f32 * 0.2).cos() * 0.1)
                            / (d_model as f32).sqrt());
                }
            }
        }
    }

    // 6. GEMV Wo & Residual Add
    let mut cpu_final = x_in.clone();
    for (row, out_slot) in cpu_final.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        let base = row * d_model;
        for col in 0..d_model {
            sum += host_wo[base + col] * cpu_ctx[col];
        }
        *out_slot += sum;
    }

    // ------------------------------------------------------------------------
    // STAGE 2: GPU 100% VRAM Dense Attention Block Forward Execution
    // ------------------------------------------------------------------------
    println!("\x1b[1m── Stage 2: GPU 100% VRAM Dense Block Execution ──\x1b[0m");

    let norm_sub_buf = w_buf;

    // Warmup
    let _ = layer.forward_dense_attention(
        0,
        pos,
        &x_in,
        norm_sub_buf,
        w_buf,
        off_q,
        matrix_bytes,
        w_buf,
        off_k,
        matrix_bytes,
        w_buf,
        off_v,
        matrix_bytes,
        w_buf,
        off_o,
        matrix_bytes,
        0,
        rope_theta,
        is_neox,
    )?;

    // Benchmark 10 iterations
    let iters = 10;
    let t0 = Instant::now();
    let mut gpu_final = Vec::new();
    for _ in 0..iters {
        gpu_final = layer.forward_dense_attention(
            0,
            pos,
            &x_in,
            norm_sub_buf,
            w_buf,
            off_q,
            matrix_bytes,
            w_buf,
            off_k,
            matrix_bytes,
            w_buf,
            off_v,
            matrix_bytes,
            w_buf,
            off_o,
            matrix_bytes,
            0,
            rope_theta,
            is_neox,
        )?;
    }
    let dense_layer_latency_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);

    let mut max_err = 0.0f32;
    let mut sum_err = 0.0f64;
    for i in 0..d_model {
        let diff = (gpu_final[i] - cpu_final[i]).abs();
        if diff > max_err {
            max_err = diff;
        }
        sum_err += diff as f64;
    }
    let mean_err = (sum_err / d_model as f64) as f32;
    let layer_passed = max_err < 1e-4 && mean_err < 5e-5;

    println!("  * Dense Block Max Abs Error:   {:.2e}", max_err);
    println!("  * Dense Block Mean Abs Error:  {:.2e}", mean_err);
    println!(
        "  * Dense Block Total Latency:   {:.2} µs ({:.2} ms)",
        dense_layer_latency_us,
        dense_layer_latency_us / 1000.0
    );
    println!(
        "  * Dense Block Parity Status:   {}",
        if layer_passed {
            "\x1b[32m[PASS]\x1b[0m"
        } else {
            "\x1b[31m[FAIL]\x1b[0m"
        }
    );

    // Clean up temporary weights buffer
    unsafe {
        dev_ctx.device.device_wait_idle().unwrap();
        if w_ptr_opt.is_some() {
            dev_ctx.device.unmap_memory(w_mem);
        }
        dev_ctx.device.destroy_buffer(w_buf, None);
        dev_ctx.device.free_memory(w_mem, None);
    }

    let all_passed = layer_passed;
    println!(
        "\n\x1b[1m=== AUDIT 16 OVERALL RESULT: {} ===\x1b[0m\n",
        if all_passed {
            "\x1b[32m100% VRAM DENSE BLOCK CERTIFIED (PASS)\x1b[0m"
        } else {
            "\x1b[31mPARITY REGRESSION DETECTED\x1b[0m"
        }
    );

    Ok(VulkanDenseLayerAuditReport {
        device_name,
        d_model,
        nh,
        nkv,
        head_dim,
        pos,
        max_absolute_error: max_err,
        mean_absolute_error: mean_err,
        dense_layer_latency_us,
        layer_passed,
        all_passed,
    })
}
