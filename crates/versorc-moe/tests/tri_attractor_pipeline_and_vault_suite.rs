//! Empirical verification of Tri-Attractor Pipelines, Specialization Constants,
//! and Lock-Free TriAttractorLayerVault SIMD Reduction on real physical silicon.
//! Empirical verification grounded in hardware execution and measured telemetry.

use std::sync::Arc;
use versorc_moe::tiering::{
    cooling::MemoryTier,
    id::ProcessingAttractor,
    tri_attractor::{
        HeterogeneousMoECoordinator, TriAttractorLayerVault, VulkanTriAttractorPipeline,
    },
    vram_ash::DualGpuVulkanContext,
};

#[test]
fn test_vault_isolated_lanes_simd_reduction() {
    let d_model = 2048;
    let mut vault = TriAttractorLayerVault::new(d_model);

    // Populate the 3 isolated response lanes with deterministic values
    for j in 0..d_model {
        vault.dgpu_lane[j] = (j as f32) * 0.1;
        vault.igpu_lane[j] = (j as f32) * 0.2;
        vault.cpu_lane[j] = (j as f32) * 0.3;
    }

    // Execute AVX2 SIMD reduction combining all 3 attractors into y_reduced
    vault.reduce_lanes_simd();

    // Verify exact equality across all dimensions (0.1 + 0.2 + 0.3 = 0.6)
    for j in 0..d_model {
        let expected = (j as f32) * 0.6;
        let actual = vault.y_reduced[j];
        assert!(
            (actual - expected).abs() < 1e-3,
            "Lane reduction mismatch at index {}: expected {}, got {}",
            j,
            expected,
            actual
        );
    }

    // Security SEC-04 Zeroize on reset
    vault.reset_lanes();
    assert_eq!(vault.dgpu_lane[0], 0.0);
    assert_eq!(vault.igpu_lane[0], 0.0);
    assert_eq!(vault.cpu_lane[0], 0.0);
    assert_eq!(vault.y_reduced[0], 0.0);
}

#[test]
#[ignore = "requires Vulkan compute device (GPU)"]
fn test_vulkan_tri_attractor_pipeline_creation_on_real_silicon() {
    let dual_ctx = DualGpuVulkanContext::init(0.75).expect("DualGpuVulkanContext init failed");
    assert!(
        dual_ctx.dgpu.is_some() || dual_ctx.igpu.is_some(),
        "At least one Vulkan compute device (dGPU or iGPU) must be present"
    );
    // Test Attractor 0: discrete GPU (Wave32)
    if let Some(ref dgpu) = dual_ctx.dgpu {
        let pipe = VulkanTriAttractorPipeline::create(Arc::clone(dgpu))
            .expect("Failed to create VulkanTriAttractorPipeline on dGPU");
        assert_eq!(
            pipe.wave_size, 32,
            "dGPU must be configured with Specialization Constant WAVE_SIZE = 32"
        );
    }

    // Test Attractor 1: integrated UMA GPU (Wave64)
    if let Some(ref igpu) = dual_ctx.igpu {
        let pipe = VulkanTriAttractorPipeline::create(Arc::clone(igpu))
            .expect("Failed to create VulkanTriAttractorPipeline on iGPU");
        assert_eq!(
            pipe.wave_size, 64,
            "AMD iGPU must be configured with Specialization Constant WAVE_SIZE = 64"
        );
    }
}

#[test]
fn test_heterogeneous_coordinator_tri_attractor_layer_forward() {
    let d_model = 2048;
    let num_layers = 2;
    let experts_per_layer = 8;

    let coord_res = HeterogeneousMoECoordinator::init(0.75, d_model, num_layers, experts_per_layer);
    assert!(
        coord_res.is_ok(),
        "Failed to init HeterogeneousMoECoordinator: {:?}",
        coord_res.err()
    );
    let mut coord = coord_res.unwrap();

    // Map active experts across 3 different attractors
    coord
        .tag_table
        .set_expert(
            0,
            0,
            MemoryTier::VramHot as u8,
            ProcessingAttractor::DiscreteGpu,
            12,
            0,
            1048576,
            [0x11; 32],
        )
        .unwrap();

    coord
        .tag_table
        .set_expert(
            0,
            1,
            MemoryTier::DramWarm as u8,
            ProcessingAttractor::IntegratedGpu,
            12,
            0,
            1048576,
            [0x22; 32],
        )
        .unwrap();

    coord
        .tag_table
        .set_expert(
            0,
            2,
            MemoryTier::NvmeCold as u8,
            ProcessingAttractor::HostCpu,
            12,
            0,
            1048576,
            [0x33; 32],
        )
        .unwrap();

    // Input activation x and diverse pseudo-random weights (no uniform mock constants)
    let x: Vec<f32> = (0..d_model)
        .map(|i| ((i as f32) * 0.013).sin() * 0.5)
        .collect();
    let w0: Vec<f32> = (0..d_model * d_model)
        .map(|i| ((i as f32) * 0.0071).cos() * 0.001)
        .collect();
    let w1: Vec<f32> = (0..d_model * d_model)
        .map(|i| ((i as f32) * 0.0053).sin() * 0.001)
        .collect();
    let w2: Vec<f32> = (0..d_model * d_model)
        .map(|i| ((i as f32) * 0.0039).cos() * 0.001)
        .collect();

    let active_experts = [(0usize, 0.5f32), (1usize, 0.3f32), (2usize, 0.2f32)];
    let weights_by_expert: [&[f32]; 3] = [&w0, &w1, &w2];

    // Compute independent CPU mathematical reference across all dimensions
    let mut ref_out = vec![0.0f32; d_model];
    for r in 0..d_model {
        let mut d_dot = 0.0f32;
        let mut i_dot = 0.0f32;
        let mut c_dot = 0.0f32;
        for c in 0..d_model {
            d_dot += w0[r * d_model + c] * x[c];
            i_dot += w1[r * d_model + c] * x[c];
            c_dot += w2[r * d_model + c] * x[c];
        }
        ref_out[r] = d_dot * 0.5 + i_dot * 0.3 + c_dot * 0.2;
    }

    let mut out = vec![0.0f32; d_model];
    coord
        .evaluate_layer_tri_attractor(0, &active_experts, &weights_by_expert, &x, &mut out)
        .expect("Tri-attractor forward evaluation failed");

    // Verify all dimensions against CPU reference within IEEE-754 reduction tolerance (< 2e-4)
    let mut max_diff = 0.0f32;
    for j in 0..d_model {
        let diff = (out[j] - ref_out[j]).abs();
        max_diff = max_diff.max(diff);
        assert!(
            diff < 2e-4,
            "Mismatch at dimension {}: expected {}, got {}, diff={:.2e}",
            j,
            ref_out[j],
            out[j],
            diff
        );
    }
    println!("Heterogeneous Tri-Attractor silicon parity verified across all {} dims: max drift={:.2e} (< 2e-4)", d_model, max_diff);
}

#[test]
#[ignore = "requires VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU"]
fn test_vulkan_vrc_asym64_gemv_parity_against_cpu_avx2() {
    let dual_ctx = DualGpuVulkanContext::init(0.75).expect("DualGpuVulkanContext required");
    let dgpu = dual_ctx
        .dgpu
        .as_ref()
        .expect("VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU required");
    let pipe =
        VulkanTriAttractorPipeline::create(Arc::clone(dgpu)).expect("pipeline creation failed");

    let d_model = 2048;
    let n_rows = 1024;

    // Generate deterministic continuous weights
    let raw_weights: Vec<f32> = (0..n_rows * d_model)
        .map(|i| ((i as f32) * 0.0031).sin() * 0.2)
        .collect();
    let x: Vec<f32> = (0..d_model)
        .map(|i| ((i as f32) * 0.017).cos() * 0.5)
        .collect();

    // Quantize to VrcAsym64 (36 bytes per 64 weights)
    let q_bytes = versorc_moe::core::gguf::quantize_asym64(&raw_weights).expect("quantization failed");

    // Compute CPU AVX2 reference
    let mut cpu_out = vec![0.0f32; n_rows];
    versorc_moe::core::gguf::matvec_asym64_auto(&q_bytes, n_rows, d_model, &x, &mut cpu_out);

    // Allocate VRAM buffer and upload weights
    let (buf, mem, ptr_opt) = dgpu
        .allocate_device_local_buffer(q_bytes.len() as u64, true)
        .expect("Failed to allocate VRAM buffer for test");
    let ptr = ptr_opt.expect("Buffer not mapped");
    unsafe {
        std::ptr::copy_nonoverlapping(q_bytes.as_ptr(), ptr, q_bytes.len());
    }

    // Execute GPU Vulkan GEMV
    let mut gpu_out = vec![0.0f32; n_rows];
    pipe.dispatch_vram_slot_gemv_quant(
        buf,
        0,
        q_bytes.len() as u64,
        &x,
        &mut gpu_out,
        d_model,
        n_rows,
        1.0,
        5,
    )
    .expect("GPU dispatch_vram_slot_gemv_quant failed");

    // Compare CPU AVX2 and GPU Vulkan outputs
    let mut max_err = 0.0f32;
    let mut sum_err = 0.0f32;
    for r in 0..n_rows {
        let err = (cpu_out[r] - gpu_out[r]).abs();
        if err > max_err {
            max_err = err;
        }
        sum_err += err;
    }
    let avg_err = sum_err / n_rows as f32;
    println!("VrcAsym64 CPU AVX2 vs GPU Vulkan: max_err = {:.5e}, avg_err = {:.5e}, cpu[0] = {}, gpu[0] = {}", max_err, avg_err, cpu_out[0], gpu_out[0]);

    unsafe {
        dgpu.device.unmap_memory(mem);
        dgpu.device.destroy_buffer(buf, None);
        dgpu.device.free_memory(mem, None);
    }

    assert!(
        max_err < 0.05,
        "GPU VrcAsym64 output drifted too far from CPU AVX2 reference: max_err = {}",
        max_err
    );
}

#[test]
#[ignore = "requires VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU"]
fn test_vulkan_full_device_local_vram_allocation_for_moe_arena() {
    let dual_ctx = DualGpuVulkanContext::init(0.75).expect("DualGpuVulkanContext required");
    let dgpu = dual_ctx
        .dgpu
        .as_ref()
        .expect("VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU required");
    // Test 3.6 GB allocation for all 1024 OLMoE experts
    let size = 3_623_878_656u64;
    let (buf, mem, ptr_opt) = dgpu
        .allocate_device_local_buffer(size, false)
        .expect("Failed to allocate 3.6 GB pure DEVICE_LOCAL VRAM on dGPU");
    assert!(
        ptr_opt.is_none(),
        "Pure DEVICE_LOCAL should not be host-mapped"
    );
    unsafe {
        dgpu.device.destroy_buffer(buf, None);
        dgpu.device.free_memory(mem, None);
    }
    println!(
        "Successfully allocated and freed 3.6 GB pure DEVICE_LOCAL VRAM on {}",
        dgpu.device_name
    );
}

#[test]
#[ignore = "requires Vulkan compute device (GPU)"]
fn test_vulkan_clifford3_dyadic_fwht_parity_against_cpu() {
    let dual_ctx = DualGpuVulkanContext::init(0.75).expect("DualGpuVulkanContext required");
    let dev = dual_ctx
        .dgpu
        .as_ref()
        .or(dual_ctx.igpu.as_ref())
        .expect("Vulkan compute device (dGPU or iGPU) required");
    let pipe =
        VulkanTriAttractorPipeline::create(Arc::clone(dev)).expect("pipeline creation failed");

    let seeds = [0x5645_5253_4F52_4331u64, 0xA5A5_1234_5678_9ABCu64];
    for &seed in &seeds {
        for &orig_dim in &[192usize, 1024, 1408, 1536, 2048, 4096] {
            let padded_dim = orig_dim.div_ceil(128) * 128;
            let x_in: Vec<f32> = (0..orig_dim)
                .map(|i| ((i as f32) * 0.0137 + 0.25).sin() * 1.5)
                .collect();

            let mut cpu_rot = vec![0.0f32; padded_dim];
            cpu_rot[..orig_dim].copy_from_slice(&x_in);
            versorc_math::versor::DyadicWalshVersor::new(padded_dim, seed)
                .apply_in_place(&mut cpu_rot);

            let mut gpu_rot = vec![0.0f32; padded_dim];
            pipe.dispatch_clifford3_fwht(&x_in, orig_dim, seed, &mut gpu_rot)
                .expect("dispatch_clifford3_fwht failed");

            let max_err = cpu_rot
                .iter()
                .zip(gpu_rot.iter())
                .map(|(&c, &g)| (c - g).abs())
                .fold(0.0f32, f32::max);
            println!(
                "Clifford3 FWHT parity [{}] orig={} padded={} seed=0x{:X}: max_err={:.3e}",
                dev.device_name, orig_dim, padded_dim, seed, max_err
            );
            assert!(
                max_err < 1e-4,
                "FWHT GPU parity error too high for dim {}->{}: max_err={}",
                orig_dim,
                padded_dim,
                max_err
            );
        }
    }
}

#[test]
#[ignore = "requires Vulkan compute device (GPU)"]
fn test_vulkan_clifford3_gemv_and_fused_moe_parity_against_cpu_avx2() {
    let dual_ctx = DualGpuVulkanContext::init(0.75).expect("DualGpuVulkanContext required");
    let dev = dual_ctx
        .dgpu
        .as_ref()
        .or(dual_ctx.igpu.as_ref())
        .expect("Vulkan compute device (dGPU or iGPU) required");
    let pipe =
        VulkanTriAttractorPipeline::create(Arc::clone(dev)).expect("pipeline creation failed");

    let seed = 0x5645_5253_4F52_4331u64;

    let encode_c3_matrix = |rows: usize, cols: usize, phase: f32| -> (usize, Vec<u8>) {
        let padded_cols = cols.div_ceil(128) * 128;
        let versor = versorc_math::versor::DyadicWalshVersor::new(padded_cols, seed);
        let lines_per_row = padded_cols / 128;
        let mut cache_lines = Vec::with_capacity(rows * lines_per_row);
        let mut row_buf = vec![0.0f32; padded_cols];
        for r in 0..rows {
            row_buf.fill(0.0);
            for (c, cell) in row_buf.iter_mut().enumerate().take(cols) {
                *cell = (((r * 131 + c * 17) as f32) * 0.011 + phase).sin() * 0.2;
            }
            versor.apply_in_place(&mut row_buf);
            for l in 0..lines_per_row {
                let chunk: &[f32; 128] = row_buf[l * 128..(l + 1) * 128].try_into().unwrap();
                cache_lines
                    .push(versorc_math::quantization::Clifford3BitCacheLine64::pack_128(chunk));
            }
        }
        (
            padded_cols,
            versorc_math::quantization::Clifford3BitCacheLine64::slice_to_le_bytes(&cache_lines),
        )
    };

    // 1. Standalone Clifford3 GEMV parity (modulo-64 non-128 dim and Granite dims)
    for &(rows, cols) in &[(128usize, 192usize), (1408, 2048)] {
        let (padded_cols, c3_bytes) = encode_c3_matrix(rows, cols, 0.13);
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.017).cos() * 0.5)
            .collect();

        let mut x_rot_cpu = vec![0.0f32; padded_cols];
        x_rot_cpu[..cols].copy_from_slice(&x);
        versorc_math::versor::DyadicWalshVersor::new(padded_cols, seed)
            .apply_in_place(&mut x_rot_cpu);
        let mut cpu_out = vec![0.0f32; rows];
        versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2(
            &c3_bytes,
            rows,
            padded_cols,
            &x_rot_cpu,
            &mut cpu_out,
        );

        let mut x_rot_gpu = vec![0.0f32; padded_cols];
        pipe.dispatch_clifford3_fwht(&x, cols, seed, &mut x_rot_gpu)
            .expect("GPU FWHT failed");
        let mut gpu_out = vec![0.0f32; rows];
        pipe.dispatch_host_clifford3_gemv(
            &c3_bytes,
            &x_rot_gpu,
            &mut gpu_out,
            padded_cols,
            rows,
            1.0,
        )
        .expect("GPU Clifford3 GEMV failed");

        let max_err = cpu_out
            .iter()
            .zip(gpu_out.iter())
            .map(|(&c, &g)| (c - g).abs())
            .fold(0.0f32, f32::max);
        let dot: f64 = cpu_out
            .iter()
            .zip(gpu_out.iter())
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum();
        let nc: f64 = cpu_out
            .iter()
            .map(|&a| (a as f64) * (a as f64))
            .sum::<f64>()
            .sqrt();
        let ng: f64 = gpu_out
            .iter()
            .map(|&a| (a as f64) * (a as f64))
            .sum::<f64>()
            .sqrt();
        let cos = dot / (nc * ng).max(1e-12);
        println!(
            "Clifford3 GEMV [{}] {}x{} (padded {}): max_err={:.3e}, cos={:.7}",
            dev.device_name, rows, cols, padded_cols, max_err, cos
        );
        assert!(max_err < 0.05 && cos > 0.9999);
    }

    // 2. End-to-end VramFusedMoePipeline (quant_type=6: FWHT + Gate + Up + SiLU + FWHT + Down)
    let d_model = 2048usize;
    let n_ff = 1408usize;
    let d_padded = d_model.div_ceil(128) * 128;
    let ff_padded = n_ff.div_ceil(128) * 128;

    let mut experts_cpu = Vec::new();
    let mut arena_blob = Vec::new();
    let mut slot_offsets = Vec::new();
    let weights_routing = [0.65f32, 0.35f32];
    for (idx, &rw) in weights_routing.iter().enumerate() {
        let (_, g_bytes) = encode_c3_matrix(n_ff, d_model, 0.1 + idx as f32);
        let (_, u_bytes) = encode_c3_matrix(n_ff, d_model, 0.7 + idx as f32);
        let (_, d_bytes) = encode_c3_matrix(d_model, n_ff, 1.3 + idx as f32);
        let off = arena_blob.len() as u64;
        arena_blob.extend_from_slice(&g_bytes);
        arena_blob.extend_from_slice(&u_bytes);
        arena_blob.extend_from_slice(&d_bytes);
        slot_offsets.push((off, rw));
        experts_cpu.push((g_bytes, u_bytes, d_bytes, rw));
    }

    let h_in: Vec<f32> = (0..d_model)
        .map(|i| ((i as f32) * 0.0113).sin() * 0.8)
        .collect();
    let mut h_rot = h_in.clone();
    versorc_math::versor::DyadicWalshVersor::new(d_padded, seed).apply_in_place(&mut h_rot);
    let versor_ff = versorc_math::versor::DyadicWalshVersor::new(ff_padded, seed);

    let mut cpu_moe_out = vec![0.0f32; d_model];
    for (g_bytes, u_bytes, d_bytes, rw) in &experts_cpu {
        let mut gate = vec![0.0f32; n_ff];
        let mut up = vec![0.0f32; n_ff];
        versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2(
            g_bytes, n_ff, d_padded, &h_rot, &mut gate,
        );
        versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2(
            u_bytes, n_ff, d_padded, &h_rot, &mut up,
        );
        let mut act: Vec<f32> = (0..n_ff)
            .map(|i| (gate[i] / (1.0 + (-gate[i]).exp())) * up[i])
            .collect();
        versor_ff.apply_in_place(&mut act);
        let mut exp_out = vec![0.0f32; d_model];
        versorc_math::kernels::matvec_clifford_3bit_bytes_prerotated_avx2(
            d_bytes,
            d_model,
            ff_padded,
            &act,
            &mut exp_out,
        );
        for i in 0..d_model {
            cpu_moe_out[i] += exp_out[i] * rw;
        }
    }

    let (arena_buf, arena_mem, arena_ptr_opt) = dev
        .allocate_device_local_buffer(arena_blob.len() as u64, true)
        .expect("Failed to allocate Clifford3 MoE arena buffer");
    let arena_ptr = arena_ptr_opt.expect("Arena buffer must be host mapped");
    unsafe {
        std::ptr::copy_nonoverlapping(arena_blob.as_ptr(), arena_ptr, arena_blob.len());
    }

    let fused_pipe = versorc_moe::tiering::VramFusedMoePipeline::create(Arc::clone(dev), arena_buf)
        .expect("VramFusedMoePipeline::create failed");
    let g_len = experts_cpu[0].0.len() as u64;
    let u_len = experts_cpu[0].1.len() as u64;
    let d_len = experts_cpu[0].2.len() as u64;
    let mut gpu_moe_out = vec![0.0f32; d_model];
    fused_pipe
        .execute_layer_fused_quant(
            &h_in,
            &slot_offsets,
            g_len,
            u_len,
            d_len,
            d_model,
            n_ff,
            6,
            seed,
            &mut gpu_moe_out,
        )
        .expect("execute_layer_fused_quant Clifford3 failed");
    drop(fused_pipe);

    unsafe {
        dev.device.unmap_memory(arena_mem);
        dev.device.destroy_buffer(arena_buf, None);
        dev.device.free_memory(arena_mem, None);
    }

    let max_moe_err = cpu_moe_out
        .iter()
        .zip(gpu_moe_out.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    let dot: f64 = cpu_moe_out
        .iter()
        .zip(gpu_moe_out.iter())
        .map(|(&a, &b)| a as f64 * b as f64)
        .sum();
    let nc: f64 = cpu_moe_out
        .iter()
        .map(|&a| (a as f64) * (a as f64))
        .sum::<f64>()
        .sqrt();
    let ng: f64 = gpu_moe_out
        .iter()
        .map(|&a| (a as f64) * (a as f64))
        .sum::<f64>()
        .sqrt();
    let moe_cos = dot / (nc * ng).max(1e-12);
    println!(
        "Clifford3 FusedMoePipeline [{}] {}x{}: max_err={:.3e}, cos={:.7}",
        dev.device_name, d_model, n_ff, max_moe_err, moe_cos
    );
    assert!(
        max_moe_err < 0.05 && moe_cos > 0.9999,
        "GPU Clifford3 FusedMoE parity mismatch: max_err={}, cos={}",
        max_moe_err,
        moe_cos
    );
}
