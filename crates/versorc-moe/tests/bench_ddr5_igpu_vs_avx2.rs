//! Empirical hardware micro-benchmark comparing:
//!   1. Raw DDR5 read bandwidth on host CPU (1 vs 8 vs 16 threads)
//!   2. Ryzen 7 AVX2+FMA+F16C cold-expert evaluation (Clifford4-DP4A, Clifford3-G64, Asym64)
//!   3. AMD Radeon 680M iGPU UMA Vulkan Compute (Device #0) cold-expert evaluation (Asym64, Clifford3, Clifford4-DP4A)
//!
//! Uses exact OLMoE-1B-7B dimensions (`d=2048, n_ff=1024`) to guide Strata Engine v2 offload selection.

use ash::vk;
use rayon::prelude::*;
use std::sync::Arc;
use std::time::Instant;
use versorc_moe::core::gguf::{block_sums, matvec_asym64, quantize_asym64_refined};
use versorc_math::quantization::{
    matvec_clifford3_g64_bytes_prerotated, matvec_clifford4_dp4a_prepared, Clifford3G64Pair128,
    Clifford4Dp4aPair128, PreparedClifford4Input, CLIFFORD3_G64_PAIR_BYTES,
    CLIFFORD4_DP4A_PAIR_BYTES,
};
use versorc_math::versor::DyadicWalshVersor;
use versorc_moe::tiering::{
    DualGpuVulkanContext, VramFusedMoePipeline, VramHotExpertArena,
};

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[test]
fn bench_ddr5_ryzen_avx2_vs_radeon_igpu_uma() {
    let d = 2048usize;
    let n_ff = 1024usize;
    let _n_experts = 8usize;
    let iters = 15usize;

    println!("\n========================================================================");
    println!("  STRATA v2 EMPIRICAL DDR5 BANDWIDTH & COLD-EXPERT OFFLOAD BENCHMARK");
    println!("  Exact OLMoE-7B Expert Geometry: d={}, n_ff={}, K=1..8", d, n_ff);
    println!("========================================================================");

    // 1. Raw DDR5 read bandwidth across thread counts (256 MiB read-only scan, 64B stride)
    let bw_bytes = 256usize * 1024 * 1024;
    let bw_buf: Vec<u64> = vec![0x1234_5678_9ABC_DEF0u64; bw_bytes / 8];
    for n_threads in [1usize, 4, 8, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build()
            .unwrap();
        let mut times = Vec::with_capacity(7);
        for _ in 0..7 {
            let t0 = Instant::now();
            let sum: u64 = pool.install(|| {
                bw_buf
                    .par_chunks(bw_buf.len() / n_threads.max(1))
                    .map(|ch| {
                        let mut acc0 = 0u64;
                        let mut acc1 = 0u64;
                        let mut acc2 = 0u64;
                        let mut acc3 = 0u64;
                        for w in ch.as_chunks::<4>().0 {
                            acc0 = acc0.wrapping_add(w[0]);
                            acc1 = acc1.wrapping_add(w[1]);
                            acc2 = acc2.wrapping_add(w[2]);
                            acc3 = acc3.wrapping_add(w[3]);
                        }
                        acc0 ^ acc1 ^ acc2 ^ acc3
                    })
                    .reduce(|| 0u64, |a, b| a ^ b)
            });
            std::hint::black_box(sum);
            times.push(t0.elapsed().as_secs_f64());
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let med = times[times.len() / 2];
        println!(
            "  [RAW DDR5 READ | {:2} threads] 256 MiB in {:6.2} ms -> {:5.1} GB/s",
            n_threads,
            med * 1e3,
            (bw_bytes as f64) / med / 1e9
        );
    }
    drop(bw_buf);

    // Prepare realistic quantized experts (32 experts = ~107 MB so they exceed L3 cache 16MB!)
    let pool_exps = 32usize;
    let c4_g_bytes = n_ff * (d / 128) * CLIFFORD4_DP4A_PAIR_BYTES;
    let c4_d_bytes = d * (n_ff / 128) * CLIFFORD4_DP4A_PAIR_BYTES;
    let c4_exp_bytes = c4_g_bytes * 2 + c4_d_bytes;

    let c3g_g_bytes = n_ff * (d / 128) * CLIFFORD3_G64_PAIR_BYTES;
    let c3g_d_bytes = d * (n_ff / 128) * CLIFFORD3_G64_PAIR_BYTES;
    let c3g_exp_bytes = c3g_g_bytes * 2 + c3g_d_bytes;

    let a64_g_bytes = n_ff * (d / 64) * 36;
    let a64_d_bytes = d * (n_ff / 64) * 36;
    let a64_exp_bytes = a64_g_bytes * 2 + a64_d_bytes;

    let mut row_w = vec![0.0f32; d];
    for (i, v) in row_w.iter_mut().enumerate() {
        *v = (((i * 2654435761) & 0xFFFF) as f32 / 65535.0 - 0.5) * 0.2;
    }
    let sample_c4_pair = Clifford4Dp4aPair128::pack_128_refined(row_w[..128].try_into().unwrap())
        .to_le_bytes();
    let sample_c3g_pair = Clifford3G64Pair128::pack_128_refined(row_w[..128].try_into().unwrap())
        .to_le_bytes();
    let sample_a64_row = quantize_asym64_refined(&row_w, 1).unwrap();

    // Fill 32 experts (> 100 MB, strictly DDR5-resident, defeats L3 cache)
    let mut c4_pool = vec![0u8; pool_exps * c4_exp_bytes];
    for chunk in c4_pool.as_chunks_mut::<CLIFFORD4_DP4A_PAIR_BYTES>().0 {
        chunk.copy_from_slice(&sample_c4_pair);
    }
    let mut c3g_pool = vec![0u8; pool_exps * c3g_exp_bytes];
    for chunk in c3g_pool.as_chunks_mut::<CLIFFORD3_G64_PAIR_BYTES>().0 {
        chunk.copy_from_slice(&sample_c3g_pair);
    }
    let mut a64_pool = vec![0u8; pool_exps * a64_exp_bytes];
    for chunk in a64_pool.chunks_exact_mut(sample_a64_row.len()) {
        chunk.copy_from_slice(&sample_a64_row);
    }

    let x_rot: Vec<f32> = (0..d).map(|i| ((i % 97) as f32 - 48.0) * 0.02).collect();
    let versor_ff = DyadicWalshVersor::new(n_ff, 0x5645_5253_4F52_4333);

    let pool8 = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();

    // 2. Ryzen 7 8-thread Cold Expert Benchmarks (strictly cold DDR5 cycling through 32 experts!)
    println!(
        "\n  --- Host CPU (Ryzen 7, 8 physical threads) Cold DDR5 Experts ---\n  Sizes: C4-DP4A={:.2} MB, C3-G64={:.2} MB, Asym64={:.2} MB per expert",
        c4_exp_bytes as f64 / 1e6,
        c3g_exp_bytes as f64 / 1e6,
        a64_exp_bytes as f64 / 1e6
    );

    for &k in &[1usize, 2, 4, 8] {
        // Clifford4-DP4A (4-row AVX2+FMA+F16C)
        let mut ts = Vec::with_capacity(iters);
        for it in 0..iters {
            let base_e = (it * k) % (pool_exps - k);
            let t0 = Instant::now();
            let prep_h = PreparedClifford4Input::from_prerotated(&x_rot);
            let use_inner = k <= 4;
            let outs: Vec<Vec<f32>> = pool8.install(|| {
                (0..k)
                    .into_par_iter()
                    .map(|j| {
                        let e_slice = &c4_pool[(base_e + j) * c4_exp_bytes..(base_e + j + 1) * c4_exp_bytes];
                        let g = &e_slice[0..c4_g_bytes];
                        let u = &e_slice[c4_g_bytes..2 * c4_g_bytes];
                        let dn = &e_slice[2 * c4_g_bytes..c4_exp_bytes];
                        let mut gate = vec![0.0f32; n_ff];
                        let mut up = vec![0.0f32; n_ff];
                        let mut act = vec![0.0f32; n_ff];
                        let mut out = vec![0.0f32; d];
                        if use_inner {
                            versorc_moe::core::vrc::matvec_clifford4_dp4a_prepared_parallel(g, n_ff, &prep_h, &mut gate);
                            versorc_moe::core::vrc::matvec_clifford4_dp4a_prepared_parallel(u, n_ff, &prep_h, &mut up);
                        } else {
                            matvec_clifford4_dp4a_prepared(g, n_ff, &prep_h, &mut gate);
                            matvec_clifford4_dp4a_prepared(u, n_ff, &prep_h, &mut up);
                        }
                        for i in 0..n_ff {
                            act[i] = silu(gate[i]) * up[i];
                        }
                        versor_ff.apply_in_place(&mut act);
                        let prep_a = PreparedClifford4Input::from_prerotated(&act);
                        if use_inner {
                            versorc_moe::core::vrc::matvec_clifford4_dp4a_prepared_parallel(dn, d, &prep_a, &mut out);
                        } else {
                            matvec_clifford4_dp4a_prepared(dn, d, &prep_a, &mut out);
                        }
                        out
                    })
                    .collect()
            });
            std::hint::black_box(outs);
            ts.push(t0.elapsed().as_secs_f64());
        }
        ts.sort_by(|a, b| a.total_cmp(b));
        let med_ms = ts[ts.len() / 2] * 1e3;
        let gbps = ((k * c4_exp_bytes) as f64) / (med_ms * 1e-3) / 1e9;
        println!(
            "  [CPU AVX2+F16C | C4-DP4A | K={}] {:6.2} ms ({:.3} ms/exp) -> {:5.1} GB/s",
            k,
            med_ms,
            med_ms / k as f64,
            gbps
        );

        // Clifford3-G64 (HOBBIT 3.25 bpw)
        let mut ts3 = Vec::with_capacity(iters);
        for it in 0..iters {
            let base_e = (it * k) % (pool_exps - k);
            let t0 = Instant::now();
            let outs: Vec<Vec<f32>> = pool8.install(|| {
                (0..k)
                    .into_par_iter()
                    .map(|j| {
                        let e_slice = &c3g_pool[(base_e + j) * c3g_exp_bytes..(base_e + j + 1) * c3g_exp_bytes];
                        let g = &e_slice[0..c3g_g_bytes];
                        let u = &e_slice[c3g_g_bytes..2 * c3g_g_bytes];
                        let dn = &e_slice[2 * c3g_g_bytes..c3g_exp_bytes];
                        let mut gate = vec![0.0f32; n_ff];
                        let mut up = vec![0.0f32; n_ff];
                        let mut act = vec![0.0f32; n_ff];
                        let mut out = vec![0.0f32; d];
                        if k <= 4 {
                            versorc_moe::core::vrc::matvec_clifford3_g64_parallel(g, n_ff, d, &x_rot, &mut gate);
                            versorc_moe::core::vrc::matvec_clifford3_g64_parallel(u, n_ff, d, &x_rot, &mut up);
                        } else {
                            matvec_clifford3_g64_bytes_prerotated(g, n_ff, d, &x_rot, &mut gate);
                            matvec_clifford3_g64_bytes_prerotated(u, n_ff, d, &x_rot, &mut up);
                        }
                        for i in 0..n_ff {
                            act[i] = silu(gate[i]) * up[i];
                        }
                        versor_ff.apply_in_place(&mut act);
                        if k <= 4 {
                            versorc_moe::core::vrc::matvec_clifford3_g64_parallel(dn, d, n_ff, &act, &mut out);
                        } else {
                            matvec_clifford3_g64_bytes_prerotated(dn, d, n_ff, &act, &mut out);
                        }
                        out
                    })
                    .collect()
            });
            std::hint::black_box(outs);
            ts3.push(t0.elapsed().as_secs_f64());
        }
        ts3.sort_by(|a, b| a.total_cmp(b));
        let med3_ms = ts3[ts3.len() / 2] * 1e3;
        let gbps3 = ((k * c3g_exp_bytes) as f64) / (med3_ms * 1e-3) / 1e9;
        println!(
            "  [CPU           | C3-G64  | K={}] {:6.2} ms ({:.3} ms/exp) -> {:5.1} GB/s",
            k,
            med3_ms,
            med3_ms / k as f64,
            gbps3
        );

        // VrcAsym64
        let mut tsa = Vec::with_capacity(iters);
        for it in 0..iters {
            let base_e = (it * k) % (pool_exps - k);
            let t0 = Instant::now();
            let h_sums = block_sums(&x_rot);
            let outs: Vec<Vec<f32>> = pool8.install(|| {
                (0..k)
                    .into_par_iter()
                    .map(|j| {
                        let e_slice = &a64_pool[(base_e + j) * a64_exp_bytes..(base_e + j + 1) * a64_exp_bytes];
                        let g = &e_slice[0..a64_g_bytes];
                        let u = &e_slice[a64_g_bytes..2 * a64_g_bytes];
                        let dn = &e_slice[2 * a64_g_bytes..a64_exp_bytes];
                        let mut gate = vec![0.0f32; n_ff];
                        let mut up = vec![0.0f32; n_ff];
                        let mut act = vec![0.0f32; n_ff];
                        let mut out = vec![0.0f32; d];
                        matvec_asym64(g, n_ff, d, &x_rot, &h_sums, &mut gate);
                        matvec_asym64(u, n_ff, d, &x_rot, &h_sums, &mut up);
                        for i in 0..n_ff {
                            act[i] = silu(gate[i]) * up[i];
                        }
                        let a_sums = block_sums(&act);
                        matvec_asym64(dn, d, n_ff, &act, &a_sums, &mut out);
                        out
                    })
                    .collect()
            });
            std::hint::black_box(outs);
            tsa.push(t0.elapsed().as_secs_f64());
        }
        tsa.sort_by(|a, b| a.total_cmp(b));
        let meda_ms = tsa[tsa.len() / 2] * 1e3;
        let gbpsa = ((k * a64_exp_bytes) as f64) / (meda_ms * 1e-3) / 1e9;
        println!(
            "  [CPU AVX2      | Asym64  | K={}] {:6.2} ms ({:.3} ms/exp) -> {:5.1} GB/s",
            k,
            meda_ms,
            meda_ms / k as f64,
            gbpsa
        );
    }

    // 3. AMD Radeon 680M iGPU UMA Vulkan Compute Benchmark (Device #0)
    println!("\n  --- Integrated GPU UMA (AMD Radeon 680M / RADV) Cold DDR5 Experts ---");
    match DualGpuVulkanContext::init(0.75) {
        Ok(dual) => {
            if let Some(igpu) = dual.igpu {
                println!(
                    "  iGPU: {} | DP4A={} | ExtHostMem={} | UMA_Local={:.1} MB | Budget={:.1} MB",
                    igpu.device_name,
                    igpu.supports_integer_dot_product,
                    igpu.ext_memory_host.is_some(),
                    igpu.total_device_local_bytes as f64 / 1_048_576.0,
                    igpu.heap_budget_bytes as f64 / 1_048_576.0
                );

                // Allocate 32-expert UMA arena directly in Radeon 680M unified DDR5 memory
                let slot_size = a64_exp_bytes.div_ceil(256) * 256;
                let arena = VramHotExpertArena::new(
                    Arc::clone(&igpu),
                    pool_exps * slot_size,
                    slot_size,
                )
                .expect("iGPU UMA arena");
                for e in 0..pool_exps {
                    arena
                        .write_slot(e, &a64_pool[e * a64_exp_bytes..(e + 1) * a64_exp_bytes])
                        .expect("write iGPU UMA slot");
                }
                let fused = VramFusedMoePipeline::create(Arc::clone(&igpu), arena.buffer)
                    .expect("iGPU VramFusedMoePipeline");
                let mut y_out = vec![0.0f32; d];

                for &k in &[1usize, 2, 4, 8] {
                    let mut ts = Vec::with_capacity(iters);
                    for it in 0..iters {
                        let base_e = (it * k) % (pool_exps - k);
                        let items: Vec<(u64, f32)> = (0..k)
                            .map(|j| (((base_e + j) * slot_size) as u64, 0.125f32))
                            .collect();
                        let t0 = Instant::now();
                        fused
                            .execute_layer_fused_quant(
                                &x_rot,
                                &items,
                                a64_g_bytes as u64,
                                a64_g_bytes as u64,
                                a64_d_bytes as u64,
                                d,
                                n_ff,
                                5,
                                0,
                                &mut y_out,
                            )
                            .expect("iGPU fused Asym64");
                        ts.push(t0.elapsed().as_secs_f64());
                    }
                    ts.sort_by(|a, b| a.total_cmp(b));
                    let med_ms = ts[ts.len() / 2] * 1e3;
                    let gbps = ((k * a64_exp_bytes) as f64) / (med_ms * 1e-3) / 1e9;
                    println!(
                        "  [iGPU UMA RADV | Asym64  | K={}] {:6.2} ms ({:.3} ms/exp) -> {:5.1} GB/s",
                        k,
                        med_ms,
                        med_ms / k as f64,
                        gbps
                    );
                }

                // Also test Clifford4-DP4A GEMV directly on Radeon 680M UMA!
                let c4_spv: &[u8] = include_bytes!("../shaders/clifford4_dp4a_gemv_multirow.spv");
                let c4_words: Vec<u32> = c4_spv
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect();
                let dev = &igpu.device;
                unsafe {
                    let c4_slot = c4_exp_bytes.div_ceil(256) * 256;
                    let c4_arena = VramHotExpertArena::new(
                        Arc::clone(&igpu),
                        pool_exps * c4_slot,
                        c4_slot,
                    )
                    .expect("iGPU C4 arena");
                    for e in 0..pool_exps {
                        c4_arena
                            .write_slot(e, &c4_pool[e * c4_exp_bytes..(e + 1) * c4_exp_bytes])
                            .expect("write C4 UMA slot");
                    }
                    let (x_buf, x_mem, x_ptr) = igpu
                        .allocate_device_local_buffer((d * 4) as u64, true)
                        .expect("x_buf");
                    let (y_buf, y_mem, _) = igpu
                        .allocate_device_local_buffer((d * 4) as u64, true)
                        .expect("y_buf");
                    if let Some(p) = x_ptr {
                        std::ptr::copy_nonoverlapping(x_rot.as_ptr() as *const u8, p, d * 4);
                    }
                    let sb = |b: u32| {
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(b)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .descriptor_count(1)
                            .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    };
                    let bindings = [sb(0), sb(1), sb(2)];
                    let dsl = dev
                        .create_descriptor_set_layout(
                            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                            None,
                        )
                        .unwrap();
                    let pcr = [vk::PushConstantRange::default()
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                        .offset(0)
                        .size(32)];
                    let pl = dev
                        .create_pipeline_layout(
                            &vk::PipelineLayoutCreateInfo::default()
                                .set_layouts(&[dsl])
                                .push_constant_ranges(&pcr),
                            None,
                        )
                        .unwrap();
                    let sm = dev
                        .create_shader_module(
                            &vk::ShaderModuleCreateInfo::default().code(&c4_words),
                            None,
                        )
                        .unwrap();
                    let entry_name = std::ffi::CString::new("main").unwrap();
                    let stage = vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(sm)
                        .name(&entry_name);
                    let pipe = dev
                        .create_compute_pipelines(
                            vk::PipelineCache::null(),
                            &[vk::ComputePipelineCreateInfo::default()
                                .stage(stage)
                                .layout(pl)],
                            None,
                        )
                        .unwrap()[0];
                    dev.destroy_shader_module(sm, None);

                    let pool_sz = [vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(3)];
                    let dpool = dev
                        .create_descriptor_pool(
                            &vk::DescriptorPoolCreateInfo::default()
                                .max_sets(1)
                                .pool_sizes(&pool_sz),
                            None,
                        )
                        .unwrap();
                    let ds = dev
                        .allocate_descriptor_sets(
                            &vk::DescriptorSetAllocateInfo::default()
                                .descriptor_pool(dpool)
                                .set_layouts(&[dsl]),
                        )
                        .unwrap()[0];
                    let infos = [
                        vk::DescriptorBufferInfo::default()
                            .buffer(c4_arena.buffer)
                            .range(vk::WHOLE_SIZE),
                        vk::DescriptorBufferInfo::default()
                            .buffer(x_buf)
                            .range(vk::WHOLE_SIZE),
                        vk::DescriptorBufferInfo::default()
                            .buffer(y_buf)
                            .range(vk::WHOLE_SIZE),
                    ];
                    let writes: Vec<_> = infos
                        .iter()
                        .enumerate()
                        .map(|(i, info)| {
                            vk::WriteDescriptorSet::default()
                                .dst_set(ds)
                                .dst_binding(i as u32)
                                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                .buffer_info(std::slice::from_ref(info))
                        })
                        .collect();
                    dev.update_descriptor_sets(&writes, &[]);

                    let cpool = dev
                        .create_command_pool(
                            &vk::CommandPoolCreateInfo::default()
                                .queue_family_index(igpu.compute_family_index)
                                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                            None,
                        )
                        .unwrap();
                    let cmd = dev
                        .allocate_command_buffers(
                            &vk::CommandBufferAllocateInfo::default()
                                .command_pool(cpool)
                                .level(vk::CommandBufferLevel::PRIMARY)
                                .command_buffer_count(1),
                        )
                        .unwrap()[0];
                    let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();

                    // Time Gate+Up+Down GEMV equivalent (3 dispatches per expert, single submit for K experts!)
                    for &k in &[1usize, 2, 4, 8] {
                        let mut ts = Vec::with_capacity(iters);
                        for it in 0..iters {
                            let base_e = (it * k) % (pool_exps - k);
                            let t0 = Instant::now();
                            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                                .unwrap();
                            dev.begin_command_buffer(
                                cmd,
                                &vk::CommandBufferBeginInfo::default()
                                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                            )
                            .unwrap();
                            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                            dev.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                pl,
                                0,
                                &[ds],
                                &[],
                            );
                            for j in 0..k {
                                let off_u32 = (((base_e + j) * c4_slot) / 4) as u32;
                                // Gate (1024x2048), Up (1024x2048), Down (2048x1024)
                                let dispatches = [
                                    (d as u32, n_ff as u32, off_u32, (n_ff as u32).div_ceil(4)),
                                    (
                                        d as u32,
                                        n_ff as u32,
                                        off_u32 + (c4_g_bytes / 4) as u32,
                                        (n_ff as u32).div_ceil(4),
                                    ),
                                    (
                                        n_ff as u32,
                                        d as u32,
                                        off_u32 + ((c4_g_bytes * 2) / 4) as u32,
                                        (d as u32).div_ceil(4),
                                    ),
                                ];
                                for (cols, rows, w_off, wg) in dispatches {
                                    let pc: [u32; 8] =
                                        [cols, rows, 9, 1.0f32.to_bits(), 0, w_off, 0, 0];
                                    dev.cmd_push_constants(
                                        cmd,
                                        pl,
                                        vk::ShaderStageFlags::COMPUTE,
                                        0,
                                        bytemuck::bytes_of(&pc),
                                    );
                                    dev.cmd_dispatch(cmd, wg, 1, 1);
                                }
                            }
                            dev.end_command_buffer(cmd).unwrap();
                            igpu.submit_and_wait(cmd, fence, 5_000_000_000).unwrap();
                            ts.push(t0.elapsed().as_secs_f64());
                        }
                        ts.sort_by(|a, b| a.total_cmp(b));
                        let med_ms = ts[ts.len() / 2] * 1e3;
                        let gbps = ((k * c4_exp_bytes) as f64) / (med_ms * 1e-3) / 1e9;
                        println!(
                            "  [iGPU UMA RADV | C4-DP4A | K={}] {:6.2} ms ({:.3} ms/exp) -> {:5.1} GB/s",
                            k,
                            med_ms,
                            med_ms / k as f64,
                            gbps
                        );
                    }

                    let _ = dev.device_wait_idle();
                    dev.destroy_fence(fence, None);
                    dev.destroy_command_pool(cpool, None);
                    dev.destroy_descriptor_pool(dpool, None);
                    dev.destroy_pipeline(pipe, None);
                    dev.destroy_pipeline_layout(pl, None);
                    dev.destroy_descriptor_set_layout(dsl, None);
                    dev.unmap_memory(x_mem);
                    dev.destroy_buffer(x_buf, None);
                    dev.free_memory(x_mem, None);
                    dev.unmap_memory(y_mem);
                    dev.destroy_buffer(y_buf, None);
                    dev.free_memory(y_mem, None);
                }
            } else {
                println!("  No integrated GPU detected.");
            }
        }
        Err(e) => println!("  DualGpuVulkanContext failed: {}", e),
    }
    println!("========================================================================\n");
}
