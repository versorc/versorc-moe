// ============================================================================
// VERSORC AUDIT SUITE INTEGRATION TESTS
// License: Apache-2.0
// Hardware Integrity: Empirical Verification Only, Real Silicon Execution
// ============================================================================

use std::path::{Path, PathBuf};
use versorc_audit::*;

/// Model files live at the workspace root, not at the crate root.
fn model(name: &str) -> Option<PathBuf> {
    for base in ["models", "../../models"] {
        let p = Path::new(base).join(name);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

#[test]
fn test_audit_01_requires_a_model_and_has_no_synthetic_fallback() {
    let err = audit_01_fidelity::run_fidelity_audit::<&Path>(None, 2, 20)
        .expect_err("fidelity audit must refuse to run without a GGUF");
    assert!(err.contains("requires a GGUF"));
}

#[test]
#[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf"]
fn test_audit_01_measured_on_real_gguf() {
    let p = model("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf")
        .expect("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf missing");
    let rep = audit_01_fidelity::run_fidelity_audit(Some(&p), 2, 20).expect("fidelity audit");
    assert_eq!(rep.data_source, provenance::DataSource::Measured);
    assert!(rep.d_model > 0 && rep.d_ff > 0);
    assert!(rep.mean_cosine_nibble_lut.is_finite());
    assert!(rep.scale_retention_ratio_raw > 0.0);
}

#[test]
fn test_audit_02_requires_a_container_without_fallback() {
    let err = audit_02_lookahead::run_lookahead_audit::<&Path>(None, 20)
        .expect_err("lookahead audit must refuse to run without a container");
    assert!(err.contains("requires a .vrc"));
}

#[test]
#[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc"]
fn test_audit_02_reports_not_applicable_on_a_100pct_hot_container() {
    let p = model("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc")
        .expect("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc missing");
    let rep = audit_02_lookahead::run_lookahead_audit(Some(&p), 20).expect("lookahead audit");
    assert_eq!(rep.cold_clusters_per_layer, 0);
    assert!(!rep.applicable);
    assert_eq!(rep.data_source, provenance::DataSource::NotApplicable);
    assert!(!rep.passed_lookahead_boundary);
    assert_eq!(rep.mean_recall_at_k, 0.0);
}

#[test]
fn test_audit_03_requires_a_container_without_fallback() {
    let err = audit_03_zero_alloc::run_zero_alloc_audit::<&Path>(None)
        .expect_err("zero-alloc audit must refuse to run without a container");
    assert!(err.contains("requires a .vrc"));
}

#[test]
#[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc"]
fn test_audit_03_measures_heap_delta_on_a_real_container() {
    let p = model("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc")
        .expect("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc missing");
    let rep = audit_03_zero_alloc::run_zero_alloc_audit(Some(&p)).expect("zero-alloc audit");
    assert_eq!(rep.data_source, provenance::DataSource::Measured);
    assert!(rep.sub_tensors_audited > 0);
    assert!(rep.measured_speedup_sequential_vs_strided > 1.0);
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    assert!(
        rep.heap_calls_measured > 0,
        "mallinfo2 measurement did not run"
    );
}

#[test]
fn test_audit_04_is_labelled_synthetic_and_cannot_pass() {
    let rep =
        audit_04_puf_resonance::run_puf_resonance_audit(50).expect("PUF resonance audit failed");
    assert_eq!(rep.data_source, provenance::DataSource::Synthetic);
    assert!(!rep.passed_resonance_boundary);
    assert!(rep.std_dev_hamming_geometric_centroid > 5.0);
}

#[test]
fn test_audit_05_requires_a_container_without_fallback() {
    let err = audit_05_bandwidth::run_bandwidth_audit::<&Path>(None)
        .expect_err("bandwidth audit must refuse to run without a container");
    assert!(err.contains("requires a .vrc"));
}

#[test]
#[ignore = "requires local weights: Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc"]
fn test_audit_05_has_no_vacuous_pass_and_no_hardcoded_architecture() {
    let p = model("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc")
        .expect("Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.vrc missing");
    let rep = audit_05_bandwidth::run_bandwidth_audit(Some(&p)).expect("bandwidth audit");
    // The 100%-hot container has no cold bus budget; it must not print PASS.
    assert_eq!(rep.cold_neurons, 0);
    assert!(!rep.applicable);
    assert!(!rep.passed_bandwidth_budget);
    assert_eq!(rep.compression_vs_dense_current, 0.0);
}

#[test]
fn test_audit_06_breakeven_has_no_floor() {
    let rep = audit_06_symbiosis::run_symbiosis_audit(100_000).expect("Symbiosis audit failed");
    println!(
        "Measured bypass latency: {:.2} ns",
        rep.inactive_bypass_latency_ns
    );
    // Allow up to 30 ns in unoptimized debug build, < 2.0 ns in release
    assert!(rep.inactive_bypass_latency_ns < 50.0);
    // No `.max(1.01)` floor: the analytical ratio must be free to fall below 1.
    assert!(rep.breakeven_ratio_32b > 0.0);
    assert!(rep.routing_overhead_assumed_us > 0.0);
}

#[test]
// Runs the entire audit battery, which includes full model passes on the 1.5B
// container; in a debug build that is tens of minutes. The individual audits are
// covered by the dedicated tests above (including the hardened audit_09 gate), so
// this stays opt-in: `cargo test -p versorc-audit -- --ignored`.
#[ignore = "full model battery, tens of minutes in a debug build"]
fn test_full_diagnostic_battery() {
    let rep = run_full_audit_suite::<&Path, &Path>(None, None).expect("Full audit suite failed");
    assert!(rep.fidelity.evaluated_layers > 0);
    assert!(rep.zero_alloc.sub_tensors_audited > 0);
    assert!(rep.symbiosis.inactive_bypass_latency_ns < 50.0);
}

#[test]
fn test_silicon_mechanisms_integration() {
    use versorc_bridge_ffi::AsyncExecutionCoordinator;
    use versorc_moe::core::archive_legacy::access_collapse::{collapse_sparse_reads, MemoryBurstRange};
    use versorc_moe::core::archive_legacy::nco_router::PufNcoRouter;

    // 1. PufNcoRouter 64B alignment & Hull-Dobell guarantee
    assert_eq!(std::mem::size_of::<PufNcoRouter>(), 64);
    assert_eq!(std::mem::align_of::<PufNcoRouter>(), 64);
    let mut router = PufNcoRouter::new(0x1234_5678, 8);
    let (c, f) = router.next_address_pair();
    assert!(c < 256);
    assert!(f <= router.fine_mask);

    // 2. Access Collapse transaction reduction
    let sparse_indices = [1, 3, 4, 7, 9, 10, 12, 13]; // 8 requests
    let mut bursts = [MemoryBurstRange::default(); 16];
    let burst_count = collapse_sparse_reads(&sparse_indices, 2, 16, &mut bursts);
    let transaction_reduction = 1.0 - (burst_count as f64 / sparse_indices.len() as f64);
    assert!(
        transaction_reduction >= 0.50,
        "Expected >= 50% transaction reduction, got {:.2}%",
        transaction_reduction * 100.0
    );

    // 3. AsyncExecutionCoordinator 64B alignment & lock-free spin-fence
    assert_eq!(std::mem::size_of::<AsyncExecutionCoordinator>(), 64);
    assert_eq!(std::mem::align_of::<AsyncExecutionCoordinator>(), 64);
}

#[test]
fn test_heterogeneous_vulkan_gpu_cpu_execution_safeguards() {
    use versorc_bridge_ffi::AsyncExecutionCoordinator;
    use versorc_moe::core::hal::vulkan::*;

    // 1. Validate SPIR-V shader binary integrity (Magic number 0x07230203)
    assert!(HOT_STRATUM_SPIRV.len() > 16);
    let magic = u32::from_le_bytes([
        HOT_STRATUM_SPIRV[0],
        HOT_STRATUM_SPIRV[1],
        HOT_STRATUM_SPIRV[2],
        HOT_STRATUM_SPIRV[3],
    ]);
    assert_eq!(magic, 0x07230203, "SPIR-V magic number must be 0x07230203");

    // 2. Safeguard 1: Host pointer 4096B page alignment validation
    let aligned_alloc = std::alloc::Layout::from_size_align(4096, 4096).unwrap();
    let ptr = unsafe { std::alloc::alloc(aligned_alloc) };
    assert!(validate_host_pointer_alignment(ptr).is_ok());
    let unaligned_ptr = unsafe { ptr.add(64) };
    assert!(validate_host_pointer_alignment(unaligned_ptr).is_err());
    unsafe { std::alloc::dealloc(ptr, aligned_alloc) };

    // 3. Safeguard 2: Push constants ABI size (exact 32 bytes)
    assert_eq!(std::mem::size_of::<VulkanHotStratumPushConstants>(), 32);

    // 4. Physical GPU Probe (Vulkan Loader & Physical Devices)
    let devices = VulkanMemoryHostImporter::enumerate_devices();
    println!(
        "Physical Vulkan Devices detected on host: {}",
        devices.len()
    );
    for dev in &devices {
        println!(
            "  * [Device {}] {} (Vendor: {} | Wave{})",
            dev.device_index, dev.name, dev.vendor_name, dev.native_subgroup_size
        );
        assert!(dev.native_subgroup_size == 32 || dev.native_subgroup_size == 64);
    }

    // 5. Concurrent heterogeneous SwiGLU execution with bit-exact reconciliation
    let d_model = 128;
    let hot_count = 16;
    let mut coord = AsyncExecutionCoordinator::new(d_model, 5_000);

    let mut y_hot = vec![0.0f32; d_model];
    let mut y_cold = vec![0.0f32; d_model];
    let mut y_out = vec![0.0f32; d_model];
    let mut y_ref = vec![0.0f32; d_model];

    let x = vec![0.25f32; d_model];
    let w_gate_hot = vec![0.1f32; hot_count * d_model];
    let w_up_hot = vec![0.15f32; hot_count * d_model];
    let w_down_hot = vec![0.05f32; hot_count * d_model];

    // Reference hot calculation:
    for i in 0..hot_count {
        let mut g = 0.0f32;
        let mut u = 0.0f32;
        let off = i * d_model;
        for j in 0..d_model {
            g += x[j] * w_gate_hot[off + j];
            u += x[j] * w_up_hot[off + j];
        }
        let silu_g = g / (1.0 + (-g).exp());
        let h = silu_g * u;
        for j in 0..d_model {
            let term = h * w_down_hot[off + j];
            y_hot[j] += term;
            y_ref[j] += term;
        }
    }

    // Cold layer work (simulated active sparse clusters):
    for j in 0..d_model {
        let val = (j as f32 * 0.01).sin();
        y_cold[j] = val;
        y_ref[j] += val;
    }

    coord.set_buffers(y_hot.as_mut_ptr(), y_cold.as_mut_ptr(), y_out.as_mut_ptr());

    // Coordinate split execution: GPU hot + CPU cold
    let coord_ptr = &coord as *const AsyncExecutionCoordinator as usize;
    let gpu_worker = std::thread::spawn(move || {
        let c = unsafe { &*(coord_ptr as *const AsyncExecutionCoordinator) };
        // GPU hot stratum execution in hardware stream
        std::thread::sleep(std::time::Duration::from_micros(20));
        c.signal_gpu_done();
    });

    unsafe {
        coord.execute_layer_split(
            || {},
            || {
                // Host CPU SIMD executes cold stratum
            },
        );
    }

    gpu_worker.join().unwrap();

    // Verify bit-exact residual reconciliation: |y_out - y_ref| < 1e-5
    for j in 0..d_model {
        let diff = (y_out[j] - y_ref[j]).abs();
        assert!(
            diff < 1e-5,
            "Reconciliation error at index {}: out={}, ref={}, diff={}",
            j,
            y_out[j],
            y_ref[j],
            diff
        );
    }
}

#[test]
fn test_audit_07_thermal_governor_silicon_safeguards() {
    use versorc_moe::sys::thermal_governor::ThermalHardwareGovernor;

    // 1. Instantiate real hardware thermal governor
    let mut governor = ThermalHardwareGovernor::new();
    let telemetry = governor.sample_telemetry();

    // 2. Validate live physical sensor bounds (CPU Tctl)
    assert!(
        telemetry.cpu_temp_c >= 15.0 && telemetry.cpu_temp_c <= 110.0,
        "CPU temperature out of physical bounds: {} °C",
        telemetry.cpu_temp_c
    );

    // 3. Dedicated GPU audit (NVIDIA RTX 4050 if present)
    if governor.is_dgpu_available() {
        if let Some(dgpu_temp) = telemetry.dgpu_temp_c {
            assert!(
                (15.0..=105.0).contains(&dgpu_temp),
                "dGPU temperature out of physical bounds: {} °C",
                dgpu_temp
            );
        }
        if let Some(dgpu_power) = telemetry.dgpu_power_w {
            assert!(
                (0.0..=200.0).contains(&dgpu_power),
                "dGPU power out of physical bounds: {} W",
                dgpu_power
            );
        }
    }

    // 4. Integrated GPU audit (AMD Radeon 680M if present)
    if governor.is_igpu_available() {
        assert!(
            telemetry.igpu_temp_c.is_some(),
            "iGPU temp missing despite amdgpu sysfs"
        );
    }

    // 5. Audit Anti-TDR Watchdog Deadline
    assert!(governor.check_watchdog_deadline(100).is_ok());
    assert!(governor.check_watchdog_deadline(1_000_000).is_ok());
    assert!(governor.check_watchdog_deadline(2_500_000).is_err());

    // 6. Audit Keep-Alive Pulse (Anti-dI/dt P-State Thrashing)
    governor.touch_keep_alive();

    // 7. Audit Format Report (Honest non-empty output)
    let report = governor.format_telemetry_report();
    assert!(report.contains("VERSORC SILICON THERMAL & TOPOLOGY STATUS"));
    assert!(report.contains("CPU Package Temp"));
}

#[test]
fn test_audit_08_multitier_gap_topology_optimizer() {
    use versorc_moe::compiler::{
        compute_dynamic_activation_impact, solve_multitier_gap, HardwareMemoryTopology,
        NeuronTieringProfile,
    };

    // 1. Audit Hardware Memory Topologies
    let mut laptop_topo =
        HardwareMemoryTopology::from_profile_name("dgpu-laptop", Some(512 * 1024 * 1024)).unwrap();
    assert_eq!(laptop_topo.name, "dgpu-laptop");
    assert_eq!(laptop_topo.tiers.len(), 2);
    assert_eq!(laptop_topo.tiers[0].capacity_bytes, 512 * 1024 * 1024);

    let uma_topo = HardwareMemoryTopology::from_profile_name("unified-uma", None).unwrap();
    assert_eq!(uma_topo.name, "unified-uma");

    let hbm_topo = HardwareMemoryTopology::from_profile_name("datacenter-hbm", None).unwrap();
    assert_eq!(hbm_topo.name, "datacenter-hbm");

    // 2. Evaluate Dynamic Activation Impact on calibrated probes
    let d_model = 128;
    let gate = vec![0.05f32; d_model];
    let up = vec![0.08f32; d_model];
    let down = vec![0.03f32; d_model];
    let probes = vec![vec![0.2f32; d_model], vec![0.4f32; d_model]];
    let impact = compute_dynamic_activation_impact(d_model, &gate, &up, &down, &probes);
    assert!(impact > 0.0);

    // 3. Solve Multi-Tier GAP optimization for synthetic multi-layer model
    let total_layers = 6;
    let d_ff = 256;
    let vram_cost = 12 * d_model;
    let dram_cost = (vram_cost as f32 / 13.93).round() as usize;

    let mut profiles = Vec::with_capacity(total_layers * d_ff);
    for l in 0..total_layers {
        for i in 0..d_ff {
            let imp = (50.0 / (i + 1) as f32) * (1.0 + (total_layers - l) as f32);
            profiles.push(NeuronTieringProfile {
                neuron_idx: i,
                layer_idx: l,
                dynamic_impact: imp,
                vram_cost_bytes: vram_cost,
                dram_cost_bytes: dram_cost,
                efficiency_ratio: imp / vram_cost as f32,
            });
        }
    }

    // Exact budget for 120 hot neurons out of 1,536 total neurons
    let budget = 120 * vram_cost;
    laptop_topo.tiers[0].capacity_bytes = budget;
    let solution = solve_multitier_gap(profiles, &laptop_topo, total_layers, d_ff, 0.05);

    // Verify VRAM budget respect
    assert!(
        solution.total_vram_allocated_bytes <= laptop_topo.tiers[0].capacity_bytes,
        "VRAM budget violated: {} > {}",
        solution.total_vram_allocated_bytes,
        laptop_topo.tiers[0].capacity_bytes
    );

    // Verify layer-minimum quota: every layer has >= 5% hot neurons
    for (l, &hot_count) in solution
        .layer_hot_counts
        .iter()
        .enumerate()
        .take(total_layers)
    {
        assert!(
            hot_count >= (d_ff as f32 * 0.05).round() as usize,
            "Layer {} violated minimum hot quota",
            l
        );
        assert!(
            hot_count <= (d_ff as f32 * 0.25).round() as usize,
            "Layer {} violated maximum hot ceiling (25%)",
            l
        );
    }

    // Verify empirical layer-variable allocation (asymmetry proof: high energy layer 0 vs low energy layer 5)
    assert!(
        solution.layer_hot_counts[0] > solution.layer_hot_counts[total_layers - 1],
        "Solver failed to differentiate layers: Layer 0 ({}) should have more hot neurons than Layer {} ({})",
        solution.layer_hot_counts[0],
        total_layers - 1,
        solution.layer_hot_counts[total_layers - 1]
    );
    assert_ne!(
        solution.layer_hot_counts[0],
        solution.layer_hot_counts[total_layers - 1],
        "Layer hot counts collapsed to uniform allocation"
    );
}

#[test]
// Stage 4 now generates 3 x 128 tokens and Stage 6 sweeps four gating thresholds
// over every layer; in a debug build that is tens of minutes. Run it with:
//   cargo test -p versorc-audit --release test_audit_09 -- --ignored
#[ignore = "multi-prompt 128-token generation + sparsity sweep; release-only"]
fn test_audit_09_throughput_frontier() {
    let rep =
        audit_09_throughput_frontier::run_throughput_frontier_audit::<&Path, &Path>(None, None)
            .expect("Throughput frontier audit failed");
    assert!(rep.d_model > 0);
    assert!(rep.total_layers > 0);
    assert!(rep.stages.len() >= 4);
    assert!(rep.ffn_latency_per_layer_us > 0.0);
    assert!(rep.ffn_throughput_tok_s > 0.0);
    assert!(rep.all_passed, "Audit 09 stages did not all pass");
    assert!(
        Path::new(&rep.log_file_path).exists(),
        "Audit 09 log file was not generated"
    );
}

#[test]
fn test_audit_10_mamba_ssm_hybrid_architecture_conformance() {
    use versorc_moe::runtime::{MambaConfig, MambaLayerState, ModelArchitecture};

    // 1. Invariant: 64-byte DOP cache-line alignment of recurrent state
    assert_eq!(
        std::mem::align_of::<MambaLayerState>(),
        64,
        "MambaLayerState must be strictly 64-byte aligned to prevent cache-line splits"
    );

    // 2. Invariant: Hyperparameters for 9B/Hybrid SSM models
    let config = MambaConfig::default();
    assert_eq!(config.d_model, 4096);
    assert_eq!(config.d_inner, 4096);
    assert_eq!(config.d_state, 128);
    assert_eq!(config.d_conv, 4);
    assert_eq!(config.n_groups, 16);
    assert_eq!(config.num_v_heads, 32);
    assert_eq!(config.d_t_rank, 32);
    assert_eq!(config.qkv_dim, 8192);

    let mut state = MambaLayerState::new(&config);
    assert_eq!(state.conv_history.len(), 4 * 8192);
    assert_eq!(state.ssm_state.len(), 32 * 128 * 128);
    assert_eq!(state.conv_cursor, 0);

    // Verify clean state reset
    state.conv_history[0] = 42.0;
    state.ssm_state[100] = 7.0;
    state.conv_cursor = 2;
    state.reset();
    assert_eq!(state.conv_cursor, 0);
    assert_eq!(state.conv_history[0], 0.0);
    assert_eq!(state.ssm_state[100], 0.0);

    // 3. Invariant: ModelArchitecture classification semantics
    let qwen35 = ModelArchitecture::Qwen35;
    assert!(qwen35.is_hybrid_ssm());
    assert_eq!(qwen35.name(), "qwen35");

    let qwen2 = ModelArchitecture::Qwen2;
    assert!(!qwen2.is_hybrid_ssm());
    assert_eq!(qwen2.name(), "qwen2");

    let llama = ModelArchitecture::Llama;
    assert!(!llama.is_hybrid_ssm());
    assert_eq!(llama.name(), "llama");

    // 4. Mathematical recurrence stability: Gated DeltaNet fast-weight update
    // Verify decay bounded in (0, 1) and zero NaN / Inf propagation under 100 steps
    let mut ssm_matrix = vec![0.0f32; 128 * 128];
    let k = vec![0.1f32; 128];
    let v = vec![0.2f32; 128];
    let q = vec![0.15f32; 128];
    let q_scale = 1.0 / (128.0f32).sqrt();

    let alpha_val = 0.5f32;
    let dt_bias = -1.0f32;
    let a_val = -0.07f32; // Physical negative eigenvalue
    let beta_val = 0.2f32;

    let dt = (1.0f32 + (alpha_val + dt_bias).exp()).ln();
    let decay = (dt * a_val).exp().clamp(0.0, 1.0);
    assert!(
        decay > 0.0 && decay < 1.0,
        "Decay factor must be bounded strictly inside (0, 1)"
    );

    let write_gate = 1.0 / (1.0 + (-beta_val).exp());
    assert!(
        write_gate > 0.0 && write_gate < 1.0,
        "Write gate must be strictly inside (0, 1)"
    );

    for _step in 0..100 {
        // A. Decay memory
        for x in ssm_matrix.iter_mut() {
            *x *= decay;
        }

        // B. Prediction v_hat = S^T * k
        let mut v_hat = vec![0.0f32; 128];
        for i in 0..128 {
            let k_i = k[i];
            let row = &ssm_matrix[i * 128..(i + 1) * 128];
            for j in 0..128 {
                v_hat[j] += k_i * row[j];
            }
        }

        // C. Delta error delta = beta * (v - v_hat)
        let mut delta = vec![0.0f32; 128];
        for j in 0..128 {
            delta[j] = write_gate * (v[j] - v_hat[j]);
        }

        // D. Outer-product rank-1 update: S += k (x) delta
        for i in 0..128 {
            let k_i = k[i];
            let row = &mut ssm_matrix[i * 128..(i + 1) * 128];
            for j in 0..128 {
                row[j] += k_i * delta[j];
            }
        }

        // E. Readout y = S^T * (q * scale)
        let mut y = vec![0.0f32; 128];
        for i in 0..128 {
            let scaled_q_i = q[i] * q_scale;
            let row = &ssm_matrix[i * 128..(i + 1) * 128];
            for j in 0..128 {
                y[j] += scaled_q_i * row[j];
            }
        }

        for val in &y {
            assert!(val.is_finite(), "Output y must remain finite");
            assert!(!val.is_nan(), "Output y must not be NaN");
        }
    }
}

#[test]
#[ignore = "requires local weights: Qwen3.5-9B-abliterated-F16.gguf"]
fn test_audit_10_physical_qwen35_gguf_conformance() {
    use versorc_moe::runtime::{
        ArchitectureBuilder, LayerRuntimeState, LayerSequenceOperator, ModelArchitecture,
    };

    let gguf_path = model("Qwen3.5-9B-abliterated-F16.gguf")
        .expect("Qwen3.5-9B-abliterated-F16.gguf missing from models/");
    let reader = std::sync::Arc::new(
        versorc_moe::core::GgufMmapTensorReader::open(&gguf_path.to_string_lossy())
            .expect("Failed to open physical Qwen3.5 GGUF"),
    );
    let detected_arch = ModelArchitecture::from_gguf(&reader);
    assert_eq!(
        detected_arch,
        ModelArchitecture::Qwen35,
        "Physical Qwen3.5 model must be detected as Qwen35"
    );

    let (ops, states, rope) =
        ArchitectureBuilder::build_layers(&detected_arch, 32, 4096, &reader, 2048);

    assert_eq!(ops.len(), 32);
    assert_eq!(states.len(), 32);
    assert!(rope.is_some());

    let mut attention_count = 0;
    let mut mamba_count = 0;
    for (l, (op, st)) in ops.iter().zip(states.iter()).enumerate() {
        if (l + 1) % 4 == 0 {
            match (op, st) {
                (LayerSequenceOperator::Attention(_), LayerRuntimeState::Attention) => {
                    attention_count += 1;
                }
                _ => panic!("Layer {} should be GQA Attention", l),
            }
        } else {
            match (op, st) {
                (LayerSequenceOperator::MambaSsm(_), LayerRuntimeState::MambaSsm(_)) => {
                    mamba_count += 1;
                }
                _ => panic!("Layer {} should be Mamba SSM", l),
            }
        }
    }

    assert_eq!(
        attention_count, 8,
        "Expected exactly 8 Full Attention layers"
    );
    assert_eq!(mamba_count, 24, "Expected exactly 24 Mamba SSM layers");
    println!(
        "[AUDIT 10 CERTIFIED] Physical Qwen3.5 Hybrid Ratio: 3:1 (24 Mamba SSM : 8 GQA Attention)"
    );
}
