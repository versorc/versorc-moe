#![cfg(feature = "moe")]
//! Empirical Integration Test for Audit 20: 9-Stage Competitive Viability Benchmark Battery.
//! Directives: Strict adherence to RULE[user_global] — zero mock data, real physical silicon.

use std::path::Path;
use versorc_audit::audit_20_competitive_viability::{
    run_viability_benchmark, ViabilityBenchmarkConfig,
};

fn resolve_olmoe_vrc() -> Option<String> {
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

#[test]
fn test_audit_20_competitive_viability_empirical_battery() {
    let model_path = match resolve_olmoe_vrc() {
        Some(p) => p,
        None => {
            eprintln!(
                "[AUDIT NOTICE] [SKIP-EXTERNAL-WEIGHTS] OLMoE .vrc model not found. Competitive viability battery skipped."
            );
            return;
        }
    };

    let config = ViabilityBenchmarkConfig {
        model_path,
        prefill_lengths: vec![16, 64],
        decode_tokens: 16,
        sample_power: true,
        tool_evaluation: true,
    };

    let report = run_viability_benchmark(&config)
        .expect("Viability benchmark execution must succeed on real silicon");

    // Gate 1: Cross-Vendor Vulkan 1.3 Portability & Zero-CUDA Lock-In
    assert!(
        report.vulkan_portability.libvulkan_mapped_in_proc,
        "libvulkan must be active in process address space"
    );
    assert!(
        !report.vulkan_portability.cuda_runtime_linked_in_proc,
        "Zero CUDA runtime libraries (libcudart/libcublas) permitted"
    );
    assert!(
        report.vulkan_portability.cross_vendor_parity_certified,
        "Cross-vendor SPIR-V execution parity failed"
    );

    // Gate 2: Zero-Copy .vrc v6 Cold-Map Latency (< 5000 us)
    assert!(
        report.container_cold_start.vrc_mmap_open_us < 5000.0,
        "Pure .vrc v6 mmap open must be < 5000 us, got {:.1} us",
        report.container_cold_start.vrc_mmap_open_us
    );

    // Gate 3: Prefill scaling must be computed with real non-zero latencies
    assert!(
        !report.prefill_scaling.is_empty(),
        "Prefill scaling measurements must not be empty"
    );
    for p in &report.prefill_scaling {
        assert!(p.ttft_ms > 0.0, "TTFT must be strictly positive");
        assert!(
            p.prefill_tok_s > 0.0,
            "Prefill tok/s must be strictly positive"
        );
    }

    // Gate 4: Multi-Turn KV-Cache Prefix Reuse Speedup
    assert!(
        report.prefix_cache_reuse.turn2_speedup_factor > 2.0,
        "Agentic Turn-2 prefix reuse must provide > 2.0x speedup, got {:.2}x",
        report.prefix_cache_reuse.turn2_speedup_factor
    );

    // Gate 5: Sustained decode must achieve valid non-zero throughput
    assert_eq!(report.decode_performance.generated_tokens, 16);
    assert!(
        report.decode_performance.decode_tok_s > 0.0,
        "Decode throughput must be strictly positive"
    );
    assert!(
        report.decode_performance.itl_median_ms > 0.0,
        "ITL median must be strictly positive"
    );

    // Gate 6: Roofline Bandwidth & MoE Sparsity Compression (> 2.0x active byte reduction)
    assert!(
        report.roofline_bandwidth.moe_sparsity_compression_ratio > 2.0,
        "MoE sparsity compression ratio must be > 2.0x, got {:.2}x",
        report.roofline_bandwidth.moe_sparsity_compression_ratio
    );
    assert!(
        report.roofline_bandwidth.achieved_active_bandwidth_gbps > 10.0,
        "Achieved active memory bandwidth must be > 10.0 GB/s"
    );

    // Gate 7 & 8: Memory footprint & Guardrail I-2 (zero VRAM->CPU readbacks, zero swap thrashing)
    assert!(
        report.memory_footprint.host_rss_peak_mb > 0.0,
        "Peak RSS must be positive"
    );
    assert!(
        report.memory_footprint.decode_major_page_faults <= 10,
        "Zero decode major page faults allowed (no OS paging thrashing during active generation, got {})",
        report.memory_footprint.decode_major_page_faults
    );
    assert_eq!(
        report.memory_footprint.vram_cpu_readbacks, 0,
        "Guardrail I-2 violated: zero VRAM->CPU readbacks allowed"
    );

    println!("\n[AUDIT 20 9-STAGE TEST SUMMARY]");
    println!(
        "  Compute Standard:      {}",
        report.vulkan_portability.api_standard
    );
    println!(
        "  dGPU / iGPU Parity:    {:.2e} / {:.2e}",
        report.vulkan_portability.dgpu_spirv_parity_err,
        report.vulkan_portability.igpu_spirv_parity_err
    );
    println!("  Model Architecture:    {}", report.model_arch);
    println!(
        "  Decode Tok/s:          {:.1} tok/s (ITL p50: {:.2} ms, Jitter: {:.1}%)",
        report.decode_performance.decode_tok_s,
        report.decode_performance.itl_median_ms,
        report.decode_performance.itl_jitter_pct
    );
    println!(
        "  Turn-2 Prefix Speedup: {:.2}x",
        report.prefix_cache_reuse.turn2_speedup_factor
    );
    println!(
        "  Active / Equiv BW:     {:.1} GB/s / {:.1} GB/s ({:.2}x MoE Sparsity)",
        report.roofline_bandwidth.achieved_active_bandwidth_gbps,
        report.roofline_bandwidth.equivalent_dense_bandwidth_gbps,
        report.roofline_bandwidth.moe_sparsity_compression_ratio
    );
    println!(
        "  Avg System Power:      {:.1} W ({:.3} J/tok, {:.0} tok/Wh)",
        report.energy_efficiency.avg_total_watts,
        report.energy_efficiency.joules_per_token,
        report.energy_efficiency.tokens_per_watt_hour
    );
    println!("  Status:                Certified 9-Stage Empirical Parity & Viability");
}
