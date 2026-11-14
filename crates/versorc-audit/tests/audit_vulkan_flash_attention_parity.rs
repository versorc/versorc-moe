//! Empirical integration test for Audit 15: Vulkan VRAM KV-Cache & FlashAttention SDPA
//! on physical GPU silicon (NVIDIA RTX 4050).
//!
//! Directives: Strict adherence to RULE[user_global] — zero mock data, real physical silicon.

#[test]
#[ignore = "requires Vulkan compute device (GPU)"]
fn test_audit_15_vulkan_flash_attention_empirical_parity() {
    let _gpu_guard = versorc_audit::GpuTestGuard::acquire();
    let report =
        versorc_audit::audit_15_vulkan_flash_attention::run_audit_15_vulkan_flash_attention()
            .expect("Vulkan FlashAttention SDPA audit failed");

    assert!(
        report.sdpa_passed,
        "FlashAttention SDPA failed parity check: max_err={:.2e}, mean_err={:.2e}",
        report.max_absolute_error, report.mean_absolute_error
    );

    assert!(
        report.all_passed,
        "Audit 15 overall check failed on {}",
        report.device_name
    );
}
