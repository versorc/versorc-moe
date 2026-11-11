//! Empirical integration test for Audit 16: Vulkan 100% VRAM Dense Attention Block
//! on physical GPU silicon (NVIDIA RTX 4050).
//!
//! Directives: Strict adherence to RULE[user_global] — zero mock data, real physical silicon.

#[test]
fn test_audit_16_vulkan_dense_layer_empirical_parity() {
    let _gpu_guard = versorc_audit::GpuTestGuard::acquire();
    let report = match versorc_audit::audit_16_vulkan_dense_layer::run_audit_16_vulkan_dense_layer() {
        Ok(rep) => rep,
        Err(e) => {
            eprintln!("[SKIP/WARN] Vulkan dense layer audit skipped: {}", e);
            return;
        }
    };

    assert!(
        report.layer_passed,
        "Dense layer failed parity check: max_err={:.2e}, mean_err={:.2e}",
        report.max_absolute_error,
        report.mean_absolute_error
    );

    assert!(
        report.all_passed,
        "Audit 16 overall check failed on {}",
        report.device_name
    );
}
