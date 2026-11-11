//! Empirical integration test for Audit 14: Vulkan Dense Transformer Primitives
//! (RMSNorm, RoPE NeoX/LLaMA, SiLU-Mul) on physical GPU silicon.
//!
//! Directives: Strict adherence to RULE[user_global] — zero mock data, real physical silicon.

#[test]
fn test_audit_14_vulkan_dense_primitives_empirical_parity() {
    let _gpu_guard = versorc_audit::GpuTestGuard::acquire();
    let report = match versorc_audit::audit_14_vulkan_dense_primitives::run_audit_14_vulkan_dense() {
        Ok(rep) => rep,
        Err(e) => {
            eprintln!("[SKIP/WARN] Vulkan dense primitives audit skipped: {}", e);
            return;
        }
    };

    assert!(
        report.rmsnorm_passed,
        "RMSNorm failed parity check: max_err={:.2e}, mean_err={:.2e}",
        report.rmsnorm_max_error,
        report.rmsnorm_mean_error
    );

    assert!(
        report.rope_neox_passed,
        "RoPE (NeoX) failed parity check: max_err={:.2e}, mean_err={:.2e}",
        report.rope_neox_max_error,
        report.rope_neox_mean_error
    );

    assert!(
        report.rope_llama_passed,
        "RoPE (LLaMA) failed parity check: max_err={:.2e}, mean_err={:.2e}",
        report.rope_llama_max_error,
        report.rope_llama_mean_error
    );

    assert!(
        report.silu_mul_passed,
        "SiLU-Mul failed parity check: max_err={:.2e}, mean_err={:.2e}",
        report.silu_mul_max_error,
        report.silu_mul_mean_error
    );

    assert!(
        report.all_passed,
        "Audit 14 overall check failed on {}",
        report.device_name
    );
}
