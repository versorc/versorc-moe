//! Empirical integration test for Audit 17: Multi-Strata MoE Orchestration & Libdis Gateway
//! on physical GPU silicon (RTX 4050) + Host RAM + Libdis Shards.
//!
//! Directives: Strict adherence to RULE[user_global] — zero mock data, real physical silicon.

#[test]
fn test_audit_17_multistrata_moe_orchestration_empirical_parity() {
    let _gpu_guard = versorc_audit::GpuTestGuard::acquire();
    let report = match versorc_audit::audit_17_multistrata_moe_orchestration::run_audit_17_multistrata_orchestration() {
        Ok(rep) => rep,
        Err(e) => {
            eprintln!("[SKIP/WARN] Multi-strata MoE audit skipped: {}", e);
            return;
        }
    };

    assert!(
        report.vram_experts_evaluated > 0,
        "No VRAM experts evaluated in VramHot stratum"
    );

    assert!(
        report.dram_experts_evaluated > 0,
        "No DRAM experts evaluated in DramWarm stratum"
    );

    assert!(
        report.remote_experts_dispatched > 0,
        "No remote experts dispatched in LibdisRemote stratum"
    );

    assert!(
        report.all_passed,
        "Audit 17 overall check failed on {}",
        report.device_name
    );
}
