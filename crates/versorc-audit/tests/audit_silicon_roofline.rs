//! Integration test wrapper for Audit 25 (Hard Silicon Roofline & Harness Bridge).
//! Run with:
//! `cargo test --release -p versorc-audit --test audit_silicon_roofline -- --nocapture`

#[cfg(feature = "moe")]
#[test]
fn test_audit_25_silicon_roofline_invariants() {
    use std::path::PathBuf;
    use versorc_audit::audit_25_silicon_roofline::{
        print_silicon_roofline_report, run_silicon_roofline_audit, SiliconRooflineConfig,
    };

    let candidates = [
        "models/granite-3.1-3b-clifford4-dp4a.vrc",
        "../../models/granite-3.1-3b-clifford4-dp4a.vrc",
    ];
    let Some(path) = candidates
        .iter()
        .map(PathBuf::from)
        .find(|p| p.exists())
    else {
        eprintln!("[SKIP] granite-3.1-3b-clifford4-dp4a.vrc not found; skipping live silicon roofline test.");
        return;
    };

    let cfg = SiliconRooflineConfig {
        vrc_path: path,
        tokens: 128,
        ctx_size: 4096,
        prompt_tokens: 0,
        run_contention: false,
        dgpu_peak_gbs_override: None,
        uma_peak_gbs_override: None,
        out_json: None,
    };

    let report = run_silicon_roofline_audit(&cfg).expect("Audit 25 silicon roofline run failed");
    print_silicon_roofline_report(&report);

    // Hard physical invariants that must NEVER regress on real silicon:
    assert_eq!(report.s6a_majflt_delta, 0, "Synchronous major page faults detected during decode");
    assert!(report.s1a_dgpu_eff_gbs > 10.0, "Effective dGPU bandwidth implausibly low");
    assert!(report.h2_prefix_reuse_pct >= 65.0, "KV Prefix Pool reuse dropped below 65%");
    assert_eq!(report.h2_primary_evictions, 0, "Sidecar subagent evicted primary KV slot");
    assert!(report.h3_tool_json_valid, "Grammar-locked tool call failed JSON validation");
}
