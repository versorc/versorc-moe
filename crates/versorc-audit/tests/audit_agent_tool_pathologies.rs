// ============================================================================
// VERSORC AUDIT BATTERY: AUDIT 23 INTEGRATION TEST
// License: Apache-2.0
//
// Tests Gate 1 through Gate 4 of Agent Tool Pathologies & Recovery Engine.
// ============================================================================

use versorc_audit::audit_23_agent_tool_pathologies::run_agent_pathologies_audit;

#[test]
fn test_audit_23_agent_tool_pathologies_battery() {
    let report =
        run_agent_pathologies_audit().expect("Audit 23 must complete without fatal errors");

    println!("============================================================");
    println!("AUDIT 23: AGENT TOOL PATHOLOGIES & RECOVERY ENGINE REPORT");
    println!(
        "Gate 1 (Heuristic Tool & Parameter Recovery): {}",
        if report.gate1_recovery_passed {
            "PASSED"
        } else {
            "FAILED"
        }
    );
    println!(
        "Gate 2 (Shell Quote Sanitization & Exit 0):   {}",
        if report.gate2_shell_sanitization_passed {
            "PASSED"
        } else {
            "FAILED"
        }
    );
    println!(
        "Gate 3 (Zero Empty Response Wire Guarantee):  {}",
        if report.gate3_zero_empty_response_passed {
            "PASSED"
        } else {
            "FAILED"
        }
    );
    println!(
        "Gate 4 (Historical Log Forensic Analysis):    {}",
        if report.gate4_forensic_analysis_passed {
            "PASSED"
        } else {
            "FAILED"
        }
    );
    println!("Shell Exit Code: {}", report.shell_exit_code);
    println!(
        "Historical Requests Analyzed: {}",
        report.historical_requests_analyzed
    );
    println!(
        "Historical Tool Requests: {}",
        report.historical_tool_requests
    );
    println!(
        "Historical Hallucinations Detected: {}",
        report.historical_hallucinations_detected
    );
    println!("All Passed: {}", report.all_passed);
    println!("============================================================");

    assert!(
        report.gate1_recovery_passed,
        "Gate 1 (Tool & Parameter Recovery) failed"
    );
    assert!(
        report.gate2_shell_sanitization_passed,
        "Gate 2 (Shell Sanitization & Exit 0) failed"
    );
    assert!(
        report.gate3_zero_empty_response_passed,
        "Gate 3 (Zero Empty Response Guarantee) failed"
    );
    assert!(
        report.gate4_forensic_analysis_passed,
        "Gate 4 (Forensic Log Analysis) failed"
    );
    assert!(
        report.all_passed,
        "Audit 23 battery did not achieve 100% pass"
    );
}
