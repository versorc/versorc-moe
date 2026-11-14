// ============================================================================
// VERSORC AUDIT BATTERY: AUDIT 22 INTEGRATION TEST
// License: Apache-2.0
//
// Tests Gate 1 through Gate 4 of the Tool Grammar & Structured Outputs Engine.
// ============================================================================

use versorc_audit::audit_22_tool_grammar_execution::run_tool_grammar_audit;

#[test]
fn test_audit_22_tool_grammar_execution_empirical_battery() {
    let report = run_tool_grammar_audit().expect("Audit 22 must complete without fatal errors");

    println!("============================================================");
    println!("AUDIT 22: TOOL GRAMMAR & STRUCTURED OUTPUTS ENGINE REPORT");
    println!(
        "Gate 1 (JSON Sanitization & AST Recovery): {}",
        if report.gate1_sanitization_passed {
            "PASSED"
        } else {
            "FAILED"
        }
    );
    println!(
        "Gate 2 (LLGuidance Logit-Level Masking):   {}",
        if report.gate2_grammar_masking_passed {
            "PASSED"
        } else {
            "FAILED"
        }
    );
    println!(
        "Gate 3 (OpenAI SSE Streaming Parity):     {}",
        if report.gate3_sse_streaming_passed {
            "PASSED"
        } else {
            "FAILED"
        }
    );
    println!(
        "Gate 4 (Native Tool Execution Loop):       {}",
        if report.gate4_execution_loop_passed {
            "PASSED"
        } else {
            "FAILED"
        }
    );
    println!("Stdout Sample: {}", report.execution_stdout_sample.trim());
    println!("All Passed: {}", report.all_passed);
    println!("============================================================");

    assert!(
        report.gate1_sanitization_passed,
        "Gate 1 (Sanitization & Python Booleans) failed"
    );
    assert!(
        report.gate2_grammar_masking_passed,
        "Gate 2 (LLGuidance Logits Masking) failed"
    );
    assert!(
        report.gate3_sse_streaming_passed,
        "Gate 3 (SSE Streaming Protocol) failed"
    );
    assert!(
        report.gate4_execution_loop_passed,
        "Gate 4 (In-Process Tool Execution) failed"
    );
    assert!(
        report.all_passed,
        "Audit 22 battery did not achieve 100% pass"
    );
}
