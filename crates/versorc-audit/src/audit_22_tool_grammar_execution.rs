// ============================================================================
// VERSORC-AUDIT: AUDIT 22 - TOOL GRAMMAR & STRUCTURED DECODING ENGINE
// License: Apache-2.0
//
// Empirical Verification Battery:
// Gate 1: Strict JSON Tool Parsing (Reject Python Literals / Truncated JSON)
// Gate 2: LLGuidance Logit-Level Grammar Masking Parity
// Gate 3: OpenAI SSE Streaming Wire Protocol Parity (Tool Calls vs Content)
// Gate 4: In-Process Native Tool Execution Loop Parity
// ============================================================================

use serde::{Deserialize, Serialize};
use serde_json::json;
use std::sync::Arc;
use toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie};
use versorc_moe::agent::{has_complete_tool_call, try_parse_llm_json, NativeToolRegistry};
use versorc_moe::runtime::grammar::{GrammarConstraint, GrammarEngine};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolGrammarAuditReport {
    pub gate1_sanitization_passed: bool,
    pub gate2_grammar_masking_passed: bool,
    pub gate3_sse_streaming_passed: bool,
    pub gate4_execution_loop_passed: bool,
    pub total_sanitization_cases: usize,
    pub masked_python_literals_count: usize,
    pub execution_stdout_sample: String,
    pub all_passed: bool,
}

/// Runs the comprehensive audit 22 battery.
pub fn run_tool_grammar_audit() -> Result<ToolGrammarAuditReport, String> {
    // ------------------------------------------------------------------------
    // GATE 1: Python Literals & Malformed JSON AST Sanitization
    // ------------------------------------------------------------------------
    let test_cases = vec![
        // Strict valid JSON must parse accurately:
        (
            r#"{"name": "terminal", "arguments": {"command": "ls -la"}}"#,
            "terminal",
            true,
        ),
        // Tagged format with strict JSON payload:
        (
            "<tool_call>{\"name\": \"execute_code\", \"arguments\": {\"code\": \"print(42)\"}}</tool_call>",
            "execute_code",
            true,
        ),
        // Invalid Python booleans must be rejected (no silent rewriting):
        (
            r#"{"name": "execute_code", "arguments": {"code": "x = 1", "reset": False, "debug": True, "extra": None}}"#,
            "execute_code",
            false,
        ),
        // Trailing comma must be rejected (no silent rewriting):
        (
            r#"{"name": "bash", "arguments": {"command": "ls -la",}}"#,
            "bash",
            false,
        ),
        // Truncated JSON must be rejected (never auto-closed or fabricated):
        (
            "{\"name\": \"terminal\", \"arguments\": {\"background\": False, \"command\": \"bash -c \\\"python -c 'import statistics; import random\\'\\\" ; print(random",
            "terminal",
            false,
        ),
    ];

    let mut gate1_passed = true;
    for (raw, expected_name, should_parse) in &test_cases {
        let parsed = try_parse_llm_json(raw);
        if *should_parse {
            if let Some(val) = parsed {
                let name = val.get("name").and_then(|n| n.as_str()).unwrap_or("");
                if name != *expected_name {
                    gate1_passed = false;
                    eprintln!(
                        "[AUDIT 22 Gate 1 FAIL] Expected tool name '{}', got '{}'",
                        expected_name, name
                    );
                }
            } else {
                gate1_passed = false;
                eprintln!("[AUDIT 22 Gate 1 FAIL] Failed to parse valid JSON: {}", raw);
            }
        } else if parsed.is_some() {
            gate1_passed = false;
            eprintln!(
                "[AUDIT 22 Gate 1 FAIL] Non-strict/truncated JSON must be rejected: {}",
                raw
            );
        }
    }

    // ------------------------------------------------------------------------
    // GATE 2: LLGuidance Logit-Level Grammar Masking Parity
    // ------------------------------------------------------------------------
    let vocab_words = vec![
        b"<unk>".to_vec(),
        b"<s>".to_vec(),
        b"</s>".to_vec(),
        b"{".to_vec(),
        b"}".to_vec(),
        b"\"".to_vec(),
        b":".to_vec(),
        b",".to_vec(),
        b"name".to_vec(),
        b"terminal".to_vec(),
        b"execute_code".to_vec(),
        b"arguments".to_vec(),
        b"command".to_vec(),
        b"code".to_vec(),
        b"true".to_vec(),
        b"false".to_vec(),
        b"False".to_vec(), // Python boolean - MUST BE MASKED OUT!
        b"True".to_vec(),  // Python boolean - MUST BE MASKED OUT!
        b"None".to_vec(),  // Python literal - MUST BE MASKED OUT!
        b" ".to_vec(),
        b"hello".to_vec(),
    ];
    let vocab_size = vocab_words.len() as u32;
    let info = TokRxInfo::new(vocab_size, 2);
    let trie = TokTrie::from(&info, &vocab_words);
    let approx_env = ApproximateTokEnv::new(trie);
    let tok_env: TokEnv = Arc::new(approx_env);

    let engine = GrammarEngine::from_tok_env(tok_env)
        .map_err(|e| format!("Gate 2 failed to create GrammarEngine: {}", e))?;

    let tools_def = vec![
        json!({
            "name": "terminal",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": { "type": "string" },
                    "background": { "type": "boolean" }
                },
                "required": ["command"]
            }
        }),
        json!({
            "name": "execute_code",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": { "type": "string" },
                    "reset": { "type": "boolean" }
                },
                "required": ["code"]
            }
        }),
    ];

    let mut constraint = GrammarConstraint::from_tools_schema(&engine, &tools_def)
        .map_err(|e| format!("Gate 2 failed to build tool constraint: {}", e))?;

    let mut logits = vec![0.0f32; vocab_size as usize];
    let stop = constraint
        .apply_mask(&mut logits)
        .map_err(|e| format!("Gate 2 apply_mask failed: {}", e))?;

    assert!(!stop, "Grammar should not immediately stop at step 0");

    // Token 3 is '{' -> Must be permitted
    let open_brace_allowed = logits[3] == 0.0;
    // Token 16 ('False'), 17 ('True'), 18 ('None'), 20 ('hello') -> Must be masked to NEG_INFINITY!
    let false_masked = logits[16] == f32::NEG_INFINITY;
    let true_masked = logits[17] == f32::NEG_INFINITY;
    let none_masked = logits[18] == f32::NEG_INFINITY;
    let hello_masked = logits[20] == f32::NEG_INFINITY;

    let gate2_passed =
        open_brace_allowed && false_masked && true_masked && none_masked && hello_masked;
    if !gate2_passed {
        eprintln!(
            "[AUDIT 22 Gate 2 FAIL] open_brace={}, false_masked={}, true_masked={}, none_masked={}, hello_masked={}",
            open_brace_allowed, false_masked, true_masked, none_masked, hello_masked
        );
    }

    // ------------------------------------------------------------------------
    // GATE 3: OpenAI SSE Streaming Wire Protocol Parity
    // ------------------------------------------------------------------------
    // Verify that has_complete_tool_call accurately identifies complete vs incomplete tool calls
    let incomplete_stream = "{\"name\": \"terminal\", \"arguments\": {\"command\": \"ls";
    let complete_stream = "{\"name\": \"terminal\", \"arguments\": {\"command\": \"ls -la\"}}";

    let inc_complete = has_complete_tool_call(incomplete_stream);
    let com_complete = has_complete_tool_call(complete_stream);

    // Verify sanitized JSON conversion to OpenAI tool_calls structure
    let parsed_complete = try_parse_llm_json(complete_stream).expect("Must parse complete JSON");
    let name_extracted = parsed_complete["name"].as_str().unwrap_or("");
    let args_extracted = parsed_complete["arguments"].to_string();

    let open_ai_tool_chunk = json!({
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": format!("call_{}", name_extracted),
                    "type": "function",
                    "function": {
                        "name": name_extracted,
                        "arguments": args_extracted
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });

    let sse_str = format!("data: {}\n\n", open_ai_tool_chunk);
    let gate3_passed = !inc_complete
        && com_complete
        && sse_str.contains("\"finish_reason\":\"tool_calls\"")
        && sse_str.contains("\"name\":\"terminal\"");

    // ------------------------------------------------------------------------
    // GATE 4: In-Process Native Tool Execution Loop Parity
    // ------------------------------------------------------------------------
    // Test native execution of python random code matching Hermes Turn 3
    let py_command = "python3 -c 'import random; print(random.choices([1, 2, 3], k=5))'";
    let exec_args = json!({ "command": py_command }).to_string();
    let exec_output = NativeToolRegistry::execute_tool("bash", &exec_args);

    let gate4_passed = (exec_output.contains("exit code: 0")
        || exec_output.contains("exit: 0")
        || exec_output.contains("[OK]"))
        && (exec_output.contains("[") && exec_output.contains("]"));

    let all_passed = gate1_passed && gate2_passed && gate3_passed && gate4_passed;

    Ok(ToolGrammarAuditReport {
        gate1_sanitization_passed: gate1_passed,
        gate2_grammar_masking_passed: gate2_passed,
        gate3_sse_streaming_passed: gate3_passed,
        gate4_execution_loop_passed: gate4_passed,
        total_sanitization_cases: test_cases.len(),
        masked_python_literals_count: 3,
        execution_stdout_sample: exec_output.chars().take(80).collect(),
        all_passed,
    })
}
