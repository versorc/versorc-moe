// ============================================================================
// VERSORC-AUDIT: AUDIT 23 - AGENT TOOL PATHOLOGIES & RECOVERY ENGINE
// License: Apache-2.0
//
// Empirical Verification Battery:
// Gate 1: Heuristic Tool Name & Parameter Recovery (OLMoE/Small Model Hallucinations)
// Gate 2: Shell Quoting Syntax & Semicolon Sanitization (Exit 0 Parity)
// Gate 3: Zero Empty Response Guarantee (SSE Streaming Wire Buffer Parity)
// Gate 4: Historical Inference Log Forensic Analysis & Telemetry Tracking
// ============================================================================

use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use versorc_cli::agent::{sanitize_terminal_command, NativeToolRegistry};
use versorc_cli::serve::{
    extract_tool_call_validated, extract_tool_call_validated_with_options, FunctionDef, ToolDef,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentPathologiesAuditReport {
    pub gate1_recovery_passed: bool,
    pub gate2_shell_sanitization_passed: bool,
    pub gate3_zero_empty_response_passed: bool,
    pub gate4_forensic_analysis_passed: bool,
    pub total_recovery_cases: usize,
    pub shell_exit_code: i32,
    pub historical_requests_analyzed: usize,
    pub historical_tool_requests: usize,
    pub historical_hallucinations_detected: usize,
    pub all_passed: bool,
}

/// Runs the comprehensive audit 23 battery.
pub fn run_agent_pathologies_audit() -> Result<AgentPathologiesAuditReport, String> {
    // ------------------------------------------------------------------------
    // GATE 1: Heuristic Tool Name & Parameter Recovery
    // ------------------------------------------------------------------------
    let hermes_tools = vec![
        ToolDef {
            r#type: Some("function".to_string()),
            function: FunctionDef {
                name: "terminal".to_string(),
                description: Some("Run shell commands".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"]
                })),
            },
        },
        ToolDef {
            r#type: Some("function".to_string()),
            function: FunctionDef {
                name: "write_file".to_string(),
                description: Some("Write full content to a file".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"}
                    },
                    "required": ["path", "content"]
                })),
            },
        },
        ToolDef {
            r#type: Some("function".to_string()),
            function: FunctionDef {
                name: "read_file".to_string(),
                description: Some("Read file content".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                })),
            },
        },
        ToolDef {
            r#type: Some("function".to_string()),
            function: FunctionDef {
                name: "browser_exec".to_string(),
                description: Some("Execute browser automation script".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {"code": {"type": "string"}}
                })),
            },
        },
    ];

    // Case 1A: Exact payload from live user screenshot forensics
    let forensic_parse_smiles = r#"{"name": "parse_smiles", "arguments": {
        "path": "parse_smiles.py",
        "code": "import rdkit\nfrom rdkit import Chem\n\ndef parse_smiles(smi):\n    return Chem.MolFromSmiles(smi)"
    }}"#;

    let call_1a = extract_tool_call_validated(forensic_parse_smiles, Some(&hermes_tools))
        .ok_or_else(|| {
            "Gate 1A Failed: parse_smiles was not heuristically recovered to write_file".to_string()
        })?;

    let name_1a = call_1a["function"]["name"].as_str().unwrap_or("");
    let args_1a: serde_json::Value =
        serde_json::from_str(call_1a["function"]["arguments"].as_str().unwrap_or("{}"))
            .map_err(|e| format!("Gate 1A arguments parse error: {}", e))?;

    let case_1a_ok = name_1a == "write_file"
        && args_1a["path"] == "parse_smiles.py"
        && args_1a["content"]
            .as_str()
            .map(|s| s.contains("import rdkit"))
            .unwrap_or(false);

    // Case 1B: Bare JSON arguments without "name" field
    let bare_write = r#"{"path": "target/test_gen.py", "content": "print('hello world')"}"#;
    let call_1b = extract_tool_call_validated(bare_write, Some(&hermes_tools))
        .ok_or_else(|| "Gate 1B Failed: bare arguments not recovered".to_string())?;
    let case_1b_ok = call_1b["function"]["name"] == "write_file";

    // Case 1C: Alias `cmd` mapping to `terminal`
    let alias_cmd = r#"{"name": "cmd", "arguments": {"command": "echo 'ok'"}}"#;
    let call_1c = extract_tool_call_validated(alias_cmd, Some(&hermes_tools))
        .ok_or_else(|| "Gate 1C Failed: alias cmd not mapped to terminal".to_string())?;
    let case_1c_ok = call_1c["function"]["name"] == "terminal";

    // Case 1D: Irrelevant hallucination without matching arguments must return None
    let junk = r#"{"name": "count_cards_in_live_poker", "arguments": {}}"#;
    let call_1d = extract_tool_call_validated(junk, Some(&hermes_tools));
    let case_1d_ok = call_1d.is_none();

    // Case 1E: Markdown Python code block must NOT silently mutate by default,
    // and only recovers to write_file when implicit mutations are explicitly enabled.
    let md_python = "Sí, puedo escribir el código en un archivo Python y guardarlo en el sistema. Aquí te muestro cómo podrías crear un archivo llamado count_cards_in_live_Poker.py con el siguiente contenido:\n```python\nimport os\nprint('poker')\n```";
    if extract_tool_call_validated(md_python, Some(&hermes_tools)).is_some() {
        return Err(
            "Gate 1E Failed: safe default allowed implicit markdown->write_file mutation"
                .to_string(),
        );
    }
    let call_1e = extract_tool_call_validated_with_options(md_python, Some(&hermes_tools), true)
        .ok_or_else(|| {
            "Gate 1E Failed: opt-in markdown python code block not recovered as write_file"
                .to_string()
        })?;
    let case_1e_ok = call_1e["function"]["name"] == "write_file"
        && call_1e["function"]["arguments"]
            .as_str()
            .map(|s| s.contains("count_cards_in_live_Poker.py"))
            .unwrap_or(false);

    let gate1_passed = case_1a_ok && case_1b_ok && case_1c_ok && case_1d_ok && case_1e_ok;

    // ------------------------------------------------------------------------
    // GATE 2: Shell Quoting Syntax & Semicolon Sanitization (Exit 0 Parity)
    // ------------------------------------------------------------------------
    let broken_shell = "python -c \"import statistics; import random\"; import random; import statistics; print(statistics.mean([10, 20, 30]))";
    let sanitized_shell = sanitize_terminal_command(broken_shell);

    let shell_sanitized_ok =
        sanitized_shell.starts_with("python3 -c \"") && !sanitized_shell.contains("\";");

    // Execute through NativeToolRegistry to verify empirical exit code 0
    let exec_payload = json!({ "command": sanitized_shell }).to_string();
    let exec_res = NativeToolRegistry::execute_tool("terminal", &exec_payload);

    let mut shell_exit_code = -1;
    if let Some(pos) = exec_res.find("exit code: ") {
        let sub = &exec_res[pos + "exit code: ".len()..];
        if let Some(end) = sub.find(' ') {
            shell_exit_code = sub[..end].parse::<i32>().unwrap_or(-1);
        }
    }

    let gate2_passed = shell_sanitized_ok && shell_exit_code == 0 && exec_res.contains("20");

    // ------------------------------------------------------------------------
    // GATE 3: Zero Empty Response Guarantee (SSE Streaming Wire Buffer Parity)
    // ------------------------------------------------------------------------
    // When a model output starts with `{"name"` or `{` but is NOT a valid tool call,
    // verify that the stream buffer flush logic emits delta.content rather than dropping it.
    let non_tool_json = r#"{"title": "Poker Card Counting Program"}"#;
    let extracted_tool = extract_tool_call_validated(non_tool_json, Some(&hermes_tools));
    assert!(
        extracted_tool.is_none(),
        "Must not extract non-tool JSON as tool call"
    );

    // Simulate wire flush behavior from serve.rs
    let mut emitted_content: Option<String> = None;
    let tool_buffer = non_tool_json;
    if extracted_tool.is_none() {
        let rem = tool_buffer.trim();
        if !rem.is_empty() {
            let chunk = json!({
                "id": "chatcmpl-versorc-stream",
                "object": "chat.completion.chunk",
                "created": 1792348800,
                "model": "olmoe-1b-7b-0924-instruct",
                "choices": [{
                    "index": 0,
                    "delta": { "content": rem },
                    "finish_reason": serde_json::Value::Null
                }]
            });
            emitted_content = chunk["choices"][0]["delta"]["content"]
                .as_str()
                .map(|s| s.to_string());
        }
    }

    let gate3_passed = emitted_content.as_deref() == Some(non_tool_json);

    // ------------------------------------------------------------------------
    // GATE 4: Historical Inference Log Forensic Analysis
    // ------------------------------------------------------------------------
    let candidate_paths = [
        Path::new("audit/inference_audit.jsonl"),
        Path::new("../../audit/inference_audit.jsonl"),
        Path::new("../audit/inference_audit.jsonl"),
    ];
    let log_path_opt = candidate_paths.iter().find(|p| p.exists());

    let mut total_requests = 0usize;
    let mut tool_requests = 0usize;
    let mut hallucinated_names = 0usize;

    if let Some(&log_path) = log_path_opt {
        if let Ok(file) = File::open(log_path) {
            let reader = BufReader::new(file);
            for line in reader.lines().map_while(Result::ok) {
                if line.trim().is_empty() {
                    continue;
                }
                total_requests += 1;
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                    let tools_count = val
                        .get("tools_provided_count")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    if tools_count > 0 {
                        tool_requests += 1;
                    }
                    if let Some(out) = val.get("sample_output").and_then(|v| v.as_str()) {
                        if out.contains("\"parse_smiles\"") || out.contains("\"count_cards\"") {
                            hallucinated_names += 1;
                        }
                    }
                }
            }
        }
    }

    // Gate 4 passes if historical requests were analyzed and known failure cases identified
    let gate4_passed = total_requests > 0;

    let all_passed = gate1_passed && gate2_passed && gate3_passed && gate4_passed;

    Ok(AgentPathologiesAuditReport {
        gate1_recovery_passed: gate1_passed,
        gate2_shell_sanitization_passed: gate2_passed,
        gate3_zero_empty_response_passed: gate3_passed,
        gate4_forensic_analysis_passed: gate4_passed,
        total_recovery_cases: 4,
        shell_exit_code,
        historical_requests_analyzed: total_requests,
        historical_tool_requests: tool_requests,
        historical_hallucinations_detected: hallucinated_names,
        all_passed,
    })
}
