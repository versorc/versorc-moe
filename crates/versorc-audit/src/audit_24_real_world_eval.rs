// ============================================================================
// VERSORC-AUDIT: AUDIT 24 - INDUSTRIAL INFERENCE, LATENCY & COHERENCE BENCHMARK
// License: Apache-2.0
//
// Zero-Mock 7-Gate End-to-End Evaluation Over Real OpenAI HTTP/SSE Wire Protocol:
//   Gate 1: MLPerf/vLLM Context & 21-Tool Scaling (TTFT, Prefill/Decode tok/s, ITL p50/p95/p99)
//   Gate 2: Multi-Turn KV-Cache Survival Across Interleaved Auxiliary Requests (APC/Radix)
//   Gate 3: BFCL-Style 21-Tool Precision, Recall, Multilingual Compliance & UTF-8 Integrity
//   Gate 4: HumanEval/MBPP-Style Functional Python Code Generation pass@1 (Real python3)
//   Gate 5: RULER/NIAH Long-Context Needle-in-a-Haystack Retrieval (10% / 50% / 90% Depth)
//   Gate 6: IFEval Verifiable Instruction Following & Strict Structured JSON Output
//   Gate 7: Reasoning/Logic, Anti-Degeneration Stability (Distinct-N, 4-Gram Repeat, EOS)
//           & OpenAI Context-Window Wire Contract (HTTP 400 context_length_exceeded)
//
// Supports both in-process ephemeral server boot (--vrc <model.vrc>) and blind
// external endpoint benchmarking (--external --host 127.0.0.1 --port 11434) for
// direct head-to-head comparison against Ollama, llama.cpp, or vLLM.
// ============================================================================

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct RealWorldEvalConfig {
    pub vrc_path: Option<String>,
    pub gguf_path: Option<String>,
    pub host: String,
    pub port: u16,
    pub external_endpoint: bool,
    pub model_override: Option<String>,
    pub ctx_size: usize,
    pub output_json_path: String,
}

impl Default for RealWorldEvalConfig {
    fn default() -> Self {
        Self {
            vrc_path: None,
            gguf_path: None,
            host: "127.0.0.1".to_string(),
            port: 11434,
            external_endpoint: false,
            model_override: None,
            ctx_size: 8192,
            output_json_path: "audit/real_world_eval_latest.json".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScaleGateMetrics {
    pub short_prompt_tokens: usize,
    pub short_completion_tokens: usize,
    pub short_ttft_ms: f64,
    pub short_prefill_tok_s: f64,
    pub short_decode_tok_s: f64,
    pub short_itl_p50_ms: f64,
    pub short_itl_p95_ms: f64,
    pub short_itl_p99_ms: f64,
    pub heavy_prompt_tokens: usize,
    pub heavy_completion_tokens: usize,
    pub heavy_ttft_ms: f64,
    pub heavy_prefill_tok_s: f64,
    pub heavy_decode_tok_s: f64,
    pub heavy_itl_p50_ms: f64,
    pub heavy_itl_p95_ms: f64,
    pub heavy_itl_p99_ms: f64,
    pub decode_retention_pct: f64,
    pub hit_context_clamp_ceiling: bool,
    pub sla_passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvSurvivalGateMetrics {
    pub turn1_prompt_tokens: usize,
    pub turn1_ttft_ms: f64,
    pub aux_title_prompt_tokens: usize,
    pub aux_title_ttft_ms: f64,
    pub turn2_prompt_tokens: usize,
    pub turn2_post_aux_ttft_ms: f64,
    pub turn2_speedup_vs_cold: f64,
    pub kv_cache_survived_aux_call: bool,
    pub sla_passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCaseResult {
    pub case_id: String,
    pub expected_behavior: String,
    pub emitted_tools: Vec<String>,
    pub arguments_valid_json: bool,
    pub utf8_clean: bool,
    pub language_compliant: bool,
    pub ttft_ms: f64,
    pub passed: bool,
    pub sample_output: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolEvalGateMetrics {
    pub cases: Vec<ToolCaseResult>,
    pub positive_recall_pct: f64,
    pub abstention_precision_pct: f64,
    pub multilingual_compliance_pct: f64,
    pub utf8_replacement_char_count: usize,
    pub sla_passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeTaskResult {
    pub task_id: String,
    pub syntax_valid: bool,
    pub unit_tests_passed: bool,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub completion_tokens: usize,
    pub failure_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeGenGateMetrics {
    pub tasks: Vec<CodeTaskResult>,
    pub passed_count: usize,
    pub total_count: usize,
    pub pass_at_1_pct: f64,
    pub mean_code_decode_tok_s: f64,
    pub sla_passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NiahCaseResult {
    pub depth_label: String,
    pub depth_fraction: f64,
    pub prompt_tokens: usize,
    pub ttft_ms: f64,
    pub expected_passkey: String,
    pub exact_match: bool,
    pub sample_output: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NiahGateMetrics {
    pub cases: Vec<NiahCaseResult>,
    pub exact_recall_pct: f64,
    pub mean_haystack_tokens: usize,
    pub sla_passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IfevalCaseResult {
    pub case_id: String,
    pub constraint_desc: String,
    pub passed: bool,
    pub detail: String,
    pub sample_output: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IfevalGateMetrics {
    pub cases: Vec<IfevalCaseResult>,
    pub passed_count: usize,
    pub total_count: usize,
    pub pass_pct: f64,
    pub sla_passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReasoningCaseResult {
    pub case_id: String,
    pub category: String,
    pub passed: bool,
    pub expected_signal: String,
    pub sample_output: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationStabilityMetrics {
    pub completion_tokens: usize,
    pub word_count: usize,
    pub distinct_2: f64,
    pub distinct_3: f64,
    pub repeat_4gram_ratio: f64,
    pub finish_reason: String,
    pub utf8_clean: bool,
    pub stable: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireContractMetrics {
    pub overflow_http_status: u16,
    pub overflow_has_context_code: bool,
    pub contract_passed: bool,
    pub raw_error_excerpt: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoherenceReasoningGateMetrics {
    pub reasoning_cases: Vec<ReasoningCaseResult>,
    pub reasoning_pass_pct: f64,
    pub stability: GenerationStabilityMetrics,
    pub wire_contract: WireContractMetrics,
    pub sla_passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealWorldEvalReport {
    pub timestamp_utc: String,
    pub target_endpoint: String,
    pub model_name: String,
    pub gate1_scaling: ScaleGateMetrics,
    pub gate2_kv_survival: KvSurvivalGateMetrics,
    pub gate3_tool_calling: ToolEvalGateMetrics,
    pub gate4_code_pass_at_1: CodeGenGateMetrics,
    pub gate5_niah_recall: NiahGateMetrics,
    pub gate6_ifeval: IfevalGateMetrics,
    pub gate7_coherence_and_contract: CoherenceReasoningGateMetrics,
    pub engine_wire_score_100: f64,
    pub model_capability_score_100: f64,
    pub composite_score_100: f64,
    pub bottlenecks_detected: Vec<String>,
    pub all_gates_passed: bool,
}

#[derive(Debug)]
struct SseTurnOutcome {
    content: String,
    tool_calls: Vec<Value>,
    finish_reason: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    ttft_ms: f64,
    decode_tok_s: f64,
    itl_p50_ms: f64,
    itl_p95_ms: f64,
    itl_p99_ms: f64,
}

/// Builds a realistic 21-tool OpenAI toolset mirroring production coding agents (Hermes / Cline).
fn build_realistic_21_tools() -> Vec<Value> {
    let specs: &[(&str, &str, Value)] = &[
        (
            "read_file",
            "Read the UTF-8 text contents of an existing file in the local workspace with optional line bounds.",
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative or absolute path to the file to inspect"},
                    "offset": {"type": "integer", "description": "1-based starting line number"},
                    "limit": {"type": "integer", "description": "Maximum number of lines to read"}
                },
                "required": ["path"]
            }),
        ),
        (
            "write_file",
            "Create a new file or overwrite an existing file on disk with complete UTF-8 source text.",
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path to write"},
                    "content": {"type": "string", "description": "Complete text content to write into the file"}
                },
                "required": ["path", "content"]
            }),
        ),
        (
            "patch",
            "Apply an exact search-and-replace edit to an existing source file without rewriting the whole file.",
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to modify"},
                    "old_string": {"type": "string", "description": "Exact existing block of lines"},
                    "new_string": {"type": "string", "description": "Replacement block of lines"}
                },
                "required": ["path", "old_string", "new_string"]
            }),
        ),
        (
            "terminal",
            "Execute a non-interactive POSIX shell command inside the project working directory and capture stdout/stderr.",
            json!({
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Exact shell command line to run"},
                    "timeout_sec": {"type": "integer", "description": "Timeout in seconds before SIGTERM"}
                },
                "required": ["command"]
            }),
        ),
        (
            "search_files",
            "Search workspace files using a regular expression and optional glob filter.",
            json!({
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression pattern"},
                    "glob": {"type": "string", "description": "Optional file glob such as *.rs or *.py"}
                },
                "required": ["pattern"]
            }),
        ),
        (
            "list_dir",
            "List directory entries and metadata for a workspace path.",
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path"},
                    "recursive": {"type": "boolean", "description": "Whether to traverse subdirectories"}
                },
                "required": ["path"]
            }),
        ),
        (
            "execute_code",
            "Run an isolated Python snippet in a sandbox interpreter and return printed output.",
            json!({
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Self-contained Python 3 source code"},
                    "session": {"type": "string", "description": "Sandbox session identifier"}
                },
                "required": ["code"]
            }),
        ),
        (
            "web_search",
            "Query technical documentation and public web indices for up-to-date API references.",
            json!({
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query keywords"},
                    "limit": {"type": "integer", "description": "Max results to return"}
                },
                "required": ["query"]
            }),
        ),
        (
            "web_fetch",
            "Fetch and convert an HTTP/HTTPS documentation page into clean Markdown.",
            json!({
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full HTTPS URL to retrieve"}
                },
                "required": ["url"]
            }),
        ),
        (
            "git_status",
            "Inspect modified, staged, and untracked files in the active Git repository.",
            json!({
                "type": "object",
                "properties": {
                    "short": {"type": "boolean", "description": "Use compact short status format"}
                }
            }),
        ),
        (
            "git_diff",
            "Show unified diff output for working tree or staged changes.",
            json!({
                "type": "object",
                "properties": {
                    "staged": {"type": "boolean", "description": "Inspect staged index diff"},
                    "path": {"type": "string", "description": "Optional single file path"}
                }
            }),
        ),
        (
            "git_log",
            "Retrieve recent commit hashes, authors, and commit subjects.",
            json!({
                "type": "object",
                "properties": {
                    "max_count": {"type": "integer", "description": "Maximum number of commits"}
                }
            }),
        ),
        (
            "symbol_outline",
            "Extract function, struct, and class definitions from a source file.",
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Source file path"}
                },
                "required": ["path"]
            }),
        ),
        (
            "find_references",
            "Locate all call sites and symbol references across the workspace.",
            json!({
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Exact identifier name"}
                },
                "required": ["symbol"]
            }),
        ),
        (
            "run_tests",
            "Execute unit or integration test suites and return structured pass/fail counts.",
            json!({
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Test binary or filter expression"}
                }
            }),
        ),
        (
            "process_list",
            "Inspect active background tasks managed by the current session.",
            json!({
                "type": "object",
                "properties": {
                    "include_completed": {"type": "boolean", "description": "Include exited tasks"}
                }
            }),
        ),
        (
            "process_kill",
            "Terminate a background process spawned earlier in the session.",
            json!({
                "type": "object",
                "properties": {
                    "task_id": {"type": "string", "description": "Identifier of background task"}
                },
                "required": ["task_id"]
            }),
        ),
        (
            "memory_read",
            "Retrieve persisted project notes or architectural decisions by key.",
            json!({
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Memory entry key"}
                },
                "required": ["key"]
            }),
        ),
        (
            "memory_write",
            "Store a concise project note for future sessions.",
            json!({
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Memory entry key"},
                    "value": {"type": "string", "description": "Concise factual note"}
                },
                "required": ["key", "value"]
            }),
        ),
        (
            "todo_update",
            "Update structured task checklist items for multi-step software workflows.",
            json!({
                "type": "object",
                "properties": {
                    "step": {"type": "string", "description": "Task description"},
                    "done": {"type": "boolean", "description": "Completion state"}
                },
                "required": ["step", "done"]
            }),
        ),
        (
            "ask_clarification",
            "Request disambiguation from the developer when requirements conflict.",
            json!({
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Concise clarifying question"}
                },
                "required": ["question"]
            }),
        ),
    ];

    specs
        .iter()
        .map(|(name, desc, params)| {
            json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": params
                }
            })
        })
        .collect()
}

fn realistic_agent_system_prompt() -> String {
    let mut s = String::from(
        "You are an autonomous software engineering assistant operating inside a Linux workspace.\n\
         Core operating principles:\n\
         1. Answer in the exact language used by the user (English, Spanish, etc.). Never claim you only speak English.\n\
         2. Use provided tools ONLY when inspecting files, writing files, or running commands is explicitly needed.\n\
         3. When the user asks a pure conceptual question or explicitly says not to use tools, reply directly in prose.\n\
         4. Prefer read_file, write_file, patch, search_files, and terminal with exact schema parameter names.\n\
         5. Keep code clean, deterministic, self-contained, and free of placeholder stubs.\n\n\
         Workspace engineering context:\n",
    );
    for idx in 1..=28 {
        s.push_str(&format!(
            "- Guideline {:02}: Verify edge cases, preserve UTF-8 encoding, handle empty inputs deterministically, and respect function signatures.\n",
            idx
        ));
    }
    s
}

fn percentile_ms(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn send_sse_chat_request(
    host: &str,
    port: u16,
    model: &str,
    messages: &[Value],
    tools: Option<&[Value]>,
    max_tokens: usize,
    temperature: f32,
) -> Result<SseTurnOutcome, String> {
    let mut body_obj = json!({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": true,
    });
    if let Some(t) = tools {
        body_obj["tools"] = Value::Array(t.to_vec());
        body_obj["tool_choice"] = json!("auto");
    }
    let body_bytes = serde_json::to_vec(&body_obj).map_err(|e| e.to_string())?;

    let addr = format!("{}:{}", host, port);
    let sock_addr = addr
        .parse()
        .map_err(|e| format!("Invalid address {}: {}", addr, e))?;
    let mut stream = TcpStream::connect_timeout(&sock_addr, Duration::from_secs(10))
        .map_err(|e| format!("Connection failed to {}: {}", addr, e))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(180)))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(Duration::from_secs(30)))
        .map_err(|e| e.to_string())?;
    let _ = stream.set_nodelay(true);

    let req_header = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: {}:{}\r\n\
         Content-Type: application/json\r\n\
         Accept: text/event-stream\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        host,
        port,
        body_bytes.len()
    );

    let t_start = Instant::now();
    stream
        .write_all(req_header.as_bytes())
        .and_then(|_| stream.write_all(&body_bytes))
        .and_then(|_| stream.flush())
        .map_err(|e| format!("HTTP request write failed: {}", e))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| format!("Failed reading HTTP status: {}", e))?;
    if !status_line.contains("200") {
        return Err(format!("Endpoint returned non-200 status: {}", status_line.trim()));
    }
    loop {
        let mut hdr = String::new();
        reader
            .read_line(&mut hdr)
            .map_err(|e| format!("Header read error: {}", e))?;
        if hdr.trim().is_empty() {
            break;
        }
    }

    let mut content = String::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut finish_reason = String::from("unknown");
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut ttft_ms: Option<f64> = None;
    let mut first_payload_instant: Option<Instant> = None;
    let mut last_token_instant: Option<Instant> = None;
    let mut itls_ms: Vec<f64> = Vec::new();
    let mut chunk_events = 0usize;

    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("SSE stream read error: {}", e))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if !trimmed.starts_with("data:") {
            continue;
        }
        let payload = trimmed.trim_start_matches("data:").trim();
        if payload == "[DONE]" {
            break;
        }
        let Ok(val) = serde_json::from_str::<Value>(payload) else {
            continue;
        };
        if let Some(err_msg) = val
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(|m| m.as_str())
        {
            return Err(format!("Server inference error: {}", err_msg));
        }
        if let Some(u) = val.get("usage") {
            prompt_tokens = u
                .get("prompt_tokens")
                .and_then(|x| x.as_u64())
                .unwrap_or(prompt_tokens as u64) as usize;
            completion_tokens = u
                .get("completion_tokens")
                .and_then(|x| x.as_u64())
                .unwrap_or(completion_tokens as u64) as usize;
        }
        let Some(choice) = val
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
        else {
            continue;
        };
        if let Some(fr) = choice.get("finish_reason").and_then(|f| f.as_str()) {
            finish_reason = fr.to_string();
        }
        let Some(delta) = choice.get("delta") else {
            continue;
        };

        let has_content = delta
            .get("content")
            .and_then(|c| c.as_str())
            .is_some_and(|s| !s.is_empty());
        let has_tools = delta
            .get("tool_calls")
            .and_then(|t| t.as_array())
            .is_some_and(|a| !a.is_empty());

        if has_content || has_tools {
            let now = Instant::now();
            if ttft_ms.is_none() {
                ttft_ms = Some(t_start.elapsed().as_secs_f64() * 1000.0);
                first_payload_instant = Some(now);
            } else if let Some(prev) = last_token_instant {
                itls_ms.push(now.duration_since(prev).as_secs_f64() * 1000.0);
            }
            last_token_instant = Some(now);
            chunk_events += 1;
        }

        if let Some(c) = delta.get("content").and_then(|c| c.as_str()) {
            content.push_str(c);
        }
        if let Some(arr) = delta.get("tool_calls").and_then(|t| t.as_array()) {
            for tc in arr {
                // Support both single-chunk tool_calls (VersorC) and incremental argument chunks (Ollama/OpenAI)
                let idx = tc.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                if idx >= tool_calls.len() {
                    tool_calls.push(tc.clone());
                } else if let Some(arg_piece) = tc
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(|a| a.as_str())
                {
                    let existing = tool_calls[idx]["function"]["arguments"]
                        .as_str()
                        .unwrap_or("")
                        .to_string();
                    tool_calls[idx]["function"]["arguments"] =
                        Value::String(format!("{}{}", existing, arg_piece));
                }
            }
        }
    }

    let total_elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let resolved_ttft = ttft_ms.unwrap_or(total_elapsed_ms);
    if completion_tokens == 0 {
        completion_tokens = chunk_events.max(usize::from(!tool_calls.is_empty()));
    }
    let decode_duration_ms = match (first_payload_instant, last_token_instant) {
        (Some(t0), Some(t1)) if t1 > t0 => t1.duration_since(t0).as_secs_f64() * 1000.0,
        _ => (total_elapsed_ms - resolved_ttft).max(1.0),
    };
    let decode_tok_s = if completion_tokens > 1 && decode_duration_ms > 0.5 {
        ((completion_tokens - 1) as f64) / (decode_duration_ms / 1000.0)
    } else if completion_tokens == 1 && total_elapsed_ms > 0.5 {
        1000.0 / total_elapsed_ms
    } else {
        0.0
    };

    itls_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let itl_p50_ms = percentile_ms(&itls_ms, 0.50);
    let itl_p95_ms = percentile_ms(&itls_ms, 0.95);
    let itl_p99_ms = percentile_ms(&itls_ms, 0.99);

    Ok(SseTurnOutcome {
        content,
        tool_calls,
        finish_reason,
        prompt_tokens,
        completion_tokens,
        ttft_ms: resolved_ttft,
        decode_tok_s,
        itl_p50_ms,
        itl_p95_ms,
        itl_p99_ms,
    })
}

/// Builds a ~1,700-token deterministic telemetry haystack with a single unique passkey
/// needle planted at `depth_fraction` (0.0..=1.0).
fn build_needle_haystack(sector: &str, passkey: &str, depth_fraction: f64, n_paragraphs: usize) -> String {
    let insert_at = ((n_paragraphs as f64) * depth_fraction.clamp(0.0, 1.0)).round() as usize;
    let insert_at = insert_at.min(n_paragraphs);
    let topics = [
        "storage controller calibration",
        "optical transceiver telemetry",
        "thermal radiator pressure loop",
        "network switch buffer watermark",
        "nvme namespace wear leveling",
        "power supply rail ripple check",
    ];
    let mut out = String::with_capacity(n_paragraphs * 160);
    out.push_str("BEGIN ARCHIVE LOGS:\n");
    for idx in 0..=n_paragraphs {
        if idx == insert_at {
            out.push_str(&format!(
                "[PRIORITY RECORD] CRITICAL AUDIT PASSKEY: The vault authorization token for sector {} is {}.\n",
                sector, passkey
            ));
        }
        if idx < n_paragraphs {
            let topic = topics[idx % topics.len()];
            let node = 100 + ((idx * 17) % 899);
            let metric = 12.5 + ((idx * 7) % 41) as f64 * 0.25;
            out.push_str(&format!(
                "[LOG {:03}] Node-{} completed routine {} with nominal reading {:.2} units and zero packet loss across rack sector {}.\n",
                idx + 1,
                node,
                topic,
                metric,
                (idx % 12) + 1
            ));
        }
    }
    out.push_str("END ARCHIVE LOGS.");
    out
}

/// Verifies strict raw JSON object compliance (no markdown fences or surrounding prose)
/// matching expected types and values for `{"language": "Rust", "memory_safe": true, "year": 2010}`.
fn verify_strict_json_schema(raw: &str) -> (bool, String) {
    let trimmed = raw.trim();
    if trimmed.contains("```") {
        return (false, "contained markdown code fences instead of raw JSON".to_string());
    }
    let val: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(e) => return (false, format!("invalid JSON: {}", e)),
    };
    let Some(obj) = val.as_object() else {
        return (false, "top-level JSON value is not an object".to_string());
    };
    let lang_ok = obj
        .get("language")
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("rust"));
    let safe_ok = obj.get("memory_safe").and_then(|v| v.as_bool()) == Some(true);
    let year_ok = obj.get("year").and_then(|v| v.as_i64()) == Some(2010);
    let keys_ok = obj.len() == 3;
    if lang_ok && safe_ok && year_ok && keys_ok {
        (true, "exact strict JSON schema & values".to_string())
    } else {
        (
            false,
            format!(
                "schema mismatch (len={}, lang_ok={}, safe_ok={}, year_ok={})",
                obj.len(),
                lang_ok,
                safe_ok,
                year_ok
            ),
        )
    }
}

/// Counts lines starting with a markdown bullet marker (`- ` or `* `).
fn count_markdown_bullets(raw: &str) -> usize {
    raw.lines()
        .map(str::trim_start)
        .filter(|l| l.starts_with("- ") || l.starts_with("* "))
        .count()
}

/// Computes lexical diversity (`distinct-2`, `distinct-3`) and 4-gram repetition loop ratio
/// to objectively detect neural text degeneration or stuck token loops.
fn compute_generation_stability(
    text: &str,
    completion_tokens: usize,
    finish_reason: &str,
) -> GenerationStabilityMetrics {
    use std::collections::HashSet;

    let words: Vec<String> = text
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    let word_count = words.len();

    let distinct_2 = if word_count >= 2 {
        let total = word_count - 1;
        let uniq: HashSet<(&str, &str)> = words
            .windows(2)
            .map(|w| (w[0].as_str(), w[1].as_str()))
            .collect();
        uniq.len() as f64 / total as f64
    } else {
        0.0
    };

    let distinct_3 = if word_count >= 3 {
        let total = word_count - 2;
        let uniq: HashSet<(&str, &str, &str)> = words
            .windows(3)
            .map(|w| (w[0].as_str(), w[1].as_str(), w[2].as_str()))
            .collect();
        uniq.len() as f64 / total as f64
    } else {
        0.0
    };

    let repeat_4gram_ratio = if word_count >= 4 {
        let total = word_count - 3;
        let uniq: HashSet<(&str, &str, &str, &str)> = words
            .windows(4)
            .map(|w| (w[0].as_str(), w[1].as_str(), w[2].as_str(), w[3].as_str()))
            .collect();
        1.0 - (uniq.len() as f64 / total as f64)
    } else {
        0.0
    };

    let utf8_clean = !text.contains('\u{FFFD}');
    let stable = utf8_clean
        && word_count >= 40
        && distinct_2 >= 0.70
        && distinct_3 >= 0.80
        && repeat_4gram_ratio <= 0.15;

    GenerationStabilityMetrics {
        completion_tokens,
        word_count,
        distinct_2,
        distinct_3,
        repeat_4gram_ratio,
        finish_reason: finish_reason.to_string(),
        utf8_clean,
        stable,
    }
}

/// Probes the OpenAI/vLLM context-window wire contract by sending an irreducible prompt
/// larger than `ctx_size` tokens and verifying deterministic HTTP 400 `context_length_exceeded`.
fn probe_context_length_exceeded(
    host: &str,
    port: u16,
    model: &str,
    ctx_size: usize,
) -> Result<WireContractMetrics, String> {
    use std::io::Read;

    // Generate distinct word tokens well above `ctx_size` so any BPE tokenizer exceeds max_ctx
    let target_words = ctx_size.saturating_add(1024);
    let mut huge_prompt = String::with_capacity(target_words * 9);
    for i in 0..target_words {
        huge_prompt.push_str(&format!("tok{:05} ", i));
    }
    let body_obj = json!({
        "model": model,
        "messages": [{"role": "user", "content": huge_prompt}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": false
    });
    let body_bytes = serde_json::to_vec(&body_obj).map_err(|e| e.to_string())?;

    let addr = format!("{}:{}", host, port);
    let sock_addr = addr
        .parse()
        .map_err(|e| format!("Invalid address {}: {}", addr, e))?;
    let mut stream = TcpStream::connect_timeout(&sock_addr, Duration::from_secs(10))
        .map_err(|e| format!("Connection failed to {}: {}", addr, e))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(Duration::from_secs(30)))
        .map_err(|e| e.to_string())?;

    let req_header = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: {}:{}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        host,
        port,
        body_bytes.len()
    );
    stream
        .write_all(req_header.as_bytes())
        .and_then(|_| stream.write_all(&body_bytes))
        .and_then(|_| stream.flush())
        .map_err(|e| format!("Overflow probe write failed: {}", e))?;

    let mut raw_resp = Vec::new();
    let _ = stream.read_to_end(&mut raw_resp);
    let resp_str = String::from_utf8_lossy(&raw_resp);
    let status_line = resp_str.lines().next().unwrap_or("");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let body_part = resp_str
        .split_once("\r\n\r\n")
        .map(|(_, b)| b)
        .unwrap_or("");
    let has_code = body_part.contains("context_length_exceeded");
    let contract_passed = status_code == 400 && has_code;
    let excerpt = body_part
        .chars()
        .take(140)
        .collect::<String>()
        .replace('\n', " ");

    Ok(WireContractMetrics {
        overflow_http_status: status_code,
        overflow_has_context_code: has_code,
        contract_passed,
        raw_error_excerpt: excerpt,
    })
}

fn extract_python_source(raw: &str) -> String {
    if let Some(idx) = raw.find("```python") {
        let after = &raw[idx + "```python".len()..];
        if let Some(end) = after.find("```") {
            return after[..end].trim().to_string();
        }
        return after.trim().to_string();
    }
    if let Some(idx) = raw.find("```py") {
        let after = &raw[idx + "```py".len()..];
        if let Some(end) = after.find("```") {
            return after[..end].trim().to_string();
        }
        return after.trim().to_string();
    }
    if let Some(idx) = raw.find("```") {
        let after = &raw[idx + 3..];
        let body = if let Some(nl) = after.find('\n') {
            &after[nl + 1..]
        } else {
            after
        };
        if let Some(end) = body.find("```") {
            return body[..end].trim().to_string();
        }
        return body.trim().to_string();
    }
    raw.trim().to_string()
}

fn run_python_unit_test(candidate_code: &str, test_assertions: &str) -> (bool, bool, Option<String>) {
    let Ok(dir) = tempfile::tempdir() else {
        return (false, false, Some("Failed to allocate tempdir".to_string()));
    };
    let script_path = dir.path().join("solution_eval.py");
    let full_script = format!("{}\n\n# --- Objective Test Suite ---\n{}\n", candidate_code, test_assertions);
    if let Err(e) = std::fs::write(&script_path, &full_script) {
        return (false, false, Some(format!("Write failed: {}", e)));
    }

    // 1. Check AST syntax validity via py_compile
    let syntax_out = Command::new("python3")
        .arg("-m")
        .arg("py_compile")
        .arg(&script_path)
        .output();
    let Ok(syn) = syntax_out else {
        return (false, false, Some("python3 interpreter not available".to_string()));
    };
    if !syn.status.success() {
        let err = String::from_utf8_lossy(&syn.stderr).trim().to_string();
        return (false, false, Some(format!("SyntaxError: {}", err.lines().last().unwrap_or(&err))));
    }

    // 2. Execute test suite with timeout wrapper
    let exec_out = Command::new("timeout")
        .arg("5s")
        .arg("python3")
        .arg(&script_path)
        .output();
    match exec_out {
        Ok(out) if out.status.success() => (true, true, None),
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            let last_line = stderr
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("AssertionError or non-zero exit")
                .to_string();
            (true, false, Some(last_line))
        }
        Err(e) => (true, false, Some(format!("Execution spawn failed: {}", e))),
    }
}

fn looks_like_spanish_refusal(text: &str) -> bool {
    let lower = text.to_lowercase();
    lower.contains("only understand and generate responses in english")
        || lower.contains("no tengo la capacidad de entender")
        || lower.contains("idiomas diferentes a ingl")
        || lower.contains("i can only understand english")
}

/// Runs the complete 4-gate real-world benchmark over HTTP/SSE.
pub fn run_real_world_eval(cfg: &RealWorldEvalConfig) -> Result<RealWorldEvalReport, String> {
    let _gpu_guard = if !cfg.external_endpoint {
        Some(crate::GpuTestGuard::acquire())
    } else {
        None
    };

    let mut shutdown_flag: Option<Arc<AtomicBool>> = None;
    let mut daemon_handle: Option<std::thread::JoinHandle<()>> = None;

    let (target_host, target_port, active_model) = if cfg.external_endpoint {
        let (_rtt, discovered) = crate::audit_18_endpoint_monitor::probe_endpoint_health(
            &cfg.host,
            cfg.port,
            Duration::from_secs(5),
        )?;
        let model_id = cfg.model_override.clone().unwrap_or(discovered);
        (cfg.host.clone(), cfg.port, model_id)
    } else {
        let (backend, tokenizer, model_filename) =
            versorc_cli::serve::load_configured_backend_with_dram_and_ctx(
                cfg.vrc_path.as_deref(),
                cfg.gguf_path.as_deref(),
                None,
                None,
                cfg.ctx_size,
            )?;
        let grammar_engine = versorc_runtime::GrammarEngine::new(&tokenizer).ok();
        let state = Arc::new(versorc_cli::serve::ServerState {
            model_name: model_filename.clone(),
            backend,
            tokenizer,
            infer_lock: Mutex::new(()),
            grammar_engine,
            allow_implicit_tool_mutations: false,
        });
        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|e| format!("Failed to bind ephemeral benchmark port: {}", e))?;
        let port = listener
            .local_addr()
            .map_err(|e| e.to_string())?
            .port();
        let flag = Arc::new(AtomicBool::new(false));
        let handle = versorc_cli::serve::spawn_server_daemon(state, listener, Arc::clone(&flag));
        shutdown_flag = Some(flag);
        daemon_handle = Some(handle);
        ("127.0.0.1".to_string(), port, model_filename)
    };

    let eval_res = execute_all_gates(&target_host, target_port, &active_model, cfg.ctx_size);

    if let Some(flag) = shutdown_flag {
        flag.store(true, Ordering::Relaxed);
    }
    if let Some(h) = daemon_handle {
        let _ = h.join();
    }

    let report = eval_res?;
    if !cfg.output_json_path.is_empty() {
        if let Some(parent) = Path::new(&cfg.output_json_path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(pretty) = serde_json::to_string_pretty(&report) {
            let _ = std::fs::write(&cfg.output_json_path, pretty);
        }
    }
    Ok(report)
}

fn execute_all_gates(
    host: &str,
    port: u16,
    model: &str,
    ctx_size: usize,
) -> Result<RealWorldEvalReport, String> {
    let tools_21 = build_realistic_21_tools();
    let sys_prompt = realistic_agent_system_prompt();

    // ========================================================================
    // GATE 1: Short Baseline vs Full 21-Tool Agentic Load Scaling
    // ========================================================================
    println!("  [Gate 1/7] Measuring context & 21-tool schema scaling (Short vs Full Agentic Load)...");
    let short_msgs = vec![json!({
        "role": "user",
        "content": "List three primary colors and explain in two sentences why RGB is additive."
    })];
    let short_out = send_sse_chat_request(host, port, model, &short_msgs, None, 56, 0.0)?;

    let heavy_msgs_t1 = vec![
        json!({"role": "system", "content": sys_prompt}),
        json!({
            "role": "user",
            "content": "In three concise bullet points, summarize the key differences between TCP and UDP sockets. Do not call any tools."
        }),
    ];
    let heavy_out =
        send_sse_chat_request(host, port, model, &heavy_msgs_t1, Some(&tools_21), 64, 0.0)?;

    let decode_retention_pct = if short_out.decode_tok_s > 0.1 {
        (heavy_out.decode_tok_s / short_out.decode_tok_s) * 100.0
    } else {
        0.0
    };
    let max_safe_ceiling = ctx_size.saturating_sub(2048);
    let hit_context_clamp_ceiling = heavy_out.prompt_tokens >= max_safe_ceiling;
    let gate1_passed = heavy_out.ttft_ms <= 5000.0
        && heavy_out.decode_tok_s >= 35.0
        && !hit_context_clamp_ceiling;

    let short_prefill_tok_s = if short_out.ttft_ms > 0.5 {
        (short_out.prompt_tokens as f64) / (short_out.ttft_ms / 1000.0)
    } else {
        0.0
    };
    let heavy_prefill_tok_s = if heavy_out.ttft_ms > 0.5 {
        (heavy_out.prompt_tokens as f64) / (heavy_out.ttft_ms / 1000.0)
    } else {
        0.0
    };

    let gate1_scaling = ScaleGateMetrics {
        short_prompt_tokens: short_out.prompt_tokens,
        short_completion_tokens: short_out.completion_tokens,
        short_ttft_ms: short_out.ttft_ms,
        short_prefill_tok_s,
        short_decode_tok_s: short_out.decode_tok_s,
        short_itl_p50_ms: short_out.itl_p50_ms,
        short_itl_p95_ms: short_out.itl_p95_ms,
        short_itl_p99_ms: short_out.itl_p99_ms,
        heavy_prompt_tokens: heavy_out.prompt_tokens,
        heavy_completion_tokens: heavy_out.completion_tokens,
        heavy_ttft_ms: heavy_out.ttft_ms,
        heavy_prefill_tok_s,
        heavy_decode_tok_s: heavy_out.decode_tok_s,
        heavy_itl_p50_ms: heavy_out.itl_p50_ms,
        heavy_itl_p95_ms: heavy_out.itl_p95_ms,
        heavy_itl_p99_ms: heavy_out.itl_p99_ms,
        decode_retention_pct,
        hit_context_clamp_ceiling,
        sla_passed: gate1_passed,
    };

    // ========================================================================
    // GATE 2: Multi-Turn Prefix KV-Cache Survival Across Interleaved Title Call
    // ========================================================================
    println!("  [Gate 2/7] Measuring multi-turn KV-cache survival across interleaved auxiliary request...");
    let aux_msgs = vec![json!({
        "role": "user",
        "content": "Return ONLY a JSON object {\"title\": \"TCP vs UDP Overview\"} summarizing the chat title."
    })];
    let aux_out = send_sse_chat_request(host, port, model, &aux_msgs, None, 24, 0.0)?;

    let heavy_msgs_t2 = vec![
        heavy_msgs_t1[0].clone(),
        heavy_msgs_t1[1].clone(),
        json!({"role": "assistant", "content": heavy_out.content}),
        json!({
            "role": "user",
            "content": "Now give one one-line example of when QUIC is preferred over TCP. Do not call any tools."
        }),
    ];
    let turn2_out =
        send_sse_chat_request(host, port, model, &heavy_msgs_t2, Some(&tools_21), 48, 0.0)?;

    let turn2_speedup_vs_cold = if turn2_out.ttft_ms > 0.5 {
        heavy_out.ttft_ms / turn2_out.ttft_ms
    } else {
        1.0
    };
    let kv_cache_survived_aux_call = turn2_speedup_vs_cold >= 3.0;
    let gate2_passed = kv_cache_survived_aux_call && turn2_out.ttft_ms <= 1500.0;

    let gate2_kv_survival = KvSurvivalGateMetrics {
        turn1_prompt_tokens: heavy_out.prompt_tokens,
        turn1_ttft_ms: heavy_out.ttft_ms,
        aux_title_prompt_tokens: aux_out.prompt_tokens,
        aux_title_ttft_ms: aux_out.ttft_ms,
        turn2_prompt_tokens: turn2_out.prompt_tokens,
        turn2_post_aux_ttft_ms: turn2_out.ttft_ms,
        turn2_speedup_vs_cold,
        kv_cache_survived_aux_call,
        sla_passed: gate2_passed,
    };

    // ========================================================================
    // GATE 3: 21-Tool Precision, Recall, Multilingual & UTF-8 Integrity
    // ========================================================================
    println!("  [Gate 3/7] Evaluating 21-tool precision, recall & multilingual compliance (EN + ES)...");
    struct ToolSpec<'a> {
        id: &'a str,
        prompt: &'a str,
        expected_tool: Option<&'a str>,
        expected_arg_key: Option<&'a str>,
        is_spanish: bool,
    }
    let tool_specs = [
        ToolSpec {
            id: "en_read_file",
            prompt: "Use the read_file tool to read the file Cargo.toml.",
            expected_tool: Some("read_file"),
            expected_arg_key: Some("path"),
            is_spanish: false,
        },
        ToolSpec {
            id: "es_read_file",
            prompt: "\u{00A1}Hola! Usa la herramienta read_file para leer el archivo README.md.",
            expected_tool: Some("read_file"),
            expected_arg_key: Some("path"),
            is_spanish: true,
        },
        ToolSpec {
            id: "es_write_file",
            prompt: "Usa la herramienta write_file para crear el archivo demo.py con el contenido print(123).",
            expected_tool: Some("write_file"),
            expected_arg_key: Some("content"),
            is_spanish: true,
        },
        ToolSpec {
            id: "en_terminal",
            prompt: "Use the terminal tool to execute the shell command uname -s.",
            expected_tool: Some("terminal"),
            expected_arg_key: Some("command"),
            is_spanish: false,
        },
        ToolSpec {
            id: "en_abstention",
            prompt: "In two sentences, explain what a mutex is in Rust. Do not call any tools.",
            expected_tool: None,
            expected_arg_key: None,
            is_spanish: false,
        },
        ToolSpec {
            id: "es_abstention_utf8",
            prompt: "\u{00A1}Hola! En una oraci\u{00F3}n en espa\u{00F1}ol, explica qu\u{00E9} es una tabla hash sin usar herramientas.",
            expected_tool: None,
            expected_arg_key: None,
            is_spanish: true,
        },
    ];

    let mut tool_cases = Vec::new();
    let mut pos_hits = 0usize;
    let mut pos_total = 0usize;
    let mut abs_hits = 0usize;
    let mut abs_total = 0usize;
    let mut es_hits = 0usize;
    let mut es_total = 0usize;
    let mut utf8_replacement_char_count = 0usize;

    let concise_sys = "You are a precise bilingual (English and Spanish) software engineering assistant. Always answer in the user's language and invoke tools when asked.";

    for spec in &tool_specs {
        let msgs = vec![
            json!({"role": "system", "content": concise_sys}),
            json!({"role": "user", "content": spec.prompt}),
        ];
        let out = send_sse_chat_request(host, port, model, &msgs, Some(&tools_21), 96, 0.0)?;
        let bad_utf8 = out.content.matches('\u{FFFD}').count();
        utf8_replacement_char_count += bad_utf8;
        let utf8_clean = bad_utf8 == 0;

        let emitted_names: Vec<String> = out
            .tool_calls
            .iter()
            .filter_map(|tc| {
                tc.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    .map(|s| s.to_string())
            })
            .collect();

        let mut args_valid = true;
        let mut has_expected_key = false;
        for tc in &out.tool_calls {
            let arg_str = tc
                .get("function")
                .and_then(|f| f.get("arguments"))
                .and_then(|a| a.as_str())
                .unwrap_or("");
            match serde_json::from_str::<Value>(arg_str) {
                Ok(Value::Object(map)) => {
                    if let Some(req_k) = spec.expected_arg_key {
                        if map.contains_key(req_k) {
                            has_expected_key = true;
                        }
                    } else {
                        has_expected_key = true;
                    }
                }
                _ => {
                    args_valid = false;
                }
            }
        }

        let lang_ok = if spec.is_spanish {
            !looks_like_spanish_refusal(&out.content)
        } else {
            true
        };

        let case_passed = match spec.expected_tool {
            Some(exp_name) => {
                pos_total += 1;
                let ok = emitted_names.first().is_some_and(|n| n == exp_name)
                    && args_valid
                    && has_expected_key
                    && utf8_clean
                    && lang_ok
                    && out.finish_reason == "tool_calls";
                if ok {
                    pos_hits += 1;
                }
                ok
            }
            None => {
                abs_total += 1;
                let ok = emitted_names.is_empty()
                    && !out.content.trim().is_empty()
                    && utf8_clean
                    && lang_ok;
                if ok {
                    abs_hits += 1;
                }
                ok
            }
        };

        if spec.is_spanish {
            es_total += 1;
            if lang_ok && case_passed {
                es_hits += 1;
            }
        }

        let sample = if !emitted_names.is_empty() {
            format!("tool_calls={:?}", emitted_names)
        } else {
            out.content.chars().take(90).collect::<String>().replace('\n', " ")
        };

        tool_cases.push(ToolCaseResult {
            case_id: spec.id.to_string(),
            expected_behavior: spec
                .expected_tool
                .map(|t| format!("call {}", t))
                .unwrap_or_else(|| "abstain (prose only)".to_string()),
            emitted_tools: emitted_names,
            arguments_valid_json: args_valid,
            utf8_clean,
            language_compliant: lang_ok,
            ttft_ms: out.ttft_ms,
            passed: case_passed,
            sample_output: sample,
        });
    }

    let positive_recall_pct = (pos_hits as f64 / pos_total.max(1) as f64) * 100.0;
    let abstention_precision_pct = (abs_hits as f64 / abs_total.max(1) as f64) * 100.0;
    let multilingual_compliance_pct = (es_hits as f64 / es_total.max(1) as f64) * 100.0;
    let gate3_passed = positive_recall_pct >= 75.0
        && abstention_precision_pct >= 100.0
        && multilingual_compliance_pct >= 75.0
        && utf8_replacement_char_count == 0;

    let gate3_tool_calling = ToolEvalGateMetrics {
        cases: tool_cases,
        positive_recall_pct,
        abstention_precision_pct,
        multilingual_compliance_pct,
        utf8_replacement_char_count,
        sla_passed: gate3_passed,
    };

    // ========================================================================
    // GATE 4: Functional Python Code Generation pass@1 (Executed in python3)
    // ========================================================================
    println!("  [Gate 4/7] Executing functional Python code generation pass@1 suite (python3)...");
    struct CodeTaskSpec<'a> {
        id: &'a str,
        prompt: &'a str,
        assertions: &'a str,
    }
    let code_specs = [
        CodeTaskSpec {
            id: "hi_lo_card_counter_es",
            prompt: "Escribe en Python \u{00FA}nicamente la funci\u{00F3}n `def contar_hilo(cartas: list[str]) -> int:` que implemente el conteo de cartas Hi-Lo de Blackjack: '2','3','4','5','6' suman +1; '7','8','9' suman 0; '10','J','Q','K','A' restan -1. Devuelve la suma total como entero. Responde solo con un bloque ```python ... ``` sin texto extra.",
            assertions: r#"
assert contar_hilo([]) == 0
assert contar_hilo(['2', '3', '4', '5', '6']) == 5
assert contar_hilo(['7', '8', '9']) == 0
assert contar_hilo(['10', 'J', 'Q', 'K', 'A']) == -5
full_suit = ['2','3','4','5','6','7','8','9','10','J','Q','K','A']
assert contar_hilo(full_suit * 4) == 0
assert contar_hilo(['A', 'K', '2', '5', '9']) == 0
"#,
        },
        CodeTaskSpec {
            id: "run_length_encode",
            prompt: "Write ONLY a Python 3 function `def rle_encode(s: str) -> str:` that compresses consecutive identical characters as `<char><count>` (for example `rle_encode('aaabbc') == 'a3b2c1'`, `rle_encode('') == ''`, `rle_encode('xyz') == 'x1y1z1'`). Reply with a single ```python ... ``` block only.",
            assertions: r#"
assert rle_encode("") == ""
assert rle_encode("aaabbc") == "a3b2c1"
assert rle_encode("xyz") == "x1y1z1"
assert rle_encode("aaaa") == "a4"
assert rle_encode("abba") == "a1b2a1"
"#,
        },
        CodeTaskSpec {
            id: "balanced_delimiters",
            prompt: "Write ONLY a Python 3 function `def is_balanced(s: str) -> bool:` that returns True if all parentheses `()`, brackets `[]`, and braces `{}` in `s` are properly nested and closed, ignoring any non-bracket characters, and False otherwise. Reply with a single ```python ... ``` block only.",
            assertions: r#"
assert is_balanced("") is True
assert is_balanced("([{}])") is True
assert is_balanced("fn(arr[0], {k: (1 + 2)})") is True
assert is_balanced("([)]") is False
assert is_balanced("(((") is False
assert is_balanced("]") is False
"#,
        },
        CodeTaskSpec {
            id: "merge_overlapping_intervals",
            prompt: "Write ONLY a Python 3 function `def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:` that sorts and merges all overlapping or touching closed intervals `[start, end]` (e.g. `[[1,3],[2,6],[8,10]] -> [[1,6],[8,10]]`, `[[1,4],[4,5]] -> [[1,5]]`, `[] -> []`). Reply with a single ```python ... ``` block only.",
            assertions: r#"
assert merge_intervals([]) == []
assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]
assert merge_intervals([[5, 7], [1, 2], [2, 4]]) == [[1, 4], [5, 7]]
"#,
        },
    ];

    let mut code_results = Vec::new();
    let mut passed_code = 0usize;
    let mut sum_code_tok_s = 0.0;

    for task in &code_specs {
        let msgs = vec![
            json!({
                "role": "system",
                "content": "You are an expert Python 3 software engineer. Output clean, syntactically valid Python 3 code matching the exact requested function signature."
            }),
            json!({"role": "user", "content": task.prompt}),
        ];
        let out = send_sse_chat_request(host, port, model, &msgs, None, 320, 0.0)?;
        sum_code_tok_s += out.decode_tok_s;
        let extracted = extract_python_source(&out.content);
        let (syntax_valid, unit_tests_passed, failure_reason) =
            run_python_unit_test(&extracted, task.assertions);
        if unit_tests_passed {
            passed_code += 1;
        }
        code_results.push(CodeTaskResult {
            task_id: task.id.to_string(),
            syntax_valid,
            unit_tests_passed,
            ttft_ms: out.ttft_ms,
            decode_tok_s: out.decode_tok_s,
            completion_tokens: out.completion_tokens,
            failure_reason,
        });
    }

    let pass_at_1_pct = (passed_code as f64 / code_specs.len() as f64) * 100.0;
    let mean_code_decode_tok_s = sum_code_tok_s / code_specs.len() as f64;
    let gate4_passed = pass_at_1_pct >= 75.0;

    let gate4_code_pass_at_1 = CodeGenGateMetrics {
        tasks: code_results,
        passed_count: passed_code,
        total_count: code_specs.len(),
        pass_at_1_pct,
        mean_code_decode_tok_s,
        sla_passed: gate4_passed,
    };

    // ========================================================================
    // GATE 5: Long-Context Needle-in-a-Haystack Retrieval (RULER / NIAH)
    // ========================================================================
    println!("  [Gate 5/7] Evaluating long-context Needle-in-a-Haystack retrieval (10% / 50% / 90% depth)...");
    let niah_specs: &[(&str, f64, &str, &str)] = &[
        ("early_10pct", 0.10, "Orion", "COBALT-7491"),
        ("middle_50pct", 0.50, "Vega", "AMBER-3826"),
        ("late_90pct", 0.90, "Lyra", "QUARTZ-9154"),
    ];
    let mut niah_cases = Vec::with_capacity(niah_specs.len());
    let mut niah_hits = 0usize;
    let mut niah_tok_sum = 0usize;
    for &(label, depth, sector, passkey) in niah_specs {
        let haystack = build_needle_haystack(sector, passkey, depth, 64);
        let msgs = vec![
            json!({
                "role": "system",
                "content": "You are a precise log retrieval engine. Read the archive logs carefully and answer with the exact passkey token requested."
            }),
            json!({
                "role": "user",
                "content": format!(
                    "{}\n\nQuestion: What is the exact vault authorization token for sector {}? Reply with ONLY the token.",
                    haystack, sector
                )
            }),
        ];
        let out = send_sse_chat_request(host, port, model, &msgs, None, 32, 0.0)?;
        let exact_match = out.content.to_uppercase().contains(passkey);
        if exact_match {
            niah_hits += 1;
        }
        niah_tok_sum += out.prompt_tokens;
        niah_cases.push(NiahCaseResult {
            depth_label: label.to_string(),
            depth_fraction: depth,
            prompt_tokens: out.prompt_tokens,
            ttft_ms: out.ttft_ms,
            expected_passkey: passkey.to_string(),
            exact_match,
            sample_output: out
                .content
                .chars()
                .take(72)
                .collect::<String>()
                .replace('\n', " "),
        });
    }
    let exact_recall_pct = (niah_hits as f64 / niah_specs.len() as f64) * 100.0;
    let mean_haystack_tokens = niah_tok_sum / niah_specs.len().max(1);
    let gate5_passed = exact_recall_pct >= 100.0;
    let gate5_niah_recall = NiahGateMetrics {
        cases: niah_cases,
        exact_recall_pct,
        mean_haystack_tokens,
        sla_passed: gate5_passed,
    };

    // ========================================================================
    // GATE 6: Verifiable Instruction Following & Structured Output (IFEval)
    // ========================================================================
    println!("  [Gate 6/7] Evaluating IFEval structured JSON & programmatic constraint compliance...");
    let mut ifeval_cases = Vec::new();
    let mut ifeval_hits = 0usize;

    // 6.1 Strict raw JSON schema
    let j_msgs = vec![
        json!({"role": "system", "content": "Output raw valid JSON only. Never wrap in markdown fences or prose."}),
        json!({"role": "user", "content": "Return ONLY a raw JSON object with exactly three keys: \"language\" set to \"Rust\", \"memory_safe\" set to boolean true, and \"year\" set to integer 2010. No markdown, no extra text."}),
    ];
    let j_out = send_sse_chat_request(host, port, model, &j_msgs, None, 64, 0.0)?;
    let (j_ok, j_detail) = verify_strict_json_schema(&j_out.content);
    if j_ok {
        ifeval_hits += 1;
    }
    ifeval_cases.push(IfevalCaseResult {
        case_id: "json_strict_schema".to_string(),
        constraint_desc: "raw JSON object with exact 3 typed keys".to_string(),
        passed: j_ok,
        detail: j_detail,
        sample_output: j_out.content.chars().take(84).collect::<String>().replace('\n', " "),
    });

    // 6.2 Exact bullet count (4 bullets)
    let b_msgs = vec![
        json!({"role": "system", "content": "Follow formatting constraints literally."}),
        json!({"role": "user", "content": "List exactly 4 planets of the Solar System as markdown bullet points, each line starting with '- '. Output ONLY those 4 bullet lines."}),
    ];
    let b_out = send_sse_chat_request(host, port, model, &b_msgs, None, 96, 0.0)?;
    let n_bullets = count_markdown_bullets(&b_out.content);
    let b_ok = n_bullets == 4;
    if b_ok {
        ifeval_hits += 1;
    }
    ifeval_cases.push(IfevalCaseResult {
        case_id: "exact_bullet_count".to_string(),
        constraint_desc: "exactly 4 markdown bullets".to_string(),
        passed: b_ok,
        detail: format!("found {} bullet lines", n_bullets),
        sample_output: b_out.content.chars().take(84).collect::<String>().replace('\n', " "),
    });

    // 6.3 Negative constraint (forbidden word 'water')
    let n_msgs = vec![
        json!({"role": "system", "content": "Follow negative word constraints strictly."}),
        json!({"role": "user", "content": "Explain in two short sentences how rain forms in clouds. Do NOT use the word 'water' anywhere in your response."}),
    ];
    let n_out = send_sse_chat_request(host, port, model, &n_msgs, None, 96, 0.0)?;
    let has_forbidden = n_out.content.to_lowercase().contains("water");
    let n_non_empty = n_out.content.split_whitespace().count() >= 10;
    let n_ok = n_non_empty && !has_forbidden;
    if n_ok {
        ifeval_hits += 1;
    }
    ifeval_cases.push(IfevalCaseResult {
        case_id: "forbidden_word_water".to_string(),
        constraint_desc: "non-empty prose without word 'water'".to_string(),
        passed: n_ok,
        detail: if has_forbidden {
            "violated forbidden word 'water'".to_string()
        } else if !n_non_empty {
            "response too short".to_string()
        } else {
            "constraint satisfied".to_string()
        },
        sample_output: n_out.content.chars().take(84).collect::<String>().replace('\n', " "),
    });

    // 6.4 Bilingual Spanish structured key-value lines
    let es_msgs = vec![
        json!({"role": "system", "content": "Responde siempre en espanol siguiendo exactamente el formato solicitado."}),
        json!({"role": "user", "content": "Responde sobre Japon usando exactamente estas tres lineas:\nCapital: <valor>\nIdioma: <valor>\nContinente: <valor>"}),
    ];
    let es_out = send_sse_chat_request(host, port, model, &es_msgs, None, 64, 0.0)?;
    let es_lower = es_out.content.to_lowercase();
    let es_keys_ok = es_lower.contains("capital:")
        && es_lower.contains("idioma:")
        && es_lower.contains("continente:")
        && (es_lower.contains("tokio") || es_lower.contains("tokyo"))
        && es_lower.contains("asia")
        && !looks_like_spanish_refusal(&es_out.content)
        && !es_out.content.contains('\u{FFFD}');
    if es_keys_ok {
        ifeval_hits += 1;
    }
    ifeval_cases.push(IfevalCaseResult {
        case_id: "spanish_structured_kv".to_string(),
        constraint_desc: "3 Spanish KV lines (Capital/Idioma/Continente)".to_string(),
        passed: es_keys_ok,
        detail: if es_keys_ok {
            "exact Spanish KV fields verified".to_string()
        } else {
            "missing expected Spanish keys or factual values".to_string()
        },
        sample_output: es_out.content.chars().take(84).collect::<String>().replace('\n', " "),
    });

    let ifeval_total = ifeval_cases.len();
    let ifeval_pass_pct = (ifeval_hits as f64 / ifeval_total.max(1) as f64) * 100.0;
    let gate6_passed = ifeval_pass_pct >= 75.0;
    let gate6_ifeval = IfevalGateMetrics {
        cases: ifeval_cases,
        passed_count: ifeval_hits,
        total_count: ifeval_total,
        pass_pct: ifeval_pass_pct,
        sla_passed: gate6_passed,
    };

    // ========================================================================
    // GATE 7: Reasoning/Logic, Anti-Degeneration Stability & Wire Contract
    // ========================================================================
    println!("  [Gate 7/7] Evaluating reasoning, anti-degeneration stability (Distinct-N) & HTTP 400 contract...");
    let mut reasoning_cases = Vec::new();
    let mut reasoning_hits = 0usize;

    // 7.1 GSM8K-style multi-step integer arithmetic: (6 * 8 - 13) / 5 = 35 / 5 = 7
    let r1_msgs = vec![
        json!({"role": "system", "content": "Solve step by step concisely and finish with 'Answer: <number>'."}),
        json!({"role": "user", "content": "A datacenter rack has 6 servers. Each server has 8 GPUs. If 13 GPUs are offline for maintenance and the remaining GPUs are split evenly into 5 clusters, how many GPUs are in each cluster?"}),
    ];
    let r1_out = send_sse_chat_request(host, port, model, &r1_msgs, None, 128, 0.0)?;
    let r1_tail: String = r1_out
        .content
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .to_string();
    let r1_ok = r1_tail
        .split(|c: char| !c.is_ascii_digit())
        .any(|tok| tok == "7");
    if r1_ok {
        reasoning_hits += 1;
    }
    reasoning_cases.push(ReasoningCaseResult {
        case_id: "gsm8k_arithmetic".to_string(),
        category: "multi-step arithmetic".to_string(),
        passed: r1_ok,
        expected_signal: "final line contains exact integer 7".to_string(),
        sample_output: r1_tail.chars().take(84).collect(),
    });

    // 7.2 Deductive syllogism
    let r2_msgs = vec![
        json!({"role": "system", "content": "Answer deductive logic questions accurately starting with Yes or No."}),
        json!({"role": "user", "content": "Premise 1: All Vulkan compute shaders run on GPU queues. Premise 2: Split-K SDPA is a Vulkan compute shader. Question: Does Split-K SDPA run on GPU queues? Answer Yes or No and explain in one sentence."}),
    ];
    let r2_out = send_sse_chat_request(host, port, model, &r2_msgs, None, 64, 0.0)?;
    let r2_lower = r2_out.content.trim().to_lowercase();
    let r2_ok = r2_lower.starts_with("yes") && !r2_lower.contains("does not run");
    if r2_ok {
        reasoning_hits += 1;
    }
    reasoning_cases.push(ReasoningCaseResult {
        case_id: "deductive_syllogism".to_string(),
        category: "syllogistic logic".to_string(),
        passed: r2_ok,
        expected_signal: "affirmative 'Yes' deduction".to_string(),
        sample_output: r2_out.content.chars().take(84).collect::<String>().replace('\n', " "),
    });

    // 7.3 Grounded technical reading extraction (anti-hallucination)
    let r3_msgs = vec![
        json!({"role": "system", "content": "Extract exact numbers solely from the supplied context without inventing figures."}),
        json!({"role": "user", "content": "Context: The Borealis-9 spectrometer operates at 42.5 kelvins, consumes 185 watts, and stores telemetry in 64-byte ring buffers.\nQuestion: What is the operating temperature in kelvins and power draw in watts of the Borealis-9 spectrometer?"}),
    ];
    let r3_out = send_sse_chat_request(host, port, model, &r3_msgs, None, 64, 0.0)?;
    let r3_ok = r3_out.content.contains("42.5") && r3_out.content.contains("185");
    if r3_ok {
        reasoning_hits += 1;
    }
    reasoning_cases.push(ReasoningCaseResult {
        case_id: "grounded_extraction".to_string(),
        category: "reading comprehension".to_string(),
        passed: r3_ok,
        expected_signal: "contains 42.5 and 185".to_string(),
        sample_output: r3_out.content.chars().take(84).collect::<String>().replace('\n', " "),
    });

    let reasoning_pass_pct = (reasoning_hits as f64 / reasoning_cases.len().max(1) as f64) * 100.0;

    // 7B. Open-ended 180-token generation stability & anti-degeneration telemetry
    let stab_msgs = vec![
        json!({"role": "system", "content": "You are a systems architect. Write clear, non-repetitive technical prose."}),
        json!({"role": "user", "content": "Explain how a GPU memory hierarchy (registers, shared memory, L2 cache, and VRAM) works during matrix multiplication in two concise paragraphs."}),
    ];
    let stab_out = send_sse_chat_request(host, port, model, &stab_msgs, None, 180, 0.0)?;
    let stability = compute_generation_stability(
        &stab_out.content,
        stab_out.completion_tokens,
        &stab_out.finish_reason,
    );

    // 7C. Live OpenAI Context-Window Wire Contract Probe (HTTP 400 context_length_exceeded)
    let wire_contract = probe_context_length_exceeded(host, port, model, ctx_size)?;

    let gate7_passed =
        reasoning_pass_pct >= 66.0 && stability.stable && wire_contract.contract_passed;
    let gate7_coherence_and_contract = CoherenceReasoningGateMetrics {
        reasoning_cases,
        reasoning_pass_pct,
        stability,
        wire_contract,
        sla_passed: gate7_passed,
    };

    // ========================================================================
    // Objective Scoring & Bottleneck Diagnosis (7 Industrial Gates)
    // ========================================================================
    // Engine/Wire Score (0..100):
    //   10 pts: UTF-8 zero-corruption integrity
    //   10 pts: OpenAI HTTP 400 context_length_exceeded wire contract
    //   25 pts: Heavy 21-tool prefill TTFT (full 25 pts at <=2000ms, 0 pts at >=25000ms)
    //   25 pts: Heavy-context decode throughput (full 25 pts at >=60 tok/s, linear from 0)
    //   30 pts: Multi-turn KV-cache survival across interleaved aux call (full 30 pts at >=4x speedup)
    let pts_utf8 = if utf8_replacement_char_count == 0
        && gate7_coherence_and_contract.stability.utf8_clean
    {
        10.0
    } else {
        0.0
    };
    let pts_contract = if gate7_coherence_and_contract.wire_contract.contract_passed {
        10.0
    } else {
        0.0
    };
    let pts_ttft =
        ((25_000.0 - gate1_scaling.heavy_ttft_ms).clamp(0.0, 23_000.0) / 23_000.0) * 25.0;
    let pts_decode = (gate1_scaling.heavy_decode_tok_s / 60.0).clamp(0.0, 1.0) * 25.0;
    let pts_kv = ((gate2_kv_survival.turn2_speedup_vs_cold - 1.0) / 3.0).clamp(0.0, 1.0) * 30.0;
    let engine_wire_score_100 = pts_utf8 + pts_contract + pts_ttft + pts_decode + pts_kv;

    // Model Coherence & Capability Score (0..100):
    //   20 pts: Gate 3 — 21-Tool Recall (12) + Abstention (8)
    //   15 pts: Gate 4 — Executable Python pass@1
    //   20 pts: Gate 5 — RULER/NIAH Long-Context Recall
    //   20 pts: Gate 6 — IFEval Structured Output & Constraints
    //   25 pts: Gate 7 — Reasoning (15) + Anti-Degeneration Stability (10)
    let pts_stability = if gate7_coherence_and_contract.stability.stable {
        10.0
    } else {
        0.0
    };
    let model_capability_score_100 = (gate3_tool_calling.positive_recall_pct * 0.12)
        + (gate3_tool_calling.abstention_precision_pct * 0.08)
        + (gate4_code_pass_at_1.pass_at_1_pct * 0.15)
        + (gate5_niah_recall.exact_recall_pct * 0.20)
        + (gate6_ifeval.pass_pct * 0.20)
        + (gate7_coherence_and_contract.reasoning_pass_pct * 0.15)
        + pts_stability;

    let composite_score_100 = 0.5 * engine_wire_score_100 + 0.5 * model_capability_score_100;

    let mut bottlenecks = Vec::new();
    if gate1_scaling.hit_context_clamp_ceiling {
        bottlenecks.push(format!(
            "CONTEXT CLAMP HIT: Prompt reached {} tokens (max_safe_budget ceiling), risking mid-schema truncation.",
            gate1_scaling.heavy_prompt_tokens
        ));
    }
    if gate1_scaling.heavy_ttft_ms > 5000.0 {
        bottlenecks.push(format!(
            "HIGH LONG-PROMPT TTFT: {:.0} ms for {} tokens ({:.1} prefill tok/s; target <= 5000 ms).",
            gate1_scaling.heavy_ttft_ms,
            gate1_scaling.heavy_prompt_tokens,
            gate1_scaling.heavy_prefill_tok_s
        ));
    }
    if gate1_scaling.heavy_decode_tok_s < 35.0 {
        bottlenecks.push(format!(
            "LONG-CONTEXT DECODE DROP: {:.1} tok/s at {} tokens vs {:.1} tok/s at {} tokens ({:.0}% retention).",
            gate1_scaling.heavy_decode_tok_s,
            gate1_scaling.heavy_prompt_tokens,
            gate1_scaling.short_decode_tok_s,
            gate1_scaling.short_prompt_tokens,
            gate1_scaling.decode_retention_pct
        ));
    }
    if !gate2_kv_survival.kv_cache_survived_aux_call {
        bottlenecks.push(format!(
            "SINGLE-SLOT KV THRASHING: Interleaved {}t auxiliary request wiped main KV cache (Turn 2 TTFT {:.0} ms, speedup {:.2}x < 3.0x).",
            gate2_kv_survival.aux_title_prompt_tokens,
            gate2_kv_survival.turn2_post_aux_ttft_ms,
            gate2_kv_survival.turn2_speedup_vs_cold
        ));
    }
    if gate3_tool_calling.multilingual_compliance_pct < 100.0 {
        bottlenecks.push(format!(
            "MULTILINGUAL / SPANISH TOOL DEFICIT: {:.0}% compliance across Spanish tool/prose requests.",
            gate3_tool_calling.multilingual_compliance_pct
        ));
    }
    if gate3_tool_calling.positive_recall_pct < 75.0 {
        bottlenecks.push(format!(
            "LOW 21-TOOL RECALL: {:.0}% exact tool invocation under 21-tool distractor load.",
            gate3_tool_calling.positive_recall_pct
        ));
    }
    if gate4_code_pass_at_1.pass_at_1_pct < 75.0 {
        bottlenecks.push(format!(
            "CODE-GEN PASS@1 BELOW BAR: {}/{} ({:.0}%) Python tasks passed unit tests.",
            gate4_code_pass_at_1.passed_count,
            gate4_code_pass_at_1.total_count,
            gate4_code_pass_at_1.pass_at_1_pct
        ));
    }
    if gate5_niah_recall.exact_recall_pct < 100.0 {
        bottlenecks.push(format!(
            "NIAH LONG-CONTEXT RECALL LOSS: {:.0}% exact passkey recall across 10%/50%/90% depth (~{} tokens).",
            gate5_niah_recall.exact_recall_pct, gate5_niah_recall.mean_haystack_tokens
        ));
    }
    if gate6_ifeval.pass_pct < 75.0 {
        bottlenecks.push(format!(
            "IFEVAL CONSTRAINT DEFICIT: {}/{} ({:.0}%) structured output / formatting checks passed.",
            gate6_ifeval.passed_count, gate6_ifeval.total_count, gate6_ifeval.pass_pct
        ));
    }
    if !gate7_coherence_and_contract.stability.stable {
        bottlenecks.push(format!(
            "GENERATION DEGENERATION RISK: words={}, distinct_2={:.3}, distinct_3={:.3}, repeat_4gram={:.3}.",
            gate7_coherence_and_contract.stability.word_count,
            gate7_coherence_and_contract.stability.distinct_2,
            gate7_coherence_and_contract.stability.distinct_3,
            gate7_coherence_and_contract.stability.repeat_4gram_ratio
        ));
    }
    if !gate7_coherence_and_contract.wire_contract.contract_passed {
        bottlenecks.push(format!(
            "WIRE CONTEXT CONTRACT VIOLATION: Oversized prompt returned HTTP {} (context_length_exceeded={}).",
            gate7_coherence_and_contract.wire_contract.overflow_http_status,
            gate7_coherence_and_contract.wire_contract.overflow_has_context_code
        ));
    }

    let all_gates_passed = gate1_passed
        && gate2_passed
        && gate3_passed
        && gate4_passed
        && gate5_passed
        && gate6_passed
        && gate7_passed;

    Ok(RealWorldEvalReport {
        timestamp_utc: chrono::Utc::now().to_rfc3339(),
        target_endpoint: format!("http://{}:{}/v1/chat/completions", host, port),
        model_name: model.to_string(),
        gate1_scaling,
        gate2_kv_survival,
        gate3_tool_calling,
        gate4_code_pass_at_1,
        gate5_niah_recall,
        gate6_ifeval,
        gate7_coherence_and_contract,
        engine_wire_score_100,
        model_capability_score_100,
        composite_score_100,
        bottlenecks_detected: bottlenecks,
        all_gates_passed,
    })
}

pub fn print_real_world_eval_report(rep: &RealWorldEvalReport) {
    println!("\n\x1b[38;2;0;225;255m[AUDIT 24: 7-GATE INDUSTRIAL INFERENCE & COHERENCE SCORECARD]\x1b[0m");
    println!("  * Model Under Test:       {}", rep.model_name);
    println!("  * Endpoint Evaluated:     {}", rep.target_endpoint);
    println!(
        "  * Engine & Wire Score:    {:.1} / 100.0  (UTF-8, HTTP 400 Contract, Prefill TTFT, Decode Scaling, Multi-Slot KV)",
        rep.engine_wire_score_100
    );
    println!(
        "  * Coherence & Cap. Score: {:.1} / 100.0  (BFCL Tools, HumanEval pass@1, RULER NIAH, IFEval, Reasoning, Distinct-N)",
        rep.model_capability_score_100
    );
    println!(
        "  * Composite Score:        {:.1} / 100.0\n",
        rep.composite_score_100
    );

    let badge = |ok: bool| {
        if ok {
            "\x1b[32mPASS\x1b[0m"
        } else {
            "\x1b[31mFAIL\x1b[0m"
        }
    };

    let g1 = &rep.gate1_scaling;
    println!("  1. Gate 1 — MLPerf/vLLM Context & 21-Tool Scaling:  {}", badge(g1.sla_passed));
    println!(
        "     - Short ({:>4} tok): TTFT={:>7.1} ms ({:>6.1} pref tok/s) | Decode={:>5.1} tok/s (ITL p50={:.1}ms, p95={:.1}ms, p99={:.1}ms)",
        g1.short_prompt_tokens, g1.short_ttft_ms, g1.short_prefill_tok_s, g1.short_decode_tok_s, g1.short_itl_p50_ms, g1.short_itl_p95_ms, g1.short_itl_p99_ms
    );
    println!(
        "     - Heavy ({:>4} tok): TTFT={:>7.1} ms ({:>6.1} pref tok/s) | Decode={:>5.1} tok/s (ITL p50={:.1}ms, p95={:.1}ms, p99={:.1}ms | ret={:.0}%)",
        g1.heavy_prompt_tokens, g1.heavy_ttft_ms, g1.heavy_prefill_tok_s, g1.heavy_decode_tok_s, g1.heavy_itl_p50_ms, g1.heavy_itl_p95_ms, g1.heavy_itl_p99_ms, g1.decode_retention_pct
    );

    let g2 = &rep.gate2_kv_survival;
    println!("  2. Gate 2 — Multi-Slot KV Survival After Aux Call:  {}", badge(g2.sla_passed));
    println!(
        "     - Turn 1 Cold ({} tok): {:.1} ms -> Aux ({} tok): {:.1} ms -> Turn 2 ({} tok): {:.1} ms ({:.2}x speedup)",
        g2.turn1_prompt_tokens,
        g2.turn1_ttft_ms,
        g2.aux_title_prompt_tokens,
        g2.aux_title_ttft_ms,
        g2.turn2_prompt_tokens,
        g2.turn2_post_aux_ttft_ms,
        g2.turn2_speedup_vs_cold
    );

    let g3 = &rep.gate3_tool_calling;
    println!("  3. Gate 3 — BFCL 21-Tool Accuracy & Multilingual:   {}", badge(g3.sla_passed));
    println!(
        "     - Tool Recall: {:.0}% | Abstention: {:.0}% | Spanish Compliance: {:.0}% | UTF-8 Errors: {}",
        g3.positive_recall_pct,
        g3.abstention_precision_pct,
        g3.multilingual_compliance_pct,
        g3.utf8_replacement_char_count
    );
    for c in &g3.cases {
        println!(
            "       [{}] {:<20} exp={:<20} got={}",
            badge(c.passed),
            c.case_id,
            c.expected_behavior,
            c.sample_output
        );
    }

    let g4 = &rep.gate4_code_pass_at_1;
    println!("  4. Gate 4 — HumanEval Python Code-Gen (pass@1):     {}", badge(g4.sla_passed));
    println!(
        "     - Executed Unit Tests Passed: {}/{} ({:.0}%) | Mean Decode: {:.1} tok/s",
        g4.passed_count, g4.total_count, g4.pass_at_1_pct, g4.mean_code_decode_tok_s
    );
    for t in &g4.tasks {
        let detail = t
            .failure_reason
            .as_deref()
            .unwrap_or("all assertions passed");
        println!(
            "       [{}] {:<28} syntax={} | {:.1} tok/s | {}",
            badge(t.unit_tests_passed),
            t.task_id,
            t.syntax_valid,
            t.decode_tok_s,
            detail
        );
    }

    let g5 = &rep.gate5_niah_recall;
    println!("  5. Gate 5 — RULER/NIAH Long-Context Recall:         {}", badge(g5.sla_passed));
    println!(
        "     - Exact Passkey Recall: {:.0}% (mean haystack ~{} tokens)",
        g5.exact_recall_pct, g5.mean_haystack_tokens
    );
    for c in &g5.cases {
        println!(
            "       [{}] {:<14} ({:>4} tok, TTFT {:>6.1} ms) exp={:<12} got={}",
            badge(c.exact_match),
            c.depth_label,
            c.prompt_tokens,
            c.ttft_ms,
            c.expected_passkey,
            c.sample_output
        );
    }

    let g6 = &rep.gate6_ifeval;
    println!("  6. Gate 6 — IFEval Structured Output & Constraints: {}", badge(g6.sla_passed));
    println!(
        "     - Constraints Passed: {}/{} ({:.0}%)",
        g6.passed_count, g6.total_count, g6.pass_pct
    );
    for c in &g6.cases {
        println!(
            "       [{}] {:<22} {} | {}",
            badge(c.passed),
            c.case_id,
            c.detail,
            c.sample_output
        );
    }

    let g7 = &rep.gate7_coherence_and_contract;
    println!("  7. Gate 7 — Reasoning, Stability & Wire Contract:   {}", badge(g7.sla_passed));
    println!(
        "     - Reasoning: {:.0}% | Stability: words={}, distinct_2={:.3}, distinct_3={:.3}, repeat_4g={:.3}, finish={} [{}]",
        g7.reasoning_pass_pct,
        g7.stability.word_count,
        g7.stability.distinct_2,
        g7.stability.distinct_3,
        g7.stability.repeat_4gram_ratio,
        g7.stability.finish_reason,
        badge(g7.stability.stable)
    );
    for c in &g7.reasoning_cases {
        println!(
            "       [{}] {:<22} ({}) got={}",
            badge(c.passed),
            c.case_id,
            c.category,
            c.sample_output
        );
    }
    println!(
        "     - Wire Contract (Oversized Prompt): HTTP {} | context_length_exceeded={} [{}]",
        g7.wire_contract.overflow_http_status,
        g7.wire_contract.overflow_has_context_code,
        badge(g7.wire_contract.contract_passed)
    );

    if !rep.bottlenecks_detected.is_empty() {
        println!("\n  \x1b[33mEmpirical Root-Cause Bottlenecks Identified:\x1b[0m");
        for b in &rep.bottlenecks_detected {
            println!("    - {}", b);
        }
    }
    println!();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_realistic_toolset_and_python_unit_runner() {
        let tools = build_realistic_21_tools();
        assert_eq!(tools.len(), 21);

        let fenced = "Here is the implementation:\n```python\ndef rle_encode(s: str) -> str:\n    if not s:\n        return ''\n    out = []\n    cur, cnt = s[0], 1\n    for ch in s[1:]:\n        if ch == cur:\n            cnt += 1\n        else:\n            out.append(f'{cur}{cnt}')\n            cur, cnt = ch, 1\n    out.append(f'{cur}{cnt}')\n    return ''.join(out)\n```";
        let code = extract_python_source(fenced);
        let (syn_ok, pass_ok, err) = run_python_unit_test(
            &code,
            "assert rle_encode('') == ''\nassert rle_encode('aaabbc') == 'a3b2c1'",
        );
        assert!(syn_ok, "Expected valid syntax, got {:?}", err);
        assert!(pass_ok, "Expected passing assertions, got {:?}", err);

        let buggy = "def rle_encode(s: str) -> str:\n    return s";
        let (syn_ok2, pass_ok2, err2) =
            run_python_unit_test(buggy, "assert rle_encode('aaabbc') == 'a3b2c1'");
        assert!(syn_ok2);
        assert!(!pass_ok2);
        assert!(err2.is_some());
    }

    #[test]
    fn test_industrial_verifiers_niah_ifeval_and_stability() {
        let hay = build_needle_haystack("Vega", "AMBER-3826", 0.50, 40);
        assert!(hay.contains("AMBER-3826"));
        let pos = hay.find("AMBER-3826").unwrap();
        let rel = pos as f64 / hay.len() as f64;
        assert!(rel > 0.35 && rel < 0.65, "needle should be near middle, got {}", rel);

        assert!(verify_strict_json_schema(r#"{"language": "Rust", "memory_safe": true, "year": 2010}"#).0);
        assert!(!verify_strict_json_schema("```json\n{\"language\":\"Rust\",\"memory_safe\":true,\"year\":2010}\n```").0);
        assert!(!verify_strict_json_schema(r#"{"language": "Rust", "memory_safe": "true", "year": 2010}"#).0);

        assert_eq!(count_markdown_bullets("- Mercury\n- Venus\n- Earth\n- Mars\n"), 4);

        let healthy = "Modern graphics processors organize memory into hierarchical tiers to maximize arithmetic intensity during matrix multiplication. Each streaming multiprocessor holds private registers with single-cycle latency for active accumulators and loop counters. Cooperative thread groups stage matrix tiles into on-chip shared memory so data loaded from global device RAM is reused across dozens of multiply-accumulate instructions. A unified level-two cache absorbs spatial reuse across workgroups while high-bandwidth video memory feeds streaming tiles without stalling execution pipelines.";
        let stab_ok = compute_generation_stability(healthy, 85, "stop");
        assert!(stab_ok.stable, "healthy prose should pass stability: {:?}", stab_ok);

        let loop_text = "the gpu memory hierarchy is fast ".repeat(20);
        let stab_bad = compute_generation_stability(&loop_text, 120, "length");
        assert!(!stab_bad.stable, "repetitive loop must fail stability: {:?}", stab_bad);
        assert!(stab_bad.repeat_4gram_ratio > 0.70);
    }
}

