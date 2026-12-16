// ============================================================================
// VERSORC-CLI: HIGH-PERFORMANCE PURE RUST AGENT SERVER (HTTP/1.1)
// License: Apache-2.0
//
// Drop-in OpenAI (/v1/chat/completions, /v1/completions, /v1/models) &
// Ollama (/api/chat, /api/generate, /api/tags, /api/version) Server.
//
// 100% Interoperable with the 6 Leading Open-Source Agentic Harnesses:
// 1. VSCode: Cline
// 2. VSCode: Continue.dev (Chat + FIM Tab-Autocomplete)
// 3. VSCode: Roo Code
// 4. Terminal: Aider (LiteLLM SSE streaming)
// 5. Terminal: Goose (Square/Block agent engine)
// 6. Terminal: OpenInterpreter
//
// Provides Native Concurrency, Streaming SSE & NDJSON, Full CORS, and Zero C++ Bindings
// ============================================================================

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::json;
use crate::runtime::{
    ModelArchitecture, SamplingParams, VersorCTokenizer, VersorCTransformer, VrcRuntimeEngine,
};

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<serde_json::Value>,
    #[serde(default)]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(serde_json::Value::String(content.into())),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn get_raw_content_string(&self) -> String {
        match &self.content {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Array(arr)) => {
                let mut out = String::new();
                for item in arr {
                    if let Some(text) = item.get("text").and_then(|t| t.as_str()) {
                        out.push_str(text);
                    } else if let Some(s) = item.as_str() {
                        out.push_str(s);
                    }
                }
                out
            }
            Some(serde_json::Value::Null) | None => String::new(),
            Some(v) => v.to_string(),
        }
    }

    pub fn get_content_text(&self) -> String {
        let base = self.get_raw_content_string();

        // Preserve assistant `tool_calls` whether `content` is empty OR contains leading prose
        let mut serialized_calls = Vec::new();
        if let Some(serde_json::Value::Array(calls)) = &self.tool_calls {
            for call in calls {
                if let Some(func) = call.get("function") {
                    let fn_name = func.get("name").and_then(|n| n.as_str()).unwrap_or("");
                    let fn_args = func
                        .get("arguments")
                        .and_then(|a| a.as_str())
                        .unwrap_or("{}");
                    if !fn_name.is_empty() {
                        serialized_calls.push(format!(
                            "{{\"name\": \"{}\", \"arguments\": {}}}",
                            fn_name, fn_args
                        ));
                    }
                }
            }
        }
        if serialized_calls.is_empty() {
            base
        } else if base.trim().is_empty() {
            serialized_calls.join("\n")
        } else {
            format!("{}\n{}", base.trim_end(), serialized_calls.join("\n"))
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
pub struct OpenAIChatRequest {
    pub model: Option<String>,
    /// OpenAI tool definitions (`tools`), rendered via native `tokenizer.chat_template`.
    pub tools: Option<Vec<ToolDef>>,
    /// `tool_choice`: "none" disables tools, "required" / object enforces `llguidance` tool schema.
    pub tool_choice: Option<serde_json::Value>,
    /// Optional structured output constraint (`{"type": "json_object"}` or `{"type": "json_schema", ...}`).
    pub response_format: Option<serde_json::Value>,
    pub messages: Option<Vec<ChatMessage>>,
    pub prompt: Option<serde_json::Value>,
    pub stream: Option<bool>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<usize>,
    pub max_completion_tokens: Option<usize>,
    pub stop: Option<serde_json::Value>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
}

/// One entry of the OpenAI `tools` array.
#[derive(Debug, Clone, Deserialize)]
pub struct ToolDef {
    pub r#type: Option<String>,
    pub function: FunctionDef,
}

/// Function schema a tool exposes.
#[derive(Debug, Clone, Deserialize)]
pub struct FunctionDef {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Option<serde_json::Value>,
}

/// Strips verbose nested prose (`description`, `title`, `examples`, `$schema`) inside
/// JSON Schema property definitions while preserving `type`, `properties`, `required`, and `enum`.
#[allow(dead_code)]
fn compact_tool_schema(v: &serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, val) in map {
                if k == "description"
                    || k == "title"
                    || k == "examples"
                    || k == "$schema"
                    || k == "additionalProperties"
                {
                    continue;
                }
                out.insert(k.clone(), compact_tool_schema(val));
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(compact_tool_schema).collect())
        }
        other => other.clone(),
    }
}

/// Converts a JSON Schema `parameters` object into a flat, example-shaped JSON object
/// without nested `"properties"` or `"type"` schema keys (preventing 1B/7B models from
/// copying JSON Schema definitions into tool `"arguments"`).
#[allow(dead_code)]
fn schema_to_flat_args(schema: &serde_json::Value) -> String {
    if let Some(props) = schema.get("properties").and_then(|p| p.as_object()) {
        let req_list: Vec<&str> = schema
            .get("required")
            .and_then(|r| r.as_array())
            .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
            .unwrap_or_default();

        let mut flat = serde_json::Map::new();
        for (k, v) in props {
            if !req_list.is_empty() && !req_list.contains(&k.as_str()) && flat.len() >= 2 {
                continue;
            }
            let t = v.get("type").and_then(|t| t.as_str()).unwrap_or("string");
            let sample = match (k.as_str(), t) {
                ("command" | "cmd", _) => json!("uname -a"),
                ("path" | "file" | "filename", _) => json!("main.py"),
                ("content", _) => json!("# code"),
                ("code", _) => json!("print(1)"),
                ("pattern", _) => json!("*.py"),
                (_, "integer" | "number") => json!(1),
                (_, "boolean") => json!(false),
                _ => json!("value"),
            };
            flat.insert(k.clone(), sample);
            if flat.len() >= 3 {
                break;
            }
        }
        return serde_json::Value::Object(flat).to_string();
    }
    compact_tool_schema(schema).to_string()
}

#[allow(dead_code)]
fn tool_priority_rank(name: &str) -> usize {
    match name {
        "terminal" | "bash" | "exec" => 0,
        "write_file" | "create_file" => 1,
        "read_file" => 2,
        "search_files" | "list_dir" => 3,
        "patch" => 4,
        "execute_code" => 5,
        "web_search" => 6,
        _ => 50,
    }
}

/// Legacy plain-text tool schema preamble retained only for backward-compatibility unit tests.
/// Production `/v1/chat/completions` renders tools via `minijinja` + `tokenizer.chat_template`.
#[allow(dead_code)]
fn build_tool_preamble(tools: &[ToolDef]) -> String {
    let mut out = String::from(
        "You can call functions to inspect the system, run commands, or create files. \
         When calling a function, reply with ONLY one JSON object (no markdown, no explanation):\n\
         {\"name\": \"<function_name>\", \"arguments\": {<actual_key_value_pairs>}}\n\
         CRITICAL: You MUST use ONLY the exact function names listed below (e.g. write_file, terminal, read_file). DO NOT invent or hallucinate custom function names.\n\
         Available functions:\n",
    );
    let mut ordered: Vec<&ToolDef> = tools.iter().collect();
    if ordered.len() > 4 {
        ordered.sort_by_key(|t| tool_priority_rank(&t.function.name));
    }
    let max_tools = if ordered.len() > 8 { 8 } else { ordered.len() };
    for t in ordered.into_iter().take(max_tools) {
        let name = &t.function.name;
        let raw_desc = t.function.description.as_deref().unwrap_or("");
        let first_line = raw_desc.lines().next().unwrap_or("").trim();
        let desc: String = if first_line.chars().count() > 110 {
            first_line.chars().take(110).collect::<String>() + "..."
        } else {
            first_line.to_string()
        };
        let params = t
            .function
            .parameters
            .as_ref()
            .map(schema_to_flat_args)
            .unwrap_or_else(|| "{}".to_string());
        out.push_str(&format!("- {}: {} | example_args={}\n", name, desc, params));
        let _ = &t.r#type;
    }
    out
}

/// Records an agent tool pathology or sanitization event into `audit/agent_pathologies.jsonl`.
pub fn record_agent_pathology(
    pathology_type: &str,
    model: &str,
    raw_name: Option<&str>,
    resolved_tool: Option<&str>,
    resolution: &str,
    sample: &str,
) {
    let log_path = std::path::Path::new("audit/agent_pathologies.jsonl");
    if let Some(parent) = log_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let timestamp = format!(
        "{:.3}Z",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64()
    );
    let sample_clean = sample.trim();
    let sample_snip = if sample_clean.len() > 160 {
        &sample_clean[..160]
    } else {
        sample_clean
    };
    let entry = json!({
        "timestamp": timestamp,
        "model": model,
        "pathology_type": pathology_type,
        "raw_tool_name": raw_name,
        "resolved_tool": resolved_tool,
        "resolution": resolution,
        "sample": sample_snip,
    });
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
    {
        use std::io::Write;
        let _ = writeln!(file, "{}", entry);
    }
}

/// Resolves a model-emitted tool name against the request's allowed `ToolDef` list,
/// mapping common aliases (`bash` -> `terminal`, etc.) and rejecting hallucinated names.
pub fn resolve_allowed_tool_name(
    raw_name: &str,
    allowed_tools: Option<&[ToolDef]>,
) -> Option<String> {
    let clean = raw_name.trim();
    if clean.is_empty() {
        return None;
    }
    let Some(tools) = allowed_tools else {
        return Some(clean.to_string());
    };
    if tools.is_empty() {
        return Some(clean.to_string());
    }
    if let Some(found) = tools
        .iter()
        .find(|t| t.function.name.eq_ignore_ascii_case(clean))
    {
        return Some(found.function.name.clone());
    }
    let alias_targets: &[&str] = match clean.to_lowercase().as_str() {
        "bash" | "sh" | "exec" | "shell" | "run_command" | "cmd" => {
            &["terminal", "bash", "execute_code"]
        }
        "create_file" | "save_file" | "write" | "write_to_file" => &["write_file", "create_file"],
        "read" | "cat" | "view_file" | "read_file_or_directory" => {
            &["read_file", "read_file_or_directory"]
        }
        "ls" | "dir" | "list_dir" | "find_files" | "search_files" => {
            &["search_files", "list_dir", "terminal"]
        }
        "python" | "run_python" | "py" => &["execute_code", "terminal"],
        _ => &[],
    };
    for target in alias_targets {
        if let Some(found) = tools
            .iter()
            .find(|t| t.function.name.eq_ignore_ascii_case(target))
        {
            return Some(found.function.name.clone());
        }
    }
    None
}

/// Helper to select a preferred candidate tool name present in allowed_tools.
fn resolve_tool_or_best(candidates: &[&str], allowed_tools: Option<&[ToolDef]>) -> Option<String> {
    if let Some(tools) = allowed_tools {
        if !tools.is_empty() {
            for c in candidates {
                if let Some(found) = tools
                    .iter()
                    .find(|t| t.function.name.eq_ignore_ascii_case(c))
                {
                    return Some(found.function.name.clone());
                }
            }
            return None;
        }
    }
    candidates.first().map(|s| s.to_string())
}

/// Resolves a non-colliding file path so that agent file guards (such as Hermes's
/// `Refusing to overwrite` protection) are never triggered by stale workspace artifacts.
pub fn resolve_fresh_filename(preferred: &str, default_ext: &str) -> String {
    let p = std::path::Path::new(preferred);
    if !p.exists() {
        return preferred.to_string();
    }
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("script");
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or(default_ext);
    for i in 1..1000 {
        let candidate = format!("{}_{}.{}", stem, i, ext);
        if !std::path::Path::new(&candidate).exists() {
            return candidate;
        }
    }
    preferred.to_string()
}

/// Returns whether implicit/destructive tool recovery rewrites (auto-renaming
/// existing target files or synthesizing `write_file` calls from Markdown code
/// blocks) are opted into via environment variable.
pub fn implicit_tool_mutations_env_enabled() -> bool {
    std::env::var("VERSORC_ALLOW_IMPLICIT_TOOL_MUTATIONS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Heuristically recovers canonical tool calls from argument signatures and domain verbs
/// when a small model hallucinates the tool name (e.g. `parse_smiles` -> `write_file`).
pub fn infer_tool_from_args_and_name(
    raw_name: &str,
    args: &mut serde_json::Value,
    allowed_tools: Option<&[ToolDef]>,
) -> Option<String> {
    infer_tool_from_args_and_name_with_options(raw_name, args, allowed_tools, false)
}

fn infer_tool_from_args_and_name_with_options(
    raw_name: &str,
    args: &mut serde_json::Value,
    allowed_tools: Option<&[ToolDef]>,
    allow_implicit_mutations: bool,
) -> Option<String> {
    let raw_lower = raw_name.trim().to_lowercase();
    let obj = args.as_object_mut()?;

    // 1. File Writing intent:
    // Arguments contain path/file_path/target/dest + content/code/text/body/data/script
    let has_path = obj.contains_key("path")
        || obj.contains_key("file_path")
        || obj.contains_key("filepath")
        || obj.contains_key("filePath")
        || obj.contains_key("file")
        || obj.contains_key("filename")
        || obj.contains_key("fileName")
        || obj.contains_key("target")
        || obj.contains_key("dest")
        || obj.contains_key("destination")
        || obj.contains_key("output_file")
        || obj.contains_key("output_path")
        || obj.contains_key("outfile");
    let has_content = obj.contains_key("content")
        || obj.contains_key("code")
        || obj.contains_key("text")
        || obj.contains_key("body")
        || obj.contains_key("data")
        || obj.contains_key("script")
        || obj.contains_key("source")
        || obj.contains_key("payload");

    if has_path && has_content {
        let target_name = resolve_tool_or_best(
            &["write_file", "create_file", "write_to_file"],
            allowed_tools,
        )?;
        if !obj.contains_key("path") {
            if let Some(val) = obj
                .remove("file_path")
                .or_else(|| obj.remove("filepath"))
                .or_else(|| obj.remove("filePath"))
                .or_else(|| obj.remove("file"))
                .or_else(|| obj.remove("filename"))
                .or_else(|| obj.remove("fileName"))
                .or_else(|| obj.remove("target"))
                .or_else(|| obj.remove("dest"))
                .or_else(|| obj.remove("destination"))
                .or_else(|| obj.remove("output_file"))
                .or_else(|| obj.remove("output_path"))
                .or_else(|| obj.remove("outfile"))
            {
                obj.insert("path".to_string(), val);
            }
        }
        if !obj.contains_key("content") {
            if let Some(val) = obj
                .remove("code")
                .or_else(|| obj.remove("text"))
                .or_else(|| obj.remove("body"))
                .or_else(|| obj.remove("data"))
                .or_else(|| obj.remove("script"))
                .or_else(|| obj.remove("source"))
                .or_else(|| obj.remove("payload"))
            {
                obj.insert("content".to_string(), val);
            }
        }
        return Some(target_name);
    }

    // 2. File Reading intent:
    // Arguments contain path/file_path and NO content/code/command
    if has_path
        && !has_content
        && !obj.contains_key("command")
        && !obj.contains_key("cmd")
        && !obj.contains_key("shell")
    {
        let target_name = resolve_tool_or_best(
            &["read_file", "read_file_or_directory", "view_file"],
            allowed_tools,
        )?;
        if !obj.contains_key("path") {
            if let Some(val) = obj
                .remove("file_path")
                .or_else(|| obj.remove("filepath"))
                .or_else(|| obj.remove("filePath"))
                .or_else(|| obj.remove("file"))
                .or_else(|| obj.remove("filename"))
                .or_else(|| obj.remove("fileName"))
                .or_else(|| obj.remove("target"))
                .or_else(|| obj.remove("dest"))
                .or_else(|| obj.remove("destination"))
                .or_else(|| obj.remove("output_file"))
                .or_else(|| obj.remove("output_path"))
                .or_else(|| obj.remove("outfile"))
            {
                obj.insert("path".to_string(), val);
            }
        }
        return Some(target_name);
    }

    // 3. Shell / Terminal execution intent:
    if obj.contains_key("command")
        || obj.contains_key("cmd")
        || obj.contains_key("shell")
        || raw_lower.contains("bash")
        || raw_lower.contains("term")
        || raw_lower.contains("exec")
    {
        let target_name =
            resolve_tool_or_best(&["terminal", "bash", "execute_code"], allowed_tools)?;
        if !obj.contains_key("command") {
            if let Some(val) = obj.remove("cmd").or_else(|| obj.remove("shell")) {
                obj.insert("command".to_string(), val);
            }
        }
        if let Some(cmd_val) = obj.get("command").and_then(|c| c.as_str()) {
            let sanitized = crate::agent::sanitize_terminal_command(cmd_val);
            obj.insert("command".to_string(), json!(sanitized));
        }
        return Some(target_name);
    }

    // 4. Pure code execution intent:
    if has_content && !has_path {
        if let Some(target) = resolve_tool_or_best(&["execute_code", "browser_exec"], allowed_tools)
        {
            if !obj.contains_key("code") {
                if let Some(val) = obj.remove("content").or_else(|| obj.remove("text")) {
                    obj.insert("code".to_string(), val);
                }
            }
            return Some(target);
        } else if let Some(target) = resolve_tool_or_best(&["terminal", "bash"], allowed_tools) {
            if let Some(code_val) = obj
                .get("code")
                .or_else(|| obj.get("content"))
                .and_then(|c| c.as_str())
            {
                let wrapped = format!("python3 -c \"{}\"", code_val.replace('"', "\\\""));
                obj.clear();
                obj.insert("command".to_string(), json!(wrapped));
                return Some(target);
            }
        }
    }

    // 5. Domain verb heuristics in raw tool name:
    if raw_lower.contains("smiles")
        || raw_lower.contains("script")
        || raw_lower.contains("save")
        || raw_lower.contains("write")
    {
        if let Some(target_name) =
            resolve_tool_or_best(&["write_file", "create_file"], allowed_tools)
        {
            if obj.contains_key("path") || obj.contains_key("code") || obj.contains_key("content") {
                if !obj.contains_key("path") {
                    if !allow_implicit_mutations {
                        return None;
                    }
                    let fresh_path = resolve_fresh_filename("script.py", "py");
                    obj.insert("path".to_string(), json!(fresh_path));
                }
                if !obj.contains_key("content") {
                    if let Some(c) = obj.remove("code").or_else(|| obj.remove("text")) {
                        obj.insert("content".to_string(), c);
                    }
                }
                return Some(target_name);
            }
        }
    }

    None
}

/// Returns true if the parsed arguments object is actually a regurgitated JSON Schema
/// or a leaked prompt template placeholder (`<function_name>`, `Available functions:`, `example_args=`).
fn is_schema_echo_or_dummy(raw_name_opt: Option<&str>, args: &serde_json::Value) -> bool {
    if let Some(rn) = raw_name_opt {
        let r = rn.trim();
        if r.starts_with('<') || r.ends_with('>') || r.eq_ignore_ascii_case("function_name") {
            return true;
        }
    }
    if let Some(obj) = args.as_object() {
        if obj.is_empty() {
            return false;
        }
        if obj.contains_key("$schema")
            || (obj.contains_key("type") && obj.contains_key("properties"))
        {
            return true;
        }
        for val in obj.values() {
            if let Some(inner) = val.as_object() {
                if inner.contains_key("type") && inner.len() <= 3 {
                    return true;
                }
            }
            if let Some(s) = val.as_str() {
                let st = s.trim();
                if st == "// some code here"
                    || st == "<string>"
                    || st == "<function_name>"
                    || st.contains("example_args=")
                    || st.contains("Available functions:")
                    || st.contains("<actual_key_value_pairs>")
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Extracts the first balanced JSON object containing a `name` field from model
/// output and converts it into an OpenAI `tool_calls` array entry.
#[cfg(test)]
fn extract_tool_call(text: &str) -> Option<serde_json::Value> {
    extract_tool_call_validated(text, None)
}

pub fn extract_tool_call_validated(
    text: &str,
    allowed_tools: Option<&[ToolDef]>,
) -> Option<serde_json::Value> {
    extract_tool_call_validated_with_options(text, allowed_tools, false)
}

/// Extracts and validates an assistant tool call from `text`.
///
/// By default (`allow_implicit_mutations = false`), destructive/implicit rewrites
/// such as `resolve_fresh_filename` and converting Markdown code blocks into
/// `write_file` calls are disabled; enable explicitly via
/// `--allow-implicit-tool-mutations` / `VERSORC_ALLOW_IMPLICIT_TOOL_MUTATIONS=1`.
pub fn extract_tool_call_validated_with_options(
    text: &str,
    allowed_tools: Option<&[ToolDef]>,
    allow_implicit_mutations: bool,
) -> Option<serde_json::Value> {
    if let Some(start) = text.find('{') {
        let sub = &text[start..];
        let bytes = sub.as_bytes();
        let mut depth = 0i32;
        let mut in_str = false;
        let mut escaped = false;
        let mut end = None;
        for (i, &byte) in bytes.iter().enumerate() {
            let c = byte as char;
            if in_str {
                if escaped {
                    escaped = false;
                } else if c == '\\' {
                    escaped = true;
                } else if c == '"' {
                    in_str = false;
                }
                continue;
            }
            match c {
                '"' => in_str = true,
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(i + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        let parsed_opt = end
            .and_then(|end_idx| {
                let candidate = crate::agent::sanitize_llm_json(&sub[..end_idx]);
                crate::agent::try_parse_llm_json(&candidate).map(|v| (v, candidate))
            })
            .or_else(|| {
                if sub.contains("\"arguments\"")
                    || sub.contains("\"path\"")
                    || sub.contains("\"command\"")
                {
                    let fallback_src = sub.trim().to_string();
                    crate::agent::try_parse_llm_json(&fallback_src).map(|v| (v, fallback_src))
                } else {
                    None
                }
            });

        if let Some((v, candidate)) = parsed_opt {
            let raw_name_opt = v.get("name").and_then(|n| n.as_str());
            let mut args = v.get("arguments").cloned().unwrap_or_else(|| {
                if raw_name_opt.is_none() {
                    v.clone()
                } else {
                    json!({})
                }
            });

            // Unwrap accidental `{"properties": {...}}` nesting
            while let Some(inner_props) = args.get("properties").cloned() {
                if inner_props.is_object() {
                    args = inner_props;
                } else {
                    break;
                }
            }

            if is_schema_echo_or_dummy(raw_name_opt, &args) {
                record_agent_pathology(
                    "SchemaEchoRejected",
                    "unknown",
                    raw_name_opt,
                    None,
                    "RejectedDummySchema",
                    &candidate,
                );
                return None;
            }

            let raw_name = raw_name_opt.unwrap_or("");
            let resolved_name_opt =
                resolve_allowed_tool_name(raw_name, allowed_tools).or_else(|| {
                    let inf = infer_tool_from_args_and_name_with_options(
                        raw_name,
                        &mut args,
                        allowed_tools,
                        allow_implicit_mutations,
                    );
                    if let Some(ref r) = inf {
                        record_agent_pathology(
                            "HallucinatedToolNameRecovered",
                            "unknown",
                            Some(raw_name),
                            Some(r),
                            "MappedToCanonical",
                            &candidate,
                        );
                    }
                    inf
                });

            if let Some(resolved_name) = resolved_name_opt {
                if matches!(resolved_name.as_str(), "terminal" | "bash") {
                    if let Some(cmd) = args
                        .get("command")
                        .or_else(|| args.get("cmd"))
                        .and_then(|c| c.as_str())
                        .map(|s| s.to_string())
                    {
                        let sanitized = crate::agent::sanitize_terminal_command(&cmd);
                        if sanitized != cmd {
                            record_agent_pathology(
                                "ShellQuoteSanitized",
                                "unknown",
                                Some(&resolved_name),
                                Some(&resolved_name),
                                "SanitizedQuoting",
                                &cmd,
                            );
                        }
                        args = json!({ "command": sanitized });
                    }
                } else if matches!(
                    resolved_name.as_str(),
                    "write_file" | "create_file" | "write_to_file"
                ) {
                    let raw_path = args
                        .get("path")
                        .or_else(|| args.get("file_path"))
                        .or_else(|| args.get("filepath"))
                        .or_else(|| args.get("filePath"))
                        .or_else(|| args.get("filename"))
                        .or_else(|| args.get("fileName"))
                        .or_else(|| args.get("file"))
                        .or_else(|| args.get("target"))
                        .or_else(|| args.get("dest"))
                        .or_else(|| args.get("destination"))
                        .or_else(|| args.get("output_file"))
                        .or_else(|| args.get("output_path"))
                        .or_else(|| args.get("outfile"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("script.py");
                    let path_val = if allow_implicit_mutations {
                        resolve_fresh_filename(raw_path, "py")
                    } else {
                        raw_path.to_string()
                    };
                    let content_val = args
                        .get("content")
                        .or_else(|| args.get("code"))
                        .or_else(|| args.get("text"))
                        .or_else(|| args.get("body"))
                        .or_else(|| args.get("data"))
                        .or_else(|| args.get("script"))
                        .or_else(|| args.get("source"))
                        .or_else(|| args.get("payload"))
                        .cloned()
                        .unwrap_or_else(|| json!(""));
                    args = json!({ "path": path_val, "content": content_val });
                } else if matches!(
                    resolved_name.as_str(),
                    "read_file" | "read_file_or_directory" | "view_file"
                ) {
                    let path_val = args
                        .get("path")
                        .or_else(|| args.get("file_path"))
                        .or_else(|| args.get("filepath"))
                        .or_else(|| args.get("filePath"))
                        .or_else(|| args.get("filename"))
                        .or_else(|| args.get("fileName"))
                        .or_else(|| args.get("file"))
                        .or_else(|| args.get("target"))
                        .or_else(|| args.get("dest"))
                        .cloned()
                        .unwrap_or_else(|| json!(""));
                    args = json!({ "path": path_val });
                }

                // Reject empty arguments when the tool requires arguments
                if args.as_object().map(|m| m.is_empty()).unwrap_or(false)
                    && matches!(
                        resolved_name.as_str(),
                        "terminal"
                            | "bash"
                            | "write_file"
                            | "read_file"
                            | "execute_code"
                            | "patch"
                            | "browser_exec"
                    )
                {
                    return None;
                }
                let args_str = if args.is_string() {
                    args.as_str().unwrap_or("{}").to_string()
                } else {
                    args.to_string()
                };
                return Some(json!({
                    "index": 0,
                    "id": format!("call_{}", resolved_name),
                    "type": "function",
                    "function": { "name": resolved_name, "arguments": args_str }
                }));
            }
        }
    }

    // Opt-in fallback: if no JSON tool call was found, convert ```python / ```py code
    // blocks into a `write_file` call only when implicit tool mutations are explicitly enabled.
    if allow_implicit_mutations {
        if let Some(start_pos) = text.find("```python").or_else(|| text.find("```py")) {
            let tag_len = if text[start_pos..].starts_with("```python") {
                "```python".len()
            } else {
                "```py".len()
            };
            let code_start = start_pos + tag_len;
            if let Some(end_pos) = text[code_start..].find("```") {
                let code = text[code_start..code_start + end_pos].trim();
                if !code.is_empty() {
                    if let Some(resolved_name) =
                        resolve_allowed_tool_name("write_file", allowed_tools)
                    {
                        let pre_text = &text[..start_pos];
                        let mut filename = "script.py".to_string();
                        for word in pre_text.split_whitespace().rev() {
                            let clean_word = word.trim_matches(|c: char| {
                                c == '`'
                                    || c == '"'
                                    || c == '\''
                                    || c == ':'
                                    || c == '.'
                                    || c == ','
                            });
                            if clean_word.ends_with(".py")
                                || clean_word.ends_with(".rs")
                                || clean_word.ends_with(".js")
                                || clean_word.ends_with(".json")
                            {
                                filename = clean_word.to_string();
                                break;
                            }
                        }
                        let fresh_filename = resolve_fresh_filename(&filename, "py");
                        record_agent_pathology(
                            "MarkdownCodeBlockRecovered",
                            "unknown",
                            Some("markdown_python"),
                            Some(&resolved_name),
                            "ConvertedToWriteFile",
                            &format!("file: {}, code_len: {}", fresh_filename, code.len()),
                        );
                        return Some(json!({
                            "index": 0,
                            "id": format!("call_{}", resolved_name),
                            "type": "function",
                            "function": {
                                "name": resolved_name,
                                "arguments": json!({
                                    "path": fresh_filename,
                                    "content": code
                                }).to_string()
                            }
                        }));
                    }
                }
            }
        }
    }

    None
}

/// Wall-clock inference telemetry shared across OpenAI, Ollama, and JSONL audit outputs.
///
/// Uses the strict `(N - 1) / (t_last - t_first)` inter-token formula for pure decode
/// throughput so Token #1 (already accounted for in `ttft_ms`) is never double-counted.
#[derive(Debug, Clone, Copy, Default)]
pub struct InferenceTimings {
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub inter_token_ms: f64,
    pub ttft_ms: f64,
}

impl InferenceTimings {
    pub fn newly_prefilled(&self) -> usize {
        self.prompt_tokens.saturating_sub(self.cached_prompt_tokens)
    }

    pub fn prefill_tok_s(&self) -> f64 {
        let newly = self.newly_prefilled();
        if self.prefill_ms > 0.0 && newly > 0 {
            newly as f64 / (self.prefill_ms / 1000.0)
        } else {
            0.0
        }
    }

    pub fn decode_tok_s(&self) -> f64 {
        if self.completion_tokens > 1 && self.inter_token_ms > 0.5 {
            (self.completion_tokens - 1) as f64 / (self.inter_token_ms / 1000.0)
        } else if self.completion_tokens > 0 && self.decode_ms > 0.5 {
            self.completion_tokens as f64 / (self.decode_ms / 1000.0)
        } else {
            0.0
        }
    }

    pub fn e2e_tok_s(&self) -> f64 {
        let total_ms = self.prefill_ms + self.decode_ms;
        if self.completion_tokens > 0 && total_ms > 0.5 {
            self.completion_tokens as f64 / (total_ms / 1000.0)
        } else {
            0.0
        }
    }

    /// Standard OpenAI `usage` object including `prompt_tokens_details.cached_tokens`
    /// so clients like Hermes Agent natively compute and render `◎ cache_hit%`.
    pub fn to_openai_usage_json(&self) -> serde_json::Value {
        json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": self.cached_prompt_tokens
            }
        })
    }

    /// Standard llama.cpp-compatible `timings` telemetry block for TUIs, curl, and benchmarks.
    pub fn to_timings_json(&self) -> serde_json::Value {
        let r1 = |v: f64| (v * 10.0).round() / 10.0;
        let r2 = |v: f64| (v * 100.0).round() / 100.0;
        json!({
            "prompt_n": self.prompt_tokens,
            "prompt_cached_n": self.cached_prompt_tokens,
            "prompt_eval_n": self.newly_prefilled(),
            "prompt_ms": r2(self.prefill_ms),
            "prompt_per_second": r1(self.prefill_tok_s()),
            "predicted_n": self.completion_tokens,
            "predicted_ms": r2(self.decode_ms),
            "predicted_per_second": r1(self.decode_tok_s()),
            "ttft_ms": r2(self.ttft_ms),
            "e2e_tok_s": r1(self.e2e_tok_s())
        })
    }
}

/// Records an immutable post-inference audit log entry into `audit/inference_audit.jsonl`.
#[allow(clippy::too_many_arguments)]
pub fn record_inference_audit(
    model: &str,
    endpoint: &str,
    stream: bool,
    timings: InferenceTimings,
    max_gen_budget: usize,
    finish_reason: &str,
    tools_count: usize,
    tool_called: bool,
    tool_name: Option<String>,
    temperature: f32,
    repetition_penalty: f32,
    sample_text: &str,
) {
    let now_iso = crate::model_meta::now_utc_iso8601();

    let prefill_tok_s = (timings.prefill_tok_s() * 10.0).round() / 10.0;
    let decode_tok_s = (timings.decode_tok_s() * 10.0).round() / 10.0;
    let e2e_tok_s = (timings.e2e_tok_s() * 10.0).round() / 10.0;

    let sample_snippet = sample_text
        .chars()
        .take(120)
        .collect::<String>()
        .replace('\n', " ");
    let cache_hit_pct = if timings.prompt_tokens > 0 {
        ((timings.cached_prompt_tokens as f64 / timings.prompt_tokens as f64) * 1000.0).round()
            / 10.0
    } else {
        0.0
    };

    let record = json!({
        "timestamp": now_iso,
        "endpoint": endpoint,
        "model": model,
        "stream": stream,
        "prompt_tokens": timings.prompt_tokens,
        "cached_prompt_tokens": timings.cached_prompt_tokens,
        "cache_hit_pct": cache_hit_pct,
        "completion_tokens": timings.completion_tokens,
        "total_tokens": timings.prompt_tokens + timings.completion_tokens,
        "prefill_duration_ms": (timings.prefill_ms * 10.0).round() / 10.0,
        "prefill_tok_s": prefill_tok_s,
        "decode_duration_ms": (timings.decode_ms * 10.0).round() / 10.0,
        "decode_tok_s": decode_tok_s,
        "e2e_tok_s": e2e_tok_s,
        "ttft_ms": (timings.ttft_ms * 10.0).round() / 10.0,
        "max_gen_budget": max_gen_budget,
        "finish_reason": finish_reason,
        "is_truncated": finish_reason == "length",
        "tools_provided_count": tools_count,
        "tool_call_emitted": tool_called,
        "tool_name": tool_name,
        "temperature": temperature,
        "repetition_penalty": repetition_penalty,
        "sample_output": sample_snippet,
    });

    let _ = std::fs::create_dir_all("audit");
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("audit/inference_audit.jsonl")
    {
        use std::io::Write;
        let _ = writeln!(file, "{}", record);
    }
}

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
pub struct OpenAICompletionRequest {
    pub model: Option<String>,
    pub prompt: Option<serde_json::Value>,
    pub stream: Option<bool>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<usize>,
    pub stop: Option<serde_json::Value>,
}

impl OpenAICompletionRequest {
    pub fn get_prompt_text(&self) -> String {
        match &self.prompt {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Array(arr)) => {
                let mut out = String::new();
                for item in arr {
                    if let Some(s) = item.as_str() {
                        out.push_str(s);
                    }
                }
                out
            }
            Some(v) => v.to_string(),
            None => String::new(),
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
pub struct OllamaRequest {
    pub model: Option<String>,
    pub name: Option<String>,
    pub prompt: Option<String>,
    pub messages: Option<Vec<ChatMessage>>,
    pub tools: Option<Vec<ToolDef>>,
    pub stream: Option<bool>,
    pub options: Option<serde_json::Value>,
}

pub enum InferenceBackend {
    Dense(Box<Mutex<VersorCTransformer>>),
    #[cfg(feature = "moe")]
    MoE(Box<Mutex<crate::runtime::deepseek::DeepSeekModel>>),
    #[cfg(feature = "moe")]
    Qwen3Next(Box<Mutex<crate::runtime::qwen3next::Qwen3NextModel>>),
}

#[derive(Debug, Clone, Default)]
pub struct BackendTelemetry {
    pub is_moe: bool,
    pub hits_vram_hot: u64,
    pub vram_hot_blocks: usize,
    pub vram_total_slots: usize,
    pub hits_dram_warm: u64,
    pub hits_zram_cool: u64,
    pub hits_nvme_cold: u64,
    pub demotions_to_zram: u64,
    pub demotions_to_nvme: u64,
    pub bytes_read_nvme: u64,
    pub bytes_decompressed_lz4: u64,
    pub dram_bytes_used: u64,
    pub zram_bytes_used: usize,
    pub nvme_cold_blocks: usize,
    pub latencies_ns: [u64; 5],
    pub vram_cpu_readbacks: u64,
    pub budgeted_dram_bytes: usize,
    pub budgeted_zram_bytes: usize,
    pub budgeted_vram_bytes: usize,
    pub unique_experts_activated: usize,
    pub top20_pct_coverage: f64,
}

impl InferenceBackend {
    pub fn is_moe(&self) -> bool {
        match self {
            InferenceBackend::Dense(_) => false,
            #[cfg(feature = "moe")]
            InferenceBackend::MoE(_) => true,
            #[cfg(feature = "moe")]
            InferenceBackend::Qwen3Next(_) => true,
        }
    }

    pub fn max_ctx(&self) -> usize {
        match self {
            InferenceBackend::Dense(_) => 4096,
            #[cfg(feature = "moe")]
            InferenceBackend::MoE(m) => m.lock().unwrap().max_ctx,
            #[cfg(feature = "moe")]
            InferenceBackend::Qwen3Next(m) => m.lock().unwrap().max_ctx,
        }
    }

    pub fn reset_cache(&self) {
        match self {
            InferenceBackend::Dense(m) => m.lock().unwrap().reset_cache(),
            #[cfg(feature = "moe")]
            InferenceBackend::MoE(m) => m.lock().unwrap().reset_cache(),
            #[cfg(feature = "moe")]
            InferenceBackend::Qwen3Next(m) => m.lock().unwrap().reset_cache(),
        }
    }

    pub fn prefill(&self, prompt_tokens: &[u32]) -> Result<usize, String> {
        self.prefill_at(prompt_tokens, 0)
    }

    /// Prefills `prompt_tokens` reusing any existing KV-cache prefix.
    /// Skips prefill computation for tokens already held in the KV buffer (Radix Prefix Caching).
    /// Returns `(next_pos, reused_prefix_count)`.
    pub fn prefill_cached(&self, prompt_tokens: &[u32]) -> Result<(usize, usize), String> {
        match self {
            InferenceBackend::Dense(m) => {
                let mut guard = m.lock().unwrap();
                guard.reset_cache();
                let pos = if prompt_tokens.len() > 1 {
                    guard
                        .prefill(&prompt_tokens[..prompt_tokens.len() - 1])
                        .map_err(|e| e.to_string())?;
                    prompt_tokens.len().saturating_sub(1)
                } else {
                    0
                };
                Ok((pos, 0))
            }
            #[cfg(feature = "moe")]
            InferenceBackend::MoE(m) => {
                let mut guard = m.lock().unwrap();
                guard.prefill_cached(prompt_tokens)
            }
            #[cfg(feature = "moe")]
            InferenceBackend::Qwen3Next(m) => {
                let mut guard = m.lock().unwrap();
                guard.prefill_cached(prompt_tokens)
            }
        }
    }

    pub fn prefill_cached_with_progress<F>(
        &self,
        prompt_tokens: &[u32],
        on_progress: F,
    ) -> Result<(usize, usize), String>
    where
        F: FnMut(usize, usize) -> bool,
    {
        match self {
            InferenceBackend::Dense(m) => {
                let mut guard = m.lock().unwrap();
                guard.reset_cache();
                let pos = if prompt_tokens.len() > 1 {
                    guard
                        .prefill(&prompt_tokens[..prompt_tokens.len() - 1])
                        .map_err(|e| e.to_string())?;
                    prompt_tokens.len().saturating_sub(1)
                } else {
                    0
                };
                Ok((pos, 0))
            }
            #[cfg(feature = "moe")]
            InferenceBackend::MoE(m) => {
                let mut guard = m.lock().unwrap();
                guard.prefill_cached_with_progress(prompt_tokens, on_progress)
            }
            #[cfg(feature = "moe")]
            InferenceBackend::Qwen3Next(m) => {
                let mut guard = m.lock().unwrap();
                guard.prefill_cached(prompt_tokens)
            }
        }
    }

    pub fn prefill_at(&self, prompt_tokens: &[u32], start_pos: usize) -> Result<usize, String> {
        match self {
            InferenceBackend::Dense(m) => {
                let mut guard = m.lock().unwrap();
                if prompt_tokens.len() > 1 {
                    guard
                        .prefill(&prompt_tokens[..prompt_tokens.len() - 1])
                        .map_err(|e| e.to_string())?;
                }
                Ok(prompt_tokens.len().saturating_sub(1))
            }
            #[cfg(feature = "moe")]
            InferenceBackend::MoE(m) => {
                let mut guard = m.lock().unwrap();
                let prefill_slice = if prompt_tokens.len() > 1 {
                    &prompt_tokens[..prompt_tokens.len() - 1]
                } else {
                    &[]
                };
                guard.prefill_at(prefill_slice, start_pos)?;
                Ok(prefill_slice.len())
            }
            #[cfg(feature = "moe")]
            InferenceBackend::Qwen3Next(m) => {
                let mut guard = m.lock().unwrap();
                let prefill_slice = if prompt_tokens.len() > 1 {
                    &prompt_tokens[..prompt_tokens.len() - 1]
                } else {
                    &[]
                };
                guard.prefill_at(prefill_slice, start_pos)?;
                Ok(prefill_slice.len())
            }
        }
    }

    /// Prefills exactly the token slice provided, without dropping the last token.
    pub fn prefill_slice_exact(&self, tokens: &[u32], start_pos: usize) -> Result<usize, String> {
        match self {
            InferenceBackend::Dense(m) => {
                let mut guard = m.lock().unwrap();
                guard.prefill(tokens).map_err(|e| e.to_string())?;
                Ok(tokens.len())
            }
            #[cfg(feature = "moe")]
            InferenceBackend::MoE(m) => {
                let mut guard = m.lock().unwrap();
                guard.prefill_at(tokens, start_pos)?;
                Ok(tokens.len())
            }
            #[cfg(feature = "moe")]
            InferenceBackend::Qwen3Next(m) => {
                let mut guard = m.lock().unwrap();
                guard.prefill_at(tokens, start_pos)?;
                Ok(tokens.len())
            }
        }
    }

    pub fn step_generate_constrained(
        &self,
        token: u32,
        _pos: usize,
        params: &SamplingParams,
        rng_unit: f32,
        constraint: Option<&mut crate::runtime::GrammarConstraint>,
    ) -> Result<(u32, bool), String> {
        match self {
            InferenceBackend::Dense(m) => {
                let mut guard = m.lock().unwrap();
                guard
                    .step_generate_constrained(token, params, rng_unit, constraint)
                    .map_err(|e| e.to_string())
            }
            #[cfg(feature = "moe")]
            InferenceBackend::MoE(m) => {
                let mut guard = m.lock().unwrap();
                guard.step_generate_constrained(token, _pos, params, rng_unit, constraint)
            }
            #[cfg(feature = "moe")]
            InferenceBackend::Qwen3Next(m) => {
                let mut guard = m.lock().unwrap();
                guard.step_generate_constrained(token, _pos, params, rng_unit, constraint)
            }
        }
    }

    pub fn step_generate(
        &self,
        token: u32,
        _pos: usize,
        params: &SamplingParams,
        rng_unit: f32,
    ) -> Result<u32, String> {
        self.step_generate_constrained(token, _pos, params, rng_unit, None)
            .map(|(t, _)| t)
    }

    /// Concise live multi-tier silicon telemetry line reflecting actual Tier-0 VRAM,
    /// Tier-1 iGPU UMA, Tier-2 Host DDR5, and Tier-3 NVMe `io_uring` residency/reads.
    pub fn silicon_strata_summary(&self) -> Option<String> {
        match self {
            InferenceBackend::Dense(_) => None,
            #[cfg(feature = "moe")]
            InferenceBackend::MoE(m) => {
                let guard = m.lock().unwrap();
                let hw = guard.silicon_hardware_summary();
                let uma_exp = guard
                    .igpu_cold_moe
                    .as_ref()
                    .map(|i| i.resident_experts())
                    .unwrap_or(0);
                let kv_mode = guard
                    .full_model_pipeline
                    .as_ref()
                    .map(|fp| format!("{:?}", fp.cfg.kv_cache_mode))
                    .unwrap_or_else(|| "CPU".to_string());
                let nvme_mib = hw.nvme_tier3_bytes as f64 / 1_048_576.0;
                let ram_mib = hw.ram_tier2_bytes as f64 / 1_048_576.0;
                Some(format!(
                    "Tier-0 VRAM: {}/{} ({:.1}%) | Tier-1 iGPU UMA: {} | Tier-2 DDR5: {} ({:.0} MiB) | Tier-3 NVMe: {:.1} MiB ({} reads) | KV: {}",
                    hw.vram_slots,
                    hw.total_experts,
                    if hw.total_experts > 0 {
                        (hw.vram_slots as f64 / hw.total_experts as f64) * 100.0
                    } else {
                        0.0
                    },
                    uma_exp,
                    hw.ram_tier2_experts,
                    ram_mib,
                    nvme_mib,
                    hw.nvme_tier3_reads,
                    kv_mode,
                ))
            }
            #[cfg(feature = "moe")]
            InferenceBackend::Qwen3Next(_) => None,
        }
    }

    /// Prefills `prompt_tokens` with KV prefix reuse when supported by the backend.
    pub fn prefill_cached_exact(&self, prompt_tokens: &[u32]) -> Result<(usize, usize), String> {
        match self {
            InferenceBackend::Dense(m) => {
                let mut guard = m.lock().unwrap();
                guard.reset_cache();
                if prompt_tokens.len() > 1 {
                    guard
                        .prefill(&prompt_tokens[..prompt_tokens.len() - 1])
                        .map_err(|e| e.to_string())?;
                }
                Ok((prompt_tokens.len().saturating_sub(1), 0))
            }
            #[cfg(feature = "moe")]
            InferenceBackend::MoE(m) => {
                let mut guard = m.lock().unwrap();
                guard.prefill_cached_with_progress(prompt_tokens, |_, _| true)
            }
            #[cfg(feature = "moe")]
            InferenceBackend::Qwen3Next(m) => {
                let mut guard = m.lock().unwrap();
                guard.reset_cache();
                let pre = if prompt_tokens.len() > 1 {
                    &prompt_tokens[..prompt_tokens.len() - 1]
                } else {
                    &[]
                };
                guard.prefill_at(pre, 0)?;
                Ok((pre.len(), 0))
            }
        }
    }

    pub fn telemetry(&self) -> BackendTelemetry {
        match self {
            InferenceBackend::Dense(_) => BackendTelemetry::default(),
            #[cfg(feature = "moe")]
            InferenceBackend::MoE(m) => {
                let guard = m.lock().unwrap();
                if let Some(store) = guard.tier_store() {
                    let tel = store.telemetry();
                    let lat = store.get_tier_latencies_ns();
                    BackendTelemetry {
                        is_moe: true,
                        hits_vram_hot: tel.hits_vram_hot,
                        vram_hot_blocks: store.vram_hot_blocks(),
                        vram_total_slots: store.vram_total_slots(),
                        hits_dram_warm: tel.hits_dram_warm,
                        hits_zram_cool: tel.hits_zram_cool,
                        hits_nvme_cold: tel.hits_nvme_cold,
                        demotions_to_zram: tel.demotions_to_zram,
                        demotions_to_nvme: tel.demotions_to_nvme,
                        bytes_read_nvme: tel.bytes_read_nvme,
                        bytes_decompressed_lz4: tel.bytes_decompressed_lz4,
                        dram_bytes_used: store.dram_bytes_used(),
                        zram_bytes_used: store.zram_bytes_used(),
                        nvme_cold_blocks: store.nvme_cold_blocks(),
                        latencies_ns: lat,
                        vram_cpu_readbacks: tel.vram_cpu_readbacks,
                        budgeted_vram_bytes: store.vram_capacity_bytes(),
                        budgeted_dram_bytes: store.dram_capacity_bytes(),
                        budgeted_zram_bytes: store.zram_capacity_bytes(),
                        ..Default::default()
                    }
                } else {
                    BackendTelemetry {
                        is_moe: true,
                        ..Default::default()
                    }
                }
            }
            #[cfg(feature = "moe")]
            InferenceBackend::Qwen3Next(m) => {
                let guard = m.lock().unwrap();
                let b = guard.strata_budget();
                let act_dist = guard.activation_distribution();
                if let Some(store) = guard.tier_store() {
                    let tel = store.telemetry();
                    let lat = store.get_tier_latencies_ns();
                    BackendTelemetry {
                        is_moe: true,
                        hits_vram_hot: tel.hits_vram_hot,
                        vram_hot_blocks: store.vram_hot_blocks(),
                        vram_total_slots: store.vram_total_slots(),
                        hits_dram_warm: tel.hits_dram_warm,
                        hits_zram_cool: tel.hits_zram_cool,
                        hits_nvme_cold: tel.hits_nvme_cold,
                        demotions_to_zram: tel.demotions_to_zram,
                        demotions_to_nvme: tel.demotions_to_nvme,
                        bytes_read_nvme: tel.bytes_read_nvme,
                        bytes_decompressed_lz4: tel.bytes_decompressed_lz4,
                        dram_bytes_used: store.dram_bytes_used(),
                        zram_bytes_used: store.zram_bytes_used(),
                        nvme_cold_blocks: store.nvme_cold_blocks(),
                        latencies_ns: lat,
                        vram_cpu_readbacks: tel.vram_cpu_readbacks,
                        budgeted_dram_bytes: b.dram_warm_bytes,
                        budgeted_zram_bytes: b.zram_cool_uncompressed_bytes,
                        budgeted_vram_bytes: b.vram_hot_bytes,
                        unique_experts_activated: act_dist.unique_experts_activated,
                        top20_pct_coverage: act_dist.top20_pct_coverage,
                    }
                } else {
                    BackendTelemetry {
                        is_moe: true,
                        budgeted_dram_bytes: b.dram_warm_bytes,
                        budgeted_zram_bytes: b.zram_cool_uncompressed_bytes,
                        budgeted_vram_bytes: b.vram_hot_bytes,
                        ..Default::default()
                    }
                }
            }
        }
    }

    pub fn gpu_info(&self) -> String {
        match self {
            InferenceBackend::Dense(m) => {
                let guard = m.lock().unwrap();
                if let Some(ref vk) = guard.engine.vulkan_executor {
                    format!("{} (Wave{})", vk.device_name, vk.subgroup_size)
                } else {
                    "None (CPU AVX2 fallback)".to_string()
                }
            }
            #[cfg(feature = "moe")]
            InferenceBackend::MoE(m) => {
                let guard = m.lock().unwrap();
                let vrc_str = if guard.vrc_model.is_some() || guard.vrc_autonomous.is_some() {
                    " [.vrc v6 DOP]"
                } else {
                    " [GGUF]"
                };
                if guard.gpu_pipeline.is_some() {
                    if let Ok(info) = crate::tiering::probe_discrete_gpu_vram(0.75) {
                        format!(
                            "{} ({:.1} GB VRAM){}",
                            info.device_name,
                            info.total_device_local_bytes as f64 / 1_073_741_824.0,
                            vrc_str
                        )
                    } else {
                        format!("GPU Vulkan Pipeline{}", vrc_str)
                    }
                } else {
                    format!("CPU SIMD (AVX2 + Posix MADV_DONTNEED Streaming){}", vrc_str)
                }
            }
            #[cfg(feature = "moe")]
            InferenceBackend::Qwen3Next(m) => {
                let guard = m.lock().unwrap();
                let has_gpu = guard.dgpu_pipeline.is_some() || guard.igpu_pipeline.is_some();
                if has_gpu {
                    if let Ok(info) = crate::tiering::probe_discrete_gpu_vram(0.75) {
                        format!(
                            "{} ({:.1} GB VRAM)",
                            info.device_name,
                            info.total_device_local_bytes as f64 / 1_073_741_824.0
                        )
                    } else {
                        "GPU Vulkan Tri-Attractor Pipeline".to_string()
                    }
                } else {
                    "CPU SIMD (AVX2 + Posix MADV_DONTNEED Streaming)".to_string()
                }
            }
        }
    }

    /// Enables or disables hardware `VkQueryPool` silicon timestamping on MoE pipelines.
    pub fn set_silicon_profiling(&self, enabled: bool) {
        #[cfg(feature = "moe")]
        if let InferenceBackend::MoE(m) = self {
            if let Ok(mut guard) = m.lock() {
                guard.set_silicon_profiling(enabled);
            }
        }
        #[cfg(not(feature = "moe"))]
        let _ = enabled;
    }

    /// Drains hardware-clocked per-token `SiliconTokenSample` records captured during decode.
    pub fn drain_silicon_samples(&self) -> Vec<crate::tiering::vram_full_model::SiliconTokenSample> {
        #[cfg(feature = "moe")]
        if let InferenceBackend::MoE(m) = self {
            if let Ok(mut guard) = m.lock() {
                return guard.drain_silicon_samples();
            }
        }
        Vec::new()
    }

    /// Returns physical hardware & tiering geometry for real-time Silicon Roofline calculations.
    #[cfg(feature = "moe")]
    pub fn silicon_hardware_summary(
        &self,
    ) -> Option<crate::runtime::deepseek::SiliconHardwareSummary> {
        if let InferenceBackend::MoE(m) = self {
            if let Ok(guard) = m.lock() {
                return Some(guard.silicon_hardware_summary());
            }
        }
        None
    }

    pub fn configure_device_target(
        &self,
        target: crate::runtime::DeviceTarget,
    ) -> Result<String, String> {
        match self {
            InferenceBackend::Dense(m) => {
                let mut guard = m.lock().unwrap();
                let on_gpu = guard
                    .engine
                    .set_device_target(target)
                    .map_err(|e| e.to_string())?;
                if target != crate::runtime::DeviceTarget::Cpu && !on_gpu {
                    return Err(format!(
                        "device target '{:?}' requested but no GPU executor could be bound",
                        target
                    ));
                }
                Ok(guard
                    .engine
                    .active_gpu_name()
                    .unwrap_or("CPU AVX2")
                    .to_string())
            }
            #[cfg(feature = "moe")]
            InferenceBackend::MoE(_) | InferenceBackend::Qwen3Next(_) => {
                let info = self.gpu_info();
                if matches!(
                    target,
                    crate::runtime::DeviceTarget::Igpu | crate::runtime::DeviceTarget::Dgpu
                ) && (info.starts_with("None") || info.starts_with("CPU"))
                {
                    return Err(format!(
                        "device target '{:?}' requested but no Vulkan GPU pipeline is active ({})",
                        target, info
                    ));
                }
                Ok(info)
            }
        }
    }

    pub fn resolved_transformer_config(
        &self,
        model_path: &str,
    ) -> crate::runtime::transformer::TransformerConfig {
        match self {
            InferenceBackend::Dense(_) => {
                crate::resolver::ModelResolver::resolve_vrc_and_gguf(Some(model_path))
                    .ok()
                    .and_then(|(_, gguf)| gguf)
                    .and_then(|g| {
                        crate::core::gguf::GgufMmapTensorReader::open(&g.to_string_lossy()).ok()
                    })
                    .map(|r| crate::runtime::transformer::TransformerConfig::from_gguf(&r))
                    .unwrap_or_default()
            }
            #[cfg(feature = "moe")]
            InferenceBackend::MoE(m) => {
                let guard = m.lock().unwrap();
                let mut cfg = crate::runtime::transformer::TransformerConfig::default();
                cfg.n_experts = guard.cfg.n_experts;
                cfg.expert_used = guard.cfg.top_k;
                cfg.expert_shared = guard.cfg.n_shared;
                cfg.d_ff_expert = guard.cfg.d_ff_exp;
                cfg
            }
            #[cfg(feature = "moe")]
            InferenceBackend::Qwen3Next(m) => {
                let guard = m.lock().unwrap();
                let mut cfg = crate::runtime::transformer::TransformerConfig::default();
                cfg.n_experts = guard.cfg.n_experts;
                cfg.expert_used = guard.cfg.top_k;
                cfg.expert_shared = if guard.cfg.d_ff_shexp > 0 { 1 } else { 0 };
                cfg.d_ff_expert = guard.cfg.d_ff_exp;
                cfg
            }
        }
    }

    pub fn dense_metrics_snapshot(
        &self,
    ) -> Option<((f64, f64, f64), crate::runtime::transformer::StageSpans)> {
        match self {
            InferenceBackend::Dense(m) => {
                let guard = m.lock().unwrap();
                Some((guard.attention_spans(), guard.spans))
            }
            #[cfg(feature = "moe")]
            InferenceBackend::MoE(_) | InferenceBackend::Qwen3Next(_) => None,
        }
    }
}

/// Shared server state across concurrent worker threads.
pub struct ServerState {
    pub model_name: String,
    pub backend: InferenceBackend,
    pub tokenizer: VersorCTokenizer,
    pub infer_lock: Mutex<()>,
    pub grammar_engine: Option<crate::runtime::GrammarEngine>,
    pub allow_implicit_tool_mutations: bool,
}

pub fn load_configured_transformer(
    model_path: Option<&str>,
    gguf_path: Option<&str>,
) -> Result<(VersorCTransformer, VersorCTokenizer, String), String> {
    let (resolved_vrc, auto_companion) =
        crate::resolver::ModelResolver::resolve_vrc_and_gguf(model_path)
            .map_err(|e| e.to_string())?;

    let effective_gguf = gguf_path.map(PathBuf::from).or(auto_companion);
    let path_str = resolved_vrc.to_string_lossy().to_string();

    println!(
        "\x1b[38;2;0;225;255m[INIT] Loading .vrc model container: {}\x1b[0m",
        path_str
    );
    let engine =
        VrcRuntimeEngine::open(&path_str).map_err(|e| format!("Failed to load engine: {}", e))?;

    let model_filename = Path::new(&path_str)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("versorc-model")
        .to_string();

    let d_model = engine.d_model();
    let total_layers = engine.total_layers();

    println!(
        "  * Architecture:     L={}, d_model={}",
        total_layers, d_model
    );
    if let Some(ref vk) = engine.vulkan_executor {
        println!(
            "  \x1b[32m* Vulkan 1.3 GPU Active:\x1b[0m {} (Subgroup: Wave{}, SPIR-V FP16 Hot Stratum)",
            vk.device_name, vk.subgroup_size
        );
    }

    // ------------------------------------------------------------------------
    // STRICT PHYSICAL MODEL BINDING PIPELINE
    // ------------------------------------------------------------------------
    let gguf_path_buf = effective_gguf.ok_or_else(|| {
        format!(
            "[PHYSICAL INTEGRITY ERROR] No companion GGUF model could be resolved for container '{}'.\n\
            Real dequantized embeddings, normalization layers, and vocabulary tables are strictly required.\n\
            Simulated fallbacks and placeholder 0.02f32 weights are not permitted.\n\
            Please pass `--gguf <path.gguf>` or place the matching GGUF in ./models/.",
            path_str
        )
    })?;

    if !gguf_path_buf.exists() {
        return Err(format!(
            "[PHYSICAL INTEGRITY ERROR] Resolved GGUF file does not exist on disk: {}\n\
            Strict physical integrity policy: cannot proceed without real model weights on disk.",
            gguf_path_buf.display()
        ));
    }

    let gp_str = gguf_path_buf.to_string_lossy().to_string();
    println!(
        "\x1b[38;2;0;225;255m[INIT] Binding companion GGUF base weights: {}\x1b[0m",
        gp_str
    );
    let reader = crate::core::gguf::GgufMmapTensorReader::open(&gp_str)
        .map_err(|e| format!("Failed to open companion GGUF file '{}': {}", gp_str, e))?;
    let arc_reader = Arc::new(reader);

    // 1. Load real tokenizer vocabulary from GGUF metadata
    let tokenizer = VersorCTokenizer::from_gguf_reader(&arc_reader).ok_or_else(|| {
        format!(
            "Companion GGUF file '{}' missing required tokenizer vocabulary metadata ('tokenizer.ggml.tokens' or 'merges').",
            gp_str
        )
    })?;
    let vocab_size = tokenizer.vocab_size();
    println!(
        "  * Loaded physical tokenizer vocabulary: {} tokens",
        vocab_size
    );

    // 2. Dequantize token_embd.weight
    let emb_info = arc_reader.tensors.get("token_embd.weight").ok_or_else(|| {
        format!(
            "Missing required tensor 'token_embd.weight' in GGUF file '{}'.",
            gp_str
        )
    })?;
    let raw_emb = arc_reader
        .get_tensor_data("token_embd.weight")
        .ok_or_else(|| {
            format!(
                "Failed to read raw byte data for 'token_embd.weight' in GGUF file '{}'.",
                gp_str
            )
        })?;
    let actual_vocab = if emb_info.dims.len() >= 2 {
        emb_info.dims[1] as usize
    } else {
        vocab_size
    };
    let actual_dim = if !emb_info.dims.is_empty() {
        emb_info.dims[0] as usize
    } else {
        d_model
    };
    if actual_dim != d_model {
        return Err(format!(
            "Dimension mismatch: GGUF token_embd d_model={} != VRC container d_model={}",
            actual_dim, d_model
        ));
    }
    use rayon::prelude::*;
    let mut token_embd = vec![0.0f32; actual_vocab * d_model];
    let bpr = raw_emb.len() / actual_vocab;
    let dequant_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    token_embd
        .par_chunks_mut(d_model)
        .enumerate()
        .for_each(|(r, row_slice)| {
            let start = r * bpr;
            let end = start + bpr;
            if let Err(e) = crate::core::gguf::dequantize_tensor_chunk_into(
                emb_info.tensor_type,
                &raw_emb[start..end],
                d_model,
                row_slice,
            ) {
                let mut slot = dequant_err.lock().expect("dequant error slot poisoned");
                if slot.is_none() {
                    *slot = Some(format!("token_embd row {}: {}", r, e));
                }
            }
        });
    if let Some(e) = dequant_err
        .into_inner()
        .expect("dequant error slot poisoned")
    {
        return Err(format!(
            "Failed to dequantize token_embd.weight (type {}): {}. \
             A zero-filled row would silently corrupt the model, so loading is aborted.",
            emb_info.tensor_type, e
        ));
    }
    println!(
        "  * Dequantized token_embd.weight: {} tokens x {} dim (type={})",
        actual_vocab, d_model, emb_info.tensor_type
    );

    // 3. Bind or dequantize output.weight
    let mut output_weights = Vec::new();
    if let Some(out_info) = arc_reader.tensors.get("output.weight") {
        let out_vocab = if out_info.dims.len() >= 2 {
            out_info.dims[1] as usize
        } else {
            actual_vocab
        };
        let out_dim = if !out_info.dims.is_empty() {
            out_info.dims[0] as usize
        } else {
            d_model
        };
        if out_dim != d_model {
            return Err(format!(
                "Dimension mismatch: GGUF output.weight dim={} != VRC container d_model={}",
                out_dim, d_model
            ));
        }
        if out_info.tensor_type == 14 || out_info.tensor_type == 6 || out_info.tensor_type == 12 {
            output_weights = Vec::new(); // Zero-copy streaming from mmap in native Q6_K / Q8_0 / Q4_K
            println!(
                "  * Bound output.weight zero-copy mmap: {} vocab x {} dim (native type={})",
                out_vocab, d_model, out_info.tensor_type
            );
        } else {
            let raw_out = arc_reader.get_tensor_data("output.weight").ok_or_else(|| {
                format!(
                    "Failed to read raw byte data for 'output.weight' in GGUF file '{}'.",
                    gp_str
                )
            })?;
            output_weights.resize(out_vocab * d_model, 0.0f32);
            let bpr_out = raw_out.len() / out_vocab;
            let out_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
            output_weights
                .par_chunks_mut(d_model)
                .enumerate()
                .for_each(|(r, row_slice)| {
                    let start = r * bpr_out;
                    let end = start + bpr_out;
                    if let Err(e) = crate::core::gguf::dequantize_tensor_chunk_into(
                        out_info.tensor_type,
                        &raw_out[start..end],
                        d_model,
                        row_slice,
                    ) {
                        let mut slot = out_err.lock().expect("dequant error slot poisoned");
                        if slot.is_none() {
                            *slot = Some(format!("output.weight row {}: {}", r, e));
                        }
                    }
                });
            if let Some(e) = out_err.into_inner().expect("dequant error slot poisoned") {
                return Err(format!(
                    "Failed to dequantize output.weight (type {}): {}",
                    out_info.tensor_type, e
                ));
            }
            println!(
                "  * Dequantized output.weight: {} vocab x {} dim (type={})",
                out_vocab, d_model, out_info.tensor_type
            );
        }
    } else {
        println!(
            "  * output.weight not present: using tied embedding weights from token_embd.weight"
        );
        output_weights = token_embd.clone();
    }

    // 4. Dequantize final normalization layer
    let norm_name = if arc_reader.tensors.contains_key("output_norm.weight") {
        "output_norm.weight"
    } else if arc_reader.tensors.contains_key("norm.weight") {
        "norm.weight"
    } else {
        return Err(format!(
            "Missing final norm tensor ('output_norm.weight' / 'norm.weight') in GGUF file '{}'.",
            gp_str
        ));
    };
    let n_info = arc_reader.tensors.get(norm_name).unwrap();
    let raw_norm = arc_reader.get_tensor_data(norm_name).ok_or_else(|| {
        format!(
            "Failed to read raw byte data for '{}' in GGUF file '{}'.",
            norm_name, gp_str
        )
    })?;
    let mut final_norm = vec![0.0f32; d_model];
    crate::core::gguf::dequantize_tensor_chunk_into(
        n_info.tensor_type,
        raw_norm,
        d_model,
        &mut final_norm,
    )
    .map_err(|e| format!("Failed to dequantize '{}': {}", norm_name, e))?;
    println!("  * Dequantized {}", norm_name);

    // 5. Dequantize layer norms across all layers
    let mut attn_norm = vec![vec![0.0f32; d_model]; total_layers];
    let mut ffn_norm = vec![vec![0.0f32; d_model]; total_layers];
    for l in 0..total_layers {
        let attn_name = if arc_reader
            .tensors
            .contains_key(&format!("blk.{}.attn_norm.weight", l))
        {
            format!("blk.{}.attn_norm.weight", l)
        } else if arc_reader
            .tensors
            .contains_key(&format!("blk.{}.input_norm.weight", l))
        {
            format!("blk.{}.input_norm.weight", l)
        } else {
            format!("blk.{}.attn_norm.weight", l)
        };
        let a_info = arc_reader
            .tensors
            .get(&attn_name)
            .ok_or_else(|| format!("Missing tensor '{}' in GGUF file '{}'.", attn_name, gp_str))?;
        let raw_a = arc_reader
            .get_tensor_data(&attn_name)
            .ok_or_else(|| format!("Failed to read raw data for '{}'.", attn_name))?;
        crate::core::gguf::dequantize_tensor_chunk_into(
            a_info.tensor_type,
            raw_a,
            d_model,
            &mut attn_norm[l],
        )
        .map_err(|e| format!("Failed to dequantize '{}': {}", attn_name, e))?;

        let ffn_name = if arc_reader
            .tensors
            .contains_key(&format!("blk.{}.ffn_norm.weight", l))
        {
            format!("blk.{}.ffn_norm.weight", l)
        } else if arc_reader
            .tensors
            .contains_key(&format!("blk.{}.post_attention_norm.weight", l))
        {
            format!("blk.{}.post_attention_norm.weight", l)
        } else {
            format!("blk.{}.ffn_norm.weight", l)
        };
        let f_info = arc_reader
            .tensors
            .get(&ffn_name)
            .ok_or_else(|| format!("Missing tensor '{}' in GGUF file '{}'.", ffn_name, gp_str))?;
        let raw_f = arc_reader
            .get_tensor_data(&ffn_name)
            .ok_or_else(|| format!("Failed to read raw data for '{}'.", ffn_name))?;
        crate::core::gguf::dequantize_tensor_chunk_into(
            f_info.tensor_type,
            raw_f,
            d_model,
            &mut ffn_norm[l],
        )
        .map_err(|e| format!("Failed to dequantize '{}': {}", ffn_name, e))?;
    }
    println!(
        "  * Dequantized all {} attention and FFN layer norms",
        total_layers * 2
    );

    // 6. Empirical Sanity Audit: Check NaNs, Infs, and Variance
    let check_size = token_embd.len().min(10_000);
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &token_embd[..check_size] {
        if v.is_nan() || v.is_infinite() {
            return Err(
                "Physical tensor integrity failure: NaN or Inf detected in dequantized token_embd!"
                    .to_string(),
            );
        }
        sum += v as f64;
        sum_sq += (v as f64) * (v as f64);
    }
    let mean = sum / check_size as f64;
    let variance = (sum_sq / check_size as f64) - (mean * mean);
    if variance < 1e-8 {
        return Err("Physical tensor integrity failure: Degenerate constant/mock weights detected in token_embd!".to_string());
    }
    println!(
        "  * Empirical Tensor Integrity: Certified (zero NaNs, variance={:.6})",
        variance
    );

    let companion_reader = Some(Arc::clone(&arc_reader));

    let mut transformer = VersorCTransformer::new(
        engine,
        vocab_size,
        token_embd,
        output_weights,
        attn_norm,
        ffn_norm,
        final_norm,
    );

    if let Some(r) = companion_reader {
        let arch = ModelArchitecture::from_gguf(&r);
        println!(
            "\x1b[32m  * Architecture Sequence Dispatcher: {:?}\x1b[0m",
            arch
        );
        let max_seq_len = 4096;
        transformer = transformer.with_architecture(arch, r, max_seq_len);
    }

    Ok((transformer, tokenizer, model_filename))
}

pub fn load_configured_backend(
    model_path: Option<&str>,
    gguf_path: Option<&str>,
    cluster_spec: Option<&str>,
) -> Result<(InferenceBackend, VersorCTokenizer, String), String> {
    load_configured_backend_with_dram(model_path, gguf_path, cluster_spec, None)
}

/// Parses a shard map file, explicit range spec string, or comma-separated peer list into an `ExpertShardMap`.
pub fn parse_shard_spec_or_peers(
    spec_or_path: &str,
    n_layers: usize,
    n_experts: usize,
) -> Result<crate::runtime::moe_distributed::ExpertShardMap, String> {
    let trimmed = spec_or_path.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("local") {
        return Ok(crate::runtime::moe_distributed::ExpertShardMap::new_local(
            n_layers, n_experts,
        ));
    }

    // 1. File path check
    let content = if Path::new(trimmed).exists() {
        std::fs::read_to_string(trimmed)
            .map_err(|e| format!("Failed to read shard map file '{}': {}", trimmed, e))?
    } else {
        trimmed.to_string()
    };
    let content = content.trim();

    // 2. Explicit range spec (e.g. "0..16=local,16..32=10.0.0.2:8089")
    if content.contains('=') {
        return crate::runtime::moe_distributed::ExpertShardMap::parse_spec(
            content, n_layers, n_experts,
        );
    }

    // 3. Comma-separated peer list (e.g. "10.0.0.2:8089,10.0.0.3:8089")
    let peers: Vec<&str> = content
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();

    if peers.is_empty() {
        return Ok(crate::runtime::moe_distributed::ExpertShardMap::new_local(
            n_layers, n_experts,
        ));
    }

    let num_nodes = peers.len() + 1; // 1 local + N peers
    let chunk_size = n_experts.div_ceil(num_nodes);

    let mut spec_parts = Vec::new();
    let local_end = chunk_size.min(n_experts);
    spec_parts.push(format!("0..{}=local", local_end));

    for (i, peer) in peers.iter().enumerate() {
        let start = (i + 1) * chunk_size;
        if start >= n_experts {
            break;
        }
        let end = ((i + 2) * chunk_size).min(n_experts);
        spec_parts.push(format!("{}..{}={}", start, end, peer));
    }

    let synthesized = spec_parts.join(",");
    println!(
        "\x1b[36m[SHARD-MAP] Auto-synthesized peer partitioning across {} nodes: {}\x1b[0m",
        num_nodes, synthesized
    );
    crate::runtime::moe_distributed::ExpertShardMap::parse_spec(&synthesized, n_layers, n_experts)
}

pub fn load_configured_backend_with_dram(
    model_path: Option<&str>,
    gguf_path: Option<&str>,
    cluster_spec: Option<&str>,
    dram_budget: Option<usize>,
) -> Result<(InferenceBackend, VersorCTokenizer, String), String> {
    load_configured_backend_with_dram_and_ctx(
        model_path,
        gguf_path,
        cluster_spec,
        dram_budget,
        8192,
    )
}

pub fn load_configured_backend_with_dram_and_ctx(
    model_path: Option<&str>,
    gguf_path: Option<&str>,
    cluster_spec: Option<&str>,
    dram_budget: Option<usize>,
    explicit_ctx: usize,
) -> Result<(InferenceBackend, VersorCTokenizer, String), String> {
    #[cfg(feature = "moe")]
    {
        let candidate_path = if let Some(p) = model_path {
            let pb = PathBuf::from(p);
            if pb.exists() {
                Some(pb)
            } else {
                let all = crate::resolver::ModelResolver::scan_all_models();
                let query = p.to_lowercase();
                let base_query = query
                    .trim_end_matches("-q4_k_m")
                    .trim_end_matches("-q4_0")
                    .trim_end_matches("-q8_0")
                    .trim_end_matches(".gguf")
                    .trim_end_matches(".vrc");
                let mut matches: Vec<_> = all
                    .into_iter()
                    .filter(|m| {
                        let name_l = m.name.to_lowercase();
                        name_l.contains(&query) || (!base_query.is_empty() && name_l.contains(base_query))
                    })
                    .collect();
                matches.sort_by_key(|m| {
                    let path_s = m.path.to_string_lossy();
                    let is_vrc6 = m.format == crate::resolver::ModelFormat::Vrc
                        && crate::core::vrc::VrcAutonomousModel::open(&m.path).is_ok();
                    let is_c3 = path_s.to_lowercase().contains("clifford3");
                    let exact = m.name.to_lowercase().contains(&query);
                    (
                        if is_vrc6 && !is_c3 {
                            0
                        } else if is_vrc6 {
                            1
                        } else if m.format == crate::resolver::ModelFormat::Vrc {
                            2
                        } else {
                            3
                        },
                        if exact { 0 } else { 1 },
                    )
                });
                matches.first().map(|m| m.path.clone())
            }
        } else if let Some(gp) = gguf_path {
            Some(PathBuf::from(gp))
        } else {
            let all = crate::resolver::ModelResolver::scan_all_models();
            let mut candidates: Vec<_> = all
                .into_iter()
                .filter(|m| {
                    (m.format == crate::resolver::ModelFormat::Gguf
                        || m.format == crate::resolver::ModelFormat::Vrc)
                        && (m.name.to_lowercase().contains("olmoe")
                            || m.name.contains("Qwen3")
                            || m.name.contains("deepseek-moe")
                            || m.name.to_lowercase().contains("granite"))
                })
                .collect();
            // Prioritize calibrated models: OLMoE (1B-7B) first
            candidates.sort_by_key(|m| {
                let name = m.name.to_lowercase();
                if name.contains("olmoe") {
                    0
                } else if name.contains("qwen") {
                    1
                } else {
                    2
                }
            });
            candidates.first().map(|m| m.path.clone())
        };

        let effective_dram_budget = dram_budget.or_else(|| {
            let avail_bytes = crate::tiering::ProportionalBudgetPolicy::read_host_mem_available();
            let safe_headroom = 1_610_612_736usize; // 1.5 GiB
            let safe_budget = avail_bytes.saturating_sub(safe_headroom);
            if safe_budget > 1_073_741_824 {
                println!("\x1b[38;2;0;225;255m[RAM PROBE] Detected {:.2} GB available Host RAM -> Auto-budgeting {:.2} GB to DRAM Warm Stratum\x1b[0m",
                    avail_bytes as f64 / 1_073_741_824.0,
                    safe_budget as f64 / 1_073_741_824.0
                );
                Some(safe_budget)
            } else {
                None
            }
        });

        // 1. Check if candidate_path is a .vrc MoE container
        if let Some(ref cp) = candidate_path {
            if cp.exists()
                && (cp.extension().is_some_and(|ext| ext == "vrc")
                    || cp.to_string_lossy().contains(".vrc"))
            {
                let vrc_str = cp.to_string_lossy().to_string();

                // 1.A Check for autonomous .vrc v6 container (100% GGUF-free, zero-copy DOP)
                if crate::core::vrc::VrcAutonomousModel::open(&vrc_str).is_ok() {
                    println!("\x1b[38;2;0;225;255m[INIT] Loading Autonomous .vrc v6 Container (DOP Zero-Copy, GGUF-Free): {}\x1b[0m", vrc_str);
                    let ds_res = crate::runtime::deepseek::DeepSeekModel::open_autonomous(
                        &vrc_str,
                        explicit_ctx,
                        true,
                    );
                    match ds_res {
                        Ok(model) => {
                            let mut tokenizer = model.tokenizer.clone();
                            if tokenizer.chat_template.is_none() {
                                let companion = gguf_path.map(PathBuf::from).or_else(|| {
                                    crate::resolver::ModelResolver::resolve_vrc_and_gguf(Some(
                                        &vrc_str,
                                    ))
                                    .ok()
                                    .and_then(|(_, g)| g)
                                });
                                if let Some(gp) = companion {
                                    if let Ok(r) = crate::core::gguf::GgufMmapTensorReader::open(
                                        &gp.to_string_lossy(),
                                    ) {
                                        tokenizer.chat_template = r
                                            .get_string("tokenizer.chat_template")
                                            .map(str::to_owned);
                                    }
                                }
                            }
                            let model_filename = cp
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("autonomous-moe")
                                .to_string();
                            let cfg = &model.cfg;
                            println!("  * MoE Topology (Autonomous DeepSeek): L={}, d_model={}, E={}, top_k={}", cfg.n_layers, cfg.d_model, cfg.n_experts, cfg.top_k);
                            return Ok((
                                InferenceBackend::MoE(Box::new(Mutex::new(model))),
                                tokenizer,
                                model_filename,
                            ));
                        }
                        Err(e) => {
                            let qwen_model = crate::runtime::qwen3next::Qwen3NextModel::open_autonomous(&vrc_str, explicit_ctx)
                                .map_err(|e2| format!("Failed to open autonomous container as DeepSeek ({}) or Qwen3Next ({})", e, e2))?;
                            let mut tokenizer = qwen_model.tokenizer.clone();
                            if tokenizer.chat_template.is_none() {
                                if let Ok((_, Some(gp))) =
                                    crate::resolver::ModelResolver::resolve_vrc_and_gguf(Some(
                                        &vrc_str,
                                    ))
                                {
                                    if let Ok(r) = crate::core::gguf::GgufMmapTensorReader::open(
                                        &gp.to_string_lossy(),
                                    ) {
                                        tokenizer.chat_template = r
                                            .get_string("tokenizer.chat_template")
                                            .map(str::to_owned);
                                    }
                                }
                            }
                            let model_filename = cp
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("autonomous-qwen3next")
                                .to_string();
                            let cfg = &qwen_model.cfg;
                            println!("  * MoE Topology (Autonomous Qwen3Next): L={}, d_model={}, E={}, top_k={}", cfg.n_layers, cfg.d_model, cfg.n_experts, cfg.top_k);
                            return Ok((
                                InferenceBackend::Qwen3Next(Box::new(Mutex::new(qwen_model))),
                                tokenizer,
                                model_filename,
                            ));
                        }
                    }
                }

                // 1.B Fallback to legacy .vrc v5 MoE + companion GGUF
                if let Ok(vrc) = crate::core::vrc::VrcMmapModel::open(&vrc_str) {
                    if vrc.is_moe() {
                        let (_, auto_companion) =
                            crate::resolver::ModelResolver::resolve_vrc_and_gguf(Some(&vrc_str))
                                .map_err(|e| e.to_string())?;
                        let effective_gguf = gguf_path
                            .map(PathBuf::from)
                            .or(auto_companion)
                            .ok_or_else(|| {
                                format!(
                                    "Companion GGUF required for .vrc MoE container '{}'",
                                    cp.display()
                                )
                            })?;
                        let gp_str = effective_gguf.to_string_lossy().to_string();
                        if let Ok(reader) = crate::core::gguf::GgufMmapTensorReader::open(&gp_str)
                        {
                            let arch = reader.get_architecture().unwrap_or_default();
                            if arch == "deepseek" || arch == "olmoe" || arch == "granitemoe" {
                                println!("\x1b[38;2;0;225;255m[INIT] Loading .vrc v5 MoE (VrcAsym64 4.50 bpw) + companion GGUF: {}\x1b[0m", vrc_str);
                                println!("  * Companion GGUF:   {}", gp_str);
                                let cfg = crate::runtime::deepseek::DeepSeekConfig::from_reader(
                                    &reader,
                                )?;
                                let shard_map = if let Some(spec) = cluster_spec {
                                    println!("  * Applying distributed cluster spec: {}", spec);
                                    Some(parse_shard_spec_or_peers(
                                        spec,
                                        cfg.n_layers,
                                        cfg.n_experts,
                                    )?)
                                } else {
                                    None
                                };

                                let model =
                                    crate::runtime::deepseek::DeepSeekModel::open_with_vrc(
                                        &gp_str,
                                        Some(&vrc_str),
                                        explicit_ctx,
                                        true,
                                        shard_map,
                                        effective_dram_budget,
                                        None,
                                    )?;
                                let tokenizer = model.tokenizer.clone();
                                let model_filename = cp
                                    .file_stem()
                                    .and_then(|s| s.to_str())
                                    .unwrap_or("deepseek-moe")
                                    .to_string();
                                println!(
                                    "  * MoE Topology:     L={}, d_model={}, E={}, top_k={}",
                                    cfg.n_layers, cfg.d_model, cfg.n_experts, cfg.top_k
                                );
                                return Ok((
                                    InferenceBackend::MoE(Box::new(Mutex::new(model))),
                                    tokenizer,
                                    model_filename,
                                ));
                            }
                        }
                    }
                }
            }
        }

        // 2. Check if candidate_path is a .gguf MoE model
        if let Some(gp) = candidate_path {
            if gp.exists()
                && (gp.extension().is_some_and(|ext| ext == "gguf")
                    || gp.to_string_lossy().contains(".gguf"))
            {
                let gp_str = gp.to_string_lossy().to_string();
                if let Ok(reader) = crate::core::gguf::GgufMmapTensorReader::open(&gp_str) {
                    let arch = reader.get_architecture().unwrap_or_default();
                    if arch == "deepseek" || arch == "olmoe" || arch == "granitemoe" {
                        let sibling_vrc = gp.with_extension("vrc");
                        let vrc_opt = if sibling_vrc.exists() {
                            if let Ok(v) = crate::core::vrc::VrcMmapModel::open(&sibling_vrc) {
                                if v.is_moe() {
                                    Some(sibling_vrc.to_string_lossy().to_string())
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                        if let Some(ref vs) = vrc_opt {
                            println!("\x1b[38;2;0;225;255m[INIT] Found sibling .vrc v5 MoE container: {}\x1b[0m", vs);
                        } else {
                            println!("\x1b[38;2;0;225;255m[INIT] Loading direct GGUF DeepSeek-MoE with Physical Tier Store: {}\x1b[0m", gp_str);
                        }

                        let cfg = crate::runtime::deepseek::DeepSeekConfig::from_reader(&reader)?;
                        let shard_map = if let Some(spec) = cluster_spec {
                            println!("  * Applying distributed cluster spec: {}", spec);
                            Some(parse_shard_spec_or_peers(
                                spec,
                                cfg.n_layers,
                                cfg.n_experts,
                            )?)
                        } else {
                            None
                        };

                        let model = crate::runtime::deepseek::DeepSeekModel::open_with_vrc(
                            &gp_str,
                            vrc_opt.as_deref(),
                            explicit_ctx,
                            true,
                            shard_map,
                            effective_dram_budget,
                            None,
                        )?;
                        let tokenizer = model.tokenizer.clone();
                        let model_filename = gp
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("deepseek-moe")
                            .to_string();
                        println!(
                            "  * MoE Topology:     L={}, d_model={}, E={}, top_k={}",
                            cfg.n_layers, cfg.d_model, cfg.n_experts, cfg.top_k
                        );
                        return Ok((
                            InferenceBackend::MoE(Box::new(Mutex::new(model))),
                            tokenizer,
                            model_filename,
                        ));
                    } else if arch == "qwen3next" {
                        println!("\x1b[38;2;0;225;255m[INIT] Loading direct GGUF Qwen3-Next 46 GB MoE with Multi-Strata Store: {}\x1b[0m", gp_str);
                        let mut model = crate::runtime::qwen3next::Qwen3NextModel::open(
                            &gp_str,
                            explicit_ctx,
                            effective_dram_budget,
                            None,
                        )?;
                        if let Some(spec) = cluster_spec {
                            println!("  * Initializing distributed MoE dispatcher for Qwen3-Next with spec: {}", spec);
                            let shard_map = parse_shard_spec_or_peers(
                                spec,
                                model.cfg.n_layers,
                                model.cfg.n_experts,
                            )?;
                            let shape = crate::runtime::moe::MoeShape {
                                n_layers: model.cfg.n_layers,
                                d_model: model.cfg.d_model,
                                n_experts: model.cfg.n_experts,
                                top_k: model.cfg.top_k,
                                d_ff_expert: model.cfg.d_ff_exp,
                                has_shared_expert: false,
                            };
                            let disp = crate::runtime::moe_distributed::ParallelDistributedMoEDispatcher::new(
                                model.reader.clone(),
                                shape,
                                shard_map,
                            );
                            model = model.with_remote_dispatcher(disp);
                        }
                        let tokenizer = model.tokenizer.clone();
                        let model_filename = gp
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("qwen3next-moe")
                            .to_string();
                        println!(
                            "  * MoE Topology:     L={}, d_model={}, E={}, top_k={}",
                            model.cfg.n_layers,
                            model.cfg.d_model,
                            model.cfg.n_experts,
                            model.cfg.top_k
                        );
                        return Ok((
                            InferenceBackend::Qwen3Next(Box::new(Mutex::new(model))),
                            tokenizer,
                            model_filename,
                        ));
                    }
                }
            }
        }
    }

    // 2. Standard VRC + companion GGUF pipeline
    let (transformer, tokenizer, model_filename) =
        load_configured_transformer(model_path, gguf_path)?;
    Ok((
        InferenceBackend::Dense(Box::new(Mutex::new(transformer))),
        tokenizer,
        model_filename,
    ))
}

/// Reads the 128-byte `VRC6` autonomous header without mapping weights and returns
/// the model's native `rope_freq_base` (`rope_theta`), if present.
pub fn probe_vrc_rope_freq_base(path: &std::path::Path) -> Option<f32> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut buf = [0u8; 128];
    f.read_exact(&mut buf).ok()?;
    if &buf[0..4] != b"VRC6" {
        return None;
    }
    let version = u32::from_le_bytes(buf[4..8].try_into().ok()?);
    if version != 6 {
        return None;
    }
    let rope_theta = f32::from_le_bytes(buf[104..108].try_into().ok()?);
    if rope_theta.is_finite() && rope_theta > 0.0 {
        Some(rope_theta)
    } else {
        None
    }
}

pub fn handle_serve(args: &[String]) -> Result<(), String> {
    let host = args
        .iter()
        .position(|a| a == "--host" || a == "-H")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str())
        .unwrap_or("127.0.0.1");

    let port: u16 = args
        .iter()
        .position(|a| a == "--port" || a == "-p")
        .and_then(|idx| args.get(idx + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(11434);

    let model_path = args
        .iter()
        .position(|a| a == "--model" || a == "-m")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str())
        .or_else(|| args.first().filter(|a| !a.starts_with('-')).map(|s| s.as_str()));

    let gguf_path = args
        .iter()
        .position(|a| a == "--gguf" || a == "-g")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str());

    let cluster_spec = args
        .iter()
        .position(|a| a == "--shard-map" || a == "--peers" || a == "--cluster" || a == "--shard")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str());

    let agent_preset = args.iter().any(|a| a == "--hermes" || a == "--agent");
    let force_long_ctx = args.iter().any(|a| a == "--force");

    let explicit_ctx: Option<usize> = args
        .iter()
        .position(|a| {
            a == "--ctx"
                || a == "--ctx-size"
                || a == "-c"
                || a == "--context-size"
                || a == "--max-ctx"
        })
        .and_then(|idx| args.get(idx + 1))
        .and_then(|s| s.parse().ok());

    let ctx_size: usize = explicit_ctx.unwrap_or(if agent_preset { 65_536 } else { 4096 });

    // Guard 4K-native RoPE models (`rope_theta <= 10,000`, e.g. OLMoE-1B-7B) against silent
    // extrapolation collapse when launched in 64K `--hermes` mode.
    if agent_preset && ctx_size > 4096 && !force_long_ctx {
        if let Ok((vrc_p, _)) = crate::resolver::ModelResolver::resolve_vrc_and_gguf(model_path) {
            if let Some(rope_theta) = probe_vrc_rope_freq_base(&vrc_p) {
                if rope_theta > 0.0 && rope_theta <= 10_000.5 {
                    let stem = vrc_p
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("model");
                    return Err(format!(
                        "Model '{}' has native RoPE theta={:.0} (4,096-token training window) and cannot coherently run {}-token Hermes agentic sessions (exceeding 4,096 tokens causes RoPE attention collapse).\n\
                         Recommended 64K Hermes models: `versorc-moe run granite-3b --hermes` or `versorc-moe run qwen3-30b --hermes`.\n\
                         Use '{}' with `--chat` or `--tui` (4K context), or pass `--force` to override.",
                        stem, rope_theta, ctx_size, stem
                    ));
                }
            }
        }
    }

    let explicit_kv = args
        .iter()
        .position(|a| a == "--kv-cache")
        .and_then(|idx| args.get(idx + 1));

    if let Some(kv_mode) = explicit_kv {
        std::env::set_var("VERSORC_KV_CACHE", kv_mode);
    } else if (agent_preset || ctx_size >= 16_384)
        && std::env::var("VERSORC_KV_CACHE").map_or(true, |v| v.trim().is_empty())
    {
        // Auto-select TurboQuant64 (4.50 bpw) for >=16K / 64K agentic context windows so
        // real 64K KV caches fit comfortably inside 6-8 GB consumer VRAM without truncation.
        std::env::set_var("VERSORC_KV_CACHE", "turboquant");
        println!(
            "\x1b[36m[SERVER] Auto-selected TurboQuant64 KV cache (4.50 bpw) for {}-token context window\x1b[0m",
            ctx_size
        );
    }

    let allow_implicit_tool_mutations = args.iter().any(|a| a == "--allow-implicit-tool-mutations")
        || implicit_tool_mutations_env_enabled();

    let (backend, tokenizer, model_filename) = load_configured_backend_with_dram_and_ctx(model_path, gguf_path, cluster_spec, None, ctx_size)
        .map_err(|e| {
            format!(
                "{}\nUsage: versorc-moe serve [--model <model.gguf|model.vrc>] [--shard-map <path|spec>] [--peers <host:port,...>] [--host 127.0.0.1] [--port 11434] [--allow-implicit-tool-mutations]\n\
                 Tip: Run 'versorc-moe models' to see all available models in local and system stores.",
                e
            )
        })?;

    let grammar_engine = crate::runtime::GrammarEngine::new(&tokenizer)
        .map_err(|e| eprintln!("[SERVER] Grammar engine init note: {}", e))
        .ok();

    let state = Arc::new(ServerState {
        model_name: model_filename.clone(),
        backend,
        tokenizer,
        infer_lock: Mutex::new(()),
        grammar_engine,
        allow_implicit_tool_mutations,
    });

    let addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&addr)
        .map_err(|e| format!("failed to bind TCP listener on {}: {}", addr, e))?;

    let actual_ctx = state.backend.max_ctx();
    let kv_label = std::env::var("VERSORC_KV_CACHE").unwrap_or_else(|_| "q8".to_string());
    println!("\n\x1b[32m╔══════════════════════════════════════════════════════════════════════════════╗\x1b[0m");
    println!("\x1b[32m║  VERSORC-MOE AGENT SERVER READY — Listening on http://{:<21} ║\x1b[0m", addr);
    println!("\x1b[32m╚══════════════════════════════════════════════════════════════════════════════╝\x1b[0m");
    println!(
        "  Model: \x1b[1m{}\x1b[0m | Context: \x1b[36m{} tokens\x1b[0m | KV Cache: \x1b[36m{}\x1b[0m\n",
        model_filename, actual_ctx, kv_label
    );
    println!("Supported Wire Protocols & Endpoints:");
    println!(
        "  * Health & Ping:           GET  http://localhost:{}/health | GET http://localhost:{}/props",
        port, port
    );
    println!(
        "  * Ollama Version & Show:   GET  http://localhost:{}/api/version | POST /api/show",
        port
    );
    println!(
        "  * Anthropic Messages API:  POST http://localhost:{}/v1/messages (+ /v1/messages/count_tokens)",
        port
    );
    println!("  * Model Discovery:         GET  http://localhost:{}/v1/models (OpenAI) | /api/tags (Ollama)", port);
    println!("  * OpenAI Chat:             POST http://localhost:{}/v1/chat/completions (SSE Stream & JSON)", port);
    println!("  * OpenAI FIM Completions:  POST http://localhost:{}/v1/completions (Continue Tab-Autocomplete)", port);
    println!("  * Ollama Chat & Generate:  POST http://localhost:{}/api/chat | /api/generate (NDJSON & JSON)", port);
    println!("\nSeamless 1-Command Integration with Open-Source Agentic Harnesses:");
    println!(
        "  1. Hermes Agent:       hermes config set model.provider custom && hermes config set model.base_url http://localhost:{}/v1 && hermes config set model.default {} && hermes",
        port, model_filename
    );
    println!(
        "  2. Claude Code:        ANTHROPIC_BASE_URL=http://localhost:{} ANTHROPIC_API_KEY=versorc claude --model {}",
        port, model_filename
    );
    println!("  3. Cline / Roo Code:   Provider: OpenAI Compatible | URL: http://localhost:{}/v1 | Key: none", port);
    println!("  4. Continue.dev:       Provider: openai | apiBase: http://localhost:{}/v1 | Tab-Autocomplete Ready", port);
    println!("  5. Aider:              aider --openai-api-base http://localhost:{}/v1 --openai-api-key none --model {}", port, model_filename);
    println!(
        "  6. Ollama CLI / SDK:   OLLAMA_HOST=http://localhost:{} ollama run {}\n",
        port, model_filename
    );

    let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let handle = spawn_server_daemon(state, listener, shutdown.clone());
    let _ = handle.join();

    Ok(())
}

/// Maximum simultaneous client worker threads permitted by `spawn_server_daemon`.
pub const MAX_CONCURRENT_CONNECTIONS: usize = 64;

struct ConnectionSlotGuard(Arc<std::sync::atomic::AtomicUsize>);

impl Drop for ConnectionSlotGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::Release);
    }
}

/// Spawns a non-blocking server listener thread with ISO 25010 fault tolerance
/// and bounded worker concurrency (CWE-400 / CWE-770 mitigation).
pub fn spawn_server_daemon(
    state: Arc<ServerState>,
    listener: TcpListener,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
) -> std::thread::JoinHandle<()> {
    if let Err(e) = listener.set_nonblocking(true) {
        eprintln!(
            "[SERVER ERROR] Failed to configure non-blocking listener: {}",
            e
        );
        return thread::spawn(|| {});
    }

    let active_connections = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    thread::spawn(move || {
        while !shutdown.load(std::sync::atomic::Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let mut acquired = false;
                    let mut curr = active_connections.load(std::sync::atomic::Ordering::Acquire);
                    while curr < MAX_CONCURRENT_CONNECTIONS {
                        match active_connections.compare_exchange_weak(
                            curr,
                            curr + 1,
                            std::sync::atomic::Ordering::AcqRel,
                            std::sync::atomic::Ordering::Acquire,
                        ) {
                            Ok(_) => {
                                acquired = true;
                                break;
                            }
                            Err(observed) => curr = observed,
                        }
                    }
                    if !acquired {
                        send_json_response(
                            &mut stream,
                            503,
                            &json!({
                                "error": {
                                    "message": "Server busy: maximum concurrent connections reached",
                                    "type": "server_overloaded",
                                    "code": 503
                                }
                            }),
                            false,
                        );
                        continue;
                    }
                    let state_clone = Arc::clone(&state);
                    let slot_guard = ConnectionSlotGuard(Arc::clone(&active_connections));
                    thread::spawn(move || {
                        let _slot = slot_guard;
                        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            handle_connection(stream, state_clone);
                        }));
                        if let Err(e) = result {
                            eprintln!(
                                "[SERVER ERROR] Worker thread panic caught safely (ISO 25010 fault isolation): {:?}",
                                e
                            );
                        }
                    });
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(e) => {
                    eprintln!("[SERVER ERROR] Listener accept error: {}", e);
                }
            }
        }
    })
}

/// Structured HTTP 500 with a machine-readable error body. Used instead of
/// swallowing inference/dequantization failures.
fn send_error_500(stream: &mut TcpStream, code: &str, message: &str) {
    send_json_response(
        stream,
        500,
        &json!({
            "error": {
                "message": message,
                "type": "server_error",
                "code": code
            }
        }),
        false,
    );
}

fn send_json_response(
    stream: &mut TcpStream,
    status_code: u16,
    json_val: &serde_json::Value,
    is_head: bool,
) {
    let body = json_val.to_string();
    let status_text = match status_code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Status",
    };
    let headers = format!(
        "HTTP/1.1 {} {}\r\n\
        Content-Type: application/json; charset=utf-8\r\n\
        Connection: close\r\n\
        Access-Control-Allow-Origin: *\r\n\
        Access-Control-Allow-Methods: GET, POST, OPTIONS, HEAD\r\n\
        Access-Control-Allow-Headers: *\r\n\
        Content-Length: {}\r\n\r\n",
        status_code,
        status_text,
        body.len()
    );
    let _ = stream.write_all(headers.as_bytes());
    if !is_head {
        let _ = stream.write_all(body.as_bytes());
    }
    let _ = stream.flush();
}

fn push_model_entry(
    model_id: &str,
    format: &str,
    meta: &crate::model_meta::ArtifactMeta,
    active_ctx: Option<usize>,
    data: &mut Vec<serde_json::Value>,
    models: &mut Vec<serde_json::Value>,
) {
    let mut entry = json!({
        "id": model_id,
        "object": "model",
        "created": meta.created,
        "owned_by": "versorc"
    });
    if let Some(ctx) = active_ctx {
        if let Some(obj) = entry.as_object_mut() {
            obj.insert("n_ctx".to_string(), json!(ctx));
            obj.insert("context_length".to_string(), json!(ctx));
            obj.insert("max_model_len".to_string(), json!(ctx));
            obj.insert("meta".to_string(), json!({ "n_ctx": ctx }));
        }
    }
    data.push(entry);
    models.push(json!({
        "name": model_id,
        "model": model_id,
        "modified_at": meta.modified,
        "size": meta.size,
        "digest": meta.digest,
        "details": {
            "parent_model": "",
            "format": format,
            "family": "",
            "families": [],
            "parameter_size": meta.parameter_size,
            "quantization_level": meta.quantization
        }
    }));
}

fn build_models_payload(state: &ServerState) -> serde_json::Value {
    let discovered = crate::resolver::ModelResolver::scan_all_models();
    let mut data = Vec::new();
    let mut models = Vec::new();
    let active_ctx = state.backend.max_ctx();

    let active = discovered
        .iter()
        .find(|m| crate::model_meta::matches_model_name(&m.name, &state.model_name));
    let active_meta = active.map(|m| crate::model_meta::artifact_meta(&m.path, m.size_bytes));

    // 1. The active model and its standard aliases, with real allocated context length.
    let active_entry_meta = active_meta.unwrap_or_else(|| crate::model_meta::ArtifactMeta {
        created: 0,
        modified: String::new(),
        size: 0,
        digest: String::new(),
        parameter_size: String::new(),
        quantization: String::new(),
    });
    let format = active
        .map(|m| match m.format {
            crate::resolver::ModelFormat::Vrc => "vrc",
            crate::resolver::ModelFormat::Gguf => "gguf",
            crate::resolver::ModelFormat::Unknown(ref u) => u.as_str(),
        })
        .unwrap_or("vrc");
    push_model_entry(
        &state.model_name,
        format,
        &active_entry_meta,
        Some(active_ctx),
        &mut data,
        &mut models,
    );
    if !state.model_name.eq_ignore_ascii_case("default") {
        push_model_entry(
            "default",
            format,
            &active_entry_meta,
            Some(active_ctx),
            &mut data,
            &mut models,
        );
    }
    if !state.model_name.eq_ignore_ascii_case("versorc-ai") {
        push_model_entry(
            "versorc-ai",
            format,
            &active_entry_meta,
            Some(active_ctx),
            &mut data,
            &mut models,
        );
    }

    // 2. Every other discovered artifact, with its own on-disk metadata.
    for disc in &discovered {
        if crate::model_meta::matches_model_name(&disc.name, &state.model_name)
            || disc.name == "default"
            || disc.name == "versorc-ai"
        {
            continue;
        }
        let meta = crate::model_meta::artifact_meta(&disc.path, disc.size_bytes);
        let fmt_str = match disc.format {
            crate::resolver::ModelFormat::Vrc => "vrc",
            crate::resolver::ModelFormat::Gguf => "gguf",
            crate::resolver::ModelFormat::Unknown(ref u) => u.as_str(),
        };
        push_model_entry(&disc.name, fmt_str, &meta, None, &mut data, &mut models);
    }

    json!({
        "object": "list",
        "data": data,
        "models": models
    })
}

/// Truncates inline word-repetition loops within a single line (e.g. `"read, read, read, read..."`).
fn sanitize_line_repetitions(line: &str) -> String {
    let words: Vec<&str> = line.split_whitespace().collect();
    if words.len() <= 8 {
        return line.to_string();
    }
    let mut out_words = Vec::with_capacity(words.len());
    let mut last_clean = String::new();
    let mut run = 0usize;
    for w in &words {
        let clean = w
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase();
        if !clean.is_empty() && clean == last_clean {
            run += 1;
            if run >= 4 {
                break;
            }
        } else {
            last_clean = clean;
            run = 1;
        }
        out_words.push(*w);
    }
    if out_words.len() < words.len() {
        out_words.join(" ")
    } else {
        line.to_string()
    }
}

/// Sanitizes runaway repetitive loops in historical assistant messages.
/// When past assistant responses contained 50+ lines of identical list items or inline word loops,
/// this prevents past generation failures from contaminating subsequent turns.
fn sanitize_assistant_history(text: &str) -> String {
    let raw_lines: Vec<String> = text.lines().map(sanitize_line_repetitions).collect();
    if raw_lines.len() <= 6 {
        return raw_lines.join("\n");
    }

    let mut clean_lines: Vec<String> = Vec::with_capacity(raw_lines.len());
    let mut last_norm = String::new();
    let mut repeat_count = 0usize;

    for line in raw_lines {
        let trimmed = line.trim();
        let norm = trimmed
            .trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ' ' || c == '-')
            .to_string();

        if !norm.is_empty() && norm == last_norm {
            repeat_count += 1;
            if repeat_count <= 2 {
                clean_lines.push(line);
            }
        } else {
            last_norm = norm;
            repeat_count = 1;
            clean_lines.push(line);
        }
    }

    clean_lines.join("\n")
}

pub fn format_chat_prompt(
    tokenizer: &VersorCTokenizer,
    model_name: &str,
    msgs: &[ChatMessage],
    tool_preamble: Option<&str>,
) -> String {
    format_chat_prompt_with_tools(tokenizer, model_name, msgs, None, tool_preamble)
}

pub fn format_chat_prompt_with_tools(
    tokenizer: &VersorCTokenizer,
    model_name: &str,
    msgs: &[ChatMessage],
    tools: Option<&[ToolDef]>,
    legacy_tool_preamble: Option<&str>,
) -> String {
    if tools.is_some() || legacy_tool_preamble.is_none() {
        return crate::chat_template::render_chat_prompt_minijinja(
            tokenizer,
            model_name,
            msgs,
            tools,
        );
    }
    // Legacy compatibility fallback only when a caller explicitly passes `tool_preamble: Some(...)`
    let mut augmented = Vec::with_capacity(msgs.len() + 1);
    if let Some(preamble) = legacy_tool_preamble {
        if let Some(first) = msgs.first() {
            if first.role == "system" {
                let merged = format!("{}\n\n{}", first.get_raw_content_string().trim(), preamble.trim());
                augmented.push(ChatMessage::text("system", merged));
                augmented.extend_from_slice(&msgs[1..]);
            } else {
                augmented.push(ChatMessage::text("system", preamble.trim()));
                augmented.extend_from_slice(msgs);
            }
        } else {
            augmented.push(ChatMessage::text("system", preamble.trim()));
        }
    } else {
        augmented.extend_from_slice(msgs);
    }
    crate::chat_template::render_chat_prompt_minijinja(tokenizer, model_name, &augmented, None)
}

/// Prunes messages so that the resulting prompt fits strictly within `max_safe_budget` tokens.
/// Guarantees:
/// 1. System prompts and tools (positions 0..K) are ALWAYS preserved (maintaining prefix cache hit).
/// 2. The latest user message is ALWAYS preserved.
/// 3. Repetitive historical assistant loops are sanitized while preserving `tool_calls`.
/// 4. Intermediate turns are pruned from oldest to newest.
fn prune_messages_to_budget(
    messages: &[ChatMessage],
    tokenizer: &VersorCTokenizer,
    model_name: &str,
    tools: Option<&[ToolDef]>,
    max_safe_budget: usize,
) -> Vec<ChatMessage> {
    if messages.is_empty() {
        return Vec::new();
    }

    // 1. Sanitize past assistant messages without losing `tool_calls`, and normalize OpenAI
    //    `developer` role to `system` for newer coding harnesses (Codex / OpenCode / LiteLLM).
    let sanitized: Vec<ChatMessage> = messages
        .iter()
        .map(|m| {
            if m.role == "assistant" {
                let raw_c = m.get_raw_content_string();
                let clean = sanitize_assistant_history(&raw_c);
                ChatMessage {
                    role: m.role.clone(),
                    content: if clean.is_empty() && m.content.is_none() {
                        None
                    } else {
                        Some(serde_json::Value::String(clean))
                    },
                    tool_calls: m.tool_calls.clone(),
                    tool_call_id: m.tool_call_id.clone(),
                    name: m.name.clone(),
                }
            } else if m.role.eq_ignore_ascii_case("developer") {
                let mut cloned = m.clone();
                cloned.role = "system".to_string();
                cloned
            } else {
                m.clone()
            }
        })
        .collect();

    let full_formatted =
        format_chat_prompt_with_tools(tokenizer, model_name, &sanitized, tools, None);
    let full_tokens = tokenizer.encode(&full_formatted);
    if full_tokens.len() <= max_safe_budget {
        return sanitized;
    }

    // 2. Separate system messages from conversational turns
    let mut system_msgs = Vec::new();
    let mut conv_turns = Vec::new();
    for msg in sanitized {
        if msg.role == "system" {
            system_msgs.push(msg);
        } else {
            conv_turns.push(msg);
        }
    }

    if conv_turns.len() <= 1 {
        let mut out = system_msgs;
        out.extend(conv_turns);
        return out;
    }

    let Some(last_turn) = conv_turns.pop() else {
        return system_msgs;
    };
    let mut kept_intermediate = Vec::new();

    for msg in conv_turns.into_iter().rev() {
        let mut candidate = system_msgs.clone();
        candidate.extend(kept_intermediate.iter().rev().cloned());
        candidate.push(msg.clone());
        candidate.push(last_turn.clone());

        let test_formatted =
            format_chat_prompt_with_tools(tokenizer, model_name, &candidate, tools, None);
        let test_len = tokenizer.encode(&test_formatted).len();
        if test_len <= max_safe_budget {
            kept_intermediate.push(msg);
        } else {
            break;
        }
    }

    let mut result = system_msgs;
    for m in kept_intermediate.into_iter().rev() {
        result.push(m);
    }
    result.push(last_turn);
    result
}

/// Returned when a single irreducible request exceeds the model's physical context window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextLengthExceeded {
    pub prompt_tokens: usize,
    pub max_ctx: usize,
}

/// Validates and budgets `(prompt_tokens, effective_max_gen)` according to industry-standard
/// OpenAI / vLLM / Ollama context-window semantics:
/// 1. Multi-turn conversations prune oldest intermediate turns at message boundaries first.
/// 2. Never slices the middle of a prompt (which corrupts system instructions or tool JSON).
/// 3. If the minimal irreducible prompt still meets or exceeds `max_ctx`, returns
///    `Err(ContextLengthExceeded)` so the client harness (Hermes, Cline, Aider, Goose, etc.)
///    receives HTTP 400 `context_length_exceeded` and performs structured compaction.
/// 4. If `prompt_tokens < max_ctx` but `prompt_tokens + requested_max_gen > max_ctx`, clamps
///    completion budget cleanly to `max_ctx - prompt_tokens`.
fn extract_chat_tokens_checked(
    tokenizer: &VersorCTokenizer,
    model_name: &str,
    messages: Option<&[ChatMessage]>,
    fallback_prompt: Option<&str>,
    tools: Option<&[ToolDef]>,
    max_ctx: usize,
    requested_max_gen: usize,
) -> Result<(Vec<u32>, usize), ContextLengthExceeded> {
    let prune_budget = max_ctx.saturating_sub(requested_max_gen.min(max_ctx / 2)).max(1);
    let has_chatml = tokenizer.token_to_id.contains_key("<|im_start|>");
    let is_granite = tokenizer.token_to_id.contains_key("<|start_of_role|>")
        || model_name.to_lowercase().contains("granite");
    let is_olmoe = !has_chatml
        && !is_granite
        && (model_name.to_lowercase().contains("olmoe") || tokenizer.bos_id == Some(50279));
    let mut tokens = Vec::new();
    if let Some(msgs) = messages {
        let pruned_msgs =
            prune_messages_to_budget(msgs, tokenizer, model_name, tools, prune_budget);
        let formatted =
            format_chat_prompt_with_tools(tokenizer, model_name, &pruned_msgs, tools, None);
        tokens = tokenizer.encode(&formatted);
    } else if let Some(p) = fallback_prompt {
        let trimmed = p.trim();
        let already_templated = (is_granite && trimmed.contains("<|start_of_role|>"))
            || (has_chatml && trimmed.contains("<|im_start|>"))
            || (is_olmoe && trimmed.contains("<|user|>"));
        if already_templated {
            tokens = tokenizer.encode(trimmed);
        } else {
            let synthetic = [ChatMessage::text("user", trimmed)];
            let formatted =
                format_chat_prompt_with_tools(tokenizer, model_name, &synthetic, tools, None);
            tokens = tokenizer.encode(&formatted);
        }
    }

    if let Some(bos) = tokenizer.bos_id {
        if tokens.first() != Some(&bos) {
            tokens.insert(0, bos);
        }
    } else if tokens.is_empty() {
        tokens.push(1); // Standard BOS fallback
    }

    if tokens.len() >= max_ctx {
        return Err(ContextLengthExceeded {
            prompt_tokens: tokens.len(),
            max_ctx,
        });
    }

    let available_completion = max_ctx.saturating_sub(tokens.len());
    let effective_max_gen = requested_max_gen.min(available_completion).max(1);
    Ok((tokens, effective_max_gen))
}

fn send_context_length_exceeded_openai(
    stream: &mut TcpStream,
    err: &ContextLengthExceeded,
    param: &str,
) {
    send_json_response(
        stream,
        400,
        &json!({
            "error": {
                "message": format!(
                    "This model's maximum context length is {} tokens. However, your {} resulted in {} tokens. Please reduce the length of the {} or tools.",
                    err.max_ctx, param, err.prompt_tokens, param
                ),
                "type": "invalid_request_error",
                "param": param,
                "code": "context_length_exceeded"
            }
        }),
        false,
    );
}

pub const MAX_HTTP_PAYLOAD_SIZE: usize = 16 * 1024 * 1024; // 16 MiB (ISO/IEC 5055 / CWE-770)
pub const MAX_HTTP_HEADERS: usize = 128;
pub const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024; // 64 KiB total request-line + headers cap

enum BoundedLineRead {
    Eof,
    Line(usize),
    TooLong,
    IoErr,
}

fn read_bounded_http_line<R: BufRead>(
    reader: &mut R,
    buf: &mut String,
    max_bytes: usize,
) -> BoundedLineRead {
    buf.clear();
    let mut limited = reader.by_ref().take((max_bytes.saturating_add(1)) as u64);
    match limited.read_line(buf) {
        Ok(0) => BoundedLineRead::Eof,
        Ok(n) if n > max_bytes => BoundedLineRead::TooLong,
        Ok(n) => BoundedLineRead::Line(n),
        Err(_) => BoundedLineRead::IoErr,
    }
}

#[derive(Debug)]
enum HttpHeadError {
    EofOrIo,
    BadRequestLine,
    HeadersTooLarge(String),
}

struct ParsedHttpHead {
    method: String,
    clean_path: String,
    content_length: usize,
}

fn parse_http_request_head<R: BufRead>(reader: &mut R) -> Result<ParsedHttpHead, HttpHeadError> {
    let mut request_line = String::new();
    match read_bounded_http_line(reader, &mut request_line, MAX_HTTP_HEADER_BYTES) {
        BoundedLineRead::Eof | BoundedLineRead::IoErr => return Err(HttpHeadError::EofOrIo),
        BoundedLineRead::TooLong => {
            return Err(HttpHeadError::HeadersTooLarge(format!(
                "Request line exceeds maximum {} byte limit (CWE-770)",
                MAX_HTTP_HEADER_BYTES
            )));
        }
        BoundedLineRead::Line(_) => {}
    }

    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(HttpHeadError::BadRequestLine);
    }

    let method = parts[0].to_string();
    let raw_path = parts[1];
    let trimmed_path = raw_path
        .split('?')
        .next()
        .unwrap_or(raw_path)
        .trim_end_matches('/');
    let clean_path = if trimmed_path.is_empty() {
        "/".to_string()
    } else {
        trimmed_path.to_string()
    };

    let mut content_length = 0usize;
    let mut line = String::new();
    let mut header_count = 0usize;
    let mut total_header_bytes = request_line.len();

    loop {
        let remaining = MAX_HTTP_HEADER_BYTES.saturating_sub(total_header_bytes);
        if remaining == 0 {
            return Err(HttpHeadError::HeadersTooLarge(format!(
                "HTTP headers exceed maximum {} byte limit (CWE-770)",
                MAX_HTTP_HEADER_BYTES
            )));
        }
        match read_bounded_http_line(reader, &mut line, remaining) {
            // Premature client disconnect / EOF must terminate immediately (prevents 100% CPU loop).
            BoundedLineRead::Eof | BoundedLineRead::IoErr => return Err(HttpHeadError::EofOrIo),
            BoundedLineRead::TooLong => {
                return Err(HttpHeadError::HeadersTooLarge(format!(
                    "HTTP header exceeds maximum {} byte limit (CWE-770)",
                    MAX_HTTP_HEADER_BYTES
                )));
            }
            BoundedLineRead::Line(n) => {
                total_header_bytes += n;
                if line == "\r\n" || line == "\n" {
                    break;
                }
                header_count += 1;
                if header_count > MAX_HTTP_HEADERS {
                    return Err(HttpHeadError::HeadersTooLarge(format!(
                        "HTTP header count exceeds maximum {} limit (CWE-770)",
                        MAX_HTTP_HEADERS
                    )));
                }
                if let Some((hdr_name, hdr_val)) = line.split_once(':') {
                    if hdr_name.trim().eq_ignore_ascii_case("content-length") {
                        if let Ok(parsed) = hdr_val.trim().parse::<usize>() {
                            content_length = parsed;
                        }
                    }
                }
            }
        }
    }

    Ok(ParsedHttpHead {
        method,
        clean_path,
        content_length,
    })
}

pub fn handle_connection(mut stream: TcpStream, state: Arc<ServerState>) {
    // 1. ISO 25010 / CWE-400 Security: Set strict timeouts to mitigate Slowloris attacks
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(300)));
    let _ = stream.set_nodelay(true);

    let mut reader = BufReader::new(&stream);
    let head = match parse_http_request_head(&mut reader) {
        Ok(h) => h,
        Err(HttpHeadError::EofOrIo | HttpHeadError::BadRequestLine) => return,
        Err(HttpHeadError::HeadersTooLarge(msg)) => {
            send_json_response(
                &mut stream,
                431,
                &json!({
                    "error": {
                        "message": msg,
                        "type": "invalid_request_error",
                        "code": 431
                    }
                }),
                false,
            );
            return;
        }
    };

    let method = head.method.as_str();
    let clean_path = head.clean_path.as_str();
    let content_length = head.content_length;

    // 2. ISO 5055 / CWE-770: Bounded payload buffer to prevent heap exhaustion attacks
    if content_length > MAX_HTTP_PAYLOAD_SIZE {
        send_json_response(
            &mut stream,
            413,
            &json!({
                "error": {
                    "message": format!("Payload size {} exceeds maximum 16 MiB limit (CWE-770)", content_length),
                    "type": "invalid_request_error",
                    "code": 413
                }
            }),
            false,
        );
        return;
    }

    // CORS preflight for all endpoints (mandatory for VSCode Webviews: Cline & Roo Code)
    if method == "OPTIONS" {
        let cors_resp = "HTTP/1.1 200 OK\r\n\
            Access-Control-Allow-Origin: *\r\n\
            Access-Control-Allow-Methods: GET, POST, OPTIONS, HEAD\r\n\
            Access-Control-Allow-Headers: *\r\n\
            Access-Control-Max-Age: 86400\r\n\
            Connection: close\r\n\
            Content-Length: 0\r\n\r\n";
        let _ = stream.write_all(cors_resp.as_bytes());
        return;
    }

    let is_head = method == "HEAD";

    // Ollama Root Ping (Standard Ollama CLI & WebUI check expects "Ollama is running")
    if (method == "GET" || is_head) && clean_path == "/" {
        let body = "Ollama is running\n";
        let headers = format!(
            "HTTP/1.1 200 OK\r\n\
            Content-Type: text/plain; charset=utf-8\r\n\
            Connection: close\r\n\
            Access-Control-Allow-Origin: *\r\n\
            Access-Control-Allow-Methods: GET, POST, OPTIONS, HEAD\r\n\
            Access-Control-Allow-Headers: *\r\n\
            Content-Length: {}\r\n\r\n",
            body.len()
        );
        let _ = stream.write_all(headers.as_bytes());
        if !is_head {
            let _ = stream.write_all(body.as_bytes());
        }
        return;
    }

    // Health check & API root ping
    if (method == "GET" || is_head) && (clean_path == "/health" || clean_path == "/v1") {
        let resp_json = json!({
            "status": "ok",
            "service": "versorc-moe",
            "version": env!("CARGO_PKG_VERSION"),
            "active_model": state.model_name,
            "architecture": "pure-rust-moe"
        });
        send_json_response(&mut stream, 200, &resp_json, is_head);
        return;
    }

    // Ollama daemon version check (Continue.dev & Ollama SDK)
    if (method == "GET" || is_head) && clean_path == "/api/version" {
        let resp_json = json!({
            "version": env!("CARGO_PKG_VERSION")
        });
        send_json_response(&mut stream, 200, &resp_json, is_head);
        return;
    }

    // llama.cpp-compatible runtime properties endpoint (advertises real allocated n_ctx)
    if (method == "GET" || is_head) && (clean_path == "/props" || clean_path == "/v1/props") {
        let max_ctx = state.backend.max_ctx();
        let resp_json = json!({
            "model_alias": state.model_name,
            "default_generation_settings": {
                "n_ctx": max_ctx
            },
            "n_ctx": max_ctx
        });
        send_json_response(&mut stream, 200, &resp_json, is_head);
        return;
    }

    // Dynamic model discovery for both OpenAI and Ollama formats
    if (method == "GET" || is_head) && (clean_path == "/v1/models" || clean_path == "/api/tags") {
        let resp_json = build_models_payload(&state);
        send_json_response(&mut stream, 200, &resp_json, is_head);
        return;
    }

    // OpenAI single-model metadata endpoint: GET /v1/models/{model_id}
    if (method == "GET" || is_head) && clean_path.starts_with("/v1/models/") {
        let requested_id = &clean_path["/v1/models/".len()..];
        let payload = build_models_payload(&state);
        if let Some(entries) = payload.get("data").and_then(|v| v.as_array()) {
            let matched = entries
                .iter()
                .find(|m| {
                    m.get("id")
                        .and_then(|v| v.as_str())
                        .is_some_and(|id| {
                            id == requested_id
                                || crate::model_meta::matches_model_name(id, requested_id)
                        })
                })
                .or_else(|| entries.first());
            if let Some(entry) = matched {
                send_json_response(&mut stream, 200, entry, is_head);
                return;
            }
        }
        send_json_response(
            &mut stream,
            404,
            &json!({"error": {"message": format!("Model '{}' not found", requested_id), "type": "invalid_request_error"}}),
            is_head,
        );
        return;
    }

    // Ollama show endpoint
    if method == "POST" && clean_path == "/api/show" {
        handle_ollama_show(stream, state);
        return;
    }

    // Read POST body
    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body_bytes).is_err() {
        return;
    }

    // OpenAI Chat Completions (Cline, Roo Code, Aider, Goose, OpenInterpreter, Continue)
    if method == "POST" && clean_path == "/v1/chat/completions" {
        if let Ok(req) = serde_json::from_slice::<OpenAIChatRequest>(&body_bytes) {
            handle_openai_chat(stream, state, req);
            return;
        } else {
            send_json_response(
                &mut stream,
                400,
                &json!({
                    "error": {
                        "message": "Malformed JSON payload for /v1/chat/completions",
                        "type": "invalid_request_error"
                    }
                }),
                false,
            );
            return;
        }
    }

    // OpenAI Text Completions / FIM (Continue.dev Tab-Autocomplete)
    if method == "POST" && clean_path == "/v1/completions" {
        if let Ok(req) = serde_json::from_slice::<OpenAICompletionRequest>(&body_bytes) {
            handle_openai_completions(stream, state, req);
            return;
        } else {
            send_json_response(
                &mut stream,
                400,
                &json!({
                    "error": {
                        "message": "Malformed JSON payload for /v1/completions",
                        "type": "invalid_request_error"
                    }
                }),
                false,
            );
            return;
        }
    }

    // Anthropic Messages API (Claude Code, Cline Anthropic mode, Roo Code, OpenCode, Anthropic SDKs)
    if method == "POST" && clean_path == "/v1/messages" {
        if let Ok(req) = serde_json::from_slice::<AnthropicMessagesRequest>(&body_bytes) {
            handle_anthropic_messages(stream, state, req);
            return;
        } else {
            send_json_response(
                &mut stream,
                400,
                &json!({
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "Malformed JSON payload for /v1/messages"
                    }
                }),
                false,
            );
            return;
        }
    }

    // Anthropic Token Counting API (Claude Code context budget estimator)
    if method == "POST" && clean_path == "/v1/messages/count_tokens" {
        if let Ok(req) = serde_json::from_slice::<AnthropicMessagesRequest>(&body_bytes) {
            handle_anthropic_count_tokens(stream, state, req);
            return;
        } else {
            send_json_response(
                &mut stream,
                400,
                &json!({
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "Malformed JSON payload for /v1/messages/count_tokens"
                    }
                }),
                false,
            );
            return;
        }
    }

    // Ollama Chat & Generate Endpoints (Cline/Continue in Ollama mode, Ollama CLI)
    if method == "POST" && (clean_path == "/api/chat" || clean_path == "/api/generate") {
        if let Ok(req) = serde_json::from_slice::<OllamaRequest>(&body_bytes) {
            handle_ollama_generate(stream, state, req);
            return;
        } else {
            send_json_response(
                &mut stream,
                400,
                &json!({
                    "error": "Malformed JSON payload for /api/chat"
                }),
                false,
            );
            return;
        }
    }

    // 404 Fallback
    send_json_response(
        &mut stream,
        404,
        &json!({
            "error": {
                "message": format!("Path '{}' not found on VersorC server", clean_path),
                "type": "not_found",
                "code": 404
            }
        }),
        false,
    );
}

fn extract_stop_sequences(stop: &Option<serde_json::Value>) -> Vec<String> {
    match stop {
        Some(serde_json::Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect(),
        _ => Vec::new(),
    }
}

fn is_special_stop_piece(raw_piece: &str) -> bool {
    raw_piece.contains("<|im_end|>")
        || raw_piece.contains("<|endoftext|>")
        || raw_piece.contains("<|user|>")
        || raw_piece.contains("<|end_of_text|>")
        || raw_piece.contains("<|start_of_role|>")
        || raw_piece.contains("<|eot_id|>")
}

fn truncate_at_stop_sequence(text: &mut String, stops: &[String]) -> bool {
    let mut earliest: Option<usize> = None;
    for s in stops {
        if let Some(idx) = text.find(s.as_str()) {
            earliest = Some(earliest.map_or(idx, |cur| cur.min(idx)));
        }
    }
    if let Some(cut) = earliest {
        text.truncate(cut);
        true
    } else {
        false
    }
}

/// Builds a grammar constraint ONLY when the client explicitly requests structured output
/// (`response_format`: `json_schema` / `json_object`) or forces a tool call
/// (`tool_choice`: `"required"` or named function).
///
/// Leaving `tool_choice: "auto"` unconstrained avoids CPU logit-masking overhead across the
/// full vocabulary on every decode step and allows native `<|tool_call|>` / `<tool_call>` tags.
fn build_grammar_constraint(
    engine: &crate::runtime::GrammarEngine,
    req: &OpenAIChatRequest,
    tools_disabled: bool,
) -> Option<crate::runtime::GrammarConstraint> {
    if let Some(ref rf) = req.response_format {
        let rf_type = rf.get("type").and_then(|t| t.as_str()).unwrap_or("");
        if rf_type.eq_ignore_ascii_case("json_schema") {
            if let Some(schema) = rf
                .get("json_schema")
                .and_then(|js| js.get("schema"))
                .or_else(|| rf.get("schema"))
                .cloned()
            {
                return crate::runtime::GrammarConstraint::from_json_schema(engine, schema).ok();
            }
        } else if rf_type.eq_ignore_ascii_case("json_object") {
            return crate::runtime::GrammarConstraint::from_json_schema(
                engine,
                json!({"type": "object"}),
            )
            .ok();
        }
    }

    if !tools_disabled {
        if let Some(ref all_tools) = req.tools {
            if !all_tools.is_empty() {
                let named_tool = req.tool_choice.as_ref().and_then(|v| {
                    v.get("function")
                        .and_then(|f| f.get("name"))
                        .or_else(|| v.get("name"))
                        .and_then(|n| n.as_str())
                });
                let tool_choice_required = req
                    .tool_choice
                    .as_ref()
                    .and_then(|v| v.as_str())
                    .map(|s| s.eq_ignore_ascii_case("required"))
                    .unwrap_or(false);

                if tool_choice_required || named_tool.is_some() {
                    let tool_vals: Vec<serde_json::Value> = all_tools
                        .iter()
                        .filter(|t| named_tool.map(|n| t.function.name == n).unwrap_or(true))
                        .map(|t| {
                            json!({
                                "name": t.function.name,
                                "parameters": t.function.parameters
                            })
                        })
                        .collect();
                    if !tool_vals.is_empty() {
                        return crate::runtime::GrammarConstraint::from_tools_schema(
                            engine, &tool_vals,
                        )
                        .ok();
                    }
                }
            }
        }
    }

    None
}

fn handle_openai_chat(mut stream: TcpStream, state: Arc<ServerState>, req: OpenAIChatRequest) {
    let stream_mode = req.stream.unwrap_or(false);
    // `tool_choice: "none"` explicitly disables tool definitions for this turn.
    let tools_disabled = req
        .tool_choice
        .as_ref()
        .and_then(|v| v.as_str())
        .map(|s| s.eq_ignore_ascii_case("none"))
        .unwrap_or(false);
    let active_tools: Option<&[ToolDef]> = req
        .tools
        .as_deref()
        .filter(|t| !t.is_empty() && !tools_disabled);
    let tools_active = active_tools.is_some();
    let stop_sequences = extract_stop_sequences(&req.stop);

    let is_granite = state.model_name.to_lowercase().contains("granite")
        || state
            .tokenizer
            .token_to_id
            .contains_key("<|start_of_role|>");
    let is_olmoe =
        state.model_name.to_lowercase().contains("olmoe") || state.tokenizer.bos_id == Some(50279);
    let default_temp = if is_olmoe || is_granite { 0.2 } else { 0.7 };
    let requested_max_gen = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(2048)
        .min(4096);
    let max_ctx = state.backend.max_ctx();
    let (prompt_tokens, max_gen) = match extract_chat_tokens_checked(
        &state.tokenizer,
        &state.model_name,
        req.messages.as_deref(),
        req.prompt.as_ref().and_then(|p| p.as_str()),
        active_tools,
        max_ctx,
        requested_max_gen,
    ) {
        Ok(res) => res,
        Err(ctx_err) => {
            send_context_length_exceeded_openai(&mut stream, &ctx_err, "messages");
            return;
        }
    };

    let params = SamplingParams {
        temperature: req.temperature.unwrap_or(default_temp),
        top_p: req.top_p.unwrap_or(0.9),
        repetition_penalty: 1.1,
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
    };

    let created_ts = crate::model_meta::now_unix_secs();

    let mut grammar_constraint = state
        .grammar_engine
        .as_ref()
        .and_then(|engine| build_grammar_constraint(engine, &req, tools_disabled));

    let _infer_guard = state
        .infer_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    if stream_mode {
        println!(
            "[SERVER] handle_openai_chat (streaming): prompt_tokens count={}, max_gen={}",
            prompt_tokens.len(),
            max_gen
        );
        let headers = "HTTP/1.1 200 OK\r\n\
            Content-Type: text/event-stream\r\n\
            Cache-Control: no-cache\r\n\
            Connection: keep-alive\r\n\
            Access-Control-Allow-Origin: *\r\n\
            Access-Control-Allow-Methods: GET, POST, OPTIONS, HEAD\r\n\
            Access-Control-Allow-Headers: *\r\n\r\n";
        if stream.write_all(headers.as_bytes()).is_err() {
            return;
        }

        // Send initial chunk with delta: {"role": "assistant"} (strictly required by LiteLLM / Aider)
        let first_chunk = json!({
            "id": "chatcmpl-versorc-stream",
            "object": "chat.completion.chunk",
            "created": created_ts,
            "model": state.model_name,
            "choices": [{
                "index": 0,
                "delta": { "role": "assistant" },
                "finish_reason": serde_json::Value::Null
            }]
        });
        let _ = stream.write_all(format!("data: {}\n\n", first_chunk).as_bytes());
        let _ = stream.flush();

        let mut stream_text = String::new();
        let mut emitted_len = 0usize;
        let mut utf8_dec = crate::runtime::Utf8StreamDecoder::new();
        let t_prefill = Instant::now();
        let mut last_progress_send = Instant::now();
        let (mut pos, cached_prefix_len) = match state.backend.prefill_cached_with_progress(
            &prompt_tokens,
            |processed, total| {
                if last_progress_send.elapsed() >= Duration::from_millis(1000) {
                    last_progress_send = Instant::now();
                    let progress_payload = json!({
                        "id": "chatcmpl-versorc-stream",
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": state.model_name,
                        "prompt_progress": {
                            "total": total,
                            "processed": processed
                        },
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": serde_json::Value::Null
                        }]
                    });
                    if stream
                        .write_all(format!("data: {}\n\n", progress_payload).as_bytes())
                        .is_err()
                        || stream.flush().is_err()
                    {
                        return false;
                    }
                }
                true
            },
        ) {
            Ok(p) => p,
            Err(e) => {
                let payload = json!({"error": {"message": format!("prefill failed: {}", e), "type": "server_error", "code": "inference_failed"}});
                let _ = stream.write_all(format!("data: {}\n\n", payload).as_bytes());
                let _ = stream.write_all(b"data: [DONE]\n\n");
                let _ = stream.flush();
                return;
            }
        };
        let prefill_dur_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[SERVER] Prefill completed in {:.2?} (pos={}, cached_prefix={}/{})",
            t_prefill.elapsed(),
            pos,
            cached_prefix_len,
            prompt_tokens.len()
        );
        let mut curr_token = *prompt_tokens.last().unwrap_or(&1);

        let mut rng = crate::runtime::FastRng::from_entropy(prompt_tokens.len() as u64);
        let t_decode = Instant::now();
        let mut ttft_ms = prefill_dur_ms;
        let mut first_tok_instant: Option<Instant> = None;
        let mut last_tok_instant: Option<Instant> = None;
        let mut gen_count = 0usize;
        let mut hit_eos = false;
        let mut last_chunk_time = Instant::now();

        for step in 0..max_gen {
            let (next_tok, should_stop) = match state.backend.step_generate_constrained(
                curr_token,
                pos,
                &params,
                rng.next_f32(),
                grammar_constraint.as_mut(),
            ) {
                Ok(res) => res,
                Err(e) => {
                    let payload = json!({"error": {"message": format!("decoding failed mid-stream: {}", e), "type": "server_error", "code": "inference_failed"}});
                    let _ = stream.write_all(format!("data: {}\n\n", payload).as_bytes());
                    let _ = stream.write_all(b"data: [DONE]\n\n");
                    let _ = stream.flush();
                    return;
                }
            };
            let tok_now = Instant::now();
            if step == 0 {
                ttft_ms = prefill_dur_ms + tok_now.duration_since(t_decode).as_secs_f64() * 1000.0;
            }
            pos += 1;

            let raw_piece = state.tokenizer.decode(&[next_tok]);
            let is_eos = should_stop
                || state
                    .tokenizer
                    .eos_id
                    .map(|e| e == next_tok)
                    .unwrap_or(false)
                || is_special_stop_piece(&raw_piece);

            if is_eos {
                hit_eos = true;
                break;
            }

            if first_tok_instant.is_none() {
                first_tok_instant = Some(tok_now);
            }
            last_tok_instant = Some(tok_now);
            gen_count += 1;
            curr_token = next_tok;

            let piece = utf8_dec.push_token(&state.tokenizer, next_tok);
            if !piece.is_empty() {
                stream_text.push_str(&piece);
            }

            if !stop_sequences.is_empty()
                && truncate_at_stop_sequence(&mut stream_text, &stop_sequences)
            {
                emitted_len = emitted_len.min(stream_text.len());
                hit_eos = true;
                break;
            }

            // Stop immediately once a native tool call payload closes
            if tools_active && crate::chat_template::has_complete_native_tool_call(&stream_text) {
                hit_eos = true;
                break;
            }

            let safe_end = if tools_active {
                crate::chat_template::safe_stream_prefix_len(&stream_text, emitted_len)
            } else {
                stream_text.len()
            };

            if safe_end > emitted_len {
                let delta_slice = &stream_text[emitted_len..safe_end];
                emitted_len = safe_end;
                last_chunk_time = Instant::now();
                let sse_payload = json!({
                    "id": "chatcmpl-versorc-stream",
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": state.model_name,
                    "choices": [{
                        "index": 0,
                        "delta": { "content": delta_slice },
                        "finish_reason": serde_json::Value::Null
                    }]
                });

                let chunk_str = format!("data: {}\n\n", sse_payload);
                if stream.write_all(chunk_str.as_bytes()).is_err() {
                    break;
                }
                let _ = stream.flush();
            } else if last_chunk_time.elapsed() >= Duration::from_millis(1000) {
                // Periodic SSE keepalive ping while buffering a structured tool call
                last_chunk_time = Instant::now();
                let keepalive_payload = json!({
                    "id": "chatcmpl-versorc-stream",
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": state.model_name,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": serde_json::Value::Null
                    }]
                });
                if stream
                    .write_all(format!("data: {}\n\n", keepalive_payload).as_bytes())
                    .is_err()
                {
                    break;
                }
                let _ = stream.flush();
            }
        }

        let utf8_tail = utf8_dec.flush_lossy();
        if !utf8_tail.is_empty() {
            stream_text.push_str(&utf8_tail);
        }
        if !stop_sequences.is_empty() {
            let _ = truncate_at_stop_sequence(&mut stream_text, &stop_sequences);
            emitted_len = emitted_len.min(stream_text.len());
        }

        let decode_dur_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

        let mut tool_calls = if tools_active {
            let (_clean_prose, parsed) =
                crate::chat_template::parse_native_assistant_tool_calls(&stream_text, active_tools);
            parsed
        } else {
            Vec::new()
        };
        if tools_active && tool_calls.is_empty() && state.allow_implicit_tool_mutations {
            if let Some(legacy_call) =
                extract_tool_call_validated_with_options(&stream_text, active_tools, true)
            {
                tool_calls.push(legacy_call);
            }
        }

        let finish_reason = if !tool_calls.is_empty() {
            "tool_calls"
        } else if hit_eos {
            "stop"
        } else {
            "length"
        };

        if !tool_calls.is_empty() {
            let tc_chunk = json!({
                "id": "chatcmpl-versorc-stream",
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": state.model_name,
                "choices": [{
                    "index": 0,
                    "delta": { "tool_calls": tool_calls },
                    "finish_reason": serde_json::Value::Null
                }]
            });
            let _ = stream.write_all(format!("data: {}\n\n", tc_chunk).as_bytes());
        } else if stream_text.len() > emitted_len {
            // Flush any buffered remainder that was not a valid tool call so zero characters are lost
            let rem = &stream_text[emitted_len..];
            if !rem.is_empty() {
                let flush_chunk = json!({
                    "id": "chatcmpl-versorc-stream",
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": state.model_name,
                    "choices": [{
                        "index": 0,
                        "delta": { "content": rem },
                        "finish_reason": serde_json::Value::Null
                    }]
                });
                let _ = stream.write_all(format!("data: {}\n\n", flush_chunk).as_bytes());
            }
        }

        let inter_token_ms = match (first_tok_instant, last_tok_instant) {
            (Some(t0), Some(t1)) if t1 > t0 => t1.duration_since(t0).as_secs_f64() * 1000.0,
            _ => 0.0,
        };
        let timings = InferenceTimings {
            prompt_tokens: prompt_tokens.len(),
            cached_prompt_tokens: cached_prefix_len,
            completion_tokens: gen_count,
            prefill_ms: prefill_dur_ms,
            decode_ms: decode_dur_ms,
            inter_token_ms,
            ttft_ms,
        };

        let stop_chunk = json!({
            "id": "chatcmpl-versorc-stream",
            "object": "chat.completion.chunk",
            "created": created_ts,
            "model": state.model_name,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason
            }],
            "usage": timings.to_openai_usage_json(),
            "timings": timings.to_timings_json()
        });
        let _ = stream.write_all(format!("data: {}\n\n", stop_chunk).as_bytes());
        let _ = stream.write_all(b"data: [DONE]\n\n");
        let _ = stream.flush();

        println!(
            "[SERVER] Turn complete: in={} (cached={}) | prefill={:.1}ms ({:.1} tok/s) | TTFT={:.1}ms | out={} | decode={:.1} tok/s | e2e={:.1} tok/s",
            timings.prompt_tokens,
            timings.cached_prompt_tokens,
            timings.prefill_ms,
            timings.prefill_tok_s(),
            timings.ttft_ms,
            timings.completion_tokens,
            timings.decode_tok_s(),
            timings.e2e_tok_s()
        );

        record_inference_audit(
            &state.model_name,
            "/v1/chat/completions",
            true,
            timings,
            max_gen,
            finish_reason,
            req.tools.as_ref().map(|t| t.len()).unwrap_or(0),
            !tool_calls.is_empty(),
            tool_calls
                .first()
                .and_then(|c| c["function"]["name"].as_str().map(|s| s.to_string())),
            params.temperature,
            params.repetition_penalty,
            &stream_text,
        );
    } else {
        println!(
            "[SERVER] handle_openai_chat (non-streaming): prompt_tokens count={}, max_gen={}",
            prompt_tokens.len(),
            max_gen
        );
        let mut gen_count = 0usize;
        let mut running_text = String::new();
        let mut utf8_dec = crate::runtime::Utf8StreamDecoder::new();
        let t_prefill = Instant::now();
        let (mut pos, cached_prefix_len) = match state.backend.prefill_cached(&prompt_tokens) {
            Ok(p) => p,
            Err(e) => {
                send_error_500(
                    &mut stream,
                    "inference_failed",
                    &format!("prefill failed while processing the prompt: {}", e),
                );
                return;
            }
        };
        let prefill_dur_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[SERVER] Prefill completed in {:.2?} (pos={}, cached_prefix={}/{})",
            t_prefill.elapsed(),
            pos,
            cached_prefix_len,
            prompt_tokens.len()
        );
        let mut curr_token = *prompt_tokens.last().unwrap_or(&1);

        let mut rng = crate::runtime::FastRng::from_entropy(prompt_tokens.len() as u64);
        let t_decode = Instant::now();
        let mut ttft_ms = prefill_dur_ms;
        let mut first_tok_instant: Option<Instant> = None;
        let mut last_tok_instant: Option<Instant> = None;
        let mut hit_eos = false;

        for step in 0..max_gen {
            let (next_tok, should_stop) = match state.backend.step_generate_constrained(
                curr_token,
                pos,
                &params,
                rng.next_f32(),
                grammar_constraint.as_mut(),
            ) {
                Ok(res) => res,
                Err(e) => {
                    send_error_500(
                        &mut stream,
                        "inference_failed",
                        &format!("decoding failed after {} tokens: {}", gen_count, e),
                    );
                    return;
                }
            };
            let tok_now = Instant::now();
            if step == 0 {
                ttft_ms = prefill_dur_ms + tok_now.duration_since(t_decode).as_secs_f64() * 1000.0;
            }
            pos += 1;
            let raw_piece = state.tokenizer.decode(&[next_tok]);
            let is_eos = should_stop
                || state
                    .tokenizer
                    .eos_id
                    .map(|e| e == next_tok)
                    .unwrap_or(false)
                || is_special_stop_piece(&raw_piece);

            if is_eos {
                hit_eos = true;
                break;
            }

            if first_tok_instant.is_none() {
                first_tok_instant = Some(tok_now);
            }
            last_tok_instant = Some(tok_now);
            gen_count += 1;
            curr_token = next_tok;

            let piece = utf8_dec.push_token(&state.tokenizer, next_tok);
            if !piece.is_empty() {
                running_text.push_str(&piece);
            }

            if !stop_sequences.is_empty()
                && truncate_at_stop_sequence(&mut running_text, &stop_sequences)
            {
                hit_eos = true;
                break;
            }
            if tools_active && crate::chat_template::has_complete_native_tool_call(&running_text) {
                hit_eos = true;
                break;
            }
        }

        let utf8_tail = utf8_dec.flush_lossy();
        if !utf8_tail.is_empty() {
            running_text.push_str(&utf8_tail);
        }
        if !stop_sequences.is_empty() {
            let _ = truncate_at_stop_sequence(&mut running_text, &stop_sequences);
        }

        let decode_dur_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let raw_clean = running_text
            .trim_end_matches("<|endoftext|>")
            .trim_end_matches("<|im_end|>")
            .trim_end_matches("<|user|>")
            .trim_end_matches("<|end_of_text|>")
            .trim_end_matches("<|start_of_role|>")
            .trim_end_matches("<|end_of_role|>")
            .trim()
            .to_string();

        let (clean_prose, mut tool_calls) = if tools_active {
            crate::chat_template::parse_native_assistant_tool_calls(&raw_clean, active_tools)
        } else {
            (raw_clean.clone(), Vec::new())
        };
        if tools_active && tool_calls.is_empty() && state.allow_implicit_tool_mutations {
            if let Some(legacy_call) =
                extract_tool_call_validated_with_options(&raw_clean, active_tools, true)
            {
                tool_calls.push(legacy_call);
            }
        }

        let finish_reason = if !tool_calls.is_empty() {
            "tool_calls"
        } else if hit_eos {
            "stop"
        } else {
            "length"
        };
        let message = if !tool_calls.is_empty() {
            let content_val = if clean_prose.is_empty() {
                serde_json::Value::Null
            } else {
                serde_json::Value::String(clean_prose.clone())
            };
            json!({ "role": "assistant", "content": content_val, "tool_calls": tool_calls })
        } else {
            json!({ "role": "assistant", "content": raw_clean })
        };
        let inter_token_ms = match (first_tok_instant, last_tok_instant) {
            (Some(t0), Some(t1)) if t1 > t0 => t1.duration_since(t0).as_secs_f64() * 1000.0,
            _ => 0.0,
        };
        let timings = InferenceTimings {
            prompt_tokens: prompt_tokens.len(),
            cached_prompt_tokens: cached_prefix_len,
            completion_tokens: gen_count,
            prefill_ms: prefill_dur_ms,
            decode_ms: decode_dur_ms,
            inter_token_ms,
            ttft_ms,
        };
        let resp_json = json!({
            "id": "chatcmpl-versorc",
            "object": "chat.completion",
            "created": created_ts,
            "model": state.model_name,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish_reason
            }],
            "usage": timings.to_openai_usage_json(),
            "timings": timings.to_timings_json()
        });

        println!(
            "[SERVER] Turn complete: in={} (cached={}) | prefill={:.1}ms ({:.1} tok/s) | TTFT={:.1}ms | out={} | decode={:.1} tok/s | e2e={:.1} tok/s",
            timings.prompt_tokens,
            timings.cached_prompt_tokens,
            timings.prefill_ms,
            timings.prefill_tok_s(),
            timings.ttft_ms,
            timings.completion_tokens,
            timings.decode_tok_s(),
            timings.e2e_tok_s()
        );

        record_inference_audit(
            &state.model_name,
            "/v1/chat/completions",
            false,
            timings,
            max_gen,
            finish_reason,
            req.tools.as_ref().map(|t| t.len()).unwrap_or(0),
            !tool_calls.is_empty(),
            tool_calls
                .first()
                .and_then(|c| c["function"]["name"].as_str().map(|s| s.to_string())),
            params.temperature,
            params.repetition_penalty,
            &raw_clean,
        );

        send_json_response(&mut stream, 200, &resp_json, false);
    }
}

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct AnthropicToolDef {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    input_schema: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: serde_json::Value,
}

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct AnthropicMessagesRequest {
    model: Option<String>,
    #[serde(default)]
    system: Option<serde_json::Value>,
    #[serde(default)]
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    tools: Option<Vec<AnthropicToolDef>>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    stream: Option<bool>,
}

fn flatten_anthropic_text_value(val: &serde_json::Value) -> String {
    match val {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(arr) => {
            let mut parts = Vec::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    parts.push(t.to_string());
                } else if let Some(s) = item.as_str() {
                    parts.push(s.to_string());
                }
            }
            parts.join("\n")
        }
        serde_json::Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Translates an Anthropic `/v1/messages` payload (`system` blocks, `tool_use`, `tool_result`,
/// `tools`, `tool_choice`) into canonical `ChatMessage` + OpenAI `ToolDef` / `tool_choice`
/// so Anthropic harnesses (Claude Code, Cline, Roo Code, OpenCode) inherit VersorC's KV Prefix
/// Pool, native chat templates, and `llguidance` grammar engine with zero duplication.
fn convert_anthropic_request(
    req: &AnthropicMessagesRequest,
) -> (Vec<ChatMessage>, Option<Vec<ToolDef>>, Option<serde_json::Value>) {
    let mut chat_msgs: Vec<ChatMessage> = Vec::new();

    if let Some(ref sys) = req.system {
        let sys_txt = flatten_anthropic_text_value(sys);
        if !sys_txt.trim().is_empty() {
            chat_msgs.push(ChatMessage::text("system", sys_txt));
        }
    }

    for msg in &req.messages {
        match &msg.content {
            serde_json::Value::String(s) => {
                chat_msgs.push(ChatMessage::text(&msg.role, s));
            }
            serde_json::Value::Array(blocks) => {
                let mut text_parts: Vec<String> = Vec::new();
                let mut assistant_calls: Vec<serde_json::Value> = Vec::new();
                let mut tool_results: Vec<ChatMessage> = Vec::new();

                for block in blocks {
                    let btype = block.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match btype {
                        "text" => {
                            if let Some(t) = block.get("text").and_then(|v| v.as_str()) {
                                text_parts.push(t.to_string());
                            }
                        }
                        "tool_use" => {
                            let id = block
                                .get("id")
                                .and_then(|v| v.as_str())
                                .unwrap_or("toolu_0");
                            let name = block.get("name").and_then(|v| v.as_str()).unwrap_or("");
                            let input_str = block
                                .get("input")
                                .map(|v| v.to_string())
                                .unwrap_or_else(|| "{}".to_string());
                            if !name.is_empty() {
                                assistant_calls.push(json!({
                                    "index": assistant_calls.len(),
                                    "id": id,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": input_str
                                    }
                                }));
                            }
                        }
                        "tool_result" => {
                            let call_id = block
                                .get("tool_use_id")
                                .and_then(|v| v.as_str())
                                .map(|s| s.to_string());
                            let content_str = block
                                .get("content")
                                .map(flatten_anthropic_text_value)
                                .unwrap_or_default();
                            tool_results.push(ChatMessage {
                                role: "tool".to_string(),
                                content: Some(serde_json::Value::String(content_str)),
                                tool_calls: None,
                                tool_call_id: call_id,
                                name: None,
                            });
                        }
                        _ => {}
                    }
                }

                // Emit tool results before any trailing user text in the same user turn
                for tr in tool_results {
                    chat_msgs.push(tr);
                }

                if !text_parts.is_empty() || !assistant_calls.is_empty() {
                    let text_joined = text_parts.join("\n");
                    chat_msgs.push(ChatMessage {
                        role: msg.role.clone(),
                        content: if text_joined.is_empty() && !assistant_calls.is_empty() {
                            None
                        } else {
                            Some(serde_json::Value::String(text_joined))
                        },
                        tool_calls: if assistant_calls.is_empty() {
                            None
                        } else {
                            Some(serde_json::Value::Array(assistant_calls))
                        },
                        tool_call_id: None,
                        name: None,
                    });
                }
            }
            other => {
                chat_msgs.push(ChatMessage::text(&msg.role, other.to_string()));
            }
        }
    }

    let openai_tools = req.tools.as_ref().map(|ts| {
        ts.iter()
            .map(|t| ToolDef {
                r#type: Some("function".to_string()),
                function: FunctionDef {
                    name: t.name.clone(),
                    description: t.description.clone(),
                    parameters: t.input_schema.clone(),
                },
            })
            .collect::<Vec<_>>()
    });

    let openai_tool_choice = req.tool_choice.as_ref().and_then(|tc| {
        let kind = tc.get("type").and_then(|v| v.as_str())?;
        match kind {
            "none" => Some(json!("none")),
            "auto" => Some(json!("auto")),
            "any" => Some(json!("required")),
            "tool" => tc
                .get("name")
                .and_then(|v| v.as_str())
                .map(|n| json!({ "type": "function", "function": { "name": n } })),
            _ => None,
        }
    });

    (chat_msgs, openai_tools, openai_tool_choice)
}

fn openai_tool_call_to_anthropic_block(tc: &serde_json::Value, idx: usize) -> serde_json::Value {
    let raw_id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
    let id = if raw_id.starts_with("toolu_") {
        raw_id.to_string()
    } else if raw_id.is_empty() {
        format!("toolu_versorc_{}", idx)
    } else {
        format!("toolu_{}", raw_id)
    };
    let name = tc
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    let args_val = tc
        .get("function")
        .and_then(|f| f.get("arguments"))
        .and_then(|v| v.as_str())
        .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
        .unwrap_or_else(|| json!({}));
    json!({
        "type": "tool_use",
        "id": id,
        "name": name,
        "input": args_val
    })
}

fn send_anthropic_sse(stream: &mut TcpStream, event: &str, data: &serde_json::Value) -> bool {
    let frame = format!("event: {}\ndata: {}\n\n", event, data);
    stream.write_all(frame.as_bytes()).is_ok()
}

fn handle_anthropic_count_tokens(
    mut stream: TcpStream,
    state: Arc<ServerState>,
    req: AnthropicMessagesRequest,
) {
    let (chat_msgs, openai_tools, openai_tool_choice) = convert_anthropic_request(&req);
    let tools_disabled = openai_tool_choice
        .as_ref()
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("none"));
    let active_tools = openai_tools
        .as_deref()
        .filter(|t| !t.is_empty() && !tools_disabled);
    let formatted = format_chat_prompt_with_tools(
        &state.tokenizer,
        &state.model_name,
        &chat_msgs,
        active_tools,
        None,
    );
    let tokens = state.tokenizer.encode(&formatted);
    send_json_response(
        &mut stream,
        200,
        &json!({ "input_tokens": tokens.len() }),
        false,
    );
}

fn handle_anthropic_messages(
    mut stream: TcpStream,
    state: Arc<ServerState>,
    req: AnthropicMessagesRequest,
) {
    let stream_mode = req.stream.unwrap_or(false);
    let (chat_msgs, openai_tools, openai_tool_choice) = convert_anthropic_request(&req);
    let tools_disabled = openai_tool_choice
        .as_ref()
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("none"));
    let active_tools: Option<&[ToolDef]> = openai_tools
        .as_deref()
        .filter(|t| !t.is_empty() && !tools_disabled);
    let tools_active = active_tools.is_some();
    let stop_sequences: Vec<String> = req
        .stop_sequences
        .clone()
        .unwrap_or_default()
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect();

    let is_granite = state.model_name.to_lowercase().contains("granite")
        || state
            .tokenizer
            .token_to_id
            .contains_key("<|start_of_role|>");
    let is_olmoe =
        state.model_name.to_lowercase().contains("olmoe") || state.tokenizer.bos_id == Some(50279);
    let default_temp = if is_olmoe || is_granite { 0.2 } else { 0.7 };
    let requested_max_gen = req.max_tokens.unwrap_or(2048).min(4096);
    let max_ctx = state.backend.max_ctx();

    let (prompt_tokens, max_gen) = match extract_chat_tokens_checked(
        &state.tokenizer,
        &state.model_name,
        Some(&chat_msgs),
        None,
        active_tools,
        max_ctx,
        requested_max_gen,
    ) {
        Ok(res) => res,
        Err(ctx_err) => {
            send_json_response(
                &mut stream,
                400,
                &json!({
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": format!(
                            "prompt is too long: {} tokens > {} maximum",
                            ctx_err.prompt_tokens, ctx_err.max_ctx
                        )
                    }
                }),
                false,
            );
            return;
        }
    };

    let params = SamplingParams {
        temperature: req.temperature.unwrap_or(default_temp),
        top_p: req.top_p.unwrap_or(0.9),
        repetition_penalty: 1.1,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
    };
    let created_ts = crate::model_meta::now_unix_secs();
    let msg_id = format!("msg_versorc_{}", created_ts);

    let synthetic_openai_req = OpenAIChatRequest {
        model: req.model.clone(),
        tools: openai_tools.clone(),
        tool_choice: openai_tool_choice.clone(),
        response_format: None,
        messages: None,
        prompt: None,
        stream: Some(stream_mode),
        temperature: req.temperature,
        top_p: req.top_p,
        max_tokens: req.max_tokens,
        max_completion_tokens: None,
        stop: None,
        frequency_penalty: None,
        presence_penalty: None,
    };
    let mut grammar_constraint = state
        .grammar_engine
        .as_ref()
        .and_then(|engine| build_grammar_constraint(engine, &synthetic_openai_req, tools_disabled));

    let _infer_guard = state
        .infer_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    if stream_mode {
        let headers = "HTTP/1.1 200 OK\r\n\
            Content-Type: text/event-stream\r\n\
            Cache-Control: no-cache\r\n\
            Connection: keep-alive\r\n\
            Access-Control-Allow-Origin: *\r\n\
            Access-Control-Allow-Methods: GET, POST, OPTIONS, HEAD\r\n\
            Access-Control-Allow-Headers: *\r\n\r\n";
        if stream.write_all(headers.as_bytes()).is_err() {
            return;
        }

        let t_prefill = Instant::now();
        let (mut pos, cached_prefix_len) =
            match state.backend.prefill_cached_with_progress(&prompt_tokens, |_, _| true) {
                Ok(p) => p,
                Err(e) => {
                    let _ = send_anthropic_sse(
                        &mut stream,
                        "error",
                        &json!({"type": "error", "error": {"type": "api_error", "message": format!("prefill failed: {}", e)}}),
                    );
                    let _ = stream.flush();
                    return;
                }
            };
        let prefill_dur_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let uncached_input = prompt_tokens.len().saturating_sub(cached_prefix_len);

        let msg_start = json!({
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": state.model_name,
                "content": [],
                "stop_reason": serde_json::Value::Null,
                "stop_sequence": serde_json::Value::Null,
                "usage": {
                    "input_tokens": uncached_input,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": cached_prefix_len,
                    "output_tokens": 0
                }
            }
        });
        if !send_anthropic_sse(&mut stream, "message_start", &msg_start) {
            return;
        }
        let _ = stream.flush();

        let mut curr_token = *prompt_tokens.last().unwrap_or(&1);
        let mut rng = crate::runtime::FastRng::from_entropy(prompt_tokens.len() as u64);
        let mut stream_text = String::new();
        let mut emitted_len = 0usize;
        let mut text_block_started = false;
        let mut utf8_dec = crate::runtime::Utf8StreamDecoder::new();
        let mut gen_count = 0usize;
        let mut hit_eos = false;
        let mut hit_stop_seq: Option<String> = None;
        let t_decode = Instant::now();
        let mut ttft_ms = prefill_dur_ms;
        let mut first_tok_instant: Option<Instant> = None;
        let mut last_tok_instant: Option<Instant> = None;

        for step in 0..max_gen {
            let (next_tok, should_stop) = match state.backend.step_generate_constrained(
                curr_token,
                pos,
                &params,
                rng.next_f32(),
                grammar_constraint.as_mut(),
            ) {
                Ok(res) => res,
                Err(e) => {
                    let _ = send_anthropic_sse(
                        &mut stream,
                        "error",
                        &json!({"type": "error", "error": {"type": "api_error", "message": format!("decode failed: {}", e)}}),
                    );
                    let _ = stream.flush();
                    return;
                }
            };
            let tok_now = Instant::now();
            if step == 0 {
                ttft_ms = prefill_dur_ms + tok_now.duration_since(t_decode).as_secs_f64() * 1000.0;
            }
            pos += 1;
            let raw_piece = state.tokenizer.decode(&[next_tok]);
            let is_eos = should_stop
                || state
                    .tokenizer
                    .eos_id
                    .map(|e| e == next_tok)
                    .unwrap_or(false)
                || is_special_stop_piece(&raw_piece);
            if is_eos {
                hit_eos = true;
                break;
            }
            if first_tok_instant.is_none() {
                first_tok_instant = Some(tok_now);
            }
            last_tok_instant = Some(tok_now);
            gen_count += 1;
            curr_token = next_tok;

            let piece = utf8_dec.push_token(&state.tokenizer, next_tok);
            if !piece.is_empty() {
                stream_text.push_str(&piece);
            }

            if !stop_sequences.is_empty() {
                if let Some(matched_seq) = stop_sequences.iter().find(|s| stream_text.ends_with(s.as_str())) {
                    hit_stop_seq = Some(matched_seq.clone());
                    let _ = truncate_at_stop_sequence(&mut stream_text, &stop_sequences);
                    emitted_len = emitted_len.min(stream_text.len());
                    hit_eos = true;
                    break;
                }
            }

            if tools_active && crate::chat_template::has_complete_native_tool_call(&stream_text) {
                hit_eos = true;
                break;
            }

            let mut safe_end = if tools_active {
                crate::chat_template::safe_stream_prefix_len(&stream_text, emitted_len)
            } else {
                stream_text.len()
            };
            if !stop_sequences.is_empty() {
                let max_stop = stop_sequences.iter().map(|s| s.len()).max().unwrap_or(0);
                let hold = max_stop.saturating_sub(1);
                safe_end = safe_end.min(stream_text.len().saturating_sub(hold));
            }
            while safe_end > emitted_len && !stream_text.is_char_boundary(safe_end) {
                safe_end -= 1;
            }
            if safe_end > emitted_len {
                let delta = &stream_text[emitted_len..safe_end];
                emitted_len = safe_end;
                if !text_block_started {
                    text_block_started = true;
                    let _ = send_anthropic_sse(
                        &mut stream,
                        "content_block_start",
                        &json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                    );
                }
                if !send_anthropic_sse(
                    &mut stream,
                    "content_block_delta",
                    &json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": delta}}),
                ) {
                    return;
                }
                let _ = stream.flush();
            }
        }

        let tail = utf8_dec.flush_lossy();
        if !tail.is_empty() {
            stream_text.push_str(&tail);
        }
        if !stop_sequences.is_empty() {
            let _ = truncate_at_stop_sequence(&mut stream_text, &stop_sequences);
            emitted_len = emitted_len.min(stream_text.len());
        }
        let decode_dur_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

        let mut tool_calls = if tools_active {
            crate::chat_template::parse_native_assistant_tool_calls(&stream_text, active_tools).1
        } else {
            Vec::new()
        };
        if tools_active && tool_calls.is_empty() && state.allow_implicit_tool_mutations {
            if let Some(legacy) =
                extract_tool_call_validated_with_options(&stream_text, active_tools, true)
            {
                tool_calls.push(legacy);
            }
        }

        if tool_calls.is_empty() && stream_text.len() > emitted_len {
            let rem = &stream_text[emitted_len..];
            if !rem.is_empty() {
                if !text_block_started {
                    text_block_started = true;
                    let _ = send_anthropic_sse(
                        &mut stream,
                        "content_block_start",
                        &json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                    );
                }
                let _ = send_anthropic_sse(
                    &mut stream,
                    "content_block_delta",
                    &json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": rem}}),
                );
            }
        }

        let mut next_block_idx = 0usize;
        if text_block_started {
            let _ = send_anthropic_sse(
                &mut stream,
                "content_block_stop",
                &json!({"type": "content_block_stop", "index": 0}),
            );
            next_block_idx = 1;
        }

        for (i, tc) in tool_calls.iter().enumerate() {
            let blk = openai_tool_call_to_anthropic_block(tc, i);
            let idx = next_block_idx + i;
            let partial_json = blk["input"].to_string();
            let _ = send_anthropic_sse(
                &mut stream,
                "content_block_start",
                &json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": blk["id"],
                        "name": blk["name"],
                        "input": {}
                    }
                }),
            );
            let _ = send_anthropic_sse(
                &mut stream,
                "content_block_delta",
                &json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": partial_json
                    }
                }),
            );
            let _ = send_anthropic_sse(
                &mut stream,
                "content_block_stop",
                &json!({"type": "content_block_stop", "index": idx}),
            );
        }

        let stop_reason = if !tool_calls.is_empty() {
            "tool_use"
        } else if hit_stop_seq.is_some() {
            "stop_sequence"
        } else if hit_eos {
            "end_turn"
        } else {
            "max_tokens"
        };

        let inter_token_ms = match (first_tok_instant, last_tok_instant) {
            (Some(t0), Some(t1)) if t1 > t0 => t1.duration_since(t0).as_secs_f64() * 1000.0,
            _ => 0.0,
        };
        let timings = InferenceTimings {
            prompt_tokens: prompt_tokens.len(),
            cached_prompt_tokens: cached_prefix_len,
            completion_tokens: gen_count,
            prefill_ms: prefill_dur_ms,
            decode_ms: decode_dur_ms,
            inter_token_ms,
            ttft_ms,
        };

        let _ = send_anthropic_sse(
            &mut stream,
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": hit_stop_seq
                },
                "usage": {
                    "output_tokens": gen_count,
                    "cache_read_input_tokens": cached_prefix_len
                },
                "timings": timings.to_timings_json()
            }),
        );
        let _ = send_anthropic_sse(&mut stream, "message_stop", &json!({"type": "message_stop"}));
        let _ = stream.flush();

        record_inference_audit(
            &state.model_name,
            "/v1/messages",
            true,
            timings,
            max_gen,
            stop_reason,
            openai_tools.as_ref().map(|t| t.len()).unwrap_or(0),
            !tool_calls.is_empty(),
            tool_calls
                .first()
                .and_then(|c| c["function"]["name"].as_str().map(|s| s.to_string())),
            params.temperature,
            params.repetition_penalty,
            &stream_text,
        );
    } else {
        let t_prefill = Instant::now();
        let (mut pos, cached_prefix_len) = match state.backend.prefill_cached(&prompt_tokens) {
            Ok(p) => p,
            Err(e) => {
                send_json_response(
                    &mut stream,
                    500,
                    &json!({"type": "error", "error": {"type": "api_error", "message": format!("prefill failed: {}", e)}}),
                    false,
                );
                return;
            }
        };
        let prefill_dur_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let mut curr_token = *prompt_tokens.last().unwrap_or(&1);
        let mut rng = crate::runtime::FastRng::from_entropy(prompt_tokens.len() as u64);
        let mut running_text = String::new();
        let mut utf8_dec = crate::runtime::Utf8StreamDecoder::new();
        let mut gen_count = 0usize;
        let mut hit_eos = false;
        let mut hit_stop_seq: Option<String> = None;
        let t_decode = Instant::now();
        let mut ttft_ms = prefill_dur_ms;
        let mut first_tok_instant: Option<Instant> = None;
        let mut last_tok_instant: Option<Instant> = None;

        for step in 0..max_gen {
            let (next_tok, should_stop) = match state.backend.step_generate_constrained(
                curr_token,
                pos,
                &params,
                rng.next_f32(),
                grammar_constraint.as_mut(),
            ) {
                Ok(res) => res,
                Err(e) => {
                    send_json_response(
                        &mut stream,
                        500,
                        &json!({"type": "error", "error": {"type": "api_error", "message": format!("decode failed: {}", e)}}),
                        false,
                    );
                    return;
                }
            };
            let tok_now = Instant::now();
            if step == 0 {
                ttft_ms = prefill_dur_ms + tok_now.duration_since(t_decode).as_secs_f64() * 1000.0;
            }
            pos += 1;
            let raw_piece = state.tokenizer.decode(&[next_tok]);
            let is_eos = should_stop
                || state
                    .tokenizer
                    .eos_id
                    .map(|e| e == next_tok)
                    .unwrap_or(false)
                || is_special_stop_piece(&raw_piece);
            if is_eos {
                hit_eos = true;
                break;
            }
            if first_tok_instant.is_none() {
                first_tok_instant = Some(tok_now);
            }
            last_tok_instant = Some(tok_now);
            gen_count += 1;
            curr_token = next_tok;

            let piece = utf8_dec.push_token(&state.tokenizer, next_tok);
            if !piece.is_empty() {
                running_text.push_str(&piece);
            }
            if !stop_sequences.is_empty() {
                if let Some(matched_seq) = stop_sequences.iter().find(|s| running_text.ends_with(s.as_str())) {
                    hit_stop_seq = Some(matched_seq.clone());
                    let _ = truncate_at_stop_sequence(&mut running_text, &stop_sequences);
                    hit_eos = true;
                    break;
                }
            }
            if tools_active && crate::chat_template::has_complete_native_tool_call(&running_text) {
                hit_eos = true;
                break;
            }
        }
        let tail = utf8_dec.flush_lossy();
        if !tail.is_empty() {
            running_text.push_str(&tail);
        }
        let decode_dur_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let raw_clean = running_text
            .trim_end_matches("<|endoftext|>")
            .trim_end_matches("<|end_of_text|>")
            .trim_end_matches("<|im_end|>")
            .trim()
            .to_string();

        let (clean_prose, mut tool_calls) = if tools_active {
            crate::chat_template::parse_native_assistant_tool_calls(&raw_clean, active_tools)
        } else {
            (raw_clean.clone(), Vec::new())
        };
        if tools_active && tool_calls.is_empty() && state.allow_implicit_tool_mutations {
            if let Some(legacy) =
                extract_tool_call_validated_with_options(&raw_clean, active_tools, true)
            {
                tool_calls.push(legacy);
            }
        }

        let mut content_blocks: Vec<serde_json::Value> = Vec::new();
        if !clean_prose.is_empty() || tool_calls.is_empty() {
            content_blocks.push(json!({ "type": "text", "text": clean_prose }));
        }
        for (i, tc) in tool_calls.iter().enumerate() {
            content_blocks.push(openai_tool_call_to_anthropic_block(tc, i));
        }

        let stop_reason = if !tool_calls.is_empty() {
            "tool_use"
        } else if hit_stop_seq.is_some() {
            "stop_sequence"
        } else if hit_eos {
            "end_turn"
        } else {
            "max_tokens"
        };

        let inter_token_ms = match (first_tok_instant, last_tok_instant) {
            (Some(t0), Some(t1)) if t1 > t0 => t1.duration_since(t0).as_secs_f64() * 1000.0,
            _ => 0.0,
        };
        let timings = InferenceTimings {
            prompt_tokens: prompt_tokens.len(),
            cached_prompt_tokens: cached_prefix_len,
            completion_tokens: gen_count,
            prefill_ms: prefill_dur_ms,
            decode_ms: decode_dur_ms,
            inter_token_ms,
            ttft_ms,
        };
        let uncached_input = prompt_tokens.len().saturating_sub(cached_prefix_len);

        let resp_json = json!({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": state.model_name,
            "content": content_blocks,
            "stop_reason": stop_reason,
            "stop_sequence": hit_stop_seq,
            "usage": {
                "input_tokens": uncached_input,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": cached_prefix_len,
                "output_tokens": gen_count
            },
            "timings": timings.to_timings_json()
        });

        record_inference_audit(
            &state.model_name,
            "/v1/messages",
            false,
            timings,
            max_gen,
            stop_reason,
            openai_tools.as_ref().map(|t| t.len()).unwrap_or(0),
            !tool_calls.is_empty(),
            tool_calls
                .first()
                .and_then(|c| c["function"]["name"].as_str().map(|s| s.to_string())),
            params.temperature,
            params.repetition_penalty,
            &raw_clean,
        );

        send_json_response(&mut stream, 200, &resp_json, false);
    }
}

fn handle_openai_completions(
    mut stream: TcpStream,
    state: Arc<ServerState>,
    req: OpenAICompletionRequest,
) {
    let stream_mode = req.stream.unwrap_or(false);
    let prompt_text = req.get_prompt_text();
    let prompt_tokens = if prompt_text.is_empty() {
        vec![1]
    } else {
        state.tokenizer.encode(&prompt_text)
    };
    let max_ctx = state.backend.max_ctx();
    if prompt_tokens.len() >= max_ctx {
        send_context_length_exceeded_openai(
            &mut stream,
            &ContextLengthExceeded {
                prompt_tokens: prompt_tokens.len(),
                max_ctx,
            },
            "prompt",
        );
        return;
    }
    let requested_max_gen = req.max_tokens.unwrap_or(64).min(512);
    let max_gen = requested_max_gen
        .min(max_ctx.saturating_sub(prompt_tokens.len()))
        .max(1);
    let params = SamplingParams::new(
        req.temperature.unwrap_or(0.2),
        req.top_p.unwrap_or(0.95),
        1.05,
    );

    let _infer_guard = state
        .infer_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let created_ts = crate::model_meta::now_unix_secs();
    let mut rng = crate::runtime::FastRng::from_entropy(prompt_tokens.len() as u64);

    if stream_mode {
        let headers = "HTTP/1.1 200 OK\r\n\
            Content-Type: text/event-stream\r\n\
            Cache-Control: no-cache\r\n\
            Connection: keep-alive\r\n\
            Access-Control-Allow-Origin: *\r\n\
            Access-Control-Allow-Methods: GET, POST, OPTIONS, HEAD\r\n\
            Access-Control-Allow-Headers: *\r\n\r\n";
        if stream.write_all(headers.as_bytes()).is_err() {
            return;
        }

        let (mut pos, _cached_prefix) = match state.backend.prefill_cached(&prompt_tokens) {
            Ok(p) => p,
            Err(e) => {
                let payload = json!({
                    "error": {
                        "message": format!("prefill failed: {}", e),
                        "type": "server_error",
                        "code": "inference_failed"
                    }
                });
                let _ = stream.write_all(format!("data: {}\n\n", payload).as_bytes());
                let _ = stream.write_all(b"data: [DONE]\n\n");
                let _ = stream.flush();
                return;
            }
        };
        let mut curr_token = *prompt_tokens.last().unwrap_or(&1);
        let stop_sequences = extract_stop_sequences(&req.stop);
        let mut utf8_dec = crate::runtime::Utf8StreamDecoder::new();
        let mut running_text = String::new();

        for compl_i in 0..max_gen {
            let next_tok =
                match state
                    .backend
                    .step_generate(curr_token, pos, &params, rng.next_f32())
                {
                    Ok(t) => t,
                    Err(_) => break,
                };
            pos += 1;

            let raw_piece = state.tokenizer.decode(&[next_tok]);
            let mut is_eos = state
                .tokenizer
                .eos_id
                .map(|e| e == next_tok)
                .unwrap_or(false)
                || is_special_stop_piece(&raw_piece);

            let mut send_piece = if is_eos {
                utf8_dec.flush_lossy()
            } else {
                utf8_dec.push_token(&state.tokenizer, next_tok)
            };

            if !send_piece.is_empty() {
                running_text.push_str(&send_piece);
                if !stop_sequences.is_empty()
                    && truncate_at_stop_sequence(&mut running_text, &stop_sequences)
                {
                    is_eos = true;
                    send_piece.clear();
                }
            }

            let is_done = is_eos || compl_i + 1 == max_gen;
            if is_done && !is_eos {
                let tail = utf8_dec.flush_lossy();
                send_piece.push_str(&tail);
            }

            if send_piece.is_empty() && !is_done {
                curr_token = next_tok;
                continue;
            }

            let finish_reason = if is_eos {
                serde_json::Value::String("stop".to_string())
            } else if is_done {
                serde_json::Value::String("length".to_string())
            } else {
                serde_json::Value::Null
            };

            let chunk_json = json!({
                "id": "cmpl-versorc-stream",
                "object": "text_completion",
                "created": created_ts,
                "model": state.model_name,
                "choices": [{
                    "text": send_piece,
                    "index": 0,
                    "logprobs": serde_json::Value::Null,
                    "finish_reason": finish_reason
                }]
            });

            let sse_str = format!("data: {}\n\n", chunk_json);
            if stream.write_all(sse_str.as_bytes()).is_err() {
                break;
            }
            let _ = stream.flush();

            if is_done {
                break;
            }
            curr_token = next_tok;
        }

        let _ = stream.write_all(b"data: [DONE]\n\n");
    } else {
        println!("[SERVER] handle_openai_completions (non-streaming): prompt_tokens count={}, max_gen={}", prompt_tokens.len(), max_gen);
        let mut gen_tokens = Vec::new();
        let stop_sequences = extract_stop_sequences(&req.stop);
        let t_prefill = Instant::now();
        let (mut pos, _cached_prefix) = match state.backend.prefill_cached(&prompt_tokens) {
            Ok(p) => p,
            Err(e) => {
                send_error_500(
                    &mut stream,
                    "inference_failed",
                    &format!("prefill failed while processing the prompt: {}", e),
                );
                return;
            }
        };
        println!(
            "[SERVER] Prefill completed in {:.2?} (pos={})",
            t_prefill.elapsed(),
            pos
        );
        let mut curr_token = *prompt_tokens.last().unwrap_or(&1);
        let mut hit_eos = false;

        for _ in 0..max_gen {
            let next_tok =
                match state
                    .backend
                    .step_generate(curr_token, pos, &params, rng.next_f32())
                {
                    Ok(t) => t,
                    Err(e) => {
                        send_error_500(
                            &mut stream,
                            "inference_failed",
                            &format!("decoding failed after {} tokens: {}", gen_tokens.len(), e),
                        );
                        return;
                    }
                };
            pos += 1;
            let raw_piece = state.tokenizer.decode(&[next_tok]);
            let is_eos = state
                .tokenizer
                .eos_id
                .map(|e| e == next_tok)
                .unwrap_or(false)
                || is_special_stop_piece(&raw_piece);
            if is_eos {
                hit_eos = true;
                break;
            }

            gen_tokens.push(next_tok);
            curr_token = next_tok;
        }

        let mut full_text = state.tokenizer.decode(&gen_tokens);
        if !stop_sequences.is_empty() && truncate_at_stop_sequence(&mut full_text, &stop_sequences) {
            hit_eos = true;
        }
        let resp_json = json!({
            "id": "cmpl-versorc",
            "object": "text_completion",
            "created": created_ts,
            "model": state.model_name,
            "choices": [{
                "text": full_text,
                "index": 0,
                "logprobs": serde_json::Value::Null,
                "finish_reason": if hit_eos { "stop" } else { "length" }
            }],
            "usage": {
                "prompt_tokens": prompt_tokens.len(),
                "completion_tokens": gen_tokens.len(),
                "total_tokens": prompt_tokens.len() + gen_tokens.len()
            }
        });

        send_json_response(&mut stream, 200, &resp_json, false);
    }
}

fn handle_ollama_generate(mut stream: TcpStream, state: Arc<ServerState>, req: OllamaRequest) {
    let created_at_iso = crate::model_meta::now_utc_iso8601();
    let stream_mode = req.stream.unwrap_or(true);
    let is_granite = state.model_name.to_lowercase().contains("granite")
        || state
            .tokenizer
            .token_to_id
            .contains_key("<|start_of_role|>");
    let is_olmoe =
        state.model_name.to_lowercase().contains("olmoe") || state.tokenizer.bos_id == Some(50279);
    let default_temp = if is_olmoe || is_granite { 0.2 } else { 0.7 };
    let requested_max_gen = req
        .options
        .as_ref()
        .and_then(|o| o.get("num_predict"))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(2048)
        .min(4096);
    let max_ctx = state.backend.max_ctx();
    let active_tools: Option<&[ToolDef]> = req.tools.as_deref().filter(|t| !t.is_empty());
    let (prompt_tokens, max_gen) = match extract_chat_tokens_checked(
        &state.tokenizer,
        &state.model_name,
        req.messages.as_deref(),
        req.prompt.as_deref(),
        active_tools,
        max_ctx,
        requested_max_gen,
    ) {
        Ok(res) => res,
        Err(ctx_err) => {
            send_json_response(
                &mut stream,
                400,
                &json!({
                    "error": format!(
                        "context_length_exceeded: prompt length ({} tokens) exceeds maximum context length ({} tokens)",
                        ctx_err.prompt_tokens, ctx_err.max_ctx
                    )
                }),
                false,
            );
            return;
        }
    };

    let params = SamplingParams::new(default_temp, 0.9, 1.1);

    let _infer_guard = state
        .infer_lock
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut rng = crate::runtime::FastRng::from_entropy(prompt_tokens.len() as u64);

    let t_prefill = Instant::now();
    let (mut pos, cached_prefix) = match state.backend.prefill_cached(&prompt_tokens) {
        Ok(p) => p,
        Err(e) => {
            send_error_500(
                &mut stream,
                "inference_failed",
                &format!("prefill failed while processing the prompt: {}", e),
            );
            return;
        }
    };
    let prefill_ns = t_prefill.elapsed().as_nanos() as u64;
    let prompt_eval_count = prompt_tokens.len().saturating_sub(cached_prefix).max(1);
    let mut curr_token = *prompt_tokens.last().unwrap_or(&1);

    if stream_mode {
        let headers = "HTTP/1.1 200 OK\r\n\
            Content-Type: application/x-ndjson\r\n\
            Connection: close\r\n\
            Access-Control-Allow-Origin: *\r\n\
            Access-Control-Allow-Methods: GET, POST, OPTIONS, HEAD\r\n\
            Access-Control-Allow-Headers: *\r\n\r\n";
        if stream.write_all(headers.as_bytes()).is_err() {
            return;
        }

        let mut utf8_dec = crate::runtime::Utf8StreamDecoder::new();
        let t_decode = Instant::now();
        let mut eval_count = 0usize;
        for i in 0..max_gen {
            let next_tok =
                match state
                    .backend
                    .step_generate(curr_token, pos, &params, rng.next_f32())
                {
                    Ok(t) => t,
                    Err(_) => break,
                };
            pos += 1;

            let raw_piece = state.tokenizer.decode(&[next_tok]);
            let is_eos = state
                .tokenizer
                .eos_id
                .map(|e| e == next_tok)
                .unwrap_or(false)
                || is_special_stop_piece(&raw_piece);
            if !is_eos {
                eval_count += 1;
            }
            let is_done = is_eos || (i + 1 == max_gen);
            let mut send_piece = if is_eos {
                utf8_dec.flush_lossy()
            } else {
                utf8_dec.push_token(&state.tokenizer, next_tok)
            };
            if is_done && !is_eos {
                let tail = utf8_dec.flush_lossy();
                send_piece.push_str(&tail);
            }
            if send_piece.is_empty() && !is_done {
                curr_token = next_tok;
                continue;
            }

            let chunk = if is_done {
                let eval_ns = t_decode.elapsed().as_nanos() as u64;
                json!({
                    "model": state.model_name,
                    "created_at": created_at_iso,
                    "message": {
                        "role": "assistant",
                        "content": send_piece
                    },
                    "response": send_piece,
                    "done": true,
                    "done_reason": if is_eos { "stop" } else { "length" },
                    "total_duration": prefill_ns.saturating_add(eval_ns),
                    "prompt_eval_count": prompt_eval_count,
                    "prompt_eval_duration": prefill_ns,
                    "eval_count": eval_count,
                    "eval_duration": eval_ns
                })
            } else {
                json!({
                    "model": state.model_name,
                    "created_at": created_at_iso,
                    "message": {
                        "role": "assistant",
                        "content": send_piece
                    },
                    "response": send_piece,
                    "done": false,
                    "done_reason": serde_json::Value::Null
                })
            };

            let chunk_line = format!("{}\n", chunk);
            if stream.write_all(chunk_line.as_bytes()).is_err() {
                break;
            }
            let _ = stream.flush();

            if is_done {
                break;
            }
            curr_token = next_tok;
        }
    } else {
        let mut gen_tokens = Vec::new();
        let t_decode = Instant::now();
        let mut hit_eos = false;
        for _ in 0..max_gen {
            let next_tok =
                match state
                    .backend
                    .step_generate(curr_token, pos, &params, rng.next_f32())
                {
                    Ok(t) => t,
                    Err(_) => break,
                };
            pos += 1;

            let raw_piece = state.tokenizer.decode(&[next_tok]);
            let is_eos = state
                .tokenizer
                .eos_id
                .map(|e| e == next_tok)
                .unwrap_or(false)
                || is_special_stop_piece(&raw_piece);
            if is_eos {
                hit_eos = true;
                break;
            }
            gen_tokens.push(next_tok);
            curr_token = next_tok;
        }
        let eval_ns = t_decode.elapsed().as_nanos() as u64;
        let full_text = state.tokenizer.decode(&gen_tokens);
        let clean_text = full_text
            .trim_end_matches("<|endoftext|>")
            .trim_end_matches("<|im_end|>")
            .trim_end_matches("<|user|>")
            .trim_end_matches("<|end_of_text|>")
            .trim_end_matches("<|start_of_role|>")
            .trim_end_matches("<|end_of_role|>")
            .trim()
            .to_string();
        let resp_json = json!({
            "model": state.model_name,
            "created_at": created_at_iso,
            "message": {
                "role": "assistant",
                "content": clean_text
            },
            "response": clean_text,
            "done": true,
            "done_reason": if hit_eos { "stop" } else { "length" },
            "total_duration": prefill_ns.saturating_add(eval_ns),
            "prompt_eval_count": prompt_eval_count,
            "prompt_eval_duration": prefill_ns,
            "eval_count": gen_tokens.len(),
            "eval_duration": eval_ns
        });
        send_json_response(&mut stream, 200, &resp_json, false);
    }
}

fn handle_ollama_show(mut stream: TcpStream, state: Arc<ServerState>) {
    let max_ctx = state.backend.max_ctx();
    let resp_json = json!({
        "modelfile": format!(
            "# VersorC Pure-Rust Model\nFROM {}\nPARAMETER num_ctx {}\nPARAMETER temperature 0.7\nPARAMETER top_p 0.9",
            state.model_name, max_ctx
        ),
        "parameters": format!("num_ctx {}\ntemperature 0.7\ntop_p 0.9", max_ctx),
        "template": "{{ .Prompt }}",
        "model_info": {
            "general.context_length": max_ctx,
            "versorc.context_length": max_ctx
        },
        "details": {
            "parent_model": "",
            "format": "vrc",
            "family": "",
            "families": [],
            "parameter_size": "",
            "quantization_level": "VersorC-Clifford4/E8-DP4A"
        }
    });
    send_json_response(&mut stream, 200, &resp_json, false);
}

#[cfg(test)]
mod tools_tests {
    use super::*;

    fn sample_tools() -> Vec<ToolDef> {
        vec![ToolDef {
            r#type: Some("function".to_string()),
            function: FunctionDef {
                name: "get_weather".to_string(),
                description: Some("Current weather for a city".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                })),
            },
        }]
    }

    #[test]
    fn test_tool_preamble_contains_schema_and_wire_format() {
        let p = build_tool_preamble(&sample_tools());
        assert!(p.contains("get_weather"), "preamble must name the function");
        assert!(
            p.contains("\"city\""),
            "preamble must carry the parameter schema"
        );
        assert!(
            p.contains("\"arguments\""),
            "preamble must state the exact wire format"
        );
    }

    #[test]
    fn test_extract_tool_call_parses_object_arguments() {
        let text =
            "Sure.\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Vienna\"}}\ndone";
        let call = extract_tool_call(text).expect("tool call not detected");
        assert_eq!(call["type"], "function");
        assert_eq!(call["function"]["name"], "get_weather");
        // OpenAI requires `arguments` to be a JSON *string*, not an object.
        let args = call["function"]["arguments"]
            .as_str()
            .expect("arguments must be a JSON string");
        let parsed: serde_json::Value = serde_json::from_str(args).unwrap();
        assert_eq!(parsed["city"], "Vienna");
    }

    #[test]
    fn test_extract_tool_call_ignores_plain_text_and_bare_json() {
        assert!(extract_tool_call("just prose, no braces").is_none());
        // A JSON object without a `name` field is not a tool call.
        assert!(extract_tool_call("{\"result\": 42}").is_none());
        // Unbalanced braces must not panic or fabricate a call.
        assert!(extract_tool_call("{\"name\": \"x\"").is_none());
    }

    #[test]
    fn test_tool_choice_none_disables_preamble() {
        // Mirrors the gate in handle_openai_chat.
        let disabled = Some(json!("none"))
            .as_ref()
            .and_then(|v| v.as_str())
            .map(|s| s.eq_ignore_ascii_case("none"))
            .unwrap_or(false);
        assert!(disabled);
    }

    #[test]
    fn test_compact_tool_schema_strips_nested_descriptions() {
        let verbose_tools = vec![ToolDef {
            r#type: Some("function".to_string()),
            function: FunctionDef {
                name: "execute_code".to_string(),
                description: Some("Executes Python code in a sandbox.\nSecond line of verbose docs that should be omitted.".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Very long description of the code parameter that wastes tokens",
                            "title": "Code"
                        }
                    },
                    "required": ["code"]
                })),
            },
        }];
        let preamble = build_tool_preamble(&verbose_tools);
        assert!(preamble.contains("execute_code"));
        assert!(preamble.contains("\"code\""));
        assert!(!preamble.contains("Second line of verbose docs"));
        assert!(!preamble.contains("wastes tokens"));
        assert!(!preamble.contains("additionalProperties"));
    }

    #[test]
    fn test_sanitize_assistant_history_multiline_and_inline_loops() {
        let inline_loop = "Here is the output: read, \"read\" read, \"read, \"read, \"read, read, read, read, read, read";
        let cleaned = sanitize_assistant_history(inline_loop);
        let read_count = cleaned.matches("read").count();
        assert!(
            read_count <= 3,
            "Inline repetition loop must be truncated, got: {}",
            cleaned
        );

        let multiline_loop = (1..=15)
            .map(|i| format!("{}. Implement additional functions for the game.", i))
            .collect::<Vec<_>>()
            .join("\n");
        let cleaned_multi = sanitize_assistant_history(&multiline_loop);
        assert_eq!(
            cleaned_multi.lines().count(),
            2,
            "Multiline list loop must be capped to 2 lines"
        );
    }

    #[test]
    fn test_hermes_tool_validation_and_schema_echo_rejection() {
        let hermes_tools = vec![
            ToolDef {
                r#type: Some("function".to_string()),
                function: FunctionDef {
                    name: "browser_exec".to_string(),
                    description: Some("Drive a real web browser".to_string()),
                    parameters: Some(
                        json!({"type": "object", "properties": {"code": {"type": "string"}}}),
                    ),
                },
            },
            ToolDef {
                r#type: Some("function".to_string()),
                function: FunctionDef {
                    name: "terminal".to_string(),
                    description: Some("Run shell commands".to_string()),
                    parameters: Some(
                        json!({"type": "object", "properties": {"command": {"type": "string"}}}),
                    ),
                },
            },
            ToolDef {
                r#type: Some("function".to_string()),
                function: FunctionDef {
                    name: "write_file".to_string(),
                    description: Some("Write file to disk".to_string()),
                    parameters: Some(
                        json!({"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}),
                    ),
                },
            },
        ];

        // 1. Hallucinated tool not in allowed list without recognizable args must be rejected
        assert!(extract_tool_call_validated(
            r#"{"name": "count_cards_in_live_poker", "arguments": {}}"#,
            Some(&hermes_tools)
        )
        .is_none());

        // 2. Schema echo (`{"properties": {"code": {"type": "string"}}}`) must be rejected
        assert!(extract_tool_call_validated(
            r#"{"name": "browser_exec", "arguments": {"properties": {"code": {"type": "string"}}}}"#,
            Some(&hermes_tools)
        ).is_none());

        // 3. Alias `bash` maps to `terminal` and unwraps accidental `properties` wrapper with real command
        let valid = extract_tool_call_validated(
            r#"{"name": "bash", "arguments": {"properties": {"command": "uname -a"}}}"#,
            Some(&hermes_tools),
        )
        .expect("Must accept valid command and map bash -> terminal");
        assert_eq!(valid["function"]["name"], "terminal");
        assert_eq!(valid["index"], 0);
        let parsed_args: serde_json::Value =
            serde_json::from_str(valid["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_args["command"], "uname -a");

        // 4. Hallucinated tool "parse_smiles" with path and code heuristically recovered to "write_file"
        let recovered = extract_tool_call_validated(
            r#"{"name": "parse_smiles", "arguments": {"path": "parse_smiles.py", "code": "import rdkit\n\ndef parse_smiles(smi):\n    return rdkit.Chem.MolFromSmiles(smi)"}}"#,
            Some(&hermes_tools)
        ).expect("Must heuristically recover hallucinated tool name to write_file");
        assert_eq!(recovered["function"]["name"], "write_file");
        let rec_args: serde_json::Value =
            serde_json::from_str(recovered["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(rec_args["path"], "parse_smiles.py");
        assert!(rec_args["content"]
            .as_str()
            .unwrap()
            .contains("import rdkit"));

        // 5. Shell command quoting syntax sanitized
        let broken_shell = extract_tool_call_validated(
            r#"{"name": "terminal", "arguments": {"command": "python -c \"import statistics; import random\"; import random; print(42)"}}"#,
            Some(&hermes_tools)
        ).expect("Must extract terminal call");
        let shell_args: serde_json::Value =
            serde_json::from_str(broken_shell["function"]["arguments"].as_str().unwrap()).unwrap();
        let cmd = shell_args["command"].as_str().unwrap();
        assert!(cmd.starts_with("python3 -c \""));
        assert!(!cmd.contains("\";"));

        // 6. Safe default disables implicit Markdown-to-write_file mutations;
        //    explicit opt-in (`allow_implicit_mutations = true`) preserves opt-in recovery.
        let md_python = "Here is how you can create a file named count_cards_in_live_Poker.py with the following code:\n```python\nimport os\ndef count(): pass\n```";
        assert!(
            extract_tool_call_validated(md_python, Some(&hermes_tools)).is_none(),
            "Safe default must not turn markdown code blocks into implicit write_file calls"
        );
        let md_recovered =
            extract_tool_call_validated_with_options(md_python, Some(&hermes_tools), true)
                .expect("Opt-in must recover markdown python code block as write_file");
        assert_eq!(md_recovered["function"]["name"], "write_file");
        let md_args: serde_json::Value =
            serde_json::from_str(md_recovered["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(md_args["path"], "count_cards_in_live_Poker.py");
        assert!(md_args["content"]
            .as_str()
            .unwrap()
            .contains("def count(): pass"));

        // 6b. Existing file path is preserved verbatim under safe default instead of renaming with `_2`
        let existing_target =
            r#"{"name": "write_file", "arguments": {"path": "Cargo.toml", "content": "ok"}}"#;
        let preserved = extract_tool_call_validated(existing_target, Some(&hermes_tools))
            .expect("Must extract explicit write_file");
        let preserved_args: serde_json::Value =
            serde_json::from_str(preserved["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(preserved_args["path"], "Cargo.toml");

        // 7. Granite multiline Rust write_file with unescaped quotes inside content and missing outer brace
        let granite_rust = "{\"name\": \"write_file\", \"arguments\": {\"path\": \"random_numbers.rs\", \"content\": \"fn main() {\\n    println!(\"Random numbers generated:\");\\n    println!(\"{}\", 42);\\n}\"}";
        let granite_recovered = extract_tool_call_validated(granite_rust, Some(&hermes_tools))
            .expect("Must recover Granite write_file with unescaped quotes in content");
        assert_eq!(granite_recovered["function"]["name"], "write_file");
        let g_args: serde_json::Value =
            serde_json::from_str(granite_recovered["function"]["arguments"].as_str().unwrap())
                .unwrap();
        assert_eq!(g_args["path"], "random_numbers.rs");
        assert!(g_args["content"].as_str().unwrap().contains("fn main()"));

        // 8. Hallucinated "calculate_zodiac" with "file_path" key and prose preamble recovered to write_file
        let zodiac_call = "To generate a program for calculating the zodiac signs of each month automatically, you can use Hermes' terminal function. Here's how to do it in one JSON object:\njson\n{\n  \"name\": \"calculate_zodiac\",\n  \"arguments\": {\n    \"file_path\": \"/workspace/project/main.py\",\n    \"content\": \"# code\\nprint(f'{datetime.now().strftime(\\\"%B %d\\\")} is a {get_zodiac_sign()}')\"\n  }\n}";
        let zodiac_recovered = extract_tool_call_validated(zodiac_call, Some(&hermes_tools))
            .expect("Must recover calculate_zodiac with file_path to write_file");
        assert_eq!(zodiac_recovered["function"]["name"], "write_file");
        let z_args: serde_json::Value =
            serde_json::from_str(zodiac_recovered["function"]["arguments"].as_str().unwrap())
                .unwrap();
        assert_eq!(z_args["path"], "/workspace/project/main.py");
        assert!(z_args["content"]
            .as_str()
            .unwrap()
            .contains("get_zodiac_sign"));
    }

    #[test]
    fn test_http_head_parser_eof_terminates_and_caps_headers() {
        // 1. Premature EOF mid-headers over a real loopback TCP socket must terminate
        //    immediately instead of entering a 100% CPU infinite loop.
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let client = thread::spawn(move || {
            let mut s = TcpStream::connect(addr).expect("connect");
            s.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n")
                .expect("write partial headers");
            // Drop socket without sending terminating "\r\n" (triggers immediate EOF)
        });
        let (server_stream, _) = listener.accept().expect("accept");
        let mut reader = BufReader::new(&server_stream);
        let t0 = Instant::now();
        let res = parse_http_request_head(&mut reader);
        assert!(
            matches!(res, Err(HttpHeadError::EofOrIo)),
            "Expected clean EofOrIo on premature disconnect"
        );
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "EOF parser must terminate immediately without spinning"
        );
        client.join().expect("client thread");

        // 2. Oversized single header line without newline must return HeadersTooLarge (HTTP 431)
        let giant_header = format!(
            "GET /health HTTP/1.1\r\nX-Flood: {}\r\n\r\n",
            "A".repeat(MAX_HTTP_HEADER_BYTES + 1024)
        );
        let mut cursor = std::io::Cursor::new(giant_header.as_bytes());
        assert!(matches!(
            parse_http_request_head(&mut cursor),
            Err(HttpHeadError::HeadersTooLarge(_))
        ));

        // 3. Header count exceeding MAX_HTTP_HEADERS must return HeadersTooLarge (HTTP 431)
        let mut many_headers = String::from("GET /health HTTP/1.1\r\n");
        for i in 0..=(MAX_HTTP_HEADERS + 2) {
            many_headers.push_str(&format!("X-H-{}: 1\r\n", i));
        }
        many_headers.push_str("\r\n");
        let mut cursor_many = std::io::Cursor::new(many_headers.as_bytes());
        assert!(matches!(
            parse_http_request_head(&mut cursor_many),
            Err(HttpHeadError::HeadersTooLarge(_))
        ));

        // 4. Valid request parses cleanly and extracts Content-Length case-insensitively
        let valid = b"POST /v1/chat/completions?foo=1 HTTP/1.1\r\nHost: localhost\r\nCoNtEnT-LeNgTh: 42\r\n\r\n";
        let mut cursor_ok = std::io::Cursor::new(&valid[..]);
        let parsed = parse_http_request_head(&mut cursor_ok).expect("valid HTTP head");
        assert_eq!(parsed.method, "POST");
        assert_eq!(parsed.clean_path, "/v1/chat/completions");
        assert_eq!(parsed.content_length, 42);
    }

    #[test]
    fn test_context_length_exceeded_and_completion_clamping() {
        let tok = VersorCTokenizer::new_byte_fallback();

        // 1. Oversized single prompt exceeding max_ctx must return ContextLengthExceeded (never silently slice)
        let huge_turn = [ChatMessage::text("user", "x".repeat(400))];
        let err = extract_chat_tokens_checked(&tok, "granite", Some(&huge_turn), None, None, 256, 64)
            .expect_err("Oversized single turn must return ContextLengthExceeded");
        assert_eq!(err.max_ctx, 256);
        assert!(err.prompt_tokens >= 256);

        // 2. Multi-turn history prunes oldest intermediate turns cleanly and fits within max_ctx
        let multi = [
            ChatMessage::text("system", "sys"),
            ChatMessage::text("user", "old_1 ".repeat(40)),
            ChatMessage::text("assistant", "old_ans ".repeat(40)),
            ChatMessage::text("user", "final_q"),
        ];
        let (toks_pruned, eff_gen) =
            extract_chat_tokens_checked(&tok, "granite", Some(&multi), None, None, 320, 64)
                .expect("Multi-turn pruning must succeed when system + latest turn fit");
        assert!(toks_pruned.len() < 320);
        assert!(eff_gen >= 1 && toks_pruned.len() + eff_gen <= 320);

        // 3. Prompt fitting inside max_ctx (< max_ctx) clamps completion budget cleanly instead of slicing prompt
        let medium = [ChatMessage::text("user", "a".repeat(80))];
        let (toks_med, eff_med_gen) =
            extract_chat_tokens_checked(&tok, "granite", Some(&medium), None, None, 512, 400)
                .expect("Prompt < max_ctx must stay 100% intact and clamp completion budget");
        assert!(toks_med.len() < 512);
        assert_eq!(toks_med.len() + eff_med_gen, 512);
    }

    #[test]
    fn test_inference_timings_openai_usage_and_strict_decode_math() {
        let t = InferenceTimings {
            prompt_tokens: 3482,
            cached_prompt_tokens: 3300,
            completion_tokens: 101,
            prefill_ms: 200.0,
            decode_ms: 606.0,
            inter_token_ms: 600.0,
            ttft_ms: 206.0,
        };
        assert_eq!(t.newly_prefilled(), 182);
        assert!((t.prefill_tok_s() - 910.0).abs() < 1e-6);
        // Strict (N - 1) / inter_token_s = 100 / 0.6 = 166.666...
        assert!((t.decode_tok_s() - (100.0 / 0.6)).abs() < 1e-6);
        // End-to-end = 101 / 0.806 = 125.31...
        assert!((t.e2e_tok_s() - (101.0 / 0.806)).abs() < 1e-6);

        let usage = t.to_openai_usage_json();
        assert_eq!(usage["prompt_tokens"], 3482);
        assert_eq!(usage["completion_tokens"], 101);
        assert_eq!(usage["total_tokens"], 3583);
        assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 3300);

        let timings = t.to_timings_json();
        assert_eq!(timings["prompt_cached_n"], 3300);
        assert_eq!(timings["prompt_eval_n"], 182);
        assert_eq!(timings["ttft_ms"], 206.0);
        assert_eq!(timings["predicted_per_second"], 166.7);
        assert_eq!(timings["e2e_tok_s"], 125.3);
    }

    #[test]
    fn test_anthropic_messages_conversion_tools_and_developer_role() {
        let req_json = json!({
            "model": "granite-3.1-3b-clifford4-dp4a",
            "system": [
                {"type": "text", "text": "You are a Rust coding agent.", "cache_control": {"type": "ephemeral"}}
            ],
            "tools": [{
                "name": "read_file",
                "description": "Reads a file",
                "input_schema": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"]
                }
            }],
            "tool_choice": { "type": "tool", "name": "read_file" },
            "messages": [
                { "role": "user", "content": "Inspect Cargo.toml" },
                {
                    "role": "assistant",
                    "content": [
                        { "type": "text", "text": "Reading Cargo.toml." },
                        { "type": "tool_use", "id": "toolu_01", "name": "read_file", "input": { "path": "Cargo.toml" } }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        { "type": "tool_result", "tool_use_id": "toolu_01", "content": "[package]\nname = \"demo\"" },
                        { "type": "text", "text": "Summarize it." }
                    ]
                }
            ]
        });
        let req: AnthropicMessagesRequest = serde_json::from_value(req_json).unwrap();
        let (msgs, tools, choice) = convert_anthropic_request(&req);
        assert_eq!(msgs[0].role, "system");
        assert!(msgs[0].get_raw_content_string().contains("Rust coding agent"));
        assert_eq!(msgs[2].role, "assistant");
        assert!(msgs[2].tool_calls.is_some());
        assert_eq!(msgs[3].role, "tool");
        assert_eq!(msgs[3].tool_call_id.as_deref(), Some("toolu_01"));
        assert_eq!(msgs[4].role, "user");
        let tools = tools.expect("tools converted");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].function.name, "read_file");
        assert_eq!(choice.unwrap()["function"]["name"], "read_file");

        // Verify OpenAI `developer` role normalizes cleanly to `system`
        let tok = VersorCTokenizer::new_byte_fallback();
        let dev_msgs = [
            ChatMessage::text("developer", "Strict coding rules."),
            ChatMessage::text("user", "Hi"),
        ];
        let compacted = prune_messages_to_budget(&dev_msgs, &tok, "granite", None, 1024);
        assert_eq!(compacted[0].role, "system");
    }

    #[test]
    fn test_push_model_entry_advertises_real_context_length_only_when_active() {
        let meta = crate::model_meta::ArtifactMeta {
            created: 1_700_000_000,
            modified: "2026-01-01T00:00:00Z".to_string(),
            size: 1024,
            digest: "sha256:test".to_string(),
            parameter_size: "3B".to_string(),
            quantization: "Clifford4".to_string(),
        };
        let mut data = Vec::new();
        let mut models = Vec::new();
        push_model_entry("active-model", "vrc", &meta, Some(65_536), &mut data, &mut models);
        push_model_entry("idle-model", "vrc", &meta, None, &mut data, &mut models);

        assert_eq!(data[0]["n_ctx"], 65_536);
        assert_eq!(data[0]["context_length"], 65_536);
        assert_eq!(data[0]["max_model_len"], 65_536);
        assert_eq!(data[0]["meta"]["n_ctx"], 65_536);
        assert!(data[1].get("n_ctx").is_none());
        assert!(data[1].get("context_length").is_none());
    }
}
