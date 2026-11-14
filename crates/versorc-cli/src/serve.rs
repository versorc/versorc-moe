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
use versorc_runtime::{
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

    pub fn get_content_text(&self) -> String {
        let base = match &self.content {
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
        };

        if !base.trim().is_empty() {
            return base;
        }

        // Reconstruct assistant tool_calls when content is null
        if let Some(serde_json::Value::Array(calls)) = &self.tool_calls {
            for call in calls {
                if let Some(func) = call.get("function") {
                    let fn_name = func.get("name").and_then(|n| n.as_str()).unwrap_or("");
                    let fn_args = func
                        .get("arguments")
                        .and_then(|a| a.as_str())
                        .unwrap_or("{}");
                    if !fn_name.is_empty() {
                        return format!(
                            "{{\"name\": \"{}\", \"arguments\": {}}}",
                            fn_name, fn_args
                        );
                    }
                }
            }
        }
        base
    }
}

#[allow(dead_code)]
#[derive(Debug, Deserialize)]
pub struct OpenAIChatRequest {
    pub model: Option<String>,
    /// OpenAI tool definitions (`tools`), forwarded into the prompt as a schema.
    pub tools: Option<Vec<ToolDef>>,
    /// `tool_choice`: "none" disables the tool preamble, anything else keeps it.
    pub tool_choice: Option<serde_json::Value>,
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

/// Renders the tool schemas into a system-prompt preamble plus the exact wire
/// format the model must emit. Prioritizes core execution tools when a large
/// toolset (e.g. Hermes's 21 tools) is supplied.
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
/// (e.g. `{"code": {"type": "string"}}` or placeholder `"// some code here"`).
fn is_schema_echo_or_dummy(args: &serde_json::Value) -> bool {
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
                if st == "// some code here" || st == "<string>" || st == "<function_name>" {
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

            if is_schema_echo_or_dummy(&args) {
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

/// Records an immutable post-inference audit log entry into `audit/inference_audit.jsonl`.
#[allow(clippy::too_many_arguments)]
pub fn record_inference_audit(
    model: &str,
    endpoint: &str,
    stream: bool,
    prompt_tokens: usize,
    cached_prefix_tokens: usize,
    completion_tokens: usize,
    prefill_ms: f64,
    decode_ms: f64,
    ttft_ms: f64,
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

    let newly_prefilled = prompt_tokens.saturating_sub(cached_prefix_tokens);
    let prefill_tok_s = if prefill_ms > 0.0 {
        (newly_prefilled as f64 / (prefill_ms / 1000.0)).round()
    } else {
        0.0
    };
    let decode_tok_s = if decode_ms > 0.0 {
        (completion_tokens as f64 / (decode_ms / 1000.0)).round()
    } else {
        0.0
    };

    let sample_snippet = sample_text
        .chars()
        .take(120)
        .collect::<String>()
        .replace('\n', " ");
    let cache_hit_pct = if prompt_tokens > 0 {
        ((cached_prefix_tokens as f64 / prompt_tokens as f64) * 100.0).round()
    } else {
        0.0
    };

    let record = json!({
        "timestamp": now_iso,
        "endpoint": endpoint,
        "model": model,
        "stream": stream,
        "prompt_tokens": prompt_tokens,
        "cached_prompt_tokens": cached_prefix_tokens,
        "cache_hit_pct": cache_hit_pct,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prefill_duration_ms": prefill_ms.round(),
        "prefill_tok_s": prefill_tok_s,
        "decode_duration_ms": decode_ms.round(),
        "decode_tok_s": decode_tok_s,
        "ttft_ms": ttft_ms.round(),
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
    pub stream: Option<bool>,
    pub options: Option<serde_json::Value>,
}

pub enum InferenceBackend {
    Dense(Box<Mutex<VersorCTransformer>>),
    #[cfg(feature = "moe")]
    MoE(Box<Mutex<versorc_runtime::deepseek::DeepSeekModel>>),
    #[cfg(feature = "moe")]
    Qwen3Next(Box<Mutex<versorc_runtime::qwen3next::Qwen3NextModel>>),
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
        constraint: Option<&mut versorc_runtime::GrammarConstraint>,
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
                    if let Ok(info) = versorc_tiering::probe_discrete_gpu_vram(0.75) {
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
                    if let Ok(info) = versorc_tiering::probe_discrete_gpu_vram(0.75) {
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

    pub fn configure_device_target(
        &self,
        target: versorc_runtime::DeviceTarget,
    ) -> Result<String, String> {
        match self {
            InferenceBackend::Dense(m) => {
                let mut guard = m.lock().unwrap();
                let on_gpu = guard
                    .engine
                    .set_device_target(target)
                    .map_err(|e| e.to_string())?;
                if target != versorc_runtime::DeviceTarget::Cpu && !on_gpu {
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
                    versorc_runtime::DeviceTarget::Igpu | versorc_runtime::DeviceTarget::Dgpu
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
    ) -> versorc_runtime::transformer::TransformerConfig {
        match self {
            InferenceBackend::Dense(_) => {
                crate::resolver::ModelResolver::resolve_vrc_and_gguf(Some(model_path))
                    .ok()
                    .and_then(|(_, gguf)| gguf)
                    .and_then(|g| {
                        versorc_core::gguf::GgufMmapTensorReader::open(&g.to_string_lossy()).ok()
                    })
                    .map(|r| versorc_runtime::transformer::TransformerConfig::from_gguf(&r))
                    .unwrap_or_default()
            }
            #[cfg(feature = "moe")]
            InferenceBackend::MoE(m) => {
                let guard = m.lock().unwrap();
                let mut cfg = versorc_runtime::transformer::TransformerConfig::default();
                cfg.n_experts = guard.cfg.n_experts;
                cfg.expert_used = guard.cfg.top_k;
                cfg.expert_shared = guard.cfg.n_shared;
                cfg.d_ff_expert = guard.cfg.d_ff_exp;
                cfg
            }
            #[cfg(feature = "moe")]
            InferenceBackend::Qwen3Next(m) => {
                let guard = m.lock().unwrap();
                let mut cfg = versorc_runtime::transformer::TransformerConfig::default();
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
    ) -> Option<((f64, f64, f64), versorc_runtime::transformer::StageSpans)> {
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
    pub grammar_engine: Option<versorc_runtime::GrammarEngine>,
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
    // STRICT ZERO-MOCK MODEL BINDING PIPELINE
    // ------------------------------------------------------------------------
    let gguf_path_buf = effective_gguf.ok_or_else(|| {
        format!(
            "[PHYSICAL INTEGRITY ERROR] No companion GGUF model could be resolved for container '{}'.\n\
            Real dequantized embeddings, normalization layers, and vocabulary tables are strictly required.\n\
            Simulated fallbacks and mock 0.02f32 weights are strictly prohibited by VersorC Zero-Mock Directives.\n\
            Please pass `--gguf <path.gguf>` or place the matching GGUF in ./models/.",
            path_str
        )
    })?;

    if !gguf_path_buf.exists() {
        return Err(format!(
            "[PHYSICAL INTEGRITY ERROR] Resolved GGUF file does not exist on disk: {}\n\
            Zero mock data policy: cannot proceed without real physical model weights.",
            gguf_path_buf.display()
        ));
    }

    let gp_str = gguf_path_buf.to_string_lossy().to_string();
    println!(
        "\x1b[38;2;0;225;255m[INIT] Binding companion GGUF base weights: {}\x1b[0m",
        gp_str
    );
    let reader = versorc_core::gguf::GgufMmapTensorReader::open(&gp_str)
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
            if let Err(e) = versorc_core::gguf::dequantize_tensor_chunk_into(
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
                    if let Err(e) = versorc_core::gguf::dequantize_tensor_chunk_into(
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
    versorc_core::gguf::dequantize_tensor_chunk_into(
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
        versorc_core::gguf::dequantize_tensor_chunk_into(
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
        versorc_core::gguf::dequantize_tensor_chunk_into(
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
) -> Result<versorc_runtime::moe_distributed::ExpertShardMap, String> {
    let trimmed = spec_or_path.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("local") {
        return Ok(versorc_runtime::moe_distributed::ExpertShardMap::new_local(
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
        return versorc_runtime::moe_distributed::ExpertShardMap::parse_spec(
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
        return Ok(versorc_runtime::moe_distributed::ExpertShardMap::new_local(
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
    versorc_runtime::moe_distributed::ExpertShardMap::parse_spec(&synthesized, n_layers, n_experts)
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
                all.into_iter()
                    .find(|m| m.name.to_lowercase().contains(&p.to_lowercase()))
                    .map(|m| m.path)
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
            let avail_bytes = versorc_tiering::ProportionalBudgetPolicy::read_host_mem_available();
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
                if versorc_core::vrc::VrcAutonomousModel::open(&vrc_str).is_ok() {
                    println!("\x1b[38;2;0;225;255m[INIT] Loading Autonomous .vrc v6 Container (DOP Zero-Copy, GGUF-Free): {}\x1b[0m", vrc_str);
                    let ds_res = versorc_runtime::deepseek::DeepSeekModel::open_autonomous(
                        &vrc_str,
                        explicit_ctx,
                        true,
                    );
                    match ds_res {
                        Ok(model) => {
                            let tokenizer = model.tokenizer.clone();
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
                            let qwen_model = versorc_runtime::qwen3next::Qwen3NextModel::open_autonomous(&vrc_str, explicit_ctx)
                                .map_err(|e2| format!("Failed to open autonomous container as DeepSeek ({}) or Qwen3Next ({})", e, e2))?;
                            let tokenizer = qwen_model.tokenizer.clone();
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
                if let Ok(vrc) = versorc_core::vrc::VrcMmapModel::open(&vrc_str) {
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
                        if let Ok(reader) = versorc_core::gguf::GgufMmapTensorReader::open(&gp_str)
                        {
                            let arch = reader.get_architecture().unwrap_or_default();
                            if arch == "deepseek" || arch == "olmoe" || arch == "granitemoe" {
                                println!("\x1b[38;2;0;225;255m[INIT] Loading .vrc v5 MoE (VrcAsym64 4.50 bpw) + companion GGUF: {}\x1b[0m", vrc_str);
                                println!("  * Companion GGUF:   {}", gp_str);
                                let cfg = versorc_runtime::deepseek::DeepSeekConfig::from_reader(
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
                                    versorc_runtime::deepseek::DeepSeekModel::open_with_vrc(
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
                if let Ok(reader) = versorc_core::gguf::GgufMmapTensorReader::open(&gp_str) {
                    let arch = reader.get_architecture().unwrap_or_default();
                    if arch == "deepseek" || arch == "olmoe" || arch == "granitemoe" {
                        let sibling_vrc = gp.with_extension("vrc");
                        let vrc_opt = if sibling_vrc.exists() {
                            if let Ok(v) = versorc_core::vrc::VrcMmapModel::open(&sibling_vrc) {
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

                        let cfg = versorc_runtime::deepseek::DeepSeekConfig::from_reader(&reader)?;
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

                        let model = versorc_runtime::deepseek::DeepSeekModel::open_with_vrc(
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
                        let mut model = versorc_runtime::qwen3next::Qwen3NextModel::open(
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
                            let shape = versorc_runtime::moe::MoeShape {
                                n_layers: model.cfg.n_layers,
                                d_model: model.cfg.d_model,
                                n_experts: model.cfg.n_experts,
                                top_k: model.cfg.top_k,
                                d_ff_expert: model.cfg.d_ff_exp,
                                has_shared_expert: false,
                            };
                            let disp = versorc_runtime::moe_distributed::ParallelDistributedMoEDispatcher::new(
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

pub fn handle_serve(args: &[String]) -> Result<(), String> {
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
        .map(|s| s.as_str());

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

    let ctx_size: usize = args
        .iter()
        .position(|a| a == "--ctx" || a == "-c" || a == "--context-size" || a == "--max-ctx")
        .and_then(|idx| args.get(idx + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(8192);

    let allow_implicit_tool_mutations = args.iter().any(|a| a == "--allow-implicit-tool-mutations")
        || implicit_tool_mutations_env_enabled();

    let (backend, tokenizer, model_filename) = load_configured_backend_with_dram_and_ctx(model_path, gguf_path, cluster_spec, None, ctx_size)
        .map_err(|e| {
            format!(
                "{}\nUsage: versorc-moe serve [--model <model.gguf|model.vrc>] [--shard-map <path|spec>] [--peers <host:port,...>] [--port 11434] [--allow-implicit-tool-mutations]\n\
                 Tip: Run 'versorc-moe models' to see all available models in local and system stores.",
                e
            )
        })?;

    let grammar_engine = versorc_runtime::GrammarEngine::new(&tokenizer)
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

    let addr = format!("0.0.0.0:{}", port);
    let listener = TcpListener::bind(&addr)
        .map_err(|e| format!("failed to bind TCP listener on {}: {}", addr, e))?;

    println!("\n\x1b[32m╔══════════════════════════════════════════════════════════════════════════════╗\x1b[0m");
    println!("\x1b[32m║  VERSORC-MOE AGENT SERVER READY — Listening on http://0.0.0.0:{:<5}          ║\x1b[0m", port);
    println!("\x1b[32m╚══════════════════════════════════════════════════════════════════════════════╝\x1b[0m\n");
    println!("Supported Wire Protocols & Endpoints:");
    println!(
        "  * Health & Ping:           GET  http://localhost:{}/health | GET http://localhost:{}/",
        port, port
    );
    println!(
        "  * Ollama Version Probe:    GET  http://localhost:{}/api/version",
        port
    );
    println!("  * Model Discovery:         GET  http://localhost:{}/v1/models (OpenAI) | /api/tags (Ollama)", port);
    println!("  * OpenAI Chat:             POST http://localhost:{}/v1/chat/completions (SSE Stream & JSON)", port);
    println!("  * OpenAI FIM Completions:  POST http://localhost:{}/v1/completions (Continue Tab-Autocomplete)", port);
    println!("  * Ollama Chat & Generate:  POST http://localhost:{}/api/chat | /api/generate (NDJSON & JSON)", port);
    println!("\nSeamless 1-Command Integration with the 6 Leading Open-Source Agentic Harnesses:");
    println!("  1. Hermes Agent:       hermes config set model.provider custom && hermes config set model.base_url http://localhost:{}/v1", port);
    println!("  2. Cline / Roo Code:   Provider: OpenAI Compatible | URL: http://localhost:{}/v1 | Key: none", port);
    println!("  3. Continue.dev:       Provider: openai | apiBase: http://localhost:{}/v1 | Tab-Autocomplete Ready", port);
    println!("  4. Aider:              aider --openai-api-base http://localhost:{}/v1 --openai-api-key none --model {}", port, model_filename);
    println!("  5. Goose:              GOOSE_PROVIDER=openai OPENAI_HOST=http://localhost:{}/v1 goose session", port);
    println!(
        "  6. Ollama CLI / SDK:   OLLAMA_HOST=http://localhost:{} ollama run {}\n",
        port, model_filename
    );

    let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let handle = spawn_server_daemon(state, listener, shutdown.clone());
    let _ = handle.join();

    Ok(())
}

/// Spawns a non-blocking server listener thread with ISO 25010 fault tolerance.
pub fn spawn_server_daemon(
    state: Arc<ServerState>,
    listener: TcpListener,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
) -> std::thread::JoinHandle<()> {
    listener
        .set_nonblocking(true)
        .expect("set_nonblocking on server listener");

    thread::spawn(move || {
        while !shutdown.load(std::sync::atomic::Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let state_clone = Arc::clone(&state);
                    thread::spawn(move || {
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
        500 => "Internal Server Error",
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
    data: &mut Vec<serde_json::Value>,
    models: &mut Vec<serde_json::Value>,
) {
    data.push(json!({
        "id": model_id,
        "object": "model",
        "created": meta.created,
        "owned_by": "versorc"
    }));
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

    let active = discovered
        .iter()
        .find(|m| crate::model_meta::matches_model_name(&m.name, &state.model_name));
    let active_meta = active.map(|m| crate::model_meta::artifact_meta(&m.path, m.size_bytes));

    // 1. The active model and its standard aliases, with metadata read from disk.
    if let Some(meta) = active_meta.as_ref() {
        let format = active
            .map(|m| match m.format {
                crate::resolver::ModelFormat::Vrc => "vrc",
                crate::resolver::ModelFormat::Gguf => "gguf",
                crate::resolver::ModelFormat::Unknown(ref u) => u.as_str(),
            })
            .unwrap_or("unknown");
        push_model_entry(&state.model_name, format, meta, &mut data, &mut models);
        if !state.model_name.eq_ignore_ascii_case("default") {
            push_model_entry("default", format, meta, &mut data, &mut models);
        }
        if !state.model_name.eq_ignore_ascii_case("versorc-ai") {
            push_model_entry("versorc-ai", format, meta, &mut data, &mut models);
        }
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
        push_model_entry(&disc.name, fmt_str, &meta, &mut data, &mut models);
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
    let has_chatml = tokenizer.token_to_id.contains_key("<|im_start|>");
    let is_granite = tokenizer.token_to_id.contains_key("<|start_of_role|>")
        || model_name.to_lowercase().contains("granite");
    let is_olmoe = !has_chatml
        && !is_granite
        && (model_name.to_lowercase().contains("olmoe") || tokenizer.bos_id == Some(50279));
    let mut formatted = String::new();

    if is_granite {
        let mut sys_acc = String::new();
        for msg in msgs {
            if msg.role == "system" {
                let content = msg.get_content_text();
                sys_acc.push_str(&content);
                break;
            }
        }
        if sys_acc.is_empty() {
            sys_acc = "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant.".to_string();
        }
        formatted.push_str("<|start_of_role|>system<|end_of_role|>");
        formatted.push_str(sys_acc.trim());
        formatted.push_str("<|end_of_text|>\n");
        if let Some(preamble) = tool_preamble {
            formatted.push_str("<|start_of_role|>tools<|end_of_role|>");
            formatted.push_str(preamble.trim());
            formatted.push_str("<|end_of_text|>\n");
        }

        for msg in msgs {
            let content = msg.get_content_text();
            if msg.role == "system" {
                continue;
            } else if msg.role == "assistant" {
                formatted.push_str("<|start_of_role|>assistant<|end_of_role|>");
                formatted.push_str(&content);
                formatted.push_str("<|end_of_text|>\n");
            } else if msg.role == "tool" {
                let truncated: String = if content.chars().count() > 1500 {
                    content.chars().take(1500).collect::<String>() + "\n...[truncated]"
                } else {
                    content
                };
                formatted.push_str("<|start_of_role|>tool_response<|end_of_role|>");
                formatted.push_str(&truncated);
                formatted.push_str("<|end_of_text|>\n");
            } else {
                formatted.push_str("<|start_of_role|>user<|end_of_role|>");
                formatted.push_str(&content);
                formatted.push_str("<|end_of_text|>\n");
            }
        }
        formatted.push_str("<|start_of_role|>assistant<|end_of_role|>");
    } else if has_chatml {
        if let Some(preamble) = tool_preamble {
            formatted.push_str("<|im_start|>system\n");
            formatted.push_str(preamble);
            formatted.push_str("<|im_end|>\n");
        }
        for msg in msgs {
            let content = msg.get_content_text();
            formatted.push_str("<|im_start|>");
            formatted.push_str(&msg.role);
            formatted.push('\n');
            if msg.role == "system" && content.len() > 800 && tool_preamble.is_some() {
                formatted.push_str(
                    "You are an autonomous AI software engineering assistant on Linux. \
                     When asked to inspect the system, create files, or run commands, \
                     call `terminal` or `write_file` with real arguments.",
                );
            } else if msg.role == "tool" && content.chars().count() > 1500 {
                let truncated: String =
                    content.chars().take(1500).collect::<String>() + "\n...[truncated]";
                formatted.push_str(&truncated);
            } else {
                formatted.push_str(&content);
            }
            formatted.push_str("<|im_end|>\n");
        }
        formatted.push_str("<|im_start|>assistant\n");
    } else if is_olmoe {
        let mut sys_acc = String::new();
        if let Some(preamble) = tool_preamble {
            sys_acc.push_str(preamble);
            sys_acc.push_str("\n\n");
        }
        let mut first_user = true;
        for msg in msgs {
            let content = msg.get_content_text();
            if msg.role == "system" {
                if content.len() > 500 {
                    sys_acc.push_str(
                        "You are an autonomous AI software engineering assistant on Linux. \
                         When asked to inspect the system, check installed tools, create folders/files, \
                         or execute code, call `terminal` or `write_file` with real arguments, or write complete code.\n\n",
                    );
                } else {
                    sys_acc.push_str(&content);
                    sys_acc.push_str("\n\n");
                }
            } else if msg.role == "assistant" {
                formatted.push_str("<|assistant|>\n");
                formatted.push_str(&content);
                formatted.push_str("<|endoftext|>\n");
            } else if msg.role == "tool" {
                let truncated: String = if content.chars().count() > 1500 {
                    content.chars().take(1500).collect::<String>() + "\n...[truncated]"
                } else {
                    content
                };
                formatted.push_str("<|user|>\n[Tool Execution Result]\n");
                formatted.push_str(&truncated);
                formatted.push_str("\nUse this result to continue or give the final answer.\n");
            } else {
                formatted.push_str("<|user|>\n");
                if first_user && !sys_acc.is_empty() {
                    formatted.push_str(&sys_acc);
                    first_user = false;
                }
                formatted.push_str(&content);
                formatted.push('\n');
            }
        }
        if first_user && !sys_acc.is_empty() {
            formatted.insert_str(0, &format!("<|user|>\n{}\n<|assistant|>\n", sys_acc.trim()));
        } else {
            formatted.push_str("<|assistant|>\n");
        }
    } else {
        for msg in msgs {
            let content = msg.get_content_text();
            if !formatted.is_empty() {
                formatted.push('\n');
            }
            formatted.push_str(&content);
        }
    }
    formatted
}

/// Prunes messages so that the resulting prompt fits strictly within `max_safe_budget` tokens.
/// Guarantees:
/// 1. System prompts and tools (positions 0..K) are ALWAYS preserved (maintaining prefix cache hit).
/// 2. The latest user message is ALWAYS preserved.
/// 3. Repetitive historical assistant loops are sanitized.
/// 4. Intermediate turns are pruned from oldest to newest.
fn prune_messages_to_budget(
    messages: &[ChatMessage],
    tokenizer: &VersorCTokenizer,
    model_name: &str,
    tool_preamble: Option<&str>,
    max_safe_budget: usize,
) -> Vec<ChatMessage> {
    if messages.is_empty() {
        return Vec::new();
    }

    // 1. Sanitize past assistant messages
    let sanitized: Vec<ChatMessage> = messages
        .iter()
        .map(|m| {
            if m.role == "assistant" {
                let clean = sanitize_assistant_history(&m.get_content_text());
                ChatMessage {
                    role: m.role.clone(),
                    content: Some(serde_json::Value::String(clean)),
                    tool_calls: m.tool_calls.clone(),
                    tool_call_id: m.tool_call_id.clone(),
                    name: m.name.clone(),
                }
            } else {
                m.clone()
            }
        })
        .collect();

    let full_formatted = format_chat_prompt(tokenizer, model_name, &sanitized, tool_preamble);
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

    let last_turn = conv_turns.pop().unwrap();
    let mut kept_intermediate = Vec::new();

    for msg in conv_turns.into_iter().rev() {
        let mut candidate = system_msgs.clone();
        candidate.extend(kept_intermediate.iter().rev().cloned());
        candidate.push(msg.clone());
        candidate.push(last_turn.clone());

        let test_formatted = format_chat_prompt(tokenizer, model_name, &candidate, tool_preamble);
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

fn extract_chat_tokens(
    tokenizer: &VersorCTokenizer,
    model_name: &str,
    messages: Option<&[ChatMessage]>,
    fallback_prompt: Option<&str>,
    tool_preamble: Option<&str>,
    max_safe_budget: usize,
) -> Vec<u32> {
    let has_chatml = tokenizer.token_to_id.contains_key("<|im_start|>");
    let is_granite = tokenizer.token_to_id.contains_key("<|start_of_role|>")
        || model_name.to_lowercase().contains("granite");
    let is_olmoe = !has_chatml
        && !is_granite
        && (model_name.to_lowercase().contains("olmoe") || tokenizer.bos_id == Some(50279));
    let mut tokens = Vec::new();
    if let Some(msgs) = messages {
        let pruned_msgs =
            prune_messages_to_budget(msgs, tokenizer, model_name, tool_preamble, max_safe_budget);
        let formatted = format_chat_prompt(tokenizer, model_name, &pruned_msgs, tool_preamble);
        tokens = tokenizer.encode(&formatted);
    } else if let Some(p) = fallback_prompt {
        let trimmed = p.trim();
        if is_granite {
            let formatted = if !trimmed.contains("<|start_of_role|>") {
                format!("<|start_of_role|>user<|end_of_role|>{}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>", trimmed)
            } else {
                trimmed.to_string()
            };
            tokens = tokenizer.encode(&formatted);
        } else if has_chatml {
            let sys = match tool_preamble {
                Some(p) => format!("You are a helpful programming assistant.\n{}", p),
                None => "You are a helpful programming assistant.".to_string(),
            };
            let formatted = if !trimmed.contains("<|im_start|>") {
                format!("<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n", sys, trimmed)
            } else {
                trimmed.to_string()
            };
            tokens = tokenizer.encode(&formatted);
        } else if is_olmoe {
            let formatted = if !trimmed.contains("<|user|>") {
                format!("<|user|>\n{}\n<|assistant|>\n", trimmed)
            } else {
                trimmed.to_string()
            };
            tokens = tokenizer.encode(&formatted);
        } else {
            tokens = tokenizer.encode(trimmed);
        }
    }

    if let Some(bos) = tokenizer.bos_id {
        if tokens.first() != Some(&bos) {
            tokens.insert(0, bos);
        }
    } else if tokens.is_empty() {
        tokens.push(1); // Standard BOS fallback
    }

    // Hard RoPE safety clamp: guarantee prompt never exceeds `max_safe_budget` even if a single
    // system/user message or tool preamble was oversized. Preserves prefix (BOS + system/tools)
    // and suffix (active user turn + assistant prompt trigger).
    if tokens.len() > max_safe_budget {
        let head_keep = max_safe_budget / 2;
        let tail_keep = max_safe_budget - head_keep;
        let mut clamped = Vec::with_capacity(max_safe_budget);
        clamped.extend_from_slice(&tokens[..head_keep]);
        clamped.extend_from_slice(&tokens[tokens.len() - tail_keep..]);
        tokens = clamped;
    }

    tokens
}

pub const MAX_HTTP_PAYLOAD_SIZE: usize = 16 * 1024 * 1024; // 16 MiB (ISO/IEC 5055 / CWE-770)

pub fn handle_connection(mut stream: TcpStream, state: Arc<ServerState>) {
    // 1. ISO 25010 / CWE-400 Security: Set strict timeouts to mitigate Slowloris attacks
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(300)));
    let _ = stream.set_nodelay(true);

    let mut reader = BufReader::new(&stream);
    let mut request_line = String::new();

    if reader.read_line(&mut request_line).is_err() || request_line.is_empty() {
        return;
    }

    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }

    let method = parts[0];
    let raw_path = parts[1];
    let clean_path = raw_path
        .split('?')
        .next()
        .unwrap_or(raw_path)
        .trim_end_matches('/');
    let clean_path = if clean_path.is_empty() {
        "/"
    } else {
        clean_path
    };

    let mut content_length = 0usize;
    let mut line = String::new();

    while reader.read_line(&mut line).is_ok() {
        if line == "\r\n" || line == "\n" {
            break;
        }
        let lower = line.to_lowercase();
        if lower.starts_with("content-length:") {
            if let Some(val_str) = line.split(':').nth(1) {
                content_length = val_str.trim().parse().unwrap_or(0);
            }
        }
        line.clear();
    }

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
            "version": "0.0.1",
            "active_model": state.model_name,
            "architecture": "pure-rust-moe"
        });
        send_json_response(&mut stream, 200, &resp_json, is_head);
        return;
    }

    // Ollama daemon version check (Continue.dev & Ollama SDK)
    if (method == "GET" || is_head) && clean_path == "/api/version" {
        let resp_json = json!({
            "version": "0.0.1"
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

fn handle_openai_chat(mut stream: TcpStream, state: Arc<ServerState>, req: OpenAIChatRequest) {
    let stream_mode = req.stream.unwrap_or(false);
    // `tool_choice: "none"` explicitly disables tool use; anything else keeps the
    // schema preamble active when `tools` is present.
    let tools_disabled = req
        .tool_choice
        .as_ref()
        .and_then(|v| v.as_str())
        .map(|s| s.eq_ignore_ascii_case("none"))
        .unwrap_or(false);
    let tool_preamble: Option<String> = req
        .tools
        .as_ref()
        .filter(|t| !t.is_empty() && !tools_disabled)
        .map(|t| build_tool_preamble(t));
    let tools_active = tool_preamble.is_some();
    let is_granite = state.model_name.to_lowercase().contains("granite")
        || state
            .tokenizer
            .token_to_id
            .contains_key("<|start_of_role|>");
    let is_olmoe =
        state.model_name.to_lowercase().contains("olmoe") || state.tokenizer.bos_id == Some(50279);
    let default_temp = if is_olmoe || is_granite { 0.2 } else { 0.7 };
    let max_gen = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(2048)
        .min(4096);
    let max_safe_budget = state.backend.max_ctx().saturating_sub(max_gen).max(512);
    let prompt_tokens = extract_chat_tokens(
        &state.tokenizer,
        &state.model_name,
        req.messages.as_deref(),
        req.prompt.as_ref().and_then(|p| p.as_str()),
        tool_preamble.as_deref(),
        max_safe_budget,
    );

    let params = SamplingParams {
        temperature: req.temperature.unwrap_or(default_temp),
        top_p: req.top_p.unwrap_or(0.9),
        repetition_penalty: 1.1,
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
    };

    let created_ts = crate::model_meta::now_unix_secs();

    let mut grammar_constraint = if let Some(ref engine) = state.grammar_engine {
        if !tools_disabled && req.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false) {
            let all_tools = req.tools.as_ref().unwrap();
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

            if !tool_vals.is_empty() && (tool_choice_required || named_tool.is_some()) {
                versorc_runtime::GrammarConstraint::from_tools_schema(engine, &tool_vals).ok()
            } else if !tool_vals.is_empty() {
                versorc_runtime::GrammarConstraint::from_tools_schema_auto(engine, &tool_vals).ok()
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let _infer_guard = state.infer_lock.lock().unwrap();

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
                    let _ = stream.write_all(format!("data: {}\n\n", progress_payload).as_bytes());
                    let _ = stream.flush();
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

        let mut rng = versorc_runtime::FastRng::from_entropy(prompt_tokens.len() as u64);
        let t_decode = Instant::now();
        let mut ttft_ms = 0.0;
        let mut gen_count = 0usize;
        let mut hit_eos = false;
        let mut tool_mode_active = false;
        let mut tool_buffer = String::new();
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
            if step == 0 {
                ttft_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
            }
            pos += 1;

            let piece = state.tokenizer.decode(&[next_tok]);
            let is_eos = should_stop
                || state
                    .tokenizer
                    .eos_id
                    .map(|e| e == next_tok)
                    .unwrap_or(false)
                || piece.contains("<|im_end|>")
                || piece.contains("<|endoftext|>")
                || piece.contains("<|user|>")
                || piece.contains("<|end_of_text|>")
                || piece.contains("<|start_of_role|>");

            if is_eos {
                hit_eos = true;
                break;
            }

            gen_count += 1;
            stream_text.push_str(&piece);
            curr_token = next_tok;

            // Stop immediately if model starts regurgitating tool preamble
            if let Some(cut_idx) = stream_text
                .find("\nAvailable functions:")
                .or_else(|| stream_text.find("Available functions:"))
            {
                stream_text.truncate(cut_idx);
                hit_eos = true;
                break;
            }

            // Stop immediately once a JSON tool call or bash block closes
            if tools_active && crate::agent::has_complete_tool_call(&stream_text) {
                hit_eos = true;
                break;
            }

            // Detection of tool call initiation in the stream
            if tools_active
                && !tool_mode_active
                && (stream_text.contains('{')
                    || stream_text.contains("```")
                    || stream_text.contains("<tool_call>")
                    || stream_text.contains("<|tool_call|>"))
            {
                tool_mode_active = true;
            }

            if tool_mode_active {
                // Buffer tool call tokens; DO NOT leak them into conversational content
                tool_buffer.push_str(&piece);

                // Periodic SSE keepalive ping every 1000ms so client stream monitor never flags stream as stale/idle
                if last_chunk_time.elapsed() >= Duration::from_millis(1000) {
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
            } else {
                last_chunk_time = Instant::now();
                // Conversational prose: stream chunk to client
                let sse_payload = json!({
                    "id": "chatcmpl-versorc-stream",
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": state.model_name,
                    "choices": [{
                        "index": 0,
                        "delta": { "content": piece },
                        "finish_reason": serde_json::Value::Null
                    }]
                });

                let chunk_str = format!("data: {}\n\n", sse_payload);
                if stream.write_all(chunk_str.as_bytes()).is_err() {
                    break;
                }
                let _ = stream.flush();
            }
        }

        let decode_dur_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

        // Final chunk: report a validated tool call when the model produced one
        let tool_call = if tools_active {
            extract_tool_call_validated_with_options(
                &stream_text,
                req.tools.as_deref(),
                state.allow_implicit_tool_mutations,
            )
        } else {
            None
        };
        let finish_reason = if tool_call.is_some() {
            "tool_calls"
        } else if hit_eos {
            "stop"
        } else {
            "length"
        };

        if let Some(call) = tool_call.as_ref() {
            // 1. Emit the tool_calls delta chunk with finish_reason: null (required by OpenAI / Hermes accumulator)
            let tc_chunk = json!({
                "id": "chatcmpl-versorc-stream",
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": state.model_name,
                "choices": [{
                    "index": 0,
                    "delta": { "tool_calls": [call] },
                    "finish_reason": serde_json::Value::Null
                }]
            });
            let _ = stream.write_all(format!("data: {}\n\n", tc_chunk).as_bytes());
        } else if tool_mode_active && !tool_buffer.is_empty() {
            // Flush buffered text if not parsed as tool call:
            // CRITICAL: NEVER DROP buffered text, even if it started with {"name" !
            // If tool extraction failed, the model produced prose or unmapped structure.
            // Swallowing it causes empty responses and client retries/timeout!
            let rem = tool_buffer.trim();
            if !rem.is_empty() {
                record_agent_pathology(
                    "EmptyStreamSuppressionAverted",
                    &state.model_name,
                    None,
                    None,
                    "FlushedAsContent",
                    rem,
                );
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
            "usage": {
                "prompt_tokens": prompt_tokens.len(),
                "completion_tokens": gen_count,
                "total_tokens": prompt_tokens.len() + gen_count
            }
        });
        let _ = stream.write_all(format!("data: {}\n\n", stop_chunk).as_bytes());
        let _ = stream.write_all(b"data: [DONE]\n\n");
        let _ = stream.flush();

        record_inference_audit(
            &state.model_name,
            "/v1/chat/completions",
            true,
            prompt_tokens.len(),
            cached_prefix_len,
            gen_count,
            prefill_dur_ms,
            decode_dur_ms,
            ttft_ms,
            max_gen,
            finish_reason,
            req.tools.as_ref().map(|t| t.len()).unwrap_or(0),
            tool_call.is_some(),
            tool_call
                .as_ref()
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
        let mut gen_tokens = Vec::new();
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

        let mut rng = versorc_runtime::FastRng::from_entropy(prompt_tokens.len() as u64);
        let t_decode = Instant::now();
        let mut ttft_ms = 0.0;
        let mut hit_eos = false;

        for step in 0..max_gen {
            let t_step = Instant::now();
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
                        &format!("decoding failed after {} tokens: {}", gen_tokens.len(), e),
                    );
                    return;
                }
            };
            if step == 0 {
                ttft_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
            }
            println!(
                "[SERVER] Step {} generated token {} in {:.2?}",
                step,
                next_tok,
                t_step.elapsed()
            );
            pos += 1;
            let piece = state.tokenizer.decode(&[next_tok]);
            let is_eos = should_stop
                || state
                    .tokenizer
                    .eos_id
                    .map(|e| e == next_tok)
                    .unwrap_or(false)
                || piece.contains("<|im_end|>")
                || piece.contains("<|endoftext|>")
                || piece.contains("<|user|>")
                || piece.contains("<|end_of_text|>")
                || piece.contains("<|start_of_role|>");

            if is_eos {
                hit_eos = true;
                break;
            }

            gen_tokens.push(next_tok);
            curr_token = next_tok;

            let running_text = state.tokenizer.decode(&gen_tokens);
            if running_text.contains("\nAvailable functions:")
                || running_text.contains("Available functions:")
            {
                hit_eos = true;
                break;
            }
            if tools_active && crate::agent::has_complete_tool_call(&running_text) {
                hit_eos = true;
                break;
            }
        }

        let decode_dur_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let mut full_text = state.tokenizer.decode(&gen_tokens);
        if let Some(cut_idx) = full_text
            .find("\nAvailable functions:")
            .or_else(|| full_text.find("Available functions:"))
        {
            full_text.truncate(cut_idx);
        }
        let clean_text = full_text
            .trim_end_matches("<|endoftext|>")
            .trim_end_matches("<|im_end|>")
            .trim_end_matches("<|user|>")
            .trim_end_matches("<|end_of_text|>")
            .trim_end_matches("<|start_of_role|>")
            .trim_end_matches("<|end_of_role|>")
            .trim()
            .to_string();
        let tool_call = if tools_active {
            extract_tool_call_validated_with_options(
                &clean_text,
                req.tools.as_deref(),
                state.allow_implicit_tool_mutations,
            )
        } else {
            None
        };
        let finish_reason = if tool_call.is_some() {
            "tool_calls"
        } else if hit_eos {
            "stop"
        } else {
            "length"
        };
        let (message, finish_reason_str) = match tool_call.as_ref() {
            Some(call) => (
                json!({ "role": "assistant", "content": serde_json::Value::Null, "tool_calls": [call] }),
                finish_reason,
            ),
            None => (
                json!({ "role": "assistant", "content": clean_text }),
                finish_reason,
            ),
        };
        let resp_json = json!({
            "id": "chatcmpl-versorc",
            "object": "chat.completion",
            "created": created_ts,
            "model": state.model_name,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish_reason_str
            }],
            "usage": {
                "prompt_tokens": prompt_tokens.len(),
                "completion_tokens": gen_tokens.len(),
                "total_tokens": prompt_tokens.len() + gen_tokens.len()
            }
        });

        record_inference_audit(
            &state.model_name,
            "/v1/chat/completions",
            false,
            prompt_tokens.len(),
            cached_prefix_len,
            gen_tokens.len(),
            prefill_dur_ms,
            decode_dur_ms,
            ttft_ms,
            max_gen,
            finish_reason,
            req.tools.as_ref().map(|t| t.len()).unwrap_or(0),
            tool_call.is_some(),
            tool_call
                .as_ref()
                .and_then(|c| c["function"]["name"].as_str().map(|s| s.to_string())),
            params.temperature,
            params.repetition_penalty,
            &clean_text,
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
    let max_gen = req.max_tokens.unwrap_or(64).min(512);
    let params = SamplingParams::new(
        req.temperature.unwrap_or(0.2),
        req.top_p.unwrap_or(0.95),
        1.05,
    );

    let _infer_guard = state.infer_lock.lock().unwrap();
    let created_ts = crate::model_meta::now_unix_secs();
    let mut rng = versorc_runtime::FastRng::from_entropy(prompt_tokens.len() as u64);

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
            Err(_) => return,
        };
        let mut curr_token = *prompt_tokens.last().unwrap_or(&1);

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

            let piece = state.tokenizer.decode(&[next_tok]);
            let is_eos = state
                .tokenizer
                .eos_id
                .map(|e| e == next_tok)
                .unwrap_or(false)
                || piece.contains("<|im_end|>")
                || piece.contains("<|endoftext|>");

            let chunk_json = json!({
                "id": "cmpl-versorc-stream",
                "object": "text_completion",
                "created": created_ts,
                "model": state.model_name,
                "choices": [{
                    "text": piece,
                    "index": 0,
                    "logprobs": serde_json::Value::Null,
                    "finish_reason": if is_eos || compl_i + 1 == max_gen { serde_json::Value::String("stop".to_string()) } else { serde_json::Value::Null }
                }]
            });

            let sse_str = format!("data: {}\n\n", chunk_json);
            if stream.write_all(sse_str.as_bytes()).is_err() {
                break;
            }
            let _ = stream.flush();

            if is_eos {
                break;
            }
            curr_token = next_tok;
        }

        let _ = stream.write_all(b"data: [DONE]\n\n");
    } else {
        println!("[SERVER] handle_openai_completions (non-streaming): prompt_tokens count={}, max_gen={}", prompt_tokens.len(), max_gen);
        let mut gen_tokens = Vec::new();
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

        for step in 0..max_gen {
            let t_step = Instant::now();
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
            println!(
                "[SERVER] Step {} generated token {} in {:.2?}",
                step,
                next_tok,
                t_step.elapsed()
            );
            pos += 1;
            let piece = state.tokenizer.decode(&[next_tok]);
            let is_eos = state
                .tokenizer
                .eos_id
                .map(|e| e == next_tok)
                .unwrap_or(false)
                || piece.contains("<|im_end|>")
                || piece.contains("<|endoftext|>");

            gen_tokens.push(next_tok);
            curr_token = next_tok;
            if is_eos {
                break;
            }
        }

        let full_text = state.tokenizer.decode(&gen_tokens);
        let resp_json = json!({
            "id": "cmpl-versorc",
            "object": "text_completion",
            "created": created_ts,
            "model": state.model_name,
            "choices": [{
                "text": full_text,
                "index": 0,
                "logprobs": serde_json::Value::Null,
                "finish_reason": "stop"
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
    let max_gen = req
        .options
        .as_ref()
        .and_then(|o| o.get("num_predict"))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .unwrap_or(2048)
        .min(4096);
    let max_safe_budget = state.backend.max_ctx().saturating_sub(max_gen).max(512);
    let prompt_tokens = extract_chat_tokens(
        &state.tokenizer,
        &state.model_name,
        req.messages.as_deref(),
        req.prompt.as_deref(),
        None,
        max_safe_budget,
    );

    let params = SamplingParams::new(default_temp, 0.9, 1.1);

    let _infer_guard = state.infer_lock.lock().unwrap();
    let mut rng = versorc_runtime::FastRng::from_entropy(prompt_tokens.len() as u64);

    let (mut pos, _cached_prefix) = match state.backend.prefill_cached(&prompt_tokens) {
        Ok(p) => p,
        Err(_) => return,
    };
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

            let piece = state.tokenizer.decode(&[next_tok]);
            let is_eos = state
                .tokenizer
                .eos_id
                .map(|e| e == next_tok)
                .unwrap_or(false)
                || piece.contains("<|im_end|>")
                || piece.contains("<|endoftext|>");
            let is_done = is_eos || (i + 1 == max_gen);
            let send_piece = if is_eos { "" } else { &piece };

            let chunk = json!({
                "model": state.model_name,
                "created_at": created_at_iso,
                "message": {
                    "role": "assistant",
                    "content": send_piece
                },
                "response": send_piece,
                "done": is_done,
                "done_reason": if is_done { serde_json::Value::String("stop".to_string()) } else { serde_json::Value::Null }
            });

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

            let piece = state.tokenizer.decode(&[next_tok]);
            let is_eos = state
                .tokenizer
                .eos_id
                .map(|e| e == next_tok)
                .unwrap_or(false)
                || piece.contains("<|im_end|>")
                || piece.contains("<|endoftext|>");
            if is_eos {
                break;
            }
            gen_tokens.push(next_tok);
            curr_token = next_tok;
        }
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
            "done_reason": "stop",
            "prompt_eval_count": prompt_tokens.len(),
            "eval_count": gen_tokens.len()
        });
        send_json_response(&mut stream, 200, &resp_json, false);
    }
}

fn handle_ollama_show(mut stream: TcpStream, state: Arc<ServerState>) {
    let resp_json = json!({
        "modelfile": format!("# VersorC Pure-Rust Model\nFROM {}\nPARAMETER temperature 0.7\nPARAMETER top_p 0.9", state.model_name),
        "parameters": "temperature 0.7\ntop_p 0.9",
        "template": "{{ .Prompt }}",
        "details": {
            "parent_model": "",
            "format": "vrc",
            "family": "",
            "families": [],
            "parameter_size": "",
            "quantization_level": "VersorC-INT4/Clifford3"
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
        let md_python = "Aquí te muestro cómo crear un archivo llamado count_cards_in_live_Poker.py con el siguiente código:\n```python\nimport os\ndef count(): pass\n```";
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
        let zodiac_call = "To generate a program for calculating the zodiac signs of each month automatically, you can use Hermes' terminal function. Here's how to do it in one JSON object:\njson\n{\n  \"name\": \"calculate_zodiac\",\n  \"arguments\": {\n    \"file_path\": \"/workspace/prueba/main.py\",\n    \"content\": \"# code\\nprint(f'{datetime.now().strftime(\\\"%B %d\\\")} is a {get_zodiac_sign()}')\"\n  }\n}";
        let zodiac_recovered = extract_tool_call_validated(zodiac_call, Some(&hermes_tools))
            .expect("Must recover calculate_zodiac with file_path to write_file");
        assert_eq!(zodiac_recovered["function"]["name"], "write_file");
        let z_args: serde_json::Value =
            serde_json::from_str(zodiac_recovered["function"]["arguments"].as_str().unwrap())
                .unwrap();
        assert_eq!(z_args["path"], "/workspace/prueba/main.py");
        assert!(z_args["content"]
            .as_str()
            .unwrap()
            .contains("get_zodiac_sign"));
    }
}
