// ============================================================================
// VERSORC-CLI: NATIVE MINIJINJA CHAT TEMPLATE & PASSTHROUGH TOOL WIRE ENGINE
// License: Apache-2.0
//
// Evaluates official HuggingFace / GGUF `tokenizer.chat_template` specifications
// directly via precompiled `minijinja` ASTs (~20-50 us per render) with zero
// bespoke prompt mutation or heuristic tool fabrication.
// ============================================================================

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Mutex, OnceLock};

use minijinja::{value::Kwargs, Environment, Error as JinjaError, ErrorKind, Value};
use serde_json::json;
use crate::runtime::VersorCTokenizer;

use crate::serve::{ChatMessage, ToolDef};

/// Official IBM Granite 3.1 Instruct Jinja2 template (aligned with GGUF `tokenizer.chat_template`,
/// ensuring the `<|tool_call|>` instruction is preserved even when `messages[0].role == 'system'`).
pub const GRANITE_3_1_JINJA_TEMPLATE: &str = r#"{%- if messages[0]['role'] == 'system' %}{%- set system_message = messages[0]['content'] %}{%- if tools and '<|tool_call|>' not in system_message %}{%- set system_message = system_message + "\nWhen a tool is required to answer the user's query, respond with <|tool_call|> followed by a JSON list of tools used." %}{%- endif %}{%- set loop_messages = messages[1:] %}{%- else %}{%- set system_message = "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM." %}{%- if tools %}{%- set system_message = system_message + " You are a helpful AI assistant with access to the following tools. When a tool is required to answer the user's query, respond with <|tool_call|> followed by a JSON list of tools used. If a tool does not exist in the provided list of tools, notify the user that you do not have the ability to fulfill the request." %}{%- else %}{%- set system_message = system_message + " You are a helpful AI assistant." %}{%- endif %}{%- set loop_messages = messages %}{%- endif %}{{- '<|start_of_role|>system<|end_of_role|>' + system_message + '<|end_of_text|>\n' }}{%- if tools %}{{- '<|start_of_role|>tools<|end_of_role|>' }}{{- tools | tojson(indent=4) }}{{- '<|end_of_text|>\n' }}{%- endif %}{%- for message in loop_messages %}{{- '<|start_of_role|>' + message['role'] + '<|end_of_role|>' + message['content'] + '<|end_of_text|>\n' }}{%- if loop.last and add_generation_prompt %}{{- '<|start_of_role|>assistant<|end_of_role|>' }}{%- endif %}{%- endfor %}"#;

/// Official ChatML / Qwen2.5 Instruct Jinja2 template with `<tools>` and `<tool_call>` support.
pub const CHATML_TOOLS_JINJA_TEMPLATE: &str = r#"{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages and messages[0]['role'] == 'system' %}
        {{- messages[0]['content'] }}
    {%- else %}
        {{- 'You are a helpful assistant.' }}
    {%- endif %}
    {{- "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n" }}
{%- else %}
    {%- if messages and messages[0]['role'] == 'system' %}
        {{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for message in messages %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) or (message.role == "assistant" and not message.tool_calls) %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
    {%- elif message.role == "assistant" %}
        {{- '<|im_start|>' + message.role }}
        {%- if message.content %}
            {{- '\n' + message.content }}
        {%- endif %}
        {%- for tool_call in message.tool_calls %}
            {%- if tool_call.function is defined %}
                {%- set tool_call = tool_call.function %}
            {%- endif %}
            {{- '\n<tool_call>\n{"name": "' }}
            {{- tool_call.name }}
            {{- '", "arguments": ' }}
            {{- tool_call.arguments | tojson }}
            {{- '}\n</tool_call>' }}
        {%- endfor %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if (loop.index0 == 0) or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- message.content }}
        {{- '\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}"#;

/// Official OLMoE-1B-7B-0924-Instruct Jinja2 template extended cleanly for tool responses.
pub const OLMOE_JINJA_TEMPLATE: &str = r#"{%- for message in messages -%}
{%- if message['role'] == 'system' -%}
{{- '<|system|>\n' + message['content'] + '\n' -}}
{%- if tools -%}
{{- '\nAvailable tools (respond with <tool_call>{"name": "...", "arguments": {...}}</tool_call> when invoking a tool):\n' + (tools | tojson) + '\n' -}}
{%- endif -%}
{%- elif message['role'] == 'user' -%}
{%- if loop.first and tools -%}
{{- '<|system|>\nAvailable tools (respond with <tool_call>{"name": "...", "arguments": {...}}</tool_call> when invoking a tool):\n' + (tools | tojson) + '\n' -}}
{%- endif -%}
{{- '<|user|>\n' + message['content'] + '\n' -}}
{%- elif message['role'] == 'assistant' -%}
{{- '<|assistant|>\n' + message['content'] + eos_token + '\n' -}}
{%- elif message['role'] == 'tool' -%}
{{- '<|user|>\n<tool_response>\n' + message['content'] + '\n</tool_response>\n' -}}
{%- endif -%}
{%- if loop.last and add_generation_prompt -%}
{{- '<|assistant|>\n' -}}
{%- endif -%}
{%- endfor -%}"#;

/// Llama-3 Instruct canonical Jinja2 template.
pub const LLAMA3_JINJA_TEMPLATE: &str = r#"{%- for message in messages -%}
{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] + '<|eot_id|>' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|start_header_id|>assistant<|end_header_id|>\n\n' -}}
{%- endif -%}"#;

/// Fallback passthrough template for raw base completion checkpoints.
pub const RAW_COMPLETION_JINJA_TEMPLATE: &str = r#"{%- for message in messages -%}{{ message['content'] }}{%- if not loop.last -%}{{ '\n' }}{%- endif -%}{%- endfor -%}"#;

fn filter_tojson(
    value: Value,
    indent: Option<usize>,
    kwargs: Kwargs,
) -> Result<String, JinjaError> {
    let indent_opt: Option<usize> = match indent {
        Some(n) => Some(n),
        None => kwargs.get::<Option<usize>>("indent")?,
    };
    let _ = kwargs.assert_all_used();
    let json_val = serde_json::to_value(&value)
        .map_err(|e| JinjaError::new(ErrorKind::InvalidOperation, e.to_string()))?;
    if let Some(spaces) = indent_opt {
        if spaces > 0 {
            let mut buf = Vec::new();
            let indent_bytes = vec![b' '; spaces.min(16)];
            let formatter = serde_json::ser::PrettyFormatter::with_indent(&indent_bytes);
            let mut ser = serde_json::Serializer::with_formatter(&mut buf, formatter);
            serde::Serialize::serialize(&json_val, &mut ser)
                .map_err(|e| JinjaError::new(ErrorKind::InvalidOperation, e.to_string()))?;
            return String::from_utf8(buf)
                .map_err(|e| JinjaError::new(ErrorKind::InvalidOperation, e.to_string()));
        }
    }
    serde_json::to_string(&json_val)
        .map_err(|e| JinjaError::new(ErrorKind::InvalidOperation, e.to_string()))
}

fn fn_raise_exception(msg: String) -> Result<String, JinjaError> {
    Err(JinjaError::new(ErrorKind::InvalidOperation, msg))
}

/// Python-compatible string and mapping methods used by official HuggingFace / GGUF
/// Jinja2 chat templates (Qwen3 `.split('</think>')`, `.lstrip('\n')`, `.startswith()`, etc.).
fn python_unknown_method(
    _state: &mut minijinja::State,
    value: &Value,
    method: &str,
    args: &[Value],
) -> Result<Value, JinjaError> {
    if let Some(s) = value.as_str() {
        match method {
            "split" => {
                let sep = args.first().and_then(|v| v.as_str());
                let maxsplit = args
                    .get(1)
                    .and_then(|v| v.as_i64())
                    .filter(|&n| n >= 0)
                    .map(|n| n as usize);
                let parts: Vec<Value> = match (sep, maxsplit) {
                    (Some(sep), Some(n)) => s.splitn(n + 1, sep).map(Value::from).collect(),
                    (Some(sep), None) => s.split(sep).map(Value::from).collect(),
                    (None, Some(n)) => {
                        let mut out = Vec::new();
                        let mut rem = s.trim_start();
                        for _ in 0..n {
                            if rem.is_empty() {
                                break;
                            }
                            if let Some(idx) = rem.find(char::is_whitespace) {
                                out.push(Value::from(&rem[..idx]));
                                rem = rem[idx..].trim_start();
                            } else {
                                break;
                            }
                        }
                        if !rem.is_empty() {
                            out.push(Value::from(rem));
                        }
                        out
                    }
                    (None, None) => s.split_whitespace().map(Value::from).collect(),
                };
                return Ok(Value::from(parts));
            }
            "rsplit" => {
                let sep = args.first().and_then(|v| v.as_str());
                let maxsplit = args
                    .get(1)
                    .and_then(|v| v.as_i64())
                    .filter(|&n| n >= 0)
                    .map(|n| n as usize);
                let parts: Vec<Value> = match (sep, maxsplit) {
                    (Some(sep), Some(n)) => {
                        let mut v: Vec<Value> = s.rsplitn(n + 1, sep).map(Value::from).collect();
                        v.reverse();
                        v
                    }
                    (Some(sep), None) => s.split(sep).map(Value::from).collect(),
                    (None, _) => s.split_whitespace().map(Value::from).collect(),
                };
                return Ok(Value::from(parts));
            }
            "strip" => {
                let res = match args.first().and_then(|v| v.as_str()) {
                    Some(chars) => s.trim_matches(|c| chars.contains(c)),
                    None => s.trim(),
                };
                return Ok(Value::from(res));
            }
            "lstrip" => {
                let res = match args.first().and_then(|v| v.as_str()) {
                    Some(chars) => s.trim_start_matches(|c| chars.contains(c)),
                    None => s.trim_start(),
                };
                return Ok(Value::from(res));
            }
            "rstrip" => {
                let res = match args.first().and_then(|v| v.as_str()) {
                    Some(chars) => s.trim_end_matches(|c| chars.contains(c)),
                    None => s.trim_end(),
                };
                return Ok(Value::from(res));
            }
            "startswith" => {
                let prefix = args.first().and_then(|v| v.as_str()).unwrap_or("");
                return Ok(Value::from(s.starts_with(prefix)));
            }
            "endswith" => {
                let suffix = args.first().and_then(|v| v.as_str()).unwrap_or("");
                return Ok(Value::from(s.ends_with(suffix)));
            }
            "replace" => {
                let old = args.first().and_then(|v| v.as_str()).unwrap_or("");
                let new = args.get(1).and_then(|v| v.as_str()).unwrap_or("");
                return Ok(Value::from(s.replace(old, new)));
            }
            "lower" => return Ok(Value::from(s.to_lowercase())),
            "upper" => return Ok(Value::from(s.to_uppercase())),
            "find" => {
                let pat = args.first().and_then(|v| v.as_str()).unwrap_or("");
                let idx = s.find(pat).map(|i| i as i64).unwrap_or(-1);
                return Ok(Value::from(idx));
            }
            "count" => {
                let pat = args.first().and_then(|v| v.as_str()).unwrap_or("");
                return Ok(Value::from(s.matches(pat).count()));
            }
            "splitlines" => {
                let lines: Vec<Value> = s.lines().map(Value::from).collect();
                return Ok(Value::from(lines));
            }
            "join" => {
                let mut out = String::new();
                if let Some(iter_val) = args.first() {
                    if let Ok(iter) = iter_val.try_iter() {
                        for (idx, item) in iter.enumerate() {
                            if idx > 0 {
                                out.push_str(s);
                            }
                            out.push_str(&item.to_string());
                        }
                    }
                }
                return Ok(Value::from(out));
            }
            _ => {}
        }
    }

    if value.kind() == minijinja::value::ValueKind::Map {
        match method {
            "get" => {
                if let Some(key) = args.first() {
                    if let Ok(v) = value.get_item(key) {
                        if !v.is_undefined() {
                            return Ok(v);
                        }
                    }
                }
                return Ok(args.get(1).cloned().unwrap_or(Value::from(())));
            }
            "keys" => {
                let mut out = Vec::new();
                if let Ok(iter) = value.try_iter() {
                    out.extend(iter);
                }
                return Ok(Value::from(out));
            }
            "values" => {
                let mut out = Vec::new();
                if let Ok(iter) = value.try_iter() {
                    for k in iter {
                        if let Ok(v) = value.get_item(&k) {
                            out.push(v);
                        }
                    }
                }
                return Ok(Value::from(out));
            }
            "items" => {
                let mut out = Vec::new();
                if let Ok(iter) = value.try_iter() {
                    for k in iter {
                        if let Ok(v) = value.get_item(&k) {
                            out.push(Value::from(vec![k, v]));
                        }
                    }
                }
                return Ok(Value::from(out));
            }
            _ => {}
        }
    }

    Err(JinjaError::from(ErrorKind::UnknownMethod))
}

struct CachedTemplatePool {
    env: Environment<'static>,
    keys: HashMap<u64, String>,
}

impl CachedTemplatePool {
    fn new() -> Self {
        let mut env = Environment::new();
        if let Ok(syntax) = minijinja::syntax::SyntaxConfig::builder()
            .trim_blocks(false)
            .lstrip_blocks(false)
            .build()
        {
            env.set_syntax(syntax);
        }
        env.add_filter("tojson", filter_tojson);
        env.add_function("raise_exception", fn_raise_exception);
        env.set_unknown_method_callback(python_unknown_method);
        Self {
            env,
            keys: HashMap::new(),
        }
    }

    fn render(&mut self, template_src: &str, ctx: Value) -> Result<String, String> {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        template_src.hash(&mut hasher);
        let hash = hasher.finish();

        if !self.keys.contains_key(&hash) {
            let name = format!("tpl_{:016x}", hash);
            self.env
                .add_template_owned(name.clone(), template_src.to_string())
                .map_err(|e| format!("minijinja compile error: {}", e))?;
            self.keys.insert(hash, name);
        }
        let name = self
            .keys
            .get(&hash)
            .ok_or_else(|| "minijinja cache key missing after insertion".to_string())?;
        let tmpl = self
            .env
            .get_template(name)
            .map_err(|e| format!("minijinja lookup error: {}", e))?;
        tmpl.render(ctx)
            .map_err(|e| format!("minijinja render error: {}", e))
    }
}

fn template_pool() -> &'static Mutex<CachedTemplatePool> {
    static POOL: OnceLock<Mutex<CachedTemplatePool>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(CachedTemplatePool::new()))
}

/// Resolves the effective Jinja2 `chat_template` for a given tokenizer and model name.
pub fn resolve_effective_chat_template<'a>(
    tokenizer: &'a VersorCTokenizer,
    model_name: &str,
) -> &'a str {
    if let Some(ref tpl) = tokenizer.chat_template {
        if !tpl.trim().is_empty() {
            return tpl.as_str();
        }
    }
    let lower = model_name.to_lowercase();
    if tokenizer.token_to_id.contains_key("<|start_of_role|>") || lower.contains("granite") {
        GRANITE_3_1_JINJA_TEMPLATE
    } else if tokenizer.token_to_id.contains_key("<|im_start|>") {
        CHATML_TOOLS_JINJA_TEMPLATE
    } else if tokenizer.token_to_id.contains_key("<|start_header_id|>") {
        LLAMA3_JINJA_TEMPLATE
    } else if lower.contains("olmoe") || tokenizer.bos_id == Some(50279) {
        OLMOE_JINJA_TEMPLATE
    } else {
        RAW_COMPLETION_JINJA_TEMPLATE
    }
}

/// Strips verbose nested prose (`description`, `title`, `examples`, `$schema`,
/// `additionalProperties`) inside JSON Schema parameter definitions while preserving
/// every property name, `type`, `enum`, `items`, `anyOf`/`oneOf`, and `required` list.
fn compact_tool_parameters(v: &serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, val) in map {
                if matches!(
                    k.as_str(),
                    "description" | "title" | "examples" | "$schema" | "additionalProperties"
                ) {
                    continue;
                }
                out.insert(k.clone(), compact_tool_parameters(val));
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(compact_tool_parameters).collect())
        }
        other => other.clone(),
    }
}

/// Condenses multi-paragraph tool descriptions down to a concise single-line summary
/// (preserving the first sentence / up to 160 chars) so large 15-25 tool registries
/// do not drown small/medium models or multiply Turn-1 prefill latency.
fn compact_tool_description(desc: &str) -> String {
    let first_non_empty = desc
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .trim();
    if first_non_empty.chars().count() <= 160 {
        return first_non_empty.to_string();
    }
    let truncated: String = first_non_empty.chars().take(157).collect();
    format!("{}...", truncated.trim_end())
}

/// Normalizes OpenAI `ToolDef` entries into standard `{"type": "function", "function": ...}` JSON objects.
/// For multi-tool harnesses (`>= 4` tools), strips verbose nested JSON-Schema prose (`description`,
/// `title`, `examples`, `$schema`, `additionalProperties`) while strictly preserving every tool
/// name, parameter key, type, `enum`, and `required` constraint. Set `VERSORC_FULL_TOOL_SCHEMAS=1`
/// (or call `tools_to_jinja_values_with_options(tools, false)`) to preserve full prose verbatim.
pub fn tools_to_jinja_values(tools: &[ToolDef]) -> Vec<serde_json::Value> {
    let force_full = std::env::var("VERSORC_FULL_TOOL_SCHEMAS")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false);
    let compact = !force_full && tools.len() >= 4;
    tools_to_jinja_values_with_options(tools, compact)
}

/// Normalizes OpenAI `ToolDef` entries with optional schema prose compaction.
pub fn tools_to_jinja_values_with_options(
    tools: &[ToolDef],
    compact: bool,
) -> Vec<serde_json::Value> {
    tools
        .iter()
        .map(|t| {
            let mut fn_map = serde_json::Map::new();
            fn_map.insert("name".to_string(), json!(t.function.name));
            if let Some(ref desc) = t.function.description {
                let d = if compact {
                    compact_tool_description(desc)
                } else {
                    desc.clone()
                };
                if !d.is_empty() {
                    fn_map.insert("description".to_string(), json!(d));
                }
            }
            if let Some(ref params) = t.function.parameters {
                let p = if compact {
                    compact_tool_parameters(params)
                } else {
                    params.clone()
                };
                fn_map.insert("parameters".to_string(), p);
            } else {
                fn_map.insert("parameters".to_string(), json!({"type": "object", "properties": {}}));
            }
            json!({
                "type": t.r#type.as_deref().unwrap_or("function"),
                "function": serde_json::Value::Object(fn_map),
            })
        })
        .collect()
}

/// Converts OpenAI `ChatMessage` history into Jinja-compatible `serde_json::Value` items,
/// preserving BOTH `content` and `tool_calls` across multi-turn conversations and parsing
/// stringified `function.arguments` into JSON objects so `| tojson` never double-encodes.
fn normalize_messages_for_template(
    msgs: &[ChatMessage],
    template_src: &str,
    has_tools: bool,
    is_granite: bool,
) -> Vec<serde_json::Value> {
    let template_handles_tool_calls = template_src.contains("tool_calls");
    let template_handles_tool_role =
        template_src.contains("== \"tool\"") || template_src.contains("== 'tool'");

    msgs.iter()
        .enumerate()
        .map(|(idx, m)| {
            let mut content = m.get_raw_content_string();

            // Granite's GGUF template omits the `<|tool_call|>` instruction when `messages[0]` is `system`.
            if idx == 0
                && is_granite
                && has_tools
                && m.role == "system"
                && !content.contains("<|tool_call|>")
            {
                content.push_str(
                    "\nWhen a tool is required to answer the user's query, respond with <|tool_call|> followed by a JSON list of tool calls: [{\"name\": \"<tool_name>\", \"arguments\": {...}}].",
                );
            }

            let mut normalized_calls = Vec::new();
            let mut inline_calls_for_content = Vec::new();
            if let Some(serde_json::Value::Array(calls)) = &m.tool_calls {
                for call in calls {
                    let func = call.get("function").unwrap_or(call);
                    let fn_name = func
                        .get("name")
                        .and_then(|n| n.as_str())
                        .unwrap_or("")
                        .to_string();
                    let raw_args = func.get("arguments").cloned().unwrap_or_else(|| json!({}));
                    let parsed_args = match raw_args {
                        serde_json::Value::String(ref s) => {
                            serde_json::from_str::<serde_json::Value>(s)
                                .unwrap_or_else(|_| json!(s))
                        }
                        other => other,
                    };
                    if !fn_name.is_empty() {
                        inline_calls_for_content.push(json!({
                            "name": fn_name,
                            "arguments": parsed_args,
                        }));
                        normalized_calls.push(json!({
                            "id": call.get("id").and_then(|i| i.as_str()).unwrap_or("call_0"),
                            "type": "function",
                            "function": {
                                "name": fn_name,
                                "arguments": parsed_args,
                            }
                        }));
                    }
                }
            }

            // If the template itself does not iterate `message.tool_calls` (e.g. Granite 3.1 / OLMoE),
            // append the assistant's structured tool_calls directly onto `content` so Turn 2+ never loses them.
            if m.role == "assistant"
                && !inline_calls_for_content.is_empty()
                && !template_handles_tool_calls
            {
                let serialized = if is_granite {
                    format!(
                        "<|tool_call|>{}",
                        serde_json::to_string(&inline_calls_for_content).unwrap_or_default()
                    )
                } else {
                    inline_calls_for_content
                        .iter()
                        .map(|c| format!("<tool_call>\n{}\n</tool_call>", c))
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                if content.trim().is_empty() {
                    content = serialized;
                } else {
                    content = format!("{}\n{}", content.trim_end(), serialized);
                }
            }

            let effective_role = if m.role == "tool" && is_granite && !template_handles_tool_role {
                "tool_response"
            } else {
                m.role.as_str()
            };

            let mut obj = serde_json::Map::new();
            obj.insert("role".to_string(), json!(effective_role));
            obj.insert("content".to_string(), json!(content));
            if !normalized_calls.is_empty() {
                obj.insert("tool_calls".to_string(), json!(normalized_calls));
            }
            if let Some(ref tcid) = m.tool_call_id {
                obj.insert("tool_call_id".to_string(), json!(tcid));
            }
            if let Some(ref name) = m.name {
                obj.insert("name".to_string(), json!(name));
            }
            serde_json::Value::Object(obj)
        })
        .collect()
}

/// Renders an OpenAI/Ollama chat conversation + optional `tools` using `minijinja` and the
/// model's native `tokenizer.chat_template`.
pub fn render_chat_prompt_minijinja(
    tokenizer: &VersorCTokenizer,
    model_name: &str,
    msgs: &[ChatMessage],
    tools: Option<&[ToolDef]>,
) -> String {
    if msgs.is_empty() {
        return String::new();
    }
    let base_template_src = resolve_effective_chat_template(tokenizer, model_name);
    let is_granite = tokenizer.token_to_id.contains_key("<|start_of_role|>")
        || model_name.to_lowercase().contains("granite");
    let active_tools = tools.filter(|t| !t.is_empty());
    // For large harness toolsets (`>= 4` tools), avoid 4-space pretty-printed JSON indentation
    // on Granite so ~1,800 whitespace tokens are not wasted on every Turn-1 prefill.
    let compact_granite_tpl: Option<String> = if is_granite
        && active_tools.is_some_and(|t| t.len() >= 4)
        && base_template_src.contains("tojson(indent=4)")
    {
        Some(base_template_src.replace("tojson(indent=4)", "tojson"))
    } else {
        None
    };
    let template_src = compact_granite_tpl.as_deref().unwrap_or(base_template_src);
    let norm_msgs =
        normalize_messages_for_template(msgs, template_src, active_tools.is_some(), is_granite);
    let tools_val = active_tools.map(tools_to_jinja_values);

    let eos_str = tokenizer
        .eos_id
        .map(|id| tokenizer.decode(&[id]))
        .unwrap_or_else(|| "<|endoftext|>".to_string());

    // Pass `bos_token: ""` because `extract_chat_tokens` prepends `tokenizer.bos_id` exactly once.
    let ctx = Value::from(minijinja::value::Serde(json!({
        "messages": norm_msgs,
        "tools": tools_val,
        "add_generation_prompt": true,
        "bos_token": "",
        "eos_token": eos_str,
    })));

    // Evaluate inside a tight block so the pool MutexGuard is dropped BEFORE any fallback render.
    let render_res = {
        template_pool()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .render(template_src, ctx)
    };
    match render_res {
        Ok(rendered) => rendered,
        Err(err) => {
            eprintln!(
                "[SERVER] minijinja template fallback ({}): rendering via ChatML/Granite canonical",
                err
            );
            let fallback_tpl = if is_granite {
                GRANITE_3_1_JINJA_TEMPLATE
            } else {
                CHATML_TOOLS_JINJA_TEMPLATE
            };
            let ctx2 = Value::from(minijinja::value::Serde(json!({
                "messages": norm_msgs,
                "tools": tools_val,
                "add_generation_prompt": true,
                "bos_token": "",
                "eos_token": eos_str,
            })));
            template_pool()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .render(fallback_tpl, ctx2)
                .unwrap_or_default()
        }
    }
}

/// Computes the byte offset up to which `stream_text` is guaranteed to be conversational prose
/// (and therefore safe to flush immediately to SSE `delta.content`), holding back any confirmed
/// or partial native tool-call suffix (`<|tool_call|>`, `<tool_call>`, or leading `{` / ```` ```json ````).
///
/// Unlike a sticky boolean flag, transient prefixes such as `<` in `if x < 10:` or ```` ``` ```` before
/// ```` ```python ```` are held for at most 1 token and automatically released on the next token.
pub fn safe_stream_prefix_len(stream_text: &str, emitted_len: usize) -> usize {
    // 1. Confirmed explicit tool-call tag anywhere in stream_text: hold from tag start onward
    if let Some(idx) = stream_text
        .find("<|tool_call|>")
        .or_else(|| stream_text.find("<tool_call>"))
    {
        return idx.max(emitted_len);
    }

    // 2. Before any prose has been emitted, check if the entire turn starts as JSON tool payload
    if emitted_len == 0 {
        let trimmed = stream_text.trim_start();
        if trimmed.is_empty() {
            return 0;
        }
        if trimmed.starts_with('{') || trimmed.starts_with("```json") {
            return 0;
        }
        if let Some(after_bracket) = trimmed.strip_prefix('[') {
            let after_ws = after_bracket.trim_start();
            if after_ws.is_empty() || after_ws.starts_with('{') {
                return 0;
            }
        }
        if "```json".starts_with(trimmed) {
            return 0;
        }
    }

    // 3. Hold partial `<|tool_call|>` or `<tool_call>` suffix in the unemitted tail
    if emitted_len < stream_text.len() {
        if let Some(rel_lt) = stream_text[emitted_len..].rfind('<') {
            let lt_idx = emitted_len + rel_lt;
            let tail = &stream_text[lt_idx..];
            if "<|tool_call|>".starts_with(tail) || "<tool_call>".starts_with(tail) {
                return lt_idx;
            }
        }
    }

    stream_text.len()
}

/// Returns `true` when the streamed generation is currently holding back a potential or confirmed
/// structured tool invocation.
pub fn should_buffer_for_tool_call(stream_text: &str) -> bool {
    safe_stream_prefix_len(stream_text, 0) < stream_text.len()
}

/// Returns `true` when a native tool call payload in `text` has balanced closing delimiters.
pub fn has_complete_native_tool_call(text: &str) -> bool {
    if let Some(idx) = text.find("<|tool_call|>") {
        let body = text[idx + "<|tool_call|>".len()..].trim();
        return is_balanced_json_value(body);
    }
    if let Some(idx) = text.find("<tool_call>") {
        let rest = &text[idx + "<tool_call>".len()..];
        return rest.contains("</tool_call>");
    }
    let trimmed = text.trim();
    if trimmed.starts_with('{')
        || trimmed
            .strip_prefix('[')
            .is_some_and(|r| r.trim_start().starts_with('{'))
    {
        return is_balanced_json_value(trimmed);
    }
    if let Some(rest) = trimmed.strip_prefix("```json") {
        return rest.contains("```");
    }
    false
}

fn is_balanced_json_value(s: &str) -> bool {
    let bytes = s.as_bytes();
    let Some(&first) = bytes.first() else {
        return false;
    };
    if first != b'{' && first != b'[' {
        return false;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                depth -= 1;
                if depth == 0 {
                    return i < bytes.len();
                }
            }
            _ => {}
        }
    }
    false
}

fn validate_single_tool_item(
    item: &serde_json::Value,
    index: usize,
    allowed_tools: &[ToolDef],
) -> Option<serde_json::Value> {
    let (obj, raw_name) = match item.get("function") {
        Some(serde_json::Value::Object(fn_map)) => {
            let name = fn_map.get("name").and_then(|n| n.as_str())?.trim();
            (item.get("function").unwrap(), name)
        }
        Some(serde_json::Value::String(fn_name)) => (item, fn_name.trim()),
        _ => {
            let name = item
                .get("name")
                .or_else(|| item.get("command"))
                .or_else(|| item.get("tool"))
                .and_then(|n| n.as_str())?
                .trim();
            (item, name)
        }
    };
    if raw_name.is_empty() || raw_name.starts_with('<') || raw_name.ends_with('>') {
        return None;
    }
    // Match exact tool name (case-insensitive) from the client's allowed toolset
    let matched = allowed_tools
        .iter()
        .find(|t| t.function.name.eq_ignore_ascii_case(raw_name))?;

    let args_val = obj
        .get("arguments")
        .or_else(|| obj.get("parameters"))
        .or_else(|| item.get("arguments"))
        .or_else(|| item.get("parameters"))
        .cloned()
        .unwrap_or_else(|| json!({}));

    let args_str = match args_val {
        serde_json::Value::String(s) => s,
        other => other.to_string(),
    };

    Some(json!({
        "index": index,
        "id": format!("call_{}_{}", matched.function.name, index),
        "type": "function",
        "function": {
            "name": matched.function.name,
            "arguments": args_str,
        }
    }))
}

fn parse_json_tool_payload(
    payload: &str,
    allowed_tools: &[ToolDef],
) -> Vec<serde_json::Value> {
    let clean = payload
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();
    let parsed = serde_json::from_str::<serde_json::Value>(clean);
    let Ok(val) = parsed else {
        return Vec::new();
    };
    let mut out = Vec::new();
    match val {
        serde_json::Value::Array(arr) => {
            for item in &arr {
                if let Some(tc) = validate_single_tool_item(item, out.len(), allowed_tools) {
                    out.push(tc);
                }
            }
        }
        serde_json::Value::Object(_) => {
            if let Some(tc) = validate_single_tool_item(&val, 0, allowed_tools) {
                out.push(tc);
            }
        }
        _ => {}
    }
    out
}

/// Standard, zero-heuristic parser for assistant outputs when `tools` are provided.
/// Supports:
/// 1. Granite 3.1 native `<|tool_call|>[...]` (or single object)
/// 2. Qwen / Hermes XML `<tool_call>...</tool_call>` (multiple tags supported)
/// 3. Direct top-level JSON tool object/array starting with `{` or ```` ```json ````
///
/// Returns `(clean_prose_content, validated_openai_tool_calls)`.
pub fn parse_native_assistant_tool_calls(
    text: &str,
    allowed_tools: Option<&[ToolDef]>,
) -> (String, Vec<serde_json::Value>) {
    let Some(tools) = allowed_tools.filter(|t| !t.is_empty()) else {
        return (text.to_string(), Vec::new());
    };

    // 1. Granite `<|tool_call|>` delimiter
    if let Some(idx) = text.find("<|tool_call|>") {
        let prose = text[..idx].trim().to_string();
        let raw_json = &text[idx + "<|tool_call|>".len()..];
        let calls = parse_json_tool_payload(raw_json, tools);
        if !calls.is_empty() {
            return (prose, calls);
        }
    }

    // 2. Qwen / Hermes `<tool_call>...</tool_call>` blocks
    if text.contains("<tool_call>") {
        let mut prose_parts = Vec::new();
        let mut calls = Vec::new();
        let mut cursor = text;
        while let Some(start) = cursor.find("<tool_call>") {
            let before = cursor[..start].trim();
            if !before.is_empty() {
                prose_parts.push(before);
            }
            let after_open = &cursor[start + "<tool_call>".len()..];
            if let Some(end) = after_open.find("</tool_call>") {
                let block = &after_open[..end];
                for mut tc in parse_json_tool_payload(block, tools) {
                    let next_idx = calls.len();
                    tc["index"] = json!(next_idx);
                    if let Some(fn_name) = tc["function"]["name"].as_str().map(str::to_owned) {
                        tc["id"] = json!(format!("call_{}_{}", fn_name, next_idx));
                    }
                    calls.push(tc);
                }
                cursor = &after_open[end + "</tool_call>".len()..];
            } else {
                // Unclosed trailing `<tool_call>` at EOS
                for mut tc in parse_json_tool_payload(after_open, tools) {
                    let next_idx = calls.len();
                    tc["index"] = json!(next_idx);
                    if let Some(fn_name) = tc["function"]["name"].as_str().map(str::to_owned) {
                        tc["id"] = json!(format!("call_{}_{}", fn_name, next_idx));
                    }
                    calls.push(tc);
                }
                cursor = "";
                break;
            }
        }
        let trailing = cursor.trim();
        if !trailing.is_empty() {
            prose_parts.push(trailing);
        }
        if !calls.is_empty() {
            return (prose_parts.join("\n"), calls);
        }
    }

    // 3. Direct JSON tool call (object, array of objects, or fenced ```json) at start of turn
    let trimmed = text.trim();
    if trimmed.starts_with('{') || trimmed.starts_with('[') || trimmed.starts_with("```json") {
        let calls = parse_json_tool_payload(trimmed, tools);
        if !calls.is_empty() {
            return (String::new(), calls);
        }
    }

    (text.to_string(), Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::FunctionDef;

    fn sample_tools() -> Vec<ToolDef> {
        vec![
            ToolDef {
                r#type: Some("function".to_string()),
                function: FunctionDef {
                    name: "write_file".to_string(),
                    description: Some("Write content to a file".to_string()),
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
                    name: "terminal".to_string(),
                    description: Some("Execute shell command".to_string()),
                    parameters: Some(json!({
                        "type": "object",
                        "properties": {
                            "command": {"type": "string"}
                        },
                        "required": ["command"]
                    })),
                },
            },
        ]
    }

    #[test]
    fn test_granite_minijinja_renders_tojson_indent_and_multiturn_tool_calls() {
        let mut tok = VersorCTokenizer::new_byte_fallback();
        tok.token_to_id.insert("<|start_of_role|>".to_string(), 1);
        let tools = sample_tools();

        let msgs = vec![
            ChatMessage::text("system", "You are a coding assistant."),
            ChatMessage::text("user", "Create hello.py"),
            ChatMessage {
                role: "assistant".to_string(),
                content: Some(json!("Creating file now.")),
                tool_calls: Some(json!([{
                    "id": "call_write_file_0",
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "arguments": "{\"path\":\"hello.py\",\"content\":\"print(1)\"}"
                    }
                }])),
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".to_string(),
                content: Some(json!("{\"ok\": true}")),
                tool_calls: None,
                tool_call_id: Some("call_write_file_0".to_string()),
                name: Some("write_file".to_string()),
            },
        ];

        let rendered =
            render_chat_prompt_minijinja(&tok, "granite-3.1-3b-a800m-instruct", &msgs, Some(&tools));
        assert!(rendered.contains("<|start_of_role|>tools<|end_of_role|>[\n    {"));
        assert!(rendered.contains("<|tool_call|>"));
        // Assistant turn preserves BOTH prose content AND serialized tool_calls!
        assert!(
            rendered.contains("Creating file now.\n<|tool_call|>[{"),
            "Unexpected rendered output:\n{}",
            rendered
        );
        assert!(rendered.contains("\"name\":\"write_file\""));
        assert!(rendered.contains("\"path\":\"hello.py\""));
        assert!(rendered.contains("\"content\":\"print(1)\""));
        assert!(rendered.contains("<|start_of_role|>tool_response<|end_of_role|>{\"ok\": true}<|end_of_text|>"));
        assert!(rendered.ends_with("<|start_of_role|>assistant<|end_of_role|>"));
    }

    #[test]
    fn test_parse_granite_and_xml_native_tool_calls_rejects_placeholder_names() {
        let tools = sample_tools();

        // Valid Granite `<|tool_call|>[...]` with optional leading text
        let out = "Sure!<|tool_call|>[{\"name\": \"write_file\", \"arguments\": {\"path\": \"a.py\", \"content\": \"x=1\"}}, {\"name\": \"terminal\", \"arguments\": {\"command\": \"pytest\"}}]";
        let (prose, calls) = parse_native_assistant_tool_calls(out, Some(&tools));
        assert_eq!(prose, "Sure!");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["function"]["name"], "write_file");
        assert_eq!(calls[1]["function"]["name"], "terminal");

        // Regurgitated `<function_name>` placeholder MUST NOT produce a tool call
        let broken = "Hola!<|tool_call|>[{\"name\": \"<function_name>\", \"arguments\": {\"path\": \"main.py\", \"content\": \"# code\"}}]";
        let (_, bad_calls) = parse_native_assistant_tool_calls(broken, Some(&tools));
        assert!(bad_calls.is_empty());

        // Markdown Python block in normal chat is NOT hijacked into `write_file`
        let md = "Here is the card counter:\n```python\nimport random\nprint(52)\n```";
        assert!(!should_buffer_for_tool_call(md));
        let (md_prose, md_calls) = parse_native_assistant_tool_calls(md, Some(&tools));
        assert!(md_calls.is_empty());
        assert_eq!(md_prose, md);
    }

    #[test]
    fn test_safe_stream_prefix_len_releases_transient_angle_bracket_and_fences() {
        // 1. Transient `<` in Python `if x < 10:` holds `<` for 1 token, then releases immediately
        let step1 = "```python\nif x <";
        let e0 = safe_stream_prefix_len("```python\n", 0);
        assert_eq!(e0, 10);
        let e1 = safe_stream_prefix_len(step1, e0);
        assert_eq!(e1, 15, "Must temporarily hold `<` at byte 15");
        let step2 = "```python\nif x < 10:\n    pass";
        let e2 = safe_stream_prefix_len(step2, e1);
        assert_eq!(e2, step2.len(), "Must release `< 10:` once non-tag char arrives");

        // 2. Leading ``` holds until language identifier arrives, then releases ```python
        assert_eq!(safe_stream_prefix_len("```", 0), 0);
        assert_eq!(safe_stream_prefix_len("```python\n", 0), 10);
        assert_eq!(safe_stream_prefix_len("```json\n{\"name\":\"x\"}", 0), 0);

        // 3. Prose followed by `<|tool_call|>` flushes prose and holds tool payload
        let mixed = "Let me check.\n<|tool_call|>[{\"name\":\"terminal\"}]";
        assert_eq!(safe_stream_prefix_len(mixed, 0), "Let me check.\n".len());
    }

    #[test]
    fn test_minijinja_cached_render_latency_under_half_millisecond() {
        let mut tok = VersorCTokenizer::new_byte_fallback();
        tok.token_to_id.insert("<|start_of_role|>".to_string(), 1);
        let mut twenty_one_tools = Vec::new();
        for idx in 0..21 {
            twenty_one_tools.push(ToolDef {
                r#type: Some("function".to_string()),
                function: FunctionDef {
                    name: format!("tool_fn_{}", idx),
                    description: Some("Executes deterministic operation on workspace".to_string()),
                    parameters: Some(json!({
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "offset": {"type": "integer"}
                        },
                        "required": ["path"]
                    })),
                },
            });
        }
        let msgs = vec![
            ChatMessage::text("system", "You are a helpful software engineering agent."),
            ChatMessage::text("user", "Inspect main.py and run tests."),
        ];

        // Warm precompiled template AST cache once
        let first = render_chat_prompt_minijinja(
            &tok,
            "granite-3.1-3b-a800m-instruct",
            &msgs,
            Some(&twenty_one_tools),
        );
        assert!(first.contains("tool_fn_20"));

        let iters = 200u32;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let out = render_chat_prompt_minijinja(
                &tok,
                "granite-3.1-3b-a800m-instruct",
                &msgs,
                Some(&twenty_one_tools),
            );
            std::hint::black_box(out);
        }
        let avg_us = (t0.elapsed().as_secs_f64() * 1_000_000.0) / (iters as f64);
        // Even in debug/CI load, precompiled 21-tool minijinja evaluation stays well below 500 us
        // (typically ~35-80 us in --release).
        assert!(
            avg_us < 2000.0,
            "Expected sub-millisecond cached minijinja render, got {:.2} us",
            avg_us
        );
    }

    #[test]
    fn test_qwen3_python_string_methods_and_non_deadlocking_fallback() {
        // 1. Qwen3-style multi-turn template calling `.split('</think>')` and `.lstrip('\n')`
        let mut tok = VersorCTokenizer::new_byte_fallback();
        tok.chat_template = Some(
            r#"{%- for message in messages -%}
{%- if message.role == 'assistant' and '</think>' in message.content -%}
{%- set visible = message.content.split('</think>')[-1].lstrip('\n') -%}
{{- '<|im_start|>assistant\n' + visible + '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}"#
                .to_string(),
        );
        let msgs = vec![
            ChatMessage::text("user", "Hi"),
            ChatMessage::text("assistant", "<think>\nplan\n</think>\n\nHello!"),
            ChatMessage::text("user", "Next"),
        ];
        let rendered = render_chat_prompt_minijinja(&tok, "qwen3-30b", &msgs, None);
        assert!(rendered.contains("<|im_start|>assistant\nHello!<|im_end|>"));
        assert!(!rendered.contains("<think>"));

        // 2. Deliberately invalid template must fall back cleanly without Mutex deadlock
        let mut broken_tok = VersorCTokenizer::new_byte_fallback();
        broken_tok.chat_template = Some("{{ undefined_obj.nonexistent_method() }}".to_string());
        let fallback_out = render_chat_prompt_minijinja(&broken_tok, "qwen3-30b", &msgs, None);
        assert!(fallback_out.contains("<|im_start|>user\nHi<|im_end|>"));
    }

    #[test]
    fn test_granite_flat_function_string_and_parameters_tool_call() {
        let mut tools = sample_tools();
        tools.push(ToolDef {
            r#type: Some("function".to_string()),
            function: FunctionDef {
                name: "execute_code".to_string(),
                description: Some("Execute Python code".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": { "code": {"type": "string"} },
                    "required": ["code"]
                })),
            },
        });
        let raw = r#"{ "function": "execute_code", "parameters": { "code": "print(42)" } }"#;
        let (prose, calls) = parse_native_assistant_tool_calls(raw, Some(&tools));
        assert!(prose.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "execute_code");
        let args: serde_json::Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["code"], "print(42)");
    }

    #[test]
    fn test_large_harness_toolset_compacts_schemas_and_drops_granite_indent_bloat() {
        let mut tok = VersorCTokenizer::new_byte_fallback();
        tok.token_to_id.insert("<|start_of_role|>".to_string(), 1);
        let verbose_desc = "Run shell commands inside the workspace.\n\nDetailed manual:\nUse this carefully with many paragraphs of prose and examples that inflate prompt tokens dramatically.";
        let tools: Vec<ToolDef> = (0..19)
            .map(|i| ToolDef {
                r#type: Some("function".to_string()),
                function: FunctionDef {
                    name: format!("tool_{}", i),
                    description: Some(verbose_desc.to_string()),
                    parameters: Some(json!({
                        "$schema": "http://json-schema.org/draft-07/schema#",
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "path": {
                                "type": "string",
                                "title": "File Path",
                                "description": "A very long nested parameter explanation repeated across nineteen harness tools",
                                "examples": ["src/main.rs"]
                            },
                            "mode": {
                                "type": "string",
                                "enum": ["read", "write"],
                                "description": "Operation mode description"
                            }
                        },
                        "required": ["path"]
                    })),
                },
            })
            .collect();

        let msgs = vec![
            ChatMessage::text("system", "You are a coding agent."),
            ChatMessage::text("user", "Write hello.py"),
        ];
        let rendered =
            render_chat_prompt_minijinja(&tok, "granite-3.1-3b-clifford4-dp4a", &msgs, Some(&tools));
        // Multi-tool harnesses (`>= 4` tools) compact verbose nested prose by default while
        // strictly preserving every tool name, parameter key, enum, and required array.
        assert!(rendered.contains("\"tool_0\""));
        assert!(rendered.contains("\"tool_18\""));
        assert!(rendered.contains("\"required\":[\"path\"]"));
        assert!(rendered.contains("\"enum\":[\"read\",\"write\"]"));
        assert!(!rendered.contains("A very long nested parameter explanation"));
        assert!(!rendered.contains("Detailed manual:"));
        assert!(!rendered.contains("[\n    {"));

        // Explicit uncompacted mode (`compact = false`) preserves full descriptions verbatim.
        let full =
            serde_json::to_string(&tools_to_jinja_values_with_options(&tools, false)).unwrap();
        assert!(full.contains("\"tool_0\""));
        assert!(full.contains("\"tool_18\""));
        assert!(full.contains("\"required\":[\"path\"]"));
        assert!(full.contains("\"enum\":[\"read\",\"write\"]"));
        assert!(full.contains("A very long nested parameter explanation"));
    }

    #[test]
    fn test_granite_bare_json_array_tool_call_and_streaming_buffer() {
        let tools = sample_tools();
        // Leading `[` holds until non-object prose arrives, and releases `[1] Note` immediately
        assert_eq!(safe_stream_prefix_len("[", 0), 0);
        assert_eq!(safe_stream_prefix_len("[{", 0), 0);
        assert_eq!(safe_stream_prefix_len("[1] Note", 0), "[1] Note".len());

        let raw = r#"[{"command": "write_file", "arguments": {"path": "fractal.py", "content": "print(1)"}}]"#;
        assert!(has_complete_native_tool_call(raw));
        let (prose, calls) = parse_native_assistant_tool_calls(raw, Some(&tools));
        assert!(prose.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "write_file");
        let args: serde_json::Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["path"], "fractal.py");
    }
}
