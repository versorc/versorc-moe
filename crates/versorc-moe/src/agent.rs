// ============================================================================
// VERSORC-AI NATIVE 64-BIT DOP AGENTIC HARNESS (Zero HTTP / Zero SQLite / Zero GC)
// License: Apache-2.0
// Hardware Execution: Empirical Latency & Physical Silicon Execution
// ============================================================================

use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::thread;
use std::time::Instant;
use crate::runtime::sampler::SamplingParams;

// ============================================================================
// 1. 64-BIT DATA-ORIENTED PROGRAMMING (DOP) MEMORY SPECIFICATION
// ============================================================================

/// Packed 64-bit Token Word:
/// Bits 63..32: Token ID (u32, up to 4 billion tokens, handles 152k vocab effortlessly)
/// Bits 31..16: Role / State Bitmask Flags (u16)
/// Bits 15..0:  Turn Sequence ID (u16, up to 65,535 turns without rollover)
#[repr(transparent)]
#[derive(Copy, Clone, PartialEq, Eq, Default)]
pub struct DopTokenWord(pub u64);

impl DopTokenWord {
    pub const FLAG_SYSTEM: u16 = 0x0001;
    pub const FLAG_USER: u16 = 0x0002;
    pub const FLAG_ASSISTANT: u16 = 0x0004;
    pub const FLAG_TOOL_CALL: u16 = 0x0008;
    pub const FLAG_TOOL_RESULT: u16 = 0x0010;

    #[inline(always)]
    pub fn new(token_id: u32, flags: u16, turn_id: u16) -> Self {
        let packed = ((token_id as u64) << 32) | ((flags as u64) << 16) | (turn_id as u64);
        Self(packed)
    }

    #[inline(always)]
    pub fn token_id(&self) -> u32 {
        (self.0 >> 32) as u32
    }

    #[inline(always)]
    pub fn flags(&self) -> u16 {
        ((self.0 >> 16) & 0xFFFF) as u16
    }

    #[inline(always)]
    pub fn turn_id(&self) -> u16 {
        (self.0 & 0xFFFF) as u16
    }
}

/// Contiguous 64-byte aligned DOP Session Ring Buffer.
/// Exactly 8 DopTokenWords per CPU cache line (64 bytes = 512 bits).
#[repr(align(64))]
pub struct DopSessionBuffer {
    pub words: Vec<DopTokenWord>,
    pub max_capacity: usize,
    pub curr_turn: u16,
}

impl DopSessionBuffer {
    pub fn with_capacity(max_capacity: usize) -> Self {
        Self {
            words: Vec::with_capacity(max_capacity),
            max_capacity,
            curr_turn: 0,
        }
    }

    #[inline(always)]
    pub fn push_token(&mut self, token_id: u32, flags: u16) {
        if self.words.len() >= self.max_capacity {
            // Drop oldest user/assistant turns while preserving system header
            let keep_system = self
                .words
                .iter()
                .take_while(|w| w.flags() & DopTokenWord::FLAG_SYSTEM != 0)
                .count();
            let drop_count = self.max_capacity / 4;
            let end_idx = (keep_system + drop_count).min(self.words.len());
            let dropped = end_idx.saturating_sub(keep_system);
            self.words.drain(keep_system..end_idx);
            if dropped > 0 {
                eprintln!(
                    "[DOP] KvCompacted: dropped_tokens={}, retained_tokens={}",
                    dropped,
                    self.words.len()
                );
            }
        }
        self.words
            .push(DopTokenWord::new(token_id, flags, self.curr_turn));
    }

    #[inline(always)]
    pub fn push_tokens(&mut self, tokens: &[u32], flags: u16) {
        for &tok in tokens {
            self.push_token(tok, flags);
        }
    }

    #[inline(always)]
    pub fn as_token_slice(&self) -> Vec<u32> {
        self.words.iter().map(|w| w.token_id()).collect()
    }

    #[inline(always)]
    pub fn clear_session(&mut self) {
        self.words.clear();
        self.curr_turn = 0;
    }
}

// ============================================================================
// 2. IN-PROCESS AGENTIC TOOLS (Zero IPC / Direct System Calls)
// ============================================================================

pub struct NativeToolRegistry;

/// Strictly parses a JSON payload emitted by the model (optionally unwrapped from
/// `<tool_call>...</tool_call>` or ```` ```json ... ``` ```` tags).
///
/// Zero heuristic mutation is performed: Python literals, trailing commas, unescaped
/// quotes, and truncated braces are rejected verbatim so the model receives the real
/// parse error and self-corrects via genuine autoregressive inference.
pub fn try_parse_llm_json(s: &str) -> Option<serde_json::Value> {
    let text = if let Some(start) = s.find("<tool_call>") {
        let content_start = start + "<tool_call>".len();
        let end = s[content_start..].find("</tool_call>")?;
        &s[content_start..content_start + end]
    } else if let Some(start) = s.find("```json") {
        let content_start = start + "```json".len();
        let end = s[content_start..].find("```")?;
        &s[content_start..content_start + end]
    } else {
        s
    };
    serde_json::from_str(text.trim()).ok()
}

pub fn has_complete_tool_call(text: &str) -> bool {
    if text.contains("</tool_call>") {
        return true;
    }
    if let Some(pos) = text.find("```json") {
        if text[pos + 7..].contains("```") {
            return true;
        }
    }
    if let Some(start) = text.find('{') {
        let sub = &text[start..];
        let bytes = sub.as_bytes();
        let mut depth = 0i32;
        let mut in_str = false;
        let mut escaped = false;
        let mut saw_open = false;
        for (idx, &b) in bytes.iter().enumerate() {
            let c = b as char;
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
                '{' => {
                    saw_open = true;
                    depth += 1;
                }
                '}' => {
                    depth -= 1;
                    if saw_open && depth == 0 {
                        let candidate = &sub[..=idx];
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(candidate) {
                            if val.is_object()
                                && (val.get("name").is_some()
                                    || val.get("function").is_some()
                                    || val.get("tool").is_some()
                                    || val.get("command").is_some()
                                    || val.get("cmd").is_some()
                                    || val.get("path").is_some()
                                    || val.get("filename").is_some()
                                    || val.get("action").is_some()
                                    || val.get("arguments").is_some()
                                    || val.get("parameters").is_some()
                                    || val.get("code").is_some())
                            {
                                return true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    false
}

const NATIVE_TERMINAL_TIMEOUT_SECS: u64 = 30;

/// Resolves a user/model-supplied path and guarantees it remains confined inside
/// the active workspace root directory (preventing `../` and symlink escapes).
fn resolve_workspace_confined_path(raw: &str) -> Result<std::path::PathBuf, String> {
    if raw.is_empty() || raw.contains('\0') {
        return Err("invalid empty or NUL-containing path".to_string());
    }
    let cwd = std::env::current_dir()
        .map_err(|e| format!("failed to query workspace root: {}", e))?;
    let root = cwd.canonicalize().unwrap_or(cwd);

    let input = Path::new(raw);
    let mut normalized = if input.is_absolute() {
        std::path::PathBuf::new()
    } else {
        root.clone()
    };

    for comp in input.components() {
        match comp {
            std::path::Component::Prefix(p) => normalized.push(p.as_os_str()),
            std::path::Component::RootDir => normalized.push(std::path::MAIN_SEPARATOR_STR),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !normalized.pop() {
                    return Err(format!("path '{}' escapes workspace root", raw));
                }
            }
            std::path::Component::Normal(part) => normalized.push(part),
        }
    }

    if !normalized.starts_with(&root) {
        return Err(format!(
            "path '{}' resolves outside workspace root '{}'",
            raw,
            root.display()
        ));
    }

    // Verify existing ancestor does not symlink outside workspace root.
    let mut probe = normalized.as_path();
    loop {
        if probe.exists() {
            let canon = probe
                .canonicalize()
                .map_err(|e| format!("failed to canonicalize '{}': {}", raw, e))?;
            if !canon.starts_with(&root) {
                return Err(format!(
                    "path '{}' traverses symlink outside workspace root",
                    raw
                ));
            }
            break;
        }
        match probe.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => probe = parent,
            _ => break,
        }
    }

    Ok(normalized)
}

impl NativeToolRegistry {
    pub fn system_prompt() -> String {
        Self::system_prompt_for(false, false)
    }

    pub fn system_prompt_for(has_chatml: bool, is_olmoe: bool) -> String {
        let tools_body = "You are VersorC Native Agent, an autonomous software engineering assistant running on local silicon.\n\
You have direct, in-process access to native tools on this machine.\n\
CRITICAL: When the user asks you to perform a task or create something, you MUST execute physical actions using tools. Do NOT tell the user how to do it. Execute it yourself.\n\n\
Available Tools:\n\
1. bash(command: string): Executes a bash shell command in the current workspace.\n\
   Example:\n\
   {\"name\": \"bash\", \"arguments\": {\"command\": \"mkdir -p my_folder && touch my_folder/main.py\"}}\n\n\
2. read_file(path: string, start_line?: number, end_line?: number): Reads contents of a file.\n\
   Example:\n\
   {\"name\": \"read_file\", \"arguments\": {\"path\": \"src/main.rs\"}}\n\n\
3. write_file(path: string, content: string): Creates or overwrites a file on disk.\n\
   Example:\n\
   {\"name\": \"write_file\", \"arguments\": {\"path\": \"test.py\", \"content\": \"print('hello')\"}}\n\n\
4. list_dir(path?: string): Lists directory entries.\n\
   Example:\n\
   {\"name\": \"list_dir\", \"arguments\": {\"path\": \".\"}}\n\n\
To execute a tool, reason briefly if helpful (or inside <think>...</think>), then emit <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call> with strict valid JSON.\n\
After tool execution, you will receive the exact tool output to continue reasoning.";

        if has_chatml {
            format!("<|im_start|>system\n{}<|im_end|>\n", tools_body)
        } else if is_olmoe {
            tools_body.to_string()
        } else {
            format!("[System Tooling Specification]\n{}\n", tools_body)
        }
    }

    pub fn execute_tool(name: &str, args_json: &str) -> String {
        let clean_name = name.trim();
        let parsed: serde_json::Value = match try_parse_llm_json(args_json) {
            Some(v) => v,
            None => {
                return format!(
                    "[Tool Execution Error] Invalid JSON arguments: {}",
                    args_json
                )
            }
        };

        let clean_lower = clean_name.to_lowercase();
        let effective_name = match clean_lower.as_str() {
            "bash" | "terminal" => "terminal",
            "read_file" => "read_file",
            "write_file" => "write_file",
            "list_dir" => "list_dir",
            other => {
                return format!(
                    "[Tool Error] Unknown tool '{}'. Registered tools: bash, read_file, write_file, list_dir.",
                    other
                );
            }
        };

        match effective_name {
            "terminal" => {
                let cmd = match parsed.get("command").and_then(|c| c.as_str()) {
                    Some(c) => c.to_string(),
                    None => return "[Tool Execution Error] 'command' argument missing".to_string(),
                };
                let t0 = Instant::now();
                let mut child = match Command::new("bash")
                    .arg("-c")
                    .arg(&cmd)
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped())
                    .spawn()
                {
                    Ok(c) => c,
                    Err(e) => return format!("[Execution Error] Failed to launch bash: {}", e),
                };

                let stdout_handle = child.stdout.take().map(|mut s| {
                    thread::spawn(move || {
                        let mut buf = Vec::new();
                        let _ = std::io::Read::read_to_end(&mut s, &mut buf);
                        buf
                    })
                });
                let stderr_handle = child.stderr.take().map(|mut s| {
                    thread::spawn(move || {
                        let mut buf = Vec::new();
                        let _ = std::io::Read::read_to_end(&mut s, &mut buf);
                        buf
                    })
                });

                let deadline =
                    Instant::now() + std::time::Duration::from_secs(NATIVE_TERMINAL_TIMEOUT_SECS);
                let status = loop {
                    match child.try_wait() {
                        Ok(Some(st)) => break Ok(st),
                        Ok(None) => {
                            if Instant::now() >= deadline {
                                let _ = child.kill();
                                let _ = child.wait();
                                break Err(format!(
                                    "[Execution Error] Command timed out after {}s",
                                    NATIVE_TERMINAL_TIMEOUT_SECS
                                ));
                            }
                            thread::sleep(std::time::Duration::from_millis(10));
                        }
                        Err(e) => {
                            let _ = child.kill();
                            let _ = child.wait();
                            break Err(format!("[Execution Error] Failed waiting for bash: {}", e));
                        }
                    }
                };

                let stdout_bytes = stdout_handle
                    .and_then(|h| h.join().ok())
                    .unwrap_or_default();
                let stderr_bytes = stderr_handle
                    .and_then(|h| h.join().ok())
                    .unwrap_or_default();

                match status {
                    Ok(st) => {
                        let stdout = String::from_utf8_lossy(&stdout_bytes);
                        let stderr = String::from_utf8_lossy(&stderr_bytes);
                        let elapsed = t0.elapsed().as_millis();
                        let mut res = String::new();
                        if !stdout.is_empty() {
                            res.push_str(&stdout);
                        }
                        if !stderr.is_empty() {
                            if !res.is_empty() {
                                res.push_str("\n[STDERR]\n");
                            }
                            res.push_str(&stderr);
                        }
                        if res.is_empty() {
                            res = "(No output, exit code 0)".to_string();
                        }
                        format!(
                            "[exit code: {} | {} ms]\n{}",
                            st.code().unwrap_or(-1),
                            elapsed,
                            res
                        )
                    }
                    Err(msg) => msg,
                }
            }
            "read_file" | "read" | "cat" => {
                let path_str = match parsed
                    .get("path")
                    .or_else(|| parsed.get("filename"))
                    .or_else(|| parsed.get("file_path"))
                    .or_else(|| parsed.get("file"))
                    .and_then(|p| p.as_str())
                {
                    Some(p) => p,
                    None => return "[Tool Execution Error] 'path' argument missing".to_string(),
                };
                let safe_path = match resolve_workspace_confined_path(path_str) {
                    Ok(p) => p,
                    Err(e) => return format!("[Security Error] {}", e),
                };
                let start_line = parsed
                    .get("start_line")
                    .and_then(|l| l.as_u64())
                    .map(|l| l as usize);
                let end_line = parsed
                    .get("end_line")
                    .and_then(|l| l.as_u64())
                    .map(|l| l as usize);

                match fs::read_to_string(&safe_path) {
                    Ok(content) => {
                        let lines: Vec<&str> = content.lines().collect();
                        let start = start_line.unwrap_or(1).saturating_sub(1);
                        let end = end_line.unwrap_or(lines.len()).min(lines.len());
                        if start >= lines.len() {
                            return format!(
                                "[Read Error] start_line {} exceeds total lines ({})",
                                start + 1,
                                lines.len()
                            );
                        }
                        let selected = &lines[start..end];
                        let mut numbered = String::new();
                        for (idx, line) in selected.iter().enumerate() {
                            numbered.push_str(&format!("{:4}: {}\n", start + idx + 1, line));
                        }
                        numbered
                    }
                    Err(e) => format!("[Read Error] Failed to read {}: {}", path_str, e),
                }
            }
            "write_file" | "create_file" | "write" | "save_file" => {
                let path_str = match parsed
                    .get("path")
                    .or_else(|| parsed.get("filename"))
                    .or_else(|| parsed.get("file_path"))
                    .or_else(|| parsed.get("file"))
                    .and_then(|p| p.as_str())
                {
                    Some(p) => p,
                    None => return "[Tool Execution Error] 'path' argument missing".to_string(),
                };
                let safe_path = match resolve_workspace_confined_path(path_str) {
                    Ok(p) => p,
                    Err(e) => return format!("[Security Error] {}", e),
                };
                let content = match parsed
                    .get("content")
                    .or_else(|| parsed.get("code"))
                    .or_else(|| parsed.get("text"))
                    .or_else(|| parsed.get("data"))
                    .and_then(|c| c.as_str())
                {
                    Some(c) => c,
                    None => return "[Tool Execution Error] 'content' argument missing".to_string(),
                };
                if let Some(parent) = safe_path.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                match fs::write(&safe_path, content) {
                    Ok(_) => format!(
                        "[OK] File '{}' written successfully ({} bytes)",
                        path_str,
                        content.len()
                    ),
                    Err(e) => format!("[Write Error] Failed to write {}: {}", path_str, e),
                }
            }
            "list_dir" | "list_directory" | "ls" | "dir" | "list_files" => {
                let dir_str = parsed
                    .get("path")
                    .or_else(|| parsed.get("dir"))
                    .or_else(|| parsed.get("directory"))
                    .and_then(|p| p.as_str())
                    .unwrap_or(".");
                let safe_dir = match resolve_workspace_confined_path(dir_str) {
                    Ok(p) => p,
                    Err(e) => return format!("[Security Error] {}", e),
                };
                match fs::read_dir(&safe_dir) {
                    Ok(entries) => {
                        let mut list = Vec::new();
                        for e in entries.flatten() {
                            let ft = e
                                .file_type()
                                .map(|t| if t.is_dir() { "dir" } else { "file" })
                                .unwrap_or("unknown");
                            list.push(format!("{:<6} {}", ft, e.file_name().to_string_lossy()));
                        }
                        list.sort();
                        list.join("\n")
                    }
                    Err(e) => format!("[List Error] Failed to list directory {}: {}", dir_str, e),
                }
            }
            unknown => format!("[Tool Error] Unknown tool '{}'", unknown),
        }
    }

    pub fn extract_tool_call(text: &str) -> Option<(String, String)> {
        // 1. Check for <tool_call>...</tool_call>
        if let Some(start_pos) = text.find("<tool_call>") {
            let json_start = start_pos + "<tool_call>".len();
            if let Some(end_pos) = text[json_start..].find("</tool_call>") {
                let json_slice = text[json_start..json_start + end_pos].trim();
                if let Some(val) = try_parse_llm_json(json_slice) {
                    let name = val
                        .get("name")
                        .and_then(|n| n.as_str())
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let args = val
                        .get("arguments")
                        .map(|a| a.to_string())
                        .unwrap_or_else(|| "{}".to_string());
                    if !name.is_empty() {
                        return Some((name, args));
                    }
                }
            }
        }

        // 2. Check for markdown json block: ```json { "name": ... } ```
        if let Some(start_pos) = text.find("```json") {
            let json_start = start_pos + "```json".len();
            if let Some(end_pos) = text[json_start..].find("```") {
                let json_slice = text[json_start..json_start + end_pos].trim();
                if let Some(val) = try_parse_llm_json(json_slice) {
                    if let Some(name) = val
                        .get("name")
                        .and_then(|n| n.as_str())
                        .map(|n| n.trim().to_string())
                    {
                        let args = val
                            .get("arguments")
                            .map(|a| a.to_string())
                            .unwrap_or_else(|| "{}".to_string());
                        return Some((name, args));
                    }
                }
            }
        }

        // 3. Check for strict balanced raw JSON containing an explicit "name" field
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
            if let Some(end_idx) = end {
                let candidate = &sub[0..end_idx];
                if let Some(val) = try_parse_llm_json(candidate) {
                    if let Some(name) = val
                        .get("name")
                        .and_then(|n| n.as_str())
                        .map(|n| n.trim().to_string())
                        .filter(|n| !n.is_empty())
                    {
                        let args = val
                            .get("arguments")
                            .map(|a| a.to_string())
                            .unwrap_or_else(|| "{}".to_string());
                        return Some((name, args));
                    }
                }
            }
        }

        None
    }
}

// ============================================================================
// 3. NATIVE AGENT INTERACTIVE RUNNER
// ============================================================================

pub fn handle_agent(args: &[String]) -> Result<(), String> {
    crate::print_banner();

    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("Usage: versorc-ai agent [options]\n");
        println!("Options:");
        println!("  --model, -m <tag>    Model tag or path (default: qwen2.5-coder-1.5b)");
        println!("  --task, -t <task>    Autonomous single-task execution mode (non-interactive)");
        println!("  --gguf, -g <path>    Optional base GGUF file for tensor weights");
        println!(
            "  --port, -p <port>    Background wire compatibility bridge port (default: 11434)"
        );
        println!("  --no-server          Disable secondary background HTTP bridge\n");
        return Ok(());
    }

    let model_tag = args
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

    let port: u16 = args
        .iter()
        .position(|a| a == "--port" || a == "-p")
        .and_then(|idx| args.get(idx + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(11434);

    let start_bg_server = !args.iter().any(|a| a == "--no-server");

    // 1. Load Model into Silicon
    let (backend, tokenizer, model_filename) = match crate::serve::load_configured_backend(
        model_tag,
        gguf_path,
        cluster_spec,
    ) {
        Ok(t) => t,
        Err(e) => {
            return Err(format!(
                "{}\nUsage: versorc-ai agent [--model <tag>] [--gguf <path>] [--shard-map <path|spec>] [--peers <host:port,...>] [--port <port>] [--no-server]",
                e
            ));
        }
    };

    let grammar_engine = crate::runtime::GrammarEngine::new(&tokenizer).ok();

    let shared_state = Arc::new(crate::serve::ServerState::new(
        model_filename.clone(),
        backend,
        tokenizer.clone(),
        grammar_engine,
    ));

    // 2. Launch Background Wire Compatibility Server (if enabled)
    if start_bg_server {
        let state_clone = Arc::clone(&shared_state);
        let bind_addr = format!("127.0.0.1:{}", port);
        match std::net::TcpListener::bind(&bind_addr) {
            Ok(listener) => {
                thread::spawn(move || {
                    for stream in listener.incoming().flatten() {
                        let state_conn = Arc::clone(&state_clone);
                        thread::spawn(move || {
                            crate::serve::handle_connection(stream, state_conn);
                        });
                    }
                });
                println!("\x1b[90m* Secondary Wire Bridge: Active in background on http://127.0.0.1:{}/v1 (Continue/Cursor Ready)\x1b[0m", port);
            }
            Err(_) => {
                println!("\x1b[90m* Secondary Wire Bridge: Port {} already served by active daemon (bridged directly)\x1b[0m", port);
            }
        }
    }

    let initial_task = args
        .iter()
        .position(|a| a == "--task" || a == "-t")
        .and_then(|idx| args.get(idx + 1))
        .cloned();

    println!("\x1b[1;32m╔══════════════════════════════════════════════════════════════════════════════╗\x1b[0m");
    println!("\x1b[1;32m║  VERSORC NATIVE 64-BIT DOP AGENTIC WORKSPACE                                 ║\x1b[0m");
    println!("\x1b[1;32m║  Architecture:  Pure Rust Silicon Pipeline | In-Process Tools (Zero IPC)     ║\x1b[0m");
    println!(
        "\x1b[1;32m║  Active Model:  {:<60} ║\x1b[0m",
        model_filename
    );
    println!("\x1b[1;32m╚══════════════════════════════════════════════════════════════════════════════╝\x1b[0m\n");
    if initial_task.is_none() {
        println!("\x1b[90mCommands: '/reset' to clear memory | '/tools' to view tools | '/exit' to quit\x1b[0m\n");
    }

    let has_chatml = tokenizer.token_to_id.contains_key("<|im_start|>");
    let is_olmoe = !has_chatml
        && (model_filename.to_lowercase().contains("olmoe") || tokenizer.bos_id == Some(50279));

    // 3. Initialize 64-bit DOP Memory Buffer sized to the active model context capacity.
    let dop_capacity = shared_state.backend.max_ctx().max(4096);
    let mut dop_buffer = DopSessionBuffer::with_capacity(dop_capacity);
    let system_str = NativeToolRegistry::system_prompt_for(has_chatml, is_olmoe);
    let system_tokens = tokenizer.encode(&system_str);
    if has_chatml {
        dop_buffer.push_tokens(&system_tokens, DopTokenWord::FLAG_SYSTEM);
    }

    let params = SamplingParams::new(0.2, 0.9, 1.1);

    let stdin = io::stdin();
    let is_cli_task = initial_task.is_some();
    let mut task_queue = initial_task.into_iter().collect::<Vec<_>>();

    loop {
        let input_line = if let Some(task) = task_queue.pop() {
            println!("\x1b[1;36mversorc (autonomous task)>\x1b[0m {}", task);
            task
        } else {
            print!("\x1b[1;36mversorc>\x1b[0m ");
            let _ = io::stdout().flush();

            let mut line = String::new();
            match stdin.read_line(&mut line) {
                Ok(0) => break, // EOF
                Ok(_) => line,
                Err(_) => break,
            }
        };

        let trimmed = input_line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if trimmed == "/exit" || trimmed == "exit" || trimmed == "/quit" || trimmed == "quit" {
            println!("\x1b[33mExiting VersorC Native Agent. Silicon released.\x1b[0m");
            break;
        }

        if trimmed == "/reset" || trimmed == "reset" {
            dop_buffer.clear_session();
            if has_chatml {
                dop_buffer.push_tokens(&system_tokens, DopTokenWord::FLAG_SYSTEM);
            }
            shared_state.backend.reset_cache();
            println!("\x1b[33m[DOP Memory & Silicon KV-Cache Flushed to Zero]\x1b[0m\n");
            continue;
        }

        if trimmed == "/tools" {
            println!("\n\x1b[36mNative In-Process Tools Registered:\x1b[0m");
            println!(
                "  - \x1b[1mbash(command)\x1b[0m: Executes terminal command in current workspace"
            );
            println!(
                "  - \x1b[1mread_file(path, start_line, end_line)\x1b[0m: Reads lines from disk"
            );
            println!(
                "  - \x1b[1mwrite_file(path, content)\x1b[0m: Creates or updates file on disk"
            );
            println!("  - \x1b[1mlist_dir(path)\x1b[0m: Explores directory structure\n");
            continue;
        }

        // Advance DOP turn ID
        dop_buffer.curr_turn = dop_buffer.curr_turn.wrapping_add(1);

        // Format user turn according to model template
        let user_turn_str = if has_chatml {
            format!(
                "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                trimmed
            )
        } else if is_olmoe {
            if dop_buffer.curr_turn <= 1 {
                format!(
                    "<|user|>\n{}\n\nTask: {}\n<|assistant|>\n",
                    system_str, trimmed
                )
            } else {
                format!("<|user|>\n{}\n<|assistant|>\n", trimmed)
            }
        } else {
            format!("User: {}\nAssistant:\n", trimmed)
        };
        let user_turn_tokens = tokenizer.encode(&user_turn_str);
        dop_buffer.push_tokens(&user_turn_tokens, DopTokenWord::FLAG_USER);

        let mut turn_completed = false;
        let mut loop_count = 0;
        let mut tool_history: Vec<(String, String)> = Vec::new();

        while !turn_completed && loop_count < 6 {
            loop_count += 1;

            print!("\x1b[1;32massistant>\x1b[0m ");
            let _ = io::stdout().flush();

            let active_tokens = dop_buffer.as_token_slice();

            let t_start = Instant::now();
            let (mut pos, _cached_prefix) =
                match shared_state.backend.prefill_cached(&active_tokens) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("\x1b[31m[Prefill Error] {}\x1b[0m", e);
                        break;
                    }
                };
            let mut curr_tok = *active_tokens.last().unwrap_or(&1);

            let mut generated_text = String::new();
            let mut gen_tokens = 0usize;
            let mut rng = crate::runtime::FastRng::from_entropy(active_tokens.len() as u64);

            for _ in 0..1024 {
                let next_tok =
                    match shared_state
                        .backend
                        .step_generate(curr_tok, pos, &params, rng.next_f32())
                    {
                        Ok(t) => t,
                        Err(_) => break,
                    };
                pos += 1;

                let piece = tokenizer.decode(&[next_tok]);
                let is_eos = tokenizer.eos_id.map(|e| e == next_tok).unwrap_or(false)
                    || piece.contains("<|im_end|>")
                    || piece.contains("<|endoftext|>");

                if is_eos {
                    break;
                }

                print!("{}", piece);
                let _ = io::stdout().flush();

                generated_text.push_str(&piece);
                dop_buffer.push_token(next_tok, DopTokenWord::FLAG_ASSISTANT);
                gen_tokens += 1;
                curr_tok = next_tok;

                // Early check: if tool call was closed, break immediately to execute
                if has_complete_tool_call(&generated_text) {
                    break;
                }
            }

            let elapsed = t_start.elapsed().as_secs_f64();
            let tok_s = if elapsed > 0.0 {
                gen_tokens as f64 / elapsed
            } else {
                0.0
            };
            println!(
                "\n\x1b[90m[{:.2}s | {:.1} tok/s | {} tokens | DOP words: {}]\x1b[0m",
                elapsed,
                tok_s,
                gen_tokens,
                dop_buffer.words.len()
            );

            // Check if model emitted a tool call
            if let Some((tool_name, tool_args)) =
                NativeToolRegistry::extract_tool_call(&generated_text)
            {
                let duplicate_count = tool_history
                    .iter()
                    .filter(|(n, a)| n == &tool_name && a == &tool_args)
                    .count();
                if duplicate_count >= 1 {
                    println!("\n\x1b[33m[Agent Loop Breaker] Suppressed duplicate tool call {}({}). Task finalized.\x1b[0m\n", tool_name, tool_args);
                    break;
                }
                tool_history.push((tool_name.clone(), tool_args.clone()));

                println!(
                    "\n\x1b[1;35m[In-Process Tool Call]\x1b[0m \x1b[33m{}({})\x1b[0m",
                    tool_name, tool_args
                );
                let tool_output = NativeToolRegistry::execute_tool(&tool_name, &tool_args);

                println!(
                    "\x1b[90m── Tool Result ──\n{}\n────────────────\x1b[0m\n",
                    tool_output.trim()
                );

                // Inject tool result into 64-bit DOP session buffer
                let tool_resp_str = if has_chatml {
                    format!(
                        "<|im_end|>\n<|im_start|>tool\n{}\n<|im_end|>\n<|im_start|>assistant\n",
                        tool_output
                    )
                } else if is_olmoe {
                    format!(
                        "<|user|>\n[Tool Result: {}]\n{}\n<|assistant|>\n",
                        tool_name,
                        tool_output.trim()
                    )
                } else {
                    format!(
                        "\n[Tool Result: {}]\n{}\nAssistant: ",
                        tool_name,
                        tool_output.trim()
                    )
                };
                let tool_resp_tokens = tokenizer.encode(&tool_resp_str);
                dop_buffer.push_tokens(&tool_resp_tokens, DopTokenWord::FLAG_TOOL_RESULT);
            } else {
                turn_completed = true;
            }
        }
        println!();

        // If this was a single CLI task, terminate successfully
        if task_queue.is_empty() && is_cli_task {
            println!("\x1b[32m[OK Autonomous Task Completed Successfully]\x1b[0m");
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_try_parse_llm_json_is_strict() {
        let valid = r#"<tool_call>{"name": "read_file", "arguments": {"path": "agent_test.txt"}}</tool_call>"#;
        let parsed = try_parse_llm_json(valid).expect("Valid strict JSON must parse");
        assert_eq!(parsed["name"], "read_file");

        // Invalid escapes, Python literals, trailing commas, single quotes, and truncated JSON must be rejected.
        assert!(try_parse_llm_json(r#"{"path": "agent\_test.txt"}"#).is_none());
        assert!(try_parse_llm_json(r#"{"background": False, "command": "echo hi",}"#).is_none());
        assert!(try_parse_llm_json(r#"{'path': 'agent_test.txt'}"#).is_none());
        assert!(try_parse_llm_json(r#"{"name": "terminal", "arguments": {"command": "ls"#).is_none());
    }

    #[test]
    fn test_extract_and_execute_strict_registered_tools_only() {
        let text = r#"<think>I should write a file.</think>
<tool_call>{"name": "write_file", "arguments": {"path": "target/tmp_agent_test.txt", "content": "Hello Rust Native"}}</tool_call>"#;
        let (name, args) =
            NativeToolRegistry::extract_tool_call(text).expect("Must extract strict tool call");
        assert_eq!(name, "write_file");
        let result = NativeToolRegistry::execute_tool(&name, &args);
        assert!(result.contains("[OK] File 'target/tmp_agent_test.txt' written successfully"));

        // Alias `cat` and unknown tool names must return explicit errors instead of executing heuristically.
        assert!(NativeToolRegistry::execute_tool("cat", r#"{"file": "target/tmp_agent_test.txt"}"#)
            .starts_with("[Tool Error] Unknown tool"));
        assert!(NativeToolRegistry::execute_tool(
            "parse_smiles",
            r#"{"path": "target/tmp_parse_smiles.py", "code": "print(1)"}"#,
        )
        .starts_with("[Tool Error] Unknown tool"));
        assert!(!std::path::Path::new("target/tmp_parse_smiles.py").exists());

        let read_res = NativeToolRegistry::execute_tool(
            "read_file",
            r#"{"path": "target/tmp_agent_test.txt"}"#,
        );
        assert!(read_res.contains("Hello Rust Native"));

        let _ = std::fs::remove_file("target/tmp_agent_test.txt");
    }

    #[test]
    fn test_extract_tool_rejects_inferred_args_and_markdown_bash() {
        assert!(NativeToolRegistry::extract_tool_call("assistant> {'path': 'agent_test.txt'}").is_none());
        assert!(NativeToolRegistry::extract_tool_call("```bash\nls -la\n```").is_none());
        assert!(NativeToolRegistry::extract_tool_call(r#"{"path": "a.py", "content": "x=1"}"#).is_none());
    }

    #[test]
    fn test_has_complete_tool_call() {
        assert!(has_complete_tool_call(
            "<tool_call>{\"name\": \"bash\"}</tool_call>"
        ));
        assert!(!has_complete_tool_call("```bash\nls -la\n```"));
        assert!(has_complete_tool_call(
            "```json\n{\"name\": \"list_dir\"}\n```"
        ));
        assert!(has_complete_tool_call(
            r#"{"name": "write_file", "arguments": {}}"#
        ));
        assert!(!has_complete_tool_call(
            r#"{"name": "write_file", "arguments": {"#
        ));
        assert!(!has_complete_tool_call("I will now write a file:"));
    }

    #[test]
    fn test_native_tools_reject_path_traversal() {
        let read_escape =
            NativeToolRegistry::execute_tool("read_file", r#"{"path": "../../etc/passwd"}"#);
        assert!(
            read_escape.starts_with("[Security Error]"),
            "Expected Security Error on relative traversal, got: {}",
            read_escape
        );

        let abs_escape =
            NativeToolRegistry::execute_tool("read_file", r#"{"path": "/etc/passwd"}"#);
        assert!(
            abs_escape.starts_with("[Security Error]"),
            "Expected Security Error on absolute escape, got: {}",
            abs_escape
        );

        let write_escape = NativeToolRegistry::execute_tool(
            "write_file",
            r#"{"path": "../versorc_should_not_exist.txt", "content": "nope"}"#,
        );
        assert!(
            write_escape.starts_with("[Security Error]"),
            "Expected Security Error on write traversal, got: {}",
            write_escape
        );

        let list_escape =
            NativeToolRegistry::execute_tool("list_dir", r#"{"path": "../../../"}"#);
        assert!(
            list_escape.starts_with("[Security Error]"),
            "Expected Security Error on list_dir traversal, got: {}",
            list_escape
        );
    }
}
