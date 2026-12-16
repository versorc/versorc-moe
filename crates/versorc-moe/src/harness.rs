// ============================================================================
// VERSORC-CLI: EXTERNAL CODING HARNESS INTEGRATION & LIVE PROTOCOL VERIFIER
// License: Apache-2.0
//
// Zero-friction setup (`list`, `config <target>`) and empirical 5-stage live
// verification (`verify`) connecting VersorC's meta-architectural engine
// (Multi-Slot KV Prefix Pool, llguidance grammar-locked tool calling,
// Dual-GPU Strata v2, Online Zipf) to Claude Code, OpenCode, Hermes, Cline,
// Roo Code, Aider, and Continue.
// ============================================================================

use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

fn http_request(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<(u16, String), String> {
    let addr = format!("127.0.0.1:{}", port);
    let mut stream = TcpStream::connect(&addr)
        .map_err(|e| format!("Failed to connect to {} ({}). Is `versorc-moe serve --port {}` running?", addr, e, port))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let body_bytes = body.unwrap_or("").as_bytes();
    let mut req = format!(
        "{} {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n",
        method, path, port
    );
    if body.is_some() {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
    }
    req.push_str("\r\n");

    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("HTTP write header failed: {}", e))?;
    if !body_bytes.is_empty() {
        stream
            .write_all(body_bytes)
            .map_err(|e| format!("HTTP write body failed: {}", e))?;
    }
    let _ = stream.flush();

    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("HTTP read failed: {}", e))?;
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, resp_body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| "Malformed HTTP response (missing header separator)".to_string())?;
    let status: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    Ok((status, resp_body.to_string()))
}

pub fn detect_live_model(port: u16) -> Option<String> {
    let (status, body) = http_request(port, "GET", "/v1/models", None).ok()?;
    if status != 200 {
        return None;
    }
    let v: Value = serde_json::from_str(&body).ok()?;
    v.get("data")?
        .as_array()?
        .first()?
        .get("id")?
        .as_str()
        .map(|s| s.to_string())
}

fn print_harness_usage() {
    println!("Usage: versorc-moe harness <subcommand> [options]\n");
    println!("Subcommands:");
    println!("  list                                           List supported external coding harnesses & protocols");
    println!("  connect hermes [--port N] [--model M] [--launch]");
    println!("                                                 Configure Hermes Agent automatically for the active server");
    println!("  config <target> [--port N] [--model M]         Print ready-to-use drop-in configuration");
    println!("                                                 Targets: claude-code, opencode, hermes, cline, aider, continue");
    println!("  verify [--port N] [--model M]                  Run live 5-protocol harness verification against server\n");
}

/// Checks whether the `hermes` CLI binary is available on `PATH`.
pub fn hermes_cli_available() -> bool {
    std::process::Command::new("hermes")
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Configures Hermes Agent via its official `hermes config set` CLI to target a local VersorC server.
pub fn configure_hermes(port: u16, model: &str) -> Result<(), String> {
    if !hermes_cli_available() {
        return Err(
            "Hermes CLI ('hermes') was not found on PATH. Install Hermes Agent first, or run `versorc-moe harness config hermes` for manual config."
                .to_string(),
        );
    }
    let base_v1 = format!("http://127.0.0.1:{}/v1", port);
    let pairs = [
        ("model.provider", "custom"),
        ("model.base_url", base_v1.as_str()),
        ("model.default", model),
    ];
    for (k, v) in pairs {
        let out = std::process::Command::new("hermes")
            .args(["config", "set", k, v])
            .output()
            .map_err(|e| format!("Failed to invoke `hermes config set {}`: {}", k, e))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(format!(
                "`hermes config set {} {}` failed ({}): {}",
                k,
                v,
                out.status,
                stderr.trim()
            ));
        }
    }
    Ok(())
}

fn print_harness_list() {
    println!("\x1b[38;2;0;225;255m── VersorC Native Coding Harness Compatibility Matrix ──\x1b[0m\n");
    println!(
        "  {:<13} {:<26} {:<42}",
        "TARGET", "WIRE PROTOCOL", "META-ARCHITECTURAL ENGINE SYNERGY"
    );
    println!("  {}", "─".repeat(84));
    let rows = [
        (
            "claude-code",
            "Anthropic /v1/messages",
            "KV Prefix Pool (cache_read_input_tokens), count_tokens, llguidance tool_use",
        ),
        (
            "opencode",
            "OpenAI /v1/chat + Anthropic",
            "Streaming tool_calls, KV Prefix Pool, Zipf coding-expert VRAM pinning",
        ),
        (
            "hermes",
            "OpenAI /v1/chat + /api/chat",
            "Multi-slot KV isolation for sidecars/subagents, llguidance schema lock",
        ),
        (
            "cline",
            "OpenAI /v1/chat | Anthropic",
            "cached_tokens telemetry, developer role normalization, Dual-GPU Strata v2",
        ),
        (
            "aider",
            "OpenAI /v1/chat/completions",
            "Low-latency diff streaming (role delta first), KV reuse across repo maps",
        ),
        (
            "continue",
            "OpenAI /v1/chat + /v1/comp",
            "FIM tab autocomplete (/v1/completions) + Ollama /api/tags auto-discovery",
        ),
    ];
    for (name, proto, synergy) in rows {
        println!("  \x1b[1m{:<13}\x1b[0m {:<26} {}", name, proto, synergy);
    }
    println!("\nRun `versorc-moe harness config <target>` for copy-pasteable setup, or");
    println!("`versorc-moe harness verify --port 11434` to test a live `versorc-moe serve` instance.\n");
}

fn print_harness_config(target: &str, port: u16, model: &str) -> Result<(), String> {
    let base_root = format!("http://127.0.0.1:{}", port);
    let base_v1 = format!("http://127.0.0.1:{}/v1", port);
    match target.to_ascii_lowercase().as_str() {
        "claude-code" | "claude" => {
            println!("# Claude Code -> VersorC Native Anthropic /v1/messages + KV Prefix Pool");
            println!("export ANTHROPIC_BASE_URL=\"{}\"", base_root);
            println!("export ANTHROPIC_AUTH_TOKEN=\"versorc-local\"");
            println!("export ANTHROPIC_API_KEY=\"versorc-local\"");
            println!("export ANTHROPIC_MODEL=\"{}\"", model);
            println!("export ANTHROPIC_DEFAULT_HAIKU_MODEL=\"{}\"", model);
            println!("claude --model \"{}\"", model);
        }
        "opencode" => {
            println!("# OpenCode (`~/.config/opencode/opencode.json`)");
            let cfg = json!({
                "$schema": "https://opencode.ai/config.json",
                "provider": {
                    "versorc": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "VersorC Local Engine",
                        "options": {
                            "baseURL": base_v1,
                            "apiKey": "versorc-local"
                        },
                        "models": {
                            model: {
                                "name": format!("{} (VersorC Strata v2)", model),
                                "tool_call": true,
                                "limit": { "context": 8192, "output": 2048 }
                            }
                        }
                    }
                },
                "model": format!("versorc/{}", model)
            });
            println!("{}", serde_json::to_string_pretty(&cfg).unwrap());
        }
        "hermes" => {
            println!("# Hermes Agent — Automatic 1-Command Setup (Recommended)");
            println!("versorc-moe run granite-3b --hermes");
            println!("versorc-moe run qwen3-30b  --hermes");
            println!("# Or connect Hermes to an already running VersorC server:");
            println!("versorc-moe harness connect hermes --port {}", port);
            println!("\n# Manual Hermes CLI commands:");
            println!("hermes config set model.provider custom");
            println!("hermes config set model.base_url {}", base_v1);
            println!("hermes config set model.default {}", model);
            println!("hermes");
        }
        "cline" | "roo" | "roo-code" => {
            println!("# Cline / Roo Code Provider Settings");
            println!("API Provider: OpenAI Compatible  (or Anthropic with custom Base URL)");
            println!("Base URL:     {}  (Anthropic mode: {})", base_v1, base_root);
            println!("API Key:      versorc-local");
            println!("Model ID:     {}", model);
        }
        "aider" => {
            println!("# Aider CLI -> VersorC OpenAI /v1/chat/completions");
            println!("export OPENAI_API_BASE=\"{}\"", base_v1);
            println!("export OPENAI_API_KEY=\"versorc-local\"");
            println!("aider --model \"openai/{}\" --no-auto-commits", model);
        }
        "continue" => {
            println!("# Continue.dev (`~/.continue/config.yaml`)");
            println!("models:");
            println!("  - name: VersorC ({})", model);
            println!("    provider: openai");
            println!("    model: {}", model);
            println!("    apiBase: {}", base_v1);
            println!("    apiKey: versorc-local");
            println!("    roles: [chat, edit, apply, autocomplete]");
        }
        other => {
            return Err(format!(
                "Unknown harness target '{}'. Supported: claude-code, opencode, hermes, cline, aider, continue",
                other
            ));
        }
    }
    Ok(())
}

fn run_harness_verify(port: u16, model_override: Option<&str>) -> Result<(), String> {
    println!(
        "\x1b[38;2;0;225;255m── VersorC Live Harness Protocol & Meta-Architecture Verification (127.0.0.1:{}) ──\x1b[0m",
        port
    );
    let mut passed = 0usize;
    let total = 5usize;

    // 1. Model Discovery (/v1/models & /api/tags)
    let t1 = Instant::now();
    let (st_m, body_m) = http_request(port, "GET", "/v1/models", None)?;
    let (st_t, _) = http_request(port, "GET", "/api/tags", None)?;
    let model = model_override
        .map(|s| s.to_string())
        .or_else(|| {
            serde_json::from_str::<Value>(&body_m)
                .ok()
                .and_then(|v| v["data"][0]["id"].as_str().map(|s| s.to_string()))
        })
        .unwrap_or_else(|| "versorc-local".to_string());
    if st_m == 200 && st_t == 200 {
        passed += 1;
        println!(
            "  [PASS 1/5] Discovery (/v1/models + /api/tags)  | model={} | {:.1} ms",
            model,
            t1.elapsed().as_secs_f64() * 1e3
        );
    } else {
        println!(
            "  [FAIL 1/5] Discovery status: /v1/models={}, /api/tags={}",
            st_m, st_t
        );
    }

    // 2. OpenAI Streaming SSE + Multi-Turn KV Prefix Pool Reuse
    let shared_sys = "You are VersorC Harness Probe, a deterministic Rust engineering assistant. Always answer concisely in one short sentence.";
    let mut cached_turn2 = 0u64;
    let mut oai_tps = 0.0f64;
    let mut oai_ok = false;
    for turn in 0..2 {
        let user_q = if turn == 0 {
            "Define RAII in Rust in 8 words."
        } else {
            "Define ownership in Rust in 8 words."
        };
        let payload = json!({
            "model": model,
            "stream": true,
            "temperature": 0.0,
            "max_tokens": 24,
            "messages": [
                {"role": "developer", "content": shared_sys},
                {"role": "user", "content": user_q}
            ]
        });
        let (st, body) = http_request(
            port,
            "POST",
            "/v1/chat/completions",
            Some(&payload.to_string()),
        )?;
        let mut saw_done = false;
        let mut saw_text = false;
        for line in body.lines() {
            if let Some(rest) = line.strip_prefix("data:") {
                let d = rest.trim();
                if d == "[DONE]" {
                    saw_done = true;
                    continue;
                }
                if let Ok(ev) = serde_json::from_str::<Value>(d) {
                    if ev["choices"][0]["delta"]["content"]
                        .as_str()
                        .is_some_and(|s| !s.is_empty())
                    {
                        saw_text = true;
                    }
                    if let Some(c) = ev["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64() {
                        if turn == 1 {
                            cached_turn2 = c;
                        }
                    }
                    if let Some(tps) = ev["timings"]["predicted_per_second"].as_f64() {
                        oai_tps = tps;
                    }
                }
            }
        }
        if turn == 1 {
            oai_ok = st == 200 && saw_done && saw_text && cached_turn2 > 0;
        }
    }
    if oai_ok {
        passed += 1;
        println!(
            "  [PASS 2/5] OpenAI SSE + KV Prefix Pool + dev   | cached_tokens={} (turn 2) | {:.1} tok/s",
            cached_turn2, oai_tps
        );
    } else {
        println!(
            "  [FAIL 2/5] OpenAI SSE + KV Prefix Pool (cached_turn2={}, tps={:.1})",
            cached_turn2, oai_tps
        );
    }

    // 3. Grammar-Constrained OpenAI Tool Calling (`tool_choice: "required"`)
    let tc_payload = json!({
        "model": model,
        "stream": false,
        "temperature": 0.0,
        "max_tokens": 64,
        "tool_choice": "required",
        "tools": [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Reads a local file path",
                "parameters": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"]
                }
            }
        }],
        "messages": [
            {"role": "system", "content": "Call read_file on Cargo.toml."},
            {"role": "user", "content": "Read Cargo.toml right now."}
        ]
    });
    let (st_tc, body_tc) = http_request(
        port,
        "POST",
        "/v1/chat/completions",
        Some(&tc_payload.to_string()),
    )?;
    let tc_val: Value = serde_json::from_str(&body_tc).unwrap_or(Value::Null);
    let tc_reason = tc_val["choices"][0]["finish_reason"].as_str().unwrap_or("");
    let tc_name = tc_val["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
        .as_str()
        .unwrap_or("");
    let tc_args_ok = tc_val["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .is_some();
    if st_tc == 200 && tc_reason == "tool_calls" && tc_name == "read_file" && tc_args_ok {
        passed += 1;
        println!(
            "  [PASS 3/5] Grammar-Locked Tool Call (OpenAI)   | finish_reason=tool_calls | fn={} (valid JSON)",
            tc_name
        );
    } else {
        println!(
            "  [FAIL 3/5] Tool Call (status={}, reason={}, fn={}, args_ok={})",
            st_tc, tc_reason, tc_name, tc_args_ok
        );
    }

    // 4. Native Anthropic /v1/messages/count_tokens + /v1/messages Streaming SSE + Cache Read
    let ant_payload = json!({
        "model": model,
        "max_tokens": 24,
        "temperature": 0.0,
        "stream": true,
        "system": [{"type": "text", "text": shared_sys, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "Explain Vulkan compute shaders in 8 words."}]
    });
    let (st_cnt, body_cnt) = http_request(
        port,
        "POST",
        "/v1/messages/count_tokens",
        Some(&ant_payload.to_string()),
    )?;
    let counted_toks = serde_json::from_str::<Value>(&body_cnt)
        .ok()
        .and_then(|v| v["input_tokens"].as_u64())
        .unwrap_or(0);
    let (st_ant, body_ant) = http_request(
        port,
        "POST",
        "/v1/messages",
        Some(&ant_payload.to_string()),
    )?;
    let mut ant_start = false;
    let mut ant_delta = false;
    let mut ant_stop = false;
    let mut ant_cache_read = 0u64;
    let mut ant_tps = 0.0f64;
    for line in body_ant.lines() {
        if let Some(ev_name) = line.strip_prefix("event:") {
            match ev_name.trim() {
                "message_start" => ant_start = true,
                "content_block_delta" => ant_delta = true,
                "message_stop" => ant_stop = true,
                _ => {}
            }
        } else if let Some(rest) = line.strip_prefix("data:") {
            if let Ok(v) = serde_json::from_str::<Value>(rest.trim()) {
                if let Some(c) = v["message"]["usage"]["cache_read_input_tokens"].as_u64() {
                    ant_cache_read = c;
                }
                if let Some(tps) = v["timings"]["predicted_per_second"].as_f64() {
                    ant_tps = tps;
                }
            }
        }
    }
    if st_cnt == 200 && counted_toks > 0 && st_ant == 200 && ant_start && ant_delta && ant_stop {
        passed += 1;
        println!(
            "  [PASS 4/5] Anthropic /v1/messages + count_tok  | count={} | cache_read={} | {:.1} tok/s",
            counted_toks, ant_cache_read, ant_tps
        );
    } else {
        println!(
            "  [FAIL 4/5] Anthropic (cnt={}/{}, msg={}, start={}, delta={}, stop={})",
            st_cnt, counted_toks, st_ant, ant_start, ant_delta, ant_stop
        );
    }

    // 5. Ollama Native /api/chat Telemetry
    let ol_payload = json!({
        "model": model,
        "stream": false,
        "options": {"temperature": 0.0, "num_predict": 20},
        "messages": [{"role": "user", "content": "Say hello in 4 words."}]
    });
    let (st_ol, body_ol) = http_request(port, "POST", "/api/chat", Some(&ol_payload.to_string()))?;
    let ol_val: Value = serde_json::from_str(&body_ol).unwrap_or(Value::Null);
    let ol_done = ol_val["done"].as_bool().unwrap_or(false);
    let ol_eval = ol_val["eval_count"].as_u64().unwrap_or(0);
    let ol_dur = ol_val["eval_duration"].as_u64().unwrap_or(0);
    let ol_tps = if ol_dur > 0 {
        (ol_eval as f64) / (ol_dur as f64 * 1e-9)
    } else {
        0.0
    };
    if st_ol == 200 && ol_done && ol_eval > 0 && ol_dur > 0 {
        passed += 1;
        println!(
            "  [PASS 5/5] Ollama /api/chat Telemetry          | eval_count={} | {:.1} tok/s",
            ol_eval, ol_tps
        );
    } else {
        println!(
            "  [FAIL 5/5] Ollama /api/chat (status={}, done={}, eval={}, dur={})",
            st_ol, ol_done, ol_eval, ol_dur
        );
    }

    println!(
        "\n  Summary: {}/{} harness protocols verified live on http://127.0.0.1:{}",
        passed, total, port
    );
    if passed == total {
        Ok(())
    } else {
        Err(format!("Harness verification failed ({}/{})", passed, total))
    }
}

pub fn handle_harness(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_harness_usage();
        return Ok(());
    }

    let mut port: u16 = 11434;
    let mut model_override: Option<String> = None;
    let mut launch_after = false;
    let mut i = 1usize;
    let mut positional: Vec<&str> = Vec::new();
    while i < args.len() {
        match args[i].as_str() {
            "--port" | "-p" => {
                if let Some(v) = args.get(i + 1) {
                    port = v.parse::<u16>().map_err(|_| format!("Invalid port '{}'", v))?;
                    i += 2;
                    continue;
                }
            }
            "--model" | "-m" => {
                if let Some(v) = args.get(i + 1) {
                    model_override = Some(v.clone());
                    i += 2;
                    continue;
                }
            }
            "--launch" => {
                launch_after = true;
            }
            other => positional.push(other),
        }
        i += 1;
    }

    match args[0].as_str() {
        "list" => {
            print_harness_list();
            Ok(())
        }
        "connect" | "setup" => {
            let target = positional.first().copied().unwrap_or("hermes");
            if !target.eq_ignore_ascii_case("hermes") {
                return Err(format!(
                    "Automatic connect currently supports 'hermes'. For '{}', run: versorc-moe harness config {} --port {}",
                    target, target, port
                ));
            }
            let model = model_override
                .or_else(|| detect_live_model(port))
                .unwrap_or_else(|| "granite-3.1-3b-clifford4-dp4a".to_string());
            configure_hermes(port, &model)?;
            println!(
                "\x1b[32m[HARNESS] Hermes Agent configured -> http://127.0.0.1:{}/v1 (model: {})\x1b[0m",
                port, model
            );
            if launch_after {
                let status = std::process::Command::new("hermes")
                    .stdin(std::process::Stdio::inherit())
                    .stdout(std::process::Stdio::inherit())
                    .stderr(std::process::Stdio::inherit())
                    .status()
                    .map_err(|e| format!("Failed to launch `hermes`: {}", e))?;
                if !status.success() {
                    return Err(format!("`hermes` exited with status {}", status));
                }
            } else {
                println!("Run `hermes` to start your local agent session.");
            }
            Ok(())
        }
        "config" => {
            let target = positional
                .first()
                .copied()
                .ok_or_else(|| "Missing target. Example: versorc-moe harness config claude-code".to_string())?;
            let model = model_override
                .or_else(|| detect_live_model(port))
                .unwrap_or_else(|| "granite-3.1-3b-clifford4-dp4a".to_string());
            print_harness_config(target, port, &model)
        }
        "verify" => run_harness_verify(port, model_override.as_deref()),
        other => {
            print_harness_usage();
            Err(format!("Unknown harness subcommand '{}'", other))
        }
    }
}
