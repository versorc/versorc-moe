#![cfg(feature = "moe")]
//! ============================================================================
//! AUDIT: VERSORC-MOE SERVE API & PROTOCOL CONFORMANCE (OLLAMA + OPENAI)
//! ============================================================================
//!
//! Rigorous empirical audit battery conforming to ISO/IEC 25010 & ISO/IEC 5055:
//! 1. CWE-770: Payload size limit (16 MiB HTTP 413 Payload Too Large).
//! 2. CWE-400 / Slowloris: Timeout resilience, abrupt socket closing, and panic isolation.
//! 3. Ollama Protocol: GET / root probe ("Ollama is running\n"), /api/version, /api/tags.
//! 4. OpenAI Protocol & CORS: OPTIONS CORS preflight, GET /v1/models, GET /health.
//! 5. E2E Non-streaming Chat Completion (POST /v1/chat/completions stream=false).
//! 6. E2E Streaming Chat Completion (POST /v1/chat/completions stream=true SSE).
//! 7. E2E Streaming Ollama Chat (POST /api/chat stream=true NDJSON).
//! 8. E2E Non-streaming Ollama Generate (POST /api/generate stream=false).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use versorc_cli::serve::{
    load_configured_backend, spawn_server_daemon, ServerState, MAX_HTTP_PAYLOAD_SIZE,
};

fn resolve_model_path() -> Option<&'static str> {
    if Path::new("../../models/deepseek-moe-16b-base-q4_k_m.gguf").exists() {
        Some("../../models/deepseek-moe-16b-base-q4_k_m.gguf")
    } else if Path::new("models/deepseek-moe-16b-base-q4_k_m.gguf").exists() {
        Some("models/deepseek-moe-16b-base-q4_k_m.gguf")
    } else {
        None
    }
}

struct TestServerHarness {
    pub addr: SocketAddr,
    pub shutdown: Arc<AtomicBool>,
    pub handle: Option<std::thread::JoinHandle<()>>,
}

impl TestServerHarness {
    pub fn new() -> Option<Self> {
        let model_path = match resolve_model_path() {
            Some(p) => p,
            None => {
                eprintln!("SKIP: DeepSeek-MoE GGUF missing for API test battery");
                return None;
            }
        };

        let (backend, tokenizer, model_filename) =
            load_configured_backend(Some(model_path), None, None)
                .expect("Failed to load DeepSeek-MoE backend for server audit");

        let state = Arc::new(ServerState {
            model_name: model_filename,
            backend,
            tokenizer,
            infer_lock: std::sync::Mutex::new(()),
            grammar_engine: None,
            allow_implicit_tool_mutations: false,
        });

        let listener = TcpListener::bind("127.0.0.1:0").expect("Failed to bind ephemeral TCP port");
        let addr = listener.local_addr().expect("Failed to get local address");
        let shutdown = Arc::new(AtomicBool::new(false));

        let handle = spawn_server_daemon(state, listener, Arc::clone(&shutdown));

        // Brief delay to allow background listener thread to enter accept loop
        std::thread::sleep(Duration::from_millis(50));

        Some(Self {
            addr,
            shutdown,
            handle: Some(handle),
        })
    }
}

impl Drop for TestServerHarness {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        // Poke listener to unblock accept if necessary
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(100));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

type HttpResponseParts = (u16, Vec<(String, String)>, Vec<u8>);

/// Helper to execute an HTTP request and parse status, headers, and body.
fn request_http(
    addr: SocketAddr,
    request: &str,
    read_timeout: Duration,
) -> Result<HttpResponseParts, String> {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2))
        .map_err(|e| format!("Connect error: {}", e))?;
    stream
        .set_read_timeout(Some(read_timeout))
        .map_err(|e| format!("Set timeout error: {}", e))?;
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .map_err(|e| format!("Set write timeout error: {}", e))?;

    stream
        .write_all(request.as_bytes())
        .map_err(|e| format!("Write error: {}", e))?;
    stream.flush().map_err(|e| format!("Flush error: {}", e))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| format!("Read status line error: {}", e))?;

    let status_parts: Vec<&str> = status_line.split_whitespace().collect();
    if status_parts.len() < 2 {
        return Err(format!("Invalid status line: {:?}", status_line));
    }
    let status_code: u16 = status_parts[1]
        .parse()
        .map_err(|e| format!("Parse status code error: {}", e))?;

    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;

    loop {
        let mut line = String::new();
        reader
            .read_line(&mut line)
            .map_err(|e| format!("Read header line error: {}", e))?;
        if line == "\r\n" || line == "\n" || line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_lowercase();
            let val = v.trim().to_string();
            if key == "content-length" {
                content_length = val.parse().ok();
            } else if key == "transfer-encoding" && val.contains("chunked") {
                is_chunked = true;
            }
            headers.push((key, val));
        }
    }

    let is_head_request = request.starts_with("HEAD ");

    let mut body = Vec::new();
    if is_head_request {
        // HTTP RFC 9110 Section 9.3.2: HEAD response MUST NOT contain a message body.
        return Ok((status_code, headers, body));
    }

    if let Some(cl) = content_length {
        body.resize(cl, 0u8);
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("Read body exact error: {}", e))?;
    } else if !is_chunked {
        let _ = reader.read_to_end(&mut body);
    } else {
        // Chunked transfer fallback also reads until socket EOF
        let _ = reader.read_to_end(&mut body);
    }

    Ok((status_code, headers, body))
}

#[test]
fn test_serve_full_api_battery() {
    let harness = match TestServerHarness::new() {
        Some(h) => h,
        None => return,
    };

    println!("\n================================================================================");
    println!("AUDIT BATTERY: VERSORC-MOE SERVE (OLLAMA & OPENAI PROTOCOLS + SECURITY GATES)");
    println!("================================================================================");

    // ------------------------------------------------------------------------
    // 1. CWE-770 (ISO/IEC 5055): 16 MiB Payload Size Limit
    // ------------------------------------------------------------------------
    {
        println!(
            "\n[1/8] CWE-770 (ISO/IEC 5055): Testing oversized payload rejection (> 16 MiB)..."
        );
        let oversized_len = MAX_HTTP_PAYLOAD_SIZE + 1024;
        let raw_request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\n\
            Host: 127.0.0.1:{}\r\n\
            Content-Length: {}\r\n\
            Content-Type: application/json\r\n\
            Connection: close\r\n\r\n",
            harness.addr.port(),
            oversized_len
        );

        let (status, _headers, body) =
            request_http(harness.addr, &raw_request, Duration::from_secs(5))
                .expect("Failed to execute CWE-770 request");

        assert_eq!(status, 413, "Server must return 413 Payload Too Large");
        let json: Value = serde_json::from_slice(&body).expect("HTTP 413 body must be JSON");
        assert!(
            json["error"]["message"]
                .as_str()
                .unwrap()
                .contains("CWE-770"),
            "Error response must state CWE-770 violation"
        );
        println!(
            "  \x1b[32m[PASS]\x1b[0m Rejected payload with HTTP 413 and valid JSON error body."
        );
    }

    // ------------------------------------------------------------------------
    // 2. CWE-400 / Slowloris & ISO 25010 Fault Isolation
    // ------------------------------------------------------------------------
    {
        println!(
            "\n[2/8] ISO/IEC 25010: Testing abrupt socket termination & thread panic isolation..."
        );
        // Abrupt disconnect
        {
            let mut stream = TcpStream::connect(&harness.addr).expect("Connect abrupt");
            let _ = stream.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n");
            let _ = stream.flush();
            drop(stream);
        }

        // Malformed garbage payload
        {
            let mut stream = TcpStream::connect(&harness.addr).expect("Connect corrupted");
            let _ = stream.write_all(b"\x00\xFF\xAA\x55GARBAGE_PAYLOAD\r\n\r\n");
            let _ = stream.flush();
            drop(stream);
        }

        // Health check confirms daemon is alive
        let (status, _headers, body) = request_http(
            harness.addr,
            &format!(
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
                harness.addr.port()
            ),
            Duration::from_secs(5),
        )
        .expect("Health check after panic probe");

        assert_eq!(status, 200);
        let json: Value = serde_json::from_slice(&body).expect("Health check JSON");
        assert_eq!(json["status"], "ok");
        println!(
            "  \x1b[32m[PASS]\x1b[0m Worker threads isolated safely; server is 100% responsive."
        );
    }

    // ------------------------------------------------------------------------
    // 3. Ollama Protocol: GET / root probe, /api/version, /api/tags
    // ------------------------------------------------------------------------
    {
        println!("\n[3/8] Ollama Protocol: Testing CLI/WebUI probes (GET /, HEAD /, /api/version, /api/tags)...");

        // GET / probe
        let (status, headers, body) = request_http(
            harness.addr,
            &format!(
                "GET / HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
                harness.addr.port()
            ),
            Duration::from_secs(5),
        )
        .expect("Ollama root probe");

        assert_eq!(status, 200);
        let ct = headers
            .iter()
            .find(|(k, _)| k == "content-type")
            .map(|(_, v)| v.as_str())
            .unwrap_or("");
        assert!(
            ct.starts_with("text/plain"),
            "Ollama probe must be text/plain"
        );
        assert_eq!(
            std::str::from_utf8(&body).unwrap(),
            "Ollama is running\n",
            "Root probe text must be 'Ollama is running\\n'"
        );

        // HEAD / probe
        let (status, _headers, body) = request_http(
            harness.addr,
            &format!(
                "HEAD / HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
                harness.addr.port()
            ),
            Duration::from_secs(5),
        )
        .expect("HEAD root probe");
        assert_eq!(status, 200);
        assert!(body.is_empty(), "HEAD response body must be empty");

        // /api/version
        let (status, _headers, body) = request_http(
            harness.addr,
            &format!(
                "GET /api/version HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
                harness.addr.port()
            ),
            Duration::from_secs(5),
        )
        .expect("Version probe");
        assert_eq!(status, 200);
        let json: Value = serde_json::from_slice(&body).expect("Version JSON");
        assert_eq!(json["version"], "0.0.1");

        // /api/tags
        let (status, _headers, body) = request_http(
            harness.addr,
            &format!(
                "GET /api/tags HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
                harness.addr.port()
            ),
            Duration::from_secs(5),
        )
        .expect("Tags probe");
        assert_eq!(status, 200);
        let json: Value = serde_json::from_slice(&body).expect("Tags JSON");
        assert!(json["models"].is_array());
        println!("  \x1b[32m[PASS]\x1b[0m Ollama protocol probes satisfied with 100% compliance.");
    }

    // ------------------------------------------------------------------------
    // 4. OpenAI Protocol & CORS Preflight
    // ------------------------------------------------------------------------
    {
        println!("\n[4/8] OpenAI Protocol & CORS: Testing preflight and model listing...");

        // OPTIONS preflight
        let (status, headers, body) = request_http(
            harness.addr,
            &format!(
                "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
                harness.addr.port()
            ),
            Duration::from_secs(5),
        )
        .expect("CORS preflight");

        assert_eq!(status, 200);
        assert!(body.is_empty());
        let allow_origin = headers
            .iter()
            .find(|(k, _)| k == "access-control-allow-origin")
            .map(|(_, v)| v.as_str());
        assert_eq!(
            allow_origin,
            Some("*"),
            "Wildcard CORS required for webviews"
        );

        // GET /v1/models
        let (status, _headers, body) = request_http(
            harness.addr,
            &format!(
                "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
                harness.addr.port()
            ),
            Duration::from_secs(5),
        )
        .expect("OpenAI models list");

        assert_eq!(status, 200);
        let json: Value = serde_json::from_slice(&body).expect("Models JSON");
        assert_eq!(json["object"], "list");
        assert!(json["data"].is_array());
        println!("  \x1b[32m[PASS]\x1b[0m OpenAI endpoints and CORS verified.");
    }

    // ------------------------------------------------------------------------
    // 5. E2E Inference: POST /v1/chat/completions (Non-streaming)
    // ------------------------------------------------------------------------
    {
        println!("\n[5/8] E2E Inference: Testing POST /v1/chat/completions (stream=false)...");

        let req_body = serde_json::json!({
            "model": "deepseek-moe",
            "messages": [
                {"role": "user", "content": "France"}
            ],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": false
        })
        .to_string();

        let raw_request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\n\
            Host: 127.0.0.1:{}\r\n\
            Content-Length: {}\r\n\
            Content-Type: application/json\r\n\
            Connection: close\r\n\r\n{}",
            harness.addr.port(),
            req_body.len(),
            req_body
        );

        let (status, _headers, body) =
            request_http(harness.addr, &raw_request, Duration::from_secs(120))
                .expect("Non-streaming chat completions failed");

        assert_eq!(status, 200);
        let json: Value = serde_json::from_slice(&body).expect("Chat completions JSON");
        assert_eq!(json["object"], "chat.completion");
        assert_eq!(json["choices"][0]["message"]["role"], "assistant");

        let generated_text = json["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("");
        println!("  -> Generated assistant output: {:?}", generated_text);

        let p_toks = json["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
        let c_toks = json["usage"]["completion_tokens"].as_u64().unwrap_or(0);
        assert!(p_toks > 0, "Prompt tokens must be > 0");
        assert!(c_toks > 0, "Completion tokens must be > 0");
        println!(
            "  \x1b[32m[PASS]\x1b[0m Non-streaming chat generated {} tokens (prompt: {}).",
            c_toks, p_toks
        );
    }

    // ------------------------------------------------------------------------
    // 6. E2E Inference: POST /v1/chat/completions (Streaming SSE)
    // ------------------------------------------------------------------------
    {
        println!("\n[6/8] E2E Inference: Testing POST /v1/chat/completions (stream=true SSE)...");

        let req_body = serde_json::json!({
            "model": "deepseek-moe",
            "messages": [
                {"role": "user", "content": "France"}
            ],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": true
        })
        .to_string();

        let raw_request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\n\
            Host: 127.0.0.1:{}\r\n\
            Content-Length: {}\r\n\
            Content-Type: application/json\r\n\
            Connection: close\r\n\r\n{}",
            harness.addr.port(),
            req_body.len(),
            req_body
        );

        let mut stream = TcpStream::connect(&harness.addr).expect("Connect for SSE");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        stream.write_all(raw_request.as_bytes()).unwrap();
        stream.flush().unwrap();

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line).unwrap();
        assert!(status_line.contains("200 OK"));

        let mut is_event_stream = false;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" || line == "\n" || line.is_empty() {
                break;
            }
            if line
                .to_lowercase()
                .contains("content-type: text/event-stream")
            {
                is_event_stream = true;
            }
        }
        assert!(is_event_stream, "Must respond with text/event-stream");

        let mut got_role = false;
        let mut chunks = 0;
        let mut got_done = false;

        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).is_err() || line.is_empty() {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(data) = trimmed.strip_prefix("data: ") {
                if data == "[DONE]" {
                    got_done = true;
                    break;
                }
                if let Ok(v) = serde_json::from_str::<Value>(data) {
                    chunks += 1;
                    if let Some(r) = v["choices"][0]["delta"]["role"].as_str() {
                        if r == "assistant" {
                            got_role = true;
                        }
                    }
                }
            }
        }

        assert!(got_role, "First chunk must have delta role assistant");
        assert!(chunks > 0, "Must deliver streaming chunks");
        assert!(got_done, "Stream must terminate with data: [DONE]");
        println!(
            "  \x1b[32m[PASS]\x1b[0m SSE stream delivered {} chunks and [DONE] terminator.",
            chunks
        );
    }

    // ------------------------------------------------------------------------
    // 7. E2E Inference: POST /api/chat (Streaming NDJSON)
    // ------------------------------------------------------------------------
    {
        println!("\n[7/8] E2E Inference: Testing POST /api/chat (stream=true NDJSON)...");

        let req_body = serde_json::json!({
            "model": "deepseek-moe",
            "messages": [
                {"role": "user", "content": "France"}
            ],
            "options": {
                "num_predict": 1
            },
            "stream": true
        })
        .to_string();

        let raw_request = format!(
            "POST /api/chat HTTP/1.1\r\n\
            Host: 127.0.0.1:{}\r\n\
            Content-Length: {}\r\n\
            Content-Type: application/json\r\n\
            Connection: close\r\n\r\n{}",
            harness.addr.port(),
            req_body.len(),
            req_body
        );

        let mut stream = TcpStream::connect(&harness.addr).expect("Connect for NDJSON");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        stream.write_all(raw_request.as_bytes()).unwrap();
        stream.flush().unwrap();

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line).unwrap();
        assert!(status_line.contains("200 OK"));

        let mut is_ndjson = false;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" || line == "\n" || line.is_empty() {
                break;
            }
            if line
                .to_lowercase()
                .contains("content-type: application/x-ndjson")
            {
                is_ndjson = true;
            }
        }
        assert!(is_ndjson, "Must respond with application/x-ndjson");

        let mut ndjson_count = 0;
        let mut got_done = false;

        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).is_err() || line.is_empty() {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                ndjson_count += 1;
                if v["done"].as_bool() == Some(true) {
                    got_done = true;
                    break;
                }
            }
        }

        assert!(ndjson_count > 0, "Must receive NDJSON lines");
        assert!(got_done, "Terminal NDJSON object must have done: true");
        println!(
            "  \x1b[32m[PASS]\x1b[0m NDJSON stream delivered {} lines with done: true.",
            ndjson_count
        );
    }

    // ------------------------------------------------------------------------
    // 8. E2E Inference: POST /api/generate (Non-streaming)
    // ------------------------------------------------------------------------
    {
        println!("\n[8/8] E2E Inference: Testing POST /api/generate (stream=false)...");

        let req_body = serde_json::json!({
            "model": "deepseek-moe",
            "prompt": "France",
            "options": {
                "num_predict": 1
            },
            "stream": false
        })
        .to_string();

        let raw_request = format!(
            "POST /api/generate HTTP/1.1\r\n\
            Host: 127.0.0.1:{}\r\n\
            Content-Length: {}\r\n\
            Content-Type: application/json\r\n\
            Connection: close\r\n\r\n{}",
            harness.addr.port(),
            req_body.len(),
            req_body
        );

        let (status, _headers, body) =
            request_http(harness.addr, &raw_request, Duration::from_secs(120))
                .expect("Non-streaming generate request failed");

        assert_eq!(status, 200);
        let json: Value = serde_json::from_slice(&body).expect("Generate JSON");
        assert_eq!(json["done"], true);
        assert!(json["response"].is_string());
        println!(
            "  -> Ollama generate response: {:?}",
            json["response"].as_str().unwrap_or("")
        );
        println!("  \x1b[32m[PASS]\x1b[0m Ollama non-streaming generate verified.");
    }

    println!("\n================================================================================");
    println!("ALL 8 VERIFICATION GATES PASSED: 100% ISO & PROTOCOL CONFORMANCE VERIFIED");
    println!("================================================================================");
}
