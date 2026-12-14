// ============================================================================
// AUDIT 18: ENDPOINT CONNECTION, REAL-TIME THROUGHPUT & PROTOCOL MONITOR
// License: Apache-2.0
// Hardware Integrity: Empirical Verification Only, Real Silicon Execution
// ============================================================================

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

/// Metrics gathered during an empirical endpoint evaluation probe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EndpointProbeMetrics {
    pub endpoint_url: String,
    pub is_online: bool,
    pub http_status: u16,
    pub model_id: String,
    pub health_rtt_ms: f64,
    pub ttft_ms: f64,
    pub total_time_ms: f64,
    pub prompt_tokens_est: usize,
    pub completion_tokens: usize,
    pub tokens_per_sec: f64,
    pub mean_itl_ms: f64,
    pub min_itl_ms: f64,
    pub max_itl_ms: f64,
    pub jitter_ms: f64,
    pub stream_protocol_ok: bool,
    pub sample_text: String,
}

impl EndpointProbeMetrics {
    pub fn empty(endpoint_url: &str) -> Self {
        Self {
            endpoint_url: endpoint_url.to_string(),
            is_online: false,
            http_status: 0,
            model_id: "unknown".to_string(),
            health_rtt_ms: 0.0,
            ttft_ms: 0.0,
            total_time_ms: 0.0,
            prompt_tokens_est: 0,
            completion_tokens: 0,
            tokens_per_sec: 0.0,
            mean_itl_ms: 0.0,
            min_itl_ms: 0.0,
            max_itl_ms: 0.0,
            jitter_ms: 0.0,
            stream_protocol_ok: false,
            sample_text: String::new(),
        }
    }
}

/// Configuration options for the endpoint monitor.
#[derive(Debug, Clone)]
pub struct EndpointMonitorConfig {
    pub host: String,
    pub port: u16,
    pub model: Option<String>,
    pub prompt: String,
    pub max_tokens: usize,
    pub timeout: Duration,
    pub stream: bool,
}

impl Default for EndpointMonitorConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 11434,
            model: None,
            prompt: "Explain the greenhouse effect in two concise paragraphs.".to_string(),
            max_tokens: 128,
            timeout: Duration::from_secs(10),
            stream: true,
        }
    }
}

type RawHttpResponse = (u16, Vec<(String, String)>, Vec<u8>);

/// Sends a low-level HTTP/1.1 request via raw TCP and returns the headers and raw body.
fn raw_http_request(
    host: &str,
    port: u16,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&[u8]>,
    timeout: Duration,
) -> Result<RawHttpResponse, String> {
    let addr = format!("{}:{}", host, port);
    let mut stream = TcpStream::connect_timeout(
        &addr
            .parse()
            .map_err(|e| format!("Invalid socket address {}: {}", addr, e))?,
        timeout,
    )
    .map_err(|e| format!("TCP connection to {} failed: {}", addr, e))?;

    stream
        .set_read_timeout(Some(timeout))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|e| e.to_string())?;

    let mut req_str = format!(
        "{} {} HTTP/1.1\r\nHost: {}:{}\r\n",
        method, path, host, port
    );
    for (k, v) in headers {
        req_str.push_str(&format!("{}: {}\r\n", k, v));
    }
    if let Some(b) = body {
        req_str.push_str(&format!("Content-Length: {}\r\n", b.len()));
    } else if method == "POST" {
        req_str.push_str("Content-Length: 0\r\n");
    }
    req_str.push_str("Connection: close\r\n\r\n");

    stream
        .write_all(req_str.as_bytes())
        .map_err(|e| format!("Write failed: {}", e))?;
    if let Some(b) = body {
        stream
            .write_all(b)
            .map_err(|e| format!("Write body failed: {}", e))?;
    }
    stream.flush().map_err(|e| format!("Flush failed: {}", e))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| format!("Failed to read status line: {}", e))?;

    let parts: Vec<&str> = status_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(format!("Malformed HTTP status line: {:?}", status_line));
    }
    let status_code: u16 = parts[1]
        .parse()
        .map_err(|e| format!("Invalid status code: {}", e))?;

    let mut resp_headers = Vec::new();
    let mut content_length: Option<usize> = None;
    loop {
        let mut header_line = String::new();
        reader
            .read_line(&mut header_line)
            .map_err(|e| format!("Header read failed: {}", e))?;
        let trimmed = header_line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some(idx) = trimmed.find(':') {
            let key = trimmed[..idx].trim().to_lowercase();
            let val = trimmed[idx + 1..].trim().to_string();
            if key == "content-length" {
                content_length = val.parse().ok();
            }
            resp_headers.push((key, val));
        }
    }

    let mut resp_body = Vec::new();
    if let Some(cl) = content_length {
        resp_body.resize(cl, 0);
        reader
            .read_exact(&mut resp_body)
            .map_err(|e| format!("Read body exact failed: {}", e))?;
    } else {
        reader
            .read_to_end(&mut resp_body)
            .map_err(|e| format!("Read body to end failed: {}", e))?;
    }

    Ok((status_code, resp_headers, resp_body))
}

/// Executes a health probe against GET /health and GET /v1/models.
pub fn probe_endpoint_health(
    host: &str,
    port: u16,
    timeout: Duration,
) -> Result<(f64, String), String> {
    let t0 = Instant::now();
    let (code, _, _) = raw_http_request(host, port, "GET", "/health", &[], None, timeout)?;
    let rtt = t0.elapsed().as_secs_f64() * 1000.0;
    if code != 200 {
        return Err(format!("GET /health returned HTTP {}", code));
    }

    // Discover active model
    let (m_code, _, m_body) =
        raw_http_request(host, port, "GET", "/v1/models", &[], None, timeout)?;
    let mut model_name = "unknown".to_string();
    if m_code == 200 {
        if let Ok(v) = serde_json::from_slice::<Value>(&m_body) {
            if let Some(arr) = v.get("data").and_then(|d| d.as_array()) {
                if let Some(first) = arr.first() {
                    if let Some(id) = first.get("id").and_then(|i| i.as_str()) {
                        model_name = id.to_string();
                    }
                }
            }
        }
    }

    Ok((rtt, model_name))
}

/// Executes an empirical chat completions probe measuring TTFT, throughput, and ITL metrics in real-time.
pub fn run_endpoint_probe(cfg: &EndpointMonitorConfig) -> Result<EndpointProbeMetrics, String> {
    let endpoint_url = format!("http://{}:{}/v1/chat/completions", cfg.host, cfg.port);
    let mut metrics = EndpointProbeMetrics::empty(&endpoint_url);

    // 1. Health check & model discovery
    let (health_rtt, discovered_model) = probe_endpoint_health(&cfg.host, cfg.port, cfg.timeout)?;
    metrics.is_online = true;
    metrics.health_rtt_ms = health_rtt;
    metrics.model_id = cfg.model.clone().unwrap_or(discovered_model);

    // 2. Prepare OpenAI Chat payload
    let payload = json!({
        "model": metrics.model_id,
        "messages": [
            {"role": "user", "content": cfg.prompt}
        ],
        "max_tokens": cfg.max_tokens,
        "temperature": 0.2,
        "stream": cfg.stream
    });
    let payload_bytes = serde_json::to_vec(&payload).map_err(|e| e.to_string())?;

    // 3. Connect via low-level TCP
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let mut stream = TcpStream::connect_timeout(
        &addr
            .parse()
            .map_err(|e| format!("Invalid address {}: {}", addr, e))?,
        cfg.timeout,
    )
    .map_err(|e| format!("Connect to {} failed: {}", addr, e))?;

    stream
        .set_read_timeout(Some(cfg.timeout))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(cfg.timeout))
        .map_err(|e| e.to_string())?;

    let req_headers = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        cfg.host, cfg.port, payload_bytes.len()
    );

    let t_send = Instant::now();
    stream
        .write_all(req_headers.as_bytes())
        .map_err(|e| e.to_string())?;
    stream
        .write_all(&payload_bytes)
        .map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| format!("Failed to read status: {}", e))?;

    let parts: Vec<&str> = status_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(format!("Malformed status: {:?}", status_line));
    }
    metrics.http_status = parts[1].parse().unwrap_or(0);
    if metrics.http_status != 200 {
        return Err(format!(
            "HTTP {} from endpoint: {}",
            metrics.http_status, status_line
        ));
    }

    // Read headers until double newline
    let mut is_sse = false;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if trimmed.to_lowercase().starts_with("content-type:")
            && trimmed.contains("text/event-stream")
        {
            is_sse = true;
        }
    }

    if cfg.stream && !is_sse {
        return Err(
            "Requested stream=true but server did not return Content-Type: text/event-stream"
                .to_string(),
        );
    }

    if cfg.stream {
        // SSE streaming loop
        let mut first_token_instant: Option<Instant> = None;
        let mut token_instants: Vec<Instant> = Vec::new();
        let mut stream_buffer = String::new();
        let mut line = String::new();

        while reader.read_line(&mut line).is_ok() {
            if line.is_empty() {
                break;
            }
            let trimmed = line.trim();
            if let Some(data) = trimmed.strip_prefix("data: ") {
                if data == "[DONE]" {
                    metrics.stream_protocol_ok = true;
                    break;
                }
                if let Ok(chunk) = serde_json::from_str::<Value>(data) {
                    if let Some(choices) = chunk.get("choices").and_then(|c| c.as_array()) {
                        if let Some(first) = choices.first() {
                            if let Some(delta) = first.get("delta") {
                                if let Some(content) = delta.get("content").and_then(|c| c.as_str())
                                {
                                    let now = Instant::now();
                                    if first_token_instant.is_none() {
                                        first_token_instant = Some(now);
                                        metrics.ttft_ms =
                                            now.duration_since(t_send).as_secs_f64() * 1000.0;
                                    }
                                    token_instants.push(now);
                                    stream_buffer.push_str(content);
                                }
                            }
                        }
                    }
                }
            }
            line.clear();
        }

        let total_dur = t_send.elapsed();
        metrics.total_time_ms = total_dur.as_secs_f64() * 1000.0;
        metrics.completion_tokens = token_instants.len();
        metrics.sample_text = stream_buffer;

        // Compute decode throughput (tok/s) over decode phase: (completion_tokens - 1) / (t_last - t_first)
        if token_instants.len() >= 2 {
            let t_first = token_instants.first().unwrap();
            let t_last = token_instants.last().unwrap();
            let decode_sec = t_last.duration_since(*t_first).as_secs_f64();
            if decode_sec > 0.0 {
                metrics.tokens_per_sec = (token_instants.len() - 1) as f64 / decode_sec;
            }

            // Compute Inter-Token Latencies (ITLs)
            let mut itls = Vec::new();
            for i in 1..token_instants.len() {
                let itl_ms = token_instants[i]
                    .duration_since(token_instants[i - 1])
                    .as_secs_f64()
                    * 1000.0;
                itls.push(itl_ms);
            }

            if !itls.is_empty() {
                metrics.min_itl_ms = itls.iter().cloned().fold(f64::INFINITY, f64::min);
                metrics.max_itl_ms = itls.iter().cloned().fold(0.0, f64::max);
                let sum: f64 = itls.iter().sum();
                let mean = sum / itls.len() as f64;
                metrics.mean_itl_ms = mean;

                let var: f64 =
                    itls.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / itls.len() as f64;
                metrics.jitter_ms = var.sqrt();
            }
        } else if token_instants.len() == 1 {
            metrics.tokens_per_sec = 1.0 / (metrics.total_time_ms / 1000.0);
            metrics.mean_itl_ms = metrics.total_time_ms;
        }
    } else {
        // Non-streaming body read
        let mut body = Vec::new();
        reader.read_to_end(&mut body).map_err(|e| e.to_string())?;
        metrics.total_time_ms = t_send.elapsed().as_secs_f64() * 1000.0;
        if let Ok(v) = serde_json::from_slice::<Value>(&body) {
            metrics.stream_protocol_ok = true;
            if let Some(choices) = v.get("choices").and_then(|c| c.as_array()) {
                if let Some(first) = choices.first() {
                    if let Some(msg) = first.get("message") {
                        if let Some(content) = msg.get("content").and_then(|c| c.as_str()) {
                            metrics.sample_text = content.to_string();
                        }
                    }
                }
            }
            if let Some(usage) = v.get("usage") {
                metrics.completion_tokens = usage
                    .get("completion_tokens")
                    .and_then(|u| u.as_u64())
                    .unwrap_or(0) as usize;
            }
            if metrics.total_time_ms > 0.0 && metrics.completion_tokens > 0 {
                metrics.tokens_per_sec =
                    metrics.completion_tokens as f64 / (metrics.total_time_ms / 1000.0);
            }
        }
    }

    Ok(metrics)
}

/// Runs a formatted terminal benchmark probe against the target server endpoint.
pub fn run_endpoint_audit(
    host: &str,
    port: u16,
    max_tokens: usize,
) -> Result<EndpointProbeMetrics, String> {
    println!("\x1b[38;2;0;225;255m[AUDIT 18] Probing VersorC Server Endpoint at http://{}:{}/v1 ...\x1b[0m", host, port);
    let cfg = EndpointMonitorConfig {
        host: host.to_string(),
        port,
        model: None,
        prompt: "Why is the sky blue? Answer in one short paragraph.".to_string(),
        max_tokens,
        timeout: Duration::from_secs(15),
        stream: true,
    };

    let metrics = run_endpoint_probe(&cfg)?;

    println!("\x1b[32m══════════════════════════════════════════════════════════════════════════════\x1b[0m");
    println!("  VERSORC ENDPOINT BENCHMARK & PROTOCOL VERIFICATION REPORT");
    println!("\x1b[32m══════════════════════════════════════════════════════════════════════════════\x1b[0m");
    println!("  * Endpoint URL:         {}", metrics.endpoint_url);
    println!(
        "  * Server Status:        Online (HTTP {})",
        metrics.http_status
    );
    println!("  * Active Model:         {}", metrics.model_id);
    println!("  * Health Ping (RTT):    {:.2} ms", metrics.health_rtt_ms);
    println!("  * Time To First Token:  {:.2} ms (TTFT)", metrics.ttft_ms);
    println!(
        "  * Decode Throughput:    \x1b[1;32m{:.2} tokens/sec\x1b[0m",
        metrics.tokens_per_sec
    );
    println!(
        "  * Completion Tokens:    {} tokens generated",
        metrics.completion_tokens
    );
    println!(
        "  * Total Duration:       {:.2} ms ({:.2} s)",
        metrics.total_time_ms,
        metrics.total_time_ms / 1000.0
    );
    println!(
        "  * Inter-Token Latency:  mean={:.2} ms | min={:.2} ms | max={:.2} ms",
        metrics.mean_itl_ms, metrics.min_itl_ms, metrics.max_itl_ms
    );
    println!("  * Stream Jitter (std):  {:.2} ms", metrics.jitter_ms);
    println!(
        "  * SSE Wire Protocol:    {}",
        if metrics.stream_protocol_ok {
            "VALIDATED (data: [DONE] received)"
        } else {
            "INCOMPLETE"
        }
    );
    println!(
        "  * Output Sample:\n    \"{}\"",
        metrics.sample_text.trim().replace('\n', "\n    ")
    );
    println!("\x1b[32m══════════════════════════════════════════════════════════════════════════════\x1b[0m\n");

    Ok(metrics)
}

/// Continuous live monitoring loop that queries the endpoint at a fixed interval and displays real-time metrics.
pub fn run_endpoint_live_monitor(
    host: &str,
    port: u16,
    interval_secs: u64,
    max_tokens: usize,
) -> Result<(), String> {
    println!("\x1b[2J\x1b[H"); // Clear screen
    println!("\x1b[38;2;0;225;255m╔══════════════════════════════════════════════════════════════════════════════╗\x1b[0m");
    println!("\x1b[38;2;0;225;255m║  VERSORC REAL-TIME ENDPOINT & THROUGHPUT MONITOR (ISO 25010)                 ║\x1b[0m");
    println!("\x1b[38;2;0;225;255m║  Target: http://{:<16}:{:<5} | Interval: {:<2}s | Press [Ctrl+C] to Exit     ║\x1b[0m", host, port, interval_secs);
    println!("\x1b[38;2;0;225;255m╚══════════════════════════════════════════════════════════════════════════════╝\x1b[0m\n");

    println!(
        "┌──────────┬────────┬──────────┬──────────┬──────────┬──────────┬──────────┬─────────┐"
    );
    println!(
        "│ Time     │ Status │ Model    │ TTFT(ms) │ Tok/Sec  │ Tokens   │ Lat(ms)  │ Jitter  │"
    );
    println!(
        "├──────────┼────────┼──────────┼──────────┼──────────┼──────────┼──────────┼─────────┤"
    );

    let cfg = EndpointMonitorConfig {
        host: host.to_string(),
        port,
        model: None,
        prompt: "Say 'VersorC streaming operational' in 4 words.".to_string(),
        max_tokens,
        timeout: Duration::from_secs(10),
        stream: true,
    };

    let mut _cycle = 0usize;
    loop {
        _cycle += 1;
        let t_now = chrono::Local::now().format("%H:%M:%S").to_string();
        match run_endpoint_probe(&cfg) {
            Ok(m) => {
                let model_trunc = if m.model_id.len() > 8 {
                    &m.model_id[..8]
                } else {
                    &m.model_id
                };
                println!(
                    "│ {} │ \x1b[32mOK 200\x1b[0m │ {:<8} │ {:>8.1} │ \x1b[1;32m{:>8.1}\x1b[0m │ {:>8} │ {:>8.1} │ {:>6.2}ms │",
                    t_now, model_trunc, m.ttft_ms, m.tokens_per_sec, m.completion_tokens, m.total_time_ms, m.jitter_ms
                );
            }
            Err(e) => {
                println!(
                    "│ {} │ \x1b[31mFAIL\x1b[0m   │ offline  │        - │        - │        - │        - │       - │ -> {}",
                    t_now, e
                );
            }
        }

        std::thread::sleep(Duration::from_secs(interval_secs));
    }
}
