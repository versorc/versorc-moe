// ============================================================================
// AUDIT TEST: ENDPOINT CONNECTION, TTFT & STREAMING PROTOCOL PARITY
// License: Apache-2.0
// ============================================================================

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;
use versorc_audit::audit_18_endpoint_monitor::{run_endpoint_probe, EndpointMonitorConfig};

#[test]
fn test_endpoint_probe_streaming_wire_protocol_and_metrics() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let port = listener.local_addr().expect("local addr").port();

    let server_thread = thread::spawn(move || {
        // Handle 1: GET /health
        if let Ok((mut stream, _)) = listener.accept() {
            let mut reader = BufReader::new(&mut stream);
            let mut req = String::new();
            let _ = reader.read_line(&mut req);
            let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}";
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }

        // Handle 2: GET /v1/models
        if let Ok((mut stream, _)) = listener.accept() {
            let mut reader = BufReader::new(&mut stream);
            let mut req = String::new();
            let _ = reader.read_line(&mut req);
            let body = "{\"data\":[{\"id\":\"olmoe-1b-7b-test\"}]}";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.flush();
        }

        // Handle 3: POST /v1/chat/completions (SSE Stream)
        if let Ok((mut stream, _)) = listener.accept() {
            let mut reader = BufReader::new(&mut stream);
            let mut line = String::new();
            while reader.read_line(&mut line).is_ok() {
                if line.trim().is_empty() {
                    break;
                }
                line.clear();
            }

            let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(headers.as_bytes());
            let _ = stream.flush();

            let tokens = ["Hello", " world", " from", " VersorC", "!"];
            for piece in tokens {
                thread::sleep(Duration::from_millis(10));
                let chunk = format!(
                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                    piece
                );
                let _ = stream.write_all(chunk.as_bytes());
                let _ = stream.flush();
            }

            let stop_chunk = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n";
            let _ = stream.write_all(stop_chunk.as_bytes());
            let _ = stream.write_all(b"data: [DONE]\n\n");
            let _ = stream.flush();
        }
    });

    let cfg = EndpointMonitorConfig {
        host: "127.0.0.1".to_string(),
        port,
        model: None,
        prompt: "Say hello".to_string(),
        max_tokens: 32,
        timeout: Duration::from_secs(5),
        stream: true,
    };

    let metrics = run_endpoint_probe(&cfg).expect("probe execution");
    assert!(metrics.is_online, "Server must report online");
    assert_eq!(metrics.http_status, 200, "HTTP status must be 200");
    assert_eq!(
        metrics.model_id, "olmoe-1b-7b-test",
        "Model ID must match discovery"
    );
    assert!(
        metrics.ttft_ms > 0.0,
        "TTFT must be positive: got {:.2} ms",
        metrics.ttft_ms
    );
    assert_eq!(metrics.completion_tokens, 5, "Expected exactly 5 tokens");
    assert!(
        metrics.tokens_per_sec > 0.0,
        "tok/s must be positive: got {:.2}",
        metrics.tokens_per_sec
    );
    assert!(metrics.stream_protocol_ok, "Must receive data: [DONE]");
    assert_eq!(metrics.sample_text, "Hello world from VersorC!");
    assert!(
        metrics.mean_itl_ms >= 5.0,
        "Expected ITL reflecting ~10ms per token, got {:.2} ms",
        metrics.mean_itl_ms
    );

    let _ = server_thread.join();
}
