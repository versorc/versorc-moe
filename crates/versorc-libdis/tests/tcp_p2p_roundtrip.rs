//! Deterministic real loopback TCP P2P transport & auth roundtrip suite.
//!
//! Covers `PersistentSocketPool`, `tune_low_latency_tcp_socket`, keyed BLAKE3
//! MAC authentication (`send_forward_request_auth` / `read_forward_request_auth` /
//! `send_forward_response_auth`), connection reuse, rogue-key rejection, and
//! truncated-frame EOF rejection.

use std::io::{ErrorKind, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use versorc_libdis::{
    read_forward_request_auth, send_forward_response_auth, tune_low_latency_tcp_socket,
    MoeWireHeader, PersistentSocketPool,
};

const CLUSTER_AUTH_KEY: [u8; 32] = *b"versorc-libdis-loopback-auth-key";

#[test]
fn test_loopback_tcp_p2p_pooled_roundtrip_and_security_gates() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback TcpListener");
    let addr = listener.local_addr().unwrap();
    listener
        .set_nonblocking(true)
        .expect("set listener nonblocking");

    let stop = Arc::new(AtomicBool::new(false));
    let stop_worker = stop.clone();

    let worker = std::thread::spawn(move || {
        while !stop_worker.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _peer)) => {
                    tune_low_latency_tcp_socket(&stream);
                    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                    let mut x = Vec::new();
                    while let Ok(hdr) =
                        read_forward_request_auth(&mut stream, &mut x, Some(&CLUSTER_AUTH_KEY))
                    {
                        let y: Vec<f32> = x
                            .iter()
                            .enumerate()
                            .map(|(i, v)| {
                                v * hdr.weight_or_status
                                    + (hdr.layer as f32) * 0.1
                                    + (hdr.expert as f32) * 0.01
                                    + (i as f32) * 0.001
                            })
                            .collect();
                        if send_forward_response_auth(
                            &mut stream,
                            hdr.seq,
                            0,
                            &y,
                            Some(&CLUSTER_AUTH_KEY),
                        )
                        .is_err()
                        {
                            break;
                        }
                    }
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(_) => break,
            }
        }
    });

    let pool = PersistentSocketPool::new(Duration::from_millis(500), Duration::from_millis(1000))
        .with_auth_key(CLUSTER_AUTH_KEY);

    let d_model = 64usize;
    let x: Vec<f32> = (0..d_model).map(|i| (i as f32) * 0.25 - 4.0).collect();
    let mut y = vec![0.0f32; d_model];

    // 1. First RPC creates a fresh socket (reused == false).
    let reused_first = pool
        .execute_rpc_slice(addr, 1, 2, 5, 0.75, &x, &mut y)
        .expect("first loopback RPC must succeed");
    assert!(!reused_first, "initial connection cannot be pooled reuse");
    for (i, &actual) in y.iter().enumerate() {
        let expected = x[i] * 0.75 + 2.0 * 0.1 + 5.0 * 0.01 + (i as f32) * 0.001;
        assert!(
            (actual - expected).abs() < 1e-5,
            "mismatch at index {i}: actual={actual}, expected={expected}"
        );
    }

    // 2. Subsequent RPCs reuse the warm TCP stream (reused == true).
    let reused_second = pool
        .execute_rpc_slice(addr, 2, 3, 7, 0.50, &x, &mut y)
        .expect("second loopback RPC must succeed");
    assert!(
        reused_second,
        "second RPC must reuse warm connection from PersistentSocketPool"
    );
    for (i, &actual) in y.iter().enumerate() {
        let expected = x[i] * 0.50 + 3.0 * 0.1 + 7.0 * 0.01 + (i as f32) * 0.001;
        assert!((actual - expected).abs() < 1e-5);
    }

    // 3. Rogue key must be rejected cleanly by peer (no valid response frame returned).
    let wrong_key = [0xAAu8; 32];
    let rogue_pool =
        PersistentSocketPool::new(Duration::from_millis(500), Duration::from_millis(500))
            .with_auth_key(wrong_key);
    let rogue_res = rogue_pool.execute_rpc_slice(addr, 99, 0, 0, 1.0, &x, &mut y);
    assert!(
        rogue_res.is_err(),
        "request signed with wrong auth key must fail RPC roundtrip"
    );

    // 4. Truncated header must yield UnexpectedEof on raw server-side decoder check.
    let truncated = vec![0u8; MoeWireHeader::SIZE - 5];
    let mut cursor = std::io::Cursor::new(truncated);
    let mut dummy_x = Vec::new();
    let eof_err = read_forward_request_auth(&mut cursor, &mut dummy_x, Some(&CLUSTER_AUTH_KEY))
        .expect_err("truncated VMOE header must fail");
    assert_eq!(eof_err.kind(), ErrorKind::UnexpectedEof);

    // 5. Direct socket write of garbage magic/checksum fails cleanly without wedging worker.
    {
        let mut raw = TcpStream::connect(addr).expect("raw client connect");
        raw.write_all(&[0xDE, 0xAD, 0xBE, 0xEF, 0, 0, 0, 0])
            .expect("write partial frame");
    }

    // Worker must still serve healthy pooled traffic after malformed client disconnect.
    let healthy_after = pool.execute_rpc_slice(addr, 3, 1, 1, 1.0, &x, &mut y);
    assert!(healthy_after.is_ok(), "worker wedged after malformed frame");

    stop.store(true, Ordering::Release);
    worker.join().expect("worker thread join");
}
