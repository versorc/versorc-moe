//! Empirical Bottleneck Profiler & Self-Audit Suite for `versorc-libdis`.
//! License: Apache-2.0
//!
//! Provides stage-by-stage nanosecond instrumentation so that bottlenecks emerge organically
//! (Network I/O vs TCP Handshake vs Kernel Serialization vs Local/Remote Compute) and can
//! be inspected deterministically at any time.

use std::net::{SocketAddr, TcpListener, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::discovery::{probe_peer_beacon, VmoeDiscoveryBeacon};
use crate::transport::{tune_low_latency_tcp_socket, PersistentSocketPool};
use crate::u64_universal_asm::{
    checksum_u64_swar, dot_f32_dispatched, dot_f32_universal64, dot_q4_16_nibbles_swar64,
    evaluate_swiglu_expert_f32_dispatched, saxpy_accumulate_dispatched, Universal64Backend,
};
use crate::wire::{
    read_forward_request, read_forward_response, send_forward_request, send_forward_response,
    MoeWireHeader, MAX_WIRE_D_MODEL, MOE_WIRE_MAGIC, MSG_COMPUTE_REQ,
};

/// Atomic stage-by-stage profiler recording where every nanosecond is spent during distributed execution.
#[derive(Debug, Default)]
pub struct LibdisBottleneckProfiler {
    pub socket_checkout_ns: AtomicU64,
    pub wire_rpc_roundtrip_ns: AtomicU64,
    pub local_compute_ns: AtomicU64,
    pub reduction_ns: AtomicU64,
    pub pool_reused_hits: AtomicU64,
    pub pool_cold_connects: AtomicU64,
    pub remote_requests_total: AtomicU64,
    pub fallback_triggers: AtomicU64,
}

/// Structured diagnosis of the organic bottleneck observed during a distributed run.
#[derive(Debug, Clone)]
pub struct OrganicBottleneckReport {
    pub backend_name: &'static str,
    pub socket_checkout_us: f64,
    pub wire_rpc_roundtrip_us: f64,
    pub local_compute_us: f64,
    pub reduction_us: f64,
    pub pool_hit_rate_pct: f64,
    pub dominant_stage: &'static str,
    pub dominant_share_pct: f64,
    pub engineering_diagnosis: String,
}

impl LibdisBottleneckProfiler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&self) {
        self.socket_checkout_ns.store(0, Ordering::Relaxed);
        self.wire_rpc_roundtrip_ns.store(0, Ordering::Relaxed);
        self.local_compute_ns.store(0, Ordering::Relaxed);
        self.reduction_ns.store(0, Ordering::Relaxed);
        self.pool_reused_hits.store(0, Ordering::Relaxed);
        self.pool_cold_connects.store(0, Ordering::Relaxed);
        self.remote_requests_total.store(0, Ordering::Relaxed);
        self.fallback_triggers.store(0, Ordering::Relaxed);
    }

    pub fn generate_report(&self) -> OrganicBottleneckReport {
        let checkout_us = self.socket_checkout_ns.load(Ordering::Relaxed) as f64 / 1000.0;
        let rpc_us = self.wire_rpc_roundtrip_ns.load(Ordering::Relaxed) as f64 / 1000.0;
        let local_us = self.local_compute_ns.load(Ordering::Relaxed) as f64 / 1000.0;
        let red_us = self.reduction_ns.load(Ordering::Relaxed) as f64 / 1000.0;

        let hits = self.pool_reused_hits.load(Ordering::Relaxed);
        let colds = self.pool_cold_connects.load(Ordering::Relaxed);
        let total_conns = hits + colds;
        let hit_rate = if total_conns > 0 {
            (hits as f64 / total_conns as f64) * 100.0
        } else {
            100.0
        };

        let total_us = (checkout_us + rpc_us + local_us + red_us).max(1e-6);
        let stages = [
            ("Socket Pool Checkout (TCP Handshake)", checkout_us),
            ("Wire RPC Roundtrip (TX + Remote Eval + RX)", rpc_us),
            ("Local Universal-64 / ASM Compute", local_us),
            ("Vector Lane Reduction", red_us),
        ];

        let mut max_stage = stages[0].0;
        let mut max_val = stages[0].1;
        for &(name, val) in &stages[1..] {
            if val > max_val {
                max_val = val;
                max_stage = name;
            }
        }
        let share_pct = (max_val / total_us) * 100.0;

        let diagnosis = match max_stage {
            "Socket Pool Checkout (TCP Handshake)" => format!(
                "Cold TCP connection setup dominates ({:.1}%). Keep PersistentSocketPool warm across tokens (current pool hit rate: {:.1}%).",
                share_pct, hit_rate
            ),
            "Wire RPC Roundtrip (TX + Remote Eval + RX)" => format!(
                "Network RPC & Remote Worker execution dominates ({:.1}%, pool hit rate: {:.1}%). Socket handshake bottleneck is eliminated; latency is now purely governed by physical wire + remote shard compute.",
                share_pct, hit_rate
            ),
            "Local Universal-64 / ASM Compute" => format!(
                "Local compute dominates ({:.1}%). Network transport overhead is negligible; shift more heavy shards to remote peers or GPU attractors.",
                share_pct
            ),
            _ => format!(
                "Balanced sub-microsecond execution ({:.1}% in {}).",
                share_pct, max_stage
            ),
        };

        OrganicBottleneckReport {
            backend_name: Universal64Backend::detect().name(),
            socket_checkout_us: checkout_us,
            wire_rpc_roundtrip_us: rpc_us,
            local_compute_us: local_us,
            reduction_us: red_us,
            pool_hit_rate_pct: hit_rate,
            dominant_stage: max_stage,
            dominant_share_pct: share_pct,
            engineering_diagnosis: diagnosis,
        }
    }
}

/// Complete empirical audit result returned by `run_libdis_comprehensive_audit`.
#[derive(Debug, Clone)]
pub struct LibdisAuditMetrics {
    pub backend_detected: &'static str,
    pub asm_vs_swar_max_diff: f32,
    pub dot_throughput_gbps: f64,
    pub checksum_swar_gbps: f64,
    pub checksum_asm_gbps: f64,
    pub ephemeral_tcp_rpc_us: f64,
    pub pooled_quickack_rpc_us: f64,
    pub pool_speedup_factor: f64,
    pub discovery_rtt_us: f64,
    pub bottleneck_report: OrganicBottleneckReport,
}

/// Runs the 6-stage empirical verification and organic bottleneck audit for `versorc-libdis`.
pub fn run_libdis_comprehensive_audit() -> Result<LibdisAuditMetrics, String> {
    let backend = Universal64Backend::detect();

    // ------------------------------------------------------------------------
    // Stage 1: Universal 64-Bit SWAR vs Inline ASM Numerical Parity & Bandwidth
    // ------------------------------------------------------------------------
    let d_model = 2048;
    let w_vec: Vec<f32> = (0..d_model).map(|i| ((i as f32) * 0.013).sin()).collect();
    let x_vec: Vec<f32> = (0..d_model).map(|i| ((i as f32) * 0.007).cos()).collect();

    let ref_dot = dot_f32_universal64(&w_vec, &x_vec);
    let asm_dot = dot_f32_dispatched(&w_vec, &x_vec);
    let max_diff = (ref_dot - asm_dot).abs();
    if max_diff > 1e-4 {
        return Err(format!(
            "Stage 1 Parity Failure: Universal64={} vs DispatchedASM={}, diff={}",
            ref_dot, asm_dot, max_diff
        ));
    }

    // Verify 64-bit SWAR nibble unpacker
    let packed_u64: u64 = 0xF1E2_D3C4_B5A6_9788;
    let (lo_sum, hi_sum) = dot_q4_16_nibbles_swar64(packed_u64, &x_vec[0..8], &x_vec[8..16]);
    if !lo_sum.is_finite() || !hi_sum.is_finite() {
        return Err("Stage 1 SWAR 64-bit Q4 unpacker produced non-finite output".into());
    }

    let iters = 20_000;
    let t_dot = Instant::now();
    let mut blackbox = 0.0f32;
    for _ in 0..iters {
        blackbox += dot_f32_dispatched(&w_vec, &x_vec);
    }
    let dot_elapsed = t_dot.elapsed().as_secs_f64().max(1e-9);
    if !blackbox.is_finite() {
        return Err("Stage 1 accumulator overflow".into());
    }
    let bytes_processed = (iters * d_model * 2 * std::mem::size_of::<f32>()) as f64;
    let dot_throughput_gbps = (bytes_processed / dot_elapsed) / 1e9;

    // ------------------------------------------------------------------------
    // Stage 2: 64-Bit Wire Integrity Checksum (SWAR64 vs x86_64 `crc32q` ASM)
    // ------------------------------------------------------------------------
    let payload_bytes: &[u8] = bytemuck::cast_slice(&x_vec);
    let crc_iters = 50_000;
    let t_swar = Instant::now();
    let mut crc_acc: u32 = 0;
    for _ in 0..crc_iters {
        crc_acc ^= checksum_u64_swar(payload_bytes);
    }
    let swar_elapsed = t_swar.elapsed().as_secs_f64().max(1e-9);
    let total_crc_bytes = (crc_iters * payload_bytes.len()) as f64;
    let checksum_swar_gbps = (total_crc_bytes / swar_elapsed) / 1e9;

    #[allow(unused_mut)]
    let mut checksum_asm_gbps = checksum_swar_gbps;
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sse4.2") {
            let t_asm = Instant::now();
            for _ in 0..crc_iters {
                crc_acc ^=
                    unsafe { crate::u64_universal_asm::checksum_u64_asm_x86_64(payload_bytes) };
            }
            let asm_elapsed = t_asm.elapsed().as_secs_f64().max(1e-9);
            checksum_asm_gbps = (total_crc_bytes / asm_elapsed) / 1e9;
        }
    }
    if crc_acc == 0xDEAD_BEEF {
        println!("crc guard: {}", crc_acc);
    }

    // ------------------------------------------------------------------------
    // Stage 3: Security Firewall Gates (ISO CWE-20 NaN & CWE-789 OOM Bomb)
    // ------------------------------------------------------------------------
    let bad_nan_header = MoeWireHeader {
        magic: MOE_WIRE_MAGIC,
        msg_type: MSG_COMPUTE_REQ,
        flags: 0,
        seq: 1,
        layer: 0,
        expert: 0,
        weight_or_status: f32::NAN,
        d_model: 2048,
        payload_checksum: 0,
        auth_token: [0u8; 32],
    };
    if MoeWireHeader::from_bytes(&bad_nan_header.to_bytes()).is_ok() {
        return Err("Stage 3 Security Failure: CWE-20 NaN weight was not rejected".into());
    }

    let bad_oom_header = MoeWireHeader {
        magic: MOE_WIRE_MAGIC,
        msg_type: MSG_COMPUTE_REQ,
        flags: 0,
        seq: 1,
        layer: 0,
        expert: 0,
        weight_or_status: 1.0,
        d_model: MAX_WIRE_D_MODEL + 1,
        payload_checksum: 0,
        auth_token: [0u8; 32],
    };
    if MoeWireHeader::from_bytes(&bad_oom_header.to_bytes()).is_ok() {
        return Err("Stage 3 Security Failure: CWE-789 OOM d_model bomb was not rejected".into());
    }

    let bad_layer_header = MoeWireHeader {
        magic: MOE_WIRE_MAGIC,
        msg_type: MSG_COMPUTE_REQ,
        flags: 0,
        seq: 1,
        layer: 500, // exceeds MAX_WIRE_LAYERS (256)
        expert: 0,
        weight_or_status: 1.0,
        d_model: 2048,
        payload_checksum: 0,
        auth_token: [0u8; 32],
    };
    if MoeWireHeader::from_bytes(&bad_layer_header.to_bytes()).is_ok() {
        return Err(
            "Stage 3 Security Failure: CWE-125 out-of-bounds layer was not rejected".into(),
        );
    }

    // CWE-306: Keyed BLAKE3 MAC verification gate
    let test_cluster_key = [0x5Au8; 32];
    let mut authed_header = MoeWireHeader {
        magic: MOE_WIRE_MAGIC,
        msg_type: MSG_COMPUTE_REQ,
        flags: 0,
        seq: 42,
        layer: 2,
        expert: 10,
        weight_or_status: 0.75,
        d_model: d_model as u32,
        payload_checksum: 0,
        auth_token: [0u8; 32],
    };
    authed_header.sign_with_key(&test_cluster_key, payload_bytes);
    if !authed_header.verify_key(&test_cluster_key, payload_bytes) {
        return Err("Stage 3 Security Failure: Valid BLAKE3 auth token failed verification".into());
    }
    let rogue_key = [0x33u8; 32];
    if authed_header.verify_key(&rogue_key, payload_bytes) {
        return Err(
            "Stage 3 Security Failure: CWE-306 rogue key passed BLAKE3 authentication".into(),
        );
    }

    // ------------------------------------------------------------------------
    // Stage 4: Organic Bottleneck Benchmark (Ephemeral TCP vs Persistent Pool + QUICKACK)
    // ------------------------------------------------------------------------
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    let worker_addr: SocketAddr = listener.local_addr().map_err(|e| e.to_string())?;
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_bg = shutdown.clone();

    // Spawn persistent worker server that processes multiple requests per connection
    let worker_thread = std::thread::spawn(move || {
        let d = 2048;
        let d_ff = 64;
        let w_gate = vec![0.01f32; d_ff * d];
        let w_up = vec![0.02f32; d_ff * d];
        let w_down = vec![0.01f32; d * d_ff];
        let mut gate_buf = vec![0.0f32; d_ff];
        let mut up_buf = vec![0.0f32; d_ff];
        let mut act_buf = vec![0.0f32; d_ff];
        let mut down_buf = vec![0.0f32; d];

        while !shutdown_bg.load(Ordering::Relaxed) {
            if let Ok((mut stream, _)) = listener.accept() {
                tune_low_latency_tcp_socket(&stream);
                let mut x_in = Vec::with_capacity(d);
                let mut y_out = vec![0.0f32; d];
                // Handle multiple RPC frames on the same persistent stream
                while let Ok(hdr) = read_forward_request(&mut stream, &mut x_in) {
                    tune_low_latency_tcp_socket(&stream);
                    y_out.fill(0.0);
                    let _ = evaluate_swiglu_expert_f32_dispatched(
                        d,
                        d_ff,
                        &w_gate,
                        &w_up,
                        &w_down,
                        &x_in,
                        hdr.weight_or_status,
                        &mut gate_buf,
                        &mut up_buf,
                        &mut act_buf,
                        &mut down_buf,
                        &mut y_out,
                    );
                    if send_forward_response(&mut stream, hdr.seq, 0, &y_out).is_err() {
                        break;
                    }
                    tune_low_latency_tcp_socket(&stream);
                }
            }
        }
    });

    // 4A: Measure legacy ephemeral connect-per-expert latency (20 RPCs)
    let rpc_trials = 20;
    let t_ephem = Instant::now();
    for seq in 0..rpc_trials {
        let mut s = std::net::TcpStream::connect(worker_addr).map_err(|e| e.to_string())?;
        let _ = s.set_nodelay(true);
        send_forward_request(&mut s, seq, 0, 0, 0.5, &x_vec).map_err(|e| e.to_string())?;
        let mut y_reply = Vec::new();
        read_forward_response(&mut s, &mut y_reply).map_err(|e| e.to_string())?;
    }
    let ephemeral_tcp_rpc_us =
        (t_ephem.elapsed().as_secs_f64() * 1_000_000.0) / (rpc_trials as f64);

    // 4B: Measure PersistentSocketPool + TCP_QUICKACK + Bottleneck Profiler (20 RPCs)
    let pool = PersistentSocketPool::default();
    let profiler = LibdisBottleneckProfiler::new();

    // Warm up pool with 1 checkout
    {
        let mut y_warm = Vec::new();
        let _ = pool
            .execute_rpc(worker_addr, 0, 0, 0, 0.5, &x_vec, &mut y_warm)
            .map_err(|e| e.to_string())?;
    }
    profiler.reset();

    let t_pooled = Instant::now();
    let mut y_acc = vec![0.0f32; d_model];
    for seq in 1..=rpc_trials {
        let t_c = Instant::now();
        let (mut stream, reused) = pool.checkout(worker_addr).map_err(|e| e.to_string())?;
        profiler
            .socket_checkout_ns
            .fetch_add(t_c.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if reused {
            profiler.pool_reused_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            profiler.pool_cold_connects.fetch_add(1, Ordering::Relaxed);
        }

        let t_rpc = Instant::now();
        send_forward_request(&mut stream, seq, 0, 1, 0.5, &x_vec).map_err(|e| e.to_string())?;
        tune_low_latency_tcp_socket(&stream);
        let mut y_reply = Vec::new();
        read_forward_response(&mut stream, &mut y_reply).map_err(|e| e.to_string())?;
        tune_low_latency_tcp_socket(&stream);
        profiler
            .wire_rpc_roundtrip_ns
            .fetch_add(t_rpc.elapsed().as_nanos() as u64, Ordering::Relaxed);
        pool.checkin(worker_addr, stream);

        let t_red = Instant::now();
        saxpy_accumulate_dispatched(1.0, &y_reply, &mut y_acc);
        profiler
            .reduction_ns
            .fetch_add(t_red.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let pooled_quickack_rpc_us =
        (t_pooled.elapsed().as_secs_f64() * 1_000_000.0) / (rpc_trials as f64);

    // Drop the pool so the persistent connection closes and the worker loop exits immediately
    drop(pool);
    shutdown.store(true, Ordering::Relaxed);
    let _ = std::net::TcpStream::connect(worker_addr);
    let _ = worker_thread.join();

    // ------------------------------------------------------------------------
    // Stage 5: UDP P2P Discovery Beacon (`VMOEDISC`) Roundtrip Verification
    // ------------------------------------------------------------------------
    let udp_server = UdpSocket::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    let udp_addr = udp_server.local_addr().map_err(|e| e.to_string())?;
    let disc_thread = std::thread::spawn(move || {
        let mut buf = [0u8; VmoeDiscoveryBeacon::SIZE];
        if let Ok((n, src)) = udp_server.recv_from(&mut buf) {
            if n == VmoeDiscoveryBeacon::SIZE {
                let announce = VmoeDiscoveryBeacon::new_announce(
                    0xCAFE_BABE_1234_5678,
                    9099,
                    16 * 1024 * 1024 * 1024,
                    (0, 48),
                    (0, 256),
                );
                let _ = udp_server.send_to(bytemuck::bytes_of(&announce), src);
            }
        }
    });

    let discovered =
        probe_peer_beacon(udp_addr, Duration::from_millis(500)).map_err(|e| e.to_string())?;
    let _ = disc_thread.join();
    if discovered.beacon.worker_tcp_port != 9099 {
        return Err("Stage 5 UDP Discovery port mismatch".into());
    }

    let speedup = ephemeral_tcp_rpc_us / pooled_quickack_rpc_us.max(0.1);
    let bottleneck_report = profiler.generate_report();

    Ok(LibdisAuditMetrics {
        backend_detected: backend.name(),
        asm_vs_swar_max_diff: max_diff,
        dot_throughput_gbps,
        checksum_swar_gbps,
        checksum_asm_gbps,
        ephemeral_tcp_rpc_us,
        pooled_quickack_rpc_us,
        pool_speedup_factor: speedup,
        discovery_rtt_us: discovered.rtt_us,
        bottleneck_report,
    })
}
