//! `versorc-libdis` — Universal 64-Bit P2P Distributed Compute & MoE Wire Engine.
//! License: Apache-2.0
//!
//! Standalone, zero-coupling library providing:
//! 1. **Universal 64-Bit & Inline ASM Kernels (`u64_universal_asm`)**:
//!    64-byte cache-line aligned accumulators, 64-bit SWAR nibble unpackers, and
//!    `core::arch::asm!` hardware routines (`vfmadd231ps`, `crc32q`).
//! 2. **Zero-Copy Binary Wire Protocol (`wire`)**:
//!    32-byte `MoeWireHeader` (`*b"VMOE"`) with vectored `IoSlice` single-syscall I/O
//!    and 64-bit payload integrity checks.
//! 3. **Low-Latency Persistent Socket Pool (`transport`)**:
//!    Pre-warmed TCP socket pool with `TCP_NODELAY` and Linux `TCP_QUICKACK`.
//! 4. **Zero-Configuration UDP P2P Discovery (`discovery`)**:
//!    64-byte `VMOEDISC` broadcast/unicast beacon protocol.
//! 5. **Organic Bottleneck Profiler & Self-Audit (`audit`)**:
//!    Nanosecond-granular stage telemetry and automatic bottleneck diagnosis.

pub mod audit;
pub mod discovery;
pub mod transport;
pub mod u64_universal_asm;
pub mod wire;

pub use audit::{
    run_libdis_comprehensive_audit, LibdisAuditMetrics, LibdisBottleneckProfiler,
    OrganicBottleneckReport,
};
pub use discovery::{
    probe_peer_beacon, DiscoveredPeerNode, VmoeDiscoveryBeacon, DISC_MSG_ANNOUNCE, DISC_MSG_PROBE,
    VMOE_DISC_MAGIC,
};
pub use transport::{
    tune_low_latency_tcp_socket, ExpertHost, ExpertShardMap, PersistentSocketPool,
};
pub use u64_universal_asm::{
    checksum_u64_swar, compute_wire_checksum_u64, dot_block_q4_k_universal64, dot_f32_dispatched,
    dot_f32_universal64, dot_int4_signed_row_dispatched, dot_int4_signed_row_universal64,
    dot_q4_16_nibbles_swar64, dot_row_q4_k_dispatched, evaluate_swiglu_expert_f32_dispatched,
    fp16_to_fp32, saxpy_accumulate_dispatched, saxpy_int4_signed_dispatched,
    saxpy_int4_signed_universal64, silu_f32, Universal64Accumulator, Universal64Backend,
};
pub use wire::{
    compute_auth_mac, constant_time_eq_32, read_forward_request, read_forward_request_auth,
    read_forward_response, read_forward_response_auth, read_forward_response_slice,
    read_forward_response_slice_auth, send_forward_request, send_forward_request_auth,
    send_forward_response, send_forward_response_auth, MoeWireHeader, FLAG_AUTH_BLAKE3,
    FLAG_CHECKSUM_U64, MAX_WIRE_D_MODEL, MAX_WIRE_EXPERTS, MAX_WIRE_LAYERS, MOE_WIRE_MAGIC,
    MSG_COMPUTE_REQ, MSG_COMPUTE_RESP, MSG_PING, MSG_PONG,
};

/// Thread-local or per-worker scratchpad eliminating dynamic heap allocations
/// during expert forward passes.
#[derive(Debug, Clone)]
pub struct MoeScratchpad {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub act: Vec<f32>,
    pub out: Vec<f32>,
    pub acc: Vec<f32>,
}

impl MoeScratchpad {
    pub fn new(d_model: usize, d_ff_exp: usize) -> Self {
        Self {
            gate: vec![0.0f32; d_ff_exp],
            up: vec![0.0f32; d_ff_exp],
            act: vec![0.0f32; d_ff_exp],
            out: vec![0.0f32; d_model],
            acc: vec![0.0f32; d_model],
        }
    }

    pub fn reset(&mut self) {
        self.gate.fill(0.0);
        self.up.fill(0.0);
        self.act.fill(0.0);
        self.out.fill(0.0);
        self.acc.fill(0.0);
    }
}

/// Model-agnostic trait allowing any runtime (GGUF, safetensors, custom agents, or raw FP32/Q4 shards)
/// to plug into `versorc-libdis` without coupling the network engine to a specific tensor format.
pub trait ComputeShardKernel: Send + Sync {
    fn evaluate_shard(
        &self,
        layer: usize,
        expert: usize,
        routing_weight: f32,
        x_in: &[f32],
        scratch: &mut MoeScratchpad,
        y_acc: &mut [f32],
    ) -> Result<(), String>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_universal64_and_full_self_audit() {
        let metrics =
            run_libdis_comprehensive_audit().expect("libdis comprehensive audit must pass");
        assert!(metrics.asm_vs_swar_max_diff < 1e-4);
        assert!(metrics.dot_throughput_gbps > 0.1);
        assert!(metrics.pooled_quickack_rpc_us > 0.0);
        assert!(metrics.discovery_rtt_us > 0.0);
    }

    #[test]
    fn test_wire_checksum_detects_bitflip() {
        let mut pipe: Vec<u8> = Vec::new();
        let x = vec![1.25f32, -2.5, 3.75, 0.5];
        send_forward_request(&mut pipe, 77, 3, 12, 0.8, &x).expect("send");

        // Flip one bit in the payload float bytes
        let last_idx = pipe.len() - 1;
        pipe[last_idx] ^= 0x01;

        let mut cursor = std::io::Cursor::new(pipe);
        let mut out_x = Vec::new();
        let res = read_forward_request(&mut cursor, &mut out_x);
        assert!(
            res.is_err(),
            "64-bit wire checksum must reject corrupted payload"
        );
    }

    #[test]
    fn test_signed_int4_dot_and_saxpy_parity() {
        let n = 256;
        let mut packed = vec![0u8; n / 2];
        let mut x = vec![0.0f32; n];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.17).sin();
        }
        for (i, b) in packed.iter_mut().enumerate() {
            let q0 = ((i * 3) % 15) as u8;
            let q1 = ((i * 7) % 15) as u8;
            *b = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }

        let scale = 0.042;
        let swar_dot = dot_int4_signed_row_universal64(&packed, scale, &x);
        let disp_dot = dot_int4_signed_row_dispatched(&packed, scale, &x);
        assert!(
            (swar_dot - disp_dot).abs() < 1e-4,
            "INT4 dot parity failed: {} vs {}",
            swar_dot,
            disp_dot
        );

        let mut y_swar = vec![1.0f32; n];
        let mut y_disp = vec![1.0f32; n];
        let alpha = 0.75;
        saxpy_int4_signed_universal64(alpha, &packed, &mut y_swar, n);
        saxpy_int4_signed_dispatched(alpha, &packed, &mut y_disp, n);

        for i in 0..n {
            assert!(
                (y_swar[i] - y_disp[i]).abs() < 1e-4,
                "SAXPY parity failed at index {}: swar {} vs disp {}",
                i,
                y_swar[i],
                y_disp[i]
            );
        }
    }

    #[test]
    fn test_block_q4_k_parity() {
        // Construct a synthetic valid 144-byte BlockQ4K
        let mut block = [0u8; 144];
        // d = 0.5 in fp16 = 0x3800
        block[0] = 0x00;
        block[1] = 0x38;
        // dmin = 0.25 in fp16 = 0x3400
        block[2] = 0x00;
        block[3] = 0x34;
        // Scales and mins
        for j in 0..12 {
            block[4 + j] = ((j * 17 + 5) % 63) as u8;
        }
        // Nibbles
        for j in 0..128 {
            block[16 + j] = ((j * 31 + 7) & 0xFF) as u8;
        }

        let mut x = vec![0.0f32; 256];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.05).cos();
        }

        let swar_res = dot_block_q4_k_universal64(&block, &x);
        let disp_res = dot_row_q4_k_dispatched(&block, &x);
        assert!(
            (swar_res - disp_res).abs() < 1e-3,
            "BlockQ4K parity failed: swar {} vs disp {}",
            swar_res,
            disp_res
        );
    }
}
