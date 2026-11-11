//! Zero-Configuration P2P Cluster Auto-Discovery (`VMOE_DISC` UDP Beacon Protocol).
//! License: Apache-2.0
//!
//! Enables worker nodes in a LAN or cluster to broadcast or respond to 64-byte
//! discovery frames announcing their TCP worker port, hosted expert range, available
//! memory, and 64-bit ISA backend.

use std::io;
use std::net::{SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};

use crate::u64_universal_asm::{compute_wire_checksum_u64, Universal64Backend};

pub const VMOE_DISC_MAGIC: [u8; 8] = *b"VMOEDISC";
pub const DISC_MSG_ANNOUNCE: u16 = 1;
pub const DISC_MSG_PROBE: u16 = 2;

/// 64-byte P2P Cluster Discovery Frame (`#[repr(C)]`, cache-line sized, Pod-safe).
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Pod, Zeroable)]
pub struct VmoeDiscoveryBeacon {
    pub magic: [u8; 8],
    pub msg_kind: u16,
    pub worker_tcp_port: u16,
    pub backend_id: u32,
    pub node_uuid_lo: u64,
    pub free_mem_bytes: u64,
    pub layer_start: u16,
    pub layer_end: u16,
    pub expert_start: u16,
    pub expert_end: u16,
    pub timestamp_ns: u64,
    pub reserved: [u8; 12],
    pub frame_checksum: u32,
}

impl VmoeDiscoveryBeacon {
    pub const SIZE: usize = 64;

    pub fn new_announce(
        node_uuid_lo: u64,
        worker_tcp_port: u16,
        free_mem_bytes: u64,
        layer_range: (u16, u16),
        expert_range: (u16, u16),
    ) -> Self {
        let backend_id = match Universal64Backend::detect() {
            Universal64Backend::X86_64InlineAsmAvx2Fma => 1,
            Universal64Backend::Aarch64InlineAsmNeon => 2,
            Universal64Backend::UniversalSwar64 => 3,
        };
        let mut frame = Self {
            magic: VMOE_DISC_MAGIC,
            msg_kind: DISC_MSG_ANNOUNCE,
            worker_tcp_port,
            backend_id,
            node_uuid_lo,
            free_mem_bytes,
            layer_start: layer_range.0,
            layer_end: layer_range.1,
            expert_start: expert_range.0,
            expert_end: expert_range.1,
            timestamp_ns: 0,
            reserved: [0u8; 12],
            frame_checksum: 0,
        };
        let bytes = bytemuck::bytes_of(&frame);
        frame.frame_checksum = compute_wire_checksum_u64(&bytes[..60]);
        frame
    }

    pub fn verify(&self) -> bool {
        if self.magic != VMOE_DISC_MAGIC {
            return false;
        }
        let bytes = bytemuck::bytes_of(self);
        let expected = compute_wire_checksum_u64(&bytes[..60]);
        self.frame_checksum == expected
    }
}

/// Discovered remote P2P worker node with empirical RTT latency.
#[derive(Debug, Clone)]
pub struct DiscoveredPeerNode {
    pub peer_ip_port: SocketAddr,
    pub beacon: VmoeDiscoveryBeacon,
    pub rtt_us: f64,
}

/// Sends a UDP discovery probe to `target_addr` and collects valid `VmoeDiscoveryBeacon` responses.
pub fn probe_peer_beacon(
    target_addr: SocketAddr,
    timeout: Duration,
) -> io::Result<DiscoveredPeerNode> {
    let bind_addr: SocketAddr = if target_addr.is_ipv4() {
        "0.0.0.0:0".parse().unwrap()
    } else {
        "[::]:0".parse().unwrap()
    };
    let sock = UdpSocket::bind(bind_addr)?;
    sock.set_read_timeout(Some(timeout))?;
    sock.set_write_timeout(Some(timeout))?;

    let mut probe = VmoeDiscoveryBeacon::new_announce(0, 0, 0, (0, 0), (0, 0));
    probe.msg_kind = DISC_MSG_PROBE;
    let bytes = bytemuck::bytes_of(&probe);
    probe.frame_checksum = compute_wire_checksum_u64(&bytes[..60]);

    let t0 = Instant::now();
    sock.send_to(bytemuck::bytes_of(&probe), target_addr)?;

    let mut rbuf = [0u8; VmoeDiscoveryBeacon::SIZE];
    let (n, src_addr) = sock.recv_from(&mut rbuf)?;
    let rtt_us = t0.elapsed().as_secs_f64() * 1_000_000.0;

    if n != VmoeDiscoveryBeacon::SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Incomplete VMOE discovery beacon",
        ));
    }

    let reply: VmoeDiscoveryBeacon = *bytemuck::from_bytes(&rbuf);
    if !reply.verify() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid VMOE discovery beacon checksum",
        ));
    }

    let worker_addr = SocketAddr::new(src_addr.ip(), reply.worker_tcp_port);
    Ok(DiscoveredPeerNode {
        peer_ip_port: worker_addr,
        beacon: reply,
        rtt_us,
    })
}
