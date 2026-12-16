//! Local & Sharded Mixture-of-Experts Dispatcher Interface.
//!
//! Provides `ExpertShardMap` parsing, reusable per-thread scratchpads, local expert
//! kernels (`GgufShardKernel`, `VrcInt4ShardKernel`), and `ParallelDistributedMoEDispatcher`.
//! Single-node local execution runs directly in-process; remote TCP/SHM transport requires
//! connecting an external cluster transport provider.

use std::net::SocketAddr;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use crate::core::gguf::GgufMmapTensorReader;

use crate::runtime::moe::{accumulate_expert_scratch, MoeShape};

/// Maximum active experts per layer supported by stack-allocated dispatch arrays.
pub const MAX_TOP_K: usize = 16;

const REMOTE_TRANSPORT_UNAVAILABLE: &str =
    "Remote P2P worker transport is unavailable in single-node standalone builds; run locally without --peers/--shard-map.";

/// Target execution location for a routed MoE expert.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ExpertHost {
    LocalCpu,
    RemoteTcp { endpoint: SocketAddr },
    LocalIpc { channel: String },
}

/// Per-layer, per-expert host mapping table.
#[derive(Debug, Clone)]
pub struct ExpertShardMap {
    n_layers: usize,
    n_experts: usize,
    hosts: Vec<ExpertHost>,
}

impl ExpertShardMap {
    /// Creates a shard map assigning every `(layer, expert)` to `ExpertHost::LocalCpu`.
    pub fn new_local(n_layers: usize, n_experts: usize) -> Self {
        Self {
            n_layers,
            n_experts,
            hosts: vec![ExpertHost::LocalCpu; n_layers * n_experts],
        }
    }

    /// Parses range assignments such as `"0..32=local,32..64=127.0.0.1:8089"`.
    pub fn parse_spec(spec: &str, n_layers: usize, n_experts: usize) -> Result<Self, String> {
        let mut map = Self::new_local(n_layers, n_experts);
        for part in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (lhs, rhs) = part
                .split_once('=')
                .ok_or_else(|| format!("Invalid shard spec entry '{}': expected range=host", part))?;
            let lhs = lhs.trim();
            let rhs = rhs.trim();

            let host = if rhs.eq_ignore_ascii_case("local") {
                ExpertHost::LocalCpu
            } else if let Some(ch) = rhs.strip_prefix("ipc://") {
                ExpertHost::LocalIpc {
                    channel: ch.to_string(),
                }
            } else {
                let endpoint: SocketAddr = rhs
                    .parse()
                    .map_err(|e| format!("Invalid remote endpoint '{}': {}", rhs, e))?;
                ExpertHost::RemoteTcp { endpoint }
            };

            let (start, end) = if lhs.eq_ignore_ascii_case("all") {
                (0usize, n_experts)
            } else if let Some((s, e)) = lhs.split_once("..") {
                let start: usize = s
                    .trim()
                    .parse()
                    .map_err(|err| format!("Invalid range start '{}': {}", s, err))?;
                let end: usize = e
                    .trim()
                    .parse()
                    .map_err(|err| format!("Invalid range end '{}': {}", e, err))?;
                (start, end.min(n_experts))
            } else {
                let idx: usize = lhs
                    .parse()
                    .map_err(|err| format!("Invalid expert index '{}': {}", lhs, err))?;
                (idx, (idx + 1).min(n_experts))
            };

            for l in 0..n_layers {
                for e in start..end {
                    map.hosts[l * n_experts + e] = host.clone();
                }
            }
        }
        Ok(map)
    }

    /// Returns the assigned host for `(layer, expert)`.
    #[inline]
    pub fn host_of(&self, layer: usize, expert: usize) -> &ExpertHost {
        self.hosts
            .get(layer * self.n_experts + expert)
            .unwrap_or(&ExpertHost::LocalCpu)
    }

    /// Returns `true` when `(layer, expert)` executes locally.
    #[inline]
    pub fn is_local(&self, layer: usize, expert: usize) -> bool {
        matches!(self.host_of(layer, expert), ExpertHost::LocalCpu)
    }

    /// Returns `true` if any expert is assigned to a remote TCP or IPC host.
    pub fn has_remote_hosts(&self) -> bool {
        self.hosts.iter().any(|h| !matches!(h, ExpertHost::LocalCpu))
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    pub fn n_experts(&self) -> usize {
        self.n_experts
    }
}

/// Reusable per-thread working buffers for SwiGLU expert evaluation.
pub struct MoeScratchpad {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub act: Vec<f32>,
    pub out: Vec<f32>,
}

impl MoeScratchpad {
    pub fn new(d_model: usize, d_ff_expert: usize) -> Self {
        Self {
            gate: vec![0.0; d_ff_expert],
            up: vec![0.0; d_ff_expert],
            act: vec![0.0; d_ff_expert],
            out: vec![0.0; d_model],
        }
    }
}

/// Local GGUF-backed expert evaluator.
pub struct GgufShardKernel {
    pub reader: Arc<GgufMmapTensorReader>,
    pub shape: MoeShape,
}

impl GgufShardKernel {
    pub fn new(reader: Arc<GgufMmapTensorReader>, shape: MoeShape) -> Self {
        Self { reader, shape }
    }

    pub fn eval_expert(
        &self,
        layer: usize,
        expert: usize,
        x_in: &[f32],
        routing_weight: f32,
        scratch: &mut MoeScratchpad,
        y_acc: &mut [f32],
    ) -> Result<(), String> {
        accumulate_expert_scratch(
            &self.reader,
            &self.shape,
            layer,
            expert,
            x_in,
            routing_weight,
            &mut scratch.gate,
            &mut scratch.up,
            &mut scratch.act,
            &mut scratch.out,
            y_acc,
        )
    }
}

/// Marker handle retained for `.vrc` INT4 shard-kernel API compatibility.
pub struct VrcInt4ShardKernel {
    pub d_model: usize,
    pub d_ff_expert: usize,
}

/// Worker daemon stub for standalone builds (remote TCP/IPC transport is not bundled).
pub struct MoeWorkerServer {
    pub bind_addr: SocketAddr,
    pub shutdown: Arc<AtomicBool>,
}

impl MoeWorkerServer {
    pub fn new(
        _reader: Arc<GgufMmapTensorReader>,
        _shape: MoeShape,
        bind_addr: SocketAddr,
    ) -> Self {
        Self {
            bind_addr,
            shutdown: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn new_autonomous(
        _vrc: Arc<crate::core::vrc::VrcAutonomousModel>,
        bind_addr: SocketAddr,
    ) -> Self {
        Self {
            bind_addr,
            shutdown: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn with_ipc_channel(self, _channel: String) -> Self {
        self
    }

    pub fn spawn_background(self) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            eprintln!("[Worker] {}", REMOTE_TRANSPORT_UNAVAILABLE);
        })
    }
}

/// Single-node local MoE dispatcher with explicit rejection of remote shard targets.
pub struct ParallelDistributedMoEDispatcher {
    local_gguf: Option<GgufShardKernel>,
    pub shard_map: ExpertShardMap,
    pub remote_lane: Vec<f32>,
    d_model: usize,
    d_ff_expert: usize,
}

impl ParallelDistributedMoEDispatcher {
    pub fn new(
        reader: Arc<GgufMmapTensorReader>,
        shape: MoeShape,
        shard_map: ExpertShardMap,
    ) -> Self {
        let d_model = shape.d_model;
        let d_ff_expert = shape.d_ff_expert;
        Self {
            local_gguf: Some(GgufShardKernel::new(reader, shape)),
            shard_map,
            remote_lane: vec![0.0; d_model],
            d_model,
            d_ff_expert,
        }
    }

    pub fn new_autonomous(
        vrc: Arc<crate::core::vrc::VrcAutonomousModel>,
        shard_map: ExpertShardMap,
    ) -> Self {
        let d_model = vrc.header.d_model as usize;
        let d_ff_expert = vrc.header.moe_expert_dim as usize;
        Self {
            local_gguf: None,
            shard_map,
            remote_lane: vec![0.0; d_model],
            d_model,
            d_ff_expert,
        }
    }

    pub fn with_auth_key(self, _key: [u8; 32]) -> Self {
        self
    }

    /// Evaluates a layer's routed experts locally; returns an explicit error if any
    /// selected expert targets a remote host in a standalone build.
    pub fn dispatch_layer(
        &mut self,
        layer: usize,
        x_in: &[f32],
        selected: &[(usize, f32)],
        out: &mut [f32],
    ) -> Result<(), String> {
        if selected.iter().any(|&(e, _)| !self.shard_map.is_local(layer, e)) {
            return Err(REMOTE_TRANSPORT_UNAVAILABLE.to_string());
        }
        let Some(ref kernel) = self.local_gguf else {
            return Err(
                "Local GGUF kernel unavailable on autonomous dispatcher; use direct autonomous forward."
                    .to_string(),
            );
        };
        let mut scratch = MoeScratchpad::new(self.d_model, self.d_ff_expert);
        for &(expert, w) in selected {
            kernel.eval_expert(layer, expert, x_in, w, &mut scratch, out)?;
        }
        Ok(())
    }

    pub fn dispatch_remote(
        &mut self,
        _layer: usize,
        _x_in: &[f32],
        remote_selected: &[(usize, f32)],
    ) -> Result<f32, String> {
        self.remote_lane.fill(0.0);
        if remote_selected.is_empty() {
            return Ok(0.0);
        }
        Err(REMOTE_TRANSPORT_UNAVAILABLE.to_string())
    }

    pub fn dispatch_remote_into_lane(
        &mut self,
        _layer: usize,
        _x_in: &[f32],
        remote_selected: &[(usize, f32)],
        out_lane: &mut [f32],
    ) -> Result<f32, String> {
        out_lane.fill(0.0);
        if remote_selected.is_empty() {
            return Ok(0.0);
        }
        Err(REMOTE_TRANSPORT_UNAVAILABLE.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shard_map_parsing_and_standalone_remote_rejection() {
        let local = ExpertShardMap::new_local(4, 16);
        assert!(!local.has_remote_hosts());
        assert!(local.is_local(2, 7));

        let hybrid =
            ExpertShardMap::parse_spec("0..8=local,8..16=127.0.0.1:8089", 4, 16).expect("parse");
        assert!(hybrid.has_remote_hosts());
        assert!(hybrid.is_local(0, 0));
        assert!(!hybrid.is_local(0, 8));
        assert_eq!(
            hybrid.host_of(0, 8),
            &ExpertHost::RemoteTcp {
                endpoint: "127.0.0.1:8089".parse().unwrap()
            }
        );
    }
}
