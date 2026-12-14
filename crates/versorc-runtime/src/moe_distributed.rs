//! Distributed and Parallel Mixture-of-Experts Runtime Adapter (Powered by `versorc-libdis` v0.2.0).
//!
//! Bridges the standalone `versorc-libdis` VDAT v2.0 transport engine (`SyncVdatServer`,
//! `PersistentSocketPool` with `TCP_QUICKACK`, `IpcShmServer`/`IpcShmClient` via `iceoryx2`,
//! `DeterministicAssembler`, and `LibdisBottleneckProfiler`) with GGUF model tensors and
//! `.vrc` INT4/`VrcAsym64`/`Clifford3` engines in `versorc-runtime`.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::RwLock;
use rayon::prelude::*;
use versorc_core::gguf::GgufMmapTensorReader;

use crate::moe::{accumulate_expert_scratch, MoeShape};

// Re-export decoupled VDAT v2.0 types from `versorc-libdis`
pub use versorc_libdis::{
    read_f32_slice_unaligned, split_pod_prefix, tune_low_latency_tcp_socket,
    validate_f32_finite_slice, ComputeEndpoint, DeterministicAssembler, DiscoveredPeerNode,
    EndpointContext, EndpointError, EndpointRegistry, ExpertHost, ExpertShardMap, IpcShmClient,
    IpcShmServer, LibdisAuditMetrics, LibdisBottleneckProfiler, MoeBatchDesc,
    OrganicBottleneckReport, PersistentSocketPool, SyncVdatServer, Universal64Backend,
    VdatDiscoveryBeacon, VdatWireHeader, ENDPOINT_VERSORC_MOE, FLAG_AUTH_BLAKE3, FLAG_CRC32C,
    MAX_WIRE_D_MODEL, MSG_COMPUTE_REQ, MSG_COMPUTE_RESP, MSG_PING, MSG_PONG, VDAT_WIRE_MAGIC,
};

/// `versorc-moe` endpoint opcode for batched routed-expert forward evaluation (`0x0200` / `0x0201`).
pub const MOE_OPCODE_EXPERT_BATCH_FWD: u16 = 0x0201;

// ============================================================================
// SCRATCHPAD & COMPUTE SHARD KERNEL TRAIT (GGUF, .VRC INT4, AUTONOMOUS V6)
// ============================================================================

/// Reusable per-thread working buffers for SwiGLU expert evaluation (zero hot-path allocs).
pub struct MoeScratchpad {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub act: Vec<f32>,
    pub out: Vec<f32>,
}

impl MoeScratchpad {
    pub fn new(d_model: usize, d_ff: usize) -> Self {
        Self {
            gate: vec![0.0f32; d_ff],
            up: vec![0.0f32; d_ff],
            act: vec![0.0f32; d_ff],
            out: vec![0.0f32; d_model],
        }
    }

    pub fn reset(&mut self) {
        self.gate.fill(0.0);
        self.up.fill(0.0);
        self.act.fill(0.0);
        self.out.fill(0.0);
    }
}

/// Domain kernel trait implemented by GGUF, legacy `.vrc` INT4, and autonomous `.vrc` v6 engines.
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

/// GGUF-backed implementation of [`ComputeShardKernel`].
pub struct GgufShardKernel {
    pub reader: Arc<GgufMmapTensorReader>,
    pub shape: MoeShape,
}

impl ComputeShardKernel for GgufShardKernel {
    fn evaluate_shard(
        &self,
        layer: usize,
        expert: usize,
        routing_weight: f32,
        x_in: &[f32],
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

/// Tuple of `(w_gate_packed, gate_scale, w_up_packed, up_scale, w_down_packed, down_scale)`.
pub type VrcExpertPayload = (Vec<u8>, f32, Vec<u8>, f32, Vec<u8>, f32);

/// `.vrc`-backed implementation of [`ComputeShardKernel`] for signed INT4 weights.
pub struct VrcInt4ShardKernel {
    pub d_model: usize,
    pub d_ff: usize,
    /// Vector of `(w_gate_packed, gate_scale, w_up_packed, up_scale, w_down_packed, down_scale)` per expert.
    pub experts: Vec<VrcExpertPayload>,
}

impl ComputeShardKernel for VrcInt4ShardKernel {
    fn evaluate_shard(
        &self,
        _layer: usize,
        expert: usize,
        routing_weight: f32,
        x_in: &[f32],
        scratch: &mut MoeScratchpad,
        y_acc: &mut [f32],
    ) -> Result<(), String> {
        if expert >= self.experts.len() {
            return Err(format!(
                "VrcInt4ShardKernel: expert {} out of bounds ({})",
                expert,
                self.experts.len()
            ));
        }
        let (ref g_pack, g_scale, ref u_pack, u_scale, ref d_pack, d_scale) = self.experts[expert];

        let d = self.d_model;
        let d_ff = self.d_ff;

        for r in 0..d_ff {
            let row_bytes = d / 2;
            let g_row = &g_pack[r * row_bytes..(r + 1) * row_bytes];
            let u_row = &u_pack[r * row_bytes..(r + 1) * row_bytes];
            let g_val = versorc_libdis::dot_int4_signed_row_dispatched(g_row, g_scale, x_in);
            let u_val = versorc_libdis::dot_int4_signed_row_dispatched(u_row, u_scale, x_in);
            scratch.gate[r] = g_val;
            scratch.up[r] = u_val;
            scratch.act[r] = versorc_libdis::silu_f32(g_val) * u_val;
        }

        scratch.out.fill(0.0);
        for r in 0..d {
            let row_bytes = d_ff / 2;
            let d_row = &d_pack[r * row_bytes..(r + 1) * row_bytes];
            scratch.out[r] = versorc_libdis::dot_int4_signed_row_dispatched(
                d_row,
                d_scale,
                &scratch.act[..d_ff],
            );
        }

        versorc_libdis::saxpy_accumulate_dispatched(routing_weight, &scratch.out[..d], y_acc);
        Ok(())
    }
}

/// Autonomous `.vrc` v6 implementation of [`ComputeShardKernel`] supporting both
/// `Clifford3` (`VRC_EXPERT_FORMAT_CLIFFORD3`, 64-byte cache-line blocks) and
/// `VrcAsym64` (`VRC_EXPERT_FORMAT_ASYM64`, 36-byte blocks).
pub struct VrcAutonomousShardKernel {
    pub vrc: Arc<versorc_core::vrc::VrcAutonomousModel>,
    pub d_model: usize,
    pub d_ff: usize,
    pub versor_seed: u64,
    pub versor_d: Option<versorc_math::versor::DyadicWalshVersor>,
    pub versor_ff: Option<versorc_math::versor::DyadicWalshVersor>,
}

impl VrcAutonomousShardKernel {
    pub fn new(vrc: Arc<versorc_core::vrc::VrcAutonomousModel>) -> Self {
        let d_model = vrc.header.d_model as usize;
        let d_ff = vrc.header.moe_expert_dim as usize;
        let versor_seed = vrc.global_tensors.resolved_versor_seed();
        let is_clifford = vrc.header.is_clifford_rotated()
            || vrc
                .moe_expert_entry(0, 0)
                .map(|e| versorc_core::vrc::is_clifford_format(e.format_type))
                .unwrap_or(false);
        let versor_d = if is_clifford && d_model > 0 {
            Some(versorc_math::versor::DyadicWalshVersor::new(
                d_model.div_ceil(128) * 128,
                versor_seed,
            ))
        } else {
            None
        };
        let versor_ff = if is_clifford && d_ff > 0 {
            Some(versorc_math::versor::DyadicWalshVersor::new(
                d_ff.div_ceil(128) * 128,
                versor_seed,
            ))
        } else {
            None
        };
        Self {
            vrc,
            d_model,
            d_ff,
            versor_seed,
            versor_d,
            versor_ff,
        }
    }

    pub fn shape(&self) -> MoeShape {
        let h = &self.vrc.header;
        MoeShape {
            n_layers: h.n_layers as usize,
            d_model: h.d_model as usize,
            n_experts: h.n_experts as usize,
            top_k: h.n_experts_active as usize,
            d_ff_expert: h.moe_expert_dim as usize,
            has_shared_expert: h.n_shared_experts > 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_shard_slices(
        &self,
        layer: usize,
        expert: usize,
        routing_weight: f32,
        x_in: &[f32],
        gate_buf: &mut [f32],
        up_buf: &mut [f32],
        act_buf: &mut [f32],
        out_buf: &mut [f32],
        y_acc: &mut [f32],
    ) -> Result<(), String> {
        let d = self.d_model;
        let d_ff = self.d_ff;
        if x_in.len() < d {
            return Err(format!(
                "VrcAutonomousShardKernel: x_in length {} < d_model {}",
                x_in.len(),
                d
            ));
        }
        if y_acc.len() < d {
            return Err(format!(
                "VrcAutonomousShardKernel: y_acc length {} < d_model {}",
                y_acc.len(),
                d
            ));
        }

        let entry = self.vrc.moe_expert_entry(layer, expert).ok_or_else(|| {
            format!(
                "VrcAutonomousShardKernel: missing expert entry ({}, {})",
                layer, expert
            )
        })?;
        let bytes = self.vrc.moe_expert_bytes(layer, expert).ok_or_else(|| {
            format!(
                "VrcAutonomousShardKernel: missing expert payload ({}, {})",
                layer, expert
            )
        })?;

        let g_len = entry.gate_bytes as usize;
        let u_len = entry.up_bytes as usize;
        let d_len = entry.down_bytes as usize;
        let total = g_len
            .checked_add(u_len)
            .and_then(|v| v.checked_add(d_len))
            .ok_or_else(|| "VrcAutonomousShardKernel: expert slice size overflow".to_string())?;
        if bytes.len() < total {
            return Err(format!(
                "VrcAutonomousShardKernel: expert ({}, {}) bytes {} < {}",
                layer,
                expert,
                bytes.len(),
                total
            ));
        }
        let g_bytes = &bytes[0..g_len];
        let u_bytes = &bytes[g_len..g_len + u_len];
        let d_bytes = &bytes[g_len + u_len..total];

        if versorc_core::vrc::is_clifford_format(entry.format_type) {
            let d_padded = d.div_ceil(128) * 128;
            let mut x_rot = vec![0.0f32; d_padded];
            x_rot[..d].copy_from_slice(&x_in[..d]);
            if let Some(ref v) = self.versor_d {
                v.apply_in_place(&mut x_rot);
            } else {
                versorc_math::versor::DyadicWalshVersor::new(d_padded, self.versor_seed)
                    .apply_in_place(&mut x_rot);
            }

            versorc_core::vrc::matvec_clifford_any_parallel(
                entry.format_type,
                g_bytes,
                d_ff,
                d_padded,
                &x_rot,
                &mut gate_buf[..d_ff],
            );
            versorc_core::vrc::matvec_clifford_any_parallel(
                entry.format_type,
                u_bytes,
                d_ff,
                d_padded,
                &x_rot,
                &mut up_buf[..d_ff],
            );

            for i in 0..d_ff {
                act_buf[i] = versorc_libdis::silu_f32(gate_buf[i]) * up_buf[i];
            }

            let ff_padded = d_ff.div_ceil(128) * 128;
            let mut act_rot = vec![0.0f32; ff_padded];
            act_rot[..d_ff].copy_from_slice(&act_buf[..d_ff]);
            if let Some(ref v) = self.versor_ff {
                v.apply_in_place(&mut act_rot);
            } else {
                versorc_math::versor::DyadicWalshVersor::new(ff_padded, self.versor_seed)
                    .apply_in_place(&mut act_rot);
            }

            out_buf[..d].fill(0.0);
            versorc_core::vrc::matvec_clifford_any_parallel(
                entry.format_type,
                d_bytes,
                d,
                ff_padded,
                &act_rot,
                &mut out_buf[..d],
            );
        } else {
            let x_sums = versorc_core::gguf::block_sums(&x_in[..d]);
            versorc_core::gguf::matvec_asym64(
                g_bytes,
                d_ff,
                d,
                &x_in[..d],
                &x_sums,
                &mut gate_buf[..d_ff],
            );
            versorc_core::gguf::matvec_asym64(
                u_bytes,
                d_ff,
                d,
                &x_in[..d],
                &x_sums,
                &mut up_buf[..d_ff],
            );

            for i in 0..d_ff {
                act_buf[i] = versorc_libdis::silu_f32(gate_buf[i]) * up_buf[i];
            }

            let act_sums = versorc_core::gguf::block_sums(&act_buf[..d_ff]);
            out_buf[..d].fill(0.0);
            versorc_core::gguf::matvec_asym64(
                d_bytes,
                d,
                d_ff,
                &act_buf[..d_ff],
                &act_sums,
                &mut out_buf[..d],
            );
        }

        versorc_libdis::saxpy_accumulate_dispatched(routing_weight, &out_buf[..d], &mut y_acc[..d]);
        Ok(())
    }
}

impl ComputeShardKernel for VrcAutonomousShardKernel {
    fn evaluate_shard(
        &self,
        layer: usize,
        expert: usize,
        routing_weight: f32,
        x_in: &[f32],
        scratch: &mut MoeScratchpad,
        y_acc: &mut [f32],
    ) -> Result<(), String> {
        self.evaluate_shard_slices(
            layer,
            expert,
            routing_weight,
            x_in,
            &mut scratch.gate,
            &mut scratch.up,
            &mut scratch.act,
            &mut scratch.out,
            y_acc,
        )
    }
}

// ============================================================================
// VERSORC-MOE VDAT v2.0 COMPUTE ENDPOINT (0x0200 / 0x0201)
// ============================================================================

/// Encodes a `MOE_EXPERT_BATCH_FWD` (`0x0201`) payload:
/// `MoeBatchDesc (16B) || expert_ids: [u32; n] || routing_weights: [f32; n] || activation: [f32; d_model]`.
pub fn encode_moe_batch_payload(
    layer_idx: usize,
    d_model: usize,
    experts_and_weights: &[(usize, f32)],
    activation: &[f32],
) -> Vec<u8> {
    let n = experts_and_weights.len();
    let desc = MoeBatchDesc {
        layer_idx: layer_idx as u32,
        d_model: d_model as u32,
        n_experts: n as u16,
        quant_fmt: 0,
        dtype_act: 0,
        flags: 0,
    };
    let total_bytes = std::mem::size_of::<MoeBatchDesc>() + n * 4 + n * 4 + d_model * 4;
    let mut payload = Vec::with_capacity(total_bytes);
    payload.extend_from_slice(bytemuck::bytes_of(&desc));
    for &(expert_id, _) in experts_and_weights {
        payload.extend_from_slice(&(expert_id as u32).to_le_bytes());
    }
    for &(_, weight) in experts_and_weights {
        payload.extend_from_slice(&weight.to_le_bytes());
    }
    for &val in &activation[..d_model] {
        payload.extend_from_slice(&val.to_le_bytes());
    }
    payload
}

/// `versorc-libdis` [`ComputeEndpoint`] adapter (`ENDPOINT_VERSORC_MOE = 0x0200`) serving
/// batched MoE expert evaluations over VDAT v2.0 TCP and `iceoryx2` IPC transports.
pub struct VersorcMoeShardEndpoint<K: ComputeShardKernel> {
    pub kernel: Arc<K>,
    pub d_model: usize,
    pub d_ff: usize,
}

impl<K: ComputeShardKernel> VersorcMoeShardEndpoint<K> {
    pub fn new(kernel: Arc<K>, d_model: usize, d_ff: usize) -> Self {
        Self {
            kernel,
            d_model,
            d_ff,
        }
    }
}

impl<K: ComputeShardKernel + 'static> ComputeEndpoint for VersorcMoeShardEndpoint<K> {
    fn endpoint_id(&self) -> u16 {
        ENDPOINT_VERSORC_MOE
    }

    fn name(&self) -> &'static str {
        "versorc-moe"
    }

    fn execute(
        &self,
        ctx: &EndpointContext,
        input: &[u8],
        out_buf: &mut Vec<u8>,
    ) -> Result<(), EndpointError> {
        if ctx.opcode != MOE_OPCODE_EXPERT_BATCH_FWD {
            return Err(EndpointError::UnknownOpcode {
                endpoint_id: ENDPOINT_VERSORC_MOE,
                opcode: ctx.opcode,
            });
        }

        let (desc, rest) = split_pod_prefix::<MoeBatchDesc>(input).ok_or_else(|| {
            EndpointError::InvalidPayload("MOE_EXPERT_BATCH_FWD payload shorter than 16B desc".into())
        })?;

        let n_experts = desc.n_experts as usize;
        let d_model = desc.d_model as usize;
        if n_experts == 0 {
            return Err(EndpointError::InvalidPayload(
                "MOE_EXPERT_BATCH_FWD requires n_experts > 0".into(),
            ));
        }
        if d_model != self.d_model || desc.d_model > MAX_WIRE_D_MODEL {
            return Err(EndpointError::InvalidPayload(format!(
                "MOE_EXPERT_BATCH_FWD d_model {} != worker d_model {}",
                d_model, self.d_model
            )));
        }

        let ids_bytes = n_experts
            .checked_mul(4)
            .ok_or_else(|| EndpointError::InvalidPayload("expert_ids length overflow".into()))?;
        let weights_bytes = ids_bytes;
        let act_bytes = d_model
            .checked_mul(4)
            .ok_or_else(|| EndpointError::InvalidPayload("activation length overflow".into()))?;
        let expected_rest = ids_bytes
            .checked_add(weights_bytes)
            .and_then(|v| v.checked_add(act_bytes))
            .ok_or_else(|| EndpointError::InvalidPayload("batch payload length overflow".into()))?;
        if rest.len() != expected_rest {
            return Err(EndpointError::InvalidPayload(format!(
                "MOE_EXPERT_BATCH_FWD body len {} != expected {}",
                rest.len(),
                expected_rest
            )));
        }

        let ids_slice = &rest[0..ids_bytes];
        let weights_slice = &rest[ids_bytes..ids_bytes + weights_bytes];
        let act_slice = &rest[ids_bytes + weights_bytes..expected_rest];

        let mut weights = vec![0.0f32; n_experts];
        read_f32_slice_unaligned(weights_slice, &mut weights)
            .map_err(|e| EndpointError::InvalidPayload(e.to_string()))?;
        validate_f32_finite_slice(&weights)
            .map_err(|e| EndpointError::InvalidPayload(e.to_string()))?;

        let mut activation = vec![0.0f32; d_model];
        read_f32_slice_unaligned(act_slice, &mut activation)
            .map_err(|e| EndpointError::InvalidPayload(e.to_string()))?;
        validate_f32_finite_slice(&activation)
            .map_err(|e| EndpointError::InvalidPayload(e.to_string()))?;

        let mut batch: Vec<(usize, f32)> = Vec::with_capacity(n_experts);
        for (i, chunk) in ids_slice.as_chunks::<4>().0.iter().enumerate() {
            let expert_id = u32::from_le_bytes(*chunk) as usize;
            batch.push((expert_id, weights[i]));
        }
        // Canonical ascending expert order guarantees IEEE-754 determinism across peers
        batch.sort_by_key(|&(expert_id, _)| expert_id);

        let mut scratch = MoeScratchpad::new(self.d_model, self.d_ff);
        let mut y_acc = vec![0.0f32; self.d_model];
        let layer = desc.layer_idx as usize;

        for (expert_id, weight) in batch {
            scratch.reset();
            self.kernel
                .evaluate_shard(layer, expert_id, weight, &activation, &mut scratch, &mut y_acc)
                .map_err(EndpointError::ExecutionFailed)?;
        }

        out_buf.clear();
        out_buf.reserve(self.d_model * 4);
        for &val in &y_acc {
            out_buf.extend_from_slice(&val.to_le_bytes());
        }
        Ok(())
    }
}

// ============================================================================
// REMOTE WORKER SERVER DAEMON (POWERED BY SyncVdatServer & IpcShmServer)
// ============================================================================

/// Remote Worker Service serving [`VersorcMoeShardEndpoint`] over `versorc-libdis`
/// VDAT v2.0 (`SyncVdatServer` on TCP and optional `IpcShmServer` on `iceoryx2` SHM).
pub struct MoeWorkerServer<K: ComputeShardKernel + 'static = GgufShardKernel> {
    pub kernel: Arc<K>,
    pub d_model: usize,
    pub d_ff: usize,
    pub bind_addr: SocketAddr,
    pub ipc_channel: Option<String>,
    pub shutdown: Arc<AtomicBool>,
    pub max_connections: usize,
    pub auth_key: Option<[u8; 32]>,
}

impl MoeWorkerServer<GgufShardKernel> {
    pub fn new(reader: Arc<GgufMmapTensorReader>, shape: MoeShape, bind_addr: SocketAddr) -> Self {
        let kernel = Arc::new(GgufShardKernel { reader, shape });
        Self::new_with_kernel(kernel, shape.d_model, shape.d_ff_expert, bind_addr)
    }
}

impl MoeWorkerServer<VrcAutonomousShardKernel> {
    pub fn new_autonomous(
        vrc: Arc<versorc_core::vrc::VrcAutonomousModel>,
        bind_addr: SocketAddr,
    ) -> Self {
        let kernel = Arc::new(VrcAutonomousShardKernel::new(vrc));
        let d_model = kernel.d_model;
        let d_ff = kernel.d_ff;
        Self::new_with_kernel(kernel, d_model, d_ff, bind_addr)
    }
}

impl<K: ComputeShardKernel + 'static> MoeWorkerServer<K> {
    pub fn new_with_kernel(
        kernel: Arc<K>,
        d_model: usize,
        d_ff: usize,
        bind_addr: SocketAddr,
    ) -> Self {
        Self {
            kernel,
            d_model,
            d_ff,
            bind_addr,
            ipc_channel: None,
            shutdown: Arc::new(AtomicBool::new(false)),
            max_connections: 64,
            auth_key: None,
        }
    }

    pub fn with_auth_key(mut self, key: [u8; 32]) -> Self {
        self.auth_key = Some(key);
        self
    }

    pub fn with_max_connections(mut self, max: usize) -> Self {
        self.max_connections = max;
        self
    }

    pub fn with_ipc_channel(mut self, channel: impl Into<String>) -> Self {
        self.ipc_channel = Some(channel.into());
        self
    }

    pub fn shutdown_handle(&self) -> Arc<AtomicBool> {
        self.shutdown.clone()
    }

    fn build_registry(&self) -> Arc<EndpointRegistry> {
        let mut registry = EndpointRegistry::new();
        registry.register(VersorcMoeShardEndpoint::new(
            Arc::clone(&self.kernel),
            self.d_model,
            self.d_ff,
        ));
        Arc::new(registry)
    }

    /// Spawns the `SyncVdatServer` TCP worker loop (and optional `IpcShmServer` if configured)
    /// without busy-polling `sleep(1ms)` loops.
    pub fn spawn_background(self) -> std::thread::JoinHandle<()> {
        let registry = self.build_registry();

        // Optionally start zero-copy iceoryx2 IPC server alongside TCP
        let ipc_handle = if let Some(ref channel) = self.ipc_channel {
            let mut ipc_srv = IpcShmServer::new(channel.clone(), Arc::clone(&registry));
            ipc_srv.shutdown = Arc::clone(&self.shutdown);
            if let Some(key) = self.auth_key {
                ipc_srv = ipc_srv.with_auth_key(key);
            }
            match ipc_srv.spawn() {
                Ok(h) => Some(h),
                Err(e) => {
                    eprintln!(
                        "[MoeWorkerServer] Failed to start IPC SHM server '{}': {}",
                        channel, e
                    );
                    None
                }
            }
        } else {
            None
        };

        let mut tcp_srv = SyncVdatServer::new(self.bind_addr, registry);
        tcp_srv.shutdown = Arc::clone(&self.shutdown);
        tcp_srv = tcp_srv.with_max_connections(self.max_connections);
        if let Some(key) = self.auth_key {
            tcp_srv = tcp_srv.with_auth_key(key);
        }

        match tcp_srv.spawn() {
            Ok((_bound, tcp_handle)) => {
                if let Some(ih) = ipc_handle {
                    std::thread::spawn(move || {
                        let _ = tcp_handle.join();
                        let _ = ih.join();
                    })
                } else {
                    tcp_handle
                }
            }
            Err(e) => {
                eprintln!(
                    "[MoeWorkerServer] Failed to bind VDAT TCP server {}: {}",
                    self.bind_addr, e
                );
                if let Some(ih) = ipc_handle {
                    ih
                } else {
                    std::thread::spawn(|| {})
                }
            }
        }
    }

    /// Spawns ONLY a zero-copy `iceoryx2` `IpcShmServer` on `channel_name` (e.g. `"/versorc/worker0"`).
    pub fn spawn_ipc(self, channel_name: &str) -> std::io::Result<std::thread::JoinHandle<()>> {
        let registry = self.build_registry();
        let mut ipc_srv = IpcShmServer::new(channel_name, registry);
        ipc_srv.shutdown = Arc::clone(&self.shutdown);
        if let Some(key) = self.auth_key {
            ipc_srv = ipc_srv.with_auth_key(key);
        }
        ipc_srv.spawn()
    }
}

// ============================================================================
// PARALLEL & DISTRIBUTED DISPATCHER (VDAT v2.0 TCP + ICEORYX2 IPC + ASSEMBLER)
// ============================================================================

pub const MAX_TOP_K: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum RemoteDestination {
    Tcp(SocketAddr),
    Ipc(String),
}

struct RemoteBatchGroup {
    dest: RemoteDestination,
    min_expert: usize,
    experts: Vec<(usize, f32)>,
    total_weight: f32,
    success: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct RemoteTaskSlot {
    pub expert: usize,
    pub weight: f32,
    pub endpoint: SocketAddr,
    pub success: bool,
}

impl Default for RemoteTaskSlot {
    fn default() -> Self {
        Self {
            expert: 0,
            weight: 0.0,
            endpoint: SocketAddr::from(([127, 0, 0, 1], 0)),
            success: false,
        }
    }
}

/// Evaluates routed experts across local threads, remote TCP VDAT v2.0 peers, and
/// local `iceoryx2` zero-copy IPC workers using `versorc-libdis`.
pub struct ParallelDistributedMoEDispatcher {
    pub reader: Arc<GgufMmapTensorReader>,
    pub autonomous_kernel: Option<Arc<VrcAutonomousShardKernel>>,
    pub shape: MoeShape,
    pub shard_map: ExpertShardMap,
    pub slot_pool: versorc_tiering::SlotScratchpadPool,
    pub socket_pool: Arc<PersistentSocketPool>,
    pub ipc_clients: Arc<RwLock<HashMap<String, Arc<IpcShmClient>>>>,
    pub profiler: Arc<LibdisBottleneckProfiler>,
    pub auth_key: Option<[u8; 32]>,
    pub next_seq: Arc<AtomicU64>,
    pub next_job_id: Arc<AtomicU32>,
    /// Experts evaluated by a remote TCP or IPC worker (not a local fallback).
    pub remote_dispatches: AtomicU64,
    /// Remote-selected experts that silently became local work.
    pub remote_fallbacks: AtomicU64,
    /// Remote RPC timeouts or dropped connections.
    pub remote_timeouts: AtomicU64,
    /// Fixed 64-byte aligned preallocated slots for remote expert partials: `MAX_TOP_K * d_model`.
    pub remote_slots: versorc_tiering::PageAlignedBuffer<f32>,
    /// Pre-allocated 64-byte aligned remote accumulator lane: `d_model`.
    pub remote_lane: versorc_tiering::PageAlignedBuffer<f32>,
    /// Reusable fixed slot buffer for tracking concurrent remote tasks.
    pub task_slots: [RemoteTaskSlot; MAX_TOP_K],
}

impl ParallelDistributedMoEDispatcher {
    pub fn new(
        reader: Arc<GgufMmapTensorReader>,
        shape: MoeShape,
        shard_map: ExpertShardMap,
    ) -> Self {
        let slot_pool = versorc_tiering::SlotScratchpadPool::new(
            shape.top_k.max(MAX_TOP_K),
            shape.d_model,
            shape.d_ff_expert,
        );
        let remote_slots = versorc_tiering::alloc_page_aligned_f32(shape.d_model * MAX_TOP_K);
        let remote_lane = versorc_tiering::alloc_page_aligned_f32(shape.d_model);

        Self {
            reader,
            autonomous_kernel: None,
            shape,
            shard_map,
            slot_pool,
            socket_pool: Arc::new(PersistentSocketPool::default()),
            ipc_clients: Arc::new(RwLock::new(HashMap::new())),
            profiler: Arc::new(LibdisBottleneckProfiler::new()),
            auth_key: None,
            next_seq: Arc::new(AtomicU64::new(1)),
            next_job_id: Arc::new(AtomicU32::new(1)),
            remote_dispatches: AtomicU64::new(0),
            remote_fallbacks: AtomicU64::new(0),
            remote_timeouts: AtomicU64::new(0),
            remote_slots,
            remote_lane,
            task_slots: [RemoteTaskSlot::default(); MAX_TOP_K],
        }
    }

    pub fn new_autonomous(
        vrc: Arc<versorc_core::vrc::VrcAutonomousModel>,
        shard_map: ExpertShardMap,
    ) -> Self {
        let kernel = Arc::new(VrcAutonomousShardKernel::new(vrc));
        let shape = kernel.shape();
        let mut disp = Self::new(Arc::new(GgufMmapTensorReader::empty()), shape, shard_map);
        disp.autonomous_kernel = Some(kernel);
        disp
    }

    pub fn with_auth_key(mut self, key: [u8; 32]) -> Self {
        self.auth_key = Some(key);
        self.socket_pool = Arc::new(PersistentSocketPool::default().with_auth_key(key));
        self.ipc_clients.write().clear();
        self
    }

    pub fn fallbacks(&self) -> u64 {
        self.remote_fallbacks.load(Ordering::Relaxed)
    }

    pub fn remote_count(&self) -> u64 {
        self.remote_dispatches.load(Ordering::Relaxed)
    }

    pub fn timeouts(&self) -> u64 {
        self.remote_timeouts.load(Ordering::Relaxed)
    }

    pub fn bottleneck_report(&self) -> OrganicBottleneckReport {
        self.profiler.generate_report()
    }

    fn get_or_connect_ipc(
        ipc_clients: &RwLock<HashMap<String, Arc<IpcShmClient>>>,
        channel_name: &str,
        d_model: usize,
        auth_key: Option<[u8; 32]>,
    ) -> std::io::Result<Arc<IpcShmClient>> {
        if let Some(existing) = ipc_clients.read().get(channel_name) {
            return Ok(Arc::clone(existing));
        }
        let mut map = ipc_clients.write();
        if let Some(existing) = map.get(channel_name) {
            return Ok(Arc::clone(existing));
        }
        let init_len = (d_model * 4 + 256).max(4096);
        let mut client = IpcShmClient::connect(channel_name, init_len, Duration::from_millis(2000))?;
        if let Some(key) = auth_key {
            client = client.with_auth_key(key);
        }
        let arc = Arc::new(client);
        map.insert(channel_name.to_string(), Arc::clone(&arc));
        Ok(arc)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_remote_tasks(
        sock_pool: &Arc<PersistentSocketPool>,
        ipc_clients: &Arc<RwLock<HashMap<String, Arc<IpcShmClient>>>>,
        auth_key: Option<[u8; 32]>,
        next_seq: &AtomicU64,
        next_job_id: &AtomicU32,
        prof: &Arc<LibdisBottleneckProfiler>,
        dispatches: &AtomicU64,
        timeouts: &AtomicU64,
        shard_map: &ExpertShardMap,
        remote_slots: &mut [f32],
        layer: usize,
        d: usize,
        x: &[f32],
        remote_tasks: &[(usize, f32)],
        out_lane: &mut [f32],
    ) -> Result<f32, String> {
        if out_lane.len() < d {
            return Err(format!(
                "out_lane buffer length {} < d_model {}",
                out_lane.len(),
                d
            ));
        }
        out_lane[..d].fill(0.0);

        if remote_tasks.is_empty() {
            return Ok(0.0);
        }

        // 1. Group remote tasks by destination (TCP peer or IPC channel) for batched RPC
        let mut grouped: Vec<RemoteBatchGroup> = Vec::new();
        for &(expert, weight) in remote_tasks.iter().take(MAX_TOP_K) {
            let dest = match shard_map.host_of(layer, expert) {
                ExpertHost::RemoteTcp { endpoint } => RemoteDestination::Tcp(*endpoint),
                ExpertHost::LocalIpc { channel_name } => {
                    RemoteDestination::Ipc(channel_name.clone())
                }
                _ => continue,
            };
            if let Some(g) = grouped.iter_mut().find(|g| g.dest == dest) {
                g.experts.push((expert, weight));
                g.total_weight += weight;
                if expert < g.min_expert {
                    g.min_expert = expert;
                }
            } else {
                grouped.push(RemoteBatchGroup {
                    dest,
                    min_expert: expert,
                    experts: vec![(expert, weight)],
                    total_weight: weight,
                    success: false,
                });
            }
        }

        if grouped.is_empty() {
            return Ok(0.0);
        }

        // Deterministic canonical order by minimum expert_id (ISO/IEC 42001 AI Determinism)
        grouped.sort_by_key(|g| g.min_expert);
        for g in &mut grouped {
            g.experts.sort_by_key(|&(expert_id, _)| expert_id);
        }

        let n_groups = grouped.len().min(MAX_TOP_K);
        grouped.truncate(n_groups);

        let job_id = next_job_id.fetch_add(1, Ordering::Relaxed);
        let stage_idx = layer as u16;
        let expected_bytes = d * 4;

        let active_slots = &mut remote_slots[..n_groups * d];

        // 2. Dispatch all destination batches in parallel directly into preallocated `remote_slots`
        active_slots
            .par_chunks_exact_mut(d)
            .zip(grouped.par_iter_mut().enumerate())
            .for_each(|(slot_out, (chunk_idx, group))| {
                let payload = encode_moe_batch_payload(layer, d, &group.experts, x);
                let out_bytes: &mut [u8] = bytemuck::cast_slice_mut(slot_out);
                prof.remote_requests_total.fetch_add(1, Ordering::Relaxed);
                let t_rpc = Instant::now();

                match &group.dest {
                    RemoteDestination::Tcp(endpoint) => {
                        let seq = next_seq.fetch_add(1, Ordering::Relaxed);
                        match sock_pool.call_into_slice(
                            *endpoint,
                            seq,
                            job_id,
                            stage_idx,
                            chunk_idx as u16,
                            ENDPOINT_VERSORC_MOE,
                            MOE_OPCODE_EXPERT_BATCH_FWD,
                            0,
                            &payload,
                            out_bytes,
                        ) {
                            Ok((reused, bytes_written)) if bytes_written == expected_bytes => {
                                prof.wire_rpc_roundtrip_ns.fetch_add(
                                    t_rpc.elapsed().as_nanos() as u64,
                                    Ordering::Relaxed,
                                );
                                if reused {
                                    prof.pool_reused_hits.fetch_add(1, Ordering::Relaxed);
                                } else {
                                    prof.pool_cold_connects.fetch_add(1, Ordering::Relaxed);
                                }
                                dispatches.fetch_add(group.experts.len() as u64, Ordering::Relaxed);
                                group.success = true;
                            }
                            Ok((_reused, bytes_written)) => {
                                timeouts.fetch_add(1, Ordering::Relaxed);
                                prof.fallback_triggers.fetch_add(1, Ordering::Relaxed);
                                group.success = false;
                                slot_out.fill(0.0);
                                eprintln!(
                                    "[MoeDispatcher] VDAT TCP reply length mismatch from {}: got {}, expected {}",
                                    endpoint, bytes_written, expected_bytes
                                );
                            }
                            Err(e) => {
                                timeouts.fetch_add(1, Ordering::Relaxed);
                                prof.fallback_triggers.fetch_add(1, Ordering::Relaxed);
                                group.success = false;
                                slot_out.fill(0.0);
                                eprintln!(
                                    "[MoeDispatcher] DISTRIBUTED TIMEOUT/DROP: peer {} unreachable ({}); {} expert(s) on layer {} dropped for bounded deadline.",
                                    endpoint,
                                    e,
                                    group.experts.len(),
                                    layer
                                );
                            }
                        }
                    }
                    RemoteDestination::Ipc(channel_name) => {
                        match Self::get_or_connect_ipc(ipc_clients, channel_name, d, auth_key)
                            .and_then(|client| {
                                client.call_into_slice(
                                    job_id,
                                    stage_idx,
                                    chunk_idx as u16,
                                    ENDPOINT_VERSORC_MOE,
                                    MOE_OPCODE_EXPERT_BATCH_FWD,
                                    0,
                                    &payload,
                                    out_bytes,
                                )
                            }) {
                            Ok(bytes_written) if bytes_written == expected_bytes => {
                                prof.wire_rpc_roundtrip_ns.fetch_add(
                                    t_rpc.elapsed().as_nanos() as u64,
                                    Ordering::Relaxed,
                                );
                                prof.pool_reused_hits.fetch_add(1, Ordering::Relaxed);
                                dispatches.fetch_add(group.experts.len() as u64, Ordering::Relaxed);
                                group.success = true;
                            }
                            Ok(bytes_written) => {
                                timeouts.fetch_add(1, Ordering::Relaxed);
                                prof.fallback_triggers.fetch_add(1, Ordering::Relaxed);
                                group.success = false;
                                slot_out.fill(0.0);
                                eprintln!(
                                    "[MoeDispatcher] IPC SHM reply length mismatch from '{}': got {}, expected {}",
                                    channel_name, bytes_written, expected_bytes
                                );
                            }
                            Err(e) => {
                                timeouts.fetch_add(1, Ordering::Relaxed);
                                prof.fallback_triggers.fetch_add(1, Ordering::Relaxed);
                                group.success = false;
                                slot_out.fill(0.0);
                                eprintln!(
                                    "[MoeDispatcher] IPC SHM ERROR on '{}': {} ({} expert(s) on layer {} dropped).",
                                    channel_name,
                                    e,
                                    group.experts.len(),
                                    layer
                                );
                            }
                        }
                    }
                }
            });

        // 3. Deterministic ordered assembly via `DeterministicAssembler` (strict chunk_idx order)
        let mut failed_weight_sum = 0.0f32;
        let t_red = Instant::now();
        let mut assembler = DeterministicAssembler::new(stage_idx, n_groups);
        for (chunk_idx, group) in grouped.iter().enumerate() {
            if group.success {
                let slot_data = &remote_slots[chunk_idx * d..(chunk_idx + 1) * d];
                let bytes: &[u8] = bytemuck::cast_slice(slot_data);
                assembler
                    .insert_chunk(chunk_idx as u16, bytes.to_vec())
                    .map_err(|e| format!("DeterministicAssembler insert error: {}", e))?;
            } else {
                failed_weight_sum += group.total_weight;
                assembler
                    .insert_chunk(chunk_idx as u16, vec![0u8; expected_bytes])
                    .map_err(|e| format!("DeterministicAssembler zero-slot error: {}", e))?;
            }
        }

        assembler
            .reduce_f32_ordered(&mut out_lane[..d], |_chunk_idx, chunk_f32, acc| {
                versorc_libdis::saxpy_accumulate_dispatched(1.0, chunk_f32, acc);
            })
            .map_err(|e| format!("DeterministicAssembler reduce error: {}", e))?;

        prof.reduction_ns
            .fetch_add(t_red.elapsed().as_nanos() as u64, Ordering::Relaxed);

        Ok(failed_weight_sum)
    }

    /// Dispatches remote expert tasks (TCP or IPC) directly into the caller-provided `out_lane`
    /// (e.g. `vault.remote_lane`).
    pub fn dispatch_remote_into_lane(
        &mut self,
        layer: usize,
        x: &[f32],
        remote_tasks: &[(usize, f32)],
        out_lane: &mut [f32],
    ) -> Result<f32, String> {
        let d = self.shape.d_model;
        Self::execute_remote_tasks(
            &self.socket_pool,
            &self.ipc_clients,
            self.auth_key,
            &self.next_seq,
            &self.next_job_id,
            &self.profiler,
            &self.remote_dispatches,
            &self.remote_timeouts,
            &self.shard_map,
            &mut self.remote_slots,
            layer,
            d,
            x,
            remote_tasks,
            out_lane,
        )
    }

    /// Dispatches remote expert tasks (TCP or IPC) into the internal `self.remote_lane`.
    pub fn dispatch_remote(
        &mut self,
        layer: usize,
        x: &[f32],
        remote_tasks: &[(usize, f32)],
    ) -> Result<f32, String> {
        let d = self.shape.d_model;
        Self::execute_remote_tasks(
            &self.socket_pool,
            &self.ipc_clients,
            self.auth_key,
            &self.next_seq,
            &self.next_job_id,
            &self.profiler,
            &self.remote_dispatches,
            &self.remote_timeouts,
            &self.shard_map,
            &mut self.remote_slots,
            layer,
            d,
            x,
            remote_tasks,
            &mut self.remote_lane[..d],
        )
    }

    /// Evaluates the top-k selected experts, distributing between local CPU threads,
    /// remote TCP VDAT v2.0 peers, and local `iceoryx2` IPC workers according to `shard_map`.
    pub fn dispatch_layer(
        &mut self,
        layer: usize,
        x: &[f32],
        selected: &[(usize, f32)],
        out: &mut [f32],
    ) -> Result<(), String> {
        let d = self.shape.d_model;
        if out.len() < d {
            return Err(format!("out buffer length {} < d_model {}", out.len(), d));
        }
        out[..d].fill(0.0);

        let mut local_tasks: [(usize, f32); MAX_TOP_K] = [(0, 0.0); MAX_TOP_K];
        let mut n_local = 0;
        let mut remote_tasks: [(usize, f32); MAX_TOP_K] = [(0, 0.0); MAX_TOP_K];
        let mut n_remote = 0;

        for &(expert, weight) in selected {
            match self.shard_map.host_of(layer, expert) {
                ExpertHost::LocalCpu | ExpertHost::LocalGpu { .. } => {
                    if n_local < MAX_TOP_K {
                        local_tasks[n_local] = (expert, weight);
                        n_local += 1;
                    }
                }
                ExpertHost::RemoteTcp { .. } | ExpertHost::LocalIpc { .. } => {
                    if n_remote < MAX_TOP_K {
                        remote_tasks[n_remote] = (expert, weight);
                        n_remote += 1;
                    }
                }
            }
        }

        // 1. Local expert evaluation using lock-free SlotScratchpadPool directly into `out`
        if n_local > 0 {
            let t_loc = Instant::now();
            if let Some(ref auto_kernel) = self.autonomous_kernel {
                let kernel = auto_kernel.clone();
                self.slot_pool.execute_parallel(
                    &local_tasks[..n_local],
                    &mut out[..d],
                    |expert_id, weight, scratch| {
                        kernel.evaluate_shard_slices(
                            layer,
                            expert_id,
                            weight,
                            x,
                            &mut scratch.gate,
                            &mut scratch.up,
                            &mut scratch.act,
                            &mut scratch.out,
                            &mut scratch.acc,
                        )
                    },
                )?;
            } else {
                let shape = self.shape;
                let reader = &self.reader;
                self.slot_pool.execute_parallel(
                    &local_tasks[..n_local],
                    &mut out[..d],
                    |expert_id, weight, scratch| {
                        accumulate_expert_scratch(
                            reader,
                            &shape,
                            layer,
                            expert_id,
                            x,
                            weight,
                            &mut scratch.gate,
                            &mut scratch.up,
                            &mut scratch.act,
                            &mut scratch.out,
                            &mut scratch.acc,
                        )
                    },
                )?;
            }
            self.profiler
                .local_compute_ns
                .fetch_add(t_loc.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        // 2. Dispatch remote experts (TCP VDAT v2.0 + IPC SHM) into self.remote_lane
        if n_remote > 0 {
            let failed_weight = self.dispatch_remote(layer, x, &remote_tasks[..n_remote])?;
            versorc_libdis::saxpy_accumulate_dispatched(1.0, &self.remote_lane[..d], &mut out[..d]);

            if failed_weight > 0.0 && failed_weight < 1.0 {
                let factor = 1.0 / (1.0 - failed_weight);
                versorc_tiering::scale_slice_simd(&mut out[..d], factor);
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{TcpListener, TcpStream};

    #[test]
    fn test_moe_scratchpad_lifecycle() {
        let mut scratch = MoeScratchpad::new(2048, 1408);
        assert_eq!(scratch.gate.len(), 1408);
        assert_eq!(scratch.out.len(), 2048);
        scratch.gate[0] = 42.0;
        scratch.reset();
        assert_eq!(scratch.gate[0], 0.0);
    }

    #[test]
    fn test_zero_alloc_remote_slots_initialization() {
        let shape = MoeShape {
            n_layers: 2,
            d_model: 64,
            n_experts: 8,
            top_k: 4,
            d_ff_expert: 128,
            has_shared_expert: false,
        };
        assert_eq!(shape.d_model, 64);
        assert_eq!(MAX_TOP_K, 16);
        let slot = RemoteTaskSlot::default();
        assert_eq!(slot.expert, 0);
        assert!(!slot.success);
    }

    #[test]
    fn test_clifford3_autonomous_distributed_worker_and_dispatcher_e2e() {
        use versorc_core::vrc::{
            clifford3_matrix_bytes, VrcAutonomousDenseLayerPayload, VrcAutonomousHeader,
            VrcAutonomousModel, VrcAutonomousWriter, VrcBpeMergeEntry, VrcGlobalTensorsHeader,
            VrcMoeExpertPayload, VrcMoeLayerPayload, VrcTokenizerHeader,
            VRC_CLIFFORD3_DEFAULT_SEED, VRC_EXPERT_FORMAT_CLIFFORD3, VRC_FLAG_AUTONOMOUS_CLIFFORD3,
            VRC_FLAG_AUTONOMOUS_MOE, VRC_MAGIC_V6, VRC_TENSOR_FORMAT_CLIFFORD3,
            VRC_TENSOR_FORMAT_FP16, VRC_VERSION_6,
        };
        use versorc_math::quantization::Clifford3BitCacheLine64;
        use versorc_math::versor::DyadicWalshVersor;

        let d_model = 128usize;
        let d_ff = 128usize;
        let n_experts = 2usize;
        let seed = VRC_CLIFFORD3_DEFAULT_SEED;

        let pack_c3 = |weights: &[f32], rows: usize, cols: usize| -> Vec<u8> {
            let versor = DyadicWalshVersor::new(cols, seed);
            let mut row_buf = vec![0.0f32; cols];
            let mut lines = Vec::with_capacity(rows * (cols / 128));
            for src_row in weights.chunks_exact(cols) {
                row_buf.copy_from_slice(src_row);
                versor.apply_in_place(&mut row_buf);
                for chunk in row_buf.as_chunks::<128>().0 {
                    lines.push(Clifford3BitCacheLine64::pack_128(chunk));
                }
            }
            Clifford3BitCacheLine64::slice_as_bytes(&lines).to_vec()
        };

        let make_weights = |offset: usize| -> Vec<f32> {
            (0..(d_ff * d_model))
                .map(|i| (((i + offset) as f32) * 0.073).sin() * 0.05)
                .collect()
        };

        let temp_dir = std::env::temp_dir();
        let vrc_path = temp_dir.join("test_libdis_clifford3_autonomous_e2e.vrc");

        let header = VrcAutonomousHeader {
            magic: VRC_MAGIC_V6,
            version: VRC_VERSION_6,
            flags: VRC_FLAG_AUTONOMOUS_MOE | VRC_FLAG_AUTONOMOUS_CLIFFORD3,
            vocab_size: 4,
            tokenizer_offset: 0,
            global_tensors_offset: 0,
            layer_table_offset: 0,
            moe_strata_offset: 0,
            total_file_bytes: 0,
            header_blake3_prefix: 0,
            d_model: d_model as u32,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 64,
            ffn_hidden_dim: d_ff as u32,
            moe_expert_dim: d_ff as u32,
            n_experts: n_experts as u32,
            n_experts_active: 2,
            n_shared_experts: 0,
            rope_freq_base: 10000.0,
            rms_norm_eps: 1e-5,
            embedding_scale: 1.0,
            residual_scale: 1.0,
            attention_scale: 0.0,
            logit_scale: 1.0,
        };

        let tok_header = VrcTokenizerHeader {
            string_pool_bytes: 4,
            string_offsets_offset: 0,
            string_pool_offset: 0,
            merges_table_offset: 0,
            token_scores_offset: 0,
            vocab_size: 4,
            n_merges: 0,
            bos_token_id: 0,
            eos_token_id: 1,
            pad_token_id: 0,
            tokenizer_type: 0,
        };

        let global_tensors = VrcGlobalTensorsHeader {
            token_embd_offset: 0,
            token_embd_bytes: 0,
            output_norm_offset: 0,
            output_norm_bytes: 0,
            output_weight_offset: 0,
            output_weight_bytes: 0,
            embd_format: VRC_TENSOR_FORMAT_FP16,
            output_format: VRC_TENSOR_FORMAT_CLIFFORD3,
            versor_seed: seed,
        };

        let mat_bytes = clifford3_matrix_bytes(128, 128);
        let dense = vec![VrcAutonomousDenseLayerPayload {
            layer_idx: 0,
            attn_norm: vec![1.0; 128],
            attn_q: pack_c3(&make_weights(1), 128, 128),
            attn_k: pack_c3(&make_weights(2), 128, 128),
            attn_v: pack_c3(&make_weights(3), 128, 128),
            attn_out: pack_c3(&make_weights(4), 128, 128),
            ffn_norm: vec![1.0; 128],
            qk_norm: Vec::new(),
            format_flags: VRC_TENSOR_FORMAT_CLIFFORD3,
        }];

        let moe = vec![VrcMoeLayerPayload {
            layer_idx: 0,
            n_experts: 2,
            top_k: 2,
            d_ff_exp: 128,
            router_weights: vec![0u8; 2 * 128 * 4],
            shexp_payload: Vec::new(),
            routing_scale: 1.0,
            norm_topk_prob: true,
            experts: vec![
                VrcMoeExpertPayload {
                    expert_idx: 0,
                    gate_asym64: pack_c3(&make_weights(10), 128, 128),
                    up_asym64: pack_c3(&make_weights(20), 128, 128),
                    down_asym64: pack_c3(&make_weights(30), 128, 128),
                    format_type: VRC_EXPERT_FORMAT_CLIFFORD3,
                },
                VrcMoeExpertPayload {
                    expert_idx: 1,
                    gate_asym64: pack_c3(&make_weights(40), 128, 128),
                    up_asym64: pack_c3(&make_weights(50), 128, 128),
                    down_asym64: pack_c3(&make_weights(60), 128, 128),
                    format_type: VRC_EXPERT_FORMAT_CLIFFORD3,
                },
            ],
        }];

        let merges: Vec<VrcBpeMergeEntry> = Vec::new();
        let lm_head_w: Vec<f32> = (0..(4 * 128))
            .map(|i| ((i as f32) * 0.11).cos() * 0.04)
            .collect();
        VrcAutonomousWriter::write_to_file(
            &vrc_path,
            header,
            tok_header,
            &[0, 1, 2, 3, 4],
            b"abcd",
            &merges,
            &[0.0; 4],
            global_tensors,
            &vec![0u8; 4 * 128 * 2],
            &vec![1.0f32; 128],
            &pack_c3(&lm_head_w, 4, 128),
            &dense,
            Some(&moe),
        )
        .expect("write v6 clifford3");
        assert_eq!(mat_bytes, 8192);

        let vrc = Arc::new(VrcAutonomousModel::open(&vrc_path).expect("open v6"));

        let port = {
            let tmp_listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
            tmp_listener.local_addr().unwrap().port()
        };
        let bind_addr: SocketAddr = format!("127.0.0.1:{}", port).parse().unwrap();
        let auth_key = [0x5Au8; 32];
        let ipc_channel = format!("/versorc/test_c3_worker_{}", std::process::id());

        let server = MoeWorkerServer::new_autonomous(Arc::clone(&vrc), bind_addr)
            .with_auth_key(auth_key)
            .with_ipc_channel(ipc_channel.clone());
        let shutdown = server.shutdown_handle();
        let server_handle = server.spawn_background();

        std::thread::sleep(Duration::from_millis(25));

        let x_in: Vec<f32> = (0..d_model).map(|i| ((i as f32) * 0.09).sin()).collect();
        let selected = [(0usize, 0.6f32), (1usize, 0.4f32)];

        // 1. Evaluate 100% locally via ParallelDistributedMoEDispatcher::new_autonomous
        let local_map = ExpertShardMap::new_local(1, 2);
        let mut local_disp =
            ParallelDistributedMoEDispatcher::new_autonomous(Arc::clone(&vrc), local_map);
        let mut y_local = vec![0.0f32; d_model];
        local_disp
            .dispatch_layer(0, &x_in, &selected, &mut y_local)
            .expect("local dispatch_layer");

        // 2. Evaluate hybrid TCP (expert 0 local, expert 1 remote over VDAT v2.0 TCP + BLAKE3 auth)
        let mut hybrid_map = ExpertShardMap::new_local(1, 2);
        hybrid_map.assign(
            0,
            1,
            ExpertHost::RemoteTcp {
                endpoint: bind_addr,
            },
        );
        let mut hybrid_disp =
            ParallelDistributedMoEDispatcher::new_autonomous(Arc::clone(&vrc), hybrid_map)
                .with_auth_key(auth_key);
        let mut y_hybrid = vec![0.0f32; d_model];
        hybrid_disp
            .dispatch_layer(0, &x_in, &selected, &mut y_hybrid)
            .expect("hybrid TCP dispatch_layer");

        assert_eq!(hybrid_disp.remote_count(), 1);
        assert_eq!(hybrid_disp.timeouts(), 0);

        let max_err_tcp = y_local
            .iter()
            .zip(y_hybrid.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_tcp < 1e-6,
            "Distributed Clifford3 TCP hybrid parity error {} >= 1e-6",
            max_err_tcp
        );

        // 3. Evaluate hybrid IPC SHM (expert 0 local, expert 1 over iceoryx2 LocalIpc)
        let mut ipc_map = ExpertShardMap::new_local(1, 2);
        ipc_map.assign(
            0,
            1,
            ExpertHost::LocalIpc {
                channel_name: ipc_channel,
            },
        );
        let mut ipc_disp =
            ParallelDistributedMoEDispatcher::new_autonomous(Arc::clone(&vrc), ipc_map)
                .with_auth_key(auth_key);
        let mut y_ipc = vec![0.0f32; d_model];
        ipc_disp
            .dispatch_layer(0, &x_in, &selected, &mut y_ipc)
            .expect("hybrid IPC SHM dispatch_layer");

        assert_eq!(ipc_disp.remote_count(), 1);
        assert_eq!(ipc_disp.timeouts(), 0);

        let max_err_ipc = y_local
            .iter()
            .zip(y_ipc.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_ipc < 1e-6,
            "Distributed Clifford3 IPC SHM hybrid parity error {} >= 1e-6",
            max_err_ipc
        );

        // 4. Verify full DeepSeekModel::forward with Clifford3 LM head + remote shard map
        let mut hybrid_map2 = ExpertShardMap::new_local(1, 2);
        hybrid_map2.assign(
            0,
            1,
            ExpertHost::RemoteTcp {
                endpoint: bind_addr,
            },
        );
        let mut ds_model =
            crate::deepseek::DeepSeekModel::open_autonomous(vrc_path.to_str().unwrap(), 16, false)
                .expect("open_autonomous")
                .with_autonomous_shard_map(hybrid_map2, Some(auth_key))
                .expect("attach shard map");
        ds_model
            .forward(0, 0)
            .expect("DeepSeekModel forward with Clifford3 LM head + remote expert");
        assert_eq!(ds_model.logits.len(), 4);
        assert!(ds_model.logits.iter().all(|v| v.is_finite()));

        shutdown.store(true, Ordering::Release);
        let _ = TcpStream::connect(bind_addr);
        let _ = server_handle.join();
        let _ = std::fs::remove_file(vrc_path);
    }
}
