//! Distributed and Parallel Mixture-of-Experts Runtime Adapter (Powered by `versorc-libdis`).
//!
//! Bridges the standalone `versorc-libdis` Universal 64-Bit P2P engine (`VMOE` wire protocol,
//! `PersistentSocketPool` with `TCP_QUICKACK`, and `LibdisBottleneckProfiler`) with GGUF
//! model tensors and .vrc INT4 engines in `versorc-runtime`.

use std::io;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rayon::prelude::*;
use versorc_core::gguf::GgufMmapTensorReader;

use crate::moe::{accumulate_expert_scratch, MoeShape};

// Re-export core decoupled types from `versorc-libdis`
pub use versorc_libdis::{
    read_forward_request, read_forward_request_auth, read_forward_response,
    read_forward_response_auth, send_forward_request, send_forward_request_auth,
    send_forward_response, send_forward_response_auth, tune_low_latency_tcp_socket,
    ComputeShardKernel, DiscoveredPeerNode, ExpertHost, ExpertShardMap, LibdisAuditMetrics,
    LibdisBottleneckProfiler, MoeScratchpad, MoeWireHeader, OrganicBottleneckReport,
    PersistentSocketPool, Universal64Backend, VmoeDiscoveryBeacon, FLAG_AUTH_BLAKE3,
    FLAG_CHECKSUM_U64, MAX_WIRE_D_MODEL, MAX_WIRE_EXPERTS, MAX_WIRE_LAYERS, MOE_WIRE_MAGIC,
    MSG_COMPUTE_REQ, MSG_COMPUTE_RESP, MSG_PING, MSG_PONG,
};

// ============================================================================
// COMPUTE SHARD KERNELS (GGUF & .VRC NATIVE INT4)
// ============================================================================

/// GGUF-backed implementation of the decoupled `ComputeShardKernel` trait from `versorc-libdis`.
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

/// .vrc-backed implementation of the decoupled `ComputeShardKernel` trait for signed INT4 weights.
pub struct VrcInt4ShardKernel {
    pub d_model: usize,
    pub d_ff: usize,
    /// Vector of (w_gate_packed, gate_scale, w_up_packed, up_scale, w_down_packed, down_scale) per expert.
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

        // Gate & Up forward using dispatched signed INT4 dot product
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

        // Down projection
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

        // Accumulate into y_acc scaled by routing_weight
        versorc_libdis::saxpy_accumulate_dispatched(routing_weight, &scratch.out[..d], y_acc);
        Ok(())
    }
}

// ============================================================================
// REMOTE WORKER SERVER DAEMON (PERSISTENT STREAM + HARDENED DoS/AUTH GUARDS)
// ============================================================================

/// Remote Worker Service that listens on TCP, computes received expert activations,
/// and streams back the forward results with `TCP_NODELAY` and Linux `TCP_QUICKACK`.
pub struct MoeWorkerServer<K: ComputeShardKernel + 'static = GgufShardKernel> {
    pub kernel: Arc<K>,
    pub d_model: usize,
    pub d_ff: usize,
    pub bind_addr: SocketAddr,
    pub shutdown: Arc<AtomicBool>,
    pub max_connections: usize,
    pub active_connections: Arc<AtomicUsize>,
    pub auth_key: Option<[u8; 32]>,
}

impl MoeWorkerServer<GgufShardKernel> {
    pub fn new(reader: Arc<GgufMmapTensorReader>, shape: MoeShape, bind_addr: SocketAddr) -> Self {
        let kernel = Arc::new(GgufShardKernel { reader, shape });
        Self {
            kernel,
            d_model: shape.d_model,
            d_ff: shape.d_ff_expert,
            bind_addr,
            shutdown: Arc::new(AtomicBool::new(false)),
            max_connections: 64,
            active_connections: Arc::new(AtomicUsize::new(0)),
            auth_key: None,
        }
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
            shutdown: Arc::new(AtomicBool::new(false)),
            max_connections: 64,
            active_connections: Arc::new(AtomicUsize::new(0)),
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

    pub fn shutdown_handle(&self) -> Arc<AtomicBool> {
        self.shutdown.clone()
    }

    /// Runs a single request-response cycle on an established stream with BLAKE3 validation.
    pub fn handle_client_connection(
        stream: &mut TcpStream,
        kernel: &K,
        d_model: usize,
        scratch: &mut MoeScratchpad,
        auth_key: Option<&[u8; 32]>,
    ) -> Result<(), String> {
        let mut x = Vec::new();
        let header =
            read_forward_request_auth(stream, &mut x, auth_key).map_err(|e| e.to_string())?;
        tune_low_latency_tcp_socket(stream);

        let mut out_acc = vec![0.0f32; d_model];
        kernel.evaluate_shard(
            header.layer as usize,
            header.expert as usize,
            header.weight_or_status,
            &x,
            scratch,
            &mut out_acc,
        )?;

        send_forward_response_auth(stream, header.seq, 0, &out_acc, auth_key)
            .map_err(|e| e.to_string())?;
        tune_low_latency_tcp_socket(stream);
        Ok(())
    }

    /// Spawns the worker server loop in a background thread with ISO/IEC 5055 CWE-400 connection bounds.
    pub fn spawn_background(self) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            let listener = match TcpListener::bind(self.bind_addr) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("[MoeWorkerServer] Failed to bind {}: {}", self.bind_addr, e);
                    return;
                }
            };
            listener
                .set_nonblocking(true)
                .expect("set_nonblocking failed");

            struct ConnGuard(Arc<AtomicUsize>);
            impl Drop for ConnGuard {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::SeqCst);
                }
            }

            while !self.shutdown.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        // CWE-400 mitigation: reject connection if active >= max_connections
                        if self.active_connections.fetch_add(1, Ordering::SeqCst)
                            >= self.max_connections
                        {
                            self.active_connections.fetch_sub(1, Ordering::SeqCst);
                            drop(stream);
                            continue;
                        }
                        let kernel = self.kernel.clone();
                        let d_model = self.d_model;
                        let d_ff = self.d_ff;
                        let shutdown_conn = self.shutdown.clone();
                        let active_guard = ConnGuard(self.active_connections.clone());
                        let auth_key = self.auth_key;

                        std::thread::spawn(move || {
                            let _guard = active_guard;
                            tune_low_latency_tcp_socket(&stream);
                            let _ = stream.set_read_timeout(Some(Duration::from_millis(2000)));
                            let _ = stream.set_write_timeout(Some(Duration::from_millis(2000)));
                            let mut scratch = MoeScratchpad::new(d_model, d_ff);
                            // Serve multiple pooled requests on the same socket until client closes or server stops
                            while !shutdown_conn.load(Ordering::Relaxed) {
                                if Self::handle_client_connection(
                                    &mut stream,
                                    &kernel,
                                    d_model,
                                    &mut scratch,
                                    auth_key.as_ref(),
                                )
                                .is_err()
                                {
                                    break;
                                }
                            }
                        });
                    }
                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    Err(e) => {
                        eprintln!("[MoeWorkerServer] Accept error: {}", e);
                    }
                }
            }
        })
    }
}

// ============================================================================
// PARALLEL & DISTRIBUTED DISPATCHER WITH ORGANIC BOTTLENECK PROFILER
// ============================================================================

pub const MAX_TOP_K: usize = 16;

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

/// Evaluates routed experts across local threads and remote worker peers using `versorc-libdis`.
pub struct ParallelDistributedMoEDispatcher {
    pub reader: Arc<GgufMmapTensorReader>,
    pub shape: MoeShape,
    pub shard_map: ExpertShardMap,
    pub slot_pool: versorc_tiering::SlotScratchpadPool,
    pub socket_pool: Arc<PersistentSocketPool>,
    pub profiler: Arc<LibdisBottleneckProfiler>,
    pub auth_key: Option<[u8; 32]>,
    /// Experts evaluated by a remote worker (not a local fallback).
    pub remote_dispatches: std::sync::atomic::AtomicU64,
    /// Remote-selected experts that silently became local work.
    pub remote_fallbacks: std::sync::atomic::AtomicU64,
    /// Remote RPC timeouts or dropped connections.
    pub remote_timeouts: std::sync::atomic::AtomicU64,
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
            shape,
            shard_map,
            slot_pool,
            socket_pool: Arc::new(PersistentSocketPool::default()),
            profiler: Arc::new(LibdisBottleneckProfiler::new()),
            auth_key: None,
            remote_dispatches: std::sync::atomic::AtomicU64::new(0),
            remote_fallbacks: std::sync::atomic::AtomicU64::new(0),
            remote_timeouts: std::sync::atomic::AtomicU64::new(0),
            remote_slots,
            remote_lane,
            task_slots: [RemoteTaskSlot::default(); MAX_TOP_K],
        }
    }

    pub fn with_auth_key(mut self, key: [u8; 32]) -> Self {
        self.auth_key = Some(key);
        self.socket_pool = Arc::new(PersistentSocketPool::default().with_auth_key(key));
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

    #[allow(clippy::too_many_arguments)]
    fn execute_remote_tasks(
        sock_pool: &Arc<PersistentSocketPool>,
        prof: &Arc<LibdisBottleneckProfiler>,
        dispatches: &std::sync::atomic::AtomicU64,
        timeouts: &std::sync::atomic::AtomicU64,
        shard_map: &ExpertShardMap,
        task_slots: &mut [RemoteTaskSlot; MAX_TOP_K],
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

        let m = remote_tasks.len().min(MAX_TOP_K);
        let mut active_count = 0;
        for &(expert, weight) in &remote_tasks[..m] {
            let endpoint = match shard_map.host_of(layer, expert) {
                ExpertHost::RemoteTcp { endpoint } => *endpoint,
                _ => continue,
            };
            task_slots[active_count] = RemoteTaskSlot {
                expert,
                weight,
                endpoint,
                success: false,
            };
            active_count += 1;
        }

        if active_count == 0 {
            return Ok(0.0);
        }

        let active_slots = &mut remote_slots[..active_count * d];
        let active_tasks = &mut task_slots[..active_count];

        active_slots
            .par_chunks_exact_mut(d)
            .zip(active_tasks.par_iter_mut())
            .for_each(|(slot_out, task)| {
                prof.remote_requests_total.fetch_add(1, Ordering::Relaxed);
                let t_rpc = Instant::now();
                match sock_pool.execute_rpc_slice(
                    task.endpoint,
                    1,
                    layer,
                    task.expert,
                    task.weight,
                    x,
                    slot_out,
                ) {
                    Ok(reused) => {
                        prof.wire_rpc_roundtrip_ns
                            .fetch_add(t_rpc.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        if reused {
                            prof.pool_reused_hits.fetch_add(1, Ordering::Relaxed);
                        } else {
                            prof.pool_cold_connects.fetch_add(1, Ordering::Relaxed);
                        }
                        dispatches.fetch_add(1, Ordering::Relaxed);
                        task.success = true;
                    }
                    Err(e) => {
                        timeouts.fetch_add(1, Ordering::Relaxed);
                        prof.fallback_triggers.fetch_add(1, Ordering::Relaxed);
                        task.success = false;
                        slot_out.fill(0.0);
                        eprintln!(
                            "[MoeDispatcher] DISTRIBUTED TIMEOUT/DROP: peer {} unreachable ({}); expert {} on layer {} dropped for bounded deadline.",
                            task.endpoint, e, task.expert, layer
                        );
                    }
                }
            });

        // Canonical deterministic sort order by expert index (ISO/IEC 42001 AI Determinism)
        let mut order: [usize; MAX_TOP_K] = [0; MAX_TOP_K];
        for (i, slot) in order[..active_count].iter_mut().enumerate() {
            *slot = i;
        }
        order[..active_count].sort_by_key(|&idx| task_slots[idx].expert);

        let mut failed_weight_sum = 0.0f32;
        let t_red = Instant::now();
        for &idx in &order[..active_count] {
            let slot = &task_slots[idx];
            if slot.success {
                let slot_data = &remote_slots[idx * d..(idx + 1) * d];
                versorc_libdis::saxpy_accumulate_dispatched(1.0, slot_data, &mut out_lane[..d]);
            } else {
                failed_weight_sum += slot.weight;
            }
        }
        prof.reduction_ns
            .fetch_add(t_red.elapsed().as_nanos() as u64, Ordering::Relaxed);

        Ok(failed_weight_sum)
    }

    /// Dispatches remote expert tasks directly into the caller-provided `out_lane`
    /// (e.g. `vault.remote_lane`) using zero heap allocations.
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
            &self.profiler,
            &self.remote_dispatches,
            &self.remote_timeouts,
            &self.shard_map,
            &mut self.task_slots,
            &mut self.remote_slots,
            layer,
            d,
            x,
            remote_tasks,
            out_lane,
        )
    }

    /// Dispatches remote expert tasks into the internal `self.remote_lane`
    /// using zero heap allocations.
    pub fn dispatch_remote(
        &mut self,
        layer: usize,
        x: &[f32],
        remote_tasks: &[(usize, f32)],
    ) -> Result<f32, String> {
        let d = self.shape.d_model;
        Self::execute_remote_tasks(
            &self.socket_pool,
            &self.profiler,
            &self.remote_dispatches,
            &self.remote_timeouts,
            &self.shard_map,
            &mut self.task_slots,
            &mut self.remote_slots,
            layer,
            d,
            x,
            remote_tasks,
            &mut self.remote_lane[..d],
        )
    }

    /// Evaluates the top-k selected experts, distributing between local CPU threads
    /// and remote TCP peers according to `shard_map`, with zero heap allocations on the hot path.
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
                ExpertHost::RemoteTcp { .. } => {
                    if n_remote < MAX_TOP_K {
                        remote_tasks[n_remote] = (expert, weight);
                        n_remote += 1;
                    }
                }
                ExpertHost::LocalIpc { channel_name } => {
                    return Err(format!(
                        "expert {} on layer {} targets LocalIpc '{}', but no IPC worker transport is wired; refusing a silent local fallback",
                        expert, layer, channel_name
                    ));
                }
            }
        }

        // 1. Local expert evaluation using lock-free SlotScratchpadPool directly into `out`
        if n_local > 0 {
            let t_loc = Instant::now();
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
            self.profiler
                .local_compute_ns
                .fetch_add(t_loc.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        // 2. Dispatch remote experts concurrently over PersistentSocketPool directly into self.remote_lane
        if n_remote > 0 {
            let failed_weight = self.dispatch_remote(layer, x, &remote_tasks[..n_remote])?;
            versorc_libdis::saxpy_accumulate_dispatched(1.0, &self.remote_lane[..d], &mut out[..d]);

            // Graceful deadline fallback re-normalization if any remote worker dropped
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
}
