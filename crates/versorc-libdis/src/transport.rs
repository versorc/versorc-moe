//! Low-Level Persistent Socket Pool, `TCP_QUICKACK` Tuning, and Shard Topology Map.
//! License: Apache-2.0
//!
//! Eliminates the 480x-per-token TCP 3-way handshake bottleneck by maintaining persistent,
//! pre-warmed socket pools per remote peer, tuned with `TCP_NODELAY` and Linux `TCP_QUICKACK`.

use std::collections::HashMap;
use std::io;
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use parking_lot::Mutex;

use crate::wire::send_forward_request_auth;

// ============================================================================
// 1. TOPOLOGY & SHARD MAP
// ============================================================================

/// Physical destination hosting a specific expert or compute shard.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ExpertHost {
    /// Local CPU vector execution via Universal 64-bit / Inline ASM
    LocalCpu,
    /// Local GPU device (Vulkan/CUDA)
    LocalGpu { device_id: u32 },
    /// Remote worker peer reachable over TCP (Exo-style distributed mesh)
    RemoteTcp { endpoint: SocketAddr },
    /// Local worker process reachable over POSIX shared memory ring buffer
    LocalIpc { channel_name: String },
}

impl ExpertHost {
    pub fn is_local(&self) -> bool {
        matches!(self, ExpertHost::LocalCpu | ExpertHost::LocalGpu { .. })
    }
}

/// Shard map defining which compute node/device hosts which `(layer, expert)`.
#[derive(Debug, Clone)]
pub struct ExpertShardMap {
    pub n_layers: usize,
    pub n_experts: usize,
    assignments: HashMap<(usize, usize), ExpertHost>,
}

impl ExpertShardMap {
    /// Constructs a map where all experts reside on the local CPU.
    pub fn new_local(n_layers: usize, n_experts: usize) -> Self {
        Self {
            n_layers,
            n_experts,
            assignments: HashMap::new(),
        }
    }

    /// Distributes experts uniformly across the provided host list (round-robin).
    pub fn new_uniform(n_layers: usize, n_experts: usize, hosts: &[ExpertHost]) -> Self {
        let mut map = Self::new_local(n_layers, n_experts);
        if hosts.is_empty() {
            return map;
        }
        for l in 0..n_layers {
            for e in 0..n_experts {
                let host = hosts[(l * n_experts + e) % hosts.len()].clone();
                map.assignments.insert((l, e), host);
            }
        }
        map
    }

    pub fn assign(&mut self, layer: usize, expert: usize, host: ExpertHost) {
        self.assignments.insert((layer, expert), host);
    }

    pub fn host_of(&self, layer: usize, expert: usize) -> &ExpertHost {
        self.assignments
            .get(&(layer, expert))
            .unwrap_or(&ExpertHost::LocalCpu)
    }

    pub fn is_local(&self, layer: usize, expert: usize) -> bool {
        self.host_of(layer, expert).is_local()
    }

    /// Parses a shard specification string such as:
    /// `"0..16=local,16..32=192.168.1.50:9001,32..64=192.168.1.51:9001"`
    pub fn parse_spec(spec: &str, n_layers: usize, n_experts: usize) -> Result<Self, String> {
        let mut map = Self::new_local(n_layers, n_experts);
        if spec.trim().is_empty() || spec.trim().eq_ignore_ascii_case("local") {
            return Ok(map);
        }

        for part in spec.split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let (range_str, target_str) = part
                .rsplit_once('=')
                .ok_or_else(|| format!("Invalid shard spec segment '{}': missing '='", part))?;

            let (start_exp, end_inclusive) =
                if let Some((s, e)) = range_str.trim().split_once("..=") {
                    let start: usize = s
                        .trim()
                        .parse()
                        .map_err(|_| format!("Invalid start expert index '{}'", s))?;
                    let end: usize = e
                        .trim()
                        .parse()
                        .map_err(|_| format!("Invalid end expert index '{}'", e))?;
                    (start, end)
                } else if let Some((s, e)) = range_str.trim().split_once("..") {
                    let start: usize = s
                        .trim()
                        .parse()
                        .map_err(|_| format!("Invalid start expert index '{}'", s))?;
                    let end_excl: usize = e
                        .trim()
                        .parse()
                        .map_err(|_| format!("Invalid end expert index '{}'", e))?;
                    if end_excl == 0 {
                        continue;
                    }
                    (start, end_excl - 1)
                } else {
                    let idx: usize = range_str
                        .trim()
                        .parse()
                        .map_err(|_| format!("Invalid expert index '{}'", range_str))?;
                    (idx, idx)
                };

            let target_trimmed = target_str.trim();
            let host = if target_trimmed.eq_ignore_ascii_case("local")
                || target_trimmed.eq_ignore_ascii_case("cpu")
            {
                ExpertHost::LocalCpu
            } else if let Some(gpu_id_str) = target_trimmed.strip_prefix("gpu:") {
                let dev_id: u32 = gpu_id_str
                    .parse()
                    .map_err(|_| format!("Invalid GPU id '{}'", gpu_id_str))?;
                ExpertHost::LocalGpu { device_id: dev_id }
            } else if let Some(ipc_name) = target_trimmed.strip_prefix("ipc:") {
                ExpertHost::LocalIpc {
                    channel_name: ipc_name.to_string(),
                }
            } else {
                let addr: SocketAddr = target_trimmed.parse().map_err(|e| {
                    format!("Invalid remote socket address '{}': {}", target_trimmed, e)
                })?;
                ExpertHost::RemoteTcp { endpoint: addr }
            };

            for l in 0..n_layers {
                for e in start_exp..=end_inclusive.min(n_experts.saturating_sub(1)) {
                    map.assign(l, e, host.clone());
                }
            }
        }

        Ok(map)
    }
}

// ============================================================================
// 2. LOW-LEVEL SOCKET TUNING (TCP_NODELAY + LINUX TCP_QUICKACK)
// ============================================================================

/// Applies low-level kernel socket options (`TCP_NODELAY` and Linux `TCP_QUICKACK`)
/// to eliminate Nagle buffering and the 40ms Linux delayed ACK timer.
pub fn tune_low_latency_tcp_socket(stream: &TcpStream) {
    let _ = stream.set_nodelay(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        let fd = stream.as_raw_fd();
        let one: libc::c_int = 1;
        unsafe {
            let _ = libc::setsockopt(
                fd,
                libc::IPPROTO_TCP,
                libc::TCP_QUICKACK,
                &one as *const _ as *const libc::c_void,
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
        }
    }
}

// ============================================================================
// 3. PERSISTENT PEER CONNECTION POOL
// ============================================================================

/// Thread-safe pool of pre-warmed persistent TCP connections per remote `SocketAddr`.
/// Eliminates the overhead of 3-way TCP handshakes on every expert activation.
pub struct PersistentSocketPool {
    idle: Mutex<HashMap<SocketAddr, Vec<TcpStream>>>,
    connect_timeout: Duration,
    io_timeout: Duration,
    pub auth_key: Option<[u8; 32]>,
}

impl Default for PersistentSocketPool {
    fn default() -> Self {
        Self::new(Duration::from_millis(500), Duration::from_millis(1500))
    }
}

impl PersistentSocketPool {
    pub fn new(connect_timeout: Duration, io_timeout: Duration) -> Self {
        Self {
            idle: Mutex::new(HashMap::new()),
            connect_timeout,
            io_timeout,
            auth_key: None,
        }
    }

    /// Sets the keyed BLAKE3 cluster authentication key (ISO/IEC 27034 / CWE-306).
    pub fn with_auth_key(mut self, key: [u8; 32]) -> Self {
        self.auth_key = Some(key);
        self
    }

    /// Sets the strict I/O deadline timeout for socket operations.
    pub fn with_io_timeout(mut self, timeout: Duration) -> Self {
        self.io_timeout = timeout;
        self
    }

    /// Returns the current I/O deadline timeout.
    pub fn io_timeout(&self) -> Duration {
        self.io_timeout
    }

    /// Acquires an idle warm socket from the pool or establishes and tunes a new connection.
    /// Returns `(TcpStream, was_reused)`.
    pub fn checkout(&self, endpoint: SocketAddr) -> io::Result<(TcpStream, bool)> {
        if let Some(bucket) = self.idle.lock().get_mut(&endpoint) {
            if let Some(stream) = bucket.pop() {
                tune_low_latency_tcp_socket(&stream);
                let _ = stream.set_read_timeout(Some(self.io_timeout));
                let _ = stream.set_write_timeout(Some(self.io_timeout));
                return Ok((stream, true));
            }
        }

        let stream = TcpStream::connect_timeout(&endpoint, self.connect_timeout)?;
        tune_low_latency_tcp_socket(&stream);
        let _ = stream.set_read_timeout(Some(self.io_timeout));
        let _ = stream.set_write_timeout(Some(self.io_timeout));
        Ok((stream, false))
    }

    /// Returns a healthy connection back to the pool for sub-microsecond reuse on the next layer/token.
    pub fn checkin(&self, endpoint: SocketAddr, stream: TcpStream) {
        let mut guard = self.idle.lock();
        let bucket = guard.entry(endpoint).or_default();
        if bucket.len() < 32 {
            bucket.push(stream);
        }
    }

    /// Executes a full RPC roundtrip (`send_forward_request` + `read_forward_response_slice_auth`)
    /// directly writing into a pre-allocated slice `out_y` (ZERO heap allocations).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_rpc_slice(
        &self,
        endpoint: SocketAddr,
        seq: u64,
        layer: usize,
        expert: usize,
        weight: f32,
        x: &[f32],
        out_y: &mut [f32],
    ) -> io::Result<bool> {
        let (mut stream, reused) = self.checkout(endpoint)?;
        let auth_ref = self.auth_key.as_ref();

        let try_once = |s: &mut TcpStream, y: &mut [f32]| -> io::Result<()> {
            send_forward_request_auth(s, seq, layer, expert, weight, x, auth_ref)?;
            tune_low_latency_tcp_socket(s);
            let _ = crate::wire::read_forward_response_slice_auth(s, y, auth_ref)?;
            tune_low_latency_tcp_socket(s);
            Ok(())
        };

        match try_once(&mut stream, out_y) {
            Ok(()) => {
                self.checkin(endpoint, stream);
                Ok(reused)
            }
            Err(_) if reused => {
                // If a pooled connection was closed by the remote peer, reconnect once transparently
                let mut fresh = TcpStream::connect_timeout(&endpoint, self.connect_timeout)?;
                tune_low_latency_tcp_socket(&fresh);
                let _ = fresh.set_read_timeout(Some(self.io_timeout));
                let _ = fresh.set_write_timeout(Some(self.io_timeout));
                try_once(&mut fresh, out_y)?;
                self.checkin(endpoint, fresh);
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }

    /// Executes a full RPC roundtrip writing into a `Vec<f32>`, delegating to `execute_rpc_slice`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_rpc(
        &self,
        endpoint: SocketAddr,
        seq: u64,
        layer: usize,
        expert: usize,
        weight: f32,
        x: &[f32],
        out_y: &mut Vec<f32>,
    ) -> io::Result<bool> {
        out_y.resize(x.len(), 0.0);
        self.execute_rpc_slice(
            endpoint,
            seq,
            layer,
            expert,
            weight,
            x,
            out_y.as_mut_slice(),
        )
    }
}
