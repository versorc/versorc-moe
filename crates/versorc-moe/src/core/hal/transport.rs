// ============================================================================
// VERSORC-CORE: TRANSPORT HAL (ResidenceSyncTransport)
// Shipped implementation: Local POSIX SHM with a lock-free doorbell.
// RDMA / TCP cluster transports are design references only; they live in
// `staging_frontier/cluster_transport/` and are NOT part of the runtime.
// ============================================================================

use crate::core::shm::neuron_residence_table::{
    ShmResidenceManager, DOORBELL_STATE_COMPLETED, DOORBELL_STATE_FAILED, SHM_PATH_DEFAULT,
};
use std::fmt;
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Transport mechanism kind
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportKind {
    /// Local POSIX Shared Memory (/dev/shm) with 64-byte MESI cache-line isolation (<50 ns latency)
    LocalPosixShm,
    /// InfiniBand / RoCEv2 one-sided RDMA Write (<1.5 us, zero remote CPU interrupt)
    DatacenterRdmaRoce,
    /// Multi-node framed socket TCP fallback
    ClusterNetworkTcp,
}

#[derive(Debug)]
pub enum TransportError {
    ShmError(String),
    NetworkError(String),
    RdmaError(String),
    Timeout,
    LayerOutOfBounds { layer: usize, max: usize },
    ConnectionClosed,
}

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TransportError::ShmError(msg) => write!(f, "POSIX SHM Error: {}", msg),
            TransportError::NetworkError(msg) => write!(f, "Network Socket Error: {}", msg),
            TransportError::RdmaError(msg) => write!(f, "RDMA RoCE Error: {}", msg),
            TransportError::Timeout => write!(f, "Transport operation timed out"),
            TransportError::LayerOutOfBounds { layer, max } => {
                write!(f, "Layer index {} exceeds maximum allowed {}", layer, max)
            }
            TransportError::ConnectionClosed => write!(f, "Transport connection closed"),
        }
    }
}

impl std::error::Error for TransportError {}

/// Abstract Inter-Node / Intra-Node Synchronization Transport Trait
pub trait ResidenceSyncTransport: Send + Sync {
    /// Synchronizes the 32,768 neuron residence states for a specific layer.
    fn sync_layer_states(&self, layer: usize, states: &[u32; 32768]) -> Result<(), TransportError>;

    /// Reads the current residence states for a specific layer into `out_states`.
    fn read_layer_states(
        &self,
        layer: usize,
        out_states: &mut [u32; 32768],
    ) -> Result<(), TransportError>;

    /// Signals a Doorbell request across nodes (Local SHM Atomic, RDMA Write, or Network Frame).
    fn signal_doorbell(&self, layer: u32, cmd: u32) -> Result<u64, TransportError>;

    /// Signals Doorbell request completion or failure.
    fn signal_doorbell_completed(&self, seq: u64, success: bool) -> Result<(), TransportError>;

    /// Non-destructively waits for a Doorbell request completion up to `timeout_ns`.
    fn wait_doorbell_completion(
        &self,
        expected_seq: u64,
        timeout_ns: u64,
    ) -> Result<(), TransportError>;

    /// Returns the active transport mechanism.
    fn transport_kind(&self) -> TransportKind;

    /// Returns a human-readable identifier and status.
    fn name(&self) -> &'static str;
}

// ============================================================================
// 1. LOCAL POSIX SHM TRANSPORT (Single-Node Ultra-Low-Latency)
// ============================================================================

pub struct LocalPosixShmTransport {
    manager: Arc<ShmResidenceManager>,
}

impl LocalPosixShmTransport {
    pub fn new(path: Option<&str>) -> Result<Self, TransportError> {
        let shm_path = path.unwrap_or(SHM_PATH_DEFAULT);
        let mgr = ShmResidenceManager::create_or_open(shm_path, 80, 128)
            .map_err(TransportError::ShmError)?;
        Ok(Self {
            manager: Arc::new(mgr),
        })
    }

    pub fn from_manager(manager: Arc<ShmResidenceManager>) -> Self {
        Self { manager }
    }
}

impl ResidenceSyncTransport for LocalPosixShmTransport {
    fn sync_layer_states(&self, layer: usize, states: &[u32; 32768]) -> Result<(), TransportError> {
        if layer >= 80 {
            return Err(TransportError::LayerOutOfBounds { layer, max: 80 });
        }
        let byte_offset = layer * 32768 * 4;
        unsafe {
            let dest = (*self.manager.table_raw_ptr())
                .states
                .as_mut_ptr()
                .add(byte_offset) as *mut u32;
            std::ptr::copy_nonoverlapping(states.as_ptr(), dest, 32768);
        }
        Ok(())
    }

    fn read_layer_states(
        &self,
        layer: usize,
        out_states: &mut [u32; 32768],
    ) -> Result<(), TransportError> {
        if layer >= 80 {
            return Err(TransportError::LayerOutOfBounds { layer, max: 80 });
        }
        let byte_offset = layer * 32768 * 4;
        unsafe {
            let src = (*self.manager.table_raw_ptr())
                .states
                .as_ptr()
                .add(byte_offset) as *const u32;
            std::ptr::copy_nonoverlapping(src, out_states.as_mut_ptr(), 32768);
        }
        Ok(())
    }

    fn signal_doorbell(&self, layer: u32, cmd: u32) -> Result<u64, TransportError> {
        let seq = self.manager.table().doorbell.signal_request(layer, cmd);
        Ok(seq)
    }

    fn signal_doorbell_completed(&self, seq: u64, success: bool) -> Result<(), TransportError> {
        self.manager.table().doorbell.signal_completed(seq, success);
        Ok(())
    }

    fn wait_doorbell_completion(
        &self,
        expected_seq: u64,
        timeout_ns: u64,
    ) -> Result<(), TransportError> {
        let start = std::time::Instant::now();
        let timeout_dur = std::time::Duration::from_nanos(timeout_ns);

        loop {
            if self.manager.table().doorbell.ack.load(Ordering::Acquire) >= expected_seq {
                let st = self.manager.table().doorbell.state.load(Ordering::Acquire);
                if st == DOORBELL_STATE_COMPLETED {
                    return Ok(());
                } else if st == DOORBELL_STATE_FAILED {
                    return Err(TransportError::ShmError(
                        "Doorbell request failed on worker".to_string(),
                    ));
                }
            }
            if start.elapsed() >= timeout_dur {
                return Err(TransportError::Timeout);
            }
            std::hint::spin_loop();
        }
    }

    fn transport_kind(&self) -> TransportKind {
        TransportKind::LocalPosixShm
    }

    fn name(&self) -> &'static str {
        "Local POSIX SHM Transport (/dev/shm, <50ns, 64B Isolation)"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_local_shm_transport_lifecycle() {
        let path = format!("/dev/shm/versorc_transport_test_{}", std::process::id());
        let transport =
            LocalPosixShmTransport::new(Some(&path)).expect("Failed to create SHM transport");

        assert_eq!(transport.transport_kind(), TransportKind::LocalPosixShm);
        assert!(transport.name().contains("POSIX"));

        let mut sample_states = [0u32; 32768];
        sample_states[0] = 1; // Hot
        sample_states[10] = 3; // Dormant

        transport
            .sync_layer_states(0, &sample_states)
            .expect("Sync failed");

        let mut read_states = [0u32; 32768];
        transport
            .read_layer_states(0, &mut read_states)
            .expect("Read failed");
        assert_eq!(read_states[0], 1);
        assert_eq!(read_states[10], 3);

        // Test Doorbell signaling through transport
        let seq = transport
            .signal_doorbell(0, 42)
            .expect("Signal doorbell failed");
        assert!(seq > 0);
        transport
            .signal_doorbell_completed(seq, true)
            .expect("Signal completed failed");
        transport
            .wait_doorbell_completion(seq, 1_000_000_000)
            .expect("Wait completion failed");

        let _ = std::fs::remove_file(path);
    }
}
