// ============================================================================
// VERSORC-CORE: SHARED MEMORY RESIDENCE TABLE & DOORBELL CHANNEL
// POSIX Shared Memory in /dev/shm, 64B Anti-False Sharing Alignment & ABI Asserts
// ============================================================================

use std::fs::OpenOptions;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub const SHM_MAGIC_NRST: [u8; 4] = *b"NRST"; // 0x4E525354
pub const SHM_PATH_DEFAULT: &str = "/dev/shm/versorc_residence_v1";
pub const RESIDENCE_STATES_SIZE: usize = 10_485_760; // Exactly 10 MiB
pub const EXPECTED_TABLE_SIZE: usize = 10_486_144;
pub const EXPECTED_STATES_OFFSET: usize = 384;

// Formal Doorbell Channel Protocol States
pub const DOORBELL_STATE_IDLE: u32 = 0;
pub const DOORBELL_STATE_REQUEST_READY: u32 = 1;
pub const DOORBELL_STATE_PROCESSING: u32 = 2;
pub const DOORBELL_STATE_COMPLETED: u32 = 3;
pub const DOORBELL_STATE_FAILED: u32 = 4;

/// Doorbell channel isolated on a dedicated 64-byte L3 cache line
#[repr(C, align(64))]
pub struct DoorbellChannel {
    pub seq: AtomicU64,     // 8 bytes (Offset 0..8)
    pub layer: AtomicU32,   // 4 bytes (Offset 8..12)
    pub command: AtomicU32, // 4 bytes (Offset 12..16)
    pub state: AtomicU32, // 4 bytes (Offset 16..20): IDLE, REQUEST_READY, PROCESSING, COMPLETED, FAILED
    pub status: AtomicU32, // 4 bytes (Offset 20..24): status / error code
    pub ack: AtomicU64,   // 8 bytes (Offset 24..32)
    pub _pad: [u8; 32],   // 32 bytes (Offset 32..64) -> Total: 64 bytes
}

const _: () = assert!(
    std::mem::size_of::<DoorbellChannel>() == 64,
    "DoorbellChannel must measure exactly 64 bytes (1 L1d/L3 cache line)"
);

const _: () = assert!(
    std::mem::align_of::<DoorbellChannel>() == 64,
    "DoorbellChannel must be aligned to 64 bytes"
);

impl DoorbellChannel {
    pub fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            layer: AtomicU32::new(0),
            command: AtomicU32::new(0),
            state: AtomicU32::new(DOORBELL_STATE_IDLE),
            status: AtomicU32::new(0),
            ack: AtomicU64::new(0),
            _pad: [0u8; 32],
        }
    }

    /// Signals a request atomically with Release memory semantics.
    pub fn signal_request(&self, layer: u32, cmd: u32) -> u64 {
        self.layer.store(layer, Ordering::Relaxed);
        self.command.store(cmd, Ordering::Relaxed);
        self.state
            .store(DOORBELL_STATE_REQUEST_READY, Ordering::Release);
        self.seq.fetch_add(1, Ordering::Release) + 1
    }

    /// Busy-spins non-destructively until a new request sequence arrives.
    #[inline(always)]
    pub fn wait_for_request(&self, expected_seq: u64) -> (u32, u32) {
        while self.seq.load(Ordering::Acquire) < expected_seq
            || self.state.load(Ordering::Acquire) != DOORBELL_STATE_REQUEST_READY
        {
            std::hint::spin_loop();
        }
        self.state
            .store(DOORBELL_STATE_PROCESSING, Ordering::Release);
        (
            self.layer.load(Ordering::Relaxed),
            self.command.load(Ordering::Relaxed),
        )
    }

    /// Signals request completion or failure with Release memory semantics.
    pub fn signal_completed(&self, seq: u64, success: bool) {
        let new_state = if success {
            DOORBELL_STATE_COMPLETED
        } else {
            DOORBELL_STATE_FAILED
        };
        self.state.store(new_state, Ordering::Release);
        self.ack.store(seq, Ordering::Release);
    }

    /// Waits non-destructively for request completion with 3-phase thermally safe backoff,
    /// returning Ok(()) on success or Err(()) on failure.
    #[allow(clippy::result_unit_err)]
    #[inline(always)]
    pub fn wait_for_completion(&self, expected_ack: u64) -> Result<(), ()> {
        let mut spins = 0u32;
        loop {
            if self.ack.load(Ordering::Acquire) >= expected_ack {
                let st = self.state.load(Ordering::Acquire);
                if st == DOORBELL_STATE_COMPLETED {
                    return Ok(());
                } else if st == DOORBELL_STATE_FAILED {
                    return Err(());
                }
            }
            if spins < 1000 {
                std::hint::spin_loop();
            } else if spins < 5000 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
            spins = spins.saturating_add(1);
        }
    }

    /// Issues a command through the Doorbell channel with Release memory barrier (backwards compatible)
    pub fn ring(&self, layer: u32, cmd: u32, max_layers: u32) -> Result<u64, &'static str> {
        if layer >= max_layers {
            return Err("Layer index exceeds residence table bounds");
        }
        Ok(self.signal_request(layer, cmd))
    }

    /// Verifies if the consumer has acknowledged up to the specified sequence number
    pub fn is_acknowledged(&self, seq: u64) -> bool {
        self.ack.load(Ordering::Acquire) >= seq
    }

    /// Non-destructive busy-spin wait with 3-phase thermally safe backoff:
    /// Prevents CPU from pegging at 100% and consuming 25W during GPU Attention phases.
    #[inline(always)]
    pub fn wait_for_signal(&self, expected_seq: u64) {
        self.wait_for_doorbell_thermally_safe(expected_seq);
    }

    /// Thermally-safe doorbell wait with 3-phase backoff (_mm_pause -> yield -> micro-sleep)
    /// Reduces CPU idle power from ~25W to ~2W during GPU Attention phases on shared laptop heatpipes.
    #[inline(always)]
    pub fn wait_for_doorbell_thermally_safe(&self, expected_seq: u64) {
        let mut spins = 0u32;
        while self.seq.load(Ordering::Acquire) < expected_seq {
            if spins < 1000 {
                std::hint::spin_loop();
            } else if spins < 5000 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
            spins = spins.saturating_add(1);
        }
    }

    /// Non-destructive busy-spin wait for request acknowledgement (ACK) with 3-phase backoff.
    #[inline(always)]
    pub fn wait_for_ack(&self, expected_ack: u64) {
        let mut spins = 0u32;
        while self.ack.load(Ordering::Acquire) < expected_ack {
            if spins < 1000 {
                std::hint::spin_loop();
            } else if spins < 5000 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
            spins = spins.saturating_add(1);
        }
    }
}

impl Default for DoorbellChannel {
    fn default() -> Self {
        Self::new()
    }
}

/// Master Shared Residence Table layout in shared memory
#[repr(C, align(64))]
pub struct SharedResidenceTable {
    // 0..64: Core Header Metadata
    pub magic: [u8; 4],
    pub version: u32,
    pub total_layers: u32,
    pub clusters_per_layer: u32,
    pub _pad0: [u8; 48],

    // 64..128: Doorbell Channel with strict 64-byte alignment
    pub doorbell: DoorbellChannel,

    // 128..384: L3 Cache Isolation Padding (256 bytes)
    pub _pad1: [u8; 256],

    // 384..10486144: Neuron and Cluster Residence Bitplanes / States
    pub states: [u8; RESIDENCE_STATES_SIZE],
}

// ============================================================================
// STRICT COMPILE-TIME ABI ASSERTIONS
// ============================================================================
const _: () = assert!(
    std::mem::size_of::<SharedResidenceTable>() == EXPECTED_TABLE_SIZE,
    "SharedResidenceTable must measure exactly 10486144 bytes"
);

const _: () = assert!(
    core::mem::offset_of!(SharedResidenceTable, states) == EXPECTED_STATES_OFFSET,
    "Field 'states' must be located at exact offset 384"
);

const _: () = assert!(
    core::mem::offset_of!(SharedResidenceTable, doorbell) == 64,
    "Field 'doorbell' must be located at exact offset 64 (64-byte cache line aligned)"
);

/// Safe POSIX Shared Memory Manager (/dev/shm)
pub struct ShmResidenceManager {
    table_ptr: NonNull<SharedResidenceTable>,
    pub is_owner: bool,
    pub path: String,
}

unsafe impl Send for ShmResidenceManager {}
unsafe impl Sync for ShmResidenceManager {}

impl ShmResidenceManager {
    /// Creates or opens the shared memory segment with strict POSIX 0600 permissions
    pub fn create_or_open(
        path: &str,
        total_layers: u32,
        clusters_per_layer: u32,
    ) -> Result<Self, String> {
        let exists = std::path::Path::new(path).exists();

        // Strict 0600 permissions: read and write only by owner
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)
            .map_err(|e| format!("Failed to open or create {}: {}", path, e))?;

        let fd = file.as_raw_fd();

        // Enforce 0600 permissions via explicit fchmod
        unsafe {
            libc::fchmod(fd, 0o600);
        }

        // Fix exact file length to structure size
        file.set_len(EXPECTED_TABLE_SIZE as u64)
            .map_err(|e| format!("ftruncate failed on {}: {}", path, e))?;

        // Map segment into process address space
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                EXPECTED_TABLE_SIZE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };

        if ptr == libc::MAP_FAILED {
            return Err("Failed to mmap shared memory segment".to_string());
        }

        let non_null = NonNull::new(ptr as *mut SharedResidenceTable)
            .ok_or_else(|| "mmap returned null pointer".to_string())?;

        let mut mgr = Self {
            table_ptr: non_null,
            is_owner: !exists,
            path: path.to_string(),
        };

        if !exists {
            mgr.initialize_header(total_layers, clusters_per_layer);
        } else {
            mgr.validate_header()?;
        }

        Ok(mgr)
    }

    fn initialize_header(&mut self, total_layers: u32, clusters_per_layer: u32) {
        let table = unsafe { self.table_ptr.as_mut() };
        table.magic = SHM_MAGIC_NRST;
        table.version = 1;
        table.total_layers = total_layers;
        table.clusters_per_layer = clusters_per_layer;
        table._pad0 = [0u8; 48];
        table.doorbell = DoorbellChannel::new();
        table._pad1 = [0u8; 256];
        table.states.fill(0);
    }

    fn validate_header(&self) -> Result<(), String> {
        let table = unsafe { self.table_ptr.as_ref() };
        if table.magic != SHM_MAGIC_NRST {
            return Err(format!(
                "Invalid magic header in SHM: expected 'NRST', found '{:?}'",
                table.magic
            ));
        }
        Ok(())
    }

    #[inline(always)]
    pub fn table(&self) -> &SharedResidenceTable {
        unsafe { self.table_ptr.as_ref() }
    }

    #[inline(always)]
    pub fn table_mut(&mut self) -> &mut SharedResidenceTable {
        unsafe { self.table_ptr.as_mut() }
    }

    #[inline(always)]
    pub fn table_raw_ptr(&self) -> *mut SharedResidenceTable {
        self.table_ptr.as_ptr()
    }
}

impl Drop for ShmResidenceManager {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(
                self.table_ptr.as_ptr() as *mut libc::c_void,
                EXPECTED_TABLE_SIZE,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn test_doorbell_wait_for_signal_spin_loop() {
        let channel = Arc::new(DoorbellChannel::new());
        let channel_clone = Arc::clone(&channel);

        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(5));
            channel_clone.ring(12, 1, 80).expect("Ring failed");
        });

        // Main thread waits using spin_loop()
        channel.wait_for_signal(1);
        assert_eq!(channel.seq.load(Ordering::Acquire), 1);
        assert_eq!(channel.layer.load(Ordering::Relaxed), 12);
        assert_eq!(channel.command.load(Ordering::Relaxed), 1);

        handle.join().unwrap();
    }

    #[test]
    fn test_doorbell_formal_state_machine() {
        let channel = Arc::new(DoorbellChannel::new());
        let consumer_ch = Arc::clone(&channel);

        let handle = thread::spawn(move || {
            // Wait for request
            let (layer, cmd) = consumer_ch.wait_for_request(1);
            assert_eq!(layer, 17);
            assert_eq!(cmd, 42);
            assert_eq!(
                consumer_ch.state.load(Ordering::Acquire),
                DOORBELL_STATE_PROCESSING
            );

            // Emulate worker completing work
            consumer_ch.signal_completed(1, true);
        });

        // Producer sends request
        let seq = channel.signal_request(17, 42);
        assert_eq!(seq, 1);
        assert_eq!(
            channel.state.load(Ordering::Acquire),
            DOORBELL_STATE_REQUEST_READY
        );

        // Producer waits for completion
        let res = channel.wait_for_completion(1);
        assert!(res.is_ok());
        assert_eq!(
            channel.state.load(Ordering::Acquire),
            DOORBELL_STATE_COMPLETED
        );

        handle.join().unwrap();
    }

    #[test]
    fn test_doorbell_cacheline_isolation_and_abi_offsets() {
        // 1. Channel struct invariants
        assert_eq!(std::mem::size_of::<DoorbellChannel>(), 64);
        assert_eq!(std::mem::align_of::<DoorbellChannel>(), 64);

        // 2. Table struct invariants
        assert_eq!(
            std::mem::size_of::<SharedResidenceTable>(),
            EXPECTED_TABLE_SIZE
        );
        assert_eq!(core::mem::offset_of!(SharedResidenceTable, doorbell), 64);
        assert_eq!(
            core::mem::offset_of!(SharedResidenceTable, states),
            EXPECTED_STATES_OFFSET
        );

        // 3. Cache line isolation distance
        let doorbell_end = core::mem::offset_of!(SharedResidenceTable, doorbell)
            + std::mem::size_of::<DoorbellChannel>();
        let states_start = core::mem::offset_of!(SharedResidenceTable, states);
        let isolation_padding = states_start - doorbell_end;
        assert!(
            isolation_padding >= 64,
            "Isolation distance between doorbell and states must be >= 64 bytes (was {})",
            isolation_padding
        );
        assert_eq!(
            isolation_padding, 256,
            "Isolation padding is exactly 256 bytes (4 cache lines)"
        );
    }
}
