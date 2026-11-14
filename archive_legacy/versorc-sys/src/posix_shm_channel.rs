// ============================================================================
// VERSORC: ZERO-COPY POSIX IPC CHANNEL (LOCK-FREE MPMC RING BUFFER)
// Secure Shared Memory in /dev/shm for Multiple Concurrent Processes
// ============================================================================

use std::ffi::CString;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

pub const SHM_CHANNEL_NAME: &str = "/versorc_ipc_v1";
pub const SHM_RING_CAPACITY: usize = 128;
pub const SHM_SLOT_DATA_SIZE: usize = 16384; // 16 KB per slot

// Atomic states per slot (Multi-Producer collision protection)
pub const SLOT_STATE_EMPTY: u32 = 0;
pub const SLOT_STATE_WRITING: u32 = 1;
pub const SLOT_STATE_READY: u32 = 2;
pub const SLOT_STATE_READING: u32 = 3;

#[repr(C, align(64))]
pub struct IpcSlot {
    pub task_id: u32,
    pub op_id: u32,
    pub payload_len: u32,
    pub state: AtomicU32, // Fine-grained per-cell synchronization
    pub data: [u8; SHM_SLOT_DATA_SIZE],
}

impl Default for IpcSlot {
    fn default() -> Self {
        Self {
            task_id: 0,
            op_id: 0,
            payload_len: 0,
            state: AtomicU32::new(SLOT_STATE_EMPTY),
            data: [0u8; SHM_SLOT_DATA_SIZE],
        }
    }
}

#[repr(C, align(64))]
pub struct IpcRingHeader {
    pub magic: u32,               // 0x4359434C ("CYCL")
    pub version: u32,             // 2 (MPMC Multi-Producer Safe)
    pub head: AtomicUsize,        // Emission ticket (Atomic increment)
    pub tail: AtomicUsize,        // Consumption ticket
    pub slots: [IpcSlot; SHM_RING_CAPACITY],
}

pub struct PosixShmChannel {
    pub fd: libc::c_int,
    pub header_ptr: *mut IpcRingHeader,
    pub is_server: bool,
}

impl PosixShmChannel {
    /// Initializes IPC server by creating /dev/shm/versorc_ipc_v1 with 0660 permissions
    pub fn create_server() -> Result<Self, &'static str> {
        let name = CString::new(SHM_CHANNEL_NAME).unwrap();
        let total_size = std::mem::size_of::<IpcRingHeader>();

        #[cfg(target_os = "linux")]
        unsafe {
            // Unlink previous segment if needed
            libc::shm_unlink(name.as_ptr());

            let fd = libc::shm_open(
                name.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_EXCL,
                0o660,
            );

            if fd < 0 {
                return Err("Failed to create POSIX SHM segment");
            }

            if libc::ftruncate(fd, total_size as libc::off_t) < 0 {
                libc::close(fd);
                libc::shm_unlink(name.as_ptr());
                return Err("Failed to truncate POSIX SHM size");
            }

            let ptr = libc::mmap(
                std::ptr::null_mut(),
                total_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );

            if ptr == libc::MAP_FAILED {
                libc::close(fd);
                libc::shm_unlink(name.as_ptr());
                return Err("Failed to mmap POSIX SHM");
            }

            // Lock in physical RAM
            let _ = libc::mlock(ptr, total_size);

            let header = ptr as *mut IpcRingHeader;
            (*header).magic = 0x4359434C;
            (*header).version = 2;
            (*header).head.store(0, Ordering::Relaxed);
            (*header).tail.store(0, Ordering::Relaxed);

            for i in 0..SHM_RING_CAPACITY {
                (*header).slots[i] = IpcSlot::default();
            }

            Ok(Self {
                fd,
                header_ptr: header,
                is_server: true,
            })
        }
        #[cfg(not(target_os = "linux"))]
        Err("POSIX IPC only available on Linux")
    }

    /// Connects as client to an existing server
    pub fn connect_client() -> Result<Self, &'static str> {
        let name = CString::new(SHM_CHANNEL_NAME).unwrap();
        let total_size = std::mem::size_of::<IpcRingHeader>();

        #[cfg(target_os = "linux")]
        unsafe {
            let fd = libc::shm_open(name.as_ptr(), libc::O_RDWR, 0o660);
            if fd < 0 {
                return Err("IPC server unavailable. Start versorc daemon first.");
            }

            let ptr = libc::mmap(
                std::ptr::null_mut(),
                total_size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );

            if ptr == libc::MAP_FAILED {
                libc::close(fd);
                return Err("Client mmap failed");
            }

            let header = ptr as *mut IpcRingHeader;
            if (*header).magic != 0x4359434C {
                libc::munmap(ptr, total_size);
                libc::close(fd);
                return Err("Invalid magic header in IPC channel");
            }

            Ok(Self {
                fd,
                header_ptr: header,
                is_server: false,
            })
        }
        #[cfg(not(target_os = "linux"))]
        Err("POSIX IPC only available on Linux")
    }

    /// Safely enqueues a packet from concurrent producers
    pub fn client_push_task(&self, task_id: u32, op_id: u32, payload: &[u8]) -> bool {
        if payload.len() > SHM_SLOT_DATA_SIZE { return false; }
        unsafe {
            let header = &*self.header_ptr;

            for _ in 0..16 { // Atomic ticket attempts
                let head = header.head.load(Ordering::Relaxed);
                let tail = header.tail.load(Ordering::Acquire);

                if head.wrapping_sub(tail) >= SHM_RING_CAPACITY {
                    return false; // Buffer full
                }

                // Atomic ticket reservation
                if header.head.compare_exchange_weak(head, head.wrapping_add(1), Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                    let slot_idx = head % SHM_RING_CAPACITY;
                    let slot = &mut (*self.header_ptr).slots[slot_idx];

                    // Spin wait until slot is empty
                    while slot.state.compare_exchange(SLOT_STATE_EMPTY, SLOT_STATE_WRITING, Ordering::Acquire, Ordering::Relaxed).is_err() {
                        std::hint::spin_loop();
                    }

                    slot.task_id = task_id;
                    slot.op_id = op_id;
                    slot.payload_len = (payload.len() as u32).min(SHM_SLOT_DATA_SIZE as u32);
                    slot.data[..payload.len()].copy_from_slice(payload);

                    // Publish ready slot
                    slot.state.store(SLOT_STATE_READY, Ordering::Release);
                    return true;
                }
                std::hint::spin_loop();
            }
            false
        }
    }

    /// Dequeues a task in the server daemon with bounds checking
    pub fn server_pop_task(&self) -> Option<(u32, u32, Vec<u8>)> {
        unsafe {
            let header = &*self.header_ptr;
            let tail = header.tail.load(Ordering::Relaxed);
            let head = header.head.load(Ordering::Acquire);

            if tail == head {
                return None; // Queue empty
            }

            let slot_idx = tail % SHM_RING_CAPACITY;
            let slot = &(*self.header_ptr).slots[slot_idx];

            if slot.state.compare_exchange(SLOT_STATE_READY, SLOT_STATE_READING, Ordering::Acquire, Ordering::Relaxed).is_ok() {
                let safe_len = (slot.payload_len as usize).min(SHM_SLOT_DATA_SIZE);
                let payload = slot.data[..safe_len].to_vec();
                let res = (slot.task_id, slot.op_id, payload);

                // Release cell
                slot.state.store(SLOT_STATE_EMPTY, Ordering::Release);
                header.tail.store(tail.wrapping_add(1), Ordering::Release);
                return Some(res);
            }
            None
        }
    }
}

impl Drop for PosixShmChannel {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            let total_size = std::mem::size_of::<IpcRingHeader>();
            if !self.header_ptr.is_null() {
                libc::munmap(self.header_ptr as *mut libc::c_void, total_size);
            }
            if self.fd >= 0 {
                libc::close(self.fd);
            }
            if self.is_server {
                let name = CString::new(SHM_CHANNEL_NAME).unwrap();
                libc::shm_unlink(name.as_ptr());
            }
        }
    }
}
