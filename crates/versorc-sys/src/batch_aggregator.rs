// ============================================================================
// VERSORC: MULTI-APPLICATION BATCH MEMORY AGGREGATOR (RUST NATIVE)
// Scatter-Gather Ring Buffer Coalescer for Heterogeneous Micro-Payloads
// Implementation: Real OS-level Pinned Memory (mlock) + 64-byte alignment
// ============================================================================

use std::ptr;

pub const MAX_BATCH_PACKETS: usize = 128;
pub const BATCH_BUFFER_SIZE: usize = 2 * 1024 * 1024; // 2 MB Pinned DMA Buffer

/// Physical RAM Locked Real DMA Memory Buffer (mlock)
/// Prevents Linux kernel paging to swap space for ultra-fast PCIe transfers.
pub struct PinnedDmaBuffer {
    pub ptr: *mut u8,
    pub size: usize,
}

impl PinnedDmaBuffer {
    pub fn allocate(size: usize) -> Result<Self, &'static str> {
        let mut raw_ptr: *mut libc::c_void = ptr::null_mut();
        
        // 1. Allocate 64-byte aligned memory (CPU Cache Line)
        #[cfg(target_os = "linux")]
        unsafe {
            let res = libc::posix_memalign(&mut raw_ptr, 64, size);
            if res != 0 || raw_ptr.is_null() {
                return Err("Failed in posix_memalign: Could not allocate aligned memory");
            }
            
            // 2. Physically pin pages in RAM (prevents page faults during DMA)
            let lock_res = libc::mlock(raw_ptr, size);
            if lock_res != 0 {
                // Note: mlock may require sufficient RLIMIT_MEMLOCK; otherwise operates as aligned buffer
                eprintln!("[DMA NOTICE] mlock could not pin pages into physical RAM (errno={}). Operating in aligned mode.", lock_res);
            }
            
            // 3. Zero-initialize buffer
            ptr::write_bytes(raw_ptr as *mut u8, 0, size);
        }

        Ok(Self {
            ptr: raw_ptr as *mut u8,
            size,
        })
    }
}

impl Drop for PinnedDmaBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            #[cfg(target_os = "linux")]
            unsafe {
                libc::munlock(self.ptr as *mut libc::c_void, self.size);
                libc::free(self.ptr as *mut libc::c_void);
            }
        }
    }
}

/// Individual application work packet aligned to 64 bytes to eliminate false sharing
#[repr(C, align(64))]
#[derive(Debug, Copy, Clone)]
pub struct WorkPacket {
    pub app_id: u32,             // Process/Application ID
    pub payload_type: u32,       // Workload type (0=WebGL, 1=Audio FFT, 2=Frame Filter)
    pub payload_size_bytes: u32, // Block size in bytes
    pub offset_in_batch: u32,    // Offset within unified batch buffer
    pub host_src_ptr: *const u8, // Source pointer in App host RAM
    pub host_dst_ptr: *mut u8,   // Destination pointer for output buffer
}

impl Default for WorkPacket {
    fn default() -> Self {
        Self {
            app_id: 0,
            payload_type: 0,
            payload_size_bytes: 0,
            offset_in_batch: 0,
            host_src_ptr: ptr::null(),
            host_dst_ptr: ptr::null_mut(),
        }
    }
}

/// Memory aggregation and batch packaging queue
pub struct BatchMemoryAggregator {
    pub packets: [WorkPacket; MAX_BATCH_PACKETS],
    pub packet_count: usize,
    pub total_bytes_accumulated: usize,
}

impl BatchMemoryAggregator {
    pub fn new() -> Self {
        Self {
            packets: [WorkPacket::default(); MAX_BATCH_PACKETS],
            packet_count: 0,
            total_bytes_accumulated: 0,
        }
    }

    pub fn push_packet(&mut self, pkt: WorkPacket) -> bool {
        if self.packet_count >= MAX_BATCH_PACKETS {
            return false;
        }
        self.packets[self.packet_count] = pkt;
        self.packet_count += 1;
        true
    }

    pub unsafe fn coalesce_into_dma_buffer(&mut self, dma_buffer: &PinnedDmaBuffer) -> usize {
        let mut current_offset: usize = 0;

        for i in 0..self.packet_count {
            let pkt = &mut self.packets[i];
            pkt.offset_in_batch = current_offset as u32;

            if !pkt.host_src_ptr.is_null() && pkt.payload_size_bytes > 0 {
                let payload_len = pkt.payload_size_bytes as usize;
                if current_offset + payload_len <= dma_buffer.size {
                    let dest = dma_buffer.ptr.add(current_offset);
                    ptr::copy_nonoverlapping(pkt.host_src_ptr, dest, payload_len);
                    current_offset += payload_len;
                }
            }
        }

        self.total_bytes_accumulated = current_offset;
        current_offset
    }

    pub fn clear(&mut self) {
        self.packet_count = 0;
        self.total_bytes_accumulated = 0;
    }
}
