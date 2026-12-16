//! Anonymous Transparent HugePage (THP) DRAM arena and 64-byte L1/L2 cache-line buffers.

use aligned_vec::{AVec, ConstAlign};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ptr::NonNull;

use crate::tiering::cooling::MemoryTier;

/// Buffer strictly aligned to 64 bytes (1 cache line in x86_64 Zen 4) for Tier -1 (L1/L2/L3 SRAM).
pub type CacheLineBuffer<T> = AVec<T, ConstAlign<64>>;

pub fn alloc_cache_aligned_f32(len: usize) -> CacheLineBuffer<f32> {
    let mut buf = AVec::with_capacity(64, len);
    buf.resize(len, 0.0f32);
    buf
}

/// Buffer strictly aligned to 4096 bytes (1 OS virtual memory page) for zero-copy UMA and isolated response lanes (SEC-01/SEC-03).
pub type PageAlignedBuffer<T> = AVec<T, ConstAlign<4096>>;

pub fn alloc_page_aligned_f32(len: usize) -> PageAlignedBuffer<f32> {
    let mut buf = AVec::with_capacity(4096, len);
    buf.resize(len, 0.0f32);
    buf
}

pub const HUGE_PAGE_ALIGN: usize = 2 * 1024 * 1024; // 2 MiB THP alignment

/// Physical anonymous DRAM arena immune to unprivileged RLIMIT_MEMLOCK (8 MB) eviction.
pub struct ThpDramArena {
    ptr: NonNull<u8>,
    layout: Layout,
    capacity: usize,
}

unsafe impl Send for ThpDramArena {}
unsafe impl Sync for ThpDramArena {}

impl ThpDramArena {
    /// Allocates `capacity_bytes` backed by 2 MiB THPs.
    pub fn new(capacity_bytes: usize) -> Result<Self, String> {
        if capacity_bytes == 0 {
            return Err("capacity must be greater than zero".into());
        }
        let aligned_cap = (capacity_bytes + HUGE_PAGE_ALIGN - 1) & !(HUGE_PAGE_ALIGN - 1);
        let layout = Layout::from_size_align(aligned_cap, HUGE_PAGE_ALIGN)
            .map_err(|e| format!("invalid THP layout: {}", e))?;

        // SAFETY: `aligned_cap > 0` and power-of-two aligned.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or("THP arena allocation returned null")?;

        #[cfg(target_os = "linux")]
        unsafe {
            const MADV_HUGEPAGE: i32 = 14;
            let _ = libc::madvise(
                ptr.as_ptr() as *mut libc::c_void,
                aligned_cap,
                MADV_HUGEPAGE,
            );
        }

        Ok(Self {
            ptr,
            layout,
            capacity: aligned_cap,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the raw base pointer of the 2 MiB THP aligned arena for zero-copy Vulkan host import.
    pub fn raw_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn slice(&self, offset: usize, len: usize) -> Result<&[u8], String> {
        if offset
            .checked_add(len)
            .is_none_or(|end| end > self.capacity)
        {
            return Err("arena slice out of bounds".into());
        }
        // SAFETY: bounds checked against `self.capacity`.
        Ok(unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().add(offset), len) })
    }

    pub fn slice_mut(&mut self, offset: usize, len: usize) -> Result<&mut [u8], String> {
        if offset
            .checked_add(len)
            .is_none_or(|end| end > self.capacity)
        {
            return Err("arena slice_mut out of bounds".into());
        }
        // SAFETY: exclusive `&mut self` and bounds checked.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(offset), len) })
    }

    /// Demotes a sub-region to zram (`MADV_PAGEOUT`) or releases physical pages (`MADV_DONTNEED`).
    pub fn apply_cooling_advice(&self, offset: usize, len: usize, target: MemoryTier) {
        #[cfg(target_os = "linux")]
        if offset
            .checked_add(len)
            .is_some_and(|end| end <= self.capacity)
        {
            const MADV_DONTNEED: i32 = 4;
            const MADV_COLD: i32 = 20;
            const MADV_PAGEOUT: i32 = 21;
            let advice = match target {
                MemoryTier::ZramCool => MADV_PAGEOUT,
                MemoryTier::NvmeCold => MADV_DONTNEED,
                _ => MADV_COLD,
            };
            // SAFETY: region lies within `self.ptr..self.ptr + self.capacity`.
            unsafe {
                let addr = self.ptr.as_ptr().add(offset) as *mut libc::c_void;
                let _ = libc::madvise(addr, len, advice);
            }
        }
    }
}

impl Drop for ThpDramArena {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.layout` came from `alloc_zeroed` in `Self::new`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}
