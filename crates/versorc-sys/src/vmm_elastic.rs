// ============================================================================
// VERSORC SYSTEMS: VMM ELASTIC ARENA (STRATA-STYLE VIRTUAL MEMORY RESIZING)
// Dynamic Memory Expansion & Contraction without Tensor Pointer Invalidation
// ============================================================================

use std::ptr;
use std::slice;

/// Strata-inspired Elastic Virtual Memory Arena:
/// Reserves a large virtual address space up-front (PROT_NONE) and dynamically
/// maps/unmaps physical memory segments on demand (`grow` and `shrink`).
pub struct VmmElasticArena {
    base_ptr: *mut u8,
    reserved_bytes: usize,
    mapped_bytes: usize,
    segment_bytes: usize,
    total_segments: usize,
    mapped_segments: usize,
}

unsafe impl Send for VmmElasticArena {}
unsafe impl Sync for VmmElasticArena {}

impl VmmElasticArena {
    /// Reserves `reserved_bytes` of virtual address space with granular segment size `segment_bytes`.
    /// Initial state: 0 bytes of physical memory committed (PROT_NONE).
    pub fn new(reserved_bytes: usize, segment_bytes: usize) -> Result<Self, String> {
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize };
        let gran = segment_bytes.max(page_size);
        let aligned_gran = ((gran + page_size - 1) / page_size) * page_size;
        let aligned_reserve = ((reserved_bytes + aligned_gran - 1) / aligned_gran) * aligned_gran;

        let total_segments = aligned_reserve / aligned_gran;
        if total_segments == 0 {
            return Err("Cannot create VMM arena with 0 segments".to_string());
        }

        unsafe {
            let mmap_ptr = libc::mmap(
                ptr::null_mut(),
                aligned_reserve,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            );

            if mmap_ptr == libc::MAP_FAILED {
                return Err(format!(
                    "VmmElasticArena: mmap failed to reserve {} bytes (errno {})",
                    aligned_reserve,
                    *libc::__errno_location()
                ));
            }

            Ok(Self {
                base_ptr: mmap_ptr as *mut u8,
                reserved_bytes: aligned_reserve,
                mapped_bytes: 0,
                segment_bytes: aligned_gran,
                total_segments,
                mapped_segments: 0,
            })
        }
    }

    /// Strata `grow`: Commits physical memory pages up to `want_bytes`.
    /// Returns the new total `mapped_bytes`.
    pub fn grow(&mut self, want_bytes: usize) -> Result<usize, String> {
        let target_bytes = want_bytes.min(self.reserved_bytes);
        let needed_segments = (target_bytes + self.segment_bytes - 1) / self.segment_bytes;

        if needed_segments <= self.mapped_segments {
            return Ok(self.mapped_bytes);
        }

        for seg_idx in self.mapped_segments..needed_segments {
            let seg_offset = seg_idx * self.segment_bytes;
            let seg_ptr = unsafe { self.base_ptr.add(seg_offset) };

            unsafe {
                if libc::mprotect(
                    seg_ptr as *mut libc::c_void,
                    self.segment_bytes,
                    libc::PROT_READ | libc::PROT_WRITE,
                ) != 0
                {
                    return Err(format!(
                        "VmmElasticArena: mprotect failed on segment {} (errno {})",
                        seg_idx,
                        *libc::__errno_location()
                    ));
                }

                // Advise kernel to allocate 2 MB huge pages and pre-fault immediately
                libc::madvise(
                    seg_ptr as *mut libc::c_void,
                    self.segment_bytes,
                    libc::MADV_HUGEPAGE,
                );
                libc::madvise(
                    seg_ptr as *mut libc::c_void,
                    self.segment_bytes,
                    libc::MADV_WILLNEED,
                );
            }

            self.mapped_segments += 1;
            self.mapped_bytes += self.segment_bytes;
        }

        Ok(self.mapped_bytes)
    }

    /// Strata `shrink`: Decommits physical memory segments beyond `keep_bytes`,
    /// returning memory back to the OS via MADV_DONTNEED while preserving virtual addresses.
    pub fn shrink(&mut self, keep_bytes: usize) -> Result<usize, String> {
        let keep_segments = (keep_bytes + self.segment_bytes - 1) / self.segment_bytes;

        if keep_segments >= self.mapped_segments {
            return Ok(self.mapped_bytes);
        }

        for seg_idx in (keep_segments..self.mapped_segments).rev() {
            let seg_offset = seg_idx * self.segment_bytes;
            let seg_ptr = unsafe { self.base_ptr.add(seg_offset) };

            unsafe {
                // Free physical page frames to kernel
                libc::madvise(
                    seg_ptr as *mut libc::c_void,
                    self.segment_bytes,
                    libc::MADV_DONTNEED,
                );

                // Set back to PROT_NONE to protect against accidental access
                if libc::mprotect(
                    seg_ptr as *mut libc::c_void,
                    self.segment_bytes,
                    libc::PROT_NONE,
                ) != 0
                {
                    return Err(format!(
                        "VmmElasticArena: mprotect PROT_NONE failed on segment {} (errno {})",
                        seg_idx,
                        *libc::__errno_location()
                    ));
                }
            }

            self.mapped_segments -= 1;
            self.mapped_bytes -= self.segment_bytes;
        }

        Ok(self.mapped_bytes)
    }

    #[inline(always)]
    pub fn base_ptr(&self) -> *mut u8 {
        self.base_ptr
    }

    #[inline(always)]
    pub fn mapped_bytes(&self) -> usize {
        self.mapped_bytes
    }

    #[inline(always)]
    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    #[inline(always)]
    pub fn segment_bytes(&self) -> usize {
        self.segment_bytes
    }

    #[inline(always)]
    pub fn mapped_segments(&self) -> usize {
        self.mapped_segments
    }

    #[inline(always)]
    pub fn total_segments(&self) -> usize {
        self.total_segments
    }

    /// View of currently mapped physical memory
    pub fn as_slice(&self) -> &[u8] {
        if self.mapped_bytes == 0 || self.base_ptr.is_null() {
            &[]
        } else {
            unsafe { slice::from_raw_parts(self.base_ptr, self.mapped_bytes) }
        }
    }

    /// Mutable view of currently mapped physical memory
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.mapped_bytes == 0 || self.base_ptr.is_null() {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(self.base_ptr, self.mapped_bytes) }
        }
    }
}

impl Drop for VmmElasticArena {
    fn drop(&mut self) {
        if !self.base_ptr.is_null() && self.reserved_bytes > 0 {
            unsafe {
                libc::munmap(self.base_ptr as *mut libc::c_void, self.reserved_bytes);
            }
            self.base_ptr = ptr::null_mut();
            self.reserved_bytes = 0;
            self.mapped_bytes = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vmm_elastic_arena_lifecycle() {
        let seg_size = 64 * 1024; // 64 KB
        let reserve_size = 1024 * 1024; // 1 MB (16 segments)

        let mut arena = VmmElasticArena::new(reserve_size, seg_size).expect("Must reserve arena");
        assert_eq!(arena.mapped_bytes(), 0);
        assert_eq!(arena.mapped_segments(), 0);
        assert!(arena.reserved_bytes() >= reserve_size);

        // Grow to 2 segments (128 KB)
        let mapped = arena.grow(128 * 1024).expect("Must grow arena to 128 KB");
        assert_eq!(mapped, 128 * 1024);
        assert_eq!(arena.mapped_segments(), 2);

        // Write and read data safely
        let slice = arena.as_mut_slice();
        slice[0] = 42;
        slice[128 * 1024 - 1] = 99;
        assert_eq!(arena.as_slice()[0], 42);
        assert_eq!(arena.as_slice()[128 * 1024 - 1], 99);

        // Grow to 4 segments (256 KB)
        arena.grow(256 * 1024).expect("Must grow to 256 KB");
        assert_eq!(arena.mapped_bytes(), 256 * 1024);
        assert_eq!(arena.as_slice()[0], 42); // Previous data preserved at identical address!

        // Shrink back to 1 segment (64 KB)
        arena.shrink(64 * 1024).expect("Must shrink to 64 KB");
        assert_eq!(arena.mapped_bytes(), 64 * 1024);
        assert_eq!(arena.mapped_segments(), 1);
        assert_eq!(arena.as_slice()[0], 42);
    }
}
