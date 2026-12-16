// ============================================================================
// VERSORC-CORE: ELASTIC VIRTUAL MEMORY MANAGER (VMM)
// Dynamic Continuous Virtual Address Allocation & Strict W^X Enforcement
// ============================================================================

use crate::core::vmm::provider::{default_vmm_provider, MemoryAllocationAdvice, VirtualMemoryProvider};
use std::fmt;
use std::ptr::NonNull;
use std::sync::Arc;

#[derive(Debug)]
pub enum VmmError {
    MmapFailed(i32),
    MprotectFailed(i32),
    MadviseFailed(i32),
    CapacityExceeded { requested: usize, max: usize },
    InvalidAlignment,
    AllocationZero,
}

impl fmt::Display for VmmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VmmError::MmapFailed(code) => write!(f, "mmap failed with errno={}", code),
            VmmError::MprotectFailed(code) => write!(f, "mprotect failed with errno={}", code),
            VmmError::MadviseFailed(code) => write!(f, "madvise failed with errno={}", code),
            VmmError::CapacityExceeded { requested, max } => {
                write!(
                    f,
                    "Virtual capacity exceeded: requested={}, max={}",
                    requested, max
                )
            }
            VmmError::InvalidAlignment => write!(f, "Alignment does not match page size"),
            VmmError::AllocationZero => write!(f, "Attempted zero-size virtual memory allocation"),
        }
    }
}

impl std::error::Error for VmmError {}

/// Elastic Virtual Memory Arena
/// Reserves contiguous virtual address space with PROT_NONE and dynamically commits physical pages
/// on demand with PROT_READ | PROT_WRITE (Strict W^X compliance, zero PROT_EXEC).
/// Decoupled via VirtualMemoryProvider OS HAL.
pub struct VmmElasticArena {
    base_ptr: NonNull<u8>,
    max_virtual_capacity: usize,
    committed_bytes: usize,
    page_size: usize,
    provider: Arc<dyn VirtualMemoryProvider>,
}

unsafe impl Send for VmmElasticArena {}
unsafe impl Sync for VmmElasticArena {}

impl VmmElasticArena {
    /// Reserves a contiguous virtual address region of size `max_virtual_capacity` using the OS default provider.
    pub fn new(max_virtual_capacity: usize) -> Result<Self, VmmError> {
        Self::with_provider(max_virtual_capacity, default_vmm_provider())
    }

    /// Reserves a contiguous virtual address region using an explicit VirtualMemoryProvider (OS HAL).
    pub fn with_provider(
        max_virtual_capacity: usize,
        provider: Arc<dyn VirtualMemoryProvider>,
    ) -> Result<Self, VmmError> {
        if max_virtual_capacity == 0 {
            return Err(VmmError::AllocationZero);
        }

        let page_size = provider.page_size();
        let aligned_capacity = Self::align_up(max_virtual_capacity, page_size);

        let ptr = unsafe { provider.reserve(aligned_capacity)? };
        let non_null = NonNull::new(ptr).ok_or(VmmError::MmapFailed(0))?;

        Ok(Self {
            base_ptr: non_null,
            max_virtual_capacity: aligned_capacity,
            committed_bytes: 0,
            page_size,
            provider,
        })
    }

    /// Expands committed physical memory up to `new_size` bytes.
    /// W^X Compliance: Grants ONLY PROT_READ | PROT_WRITE (NEVER PROT_EXEC).
    pub fn expand_committed_bytes(&mut self, new_size: usize) -> Result<(), VmmError> {
        if new_size <= self.committed_bytes {
            return Ok(());
        }

        let aligned_new = Self::align_up(new_size, self.page_size);
        if aligned_new > self.max_virtual_capacity {
            return Err(VmmError::CapacityExceeded {
                requested: aligned_new,
                max: self.max_virtual_capacity,
            });
        }

        let delta = aligned_new - self.committed_bytes;
        let start_addr = unsafe { self.base_ptr.as_ptr().add(self.committed_bytes) };

        unsafe {
            self.provider.commit(
                start_addr,
                delta,
                MemoryAllocationAdvice::TransparentHugePages2Mb,
            )?;
        }

        self.committed_bytes = aligned_new;
        Ok(())
    }

    /// Shrinks committed physical memory, returning physical frames to kernel via madvise(MADV_DONTNEED)
    /// and revoking read/write permissions via mprotect(PROT_NONE).
    pub fn shrink_committed_bytes(&mut self, new_size: usize) -> Result<(), VmmError> {
        let aligned_new = Self::align_up(new_size, self.page_size);
        if aligned_new >= self.committed_bytes {
            return Ok(());
        }

        let delta = self.committed_bytes - aligned_new;
        let release_addr = unsafe { self.base_ptr.as_ptr().add(aligned_new) };

        unsafe {
            self.provider.decommit(release_addr, delta)?;
        }

        self.committed_bytes = aligned_new;
        Ok(())
    }

    #[inline(always)]
    pub fn base_ptr(&self) -> *mut u8 {
        self.base_ptr.as_ptr()
    }

    #[inline(always)]
    pub fn committed_bytes(&self) -> usize {
        self.committed_bytes
    }

    #[inline(always)]
    pub fn max_virtual_capacity(&self) -> usize {
        self.max_virtual_capacity
    }

    #[inline(always)]
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    #[inline(always)]
    pub fn provider(&self) -> &dyn VirtualMemoryProvider {
        &*self.provider
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        if self.committed_bytes == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.base_ptr.as_ptr(), self.committed_bytes) }
        }
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.committed_bytes == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.base_ptr.as_ptr(), self.committed_bytes) }
        }
    }

    #[inline(always)]
    fn align_up(size: usize, align: usize) -> usize {
        (size + align - 1) & !(align - 1)
    }
}

impl Drop for VmmElasticArena {
    fn drop(&mut self) {
        unsafe {
            let _ = self
                .provider
                .release(self.base_ptr.as_ptr(), self.max_virtual_capacity);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::vmm::provider::GenericAlignedProvider;

    #[test]
    fn test_vmm_elastic_arena_lifecycle_and_hugepages() {
        let max_cap = 4 * 1024 * 1024; // 4 MB
        let mut arena = VmmElasticArena::new(max_cap).expect("Failed to reserve arena");

        assert_eq!(arena.committed_bytes(), 0);
        assert!(arena.max_virtual_capacity() >= max_cap);

        // Expand to 2 MB (triggers MADV_HUGEPAGE and MADV_WILLNEED on Linux)
        let commit_size = 2 * 1024 * 1024;
        arena
            .expand_committed_bytes(commit_size)
            .expect("Failed to commit 2MB");
        assert!(arena.committed_bytes() >= commit_size);

        // Verify write and read in committed memory
        let slice = arena.as_mut_slice();
        slice[0] = 42;
        slice[commit_size - 1] = 99;
        assert_eq!(arena.as_slice()[0], 42);
        assert_eq!(arena.as_slice()[commit_size - 1], 99);

        // Shrink back to 0
        arena
            .shrink_committed_bytes(0)
            .expect("Failed to shrink arena");
        assert_eq!(arena.committed_bytes(), 0);
    }

    #[test]
    fn test_vmm_elastic_arena_with_generic_provider() {
        let generic_provider = Arc::new(GenericAlignedProvider::with_alignment(64));
        let max_cap = 1024 * 64; // 64 KiB
        let mut arena = VmmElasticArena::with_provider(max_cap, generic_provider)
            .expect("Failed to reserve with generic provider");

        assert_eq!(arena.page_size(), 64);
        assert_eq!(arena.committed_bytes(), 0);

        arena
            .expand_committed_bytes(1024)
            .expect("Failed to commit 1KB");
        assert_eq!(arena.committed_bytes(), 1024);

        let slice = arena.as_mut_slice();
        slice[0] = 77;
        assert_eq!(arena.as_slice()[0], 77);

        arena.shrink_committed_bytes(0).expect("Failed to shrink");
        assert_eq!(arena.committed_bytes(), 0);
    }
}
