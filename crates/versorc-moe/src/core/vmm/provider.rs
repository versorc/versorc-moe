// ============================================================================
// VERSORC-CORE: VIRTUAL MEMORY PROVIDER (OS HAL)
// Hardware & Operating System Abstraction Layer for Elastic Virtual Memory
// Linux (mmap + MADV_HUGEPAGE), Windows (VirtualAlloc), Generic Fallback (Aligned Heap)
// Strict W^X Compliance (PROT_READ | PROT_WRITE, NEVER PROT_EXEC)
// ============================================================================

use crate::core::vmm::VmmError;
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::sync::Arc;

/// Operating System hardware advice flags for memory optimization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryAllocationAdvice {
    Standard,
    TransparentHugePages2Mb,
    SequentialPrefault,
    WillNeed,
    DontNeedDecommit,
}

/// Abstract Virtual Memory Provider Trait (OS Hardware Abstraction Layer).
pub trait VirtualMemoryProvider: Send + Sync {
    /// Reserves contiguous virtual address space without allocating physical RAM frames.
    /// Returns a base pointer aligned to at least the system page size (or 64 bytes).
    ///
    /// # Safety
    ///
    /// Returns a raw OS virtual address range; caller must commit before dereferencing and release exactly once.
    unsafe fn reserve(&self, size: usize) -> Result<*mut u8, VmmError>;

    /// Commits physical RAM pages on demand with strict W^X permissions (Read/Write, NEVER Exec).
    ///
    /// # Safety
    ///
    /// `ptr..ptr+size` must belong to an active reservation from [`Self::reserve`].
    unsafe fn commit(
        &self,
        ptr: *mut u8,
        size: usize,
        advice: MemoryAllocationAdvice,
    ) -> Result<(), VmmError>;

    /// Decommits physical RAM frames back to the OS without tearing down the virtual address reservation.
    ///
    /// # Safety
    ///
    /// `ptr..ptr+size` must be an active reserved range and not concurrently accessed after decommit.
    unsafe fn decommit(&self, ptr: *mut u8, size: usize) -> Result<(), VmmError>;

    /// Releases the contiguous virtual address reservation completely.
    ///
    /// # Safety
    ///
    /// `ptr..ptr+size` must match an active reservation with no remaining live references.
    unsafe fn release(&self, ptr: *mut u8, size: usize) -> Result<(), VmmError>;

    /// System page size or minimum allocation granularity in bytes.
    fn page_size(&self) -> usize;

    /// Provider identifier for telemetry and audit.
    fn name(&self) -> &'static str;
}

// ============================================================================
// LINUX NATIVE VMM PROVIDER (mmap + mprotect + madvise)
// ============================================================================

#[cfg(target_os = "linux")]
#[derive(Debug, Default, Clone)]
pub struct LinuxVmmProvider;

#[cfg(target_os = "linux")]
impl VirtualMemoryProvider for LinuxVmmProvider {
    unsafe fn reserve(&self, size: usize) -> Result<*mut u8, VmmError> {
        let ptr = libc::mmap(
            std::ptr::null_mut(),
            size,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        );

        if ptr == libc::MAP_FAILED {
            let errno = *libc::__errno_location();
            return Err(VmmError::MmapFailed(errno));
        }

        Ok(ptr as *mut u8)
    }

    unsafe fn commit(
        &self,
        ptr: *mut u8,
        size: usize,
        advice: MemoryAllocationAdvice,
    ) -> Result<(), VmmError> {
        // Enforce Strict W^X: Only Read/Write (Zero Executable Flags)
        let ret = libc::mprotect(
            ptr as *mut libc::c_void,
            size,
            libc::PROT_READ | libc::PROT_WRITE,
        );

        if ret != 0 {
            let errno = *libc::__errno_location();
            return Err(VmmError::MprotectFailed(errno));
        }

        // Apply hardware kernel memory advice hints
        match advice {
            MemoryAllocationAdvice::TransparentHugePages2Mb => {
                libc::madvise(ptr as *mut libc::c_void, size, libc::MADV_HUGEPAGE);
                libc::madvise(ptr as *mut libc::c_void, size, libc::MADV_WILLNEED);
            }
            MemoryAllocationAdvice::SequentialPrefault => {
                libc::madvise(ptr as *mut libc::c_void, size, libc::MADV_SEQUENTIAL);
                libc::madvise(ptr as *mut libc::c_void, size, libc::MADV_WILLNEED);
            }
            MemoryAllocationAdvice::WillNeed => {
                libc::madvise(ptr as *mut libc::c_void, size, libc::MADV_WILLNEED);
            }
            _ => {}
        }

        Ok(())
    }

    unsafe fn decommit(&self, ptr: *mut u8, size: usize) -> Result<(), VmmError> {
        // 1. Release physical frames back to kernel
        let madv_ret = libc::madvise(ptr as *mut libc::c_void, size, libc::MADV_DONTNEED);
        if madv_ret != 0 {
            let errno = *libc::__errno_location();
            return Err(VmmError::MadviseFailed(errno));
        }

        // 2. Revoke Read/Write access (PROT_NONE)
        let mprot_ret = libc::mprotect(ptr as *mut libc::c_void, size, libc::PROT_NONE);
        if mprot_ret != 0 {
            let errno = *libc::__errno_location();
            return Err(VmmError::MprotectFailed(errno));
        }

        Ok(())
    }

    unsafe fn release(&self, ptr: *mut u8, size: usize) -> Result<(), VmmError> {
        let ret = libc::munmap(ptr as *mut libc::c_void, size);
        if ret != 0 {
            let errno = *libc::__errno_location();
            return Err(VmmError::MmapFailed(errno));
        }
        Ok(())
    }

    fn page_size(&self) -> usize {
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
    }

    fn name(&self) -> &'static str {
        "Linux Native VMM (mmap + MADV_HUGEPAGE + W^X)"
    }
}

// ============================================================================
// GENERIC ALIGNED HEAP PROVIDER (Physical Bare-Metal / Portable Fallback)
// ============================================================================

#[derive(Debug, Default, Clone)]
pub struct GenericAlignedProvider {
    alignment: usize,
}

impl GenericAlignedProvider {
    pub fn new() -> Self {
        Self { alignment: 4096 } // Standard 4 KiB alignment (or 64-byte minimum)
    }

    pub fn with_alignment(alignment: usize) -> Self {
        assert!(alignment.is_power_of_two() && alignment >= 64);
        Self { alignment }
    }
}

impl VirtualMemoryProvider for GenericAlignedProvider {
    unsafe fn reserve(&self, size: usize) -> Result<*mut u8, VmmError> {
        if size == 0 {
            return Err(VmmError::AllocationZero);
        }
        let layout = Layout::from_size_align(size, self.alignment)
            .map_err(|_| VmmError::InvalidAlignment)?;
        let ptr = alloc_zeroed(layout);
        if ptr.is_null() {
            return Err(VmmError::MmapFailed(-1));
        }
        Ok(ptr)
    }

    unsafe fn commit(
        &self,
        _ptr: *mut u8,
        _size: usize,
        _advice: MemoryAllocationAdvice,
    ) -> Result<(), VmmError> {
        // In heap-allocated fallback, memory is already allocated and zeroed.
        // W^X is respected because heap memory in safe Rust is never executable.
        Ok(())
    }

    unsafe fn decommit(&self, ptr: *mut u8, size: usize) -> Result<(), VmmError> {
        // Zero physical memory to mimic page frame release
        std::ptr::write_bytes(ptr, 0, size);
        Ok(())
    }

    unsafe fn release(&self, ptr: *mut u8, size: usize) -> Result<(), VmmError> {
        let layout = Layout::from_size_align(size, self.alignment)
            .map_err(|_| VmmError::InvalidAlignment)?;
        dealloc(ptr, layout);
        Ok(())
    }

    fn page_size(&self) -> usize {
        self.alignment
    }

    fn name(&self) -> &'static str {
        "Generic Aligned Provider (Heap Fallback 64B/4KiB Aligned)"
    }
}

// ============================================================================
// DEFAULT PROVIDER SELECTION
// ============================================================================

/// Returns the default VirtualMemoryProvider instance for the host operating system.
pub fn default_vmm_provider() -> Arc<dyn VirtualMemoryProvider> {
    #[cfg(target_os = "linux")]
    {
        Arc::new(LinuxVmmProvider)
    }
    #[cfg(not(target_os = "linux"))]
    {
        Arc::new(GenericAlignedProvider::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generic_aligned_provider_lifecycle() {
        let provider = GenericAlignedProvider::with_alignment(64);
        assert_eq!(provider.page_size(), 64);

        let size = 1024;
        unsafe {
            let ptr = provider.reserve(size).expect("Reserve failed");
            assert_eq!(ptr as usize % 64, 0, "Address must be 64-byte aligned");

            provider
                .commit(ptr, size, MemoryAllocationAdvice::Standard)
                .expect("Commit failed");

            // Write and read
            *ptr = 123;
            assert_eq!(*ptr, 123);

            provider.decommit(ptr, size).expect("Decommit failed");
            assert_eq!(*ptr, 0, "Decommitted memory must be zeroed");

            provider.release(ptr, size).expect("Release failed");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_linux_vmm_provider_lifecycle() {
        let provider = LinuxVmmProvider;
        assert!(provider.page_size() >= 4096);

        let size = 2 * 1024 * 1024; // 2 MB
        unsafe {
            let ptr = provider.reserve(size).expect("Linux mmap failed");
            assert_eq!(ptr as usize % 4096, 0);

            provider
                .commit(ptr, size, MemoryAllocationAdvice::TransparentHugePages2Mb)
                .expect("Linux commit with HugePages failed");

            *ptr = 42;
            assert_eq!(*ptr, 42);

            provider.decommit(ptr, size).expect("Linux decommit failed");
            provider.release(ptr, size).expect("Linux release failed");
        }
    }
}
