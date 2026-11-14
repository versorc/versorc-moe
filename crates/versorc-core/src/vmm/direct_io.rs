// ============================================================================
// VERSORC-CORE: O_DIRECT ZERO-PAGE-CACHE TENSOR INGESTION ENGINE
// Direct DMA Disk-to-RAM Ingestion Bypassing the Linux Kernel Page Cache
// ============================================================================

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::{AsRawFd, RawFd};
use std::ptr::NonNull;

pub const DIRECT_IO_ALIGNMENT: usize = 4096; // 4 KiB hardware page and disk sector boundary

/// 4096-byte aligned buffer required for Linux O_DIRECT DMA transfers
pub struct DirectAlignedBuffer {
    ptr: NonNull<u8>,
    capacity: usize,
    layout: Layout,
}

unsafe impl Send for DirectAlignedBuffer {}
unsafe impl Sync for DirectAlignedBuffer {}

impl DirectAlignedBuffer {
    /// Allocates memory aligned to 4096-byte hardware boundaries
    pub fn new(size: usize) -> Result<Self, &'static str> {
        if size == 0 {
            return Err("Cannot allocate 0-byte direct I/O buffer");
        }
        let aligned_size = (size + DIRECT_IO_ALIGNMENT - 1) & !(DIRECT_IO_ALIGNMENT - 1);
        let layout = Layout::from_size_align(aligned_size, DIRECT_IO_ALIGNMENT)
            .map_err(|_| "Invalid memory layout alignment")?;

        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or("Failed to allocate 4096-aligned memory")?;

        Ok(Self {
            ptr,
            capacity: aligned_size,
            layout,
        })
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.capacity) }
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.capacity) }
    }

    #[inline(always)]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline(always)]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline(always)]
    pub fn is_aligned(&self) -> bool {
        (self.ptr.as_ptr() as usize).is_multiple_of(DIRECT_IO_ALIGNMENT)
    }
}

impl Drop for DirectAlignedBuffer {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

/// File reader utilizing Linux O_DIRECT flag to bypass kernel page cache completely
pub struct DirectIoReader {
    fd: RawFd,
    file_len: u64,
}

impl DirectIoReader {
    /// Opens file with O_DIRECT and O_RDONLY
    pub fn open(path: &str) -> Result<Self, String> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
            .map_err(|e| format!("Failed to open '{}' with O_DIRECT: {}", path, e))?;

        let metadata = file.metadata().map_err(|e| e.to_string())?;
        let fd = file.as_raw_fd();
        std::mem::forget(file);

        Ok(Self {
            fd,
            file_len: metadata.len(),
        })
    }

    #[inline(always)]
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Reads aligned block directly from disk via pread, completely bypassing kernel page cache.
    /// Offset and buffer pointer must be strictly aligned to DIRECT_IO_ALIGNMENT (4096 bytes).
    pub fn read_direct(
        &self,
        file_offset: u64,
        buf: &mut DirectAlignedBuffer,
    ) -> Result<usize, String> {
        if !file_offset.is_multiple_of(DIRECT_IO_ALIGNMENT as u64) {
            return Err(format!(
                "Direct I/O file offset {} not aligned to 4096 bytes",
                file_offset
            ));
        }

        let bytes_to_read = buf
            .capacity()
            .min((self.file_len.saturating_sub(file_offset)) as usize);
        if bytes_to_read == 0 {
            return Ok(0);
        }

        let aligned_read_len =
            (bytes_to_read + DIRECT_IO_ALIGNMENT - 1) & !(DIRECT_IO_ALIGNMENT - 1);

        let ret = unsafe {
            libc::pread(
                self.fd,
                buf.as_mut_ptr() as *mut libc::c_void,
                aligned_read_len,
                file_offset as libc::off_t,
            )
        };

        if ret < 0 {
            let err = std::io::Error::last_os_error();
            return Err(format!("O_DIRECT pread failed: {}", err));
        }

        Ok(ret as usize)
    }
}

impl Drop for DirectIoReader {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_direct_aligned_buffer_4096() {
        let buf = DirectAlignedBuffer::new(5000).expect("Buffer allocation failed");
        assert!(buf.capacity() >= 5000);
        assert_eq!(buf.capacity() % DIRECT_IO_ALIGNMENT, 0);
        assert!(buf.is_aligned());
    }

    #[test]
    fn test_direct_aligned_buffer_zero_rejection() {
        assert!(DirectAlignedBuffer::new(0).is_err());
    }
}
