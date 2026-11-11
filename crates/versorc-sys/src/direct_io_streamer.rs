// ============================================================================
// VERSORC SYSTEMS: DIRECT I/O STREAMER (STRATA-STYLE UNBUFFERED TENSOR READS)
// Bypass Linux OS Page Cache for Cold Weight Tiers & Fast NVMe Streaming
// ============================================================================

use std::ffi::CString;
use std::io;
use std::path::{Path, PathBuf};
use std::ptr;

pub const DIRECT_IO_ALIGNMENT: usize = 4096; // 4 KB NVMe physical block alignment

/// Buffer allocated with strict memory alignment suitable for O_DIRECT DMA
pub struct AlignedIoBuffer {
    ptr: *mut u8,
    size: usize,
}

unsafe impl Send for AlignedIoBuffer {}
unsafe impl Sync for AlignedIoBuffer {}

impl AlignedIoBuffer {
    pub fn new(size: usize) -> Result<Self, String> {
        let aligned_size = ((size + DIRECT_IO_ALIGNMENT - 1) / DIRECT_IO_ALIGNMENT) * DIRECT_IO_ALIGNMENT;
        let mut memptr: *mut libc::c_void = ptr::null_mut();

        unsafe {
            let ret = libc::posix_memalign(&mut memptr, DIRECT_IO_ALIGNMENT, aligned_size);
            if ret != 0 || memptr.is_null() {
                return Err(format!("posix_memalign failed for size {} with code {}", aligned_size, ret));
            }
            // Zero initialize
            ptr::write_bytes(memptr as *mut u8, 0, aligned_size);

            Ok(Self {
                ptr: memptr as *mut u8,
                size: aligned_size,
            })
        }
    }

    #[inline(always)]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline(always)]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline(always)]
    pub fn size(&self) -> usize {
        self.size
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.size) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size) }
    }
}

impl Drop for AlignedIoBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                libc::free(self.ptr as *mut libc::c_void);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

/// Strata-inspired Unbuffered / Direct I/O Streamer:
/// Bypasses kernel page cache pollution when streaming massive cold tensors from disk.
pub struct DirectIoStreamer {
    #[allow(dead_code)]
    path: PathBuf,
    fd: libc::c_int,
    pub is_direct_io: bool,
}

impl DirectIoStreamer {
    /// Opens the specified file. Attempts O_DIRECT first; if unsupported by the filesystem
    /// (e.g. tmpfs or non-block mount), gracefully falls back to POSIX_FADV_DONTNEED eviction.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref().to_path_buf();
        let c_path = CString::new(p.to_str().unwrap_or("")).map_err(|e| e.to_string())?;

        unsafe {
            // 1. Try O_DIRECT (pure unbuffered NVMe streaming)
            let mut fd = libc::open(
                c_path.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECT | libc::O_CLOEXEC,
            );
            let mut is_direct = true;

            if fd < 0 {
                // 2. Fallback to standard open with kernel cache eviction
                fd = libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC);
                is_direct = false;
                if fd < 0 {
                    return Err(format!(
                        "DirectIoStreamer: Failed to open '{}' (errno {})",
                        p.display(),
                        *libc::__errno_location()
                    ));
                }
            }

            Ok(Self {
                path: p,
                fd,
                is_direct_io: is_direct,
            })
        }
    }

    /// Reads `size` bytes from `offset` into a newly allocated vector, ensuring zero cache thrashing.
    pub fn read_exact_at(&self, offset: u64, size: usize) -> io::Result<Vec<u8>> {
        if size == 0 {
            return Ok(Vec::new());
        }

        if self.is_direct_io {
            // Align start offset downwards to 4KB sector boundary
            let sector_start = (offset / DIRECT_IO_ALIGNMENT as u64) * DIRECT_IO_ALIGNMENT as u64;
            let offset_into_sector = (offset - sector_start) as usize;
            let total_to_read = offset_into_sector + size;
            let aligned_read_len = ((total_to_read + DIRECT_IO_ALIGNMENT - 1) / DIRECT_IO_ALIGNMENT) * DIRECT_IO_ALIGNMENT;

            let mut aligned_buf = AlignedIoBuffer::new(aligned_read_len)
                .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;

            let bytes_read = unsafe {
                libc::pread(
                    self.fd,
                    aligned_buf.as_mut_ptr() as *mut libc::c_void,
                    aligned_read_len,
                    sector_start as libc::off_t,
                )
            };

            if bytes_read < 0 {
                return Err(io::Error::last_os_error());
            }

            let slice = aligned_buf.as_slice();
            let end = (offset_into_sector + size).min(slice.len());
            if offset_into_sector >= slice.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Offset past read boundary"));
            }

            Ok(slice[offset_into_sector..end].to_vec())
        } else {
            // Fallback path: pread + posix_fadvise(POSIX_FADV_DONTNEED)
            let mut out = vec![0u8; size];
            let bytes_read = unsafe {
                libc::pread(
                    self.fd,
                    out.as_mut_ptr() as *mut libc::c_void,
                    size,
                    offset as libc::off_t,
                )
            };

            if bytes_read < 0 {
                return Err(io::Error::last_os_error());
            }
            out.truncate(bytes_read as usize);

            // Instruct kernel to immediately evict cold tensor pages from page cache
            unsafe {
                libc::posix_fadvise(
                    self.fd,
                    offset as libc::off_t,
                    size as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
            }

            Ok(out)
        }
    }
}

impl Drop for DirectIoStreamer {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;

    #[test]
    fn test_direct_io_streamer_exactness() {
        let temp_dir = std::env::temp_dir();
        let test_file = temp_dir.join(format!("test_direct_io_{}.bin", std::process::id()));

        // Create a 32 KB test pattern file
        let mut f = File::create(&test_file).expect("Create test file");
        let pattern: Vec<u8> = (0..32768).map(|i| (i % 251) as u8).collect();
        f.write_all(&pattern).expect("Write pattern");
        f.flush().expect("Flush");
        drop(f);

        let streamer = DirectIoStreamer::open(&test_file).expect("Open DirectIoStreamer");

        // Read arbitrary slice spanning multiple sectors
        let offset = 4100;
        let size = 8500;
        let read_data = streamer.read_exact_at(offset, size).expect("Read exact at");

        assert_eq!(read_data.len(), size);
        assert_eq!(read_data, &pattern[offset as usize..(offset as usize + size)]);

        let _ = std::fs::remove_file(test_file);
    }
}
