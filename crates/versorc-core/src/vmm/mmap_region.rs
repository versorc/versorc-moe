// ============================================================================
// VERSORC-CORE: RAII ZERO-COPY MMAP REGION WITH BOUNDS & ALIGNMENT INVARIANTS
// License: Apache-2.0
//
// Centralizes OS mmap lifecycle management (preventing munmap leaks on early
// error returns), owned in-memory buffers (eliminating dangling pointer UAF),
// and bounds + alignment-verified typed slice projections.
// ============================================================================

use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;

enum MmapBacking {
    Empty,
    Owned(Box<[u8]>),
    Mapped {
        ptr: *const u8,
        len: usize,
        #[cfg(target_os = "linux")]
        file: File,
    },
}

/// Safe RAII owner for read-only file memory mappings or owned byte buffers.
///
/// Guarantees that:
/// 1. File-backed mappings are always unmapped via `libc::munmap` on `Drop`.
/// 2. Owned in-memory byte buffers live at least as long as the `MmapRegion` itself.
/// 3. All typed slice/reference projections verify both `checked_add` bounds and
///    `align_of::<T>()` alignment before constructing Rust references.
pub struct MmapRegion {
    backing: MmapBacking,
}

// SAFETY: `MmapRegion` owns immutable read-only memory (`PROT_READ` mmap or `Box<[u8]>`).
// Concurrent shared reads across threads cannot race because no mutable alias exists.
unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl MmapRegion {
    /// Creates an empty zero-length region with no OS allocation.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            backing: MmapBacking::Empty,
        }
    }

    /// Creates a region owning a heap copy of `bytes` (sound, lifetime-independent).
    #[inline]
    pub fn from_bytes(bytes: &[u8]) -> Self {
        if bytes.is_empty() {
            Self::empty()
        } else {
            Self {
                backing: MmapBacking::Owned(bytes.to_vec().into_boxed_slice()),
            }
        }
    }

    /// Opens a file read-only via `libc::mmap(PROT_READ, MAP_SHARED)`.
    pub fn open_readonly<P: AsRef<Path>>(path: P, advise_hugepage: bool) -> io::Result<Self> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        let file_len = usize::try_from(metadata.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "file size exceeds usize"))?;

        if file_len == 0 {
            return Ok(Self::empty());
        }

        let fd = file.as_raw_fd();
        // SAFETY: `fd` is a valid open file descriptor and `file_len > 0`.
        // `MAP_SHARED` with `PROT_READ` creates an immutable kernel-backed mapping.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                file_len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };

        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }

        if advise_hugepage {
            // SAFETY: `ptr` is a valid non-null mapping of length `file_len`.
            // `madvise` hints are advisory and failure is non-fatal.
            unsafe {
                #[cfg(target_os = "linux")]
                {
                    let _ = libc::madvise(ptr, file_len, libc::MADV_HUGEPAGE);
                    let _ = libc::madvise(
                        ptr,
                        file_len.min(512 * 1024 * 1024),
                        libc::MADV_WILLNEED,
                    );
                }
            }
        }

        Ok(Self {
            backing: MmapBacking::Mapped {
                ptr: ptr as *const u8,
                len: file_len,
                #[cfg(target_os = "linux")]
                file,
            },
        })
    }

    /// Raw base pointer to the mapped or owned buffer (`null` if empty).
    #[inline(always)]
    pub fn as_ptr(&self) -> *const u8 {
        match &self.backing {
            MmapBacking::Empty => std::ptr::null(),
            MmapBacking::Owned(b) => b.as_ptr(),
            MmapBacking::Mapped { ptr, .. } => *ptr,
        }
    }

    /// Byte length of the backing region.
    #[inline(always)]
    pub fn len(&self) -> usize {
        match &self.backing {
            MmapBacking::Empty => 0,
            MmapBacking::Owned(b) => b.len(),
            MmapBacking::Mapped { len, .. } => *len,
        }
    }

    /// Returns `true` when the region has zero bytes.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the entire backing region as a byte slice.
    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        match &self.backing {
            MmapBacking::Empty => &[],
            MmapBacking::Owned(b) => b.as_ref(),
            MmapBacking::Mapped { ptr, len, .. } => {
                // SAFETY: `ptr` is non-null, valid for `len` readable bytes, and
                // remains mapped for the lifetime of `&self`.
                unsafe { std::slice::from_raw_parts(*ptr, *len) }
            }
        }
    }

    /// Hints the OS kernel to drop clean file-backed pages for `[offset .. offset + len]`
    /// from BOTH this process's page tables (`MADV_DONTNEED`) and the global OS page cache
    /// (`POSIX_FADV_DONTNEED`). Strictly operates on the interior 4 KiB-aligned subrange
    /// so adjacent header/descriptor pages are never disturbed.
    pub fn release_cached_range(&self, offset: usize, len: usize) {
        #[cfg(target_os = "linux")]
        if let MmapBacking::Mapped {
            ptr,
            len: total_len,
            file,
        } = &self.backing
        {
            let end = offset.saturating_add(len).min(*total_len);
            let start_pg = (offset + 4095) & !4095;
            let end_pg = end & !4095;
            if end_pg > start_pg {
                let range_len = end_pg - start_pg;
                unsafe {
                    let _ = libc::madvise(
                        (*ptr as usize + start_pg) as *mut libc::c_void,
                        range_len,
                        libc::MADV_DONTNEED,
                    );
                    let _ = libc::posix_fadvise(
                        file.as_raw_fd(),
                        start_pg as libc::off_t,
                        range_len as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    );
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (offset, len);
    }

    /// Returns a bounds-checked sub-slice `&[u8]` at `[offset .. offset + len]`.
    #[inline]
    pub fn slice_bytes(&self, offset: usize, len: usize) -> Option<&[u8]> {
        let end = offset.checked_add(len)?;
        self.as_slice().get(offset..end)
    }

    /// Reads a POD value of type `T` from `[offset .. offset + size_of::<T>()]`
    /// without requiring pointer alignment.
    #[inline]
    pub fn read_unaligned<T: Copy>(&self, offset: usize) -> Option<T> {
        let slice = self.slice_bytes(offset, std::mem::size_of::<T>())?;
        // SAFETY: `slice` has exact length `size_of::<T>()`, and `read_unaligned`
        // imposes no alignment requirement on `T: Copy`.
        Some(unsafe { std::ptr::read_unaligned(slice.as_ptr() as *const T) })
    }

    /// Projects a bounds- and alignment-checked reference `&T` at `offset`.
    /// Returns `None` if `[offset .. offset + size_of::<T>()]` is out of bounds
    /// OR if the effective pointer is not aligned to `align_of::<T>()`.
    #[inline]
    pub fn ref_aligned<T: Copy>(&self, offset: usize) -> Option<&T> {
        let slice = self.slice_bytes(offset, std::mem::size_of::<T>())?;
        let ptr = slice.as_ptr();
        if !(ptr as usize).is_multiple_of(std::mem::align_of::<T>()) {
            return None;
        }
        // SAFETY: `ptr` is non-null, valid for `size_of::<T>()` immutable bytes
        // for the lifetime of `&self`, and explicitly verified aligned to `align_of::<T>()`.
        Some(unsafe { &*(ptr as *const T) })
    }

    /// Projects a bounds- and alignment-checked slice `&[T]` of `count` elements at `offset`.
    /// Returns `None` on overflow, out-of-bounds, or misaligned base address.
    #[inline]
    pub fn slice_aligned<T: Copy>(&self, offset: usize, count: usize) -> Option<&[T]> {
        if count == 0 {
            return Some(&[]);
        }
        let byte_len = count.checked_mul(std::mem::size_of::<T>())?;
        let slice = self.slice_bytes(offset, byte_len)?;
        let ptr = slice.as_ptr();
        if !(ptr as usize).is_multiple_of(std::mem::align_of::<T>()) {
            return None;
        }
        // SAFETY: `ptr` is non-null, valid for `count * size_of::<T>()` immutable bytes
        // for the lifetime of `&self`, and explicitly verified aligned to `align_of::<T>()`.
        Some(unsafe { std::slice::from_raw_parts(ptr as *const T, count) })
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if let MmapBacking::Mapped { ptr, len, .. } = self.backing {
            if !ptr.is_null() && len > 0 {
                // SAFETY: `ptr` and `len` originated from a successful `libc::mmap`
                // call owned exclusively by this `MmapRegion`.
                unsafe {
                    libc::munmap(ptr as *mut libc::c_void, len);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mmap_region_bounds_overflow_and_alignment_guards() {
        let raw = vec![0u8; 128];
        let region = MmapRegion::from_bytes(&raw);

        // Overflow must return None instead of wrapping
        assert!(region.slice_bytes(usize::MAX, 4).is_none());
        assert!(region.slice_aligned::<f32>(0, usize::MAX).is_none());

        // Out-of-bounds must return None
        assert!(region.slice_bytes(120, 16).is_none());
        assert!(region.ref_aligned::<u64>(124).is_none());

        // Misaligned offset for f32 (align 4) must be rejected cleanly
        let base_addr = region.as_ptr() as usize;
        let misaligned_off = if base_addr.is_multiple_of(4) { 1 } else { 0 };
        assert!(region.slice_aligned::<f32>(misaligned_off, 4).is_none());
        assert!(region.ref_aligned::<u32>(misaligned_off).is_none());

        // Aligned offset succeeds
        let aligned_off = (4 - (base_addr % 4)) % 4;
        assert_eq!(
            region.slice_aligned::<f32>(aligned_off, 4).map(|s| s.len()),
            Some(4)
        );
    }

    #[test]
    fn test_mmap_region_owned_bytes_outlives_source_vec() {
        let region = {
            let tmp = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
            MmapRegion::from_bytes(&tmp)
        };
        assert_eq!(region.slice_bytes(0, 4), Some(&[1u8, 2, 3, 4][..]));
        assert_eq!(region.read_unaligned::<u32>(0), Some(u32::from_le_bytes([1, 2, 3, 4])));
    }
}
