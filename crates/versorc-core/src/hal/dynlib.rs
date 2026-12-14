// ============================================================================
// VERSORC-CORE: NULL-SAFE DYNAMIC LIBRARY LOADER (RAII dlopen / dlsym)
// License: Apache-2.0
//
// Centralizes POSIX dynamic symbol resolution so callers NEVER transmute a
// nullable `*mut c_void` from `libc::dlsym` directly into a non-null Rust
// function pointer (preventing instant UB and SIGSEGV on missing symbols).
// ============================================================================

use std::ffi::CStr;
use std::ptr::NonNull;

/// RAII wrapper over a dynamically loaded shared library handle (`dlopen`/`dlclose`).
pub struct DynLib {
    handle: NonNull<libc::c_void>,
}

// SAFETY: POSIX `dlopen` handles are opaque process-wide tokens safe to share
// across threads when queried read-only via `dlsym`.
unsafe impl Send for DynLib {}
unsafe impl Sync for DynLib {}

impl DynLib {
    /// Opens a shared library using `libc::dlopen`. Returns `None` if unavailable.
    #[cfg(unix)]
    pub fn open(lib_name: &CStr, flags: libc::c_int) -> Option<Self> {
        // SAFETY: `lib_name` is a valid NUL-terminated `CStr`.
        let raw = unsafe { libc::dlopen(lib_name.as_ptr(), flags) };
        NonNull::new(raw).map(|handle| Self { handle })
    }

    /// Resolves a symbol address from this library handle, returning `None` if null.
    #[cfg(unix)]
    pub fn symbol(&self, sym_name: &CStr) -> Option<NonNull<libc::c_void>> {
        // SAFETY: `self.handle` is a live handle returned by `dlopen`, and `sym_name` is NUL-terminated.
        let sym = unsafe { libc::dlsym(self.handle.as_ptr(), sym_name.as_ptr()) };
        NonNull::new(sym)
    }

    /// Resolves a symbol from a raw handle (including `libc::RTLD_DEFAULT`), returning `None` if null.
    ///
    /// # Safety
    /// `handle` must be either `libc::RTLD_DEFAULT` or a live handle previously returned by `libc::dlopen`.
    #[cfg(unix)]
    pub unsafe fn symbol_from_raw(
        handle: *mut libc::c_void,
        sym_name: &CStr,
    ) -> Option<NonNull<libc::c_void>> {
        let sym = libc::dlsym(handle, sym_name.as_ptr());
        NonNull::new(sym)
    }

    /// Returns the raw handle pointer without relinquishing ownership.
    #[inline]
    pub fn as_ptr(&self) -> *mut libc::c_void {
        self.handle.as_ptr()
    }

    /// Transfers ownership of the raw handle to the caller, suppressing automatic `dlclose`.
    #[inline]
    pub fn into_raw(self) -> *mut libc::c_void {
        let ptr = self.handle.as_ptr();
        std::mem::forget(self);
        ptr
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            // SAFETY: `self.handle` was created by `libc::dlopen` and owned exclusively by `self`.
            unsafe {
                let _ = libc::dlclose(self.handle.as_ptr());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dynlib_rejects_missing_library_and_missing_symbol() {
        #[cfg(unix)]
        {
            assert!(DynLib::open(c"libversorc_nonexistent_test_9999.so", libc::RTLD_LAZY).is_none());
            // SAFETY: `RTLD_DEFAULT` is a valid pseudo-handle for `dlsym`.
            let missing =
                unsafe { DynLib::symbol_from_raw(libc::RTLD_DEFAULT, c"versorc_no_such_sym_9999") };
            assert!(missing.is_none());
        }
    }
}
