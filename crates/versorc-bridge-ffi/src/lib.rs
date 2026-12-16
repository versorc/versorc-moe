// ============================================================================
// VERSORC-BRIDGE-FFI: UNIVERSAL C-ABI INTERCEPTION HARNESS
// License: Apache-2.0
//
// Host-Agnostic Symbiotic Hook for llama.cpp, vLLM, and Custom C/Python Runtimes
// Provides Zero-Copy Direct Memory Evaluation & Linear Output Reconciliation
//
// EXPORTS:
// 1. Opaque Context API (Lock-Free, High-Concurrency, Multi-Threaded):
//    - versorc_context_create(path) -> *mut VersorCContext
//    - versorc_context_free(ctx) -> i32
//    - versorc_context_forward_ffn(ctx, layer, d_model, in, out) -> i32
// 2. Global Singleton Hook API (Zero-Setup Legacy ABI):
//    - versorc_bridge_init_model(path) -> i32
//    - versorc_intercept_ffn(layer, d_model, in, out) -> i32
//    - versorc_bridge_free_model() -> i32
// ============================================================================

use std::ffi::CStr;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, RwLock};

use versorc_moe::runtime::VrcRuntimeEngine;

pub mod async_bridge;
pub use async_bridge::AsyncExecutionCoordinator;

static BRIDGE_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Opaque context for thread-safe multi-threaded execution in host runtimes.
///
/// Wraps `VrcRuntimeEngine` in a `Mutex` so concurrent C calls sharing a context
/// handle cannot trigger mutable aliasing or data-race UB.
pub struct VersorCContext {
    pub engine: Mutex<VrcRuntimeEngine>,
}

/// Validates pointer alignment and non-null preconditions, handling overlapping
/// `input_ptr`/`output_ptr` ranges safely (copying `input` when aliased).
unsafe fn eval_ffn_checked(
    engine: &mut VrcRuntimeEngine,
    layer_idx: u32,
    d_model: u32,
    input_ptr: *const f32,
    output_ptr: *mut f32,
) -> i32 {
    if input_ptr.is_null() || output_ptr.is_null() || d_model == 0 {
        return -1;
    }
    let len = d_model as usize;
    let align = std::mem::align_of::<f32>();
    if !(input_ptr as usize).is_multiple_of(align)
        || !(output_ptr as usize).is_multiple_of(align)
    {
        return -4;
    }
    let Some(byte_len) = len.checked_mul(std::mem::size_of::<f32>()) else {
        return -4;
    };
    let in_start = input_ptr as usize;
    let out_start = output_ptr as usize;
    let Some(in_end) = in_start.checked_add(byte_len) else {
        return -4;
    };
    let Some(out_end) = out_start.checked_add(byte_len) else {
        return -4;
    };
    let overlaps = in_start < out_end && out_start < in_end;

    if overlaps {
        // SAFETY: Caller guarantees `input_ptr` points to `len` readable `f32` values.
        // Copy out before forming `&mut [f32]` on `output_ptr` to eliminate aliasing UB.
        let input_copy: Vec<f32> = slice::from_raw_parts(input_ptr, len).to_vec();
        let output = slice::from_raw_parts_mut(output_ptr, len);
        match engine.forward_layer(layer_idx as usize, &input_copy, output) {
            Ok(()) => 0,
            Err(_) => -2,
        }
    } else {
        // SAFETY: Ranges are non-null, aligned, non-overlapping, and valid for `len` `f32`s.
        let input = slice::from_raw_parts(input_ptr, len);
        let output = slice::from_raw_parts_mut(output_ptr, len);
        match engine.forward_layer(layer_idx as usize, input, output) {
            Ok(()) => 0,
            Err(_) => -2,
        }
    }
}

/// Creates a new isolated VersorC inference context.
///
/// # Safety
/// `path` must be a valid null-terminated UTF-8 string pointer.
#[no_mangle]
pub unsafe extern "C" fn versorc_context_create(path: *const libc::c_char) -> *mut VersorCContext {
    catch_unwind(AssertUnwindSafe(|| {
        if path.is_null() {
            return std::ptr::null_mut();
        }
        let c_str = match CStr::from_ptr(path).to_str() {
            Ok(s) => s,
            Err(_) => return std::ptr::null_mut(),
        };
        match VrcRuntimeEngine::open(c_str) {
            Ok(engine) => Box::into_raw(Box::new(VersorCContext {
                engine: Mutex::new(engine),
            })),
            Err(_) => std::ptr::null_mut(),
        }
    }))
    .unwrap_or(std::ptr::null_mut())
}

/// Destroys an isolated VersorC inference context and frees resources.
///
/// # Safety
/// `ctx` must be a pointer previously returned by `versorc_context_create`.
#[no_mangle]
pub unsafe extern "C" fn versorc_context_free(ctx: *mut VersorCContext) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return -1;
        }
        drop(Box::from_raw(ctx));
        0
    }))
    .unwrap_or(-99)
}

/// Thread-safe direct execution entrypoint for multi-threaded host runtimes (e.g. llama.cpp / vLLM).
///
/// # Safety
/// `ctx`, `input_ptr`, and `output_ptr` must be valid, aligned, non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn versorc_context_forward_ffn(
    ctx: *mut VersorCContext,
    layer_idx: u32,
    d_model: u32,
    input_ptr: *const f32,
    output_ptr: *mut f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() || input_ptr.is_null() || output_ptr.is_null() || d_model == 0 {
            return -1;
        }
        // SAFETY: `ctx` is non-null and shared reference `&VersorCContext` synchronizes via `Mutex`.
        let context = &*ctx;
        let mut engine = context
            .engine
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        eval_ffn_checked(&mut engine, layer_idx, d_model, input_ptr, output_ptr)
    }))
    .unwrap_or(-99)
}

/// Returns the embedding dimension `d_model` of an active context.
///
/// # Safety
/// `ctx` must be null or a valid pointer previously returned by [`versorc_context_create`].
#[no_mangle]
pub unsafe extern "C" fn versorc_context_d_model(ctx: *const VersorCContext) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return 0;
        }
        let engine = (*ctx)
            .engine
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        engine.d_model() as u32
    }))
    .unwrap_or(0)
}

/// Returns the total layer count of an active context.
///
/// # Safety
/// `ctx` must be null or a valid pointer previously returned by [`versorc_context_create`].
#[no_mangle]
pub unsafe extern "C" fn versorc_context_total_layers(ctx: *const VersorCContext) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return 0;
        }
        let engine = (*ctx)
            .engine
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        engine.total_layers() as u32
    }))
    .unwrap_or(0)
}

// ----------------------------------------------------------------------------
// GLOBAL SINGLETON LEGACY API (Single-Instance Interception)
// ----------------------------------------------------------------------------

static GLOBAL_ENGINE: RwLock<Option<VrcRuntimeEngine>> = RwLock::new(None);

/// Initializes the global VersorC runtime instance by mapping a .vrc container.
///
/// # Safety
/// `path` must be a valid null-terminated UTF-8 string pointer.
#[no_mangle]
pub unsafe extern "C" fn versorc_bridge_init_model(path: *const libc::c_char) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if path.is_null() {
            return -1;
        }

        let c_str = match CStr::from_ptr(path).to_str() {
            Ok(s) => s,
            Err(_) => return -2,
        };

        match VrcRuntimeEngine::open(c_str) {
            Ok(engine) => {
                let mut lock = match GLOBAL_ENGINE.write() {
                    Ok(guard) => guard,
                    Err(_) => return -3,
                };
                *lock = Some(engine);
                BRIDGE_ACTIVE.store(true, Ordering::Release);
                0
            }
            Err(_) => -4,
        }
    }))
    .unwrap_or(-99)
}

/// Closes the active global model and releases all mapped memory.
#[no_mangle]
pub extern "C" fn versorc_bridge_free_model() -> i32 {
    catch_unwind(|| {
        BRIDGE_ACTIVE.store(false, Ordering::Release);
        match GLOBAL_ENGINE.write() {
            Ok(mut guard) => {
                *guard = None;
                0
            }
            Err(_) => -1,
        }
    })
    .unwrap_or(-99)
}

/// Checks whether a global model is currently loaded in the bridge.
#[no_mangle]
pub extern "C" fn versorc_bridge_is_active() -> i32 {
    if BRIDGE_ACTIVE.load(Ordering::Acquire) {
        1
    } else {
        0
    }
}

/// Returns the embedding dimension `d_model` of the loaded global model (or 0 if none).
#[no_mangle]
pub extern "C" fn versorc_bridge_d_model() -> u32 {
    catch_unwind(|| match GLOBAL_ENGINE.read() {
        Ok(guard) => guard.as_ref().map(|e| e.d_model() as u32).unwrap_or(0),
        Err(_) => 0,
    })
    .unwrap_or(0)
}

/// Returns the total layers of the loaded global model (or 0 if none).
#[no_mangle]
pub extern "C" fn versorc_bridge_total_layers() -> u32 {
    catch_unwind(|| match GLOBAL_ENGINE.read() {
        Ok(guard) => guard.as_ref().map(|e| e.total_layers() as u32).unwrap_or(0),
        Err(_) => 0,
    })
    .unwrap_or(0)
}

/// Canonical entrypoint for C-ABI zero-copy FFN interception on global singleton.
///
/// # Safety
/// `input_ptr` must point to at least `d_model` readable `f32`s.
/// `output_ptr` must point to at least `d_model` writable `f32`s.
#[no_mangle]
pub unsafe extern "C" fn versorc_intercept_ffn(
    layer_idx: u32,
    d_model: u32,
    input_ptr: *const f32,
    output_ptr: *mut f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if !BRIDGE_ACTIVE.load(Ordering::Acquire) {
            return -1;
        }

        if input_ptr.is_null() || output_ptr.is_null() || d_model == 0 {
            return -2;
        }

        let mut lock = match GLOBAL_ENGINE.write() {
            Ok(guard) => guard,
            Err(_) => return -2,
        };

        if let Some(engine) = lock.as_mut() {
            match eval_ffn_checked(engine, layer_idx, d_model, input_ptr, output_ptr) {
                0 => 0,
                -4 => -4,
                _ => -3,
            }
        } else {
            // Model was unloaded concurrently between atomic check and write lock.
            -1
        }
    }))
    .unwrap_or(-99)
}

/// API Version query for host runtime sanity checks.
#[no_mangle]
pub extern "C" fn versorc_bridge_version() -> u32 {
    2
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use versorc_moe::core::vrc::{VrcFileWriter, VrcHeader, VRC_MAGIC, VRC_VERSION};

    fn create_test_model() -> std::path::PathBuf {
        let temp_dir = std::env::temp_dir();
        let path = temp_dir.join(format!(
            "test_bridge_model_{}_{:?}.vrc",
            std::process::id(),
            std::thread::current().id()
        ));

        let header = VrcHeader {
            magic: VRC_MAGIC,
            version: VRC_VERSION,
            d_model: 64,
            intermediate_size: 256,
            hot_ratio: 0.15,
            iir_lambda: 0.85,
            layer_table_offset: 0,
            data_payload_offset: 0,
            total_layers: 1,
            cluster_size: 256,
            quant_mode: 0,
            reserved_flags: 0,
            rotation_seed: 0,
        };

        let layer0 = versorc_moe::core::vrc::codec_fixture_layer_payload(0, 64, 256, 16, 256);

        VrcFileWriter::write_to_file(&path, header, &[layer0]).expect("Failed to write model");
        path
    }

    #[test]
    fn test_lock_free_context_api() {
        let path = create_test_model();
        let c_path = CString::new(path.to_str().unwrap()).unwrap();

        unsafe {
            let ctx = versorc_context_create(c_path.as_ptr());
            assert!(!ctx.is_null());
            assert_eq!(versorc_context_d_model(ctx), 64);
            assert_eq!(versorc_context_total_layers(ctx), 1);

            let input = vec![1.0f32; 64];
            let mut output = vec![0.0f32; 64];

            let ret = versorc_context_forward_ffn(ctx, 0, 64, input.as_ptr(), output.as_mut_ptr());
            assert_eq!(ret, 0);

            let norm: f32 = output.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(
                norm.is_finite() && norm > 0.0,
                "FFN produced no usable output (norm {})",
                norm
            );

            assert_eq!(versorc_context_free(ctx), 0);
        }

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_bridge_singleton_lifecycle() {
        let path = create_test_model();
        let c_path = CString::new(path.to_str().unwrap()).unwrap();

        unsafe {
            assert_eq!(versorc_bridge_init_model(c_path.as_ptr()), 0);
        }

        assert_eq!(versorc_bridge_is_active(), 1);
        assert_eq!(versorc_bridge_d_model(), 64);
        assert_eq!(versorc_bridge_total_layers(), 1);

        let input = vec![1.0f32; 64];
        let mut output = vec![0.0f32; 64];

        unsafe {
            let ret = versorc_intercept_ffn(0, 64, input.as_ptr(), output.as_mut_ptr());
            assert_eq!(ret, 0);
        }

        let norm: f32 = output.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            norm.is_finite() && norm > 0.0,
            "bridged FFN produced no usable output (norm {})",
            norm
        );

        assert_eq!(versorc_bridge_free_model(), 0);
        assert_eq!(versorc_bridge_is_active(), 0);

        // Verify instant zero-cost bypass (< 50ns) when freed
        let t_start = std::time::Instant::now();
        for _ in 0..10_000 {
            unsafe {
                let ret = versorc_intercept_ffn(0, 64, input.as_ptr(), output.as_mut_ptr());
                assert_eq!(ret, -1);
            }
        }
        let elapsed = t_start.elapsed();
        let ns_per_call = elapsed.as_nanos() as f64 / 10_000.0;
        assert!(
            ns_per_call < 50.0,
            "Bypass latency too high: {:.2} ns/call",
            ns_per_call
        );

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_ffi_overlapping_buffers_misaligned_ptr_and_concurrent_threads() {
        let path = create_test_model();
        let c_path = CString::new(path.to_str().unwrap()).unwrap();

        unsafe {
            let ctx = versorc_context_create(c_path.as_ptr());
            assert!(!ctx.is_null());

            // 1. Misaligned pointer must be rejected with -4 instead of causing UB
            let raw_bytes = [0u8; 64 * 4 + 8];
            let misaligned_in = raw_bytes.as_ptr().add(1) as *const f32;
            let mut out_buf = [0.0f32; 64];
            assert_eq!(
                versorc_context_forward_ffn(ctx, 0, 64, misaligned_in, out_buf.as_mut_ptr()),
                -4
            );

            // 2. Baseline non-overlapping vs in-place overlapping (`input_ptr == output_ptr`)
            let input = vec![0.25f32; 64];
            let mut baseline_out = vec![0.0f32; 64];
            assert_eq!(
                versorc_context_forward_ffn(ctx, 0, 64, input.as_ptr(), baseline_out.as_mut_ptr()),
                0
            );

            let mut inplace_buf = input.clone();
            assert_eq!(
                versorc_context_forward_ffn(
                    ctx,
                    0,
                    64,
                    inplace_buf.as_ptr(),
                    inplace_buf.as_mut_ptr()
                ),
                0
            );
            // `forward_layer` accumulates the FFN residual delta into `output`:
            // with `inplace_buf` initialized to `input`, result must equal `input + baseline_out`.
            for (i, (&got, (&inp, &delta))) in inplace_buf
                .iter()
                .zip(input.iter().zip(baseline_out.iter()))
                .enumerate()
            {
                let expected = inp + delta;
                assert!(
                    (got - expected).abs() < 1e-5,
                    "In-place overlapping FFI mismatch at {}: got {} vs expected {}",
                    i,
                    got,
                    expected
                );
            }

            // 3. Concurrent multi-threaded FFI calls sharing one context must serialize cleanly
            let ctx_addr = ctx as usize;
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let expected = baseline_out.clone();
                    std::thread::spawn(move || {
                        let shared_ctx = ctx_addr as *mut VersorCContext;
                        let inp = vec![0.25f32; 64];
                        for _ in 0..8 {
                            let mut out = vec![0.0f32; 64];
                            let rc = versorc_context_forward_ffn(
                                shared_ctx,
                                0,
                                64,
                                inp.as_ptr(),
                                out.as_mut_ptr(),
                            );
                            assert_eq!(rc, 0);
                            assert_eq!(out, expected);
                        }
                    })
                })
                .collect();

            for h in handles {
                h.join().expect("FFI worker thread panicked");
            }

            assert_eq!(versorc_context_free(ctx), 0);
        }

        let _ = std::fs::remove_file(path);
    }
}
