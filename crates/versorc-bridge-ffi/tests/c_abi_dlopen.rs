//! Real C-ABI FFI + dynamic `dlopen`/`dlsym` + header conformance tests.
//!
//! Physical FFI verification: uses a real 64-byte aligned `.vrc` container written by
//! `VrcFileWriter::write_to_file` and exercises every exported `extern "C"` entrypoint.

use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use versorc_bridge_ffi::async_bridge::{
    versorc_async_coordinator_create, versorc_async_coordinator_free,
    versorc_async_signal_gpu_done, AsyncExecutionCoordinator,
};
use versorc_bridge_ffi::{
    versorc_bridge_d_model, versorc_bridge_free_model, versorc_bridge_init_model,
    versorc_bridge_is_active, versorc_bridge_total_layers, versorc_bridge_version,
    versorc_context_create, versorc_context_d_model, versorc_context_forward_ffn,
    versorc_context_free, versorc_context_total_layers, versorc_intercept_ffn,
};
use versorc_moe::core::vrc::{
    codec_fixture_layer_payload, VrcFileWriter, VrcHeader, VRC_MAGIC, VRC_VERSION,
};

static NEXT_FIXTURE_ID: AtomicU64 = AtomicU64::new(0);

struct TempVrcFixture {
    path: PathBuf,
}

impl TempVrcFixture {
    fn create(d_model: u32, intermediate_size: u32, total_layers: u32) -> Self {
        let id = NEXT_FIXTURE_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "versorc_ffi_dlopen_test_{}_{}.vrc",
            std::process::id(),
            id
        ));
        let header = VrcHeader {
            magic: VRC_MAGIC,
            version: VRC_VERSION,
            d_model,
            intermediate_size,
            hot_ratio: 0.25,
            iir_lambda: 0.85,
            layer_table_offset: 0,
            data_payload_offset: 0,
            total_layers,
            cluster_size: intermediate_size,
            quant_mode: 0,
            reserved_flags: 0,
            rotation_seed: 0,
        };
        let hot_count = (intermediate_size / 4).max(4);
        let layers: Vec<_> = (0..total_layers)
            .map(|l| {
                codec_fixture_layer_payload(
                    l as usize,
                    d_model as usize,
                    intermediate_size as usize,
                    hot_count as usize,
                    intermediate_size as usize,
                )
            })
            .collect();
        VrcFileWriter::write_to_file(&path, header, &layers)
            .expect("VrcFileWriter::write_to_file must succeed for FFI fixture");
        Self { path }
    }

    fn c_path(&self) -> CString {
        CString::new(self.path.to_string_lossy().as_bytes())
            .expect("temporary path must be valid UTF-8 without interior NUL")
    }
}

impl Drop for TempVrcFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[test]
fn test_c_header_syntax_strict() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let header_path = manifest_dir.join("../../tools/versorc_client.h");
    assert!(
        header_path.is_file(),
        "missing C-ABI header at {}",
        header_path.display()
    );

    let out = Command::new("cc")
        .args(["-fsyntax-only", "-Wall", "-Wextra", "-Werror", "-x", "c"])
        .arg(&header_path)
        .output()
        .expect("system C compiler `cc` must be available to validate versorc_client.h");

    assert!(
        out.status.success(),
        "cc strict syntax check failed for {}:\nstdout: {}\nstderr: {}",
        header_path.display(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn test_ffi_context_singleton_and_async_error_boundaries() {
    assert_eq!(versorc_bridge_version(), 2);

    unsafe {
        // Null/invalid pointer checks must fail safely without panicking or unwinding across FFI
        assert!(versorc_context_create(std::ptr::null()).is_null());
        assert_eq!(versorc_context_d_model(std::ptr::null()), 0);
        assert_eq!(versorc_context_total_layers(std::ptr::null()), 0);
        assert_eq!(versorc_context_free(std::ptr::null_mut()), -1);

        let missing = CString::new("/tmp/__versorc_does_not_exist_99999__.vrc").unwrap();
        assert!(versorc_context_create(missing.as_ptr()).is_null());

        assert!(versorc_async_coordinator_create(0, 100).is_null());
        assert_eq!(versorc_async_signal_gpu_done(std::ptr::null_mut()), -1);
        assert_eq!(versorc_async_coordinator_free(std::ptr::null_mut()), -1);

        let coord = versorc_async_coordinator_create(64, 512);
        assert!(!coord.is_null());
        assert_eq!(versorc_async_signal_gpu_done(coord), 0);
        assert_eq!(
            (*coord)
                .gpu_sync_flag
                .load(std::sync::atomic::Ordering::Acquire),
            AsyncExecutionCoordinator::STATE_DONE
        );
        assert_eq!(versorc_async_coordinator_free(coord), 0);
    }

    let fixture = TempVrcFixture::create(64, 256, 2);
    let c_path = fixture.c_path();
    let input = [0.75f32; 64];
    let mut out_ctx = [0.0f32; 64];

    unsafe {
        let ctx = versorc_context_create(c_path.as_ptr());
        assert!(!ctx.is_null(), "versorc_context_create returned null");
        assert_eq!(versorc_context_d_model(ctx), 64);
        assert_eq!(versorc_context_total_layers(ctx), 2);

        // Null buffer / zero d_model rejected with -1
        assert_eq!(
            versorc_context_forward_ffn(ctx, 0, 0, input.as_ptr(), out_ctx.as_mut_ptr()),
            -1
        );
        assert_eq!(
            versorc_context_forward_ffn(ctx, 0, 64, std::ptr::null(), out_ctx.as_mut_ptr()),
            -1
        );
        // Out-of-range layer index rejected with -2
        assert_eq!(
            versorc_context_forward_ffn(ctx, 99, 64, input.as_ptr(), out_ctx.as_mut_ptr()),
            -2
        );

        assert_eq!(
            versorc_context_forward_ffn(ctx, 1, 64, input.as_ptr(), out_ctx.as_mut_ptr()),
            0
        );
        let norm_ctx: f32 = out_ctx.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(norm_ctx.is_finite() && norm_ctx > 0.0, "norm={norm_ctx}");

        // Global singleton forwards identically on layer 1
        assert_eq!(versorc_bridge_init_model(c_path.as_ptr()), 0);
        assert_eq!(versorc_bridge_is_active(), 1);
        assert_eq!(versorc_bridge_d_model(), 64);
        assert_eq!(versorc_bridge_total_layers(), 2);

        let mut out_singleton = [0.0f32; 64];
        assert_eq!(
            versorc_intercept_ffn(1, 64, input.as_ptr(), out_singleton.as_mut_ptr()),
            0
        );
        assert_eq!(out_ctx, out_singleton);

        assert_eq!(versorc_bridge_free_model(), 0);
        assert_eq!(versorc_bridge_is_active(), 0);
        assert_eq!(versorc_context_free(ctx), 0);
    }
}

fn find_cdylib_path() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent().and_then(|p| p.parent()) {
            candidates.push(dir.join("libversorc_bridge_ffi.so"));
        }
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    candidates.push(manifest_dir.join("../../target/release/libversorc_bridge_ffi.so"));
    candidates.push(manifest_dir.join("../../target-moe/release/libversorc_bridge_ffi.so"));
    candidates.push(manifest_dir.join("../../target/debug/libversorc_bridge_ffi.so"));
    candidates.into_iter().find(|p| p.is_file())
}

#[test]
#[ignore = "requires cdylib: cargo build --release -p versorc-bridge-ffi"]
fn test_real_cdylib_dlopen_dlsym() {
    let so_path = find_cdylib_path().expect(
        "libversorc_bridge_ffi.so not built; run `cargo build --release -p versorc-bridge-ffi` first",
    );
    let c_so_path = CString::new(so_path.to_string_lossy().as_bytes()).unwrap();
    let fixture = TempVrcFixture::create(64, 256, 1);
    let c_vrc_path = fixture.c_path();

    unsafe {
        let handle = libc::dlopen(c_so_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        assert!(
            !handle.is_null(),
            "dlopen failed for {}: {:?}",
            so_path.display(),
            std::ffi::CStr::from_ptr(libc::dlerror())
        );

        let sym = |name: &str| -> *mut libc::c_void {
            let cname = CString::new(name).unwrap();
            let ptr = libc::dlsym(handle, cname.as_ptr());
            assert!(!ptr.is_null(), "dlsym failed for symbol `{name}`");
            ptr
        };

        let fn_version: extern "C" fn() -> u32 = std::mem::transmute(sym("versorc_bridge_version"));
        let fn_create: unsafe extern "C" fn(*const libc::c_char) -> *mut libc::c_void =
            std::mem::transmute(sym("versorc_context_create"));
        let fn_d_model: unsafe extern "C" fn(*const libc::c_void) -> u32 =
            std::mem::transmute(sym("versorc_context_d_model"));
        let fn_total_layers: unsafe extern "C" fn(*const libc::c_void) -> u32 =
            std::mem::transmute(sym("versorc_context_total_layers"));
        let fn_forward: unsafe extern "C" fn(
            *mut libc::c_void,
            u32,
            u32,
            *const f32,
            *mut f32,
        ) -> i32 = std::mem::transmute(sym("versorc_context_forward_ffn"));
        let fn_free: unsafe extern "C" fn(*mut libc::c_void) -> i32 =
            std::mem::transmute(sym("versorc_context_free"));

        assert_eq!(fn_version(), 2);
        let ctx = fn_create(c_vrc_path.as_ptr());
        assert!(!ctx.is_null(), "dlsym versorc_context_create returned null");
        assert_eq!(fn_d_model(ctx), 64);
        assert_eq!(fn_total_layers(ctx), 1);

        let input = [1.0f32; 64];
        let mut output = [0.0f32; 64];
        assert_eq!(
            fn_forward(ctx, 0, 64, input.as_ptr(), output.as_mut_ptr()),
            0
        );
        let norm: f32 = output.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(norm.is_finite() && norm > 0.0, "dlopen FFN norm={norm}");

        assert_eq!(fn_free(ctx), 0);
        assert_eq!(libc::dlclose(handle), 0);
    }
}
