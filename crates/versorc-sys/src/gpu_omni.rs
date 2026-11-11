use std::ffi::c_void;
use std::fs;

// ============================================================================
// OMNIENGINE NVIDIA GPU FFI ORCHESTRATOR (RUST DIRECT NVML/CUDA DRIVER FFI)
// Ultra-low latency, zero-wrapper FFI bindings for NVIDIA Dedicated GPU
// ============================================================================

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct NvmlUtilization {
    pub gpu: u32,
    pub memory: u32,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct NvmlMemory {
    pub total: u64,
    pub free: u64,
    pub used: u64,
}

pub type NvmlReturn = i32;
pub type NvmlDevice = *mut c_void;
pub const NVML_SUCCESS: NvmlReturn = 0;

pub type CUresult = i32;
pub type CUdevice = i32;
pub type CUcontext = *mut c_void;
pub type CUdeviceptr = u64;
pub const CUDA_SUCCESS: CUresult = 0;

// Cached NVML Function Pointers
type NvmlGetTempFn = unsafe extern "C" fn(NvmlDevice, u32, *mut u32) -> NvmlReturn;
type NvmlGetUtilFn = unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn;
type NvmlGetMemFn = unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn;

// CUDA Driver Compute Function Pointers
type CuCtxCreateFn = unsafe extern "C" fn(*mut CUcontext, u32, CUdevice) -> CUresult;
type CuMemAllocFn = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
type CuMemFreeFn = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
type CuMemcpyHtoDFn = unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
type CuMemGetInfoFn = unsafe extern "C" fn(*mut usize, *mut usize) -> CUresult;

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub type GpuOmniContext = GpuOmniOrchestrator;

pub struct GpuOmniOrchestrator {
    pub nvml_initialized: bool,
    pub cuda_initialized: bool,
    pub device_handle: NvmlDevice,
    pub cuda_device: CUdevice,
    pub cuda_context: CUcontext,
    pub cached_total_vram_mb: AtomicU64,
    pub hard_safety_temp_limit_c: u32,
    pub vram_safety_cap_pct: u32,
    pub last_gpu_active_tick: Option<Instant>, // Holdoff to avoid D3cold thrashing
    
    // Function table cache
    fn_get_temp: Option<NvmlGetTempFn>,
    fn_get_util: Option<NvmlGetUtilFn>,
    fn_get_mem: Option<NvmlGetMemFn>,
    fn_ctx_create: Option<CuCtxCreateFn>,
    fn_mem_alloc: Option<CuMemAllocFn>,
    fn_mem_free: Option<CuMemFreeFn>,
    fn_memcpy_htod: Option<CuMemcpyHtoDFn>,
    fn_memcpy_dtoh: Option<CuMemcpyDtoHFn>,
    fn_mem_get_info: Option<CuMemGetInfoFn>,
}

impl GpuOmniOrchestrator {
    pub fn new() -> Self {
        let mut orch = Self {
            nvml_initialized: false,
            cuda_initialized: false,
            device_handle: std::ptr::null_mut(),
            cuda_device: 0,
            cuda_context: std::ptr::null_mut(),
            cached_total_vram_mb: AtomicU64::new(0),
            hard_safety_temp_limit_c: 70,
            vram_safety_cap_pct: 85,
            last_gpu_active_tick: None,
            fn_get_temp: None,
            fn_get_util: None,
            fn_get_mem: None,
            fn_ctx_create: None,
            fn_mem_alloc: None,
            fn_mem_free: None,
            fn_memcpy_htod: None,
            fn_memcpy_dtoh: None,
            fn_mem_get_info: None,
        };

        if !orch.is_gpu_in_d3cold_sleep() {
            orch.init_nvml_ffi();
            orch.init_cuda_ffi();
        }

        orch
    }

    /// Records recent activity to keep GPU awake for 5s (Anti-D3cold Thrashing)
    pub fn notify_gpu_activity(&mut self) {
        self.last_gpu_active_tick = Some(Instant::now());
    }

    pub fn is_gpu_in_d3cold_sleep(&self) -> bool {
        // If GPU was utilized within last 5 seconds, keep awake
        if let Some(tick) = self.last_gpu_active_tick {
            if tick.elapsed().as_secs() < 5 {
                return false;
            }
        }

        if let Ok(entries) = fs::read_dir("/sys/bus/pci/devices") {
            for entry in entries.flatten() {
                let path = entry.path();
                let vendor_path = path.join("vendor");
                if let Ok(vendor) = fs::read_to_string(vendor_path) {
                    if vendor.trim().to_lowercase().contains("0x10de") {
                        let runtime_path = path.join("power/runtime_status");
                        if let Ok(status) = fs::read_to_string(runtime_path) {
                            if status.trim().to_lowercase().contains("suspended") {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }

    fn init_nvml_ffi(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            let lib = libc::dlopen(b"libnvidia-ml.so\0".as_ptr() as *const _, libc::RTLD_LAZY);
            if !lib.is_null() {
                let nvml_init: extern "C" fn() -> NvmlReturn = std::mem::transmute(libc::dlsym(lib, b"nvmlInit_v2\0".as_ptr() as *const _));
                let get_handle: extern "C" fn(u32, *mut NvmlDevice) -> NvmlReturn = std::mem::transmute(libc::dlsym(lib, b"nvmlDeviceGetHandleByIndex_v2\0".as_ptr() as *const _));

                if nvml_init() == NVML_SUCCESS {
                    let mut handle: NvmlDevice = std::ptr::null_mut();
                    if get_handle(0, &mut handle) == NVML_SUCCESS {
                        self.device_handle = handle;
                        self.fn_get_temp = Some(std::mem::transmute(libc::dlsym(lib, b"nvmlDeviceGetTemperature\0".as_ptr() as *const _)));
                        self.fn_get_util = Some(std::mem::transmute(libc::dlsym(lib, b"nvmlDeviceGetUtilizationRates\0".as_ptr() as *const _)));
                        self.fn_get_mem = Some(std::mem::transmute(libc::dlsym(lib, b"nvmlDeviceGetMemoryInfo\0".as_ptr() as *const _)));
                        
                        // Cache physical GPU real VRAM size
                        if let Some(get_mem) = self.fn_get_mem {
                            let mut mem_struct = NvmlMemory { total: 0, free: 0, used: 0 };
                            if get_mem(handle, &mut mem_struct) == NVML_SUCCESS {
                                self.cached_total_vram_mb.store(mem_struct.total / (1024 * 1024), Ordering::Relaxed);
                            }
                        }

                        self.nvml_initialized = true;
                    }
                }
            }
        }
    }

    fn init_cuda_ffi(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            let lib = libc::dlopen(b"libcuda.so.1\0".as_ptr() as *const _, libc::RTLD_LAZY);
            if !lib.is_null() {
                let cu_init: extern "C" fn(u32) -> CUresult = std::mem::transmute(libc::dlsym(lib, b"cuInit\0".as_ptr() as *const _));
                let cu_dev_get: extern "C" fn(*mut CUdevice, i32) -> CUresult = std::mem::transmute(libc::dlsym(lib, b"cuDeviceGet\0".as_ptr() as *const _));

                if cu_init(0) == CUDA_SUCCESS {
                    let mut dev: CUdevice = 0;
                    if cu_dev_get(&mut dev, 0) == CUDA_SUCCESS {
                        self.cuda_device = dev;
                        self.fn_ctx_create = Some(std::mem::transmute(libc::dlsym(lib, b"cuCtxCreate_v2\0".as_ptr() as *const _)));
                        self.fn_mem_alloc = Some(std::mem::transmute(libc::dlsym(lib, b"cuMemAlloc_v2\0".as_ptr() as *const _)));
                        self.fn_mem_free = Some(std::mem::transmute(libc::dlsym(lib, b"cuMemFree_v2\0".as_ptr() as *const _)));
                        self.fn_memcpy_htod = Some(std::mem::transmute(libc::dlsym(lib, b"cuMemcpyHtoD_v2\0".as_ptr() as *const _)));
                        self.fn_memcpy_dtoh = Some(std::mem::transmute(libc::dlsym(lib, b"cuMemcpyDtoH_v2\0".as_ptr() as *const _)));
                        self.fn_mem_get_info = Some(std::mem::transmute(libc::dlsym(lib, b"cuMemGetInfo_v2\0".as_ptr() as *const _)));
                        
                        if let Some(ctx_create) = self.fn_ctx_create {
                            let mut ctx: CUcontext = std::ptr::null_mut();
                            if ctx_create(&mut ctx, 0, dev) == CUDA_SUCCESS {
                                self.cuda_context = ctx;
                                self.cuda_initialized = true;
                            }
                        }

                        if self.cuda_initialized {
                            if let Some(mem_info_fn) = self.fn_mem_get_info {
                                let mut free_b = 0usize;
                                let mut total_b = 0usize;
                                if mem_info_fn(&mut free_b, &mut total_b) == CUDA_SUCCESS {
                                    self.cached_total_vram_mb.store((total_b / (1024 * 1024)) as u64, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn allocate_vram(&self, bytes: usize) -> Result<CUdeviceptr, &'static str> {
        if let Some(mem_alloc_fn) = self.fn_mem_alloc {
            let mut dptr: CUdeviceptr = 0;
            let res = unsafe { mem_alloc_fn(&mut dptr, bytes) };
            if res == CUDA_SUCCESS && dptr != 0 {
                return Ok(dptr);
            }
        }
        Err("Fallo en cuMemAlloc_v2: No se pudo asignar VRAM en dGPU")
    }

    pub fn free_vram(&self, dptr: CUdeviceptr) {
        if let Some(mem_free_fn) = self.fn_mem_free {
            if dptr != 0 {
                unsafe { mem_free_fn(dptr); }
            }
        }
    }

    /// # Safety
    /// Caller must ensure `src_host` points to a valid memory region of at least `bytes` bytes.
    pub unsafe fn copy_host_to_device(&self, dst_dptr: CUdeviceptr, src_host: *const c_void, bytes: usize) -> Result<(), &'static str> {
        if let Some(htod_fn) = self.fn_memcpy_htod {
            let res = htod_fn(dst_dptr, src_host, bytes);
            if res == CUDA_SUCCESS {
                return Ok(());
            }
        }
        Err("Failed in cuMemcpyHtoD_v2")
    }

    /// # Safety
    /// Caller must ensure `dst_host` points to a writable memory region of at least `bytes` bytes.
    pub unsafe fn copy_device_to_host(&self, dst_host: *mut c_void, src_dptr: CUdeviceptr, bytes: usize) -> Result<(), &'static str> {
        if let Some(dtoh_fn) = self.fn_memcpy_dtoh {
            let res = dtoh_fn(dst_host, src_dptr, bytes);
            if res == CUDA_SUCCESS {
                return Ok(());
            }
        }
        Err("Failed in cuMemcpyDtoH_v2")
    }

    pub fn query_telemetry(&self) -> (u32, u32, u64, u64, bool) {
        let cached_vram = self.cached_total_vram_mb.load(Ordering::Relaxed);
        if self.is_gpu_in_d3cold_sleep() {
            // Returns cached actual VRAM size instead of a fixed constant
            return (0, 0, 0, cached_vram, true);
        }

        let mut temp: u32 = 0;
        let mut util_pct: u32 = 0;
        let mut mem_used_mb: u64 = 0;
        let mut mem_total_mb: u64 = cached_vram;

        if self.nvml_initialized && !self.device_handle.is_null() {
            unsafe {
                if let Some(get_temp) = self.fn_get_temp {
                    let mut t: u32 = 0;
                    if get_temp(self.device_handle, 0, &mut t) == NVML_SUCCESS {
                        temp = t;
                    }
                }

                if let Some(get_util) = self.fn_get_util {
                    let mut util_struct = NvmlUtilization { gpu: 0, memory: 0 };
                    if get_util(self.device_handle, &mut util_struct) == NVML_SUCCESS {
                        util_pct = util_struct.gpu;
                    }
                }

                if let Some(get_mem) = self.fn_get_mem {
                    let mut mem_struct = NvmlMemory { total: 0, free: 0, used: 0 };
                    if get_mem(self.device_handle, &mut mem_struct) == NVML_SUCCESS {
                        mem_used_mb = mem_struct.used / (1024 * 1024);
                        mem_total_mb = mem_struct.total / (1024 * 1024);
                        self.cached_total_vram_mb.store(mem_total_mb, Ordering::Relaxed);
                    }
                }
            }
        }

        (temp, util_pct, mem_used_mb, mem_total_mb, false)
    }

    pub fn enforce_robust_safety_controls(&self) -> bool {
        let (temp, _util, mem_used, mem_total, is_sleeping) = self.query_telemetry();

        if is_sleeping {
            return true;
        }

        if temp >= self.hard_safety_temp_limit_c {
            eprintln!("[OMNIENGINE GPU] CONSERVATIVE ALERT: GPU Temp at {} C (Limit 70 C reached).", temp);
            return false;
        }

        let vram_used_pct = if mem_total > 0 { (mem_used * 100) / mem_total } else { 0 };
        if vram_used_pct as u32 >= self.vram_safety_cap_pct {
            eprintln!("[OMNIENGINE GPU] VRAM CAP EXCEEDED: {}% used (Limit 85%).", vram_used_pct);
        }

        true
    }
}
