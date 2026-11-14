// ============================================================================
// VERSORC: REAL-TIME CUDA JIT COMPILER AND EXECUTOR (NVRTC + DRIVER API)
// Compiles C++/CUDA code to PTX on the fly and dispatches real kernels to dGPU
// ============================================================================

use std::ffi::{c_void, CString};

pub type NvrtcResult = i32;
pub type NvrtcProgram = *mut c_void;
pub const NVRTC_SUCCESS: NvrtcResult = 0;

pub type CUresult = i32;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub const CUDA_SUCCESS: CUresult = 0;

// NVRTC function types
type NvrtcCreateProgramFn = unsafe extern "C" fn(
    *mut NvrtcProgram,
    *const libc::c_char,
    *const libc::c_char,
    i32,
    *const *const libc::c_char,
    *const *const libc::c_char,
) -> NvrtcResult;

type NvrtcCompileProgramFn = unsafe extern "C" fn(
    NvrtcProgram,
    i32,
    *const *const libc::c_char,
) -> NvrtcResult;

type NvrtcGetPTXSizeFn = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult;
type NvrtcGetPTXFn = unsafe extern "C" fn(NvrtcProgram, *mut libc::c_char) -> NvrtcResult;
type NvrtcGetProgramLogSizeFn = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult;
type NvrtcGetProgramLogFn = unsafe extern "C" fn(NvrtcProgram, *mut libc::c_char) -> NvrtcResult;
type NvrtcDestroyProgramFn = unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult;

// CUDA Driver function types
type CuModuleLoadDataFn = unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult;
type CuModuleGetFunctionFn = unsafe extern "C" fn(*mut CUfunction, CUmodule, *const libc::c_char) -> CUresult;
type CuModuleUnloadFn = unsafe extern "C" fn(CUmodule) -> CUresult;
type CuLaunchKernelFn = unsafe extern "C" fn(
    CUfunction,
    u32, u32, u32, // GridDim (X, Y, Z)
    u32, u32, u32, // BlockDim (X, Y, Z)
    u32,           // SharedMemBytes
    *mut c_void,   // hStream
    *mut *mut c_void, // kernelParams
    *mut *mut c_void  // extra
) -> CUresult;
type CuCtxSynchronizeFn = unsafe extern "C" fn() -> CUresult;

pub struct CudaJitCompiler {
    pub nvrtc_available: bool,
    pub cuda_driver_available: bool,
    
    fn_create_prog: Option<NvrtcCreateProgramFn>,
    fn_compile_prog: Option<NvrtcCompileProgramFn>,
    fn_get_ptx_size: Option<NvrtcGetPTXSizeFn>,
    fn_get_ptx: Option<NvrtcGetPTXFn>,
    fn_get_log_size: Option<NvrtcGetProgramLogSizeFn>,
    fn_get_log: Option<NvrtcGetProgramLogFn>,
    fn_destroy_prog: Option<NvrtcDestroyProgramFn>,

    fn_module_load_data: Option<CuModuleLoadDataFn>,
    fn_module_get_fn: Option<CuModuleGetFunctionFn>,
    fn_module_unload: Option<CuModuleUnloadFn>,
    fn_launch_kernel: Option<CuLaunchKernelFn>,
    fn_ctx_synchronize: Option<CuCtxSynchronizeFn>,
}

impl CudaJitCompiler {
    pub fn new() -> Self {
        let mut compiler = Self {
            nvrtc_available: false,
            cuda_driver_available: false,
            fn_create_prog: None,
            fn_compile_prog: None,
            fn_get_ptx_size: None,
            fn_get_ptx: None,
            fn_get_log_size: None,
            fn_get_log: None,
            fn_destroy_prog: None,
            fn_module_load_data: None,
            fn_module_get_fn: None,
            fn_module_unload: None,
            fn_launch_kernel: None,
            fn_ctx_synchronize: None,
        };

        compiler.init_nvrtc_ffi();
        compiler.init_cuda_driver_ffi();
        compiler
    }

    fn init_nvrtc_ffi(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            let paths = [
                b"/opt/cuda/lib64/libnvrtc.so\0".as_ptr(),
                b"libnvrtc.so.12\0".as_ptr(),
                b"libnvrtc.so\0".as_ptr(),
            ];

            for path in paths {
                let lib = libc::dlopen(path as *const _, libc::RTLD_LAZY);
                if !lib.is_null() {
                    self.fn_create_prog = Some(std::mem::transmute(libc::dlsym(lib, b"nvrtcCreateProgram\0".as_ptr() as *const _)));
                    self.fn_compile_prog = Some(std::mem::transmute(libc::dlsym(lib, b"nvrtcCompileProgram\0".as_ptr() as *const _)));
                    self.fn_get_ptx_size = Some(std::mem::transmute(libc::dlsym(lib, b"nvrtcGetPTXSize\0".as_ptr() as *const _)));
                    self.fn_get_ptx = Some(std::mem::transmute(libc::dlsym(lib, b"nvrtcGetPTX\0".as_ptr() as *const _)));
                    self.fn_get_log_size = Some(std::mem::transmute(libc::dlsym(lib, b"nvrtcGetProgramLogSize\0".as_ptr() as *const _)));
                    self.fn_get_log = Some(std::mem::transmute(libc::dlsym(lib, b"nvrtcGetProgramLog\0".as_ptr() as *const _)));
                    self.fn_destroy_prog = Some(std::mem::transmute(libc::dlsym(lib, b"nvrtcDestroyProgram\0".as_ptr() as *const _)));

                    if self.fn_create_prog.is_some() && self.fn_compile_prog.is_some() {
                        self.nvrtc_available = true;
                        break;
                    }
                }
            }
        }
    }

    fn init_cuda_driver_ffi(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            let lib = libc::dlopen(b"libcuda.so.1\0".as_ptr() as *const _, libc::RTLD_LAZY);
            if !lib.is_null() {
                self.fn_module_load_data = Some(std::mem::transmute(libc::dlsym(lib, b"cuModuleLoadData\0".as_ptr() as *const _)));
                self.fn_module_get_fn = Some(std::mem::transmute(libc::dlsym(lib, b"cuModuleGetFunction\0".as_ptr() as *const _)));
                self.fn_module_unload = Some(std::mem::transmute(libc::dlsym(lib, b"cuModuleUnload\0".as_ptr() as *const _)));
                self.fn_launch_kernel = Some(std::mem::transmute(libc::dlsym(lib, b"cuLaunchKernel\0".as_ptr() as *const _)));
                self.fn_ctx_synchronize = Some(std::mem::transmute(libc::dlsym(lib, b"cuCtxSynchronize\0".as_ptr() as *const _)));

                if self.fn_module_load_data.is_some() && self.fn_launch_kernel.is_some() {
                    self.cuda_driver_available = true;
                }
            }
        }
    }

    /// Compiles a C++ CUDA string to PTX intermediate code in host RAM with log capture
    pub fn compile_cuda_to_ptx(&self, source_code: &str, program_name: &str) -> Result<String, String> {
        if !self.nvrtc_available {
            return Err("NVRTC is not available on this system".to_string());
        }

        let c_src = CString::new(source_code).map_err(|e| e.to_string())?;
        let c_name = CString::new(program_name).map_err(|e| e.to_string())?;

        unsafe {
            let create_fn = self.fn_create_prog.unwrap();
            let compile_fn = self.fn_compile_prog.unwrap();
            let get_ptx_size_fn = self.fn_get_ptx_size.unwrap();
            let get_ptx_fn = self.fn_get_ptx.unwrap();
            let get_log_size_fn = self.fn_get_log_size.unwrap();
            let get_log_fn = self.fn_get_log.unwrap();
            let destroy_fn = self.fn_destroy_prog.unwrap();

            let mut prog: NvrtcProgram = std::ptr::null_mut();
            let create_res = create_fn(&mut prog, c_src.as_ptr(), c_name.as_ptr(), 0, std::ptr::null(), std::ptr::null());
            if create_res != NVRTC_SUCCESS {
                return Err(format!("nvrtcCreateProgram failed (Error: {})", create_res));
            }

            // Architecture options for NVIDIA Ada Lovelace (RTX 4050 = sm_89)
            let opt_arch = CString::new("--gpu-architecture=compute_89").unwrap();
            let opts = [opt_arch.as_ptr()];

            let compile_res = compile_fn(prog, 1, opts.as_ptr());
            if compile_res != NVRTC_SUCCESS {
                // Fallback to compute_75
                let opt_fallback = CString::new("--gpu-architecture=compute_75").unwrap();
                let opts_fb = [opt_fallback.as_ptr()];
                let retry_res = compile_fn(prog, 1, opts_fb.as_ptr());
                if retry_res != NVRTC_SUCCESS {
                    let mut log_size = 0usize;
                    get_log_size_fn(prog, &mut log_size);
                    let mut log_buf = vec![0u8; log_size];
                    get_log_fn(prog, log_buf.as_mut_ptr() as *mut libc::c_char);
                    let log_str = String::from_utf8_lossy(&log_buf).to_string();

                    destroy_fn(&mut prog);
                    return Err(format!("NVRTC compilation failed: {}", log_str));
                }
            }

            let mut ptx_size = 0usize;
            get_ptx_size_fn(prog, &mut ptx_size);

            let mut ptx_buffer: Vec<u8> = vec![0u8; ptx_size];
            get_ptx_fn(prog, ptx_buffer.as_mut_ptr() as *mut libc::c_char);

            destroy_fn(&mut prog);

            let ptx_str = CString::from_vec_with_nul(ptx_buffer)
                .map_err(|e| e.to_string())?
                .into_string()
                .map_err(|e| e.to_string())?;

            Ok(ptx_str)
        }
    }

    /// Loads PTX code into CUDA context and launches kernel on physical hardware
    pub unsafe fn launch_ptx_kernel(
        &self,
        ptx_code: &str,
        kernel_name: &str,
        grid_dim: (u32, u32, u32),
        block_dim: (u32, u32, u32),
        shared_mem_bytes: u32,
        kernel_args: &mut [*mut c_void],
    ) -> Result<(), String> {
        if !self.cuda_driver_available {
            return Err("CUDA Driver API no disponible".to_string());
        }

        let c_ptx = CString::new(ptx_code).map_err(|e| e.to_string())?;
        let c_kname = CString::new(kernel_name).map_err(|e| e.to_string())?;

        let load_data_fn = self.fn_module_load_data.unwrap();
        let get_fn = self.fn_module_get_fn.unwrap();
        let unload_fn = self.fn_module_unload.unwrap();
        let launch_fn = self.fn_launch_kernel.unwrap();

        let mut module: CUmodule = std::ptr::null_mut();
        let res_load = load_data_fn(&mut module, c_ptx.as_ptr() as *const c_void);
        if res_load != CUDA_SUCCESS || module.is_null() {
            return Err(format!("cuModuleLoadData failed with error code {}", res_load));
        }

        let mut function: CUfunction = std::ptr::null_mut();
        let res_get = get_fn(&mut function, module, c_kname.as_ptr());
        if res_get != CUDA_SUCCESS || function.is_null() {
            unload_fn(module);
            return Err(format!("cuModuleGetFunction ('{}') failed with error code {}", kernel_name, res_get));
        }

        let res_launch = launch_fn(
            function,
            grid_dim.0, grid_dim.1, grid_dim.2,
            block_dim.0, block_dim.1, block_dim.2,
            shared_mem_bytes,
            std::ptr::null_mut(),
            kernel_args.as_mut_ptr(),
            std::ptr::null_mut(),
        );

        if let Some(sync_fn) = self.fn_ctx_synchronize {
            let _ = sync_fn();
        }

        unload_fn(module);

        if res_launch != CUDA_SUCCESS {
            return Err(format!("cuLaunchKernel failed with error code {}", res_launch));
        }

        Ok(())
    }
}
