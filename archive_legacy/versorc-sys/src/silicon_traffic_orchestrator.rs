// ============================================================================
// VERSORC: SILICON TRAFFIC ORCHESTRATOR (DATA-ORIENTED DISPATCHER)
// Ecosistema Unificado Orientado a Datos e Instrucciones (DOD / Heterogeneous Compute)
// Dynamic Coalescing by Type, Tier, and Thermal/Power State (AMD CPU <-> NVIDIA dGPU)
// ============================================================================

use std::ffi::c_void;
use crate::batch_aggregator::PinnedDmaBuffer;
use crate::cpu_simd_topological::{CpuTopologicalEngine, CPU_LUT_AUDIO_LOG_DB, CPU_LUT_UTF8_BYTE_LENGTH};
use crate::cuda_jit_compiler::CudaJitCompiler;
use crate::gpu_omni::GpuOmniOrchestrator;
use crate::hybrid_dispatch_engine::{DispatchTier, FastPathGelu, HybridDispatcher, LerpSineTable, NativeFpuPath};

pub const MAX_COMMAND_QUEUE: usize = 256;

#[repr(u8)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum TargetHardware {
    Auto = 0,     // Real-time dynamic thermal/load arbitration
    CpuSimd = 1,  // Force AMD Ryzen CPU cores (AVX2 / VPSHUFB)
    GpuVram = 2,  // Force NVIDIA RTX 4050 dGPU
}

#[repr(C, align(64))]
#[derive(Debug, Copy, Clone)]
pub struct ComputeTask {
    pub task_id: u32,
    pub op_id: u32,                   // Operation ID (1..30)
    pub hardware_target: TargetHardware,
    pub tier: DispatchTier,
    pub element_count: usize,
    pub src_ptr: *const u8,
    pub dst_ptr: *mut u8,
}

impl Default for ComputeTask {
    fn default() -> Self {
        Self {
            task_id: 0,
            op_id: 0,
            hardware_target: TargetHardware::Auto,
            tier: DispatchTier::Tier0InRegisterSimd4Bit,
            element_count: 0,
            src_ptr: std::ptr::null(),
            dst_ptr: std::ptr::null_mut(),
        }
    }
}

pub struct SiliconTrafficOrchestrator {
    pub tasks: [ComputeTask; MAX_COMMAND_QUEUE],
    pub task_count: usize,
    pub gpu_orchestrator: GpuOmniOrchestrator,
    pub cuda_compiler: CudaJitCompiler,
    pub cached_gelu_ptx: Option<String>,
    pub sine_table: LerpSineTable,
    pub pinned_dma: Option<PinnedDmaBuffer>,
}

impl SiliconTrafficOrchestrator {
    pub fn new() -> Self {
        let pinned_dma = PinnedDmaBuffer::allocate(2 * 1024 * 1024).ok();
        let cuda_compiler = CudaJitCompiler::new();
        
        let mut cached_gelu_ptx = None;
        if cuda_compiler.nvrtc_available {
            let kernel_src = r#"
            extern "C" __global__
            void topological_compute_kernel(const float* __restrict__ input, float* __restrict__ output, int n) {
                int tid = blockDim.x * blockIdx.x + threadIdx.x;
                if (tid < n) {
                    float x = input[tid];
                    output[tid] = 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
                }
            }
            "#;
            cached_gelu_ptx = cuda_compiler.compile_cuda_to_ptx(kernel_src, "topological_kernel.cu").ok();
        }

        Self {
            tasks: [ComputeTask::default(); MAX_COMMAND_QUEUE],
            task_count: 0,
            gpu_orchestrator: GpuOmniOrchestrator::new(),
            cuda_compiler,
            cached_gelu_ptx,
            sine_table: LerpSineTable::new(),
            pinned_dma,
        }
    }

    /// Enqueues a task automatically determining optimal Tier
    pub fn submit_task(
        &mut self,
        task_id: u32,
        op_id: u32,
        element_count: usize,
        src: *const u8,
        dst: *mut u8,
        target_override: Option<TargetHardware>,
    ) -> bool {
        if self.task_count >= MAX_COMMAND_QUEUE || src.is_null() || dst.is_null() {
            return false;
        }

        let tier = HybridDispatcher::resolve_tier_for_op(op_id);
        let hardware = target_override.unwrap_or(TargetHardware::Auto);

        self.tasks[self.task_count] = ComputeTask {
            task_id,
            op_id,
            hardware_target: hardware,
            tier,
            element_count,
            src_ptr: src,
            dst_ptr: dst,
        };

        self.task_count += 1;
        true
    }

    /// Silicon Arbiter: Decides processor based on real-time telemetry
    pub fn arbitrate_hardware(&self, task: &ComputeTask, cpu_temp_c: f64) -> TargetHardware {
        match task.hardware_target {
            TargetHardware::CpuSimd => TargetHardware::CpuSimd,
            TargetHardware::GpuVram => TargetHardware::GpuVram,
            TargetHardware::Auto => {
                let is_gpu_d3cold = self.gpu_orchestrator.is_gpu_in_d3cold_sleep();

                // Rule 1: If packet is small (< 64 KB) and GPU is sleeping in D3cold,
                // resolve on CPU AVX2 to avoid wasting power waking PCIe.
                if is_gpu_d3cold && task.element_count < 65536 {
                    return TargetHardware::CpuSimd;
                }

                // Rule 2: If CPU is in hot thermal zone (> 68C Diastole),
                // offload heavy compute towards dGPU VRAM.
                if cpu_temp_c >= 68.0 && !is_gpu_d3cold {
                    return TargetHardware::GpuVram;
                }

                // Regla 3: Tier 0 (4-bit bytes) se resuelve siempre en CPU AVX2 (VPSHUFB)
                if task.tier == DispatchTier::Tier0InRegisterSimd4Bit {
                    return TargetHardware::CpuSimd;
                }

                // Default balanceado
                TargetHardware::CpuSimd
            }
        }
    }

    /// Ejecuta y despacha el lote completo de instrucciones coalescidas
    pub fn process_batch(&mut self, cpu_temp_c: f64) -> usize {
        let mut executed = 0;

        for i in 0..self.task_count {
            let task = &self.tasks[i];
            let hw = self.arbitrate_hardware(task, cpu_temp_c);

            match hw {
                TargetHardware::CpuSimd | TargetHardware::Auto => {
                    self.execute_on_cpu_simd(task);
                }
                TargetHardware::GpuVram => {
                    self.execute_on_gpu_vram(task);
                }
            }
            executed += 1;
        }

        self.task_count = 0; // Reset queue
        executed
    }

    fn execute_on_cpu_simd(&self, task: &ComputeTask) {
        unsafe {
            match task.tier {
                DispatchTier::Tier0InRegisterSimd4Bit => {
                    // Process in 32-byte chunks using AVX2 VPSHUFB
                    let chunks = task.element_count / 32;
                    for c in 0..chunks {
                        let in_chunk = &*(task.src_ptr.add(c * 32) as *const [u8; 32]);
                        let out_chunk = &mut *(task.dst_ptr.add(c * 32) as *mut [u8; 32]);
                        
                        let lut = if task.op_id == 1 {
                            &CPU_LUT_AUDIO_LOG_DB
                        } else {
                            &CPU_LUT_UTF8_BYTE_LENGTH
                        };

                        #[cfg(target_arch = "x86_64")]
                        if is_x86_feature_detected!("avx2") {
                            CpuTopologicalEngine::execute_vpshufb_32bytes(in_chunk, lut, out_chunk);
                            continue;
                        }
                        CpuTopologicalEngine::execute_portable_fallback(in_chunk, lut, out_chunk);
                    }
                }
                DispatchTier::Tier1FastL1Lut6Bit => {
                    // Fast-Path GeLU L1
                    let float_in = task.src_ptr as *const f32;
                    let float_out = task.dst_ptr as *mut f32;
                    for j in 0..task.element_count {
                        *float_out.add(j) = FastPathGelu::evaluate_6bit(*float_in.add(j));
                    }
                }
                DispatchTier::Tier2LerpLutHybrid => {
                    // Lerp-LUT Seno / RoPE
                    let float_in = task.src_ptr as *const f32;
                    let float_out = task.dst_ptr as *mut f32;
                    for j in 0..task.element_count {
                        *float_out.add(j) = self.sine_table.evaluate_lerp(*float_in.add(j));
                    }
                }
                DispatchTier::Tier3NativeFpuBypass => {
                    // FPU Bypass (Fast Inv Sqrt / Discriminante)
                    let float_in = task.src_ptr as *const f32;
                    let float_out = task.dst_ptr as *mut f32;
                    for j in 0..task.element_count {
                        *float_out.add(j) = NativeFpuPath::fast_inv_sqrt(*float_in.add(j));
                    }
                }
            }
        }
    }

    fn execute_on_gpu_vram(&self, task: &ComputeTask) {
        // Physical computation in GPU VRAM with JIT kernel launched on silicon
        if let Some(ref ptx) = self.cached_gelu_ptx {
            unsafe {
                let bytes = task.element_count * std::mem::size_of::<f32>();
                
                // 1. Allocate GPU VRAM for Input and Output
                if let (Ok(d_in), Ok(d_out)) = (
                    self.gpu_orchestrator.allocate_vram(bytes),
                    self.gpu_orchestrator.allocate_vram(bytes),
                ) {
                    // 2. Transfer host input to GPU VRAM
                    if self.gpu_orchestrator.copy_host_to_device(d_in, task.src_ptr as *const _, bytes).is_ok() {
                        let n = task.element_count as i32;
                        let mut arg_in = d_in;
                        let mut arg_out = d_out;
                        let mut arg_n = n;

                        let mut kernel_args: [*mut c_void; 3] = [
                            &mut arg_in as *mut _ as *mut c_void,
                            &mut arg_out as *mut _ as *mut c_void,
                            &mut arg_n as *mut _ as *mut c_void,
                        ];

                        let block_size = 256u32;
                        let grid_size = ((task.element_count as u32) + block_size - 1) / block_size;

                        // 3. Launch compute kernel on hardware
                        let launch_res = self.cuda_compiler.launch_ptx_kernel(
                            ptx,
                            "topological_compute_kernel",
                            (grid_size.max(1), 1, 1),
                            (block_size, 1, 1),
                            0,
                            &mut kernel_args,
                        );

                        if launch_res.is_ok() {
                            // 4. Copy computed results from GPU to Host RAM
                            let _ = self.gpu_orchestrator.copy_device_to_host(task.dst_ptr as *mut _, d_out, bytes);
                        } else {
                            // Fallback to CPU if kernel launch fails
                            self.execute_on_cpu_simd(task);
                        }
                    }

                    // 5. Free GPU VRAM
                    self.gpu_orchestrator.free_vram(d_in);
                    self.gpu_orchestrator.free_vram(d_out);
                    return;
                }
            }
        }

        // Fallback a CPU SIMD si no hay GPU disponible
        self.execute_on_cpu_simd(task);
    }
}
