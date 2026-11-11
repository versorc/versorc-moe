// ============================================================================
// VERSORC SYSTEMS: LOW-LEVEL SILICON TELEMETRY & HARDWARE CONTROLS
// ============================================================================

pub mod direct_io_streamer;
pub mod gguf_mmap_reader;
pub mod hardware_fan_curve;
pub mod heterogeneous_swiglu;
pub mod jagged_cluster_pool;
pub mod memory_hierarchy_profiler;
pub mod neuron_residence_table;
pub mod permissive_whitelist;
pub mod thermal_core_rotator;
pub mod thermal_governor;
pub mod vmm_elastic;

#[cfg(feature = "experimental_sys_prototypes")]
pub mod batch_aggregator;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod cpu_simd_topological;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod cuda_intrinsic_interceptor;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod cuda_jit_compiler;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod cuda_pingpong_streamer;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod exponential_diastole;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod gpu_omni;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod hybrid_dispatch_engine;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod hysteresis_router_2bit;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod instruction_gate;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod poincare_geometry;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod poincare_neuron_tree;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod posix_shm_channel;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod silicon_traffic_orchestrator;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod simd_quantizer;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod staccato_ipc_compression;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod topological_gemm;
#[cfg(feature = "experimental_sys_prototypes")]
pub mod vulkan_compute_bridge;

pub use thermal_governor::{
    AtomicThermalState, BackgroundThermalMonitor, ExecutionTarget, ThermalHardwareGovernor,
    ThermalTelemetry,
};
