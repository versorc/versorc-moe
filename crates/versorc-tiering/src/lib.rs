//! VersorC Tiering: Multi-tier cache/VRAM/DRAM/zram/NVMe/P2P expert & neuron lifecycle engine
//! with Universal Tick synchronization.

pub mod arena;
pub mod budget_policy;
pub mod cache_topo;
pub mod compiler_router;
pub mod cooling;
pub mod id;
pub mod igpu_cold_moe;
pub mod quota;
pub mod slot_pool;
pub mod store;
pub mod thread_gov;
pub mod tick;
pub mod tri_attractor;
pub mod vram_ash;
pub mod vram_dense_layer;
pub mod vram_full_model;
pub mod vram_fused_moe;
pub mod vram_kv_cache;
pub mod vulkan_dense;

pub use igpu_cold_moe::{IgpuUmaColdMoeConfig, IgpuUmaColdMoePipeline};
pub use vram_full_model::{
    FullModelGpuConfig, KvCacheMode, LayerDenseOffsets, VramFullModelPipeline,
    SLOT_OFFLOAD_SENTINEL,
};
pub use vram_fused_moe::VramFusedMoePipeline;

pub use arena::{
    alloc_cache_aligned_f32, alloc_page_aligned_f32, CacheLineBuffer, PageAlignedBuffer,
    ThpDramArena,
};
pub use budget_policy::{ProportionalBudgetPolicy, StrataCapacityBudget};
pub use cache_topo::CpuCacheTopology;
pub use compiler_router::{
    CalibratedUnitCost, ComputeUnit, DynamicTickHorizon, IntelligentTopologyCompiler,
    LayerRoutePlan,
};
pub use cooling::{
    probe_host_memory_telemetry, DeviceTierBudgets, ElasticConsolidationPlan,
    ElasticTierConsolidationEngine, HardwareStrataBandwidths, HostMemoryTelemetry, MemoryTier,
    ThermalCoolingGovernor, TierTransition,
};
pub use id::{
    BlockDescriptor, BlockId, BlockKind, DopExpertTagTable, ProcessingAttractor,
    VerifiedExpertPulseHeader, WeightDigest, MAX_WIRE_D_MODEL, MOE_WIRE_MAGIC,
};
pub use quota::{CommunityQuota, QuotaLease};
pub use slot_pool::{L1ResidentExpertScratch, SlotScratchpadPool};
#[cfg(target_os = "linux")]
pub use store::IoUringNvmeDirectReader;
pub use store::{
    GgufDirectBackingReader, InMemoryBackingReader, NvmeBackingReader, NvmeExtent,
    PhysicalLocation, PhysicalTierStore, StrataTelemetry,
};
pub use thread_gov::{
    active_thermal_pace_check, build_non_starving_compute_pool, init_hardware_safety_global_pool,
    probe_host_cpu_temperature_celsius,
};
pub use tick::{
    BackendId, DispatchTicket, InMemoryStageSink, TierBackend, TierError, UniversalStageSink,
    UniversalTickCoordinator, UniversalTickMetrics,
};
pub use tri_attractor::{
    clifford3_dyadic_block_size, cpu_avx2_gemv_accumulate, scale_slice_simd,
    DyadicFwhtPushConstants, HeterogeneousMoECoordinator, RoutedOperatorTask,
    TriAttractorLayerVault, TriAttractorPushConstants, UniversalAttractorEngine,
    VulkanTriAttractorPipeline, CLIFFORD3_GEMV_SPV, DYADIC_FWHT_SPV, TRI_ATTRACTOR_GEMV_SPV,
};
pub use vram_ash::{
    probe_discrete_gpu_vram, probe_uma_zero_copy_capabilities, probe_vulkan_topology,
    verify_cpu_igpu_gemv_numerical_parity, DiscreteGpuBudget, DualGpuVulkanContext,
    GpuDeviceContext, GpuMemoryArchitecture, IntegratedGpuBudget, UmaExternalHostArena,
    UmaMemoryCapabilities, VramDenseBackboneArena, VramHotExpertArena, VulkanHardwareTopology,
};
pub use vram_dense_layer::{VecAddPushConstants, VramDenseTransformerLayer, DENSE_LAYER_VEC_CAP};
pub use vram_kv_cache::{
    AttentionSdpaPushConstants, KvCacheStorePushConstants, VramKvCacheAttentionPipeline,
    ATTN_SCRATCH_BYTES,
};
pub use vulkan_dense::{
    RmsNormPushConstants, RopePushConstants, SiluMulPushConstants, VulkanDensePrimitivesPipeline,
    DENSE_SCRATCH_BYTES,
};
