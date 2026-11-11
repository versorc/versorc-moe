// ============================================================================
// VERSORC-CORE: HARDWARE ABSTRACTION LAYER (HAL)
// Hardware Agnostic Substrate: Multi-ISA SIMD, Cross-Platform VMM, Distributed Transport
// ============================================================================

pub mod simd;
pub mod transport;
pub mod vulkan;

pub use simd::{
    MaddnessKernelFn, SimdArchitecture, SimdKernelDispatcher,
    maddness_block_scalar,
};

#[cfg(target_arch = "x86_64")]
pub use simd::maddness_block_avx2;

#[cfg(target_arch = "aarch64")]
pub use simd::maddness_block_neon;

pub use transport::{LocalPosixShmTransport, ResidenceSyncTransport, TransportError, TransportKind};

pub use vulkan::{
    HOT_STRATUM_SPIRV, VulkanComputeConfig, VulkanDeviceCapabilities,
    VulkanDevicePreference, VulkanDeviceType, VulkanHotStratumPushConstants,
    VulkanMemoryHostImporter, VulkanSparsePushConstants,
    validate_host_pointer_alignment,
};
