pub mod direct_io;
pub mod mmap_region;
pub mod provider;
pub mod vmm_elastic;

pub use direct_io::{DirectAlignedBuffer, DirectIoReader, DIRECT_IO_ALIGNMENT};
pub use mmap_region::MmapRegion;
pub use provider::{
    default_vmm_provider, GenericAlignedProvider, MemoryAllocationAdvice, VirtualMemoryProvider,
};
pub use vmm_elastic::{VmmElasticArena, VmmError};

#[cfg(target_os = "linux")]
pub use provider::LinuxVmmProvider;
