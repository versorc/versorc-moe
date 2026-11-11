pub mod vmm_elastic;
pub mod direct_io;
pub mod provider;

pub use vmm_elastic::{VmmElasticArena, VmmError};
pub use direct_io::{DirectAlignedBuffer, DirectIoReader, DIRECT_IO_ALIGNMENT};
pub use provider::{
    VirtualMemoryProvider, MemoryAllocationAdvice, GenericAlignedProvider, default_vmm_provider,
};

#[cfg(target_os = "linux")]
pub use provider::LinuxVmmProvider;
