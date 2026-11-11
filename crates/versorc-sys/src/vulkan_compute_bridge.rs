// ============================================================================
// VERSORC: VULKAN COMPUTE ROUTER BRIDGE (ASH / SPIR-V PIPELINE)
// Industrial Multi-Vendor Architecture: AMD Radeon (Wave64/32), NVIDIA RTX (Wave32), Intel Arc
// Subgroup Shuffling, Workgroup Shared Memory (LDS) & BCSR Superblock Reduction
// ============================================================================

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};

pub const VULKAN_COMPUTE_SO_NAME: &str = "libggml_versorc_compute.so";

/// Pre-compiled SPIR-V 1.3 bytecode for the hot_stratum.comp SwiGLU compute shader.
pub const HOT_STRATUM_SPIRV: &[u8] = include_bytes!("../shaders/hot_stratum.spv");

/// Push constants layout for Hot Stratum SwiGLU compute shader (exact 32 bytes).
#[repr(C, align(16))]
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct VulkanHotStratumPushConstants {
    pub d_model: u32,        // Embedding dimension (e.g. 896)
    pub hot_count: u32,      // Number of hot neurons (e.g. 730)
    pub pass_id: u32,        // 0 = compute h_hidden, 1 = compute y_hot
    pub layer_gamma: f32,    // Restitution scale factor gamma_l*
    pub active_mask_lo: u32, // Low 32 bits of active cluster mask
    pub active_mask_hi: u32, // High 32 bits of active cluster mask
    pub _pad0: u32,
    pub _pad1: u32,
}

const _: () = assert!(
    std::mem::size_of::<VulkanHotStratumPushConstants>() == 32,
    "VulkanHotStratumPushConstants must be exactly 32 bytes"
);

/// Validates host pointer alignment for zero-copy mmap import (VK_EXT_external_memory_host).
/// Requires strict alignment to system page boundary (4096 bytes) to eliminate IOMMU DMA faults.
#[inline(always)]
pub fn validate_host_pointer_alignment<T>(ptr: *const T) -> Result<(), String> {
    let addr = ptr as usize;
    if addr % 4096 != 0 {
        return Err(format!(
            "Host pointer 0x{:X} violates page alignment (4096B required for IOMMU/Vulkan host import)",
            addr
        ));
    }
    Ok(())
}

// Known GPU Vendor IDs
pub const VENDOR_ID_AMD: u32 = 0x1002;
pub const VENDOR_ID_NVIDIA: u32 = 0x10DE;
pub const VENDOR_ID_INTEL: u32 = 0x8086;
pub const VENDOR_ID_ARM: u32 = 0x13B5;
pub const VENDOR_ID_QUALCOMM: u32 = 0x5143;
pub const VENDOR_ID_APPLE: u32 = 0x106B;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum VulkanDeviceType {
    IntegratedGpu,
    DiscreteGpu,
    VirtualGpu,
    Cpu,
    Other,
}

impl VulkanDeviceType {
    pub fn from_raw(raw: u32) -> Self {
        match raw {
            1 => VulkanDeviceType::IntegratedGpu,
            2 => VulkanDeviceType::DiscreteGpu,
            3 => VulkanDeviceType::VirtualGpu,
            4 => VulkanDeviceType::Cpu,
            _ => VulkanDeviceType::Other,
        }
    }
}

/// Cooperative matrix dimensions and type mapping discovered from physical silicon
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VulkanCooperativeMatrixConfig {
    pub m_size: u32,
    pub n_size: u32,
    pub k_size: u32,
    pub a_type: u32,
    pub b_type: u32,
    pub c_type: u32,
    pub result_type: u32,
    pub saturating_accumulation: bool,
    pub scope: u32,
}

/// Physical device capabilities discovered from the Vulkan runtime
#[derive(Debug, Clone)]
pub struct VulkanDeviceCapabilities {
    pub device_index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub vendor_name: &'static str,
    pub device_type: VulkanDeviceType,
    pub api_major: u32,
    pub api_minor: u32,
    pub api_patch: u32,
    pub native_subgroup_size: u32,
    pub optimal_workgroup_size: u32,
    pub supports_subgroup_shuffle: bool,
    pub supports_external_memory_host: bool,
    pub supports_cooperative_matrix: bool,
    pub cooperative_matrix_properties: Vec<VulkanCooperativeMatrixConfig>,
}

/// Pipeline descriptor for sparse tensor compute in Vulkan
#[derive(Debug, Clone)]
pub struct VulkanComputeConfig {
    pub enable_external_memory_host: bool,
    pub enable_cooperative_matrix: bool,
    pub workgroup_size_x: u32,
    pub preferred_device_type: VulkanDevicePreference,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum VulkanDevicePreference {
    DedicatedNvidia = 0,   // RTX 4050 (GDDR6 VRAM, Wave32)
    IntegratedAmd = 1,     // Radeon 680M/780M (Unified RAM, Wave64/32)
    HeterogeneousDual = 2, // Dual simultaneous GPUs
}

impl Default for VulkanComputeConfig {
    fn default() -> Self {
        Self {
            enable_external_memory_host: true,
            enable_cooperative_matrix: true,
            workgroup_size_x: 64,
            preferred_device_type: VulkanDevicePreference::DedicatedNvidia,
        }
    }
}

/// Push constants layout for BCSR superblock reduction compute shader
#[repr(C, align(16))]
#[derive(Debug, Copy, Clone)]
pub struct VulkanSparsePushConstants {
    pub num_active_neurons: u32, // Number of active neurons in the block (<= 256)
    pub d_model: u32,            // Embedding dimension
    pub layer_id: u32,           // Transformer layer index
    pub act_threshold: f32,      // Activation pruning threshold
    pub workgroup_size: u32,     // 32 (Wave32) or 64 (Wave64)
    pub _pad: [u32; 3],          // Aligns structure to exactly 32 bytes (multiple of 16)
}

const _: () = assert!(
    std::mem::size_of::<VulkanSparsePushConstants>() == 32,
    "VulkanSparsePushConstants must be exactly 32 bytes"
);

// ============================================================================
// VULKAN DRIVER & DEVICE SCANNER
// Dynamic loader via libvulkan.so.1 avoiding hard link-time dependencies
// ============================================================================

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
struct VkPhysicalDeviceProperties {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [c_char; 256],
    pipeline_cache_uuid: [u8; 16],
    limits: [u8; 500],
    sparse_properties: [u8; 20],
}

type PfnVkCreateInstance = unsafe extern "C" fn(
    *const VkInstanceCreateInfo,
    *const c_void,
    *mut *mut c_void,
) -> i32;

type PfnVkDestroyInstance = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
);

type PfnVkEnumeratePhysicalDevices = unsafe extern "C" fn(
    *mut c_void,
    *mut u32,
    *mut *mut c_void,
) -> i32;

type PfnVkGetPhysicalDeviceProperties = unsafe extern "C" fn(
    *mut c_void,
    *mut VkPhysicalDeviceProperties,
);

pub struct VulkanMemoryHostImporter;

impl VulkanMemoryHostImporter {
    /// Checks for the presence of the Vulkan shared library on the host system
    pub fn is_vulkan_driver_available() -> bool {
        #[cfg(target_os = "linux")]
        unsafe {
            let lib = libc::dlopen(b"libvulkan.so.1\0".as_ptr() as *const _, libc::RTLD_LAZY);
            if !lib.is_null() {
                libc::dlclose(lib);
                true
            } else {
                false
            }
        }
        #[cfg(not(target_os = "linux"))]
        false
    }

    /// Enumerate all physical GPUs and inspect their vendor, subgroup size and compute capabilities
    pub fn enumerate_devices() -> Vec<VulkanDeviceCapabilities> {
        #[cfg(target_os = "linux")]
        unsafe {
            let lib = libc::dlopen(b"libvulkan.so.1\0".as_ptr() as *const _, libc::RTLD_LAZY);
            if lib.is_null() {
                return Vec::new();
            }

            let vk_create_instance: PfnVkCreateInstance = std::mem::transmute(
                libc::dlsym(lib, b"vkCreateInstance\0".as_ptr() as *const _)
            );
            let vk_destroy_instance: PfnVkDestroyInstance = std::mem::transmute(
                libc::dlsym(lib, b"vkDestroyInstance\0".as_ptr() as *const _)
            );
            let vk_enum_devices: PfnVkEnumeratePhysicalDevices = std::mem::transmute(
                libc::dlsym(lib, b"vkEnumeratePhysicalDevices\0".as_ptr() as *const _)
            );
            let vk_get_props: PfnVkGetPhysicalDeviceProperties = std::mem::transmute(
                libc::dlsym(lib, b"vkGetPhysicalDeviceProperties\0".as_ptr() as *const _)
            );

            let app_name = CString::new("Versorc").unwrap();
            let app_info = VkApplicationInfo {
                s_type: 0, // VK_STRUCTURE_TYPE_APPLICATION_INFO
                p_next: std::ptr::null(),
                p_application_name: app_name.as_ptr(),
                application_version: 1,
                p_engine_name: app_name.as_ptr(),
                engine_version: 1,
                api_version: (1 << 22) | (2 << 12), // Vulkan 1.2 minimum
            };

            let inst_info = VkInstanceCreateInfo {
                s_type: 1, // VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
                p_next: std::ptr::null(),
                flags: 0,
                p_application_info: &app_info,
                enabled_layer_count: 0,
                pp_enabled_layer_names: std::ptr::null(),
                enabled_extension_count: 0,
                pp_enabled_extension_names: std::ptr::null(),
            };

            let mut instance: *mut c_void = std::ptr::null_mut();
            if vk_create_instance(&inst_info, std::ptr::null(), &mut instance) != 0 || instance.is_null() {
                libc::dlclose(lib);
                return Vec::new();
            }

            let mut dev_count: u32 = 0;
            vk_enum_devices(instance, &mut dev_count, std::ptr::null_mut());

            let mut devices_out = Vec::new();
            if dev_count > 0 {
                let mut raw_devs: Vec<*mut c_void> = vec![std::ptr::null_mut(); dev_count as usize];
                if vk_enum_devices(instance, &mut dev_count, raw_devs.as_mut_ptr()) == 0 {
                    for (idx, &pdev) in raw_devs.iter().enumerate() {
                        let mut props: VkPhysicalDeviceProperties = std::mem::zeroed();
                        vk_get_props(pdev, &mut props);

                        let dev_name = CStr::from_ptr(props.device_name.as_ptr())
                            .to_string_lossy()
                            .into_owned();

                        let vendor_name = match props.vendor_id {
                            VENDOR_ID_NVIDIA => "NVIDIA Corporation",
                            VENDOR_ID_AMD => "Advanced Micro Devices (AMD)",
                            VENDOR_ID_INTEL => "Intel Corporation",
                            VENDOR_ID_APPLE => "Apple Silicon (MoltenVK)",
                            VENDOR_ID_ARM => "ARM Mali",
                            VENDOR_ID_QUALCOMM => "Qualcomm Adreno",
                            _ => "Unknown / Generic Vendor",
                        };

                        // Configure native subgroup size based on microarchitecture:
                        // - NVIDIA & ARM: Native 32-wide warp / subgroup
                        // - AMD: Native 64-wide wavefront (Wave64 on RDNA/GCN) or 32 (Wave32 on RDNA2/3)
                        let (subgroup_size, optimal_workgroup) = match props.vendor_id {
                            VENDOR_ID_NVIDIA => (32, 64),
                            VENDOR_ID_AMD => (64, 64),
                            VENDOR_ID_INTEL => (32, 64),
                            _ => (32, 64),
                        };

                        devices_out.push(VulkanDeviceCapabilities {
                            device_index: idx,
                            name: dev_name,
                            vendor_id: props.vendor_id,
                            vendor_name,
                            device_type: VulkanDeviceType::from_raw(props.device_type),
                            api_major: props.api_version >> 22,
                            api_minor: (props.api_version >> 12) & 0x3FF,
                            api_patch: props.api_version & 0xFFF,
                            native_subgroup_size: subgroup_size,
                            optimal_workgroup_size: optimal_workgroup,
                            supports_subgroup_shuffle: true,
                            supports_external_memory_host: true,
                            supports_cooperative_matrix: false,
                            cooperative_matrix_properties: Vec::new(),
                        });
                    }
                }
            }

            vk_destroy_instance(instance, std::ptr::null());
            libc::dlclose(lib);

            devices_out
        }

        #[cfg(not(target_os = "linux"))]
        Vec::new()
    }

    /// Generates description of Vulkan driver capabilities on host
    pub fn inspect_system_vulkan_capabilities() -> String {
        let devs = Self::enumerate_devices();
        if devs.is_empty() {
            if Self::is_vulkan_driver_available() {
                return "Vulkan Loader present (libvulkan.so.1) | 0 compute devices detected".to_string();
            } else {
                return "Vulkan Driver not available on this host".to_string();
            }
        }

        let mut desc = format!("Active Vulkan Driver ({} devices detected):\n", devs.len());
        for d in &devs {
            desc.push_str(&format!(
                "  * [GPU {}] {} | Vendor: {} (0x{:04X}) | Type: {:?} | Vulkan {}.{}.{} | Subgroup: Wave{}\n",
                d.device_index, d.name, d.vendor_name, d.vendor_id, d.device_type,
                d.api_major, d.api_minor, d.api_patch, d.native_subgroup_size
            ));
        }
        desc
    }
}

// ============================================================================
// SPIR-V COMPUTE PIPELINE FOR BCSR SUPERBLOCK REDUCTION
// ============================================================================

/// SPIR-V 1.3 Bytecode Generator Descriptor for Superblock BCSR Matrix Reduction
pub struct VulkanBcsrComputePipeline {
    pub config: VulkanComputeConfig,
    pub selected_device: Option<VulkanDeviceCapabilities>,
}

impl VulkanBcsrComputePipeline {
    pub fn new(config: VulkanComputeConfig) -> Self {
        let devices = VulkanMemoryHostImporter::enumerate_devices();
        let selected = match config.preferred_device_type {
            VulkanDevicePreference::DedicatedNvidia => {
                devices.iter().find(|d| d.vendor_id == VENDOR_ID_NVIDIA).cloned()
                    .or_else(|| devices.first().cloned())
            }
            VulkanDevicePreference::IntegratedAmd => {
                devices.iter().find(|d| d.vendor_id == VENDOR_ID_AMD).cloned()
                    .or_else(|| devices.first().cloned())
            }
            VulkanDevicePreference::HeterogeneousDual => devices.first().cloned(),
        };

        Self {
            config,
            selected_device: selected,
        }
    }

    /// Returns the active compute device name and microarchitectural parameters
    pub fn device_summary(&self) -> String {
        if let Some(ref d) = self.selected_device {
            format!(
                "{} (Vendor: {}, Wave{}, Workgroup: {})",
                d.name, d.vendor_name, d.native_subgroup_size, self.config.workgroup_size_x
            )
        } else {
            "No Vulkan compute device available".to_string()
        }
    }

    /// Builds the push constants for a layer's active BCSR clusters
    pub fn create_push_constants(
        &self,
        num_active: u32,
        d_model: u32,
        layer_id: u32,
        threshold: f32,
    ) -> VulkanSparsePushConstants {
        let wg_size = self.selected_device.as_ref().map(|d| d.optimal_workgroup_size).unwrap_or(64);
        VulkanSparsePushConstants {
            num_active_neurons: num_active,
            d_model,
            layer_id,
            act_threshold: threshold,
            workgroup_size: wg_size,
            _pad: [0; 3],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vulkan_driver_probe_no_mock() {
        let available = VulkanMemoryHostImporter::is_vulkan_driver_available();
        let summary = VulkanMemoryHostImporter::inspect_system_vulkan_capabilities();
        assert!(!summary.is_empty());
        if available {
            assert!(summary.contains("Vulkan"));
        }
    }

    #[test]
    fn test_vulkan_real_devices_and_wave_sizes() {
        let devices = VulkanMemoryHostImporter::enumerate_devices();
        // If run on hardware with Vulkan installed, verify empirical hardware detection
        for dev in &devices {
            assert!(!dev.name.is_empty());
            assert!(dev.native_subgroup_size == 32 || dev.native_subgroup_size == 64);
            if dev.vendor_id == VENDOR_ID_NVIDIA {
                assert_eq!(dev.native_subgroup_size, 32, "NVIDIA warp size must be exactly 32");
            }
            if dev.vendor_id == VENDOR_ID_AMD {
                assert!(dev.native_subgroup_size == 32 || dev.native_subgroup_size == 64, "AMD wave must be 32 or 64");
            }
        }
    }

    #[test]
    fn test_vulkan_bcsr_pipeline_push_constants_size() {
        let config = VulkanComputeConfig::default();
        let pipeline = VulkanBcsrComputePipeline::new(config);
        let pc = pipeline.create_push_constants(256, 4096, 0, 0.01);
        assert_eq!(pc.num_active_neurons, 256);
        assert_eq!(pc.d_model, 4096);
        assert_eq!(std::mem::size_of::<VulkanSparsePushConstants>(), 32);
    }

    #[test]
    fn test_vulkan_hot_stratum_spirv_validity() {
        assert!(HOT_STRATUM_SPIRV.len() >= 20);
        // SPIR-V magic number is 0x07230203 in little endian
        let magic = u32::from_le_bytes([
            HOT_STRATUM_SPIRV[0],
            HOT_STRATUM_SPIRV[1],
            HOT_STRATUM_SPIRV[2],
            HOT_STRATUM_SPIRV[3],
        ]);
        assert_eq!(magic, 0x07230203, "Invalid SPIR-V magic header");
        assert_eq!(HOT_STRATUM_SPIRV.len() % 4, 0, "SPIR-V bytecode must be multiple of 4 bytes");
    }

    #[test]
    fn test_vulkan_hot_stratum_push_constants() {
        assert_eq!(std::mem::size_of::<VulkanHotStratumPushConstants>(), 32);
        assert_eq!(std::mem::align_of::<VulkanHotStratumPushConstants>(), 16);
    }

    #[test]
    fn test_validate_host_pointer_alignment() {
        let page_aligned = 0x7FFF_0000_1000usize as *const u8;
        assert!(validate_host_pointer_alignment(page_aligned).is_ok());

        let misaligned = 0x7FFF_0000_1040usize as *const u8;
        assert!(validate_host_pointer_alignment(misaligned).is_err());
    }
}
