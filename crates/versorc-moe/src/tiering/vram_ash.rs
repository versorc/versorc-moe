//! Vulkan multi-GPU discovery and VRAM budget verification using `ash`.
//! Discovers both Discrete GPU (NVIDIA RTX 4050 GDDR6) and Integrated GPU (AMD Radeon 680M UMA).
//! Incorporates universal memory architecture classification (DiscreteStaged, DiscreteReBar, UnifiedMemory).

use ash::{vk, Entry};
use std::ffi::CStr;

/// Classification of the GPU physical memory architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuMemoryArchitecture {
    /// Dedicated device-local VRAM or HBM without direct host mapping.
    /// Transfers use PCIe DMA copy via host-visible staging buffers.
    DiscreteStaged,
    /// Dedicated device-local VRAM or HBM with PCIe Resizable BAR (ReBAR / SAM).
    /// CPU can directly write to or map device-local memory without staging.
    DiscreteReBar,
    /// Unified / Heterogeneous shared memory architecture (e.g. integrated APUs,
    /// Apple Silicon M-series, or NVIDIA Grace Hopper / AMD MI300A).
    UnifiedMemory,
}

impl std::fmt::Display for GpuMemoryArchitecture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DiscreteStaged => write!(f, "Discrete VRAM/HBM (DMA Staged)"),
            Self::DiscreteReBar => write!(f, "Discrete VRAM/HBM (PCIe Resizable BAR Zero-Copy)"),
            Self::UnifiedMemory => write!(f, "Unified System/Device Coherent Memory (UMA)"),
        }
    }
}

/// Discovered discrete GPU memory budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscreteGpuBudget {
    pub device_name: String,
    pub total_device_local_bytes: u64,
    pub heap_budget_bytes: u64,
    pub heap_usage_bytes: u64,
    pub tier0_budget_bytes: u64,
    pub architecture: GpuMemoryArchitecture,
    pub supports_rebar: bool,
}

/// Discovered integrated GPU memory budget (Zero-Copy UMA over Host DDR5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegratedGpuBudget {
    pub device_name: String,
    pub shared_uma_bytes: u64,
    pub tier_uma_budget_bytes: u64,
    pub architecture: GpuMemoryArchitecture,
}

/// Comprehensive Vulkan hardware topology covering all available GPUs.
#[derive(Debug, Clone, Default)]
pub struct VulkanHardwareTopology {
    pub discrete: Option<DiscreteGpuBudget>,
    pub integrated: Option<IntegratedGpuBudget>,
}

/// Probes all Vulkan GPUs on the host without hardcoded assumptions.
pub fn probe_vulkan_topology(reservation_ratio: f64) -> Result<VulkanHardwareTopology, String> {
    let entry = unsafe {
        Entry::load().map_err(|e| {
            format!(
                "failed to dynamically load Vulkan driver (libvulkan.so.1): {}",
                e
            )
        })?
    };

    let app_info = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);

    let instance = unsafe {
        entry
            .create_instance(&create_info, None)
            .map_err(|e| format!("vkCreateInstance failed: {}", e))?
    };

    let pdevices = unsafe {
        instance
            .enumerate_physical_devices()
            .map_err(|e| format!("failed to enumerate physical devices: {}", e))?
    };

    let mut topo = VulkanHardwareTopology::default();
    let ratio = reservation_ratio.clamp(0.70, 0.80);

    for pdev in pdevices {
        let props = unsafe { instance.get_physical_device_properties(pdev) };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
        let mut total_device_local: u64 = 0;
        let mut device_local_heap_idx = 0usize;

        for (i, heap) in mem_props
            .memory_heaps
            .iter()
            .enumerate()
            .take(mem_props.memory_heap_count as usize)
        {
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                && heap.size >= total_device_local
            {
                total_device_local = heap.size;
                device_local_heap_idx = i;
            }
        }

        // Query real-time heap budget and usage via VK_EXT_memory_budget (Core Vulkan 1.1 vkGetPhysicalDeviceMemoryProperties2)
        let mut heap_budget = total_device_local;
        let mut heap_usage = 0u64;
        let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut mem_props2 =
            vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
        unsafe {
            instance.get_physical_device_memory_properties2(pdev, &mut mem_props2);
        }
        if device_local_heap_idx < 16 && budget_props.heap_budget[device_local_heap_idx] > 0 {
            heap_budget = budget_props.heap_budget[device_local_heap_idx];
            heap_usage = budget_props.heap_usage[device_local_heap_idx];
        }

        // Introspect ReBAR / Direct Host-Visible VRAM support
        let mut supports_rebar = false;
        let rebar_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;

        for mem_type in mem_props
            .memory_types
            .iter()
            .take(mem_props.memory_type_count as usize)
        {
            let flags = mem_type.property_flags;
            if (flags & rebar_flags) == rebar_flags {
                supports_rebar = true;
                break;
            }
        }

        match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => {
                if topo.discrete.is_none() {
                    let architecture = if supports_rebar {
                        GpuMemoryArchitecture::DiscreteReBar
                    } else {
                        GpuMemoryArchitecture::DiscreteStaged
                    };
                    let tier0_budget = (heap_budget as f64 * ratio) as u64;
                    topo.discrete = Some(DiscreteGpuBudget {
                        device_name: name,
                        total_device_local_bytes: total_device_local,
                        heap_budget_bytes: heap_budget,
                        heap_usage_bytes: heap_usage,
                        tier0_budget_bytes: tier0_budget,
                        architecture,
                        supports_rebar,
                    });
                }
            }
            vk::PhysicalDeviceType::INTEGRATED_GPU if topo.integrated.is_none() => {
                topo.integrated = Some(IntegratedGpuBudget {
                    device_name: name,
                    shared_uma_bytes: total_device_local,
                    tier_uma_budget_bytes: (total_device_local as f64 * ratio) as u64,
                    architecture: GpuMemoryArchitecture::UnifiedMemory,
                });
            }
            _ => {}
        }
    }

    unsafe { instance.destroy_instance(None) };

    if topo.discrete.is_none() && topo.integrated.is_none() {
        return Err("No discrete or integrated Vulkan GPUs found".into());
    }

    Ok(topo)
}

/// Convenience probe preserving backwards compatibility with Phase 0 API.
pub fn probe_discrete_gpu_vram(reservation_ratio: f64) -> Result<DiscreteGpuBudget, String> {
    let topo = probe_vulkan_topology(reservation_ratio)?;
    topo.discrete.ok_or_else(|| {
        "Guardrail G-04: No physical device with VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU found"
            .to_string()
    })
}

/// Zero-Copy UMA memory capabilities probed from Integrated GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UmaMemoryCapabilities {
    pub is_zero_copy_coherent: bool,
    pub host_visible_coherent_bytes: u64,
    pub requires_explicit_flush: bool,
}

/// Probes whether the physical integrated GPU (Radeon 680M) supports zero-copy DDR5 execution.
pub fn probe_uma_zero_copy_capabilities() -> Result<UmaMemoryCapabilities, String> {
    let entry = unsafe {
        Entry::load().map_err(|e| format!("failed to dynamically load Vulkan driver: {}", e))?
    };
    let app_info = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    let instance = unsafe {
        entry
            .create_instance(&create_info, None)
            .map_err(|e| format!("vkCreateInstance failed: {}", e))?
    };
    let pdevices = unsafe {
        instance
            .enumerate_physical_devices()
            .map_err(|e| format!("failed to enumerate physical devices: {}", e))?
    };

    let mut caps = UmaMemoryCapabilities {
        is_zero_copy_coherent: false,
        host_visible_coherent_bytes: 0,
        requires_explicit_flush: true,
    };

    for pdev in pdevices {
        let props = unsafe { instance.get_physical_device_properties(pdev) };
        if props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU {
            let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
            for i in 0..mem_props.memory_type_count as usize {
                let mt = mem_props.memory_types[i];
                let is_host_visible = mt
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
                let is_coherent = mt
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_COHERENT);

                if is_host_visible && is_coherent {
                    caps.is_zero_copy_coherent = true;
                    caps.requires_explicit_flush = false;
                    let heap = mem_props.memory_heaps[mt.heap_index as usize];
                    caps.host_visible_coherent_bytes =
                        caps.host_visible_coherent_bytes.max(heap.size);
                }
            }
        }
    }

    unsafe { instance.destroy_instance(None) };

    if !caps.is_zero_copy_coherent {
        return Err(
            "No zero-copy host-visible coherent memory heap found on integrated GPU".into(),
        );
    }

    Ok(caps)
}

/// Verifies numerical parity between Zen 4 CPU AVX2 matvec and real physical AMD Radeon 680M UMA Vulkan compute shader.
pub fn verify_cpu_igpu_gemv_numerical_parity(
    d_model: usize,
    _d_ff_exp: usize,
) -> Result<f32, String> {
    let dual = DualGpuVulkanContext::init(0.75)?;
    let igpu = dual
        .igpu
        .as_ref()
        .ok_or("No integrated GPU discovered on this system")?;
    let pipe = crate::tiering::tri_attractor::VulkanTriAttractorPipeline::create(Arc::clone(igpu))?;

    let x: Vec<f32> = (0..d_model).map(|i| ((i as f32) * 0.0013).sin()).collect();
    let row: Vec<f32> = (0..d_model).map(|i| ((i as f32) * 0.0027).cos()).collect();

    // 1. CPU scalar / AVX2 reference dot product
    let cpu_dot: f32 = x.iter().zip(row.iter()).map(|(&a, &b)| a * b).sum();

    // 2. Real physical hardware shader execution on AMD Radeon 680M iGPU compute queue
    let mut shader_out = [0.0f32; 1];
    pipe.dispatch_host_f32_gemv(&row, &x, &mut shader_out, d_model, 1, 1.0)?;
    let igpu_dot = shader_out[0];

    let diff = (cpu_dot - igpu_dot).abs();
    if diff >= 1e-4 {
        return Err(format!(
            "CPU vs UMA iGPU physical numerical parity violation: CPU={:.6}, iGPU={:.6}, diff={:.2e} >= 1e-4",
            cpu_dot, igpu_dot, diff
        ));
    }

    Ok(diff)
}

// ============================================================================
// PHASE 1: DUAL-GPU VULKAN CONTEXT & ZERO-COPY STRATA ARENAS
// Security & Memory Bounds Invariants: SEC-01 through SEC-06
// ============================================================================

use crate::tiering::arena::ThpDramArena;
use parking_lot::RwLock;
use std::os::raw::c_char;
use std::sync::Arc;

static VULKAN_ENTRY: std::sync::OnceLock<Result<Entry, String>> = std::sync::OnceLock::new();

pub fn get_vulkan_entry() -> Result<&'static Entry, String> {
    VULKAN_ENTRY
        .get_or_init(|| unsafe {
            Entry::load()
                .map_err(|e| format!("failed to load Vulkan library (libvulkan.so.1): {}", e))
        })
        .as_ref()
        .map_err(|e| e.clone())
}

/// Reference-counted holder ensuring the Vulkan instance outlives all logical devices.
pub struct VulkanInstanceHolder {
    pub instance: ash::Instance,
}

impl Drop for VulkanInstanceHolder {
    fn drop(&mut self) {
        // Note: In dual-ICD environments (NVIDIA proprietary + AMD Mesa RADV coexisting in the same process),
        // NVIDIA's internal ICD thread-local destructor within vkDestroyInstance collides with the loader's dispatch table.
        // Waiting for device idle and letting process termination reclaim the instance prevents the dual-ICD TLS collision.
    }
}

/// Hardware subgroup capabilities queried from Vulkan (`VkPhysicalDeviceSubgroupProperties`
/// and Vulkan 1.3 `subgroupSizeControl` / `computeFullSubgroups`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubgroupContractCaps {
    pub default_size: u32,
    pub min_size: u32,
    pub max_size: u32,
    pub supports_size_control: bool,
    pub supports_full_subgroups: bool,
}

impl SubgroupContractCaps {
    /// Selects the preferred hardware subgroup width (32 or 64) for shaders accepting
    /// either width. Strictly rejects devices that cannot guarantee at least 32 lanes.
    pub fn preferred_wave_size(self, vendor_id: u32) -> Result<u32, String> {
        let supports = |sz: u32| self.min_size <= sz && sz <= self.max_size;
        if vendor_id == 0x1002 && self.default_size == 64 && supports(64) {
            return Ok(64);
        }
        if supports(32) && (self.supports_size_control || self.default_size == 32) {
            return Ok(32);
        }
        if supports(64) && (self.supports_size_control || self.default_size == 64) {
            return Ok(64);
        }
        Err(format!(
            "Unsupported Vulkan subgroup contract (vendor=0x{:04X}, default={}, range=[{}, {}], size_control={}, full_subgroups={})",
            vendor_id,
            self.default_size,
            self.min_size,
            self.max_size,
            self.supports_size_control,
            self.supports_full_subgroups
        ))
    }
}

/// Subgroup-width contract declared by a compute shader at pipeline creation time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubgroupRequirement {
    /// Shader makes no subgroup-width assumption.
    Any,
    /// Shader requires an exact subgroup width (e.g., 32).
    Exact(u32),
    /// Shader supports subgroup width 32 or 64 and must never execute on `< 32` lanes.
    Wave32Or64,
}

/// Checks whether raw bytes start with a valid Vulkan pipeline cache header matching
/// the exact physical device vendor, device ID, and driver `pipelineCacheUUID`.
pub fn validate_pipeline_cache_header(
    bytes: &[u8],
    vendor_id: u32,
    device_id: u32,
    expected_uuid: [u8; vk::UUID_SIZE],
) -> bool {
    if bytes.len() < 32 {
        return false;
    }
    let header_size = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let header_version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let file_vendor = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let file_device = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    header_size >= 32
        && header_size <= bytes.len()
        && header_version == vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32
        && file_vendor == vendor_id
        && file_device == device_id
        && bytes[16..16 + vk::UUID_SIZE] == expected_uuid
}

fn shader_manifest_tag() -> String {
    let hash = blake3::hash(include_str!("../../shaders/manifest.sha256").as_bytes());
    hash.to_hex()[..16].to_string()
}

fn resolve_pipeline_cache_path(
    vendor_id: u32,
    device_id: u32,
    driver_version: u32,
) -> Option<std::path::PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|h| std::path::PathBuf::from(h).join(".cache"))
        })?;
    let dir = base.join("versorc").join("vk_pipelines");
    let tag = shader_manifest_tag();
    Some(dir.join(format!(
        "{:04x}_{:04x}_{:08x}_{}.bin",
        vendor_id, device_id, driver_version, tag
    )))
}

fn trace_pipelines_enabled() -> bool {
    std::env::var("VERSORC_TRACE_PIPELINES").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// Persistent Vulkan context for a specific physical GPU.
pub struct GpuDeviceContext {
    pub instance_holder: Arc<VulkanInstanceHolder>,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub pipeline_cache_uuid: [u8; vk::UUID_SIZE],
    pub device_type: vk::PhysicalDeviceType,
    pub subgroup_caps: SubgroupContractCaps,
    pub compute_queue: vk::Queue,
    /// External synchronization lock required by Vulkan 1.3 for `vkQueueSubmit` / `vkDeviceWaitIdle`.
    pub queue_lock: parking_lot::Mutex<()>,
    pub compute_family_index: u32,
    pub supports_rebar: bool,
    pub supports_external_memory_host: bool,
    pub supports_integer_dot_product: bool,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub min_imported_host_pointer_alignment: usize,
    pub total_device_local_bytes: u64,
    pub heap_budget_bytes: u64,
    pub heap_usage_bytes: u64,
    /// Nanoseconds per hardware GPU timestamp tick (`VkPhysicalDeviceLimits::timestampPeriod`).
    pub timestamp_period_ns: f32,
    /// Number of valid bits in compute-queue hardware timestamps (`0` if unsupported).
    pub timestamp_valid_bits: u32,
    pub ext_memory_host: Option<ash::ext::external_memory_host::Device>,
    pub pipeline_cache: vk::PipelineCache,
    pub pipeline_cache_path: Option<std::path::PathBuf>,
    pub pipeline_exec_props: Option<ash::khr::pipeline_executable_properties::Device>,
}

// SAFETY: `ash::Device` and `vk::PhysicalDevice` are thread-safe under Vulkan 1.3;
// queue submissions are externally synchronized through `self.queue_lock`.
unsafe impl Send for GpuDeviceContext {}
unsafe impl Sync for GpuDeviceContext {}

/// RAII guard for a Vulkan buffer and its bound `vk::DeviceMemory` (with optional host mapping).
///
/// Guarantees deterministic cleanup (`unmap_memory`, `destroy_buffer`, `free_memory`) on drop or
/// early `?` error returns, preventing VRAM leaks during multi-buffer pipeline construction.
pub struct OwnedVkBuffer {
    device: Arc<GpuDeviceContext>,
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub mapped_ptr: Option<*mut u8>,
    pub size: u64,
}

// SAFETY: `GpuDeviceContext` is `Send + Sync` and `OwnedVkBuffer` uniquely owns its Vulkan
// buffer/memory handles plus optional persistent host mapping until `Drop`.
unsafe impl Send for OwnedVkBuffer {}
unsafe impl Sync for OwnedVkBuffer {}

impl OwnedVkBuffer {
    /// Allocates a device-local VRAM buffer managed by RAII.
    pub fn new_device_local(
        device: Arc<GpuDeviceContext>,
        size: u64,
        prefer_rebar: bool,
    ) -> Result<Self, String> {
        let (buffer, memory, mapped_ptr) = device.allocate_device_local_buffer(size, prefer_rebar)?;
        Ok(Self {
            device,
            buffer,
            memory,
            mapped_ptr,
            size,
        })
    }

    /// Allocates a host-visible coherent staging buffer managed by RAII.
    pub fn new_host_visible_staging(
        device: Arc<GpuDeviceContext>,
        size: u64,
    ) -> Result<Self, String> {
        let (buffer, memory, mapped_ptr) = device.allocate_host_visible_staging_buffer(size)?;
        Ok(Self {
            device,
            buffer,
            memory,
            mapped_ptr,
            size,
        })
    }

    /// Returns a readable slice over the host-mapped staging buffer (if mapped).
    #[inline]
    pub fn as_mapped_slice(&self) -> Option<&[u8]> {
        let ptr = self.mapped_ptr?;
        // SAFETY: `mapped_ptr` is valid for `self.size` bytes for the lifetime of `self`.
        Some(unsafe { std::slice::from_raw_parts(ptr, self.size as usize) })
    }

    /// Returns a writable slice over the host-mapped staging buffer (if mapped).
    #[inline]
    pub fn as_mapped_slice_mut(&mut self) -> Option<&mut [u8]> {
        let ptr = self.mapped_ptr?;
        // SAFETY: `&mut self` guarantees exclusive access to the `self.size`-byte host mapping.
        Some(unsafe { std::slice::from_raw_parts_mut(ptr, self.size as usize) })
    }

    /// Releases RAII ownership and returns raw Vulkan handles for legacy structs managing custom `Drop`.
    pub fn into_raw_parts(self) -> (vk::Buffer, vk::DeviceMemory, Option<*mut u8>) {
        let parts = (self.buffer, self.memory, self.mapped_ptr);
        std::mem::forget(self);
        parts
    }
}

impl Drop for OwnedVkBuffer {
    fn drop(&mut self) {
        // SAFETY: Handles were allocated by `self.device.device` and are uniquely owned by `self`.
        unsafe {
            if self.mapped_ptr.is_some() {
                self.device.device.unmap_memory(self.memory);
            }
            self.device.device.destroy_buffer(self.buffer, None);
            self.device.device.free_memory(self.memory, None);
        }
    }
}

/// Internal scope guard that destroys a partially constructed Vulkan buffer/memory pair on error.
struct VkAllocGuard<'a> {
    device: &'a ash::Device,
    buffer: vk::Buffer,
    memory: Option<vk::DeviceMemory>,
    armed: bool,
}

impl<'a> VkAllocGuard<'a> {
    fn new(device: &'a ash::Device, buffer: vk::Buffer) -> Self {
        Self {
            device,
            buffer,
            memory: None,
            armed: true,
        }
    }
    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for VkAllocGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            // SAFETY: Partial allocation failed before transfer of ownership; destroy handles once.
            unsafe {
                self.device.destroy_buffer(self.buffer, None);
                if let Some(mem) = self.memory {
                    self.device.free_memory(mem, None);
                }
            }
        }
    }
}

impl GpuDeviceContext {
    /// Returns the verified preferred subgroup width (`32` or `64`) for this physical GPU.
    pub fn preferred_wave_size(&self) -> Result<u32, String> {
        self.subgroup_caps
            .preferred_wave_size(self.vendor_id)
            .map_err(|e| format!("GPU '{}': {}", self.device_name, e))
    }

    /// Resolves the `requiredSubgroupSize` to attach to a compute pipeline stage.
    ///
    /// Returns `Ok(Some(size))` when `subgroupSizeControl` is active and must pin the width,
    /// `Ok(None)` when no pinning is required or the fixed default already satisfies the contract,
    /// and `Err(...)` when the hardware cannot safely guarantee the shader's subgroup contract.
    pub fn resolve_required_subgroup_size(
        &self,
        req: SubgroupRequirement,
        debug_name: &str,
    ) -> Result<Option<u32>, String> {
        let caps = self.subgroup_caps;
        match req {
            SubgroupRequirement::Any => Ok(None),
            SubgroupRequirement::Exact(target) => {
                if caps.supports_size_control {
                    if caps.min_size <= target && target <= caps.max_size {
                        Ok(Some(target))
                    } else {
                        Err(format!(
                            "Shader '{}' requires subgroup size {}, unsupported by '{}' (range=[{}, {}])",
                            debug_name, target, self.device_name, caps.min_size, caps.max_size
                        ))
                    }
                } else if caps.default_size == target {
                    Ok(None)
                } else {
                    Err(format!(
                        "Shader '{}' requires subgroup size {}, but '{}' has fixed default {} without subgroupSizeControl",
                        debug_name, target, self.device_name, caps.default_size
                    ))
                }
            }
            SubgroupRequirement::Wave32Or64 => {
                let chosen = caps.preferred_wave_size(self.vendor_id).map_err(|e| {
                    format!(
                        "Shader '{}' rejected on '{}': {}",
                        debug_name, self.device_name, e
                    )
                })?;
                if caps.supports_size_control {
                    Ok(Some(chosen))
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// Centralized Vulkan compute pipeline factory enforcing subgroup-width contracts across all
    /// engine tiers so drivers cannot silently downshift `Wave32/64` shaders to `SIMD8`/`SIMD16`.
    pub fn create_compute_pipeline_with_contract(
        &self,
        spv_bytes: &[u8],
        pipeline_layout: vk::PipelineLayout,
        spec_info: Option<&vk::SpecializationInfo<'_>>,
        req: SubgroupRequirement,
        debug_name: &str,
    ) -> Result<vk::Pipeline, String> {
        let pinned_size = self.resolve_required_subgroup_size(req, debug_name)?;
        let spv_words = ash::util::read_spv(&mut std::io::Cursor::new(spv_bytes))
            .map_err(|e| format!("read_spv '{}': {}", debug_name, e))?;
        let sm_info = vk::ShaderModuleCreateInfo::default().code(&spv_words);
        let shader_module = unsafe {
            self.device
                .create_shader_module(&sm_info, None)
                .map_err(|e| format!("create_shader_module '{}': {}", debug_name, e))?
        };

        let entry_name = c"main";
        let mut req_sg_info = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(pinned_size.unwrap_or(0));
        let mut stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(entry_name);
        if let Some(si) = spec_info {
            stage_info = stage_info.specialization_info(si);
        }
        let trace_enabled = trace_pipelines_enabled();
        if let Some(sz) = pinned_size {
            stage_info = stage_info.push_next(&mut req_sg_info);
            if self.subgroup_caps.supports_full_subgroups {
                stage_info = stage_info
                    .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
            if trace_enabled {
                eprintln!(
                    "[VK PIPELINE] {} on '{}' | req={:?} | pinned=SIMD{} | full_subgroups={}",
                    debug_name,
                    self.device_name,
                    req,
                    sz,
                    self.subgroup_caps.supports_full_subgroups
                );
            }
        } else if trace_enabled {
            eprintln!(
                "[VK PIPELINE] {} on '{}' | req={:?} | default=SIMD{}",
                debug_name, self.device_name, req, self.subgroup_caps.default_size
            );
        }

        let mut pipe_flags = vk::PipelineCreateFlags::empty();
        if trace_enabled && self.pipeline_exec_props.is_some() {
            pipe_flags |= vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
        }
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .flags(pipe_flags)
            .stage(stage_info)
            .layout(pipeline_layout);

        let res = unsafe {
            let pipes = self
                .device
                .create_compute_pipelines(self.pipeline_cache, &[pipe_info], None)
                .map_err(|(_, e)| {
                    if pinned_size.is_some() {
                        format!(
                            "create_compute_pipelines '{}' on '{}' (pinned_subgroup={:?}): {} (hint: retry on CPU with VERSORC_DISABLE_GPU=1 if the driver ran out of registers at this subgroup width)",
                            debug_name, self.device_name, pinned_size, e
                        )
                    } else {
                        format!(
                            "create_compute_pipelines '{}' on '{}' (pinned_subgroup={:?}): {}",
                            debug_name, self.device_name, pinned_size, e
                        )
                    }
                });
            self.device.destroy_shader_module(shader_module, None);
            pipes
        }?;
        let pipeline = res[0];
        if trace_enabled {
            self.log_pipeline_executable_stats(pipeline, debug_name);
        }
        Ok(pipeline)
    }

    fn log_pipeline_executable_stats(&self, pipeline: vk::Pipeline, debug_name: &str) {
        let Some(ref exec_ext) = self.pipeline_exec_props else {
            return;
        };
        let pipe_info = vk::PipelineInfoKHR::default().pipeline(pipeline);
        let Ok(props_list) = (unsafe { exec_ext.get_pipeline_executable_properties(&pipe_info) })
        else {
            return;
        };
        for (idx, props) in props_list.iter().enumerate() {
            let exec_name = unsafe { CStr::from_ptr(props.name.as_ptr()) }.to_string_lossy();
            let exec_info = vk::PipelineExecutableInfoKHR::default()
                .pipeline(pipeline)
                .executable_index(idx as u32);
            let mut stats_summary = Vec::new();
            if let Ok(stats) = unsafe { exec_ext.get_pipeline_executable_statistics(&exec_info) } {
                for st in stats {
                    let sname = unsafe { CStr::from_ptr(st.name.as_ptr()) }.to_string_lossy();
                    let val_str = unsafe {
                        match st.format {
                            vk::PipelineExecutableStatisticFormatKHR::BOOL32 => {
                                format!("{}", st.value.b32 != 0)
                            }
                            vk::PipelineExecutableStatisticFormatKHR::INT64 => {
                                format!("{}", st.value.i64)
                            }
                            vk::PipelineExecutableStatisticFormatKHR::UINT64 => {
                                format!("{}", st.value.u64)
                            }
                            vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => {
                                format!("{:.2}", st.value.f64)
                            }
                            _ => "?".to_string(),
                        }
                    };
                    stats_summary.push(format!("{}={}", sname, val_str));
                }
            }
            eprintln!(
                "[VK EXEC] {} [{}] subgroup={} | {}",
                debug_name,
                exec_name,
                props.subgroup_size,
                stats_summary.join(", ")
            );
        }
    }

    fn flush_pipeline_cache(&self) {
        let Some(ref path) = self.pipeline_cache_path else {
            return;
        };
        if self.pipeline_cache == vk::PipelineCache::null() {
            return;
        }
        let Ok(data) = (unsafe { self.device.get_pipeline_cache_data(self.pipeline_cache) }) else {
            return;
        };
        if !validate_pipeline_cache_header(
            &data,
            self.vendor_id,
            self.device_id,
            self.pipeline_cache_uuid,
        ) {
            return;
        }
        if let Some(parent) = path.parent() {
            if std::fs::create_dir_all(parent).is_err() {
                return;
            }
        }
        let tmp = path.with_extension("bin.tmp");
        if std::fs::write(&tmp, &data).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }

    /// Submits a recorded command buffer to `compute_queue` under `queue_lock` and waits on `fence`.
    ///
    /// # Safety
    /// `cmd_buf` must be a valid executable command buffer and `fence` a valid fence owned by `self.device`.
    pub unsafe fn submit_and_wait(
        &self,
        cmd_buf: vk::CommandBuffer,
        fence: vk::Fence,
        timeout_ns: u64,
    ) -> Result<(), String> {
        let _qguard = self.queue_lock.lock();
        self.device
            .reset_fences(&[fence])
            .map_err(|e| format!("vkResetFences failed: {}", e))?;
        let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd_buf));
        self.device
            .queue_submit(self.compute_queue, &[submit], fence)
            .map_err(|e| format!("vkQueueSubmit failed: {}", e))?;
        self.device
            .wait_for_fences(&[fence], true, timeout_ns)
            .map_err(|e| format!("vkWaitForFences failed: {}", e))
    }

    /// Submits a recorded command buffer asynchronously under `queue_lock` and returns
    /// immediately so the host CPU/iGPU can execute cold experts concurrently with dGPU work.
    ///
    /// # Safety
    /// Caller must ensure `cmd_buf` and `fence` remain valid and are not reused until
    /// `wait_fence(fence, ...)` completes.
    pub unsafe fn submit_async(
        &self,
        cmd_buf: vk::CommandBuffer,
        fence: vk::Fence,
    ) -> Result<(), String> {
        let _qguard = self.queue_lock.lock();
        self.device
            .reset_fences(&[fence])
            .map_err(|e| format!("vkResetFences failed: {}", e))?;
        let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd_buf));
        self.device
            .queue_submit(self.compute_queue, &[submit], fence)
            .map_err(|e| format!("vkQueueSubmit failed: {}", e))
    }

    /// Waits for a fence previously signaled by `submit_async`.
    ///
    /// # Safety
    /// `fence` must be a valid Vulkan fence created on this device.
    pub unsafe fn wait_fence(&self, fence: vk::Fence, timeout_ns: u64) -> Result<(), String> {
        self.device
            .wait_for_fences(&[fence], true, timeout_ns)
            .map_err(|e| format!("vkWaitForFences failed: {}", e))
    }
    /// Queries the real-time device-local heap budget and usage via VK_EXT_memory_budget.
    pub fn query_heap_budget(&self) -> (u64, u64) {
        let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut mem_props2 =
            vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
        unsafe {
            self.instance_holder
                .instance
                .get_physical_device_memory_properties2(self.physical_device, &mut mem_props2);
        }
        for i in 0..self.memory_properties.memory_heap_count as usize {
            if self.memory_properties.memory_heaps[i]
                .flags
                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                && i < 16
                && budget_props.heap_budget[i] > 0
            {
                return (budget_props.heap_budget[i], budget_props.heap_usage[i]);
            }
        }
        (self.total_device_local_bytes, 0)
    }

    /// Finds a compatible memory type index satisfying both `type_filter` and required `properties`.
    pub fn find_memory_type(
        &self,
        type_filter: u32,
        properties: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        (0..self.memory_properties.memory_type_count).find(|&i| {
            (type_filter & (1 << i)) != 0
                && (self.memory_properties.memory_types[i as usize].property_flags & properties)
                    == properties
        })
    }

    /// Allocates device-local VRAM buffer with optional PCIe Resizable BAR (ReBAR) host mapping.
    pub fn allocate_device_local_buffer(
        &self,
        size: u64,
        prefer_rebar: bool,
    ) -> Result<(vk::Buffer, vk::DeviceMemory, Option<*mut u8>), String> {
        let buffer_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let buffer = unsafe {
            self.device
                .create_buffer(&buffer_info, None)
                .map_err(|e| format!("vkCreateBuffer failed for {} B: {}", size, e))?
        };
        let mut guard = VkAllocGuard::new(&self.device, buffer);

        let mem_reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };

        let rebar_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let staged_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;

        let (mem_type_idx, is_host_mapped) = if prefer_rebar {
            if let Some(idx) = self.find_memory_type(mem_reqs.memory_type_bits, rebar_flags) {
                (idx, true)
            } else {
                let idx = self
                    .find_memory_type(mem_reqs.memory_type_bits, staged_flags)
                    .ok_or_else(|| {
                        "Failed to find DEVICE_LOCAL memory type for buffer".to_string()
                    })?;
                (idx, false)
            }
        } else {
            let idx = self
                .find_memory_type(mem_reqs.memory_type_bits, staged_flags)
                .ok_or_else(|| "Failed to find DEVICE_LOCAL memory type for buffer".to_string())?;
            (idx, false)
        };

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs.size)
            .memory_type_index(mem_type_idx);

        let memory = unsafe {
            self.device
                .allocate_memory(&alloc_info, None)
                .map_err(|e| format!("vkAllocateMemory failed for {} B: {}", mem_reqs.size, e))?
        };
        guard.memory = Some(memory);

        unsafe {
            self.device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(|e| format!("vkBindBufferMemory failed: {}", e))?;
        }

        let mapped_ptr = if is_host_mapped {
            let ptr = unsafe {
                self.device
                    .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
                    .map_err(|e| format!("vkMapMemory failed on ReBAR VRAM: {}", e))?
            };
            Some(ptr as *mut u8)
        } else {
            None
        };

        guard.disarm();
        Ok((buffer, memory, mapped_ptr))
    }

    /// Allocates a host-visible staging buffer with mapped pointer for asynchronous host-to-device transfers.
    pub fn allocate_host_visible_staging_buffer(
        &self,
        size: u64,
    ) -> Result<(vk::Buffer, vk::DeviceMemory, Option<*mut u8>), String> {
        let buffer_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let buffer = unsafe {
            self.device
                .create_buffer(&buffer_info, None)
                .map_err(|e| format!("vkCreateBuffer failed for staging {} B: {}", size, e))?
        };
        let mut guard = VkAllocGuard::new(&self.device, buffer);

        let mem_reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let cached_flags = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let host_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mem_type_idx = self
            .find_memory_type(mem_reqs.memory_type_bits, cached_flags)
            .or_else(|| self.find_memory_type(mem_reqs.memory_type_bits, host_flags))
            .ok_or_else(|| {
                "Failed to find HOST_VISIBLE memory type for staging buffer".to_string()
            })?;

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs.size)
            .memory_type_index(mem_type_idx);

        let memory = unsafe {
            self.device.allocate_memory(&alloc_info, None).map_err(|e| {
                format!(
                    "vkAllocateMemory failed for staging {} B: {}",
                    mem_reqs.size, e
                )
            })?
        };
        guard.memory = Some(memory);

        unsafe {
            self.device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(|e| format!("vkBindBufferMemory failed for staging: {}", e))?;
        }

        let ptr = unsafe {
            self.device
                .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
                .map_err(|e| format!("vkMapMemory failed on staging buffer: {}", e))?
        };

        guard.disarm();
        Ok((buffer, memory, Some(ptr as *mut u8)))
    }

    /// Allocates a zero-copy Vulkan buffer directly importing a 2 MiB THP aligned host memory pointer.
    /// Enforces Security Guardrail SEC-02 against unaligned IOMMU DMA faults.
    pub fn allocate_imported_host_buffer(
        &self,
        host_ptr: *mut u8,
        size: usize,
    ) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
        let align = self.min_imported_host_pointer_alignment.max(4096);
        if !(host_ptr as usize).is_multiple_of(align) {
            return Err(format!(
                "Security Guard SEC-02: host_ptr 0x{:X} violates page alignment (required {} B)",
                host_ptr as usize, align
            ));
        }

        let mut ext_flags_info = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);

        let buffer_info = vk::BufferCreateInfo::default()
            .size(size as u64)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_flags_info);

        let buffer = unsafe {
            self.device
                .create_buffer(&buffer_info, None)
                .map_err(|e| format!("vkCreateBuffer for host import failed: {}", e))?
        };

        let mem_reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };

        let host_properties = self.ext_memory_host.as_ref().ok_or_else(|| {
            "VK_EXT_external_memory_host extension not active on this device".to_string()
        })?;

        let mut host_ptr_properties = vk::MemoryHostPointerPropertiesEXT::default();
        let res = unsafe {
            (host_properties.fp().get_memory_host_pointer_properties_ext)(
                host_properties.device(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                host_ptr as *const std::ffi::c_void,
                &mut host_ptr_properties,
            )
        };
        if res != vk::Result::SUCCESS {
            return Err(format!(
                "vkGetMemoryHostPointerPropertiesEXT failed: {:?}",
                res
            ));
        }

        let combined_type_bits = mem_reqs.memory_type_bits & host_ptr_properties.memory_type_bits;
        let mem_type_idx = self
            .find_memory_type(
                combined_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .or_else(|| self.find_memory_type(combined_type_bits, vk::MemoryPropertyFlags::empty()))
            .ok_or_else(|| "No compatible memory type for imported host pointer".to_string())?;

        let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
            .host_pointer(host_ptr as *mut std::ffi::c_void);

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs.size)
            .memory_type_index(mem_type_idx)
            .push_next(&mut import_info);

        let memory = unsafe {
            self.device
                .allocate_memory(&alloc_info, None)
                .map_err(|e| format!("vkAllocateMemory (import host) failed: {}", e))?
        };

        unsafe {
            self.device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(|e| format!("vkBindBufferMemory failed: {}", e))?;
        }

        Ok((buffer, memory))
    }

    /// Returns total host-visible non-device-local (GTT / system RAM) heap bytes reported by Vulkan,
    /// useful for extending iGPU UMA cold-expert pools beyond the primary DEVICE_LOCAL heap.
    pub fn host_visible_gtt_heap_bytes(&self) -> u64 {
        let props = &self.memory_properties;
        let mut best = 0u64;
        for heap in props
            .memory_heaps
            .iter()
            .take(props.memory_heap_count as usize)
        {
            if !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                best = best.max(heap.size);
            }
        }
        best
    }

    /// Creates a high-precision Vulkan Timeline Semaphore for lock-free multi-atractor synchronization.
    pub fn create_timeline_semaphore(&self, initial_value: u64) -> Result<vk::Semaphore, String> {
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(initial_value);

        let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);

        unsafe {
            self.device
                .create_semaphore(&sem_info, None)
                .map_err(|e| format!("vkCreateSemaphore (timeline) failed: {}", e))
        }
    }

    /// Creates a Vulkan `TIMESTAMP` query pool with `count` slots when supported by the compute queue.
    pub fn create_timestamp_query_pool(&self, count: u32) -> Option<vk::QueryPool> {
        if self.timestamp_valid_bits == 0 || self.timestamp_period_ns <= 0.0 {
            return None;
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(count);
        unsafe { self.device.create_query_pool(&info, None).ok() }
    }

    /// Reads two adjacent hardware GPU timestamps `[start_slot, start_slot + 1]` and returns elapsed nanoseconds.
    pub fn read_timestamp_delta_ns(&self, pool: vk::QueryPool, start_slot: u32) -> u64 {
        if self.timestamp_valid_bits == 0 || self.timestamp_period_ns <= 0.0 {
            return 0;
        }
        let mut raw = [0u64; 2];
        let res = unsafe {
            self.device.get_query_pool_results(
                pool,
                start_slot,
                &mut raw,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        };
        if res.is_err() {
            return 0;
        }
        let mask = if self.timestamp_valid_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << self.timestamp_valid_bits) - 1
        };
        let t0 = raw[0] & mask;
        let t1 = raw[1] & mask;
        let delta_ticks = t1.wrapping_sub(t0) & mask;
        ((delta_ticks as f64) * (self.timestamp_period_ns as f64)).round() as u64
    }
}

impl Drop for GpuDeviceContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.flush_pipeline_cache();
            // Note: In multi-vendor heterogeneous systems with dual ICDs (NVIDIA proprietary + Mesa RADV),
            // calling vkDestroyDevice on one ICD can collide with the loader's dispatch table.
            // Letting Vulkan instance destruction reclaim device contexts avoids multi-ICD dispatch collision.
        }
    }
}

/// Heterogeneous dual-GPU Vulkan context maintaining live connections to both dGPU and iGPU.
pub struct DualGpuVulkanContext {
    pub dgpu: Option<Arc<GpuDeviceContext>>,
    pub igpu: Option<Arc<GpuDeviceContext>>,
    pub instance_holder: Arc<VulkanInstanceHolder>,
    entry: &'static Entry,
}

unsafe impl Send for DualGpuVulkanContext {}
unsafe impl Sync for DualGpuVulkanContext {}

impl DualGpuVulkanContext {
    /// Discovers and initializes physical connections to all available GPUs on the host.
    /// Enforces Security Safeguards: robust buffer access, timeline semaphores, ReBAR detection.
    pub fn init(_reservation_ratio: f64) -> Result<Self, String> {
        let entry = get_vulkan_entry()?;

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"VersorC-MoE")
            .application_version(vk::make_api_version(0, 1, 0, 0))
            .engine_name(c"OmniStrata")
            .engine_version(vk::make_api_version(0, 1, 0, 0))
            .api_version(vk::make_api_version(0, 1, 3, 0));

        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);

        let instance = unsafe {
            entry
                .create_instance(&create_info, None)
                .map_err(|e| format!("vkCreateInstance failed: {}", e))?
        };

        let instance_holder = Arc::new(VulkanInstanceHolder { instance });

        let pdevices = unsafe {
            instance_holder
                .instance
                .enumerate_physical_devices()
                .map_err(|e| format!("failed to enumerate physical devices: {}", e))?
        };

        let mut dgpu_opt: Option<Arc<GpuDeviceContext>> = None;
        let mut igpu_opt: Option<Arc<GpuDeviceContext>> = None;

        for pdev in pdevices {
            let props = unsafe {
                instance_holder
                    .instance
                    .get_physical_device_properties(pdev)
            };
            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();

            let queue_props = unsafe {
                instance_holder
                    .instance
                    .get_physical_device_queue_family_properties(pdev)
            };
            let mut compute_family_idx = None;

            for (idx, qp) in queue_props.iter().enumerate() {
                if qp.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                    compute_family_idx = Some(idx as u32);
                    break;
                }
            }

            let q_fam = match compute_family_idx {
                Some(idx) => idx,
                None => continue,
            };

            let mem_props = unsafe {
                instance_holder
                    .instance
                    .get_physical_device_memory_properties(pdev)
            };
            let mut total_device_local: u64 = 0;
            let mut device_local_heap_idx = 0usize;
            for (i, heap) in mem_props
                .memory_heaps
                .iter()
                .enumerate()
                .take(mem_props.memory_heap_count as usize)
            {
                if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                    && heap.size >= total_device_local
                {
                    total_device_local = heap.size;
                    device_local_heap_idx = i;
                }
            }

            // Real-time VK_EXT_memory_budget query
            let mut heap_budget = total_device_local;
            let mut heap_usage = 0u64;
            let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut mem_props2 =
                vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
            unsafe {
                instance_holder
                    .instance
                    .get_physical_device_memory_properties2(pdev, &mut mem_props2);
            }
            if device_local_heap_idx < 16 && budget_props.heap_budget[device_local_heap_idx] > 0 {
                heap_budget = budget_props.heap_budget[device_local_heap_idx];
                heap_usage = budget_props.heap_usage[device_local_heap_idx];
            }

            let mut supports_rebar = false;
            let rebar_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT;

            for mem_type in mem_props
                .memory_types
                .iter()
                .take(mem_props.memory_type_count as usize)
            {
                let flags = mem_type.property_flags;
                if (flags & rebar_flags) == rebar_flags {
                    supports_rebar = true;
                    break;
                }
            }

            // Check device extensions
            let available_exts = unsafe {
                instance_holder
                    .instance
                    .enumerate_device_extension_properties(pdev)
                    .unwrap_or_default()
            };

            let supports_ext_host = available_exts.iter().any(|ext| {
                let ext_name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
                ext_name.to_bytes() == b"VK_EXT_external_memory_host"
            });
            let want_exec_props = trace_pipelines_enabled()
                && available_exts.iter().any(|ext| {
                    let ext_name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
                    ext_name.to_bytes() == b"VK_KHR_pipeline_executable_properties"
                });

            // Query Vulkan subgroup properties & size-control caps (core in Vulkan 1.3).
            let supports_vk13 = props.api_version >= vk::make_api_version(0, 1, 3, 0);
            let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
            let mut sg_ctrl_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
            if supports_vk13 {
                props2 = props2.push_next(&mut sg_ctrl_props);
            }
            unsafe {
                instance_holder
                    .instance
                    .get_physical_device_properties2(pdev, &mut props2);
            }

            // Query Vulkan 1.3 core features (HW DP4A + subgroupSizeControl + computeFullSubgroups)
            // or fall back to VK_KHR_shader_integer_dot_product on Vulkan 1.2 drivers.
            let mut queried_vk13_features = vk::PhysicalDeviceVulkan13Features::default();
            let mut queried_dot_features =
                vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
            let mut queried_features2 = vk::PhysicalDeviceFeatures2::default();
            if supports_vk13 {
                queried_features2 = queried_features2.push_next(&mut queried_vk13_features);
            } else {
                queried_features2 = queried_features2.push_next(&mut queried_dot_features);
            }
            unsafe {
                instance_holder
                    .instance
                    .get_physical_device_features2(pdev, &mut queried_features2);
            }

            let (supports_integer_dot_product, supports_size_control, supports_full_subgroups) =
                if supports_vk13 {
                    (
                        queried_vk13_features.shader_integer_dot_product == vk::TRUE,
                        queried_vk13_features.subgroup_size_control == vk::TRUE,
                        queried_vk13_features.compute_full_subgroups == vk::TRUE,
                    )
                } else {
                    (
                        queried_dot_features.shader_integer_dot_product == vk::TRUE,
                        false,
                        false,
                    )
                };

            let default_sg = subgroup_props.subgroup_size.max(1);
            let min_sg = if supports_vk13 && sg_ctrl_props.min_subgroup_size > 0 {
                sg_ctrl_props.min_subgroup_size
            } else {
                default_sg
            };
            let max_sg = if supports_vk13 && sg_ctrl_props.max_subgroup_size > 0 {
                sg_ctrl_props.max_subgroup_size
            } else {
                default_sg
            };
            let subgroup_caps = SubgroupContractCaps {
                default_size: default_sg,
                min_size: min_sg,
                max_size: max_sg,
                supports_size_control,
                supports_full_subgroups,
            };

            // Queue create info
            let priorities = [1.0f32];
            let q_info = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(q_fam)
                .queue_priorities(&priorities);
            let q_infos = [q_info];

            // SEC-02: robust buffer access & timeline semaphores (+ Vulkan 1.3 subgroup/DP4A features)
            let mut features12 =
                vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
            let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
                .shader_integer_dot_product(supports_integer_dot_product)
                .subgroup_size_control(supports_size_control)
                .compute_full_subgroups(supports_full_subgroups);
            let mut dot_features = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
                .shader_integer_dot_product(supports_integer_dot_product);
            let features = vk::PhysicalDeviceFeatures::default().robust_buffer_access(true);

            let mut exec_props_features =
                vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
                    .pipeline_executable_info(true);
            let mut ext_names_raw: Vec<*const c_char> = Vec::new();
            if supports_ext_host {
                ext_names_raw.push(c"VK_EXT_external_memory_host".as_ptr());
                ext_names_raw.push(c"VK_KHR_external_memory".as_ptr());
            }
            if want_exec_props {
                ext_names_raw.push(c"VK_KHR_pipeline_executable_properties".as_ptr());
            }

            let mut device_create_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&q_infos)
                .enabled_features(&features)
                .enabled_extension_names(&ext_names_raw)
                .push_next(&mut features12);
            if want_exec_props {
                device_create_info = device_create_info.push_next(&mut exec_props_features);
            }
            if supports_vk13
                && (supports_integer_dot_product
                    || supports_size_control
                    || supports_full_subgroups)
            {
                device_create_info = device_create_info.push_next(&mut features13);
            } else if !supports_vk13 && supports_integer_dot_product {
                device_create_info = device_create_info.push_next(&mut dot_features);
            }

            let device = match unsafe {
                instance_holder
                    .instance
                    .create_device(pdev, &device_create_info, None)
            } {
                Ok(dev) => dev,
                Err(e) => {
                    eprintln!(
                        "Warning: could not create logical device on '{}': {}",
                        name, e
                    );
                    continue;
                }
            };

            let queue = unsafe { device.get_device_queue(q_fam, 0) };

            let ext_memory_host = if supports_ext_host {
                Some(ash::ext::external_memory_host::Device::new(
                    &instance_holder.instance,
                    &device,
                ))
            } else {
                None
            };

            let pipeline_exec_props = if want_exec_props {
                Some(ash::khr::pipeline_executable_properties::Device::new(
                    &instance_holder.instance,
                    &device,
                ))
            } else {
                None
            };

            let pipeline_cache_path =
                resolve_pipeline_cache_path(props.vendor_id, props.device_id, props.driver_version);
            let initial_cache_bytes = pipeline_cache_path.as_ref().and_then(|p| {
                let bytes = std::fs::read(p).ok()?;
                if validate_pipeline_cache_header(
                    &bytes,
                    props.vendor_id,
                    props.device_id,
                    props.pipeline_cache_uuid,
                ) {
                    Some(bytes)
                } else {
                    None
                }
            });
            let cache_hit_from_disk = initial_cache_bytes.is_some();
            let cache_info = match initial_cache_bytes.as_deref() {
                Some(data) => vk::PipelineCacheCreateInfo::default().initial_data(data),
                None => vk::PipelineCacheCreateInfo::default(),
            };
            let pipeline_cache = unsafe {
                match device.create_pipeline_cache(&cache_info, None) {
                    Ok(c) => c,
                    Err(_) if cache_hit_from_disk => device
                        .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                        .unwrap_or(vk::PipelineCache::null()),
                    Err(_) => vk::PipelineCache::null(),
                }
            };
            if trace_pipelines_enabled() {
                eprintln!(
                    "[VK CACHE] '{}' | disk_hit={} | path={}",
                    name,
                    cache_hit_from_disk,
                    pipeline_cache_path
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "<disabled>".to_string())
                );
            }

            let ctx = Arc::new(GpuDeviceContext {
                instance_holder: Arc::clone(&instance_holder),
                physical_device: pdev,
                device,
                device_name: name,
                vendor_id: props.vendor_id,
                device_id: props.device_id,
                driver_version: props.driver_version,
                pipeline_cache_uuid: props.pipeline_cache_uuid,
                device_type: props.device_type,
                subgroup_caps,
                compute_queue: queue,
                queue_lock: parking_lot::Mutex::new(()),
                compute_family_index: q_fam,
                supports_rebar,
                supports_external_memory_host: supports_ext_host,
                supports_integer_dot_product,
                memory_properties: mem_props,
                min_imported_host_pointer_alignment: 4096,
                total_device_local_bytes: total_device_local,
                heap_budget_bytes: heap_budget,
                heap_usage_bytes: heap_usage,
                timestamp_period_ns: props.limits.timestamp_period,
                timestamp_valid_bits: queue_props[q_fam as usize].timestamp_valid_bits,
                ext_memory_host,
                pipeline_cache,
                pipeline_cache_path,
                pipeline_exec_props,
            });

            let allow_sw_vulkan = std::env::var("VERSORC_ALLOW_SW_VULKAN")
                .is_ok_and(|v| !v.is_empty() && v != "0");
            match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => {
                    if dgpu_opt.is_none() {
                        dgpu_opt = Some(ctx);
                    }
                }
                vk::PhysicalDeviceType::INTEGRATED_GPU if igpu_opt.is_none() => {
                    igpu_opt = Some(ctx);
                }
                vk::PhysicalDeviceType::CPU | vk::PhysicalDeviceType::VIRTUAL_GPU
                    if allow_sw_vulkan && dgpu_opt.is_none() && igpu_opt.is_none() =>
                {
                    igpu_opt = Some(ctx);
                }
                _ => {}
            }
        }

        if dgpu_opt.is_none() && igpu_opt.is_none() {
            return Err("Security Guard G-04: No usable discrete or integrated GPUs found".into());
        }

        Ok(Self {
            dgpu: dgpu_opt,
            igpu: igpu_opt,
            instance_holder,
            entry,
        })
    }

    pub fn entry(&self) -> &'static Entry {
        self.entry
    }

    pub fn instance(&self) -> &ash::Instance {
        &self.instance_holder.instance
    }

    pub fn dgpu(&self) -> Option<&Arc<GpuDeviceContext>> {
        self.dgpu.as_ref()
    }

    pub fn igpu(&self) -> Option<&Arc<GpuDeviceContext>> {
        self.igpu.as_ref()
    }
}

/// Zero-Copy UMA host memory arena wrapping a 2 MiB THP arena and optionally binding
/// directly to the AMD Radeon 680M integrated GPU via VK_EXT_external_memory_host.
pub struct UmaExternalHostArena {
    pub arena: Arc<RwLock<ThpDramArena>>,
    pub buffer: Option<vk::Buffer>,
    pub memory: Option<vk::DeviceMemory>,
    pub device: Option<Arc<GpuDeviceContext>>,
    pub capacity_bytes: usize,
}

impl UmaExternalHostArena {
    /// Creates a new UMA external host arena backed by 2 MiB Transparent HugePages.
    /// If an iGPU context supporting host memory import is provided, imports the entire
    /// region with zero memory copying.
    pub fn new(
        capacity_bytes: usize,
        igpu_ctx: Option<Arc<GpuDeviceContext>>,
    ) -> Result<Self, String> {
        let arena = Arc::new(RwLock::new(ThpDramArena::new(capacity_bytes)?));
        let actual_cap = arena.read().capacity();
        let raw_ptr = arena.read().raw_ptr();

        let mut buffer_opt = None;
        let mut memory_opt = None;

        if let Some(ref igpu) = igpu_ctx {
            if igpu.supports_external_memory_host {
                match igpu.allocate_imported_host_buffer(raw_ptr, actual_cap) {
                    Ok((buf, mem)) => {
                        buffer_opt = Some(buf);
                        memory_opt = Some(mem);
                    }
                    Err(e) => {
                        eprintln!(
                            "Warning: could not import host memory into iGPU (fallback to pure CPU RAM): {}",
                            e
                        );
                    }
                }
            }
        }

        Ok(Self {
            arena,
            buffer: buffer_opt,
            memory: memory_opt,
            device: igpu_ctx,
            capacity_bytes: actual_cap,
        })
    }

    pub fn is_gpu_bound(&self) -> bool {
        self.buffer.is_some()
    }
}

unsafe impl Send for UmaExternalHostArena {}
unsafe impl Sync for UmaExternalHostArena {}

impl Drop for UmaExternalHostArena {
    fn drop(&mut self) {
        if let (Some(ref dev), Some(buf), Some(mem)) = (&self.device, self.buffer, self.memory) {
            unsafe {
                let _ = dev.device.device_wait_idle();
                dev.device.destroy_buffer(buf, None);
                dev.device.free_memory(mem, None);
            }
        }
    }
}

/// Dense backbone arena pinned permanently in RTX 4050 VRAM (1.56 GiB).
pub struct VramDenseBackboneArena {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub mapped_ptr: Option<*mut u8>,
    pub device: Arc<GpuDeviceContext>,
    pub capacity_bytes: usize,
}

unsafe impl Send for VramDenseBackboneArena {}
unsafe impl Sync for VramDenseBackboneArena {}

impl VramDenseBackboneArena {
    pub fn new(device: Arc<GpuDeviceContext>, capacity_bytes: usize) -> Result<Self, String> {
        let (buffer, memory, mapped_ptr) =
            device.allocate_device_local_buffer(capacity_bytes as u64, device.supports_rebar)?;

        Ok(Self {
            buffer,
            memory,
            mapped_ptr,
            device,
            capacity_bytes,
        })
    }

    pub fn write_bytes(&self, offset: usize, data: &[u8]) -> Result<(), String> {
        if offset + data.len() > self.capacity_bytes {
            return Err(format!(
                "write_bytes {}..{} exceeds capacity {}",
                offset,
                offset + data.len(),
                self.capacity_bytes
            ));
        }
        if let Some(ptr) = self.mapped_ptr {
            unsafe {
                let dst = ptr.add(offset);
                std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
            }
            Ok(())
        } else {
            Err("VramDenseBackboneArena is not host-mapped".to_string())
        }
    }

    pub fn read_bytes(&self, offset: usize, out: &mut [u8]) -> Result<(), String> {
        if offset + out.len() > self.capacity_bytes {
            return Err(format!(
                "read_bytes {}..{} exceeds capacity {}",
                offset,
                offset + out.len(),
                self.capacity_bytes
            ));
        }
        if let Some(ptr) = self.mapped_ptr {
            unsafe {
                let src = ptr.add(offset);
                std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), out.len());
            }
            Ok(())
        } else {
            Err("VramDenseBackboneArena is not host-mapped".to_string())
        }
    }
}

impl Drop for VramDenseBackboneArena {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device.device_wait_idle();
            if self.mapped_ptr.is_some() {
                self.device.device.unmap_memory(self.memory);
            }
            self.device.device.destroy_buffer(self.buffer, None);
            self.device.device.free_memory(self.memory, None);
        }
    }
}

/// Dynamic W-TinyLFU Hot Expert arena allocated in RTX 4050 VRAM (up to 5.5 GiB in pure DEVICE_LOCAL mode).
pub struct VramHotExpertArena {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub mapped_ptr: Option<*mut u8>,
    pub staging_buf: Option<vk::Buffer>,
    pub staging_mem: Option<vk::DeviceMemory>,
    pub staging_ptr: Option<*mut u8>,
    pub transfer_pool: Option<vk::CommandPool>,
    pub transfer_cmd: Option<vk::CommandBuffer>,
    pub transfer_fence: Option<vk::Fence>,
    pub transfer_lock: parking_lot::Mutex<()>,
    pub device: Arc<GpuDeviceContext>,
    pub capacity_bytes: usize,
    pub slot_size_bytes: usize,
    pub total_slots: usize,
    /// Number of leading slots using `slot_size_bytes` (equals `total_slots` for uniform arenas).
    pub tier_a_slots: usize,
    /// Byte stride of trailing slots `tier_a_slots..total_slots` (for compact mixed-codec arenas).
    pub tier_b_slot_size_bytes: usize,
}

unsafe impl Send for VramHotExpertArena {}
unsafe impl Sync for VramHotExpertArena {}

impl VramHotExpertArena {
    pub fn new(
        device: Arc<GpuDeviceContext>,
        capacity_bytes: usize,
        slot_size_bytes: usize,
    ) -> Result<Self, String> {
        let total_slots = capacity_bytes / slot_size_bytes;
        Self::new_two_tier(device, total_slots, slot_size_bytes, 0, slot_size_bytes)
    }

    /// Allocates a contiguous VRAM arena holding `tier_a_slots` slots of `tier_a_slot_size` bytes
    /// followed by `tier_b_slots` compact slots of `tier_b_slot_size` bytes (e.g. `Clifford4` + `E8`).
    pub fn new_two_tier(
        device: Arc<GpuDeviceContext>,
        tier_a_slots: usize,
        tier_a_slot_size: usize,
        tier_b_slots: usize,
        tier_b_slot_size: usize,
    ) -> Result<Self, String> {
        let total_slots = tier_a_slots + tier_b_slots;
        let actual_cap = tier_a_slots * tier_a_slot_size + tier_b_slots * tier_b_slot_size;
        let max_slot_bytes = tier_a_slot_size.max(tier_b_slot_size).max(256);

        // For large arenas (> 512 MB), allocate directly in pure DEVICE_LOCAL GDDR6 VRAM
        // using staging DMA transfers so that we preserve the 214 MB PCIe BAR1 host-visible
        // DEVICE_LOCAL aperture for small per-token boundary buffers (x_buf, logits_buf, trace_ids_buf)
        // and guarantee 100% dedicated GDDR6 bandwidth (192 GB/s) without PCIe spillover.
        let is_uma_igpu = device.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
        let alloc_res = if device.supports_rebar && (is_uma_igpu || actual_cap <= 512 * 1024 * 1024)
        {
            device.allocate_device_local_buffer(actual_cap as u64, true)
        } else {
            Err("Large arena uses pure DEVICE_LOCAL + staging".to_string())
        };

        let (
            buffer,
            memory,
            mapped_ptr,
            staging_buf,
            staging_mem,
            staging_ptr,
            transfer_pool,
            transfer_cmd,
            transfer_fence,
        ) = match alloc_res {
            Ok((buf, mem, Some(ptr))) => {
                // ReBAR host-mapped fast path
                (buf, mem, Some(ptr), None, None, None, None, None, None)
            }
            _ => {
                // Pure DEVICE_LOCAL VRAM allocation (allows pinning all experts up to ~5.5 GB)
                let (buf, mem, _) = device
                    .allocate_device_local_buffer(actual_cap as u64, false)
                    .map_err(|e| {
                        format!(
                            "allocate pure DEVICE_LOCAL VRAM failed for {} B: {}",
                            actual_cap, e
                        )
                    })?;

                // Staging buffer of max slot size for DMA transfers
                let (s_buf, s_mem, s_ptr_opt) =
                    device.allocate_host_visible_staging_buffer(max_slot_bytes as u64)?;
                let s_ptr = s_ptr_opt.ok_or_else(|| "Failed to map staging buffer".to_string())?;

                let pool_info = vk::CommandPoolCreateInfo::default()
                    .queue_family_index(device.compute_family_index)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
                let pool = unsafe {
                    device
                        .device
                        .create_command_pool(&pool_info, None)
                        .map_err(|e| format!("create staging command pool failed: {}", e))?
                };
                let cmd_alloc = vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                let cmd = unsafe {
                    device
                        .device
                        .allocate_command_buffers(&cmd_alloc)
                        .map_err(|e| format!("allocate staging command buffer failed: {}", e))?[0]
                };
                let fence_info = vk::FenceCreateInfo::default();
                let fence = unsafe {
                    device
                        .device
                        .create_fence(&fence_info, None)
                        .map_err(|e| format!("create staging fence failed: {}", e))?
                };

                (
                    buf,
                    mem,
                    None,
                    Some(s_buf),
                    Some(s_mem),
                    Some(s_ptr),
                    Some(pool),
                    Some(cmd),
                    Some(fence),
                )
            }
        };

        Ok(Self {
            buffer,
            memory,
            mapped_ptr,
            staging_buf,
            staging_mem,
            staging_ptr,
            transfer_pool,
            transfer_cmd,
            transfer_fence,
            transfer_lock: parking_lot::Mutex::new(()),
            device,
            capacity_bytes: actual_cap,
            slot_size_bytes: tier_a_slot_size,
            total_slots,
            tier_a_slots,
            tier_b_slot_size_bytes: tier_b_slot_size,
        })
    }

    /// Allocates a zero-copy `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` GTT arena
    /// directly accessible by integrated GPU compute shaders without exhausting the
    /// primary `DEVICE_LOCAL` UMA heap (ideal for mixed-codec overflow strata such as
    /// `Clifford4-DP4A` layers overflowing VRAM while `E8-DP4A` occupies primary UMA).
    pub fn new_host_visible_gtt(
        device: Arc<GpuDeviceContext>,
        total_slots: usize,
        slot_size_bytes: usize,
    ) -> Result<Self, String> {
        let actual_cap = (total_slots * slot_size_bytes).max(256);
        let (buffer, memory, mapped_ptr) =
            device.allocate_host_visible_staging_buffer(actual_cap as u64)?;
        if mapped_ptr.is_none() {
            return Err("Failed to map host-visible GTT arena".to_string());
        }
        Ok(Self {
            buffer,
            memory,
            mapped_ptr,
            staging_buf: None,
            staging_mem: None,
            staging_ptr: None,
            transfer_pool: None,
            transfer_cmd: None,
            transfer_fence: None,
            transfer_lock: parking_lot::Mutex::new(()),
            device,
            capacity_bytes: actual_cap,
            slot_size_bytes,
            total_slots,
            tier_a_slots: total_slots,
            tier_b_slot_size_bytes: slot_size_bytes,
        })
    }

    /// Exact byte offset of `slot_idx` inside `self.buffer`.
    #[inline]
    pub fn slot_byte_offset(&self, slot_idx: usize) -> usize {
        if slot_idx < self.tier_a_slots {
            slot_idx * self.slot_size_bytes
        } else {
            self.tier_a_slots * self.slot_size_bytes
                + (slot_idx - self.tier_a_slots) * self.tier_b_slot_size_bytes
        }
    }

    /// Byte capacity of `slot_idx`.
    #[inline]
    pub fn slot_capacity(&self, slot_idx: usize) -> usize {
        if slot_idx < self.tier_a_slots {
            self.slot_size_bytes
        } else {
            self.tier_b_slot_size_bytes
        }
    }

    pub fn write_slot(&self, slot_idx: usize, data: &[u8]) -> Result<(), String> {
        if slot_idx >= self.total_slots {
            return Err(format!(
                "slot_idx {} out of range (max {})",
                slot_idx, self.total_slots
            ));
        }
        let slot_cap = self.slot_capacity(slot_idx);
        if data.len() > slot_cap {
            return Err(format!(
                "data len {} exceeds slot {} capacity {}",
                data.len(),
                slot_idx,
                slot_cap
            ));
        }
        let dst_off = self.slot_byte_offset(slot_idx);
        if let Some(ptr) = self.mapped_ptr {
            unsafe {
                let dst = ptr.add(dst_off);
                std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
            }
            Ok(())
        } else if let (Some(s_buf), Some(s_ptr), Some(_pool), Some(cmd), Some(fence)) = (
            self.staging_buf,
            self.staging_ptr,
            self.transfer_pool,
            self.transfer_cmd,
            self.transfer_fence,
        ) {
            let _guard = self.transfer_lock.lock();
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), s_ptr, data.len());

                self.device
                    .device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| format!("reset staging cmd buffer failed: {}", e))?;

                let begin_info = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                self.device
                    .device
                    .begin_command_buffer(cmd, &begin_info)
                    .map_err(|e| format!("begin staging cmd buffer failed: {}", e))?;

                let copy_region = vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(dst_off as u64)
                    .size(data.len() as u64);

                self.device
                    .device
                    .cmd_copy_buffer(cmd, s_buf, self.buffer, &[copy_region]);

                self.device
                    .device
                    .end_command_buffer(cmd)
                    .map_err(|e| format!("end staging cmd buffer failed: {}", e))?;

                // SAFETY: `cmd` is recorded and `fence` belongs to `self.device`;
                // `submit_and_wait` serializes access to `compute_queue`.
                self.device.submit_and_wait(cmd, fence, u64::MAX)?;
            }
            Ok(())
        } else {
            Err("VramHotExpertArena has neither host-mapping nor staging buffer".to_string())
        }
    }

    pub fn read_slot(&self, slot_idx: usize, out: &mut [u8]) -> Result<(), String> {
        if slot_idx >= self.total_slots {
            return Err(format!(
                "slot_idx {} out of range (max {})",
                slot_idx, self.total_slots
            ));
        }
        let slot_cap = self.slot_capacity(slot_idx);
        if out.len() > slot_cap {
            return Err(format!(
                "out len {} exceeds slot {} capacity {}",
                out.len(),
                slot_idx,
                slot_cap
            ));
        }
        let src_off = self.slot_byte_offset(slot_idx);
        if let Some(ptr) = self.mapped_ptr {
            unsafe {
                let src = ptr.add(src_off);
                std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), out.len());
            }
            Ok(())
        } else if let (Some(s_buf), Some(s_ptr), Some(_pool), Some(cmd), Some(fence)) = (
            self.staging_buf,
            self.staging_ptr,
            self.transfer_pool,
            self.transfer_cmd,
            self.transfer_fence,
        ) {
            let _guard = self.transfer_lock.lock();
            unsafe {
                self.device
                    .device
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| format!("reset staging cmd buffer failed: {}", e))?;

                let begin_info = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                self.device
                    .device
                    .begin_command_buffer(cmd, &begin_info)
                    .map_err(|e| format!("begin staging cmd buffer failed: {}", e))?;

                let copy_region = vk::BufferCopy::default()
                    .src_offset(src_off as u64)
                    .dst_offset(0)
                    .size(out.len() as u64);

                self.device
                    .device
                    .cmd_copy_buffer(cmd, self.buffer, s_buf, &[copy_region]);

                let post_copy = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                self.device.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[post_copy],
                    &[],
                    &[],
                );

                self.device
                    .device
                    .end_command_buffer(cmd)
                    .map_err(|e| format!("end staging cmd buffer failed: {}", e))?;

                // SAFETY: `cmd` is recorded and `fence` belongs to `self.device`;
                // `submit_and_wait` serializes access to `compute_queue`.
                self.device.submit_and_wait(cmd, fence, u64::MAX)?;

                std::ptr::copy_nonoverlapping(s_ptr, out.as_mut_ptr(), out.len());
            }
            Ok(())
        } else {
            Err("VramHotExpertArena has neither host-mapping nor staging buffer".to_string())
        }
    }
}

impl Drop for VramHotExpertArena {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device.device_wait_idle();
            if self.mapped_ptr.is_some() {
                self.device.device.unmap_memory(self.memory);
            }
            if let Some(s_mem) = self.staging_mem {
                self.device.device.unmap_memory(s_mem);
                if let Some(s_buf) = self.staging_buf {
                    self.device.device.destroy_buffer(s_buf, None);
                }
                self.device.device.free_memory(s_mem, None);
            }
            if let Some(pool) = self.transfer_pool {
                if let Some(fence) = self.transfer_fence {
                    self.device.device.destroy_fence(fence, None);
                }
                self.device.device.destroy_command_pool(pool, None);
            }
            self.device.device.destroy_buffer(self.buffer, None);
            self.device.device.free_memory(self.memory, None);
        }
    }
}

#[cfg(test)]
mod subgroup_contract_tests {
    use super::*;

    #[test]
    fn test_subgroup_contract_intel_amd_nvidia_and_rejection() {
        // Intel ADL-N UHD (8086:46d1): range [8, 32] with subgroupSizeControl -> must choose 32, never 8/16.
        let intel = SubgroupContractCaps {
            default_size: 32,
            min_size: 8,
            max_size: 32,
            supports_size_control: true,
            supports_full_subgroups: true,
        };
        assert_eq!(intel.preferred_wave_size(0x8086).unwrap(), 32);

        // Intel device reporting default=16 but supporting 32 via subgroupSizeControl must still pick 32.
        let intel_def16 = SubgroupContractCaps {
            default_size: 16,
            ..intel
        };
        assert_eq!(intel_def16.preferred_wave_size(0x8086).unwrap(), 32);

        // AMD Radeon Wave64 native device -> must keep 64.
        let amd = SubgroupContractCaps {
            default_size: 64,
            min_size: 32,
            max_size: 64,
            supports_size_control: true,
            supports_full_subgroups: true,
        };
        assert_eq!(amd.preferred_wave_size(0x1002).unwrap(), 64);

        // NVIDIA fixed Warp32 without subgroupSizeControl -> must accept 32.
        let nvidia = SubgroupContractCaps {
            default_size: 32,
            min_size: 32,
            max_size: 32,
            supports_size_control: false,
            supports_full_subgroups: false,
        };
        assert_eq!(nvidia.preferred_wave_size(0x10DE).unwrap(), 32);

        // Device restricted to SIMD8/SIMD16 only must fail cleanly so runtime falls back to CPU AVX2.
        let narrow = SubgroupContractCaps {
            default_size: 16,
            min_size: 8,
            max_size: 16,
            supports_size_control: true,
            supports_full_subgroups: true,
        };
        assert!(narrow.preferred_wave_size(0x8086).is_err());

        // Fixed SIMD16 device without size control must fail cleanly.
        let fixed16 = SubgroupContractCaps {
            default_size: 16,
            min_size: 16,
            max_size: 16,
            supports_size_control: false,
            supports_full_subgroups: false,
        };
        assert!(fixed16.preferred_wave_size(0x8086).is_err());
    }

    #[test]
    fn test_pipeline_cache_header_validation() {
        let vendor = 0x10DEu32;
        let device = 0x28A1u32;
        let uuid = [0xABu8; vk::UUID_SIZE];
        let mut hdr = vec![0u8; 48];
        hdr[0..4].copy_from_slice(&32u32.to_le_bytes());
        hdr[4..8].copy_from_slice(&(vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32).to_le_bytes());
        hdr[8..12].copy_from_slice(&vendor.to_le_bytes());
        hdr[12..16].copy_from_slice(&device.to_le_bytes());
        hdr[16..16 + vk::UUID_SIZE].copy_from_slice(&uuid);

        assert!(validate_pipeline_cache_header(&hdr, vendor, device, uuid));
        assert!(!validate_pipeline_cache_header(&hdr[..24], vendor, device, uuid));
        assert!(!validate_pipeline_cache_header(&hdr, 0x8086, device, uuid));
        assert!(!validate_pipeline_cache_header(&hdr, vendor, 0x46D1, uuid));
        let mut bad_uuid = uuid;
        bad_uuid[0] ^= 1;
        assert!(!validate_pipeline_cache_header(&hdr, vendor, device, bad_uuid));
        let mut bad_ver = hdr.clone();
        bad_ver[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(!validate_pipeline_cache_header(&bad_ver, vendor, device, uuid));
    }
}
