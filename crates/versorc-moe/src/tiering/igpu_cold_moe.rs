// ============================================================================
// VERSORC-TIERING: STRATA ENGINE v2 — INTEGRATED GPU UMA COLD-EXPERT PIPELINE
// License: Apache-2.0
//
// Heterogeneous Dual-GPU Co-Execution:
// While the Discrete GPU (e.g. NVIDIA RTX 4050, GDDR6) executes Attention,
// KV-Cache, Router, Hot VRAM Experts, and LM Head inside `VramFullModelPipeline`,
// this pipeline runs DRAM-offloaded cold experts directly on the Integrated GPU
// (e.g. AMD Radeon 680M / RADV UMA, direct DDR5 @ ~32 GB/s with HW DP4A) in
// parallel with zero PCIe weight paging.
// ============================================================================

use crate::tiering::tri_attractor::{
    clifford3_dyadic_block_size, record_dyadic_fwht_dispatches_batched, DyadicFwhtPushConstants,
    DYADIC_FWHT_SPV,
};
use crate::tiering::vram_ash::{GpuDeviceContext, OwnedVkBuffer, VramHotExpertArena};
use crate::tiering::vram_full_model::{
    build_rademacher_sign_mask, MoeBatchedPushConstants, ResidualReduceTopkPushConstants,
    SiluMulFwhtPushConstants, MAX_PREFILL_BATCH, SLOT_OFFLOAD_SENTINEL,
};
use crate::tiering::vulkan_dense::{SiluMulPushConstants, SILU_MUL_SPV};
use ash::vk;
use parking_lot::{Mutex, RwLock};
use std::sync::Arc;

const MOE_GATE_UP_BATCHED_SPV: &[u8] = include_bytes!("../../shaders/moe_gate_up_batched.spv");
const MOE_DOWN_BATCHED_SPV: &[u8] = include_bytes!("../../shaders/moe_down_batched.spv");
const CLIFFORD3_MOE_GATE_UP_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_moe_gate_up_batched.spv");
const CLIFFORD3_MOE_DOWN_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_moe_down_batched.spv");
const CLIFFORD3_G64_MOE_GATE_UP_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_g64_moe_gate_up_batched.spv");
const CLIFFORD3_G64_MOE_DOWN_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_g64_moe_down_batched.spv");
const CLIFFORD4_DP4A_MOE_GATE_UP_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_dp4a_moe_gate_up_batched.spv");
const CLIFFORD4_DP4A_MOE_DOWN_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_dp4a_moe_down_batched.spv");
const CLIFFORD4_FP32_MOE_GATE_UP_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_fp32_moe_gate_up_batched.spv");
const CLIFFORD4_FP32_MOE_DOWN_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_fp32_moe_down_batched.spv");
const E8_DP4A_MOE_GATE_UP_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/e8_dp4a_moe_gate_up_batched.spv");
const E8_DP4A_MOE_DOWN_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/e8_dp4a_moe_down_batched.spv");
const E8_FP32_MOE_GATE_UP_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/e8_fp32_moe_gate_up_batched.spv");
const E8_FP32_MOE_DOWN_BATCHED_SPV: &[u8] =
    include_bytes!("../../shaders/e8_fp32_moe_down_batched.spv");
const E8_DP4A_MOE_GROUPED_GATE_UP_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/e8_dp4a_moe_grouped_gate_up_gemm.spv");
const E8_DP4A_MOE_GROUPED_DOWN_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/e8_dp4a_moe_grouped_down_gemm.spv");
const E8_FP32_MOE_GROUPED_GATE_UP_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/e8_fp32_moe_grouped_gate_up_gemm.spv");
const E8_FP32_MOE_GROUPED_DOWN_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/e8_fp32_moe_grouped_down_gemm.spv");
const MOE_GROUPED_GATE_UP_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/moe_grouped_gate_up_gemm.spv");
const MOE_GROUPED_DOWN_GEMM_SPV: &[u8] = include_bytes!("../../shaders/moe_grouped_down_gemm.spv");
const CLIFFORD3_MOE_GROUPED_GATE_UP_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_moe_grouped_gate_up_gemm.spv");
const CLIFFORD3_MOE_GROUPED_DOWN_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_moe_grouped_down_gemm.spv");
const CLIFFORD3_G64_MOE_GROUPED_GATE_UP_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_g64_moe_grouped_gate_up_gemm.spv");
const CLIFFORD3_G64_MOE_GROUPED_DOWN_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/clifford3_g64_moe_grouped_down_gemm.spv");
const CLIFFORD4_DP4A_MOE_GROUPED_GATE_UP_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_dp4a_moe_grouped_gate_up_gemm.spv");
const CLIFFORD4_DP4A_MOE_GROUPED_DOWN_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_dp4a_moe_grouped_down_gemm.spv");
const CLIFFORD4_FP32_MOE_GROUPED_GATE_UP_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_fp32_moe_grouped_gate_up_gemm.spv");
const CLIFFORD4_FP32_MOE_GROUPED_DOWN_GEMM_SPV: &[u8] =
    include_bytes!("../../shaders/clifford4_fp32_moe_grouped_down_gemm.spv");
const RESIDUAL_REDUCE_TOPK_SPV: &[u8] = include_bytes!("../../shaders/residual_reduce_topk.spv");
const SILU_MUL_FWHT_SPV: &[u8] = include_bytes!("../../shaders/silu_mul_fwht.spv");

/// Configuration for the Integrated GPU UMA cold-expert evaluator.
#[derive(Debug, Clone)]
pub struct IgpuUmaColdMoeConfig {
    pub n_layers: usize,
    pub n_experts: usize,
    pub d_model: usize,
    pub n_ff_exp: usize,
    pub top_k: usize,
    pub quant_type: u32,
    pub is_clifford3: bool,
    pub versor_seed: u64,
    pub gate_u32_len: u32,
    pub up_u32_len: u32,
    pub slot_size_bytes: usize,
    pub max_slots: usize,
    /// Optional secondary zero-copy GTT (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`) arena slot
    /// capacity for models whose cold experts overflow the primary `DEVICE_LOCAL` UMA heap.
    pub max_ext_slots: usize,
    /// When `true`, allocates the primary arena directly in zero-copy GTT (`HOST_VISIBLE`)
    /// instead of `DEVICE_LOCAL` UMA (used for mixed-codec overflow pipelines sharing the iGPU).
    pub use_gtt_primary: bool,
}

struct UmaSlotTable {
    /// Maps `layer * n_experts + expert -> u32 word offset` in its owning arena (`arena` or `arena_ext`),
    /// or `SLOT_OFFLOAD_SENTINEL`.
    offsets_u32: Vec<u32>,
    /// Maps `layer * n_experts + expert -> (arena_id, physical slot index)` where `0` = primary
    /// `DEVICE_LOCAL` UMA arena and `1` = secondary zero-copy GTT `arena_ext`.
    expert_to_slot: Vec<Option<(u8, usize)>>,
    /// Free physical slot indices in primary `arena` (`0..resident_slot_cap`).
    free_slots: Vec<usize>,
    /// Free physical slot indices in secondary `arena_ext` (`0..ext_slot_cap`).
    free_slots_ext: Vec<usize>,
}

/// Heterogeneous UMA Cold-Expert Pipeline running on the Integrated GPU (`Device #0`, e.g. Radeon 680M).
pub struct IgpuUmaColdMoePipeline {
    pub device: Arc<GpuDeviceContext>,
    pub cfg: IgpuUmaColdMoeConfig,
    pub arena: Arc<VramHotExpertArena>,
    /// Optional secondary zero-copy GTT (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`) arena so
    /// giant MoE models exceeding the single-buffer `maxStorageBufferRange` / `DEVICE_LOCAL` heap
    /// execute directly on iGPU HW DP4A with zero per-token staging `memcpy`.
    arena_ext: Option<OwnedVkBuffer>,
    /// Permanent Tier-1 UMA resident slot capacity in primary `arena` (`0..resident_slot_cap`).
    resident_slot_cap: usize,
    /// Permanent zero-copy GTT resident slot capacity in `arena_ext` (`0..ext_slot_cap`).
    ext_slot_cap: usize,
    /// Transient staging slots reserved at tail of `arena` (`resident_slot_cap..resident_slot_cap + staging_slots`)
    /// for zero-CPU-AVX2 evaluation of Tier-2 Host DDR5 and Tier-3 NVMe `io_uring` experts on iGPU HW DP4A.
    staging_slots: usize,
    slot_table: RwLock<UmaSlotTable>,

    // Host-visible UMA staging buffers (RAII)
    x_in_buf: OwnedVkBuffer,
    active_exp_buf: OwnedVkBuffer,
    y_out_buf: OwnedVkBuffer,
    group_pairs_buf: OwnedVkBuffer,
    group_tiles_buf: OwnedVkBuffer,
    group_meta_buf: OwnedVkBuffer,

    // Device-local scratchpads in UMA (RAII-owned for descriptor lifetime)
    _gate_buf: OwnedVkBuffer,
    _up_buf: OwnedVkBuffer,
    _act_buf: OwnedVkBuffer,
    _act_rot_buf: OwnedVkBuffer,
    moe_down_out_buf: OwnedVkBuffer,
    _rademacher_mask_buf: OwnedVkBuffer,

    // Compute pipelines & layouts
    moe_gu_layout: vk::DescriptorSetLayout,
    moe_gu_pipe_layout: vk::PipelineLayout,
    moe_gu_pipeline: vk::Pipeline,

    silu_layout: vk::DescriptorSetLayout,
    silu_pipe_layout: vk::PipelineLayout,
    silu_pipeline: vk::Pipeline,
    use_fused_silu_fwht: bool,

    fwht_layout: vk::DescriptorSetLayout,
    fwht_pipe_layout: vk::PipelineLayout,
    fwht_pipeline: vk::Pipeline,

    moe_down_layout: vk::DescriptorSetLayout,
    moe_down_pipe_layout: vk::PipelineLayout,
    moe_down_pipeline: vk::Pipeline,

    // Grouped TILE_M=8 prefill GEMM pipelines (reads each cold expert weight ONCE per <=8 tokens)
    moe_grp_gu_layout: vk::DescriptorSetLayout,
    moe_grp_gu_pipe_layout: vk::PipelineLayout,
    moe_grp_gu_pipeline: vk::Pipeline,

    moe_grp_down_layout: vk::DescriptorSetLayout,
    moe_grp_down_pipe_layout: vk::PipelineLayout,
    moe_grp_down_pipeline: vk::Pipeline,

    res_reduce_layout: vk::DescriptorSetLayout,
    res_reduce_pipe_layout: vk::PipelineLayout,
    res_reduce_pipeline: vk::Pipeline,

    // Static descriptor pool & sets
    descriptor_pool: vk::DescriptorPool,
    ds_moe_gu: vk::DescriptorSet,
    ds_silu: vk::DescriptorSet,
    ds_fwht_act: vk::DescriptorSet,
    ds_moe_down: vk::DescriptorSet,
    ds_moe_grp_gu: vk::DescriptorSet,
    ds_moe_grp_down: vk::DescriptorSet,
    ds_res_reduce: vk::DescriptorSet,
    // Optional descriptor sets bound to `arena_ext` (zero-copy GTT secondary arena)
    ds_moe_gu_ext: Option<vk::DescriptorSet>,
    ds_moe_down_ext: Option<vk::DescriptorSet>,
    ds_moe_grp_gu_ext: Option<vk::DescriptorSet>,
    ds_moe_grp_down_ext: Option<vk::DescriptorSet>,

    // Command execution primitives (serialized by `exec_lock`)
    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    timestamp_pool: Option<vk::QueryPool>,
    silicon_profiling: std::sync::atomic::AtomicBool,
    accumulated_gpu_shader_ns: std::sync::atomic::AtomicU64,
    exec_lock: Mutex<()>,
}

unsafe impl Send for IgpuUmaColdMoePipeline {}
unsafe impl Sync for IgpuUmaColdMoePipeline {}

impl IgpuUmaColdMoePipeline {
    fn build_pipeline(
        device: &GpuDeviceContext,
        bindings: &[vk::DescriptorSetLayoutBinding],
        push_bytes: usize,
        spv_bytes: &[u8],
    ) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline), String> {
        let dev = &device.device;
        let dsl = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings),
                None,
            )
            .map_err(|e| format!("igpu create_descriptor_set_layout failed: {}", e))?
        };
        let pcr = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_bytes as u32)];
        let pl = unsafe {
            dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&dsl))
                    .push_constant_ranges(&pcr),
                None,
            )
            .map_err(|e| format!("igpu create_pipeline_layout failed: {}", e))?
        };
        let words: Vec<u32> = spv_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let sm = unsafe {
            dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(|e| format!("igpu create_shader_module failed: {}", e))?
        };
        let entry = std::ffi::CString::new("main").unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(sm)
            .name(&entry);
        let pipe_res = unsafe {
            dev.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(pl)],
                None,
            )
        };
        unsafe { dev.destroy_shader_module(sm, None) };
        let pipe = pipe_res
            .map_err(|(_, e)| format!("igpu create_compute_pipelines failed: {}", e))?[0];
        Ok((dsl, pl, pipe))
    }

    /// Creates a UMA cold-expert pipeline on the integrated GPU with `cfg.max_slots` UMA slots.
    pub fn create(
        device: Arc<GpuDeviceContext>,
        cfg: IgpuUmaColdMoeConfig,
    ) -> Result<Self, String> {
        if cfg.max_slots == 0 || cfg.slot_size_bytes == 0 {
            return Err("IgpuUmaColdMoePipeline requires max_slots > 0".to_string());
        }
        let d = cfg.d_model;
        let n_ff = cfg.n_ff_exp;
        let d_padded = d.div_ceil(128) * 128;
        let ff_padded = n_ff.div_ceil(128) * 128;
        let block_ff = clifford3_dyadic_block_size(ff_padded);

        let staging_slots_req = if cfg.use_gtt_primary {
            cfg.top_k.clamp(1, 8)
        } else {
            cfg.top_k.clamp(1, 16).max(16)
        };
        let total_arena_slots = cfg.max_slots + staging_slots_req;
        let arena_bytes = total_arena_slots * cfg.slot_size_bytes;
        let arena = Arc::new(if cfg.use_gtt_primary {
            VramHotExpertArena::new_host_visible_gtt(
                Arc::clone(&device),
                total_arena_slots,
                cfg.slot_size_bytes,
            )?
        } else {
            VramHotExpertArena::new(
                Arc::clone(&device),
                arena_bytes,
                cfg.slot_size_bytes,
            )?
        });
        let resident_slot_cap = cfg.max_slots.min(arena.total_slots);
        let staging_slots = if arena.mapped_ptr.is_some() {
            arena.total_slots.saturating_sub(resident_slot_cap)
        } else {
            0
        };

        // Optional secondary zero-copy GTT arena (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`)
        let (arena_ext, ext_slot_cap) = if cfg.max_ext_slots > 0 {
            let ext_bytes = (cfg.max_ext_slots * cfg.slot_size_bytes) as u64;
            match OwnedVkBuffer::new_host_visible_staging(Arc::clone(&device), ext_bytes) {
                Ok(buf) if buf.mapped_ptr.is_some() => (Some(buf), cfg.max_ext_slots),
                Ok(_) => (None, 0),
                Err(e) => {
                    eprintln!(
                        "\x1b[33m[WARN] iGPU secondary GTT arena ({:.1} MB) failed ({}), falling back to staging ring\x1b[0m",
                        ext_bytes as f64 / 1_048_576.0,
                        e
                    );
                    (None, 0)
                }
            }
        } else {
            (None, 0)
        };

        let max_b = MAX_PREFILL_BATCH;
        let x_in_buf = OwnedVkBuffer::new_host_visible_staging(
            Arc::clone(&device),
            ((max_b * d_padded * 4) as u64).max(64),
        )?;
        let active_exp_buf = OwnedVkBuffer::new_host_visible_staging(
            Arc::clone(&device),
            ((max_b * cfg.top_k * 16) as u64).max(64),
        )?;
        let y_out_buf = OwnedVkBuffer::new_host_visible_staging(
            Arc::clone(&device),
            ((max_b * d * 4) as u64).max(64),
        )?;
        let group_pairs_buf = OwnedVkBuffer::new_host_visible_staging(
            Arc::clone(&device),
            ((max_b * cfg.top_k * 4) as u64).max(64),
        )?;
        let group_tiles_buf = OwnedVkBuffer::new_host_visible_staging(
            Arc::clone(&device),
            ((max_b * cfg.top_k * 16) as u64).max(64),
        )?;
        let group_meta_buf = OwnedVkBuffer::new_host_visible_staging(Arc::clone(&device), 64)?;

        let gate_buf = OwnedVkBuffer::new_device_local(
            Arc::clone(&device),
            ((max_b * cfg.top_k * n_ff * 4) as u64).max(64),
            false,
        )?;
        let up_buf = OwnedVkBuffer::new_device_local(
            Arc::clone(&device),
            ((max_b * cfg.top_k * n_ff * 4) as u64).max(64),
            false,
        )?;
        let act_buf = OwnedVkBuffer::new_device_local(
            Arc::clone(&device),
            ((max_b * cfg.top_k * n_ff * 4) as u64).max(64),
            false,
        )?;
        let act_rot_buf = OwnedVkBuffer::new_device_local(
            Arc::clone(&device),
            ((max_b * cfg.top_k * ff_padded * 4) as u64).max(64),
            false,
        )?;
        let moe_down_out_buf = OwnedVkBuffer::new_device_local(
            Arc::clone(&device),
            ((max_b * cfg.top_k * d * 4) as u64).max(64),
            false,
        )?;

        let mask_ff = build_rademacher_sign_mask(ff_padded, cfg.versor_seed);
        let mask_bytes = bytemuck::cast_slice(&mask_ff);
        let mut rademacher_mask_buf = OwnedVkBuffer::new_host_visible_staging(
            Arc::clone(&device),
            (mask_bytes.len() as u64).max(64),
        )?;
        if let Some(dst) = rademacher_mask_buf.as_mapped_slice_mut() {
            dst[..mask_bytes.len()].copy_from_slice(mask_bytes);
        }

        let sb = |binding: u32| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };

        let (gu_spv, down_spv, grp_gu_spv, grp_down_spv) = match cfg.quant_type {
            10 if device.supports_integer_dot_product => (
                E8_DP4A_MOE_GATE_UP_BATCHED_SPV,
                E8_DP4A_MOE_DOWN_BATCHED_SPV,
                E8_DP4A_MOE_GROUPED_GATE_UP_GEMM_SPV,
                E8_DP4A_MOE_GROUPED_DOWN_GEMM_SPV,
            ),
            10 => (
                E8_FP32_MOE_GATE_UP_BATCHED_SPV,
                E8_FP32_MOE_DOWN_BATCHED_SPV,
                E8_FP32_MOE_GROUPED_GATE_UP_GEMM_SPV,
                E8_FP32_MOE_GROUPED_DOWN_GEMM_SPV,
            ),
            9 if device.supports_integer_dot_product => (
                CLIFFORD4_DP4A_MOE_GATE_UP_BATCHED_SPV,
                CLIFFORD4_DP4A_MOE_DOWN_BATCHED_SPV,
                CLIFFORD4_DP4A_MOE_GROUPED_GATE_UP_GEMM_SPV,
                CLIFFORD4_DP4A_MOE_GROUPED_DOWN_GEMM_SPV,
            ),
            9 => (
                CLIFFORD4_FP32_MOE_GATE_UP_BATCHED_SPV,
                CLIFFORD4_FP32_MOE_DOWN_BATCHED_SPV,
                CLIFFORD4_FP32_MOE_GROUPED_GATE_UP_GEMM_SPV,
                CLIFFORD4_FP32_MOE_GROUPED_DOWN_GEMM_SPV,
            ),
            7 => (
                CLIFFORD3_G64_MOE_GATE_UP_BATCHED_SPV,
                CLIFFORD3_G64_MOE_DOWN_BATCHED_SPV,
                CLIFFORD3_G64_MOE_GROUPED_GATE_UP_GEMM_SPV,
                CLIFFORD3_G64_MOE_GROUPED_DOWN_GEMM_SPV,
            ),
            6 if d_padded <= 2048
                && ff_padded <= 2048
                && ((cfg.gate_u32_len | cfg.up_u32_len) & 3) == 0
                && (cfg.slot_size_bytes & 15) == 0 =>
            {
                (
                    CLIFFORD3_MOE_GATE_UP_BATCHED_SPV,
                    CLIFFORD3_MOE_DOWN_BATCHED_SPV,
                    CLIFFORD3_MOE_GROUPED_GATE_UP_GEMM_SPV,
                    CLIFFORD3_MOE_GROUPED_DOWN_GEMM_SPV,
                )
            }
            _ => (
                MOE_GATE_UP_BATCHED_SPV,
                MOE_DOWN_BATCHED_SPV,
                MOE_GROUPED_GATE_UP_GEMM_SPV,
                MOE_GROUPED_DOWN_GEMM_SPV,
            ),
        };

        let (moe_gu_layout, moe_gu_pipe_layout, moe_gu_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2), sb(3), sb(4)],
            std::mem::size_of::<MoeBatchedPushConstants>(),
            gu_spv,
        )?;
        let use_fused_silu_fwht = cfg.is_clifford3 && block_ff <= 2048;
        let (silu_layout, silu_pipe_layout, silu_pipeline) = if use_fused_silu_fwht {
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2), sb(3)],
                std::mem::size_of::<SiluMulFwhtPushConstants>(),
                SILU_MUL_FWHT_SPV,
            )?
        } else {
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2)],
                std::mem::size_of::<SiluMulPushConstants>(),
                SILU_MUL_SPV,
            )?
        };
        let (fwht_layout, fwht_pipe_layout, fwht_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1)],
            std::mem::size_of::<DyadicFwhtPushConstants>(),
            DYADIC_FWHT_SPV,
        )?;
        let (moe_down_layout, moe_down_pipe_layout, moe_down_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2), sb(3)],
            std::mem::size_of::<MoeBatchedPushConstants>(),
            down_spv,
        )?;
        let (moe_grp_gu_layout, moe_grp_gu_pipe_layout, moe_grp_gu_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2), sb(3), sb(4), sb(5), sb(6)],
                std::mem::size_of::<MoeBatchedPushConstants>(),
                grp_gu_spv,
            )?;
        let (moe_grp_down_layout, moe_grp_down_pipe_layout, moe_grp_down_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2), sb(3), sb(4), sb(5), sb(6)],
                std::mem::size_of::<MoeBatchedPushConstants>(),
                grp_down_spv,
            )?;
        let (res_reduce_layout, res_reduce_pipe_layout, res_reduce_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1)],
                std::mem::size_of::<ResidualReduceTopkPushConstants>(),
                RESIDUAL_REDUCE_TOPK_SPV,
            )?;

        let dev = &device.device;
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(80)];
        let descriptor_pool = unsafe {
            dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(11)
                    .pool_sizes(&pool_sizes),
                None,
            )
            .map_err(|e| format!("igpu create_descriptor_pool failed: {}", e))?
        };
        let layouts = [
            moe_gu_layout,
            silu_layout,
            fwht_layout,
            moe_down_layout,
            moe_grp_gu_layout,
            moe_grp_down_layout,
            res_reduce_layout,
        ];
        let sets = unsafe {
            dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&layouts),
            )
            .map_err(|e| format!("igpu allocate_descriptor_sets failed: {}", e))?
        };
        let (
            ds_moe_gu,
            ds_silu,
            ds_fwht_act,
            ds_moe_down,
            ds_moe_grp_gu,
            ds_moe_grp_down,
            ds_res_reduce,
        ) = (
            sets[0], sets[1], sets[2], sets[3], sets[4], sets[5], sets[6],
        );

        let bind_set = |dst_set: vk::DescriptorSet, bufs: &[vk::Buffer]| {
            let infos: Vec<vk::DescriptorBufferInfo> = bufs
                .iter()
                .map(|&b| {
                    vk::DescriptorBufferInfo::default()
                        .buffer(b)
                        .offset(0)
                        .range(vk::WHOLE_SIZE)
                })
                .collect();
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(dst_set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(info))
                })
                .collect();
            unsafe { dev.update_descriptor_sets(&writes, &[]) };
        };

        let down_act_buf = if cfg.is_clifford3 {
            act_rot_buf.buffer
        } else {
            act_buf.buffer
        };
        bind_set(
            ds_moe_gu,
            &[
                arena.buffer,
                x_in_buf.buffer,
                active_exp_buf.buffer,
                gate_buf.buffer,
                up_buf.buffer,
            ],
        );
        if use_fused_silu_fwht {
            bind_set(
                ds_silu,
                &[
                    gate_buf.buffer,
                    up_buf.buffer,
                    act_rot_buf.buffer,
                    rademacher_mask_buf.buffer,
                ],
            );
        } else {
            bind_set(ds_silu, &[gate_buf.buffer, up_buf.buffer, act_buf.buffer]);
        }
        bind_set(ds_fwht_act, &[act_buf.buffer, act_rot_buf.buffer]);
        bind_set(
            ds_moe_down,
            &[
                arena.buffer,
                down_act_buf,
                active_exp_buf.buffer,
                y_out_buf.buffer,
            ],
        );
        bind_set(
            ds_moe_grp_gu,
            &[
                arena.buffer,
                x_in_buf.buffer,
                group_pairs_buf.buffer,
                group_tiles_buf.buffer,
                group_meta_buf.buffer,
                gate_buf.buffer,
                up_buf.buffer,
            ],
        );
        bind_set(
            ds_moe_grp_down,
            &[
                arena.buffer,
                down_act_buf,
                active_exp_buf.buffer,
                group_pairs_buf.buffer,
                group_tiles_buf.buffer,
                group_meta_buf.buffer,
                moe_down_out_buf.buffer,
            ],
        );
        bind_set(ds_res_reduce, &[moe_down_out_buf.buffer, y_out_buf.buffer]);

        let (ds_moe_gu_ext, ds_moe_down_ext, ds_moe_grp_gu_ext, ds_moe_grp_down_ext) =
            if let Some(ref ext_buf) = arena_ext {
                let ext_layouts = [
                    moe_gu_layout,
                    moe_down_layout,
                    moe_grp_gu_layout,
                    moe_grp_down_layout,
                ];
                let ext_sets = unsafe {
                    dev.allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(descriptor_pool)
                            .set_layouts(&ext_layouts),
                    )
                    .map_err(|e| format!("igpu allocate_descriptor_sets (ext) failed: {}", e))?
                };
                bind_set(
                    ext_sets[0],
                    &[
                        ext_buf.buffer,
                        x_in_buf.buffer,
                        active_exp_buf.buffer,
                        gate_buf.buffer,
                        up_buf.buffer,
                    ],
                );
                bind_set(
                    ext_sets[1],
                    &[
                        ext_buf.buffer,
                        down_act_buf,
                        active_exp_buf.buffer,
                        y_out_buf.buffer,
                    ],
                );
                bind_set(
                    ext_sets[2],
                    &[
                        ext_buf.buffer,
                        x_in_buf.buffer,
                        group_pairs_buf.buffer,
                        group_tiles_buf.buffer,
                        group_meta_buf.buffer,
                        gate_buf.buffer,
                        up_buf.buffer,
                    ],
                );
                bind_set(
                    ext_sets[3],
                    &[
                        ext_buf.buffer,
                        down_act_buf,
                        active_exp_buf.buffer,
                        group_pairs_buf.buffer,
                        group_tiles_buf.buffer,
                        group_meta_buf.buffer,
                        moe_down_out_buf.buffer,
                    ],
                );
                (
                    Some(ext_sets[0]),
                    Some(ext_sets[1]),
                    Some(ext_sets[2]),
                    Some(ext_sets[3]),
                )
            } else {
                (None, None, None, None)
            };

        let command_pool = unsafe {
            dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(device.compute_family_index)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .map_err(|e| format!("igpu create_command_pool failed: {}", e))?
        };
        let command_buffer = unsafe {
            dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
            .map_err(|e| format!("igpu allocate_command_buffers failed: {}", e))?
        }[0];
        let fence = unsafe {
            dev.create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("igpu create_fence failed: {}", e))?
        };
        let timestamp_pool = device.create_timestamp_query_pool(2);

        let total = cfg.n_layers * cfg.n_experts;
        let free_slots: Vec<usize> = (0..resident_slot_cap).rev().collect();
        let free_slots_ext: Vec<usize> = (0..ext_slot_cap).rev().collect();

        Ok(Self {
            device,
            cfg,
            arena,
            arena_ext,
            resident_slot_cap,
            ext_slot_cap,
            staging_slots,
            slot_table: RwLock::new(UmaSlotTable {
                offsets_u32: vec![SLOT_OFFLOAD_SENTINEL; total],
                expert_to_slot: vec![None; total],
                free_slots,
                free_slots_ext,
            }),
            x_in_buf,
            active_exp_buf,
            y_out_buf,
            group_pairs_buf,
            group_tiles_buf,
            group_meta_buf,
            _gate_buf: gate_buf,
            _up_buf: up_buf,
            _act_buf: act_buf,
            _act_rot_buf: act_rot_buf,
            moe_down_out_buf,
            _rademacher_mask_buf: rademacher_mask_buf,
            moe_gu_layout,
            moe_gu_pipe_layout,
            moe_gu_pipeline,
            silu_layout,
            silu_pipe_layout,
            silu_pipeline,
            use_fused_silu_fwht,
            fwht_layout,
            fwht_pipe_layout,
            fwht_pipeline,
            moe_down_layout,
            moe_down_pipe_layout,
            moe_down_pipeline,
            moe_grp_gu_layout,
            moe_grp_gu_pipe_layout,
            moe_grp_gu_pipeline,
            moe_grp_down_layout,
            moe_grp_down_pipe_layout,
            moe_grp_down_pipeline,
            res_reduce_layout,
            res_reduce_pipe_layout,
            res_reduce_pipeline,
            descriptor_pool,
            ds_moe_gu,
            ds_silu,
            ds_fwht_act,
            ds_moe_down,
            ds_moe_grp_gu,
            ds_moe_grp_down,
            ds_res_reduce,
            ds_moe_gu_ext,
            ds_moe_down_ext,
            ds_moe_grp_gu_ext,
            ds_moe_grp_down_ext,
            command_pool,
            command_buffer,
            fence,
            timestamp_pool,
            silicon_profiling: std::sync::atomic::AtomicBool::new(false),
            accumulated_gpu_shader_ns: std::sync::atomic::AtomicU64::new(0),
            exec_lock: Mutex::new(()),
        })
    }

    /// Enables or disables hardware `VkQueryPool` timestamp recording on the iGPU UMA pipeline.
    pub fn set_silicon_profiling(&self, enabled: bool) {
        self.silicon_profiling
            .store(enabled, std::sync::atomic::Ordering::Relaxed);
        self.accumulated_gpu_shader_ns
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    /// Atomically reads and resets the accumulated iGPU hardware shader nanoseconds since the last call.
    pub fn take_accumulated_gpu_shader_ns(&self) -> u64 {
        self.accumulated_gpu_shader_ns
            .swap(0, std::sync::atomic::Ordering::Relaxed)
    }

    fn write_ext_slot(&self, slot_idx: usize, bytes: &[u8]) -> Result<(), String> {
        let ext = self
            .arena_ext
            .as_ref()
            .ok_or_else(|| "secondary GTT arena not initialized".to_string())?;
        let ptr = ext
            .mapped_ptr
            .ok_or_else(|| "secondary GTT arena not host-mapped".to_string())?;
        let stride = self.cfg.slot_size_bytes;
        if slot_idx >= self.ext_slot_cap || bytes.len() > stride {
            return Err(format!(
                "secondary GTT write out of bounds: slot={} cap={} len={} stride={}",
                slot_idx,
                self.ext_slot_cap,
                bytes.len(),
                stride
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(slot_idx * stride), bytes.len());
        }
        Ok(())
    }

    fn read_ext_slot(&self, slot_idx: usize, out: &mut [u8]) -> Result<(), String> {
        let ext = self
            .arena_ext
            .as_ref()
            .ok_or_else(|| "secondary GTT arena not initialized".to_string())?;
        let ptr = ext
            .mapped_ptr
            .ok_or_else(|| "secondary GTT arena not host-mapped".to_string())?;
        let stride = self.cfg.slot_size_bytes;
        if slot_idx >= self.ext_slot_cap || out.len() > stride {
            return Err(format!(
                "secondary GTT read out of bounds: slot={} cap={} len={} stride={}",
                slot_idx,
                self.ext_slot_cap,
                out.len(),
                stride
            ));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(ptr.add(slot_idx * stride), out.as_mut_ptr(), out.len());
        }
        Ok(())
    }

    /// Uploads a DRAM-offloaded expert into an available iGPU UMA slot (primary `DEVICE_LOCAL`
    /// first, then secondary zero-copy GTT `arena_ext` if enabled).
    /// Returns `Ok(true)` if installed zero-copy on iGPU, or `Ok(false)` if both arenas are full.
    pub fn install_expert(&self, layer: usize, expert: usize, bytes: &[u8]) -> Result<bool, String> {
        self.install_expert_impl(layer, expert, bytes, false)
    }

    /// Uploads a cold expert directly into the secondary zero-copy GTT arena (`arena_ext`)
    /// so whole layers stay unsplit inside one Vulkan storage buffer.
    pub fn install_expert_in_ext(
        &self,
        layer: usize,
        expert: usize,
        bytes: &[u8],
    ) -> Result<bool, String> {
        self.install_expert_impl(layer, expert, bytes, true)
    }

    fn install_expert_impl(
        &self,
        layer: usize,
        expert: usize,
        bytes: &[u8],
        prefer_ext: bool,
    ) -> Result<bool, String> {
        let key = layer * self.cfg.n_experts + expert;
        let mut st = self.slot_table.write();
        if key >= st.offsets_u32.len() {
            return Err(format!("iGPU UMA expert key ({},{}) out of range", layer, expert));
        }
        if let Some((arena_id, existing_slot)) = st.expert_to_slot[key] {
            if arena_id == 0 {
                self.arena.write_slot(existing_slot, bytes)?;
            } else {
                self.write_ext_slot(existing_slot, bytes)?;
            }
            return Ok(true);
        }
        if !prefer_ext {
            if let Some(slot_idx) = st.free_slots.pop() {
                self.arena.write_slot(slot_idx, bytes)?;
                let word_off = ((slot_idx * self.arena.slot_size_bytes) / 4) as u32;
                st.offsets_u32[key] = word_off;
                st.expert_to_slot[key] = Some((0, slot_idx));
                return Ok(true);
            }
        }
        if self.arena_ext.is_some() {
            if let Some(slot_idx) = st.free_slots_ext.pop() {
                self.write_ext_slot(slot_idx, bytes)?;
                let word_off = ((slot_idx * self.cfg.slot_size_bytes) / 4) as u32;
                st.offsets_u32[key] = word_off;
                st.expert_to_slot[key] = Some((1, slot_idx));
                return Ok(true);
            }
        }
        if prefer_ext {
            if let Some(slot_idx) = st.free_slots.pop() {
                self.arena.write_slot(slot_idx, bytes)?;
                let word_off = ((slot_idx * self.arena.slot_size_bytes) / 4) as u32;
                st.offsets_u32[key] = word_off;
                st.expert_to_slot[key] = Some((0, slot_idx));
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Reads an expert's resident bytes directly from the iGPU UMA/GTT arena (zero disk/mmap I/O).
    /// Returns `Ok(true)` if the expert was resident and copied into `out`, or `Ok(false)` otherwise.
    pub fn read_expert(&self, layer: usize, expert: usize, out: &mut [u8]) -> Result<bool, String> {
        let key = layer * self.cfg.n_experts + expert;
        let slot_opt = {
            let st = self.slot_table.read();
            st.expert_to_slot.get(key).copied().flatten()
        };
        let Some((arena_id, slot_idx)) = slot_opt else {
            return Ok(false);
        };
        if arena_id == 0 {
            let len = out.len().min(self.arena.slot_size_bytes);
            self.arena.read_slot(slot_idx, &mut out[..len])?;
        } else {
            let len = out.len().min(self.cfg.slot_size_bytes);
            self.read_ext_slot(slot_idx, &mut out[..len])?;
        }
        Ok(true)
    }

    /// Evicts an expert from iGPU UMA/GTT (e.g. when Online Zipf promotes it to dGPU VRAM),
    /// freeing its slot for the newly demoted dGPU expert.
    pub fn evict_expert(&self, layer: usize, expert: usize) {
        let key = layer * self.cfg.n_experts + expert;
        let mut st = self.slot_table.write();
        if key < st.offsets_u32.len() {
            if let Some((arena_id, slot_idx)) = st.expert_to_slot[key].take() {
                st.offsets_u32[key] = SLOT_OFFLOAD_SENTINEL;
                if arena_id == 0 {
                    st.free_slots.push(slot_idx);
                } else {
                    st.free_slots_ext.push(slot_idx);
                }
            }
        }
    }

    /// Returns `true` if `(layer, expert)` is permanently pinned in Tier-1 iGPU UMA or zero-copy GTT.
    pub fn is_resident(&self, layer: usize, expert: usize) -> bool {
        let key = layer * self.cfg.n_experts + expert;
        let st = self.slot_table.read();
        st.offsets_u32
            .get(key)
            .copied()
            .is_some_and(|off| off != SLOT_OFFLOAD_SENTINEL)
    }

    /// Returns the total number of permanent zero-copy experts resident across primary UMA + GTT.
    pub fn resident_experts(&self) -> usize {
        let st = self.slot_table.read();
        self.resident_slot_cap.saturating_sub(st.free_slots.len())
            + self.ext_slot_cap.saturating_sub(st.free_slots_ext.len())
    }

    /// Returns the number of permanent experts resident in primary `DEVICE_LOCAL` UMA.
    pub fn resident_primary_experts(&self) -> usize {
        let st = self.slot_table.read();
        self.resident_slot_cap.saturating_sub(st.free_slots.len())
    }

    /// Returns the number of permanent experts resident in secondary zero-copy GTT.
    pub fn resident_ext_experts(&self) -> usize {
        let st = self.slot_table.read();
        self.ext_slot_cap.saturating_sub(st.free_slots_ext.len())
    }

    /// Returns the number of free slots remaining in primary `DEVICE_LOCAL` UMA.
    pub fn primary_free_slots(&self) -> usize {
        self.slot_table.read().free_slots.len()
    }

    /// Returns the number of free slots remaining in secondary zero-copy GTT.
    pub fn ext_free_slots(&self) -> usize {
        self.slot_table.read().free_slots_ext.len()
    }

    /// Returns the number of transient UMA staging slots reserved for Tier-2/Tier-3 iGPU execution.
    pub fn staging_capacity(&self) -> usize {
        self.staging_slots
    }

    /// Evaluates single-token cold misses resident in iGPU UMA in ONE single Vulkan submit,
    /// adding the weighted outputs directly into `out[..d_model]`.
    /// Any misses not resident in iGPU UMA are pushed into `fallback_misses` for CPU evaluation.
    pub fn eval_cold_token(
        &self,
        layer: usize,
        norm_slice: &[f32],
        cold_misses: &[(usize, f32)],
        out: &mut [f32],
        fallback_misses: &mut Vec<(usize, f32)>,
    ) -> Result<usize, String> {
        let (uma_hits, _) = self.eval_cold_token_with_staging(
            layer,
            norm_slice,
            cold_misses,
            out,
            fallback_misses,
            |_| Vec::new(),
        )?;
        Ok(uma_hits)
    }

    /// Evaluates single-token cold misses across BOTH Tier-1 UMA-resident experts AND transient
    /// Tier-2 Host DDR5 / Tier-3 NVMe `io_uring` experts staged directly into the host-mapped UMA
    /// ring buffer in ONE single Radeon/iGPU hardware `DP4A` Vulkan submit.
    ///
    /// `fill_staging` receives `[(expert_id, dst_ptr, slot_stride_bytes)]` pointing directly at
    /// exclusive transient slots in `self.arena.mapped_ptr` and returns a `Vec<bool>` indicating
    /// which experts were populated (same format as `self.cfg.quant_type`). Any unpopulated expert
    /// is appended to `fallback_misses` for CPU evaluation.
    ///
    /// Returns `Ok((tier1_uma_hits, staged_hits))`.
    pub fn eval_cold_token_with_staging<F>(
        &self,
        layer: usize,
        norm_slice: &[f32],
        cold_misses: &[(usize, f32)],
        out: &mut [f32],
        fallback_misses: &mut Vec<(usize, f32)>,
        mut fill_staging: F,
    ) -> Result<(usize, usize), String>
    where
        F: FnMut(&[(usize, *mut u8, usize)]) -> Vec<bool>,
    {
        fallback_misses.clear();
        if cold_misses.is_empty() {
            return Ok((0, 0));
        }

        let _guard = self.exec_lock.lock();
        let mut prim_entries: [[u32; 4]; 32] = [[SLOT_OFFLOAD_SENTINEL; 4]; 32];
        let mut n_prim = 0usize;
        let mut ext_entries: [[u32; 4]; 32] = [[SLOT_OFFLOAD_SENTINEL; 4]; 32];
        let mut n_ext = 0usize;
        let mut n_uma = 0usize;
        let mut overflow_candidates: [(usize, f32); 32] = [(0, 0.0); 32];
        let mut n_overflow = 0usize;
        {
            let st = self.slot_table.read();
            let layer_base = layer * self.cfg.n_experts;
            for &(e, w) in cold_misses {
                let key = layer_base + e;
                let g_off = st
                    .offsets_u32
                    .get(key)
                    .copied()
                    .unwrap_or(SLOT_OFFLOAD_SENTINEL);
                let arena_id = st
                    .expert_to_slot
                    .get(key)
                    .copied()
                    .flatten()
                    .map(|(aid, _)| aid);
                if g_off != SLOT_OFFLOAD_SENTINEL && arena_id == Some(0) && n_prim < prim_entries.len()
                {
                    let u_off = g_off + self.cfg.gate_u32_len;
                    let d_off = u_off + self.cfg.up_u32_len;
                    prim_entries[n_prim] = [g_off, u_off, d_off, w.to_bits()];
                    n_prim += 1;
                    n_uma += 1;
                } else if g_off != SLOT_OFFLOAD_SENTINEL
                    && arena_id == Some(1)
                    && self.ds_moe_gu_ext.is_some()
                    && n_ext < ext_entries.len()
                {
                    let u_off = g_off + self.cfg.gate_u32_len;
                    let d_off = u_off + self.cfg.up_u32_len;
                    ext_entries[n_ext] = [g_off, u_off, d_off, w.to_bits()];
                    n_ext += 1;
                    n_uma += 1;
                } else if self.staging_slots > 0
                    && self.arena.mapped_ptr.is_some()
                    && n_overflow < self.staging_slots
                    && n_prim + n_overflow < prim_entries.len()
                {
                    overflow_candidates[n_overflow] = (e, w);
                    n_overflow += 1;
                } else {
                    fallback_misses.push((e, w));
                }
            }
        }

        let mut n_staged = 0usize;
        if n_overflow > 0 {
            if let Some(base_ptr) = self.arena.mapped_ptr {
                let stride = self.arena.slot_size_bytes;
                let mut reqs: Vec<(usize, *mut u8, usize)> = Vec::with_capacity(n_overflow);
                for (s, &(e, _)) in overflow_candidates[..n_overflow].iter().enumerate() {
                    let slot_idx = self.resident_slot_cap + s;
                    let dst = unsafe { base_ptr.add(slot_idx * stride) };
                    reqs.push((e, dst, stride));
                }
                let ok_mask = fill_staging(&reqs);
                for (s, &(e, w)) in overflow_candidates[..n_overflow].iter().enumerate() {
                    if ok_mask.get(s).copied().unwrap_or(false) && n_prim < prim_entries.len() {
                        let slot_idx = self.resident_slot_cap + s;
                        let g_off = ((slot_idx * stride) / 4) as u32;
                        let u_off = g_off + self.cfg.gate_u32_len;
                        let d_off = u_off + self.cfg.up_u32_len;
                        prim_entries[n_prim] = [g_off, u_off, d_off, w.to_bits()];
                        n_prim += 1;
                        n_staged += 1;
                    } else {
                        fallback_misses.push((e, w));
                    }
                }
            } else {
                for &(e, w) in &overflow_candidates[..n_overflow] {
                    fallback_misses.push((e, w));
                }
            }
        }

        if n_prim > 0 {
            self.dispatch_cold_token_locked(false, norm_slice, &prim_entries[..n_prim], out)?;
        }
        if n_ext > 0 {
            self.dispatch_cold_token_locked(true, norm_slice, &ext_entries[..n_ext], out)?;
        }

        Ok((n_uma, n_staged))
    }

    fn dispatch_cold_token_locked(
        &self,
        use_ext: bool,
        norm_slice: &[f32],
        igpu_entries: &[[u32; 4]],
        out: &mut [f32],
    ) -> Result<(), String> {
        let n_igpu = igpu_entries.len();
        if n_igpu == 0 {
            return Ok(());
        }
        let ds_gu = if use_ext {
            self.ds_moe_gu_ext
                .ok_or("igpu ds_moe_gu_ext not initialized")?
        } else {
            self.ds_moe_gu
        };
        let ds_down = if use_ext {
            self.ds_moe_down_ext
                .ok_or("igpu ds_moe_down_ext not initialized")?
        } else {
            self.ds_moe_down
        };

        let d = self.cfg.d_model;
        let n_ff = self.cfg.n_ff_exp;
        let d_padded = d.div_ceil(128) * 128;
        let ff_padded = n_ff.div_ceil(128) * 128;
        let gemv_d_cols = if self.cfg.is_clifford3 { d_padded } else { d };
        let moe_ff_cols = if self.cfg.is_clifford3 { ff_padded } else { n_ff };
        let block_ff = clifford3_dyadic_block_size(ff_padded);
        let norm_ff = 1.0f32 / (block_ff as f32).sqrt();

        unsafe {
            let x_ptr = self
                .x_in_buf
                .mapped_ptr
                .ok_or("igpu x_in_buf not mapped")?;
            std::ptr::copy_nonoverlapping(
                norm_slice.as_ptr() as *const u8,
                x_ptr,
                gemv_d_cols * 4,
            );

            let ae_ptr = self
                .active_exp_buf
                .mapped_ptr
                .ok_or("igpu active_exp_buf not mapped")?;
            std::ptr::copy_nonoverlapping(
                igpu_entries.as_ptr() as *const u8,
                ae_ptr,
                n_igpu * 16,
            );

            let y_ptr = self
                .y_out_buf
                .mapped_ptr
                .ok_or("igpu y_out_buf not mapped")?;
            std::ptr::write_bytes(y_ptr, 0, d * 4);

            let dev = &self.device.device;
            let cmd = self.command_buffer;
            let record_ts = self
                .silicon_profiling
                .load(std::sync::atomic::Ordering::Relaxed)
                && self.timestamp_pool.is_some();
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("igpu reset_command_buffer: {}", e))?;
            dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| format!("igpu begin_command_buffer: {}", e))?;

            if record_ts {
                if let Some(pool) = self.timestamp_pool {
                    dev.cmd_reset_query_pool(cmd, pool, 0, 2);
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
                }
            }

            let host_in_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::HOST_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            let compute_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            let host_out_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);

            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[host_in_barrier],
                &[],
                &[],
            );

            // 1. Batched Gate + Up across all `n_igpu` cold misses
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.moe_gu_pipeline);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.moe_gu_pipe_layout,
                0,
                &[ds_gu],
                &[],
            );
            let pc_gu = MoeBatchedPushConstants {
                d_model: gemv_d_cols as u32,
                n_ff: n_ff as u32,
                top_k: n_igpu as u32,
                quant_type: self.cfg.quant_type,
            };
            dev.cmd_push_constants(
                cmd,
                self.moe_gu_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc_gu),
            );
            dev.cmd_dispatch(cmd, (n_ff as u32).div_ceil(4), n_igpu as u32, 2);

            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[compute_barrier],
                &[],
                &[],
            );

            // 2. SiLU(gate) * up (+ fused FWHT for Clifford codecs)
            if self.use_fused_silu_fwht {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.silu_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.silu_pipe_layout,
                    0,
                    &[self.ds_silu],
                    &[],
                );
                let pc_sf = SiluMulFwhtPushConstants {
                    orig_dim: n_ff as u32,
                    padded_dim: ff_padded as u32,
                    block_size: block_ff as u32,
                    mask_offset_u32: 0,
                    norm_factor: norm_ff,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.silu_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_sf),
                );
                dev.cmd_dispatch(cmd, (ff_padded / block_ff) as u32, n_igpu as u32, 1);
            } else {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.silu_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.silu_pipe_layout,
                    0,
                    &[self.ds_silu],
                    &[],
                );
                let pc_s = SiluMulPushConstants {
                    num_elements: (n_igpu * n_ff) as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.silu_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_s),
                );
                dev.cmd_dispatch(cmd, ((n_igpu * n_ff) as u32).div_ceil(64), 1, 1);

                if self.cfg.is_clifford3 {
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );
                    record_dyadic_fwht_dispatches_batched(
                        &self.device,
                        cmd,
                        self.fwht_pipe_layout,
                        self.fwht_pipeline,
                        self.ds_fwht_act,
                        n_ff,
                        ff_padded,
                        self.cfg.versor_seed,
                        n_igpu as u32,
                    );
                }
            }

            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[compute_barrier],
                &[],
                &[],
            );

            // 3. Down projection + weighted sum directly into y_out_buf[0..d]
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.moe_down_pipeline);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.moe_down_pipe_layout,
                0,
                &[ds_down],
                &[],
            );
            let pc_dn = MoeBatchedPushConstants {
                d_model: d as u32,
                n_ff: moe_ff_cols as u32,
                top_k: n_igpu as u32,
                quant_type: self.cfg.quant_type,
            };
            dev.cmd_push_constants(
                cmd,
                self.moe_down_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc_dn),
            );
            dev.cmd_dispatch(cmd, (d as u32).div_ceil(4), 1, 1);

            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[host_out_barrier],
                &[],
                &[],
            );

            if record_ts {
                if let Some(pool) = self.timestamp_pool {
                    dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, 1);
                }
            }

            dev.end_command_buffer(cmd)
                .map_err(|e| format!("igpu end_command_buffer: {}", e))?;
            self.device.submit_and_wait(cmd, self.fence, 5_000_000_000)?;

            if record_ts {
                if let Some(pool) = self.timestamp_pool {
                    let ns = self.device.read_timestamp_delta_ns(pool, 0);
                    self.accumulated_gpu_shader_ns
                        .fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
                }
            }

            let y_slice = std::slice::from_raw_parts(y_ptr as *const f32, d);
            for i in 0..d {
                out[i] += y_slice[i];
            }
        }

        Ok(())
    }

    /// Evaluates batched prefill cold misses resident in iGPU UMA in ONE single Vulkan submit.
    /// Returns `(igpu_handled_pairs, cpu_fallback_pairs)` and writes `fallback_ae` with only the
    /// remaining cold pairs (non-fallback slots get `entry[0] = 0`).
    pub fn eval_cold_batch(
        &self,
        layer: usize,
        batch_size: usize,
        norm_slice: &[f32],
        dgpu_active_experts: &[[u32; 4]],
        out: &mut [f32],
        fallback_ae: &mut Vec<[u32; 4]>,
    ) -> Result<(u64, u64), String> {
        let (uma_p, _, fb_p) = self.eval_cold_batch_with_staging(
            layer,
            batch_size,
            norm_slice,
            dgpu_active_experts,
            out,
            fallback_ae,
            |_| Vec::new(),
        )?;
        Ok((uma_p, fb_p))
    }

    /// Evaluates batched prefill cold misses across BOTH Tier-1 UMA-resident experts AND
    /// wave-staged Tier-2 DDR5 / Tier-3 NVMe experts on iGPU HW DP4A (`TILE_M=8` grouped GEMM).
    /// Returns `(tier1_uma_pairs, staged_pairs, cpu_fallback_pairs)`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_cold_batch_with_staging<F>(
        &self,
        layer: usize,
        batch_size: usize,
        norm_slice: &[f32],
        dgpu_active_experts: &[[u32; 4]],
        out: &mut [f32],
        fallback_ae: &mut Vec<[u32; 4]>,
        mut fill_staging: F,
    ) -> Result<(u64, u64, u64), String>
    where
        F: FnMut(&[(usize, *mut u8, usize)]) -> Vec<bool>,
    {
        let top_k = self.cfg.top_k;
        let total_pairs = batch_size * top_k;
        fallback_ae.clear();
        fallback_ae.resize(total_pairs, [0u32; 4]);

        let mut prim_pairs = 0u64;
        let mut ext_pairs = 0u64;
        let mut fallback_pairs = 0u64;
        let mut prim_ae = vec![[SLOT_OFFLOAD_SENTINEL; 4]; total_pairs];
        let mut prim_buckets: Vec<Vec<u32>> = vec![Vec::new(); self.cfg.n_experts];
        let mut prim_g_off: Vec<u32> = vec![SLOT_OFFLOAD_SENTINEL; self.cfg.n_experts];
        let mut ext_ae = vec![[SLOT_OFFLOAD_SENTINEL; 4]; total_pairs];
        let mut ext_buckets: Vec<Vec<u32>> = vec![Vec::new(); self.cfg.n_experts];
        let mut ext_g_off: Vec<u32> = vec![SLOT_OFFLOAD_SENTINEL; self.cfg.n_experts];
        let mut overflow_buckets: Vec<Vec<u32>> = vec![Vec::new(); self.cfg.n_experts];
        {
            let st = self.slot_table.read();
            let layer_base = layer * self.cfg.n_experts;
            for idx in 0..total_pairs {
                let entry = dgpu_active_experts[idx];
                if entry[0] == SLOT_OFFLOAD_SENTINEL {
                    let e = entry[1] as usize;
                    let key = layer_base + e;
                    let g_off = st
                        .offsets_u32
                        .get(key)
                        .copied()
                        .unwrap_or(SLOT_OFFLOAD_SENTINEL);
                    let arena_id = st
                        .expert_to_slot
                        .get(key)
                        .copied()
                        .flatten()
                        .map(|(aid, _)| aid);
                    if g_off != SLOT_OFFLOAD_SENTINEL
                        && arena_id == Some(0)
                        && e < self.cfg.n_experts
                    {
                        let u_off = g_off + self.cfg.gate_u32_len;
                        let d_off = u_off + self.cfg.up_u32_len;
                        prim_ae[idx] = [g_off, u_off, d_off, entry[3]];
                        prim_buckets[e].push(idx as u32);
                        prim_g_off[e] = g_off;
                        prim_pairs += 1;
                    } else if g_off != SLOT_OFFLOAD_SENTINEL
                        && arena_id == Some(1)
                        && self.ds_moe_grp_gu_ext.is_some()
                        && e < self.cfg.n_experts
                    {
                        let u_off = g_off + self.cfg.gate_u32_len;
                        let d_off = u_off + self.cfg.up_u32_len;
                        ext_ae[idx] = [g_off, u_off, d_off, entry[3]];
                        ext_buckets[e].push(idx as u32);
                        ext_g_off[e] = g_off;
                        ext_pairs += 1;
                    } else {
                        fallback_ae[idx] = entry;
                        fallback_pairs += 1;
                        if e < self.cfg.n_experts {
                            overflow_buckets[e].push(idx as u32);
                        }
                    }
                }
            }
        }

        let _guard = self.exec_lock.lock();
        if prim_pairs > 0 {
            self.dispatch_cold_batch_locked(
                false,
                batch_size,
                norm_slice,
                &prim_ae,
                &prim_buckets,
                &prim_g_off,
                prim_pairs,
                out,
            )?;
        }
        if ext_pairs > 0 {
            self.dispatch_cold_batch_locked(
                true,
                batch_size,
                norm_slice,
                &ext_ae,
                &ext_buckets,
                &ext_g_off,
                ext_pairs,
                out,
            )?;
        }
        let uma_pairs = prim_pairs + ext_pairs;

        let mut staged_pairs = 0u64;
        if fallback_pairs > 0 && self.staging_slots > 0 {
            if let Some(base_ptr) = self.arena.mapped_ptr {
                let unique_overflow: Vec<usize> = overflow_buckets
                    .iter()
                    .enumerate()
                    .filter_map(|(e, list)| if !list.is_empty() { Some(e) } else { None })
                    .collect();
                let stride = self.arena.slot_size_bytes;
                for wave in unique_overflow.chunks(self.staging_slots) {
                    let mut reqs: Vec<(usize, *mut u8, usize)> = Vec::with_capacity(wave.len());
                    for (s, &e) in wave.iter().enumerate() {
                        let slot_idx = self.resident_slot_cap + s;
                        let dst = unsafe { base_ptr.add(slot_idx * stride) };
                        reqs.push((e, dst, stride));
                    }
                    let ok_mask = fill_staging(&reqs);
                    let mut wave_ae = vec![[SLOT_OFFLOAD_SENTINEL; 4]; total_pairs];
                    let mut wave_buckets: Vec<Vec<u32>> = vec![Vec::new(); self.cfg.n_experts];
                    let mut wave_g_off: Vec<u32> = vec![SLOT_OFFLOAD_SENTINEL; self.cfg.n_experts];
                    let mut wave_pairs = 0u64;
                    for (s, &e) in wave.iter().enumerate() {
                        if !ok_mask.get(s).copied().unwrap_or(false) {
                            continue;
                        }
                        let slot_idx = self.resident_slot_cap + s;
                        let g_off = ((slot_idx * stride) / 4) as u32;
                        let u_off = g_off + self.cfg.gate_u32_len;
                        let d_off = u_off + self.cfg.up_u32_len;
                        wave_g_off[e] = g_off;
                        for &pair_idx in &overflow_buckets[e] {
                            let idx = pair_idx as usize;
                            let entry = fallback_ae[idx];
                            wave_ae[idx] = [g_off, u_off, d_off, entry[3]];
                            wave_buckets[e].push(pair_idx);
                            fallback_ae[idx] = [0u32; 4];
                            wave_pairs += 1;
                        }
                    }
                    if wave_pairs > 0 {
                        self.dispatch_cold_batch_locked(
                            false,
                            batch_size,
                            norm_slice,
                            &wave_ae,
                            &wave_buckets,
                            &wave_g_off,
                            wave_pairs,
                            out,
                        )?;
                        staged_pairs += wave_pairs;
                        fallback_pairs = fallback_pairs.saturating_sub(wave_pairs);
                    }
                }
            }
        }

        Ok((uma_pairs, staged_pairs, fallback_pairs))
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_cold_batch_locked(
        &self,
        use_ext: bool,
        batch_size: usize,
        norm_slice: &[f32],
        igpu_ae: &[[u32; 4]],
        buckets: &[Vec<u32>],
        bucket_g_off: &[u32],
        igpu_pairs: u64,
        out: &mut [f32],
    ) -> Result<(), String> {
        let (ds_gu, ds_down, ds_grp_gu, ds_grp_down) = if use_ext {
            (
                self.ds_moe_gu_ext
                    .ok_or("igpu ds_moe_gu_ext not initialized")?,
                self.ds_moe_down_ext
                    .ok_or("igpu ds_moe_down_ext not initialized")?,
                self.ds_moe_grp_gu_ext
                    .ok_or("igpu ds_moe_grp_gu_ext not initialized")?,
                self.ds_moe_grp_down_ext
                    .ok_or("igpu ds_moe_grp_down_ext not initialized")?,
            )
        } else {
            (
                self.ds_moe_gu,
                self.ds_moe_down,
                self.ds_moe_grp_gu,
                self.ds_moe_grp_down,
            )
        };
        let top_k = self.cfg.top_k;
        let total_pairs = batch_size * top_k;
        // Use Grouped TILE_M=8 GEMM whenever batch_size >= 4 so each cold expert's weights
        // are read ONCE from DDR5 across up to 8 tokens (3-4x faster prefill for coding harnesses).
        let use_grouped = batch_size >= 4
            && igpu_pairs >= 4
            && self.cfg.n_experts <= 256;
        let mut sorted_pairs: Vec<u32> = Vec::new();
        let mut tile_descs: Vec<[u32; 4]> = Vec::new();
        if use_grouped {
            sorted_pairs.reserve(igpu_pairs as usize);
            tile_descs.reserve((igpu_pairs as usize).div_ceil(8) + self.cfg.n_experts);
            for (e, list) in buckets.iter().enumerate() {
                if list.is_empty() {
                    continue;
                }
                let base = sorted_pairs.len() as u32;
                sorted_pairs.extend_from_slice(list);
                let g_off = bucket_g_off[e];
                let u_off = g_off + self.cfg.gate_u32_len;
                let d_off = u_off + self.cfg.up_u32_len;
                let cnt = list.len() as u32;
                let mut c = 0u32;
                while c < cnt {
                    let m = (cnt - c).min(8);
                    tile_descs.push([g_off, u_off, d_off, ((base + c) << 8) | m]);
                    c += 8;
                }
            }
        }

        let d = self.cfg.d_model;
        let n_ff = self.cfg.n_ff_exp;
        let d_padded = d.div_ceil(128) * 128;
        let ff_padded = n_ff.div_ceil(128) * 128;
        let gemv_d_cols = if self.cfg.is_clifford3 { d_padded } else { d };
        let moe_ff_cols = if self.cfg.is_clifford3 { ff_padded } else { n_ff };
        let block_ff = clifford3_dyadic_block_size(ff_padded);
        let norm_ff = 1.0f32 / (block_ff as f32).sqrt();

        unsafe {
            let x_ptr = self
                .x_in_buf
                .mapped_ptr
                .ok_or("igpu x_in_buf not mapped")?;
            std::ptr::copy_nonoverlapping(
                norm_slice.as_ptr() as *const u8,
                x_ptr,
                batch_size * gemv_d_cols * 4,
            );

            let ae_ptr = self
                .active_exp_buf
                .mapped_ptr
                .ok_or("igpu active_exp_buf not mapped")?;
            std::ptr::copy_nonoverlapping(
                igpu_ae.as_ptr() as *const u8,
                ae_ptr,
                total_pairs * 16,
            );

            if use_grouped {
                let gp_ptr = self
                    .group_pairs_buf
                    .mapped_ptr
                    .ok_or("igpu group_pairs_buf not mapped")?;
                std::ptr::copy_nonoverlapping(
                    sorted_pairs.as_ptr() as *const u8,
                    gp_ptr,
                    sorted_pairs.len() * 4,
                );
                let gt_ptr = self
                    .group_tiles_buf
                    .mapped_ptr
                    .ok_or("igpu group_tiles_buf not mapped")?;
                std::ptr::copy_nonoverlapping(
                    tile_descs.as_ptr() as *const u8,
                    gt_ptr,
                    tile_descs.len() * 16,
                );
                let gm_ptr = self
                    .group_meta_buf
                    .mapped_ptr
                    .ok_or("igpu group_meta_buf not mapped")?;
                let meta: [u32; 4] = [tile_descs.len() as u32, 0, 0, 0];
                std::ptr::copy_nonoverlapping(meta.as_ptr() as *const u8, gm_ptr, 16);
            }

            let y_ptr = self
                .y_out_buf
                .mapped_ptr
                .ok_or("igpu y_out_buf not mapped")?;
            std::ptr::write_bytes(y_ptr, 0, batch_size * d * 4);

            let dev = &self.device.device;
            let cmd = self.command_buffer;
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("igpu prefill reset_command_buffer: {}", e))?;
            dev.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| format!("igpu prefill begin_command_buffer: {}", e))?;

            let host_in_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::HOST_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            let compute_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            let host_out_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);

            if use_grouped {
                let fill_bytes = ((total_pairs * d * 4) as u64).min(self.moe_down_out_buf.size);
                dev.cmd_fill_buffer(cmd, self.moe_down_out_buf.buffer, 0, fill_bytes, 0);
                let fill_barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[host_in_barrier, fill_barrier],
                    &[],
                    &[],
                );
            } else {
                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[host_in_barrier],
                    &[],
                    &[],
                );
            }

            // 1. Gate + Up Projections (Grouped TILE_M=8 GEMM or 1-token batched GEMV)
            let pc_gu = MoeBatchedPushConstants {
                d_model: gemv_d_cols as u32,
                n_ff: n_ff as u32,
                top_k: top_k as u32,
                quant_type: self.cfg.quant_type,
            };
            if use_grouped {
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.moe_grp_gu_pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.moe_grp_gu_pipe_layout,
                    0,
                    &[ds_grp_gu],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.moe_grp_gu_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_gu),
                );
                dev.cmd_dispatch(cmd, (n_ff as u32).div_ceil(8), tile_descs.len() as u32, 2);
            } else {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.moe_gu_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.moe_gu_pipe_layout,
                    0,
                    &[ds_gu],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.moe_gu_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_gu),
                );
                dev.cmd_dispatch(cmd, (n_ff as u32).div_ceil(4), total_pairs as u32, 2);
            }

            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[compute_barrier],
                &[],
                &[],
            );

            // 2. SiLU + FWHT
            if self.use_fused_silu_fwht {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.silu_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.silu_pipe_layout,
                    0,
                    &[self.ds_silu],
                    &[],
                );
                let pc_sf = SiluMulFwhtPushConstants {
                    orig_dim: n_ff as u32,
                    padded_dim: ff_padded as u32,
                    block_size: block_ff as u32,
                    mask_offset_u32: 0,
                    norm_factor: norm_ff,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.silu_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_sf),
                );
                dev.cmd_dispatch(cmd, (ff_padded / block_ff) as u32, total_pairs as u32, 1);
            } else {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.silu_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.silu_pipe_layout,
                    0,
                    &[self.ds_silu],
                    &[],
                );
                let pc_s = SiluMulPushConstants {
                    num_elements: (total_pairs * n_ff) as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.silu_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_s),
                );
                dev.cmd_dispatch(cmd, ((total_pairs * n_ff) as u32).div_ceil(64), 1, 1);

                if self.cfg.is_clifford3 {
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );
                    record_dyadic_fwht_dispatches_batched(
                        &self.device,
                        cmd,
                        self.fwht_pipe_layout,
                        self.fwht_pipeline,
                        self.ds_fwht_act,
                        n_ff,
                        ff_padded,
                        self.cfg.versor_seed,
                        total_pairs as u32,
                    );
                }
            }

            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[compute_barrier],
                &[],
                &[],
            );

            // 3. Down projection + weighted reduction across batch tokens
            let pc_dn = MoeBatchedPushConstants {
                d_model: d as u32,
                n_ff: moe_ff_cols as u32,
                top_k: top_k as u32,
                quant_type: self.cfg.quant_type,
            };
            if use_grouped {
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.moe_grp_down_pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.moe_grp_down_pipe_layout,
                    0,
                    &[ds_grp_down],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.moe_grp_down_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_dn),
                );
                dev.cmd_dispatch(cmd, (d as u32).div_ceil(8), tile_descs.len() as u32, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.res_reduce_pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.res_reduce_pipe_layout,
                    0,
                    &[self.ds_res_reduce],
                    &[],
                );
                let pc_red = ResidualReduceTopkPushConstants {
                    d_model: d as u32,
                    top_k: top_k as u32,
                    _pad0: 0,
                    _pad1: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.res_reduce_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_red),
                );
                dev.cmd_dispatch(cmd, ((d / 4) as u32).div_ceil(64), batch_size as u32, 1);
            } else {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.moe_down_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.moe_down_pipe_layout,
                    0,
                    &[ds_down],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.moe_down_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_dn),
                );
                dev.cmd_dispatch(cmd, (d as u32).div_ceil(4), batch_size as u32, 1);
            }

            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[host_out_barrier],
                &[],
                &[],
            );

            dev.end_command_buffer(cmd)
                .map_err(|e| format!("igpu prefill end_command_buffer: {}", e))?;
            self.device
                .submit_and_wait(cmd, self.fence, 30_000_000_000)?;

            let y_slice = std::slice::from_raw_parts(y_ptr as *const f32, batch_size * d);
            for i in 0..(batch_size * d) {
                out[i] += y_slice[i];
            }
        }

        Ok(())
    }
}

impl Drop for IgpuUmaColdMoePipeline {
    fn drop(&mut self) {
        unsafe {
            let dev = &self.device.device;
            let _ = dev.device_wait_idle();
            if let Some(pool) = self.timestamp_pool {
                dev.destroy_query_pool(pool, None);
            }
            dev.destroy_fence(self.fence, None);
            dev.destroy_command_pool(self.command_pool, None);
            dev.destroy_descriptor_pool(self.descriptor_pool, None);
            for &(pipe, pl, dsl) in &[
                (self.moe_gu_pipeline, self.moe_gu_pipe_layout, self.moe_gu_layout),
                (self.silu_pipeline, self.silu_pipe_layout, self.silu_layout),
                (self.fwht_pipeline, self.fwht_pipe_layout, self.fwht_layout),
                (
                    self.moe_down_pipeline,
                    self.moe_down_pipe_layout,
                    self.moe_down_layout,
                ),
                (
                    self.moe_grp_gu_pipeline,
                    self.moe_grp_gu_pipe_layout,
                    self.moe_grp_gu_layout,
                ),
                (
                    self.moe_grp_down_pipeline,
                    self.moe_grp_down_pipe_layout,
                    self.moe_grp_down_layout,
                ),
                (
                    self.res_reduce_pipeline,
                    self.res_reduce_pipe_layout,
                    self.res_reduce_layout,
                ),
            ] {
                dev.destroy_pipeline(pipe, None);
                dev.destroy_pipeline_layout(pl, None);
                dev.destroy_descriptor_set_layout(dsl, None);
            }
        }
    }
}
