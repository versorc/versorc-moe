// ============================================================================
// VERSORC-TIERING: 100% VRAM RESIDENT FULL-MODEL SINGLE-SUBMIT PIPELINE
// License: Apache-2.0
//
// Executes the entire 16-layer MoE Transformer forward pass (Attention RMSNorm,
// Q/K/V Multi-Row Asym64 GEMV, Per-Head QK-Norm, RoPE, KV-Cache Store, FlashAttention
// SDPA, Output Projection + Residual Add, FFN RMSNorm, GPU Router + Softmax Top-K,
// Batched Multi-Expert Gate/Up/SiLU/Down, Final RMSNorm, and 50,304-row LM Head)
// inside a SINGLE Vulkan Command Buffer submission per token with ZERO descriptor
// updates and ZERO host-GPU ping-pong.
// ============================================================================

use ash::vk;
use std::sync::Arc;

use crate::tri_attractor::TriAttractorPushConstants;
use crate::vram_ash::GpuDeviceContext;
use crate::vram_kv_cache::{
    AttentionSdpaPushConstants, KvCacheStorePushConstants,
};
use crate::vulkan_dense::{
    RmsNormPushConstants, RopePushConstants, SiluMulPushConstants, RMSNORM_SPV, ROPE_SPV,
    SILU_MUL_SPV,
};

pub static KV_CACHE_STORE_F16_SPV: &[u8] = include_bytes!("../shaders/kv_cache_store_f16.spv");
pub static ATTENTION_SDPA_F16_SPV: &[u8] = include_bytes!("../shaders/attention_sdpa_f16.spv");
pub static QK_NORM_SPV: &[u8] = include_bytes!("../shaders/qk_norm.spv");
pub static MOE_ROUTER_TOPK_SPV: &[u8] = include_bytes!("../shaders/moe_router_topk.spv");
pub static ASYM64_GEMV_MULTIROW_SPV: &[u8] = include_bytes!("../shaders/asym64_gemv_multirow.spv");
pub static MOE_GATE_UP_BATCHED_SPV: &[u8] = include_bytes!("../shaders/moe_gate_up_batched.spv");
pub static MOE_DOWN_BATCHED_SPV: &[u8] = include_bytes!("../shaders/moe_down_batched.spv");

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct QkNormPushConstants {
    pub n_heads: u32,
    pub head_dim: u32,
    pub eps: f32,
    pub gamma_offset_f32: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MoeRouterTopkPushConstants {
    pub layer_idx: u32,
    pub d_model: u32,
    pub n_experts: u32,
    pub top_k: u32,
    pub norm_topk_prob: u32,
    pub routed_scale: f32,
    pub gate_u32_len: u32,
    pub up_u32_len: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MoeBatchedPushConstants {
    pub d_model: u32,
    pub n_ff: u32,
    pub top_k: u32,
    pub _pad0: u32,
}

#[derive(Debug, Clone)]
pub struct FullModelGpuConfig {
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub n_ff_exp: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub is_neox: bool,
    pub norm_topk_prob: bool,
    pub routed_scale: f32,
    pub has_qk_norm: bool,
    pub gate_u32_len: u32,
    pub up_u32_len: u32,
    pub lm_head_quant_type: u32,
}

pub struct LayerDenseOffsets {
    pub wq_offset_u32: u32,
    pub wk_offset_u32: u32,
    pub wv_offset_u32: u32,
    pub wo_offset_u32: u32,
    pub attn_norm_offset_f32: u32,
    pub ffn_norm_offset_f32: u32,
    pub q_norm_offset_f32: u32,
    pub k_norm_offset_f32: u32,
}

pub struct VramFullModelPipeline {
    pub device: Arc<GpuDeviceContext>,
    pub cfg: FullModelGpuConfig,
    pub layer_offsets: Vec<LayerDenseOffsets>,
    pub lm_head_offset_u32: u32,
    pub output_norm_offset_f32: u32,

    // Immutable DEVICE_LOCAL weight buffers
    pub dense_weights_buf: vk::Buffer,
    pub dense_weights_mem: vk::DeviceMemory,
    pub norms_buf: vk::Buffer,
    pub norms_mem: vk::DeviceMemory,
    pub routers_buf: vk::Buffer,
    pub routers_mem: vk::DeviceMemory,
    pub slot_table_buf: vk::Buffer,
    pub slot_table_mem: vk::DeviceMemory,

    // Persistent DEVICE_LOCAL KV-Cache buffer
    pub kv_buffer: vk::Buffer,
    pub kv_memory: vk::DeviceMemory,
    pub kv_total_bytes: u64,

    // Persistent DEVICE_LOCAL intermediate activation buffers
    pub normed_buf: vk::Buffer,
    pub normed_mem: vk::DeviceMemory,
    pub q_buf: vk::Buffer,
    pub q_mem: vk::DeviceMemory,
    pub k_buf: vk::Buffer,
    pub k_mem: vk::DeviceMemory,
    pub v_buf: vk::Buffer,
    pub v_mem: vk::DeviceMemory,
    pub ctx_buf: vk::Buffer,
    pub ctx_mem: vk::DeviceMemory,
    pub gate_buf: vk::Buffer,
    pub gate_mem: vk::DeviceMemory,
    pub up_buf: vk::Buffer,
    pub up_mem: vk::DeviceMemory,
    pub act_buf: vk::Buffer,
    pub act_mem: vk::DeviceMemory,
    pub active_experts_buf: vk::Buffer,
    pub active_experts_mem: vk::DeviceMemory,

    // Host-Visible / ReBAR boundary buffers (only ~210 KB total!)
    pub x_buf: vk::Buffer,
    pub x_mem: vk::DeviceMemory,
    pub x_ptr: *mut u8,
    pub logits_buf: vk::Buffer,
    pub logits_mem: vk::DeviceMemory,
    pub logits_ptr: *mut u8,
    pub trace_ids_buf: vk::Buffer,
    pub trace_ids_mem: vk::DeviceMemory,
    pub trace_ids_ptr: *mut u8,

    // Compute Pipelines & Layouts
    pub rmsnorm_layout: vk::DescriptorSetLayout,
    pub rmsnorm_pipe_layout: vk::PipelineLayout,
    pub rmsnorm_pipeline: vk::Pipeline,

    pub qk_norm_layout: vk::DescriptorSetLayout,
    pub qk_norm_pipe_layout: vk::PipelineLayout,
    pub qk_norm_pipeline: vk::Pipeline,

    pub rope_layout: vk::DescriptorSetLayout,
    pub rope_pipe_layout: vk::PipelineLayout,
    pub rope_pipeline: vk::Pipeline,

    pub kv_store_layout: vk::DescriptorSetLayout,
    pub kv_store_pipe_layout: vk::PipelineLayout,
    pub kv_store_pipeline: vk::Pipeline,

    pub sdpa_layout: vk::DescriptorSetLayout,
    pub sdpa_pipe_layout: vk::PipelineLayout,
    pub sdpa_pipeline: vk::Pipeline,

    pub gemv_layout: vk::DescriptorSetLayout,
    pub gemv_pipe_layout: vk::PipelineLayout,
    pub gemv_pipeline: vk::Pipeline,

    pub router_layout: vk::DescriptorSetLayout,
    pub router_pipe_layout: vk::PipelineLayout,
    pub router_pipeline: vk::Pipeline,

    pub moe_gate_up_layout: vk::DescriptorSetLayout,
    pub moe_gate_up_pipe_layout: vk::PipelineLayout,
    pub moe_gate_up_pipeline: vk::Pipeline,

    pub silu_layout: vk::DescriptorSetLayout,
    pub silu_pipe_layout: vk::PipelineLayout,
    pub silu_pipeline: vk::Pipeline,

    pub moe_down_layout: vk::DescriptorSetLayout,
    pub moe_down_pipe_layout: vk::PipelineLayout,
    pub moe_down_pipeline: vk::Pipeline,

    // Pre-bound static Descriptor Sets (0 updates at runtime)
    pub descriptor_pool: vk::DescriptorPool,
    pub ds_rmsnorm_x_to_normed: vk::DescriptorSet,
    pub ds_qk_norm_q: vk::DescriptorSet,
    pub ds_qk_norm_k: vk::DescriptorSet,
    pub ds_gemv_q: vk::DescriptorSet,
    pub ds_gemv_k: vk::DescriptorSet,
    pub ds_gemv_v: vk::DescriptorSet,
    pub ds_rope_q: vk::DescriptorSet,
    pub ds_rope_k: vk::DescriptorSet,
    pub ds_kv_store: vk::DescriptorSet,
    pub ds_sdpa: vk::DescriptorSet,
    pub ds_gemv_o: vk::DescriptorSet,
    pub ds_router: vk::DescriptorSet,
    pub ds_moe_gate_up: vk::DescriptorSet,
    pub ds_moe_silu: vk::DescriptorSet,
    pub ds_moe_down: vk::DescriptorSet,
    pub ds_gemv_lm_head: vk::DescriptorSet,

    // Execution Queue Synchronization
    pub command_pool: vk::CommandPool,
    pub command_buffer: vk::CommandBuffer,
    pub fence: vk::Fence,
}

unsafe impl Send for VramFullModelPipeline {}
unsafe impl Sync for VramFullModelPipeline {}

impl VramFullModelPipeline {
    /// Uploads a byte slice into a pure `DEVICE_LOCAL` buffer using a 16 MiB staging chunk transfer.
    fn upload_device_local_bytes(
        device: &Arc<GpuDeviceContext>,
        cmd_pool: vk::CommandPool,
        cmd_buf: vk::CommandBuffer,
        fence: vk::Fence,
        data: &[u8],
    ) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
        let total_size = data.len().max(64) as u64;
        let (dst_buf, dst_mem, _) = device.allocate_device_local_buffer(total_size, false)?;

        if data.is_empty() {
            return Ok((dst_buf, dst_mem));
        }

        let staging_cap = (16 * 1024 * 1024usize).min(data.len());
        let (stg_buf, stg_mem, stg_ptr_opt) =
            device.allocate_host_visible_staging_buffer(staging_cap as u64)?;
        let stg_ptr = stg_ptr_opt.ok_or_else(|| "Failed to map staging buffer".to_string())?;

        let mut offset = 0usize;
        while offset < data.len() {
            let chunk_len = (data.len() - offset).min(staging_cap);
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr().add(offset), stg_ptr, chunk_len);

                device
                    .device
                    .reset_command_buffer(cmd_buf, vk::CommandBufferResetFlags::empty())
                    .map_err(|e| format!("reset_command_buffer: {}", e))?;

                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                device
                    .device
                    .begin_command_buffer(cmd_buf, &begin)
                    .map_err(|e| format!("begin_command_buffer: {}", e))?;

                let region = vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(offset as u64)
                    .size(chunk_len as u64);
                device
                    .device
                    .cmd_copy_buffer(cmd_buf, stg_buf, dst_buf, &[region]);

                device
                    .device
                    .end_command_buffer(cmd_buf)
                    .map_err(|e| format!("end_command_buffer: {}", e))?;

                device
                    .device
                    .reset_fences(&[fence])
                    .map_err(|e| format!("reset_fences: {}", e))?;
                let submit =
                    vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd_buf));
                device
                    .device
                    .queue_submit(device.compute_queue, &[submit], fence)
                    .map_err(|e| format!("queue_submit: {}", e))?;
                device
                    .device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|e| format!("wait_for_fences: {}", e))?;
            }
            offset += chunk_len;
        }

        let _ = cmd_pool;
        unsafe {
            device.device.unmap_memory(stg_mem);
            device.device.destroy_buffer(stg_buf, None);
            device.device.free_memory(stg_mem, None);
        }

        Ok((dst_buf, dst_mem))
    }

    fn build_pipeline(
        device: &Arc<GpuDeviceContext>,
        bindings: &[vk::DescriptorSetLayoutBinding],
        pc_size: usize,
        spv_bytes: &[u8],
    ) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline), String> {
        let entry_name = std::ffi::CStr::from_bytes_with_nul(b"main\0").unwrap();
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
        let desc_layout = unsafe {
            device
                .device
                .create_descriptor_set_layout(&layout_info, None)
                .map_err(|e| format!("create_descriptor_set_layout: {}", e))?
        };

        let pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(pc_size as u32);
        let pipe_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&desc_layout))
            .push_constant_ranges(std::slice::from_ref(&pc_range));
        let pipe_layout = unsafe {
            device
                .device
                .create_pipeline_layout(&pipe_layout_info, None)
                .map_err(|e| format!("create_pipeline_layout: {}", e))?
        };

        let spv_words = ash::util::read_spv(&mut std::io::Cursor::new(spv_bytes))
            .map_err(|e| format!("read_spv: {}", e))?;
        let sm_info = vk::ShaderModuleCreateInfo::default().code(&spv_words);
        let shader_module = unsafe {
            device
                .device
                .create_shader_module(&sm_info, None)
                .map_err(|e| format!("create_shader_module: {}", e))?
        };

        let stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(entry_name);
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(pipe_layout);

        let pipeline = unsafe {
            let pipes = device
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
                .map_err(|(_, e)| format!("create_compute_pipelines: {}", e))?;
            device.device.destroy_shader_module(shader_module, None);
            pipes[0]
        };

        Ok((desc_layout, pipe_layout, pipeline))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create(
        device: Arc<GpuDeviceContext>,
        cfg: FullModelGpuConfig,
        arena_buf: vk::Buffer,
        dense_weights_blob: &[u8],
        norms_blob: &[f32],
        routers_blob: &[f32],
        slot_u32_offsets: &[u32],
        layer_offsets: Vec<LayerDenseOffsets>,
        lm_head_offset_u32: u32,
        output_norm_offset_f32: u32,
    ) -> Result<Self, String> {
        // 1. Command Pool, Buffer, Fence
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(device.compute_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe {
            device
                .device
                .create_command_pool(&pool_info, None)
                .map_err(|e| format!("create_command_pool: {}", e))?
        };
        let cmd_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let command_buffer = unsafe {
            device
                .device
                .allocate_command_buffers(&cmd_alloc)
                .map_err(|e| format!("allocate_command_buffers: {}", e))?[0]
        };
        let fence = unsafe {
            device
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("create_fence: {}", e))?
        };

        // 2. Upload Immutable Weight Buffers to pure DEVICE_LOCAL GDDR6
        let (dense_weights_buf, dense_weights_mem) = Self::upload_device_local_bytes(
            &device,
            command_pool,
            command_buffer,
            fence,
            dense_weights_blob,
        )?;
        let (norms_buf, norms_mem) = Self::upload_device_local_bytes(
            &device,
            command_pool,
            command_buffer,
            fence,
            bytemuck::cast_slice(norms_blob),
        )?;
        let (routers_buf, routers_mem) = Self::upload_device_local_bytes(
            &device,
            command_pool,
            command_buffer,
            fence,
            bytemuck::cast_slice(routers_blob),
        )?;
        let (slot_table_buf, slot_table_mem) = Self::upload_device_local_bytes(
            &device,
            command_pool,
            command_buffer,
            fence,
            bytemuck::cast_slice(slot_u32_offsets),
        )?;

        // 3. Allocate Persistent FP16 Compressed KV-Cache in pure DEVICE_LOCAL GDDR6 (2 bytes per element)
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_total_bytes =
            (cfg.n_layers * 2 * cfg.max_seq_len * kv_dim * std::mem::size_of::<u16>()) as u64;
        let (kv_buffer, kv_memory, _) = device.allocate_device_local_buffer(kv_total_bytes, false)?;

        // 4. Allocate Intermediate Activation Buffers in pure DEVICE_LOCAL GDDR6
        let d_bytes = (cfg.d_model * 4) as u64;
        let q_bytes = (q_dim * 4) as u64;
        let kv_vec_bytes = (kv_dim * 4) as u64;
        let moe_inter_bytes = (cfg.top_k * cfg.n_ff_exp * 4) as u64;
        let active_exp_bytes = (cfg.top_k * 16) as u64; // uvec4 per active expert

        let (normed_buf, normed_mem, _) = device.allocate_device_local_buffer(d_bytes, false)?;
        let (q_buf, q_mem, _) = device.allocate_device_local_buffer(q_bytes, false)?;
        let (k_buf, k_mem, _) = device.allocate_device_local_buffer(kv_vec_bytes, false)?;
        let (v_buf, v_mem, _) = device.allocate_device_local_buffer(kv_vec_bytes, false)?;
        let (ctx_buf, ctx_mem, _) = device.allocate_device_local_buffer(q_bytes, false)?;
        let (gate_buf, gate_mem, _) = device.allocate_device_local_buffer(moe_inter_bytes, false)?;
        let (up_buf, up_mem, _) = device.allocate_device_local_buffer(moe_inter_bytes, false)?;
        let (act_buf, act_mem, _) = device.allocate_device_local_buffer(moe_inter_bytes, false)?;
        let (active_experts_buf, active_experts_mem, _) =
            device.allocate_device_local_buffer(active_exp_bytes, false)?;

        // 5. Allocate Host-Mapped Boundary Buffers (x_buf in ReBAR, logits_buf & trace_ids_buf in HOST_CACHED RAM for fast GPU->Host DMA push)
        let logits_bytes = (cfg.vocab_size * 4) as u64;
        let trace_bytes = (cfg.n_layers * cfg.top_k * 4) as u64;

        let (x_buf, x_mem, x_ptr_opt) = device.allocate_device_local_buffer(d_bytes, true)?;
        let x_ptr = x_ptr_opt.ok_or_else(|| "Failed to map x_buf".to_string())?;

        let (logits_buf, logits_mem, logits_ptr_opt) =
            device.allocate_host_visible_staging_buffer(logits_bytes)?;
        let logits_ptr = logits_ptr_opt.ok_or_else(|| "Failed to map logits_buf".to_string())?;

        let (trace_ids_buf, trace_ids_mem, trace_ptr_opt) =
            device.allocate_host_visible_staging_buffer(trace_bytes)?;
        let trace_ids_ptr =
            trace_ptr_opt.ok_or_else(|| "Failed to map trace_ids_buf".to_string())?;

        // 6. Build All 9 Compute Pipelines
        let sb = |binding: u32| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };

        let (rmsnorm_layout, rmsnorm_pipe_layout, rmsnorm_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2)],
            std::mem::size_of::<RmsNormPushConstants>(),
            RMSNORM_SPV,
        )?;
        let (qk_norm_layout, qk_norm_pipe_layout, qk_norm_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1)],
            std::mem::size_of::<QkNormPushConstants>(),
            QK_NORM_SPV,
        )?;
        let (rope_layout, rope_pipe_layout, rope_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0)],
            std::mem::size_of::<RopePushConstants>(),
            ROPE_SPV,
        )?;
        let (kv_store_layout, kv_store_pipe_layout, kv_store_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2)],
            std::mem::size_of::<KvCacheStorePushConstants>(),
            KV_CACHE_STORE_F16_SPV,
        )?;
        let (sdpa_layout, sdpa_pipe_layout, sdpa_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2)],
            std::mem::size_of::<AttentionSdpaPushConstants>(),
            ATTENTION_SDPA_F16_SPV,
        )?;
        let (gemv_layout, gemv_pipe_layout, gemv_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2)],
            std::mem::size_of::<TriAttractorPushConstants>(),
            ASYM64_GEMV_MULTIROW_SPV,
        )?;
        let (router_layout, router_pipe_layout, router_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2), sb(3), sb(4)],
            std::mem::size_of::<MoeRouterTopkPushConstants>(),
            MOE_ROUTER_TOPK_SPV,
        )?;
        let (moe_gate_up_layout, moe_gate_up_pipe_layout, moe_gate_up_pipeline) =
            Self::build_pipeline(
                &device,
                &[sb(0), sb(1), sb(2), sb(3), sb(4)],
                std::mem::size_of::<MoeBatchedPushConstants>(),
                MOE_GATE_UP_BATCHED_SPV,
            )?;
        let (silu_layout, silu_pipe_layout, silu_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2)],
            std::mem::size_of::<SiluMulPushConstants>(),
            SILU_MUL_SPV,
        )?;
        let (moe_down_layout, moe_down_pipe_layout, moe_down_pipeline) = Self::build_pipeline(
            &device,
            &[sb(0), sb(1), sb(2), sb(3)],
            std::mem::size_of::<MoeBatchedPushConstants>(),
            MOE_DOWN_BATCHED_SPV,
        )?;

        // 7. Allocate and Permanently Bind All 16 Descriptor Sets
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(64)];
        let dpool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(24)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe {
            device
                .device
                .create_descriptor_pool(&dpool_info, None)
                .map_err(|e| format!("create_descriptor_pool: {}", e))?
        };

        let layouts = [
            rmsnorm_layout,     // 0: ds_rmsnorm_x_to_normed
            qk_norm_layout,     // 1: ds_qk_norm_q
            qk_norm_layout,     // 2: ds_qk_norm_k
            gemv_layout,        // 3: ds_gemv_q
            gemv_layout,        // 4: ds_gemv_k
            gemv_layout,        // 5: ds_gemv_v
            rope_layout,        // 6: ds_rope_q
            rope_layout,        // 7: ds_rope_k
            kv_store_layout,    // 8: ds_kv_store
            sdpa_layout,        // 9: ds_sdpa
            gemv_layout,        // 10: ds_gemv_o
            router_layout,      // 11: ds_router
            moe_gate_up_layout, // 12: ds_moe_gate_up
            silu_layout,        // 13: ds_moe_silu
            moe_down_layout,    // 14: ds_moe_down
            gemv_layout,        // 15: ds_gemv_lm_head
        ];
        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&layouts);
        let sets = unsafe {
            device
                .device
                .allocate_descriptor_sets(&ds_alloc)
                .map_err(|e| format!("allocate_descriptor_sets: {}", e))?
        };

        let ds_rmsnorm_x_to_normed = sets[0];
        let ds_qk_norm_q = sets[1];
        let ds_qk_norm_k = sets[2];
        let ds_gemv_q = sets[3];
        let ds_gemv_k = sets[4];
        let ds_gemv_v = sets[5];
        let ds_rope_q = sets[6];
        let ds_rope_k = sets[7];
        let ds_kv_store = sets[8];
        let ds_sdpa = sets[9];
        let ds_gemv_o = sets[10];
        let ds_router = sets[11];
        let ds_moe_gate_up = sets[12];
        let ds_moe_silu = sets[13];
        let ds_moe_down = sets[14];
        let ds_gemv_lm_head = sets[15];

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
            unsafe {
                device.device.update_descriptor_sets(&writes, &[]);
            }
        };

        bind_set(ds_rmsnorm_x_to_normed, &[x_buf, norms_buf, normed_buf]);
        bind_set(ds_qk_norm_q, &[q_buf, norms_buf]);
        bind_set(ds_qk_norm_k, &[k_buf, norms_buf]);
        bind_set(ds_gemv_q, &[dense_weights_buf, normed_buf, q_buf]);
        bind_set(ds_gemv_k, &[dense_weights_buf, normed_buf, k_buf]);
        bind_set(ds_gemv_v, &[dense_weights_buf, normed_buf, v_buf]);
        bind_set(ds_rope_q, &[q_buf]);
        bind_set(ds_rope_k, &[k_buf]);
        bind_set(ds_kv_store, &[k_buf, v_buf, kv_buffer]);
        bind_set(ds_sdpa, &[q_buf, kv_buffer, ctx_buf]);
        bind_set(ds_gemv_o, &[dense_weights_buf, ctx_buf, x_buf]);
        bind_set(
            ds_router,
            &[
                routers_buf,
                normed_buf,
                slot_table_buf,
                active_experts_buf,
                trace_ids_buf,
            ],
        );
        bind_set(
            ds_moe_gate_up,
            &[arena_buf, normed_buf, active_experts_buf, gate_buf, up_buf],
        );
        bind_set(ds_moe_silu, &[gate_buf, up_buf, act_buf]);
        bind_set(
            ds_moe_down,
            &[arena_buf, act_buf, active_experts_buf, x_buf],
        );
        bind_set(
            ds_gemv_lm_head,
            &[dense_weights_buf, normed_buf, logits_buf],
        );

        Ok(Self {
            device,
            cfg,
            layer_offsets,
            lm_head_offset_u32,
            output_norm_offset_f32,
            dense_weights_buf,
            dense_weights_mem,
            norms_buf,
            norms_mem,
            routers_buf,
            routers_mem,
            slot_table_buf,
            slot_table_mem,
            kv_buffer,
            kv_memory,
            kv_total_bytes,
            normed_buf,
            normed_mem,
            q_buf,
            q_mem,
            k_buf,
            k_mem,
            v_buf,
            v_mem,
            ctx_buf,
            ctx_mem,
            gate_buf,
            gate_mem,
            up_buf,
            up_mem,
            act_buf,
            act_mem,
            active_experts_buf,
            active_experts_mem,
            x_buf,
            x_mem,
            x_ptr,
            logits_buf,
            logits_mem,
            logits_ptr,
            trace_ids_buf,
            trace_ids_mem,
            trace_ids_ptr,
            rmsnorm_layout,
            rmsnorm_pipe_layout,
            rmsnorm_pipeline,
            qk_norm_layout,
            qk_norm_pipe_layout,
            qk_norm_pipeline,
            rope_layout,
            rope_pipe_layout,
            rope_pipeline,
            kv_store_layout,
            kv_store_pipe_layout,
            kv_store_pipeline,
            sdpa_layout,
            sdpa_pipe_layout,
            sdpa_pipeline,
            gemv_layout,
            gemv_pipe_layout,
            gemv_pipeline,
            router_layout,
            router_pipe_layout,
            router_pipeline,
            moe_gate_up_layout,
            moe_gate_up_pipe_layout,
            moe_gate_up_pipeline,
            silu_layout,
            silu_pipe_layout,
            silu_pipeline,
            moe_down_layout,
            moe_down_pipe_layout,
            moe_down_pipeline,
            descriptor_pool,
            ds_rmsnorm_x_to_normed,
            ds_qk_norm_q,
            ds_qk_norm_k,
            ds_gemv_q,
            ds_gemv_k,
            ds_gemv_v,
            ds_rope_q,
            ds_rope_k,
            ds_kv_store,
            ds_sdpa,
            ds_gemv_o,
            ds_router,
            ds_moe_gate_up,
            ds_moe_silu,
            ds_moe_down,
            ds_gemv_lm_head,
            command_pool,
            command_buffer,
            fence,
        })
    }

    /// Executes the entire 16-layer Transformer + MoE + LM Head in a single Vulkan command buffer submission.
    pub fn forward_full_token(
        &self,
        x_embd: &[f32],
        pos: usize,
        compute_logits: bool,
        out_logits: &mut [f32],
        out_trace_ids: &mut [u32],
    ) -> Result<(), String> {
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let n_ff = self.cfg.n_ff_exp;
        let top_k = self.cfg.top_k;
        let n_experts = self.cfg.n_experts;

        if x_embd.len() < d {
            return Err("x_embd length < d_model".to_string());
        }
        if pos >= self.cfg.max_seq_len {
            return Err(format!(
                "pos {} >= max_seq_len {}",
                pos, self.cfg.max_seq_len
            ));
        }

        // Copy token embedding (8 KiB) into mapped x_buf
        unsafe {
            std::ptr::copy_nonoverlapping(
                x_embd.as_ptr() as *const u8,
                self.x_ptr,
                d * std::mem::size_of::<f32>(),
            );
        }

        let dev = &self.device.device;
        let cmd = self.command_buffer;

        let compute_barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);

        unsafe {
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {}", e))?;

            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            dev.begin_command_buffer(cmd, &begin)
                .map_err(|e| format!("begin_command_buffer: {}", e))?;

            // Host-write barrier for x_buf
            let host_in_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::HOST_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            dev.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[host_in_barrier],
                &[],
                &[],
            );

            let wg_q = ((q_dim as u32) + 3) / 4;
            let wg_kv = ((kv_dim as u32) + 3) / 4;
            let wg_d = ((d as u32) + 3) / 4;
            let wg_rope_q = ((nh * (hd / 2)) as u32 + 63) / 64;
            let wg_rope_k = ((nkv * (hd / 2)) as u32 + 63) / 64;
            let wg_kv_store = (((kv_dim / 2) as u32) + 63) / 64;
            let wg_nff = ((n_ff as u32) + 3) / 4;
            let wg_silu = ((top_k * n_ff) as u32 + 63) / 64;
            let sdpa_scale = 1.0f32 / (hd as f32).sqrt();

            for l in 0..self.cfg.n_layers {
                let lo = &self.layer_offsets[l];

                // 1. Attention Pre-RMSNorm: x_buf -> normed_buf
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.rmsnorm_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.rmsnorm_pipe_layout,
                    0,
                    &[self.ds_rmsnorm_x_to_normed],
                    &[],
                );
                let pc_an = RmsNormPushConstants {
                    d_model: d as u32,
                    eps: self.cfg.eps,
                    _pad0: lo.attn_norm_offset_f32,
                    _pad1: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.rmsnorm_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_an),
                );
                dev.cmd_dispatch(cmd, 1, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 2. Concurrent Q, K, V Projections: normed_buf -> q_buf, k_buf, v_buf
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.gemv_pipeline);

                // Q
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gemv_pipe_layout,
                    0,
                    &[self.ds_gemv_q],
                    &[],
                );
                let pc_q = TriAttractorPushConstants {
                    d_model: d as u32,
                    n_rows: q_dim as u32,
                    quant_type: 5,
                    routing_weight: 1.0,
                    out_offset: 0,
                    weights_offset_u32: lo.wq_offset_u32,
                    accumulate: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.gemv_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_q),
                );
                dev.cmd_dispatch(cmd, wg_q, 1, 1);

                // K
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gemv_pipe_layout,
                    0,
                    &[self.ds_gemv_k],
                    &[],
                );
                let pc_k = TriAttractorPushConstants {
                    d_model: d as u32,
                    n_rows: kv_dim as u32,
                    quant_type: 5,
                    routing_weight: 1.0,
                    out_offset: 0,
                    weights_offset_u32: lo.wk_offset_u32,
                    accumulate: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.gemv_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_k),
                );
                dev.cmd_dispatch(cmd, wg_kv, 1, 1);

                // V
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gemv_pipe_layout,
                    0,
                    &[self.ds_gemv_v],
                    &[],
                );
                let pc_v = TriAttractorPushConstants {
                    d_model: d as u32,
                    n_rows: kv_dim as u32,
                    quant_type: 5,
                    routing_weight: 1.0,
                    out_offset: 0,
                    weights_offset_u32: lo.wv_offset_u32,
                    accumulate: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.gemv_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_v),
                );
                dev.cmd_dispatch(cmd, wg_kv, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 3. Per-Head QK-Norm (in-place on q_buf and k_buf)
                if self.cfg.has_qk_norm {
                    dev.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.qk_norm_pipeline,
                    );

                    // Q-Norm (full-vector d_model RMSNorm before head reshape, per OlmoeAttention / llama.cpp)
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.qk_norm_pipe_layout,
                        0,
                        &[self.ds_qk_norm_q],
                        &[],
                    );
                    let pc_qkn_q = QkNormPushConstants {
                        n_heads: 1,
                        head_dim: q_dim as u32,
                        eps: self.cfg.eps,
                        gamma_offset_f32: lo.q_norm_offset_f32,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.qk_norm_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_qkn_q),
                    );
                    dev.cmd_dispatch(cmd, 1, 1, 1);

                    // K-Norm (full-vector kv_dim RMSNorm before head reshape, per OlmoeAttention / llama.cpp)
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.qk_norm_pipe_layout,
                        0,
                        &[self.ds_qk_norm_k],
                        &[],
                    );
                    let pc_qkn_k = QkNormPushConstants {
                        n_heads: 1,
                        head_dim: kv_dim as u32,
                        eps: self.cfg.eps,
                        gamma_offset_f32: lo.k_norm_offset_f32,
                    };
                    dev.cmd_push_constants(
                        cmd,
                        self.qk_norm_pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc_qkn_k),
                    );
                    dev.cmd_dispatch(cmd, 1, 1, 1);

                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_barrier],
                        &[],
                        &[],
                    );
                }

                // 4. RoPE (in-place on q_buf and k_buf)
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.rope_pipeline);

                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.rope_pipe_layout,
                    0,
                    &[self.ds_rope_q],
                    &[],
                );
                let pc_rope_q = RopePushConstants {
                    pos: pos as u32,
                    n_heads: nh as u32,
                    head_dim: hd as u32,
                    rope_theta: self.cfg.rope_theta,
                    is_neox: if self.cfg.is_neox { 1 } else { 0 },
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.rope_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_rope_q),
                );
                dev.cmd_dispatch(cmd, wg_rope_q, 1, 1);

                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.rope_pipe_layout,
                    0,
                    &[self.ds_rope_k],
                    &[],
                );
                let pc_rope_k = RopePushConstants {
                    pos: pos as u32,
                    n_heads: nkv as u32,
                    head_dim: hd as u32,
                    rope_theta: self.cfg.rope_theta,
                    is_neox: if self.cfg.is_neox { 1 } else { 0 },
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.rope_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_rope_k),
                );
                dev.cmd_dispatch(cmd, wg_rope_k, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 5. KV-Cache Store: k_buf, v_buf -> kv_buffer[l, pos]
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.kv_store_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.kv_store_pipe_layout,
                    0,
                    &[self.ds_kv_store],
                    &[],
                );
                let pc_store = KvCacheStorePushConstants {
                    layer_idx: l as u32,
                    pos: pos as u32,
                    kv_dim: kv_dim as u32,
                    max_seq_len: self.cfg.max_seq_len as u32,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.kv_store_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_store),
                );
                dev.cmd_dispatch(cmd, wg_kv_store, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 6. FlashAttention SDPA: q_buf, kv_buffer -> ctx_buf
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.sdpa_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.sdpa_pipe_layout,
                    0,
                    &[self.ds_sdpa],
                    &[],
                );
                let pc_sdpa = AttentionSdpaPushConstants {
                    layer_idx: l as u32,
                    pos: pos as u32,
                    nh: nh as u32,
                    nkv: nkv as u32,
                    head_dim: hd as u32,
                    max_seq_len: self.cfg.max_seq_len as u32,
                    scale: sdpa_scale,
                    _pad0: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.sdpa_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_sdpa),
                );
                dev.cmd_dispatch(cmd, nh as u32, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 7. Output Projection O + Residual Add: x_buf += W_o * ctx_buf
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.gemv_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gemv_pipe_layout,
                    0,
                    &[self.ds_gemv_o],
                    &[],
                );
                let pc_o = TriAttractorPushConstants {
                    d_model: q_dim as u32,
                    n_rows: d as u32,
                    quant_type: 5,
                    routing_weight: 1.0,
                    out_offset: 0,
                    weights_offset_u32: lo.wo_offset_u32,
                    accumulate: 1,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.gemv_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_o),
                );
                dev.cmd_dispatch(cmd, wg_d, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 8. FFN Pre-RMSNorm: x_buf -> normed_buf
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.rmsnorm_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.rmsnorm_pipe_layout,
                    0,
                    &[self.ds_rmsnorm_x_to_normed],
                    &[],
                );
                let pc_fn = RmsNormPushConstants {
                    d_model: d as u32,
                    eps: self.cfg.eps,
                    _pad0: lo.ffn_norm_offset_f32,
                    _pad1: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.rmsnorm_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_fn),
                );
                dev.cmd_dispatch(cmd, 1, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 9. GPU Router GEMV + Softmax + Top-K Selection
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.router_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.router_pipe_layout,
                    0,
                    &[self.ds_router],
                    &[],
                );
                let pc_router = MoeRouterTopkPushConstants {
                    layer_idx: l as u32,
                    d_model: d as u32,
                    n_experts: n_experts as u32,
                    top_k: top_k as u32,
                    norm_topk_prob: if self.cfg.norm_topk_prob { 1 } else { 0 },
                    routed_scale: self.cfg.routed_scale,
                    gate_u32_len: self.cfg.gate_u32_len,
                    up_u32_len: self.cfg.up_u32_len,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.router_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_router),
                );
                dev.cmd_dispatch(cmd, 1, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 10. Batched Multi-Expert Gate + Up Projections (all top_k experts in parallel)
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.moe_gate_up_pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.moe_gate_up_pipe_layout,
                    0,
                    &[self.ds_moe_gate_up],
                    &[],
                );
                let pc_moe = MoeBatchedPushConstants {
                    d_model: d as u32,
                    n_ff: n_ff as u32,
                    top_k: top_k as u32,
                    _pad0: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.moe_gate_up_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_moe),
                );
                dev.cmd_dispatch(cmd, wg_nff, top_k as u32, 2);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 11. Batched SwiGLU Activation across all top_k * n_ff elements
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.silu_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.silu_pipe_layout,
                    0,
                    &[self.ds_moe_silu],
                    &[],
                );
                let pc_silu = SiluMulPushConstants {
                    num_elements: (top_k * n_ff) as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.silu_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_silu),
                );
                dev.cmd_dispatch(cmd, wg_silu, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 12. Batched Multi-Expert Down Projection + Fused Residual Add into x_buf
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.moe_down_pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.moe_down_pipe_layout,
                    0,
                    &[self.ds_moe_down],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    self.moe_down_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_moe),
                );
                dev.cmd_dispatch(cmd, wg_d, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );
            }

            if compute_logits {
                // 13. Final Output RMSNorm: x_buf -> normed_buf
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.rmsnorm_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.rmsnorm_pipe_layout,
                    0,
                    &[self.ds_rmsnorm_x_to_normed],
                    &[],
                );
                let pc_on = RmsNormPushConstants {
                    d_model: d as u32,
                    eps: self.cfg.eps,
                    _pad0: self.output_norm_offset_f32,
                    _pad1: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.rmsnorm_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_on),
                );
                dev.cmd_dispatch(cmd, 1, 1, 1);

                dev.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_barrier],
                    &[],
                    &[],
                );

                // 14. LM Head Projection (vocab_size x d_model Asym64): normed_buf -> logits_buf
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.gemv_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gemv_pipe_layout,
                    0,
                    &[self.ds_gemv_lm_head],
                    &[],
                );
                let pc_lm = TriAttractorPushConstants {
                    d_model: d as u32,
                    n_rows: self.cfg.vocab_size as u32,
                    quant_type: self.cfg.lm_head_quant_type,
                    routing_weight: 1.0,
                    out_offset: 0,
                    weights_offset_u32: self.lm_head_offset_u32,
                    accumulate: 0,
                    _pad2: 0,
                };
                dev.cmd_push_constants(
                    cmd,
                    self.gemv_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_lm),
                );
                let wg_vocab = ((self.cfg.vocab_size as u32) + 3) / 4;
                dev.cmd_dispatch(cmd, wg_vocab, 1, 1);
            }

            // Host-read barrier for logits_buf and trace_ids_buf
            let host_out_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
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
                .map_err(|e| format!("end_command_buffer: {}", e))?;

            // Single submit + single fence wait for the entire 16-layer forward pass!
            dev.reset_fences(&[self.fence])
                .map_err(|e| format!("reset_fences: {}", e))?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            dev.queue_submit(self.device.compute_queue, &[submit], self.fence)
                .map_err(|e| format!("queue_submit: {}", e))?;
            dev.wait_for_fences(&[self.fence], true, 5_000_000_000)
                .map_err(|e| format!("wait_for_fences: {}", e))?;

            if compute_logits && out_logits.len() >= self.cfg.vocab_size {
                std::ptr::copy_nonoverlapping(
                    self.logits_ptr as *const f32,
                    out_logits.as_mut_ptr(),
                    self.cfg.vocab_size,
                );
            }

            let n_trace = self.cfg.n_layers * self.cfg.top_k;
            if out_trace_ids.len() >= n_trace {
                std::ptr::copy_nonoverlapping(
                    self.trace_ids_ptr as *const u32,
                    out_trace_ids.as_mut_ptr(),
                    n_trace,
                );
            }
        }

        Ok(())
    }
}

impl Drop for VramFullModelPipeline {
    fn drop(&mut self) {
        unsafe {
            let dev = &self.device.device;
            let _ = dev.device_wait_idle();

            dev.destroy_fence(self.fence, None);
            dev.free_command_buffers(self.command_pool, &[self.command_buffer]);
            dev.destroy_command_pool(self.command_pool, None);

            dev.destroy_descriptor_pool(self.descriptor_pool, None);

            for &(buf, mem) in &[
                (self.dense_weights_buf, self.dense_weights_mem),
                (self.norms_buf, self.norms_mem),
                (self.routers_buf, self.routers_mem),
                (self.slot_table_buf, self.slot_table_mem),
                (self.kv_buffer, self.kv_memory),
                (self.normed_buf, self.normed_mem),
                (self.q_buf, self.q_mem),
                (self.k_buf, self.k_mem),
                (self.v_buf, self.v_mem),
                (self.ctx_buf, self.ctx_mem),
                (self.gate_buf, self.gate_mem),
                (self.up_buf, self.up_mem),
                (self.act_buf, self.act_mem),
                (self.active_experts_buf, self.active_experts_mem),
            ] {
                dev.destroy_buffer(buf, None);
                dev.free_memory(mem, None);
            }

            dev.unmap_memory(self.x_mem);
            dev.destroy_buffer(self.x_buf, None);
            dev.free_memory(self.x_mem, None);

            dev.unmap_memory(self.logits_mem);
            dev.destroy_buffer(self.logits_buf, None);
            dev.free_memory(self.logits_mem, None);

            dev.unmap_memory(self.trace_ids_mem);
            dev.destroy_buffer(self.trace_ids_buf, None);
            dev.free_memory(self.trace_ids_mem, None);

            for &(pipe, playout, dlayout) in &[
                (
                    self.rmsnorm_pipeline,
                    self.rmsnorm_pipe_layout,
                    self.rmsnorm_layout,
                ),
                (
                    self.qk_norm_pipeline,
                    self.qk_norm_pipe_layout,
                    self.qk_norm_layout,
                ),
                (self.rope_pipeline, self.rope_pipe_layout, self.rope_layout),
                (
                    self.kv_store_pipeline,
                    self.kv_store_pipe_layout,
                    self.kv_store_layout,
                ),
                (self.sdpa_pipeline, self.sdpa_pipe_layout, self.sdpa_layout),
                (self.gemv_pipeline, self.gemv_pipe_layout, self.gemv_layout),
                (
                    self.router_pipeline,
                    self.router_pipe_layout,
                    self.router_layout,
                ),
                (
                    self.moe_gate_up_pipeline,
                    self.moe_gate_up_pipe_layout,
                    self.moe_gate_up_layout,
                ),
                (self.silu_pipeline, self.silu_pipe_layout, self.silu_layout),
                (
                    self.moe_down_pipeline,
                    self.moe_down_pipe_layout,
                    self.moe_down_layout,
                ),
            ] {
                dev.destroy_pipeline(pipe, None);
                dev.destroy_pipeline_layout(playout, None);
                dev.destroy_descriptor_set_layout(dlayout, None);
            }
        }
    }
}
