// ============================================================================
// VERSORC-TIERING: VRAM KV-CACHE & SCALED DOT-PRODUCT ATTENTION (SDPA)
// License: Apache-2.0
//
// 100% GPU Device-Local KV-Cache and Multi-Head / Grouped-Query FlashAttention:
// 1. Manages persistent KV tensor buffer in RTX 4050 GDDR6 VRAM
// 2. Coalesced KV-Cache write directly on GPU
// 3. Online Softmax (FlashAttention) SDPA with zero score buffer allocations
// ============================================================================

use crate::vram_ash::GpuDeviceContext;
use ash::vk;
use std::sync::Arc;

pub static KV_CACHE_STORE_SPV: &[u8] = include_bytes!("../shaders/kv_cache_store.spv");
pub static ATTENTION_SDPA_SPV: &[u8] = include_bytes!("../shaders/attention_sdpa.spv");

pub const ATTN_SCRATCH_BYTES: usize = 256 * 1024; // 256 KiB scratch buffers (up to 65,536 f32)

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct KvCacheStorePushConstants {
    pub layer_idx: u32,
    pub pos: u32,
    pub kv_dim: u32,
    pub max_seq_len: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AttentionSdpaPushConstants {
    pub layer_idx: u32,
    pub pos: u32,
    pub nh: u32,
    pub nkv: u32,
    pub head_dim: u32,
    pub max_seq_len: u32,
    pub scale: f32,
    pub _pad0: u32,
}

/// Persistent device-local KV-Cache and attention execution pipeline.
pub struct VramKvCacheAttentionPipeline {
    pub device: Arc<GpuDeviceContext>,
    pub n_layers: usize,
    pub max_seq_len: usize,
    pub nh: usize,
    pub nkv: usize,
    pub head_dim: usize,

    pub kv_buffer: vk::Buffer,
    pub kv_memory: vk::DeviceMemory,
    pub kv_total_bytes: u64,

    pub store_desc_layout: vk::DescriptorSetLayout,
    pub store_pipe_layout: vk::PipelineLayout,
    pub store_pipeline: vk::Pipeline,
    pub store_desc_set: vk::DescriptorSet,

    pub sdpa_desc_layout: vk::DescriptorSetLayout,
    pub sdpa_pipe_layout: vk::PipelineLayout,
    pub sdpa_pipeline: vk::Pipeline,
    pub sdpa_desc_set: vk::DescriptorSet,

    pub descriptor_pool: vk::DescriptorPool,
    pub command_pool: vk::CommandPool,
    pub command_buffer: vk::CommandBuffer,
    pub fence: vk::Fence,

    pub q_buf: vk::Buffer,
    pub q_mem: vk::DeviceMemory,
    pub q_ptr: *mut u8,

    pub k_buf: vk::Buffer,
    pub k_mem: vk::DeviceMemory,
    pub k_ptr: *mut u8,

    pub v_buf: vk::Buffer,
    pub v_mem: vk::DeviceMemory,
    pub v_ptr: *mut u8,

    pub ctx_buf: vk::Buffer,
    pub ctx_mem: vk::DeviceMemory,
    pub ctx_ptr: *mut u8,
}

unsafe impl Send for VramKvCacheAttentionPipeline {}
unsafe impl Sync for VramKvCacheAttentionPipeline {}

impl VramKvCacheAttentionPipeline {
    /// Creates a persistent VRAM KV-Cache and FlashAttention pipeline.
    pub fn create(
        device: Arc<GpuDeviceContext>,
        n_layers: usize,
        max_seq_len: usize,
        nh: usize,
        nkv: usize,
        head_dim: usize,
    ) -> Result<Self, String> {
        let entry_name = c"main";
        let kv_dim = nkv * head_dim;

        // Total memory: n_layers * 2 * max_seq_len * kv_dim * sizeof(f32)
        let total_floats = n_layers * 2 * max_seq_len * kv_dim;
        let kv_total_bytes = (total_floats * std::mem::size_of::<f32>()) as u64;

        // 1. Allocate main persistent KV-Cache buffer in RTX 4050 GDDR6 VRAM
        let (kv_buffer, kv_memory, _) =
            device.allocate_device_local_buffer(kv_total_bytes, false)?;

        // 2. Allocate Descriptor Pool
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(16)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(8)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe {
            device
                .device
                .create_descriptor_pool(&pool_info, None)
                .map_err(|e| format!("KvCache create_descriptor_pool failed: {}", e))?
        };

        // 3. Store Pipeline Layout (bindings: 0=InK, 1=InV, 2=KvCache)
        let store_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let store_layout_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(&store_bindings);
        let store_desc_layout = unsafe {
            device
                .device
                .create_descriptor_set_layout(&store_layout_info, None)
                .map_err(|e| format!("Failed to create store descriptor set layout: {}", e))?
        };

        let store_pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<KvCacheStorePushConstants>() as u32);
        let store_pipe_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&store_desc_layout))
            .push_constant_ranges(std::slice::from_ref(&store_pc_range));
        let store_pipe_layout = unsafe {
            device
                .device
                .create_pipeline_layout(&store_pipe_layout_info, None)
                .map_err(|e| format!("Failed to create store pipeline layout: {}", e))?
        };

        let store_spv = ash::util::read_spv(&mut std::io::Cursor::new(KV_CACHE_STORE_SPV))
            .map_err(|e| format!("Failed to parse store SPIR-V: {}", e))?;
        let store_sm_info = vk::ShaderModuleCreateInfo::default().code(&store_spv);
        let store_shader_module = unsafe {
            device
                .device
                .create_shader_module(&store_sm_info, None)
                .map_err(|e| format!("Failed to create store shader module: {}", e))?
        };
        let store_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(store_shader_module)
            .name(entry_name);
        let store_pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(store_stage)
            .layout(store_pipe_layout);
        let store_pipeline = unsafe {
            let pipes = device
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[store_pipe_info], None)
                .map_err(|(_, e)| format!("create_compute_pipelines for store failed: {}", e))?;
            device
                .device
                .destroy_shader_module(store_shader_module, None);
            pipes[0]
        };

        // 4. SDPA Pipeline Layout (bindings: 0=InQ, 1=KvCache, 2=OutCtx)
        let sdpa_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let sdpa_layout_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(&sdpa_bindings);
        let sdpa_desc_layout = unsafe {
            device
                .device
                .create_descriptor_set_layout(&sdpa_layout_info, None)
                .map_err(|e| format!("Failed to create sdpa descriptor set layout: {}", e))?
        };

        let sdpa_pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<AttentionSdpaPushConstants>() as u32);
        let sdpa_pipe_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&sdpa_desc_layout))
            .push_constant_ranges(std::slice::from_ref(&sdpa_pc_range));
        let sdpa_pipe_layout = unsafe {
            device
                .device
                .create_pipeline_layout(&sdpa_pipe_layout_info, None)
                .map_err(|e| format!("Failed to create sdpa pipeline layout: {}", e))?
        };

        let sdpa_spv = ash::util::read_spv(&mut std::io::Cursor::new(ATTENTION_SDPA_SPV))
            .map_err(|e| format!("Failed to parse sdpa SPIR-V: {}", e))?;
        let sdpa_sm_info = vk::ShaderModuleCreateInfo::default().code(&sdpa_spv);
        let sdpa_shader_module = unsafe {
            device
                .device
                .create_shader_module(&sdpa_sm_info, None)
                .map_err(|e| format!("Failed to create sdpa shader module: {}", e))?
        };
        let sdpa_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(sdpa_shader_module)
            .name(entry_name);
        let sdpa_pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(sdpa_stage)
            .layout(sdpa_pipe_layout);
        let sdpa_pipeline = unsafe {
            let pipes = device
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[sdpa_pipe_info], None)
                .map_err(|(_, e)| format!("create_compute_pipelines for sdpa failed: {}", e))?;
            device
                .device
                .destroy_shader_module(sdpa_shader_module, None);
            pipes[0]
        };

        // 5. Allocate Descriptor Sets
        let set_layouts = [store_desc_layout, sdpa_desc_layout];
        let set_alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&set_layouts);
        let sets = unsafe {
            device
                .device
                .allocate_descriptor_sets(&set_alloc_info)
                .map_err(|e| format!("allocate_descriptor_sets failed: {}", e))?
        };
        let store_desc_set = sets[0];
        let sdpa_desc_set = sets[1];

        // 6. Scratch Device-Local ReBAR/UMA Buffers
        let (q_buf, q_mem, q_ptr_opt) =
            device.allocate_device_local_buffer(ATTN_SCRATCH_BYTES as u64, true)?;
        let q_ptr = q_ptr_opt.ok_or_else(|| "Failed to map scratch Q buffer".to_string())?;

        let (k_buf, k_mem, k_ptr_opt) =
            device.allocate_device_local_buffer(ATTN_SCRATCH_BYTES as u64, true)?;
        let k_ptr = k_ptr_opt.ok_or_else(|| "Failed to map scratch K buffer".to_string())?;

        let (v_buf, v_mem, v_ptr_opt) =
            device.allocate_device_local_buffer(ATTN_SCRATCH_BYTES as u64, true)?;
        let v_ptr = v_ptr_opt.ok_or_else(|| "Failed to map scratch V buffer".to_string())?;

        let (ctx_buf, ctx_mem, ctx_ptr_opt) =
            device.allocate_device_local_buffer(ATTN_SCRATCH_BYTES as u64, true)?;
        let ctx_ptr = ctx_ptr_opt.ok_or_else(|| "Failed to map scratch Ctx buffer".to_string())?;

        // 7. Command Pool, Buffer and Fence
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(device.compute_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe {
            device
                .device
                .create_command_pool(&pool_info, None)
                .map_err(|e| format!("create_command_pool failed: {}", e))?
        };

        let cmd_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let command_buffer = unsafe {
            device
                .device
                .allocate_command_buffers(&cmd_alloc)
                .map_err(|e| format!("allocate_command_buffers failed: {}", e))?[0]
        };

        let fence_info = vk::FenceCreateInfo::default();
        let fence = unsafe {
            device
                .device
                .create_fence(&fence_info, None)
                .map_err(|e| format!("create_fence failed: {}", e))?
        };

        Ok(Self {
            device,
            n_layers,
            max_seq_len,
            nh,
            nkv,
            head_dim,
            kv_buffer,
            kv_memory,
            kv_total_bytes,
            store_desc_layout,
            store_pipe_layout,
            store_pipeline,
            store_desc_set,
            sdpa_desc_layout,
            sdpa_pipe_layout,
            sdpa_pipeline,
            sdpa_desc_set,
            descriptor_pool,
            command_pool,
            command_buffer,
            fence,
            q_buf,
            q_mem,
            q_ptr,
            k_buf,
            k_mem,
            k_ptr,
            v_buf,
            v_mem,
            v_ptr,
            ctx_buf,
            ctx_mem,
            ctx_ptr,
        })
    }

    /// Stores K and V vectors for a given layer and token position directly into VRAM.
    pub fn store_kv(
        &self,
        layer_idx: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), String> {
        let kv_dim = self.nkv * self.head_dim;
        if k.len() != kv_dim || v.len() != kv_dim {
            return Err(format!(
                "Dimension mismatch in store_kv: k={} v={} expected={}",
                k.len(),
                v.len(),
                kv_dim
            ));
        }
        let bytes = kv_dim * std::mem::size_of::<f32>();

        unsafe {
            std::ptr::copy_nonoverlapping(k.as_ptr() as *const u8, self.k_ptr, bytes);
            std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, self.v_ptr, bytes);
        }

        let b0 = vk::DescriptorBufferInfo::default()
            .buffer(self.k_buf)
            .offset(0)
            .range(bytes as u64);
        let b1 = vk::DescriptorBufferInfo::default()
            .buffer(self.v_buf)
            .offset(0)
            .range(bytes as u64);
        let b2 = vk::DescriptorBufferInfo::default()
            .buffer(self.kv_buffer)
            .offset(0)
            .range(self.kv_total_bytes);

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.store_desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b0)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.store_desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b1)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.store_desc_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b2)),
        ];

        let pc = KvCacheStorePushConstants {
            layer_idx: layer_idx as u32,
            pos: pos as u32,
            kv_dim: kv_dim as u32,
            max_seq_len: self.max_seq_len as u32,
        };

        let wg_x = (kv_dim as u32).div_ceil(64);

        unsafe {
            self.device.device.update_descriptor_sets(&writes, &[]);

            self.device
                .device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {}", e))?;

            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .device
                .begin_command_buffer(self.command_buffer, &begin)
                .map_err(|e| format!("begin_command_buffer: {}", e))?;

            self.device.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.store_pipeline,
            );
            self.device.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.store_pipe_layout,
                0,
                &[self.store_desc_set],
                &[],
            );
            self.device.device.cmd_push_constants(
                self.command_buffer,
                self.store_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );

            self.device
                .device
                .cmd_dispatch(self.command_buffer, wg_x, 1, 1);
            self.device
                .device
                .end_command_buffer(self.command_buffer)
                .map_err(|e| format!("end_command_buffer: {}", e))?;

            self.device
                .device
                .reset_fences(&[self.fence])
                .map_err(|e| format!("reset_fences: {}", e))?;

            let submit = vk::SubmitInfo::default()
                .command_buffers(std::slice::from_ref(&self.command_buffer));
            self.device
                .device
                .queue_submit(self.device.compute_queue, &[submit], self.fence)
                .map_err(|e| format!("queue_submit: {}", e))?;

            self.device
                .device
                .wait_for_fences(&[self.fence], true, 2_000_000_000)
                .map_err(|e| format!("wait_for_fences: {}", e))?;

            Ok(())
        }
    }

    /// Evaluates FlashAttention (Online Softmax) on the physical GPU and returns the output context vector.
    pub fn eval_sdpa(&self, layer_idx: usize, pos: usize, q: &[f32]) -> Result<Vec<f32>, String> {
        let q_dim = self.nh * self.head_dim;
        if q.len() != q_dim {
            return Err(format!(
                "Dimension mismatch in eval_sdpa: q={} expected={}",
                q.len(),
                q_dim
            ));
        }
        let q_bytes = q_dim * std::mem::size_of::<f32>();

        unsafe {
            std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, self.q_ptr, q_bytes);
        }

        let b0 = vk::DescriptorBufferInfo::default()
            .buffer(self.q_buf)
            .offset(0)
            .range(q_bytes as u64);
        let b1 = vk::DescriptorBufferInfo::default()
            .buffer(self.kv_buffer)
            .offset(0)
            .range(self.kv_total_bytes);
        let b2 = vk::DescriptorBufferInfo::default()
            .buffer(self.ctx_buf)
            .offset(0)
            .range(q_bytes as u64);

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.sdpa_desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b0)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.sdpa_desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b1)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.sdpa_desc_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b2)),
        ];

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let pc = AttentionSdpaPushConstants {
            layer_idx: layer_idx as u32,
            pos: pos as u32,
            nh: self.nh as u32,
            nkv: self.nkv as u32,
            head_dim: self.head_dim as u32,
            max_seq_len: self.max_seq_len as u32,
            scale,
            _pad0: 0,
        };

        // 1 workgroup per query head
        let wg_x = self.nh as u32;

        unsafe {
            self.device.device.update_descriptor_sets(&writes, &[]);

            self.device
                .device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {}", e))?;

            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .device
                .begin_command_buffer(self.command_buffer, &begin)
                .map_err(|e| format!("begin_command_buffer: {}", e))?;

            self.device.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.sdpa_pipeline,
            );
            self.device.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.sdpa_pipe_layout,
                0,
                &[self.sdpa_desc_set],
                &[],
            );
            self.device.device.cmd_push_constants(
                self.command_buffer,
                self.sdpa_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );

            self.device
                .device
                .cmd_dispatch(self.command_buffer, wg_x, 1, 1);
            self.device
                .device
                .end_command_buffer(self.command_buffer)
                .map_err(|e| format!("end_command_buffer: {}", e))?;

            self.device
                .device
                .reset_fences(&[self.fence])
                .map_err(|e| format!("reset_fences: {}", e))?;

            let submit = vk::SubmitInfo::default()
                .command_buffers(std::slice::from_ref(&self.command_buffer));
            self.device
                .device
                .queue_submit(self.device.compute_queue, &[submit], self.fence)
                .map_err(|e| format!("queue_submit: {}", e))?;

            self.device
                .device
                .wait_for_fences(&[self.fence], true, 2_000_000_000)
                .map_err(|e| format!("wait_for_fences: {}", e))?;

            let mut out = vec![0.0f32; q_dim];
            std::ptr::copy_nonoverlapping(self.ctx_ptr as *const f32, out.as_mut_ptr(), q_dim);
            Ok(out)
        }
    }

    /// Stores K and V directly from device-local GPU buffers into the persistent KV-Cache.
    pub fn dispatch_store_kv_buf(
        &self,
        layer_idx: usize,
        pos: usize,
        in_k: vk::Buffer,
        in_v: vk::Buffer,
    ) -> Result<(), String> {
        let kv_dim = self.nkv * self.head_dim;
        let bytes = (kv_dim * std::mem::size_of::<f32>()) as u64;

        let b0 = vk::DescriptorBufferInfo::default()
            .buffer(in_k)
            .offset(0)
            .range(bytes);
        let b1 = vk::DescriptorBufferInfo::default()
            .buffer(in_v)
            .offset(0)
            .range(bytes);
        let b2 = vk::DescriptorBufferInfo::default()
            .buffer(self.kv_buffer)
            .offset(0)
            .range(self.kv_total_bytes);

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.store_desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b0)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.store_desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b1)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.store_desc_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b2)),
        ];

        let pc = KvCacheStorePushConstants {
            layer_idx: layer_idx as u32,
            pos: pos as u32,
            kv_dim: kv_dim as u32,
            max_seq_len: self.max_seq_len as u32,
        };

        let wg_x = (kv_dim as u32).div_ceil(64);

        unsafe {
            self.device.device.update_descriptor_sets(&writes, &[]);
            self.device
                .device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {}", e))?;

            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .device
                .begin_command_buffer(self.command_buffer, &begin)
                .map_err(|e| format!("begin_command_buffer: {}", e))?;

            self.device.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.store_pipeline,
            );
            self.device.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.store_pipe_layout,
                0,
                &[self.store_desc_set],
                &[],
            );
            self.device.device.cmd_push_constants(
                self.command_buffer,
                self.store_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );

            self.device
                .device
                .cmd_dispatch(self.command_buffer, wg_x, 1, 1);
            self.device
                .device
                .end_command_buffer(self.command_buffer)
                .map_err(|e| format!("end_command_buffer: {}", e))?;

            self.device
                .device
                .reset_fences(&[self.fence])
                .map_err(|e| format!("reset_fences: {}", e))?;

            let submit = vk::SubmitInfo::default()
                .command_buffers(std::slice::from_ref(&self.command_buffer));
            self.device
                .device
                .queue_submit(self.device.compute_queue, &[submit], self.fence)
                .map_err(|e| format!("queue_submit: {}", e))?;

            self.device
                .device
                .wait_for_fences(&[self.fence], true, 2_000_000_000)
                .map_err(|e| format!("wait_for_fences: {}", e))?;

            Ok(())
        }
    }

    /// Evaluates FlashAttention (Online Softmax) reading and writing directly to device-local GPU buffers.
    pub fn dispatch_sdpa_buf(
        &self,
        layer_idx: usize,
        pos: usize,
        in_q: vk::Buffer,
        out_ctx: vk::Buffer,
    ) -> Result<(), String> {
        let q_dim = self.nh * self.head_dim;
        let q_bytes = (q_dim * std::mem::size_of::<f32>()) as u64;

        let b0 = vk::DescriptorBufferInfo::default()
            .buffer(in_q)
            .offset(0)
            .range(q_bytes);
        let b1 = vk::DescriptorBufferInfo::default()
            .buffer(self.kv_buffer)
            .offset(0)
            .range(self.kv_total_bytes);
        let b2 = vk::DescriptorBufferInfo::default()
            .buffer(out_ctx)
            .offset(0)
            .range(q_bytes);

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.sdpa_desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b0)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.sdpa_desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b1)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.sdpa_desc_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b2)),
        ];

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let pc = AttentionSdpaPushConstants {
            layer_idx: layer_idx as u32,
            pos: pos as u32,
            nh: self.nh as u32,
            nkv: self.nkv as u32,
            head_dim: self.head_dim as u32,
            max_seq_len: self.max_seq_len as u32,
            scale,
            _pad0: 0,
        };

        let wg_x = self.nh as u32;

        unsafe {
            self.device.device.update_descriptor_sets(&writes, &[]);
            self.device
                .device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {}", e))?;

            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .device
                .begin_command_buffer(self.command_buffer, &begin)
                .map_err(|e| format!("begin_command_buffer: {}", e))?;

            self.device.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.sdpa_pipeline,
            );
            self.device.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.sdpa_pipe_layout,
                0,
                &[self.sdpa_desc_set],
                &[],
            );
            self.device.device.cmd_push_constants(
                self.command_buffer,
                self.sdpa_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );

            self.device
                .device
                .cmd_dispatch(self.command_buffer, wg_x, 1, 1);
            self.device
                .device
                .end_command_buffer(self.command_buffer)
                .map_err(|e| format!("end_command_buffer: {}", e))?;

            self.device
                .device
                .reset_fences(&[self.fence])
                .map_err(|e| format!("reset_fences: {}", e))?;

            let submit = vk::SubmitInfo::default()
                .command_buffers(std::slice::from_ref(&self.command_buffer));
            self.device
                .device
                .queue_submit(self.device.compute_queue, &[submit], self.fence)
                .map_err(|e| format!("queue_submit: {}", e))?;

            self.device
                .device
                .wait_for_fences(&[self.fence], true, 2_000_000_000)
                .map_err(|e| format!("wait_for_fences: {}", e))?;

            Ok(())
        }
    }
}

impl Drop for VramKvCacheAttentionPipeline {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device.device_wait_idle();

            self.device.device.destroy_fence(self.fence, None);
            self.device
                .device
                .free_command_buffers(self.command_pool, &[self.command_buffer]);
            self.device
                .device
                .destroy_command_pool(self.command_pool, None);

            self.device.device.destroy_buffer(self.kv_buffer, None);
            self.device.device.free_memory(self.kv_memory, None);

            self.device.device.unmap_memory(self.q_mem);
            self.device.device.destroy_buffer(self.q_buf, None);
            self.device.device.free_memory(self.q_mem, None);

            self.device.device.unmap_memory(self.k_mem);
            self.device.device.destroy_buffer(self.k_buf, None);
            self.device.device.free_memory(self.k_mem, None);

            self.device.device.unmap_memory(self.v_mem);
            self.device.device.destroy_buffer(self.v_buf, None);
            self.device.device.free_memory(self.v_mem, None);

            self.device.device.unmap_memory(self.ctx_mem);
            self.device.device.destroy_buffer(self.ctx_buf, None);
            self.device.device.free_memory(self.ctx_mem, None);

            self.device
                .device
                .destroy_descriptor_pool(self.descriptor_pool, None);

            self.device
                .device
                .destroy_pipeline(self.store_pipeline, None);
            self.device
                .device
                .destroy_pipeline_layout(self.store_pipe_layout, None);
            self.device
                .device
                .destroy_descriptor_set_layout(self.store_desc_layout, None);

            self.device
                .device
                .destroy_pipeline(self.sdpa_pipeline, None);
            self.device
                .device
                .destroy_pipeline_layout(self.sdpa_pipe_layout, None);
            self.device
                .device
                .destroy_descriptor_set_layout(self.sdpa_desc_layout, None);
        }
    }
}
