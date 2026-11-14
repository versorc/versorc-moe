// ============================================================================
// VERSORC-TIERING: VRAM DENSE TRANSFORMER LAYER PIPELINE
// License: Apache-2.0
//
// 100% GPU Device-Local Dense Attention Block:
// RMSNorm -> GEMV Q/K/V -> RoPE -> KV Cache Store -> SDPA -> GEMV Wo -> Residual Add
// Executes entirely inside RTX 4050 GDDR6 VRAM without intermediate CPU roundtrips.
// ============================================================================

use crate::tri_attractor::{TriAttractorPushConstants, VulkanTriAttractorPipeline};
use crate::vram_ash::GpuDeviceContext;
use crate::vram_kv_cache::VramKvCacheAttentionPipeline;
use crate::vulkan_dense::VulkanDensePrimitivesPipeline;
use ash::vk;
use std::sync::Arc;

pub static VEC_ADD_SPV: &[u8] = include_bytes!("../shaders/vec_add.spv");

pub const DENSE_LAYER_VEC_CAP: usize = 65_536; // 64 KiB (16,384 f32)

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VecAddPushConstants {
    pub num_elements: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

pub struct VramDenseTransformerLayer {
    pub device: Arc<GpuDeviceContext>,
    pub dense_primitives: Arc<VulkanDensePrimitivesPipeline>,
    pub kv_pipeline: Arc<VramKvCacheAttentionPipeline>,
    pub tri_attractor: Arc<VulkanTriAttractorPipeline>,

    pub d_model: usize,
    pub nh: usize,
    pub nkv: usize,
    pub head_dim: usize,

    pub vec_add_desc_layout: vk::DescriptorSetLayout,
    pub vec_add_pipe_layout: vk::PipelineLayout,
    pub vec_add_pipeline: vk::Pipeline,
    pub vec_add_desc_set: vk::DescriptorSet,
    pub descriptor_pool: vk::DescriptorPool,
    pub command_pool: vk::CommandPool,
    pub command_buffer: vk::CommandBuffer,
    pub fence: vk::Fence,

    // Device-local scratch buffers for intermediate activations
    pub x_buf: vk::Buffer,
    pub x_mem: vk::DeviceMemory,
    pub x_ptr: *mut u8,

    pub normed_buf: vk::Buffer,
    pub normed_mem: vk::DeviceMemory,
    pub normed_ptr: *mut u8,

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

    pub proj_buf: vk::Buffer,
    pub proj_mem: vk::DeviceMemory,
    pub proj_ptr: *mut u8,
}

unsafe impl Send for VramDenseTransformerLayer {}
unsafe impl Sync for VramDenseTransformerLayer {}

impl VramDenseTransformerLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        device: Arc<GpuDeviceContext>,
        dense_primitives: Arc<VulkanDensePrimitivesPipeline>,
        kv_pipeline: Arc<VramKvCacheAttentionPipeline>,
        tri_attractor: Arc<VulkanTriAttractorPipeline>,
        d_model: usize,
        nh: usize,
        nkv: usize,
        head_dim: usize,
    ) -> Result<Self, String> {
        let entry_name = c"main";

        // 1. Setup VecAdd Pipeline
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(4)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(4)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe {
            device
                .device
                .create_descriptor_pool(&pool_info, None)
                .map_err(|e| format!("DenseLayer create_descriptor_pool: {}", e))?
        };

        let add_bindings = [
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
        ];
        let add_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&add_bindings);
        let vec_add_desc_layout = unsafe {
            device
                .device
                .create_descriptor_set_layout(&add_layout_info, None)
                .map_err(|e| format!("vec_add_desc_layout: {}", e))?
        };

        let add_pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<VecAddPushConstants>() as u32);
        let add_pipe_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&vec_add_desc_layout))
            .push_constant_ranges(std::slice::from_ref(&add_pc_range));
        let vec_add_pipe_layout = unsafe {
            device
                .device
                .create_pipeline_layout(&add_pipe_info, None)
                .map_err(|e| format!("vec_add_pipe_layout: {}", e))?
        };

        let add_spv = ash::util::read_spv(&mut std::io::Cursor::new(VEC_ADD_SPV))
            .map_err(|e| format!("VEC_ADD_SPV parse: {}", e))?;
        let add_sm_info = vk::ShaderModuleCreateInfo::default().code(&add_spv);
        let add_sm = unsafe {
            device
                .device
                .create_shader_module(&add_sm_info, None)
                .map_err(|e| format!("create_shader_module vec_add: {}", e))?
        };
        let add_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(add_sm)
            .name(entry_name);
        let pipe_create_info = vk::ComputePipelineCreateInfo::default()
            .stage(add_stage)
            .layout(vec_add_pipe_layout);
        let vec_add_pipeline = unsafe {
            let pipes = device
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[pipe_create_info], None)
                .map_err(|(_, e)| format!("create vec_add_pipeline: {}", e))?;
            device.device.destroy_shader_module(add_sm, None);
            pipes[0]
        };

        let set_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(std::slice::from_ref(&vec_add_desc_layout));
        let vec_add_desc_set = unsafe {
            device
                .device
                .allocate_descriptor_sets(&set_alloc)
                .map_err(|e| format!("allocate vec_add_desc_set: {}", e))?[0]
        };

        // 2. Scratch Activation Buffers
        let (x_buf, x_mem, x_ptr_opt) =
            device.allocate_device_local_buffer(DENSE_LAYER_VEC_CAP as u64, true)?;
        let x_ptr = x_ptr_opt.ok_or_else(|| "Failed to map x_buf".to_string())?;

        let (normed_buf, normed_mem, normed_ptr_opt) =
            device.allocate_device_local_buffer(DENSE_LAYER_VEC_CAP as u64, true)?;
        let normed_ptr = normed_ptr_opt.ok_or_else(|| "Failed to map normed_buf".to_string())?;

        let (q_buf, q_mem, q_ptr_opt) =
            device.allocate_device_local_buffer(DENSE_LAYER_VEC_CAP as u64, true)?;
        let q_ptr = q_ptr_opt.ok_or_else(|| "Failed to map q_buf".to_string())?;

        let (k_buf, k_mem, k_ptr_opt) =
            device.allocate_device_local_buffer(DENSE_LAYER_VEC_CAP as u64, true)?;
        let k_ptr = k_ptr_opt.ok_or_else(|| "Failed to map k_buf".to_string())?;

        let (v_buf, v_mem, v_ptr_opt) =
            device.allocate_device_local_buffer(DENSE_LAYER_VEC_CAP as u64, true)?;
        let v_ptr = v_ptr_opt.ok_or_else(|| "Failed to map v_buf".to_string())?;

        let (ctx_buf, ctx_mem, ctx_ptr_opt) =
            device.allocate_device_local_buffer(DENSE_LAYER_VEC_CAP as u64, true)?;
        let ctx_ptr = ctx_ptr_opt.ok_or_else(|| "Failed to map ctx_buf".to_string())?;

        let (proj_buf, proj_mem, proj_ptr_opt) =
            device.allocate_device_local_buffer(DENSE_LAYER_VEC_CAP as u64, true)?;
        let proj_ptr = proj_ptr_opt.ok_or_else(|| "Failed to map proj_buf".to_string())?;

        // 3. Command Pool & Fence
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(device.compute_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe {
            device
                .device
                .create_command_pool(&pool_info, None)
                .map_err(|e| format!("DenseLayer create_command_pool: {}", e))?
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

        Ok(Self {
            device,
            dense_primitives,
            kv_pipeline,
            tri_attractor,
            d_model,
            nh,
            nkv,
            head_dim,
            vec_add_desc_layout,
            vec_add_pipe_layout,
            vec_add_pipeline,
            vec_add_desc_set,
            descriptor_pool,
            command_pool,
            command_buffer,
            fence,
            x_buf,
            x_mem,
            x_ptr,
            normed_buf,
            normed_mem,
            normed_ptr,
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
            proj_buf,
            proj_mem,
            proj_ptr,
        })
    }

    /// Dispatches residual vector accumulation `y += x` on device-local buffers.
    pub fn dispatch_residual_add(
        &self,
        addend_buf: vk::Buffer,
        target_acc_buf: vk::Buffer,
        len: usize,
    ) -> Result<(), String> {
        let bytes = (len * std::mem::size_of::<f32>()) as u64;
        let b0 = vk::DescriptorBufferInfo::default()
            .buffer(addend_buf)
            .offset(0)
            .range(bytes);
        let b1 = vk::DescriptorBufferInfo::default()
            .buffer(target_acc_buf)
            .offset(0)
            .range(bytes);

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.vec_add_desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b0)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.vec_add_desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b1)),
        ];

        let pc = VecAddPushConstants {
            num_elements: len as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let wg_x = (len as u32).div_ceil(64);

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
                self.vec_add_pipeline,
            );
            self.device.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.vec_add_pipe_layout,
                0,
                &[self.vec_add_desc_set],
                &[],
            );
            self.device.device.cmd_push_constants(
                self.command_buffer,
                self.vec_add_pipe_layout,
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

    /// Complete forward evaluation of the dense transformer attention block 100% in VRAM.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_dense_attention(
        &self,
        layer_idx: usize,
        pos: usize,
        x_in: &[f32],
        norm_buf: vk::Buffer,
        w_q_buf: vk::Buffer,
        w_q_offset: u64,
        w_q_size: u64,
        w_k_buf: vk::Buffer,
        w_k_offset: u64,
        w_k_size: u64,
        w_v_buf: vk::Buffer,
        w_v_offset: u64,
        w_v_size: u64,
        w_o_buf: vk::Buffer,
        w_o_offset: u64,
        w_o_size: u64,
        quant_type: u32,
        rope_theta: f32,
        is_neox: bool,
    ) -> Result<Vec<f32>, String> {
        let d = self.d_model;
        let q_dim = self.nh * self.head_dim;
        let kv_dim = self.nkv * self.head_dim;
        let x_bytes = (d * std::mem::size_of::<f32>()) as u64;
        let q_bytes = (q_dim * std::mem::size_of::<f32>()) as u64;
        let kv_bytes = (kv_dim * std::mem::size_of::<f32>()) as u64;

        // 1. Host copy into VRAM x_buf
        unsafe {
            std::ptr::copy_nonoverlapping(x_in.as_ptr() as *const u8, self.x_ptr, x_bytes as usize);
        }

        // 2. RMSNorm in VRAM: x_buf -> normed_buf
        self.dense_primitives.dispatch_rmsnorm_buf(
            self.x_buf,
            norm_buf,
            self.normed_buf,
            d,
            1e-5,
        )?;

        // 3. GEMV Q, K, V in VRAM
        let pc_q = TriAttractorPushConstants {
            d_model: d as u32,
            n_rows: q_dim as u32,
            quant_type,
            routing_weight: 1.0,
            out_offset: 0,
            weights_offset_u32: 0,
            accumulate: 0,
            _pad2: 0,
        };
        self.tri_attractor.execute_gemv_at(
            w_q_buf,
            w_q_offset,
            w_q_size,
            self.normed_buf,
            x_bytes,
            self.q_buf,
            q_bytes,
            pc_q,
        )?;

        let pc_k = TriAttractorPushConstants {
            d_model: d as u32,
            n_rows: kv_dim as u32,
            quant_type,
            routing_weight: 1.0,
            out_offset: 0,
            weights_offset_u32: 0,
            accumulate: 0,
            _pad2: 0,
        };
        self.tri_attractor.execute_gemv_at(
            w_k_buf,
            w_k_offset,
            w_k_size,
            self.normed_buf,
            x_bytes,
            self.k_buf,
            kv_bytes,
            pc_k,
        )?;

        let pc_v = TriAttractorPushConstants {
            d_model: d as u32,
            n_rows: kv_dim as u32,
            quant_type,
            routing_weight: 1.0,
            out_offset: 0,
            weights_offset_u32: 0,
            accumulate: 0,
            _pad2: 0,
        };
        self.tri_attractor.execute_gemv_at(
            w_v_buf,
            w_v_offset,
            w_v_size,
            self.normed_buf,
            x_bytes,
            self.v_buf,
            kv_bytes,
            pc_v,
        )?;

        // 4. RoPE in VRAM (Q and K)
        self.dense_primitives.dispatch_rope_buf(
            self.q_buf,
            pos,
            self.nh,
            self.head_dim,
            rope_theta,
            is_neox,
        )?;
        self.dense_primitives.dispatch_rope_buf(
            self.k_buf,
            pos,
            self.nkv,
            self.head_dim,
            rope_theta,
            is_neox,
        )?;

        // 5. Store K and V into VRAM KV-Cache
        self.kv_pipeline
            .dispatch_store_kv_buf(layer_idx, pos, self.k_buf, self.v_buf)?;

        // 6. FlashAttention (Online Softmax) SDPA in VRAM: q_buf -> ctx_buf
        self.kv_pipeline
            .dispatch_sdpa_buf(layer_idx, pos, self.q_buf, self.ctx_buf)?;

        // 7. GEMV Wo: ctx_buf -> proj_buf
        let pc_o = TriAttractorPushConstants {
            d_model: q_dim as u32,
            n_rows: d as u32,
            quant_type,
            routing_weight: 1.0,
            out_offset: 0,
            weights_offset_u32: 0,
            accumulate: 0,
            _pad2: 0,
        };
        self.tri_attractor.execute_gemv_at(
            w_o_buf,
            w_o_offset,
            w_o_size,
            self.ctx_buf,
            q_bytes,
            self.proj_buf,
            x_bytes,
            pc_o,
        )?;

        // 8. Residual Add in VRAM: x_buf += proj_buf
        self.dispatch_residual_add(self.proj_buf, self.x_buf, d)?;

        // 9. Read back final residual vector
        let mut out = vec![0.0f32; d];
        unsafe {
            std::ptr::copy_nonoverlapping(self.x_ptr as *const f32, out.as_mut_ptr(), d);
        }
        Ok(out)
    }
}

impl Drop for VramDenseTransformerLayer {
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

            self.device
                .device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device
                .device
                .destroy_pipeline(self.vec_add_pipeline, None);
            self.device
                .device
                .destroy_pipeline_layout(self.vec_add_pipe_layout, None);
            self.device
                .device
                .destroy_descriptor_set_layout(self.vec_add_desc_layout, None);

            self.device.device.unmap_memory(self.x_mem);
            self.device.device.destroy_buffer(self.x_buf, None);
            self.device.device.free_memory(self.x_mem, None);

            self.device.device.unmap_memory(self.normed_mem);
            self.device.device.destroy_buffer(self.normed_buf, None);
            self.device.device.free_memory(self.normed_mem, None);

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

            self.device.device.unmap_memory(self.proj_mem);
            self.device.device.destroy_buffer(self.proj_buf, None);
            self.device.device.free_memory(self.proj_mem, None);
        }
    }
}
