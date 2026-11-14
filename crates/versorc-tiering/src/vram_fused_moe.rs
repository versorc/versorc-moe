// ============================================================================
// VERSORC-TIERING: VRAM FUSED MULTI-EXPERT BATCH PIPELINE
// License: Apache-2.0
//
// Fuses Gate -> Up -> SwiGLU (SiLU-Mul) -> Down for all K active experts in a layer
// into a SINGLE Vulkan command buffer submission and SINGLE fence wait.
// Eliminates all intermediate host-GPU roundtrips and driver submission stalls.
// ============================================================================

use crate::tri_attractor::{TriAttractorPushConstants, TRI_ATTRACTOR_GEMV_SPV};
use crate::vram_ash::GpuDeviceContext;
use crate::vulkan_dense::{SiluMulPushConstants, SILU_MUL_SPV};
use ash::vk;
use std::sync::Arc;

pub const FUSED_SCRATCH_BYTES: usize = 65_536; // 64 KiB (up to 16,384 f32)

pub struct VramFusedMoePipeline {
    pub device: Arc<GpuDeviceContext>,

    // Pipelines & layouts
    pub gemv_desc_layout: vk::DescriptorSetLayout,
    pub gemv_pipe_layout: vk::PipelineLayout,
    pub gemv_pipeline: vk::Pipeline,

    pub silu_desc_layout: vk::DescriptorSetLayout,
    pub silu_pipe_layout: vk::PipelineLayout,
    pub silu_pipeline: vk::Pipeline,

    // Descriptor pool & static sets
    pub descriptor_pool: vk::DescriptorPool,
    pub set_gate: vk::DescriptorSet,
    pub set_up: vk::DescriptorSet,
    pub set_silu: vk::DescriptorSet,
    pub set_down: vk::DescriptorSet,

    // Execution primitives
    pub command_pool: vk::CommandPool,
    pub command_buffer: vk::CommandBuffer,
    pub fence: vk::Fence,

    // Persistent GPU scratch buffers
    pub h_in_buf: vk::Buffer,
    pub h_in_mem: vk::DeviceMemory,
    pub h_in_ptr: *mut u8,

    pub gate_buf: vk::Buffer,
    pub gate_mem: vk::DeviceMemory,

    pub up_buf: vk::Buffer,
    pub up_mem: vk::DeviceMemory,

    pub act_buf: vk::Buffer,
    pub act_mem: vk::DeviceMemory,

    pub y_out_buf: vk::Buffer,
    pub y_out_mem: vk::DeviceMemory,
    pub y_out_ptr: *mut u8,
}

unsafe impl Send for VramFusedMoePipeline {}
unsafe impl Sync for VramFusedMoePipeline {}

impl VramFusedMoePipeline {
    pub fn create(
        device: Arc<GpuDeviceContext>,
        vram_arena_buf: vk::Buffer,
    ) -> Result<Self, String> {
        let entry_name = c"main";

        let wave_size: u32 = if device.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
            32
        } else {
            64
        };

        // 1. GEMV Descriptor Set Layout & Pipeline Layout
        let gemv_bindings = [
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
        let gemv_layout_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(&gemv_bindings);
        let gemv_desc_layout = unsafe {
            device
                .device
                .create_descriptor_set_layout(&gemv_layout_info, None)
                .map_err(|e| format!("FusedMoe gemv_desc_layout: {}", e))?
        };

        let gemv_pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<TriAttractorPushConstants>() as u32);
        let gemv_pipe_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&gemv_desc_layout))
            .push_constant_ranges(std::slice::from_ref(&gemv_pc_range));
        let gemv_pipe_layout = unsafe {
            device
                .device
                .create_pipeline_layout(&gemv_pipe_info, None)
                .map_err(|e| format!("FusedMoe gemv_pipe_layout: {}", e))?
        };

        let gemv_spv_words = ash::util::read_spv(&mut std::io::Cursor::new(TRI_ATTRACTOR_GEMV_SPV))
            .map_err(|e| format!("FusedMoe read GEMV SPV: {}", e))?;
        let gemv_sm_info = vk::ShaderModuleCreateInfo::default().code(&gemv_spv_words);
        let gemv_sm = unsafe {
            device
                .device
                .create_shader_module(&gemv_sm_info, None)
                .map_err(|e| format!("FusedMoe create GEMV module: {}", e))?
        };

        let spec_entry = vk::SpecializationMapEntry {
            constant_id: 0,
            offset: 0,
            size: std::mem::size_of::<u32>(),
        };
        let spec_data = wave_size.to_ne_bytes();
        let spec_info = vk::SpecializationInfo::default()
            .map_entries(std::slice::from_ref(&spec_entry))
            .data(&spec_data);

        let gemv_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(gemv_sm)
            .name(entry_name)
            .specialization_info(&spec_info);

        let gemv_compute_info = vk::ComputePipelineCreateInfo::default()
            .stage(gemv_stage)
            .layout(gemv_pipe_layout);

        let gemv_pipeline = unsafe {
            let pipes = device
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[gemv_compute_info], None)
                .map_err(|(_, e)| format!("FusedMoe create GEMV pipeline: {}", e))?;
            device.device.destroy_shader_module(gemv_sm, None);
            pipes[0]
        };

        // 2. SiLU-Mul Pipeline Layout & Pipeline
        let silu_bindings = [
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
        let silu_layout_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(&silu_bindings);
        let silu_desc_layout = unsafe {
            device
                .device
                .create_descriptor_set_layout(&silu_layout_info, None)
                .map_err(|e| format!("FusedMoe silu_desc_layout: {}", e))?
        };

        let silu_pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<SiluMulPushConstants>() as u32);
        let silu_pipe_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&silu_desc_layout))
            .push_constant_ranges(std::slice::from_ref(&silu_pc_range));
        let silu_pipe_layout = unsafe {
            device
                .device
                .create_pipeline_layout(&silu_pipe_info, None)
                .map_err(|e| format!("FusedMoe silu_pipe_layout: {}", e))?
        };

        let silu_spv_words = ash::util::read_spv(&mut std::io::Cursor::new(SILU_MUL_SPV))
            .map_err(|e| format!("FusedMoe read SiLU SPV: {}", e))?;
        let silu_sm_info = vk::ShaderModuleCreateInfo::default().code(&silu_spv_words);
        let silu_sm = unsafe {
            device
                .device
                .create_shader_module(&silu_sm_info, None)
                .map_err(|e| format!("FusedMoe create SiLU module: {}", e))?
        };

        let silu_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(silu_sm)
            .name(entry_name);

        let silu_compute_info = vk::ComputePipelineCreateInfo::default()
            .stage(silu_stage)
            .layout(silu_pipe_layout);

        let silu_pipeline = unsafe {
            let pipes = device
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[silu_compute_info], None)
                .map_err(|(_, e)| format!("FusedMoe create SiLU pipeline: {}", e))?;
            device.device.destroy_shader_module(silu_sm, None);
            pipes[0]
        };

        // 3. Persistent Scratch Buffers
        let (h_in_buf, h_in_mem, h_in_ptr_opt) =
            device.allocate_device_local_buffer(FUSED_SCRATCH_BYTES as u64, true)?;
        let h_in_ptr = h_in_ptr_opt.ok_or_else(|| "Failed to map h_in_buf".to_string())?;

        let (gate_buf, gate_mem, _) =
            device.allocate_device_local_buffer(FUSED_SCRATCH_BYTES as u64, false)?;
        let (up_buf, up_mem, _) =
            device.allocate_device_local_buffer(FUSED_SCRATCH_BYTES as u64, false)?;
        let (act_buf, act_mem, _) =
            device.allocate_device_local_buffer(FUSED_SCRATCH_BYTES as u64, false)?;

        let (y_out_buf, y_out_mem, y_out_ptr_opt) =
            device.allocate_device_local_buffer(FUSED_SCRATCH_BYTES as u64, true)?;
        let y_out_ptr = y_out_ptr_opt.ok_or_else(|| "Failed to map y_out_buf".to_string())?;

        // 4. Descriptor Pool & Allocation (3 GEMV sets + 1 SiLU set = 4 sets)
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(12)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(4)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe {
            device
                .device
                .create_descriptor_pool(&pool_info, None)
                .map_err(|e| format!("FusedMoe create descriptor pool: {}", e))?
        };

        let gemv_layouts = [gemv_desc_layout, gemv_desc_layout, gemv_desc_layout];
        let gemv_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&gemv_layouts);
        let gemv_sets = unsafe {
            device
                .device
                .allocate_descriptor_sets(&gemv_alloc)
                .map_err(|e| format!("FusedMoe allocate gemv sets: {}", e))?
        };
        let set_gate = gemv_sets[0];
        let set_up = gemv_sets[1];
        let set_down = gemv_sets[2];

        let silu_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(std::slice::from_ref(&silu_desc_layout));
        let set_silu = unsafe {
            device
                .device
                .allocate_descriptor_sets(&silu_alloc)
                .map_err(|e| format!("FusedMoe allocate silu set: {}", e))?[0]
        };

        // Bind Static Descriptor Sets
        let b_vram = vk::DescriptorBufferInfo::default()
            .buffer(vram_arena_buf)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let b_hin = vk::DescriptorBufferInfo::default()
            .buffer(h_in_buf)
            .offset(0)
            .range(FUSED_SCRATCH_BYTES as u64);
        let b_gate = vk::DescriptorBufferInfo::default()
            .buffer(gate_buf)
            .offset(0)
            .range(FUSED_SCRATCH_BYTES as u64);
        let b_up = vk::DescriptorBufferInfo::default()
            .buffer(up_buf)
            .offset(0)
            .range(FUSED_SCRATCH_BYTES as u64);
        let b_act = vk::DescriptorBufferInfo::default()
            .buffer(act_buf)
            .offset(0)
            .range(FUSED_SCRATCH_BYTES as u64);
        let b_yout = vk::DescriptorBufferInfo::default()
            .buffer(y_out_buf)
            .offset(0)
            .range(FUSED_SCRATCH_BYTES as u64);

        let writes = [
            // set_gate: (vram, h_in, gate)
            vk::WriteDescriptorSet::default()
                .dst_set(set_gate)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b_vram)),
            vk::WriteDescriptorSet::default()
                .dst_set(set_gate)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b_hin)),
            vk::WriteDescriptorSet::default()
                .dst_set(set_gate)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b_gate)),
            // set_up: (vram, h_in, up)
            vk::WriteDescriptorSet::default()
                .dst_set(set_up)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b_vram)),
            vk::WriteDescriptorSet::default()
                .dst_set(set_up)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b_hin)),
            vk::WriteDescriptorSet::default()
                .dst_set(set_up)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b_up)),
            // set_silu: (gate, up, act)
            vk::WriteDescriptorSet::default()
                .dst_set(set_silu)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b_gate)),
            vk::WriteDescriptorSet::default()
                .dst_set(set_silu)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b_up)),
            vk::WriteDescriptorSet::default()
                .dst_set(set_silu)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b_act)),
            // set_down: (vram, act, y_out)
            vk::WriteDescriptorSet::default()
                .dst_set(set_down)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b_vram)),
            vk::WriteDescriptorSet::default()
                .dst_set(set_down)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b_act)),
            vk::WriteDescriptorSet::default()
                .dst_set(set_down)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b_yout)),
        ];

        unsafe {
            device.device.update_descriptor_sets(&writes, &[]);
        }

        // 5. Execution Primitives
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(device.compute_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = unsafe {
            device
                .device
                .create_command_pool(&pool_info, None)
                .map_err(|e| format!("FusedMoe create_command_pool: {}", e))?
        };

        let cmd_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let command_buffer = unsafe {
            device
                .device
                .allocate_command_buffers(&cmd_alloc)
                .map_err(|e| format!("FusedMoe allocate_command_buffers: {}", e))?[0]
        };

        let fence_info = vk::FenceCreateInfo::default();
        let fence = unsafe {
            device
                .device
                .create_fence(&fence_info, None)
                .map_err(|e| format!("FusedMoe create_fence: {}", e))?
        };

        Ok(Self {
            device,
            gemv_desc_layout,
            gemv_pipe_layout,
            gemv_pipeline,
            silu_desc_layout,
            silu_pipe_layout,
            silu_pipeline,
            descriptor_pool,
            set_gate,
            set_up,
            set_silu,
            set_down,
            command_pool,
            command_buffer,
            fence,
            h_in_buf,
            h_in_mem,
            h_in_ptr,
            gate_buf,
            gate_mem,
            up_buf,
            up_mem,
            act_buf,
            act_mem,
            y_out_buf,
            y_out_mem,
            y_out_ptr,
        })
    }

    /// Executes all resident experts in a layer in a single command buffer with a single fence wait.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_layer_fused(
        &self,
        h_in: &[f32],
        experts: &[(u64, f32)], // (slot_offset, routing_weight)
        g_len: u64,
        u_len: u64,
        d_len: u64,
        d_model: usize,
        n_ff: usize,
        y_accum: &mut [f32],
    ) -> Result<(), String> {
        let _ = d_len;
        if experts.is_empty() {
            return Ok(());
        }

        let h_bytes = d_model * std::mem::size_of::<f32>();
        unsafe {
            std::ptr::copy_nonoverlapping(h_in.as_ptr() as *const u8, self.h_in_ptr, h_bytes);
        }

        unsafe {
            self.device
                .device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset_command_buffer: {}", e))?;

            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .device
                .begin_command_buffer(self.command_buffer, &begin_info)
                .map_err(|e| format!("begin_command_buffer: {}", e))?;

            // Clear y_out_buf to 0.0 at the start of layer
            self.device.device.cmd_fill_buffer(
                self.command_buffer,
                self.y_out_buf,
                0,
                (d_model * 4) as u64,
                0,
            );

            let mem_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            self.device.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[mem_barrier],
                &[],
                &[],
            );

            // Record all active experts into the single command buffer
            for &(slot_off, w) in experts {
                let g_off = slot_off;
                let u_off = slot_off + g_len;
                let d_off = slot_off + g_len + u_len;

                // 1. Gate GEMV
                self.device.device.cmd_bind_pipeline(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gemv_pipeline,
                );
                self.device.device.cmd_bind_descriptor_sets(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gemv_pipe_layout,
                    0,
                    &[self.set_gate],
                    &[],
                );
                let pc_gate = TriAttractorPushConstants {
                    d_model: d_model as u32,
                    n_rows: n_ff as u32,
                    quant_type: 5,
                    routing_weight: 1.0,
                    out_offset: 0,
                    weights_offset_u32: (g_off / 4) as u32,
                    accumulate: 0,
                    _pad2: 0,
                };
                self.device.device.cmd_push_constants(
                    self.command_buffer,
                    self.gemv_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_gate),
                );
                self.device
                    .device
                    .cmd_dispatch(self.command_buffer, n_ff as u32, 1, 1);

                let b_gate = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ);
                self.device.device.cmd_pipeline_barrier(
                    self.command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[b_gate],
                    &[],
                    &[],
                );

                // 2. Up GEMV
                self.device.device.cmd_bind_descriptor_sets(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gemv_pipe_layout,
                    0,
                    &[self.set_up],
                    &[],
                );
                let pc_up = TriAttractorPushConstants {
                    d_model: d_model as u32,
                    n_rows: n_ff as u32,
                    quant_type: 5,
                    routing_weight: 1.0,
                    out_offset: 0,
                    weights_offset_u32: (u_off / 4) as u32,
                    accumulate: 0,
                    _pad2: 0,
                };
                self.device.device.cmd_push_constants(
                    self.command_buffer,
                    self.gemv_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_up),
                );
                self.device
                    .device
                    .cmd_dispatch(self.command_buffer, n_ff as u32, 1, 1);

                let b_up = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ);
                self.device.device.cmd_pipeline_barrier(
                    self.command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[b_up],
                    &[],
                    &[],
                );

                // 3. SwiGLU Activation (silu_mul)
                self.device.device.cmd_bind_pipeline(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.silu_pipeline,
                );
                self.device.device.cmd_bind_descriptor_sets(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.silu_pipe_layout,
                    0,
                    &[self.set_silu],
                    &[],
                );
                let pc_silu = SiluMulPushConstants {
                    num_elements: n_ff as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                self.device.device.cmd_push_constants(
                    self.command_buffer,
                    self.silu_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_silu),
                );
                let wg_silu = (n_ff as u32).div_ceil(64);
                self.device
                    .device
                    .cmd_dispatch(self.command_buffer, wg_silu, 1, 1);

                let b_act = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ);
                self.device.device.cmd_pipeline_barrier(
                    self.command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[b_act],
                    &[],
                    &[],
                );

                // 4. Down GEMV (accumulates directly into y_out_buf with routing weight w)
                self.device.device.cmd_bind_pipeline(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gemv_pipeline,
                );
                self.device.device.cmd_bind_descriptor_sets(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gemv_pipe_layout,
                    0,
                    &[self.set_down],
                    &[],
                );
                let pc_down = TriAttractorPushConstants {
                    d_model: n_ff as u32,
                    n_rows: d_model as u32,
                    quant_type: 5,
                    routing_weight: w,
                    out_offset: 0,
                    weights_offset_u32: (d_off / 4) as u32,
                    accumulate: 1,
                    _pad2: 0,
                };
                self.device.device.cmd_push_constants(
                    self.command_buffer,
                    self.gemv_pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc_down),
                );
                self.device
                    .device
                    .cmd_dispatch(self.command_buffer, d_model as u32, 1, 1);

                let b_out = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                self.device.device.cmd_pipeline_barrier(
                    self.command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[b_out],
                    &[],
                    &[],
                );
            }

            let b_host = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            self.device.device.cmd_pipeline_barrier(
                self.command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[b_host],
                &[],
                &[],
            );

            self.device
                .device
                .end_command_buffer(self.command_buffer)
                .map_err(|e| format!("end_command_buffer: {}", e))?;

            // Submit once to GPU compute queue and wait on fence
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

            // Accumulate y_out into y_accum
            let out_slice = std::slice::from_raw_parts(self.y_out_ptr as *const f32, d_model);
            for i in 0..d_model {
                y_accum[i] += out_slice[i];
            }
        }

        Ok(())
    }
}

impl Drop for VramFusedMoePipeline {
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

            self.device.device.unmap_memory(self.h_in_mem);
            self.device.device.destroy_buffer(self.h_in_buf, None);
            self.device.device.free_memory(self.h_in_mem, None);

            self.device.device.destroy_buffer(self.gate_buf, None);
            self.device.device.free_memory(self.gate_mem, None);

            self.device.device.destroy_buffer(self.up_buf, None);
            self.device.device.free_memory(self.up_mem, None);

            self.device.device.destroy_buffer(self.act_buf, None);
            self.device.device.free_memory(self.act_mem, None);

            self.device.device.unmap_memory(self.y_out_mem);
            self.device.device.destroy_buffer(self.y_out_buf, None);
            self.device.device.free_memory(self.y_out_mem, None);

            self.device
                .device
                .destroy_pipeline(self.gemv_pipeline, None);
            self.device
                .device
                .destroy_pipeline_layout(self.gemv_pipe_layout, None);
            self.device
                .device
                .destroy_descriptor_set_layout(self.gemv_desc_layout, None);

            self.device
                .device
                .destroy_pipeline(self.silu_pipeline, None);
            self.device
                .device
                .destroy_pipeline_layout(self.silu_pipe_layout, None);
            self.device
                .device
                .destroy_descriptor_set_layout(self.silu_desc_layout, None);
        }
    }
}
