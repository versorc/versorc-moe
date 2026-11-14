// ============================================================================
// VERSORC-TIERING: VRAM FUSED MULTI-EXPERT BATCH PIPELINE
// License: Apache-2.0
//
// Fuses Gate -> Up -> SwiGLU (SiLU-Mul) -> Down for all K active experts in a layer
// into a SINGLE Vulkan command buffer submission and SINGLE fence wait.
// Eliminates all intermediate host-GPU roundtrips and driver submission stalls.
// ============================================================================

use crate::tri_attractor::{
    create_compute_pipeline_with_spv, create_storage_descriptor_layout,
    record_dyadic_fwht_dispatches, DyadicFwhtPushConstants, TriAttractorPushConstants,
    CLIFFORD3_GEMV_SPV, DYADIC_FWHT_SPV, TRI_ATTRACTOR_GEMV_SPV,
};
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
    pub clifford3_pipeline: vk::Pipeline,

    pub silu_desc_layout: vk::DescriptorSetLayout,
    pub silu_pipe_layout: vk::PipelineLayout,
    pub silu_pipeline: vk::Pipeline,

    pub fwht_desc_layout: vk::DescriptorSetLayout,
    pub fwht_pipe_layout: vk::PipelineLayout,
    pub fwht_pipeline: vk::Pipeline,

    // Descriptor pool & static sets
    pub descriptor_pool: vk::DescriptorPool,
    pub set_gate: vk::DescriptorSet,
    pub set_up: vk::DescriptorSet,
    pub set_silu: vk::DescriptorSet,
    pub set_down: vk::DescriptorSet,
    pub set_fwht_in: vk::DescriptorSet,
    pub set_fwht_act: vk::DescriptorSet,
    pub set_gate_c3: vk::DescriptorSet,
    pub set_up_c3: vk::DescriptorSet,
    pub set_down_c3: vk::DescriptorSet,

    // Execution primitives
    pub command_pool: vk::CommandPool,
    pub command_buffer: vk::CommandBuffer,
    pub fence: vk::Fence,

    // Persistent GPU scratch buffers
    pub h_in_buf: vk::Buffer,
    pub h_in_mem: vk::DeviceMemory,
    pub h_in_ptr: *mut u8,

    pub h_rot_buf: vk::Buffer,
    pub h_rot_mem: vk::DeviceMemory,

    pub gate_buf: vk::Buffer,
    pub gate_mem: vk::DeviceMemory,

    pub up_buf: vk::Buffer,
    pub up_mem: vk::DeviceMemory,

    pub act_buf: vk::Buffer,
    pub act_mem: vk::DeviceMemory,

    pub act_rot_buf: vk::Buffer,
    pub act_rot_mem: vk::DeviceMemory,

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
        let wave_size: u32 = if device.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
            32
        } else {
            64
        };

        // 1. GEMV Descriptor Set Layout & Pipeline Layout (shared by Asym64/F32 and Clifford3)
        let gemv_desc_layout = create_storage_descriptor_layout(&device, 3)?;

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

        let gemv_pipeline = create_compute_pipeline_with_spv(
            &device,
            TRI_ATTRACTOR_GEMV_SPV,
            gemv_pipe_layout,
            Some(wave_size),
        )?;
        let clifford3_pipeline = create_compute_pipeline_with_spv(
            &device,
            CLIFFORD3_GEMV_SPV,
            gemv_pipe_layout,
            Some(wave_size),
        )?;

        // 2. SiLU-Mul Pipeline Layout & Pipeline
        let silu_desc_layout = create_storage_descriptor_layout(&device, 3)?;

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

        let silu_pipeline =
            create_compute_pipeline_with_spv(&device, SILU_MUL_SPV, silu_pipe_layout, None)?;

        // 2b. Dyadic FWHT Pipeline Layout & Pipeline (for Clifford3 activations)
        let fwht_desc_layout = create_storage_descriptor_layout(&device, 2)?;
        let fwht_pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<DyadicFwhtPushConstants>() as u32);
        let fwht_pipe_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&fwht_desc_layout))
            .push_constant_ranges(std::slice::from_ref(&fwht_pc_range));
        let fwht_pipe_layout = unsafe {
            device
                .device
                .create_pipeline_layout(&fwht_pipe_info, None)
                .map_err(|e| format!("FusedMoe fwht_pipe_layout: {}", e))?
        };
        let fwht_pipeline =
            create_compute_pipeline_with_spv(&device, DYADIC_FWHT_SPV, fwht_pipe_layout, None)?;

        // 3. Persistent Scratch Buffers
        let (h_in_buf, h_in_mem, h_in_ptr_opt) =
            device.allocate_device_local_buffer(FUSED_SCRATCH_BYTES as u64, true)?;
        let h_in_ptr = h_in_ptr_opt.ok_or_else(|| "Failed to map h_in_buf".to_string())?;

        let (h_rot_buf, h_rot_mem, _) =
            device.allocate_device_local_buffer(FUSED_SCRATCH_BYTES as u64, false)?;
        let (gate_buf, gate_mem, _) =
            device.allocate_device_local_buffer(FUSED_SCRATCH_BYTES as u64, false)?;
        let (up_buf, up_mem, _) =
            device.allocate_device_local_buffer(FUSED_SCRATCH_BYTES as u64, false)?;
        let (act_buf, act_mem, _) =
            device.allocate_device_local_buffer(FUSED_SCRATCH_BYTES as u64, false)?;
        let (act_rot_buf, act_rot_mem, _) =
            device.allocate_device_local_buffer(FUSED_SCRATCH_BYTES as u64, false)?;

        let (y_out_buf, y_out_mem, y_out_ptr_opt) =
            device.allocate_device_local_buffer(FUSED_SCRATCH_BYTES as u64, true)?;
        let y_out_ptr = y_out_ptr_opt.ok_or_else(|| "Failed to map y_out_buf".to_string())?;

        // 4. Descriptor Pool & Allocation (6 GEMV sets + 1 SiLU set + 2 FWHT sets = 9 sets, 25 descriptors)
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(25)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(9)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe {
            device
                .device
                .create_descriptor_pool(&pool_info, None)
                .map_err(|e| format!("FusedMoe create descriptor pool: {}", e))?
        };

        let gemv_layouts = [
            gemv_desc_layout,
            gemv_desc_layout,
            gemv_desc_layout,
            gemv_desc_layout,
            gemv_desc_layout,
            gemv_desc_layout,
        ];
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
        let set_gate_c3 = gemv_sets[3];
        let set_up_c3 = gemv_sets[4];
        let set_down_c3 = gemv_sets[5];

        let silu_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(std::slice::from_ref(&silu_desc_layout));
        let set_silu = unsafe {
            device
                .device
                .allocate_descriptor_sets(&silu_alloc)
                .map_err(|e| format!("FusedMoe allocate silu set: {}", e))?[0]
        };

        let fwht_layouts = [fwht_desc_layout, fwht_desc_layout];
        let fwht_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&fwht_layouts);
        let fwht_sets = unsafe {
            device
                .device
                .allocate_descriptor_sets(&fwht_alloc)
                .map_err(|e| format!("FusedMoe allocate fwht sets: {}", e))?
        };
        let set_fwht_in = fwht_sets[0];
        let set_fwht_act = fwht_sets[1];

        // Bind Static Descriptor Sets
        let b_vram = vk::DescriptorBufferInfo::default()
            .buffer(vram_arena_buf)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let b_hin = vk::DescriptorBufferInfo::default()
            .buffer(h_in_buf)
            .offset(0)
            .range(FUSED_SCRATCH_BYTES as u64);
        let b_hrot = vk::DescriptorBufferInfo::default()
            .buffer(h_rot_buf)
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
        let b_act_rot = vk::DescriptorBufferInfo::default()
            .buffer(act_rot_buf)
            .offset(0)
            .range(FUSED_SCRATCH_BYTES as u64);
        let b_yout = vk::DescriptorBufferInfo::default()
            .buffer(y_out_buf)
            .offset(0)
            .range(FUSED_SCRATCH_BYTES as u64);

        let desc_triplets: [(vk::DescriptorSet, [&vk::DescriptorBufferInfo; 3]); 7] = [
            (set_gate, [&b_vram, &b_hin, &b_gate]),
            (set_up, [&b_vram, &b_hin, &b_up]),
            (set_silu, [&b_gate, &b_up, &b_act]),
            (set_down, [&b_vram, &b_act, &b_yout]),
            (set_gate_c3, [&b_vram, &b_hrot, &b_gate]),
            (set_up_c3, [&b_vram, &b_hrot, &b_up]),
            (set_down_c3, [&b_vram, &b_act_rot, &b_yout]),
        ];
        let mut writes: Vec<vk::WriteDescriptorSet> = Vec::with_capacity(25);
        for (set, bufs) in desc_triplets {
            for (binding, info) in bufs.into_iter().enumerate() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(info)),
                );
            }
        }
        for (set, b0, b1) in [
            (set_fwht_in, &b_hin, &b_hrot),
            (set_fwht_act, &b_act, &b_act_rot),
        ] {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(b0)),
            );
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(b1)),
            );
        }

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
            clifford3_pipeline,
            silu_desc_layout,
            silu_pipe_layout,
            silu_pipeline,
            fwht_desc_layout,
            fwht_pipe_layout,
            fwht_pipeline,
            descriptor_pool,
            set_gate,
            set_up,
            set_silu,
            set_down,
            set_fwht_in,
            set_fwht_act,
            set_gate_c3,
            set_up_c3,
            set_down_c3,
            command_pool,
            command_buffer,
            fence,
            h_in_buf,
            h_in_mem,
            h_in_ptr,
            h_rot_buf,
            h_rot_mem,
            gate_buf,
            gate_mem,
            up_buf,
            up_mem,
            act_buf,
            act_mem,
            act_rot_buf,
            act_rot_mem,
            y_out_buf,
            y_out_mem,
            y_out_ptr,
        })
    }

    /// Executes all resident experts in a layer in a single command buffer (`quant_type == 5` Asym64).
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
        self.execute_layer_fused_quant(
            h_in, experts, g_len, u_len, d_len, d_model, n_ff, 5, 0, y_accum,
        )
    }

    /// Executes all resident experts in a layer (`quant_type`: `5` = Asym64, `6` = Clifford3 with FWHT).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_layer_fused_quant(
        &self,
        h_in: &[f32],
        experts: &[(u64, f32)], // (slot_offset, routing_weight)
        g_len: u64,
        u_len: u64,
        d_len: u64,
        d_model: usize,
        n_ff: usize,
        quant_type: u32,
        versor_seed: u64,
        y_accum: &mut [f32],
    ) -> Result<(), String> {
        let _ = d_len;
        if experts.is_empty() {
            return Ok(());
        }
        if quant_type != 5 && quant_type != 6 {
            return Err(format!(
                "Unsupported quant_type {} in VramFusedMoePipeline (supports 5=Asym64, 6=Clifford3)",
                quant_type
            ));
        }

        let d_padded = if quant_type == 6 {
            d_model.div_ceil(128) * 128
        } else {
            d_model
        };
        let ff_padded = if quant_type == 6 {
            n_ff.div_ceil(128) * 128
        } else {
            n_ff
        };
        if d_padded * 4 > FUSED_SCRATCH_BYTES || ff_padded * 4 > FUSED_SCRATCH_BYTES {
            return Err(format!(
                "SEC-02 scratch capacity exceeded in FusedMoe: d_padded={}, ff_padded={}",
                d_padded, ff_padded
            ));
        }

        let h_bytes = d_model * std::mem::size_of::<f32>();
        unsafe {
            std::ptr::copy_nonoverlapping(h_in.as_ptr() as *const u8, self.h_in_ptr, h_bytes);
        }

        let (active_pipe, active_set_gate, active_set_up, active_set_down) = if quant_type == 6 {
            (
                self.clifford3_pipeline,
                self.set_gate_c3,
                self.set_up_c3,
                self.set_down_c3,
            )
        } else {
            (
                self.gemv_pipeline,
                self.set_gate,
                self.set_up,
                self.set_down,
            )
        };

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

            let compute_rw_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ);

            if quant_type == 6 {
                record_dyadic_fwht_dispatches(
                    &self.device,
                    self.command_buffer,
                    self.fwht_pipe_layout,
                    self.fwht_pipeline,
                    self.set_fwht_in,
                    d_model,
                    d_padded,
                    versor_seed,
                );
                self.device.device.cmd_pipeline_barrier(
                    self.command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_rw_barrier],
                    &[],
                    &[],
                );
            }

            // Record all active experts into the single command buffer
            for &(slot_off, w) in experts {
                let g_off = slot_off;
                let u_off = slot_off + g_len;
                let d_off = slot_off + g_len + u_len;

                // 1. Gate GEMV
                self.device.device.cmd_bind_pipeline(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    active_pipe,
                );
                self.device.device.cmd_bind_descriptor_sets(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gemv_pipe_layout,
                    0,
                    &[active_set_gate],
                    &[],
                );
                let pc_gate = TriAttractorPushConstants {
                    d_model: d_padded as u32,
                    n_rows: n_ff as u32,
                    quant_type,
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

                self.device.device.cmd_pipeline_barrier(
                    self.command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_rw_barrier],
                    &[],
                    &[],
                );

                // 2. Up GEMV
                self.device.device.cmd_bind_descriptor_sets(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gemv_pipe_layout,
                    0,
                    &[active_set_up],
                    &[],
                );
                let pc_up = TriAttractorPushConstants {
                    d_model: d_padded as u32,
                    n_rows: n_ff as u32,
                    quant_type,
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

                self.device.device.cmd_pipeline_barrier(
                    self.command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_rw_barrier],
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

                self.device.device.cmd_pipeline_barrier(
                    self.command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[compute_rw_barrier],
                    &[],
                    &[],
                );

                // 3b. Clifford3 Dyadic FWHT on SwiGLU activation vector
                if quant_type == 6 {
                    record_dyadic_fwht_dispatches(
                        &self.device,
                        self.command_buffer,
                        self.fwht_pipe_layout,
                        self.fwht_pipeline,
                        self.set_fwht_act,
                        n_ff,
                        ff_padded,
                        versor_seed,
                    );
                    self.device.device.cmd_pipeline_barrier(
                        self.command_buffer,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[compute_rw_barrier],
                        &[],
                        &[],
                    );
                }

                // 4. Down GEMV (accumulates directly into y_out_buf with routing weight w)
                self.device.device.cmd_bind_pipeline(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    active_pipe,
                );
                self.device.device.cmd_bind_descriptor_sets(
                    self.command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gemv_pipe_layout,
                    0,
                    &[active_set_down],
                    &[],
                );
                let pc_down = TriAttractorPushConstants {
                    d_model: ff_padded as u32,
                    n_rows: d_model as u32,
                    quant_type,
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

            self.device.device.destroy_buffer(self.h_rot_buf, None);
            self.device.device.free_memory(self.h_rot_mem, None);

            self.device.device.destroy_buffer(self.gate_buf, None);
            self.device.device.free_memory(self.gate_mem, None);

            self.device.device.destroy_buffer(self.up_buf, None);
            self.device.device.free_memory(self.up_mem, None);

            self.device.device.destroy_buffer(self.act_buf, None);
            self.device.device.free_memory(self.act_mem, None);

            self.device.device.destroy_buffer(self.act_rot_buf, None);
            self.device.device.free_memory(self.act_rot_mem, None);

            self.device.device.unmap_memory(self.y_out_mem);
            self.device.device.destroy_buffer(self.y_out_buf, None);
            self.device.device.free_memory(self.y_out_mem, None);

            self.device
                .device
                .destroy_pipeline(self.gemv_pipeline, None);
            self.device
                .device
                .destroy_pipeline(self.clifford3_pipeline, None);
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

            self.device
                .device
                .destroy_pipeline(self.fwht_pipeline, None);
            self.device
                .device
                .destroy_pipeline_layout(self.fwht_pipe_layout, None);
            self.device
                .device
                .destroy_descriptor_set_layout(self.fwht_desc_layout, None);
        }
    }
}
