// ============================================================================
// VERSORC-TIERING: VULKAN DENSE TRANSFORMER PRIMITIVES
// License: Apache-2.0
//
// 100% GPU Device-Local Dense Operations:
// 1. RMSNorm (subgroup reduction across d_model, inversesqrt normalization)
// 2. RoPE (Rotary Position Embeddings with NeoX and LLaMA format support)
// 3. SiLU-Mul (SwiGLU activation fusion directly in VRAM)
// ============================================================================

use crate::vram_ash::GpuDeviceContext;
use ash::vk;
use std::sync::Arc;

pub static RMSNORM_SPV: &[u8] = include_bytes!("../shaders/rmsnorm.spv");
pub static ROPE_SPV: &[u8] = include_bytes!("../shaders/rope.spv");
pub static SILU_MUL_SPV: &[u8] = include_bytes!("../shaders/silu_mul.spv");

pub const DENSE_SCRATCH_BYTES: usize = 256 * 1024; // 256 KiB scratch buffers (up to 65,536 f32)

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RmsNormPushConstants {
    pub d_model: u32,
    pub eps: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RopePushConstants {
    pub pos: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub rope_theta: f32,
    pub is_neox: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SiluMulPushConstants {
    pub num_elements: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

/// Pipeline and execution coordinator for Vulkan dense primitives.
pub struct VulkanDensePrimitivesPipeline {
    pub device: Arc<GpuDeviceContext>,

    pub rmsnorm_desc_layout: vk::DescriptorSetLayout,
    pub rmsnorm_pipe_layout: vk::PipelineLayout,
    pub rmsnorm_pipeline: vk::Pipeline,
    pub rmsnorm_desc_set: vk::DescriptorSet,

    pub rope_desc_layout: vk::DescriptorSetLayout,
    pub rope_pipe_layout: vk::PipelineLayout,
    pub rope_pipeline: vk::Pipeline,
    pub rope_desc_set: vk::DescriptorSet,

    pub silu_mul_desc_layout: vk::DescriptorSetLayout,
    pub silu_mul_pipe_layout: vk::PipelineLayout,
    pub silu_mul_pipeline: vk::Pipeline,
    pub silu_mul_desc_set: vk::DescriptorSet,

    pub descriptor_pool: vk::DescriptorPool,
    pub command_pool: vk::CommandPool,
    pub command_buffer: vk::CommandBuffer,
    pub fence: vk::Fence,

    pub buf_a: vk::Buffer,
    pub mem_a: vk::DeviceMemory,
    pub ptr_a: *mut u8,

    pub buf_b: vk::Buffer,
    pub mem_b: vk::DeviceMemory,
    pub ptr_b: *mut u8,

    pub buf_c: vk::Buffer,
    pub mem_c: vk::DeviceMemory,
    pub ptr_c: *mut u8,
}

unsafe impl Send for VulkanDensePrimitivesPipeline {}
unsafe impl Sync for VulkanDensePrimitivesPipeline {}

impl VulkanDensePrimitivesPipeline {
    /// Creates pipelines for all dense transformer primitives on the specified GPU device.
    pub fn create(device: Arc<GpuDeviceContext>) -> Result<Self, String> {
        let entry_name = c"main";

        // 1. Descriptor Pool (enough for RMSNorm, RoPE, and SiLU-Mul)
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
                .map_err(|e| format!("Dense create_descriptor_pool failed: {}", e))?
        };

        // 2. RMSNorm Descriptor Set Layout (3 storage buffers: x, gamma, out)
        let rms_bindings = [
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
        let rms_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&rms_bindings);
        let rmsnorm_desc_layout = unsafe {
            device
                .device
                .create_descriptor_set_layout(&rms_layout_info, None)
                .map_err(|e| format!("Failed to create rmsnorm descriptor set layout: {}", e))?
        };

        let rms_pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<RmsNormPushConstants>() as u32);
        let rms_pipe_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&rmsnorm_desc_layout))
            .push_constant_ranges(std::slice::from_ref(&rms_pc_range));
        let rmsnorm_pipe_layout = unsafe {
            device
                .device
                .create_pipeline_layout(&rms_pipe_layout_info, None)
                .map_err(|e| format!("Failed to create rmsnorm pipeline layout: {}", e))?
        };

        let rms_spv = ash::util::read_spv(&mut std::io::Cursor::new(RMSNORM_SPV))
            .map_err(|e| format!("Failed to parse rmsnorm SPIR-V: {}", e))?;
        let rms_sm_info = vk::ShaderModuleCreateInfo::default().code(&rms_spv);
        let rms_shader_module = unsafe {
            device
                .device
                .create_shader_module(&rms_sm_info, None)
                .map_err(|e| format!("Failed to create rmsnorm shader module: {}", e))?
        };
        let rms_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(rms_shader_module)
            .name(entry_name);
        let rms_pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(rms_stage)
            .layout(rmsnorm_pipe_layout);
        let rmsnorm_pipeline = unsafe {
            let pipes = device
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[rms_pipe_info], None)
                .map_err(|(_, e)| format!("create_compute_pipelines for rmsnorm failed: {}", e))?;
            device.device.destroy_shader_module(rms_shader_module, None);
            pipes[0]
        };

        // 3. RoPE Descriptor Set Layout (1 storage buffer: in_out)
        let rope_bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let rope_layout_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(&rope_bindings);
        let rope_desc_layout = unsafe {
            device
                .device
                .create_descriptor_set_layout(&rope_layout_info, None)
                .map_err(|e| format!("Failed to create rope descriptor set layout: {}", e))?
        };

        let rope_pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<RopePushConstants>() as u32);
        let rope_pipe_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&rope_desc_layout))
            .push_constant_ranges(std::slice::from_ref(&rope_pc_range));
        let rope_pipe_layout = unsafe {
            device
                .device
                .create_pipeline_layout(&rope_pipe_layout_info, None)
                .map_err(|e| format!("Failed to create rope pipeline layout: {}", e))?
        };

        let rope_spv = ash::util::read_spv(&mut std::io::Cursor::new(ROPE_SPV))
            .map_err(|e| format!("Failed to parse rope SPIR-V: {}", e))?;
        let rope_sm_info = vk::ShaderModuleCreateInfo::default().code(&rope_spv);
        let rope_shader_module = unsafe {
            device
                .device
                .create_shader_module(&rope_sm_info, None)
                .map_err(|e| format!("Failed to create rope shader module: {}", e))?
        };
        let rope_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(rope_shader_module)
            .name(entry_name);
        let rope_pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(rope_stage)
            .layout(rope_pipe_layout);
        let rope_pipeline = unsafe {
            let pipes = device
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[rope_pipe_info], None)
                .map_err(|(_, e)| format!("create_compute_pipelines for rope failed: {}", e))?;
            device
                .device
                .destroy_shader_module(rope_shader_module, None);
            pipes[0]
        };

        // 4. SiLU-Mul Descriptor Set Layout (3 storage buffers: gate, up, act)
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
        let silu_mul_desc_layout = unsafe {
            device
                .device
                .create_descriptor_set_layout(&silu_layout_info, None)
                .map_err(|e| format!("Failed to create silu_mul descriptor set layout: {}", e))?
        };

        let silu_pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<SiluMulPushConstants>() as u32);
        let silu_pipe_layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&silu_mul_desc_layout))
            .push_constant_ranges(std::slice::from_ref(&silu_pc_range));
        let silu_mul_pipe_layout = unsafe {
            device
                .device
                .create_pipeline_layout(&silu_pipe_layout_info, None)
                .map_err(|e| format!("Failed to create silu_mul pipeline layout: {}", e))?
        };

        let silu_spv = ash::util::read_spv(&mut std::io::Cursor::new(SILU_MUL_SPV))
            .map_err(|e| format!("Failed to parse silu_mul SPIR-V: {}", e))?;
        let silu_sm_info = vk::ShaderModuleCreateInfo::default().code(&silu_spv);
        let silu_shader_module = unsafe {
            device
                .device
                .create_shader_module(&silu_sm_info, None)
                .map_err(|e| format!("Failed to create silu_mul shader module: {}", e))?
        };
        let silu_stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(silu_shader_module)
            .name(entry_name);
        let silu_pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(silu_stage)
            .layout(silu_mul_pipe_layout);
        let silu_mul_pipeline = unsafe {
            let pipes = device
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[silu_pipe_info], None)
                .map_err(|(_, e)| format!("create_compute_pipelines for silu_mul failed: {}", e))?;
            device
                .device
                .destroy_shader_module(silu_shader_module, None);
            pipes[0]
        };

        // 5. Allocate Descriptor Sets
        let set_layouts = [rmsnorm_desc_layout, rope_desc_layout, silu_mul_desc_layout];
        let set_alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&set_layouts);
        let sets = unsafe {
            device
                .device
                .allocate_descriptor_sets(&set_alloc_info)
                .map_err(|e| format!("allocate_descriptor_sets failed: {}", e))?
        };
        let rmsnorm_desc_set = sets[0];
        let rope_desc_set = sets[1];
        let silu_mul_desc_set = sets[2];

        // 6. Scratch Device-Local ReBAR/UMA Buffers (256 KiB each)
        let (buf_a, mem_a, ptr_a_opt) =
            device.allocate_device_local_buffer(DENSE_SCRATCH_BYTES as u64, true)?;
        let ptr_a = ptr_a_opt.ok_or_else(|| "Failed to map dense scratch buffer A".to_string())?;

        let (buf_b, mem_b, ptr_b_opt) =
            device.allocate_device_local_buffer(DENSE_SCRATCH_BYTES as u64, true)?;
        let ptr_b = ptr_b_opt.ok_or_else(|| "Failed to map dense scratch buffer B".to_string())?;

        let (buf_c, mem_c, ptr_c_opt) =
            device.allocate_device_local_buffer(DENSE_SCRATCH_BYTES as u64, true)?;
        let ptr_c = ptr_c_opt.ok_or_else(|| "Failed to map dense scratch buffer C".to_string())?;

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
            rmsnorm_desc_layout,
            rmsnorm_pipe_layout,
            rmsnorm_pipeline,
            rmsnorm_desc_set,
            rope_desc_layout,
            rope_pipe_layout,
            rope_pipeline,
            rope_desc_set,
            silu_mul_desc_layout,
            silu_mul_pipe_layout,
            silu_mul_pipeline,
            silu_mul_desc_set,
            descriptor_pool,
            command_pool,
            command_buffer,
            fence,
            buf_a,
            mem_a,
            ptr_a,
            buf_b,
            mem_b,
            ptr_b,
            buf_c,
            mem_c,
            ptr_c,
        })
    }

    /// Evaluates RMSNorm on the physical GPU and returns the normalized vector.
    pub fn eval_rmsnorm_host(
        &self,
        x: &[f32],
        gamma: &[f32],
        eps: f32,
    ) -> Result<Vec<f32>, String> {
        let d = x.len();
        if d != gamma.len() {
            return Err(format!(
                "Dimension mismatch in eval_rmsnorm_host: x={} gamma={}",
                d,
                gamma.len()
            ));
        }
        let bytes = std::mem::size_of_val(x);
        if bytes > DENSE_SCRATCH_BYTES {
            return Err("Vector dimension exceeds dense scratch buffer capacity".to_string());
        }

        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, self.ptr_a, bytes);
            std::ptr::copy_nonoverlapping(gamma.as_ptr() as *const u8, self.ptr_b, bytes);
        }

        let b0 = vk::DescriptorBufferInfo::default()
            .buffer(self.buf_a)
            .offset(0)
            .range(bytes as u64);
        let b1 = vk::DescriptorBufferInfo::default()
            .buffer(self.buf_b)
            .offset(0)
            .range(bytes as u64);
        let b2 = vk::DescriptorBufferInfo::default()
            .buffer(self.buf_c)
            .offset(0)
            .range(bytes as u64);

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.rmsnorm_desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b0)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.rmsnorm_desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b1)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.rmsnorm_desc_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b2)),
        ];

        let pc = RmsNormPushConstants {
            d_model: d as u32,
            eps,
            _pad0: 0,
            _pad1: 0,
        };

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
                self.rmsnorm_pipeline,
            );
            self.device.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.rmsnorm_pipe_layout,
                0,
                &[self.rmsnorm_desc_set],
                &[],
            );
            self.device.device.cmd_push_constants(
                self.command_buffer,
                self.rmsnorm_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );

            // 1 workgroup is dispatched since 64 threads loop across d_model with subgroup reduction
            self.device
                .device
                .cmd_dispatch(self.command_buffer, 1, 1, 1);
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

            let mut out = vec![0.0f32; d];
            std::ptr::copy_nonoverlapping(self.ptr_c as *const f32, out.as_mut_ptr(), d);
            Ok(out)
        }
    }

    /// Evaluates RoPE on the physical GPU in-place.
    pub fn eval_rope_host(
        &self,
        v: &mut [f32],
        pos: usize,
        n_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        is_neox: bool,
    ) -> Result<(), String> {
        let total_elems = n_heads * head_dim;
        if v.len() < total_elems {
            return Err(format!(
                "v length {} < total elements {}",
                v.len(),
                total_elems
            ));
        }
        let bytes = total_elems * std::mem::size_of::<f32>();
        if bytes > DENSE_SCRATCH_BYTES {
            return Err("Vector dimension exceeds dense scratch buffer capacity".to_string());
        }

        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, self.ptr_a, bytes);
        }

        let b0 = vk::DescriptorBufferInfo::default()
            .buffer(self.buf_a)
            .offset(0)
            .range(bytes as u64);
        let writes = [vk::WriteDescriptorSet::default()
            .dst_set(self.rope_desc_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&b0))];

        let pc = RopePushConstants {
            pos: pos as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            rope_theta,
            is_neox: if is_neox { 1 } else { 0 },
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };

        let total_pairs = (n_heads * (head_dim / 2)) as u32;
        let wg_x = total_pairs.div_ceil(64);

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
                self.rope_pipeline,
            );
            self.device.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.rope_pipe_layout,
                0,
                &[self.rope_desc_set],
                &[],
            );
            self.device.device.cmd_push_constants(
                self.command_buffer,
                self.rope_pipe_layout,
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

            std::ptr::copy_nonoverlapping(self.ptr_a as *const f32, v.as_mut_ptr(), total_elems);
            Ok(())
        }
    }

    /// Evaluates element-wise SiLU-Mul activation fusion on the physical GPU.
    pub fn eval_silu_mul_host(&self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, String> {
        let n = gate.len();
        if n != up.len() {
            return Err(format!(
                "Dimension mismatch in eval_silu_mul_host: gate={} up={}",
                n,
                up.len()
            ));
        }
        let bytes = std::mem::size_of_val(gate);
        if bytes > DENSE_SCRATCH_BYTES {
            return Err("Vector dimension exceeds dense scratch buffer capacity".to_string());
        }

        unsafe {
            std::ptr::copy_nonoverlapping(gate.as_ptr() as *const u8, self.ptr_a, bytes);
            std::ptr::copy_nonoverlapping(up.as_ptr() as *const u8, self.ptr_b, bytes);
        }

        let b0 = vk::DescriptorBufferInfo::default()
            .buffer(self.buf_a)
            .offset(0)
            .range(bytes as u64);
        let b1 = vk::DescriptorBufferInfo::default()
            .buffer(self.buf_b)
            .offset(0)
            .range(bytes as u64);
        let b2 = vk::DescriptorBufferInfo::default()
            .buffer(self.buf_c)
            .offset(0)
            .range(bytes as u64);

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.silu_mul_desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b0)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.silu_mul_desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b1)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.silu_mul_desc_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b2)),
        ];

        let pc = SiluMulPushConstants {
            num_elements: n as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };

        let wg_x = (n as u32).div_ceil(64);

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
                self.silu_mul_pipeline,
            );
            self.device.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.silu_mul_pipe_layout,
                0,
                &[self.silu_mul_desc_set],
                &[],
            );
            self.device.device.cmd_push_constants(
                self.command_buffer,
                self.silu_mul_pipe_layout,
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

            let mut out = vec![0.0f32; n];
            std::ptr::copy_nonoverlapping(self.ptr_c as *const f32, out.as_mut_ptr(), n);
            Ok(out)
        }
    }

    /// Dispatches RMSNorm on arbitrary device-local GPU buffers.
    pub fn dispatch_rmsnorm_buf(
        &self,
        in_x: vk::Buffer,
        in_gamma: vk::Buffer,
        out_y: vk::Buffer,
        d_model: usize,
        eps: f32,
    ) -> Result<(), String> {
        let bytes = (d_model * std::mem::size_of::<f32>()) as u64;
        let b0 = vk::DescriptorBufferInfo::default()
            .buffer(in_x)
            .offset(0)
            .range(bytes);
        let b1 = vk::DescriptorBufferInfo::default()
            .buffer(in_gamma)
            .offset(0)
            .range(bytes);
        let b2 = vk::DescriptorBufferInfo::default()
            .buffer(out_y)
            .offset(0)
            .range(bytes);

        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.rmsnorm_desc_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b0)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.rmsnorm_desc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b1)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.rmsnorm_desc_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&b2)),
        ];

        let pc = RmsNormPushConstants {
            d_model: d_model as u32,
            eps,
            _pad0: 0,
            _pad1: 0,
        };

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
                self.rmsnorm_pipeline,
            );
            self.device.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.rmsnorm_pipe_layout,
                0,
                &[self.rmsnorm_desc_set],
                &[],
            );
            self.device.device.cmd_push_constants(
                self.command_buffer,
                self.rmsnorm_pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );
            self.device
                .device
                .cmd_dispatch(self.command_buffer, 1, 1, 1);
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

    /// Dispatches RoPE in-place on an arbitrary device-local GPU buffer.
    pub fn dispatch_rope_buf(
        &self,
        in_out: vk::Buffer,
        pos: usize,
        n_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        is_neox: bool,
    ) -> Result<(), String> {
        let total_elems = n_heads * head_dim;
        let bytes = (total_elems * std::mem::size_of::<f32>()) as u64;
        let b0 = vk::DescriptorBufferInfo::default()
            .buffer(in_out)
            .offset(0)
            .range(bytes);
        let writes = [vk::WriteDescriptorSet::default()
            .dst_set(self.rope_desc_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&b0))];

        let pc = RopePushConstants {
            pos: pos as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            rope_theta,
            is_neox: if is_neox { 1 } else { 0 },
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let total_pairs = (n_heads * (head_dim / 2)) as u32;
        let wg_x = total_pairs.div_ceil(64);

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
                self.rope_pipeline,
            );
            self.device.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.rope_pipe_layout,
                0,
                &[self.rope_desc_set],
                &[],
            );
            self.device.device.cmd_push_constants(
                self.command_buffer,
                self.rope_pipe_layout,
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

impl Drop for VulkanDensePrimitivesPipeline {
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

            self.device.device.unmap_memory(self.mem_a);
            self.device.device.destroy_buffer(self.buf_a, None);
            self.device.device.free_memory(self.mem_a, None);

            self.device.device.unmap_memory(self.mem_b);
            self.device.device.destroy_buffer(self.buf_b, None);
            self.device.device.free_memory(self.mem_b, None);

            self.device.device.unmap_memory(self.mem_c);
            self.device.device.destroy_buffer(self.buf_c, None);
            self.device.device.free_memory(self.mem_c, None);

            self.device
                .device
                .destroy_descriptor_pool(self.descriptor_pool, None);

            self.device
                .device
                .destroy_pipeline(self.rmsnorm_pipeline, None);
            self.device
                .device
                .destroy_pipeline_layout(self.rmsnorm_pipe_layout, None);
            self.device
                .device
                .destroy_descriptor_set_layout(self.rmsnorm_desc_layout, None);

            self.device
                .device
                .destroy_pipeline(self.rope_pipeline, None);
            self.device
                .device
                .destroy_pipeline_layout(self.rope_pipe_layout, None);
            self.device
                .device
                .destroy_descriptor_set_layout(self.rope_desc_layout, None);

            self.device
                .device
                .destroy_pipeline(self.silu_mul_pipeline, None);
            self.device
                .device
                .destroy_pipeline_layout(self.silu_mul_pipe_layout, None);
            self.device
                .device
                .destroy_descriptor_set_layout(self.silu_mul_desc_layout, None);
        }
    }
}
