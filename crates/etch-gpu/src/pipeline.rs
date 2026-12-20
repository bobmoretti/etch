//! Graphics pipelines with shared renderer defaults:
//! - Render into a swapchain image.
//! - Set viewport and scissor dynamically.
//! - Bind textures and the sampler through descriptor set 0.
//! - Pass draw parameters through one push-constant block shared by both shader stages.
//! - Read geometry by vertex index or buffer address, without vertex input bindings.
//!
//! Each pipeline uses a Slang file with `vertexMain` and `fragmentMain` entry points.

use std::ffi::CStr;
use std::io::Cursor;
use std::marker::PhantomData;

use ash::vk;

use super::bindless::Bindless;
use super::device::Device;

const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw(),
);

/// Includes SPIR-V compiled by `etch_gpu_build::compile_shaders`.
/// `shader!("map")` includes `map.spv` from the calling crate's build output.
#[macro_export]
macro_rules! shader {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")).as_slice()
    };
}

/// Blend mode for combining fragment output with the framebuffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    /// Replaces the framebuffer color.
    Opaque,
    /// Alpha blending for colors without premultiplied alpha.
    Alpha,
    /// Alpha blending for colors with premultiplied alpha.
    Premultiplied,
    /// Adds the fragment color to the framebuffer color.
    Additive,
}

impl Blend {
    fn attachment(self) -> vk::PipelineColorBlendAttachmentState {
        let state = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        let (src, dst) = match self {
            Blend::Opaque => return state,
            Blend::Alpha => (
                vk::BlendFactor::SRC_ALPHA,
                vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            ),
            Blend::Premultiplied => (vk::BlendFactor::ONE, vk::BlendFactor::ONE_MINUS_SRC_ALPHA),
            Blend::Additive => (vk::BlendFactor::ONE, vk::BlendFactor::ONE),
        };
        state
            .blend_enable(true)
            .color_blend_op(vk::BlendOp::ADD)
            .src_color_blend_factor(src)
            .dst_color_blend_factor(dst)
            .alpha_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(dst)
    }
}

/// Shader and render state used to create a pipeline.
#[derive(Clone, Copy)]
pub struct PipelineDesc {
    /// For debug names and error messages.
    pub name: &'static str,
    /// From [`shader!`](crate::shader).
    pub spirv: &'static [u8],
    pub topology: vk::PrimitiveTopology,
    pub blend: Blend,
}

/// Handle returned by `VulkanCore::create_pipeline`.
/// `P` is the push-constant type required by `Pass::bind` and `Pass::push`.
pub struct PipelineHandle<P> {
    pub(super) core_id: u64,
    pub(super) index: u32,
    pub(super) constants: PhantomData<fn(&P)>,
}

impl<P> Clone for PipelineHandle<P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P> Copy for PipelineHandle<P> {}

pub(super) struct Pipeline {
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    /// Size of the shader's push-constant block; zero for a shader without one.
    push_size: u32,
}

impl Pipeline {
    pub fn new(
        device: &Device,
        bindless: &Bindless,
        format: vk::Format,
        desc: &PipelineDesc,
        push_size: u32,
    ) -> Self {
        let name = desc.name;
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(STAGES)
            .size(push_size)];
        let set_layouts = [bindless.layout];
        let mut layout_ci = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        if push_size > 0 {
            layout_ci = layout_ci.push_constant_ranges(&push_ranges);
        }
        // SAFETY: `set_layouts` and `push_ranges` stay alive across the call, `push_size` was
        // validated in `Pipelines::create`, and `bindless.layout` belongs to `device`.
        let layout = unsafe { device.raw.create_pipeline_layout(&layout_ci, None) }
            .unwrap_or_else(|err| panic!("Failed to create {name} pipeline layout: {err}"));
        // SAFETY: `layout` was just created on `device`.
        unsafe { device.set_name(layout, &format!("{name} pipeline layout")) };

        let code = ash::util::read_spv(&mut Cursor::new(desc.spirv))
            .unwrap_or_else(|err| panic!("Invalid {name} shader: {err}"));
        let module_ci = vk::ShaderModuleCreateInfo::default().code(&code);
        // SAFETY: `code` is valid aligned SPIR-V words decoded by `read_spv`.
        let module = unsafe { device.raw.create_shader_module(&module_ci, None) }
            .unwrap_or_else(|err| panic!("Failed to create {name} shader module: {err}"));

        const VERTEX: &CStr = c"vertexMain";
        const FRAGMENT: &CStr = c"fragmentMain";
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(module)
                .name(VERTEX),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(module)
                .name(FRAGMENT),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly =
            vk::PipelineInputAssemblyStateCreateInfo::default().topology(desc.topology);
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let attachments = [desc.blend.attachment()];
        let color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let formats = [format];
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let pipeline_ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .push_next(&mut rendering);
        // SAFETY: All referenced stage/state/rendering structs live across the call, `layout`
        // and `module` belong to `device`, and dynamic rendering is enabled on `device`.
        let pipeline = unsafe {
            device
                .raw
                .create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_ci], None)
        }
        .unwrap_or_else(|(_, err)| panic!("Failed to create {name} pipeline: {err}"))[0];
        // SAFETY: `pipeline` was just created on `device`.
        unsafe { device.set_name(pipeline, &format!("{name} pipeline")) };
        // SAFETY: `module` is no longer needed after graphics pipeline creation completes.
        unsafe { device.raw.destroy_shader_module(module, None) };

        Self {
            layout,
            pipeline,
            push_size,
        }
    }

    /// Binds this pipeline, the shared texture descriptor set, and push constants
    /// for subsequent draw calls.
    pub fn bind(
        &self,
        device: &Device,
        cmd: vk::CommandBuffer,
        bindless: &Bindless,
        constants: &[u8],
    ) {
        let dev = &device.raw;
        // SAFETY: `cmd` is a recording command buffer from `device`, and `self.pipeline`,
        // `self.layout`, and `bindless.set` are live handles created on `device`.
        unsafe {
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[bindless.set],
                &[],
            );
        }
        self.push(device, cmd, constants);
    }

    /// Updates push constants for subsequent draw calls.
    /// `constants` must contain exactly `push_size` bytes.
    pub fn push(&self, device: &Device, cmd: vk::CommandBuffer, constants: &[u8]) {
        assert_eq!(
            constants.len(),
            self.push_size as usize,
            "Push constant size mismatch."
        );
        if self.push_size > 0 {
            // SAFETY: `cmd` is recording on `device`, `self.layout` was created with a push
            // constant range of `self.push_size` bytes across `STAGES`, and `constants.len()`
            // equals `self.push_size` (a multiple of 4).
            unsafe {
                device
                    .raw
                    .cmd_push_constants(cmd, self.layout, STAGES, 0, constants)
            };
        }
    }

    /// # Safety
    /// The GPU must no longer be using the pipeline, and `device` must own it.
    pub unsafe fn destroy(self, device: &Device) {
        // SAFETY: Caller guarantees the GPU is no longer using this pipeline and `device` owns it.
        unsafe { device.raw.destroy_pipeline(self.pipeline, None) };
        // SAFETY: Same as above.
        unsafe { device.raw.destroy_pipeline_layout(self.layout, None) };
    }
}
