use ash::vk;
use bytemuck::Pod;

use super::bindless::Bindless;
use super::buffer::{BufferHandle, Buffers, GpuSlice, Index, MappedArena};
use super::device::Device;
use super::pipeline::PipelineHandle;
use super::pipelines::Pipelines;
use super::texture::{Texture, TextureHandle, Textures};

/// Records draws into the cleared swapchain image.
/// Viewport and scissor initially cover the whole image.
pub struct Pass<'a> {
    pub(super) device: &'a Device,
    pub(super) cmd: vk::CommandBuffer,
    pub(super) extent: vk::Extent2D,
    pub(super) format: vk::Format,
    pub(super) bindless: &'a Bindless,
    pub(super) pipelines: &'a Pipelines,
    pub(super) textures: &'a Textures,
    pub(super) buffers: &'a Buffers,
    pub(super) mapped_arena: &'a mut MappedArena,
    pub(super) bound_pipeline: Option<u32>,
}

impl Pass<'_> {
    /// Binds `pipeline` and sets its push constants for subsequent draw calls.
    pub fn bind<P: Pod>(&mut self, pipeline: PipelineHandle<P>, constants: &P) {
        self.pipelines.get(pipeline).bind(
            self.device,
            self.cmd,
            self.bindless,
            bytemuck::bytes_of(constants),
        );
        self.bound_pipeline = Some(pipeline.index);
    }

    /// Updates push constants. `pipeline` must be bound.
    pub fn push<P: Pod>(&mut self, pipeline: PipelineHandle<P>, constants: &P) {
        assert_eq!(
            self.bound_pipeline,
            Some(pipeline.index),
            "Pass::push called for a pipeline that is not currently bound."
        );
        self.pipelines
            .get(pipeline)
            .push(self.device, self.cmd, bytemuck::bytes_of(constants));
    }

    pub fn draw(&mut self, vertices: u32, instances: u32) {
        assert!(
            self.bound_pipeline.is_some(),
            "Pass::draw called before Pass::bind."
        );
        // SAFETY: `self.cmd` is inside an active dynamic render pass with a graphics pipeline bound.
        unsafe {
            self.device
                .raw
                .cmd_draw(self.cmd, vertices, instances, 0, 0)
        };
    }

    /// Sets the dynamic scissor rectangle for subsequent draws in this pass.
    pub fn set_scissor(&mut self, rect: vk::Rect2D) {
        assert!(
            rect.offset.x >= 0 && rect.offset.y >= 0,
            "Scissor offset ({}, {}) must be non-negative.",
            rect.offset.x,
            rect.offset.y
        );
        assert!(
            rect.offset.x.checked_add_unsigned(rect.extent.width).is_some()
                && rect.offset.y.checked_add_unsigned(rect.extent.height).is_some(),
            "Scissor offset + extent overflows i32::MAX."
        );
        // SAFETY: `self.cmd` is recording and `rect` satisfies Vulkan scissor bounds VUIDs.
        unsafe { self.device.raw.cmd_set_scissor(self.cmd, 0, &[rect]) };
    }

    /// Resets the dynamic scissor rectangle to cover the full swapchain image.
    pub fn reset_scissor(&mut self) {
        self.set_scissor(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: self.extent,
        });
    }

    /// The vertex shader receives values from `indices` as its vertex index.
    /// Skips the draw if the index buffer has been unloaded.
    pub fn draw_indexed<I: Index>(&mut self, indices: BufferHandle<I>, instances: u32) {
        assert!(
            self.bound_pipeline.is_some(),
            "Pass::draw_indexed called before Pass::bind."
        );
        let Some((buffer, count)) = self.buffers.raw(indices) else {
            return;
        };
        let dev = &self.device.raw;
        // SAFETY: `self.cmd` is inside an active render pass with a graphics pipeline bound,
        // `buffer` is a live index buffer from `self.device` containing `count` elements of
        // sealed type `I`, and `I::TYPE` matches `I`'s element size.
        unsafe {
            dev.cmd_bind_index_buffer(self.cmd, buffer, 0, I::TYPE);
            dev.cmd_draw_indexed(self.cmd, count, instances, 0, 0, 0);
        }
    }

    /// Copies `data` into mapped GPU memory for use in this frame only.
    /// Returns `None` if the allocation fails, in which case we must skip
    /// the affected draw calls.
    pub fn write_transient<T: Pod>(&mut self, data: &[T]) -> Option<GpuSlice<T>> {
        self.mapped_arena.write(data)
    }

    /// Returns the buffer's GPU address and length for use in push constants.
    pub fn buffer<T>(&self, handle: BufferHandle<T>) -> Option<GpuSlice<T>> {
        self.buffers.get(handle)
    }

    /// Returns the texture if loading has completed.
    pub fn texture(&self, handle: TextureHandle) -> Option<&Texture> {
        self.textures.get(handle)
    }

    /// Size of the image being drawn to, in pixels.
    pub fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    /// Format of the image being drawn to. It can change when the swapchain is rebuilt.
    pub fn format(&self) -> vk::Format {
        self.format
    }

    pub fn device(&self) -> &Device {
        self.device
    }

    /// Returns the command buffer for recording custom GPU commands.
    /// After recording custom commands, make sure to restore any pipeline,
    /// viewport or scissor state needed by subsequent draws.
    pub fn cmd(&self) -> vk::CommandBuffer {
        self.cmd
    }
}
