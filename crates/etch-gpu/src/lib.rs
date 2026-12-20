//! Vulkan device and swapchain management, frame pacing, texture streaming and buffers.
//! The caller records scene draw calls through each frame's [`Pass`].
//!
//! Shaders use Slang and are compiled by `etch-gpu-build`. Every
//! pipeline shares one bindless descriptor set and takes its per-draw parameters as push
//! constants. Geometry is read in the shader from buffers passed by address, never bound as
//! vertex input.

use std::mem::ManuallyDrop;
use std::path::Path;
use std::time::Instant;

pub use ash;
use ash::{khr, vk};
use bytemuck::Pod;
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};
use raw_window_handle::{DisplayHandle, WindowHandle};

mod bindless;
mod buffer;
mod device;
mod frame;
mod image;
mod instance;
mod pass;
mod pipeline;
mod pipelines;
mod swapchain;
mod texture;
mod timing;

use bindless::Bindless;
pub use buffer::{BufferHandle, GpuSlice, Index};
use buffer::{Buffers, MappedArena};
pub use device::Device;
use frame::Frame;
use image::ImageState;
use instance::Instance;
pub use instance::Validation;
pub use pass::Pass;
pub use pipeline::{Blend, PipelineDesc, PipelineHandle};
use pipelines::Pipelines;
pub use swapchain::PresentMode;
use swapchain::{Swapchain, SwapchainImage};
use texture::Textures;
pub use texture::{PixelFormat, Texture, TextureDesc, TextureHandle};
use timing::FrameTimings;

/// Maximum number of frames in flight.
pub const FRAMES_IN_FLIGHT: usize = 2;

/// A frame slot and an acquired swapchain image.
/// Constructed by `prepare_next` after waiting for the slot's previous submission.
struct Prepared {
    slot: usize,
    image: SwapchainImage,
}

#[derive(Default)]
struct RenderSubmissions {
    last_submitted: u64,
    completed_through: u64,
    pending: [Option<u64>; FRAMES_IN_FLIGHT],
}

impl RenderSubmissions {
    fn next_slot(&self) -> usize {
        (self.last_submitted % FRAMES_IN_FLIGHT as u64) as usize
    }

    fn record_submit(&mut self, slot: usize) {
        debug_assert!(self.pending[slot].is_none());
        self.last_submitted += 1;
        self.pending[slot] = Some(self.last_submitted);
    }

    fn record_wait(&mut self, slot: usize) {
        if let Some(submission) = self.pending[slot].take() {
            // The fence also covers earlier submissions on the same graphics queue.
            self.completed_through = self.completed_through.max(submission);
        }
    }
}

pub struct VulkanCore {
    instance: Instance,
    surface_loader: khr::surface::Instance,
    surface: vk::SurfaceKHR,
    device: Device,
    // ManuallyDrop so it can be dropped before the device is destroyed.
    allocator: ManuallyDrop<Allocator>,
    swapchain: Swapchain,
    frames: [Frame; FRAMES_IN_FLIGHT],
    submissions: RenderSubmissions,
    /// Prepared ahead of time to avoid waiting for a frame slot or image
    /// between input processing and rendering.
    next: Option<Prepared>,
    textures: Textures,
    buffers: Buffers,
    mapped_arenas: [Option<MappedArena>; FRAMES_IN_FLIGHT],
    /// Target arena capacity applied when each frame slot is reused.
    mapped_arena_capacity: u64,
    bindless: Bindless,
    pipelines: Pipelines,
    /// Latest window size from winit; the swapchain is rebuilt to match it lazily.
    window_extent: vk::Extent2D,
    /// Set by resize / SUBOPTIMAL / OUT_OF_DATE; cleared when the swapchain is rebuilt.
    swapchain_dirty: bool,
    timings: FrameTimings,
}

impl VulkanCore {
    pub fn new(
        window: WindowHandle,
        display: DisplayHandle,
        width: u32,
        height: u32,
        present_mode: PresentMode,
        validation: Validation,
    ) -> Self {
        let instance = Instance::new(display, validation);

        let surface_loader = khr::surface::Instance::new(&instance.entry, &instance.raw);
        let surface = unsafe {
            ash_window::create_surface(
                &instance.entry,
                &instance.raw,
                display.as_raw(),
                window.as_raw(),
                None,
            )
        }
        .expect("Failed to create window surface.");

        let device = Device::new(&instance, &surface_loader, surface);
        device.set_name(instance.raw.handle(), "instance");
        device.set_name(surface, "window surface");

        let mut allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.raw.clone(),
            device: device.raw.clone(),
            physical_device: device.gpu,
            debug_settings: Default::default(),
            buffer_device_address: true,
            allocation_sizes: Default::default(),
        })
        .expect("Failed to create GPU allocator.");

        let window_extent = vk::Extent2D { width, height };
        let swapchain = Swapchain::new(
            &instance.raw,
            &device,
            &surface_loader,
            surface,
            window_extent,
            present_mode,
        );
        log::info!("Present mode: {:?}", swapchain.present_mode);

        let frames: [Frame; FRAMES_IN_FLIGHT] =
            std::array::from_fn(|idx| Frame::new(idx as u32, &device));
        let textures = Textures::new(&device);
        let mapped_arena_capacity = MappedArena::INITIAL_CAPACITY;
        let mapped_arenas = std::array::from_fn(|slot| {
            Some(MappedArena::new(
                &device,
                &mut allocator,
                slot,
                mapped_arena_capacity,
            ))
        });
        let bindless = Bindless::new(&device);
        let pipelines = Pipelines::new(swapchain.format.format);

        VulkanCore {
            instance,
            surface_loader,
            surface,
            device,
            allocator: ManuallyDrop::new(allocator),
            swapchain,
            frames,
            submissions: RenderSubmissions::default(),
            next: None,
            textures,
            buffers: Buffers::new(),
            mapped_arenas,
            mapped_arena_capacity,
            bindless,
            pipelines,
            window_extent,
            swapchain_dirty: false,
            timings: FrameTimings::new(),
        }
    }

    /// Records the new window size; the swapchain is rebuilt lazily by `render_frame`, at most
    /// once per frame.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.window_extent = vk::Extent2D { width, height };
        self.swapchain_dirty = true;
    }

    /// Changes frame pacing; like a resize, the swapchain is rebuilt on the next frame.
    pub fn set_present_mode(&mut self, mode: PresentMode) {
        self.swapchain.wanted_mode = mode;
        self.swapchain_dirty = true;
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn instance(&self) -> &ash::Instance {
        &self.instance.raw
    }

    /// Format of the images frames are drawn to. It can change when the swapchain is rebuilt.
    pub fn format(&self) -> vk::Format {
        self.swapchain.format.format
    }

    /// Blocks until the GPU has finished everything submitted so far.
    pub fn wait_idle(&self) {
        unsafe { self.device.raw.device_wait_idle() }.expect("Failed to wait for device idle.");
    }

    /// Creates a pipeline with push constants of type `P`.
    /// `P` must match the shader's push-constant layout; use `()` for none.
    /// The pipeline is retained until `VulkanCore` is dropped and rebuilt
    /// if the swapchain's image format changes.
    pub fn create_pipeline<P: Pod>(&mut self, desc: &PipelineDesc) -> PipelineHandle<P> {
        self.pipelines.create(&self.device, &self.bindless, desc)
    }

    fn is_minimized(&self) -> bool {
        self.window_extent.width == 0 || self.window_extent.height == 0
    }

    /// Rebuilds the swapchain at the current window size, giving up any image held in `next`.
    /// Waits for the device to go idle, so nothing in flight still references the old images.
    fn recreate_swapchain(&mut self) -> Result<(), vk::Result> {
        // A resize or present-mode change can invalidate the image acquired after the
        // previous frame. Make sure to consume the acquisition semaphore's signal,
        // since we're skipping the render submission that would normally wait on it.
        if let Some(Prepared { slot, .. }) = self.next.take() {
            self.frames[slot].consume_acquire(&self.device)?;
        }
        self.swapchain_dirty = false;
        self.swapchain.recreate(
            &self.device,
            &self.surface_loader,
            self.surface,
            self.window_extent,
        );
        log::debug!(
            "Recreated swapchain at {}x{}, {:?}",
            self.swapchain.extent.width,
            self.swapchain.extent.height,
            self.swapchain.present_mode
        );
        let format = self.swapchain.format.format;
        // Recreating the swapchain waited for the device to go idle.
        unsafe {
            self.pipelines
                .set_format(&self.device, &self.bindless, format)
        };
        Ok(())
    }

    /// Starts loading a KTX2 texture in the background; see [`VulkanCore::texture`].
    pub fn load_texture(&mut self, path: &Path, name: &str) -> TextureHandle {
        self.textures
            .load(&self.device, &mut self.allocator, path, name)
    }

    /// Creates a texture asynchronously from pixel data written by `fill`.
    /// `fill` receives a zeroed buffer of tightly packed rows, top row first.
    /// Fill callbacks run sequentially on a dedicated worker thread.
    /// `texture(handle)` returns `Some(texture)` once the upload is complete.
    pub fn create_texture(
        &mut self,
        desc: &TextureDesc,
        fill: impl FnOnce(&mut [u8]) + Send + 'static,
    ) -> TextureHandle {
        self.textures
            .create(&self.device, &mut self.allocator, desc, Box::new(fill))
    }

    /// Creates a texture synchronously from `pixels` so it is ready to sample on the current
    /// frame (useful for UI font atlases and small dynamic textures).
    pub fn create_texture_immediate(&mut self, desc: &TextureDesc, pixels: &[u8]) -> TextureHandle {
        let handle =
            self.textures
                .create_immediate(&self.device, &mut self.allocator, desc, pixels);
        for (slot, view) in self.textures.take_ready() {
            unsafe { self.bindless.write_texture(&self.device, slot, view) };
        }
        handle
    }

    /// Returns the texture if loading has completed.
    pub fn texture(&self, handle: TextureHandle) -> Option<&Texture> {
        self.textures.get(handle)
    }

    pub fn unload_texture(&mut self, handle: TextureHandle) {
        self.textures
            .unload(handle, self.submissions.last_submitted);
    }

    /// Creates an immutable GPU buffer from `data`, ready for use immediately.
    /// Shaders can read the buffer by address; indexed draws can use it as an index buffer.
    /// To change the contents, create a replacement and unload the old buffer.
    pub fn create_buffer<T: Pod>(&mut self, data: &[T], name: &str) -> BufferHandle<T> {
        self.buffers
            .create(&self.device, &mut self.allocator, data, name)
    }

    /// Returns the buffer's GPU address and length for use in push constants.
    pub fn buffer<T>(&self, handle: BufferHandle<T>) -> Option<GpuSlice<T>> {
        self.buffers.get(handle)
    }

    pub fn unload_buffer<T>(&mut self, handle: BufferHandle<T>) {
        self.buffers.unload(handle, self.submissions.last_submitted);
    }

    /// Steps to render a frame:
    /// 1. Get a prepared frame slot and swapchain image. Each slot holds reusable
    ///    command resources and temporary GPU memory.
    /// 2. Clear the image to `clear_color` (linear RGBA) and call `draw` to record commands.
    /// 3. Submit the commands and queue the image for presentation.
    /// 4. Wait for the next frame slot to finish its previous submission and acquire
    ///    another swapchain image.
    ///
    /// Preparing the next frame before returning avoids waiting between input
    /// processing and rendering.
    ///
    /// If no image is available, (i.e., window is minimized), just returns
    /// without calling `draw`.
    pub fn render_frame(
        &mut self,
        clear_color: [f32; 4],
        draw: impl FnOnce(&mut Pass),
    ) -> Result<(), vk::Result> {
        // A zero-sized swapchain is invalid; the rebuild waits until the window is restored.
        if self.swapchain_dirty && !self.is_minimized() {
            self.recreate_swapchain()?;
        }
        if self.next.is_none() {
            self.prepare_next()?;
        }
        // Nothing prepared means the window is minimized or the swapchain is out of date.
        let Some(Prepared {
            slot,
            image: mut img,
        }) = self.next.take()
        else {
            return Ok(());
        };

        let t0 = Instant::now();
        // prepare_next waited for this slot's fence; its arena can now be replaced or reset.
        if let Some(mapped_arena) =
            self.mapped_arenas[slot].take_if(|a| a.capacity() < self.mapped_arena_capacity)
        {
            unsafe { mapped_arena.destroy(&self.device, &mut self.allocator) };
        }
        let mapped_arena = self.mapped_arenas[slot].get_or_insert_with(|| {
            MappedArena::new(
                &self.device,
                &mut self.allocator,
                slot,
                self.mapped_arena_capacity,
            )
        });
        mapped_arena.reset();
        let frame = &self.frames[slot];
        let cmd = frame.begin(&self.device);

        img.transition(&self.device, cmd, ImageState::COLOR_ATTACHMENT);
        let attachments = [vk::RenderingAttachmentInfo::default()
            .image_view(img.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: clear_color,
                },
            })];
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: img.extent,
        };
        let rendering = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&attachments);
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: img.extent.width as f32,
            height: img.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        unsafe {
            self.device.raw.cmd_begin_rendering(cmd, &rendering);
            self.device.raw.cmd_set_viewport(cmd, 0, &[viewport]);
            self.device.raw.cmd_set_scissor(cmd, 0, &[area]);
        }
        draw(&mut Pass {
            device: &self.device,
            cmd,
            extent: img.extent,
            format: self.swapchain.format.format,
            bindless: &self.bindless,
            pipelines: &self.pipelines,
            textures: &self.textures,
            buffers: &self.buffers,
            mapped_arena,
        });
        if mapped_arena.used() > self.mapped_arena_capacity {
            self.mapped_arena_capacity = mapped_arena.used().next_power_of_two();
            log::debug!(
                "Growing mapped arena capacity to {} KiB",
                self.mapped_arena_capacity / 1024
            );
        }
        unsafe { self.device.raw.cmd_end_rendering(cmd) };
        img.transition(&self.device, cmd, ImageState::PRESENT);

        frame.submit(&self.device, img.render_done);
        self.submissions.record_submit(slot);
        let t_sub = Instant::now();
        if self.swapchain.present(self.device.queue, img)? {
            self.swapchain_dirty = true;
        }
        let t_pres = Instant::now();
        let [t_wait, t_acq] = self.prepare_next()?;
        self.timings.record(
            t0,
            [t_sub - t0, t_pres - t_sub, t_wait - t_pres, t_acq - t_wait],
        );
        Ok(())
    }

    /// Processes texture uploads, waits for a reusable frame slot, and acquires
    /// a swapchain image. Stores the (slot, image) pair in `next`. Leaves
    /// `next` empty when minimized or the swapchain is out of date. Returns
    /// timestamps after the fence wait and acquisition for frame timings.
    fn prepare_next(&mut self) -> Result<[Instant; 2], vk::Result> {
        self.textures.update(&self.device, &mut self.allocator);
        for (slot, image_view) in self.textures.take_ready() {
            // SAFETY: Synchronize CPU-side texture updates by updating
            // descriptors on only the render thread. Separately the texture
            // manager supplies image views from completed GPU uploads, and does
            // the bookkeeping to ensure that no slots are overwritten until all
            // GPU commands that could reference said image view are retired.
            unsafe { self.bindless.write_texture(&self.device, slot, image_view) };
        }

        // A zero-sized swapchain is invalid; hold nothing until the window is restored.
        if self.is_minimized() {
            let now = Instant::now();
            return Ok([now, now]);
        }

        let slot = self.submissions.next_slot();
        self.frames[slot].wait(&self.device)?;
        self.submissions.record_wait(slot);
        let completed_through = self.submissions.completed_through;
        self.textures
            .retire(&self.device, &mut self.allocator, completed_through);
        self.buffers
            .retire(&self.device, &mut self.allocator, completed_through);
        let t_wait = Instant::now();
        let acquired = self.swapchain.acquire(self.frames[slot].image_acq_sem)?;
        // If acquisition fails, leave `next` empty so render_frame skips recording
        // and retries after rebuilding the swapchain.
        self.swapchain_dirty |= acquired.is_none();
        self.next = acquired.map(|image| Prepared { slot, image });
        Ok([t_wait, Instant::now()])
    }
}

impl Drop for VulkanCore {
    fn drop(&mut self) {
        // The allocator and device can only be freed once all other GPU resources have been freed.
        unsafe {
            // `next` may contain an acquired swapchain image, so consume the
            // acquisition semaphore before destroying it.
            if let Some(prepared) = self.next.take() {
                let _ = self.frames[prepared.slot].consume_acquire(&self.device);
            }
            let _ = self.device.raw.device_wait_idle();
            self.textures.destroy(&self.device, &mut self.allocator);
            self.buffers.destroy(&self.device, &mut self.allocator);
            for mapped_arena in self.mapped_arenas.iter_mut().filter_map(Option::take) {
                mapped_arena.destroy(&self.device, &mut self.allocator);
            }
            self.pipelines.destroy(&self.device);
            self.bindless.destroy(&self.device);
            for frame in &mut self.frames {
                frame.destroy(&self.device);
            }
            self.swapchain.destroy(&self.device);
            ManuallyDrop::drop(&mut self.allocator);
            self.device.destroy();
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RenderSubmissions;

    #[test]
    fn retirement_follows_the_submission_on_the_waited_slot() {
        let mut submissions = RenderSubmissions::default();
        let first = submissions.next_slot();
        submissions.record_wait(first);
        assert_eq!(submissions.completed_through, 0);
        submissions.record_submit(first);

        let second = submissions.next_slot();
        assert_ne!(first, second);
        submissions.record_wait(second);
        assert_eq!(submissions.completed_through, 0);
        submissions.record_submit(second);
        let free_after = submissions.last_submitted;

        assert_eq!(submissions.next_slot(), first);
        submissions.record_wait(first);
        assert_eq!(submissions.completed_through, 1);
        assert!(submissions.completed_through < free_after);

        // Acquisition can fail after the wait. Retrying keeps the same slot and submission number.
        submissions.record_wait(first);
        assert_eq!(submissions.next_slot(), first);
        assert_eq!(submissions.last_submitted, free_after);
        assert_eq!(submissions.completed_through, 1);

        submissions.record_submit(first);
        assert_eq!(submissions.next_slot(), second);
        submissions.record_wait(second);
        assert_eq!(submissions.completed_through, free_after);
    }
}
