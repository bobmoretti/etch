//! Vulkan device and swapchain management, frame pacing, texture streaming and buffers.
//! The caller records scene draw calls through each frame's [`Pass`].
//!
//! Shaders use Slang and are compiled by `etch-gpu-build`. Every
//! pipeline shares one bindless descriptor set and takes its per-draw parameters as push
//! constants. Geometry is read in the shader from buffers passed by address, never bound as
//! vertex input.

use std::any::Any;
use std::mem::ManuallyDrop;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub use ash;
use ash::{khr, vk};
use bytemuck::Pod;
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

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

/// Default maximum number of frames in flight (minimizes input-to-photon latency).
/// Adjust per [`VulkanCore`] with [`VulkanCore::set_frames_in_flight`].
pub const DEFAULT_FRAMES_IN_FLIGHT: usize = 1;

static NEXT_CORE_ID: AtomicU64 = AtomicU64::new(1);

/// A frame slot and an acquired swapchain image.
/// Constructed by `prepare_next` after waiting for the slot's previous submission.
struct Prepared {
    slot: usize,
    image: SwapchainImage,
}

struct RenderSubmissions {
    last_submitted: u64,
    completed_through: u64,
    pending: Vec<Option<u64>>,
}

impl RenderSubmissions {
    fn new(frames_in_flight: usize) -> Self {
        assert!(frames_in_flight > 0, "frames_in_flight must be at least 1.");
        Self {
            last_submitted: 0,
            completed_through: 0,
            pending: vec![None; frames_in_flight],
        }
    }

    fn next_slot(&self) -> usize {
        (self.last_submitted % self.pending.len() as u64) as usize
    }

    fn record_submit(&mut self, slot: usize) {
        debug_assert!(self.pending[slot].is_none());
        self.last_submitted += 1;
        self.pending[slot] = Some(self.last_submitted);
    }

    fn record_wait(&mut self, slot: usize) {
        if let Some(submission) = self.pending[slot].take() {
            // Slots are waited on in strict FIFO order (`next_slot` cycles through
            // `0..pending.len()`), so `submission` is always `completed_through + 1`
            // and all earlier submissions were already waited on.
            debug_assert_eq!(submission, self.completed_through + 1);
            self.completed_through = self.completed_through.max(submission);
        }
    }

    /// Resets slot tracking for a new frame-slot count after the GPU has gone idle.
    fn resize_idle(&mut self, frames_in_flight: usize) {
        assert!(frames_in_flight > 0, "frames_in_flight must be at least 1.");
        self.completed_through = self.last_submitted;
        self.pending.clear();
        self.pending.resize(frames_in_flight, None);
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
    frames: Vec<Frame>,
    /// Requested frame-slot count; applied lazily before the next frame.
    wanted_frames_in_flight: usize,
    submissions: RenderSubmissions,
    /// Prepared ahead of time to avoid waiting for a frame slot or image
    /// between input processing and rendering.
    next: Option<Prepared>,
    textures: Textures,
    buffers: Buffers,
    mapped_arenas: Vec<Option<MappedArena>>,
    /// Target arena capacity applied when each frame slot is reused.
    mapped_arena_capacity: u64,
    bindless: Bindless,
    pipelines: Pipelines,
    /// Latest window size from winit; the swapchain is rebuilt to match it lazily.
    window_extent: vk::Extent2D,
    /// Set by resize / SUBOPTIMAL / OUT_OF_DATE; cleared when the swapchain is rebuilt.
    swapchain_dirty: bool,
    timings: FrameTimings,
    // Retains the native window/display owner until after `VulkanCore::drop` destroys
    // the Vulkan surface and instance.
    _window: Box<dyn Any + Send>,
}

impl VulkanCore {
    /// Creates the Vulkan instance, window surface, logical device, swapchain, and resource
    /// managers. Retains `window` (for example an `Arc<winit::window::Window>`) until after
    /// `VkSurfaceKHR` is destroyed on drop so the native window and display always outlive the
    /// surface.
    pub fn new<W>(
        window: W,
        width: u32,
        height: u32,
        present_mode: PresentMode,
        validation: Validation,
    ) -> Self
    where
        W: HasWindowHandle + HasDisplayHandle + Send + 'static,
    {
        let window_handle = window
            .window_handle()
            .expect("Failed to obtain native window handle.");
        let display_handle = window
            .display_handle()
            .expect("Failed to obtain native display handle.");
        let instance = Instance::new(display_handle, validation);

        let surface_loader = khr::surface::Instance::new(&instance.entry, &instance.raw);
        // SAFETY: `window_handle` and `display_handle` are valid live native handles obtained
        // from `window`, which is retained inside `VulkanCore` until after `destroy_surface`.
        let surface = unsafe {
            ash_window::create_surface(
                &instance.entry,
                &instance.raw,
                display_handle.as_raw(),
                window_handle.as_raw(),
                None,
            )
        }
        .expect("Failed to create window surface.");

        let device = Device::new(&instance, &surface_loader, surface);
        // SAFETY: `instance.raw` and `surface` are valid live handles belonging to this instance.
        unsafe {
            device.set_name(instance.raw.handle(), "instance");
            device.set_name(surface, "window surface");
        }

        // Wrap in ManuallyDrop immediately so a panic during subsequent init cannot drop the
        // allocator while an earlier MappedArena still holds a live Allocation.
        let mut allocator = ManuallyDrop::new(
            Allocator::new(&AllocatorCreateDesc {
                instance: instance.raw.clone(),
                device: device.raw.clone(),
                physical_device: device.gpu,
                debug_settings: Default::default(),
                buffer_device_address: true,
                allocation_sizes: Default::default(),
            })
            .expect("Failed to create GPU allocator."),
        );

        let core_id = NEXT_CORE_ID.fetch_add(1, Ordering::Relaxed);
        let window_extent = vk::Extent2D { width, height };
        let swapchain = Swapchain::new(
            &instance.raw,
            &device,
            &surface_loader,
            surface,
            window_extent,
            present_mode,
        );
        let swapchain_dirty = swapchain.handle == vk::SwapchainKHR::null();
        log::info!(
            "Present mode: {:?} (present_wait: {})",
            swapchain.present_mode,
            if device.present_wait_enabled {
                "enabled"
            } else {
                "unavailable"
            }
        );

        let frames_in_flight = DEFAULT_FRAMES_IN_FLIGHT;
        let frames: Vec<Frame> = (0..frames_in_flight)
            .map(|idx| Frame::new(idx as u32, &device))
            .collect();
        let textures = Textures::new(core_id, &device);
        let mapped_arena_capacity = MappedArena::INITIAL_CAPACITY;
        let mapped_arenas: Vec<Option<MappedArena>> = (0..frames_in_flight)
            .map(|slot| {
                Some(MappedArena::new(
                    &device,
                    &mut allocator,
                    slot,
                    mapped_arena_capacity,
                ))
            })
            .collect();
        let bindless = Bindless::new(&device);
        let pipelines = Pipelines::new(core_id, swapchain.format.format);

        VulkanCore {
            instance,
            surface_loader,
            surface,
            device,
            allocator,
            swapchain,
            frames,
            wanted_frames_in_flight: frames_in_flight,
            submissions: RenderSubmissions::new(frames_in_flight),
            next: None,
            textures,
            buffers: Buffers::new(core_id),
            mapped_arenas,
            mapped_arena_capacity,
            bindless,
            pipelines,
            window_extent,
            swapchain_dirty,
            timings: FrameTimings::new(),
            _window: Box::new(window),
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

    /// Configured maximum number of frames in flight.
    pub fn frames_in_flight(&self) -> usize {
        self.wanted_frames_in_flight
    }

    /// Sets the maximum number of frames in flight (`1` minimizes input-to-photon latency;
    /// `2` allows CPU recording of the next frame to overlap GPU execution of the current one).
    /// Applied lazily on the next frame.
    ///
    /// # Panics
    /// Panics if `count == 0`.
    pub fn set_frames_in_flight(&mut self, count: usize) {
        assert!(count > 0, "frames_in_flight must be at least 1.");
        self.wanted_frames_in_flight = count;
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
        // SAFETY: `self.device` is live and `VulkanCore` is `!Sync`, so no concurrent submit runs.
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

    /// Rebuilds frame slots and per-frame mapped arenas to match `wanted_frames_in_flight`.
    /// Waits for the device to go idle so no in-flight GPU work references the old resources.
    fn rebuild_frames(&mut self) -> Result<(), vk::Result> {
        if let Some(Prepared { slot, .. }) = self.next.take() {
            self.frames[slot].consume_acquire(&self.device)?;
        }
        self.wait_idle();
        let count = self.wanted_frames_in_flight;
        self.submissions.resize_idle(count);
        let completed_through = self.submissions.completed_through;
        self.textures
            .retire(&self.device, &mut self.allocator, completed_through);
        self.buffers
            .retire(&self.device, &mut self.allocator, completed_through);

        for mapped_arena in self.mapped_arenas.drain(..).flatten() {
            // SAFETY: `wait_idle` completed above, so no GPU work uses this arena.
            unsafe { mapped_arena.destroy(&self.device, &mut self.allocator) };
        }
        for mut frame in self.frames.drain(..) {
            // SAFETY: `wait_idle` completed above and any pending acquire semaphore was consumed.
            unsafe { frame.destroy(&self.device) };
        }

        self.frames = (0..count)
            .map(|idx| Frame::new(idx as u32, &self.device))
            .collect();
        self.mapped_arenas = (0..count)
            .map(|slot| {
                Some(MappedArena::new(
                    &self.device,
                    &mut self.allocator,
                    slot,
                    self.mapped_arena_capacity,
                ))
            })
            .collect();
        log::debug!("Frames in flight: {count}");
        Ok(())
    }

    /// Rebuilds the swapchain at the current window size, giving up any image held in `next`.
    /// Waits for the device to go idle, so nothing in flight still references the old images.
    /// Returns `false` if the surface currently reports a zero extent (e.g. minimized race).
    fn recreate_swapchain(&mut self) -> Result<bool, vk::Result> {
        // A resize or present-mode change can invalidate the image acquired after the
        // previous frame. Make sure to consume the acquisition semaphore's signal,
        // since we're skipping the render submission that would normally wait on it.
        if let Some(Prepared { slot, .. }) = self.next.take() {
            self.frames[slot].consume_acquire(&self.device)?;
        }
        if !self.swapchain.recreate(
            &self.device,
            &self.surface_loader,
            self.surface,
            self.window_extent,
        ) {
            self.swapchain_dirty = true;
            return Ok(false);
        }
        self.swapchain_dirty = false;
        log::debug!(
            "Recreated swapchain at {}x{}, {:?}",
            self.swapchain.extent.width,
            self.swapchain.extent.height,
            self.swapchain.present_mode
        );
        let format = self.swapchain.format.format;
        // SAFETY: `swapchain.recreate` waited for the device to go idle, so no GPU work uses
        // the old pipelines.
        unsafe {
            self.pipelines
                .set_format(&self.device, &self.bindless, format)
        };
        Ok(true)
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
            // SAFETY: Upload completed on the timeline semaphore before `take_ready`, `slot` is
            // freshly allocated (unused by in-flight draws), and descriptor updates run on the
            // render thread only.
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
        // A zero-sized swapchain is invalid; wait until the window is restored without
        // rendering or presenting any stale prepared image.
        if self.is_minimized() {
            return Ok(());
        }
        if self.frames.len() != self.wanted_frames_in_flight {
            self.rebuild_frames()?;
        }
        if self.swapchain_dirty && !self.recreate_swapchain()? {
            return Ok(());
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

        // If `draw` (or recording) panics before `frame.submit`, consume the pending acquire
        // semaphore signal so `VulkanCore::drop` does not destroy an in-use semaphore and
        // caught panics leave `render_fence` signaled on the next wait.
        struct AcquireGuard<'a> {
            device: &'a Device,
            frame: &'a Frame,
            armed: bool,
        }
        impl Drop for AcquireGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let _ = self.frame.consume_acquire(self.device);
                }
            }
        }
        let mut acquire_guard = AcquireGuard {
            device: &self.device,
            frame: &self.frames[slot],
            armed: true,
        };

        let t0 = Instant::now();
        // prepare_next waited for this slot's fence; its arena can now be replaced or reset.
        if let Some(mapped_arena) =
            self.mapped_arenas[slot].take_if(|a| a.capacity() < self.mapped_arena_capacity)
        {
            // SAFETY: `prepare_next` waited on `frames[slot]`'s fence, so no GPU work uses this arena.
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
        // SAFETY: `cmd` is recording on `self.device`, `img.view` is live in
        // `COLOR_ATTACHMENT_OPTIMAL`, and `attachments`/`rendering` stay alive across the call.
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
            bound_pipeline: None,
        });
        if mapped_arena.used() > self.mapped_arena_capacity {
            self.mapped_arena_capacity = mapped_arena
                .used()
                .checked_next_power_of_two()
                .expect("Mapped arena capacity overflow.");
            log::debug!(
                "Growing mapped arena capacity to {} KiB",
                self.mapped_arena_capacity / 1024
            );
        }
        mapped_arena.flush(&self.device);
        // SAFETY: `cmd` is inside the dynamic render pass started above.
        unsafe { self.device.raw.cmd_end_rendering(cmd) };
        img.transition(&self.device, cmd, ImageState::PRESENT);

        acquire_guard.armed = false;
        drop(acquire_guard);

        frame.submit(&self.device, img.render_done);
        self.submissions.record_submit(slot);
        let t_sub = Instant::now();
        match self.swapchain.present(self.device.queue, img) {
            Ok(suboptimal) => {
                if suboptimal {
                    self.swapchain_dirty = true;
                }
            }
            Err(err) => {
                // `render_done` was signaled by `frame.submit` and may not have been waited on.
                self.swapchain_dirty = true;
                return Err(err);
            }
        }
        let t_pres = Instant::now();
        let [t_wait, t_pwait, t_acq] = self.prepare_next()?;
        self.timings.record(
            t0,
            [
                t_sub - t0,
                t_pres - t_sub,
                t_wait - t_pres,
                t_pwait - t_wait,
                t_acq - t_pwait,
            ],
        );
        Ok(())
    }

    /// Processes texture uploads, waits for a reusable frame slot, aligns to display
    /// presentation (when `VK_KHR_present_wait` is active), and acquires a swapchain image.
    /// Stores the (slot, image) pair in `next`. Leaves `next` empty when minimized or the
    /// swapchain is out of date. Returns timestamps after the fence wait, present wait, and
    /// acquisition for frame timings.
    fn prepare_next(&mut self) -> Result<[Instant; 3], vk::Result> {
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
            return Ok([now, now, now]);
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

        if !self.swapchain_dirty && self.swapchain.wait_for_present(self.frames.len())? {
            self.swapchain_dirty = true;
            let now = Instant::now();
            return Ok([t_wait, now, now]);
        }
        let t_pwait = Instant::now();

        let acquired = self.swapchain.acquire(self.frames[slot].image_acq_sem)?;
        // If acquisition fails or reports suboptimal, rebuild before the next frame.
        match acquired {
            Some((image, suboptimal)) => {
                self.swapchain_dirty |= suboptimal;
                self.next = Some(Prepared { slot, image });
            }
            None => {
                self.swapchain_dirty = true;
                self.next = None;
            }
        }
        Ok([t_wait, t_pwait, Instant::now()])
    }
}

impl Drop for VulkanCore {
    fn drop(&mut self) {
        // `next` may contain an acquired swapchain image, so consume the
        // acquisition semaphore before waiting for idle and destroying it.
        if let Some(prepared) = self.next.take() {
            let _ = self.frames[prepared.slot].consume_acquire(&self.device);
        }
        // SAFETY: `self.device` is live and exclusively owned during drop.
        let _ = unsafe { self.device.raw.device_wait_idle() };

        // SAFETY: The GPU is now idle, and all resources below belong to `self.device` /
        // `self.allocator` and are destroyed in strict Vulkan dependency order.
        unsafe { self.textures.destroy(&self.device, &mut self.allocator) };
        // SAFETY: GPU is idle; buffers are freed before allocator and device.
        unsafe { self.buffers.destroy(&self.device, &mut self.allocator) };
        for mapped_arena in self.mapped_arenas.iter_mut().filter_map(Option::take) {
            // SAFETY: GPU is idle; arenas are freed before allocator and device.
            unsafe { mapped_arena.destroy(&self.device, &mut self.allocator) };
        }
        // SAFETY: GPU is idle; pipelines are destroyed before the bindless layout they reference.
        unsafe { self.pipelines.destroy(&self.device) };
        // SAFETY: GPU is idle and pipelines referencing the bindless layout are destroyed.
        unsafe { self.bindless.destroy(&self.device) };
        for frame in &mut self.frames {
            // SAFETY: GPU is idle and any pending acquire semaphore was consumed above.
            unsafe { frame.destroy(&self.device) };
        }
        // SAFETY: GPU is idle; swapchain is destroyed before device and surface.
        unsafe { self.swapchain.destroy(&self.device) };
        // SAFETY: Every `Allocation` has been freed above; `self.allocator` is dropped once
        // here before `self.device` is destroyed.
        unsafe { ManuallyDrop::drop(&mut self.allocator) };
        // SAFETY: All device-owned resources and the allocator have been destroyed.
        unsafe { self.device.destroy() };
        // SAFETY: Swapchain and device are destroyed; `_window` stays alive until after drop returns.
        unsafe { self.surface_loader.destroy_surface(self.surface, None) };
        // SAFETY: Device and surface are destroyed; `instance.entry` stays alive until field drop.
        unsafe { self.instance.destroy() };
    }
}

#[cfg(test)]
mod tests {
    use super::RenderSubmissions;

    #[test]
    fn retirement_with_single_frame_in_flight() {
        let mut submissions = RenderSubmissions::new(1);
        let slot = submissions.next_slot();
        assert_eq!(slot, 0);
        submissions.record_wait(slot);
        assert_eq!(submissions.completed_through, 0);

        submissions.record_submit(slot);
        assert_eq!(submissions.last_submitted, 1);
        assert_eq!(submissions.next_slot(), 0);
        submissions.record_wait(slot);
        assert_eq!(submissions.completed_through, 1);

        // Acquisition can fail after the wait. Retrying keeps the same slot and submission number.
        submissions.record_wait(slot);
        assert_eq!(submissions.next_slot(), 0);
        assert_eq!(submissions.last_submitted, 1);
        assert_eq!(submissions.completed_through, 1);

        submissions.record_submit(slot);
        submissions.record_wait(slot);
        assert_eq!(submissions.completed_through, 2);
    }

    #[test]
    fn retirement_follows_the_submission_on_the_waited_slot() {
        let mut submissions = RenderSubmissions::new(2);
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

    #[test]
    fn resizing_frame_slots_preserves_fifo_retirement() {
        let mut submissions = RenderSubmissions::new(1);
        for _ in 0..3 {
            let slot = submissions.next_slot();
            submissions.record_wait(slot);
            submissions.record_submit(slot);
        }
        assert_eq!(submissions.last_submitted, 3);
        assert_eq!(submissions.completed_through, 2);

        // Grow 1 -> 3 after device idle.
        submissions.resize_idle(3);
        assert_eq!(submissions.completed_through, 3);

        let mut slots = Vec::new();
        for _ in 0..3 {
            let slot = submissions.next_slot();
            submissions.record_wait(slot);
            submissions.record_submit(slot);
            slots.push(slot);
        }
        assert_eq!(slots.len(), 3);
        assert_ne!(slots[0], slots[1]);
        assert_ne!(slots[1], slots[2]);
        assert_ne!(slots[0], slots[2]);
        assert_eq!(submissions.last_submitted, 6);
        assert_eq!(submissions.completed_through, 3);

        // Next wrap waits on the oldest in-flight submission (4).
        let wrap = submissions.next_slot();
        assert_eq!(wrap, slots[0]);
        submissions.record_wait(wrap);
        assert_eq!(submissions.completed_through, 4);

        // Shrink 3 -> 1 after device idle.
        submissions.resize_idle(1);
        assert_eq!(submissions.completed_through, 6);
        assert_eq!(submissions.next_slot(), 0);
        submissions.record_wait(0);
        submissions.record_submit(0);
        assert_eq!(submissions.last_submitted, 7);
        submissions.record_wait(0);
        assert_eq!(submissions.completed_through, 7);
    }

    #[test]
    #[should_panic(expected = "frames_in_flight must be at least 1")]
    fn rejects_zero_frames_in_flight() {
        let _ = RenderSubmissions::new(0);
    }
}
