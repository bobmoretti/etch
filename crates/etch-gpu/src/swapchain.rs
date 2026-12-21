use ash::{khr, vk};

use super::device::Device;
use super::image::{self, ImageState};

/// Display synchronization mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PresentMode {
    /// Synchronized with the display's refresh; never tears.
    #[default]
    Vsync,
    /// Synchronized, but a frame that misses its refresh is shown at once rather than waiting
    /// for the next one. Falls back to `Vsync` where the display doesn't support it.
    RelaxedVsync,
    /// Frames are shown as soon as they're drawn. May tear.
    Immediate,
}

/// The render submission waits on `image_acq_sem` at this stage.
/// Use this as the source stage for the first image barrier so the layout
/// transition waits until the image is available.
pub(super) const ACQUIRE_WAIT_STAGE: vk::PipelineStageFlags2 =
    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;

/// State of a newly acquired image when the frame will overwrite all contents.
/// Discards previous contents by treating the PRESENT layout as UNDEFINED.
pub(super) const ACQUIRED: ImageState = ImageState {
    layout: vk::ImageLayout::UNDEFINED,
    stage: ACQUIRE_WAIT_STAGE,
    access: vk::AccessFlags2::NONE,
};

/// Safety timeout for `vkWaitForPresentKHR` so occluded or minimized windows cannot wedge the
/// event loop indefinitely.
const PRESENT_WAIT_TIMEOUT_NS: u64 = 250_000_000;

pub(super) struct Swapchain {
    loader: khr::swapchain::Device,
    present_wait: Option<khr::present_wait::Device>,
    pub handle: vk::SwapchainKHR,
    pub images: Vec<vk::Image>,
    pub image_views: Vec<vk::ImageView>,
    pub format: vk::SurfaceFormatKHR,
    pub extent: vk::Extent2D,
    pub present_mode: vk::PresentModeKHR,
    /// Requested synchronization mode; applied when the swapchain is rebuilt.
    pub wanted_mode: PresentMode,
    render_done: Vec<vk::Semaphore>,
    /// Next strictly increasing non-zero `VkPresentIdKHR` for this swapchain.
    next_present_id: u64,
    /// Highest `presentId` accepted by `vkQueuePresentKHR` on this swapchain (0 = none).
    last_present_id: u64,
    /// Highest `presentId` already waited on via `vkWaitForPresentKHR`.
    last_waited_present_id: u64,
}

/// An acquired swapchain image and the presentation wait semaphore.
/// Tracks image state as rendering commands are recorded.
pub(super) struct SwapchainImage {
    pub index: u32,
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub extent: vk::Extent2D,
    pub render_done: vk::Semaphore,
    state: ImageState,
}

impl SwapchainImage {
    /// Records a barrier moving the image from its current state to `to`.
    pub fn transition(&mut self, device: &Device, cmd: vk::CommandBuffer, to: ImageState) {
        image::transition(
            device,
            cmd,
            self.image,
            vk::ImageAspectFlags::COLOR,
            self.state,
            to,
        );
        self.state = to;
    }
}

/// Inputs needed to create or rebuild a [`Swapchain`].
struct SwapchainCreateContext<'a> {
    device: &'a Device,
    surface_loader: &'a khr::surface::Instance,
    surface: vk::SurfaceKHR,
    desired_extent: vk::Extent2D,
    wanted_mode: PresentMode,
    old_swapchain: vk::SwapchainKHR,
}

impl Swapchain {
    pub fn new(
        instance: &ash::Instance,
        device: &Device,
        surface_loader: &khr::surface::Instance,
        surface: vk::SurfaceKHR,
        desired_extent: vk::Extent2D,
        wanted_mode: PresentMode,
    ) -> Self {
        let loader = khr::swapchain::Device::new(instance, &device.raw);
        let present_wait = device
            .present_wait_enabled
            .then(|| khr::present_wait::Device::new(instance, &device.raw));
        Self::create(
            loader,
            present_wait,
            &SwapchainCreateContext {
                device,
                surface_loader,
                surface,
                desired_extent,
                wanted_mode,
                old_swapchain: vk::SwapchainKHR::null(),
            },
        )
    }

    /// Waits for all submitted GPU work to complete, then creates a replacement swapchain.
    /// Passes the old swapchain to Vulkan during creation and destroys it afterward.
    /// Returns `false` without rebuilding if the surface currently reports a zero extent.
    pub fn recreate(
        &mut self,
        device: &Device,
        surface_loader: &khr::surface::Instance,
        surface: vk::SurfaceKHR,
        desired_extent: vk::Extent2D,
    ) -> bool {
        // SAFETY: `device` is a valid logical device and no other thread submits concurrently.
        unsafe { device.raw.device_wait_idle() }.expect("Failed to wait for device idle.");
        let Some(new) = Self::try_create(
            self.loader.clone(),
            self.present_wait.clone(),
            &SwapchainCreateContext {
                device,
                surface_loader,
                surface,
                desired_extent,
                wanted_mode: self.wanted_mode,
                old_swapchain: self.handle,
            },
        ) else {
            return false;
        };
        let mut old = std::mem::replace(self, new);
        // SAFETY: `device_wait_idle` completed above, so no GPU work still references `old`.
        unsafe { old.destroy(device) };
        true
    }

    /// Destroys the image views, semaphores, and the swapchain.
    ///
    /// # Safety
    /// The GPU must no longer be using any of the swapchain images or semaphores.
    pub unsafe fn destroy(&mut self, device: &Device) {
        for &view in &self.image_views {
            // SAFETY: Caller guarantees GPU is idle; `view` belongs to `device`.
            unsafe { device.raw.destroy_image_view(view, None) };
        }
        for &sem in &self.render_done {
            // SAFETY: Caller guarantees GPU is idle; `sem` belongs to `device`.
            unsafe { device.raw.destroy_semaphore(sem, None) };
        }
        if self.handle != vk::SwapchainKHR::null() {
            // SAFETY: Caller guarantees GPU is idle; `self.handle` was created by `self.loader`.
            unsafe { self.loader.destroy_swapchain(self.handle, None) };
        }
        self.render_done.clear();
        self.image_views.clear();
        self.images.clear();
        self.handle = vk::SwapchainKHR::null();
        self.next_present_id = 1;
        self.last_present_id = 0;
        self.last_waited_present_id = 0;
    }

    fn create(
        loader: khr::swapchain::Device,
        present_wait: Option<khr::present_wait::Device>,
        ctx: &SwapchainCreateContext<'_>,
    ) -> Self {
        if let Some(swapchain) = Self::try_create(loader.clone(), present_wait.clone(), ctx) {
            return swapchain;
        }
        // Surface is minimized (0x0) at startup: query format so pipelines can be created,
        // and leave the swapchain handle null until the first non-zero recreate.
        // SAFETY: `ctx.device.gpu` and `ctx.surface` belong to the same Vulkan instance.
        let formats = unsafe {
            ctx.surface_loader
                .get_physical_device_surface_formats(ctx.device.gpu, ctx.surface)
        }
        .expect("Failed to query surface formats.");
        let format = pick_surface_format(&formats);
        Swapchain {
            loader,
            present_wait,
            handle: vk::SwapchainKHR::null(),
            images: Vec::new(),
            image_views: Vec::new(),
            format,
            extent: vk::Extent2D {
                width: 0,
                height: 0,
            },
            present_mode: vk::PresentModeKHR::FIFO,
            wanted_mode: ctx.wanted_mode,
            render_done: Vec::new(),
            next_present_id: 1,
            last_present_id: 0,
            last_waited_present_id: 0,
        }
    }

    fn try_create(
        loader: khr::swapchain::Device,
        present_wait: Option<khr::present_wait::Device>,
        ctx: &SwapchainCreateContext<'_>,
    ) -> Option<Self> {
        let &SwapchainCreateContext {
            device,
            surface_loader,
            surface,
            desired_extent,
            wanted_mode,
            old_swapchain,
        } = ctx;
        let gpu = device.gpu;
        // SAFETY: `gpu` and `surface` belong to the same Vulkan instance.
        let caps = unsafe { surface_loader.get_physical_device_surface_capabilities(gpu, surface) }
            .expect("Failed to query surface capabilities.");
        // SAFETY: `gpu` and `surface` belong to the same Vulkan instance.
        let formats = unsafe { surface_loader.get_physical_device_surface_formats(gpu, surface) }
            .expect("Failed to query surface formats.");
        // SAFETY: `gpu` and `surface` belong to the same Vulkan instance.
        let modes =
            unsafe { surface_loader.get_physical_device_surface_present_modes(gpu, surface) }
                .expect("Failed to query surface present modes.");

        let format = pick_surface_format(&formats);

        // FIFO is the only mode every surface supports.
        let wanted: &[vk::PresentModeKHR] = match wanted_mode {
            PresentMode::RelaxedVsync => &[vk::PresentModeKHR::FIFO_RELAXED],
            PresentMode::Vsync => &[],
            PresentMode::Immediate => &[vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX],
        };
        let present_mode = wanted
            .iter()
            .copied()
            .find(|mode| modes.contains(mode))
            .unwrap_or(vk::PresentModeKHR::FIFO);

        // u32::MAX means the surface size is determined by the swapchain extent.
        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: desired_extent
                    .width
                    .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: desired_extent
                    .height
                    .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };
        if extent.width == 0 || extent.height == 0 {
            return None;
        }

        assert!(
            caps.supported_usage_flags
                .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT),
            "Surface does not support COLOR_ATTACHMENT usage."
        );
        let composite_alpha = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::INHERIT,
        ]
        .into_iter()
        .find(|&flag| caps.supported_composite_alpha.contains(flag))
        .expect("Surface advertises no supported composite alpha mode.");

        // Only use the minimum to minimize input latency
        let mut image_count = caps.min_image_count;
        if caps.max_image_count > 0 {
            image_count = image_count.min(caps.max_image_count);
        }

        let sci = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(image_count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(composite_alpha)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_swapchain);

        // SAFETY: Surface capabilities, format, extent (> 0), usage, and composite alpha were
        // verified above, and `old_swapchain` is either null or owned by `loader`.
        let handle =
            unsafe { loader.create_swapchain(&sci, None) }.expect("Failed to create swapchain.");
        // SAFETY: `handle` was just created on `device`.
        unsafe { device.set_name(handle, "swapchain") };

        // SAFETY: `handle` is a valid swapchain created by `loader`.
        let images = unsafe { loader.get_swapchain_images(handle) }
            .expect("Failed to get swapchain images.");

        let image_views = images
            .iter()
            .enumerate()
            .map(|(i, &image)| {
                // SAFETY: `image` belongs to the swapchain created on `device`.
                unsafe { device.set_name(image, &format!("swapchain image {i}")) };
                let ivci = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format.format)
                    .subresource_range(image::COLOR_RANGE);
                // SAFETY: `image` is a live swapchain image with format `format.format`.
                let view = unsafe { device.raw.create_image_view(&ivci, None) }
                    .expect("Failed to create swapchain image view.");
                // SAFETY: `view` was just created on `device`.
                unsafe { device.set_name(view, &format!("swapchain image view {i}")) };
                view
            })
            .collect();

        let render_done = (0..images.len())
            .map(|ii| {
                // SAFETY: `device` is a valid logical device.
                let sem = unsafe {
                    device
                        .raw
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                }
                .expect("Failed to create swapchain semaphore");
                // SAFETY: `sem` was just created on `device`.
                unsafe { device.set_name(sem, &format!("Swapchain semaphore {ii}")) };
                sem
            })
            .collect();

        Some(Swapchain {
            loader,
            present_wait,
            handle,
            images,
            image_views,
            format,
            extent,
            present_mode,
            wanted_mode,
            render_done,
            next_present_id: 1,
            last_present_id: 0,
            last_waited_present_id: 0,
        })
    }

    /// Acquires a swapchain image. Pass `signal` as a wait semaphore in the
    /// render submission so the GPU waits until the image is ready for use.
    /// Returns `Ok(None)` if the swapchain is missing or out of date; otherwise returns
    /// `(image, suboptimal)`.
    ///
    /// `signal` must be a valid binary semaphore from the swapchain's device.
    /// It must be unsignaled with no pending signal or wait operations.
    pub fn acquire(
        &self,
        signal: vk::Semaphore,
    ) -> Result<Option<(SwapchainImage, bool)>, vk::Result> {
        if self.handle == vk::SwapchainKHR::null() {
            return Ok(None);
        }
        // SAFETY: `self.handle` is a live swapchain and caller ensures `signal` is unsignaled
        // with no pending signal/wait operations.
        let result = unsafe {
            self.loader
                .acquire_next_image(self.handle, u64::MAX, signal, vk::Fence::null())
        };
        match result {
            Ok((index, suboptimal)) => Ok(Some((
                SwapchainImage {
                    index,
                    image: self.images[index as usize],
                    view: self.image_views[index as usize],
                    extent: self.extent,
                    render_done: self.render_done[index as usize],
                    state: ACQUIRED,
                },
                suboptimal,
            ))),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Whether `VK_KHR_present_wait` pacing should be used for the active swapchain mode.
    /// Enabled for VSync modes (`FIFO` / `FIFO_RELAXED`) so input sampling aligns to scanout
    /// without throttling uncapped `IMMEDIATE` / `MAILBOX` presentation.
    fn present_wait_active(&self) -> bool {
        self.present_wait.is_some()
            && self.handle != vk::SwapchainKHR::null()
            && matches!(
                self.present_mode,
                vk::PresentModeKHR::FIFO | vk::PresentModeKHR::FIFO_RELAXED
            )
    }

    /// Returns `Ok(true)` when the swapchain should be recreated before the next frame.
    pub fn present(&mut self, queue: vk::Queue, img: SwapchainImage) -> Result<bool, vk::Result> {
        debug_assert_eq!(
            img.state.layout,
            vk::ImageLayout::PRESENT_SRC_KHR,
            "swapchain image presented without transitioning to ImageState::PRESENT"
        );
        let swapchains = [self.handle];
        let indices = [img.index];
        let waits = [img.render_done];
        let assigned_id = self.present_wait_active().then_some(self.next_present_id);
        let present_ids = [assigned_id.unwrap_or(0)];
        let mut present_id_info = vk::PresentIdKHR::default().present_ids(&present_ids);
        let mut present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchains)
            .image_indices(&indices);
        if assigned_id.is_some() {
            present_info = present_info.push_next(&mut present_id_info);
        }
        // SAFETY: `img` was acquired from `self.handle`, transitioned to `PRESENT_SRC_KHR`,
        // its `render_done` semaphore has a pending signal from the render submission, and
        // `present_id_info`/`present_ids` stay alive across the call when chained.
        match unsafe { self.loader.queue_present(queue, &present_info) } {
            Ok(suboptimal) => {
                if let Some(id) = assigned_id {
                    self.last_present_id = id;
                    self.next_present_id += 1;
                }
                Ok(suboptimal)
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(true),
            Err(e) => Err(e),
        }
    }

    /// Waits for presentation to reach `last_present_id - (frames_in_flight - 1)` when
    /// `VK_KHR_present_wait` is active, keeping queued presentation depth bounded by
    /// `frames_in_flight` and aligning input sampling to vblank.
    ///
    /// Returns `Ok(true)` if the swapchain became suboptimal or out of date.
    pub fn wait_for_present(&mut self, frames_in_flight: usize) -> Result<bool, vk::Result> {
        if !self.present_wait_active() {
            return Ok(false);
        }
        let Some(target_id) = present_wait_target(self.last_present_id, frames_in_flight) else {
            return Ok(false);
        };
        if target_id <= self.last_waited_present_id {
            return Ok(false);
        }
        let Some(present_wait) = &self.present_wait else {
            return Ok(false);
        };
        // SAFETY: `self.handle` is a live swapchain created on the same device as `present_wait`,
        // and `target_id` is a non-zero `presentId` previously accepted by `queue_present` on it.
        match unsafe {
            present_wait.wait_for_present(self.handle, target_id, PRESENT_WAIT_TIMEOUT_NS)
        } {
            Ok(()) => {
                self.last_waited_present_id = target_id;
                Ok(false)
            }
            Err(vk::Result::SUBOPTIMAL_KHR) => {
                self.last_waited_present_id = target_id;
                Ok(true)
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(true),
            Err(vk::Result::TIMEOUT) => {
                log::debug!(
                    "vkWaitForPresentKHR timed out after {} ms (id {target_id})",
                    PRESENT_WAIT_TIMEOUT_NS / 1_000_000
                );
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }
}

/// Computes the `presentId` to wait on after `last_present_id` was accepted, bounding presentation
/// queue depth to `frames_in_flight` (`1` waits on the frame just presented; `2` waits on the
/// previous one). Returns `None` until enough frames have been presented.
fn present_wait_target(last_present_id: u64, frames_in_flight: usize) -> Option<u64> {
    let lag = (frames_in_flight.max(1) - 1) as u64;
    let target = last_present_id.saturating_sub(lag);
    (target > 0).then_some(target)
}

fn pick_surface_format(formats: &[vk::SurfaceFormatKHR]) -> vk::SurfaceFormatKHR {
    // Prefer BGRA8 sRGB; otherwise take the first format listed by the surface.
    formats
        .iter()
        .copied()
        .find(|f| {
            f.format == vk::Format::B8G8R8A8_SRGB
                && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        })
        .unwrap_or(formats[0])
}

#[cfg(test)]
mod tests {
    use super::present_wait_target;

    #[test]
    fn present_wait_target_tracks_frames_in_flight() {
        assert_eq!(present_wait_target(0, 1), None);
        assert_eq!(present_wait_target(1, 1), Some(1));
        assert_eq!(present_wait_target(5, 1), Some(5));

        assert_eq!(present_wait_target(0, 2), None);
        assert_eq!(present_wait_target(1, 2), None);
        assert_eq!(present_wait_target(2, 2), Some(1));
        assert_eq!(present_wait_target(5, 2), Some(4));

        assert_eq!(present_wait_target(2, 3), None);
        assert_eq!(present_wait_target(3, 3), Some(1));
    }
}
