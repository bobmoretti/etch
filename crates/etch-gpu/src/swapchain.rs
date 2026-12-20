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

pub(super) struct Swapchain {
    loader: khr::swapchain::Device,
    pub handle: vk::SwapchainKHR,
    pub images: Vec<vk::Image>,
    pub image_views: Vec<vk::ImageView>,
    pub format: vk::SurfaceFormatKHR,
    pub extent: vk::Extent2D,
    pub present_mode: vk::PresentModeKHR,
    /// Requested synchronization mode; applied when the swapchain is rebuilt.
    pub wanted_mode: PresentMode,
    render_done: Vec<vk::Semaphore>,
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
        Self::create(
            loader,
            device,
            surface_loader,
            surface,
            desired_extent,
            wanted_mode,
            vk::SwapchainKHR::null(),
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
            device,
            surface_loader,
            surface,
            desired_extent,
            self.wanted_mode,
            self.handle,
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
    }

    fn create(
        loader: khr::swapchain::Device,
        device: &Device,
        surface_loader: &khr::surface::Instance,
        surface: vk::SurfaceKHR,
        desired_extent: vk::Extent2D,
        wanted_mode: PresentMode,
        old_swapchain: vk::SwapchainKHR,
    ) -> Self {
        if let Some(swapchain) = Self::try_create(
            loader.clone(),
            device,
            surface_loader,
            surface,
            desired_extent,
            wanted_mode,
            old_swapchain,
        ) {
            return swapchain;
        }
        // Surface is minimized (0x0) at startup: query format so pipelines can be created,
        // and leave the swapchain handle null until the first non-zero recreate.
        // SAFETY: `device.gpu` and `surface` belong to the same Vulkan instance.
        let formats =
            unsafe { surface_loader.get_physical_device_surface_formats(device.gpu, surface) }
                .expect("Failed to query surface formats.");
        let format = pick_surface_format(&formats);
        Swapchain {
            loader,
            handle: vk::SwapchainKHR::null(),
            images: Vec::new(),
            image_views: Vec::new(),
            format,
            extent: vk::Extent2D {
                width: 0,
                height: 0,
            },
            present_mode: vk::PresentModeKHR::FIFO,
            wanted_mode,
            render_done: Vec::new(),
        }
    }

    fn try_create(
        loader: khr::swapchain::Device,
        device: &Device,
        surface_loader: &khr::surface::Instance,
        surface: vk::SurfaceKHR,
        desired_extent: vk::Extent2D,
        wanted_mode: PresentMode,
        old_swapchain: vk::SwapchainKHR,
    ) -> Option<Self> {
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
            handle,
            images,
            image_views,
            format,
            extent,
            present_mode,
            wanted_mode,
            render_done,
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

    /// Returns `Ok(true)` when the swapchain should be recreated before the next frame.
    pub fn present(&self, queue: vk::Queue, img: SwapchainImage) -> Result<bool, vk::Result> {
        debug_assert_eq!(
            img.state.layout,
            vk::ImageLayout::PRESENT_SRC_KHR,
            "swapchain image presented without transitioning to ImageState::PRESENT"
        );
        let swapchains = [self.handle];
        let indices = [img.index];
        let waits = [img.render_done];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchains)
            .image_indices(&indices);
        // SAFETY: `img` was acquired from `self.handle`, transitioned to `PRESENT_SRC_KHR`,
        // and its `render_done` semaphore has a pending signal from the render submission.
        match unsafe { self.loader.queue_present(queue, &present_info) } {
            Ok(suboptimal) => Ok(suboptimal),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(true),
            Err(e) => Err(e),
        }
    }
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
