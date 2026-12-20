use ash::vk;
use gpu_allocator::vulkan::{Allocation, Allocator};

use super::device::Device;

mod ktx;
mod manager;

pub(super) use manager::Textures;

/// A sampled image resident on the GPU, in `READ_ONLY_OPTIMAL` layout.
pub struct Texture {
    /// Index into the bindless texture array.
    pub slot: u32,
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub extent: vk::Extent2D,
    pub mip_levels: u32,
    allocation: Allocation,
}

impl Texture {
    /// # Safety
    /// The GPU must no longer be using the texture, and `device`/`allocator` must own it.
    unsafe fn destroy(self, device: &Device, allocator: &mut Allocator) {
        // SAFETY: Caller guarantees the GPU is no longer using `self.view` or `self.image`
        // and `device` owns them; view is destroyed before image and memory.
        unsafe { device.raw.destroy_image_view(self.view, None) };
        // SAFETY: Same as above.
        unsafe { device.raw.destroy_image(self.image, None) };
        allocator
            .free(self.allocation)
            .expect("Failed to free texture memory.");
    }
}

/// Pixel layout of a texture created with `VulkanCore::create_texture`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    /// One byte per pixel, sampled as 0 to 1 in the red channel.
    R8,
    /// Four bytes per pixel in R, G, B, A order with sRGB-encoded color (hardware sRGB decode).
    Rgba8Srgb,
    /// Four bytes per pixel in R, G, B, A order sampled verbatim without hardware sRGB decode.
    Rgba8Unorm,
}

impl PixelFormat {
    fn vk(self) -> vk::Format {
        match self {
            PixelFormat::R8 => vk::Format::R8_UNORM,
            PixelFormat::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
            PixelFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        }
    }

    fn bytes_per_pixel(self) -> u64 {
        match self {
            PixelFormat::R8 => 1,
            PixelFormat::Rgba8Srgb | PixelFormat::Rgba8Unorm => 4,
        }
    }
}

/// Size and format of a texture created with `VulkanCore::create_texture`.
#[derive(Clone, Copy, Debug)]
pub struct TextureDesc<'a> {
    /// For debug names and log messages.
    pub name: &'a str,
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
}

/// Pass this handle to `VulkanCore::texture` to check if the texture is ready.
/// Unloading the texture invalidates the handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureHandle {
    core_id: u64,
    index: u32,
    generation: u32,
}

#[derive(Debug, thiserror::Error)]
pub enum TextureError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("not a KTX2 file ({0:?})")]
    Parse(::ktx2::ParseError),
    #[error("invalid image: {0}")]
    Image(String),
    #[error("unsupported texture: {0}")]
    Unsupported(String),
    #[error("corrupt texture: {0}")]
    Corrupt(String),
    #[error("the fill closure panicked")]
    FillPanicked,
    #[error("texture worker panicked")]
    WorkerPanicked,
}
