//! Draws `egui` clipped triangle meshes directly through `etch-gpu` (bindless textures +
//! Buffer Device Address), with zero secondary Vulkan allocators or `device_wait_idle` stalls.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use etch_gpu::ash::vk;
use etch_gpu::{
    Blend, GpuSlice, Pass, PixelFormat, PipelineDesc, PipelineHandle, TextureDesc, TextureHandle,
    VulkanCore, shader,
};

/// One frame of `egui` output, ready to draw.
pub struct GuiFrame {
    pub primitives: Vec<egui::ClippedPrimitive>,
    pub textures: egui::TexturesDelta,
    pub pixels_per_point: f32,
}

/// `EguiVertex` in `shaders/egui.slang` (padded to 24 bytes for std430 `float2` stride).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EguiVertex {
    pos: [f32; 2],
    uv: [f32; 2],
    color: u32,
    _pad: u32,
}

/// `EguiDraw` in `shaders/egui.slang`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PushConstants {
    vertices: GpuSlice<EguiVertex>,
    indices: GpuSlice<u32>,
    screen_size: [f32; 2],
    texture_slot: u32,
    srgb_output: u32,
}

struct ManagedTexture {
    handle: TextureHandle,
    width: u32,
    height: u32,
    /// Premultiplied sRGB RGBA8 CPU shadow buffer so partial `ImageDelta` patches can be applied
    /// without stalling the GPU.
    pixels: Vec<u8>,
}

/// Renders `egui` frames using `etch-gpu`'s shared bindless pipeline and texture manager.
pub struct GuiRenderer {
    pipeline: PipelineHandle<PushConstants>,
    textures: HashMap<egui::TextureId, ManagedTexture>,
    vertex_scratch: Vec<EguiVertex>,
}

impl GuiRenderer {
    pub fn new(core: &mut VulkanCore) -> Self {
        let pipeline = core.create_pipeline(&PipelineDesc {
            name: "egui",
            spirv: shader!("egui"),
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            blend: Blend::Premultiplied,
        });
        Self {
            pipeline,
            textures: HashMap::new(),
            vertex_scratch: Vec::new(),
        }
    }

    /// Applies `egui` texture uploads, partial sub-rect patches, and frees, emptying `delta`.
    /// Call for every `egui` frame (including skipped renders) before recording draw calls.
    pub fn update_textures(&mut self, core: &mut VulkanCore, delta: &mut egui::TexturesDelta) {
        for (id, deltas) in delta.set.drain() {
            for image_delta in &deltas {
                self.apply_texture_delta(core, id, image_delta);
            }
        }
        for id in delta.free.drain() {
            if let Some(old) = self.textures.remove(&id) {
                core.unload_texture(old.handle);
            }
        }
    }

    /// Records `egui` draw calls into `pass` and restores the full-viewport scissor on exit.
    pub fn draw(&mut self, pass: &mut Pass, frame: &GuiFrame) {
        let extent = pass.extent();
        if extent.width == 0 || extent.height == 0 || frame.pixels_per_point <= 0.0 {
            return;
        }
        let ppp = frame.pixels_per_point;
        let screen_size = [extent.width as f32 / ppp, extent.height as f32 / ppp];
        let srgb_output = u32::from(is_srgb(pass.format()));

        for clipped in &frame.primitives {
            let egui::epaint::Primitive::Mesh(mesh) = &clipped.primitive else {
                continue;
            };
            if mesh.vertices.is_empty() || mesh.indices.is_empty() {
                continue;
            }
            let max_index = mesh.indices.iter().copied().max().unwrap_or(0) as usize;
            debug_assert!(
                max_index < mesh.vertices.len(),
                "egui mesh index {max_index} out of bounds for {} vertices",
                mesh.vertices.len()
            );
            if max_index >= mesh.vertices.len() {
                continue;
            }
            let Some(scissor) = clip_rect_to_scissor(clipped.clip_rect, ppp, extent) else {
                continue;
            };
            let Some(slot) = self
                .textures
                .get(&mesh.texture_id)
                .and_then(|tex| pass.texture(tex.handle))
                .map(|tex| tex.slot)
            else {
                continue;
            };

            self.vertex_scratch.clear();
            self.vertex_scratch
                .extend(mesh.vertices.iter().map(|v| EguiVertex {
                    pos: [v.pos.x, v.pos.y],
                    uv: [v.uv.x, v.uv.y],
                    color: u32::from_le_bytes(v.color.to_array()),
                    _pad: 0,
                }));

            let Some(vertices) = pass.write_transient(&self.vertex_scratch) else {
                continue;
            };
            let Some(indices) = pass.write_transient(&mesh.indices) else {
                continue;
            };

            let constants = PushConstants {
                vertices,
                indices,
                screen_size,
                texture_slot: slot,
                srgb_output,
            };
            pass.set_scissor(scissor);
            pass.bind(self.pipeline, &constants);
            pass.draw(mesh.indices.len() as u32, 1);
        }

        pass.reset_scissor();
    }

    fn apply_texture_delta(
        &mut self,
        core: &mut VulkanCore,
        id: egui::TextureId,
        delta: &egui::epaint::ImageDelta,
    ) {
        let egui::ImageData::Color(image) = &delta.image;
        let patch_w = image.width() as u32;
        let patch_h = image.height() as u32;
        if patch_w == 0 || patch_h == 0 {
            return;
        }
        let patch_bytes: Vec<u8> = image
            .pixels()
            .iter()
            .flat_map(|c| c.to_array())
            .collect();

        if let Some([x0, y0]) = delta.pos {
            let Some(existing) = self.textures.get_mut(&id) else {
                return;
            };
            patch_rgba_subrect(
                RgbaImageMut {
                    pixels: &mut existing.pixels,
                    width: existing.width,
                    height: existing.height,
                },
                RgbaPatch {
                    origin: [x0 as u32, y0 as u32],
                    pixels: &patch_bytes,
                    width: patch_w,
                    height: patch_h,
                },
            );
            let name = format!("egui texture {id:?}");
            let desc = TextureDesc {
                name: &name,
                width: existing.width,
                height: existing.height,
                format: PixelFormat::Rgba8Unorm,
            };
            let next_handle = core.create_texture_immediate(&desc, &existing.pixels);
            let old_handle = std::mem::replace(&mut existing.handle, next_handle);
            core.unload_texture(old_handle);
            return;
        }

        let name = format!("egui texture {id:?}");
        let desc = TextureDesc {
            name: &name,
            width: patch_w,
            height: patch_h,
            format: PixelFormat::Rgba8Unorm,
        };
        let handle = core.create_texture_immediate(&desc, &patch_bytes);
        if let Some(old) = self.textures.insert(
            id,
            ManagedTexture {
                handle,
                width: patch_w,
                height: patch_h,
                pixels: patch_bytes,
            },
        ) {
            core.unload_texture(old.handle);
        }
    }
}

struct RgbaImageMut<'a> {
    pixels: &'a mut [u8],
    width: u32,
    height: u32,
}

struct RgbaPatch<'a> {
    origin: [u32; 2],
    pixels: &'a [u8],
    width: u32,
    height: u32,
}

fn patch_rgba_subrect(dst: RgbaImageMut<'_>, patch: RgbaPatch<'_>) {
    let [x0, y0] = patch.origin;
    let copy_w = patch.width.min(dst.width.saturating_sub(x0)) as usize;
    let copy_h = patch.height.min(dst.height.saturating_sub(y0)) as usize;
    if copy_w == 0 || copy_h == 0 {
        return;
    }
    let dst_stride = dst.width as usize * 4;
    let src_stride = patch.width as usize * 4;
    let row_bytes = copy_w * 4;
    for row in 0..copy_h {
        let dst_off = (y0 as usize + row) * dst_stride + x0 as usize * 4;
        let src_off = row * src_stride;
        dst.pixels[dst_off..dst_off + row_bytes]
            .copy_from_slice(&patch.pixels[src_off..src_off + row_bytes]);
    }
}

fn clip_rect_to_scissor(rect: egui::Rect, ppp: f32, extent: vk::Extent2D) -> Option<vk::Rect2D> {
    let max_w = extent.width as f32;
    let max_h = extent.height as f32;
    let min_x = (rect.min.x * ppp).round().clamp(0.0, max_w) as i32;
    let min_y = (rect.min.y * ppp).round().clamp(0.0, max_h) as i32;
    let max_x = (rect.max.x * ppp).round().clamp(0.0, max_w) as i32;
    let max_y = (rect.max.y * ppp).round().clamp(0.0, max_h) as i32;
    if max_x <= min_x || max_y <= min_y {
        return None;
    }
    Some(vk::Rect2D {
        offset: vk::Offset2D { x: min_x, y: min_y },
        extent: vk::Extent2D {
            width: (max_x - min_x) as u32,
            height: (max_y - min_y) as u32,
        },
    })
}

fn is_srgb(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::A8B8G8R8_SRGB_PACK32
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_and_push_constant_sizes_match_slang_layout() {
        assert_eq!(std::mem::size_of::<EguiVertex>(), 24);
        assert_eq!(std::mem::size_of::<PushConstants>(), 48);
    }

    #[test]
    fn patches_rgba_subrect_in_place() {
        let mut dst = vec![0u8; 4 * 4 * 4];
        let src = [
            1, 2, 3, 4, 5, 6, 7, 8, // row 0
            9, 10, 11, 12, 13, 14, 15, 16, // row 1
        ];
        patch_rgba_subrect(
            RgbaImageMut {
                pixels: &mut dst,
                width: 4,
                height: 4,
            },
            RgbaPatch {
                origin: [1, 2],
                pixels: &src,
                width: 2,
                height: 2,
            },
        );
        // Pixel (1, 2) -> offset ((2 * 4) + 1) * 4 = 36.
        assert_eq!(&dst[36..44], &[1, 2, 3, 4, 5, 6, 7, 8]);
        // Pixel (1, 3) -> offset ((3 * 4) + 1) * 4 = 52.
        assert_eq!(&dst[52..60], &[9, 10, 11, 12, 13, 14, 15, 16]);
        // Untouched corner stays zero.
        assert_eq!(&dst[0..4], &[0, 0, 0, 0]);
    }

    #[test]
    fn clip_rect_clamps_and_rejects_empty_scissors() {
        let extent = vk::Extent2D {
            width: 800,
            height: 600,
        };
        let r = egui::Rect::from_min_max(egui::pos2(-10.0, 20.0), egui::pos2(500.0, 400.0));
        let sc = clip_rect_to_scissor(r, 2.0, extent).unwrap();
        assert_eq!(sc.offset, vk::Offset2D { x: 0, y: 40 });
        assert_eq!(
            sc.extent,
            vk::Extent2D {
                width: 800,
                height: 560,
            }
        );

        let empty = egui::Rect::from_min_max(egui::pos2(900.0, 0.0), egui::pos2(950.0, 50.0));
        assert!(clip_rect_to_scissor(empty, 1.0, extent).is_none());
    }
}
