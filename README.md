# etch

[![CI](https://github.com/bobmoretti/etch/actions/workflows/ci.yml/badge.svg)](https://github.com/bobmoretti/etch/actions/workflows/ci.yml)

A minimal, bindless Vulkan 1.3 + Slang 2D graphics engine and UI toolkit in Rust.

## Crates

- **`etch-gpu`**: Bindless Vulkan 1.3 core (`VulkanCore`, `Pass`, `Device`, dynamic rendering, transient per-frame GPU ring buffers, `GpuSlice<T>` via Buffer Device Address, background PNG/JPEG mipmap & KTX2 BC7 texture loading, `shader!` macro, and shared `etch_gpu.slang` header).
- **`etch-gpu-build`**: `build.rs` helper invoking `slangc` (from the Vulkan SDK or `PATH`) to compile `.slang` shaders to SPIR-V 1.5 with automatic `import etch_gpu;` resolution.
- **`etch-text`**: Dynamic multi-page GPU glyph atlas (`etagere` + `swash` + `fontique` fallback fonts) with single-line, centered, and multi-line aligned pill-backed text blocks.
- **`etch-2d`**: 2D orthographic `Camera` / `Rect` / `ScreenQuad` plus anti-aliased GPU primitives (`Lines` SDF segments with contrast borders and pulse animation, `Circles` SDF rings/discs, and textured screen-space `Quads`).
- **`etch-egui`**: Vulkan dynamic-rendering `egui` backend (`GuiRenderer`, `GuiFrame`) and traditional desktop-style menu bar & full-row menu helpers (`etch_egui::menu`).

## Requirements

- Rust (Edition 2024)
- Vulkan SDK (`slangc` on `PATH` or via `VULKAN_SDK`)

## License

Licensed under the [Mozilla Public License 2.0](LICENSE) (`MPL-2.0`).
