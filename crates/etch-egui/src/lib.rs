//! Vulkan dynamic-rendering `egui` integration for `etch-gpu`, plus traditional desktop menu
//! bar and full-row menu helpers.

pub use egui;

pub mod menu;
mod renderer;

pub use renderer::{GuiFrame, GuiRenderer};
