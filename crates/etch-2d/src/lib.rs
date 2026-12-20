//! 2D orthographic camera and anti-aliased GPU drawing primitives (SDF lines, SDF circles/rings,
//! and textured screen-space quads) built on `etch-gpu`.

pub mod camera;
pub mod circles;
pub mod lines;
pub mod quads;

pub use camera::{Camera, Rect, ScreenQuad};
pub use circles::{CircleInstance, Circles};
pub use lines::{FLAG_PULSE, FLAG_SCREEN_OFFSET, LineInstance, Lines};
pub use quads::{Quad, Quads};
