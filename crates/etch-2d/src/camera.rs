//! A 2D orthographic map camera. World space is meters, x east / y north; screen space is
//! physical pixels with the origin at the window's top-left and y down.

use glam::DVec2;

/// An axis-aligned world rectangle, in meters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub min: DVec2,
    pub max: DVec2,
}

impl Rect {
    pub fn new(min: DVec2, max: DVec2) -> Self {
        Self { min, max }
    }

    pub fn size(&self) -> DVec2 {
        self.max - self.min
    }

    pub fn center(&self) -> DVec2 {
        (self.min + self.max) * 0.5
    }
}

/// Viewport-clipped projection of a world rectangle: corners in NDC
/// (`[x0, y0, x1, y1]`, top-left then bottom-right) and the matching texture coordinates,
/// with (0, 0) at the rectangle's north-west corner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenQuad {
    pub ndc: [f32; 4],
    pub uv: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// World point under screen pixel (0, 0). Anchoring the top-left rather than the center
    /// means growing the window to the right or down leaves every existing pixel in place.
    origin: DVec2,
    /// Natural log of the scale in pixels per meter.
    log_zoom: f64,
    viewport: DVec2,
}

impl Camera {
    pub fn new(viewport: DVec2) -> Self {
        Self {
            origin: DVec2::ZERO,
            log_zoom: 0.0,
            viewport,
        }
    }

    pub fn viewport(&self) -> DVec2 {
        self.viewport
    }

    pub fn log_zoom(&self) -> f64 {
        self.log_zoom
    }

    /// Pixels per meter.
    pub fn scale(&self) -> f64 {
        self.log_zoom.exp()
    }

    pub fn world_to_screen(&self, world: DVec2) -> DVec2 {
        let s = self.scale();
        DVec2::new((world.x - self.origin.x) * s, (self.origin.y - world.y) * s)
    }

    pub fn screen_to_world(&self, screen: DVec2) -> DVec2 {
        let s = self.scale();
        DVec2::new(self.origin.x + screen.x / s, self.origin.y - screen.y / s)
    }

    /// The world point at the middle of the viewport.
    pub fn center(&self) -> DVec2 {
        self.screen_to_world(self.viewport * 0.5)
    }

    pub fn set_center(&mut self, center: DVec2) {
        self.place(center, self.viewport * 0.5);
    }

    /// Changes the zoom while keeping the world point under `screen` where it is.
    pub fn zoom_about(&mut self, screen: DVec2, log_zoom: f64) {
        let anchor = self.screen_to_world(screen);
        self.log_zoom = log_zoom;
        self.place(anchor, screen);
    }

    /// Moves the map content by `delta` pixels.
    pub fn pan_px(&mut self, delta: DVec2) {
        let s = self.scale();
        self.origin.x -= delta.x / s;
        self.origin.y += delta.y / s;
    }

    /// Resizes the viewport. `top_left_shift` is how far the window's top-left corner moved on
    /// screen, in pixels; compensating for it keeps the map fixed to the monitor when the left
    /// or top edge is dragged.
    pub fn set_viewport(&mut self, viewport: DVec2, top_left_shift: DVec2) {
        self.origin = self.screen_to_world(top_left_shift);
        self.viewport = viewport;
    }

    /// Returns the log zoom that fits `rect` within the viewport. Margin given
    /// in fraction of the viewport.
    pub fn fit_log_zoom(&self, rect: Rect, margin: f64) -> f64 {
        let fit = self.viewport * (1.0 - margin) / rect.size();
        fit.x.min(fit.y).ln()
    }

    pub fn fit(&mut self, rect: Rect, margin: f64) {
        self.log_zoom = self.fit_log_zoom(rect, margin);
        self.set_center(rect.center());
    }

    /// Projects `rect`, clipped to the viewport. `None` if none of it is visible.
    pub fn screen_quad(&self, rect: Rect) -> Option<ScreenQuad> {
        let top_left = self.world_to_screen(DVec2::new(rect.min.x, rect.max.y));
        let bottom_right = self.world_to_screen(DVec2::new(rect.max.x, rect.min.y));
        let lo = top_left.max(DVec2::ZERO);
        let hi = bottom_right.min(self.viewport);
        if lo.x >= hi.x || lo.y >= hi.y {
            return None;
        }
        let ndc = |p: DVec2| p / self.viewport * 2.0 - 1.0;
        let uv = |p: DVec2| (p - top_left) / (bottom_right - top_left);
        let (n0, n1, t0, t1) = (ndc(lo), ndc(hi), uv(lo), uv(hi));
        Some(ScreenQuad {
            ndc: [n0.x as f32, n0.y as f32, n1.x as f32, n1.y as f32],
            uv: [t0.x as f32, t0.y as f32, t1.x as f32, t1.y as f32],
        })
    }

    /// Positions `world` at screen pixel `screen` without changing the zoom.
    fn place(&mut self, world: DVec2, screen: DVec2) {
        let s = self.scale();
        self.origin = DVec2::new(world.x - screen.x / s, world.y + screen.y / s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KTO: Rect = Rect {
        min: DVec2::ZERO,
        max: DVec2::splat(1_024_000.0),
    };

    fn close(a: DVec2, b: DVec2, tol: f64) -> bool {
        (a - b).abs().max_element() <= tol
    }

    fn camera() -> Camera {
        let mut cam = Camera::new(DVec2::new(1600.0, 900.0));
        cam.fit(KTO, 0.0);
        cam
    }

    #[test]
    fn round_trip_at_any_zoom() {
        let mut cam = camera();
        let p = DVec2::new(712_345.678, 123_456.789);
        for lz in [-8.0, -4.0, 0.0, 2.6] {
            cam.zoom_about(DVec2::new(800.0, 450.0), lz);
            let back = cam.screen_to_world(cam.world_to_screen(p));
            assert!(close(back, p, 1e-6), "{lz}: {back}");
        }
    }

    #[test]
    fn world_y_points_up_the_screen() {
        let cam = camera();
        let south = cam.world_to_screen(DVec2::new(500_000.0, 100_000.0));
        let north = cam.world_to_screen(DVec2::new(500_000.0, 900_000.0));
        assert!(north.y < south.y);
    }

    #[test]
    fn zoom_keeps_anchor_fixed() {
        let mut cam = camera();
        let cursor = DVec2::new(1234.5, 87.25);
        let under = cam.screen_to_world(cursor);
        for lz in [-3.0, 0.5, 2.5, -6.0] {
            cam.zoom_about(cursor, lz);
            assert!(close(cam.screen_to_world(cursor), under, 1e-9), "{lz}");
        }
    }

    #[test]
    fn zoom_in_then_out_returns_exactly() {
        let mut cam = camera();
        let start = cam;
        let cursor = DVec2::new(300.0, 700.0);
        let step = 1.25f64.ln();
        for _ in 0..20 {
            cam.zoom_about(cursor, cam.log_zoom() + step);
        }
        for _ in 0..20 {
            cam.zoom_about(cursor, cam.log_zoom() - step);
        }
        assert!((cam.log_zoom() - start.log_zoom()).abs() < 1e-12);
        assert!(close(cam.center(), start.center(), 1e-6));
    }

    #[test]
    fn growing_right_or_down_keeps_pixels() {
        let mut cam = camera();
        let p = DVec2::new(400_000.0, 600_000.0);
        let before = cam.world_to_screen(p);
        cam.set_viewport(DVec2::new(1900.0, 1100.0), DVec2::ZERO);
        assert_eq!(cam.world_to_screen(p), before);
    }

    #[test]
    fn dragging_left_or_top_edge_keeps_map_on_monitor() {
        let mut cam = camera();
        let p = DVec2::new(400_000.0, 600_000.0);
        let window_pos = DVec2::new(100.0, 50.0);
        let on_monitor = window_pos + cam.world_to_screen(p);
        let new_pos = DVec2::new(40.0, 20.0);
        cam.set_viewport(DVec2::new(1660.0, 930.0), new_pos - window_pos);
        assert!(close(new_pos + cam.world_to_screen(p), on_monitor, 1e-6));
    }

    #[test]
    fn fit_centers_and_contains() {
        let cam = camera();
        assert!(close(cam.center(), KTO.center(), 1e-6));
        let tl = cam.world_to_screen(DVec2::new(0.0, KTO.max.y));
        let br = cam.world_to_screen(DVec2::new(KTO.max.x, 0.0));
        assert!(
            tl.y.abs() < 1e-6 && (br.y - 900.0).abs() < 1e-6,
            "{tl} {br}"
        );
        assert!(tl.x >= 0.0 && br.x <= 1600.0);
    }

    #[test]
    fn screen_quad_is_clipped() {
        let mut cam = camera();
        let near = |a: [f32; 4], b: [f32; 4]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6);
        let full = cam.screen_quad(KTO).unwrap();
        assert!(near(full.uv, [0.0, 0.0, 1.0, 1.0]), "{:?}", full.uv);
        let side = 900.0 / 1600.0;
        assert!(near(full.ndc, [-side, -1.0, side, 1.0]), "{:?}", full.ndc);

        cam.zoom_about(DVec2::new(800.0, 450.0), cam.log_zoom() + 6.0);
        let deep = cam.screen_quad(KTO).unwrap();
        assert!(near(deep.ndc, [-1.0, -1.0, 1.0, 1.0]), "{:?}", deep.ndc);
        let uv_center = DVec2::new(
            (deep.uv[0] + deep.uv[2]) as f64 * 0.5,
            (deep.uv[1] + deep.uv[3]) as f64 * 0.5,
        );
        assert!(close(uv_center, DVec2::splat(0.5), 1e-6), "{uv_center}");

        cam.set_center(DVec2::new(-1e6, 0.0));
        assert_eq!(cam.screen_quad(KTO), None);
    }
}
