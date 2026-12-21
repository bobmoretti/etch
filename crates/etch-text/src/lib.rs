//! Text drawn with `etch-gpu`: single lines in one size, each character one glyph placed left
//! to right.
//!
//! Glyphs are rasterized at an exact pixel size into atlas pages. All font work happens on the
//! engine's texture fill thread, so no call here ever waits for it. A character seen for the
//! first time is requested from that thread, and a string draws once all of its characters
//! have arrived.
//!
//! The displayed size can change freely: [`Text::set_size`] takes effect at once by stretching
//! the glyphs already rasterized. [`Text::rebuild`] then rasterizes them at the new size in
//! the background, and every string switches to the sharp glyphs in the same frame. When to
//! call it is the caller's policy.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use etch_gpu::ash::vk;
use etch_gpu::{
    Blend, BufferHandle, GpuSlice, Pass, PipelineDesc, PipelineHandle, PixelFormat, TextureDesc,
    TextureHandle, VulkanCore, shader,
};

mod atlas;
mod fonts;
mod table;

use atlas::{Line, MAX_BOOST, Page};
use fonts::{Fonts, MISSING};
use table::{Glyph, Table};

/// Pages added to a generation since it was built, beyond which it is rebuilt to merge them.
const MERGE_PAGES: usize = 16;

/// Characters rasterized before any text asks for them.
const PRELOADED: std::ops::RangeInclusive<char> = ' '..='~';

/// Background padding around the text, in ems.
const PILL_PADDING: [f32; 2] = [0.4, 0.15];

/// Appearance of one string.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Style {
    /// Text color: sRGB with straight alpha.
    pub color: [u8; 4],
    /// Color of a rounded box drawn behind the text: sRGB with straight alpha.
    pub background: Option<[u8; 4]>,
}

/// `Instance` in `shaders/text.slang`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlyphInstance {
    /// Pen position on the baseline, in pixels.
    pen: [f32; 2],
    /// Index into the glyph table.
    glyph: u32,
    color: u32,
}

/// `Text` in `shaders/text.slang`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlyphConstants {
    instances: GpuSlice<GlyphInstance>,
    glyphs: GpuSlice<Glyph>,
    to_ndc: [f32; 2],
    scale: f32,
    padding: f32,
}

/// `Pill` in `shaders/pill.slang`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PillInstance {
    /// Left, top, right, bottom, in pixels.
    rect: [f32; 4],
    color: u32,
    radius: f32,
    padding: [f32; 2],
}

/// `Pills` in `shaders/pill.slang`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PillConstants {
    pills: GpuSlice<PillInstance>,
    to_ndc: [f32; 2],
    padding: [f32; 2],
}

/// A page requested from the fill thread.
struct Batch {
    texture: TextureHandle,
    /// Glyph placements, once the fill thread has reported them.
    page: Option<Page>,
}

/// Glyphs rasterized at one size.
struct Generation {
    id: u32,
    /// Font size the glyphs are rasterized at, in pixels per em.
    px: f32,
    /// Known once the first page arrives.
    line: Option<Line>,
    table: Table,
    /// GPU copy of the table's glyphs. Replaced whenever the table grows.
    buffer: Option<BufferHandle<Glyph>>,
    pages: Vec<TextureHandle>,
    /// Pages in flight, oldest first.
    batches: VecDeque<Batch>,
    /// Characters not yet sent to the fill thread.
    queued: Vec<char>,
    /// Every character asked for, whether usable yet or not.
    requested: HashSet<char>,
    /// Retries in a larger page for characters that overflowed theirs.
    boosts: HashMap<char, u8>,
    /// Set once every character of the initial build has arrived.
    built: bool,
    /// Pages added after the initial build.
    late_pages: usize,
}

impl Generation {
    fn new(id: u32, px: f32, chars: impl IntoIterator<Item = char>) -> Self {
        let mut generation = Self {
            id,
            px,
            line: None,
            table: Table::default(),
            buffer: None,
            pages: Vec::new(),
            batches: VecDeque::new(),
            queued: Vec::new(),
            requested: HashSet::new(),
            boosts: HashMap::new(),
            built: false,
            late_pages: 0,
        };
        // The missing-glyph box goes in the first page, so it is in the table before any
        // character that needs it.
        generation.want(MISSING);
        for ch in chars {
            generation.want(ch);
        }
        generation
    }

    fn want(&mut self, ch: char) {
        if self.requested.insert(ch) {
            self.queued.push(ch);
        }
    }

    /// Returns true when nothing asked for is still outstanding.
    fn complete(&self) -> bool {
        self.line.is_some() && self.queued.is_empty() && self.batches.is_empty()
    }

    fn accept(&mut self, page: Page) {
        if let Some(batch) = self.batches.iter_mut().find(|batch| batch.page.is_none()) {
            batch.page = Some(page);
        }
    }

    /// Requests pages for queued characters and takes finished pages into the glyph table.
    fn update(&mut self, core: &mut VulkanCore, fonts: &Arc<Mutex<Fonts>>, pages: &Sender<Page>) {
        let mut grown = false;
        // Pages are taken in the order requested, which puts the missing-glyph box in first.
        while let Some(batch) = self.batches.front()
            && batch.page.is_some()
            && let Some(slot) = core.texture(batch.texture).map(|texture| texture.slot)
        {
            let batch = self.batches.pop_front().unwrap();
            self.take(core, batch, slot);
            grown = true;
        }

        if !self.queued.is_empty() {
            let mut queued = std::mem::take(&mut self.queued);
            // Characters that overflowed a page go in pages of their own with larger cells.
            let boost_of = |ch: &char| self.boosts.get(ch).copied().unwrap_or(0);
            queued.sort_by_key(boost_of);
            for chars in queued.chunk_by(|a, b| boost_of(a) == boost_of(b)) {
                for request in atlas::plan(self.id, self.px, boost_of(&chars[0]), chars) {
                    let desc = TextureDesc {
                        name: &format!("text {} px page", self.px),
                        width: request.width,
                        height: request.height,
                        format: PixelFormat::R8,
                    };
                    let (fonts, pages) = (fonts.clone(), pages.clone());
                    let texture = core.create_texture(&desc, move |pixels| {
                        let mut fonts = fonts.lock().unwrap_or_else(|poison| poison.into_inner());
                        // The receiver is gone if the text was dropped meanwhile.
                        let _ = pages.send(fonts.rasterize(&request, pixels));
                    });
                    self.batches.push_back(Batch {
                        texture,
                        page: None,
                    });
                }
            }
        }

        if grown {
            if let Some(old) = self.buffer.take() {
                core.unload_buffer(old);
            }
            self.buffer = Some(core.create_buffer(self.table.glyphs(), "text glyphs"));
        }
        if self.complete() {
            self.built = true;
        }
    }

    /// Adds a finished page's glyphs to the table.
    fn take(&mut self, core: &mut VulkanCore, batch: Batch, slot: u32) {
        let page = batch.page.expect("Taken pages have reported their glyphs.");
        self.line.get_or_insert(page.line);
        let added = self.table.add(&page, slot);
        for ch in added.overflowed {
            if !self.retry(ch) {
                log::debug!("{ch:?} (U+{:04X}) is too large to rasterize", ch as u32);
                self.table.set_missing(ch);
            }
        }
        if !added.has_pixels {
            core.unload_texture(batch.texture);
            return;
        }
        self.pages.push(batch.texture);
        if self.built {
            self.late_pages += 1;
        }
    }

    /// Queues `ch` for a page with larger cells. Returns false once it has had its retries.
    fn retry(&mut self, ch: char) -> bool {
        let boost = self.boosts.entry(ch).or_insert(0);
        if *boost == MAX_BOOST {
            return false;
        }
        *boost += 1;
        self.queued.push(ch);
        true
    }

    /// Unloads the generation's pages and glyph table.
    fn release(self, core: &mut VulkanCore) {
        let in_flight = self.batches.iter().map(|batch| batch.texture);
        for texture in self.pages.iter().copied().chain(in_flight) {
            core.unload_texture(texture);
        }
        if let Some(buffer) = self.buffer {
            core.unload_buffer(buffer);
        }
    }
}

pub struct Text {
    glyph_pipeline: PipelineHandle<GlyphConstants>,
    pill_pipeline: PipelineHandle<PillConstants>,
    /// Shared with the closures running on the fill thread, the only place it is locked.
    fonts: Arc<Mutex<Fonts>>,
    page_sender: Sender<Page>,
    page_receiver: Receiver<Page>,
    /// Displayed font size, in pixels per em.
    size: f32,
    /// When true (default), anchors and baselines round to whole pixels for 1:1 texel crispness.
    /// Disable for smoothly moving labels (e.g. radar tracks) to avoid 1-pixel staircase jitter.
    pixel_snap: bool,
    /// Glyphs being drawn.
    current: Generation,
    /// Glyphs being rasterized to replace `current`.
    next: Option<Generation>,
    /// Replacements abandoned before they were finished.
    discarded: Vec<Generation>,
    generations: u32,
    /// This frame's strings.
    glyphs: Vec<GlyphInstance>,
    pills: Vec<PillInstance>,
}

impl Text {
    /// Creates a text renderer with `font` (the bytes of a TrueType or OpenType file) as its
    /// primary font, at `px` pixels per em. Characters the font lacks come from installed
    /// fonts.
    ///
    /// # Panics
    /// If `font` is not a font file.
    pub fn new(core: &mut VulkanCore, font: Vec<u8>, px: f32) -> Self {
        let fonts = Fonts::new(font).expect("The primary font is not a TrueType or OpenType font.");
        let glyph_pipeline = core.create_pipeline(&PipelineDesc {
            name: "text",
            spirv: shader!("text"),
            topology: vk::PrimitiveTopology::TRIANGLE_STRIP,
            blend: Blend::Premultiplied,
        });
        let pill_pipeline = core.create_pipeline(&PipelineDesc {
            name: "text pill",
            spirv: shader!("pill"),
            topology: vk::PrimitiveTopology::TRIANGLE_STRIP,
            blend: Blend::Premultiplied,
        });
        let (page_sender, page_receiver) = mpsc::channel();
        Self {
            glyph_pipeline,
            pill_pipeline,
            fonts: Arc::new(Mutex::new(fonts)),
            page_sender,
            page_receiver,
            size: px,
            pixel_snap: true,
            current: Generation::new(0, px, PRELOADED),
            next: None,
            discarded: Vec::new(),
            generations: 1,
            glyphs: Vec::new(),
            pills: Vec::new(),
        }
    }

    /// Displayed font size, in pixels per em.
    pub fn size(&self) -> f32 {
        self.size
    }

    /// Sets the displayed font size, in pixels per em. Text follows from the next string
    /// added, drawn with the glyphs already rasterized and scaled to fit, which softens it
    /// until [`Text::rebuild`] has replaced them.
    pub fn set_size(&mut self, px: f32) {
        self.size = px;
    }

    /// Controls whether subsequent strings snap anchors and baselines to whole pixels (`true` by
    /// default). Disable for smoothly moving labels so they glide at sub-pixel precision.
    pub fn set_pixel_snap(&mut self, snap: bool) {
        self.pixel_snap = snap;
    }

    /// Returns whether new strings snap to whole pixels.
    pub fn pixel_snap(&self) -> bool {
        self.pixel_snap
    }

    #[inline]
    fn snap(&self, v: f32) -> f32 {
        if self.pixel_snap { v.round() } else { v }
    }

    /// Returns true if glyphs are being drawn at the size they were rasterized for.
    pub fn is_sharp(&self) -> bool {
        self.current.px == self.size
    }

    /// Starts rasterizing every character seen so far at the displayed size. Drawing carries
    /// on with the current glyphs until all of the new ones are ready, then switches to them.
    /// Replaces a rebuild that has not finished.
    pub fn rebuild(&mut self) {
        if self.next.as_ref().is_some_and(|next| next.px == self.size) {
            return;
        }
        self.discarded.extend(self.next.take());
        if !self.is_sharp() {
            self.replace(self.size);
        }
    }

    /// Starts a replacement for the current generation at `px`.
    fn replace(&mut self, px: f32) {
        let mut chars: Vec<char> = self.current.requested.iter().copied().collect();
        // Similar characters share fonts and heights, so keep them together in the pages.
        chars.sort_unstable();
        self.next = Some(Generation::new(self.generations, px, chars));
        self.generations += 1;
    }

    /// Takes finished pages into use and requests pages for new characters. Call once per
    /// frame, before adding the frame's strings.
    pub fn update(&mut self, core: &mut VulkanCore) {
        // Strings of a frame that was never drawn, such as one skipped while minimized.
        self.pills.clear();
        self.glyphs.clear();
        for generation in self.discarded.drain(..) {
            generation.release(core);
        }
        for page in self.page_receiver.try_iter() {
            let next = self.next.iter_mut();
            // Pages of a discarded generation have nowhere to go.
            if let Some(generation) = std::iter::once(&mut self.current)
                .chain(next)
                .find(|generation| generation.id == page.generation)
            {
                generation.accept(page);
            }
        }
        self.current.update(core, &self.fonts, &self.page_sender);
        if let Some(next) = &mut self.next {
            next.update(core, &self.fonts, &self.page_sender);
        }
        if let Some(next) = self.next.take_if(|next| next.complete()) {
            log::debug!(
                "Text at {} px ready: {} glyphs in {} pages",
                next.px,
                next.table.glyphs().len(),
                next.pages.len()
            );
            std::mem::replace(&mut self.current, next).release(core);
        }
        // Characters arrive a few at a time, each batch in a page of its own. Once there are
        // many, we rebuild at the same size, which gathers them into full pages.
        if self.next.is_none() && self.current.late_pages > MERGE_PAGES {
            self.replace(self.current.px);
        }
    }

    /// Adds a string to this frame. `anchor` is the left end of the text and the middle of
    /// its line, in pixels from the top-left corner of the frame.
    ///
    /// Draws nothing while any of the string's characters is still being rasterized.
    pub fn add(&mut self, text: &str, anchor: [f32; 2], style: &Style) {
        let Some(line) = self.current.line else {
            return;
        };
        let mut ready = true;
        for ch in text.chars().filter(|ch| !ch.is_control()) {
            if self.current.table.entry(ch).is_none() {
                ready = false;
                self.current.want(ch);
            }
            // A replacement in progress has to cover this character too, or the string would
            // disappear when it takes over.
            if let Some(next) = &mut self.next {
                next.want(ch);
            }
        }
        if !ready {
            return;
        }

        let scale = self.size / self.current.px;
        let left = self.snap(anchor[0]);
        let baseline = self.snap(anchor[1] + (line.ascent - line.descent) * scale / 2.0);
        let color = u32::from_le_bytes(style.color);
        let mut pen = left;
        for ch in text.chars().filter(|ch| !ch.is_control()) {
            let Some(glyph) = self.current.table.entry(ch) else {
                continue;
            };
            if self.current.table.is_visible(glyph) {
                self.glyphs.push(GlyphInstance {
                    pen: [pen, baseline],
                    glyph,
                    color,
                });
            }
            pen += self.current.table.advance(glyph) * scale;
        }

        if let Some(background) = style.background {
            let [pad_x, pad_y] = PILL_PADDING.map(|ems| (ems * self.size).round());
            let top = baseline - line.ascent * scale - pad_y;
            let bottom = baseline + line.descent * scale + pad_y;
            self.pills.push(PillInstance {
                rect: [left - pad_x, top, pen + pad_x, bottom],
                color: u32::from_le_bytes(background),
                radius: (bottom - top) / 4.0,
                padding: [0.0; 2],
            });
        }
    }

    /// Adds a horizontally centered single-line string at `center`.
    pub fn add_centered(&mut self, text: &str, center: [f32; 2], style: &Style) {
        let Some(_) = self.current.line else {
            return;
        };
        let scale = self.size / self.current.px;
        let mut width = 0.0f32;
        for ch in text.chars().filter(|ch| !ch.is_control()) {
            let Some(glyph) = self.current.table.entry(ch) else {
                self.current.want(ch);
                if let Some(next) = &mut self.next {
                    next.want(ch);
                }
                return;
            };
            width += self.current.table.advance(glyph) * scale;
        }
        self.add(text, [center[0] - width * 0.5, center[1]], style);
    }

    /// Adds a multi-line block wrapped in one cohesive background pill.
    /// `anchor` is the left edge and vertical midpoint of the first line, in pixels.
    pub fn add_block(
        &mut self,
        lines: &[(&str, [u8; 4])],
        anchor: [f32; 2],
        background: Option<[u8; 4]>,
    ) {
        if lines.is_empty() {
            return;
        }
        let Some(line_metrics) = self.current.line else {
            return;
        };
        let mut ready = true;
        for (text, _) in lines {
            for ch in text.chars().filter(|ch| !ch.is_control()) {
                if self.current.table.entry(ch).is_none() {
                    ready = false;
                    self.current.want(ch);
                }
                if let Some(next) = &mut self.next {
                    next.want(ch);
                }
            }
        }
        if !ready {
            return;
        }

        let scale = self.size / self.current.px;
        let line_height = (line_metrics.ascent + line_metrics.descent) * scale;
        let line_step = (line_height * 1.18).round();
        let left = self.snap(anchor[0]);
        let first_baseline =
            self.snap(anchor[1] + (line_metrics.ascent - line_metrics.descent) * scale / 2.0);

        let mut max_right = left;
        for (i, (text, rgba)) in lines.iter().enumerate() {
            let baseline = first_baseline + i as f32 * line_step;
            let color = u32::from_le_bytes(*rgba);
            let mut pen = left;
            for ch in text.chars().filter(|ch| !ch.is_control()) {
                let Some(glyph) = self.current.table.entry(ch) else {
                    continue;
                };
                if self.current.table.is_visible(glyph) {
                    self.glyphs.push(GlyphInstance {
                        pen: [pen, baseline],
                        glyph,
                        color,
                    });
                }
                pen += self.current.table.advance(glyph) * scale;
            }
            max_right = max_right.max(pen);
        }

        if let Some(bg) = background {
            let [pad_x, pad_y] = PILL_PADDING.map(|ems| (ems * self.size).round());
            let top = first_baseline - line_metrics.ascent * scale - pad_y;
            let last_baseline = first_baseline + (lines.len() - 1) as f32 * line_step;
            let bottom = last_baseline + line_metrics.descent * scale + pad_y;
            let radius = ((line_height + 2.0 * pad_y) / 4.0).min((bottom - top) / 2.0);
            self.pills.push(PillInstance {
                rect: [left - pad_x, top, max_right + pad_x, bottom],
                color: u32::from_le_bytes(bg),
                radius,
                padding: [0.0; 2],
            });
        }
    }

    /// Adds a multi-line block aligned relative to `anchor` using normalized pill alignment:
    /// - `align_x`: `0.0` = pill left edge at `anchor[0]`, `0.5` = centered, `1.0` = pill right edge at `anchor[0]`.
    /// - `align_y`: `0.0` = pill top edge at `anchor[1]`, `0.5` = centered, `1.0` = pill bottom edge at `anchor[1]`.
    pub fn add_block_aligned(
        &mut self,
        lines: &[(&str, [u8; 4])],
        anchor: [f32; 2],
        align_x: f32,
        align_y: f32,
        background: Option<[u8; 4]>,
    ) {
        if lines.is_empty() {
            return;
        }
        let Some(line_metrics) = self.current.line else {
            return;
        };
        let scale = self.size / self.current.px;
        let mut ready = true;
        let mut widths = Vec::with_capacity(lines.len());
        for (text, _) in lines {
            let mut w = 0.0_f32;
            for ch in text.chars().filter(|ch| !ch.is_control()) {
                match self.current.table.entry(ch) {
                    Some(glyph) => w += self.current.table.advance(glyph) * scale,
                    None => {
                        ready = false;
                        self.current.want(ch);
                    }
                }
                if let Some(next) = &mut self.next {
                    next.want(ch);
                }
            }
            widths.push(w);
        }
        if !ready {
            return;
        }

        let block_w = widths.iter().copied().fold(0.0_f32, f32::max);
        let line_height = (line_metrics.ascent + line_metrics.descent) * scale;
        let line_step = (line_height * 1.18).round();
        let total_h = line_height + (lines.len() - 1) as f32 * line_step;
        let [pad_x, pad_y] = if background.is_some() {
            PILL_PADDING.map(|ems| (ems * self.size).round())
        } else {
            [0.0, 0.0]
        };

        let box_left = self.snap(anchor[0] + pad_x * (1.0 - 2.0 * align_x) - block_w * align_x);
        let text_top = self.snap(anchor[1] + pad_y * (1.0 - 2.0 * align_y) - total_h * align_y);
        let first_baseline = self.snap(text_top + line_metrics.ascent * scale);

        for (i, ((text, rgba), &w)) in lines.iter().zip(&widths).enumerate() {
            let baseline = first_baseline + i as f32 * line_step;
            let color = u32::from_le_bytes(*rgba);
            let mut pen = self.snap(box_left + (block_w - w) * align_x);
            for ch in text.chars().filter(|ch| !ch.is_control()) {
                let Some(glyph) = self.current.table.entry(ch) else {
                    continue;
                };
                if self.current.table.is_visible(glyph) {
                    self.glyphs.push(GlyphInstance {
                        pen: [pen, baseline],
                        glyph,
                        color,
                    });
                }
                pen += self.current.table.advance(glyph) * scale;
            }
        }

        if let Some(bg) = background {
            let top = first_baseline - line_metrics.ascent * scale - pad_y;
            let last_baseline = first_baseline + (lines.len() - 1) as f32 * line_step;
            let bottom = last_baseline + line_metrics.descent * scale + pad_y;
            let radius = ((line_height + 2.0 * pad_y) / 4.0).min((bottom - top) / 2.0);
            self.pills.push(PillInstance {
                rect: [box_left - pad_x, top, box_left + block_w + pad_x, bottom],
                color: u32::from_le_bytes(bg),
                radius,
                padding: [0.0; 2],
            });
        }
    }

    /// Draws the strings added this frame, backgrounds first, and forgets them.
    pub fn draw(&mut self, pass: &mut Pass) {
        let extent = pass.extent();
        let to_ndc = [2.0 / extent.width as f32, 2.0 / extent.height as f32];
        if !self.pills.is_empty()
            && let Some(pills) = pass.write_transient(&self.pills)
        {
            let constants = PillConstants {
                pills,
                to_ndc,
                padding: [0.0; 2],
            };
            pass.bind(self.pill_pipeline, &constants);
            pass.draw(4, self.pills.len() as u32);
        }
        let table = self.current.buffer.and_then(|buffer| pass.buffer(buffer));
        if !self.glyphs.is_empty()
            && let Some(glyphs) = table
            && let Some(instances) = pass.write_transient(&self.glyphs)
        {
            let constants = GlyphConstants {
                instances,
                glyphs,
                to_ndc,
                scale: self.size / self.current.px,
                padding: 0.0,
            };
            pass.bind(self.glyph_pipeline, &constants);
            pass.draw(4, self.glyphs.len() as u32);
        }
        self.pills.clear();
        self.glyphs.clear();
    }
}
