//! Atlas page requests, their results, and placement of glyphs within a page.

use etagere::{AtlasAllocator, size2};

/// Largest page width and height, in pixels.
const MAX_SIDE: u32 = 2048;

/// Times a character that did not fit its page is retried in a page with larger cells.
pub(crate) const MAX_BOOST: u8 = 2;

/// Characters to rasterize into one page at one size.
#[derive(Clone, Debug)]
pub(crate) struct Request {
    pub generation: u32,
    /// Font size in pixels per em.
    pub px: f32,
    pub chars: Vec<char>,
    pub width: u32,
    pub height: u32,
}

/// Vertical extent of a line of text in the primary font, in whole pixels from the baseline.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Line {
    pub ascent: f32,
    pub descent: f32,
}

/// Location and metrics of a rasterized glyph.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Placed {
    /// Top-left corner in the page. A glyph without pixels, such as a space, has no size.
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
    /// Offset from the pen position on the baseline to the top-left corner, with y down.
    pub left: i16,
    pub top: i16,
    /// Pen movement to the next character.
    pub advance: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Outcome {
    Placed(Placed),
    /// No font has a glyph for the character.
    Absent,
    /// The glyph did not fit in the page.
    Overflow,
}

/// Result of a [`Request`].
#[derive(Clone, Debug)]
pub(crate) struct Page {
    pub generation: u32,
    pub line: Line,
    pub outcomes: Vec<(char, Outcome)>,
}

/// Splits `chars` into pages and sizes each one.
///
/// The page size has to be chosen before any glyph is rasterized, because the engine allocates
/// the texture first and the fonts are only read on the worker. So we budget a square cell of
/// 1.2 em per character, which holds almost any glyph, and let the few that don't fit come back
/// as [`Outcome::Overflow`]. Each `boost` doubles the cell for those.
pub(crate) fn plan(generation: u32, px: f32, boost: u8, chars: &[char]) -> Vec<Request> {
    let cell = ((px * 1.2).ceil() as u32 * (1 << boost) + 1).min(MAX_SIDE);
    // A quarter more than the cells need, for space lost between shelves.
    let cell_area = cell as u64 * cell as u64 * 5 / 4;
    let per_page = (MAX_SIDE as u64 * MAX_SIDE as u64 / cell_area).max(1) as usize;
    chars
        .chunks(per_page)
        .map(|chars| {
            let area = chars.len() as u64 * cell_area;
            let smallest = cell.next_power_of_two();
            let width = ((area as f64).sqrt().ceil() as u32)
                .next_power_of_two()
                .clamp(smallest, MAX_SIDE);
            let height = (area.div_ceil(width as u64) as u32)
                .next_power_of_two()
                .clamp(smallest, MAX_SIDE);
            Request {
                generation,
                px,
                chars: chars.to_vec(),
                width,
                height,
            }
        })
        .collect()
}

/// Places glyphs in a page, one transparent pixel apart so that filtering never reads a
/// neighbor.
pub(crate) struct Packer(AtlasAllocator);

impl Packer {
    pub fn new(width: u32, height: u32) -> Self {
        // The gap after the last glyph in a row or column may hang over the edge.
        Self(AtlasAllocator::new(size2(
            width as i32 + 1,
            height as i32 + 1,
        )))
    }

    /// Returns the top-left corner for a glyph of this size, or `None` if the page is full.
    pub fn place(&mut self, width: u32, height: u32) -> Option<[u32; 2]> {
        let space = self
            .0
            .allocate(size2(width as i32 + 1, height as i32 + 1))?;
        let corner = space.rectangle.min;
        Some([corner.x as u32, corner.y as u32])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_hold_their_cells() {
        let chars: Vec<char> = (' '..='~').collect();
        let requests = plan(3, 13.0, 0, &chars);
        assert_eq!(requests.len(), 1);
        let page = &requests[0];
        assert_eq!((page.generation, page.px), (3, 13.0));
        assert_eq!(page.chars, chars);
        assert!(page.width.is_power_of_two() && page.height.is_power_of_two());
        let cell = 17;
        assert!(page.width as usize * page.height as usize >= chars.len() * cell * cell);
    }

    #[test]
    fn many_large_characters_span_pages() {
        let chars: Vec<char> = ('\u{4e00}'..'\u{6000}').collect();
        let requests = plan(0, 64.0, 0, &chars);
        assert!(requests.len() > 1);
        assert_eq!(
            requests.iter().map(|page| page.chars.len()).sum::<usize>(),
            chars.len()
        );
        for page in &requests {
            assert!(page.width <= MAX_SIDE && page.height <= MAX_SIDE);
        }
    }

    #[test]
    fn boost_enlarges_a_single_character_page() {
        let plain = &plan(0, 13.0, 0, &['x'])[0];
        let boosted = &plan(0, 13.0, 2, &['x'])[0];
        assert_eq!((plain.width, plain.height), (32, 32));
        assert_eq!((boosted.width, boosted.height), (128, 128));
    }

    #[test]
    fn packed_glyphs_keep_a_gap() {
        let mut packer = Packer::new(16, 16);
        let mut placed: Vec<[u32; 4]> = Vec::new();
        while let Some([x, y]) = packer.place(5, 5) {
            assert!(x + 5 <= 16 && y + 5 <= 16);
            for &[ox, oy, ow, oh] in &placed {
                let apart = x > ox + ow || ox >= x + 6 || y > oy + oh || oy >= y + 6;
                assert!(apart, "({x}, {y}) touches ({ox}, {oy})");
            }
            placed.push([x, y, 5, 5]);
        }
        assert!(placed.len() >= 4);
    }
}
