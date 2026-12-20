//! The glyphs usable at one size: where each character's glyph is in the atlas and how far it
//! moves the pen.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};

use crate::atlas::{Outcome, Page, Placed};
use crate::fonts::MISSING;

/// Marks an ASCII character without a glyph yet.
const NO_GLYPH: u32 = u32::MAX;

/// `Glyph` in `shaders/text.slang`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct Glyph {
    /// Top-left corner in the page: x in the low half, y in the high half.
    pub origin: u32,
    /// Width in the low half, height in the high half. Zero for a glyph without pixels.
    pub size: u32,
    /// Signed offset from the pen position to the top-left corner, packed like `origin`.
    pub offset: u32,
    /// Bindless slot of the page.
    pub texture: u32,
}

pub(crate) struct Table {
    /// Entry of each usable character. ASCII has an array of its own because most text is
    /// ASCII, and hashing every character of every string each frame adds up.
    ascii: [u32; 128],
    others: HashMap<char, u32>,
    /// Entries in the layout the shader reads, with each one's pen advance alongside.
    glyphs: Vec<Glyph>,
    advances: Vec<f32>,
}

impl Default for Table {
    fn default() -> Self {
        Self {
            ascii: [NO_GLYPH; 128],
            others: HashMap::new(),
            glyphs: Vec::new(),
            advances: Vec::new(),
        }
    }
}

impl Table {
    /// Returns the entry of `ch` once its glyph has arrived.
    pub fn entry(&self, ch: char) -> Option<u32> {
        match self.ascii.get(ch as usize) {
            Some(&entry) => Some(entry).filter(|&entry| entry != NO_GLYPH),
            None => self.others.get(&ch).copied(),
        }
    }

    fn set_entry(&mut self, ch: char, entry: u32) {
        match self.ascii.get_mut(ch as usize) {
            Some(slot) => *slot = entry,
            None => drop(self.others.insert(ch, entry)),
        }
    }

    /// Entries for the GPU.
    pub fn glyphs(&self) -> &[Glyph] {
        &self.glyphs
    }

    /// Returns whether the entry's glyph has pixels to draw.
    pub fn is_visible(&self, entry: u32) -> bool {
        let size = self.glyphs[entry as usize].size;
        size & 0xffff != 0 && size >> 16 != 0
    }

    /// Pen movement after the entry's glyph, in pixels at the rasterized size.
    pub fn advance(&self, entry: u32) -> f32 {
        self.advances[entry as usize]
    }

    /// Adds the glyphs of a page bound at bindless slot `texture`. Characters no font covers
    /// get the missing-glyph box. Returns the characters that did not fit in the page.
    pub fn add(&mut self, page: &Page, texture: u32) -> Added {
        let mut added = Added::default();
        let mut absent = Vec::new();
        for &(ch, outcome) in &page.outcomes {
            match outcome {
                Outcome::Placed(placed) => {
                    added.has_pixels |= placed.width > 0;
                    let entry = self.push(placed, texture);
                    self.set_entry(ch, entry);
                }
                Outcome::Absent => absent.push(ch),
                Outcome::Overflow => added.overflowed.push(ch),
            }
        }
        // These wait until the rest of the page is in, because the box may be in this page.
        for ch in absent {
            log::debug!("No glyph for {ch:?} (U+{:04X})", ch as u32);
            self.set_missing(ch);
        }
        added
    }

    /// Gives `ch` the missing-glyph box, or nothing if the box itself has not arrived.
    pub fn set_missing(&mut self, ch: char) {
        let entry = match self.entry(MISSING) {
            Some(entry) => entry,
            None => self.push(Placed::default(), 0),
        };
        self.set_entry(ch, entry);
    }

    fn push(&mut self, placed: Placed, texture: u32) -> u32 {
        let pack = |low: u16, high: u16| low as u32 | (high as u32) << 16;
        self.glyphs.push(Glyph {
            origin: pack(placed.x, placed.y),
            size: pack(placed.width, placed.height),
            offset: pack(placed.left as u16, placed.top as u16),
            texture,
        });
        self.advances.push(placed.advance);
        self.glyphs.len() as u32 - 1
    }
}

/// Result of [`Table::add`].
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Added {
    /// False if the page holds no pixels, in which case nothing refers to its texture.
    pub has_pixels: bool,
    pub overflowed: Vec<char>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atlas::Line;

    fn page(outcomes: Vec<(char, Outcome)>) -> Page {
        Page {
            generation: 0,
            line: Line::default(),
            outcomes,
        }
    }

    fn placed(x: u16, width: u16, advance: f32) -> Outcome {
        Outcome::Placed(Placed {
            x,
            y: 3,
            width,
            height: 9,
            left: -1,
            top: -8,
            advance,
        })
    }

    #[test]
    fn packs_glyphs_for_the_shader() {
        let mut table = Table::default();
        let added = table.add(
            &page(vec![('A', placed(40, 7, 8.0)), ('é', placed(50, 6, 7.0))]),
            5,
        );
        assert_eq!(
            added,
            Added {
                has_pixels: true,
                overflowed: vec![]
            }
        );

        let a = table.entry('A').unwrap();
        assert_eq!(
            table.glyphs()[a as usize],
            Glyph {
                origin: 40 | 3 << 16,
                size: 7 | 9 << 16,
                offset: 0xffff | 0xfff8 << 16,
                texture: 5,
            }
        );
        assert_eq!(table.advance(a), 8.0);
        assert_eq!(table.advance(table.entry('é').unwrap()), 7.0);
        assert_eq!(table.entry('B'), None);
        assert_eq!(table.entry('中'), None);
    }

    #[test]
    fn spaces_advance_without_pixels() {
        let mut table = Table::default();
        let blank = Placed {
            advance: 5.0,
            ..Placed::default()
        };
        let added = table.add(&page(vec![(' ', Outcome::Placed(blank))]), 2);
        assert!(!added.has_pixels);
        let space = table.entry(' ').unwrap();
        assert!(!table.is_visible(space));
        assert_eq!(table.advance(space), 5.0);
    }

    #[test]
    fn uncovered_characters_get_the_box_from_the_same_page() {
        let mut table = Table::default();
        // The rasterizer reports characters without a glyph ahead of the ones it placed.
        let outcomes = vec![
            ('\u{ffff}', Outcome::Absent),
            ('x', placed(10, 6, 7.0)),
            (MISSING, placed(20, 8, 9.0)),
        ];
        table.add(&page(outcomes), 1);
        let missing = table.entry(MISSING).unwrap();
        assert_eq!(table.entry('\u{ffff}'), Some(missing));
        assert!(table.is_visible(missing));

        table.add(&page(vec![('\u{fffe}', Outcome::Absent)]), 4);
        assert_eq!(table.entry('\u{fffe}'), Some(missing));
    }

    #[test]
    fn reports_overflow_without_an_entry() {
        let mut table = Table::default();
        let added = table.add(
            &page(vec![('W', Outcome::Overflow), ('i', placed(0, 2, 3.0))]),
            1,
        );
        assert_eq!(added.overflowed, ['W']);
        assert_eq!(table.entry('W'), None);
        assert!(table.entry('i').is_some());
    }
}
