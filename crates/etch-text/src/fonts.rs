//! Font lookup and glyph rasterization. Everything here runs on the engine's texture fill
//! thread, inside the closure that produces an atlas page.

use std::collections::HashMap;

use fontique::{
    Blob, Collection, CollectionOptions, FallbackKey, GenericFamily, QueryFamily, QueryStatus,
    ScriptExt, SourceCache,
};
use swash::scale::{Render, ScaleContext, Source};
use swash::text::Codepoint;
use swash::zeno::Format;
use swash::{CacheKey, FontRef};

use crate::atlas::{Line, Outcome, Page, Placed, Request};

/// Stands for the primary font's missing-glyph box. Drawn for characters no font covers.
pub(crate) const MISSING: char = '\0';

/// Font data with the location of one face in it.
struct Face {
    data: Blob<u8>,
    offset: u32,
    key: CacheKey,
}

impl Face {
    fn new(data: Blob<u8>, index: u32) -> Option<Self> {
        let font = FontRef::from_index(data.as_ref(), index as usize)?;
        let (offset, key) = (font.offset, font.key);
        Some(Self { data, offset, key })
    }

    fn font(&self) -> FontRef<'_> {
        FontRef {
            data: self.data.as_ref(),
            offset: self.offset,
            key: self.key,
        }
    }

    /// Returns the face's glyph for `ch`, if it has one.
    fn glyph(&self, ch: char) -> Option<u16> {
        Some(self.font().charmap().map(ch)).filter(|&glyph| glyph != 0)
    }
}

/// Installed fonts, queried for characters the primary font lacks.
struct System {
    collection: Collection,
    sources: SourceCache,
    /// fontique's script for each of swash's, which is what we can ask of a character.
    scripts: HashMap<swash::text::Script, fontique::Script>,
}

impl System {
    fn new() -> Self {
        // fontique lists a sample string per script. The script swash reports for a sample's
        // first character ties the two crates' script types together without a table of ours.
        let scripts = fontique::Script::all_samples()
            .iter()
            .filter_map(|(script, sample)| Some((sample.chars().next()?.script(), *script)))
            .collect();
        Self {
            collection: Collection::new(CollectionOptions {
                shared: false,
                system_fonts: true,
            }),
            sources: SourceCache::default(),
            scripts,
        }
    }

    /// Finds an installed font with a glyph for `ch`.
    fn find(&mut self, ch: char) -> Option<(Blob<u8>, u32)> {
        let mut query = self.collection.query(&mut self.sources);
        query.set_families([
            QueryFamily::Generic(GenericFamily::SansSerif),
            QueryFamily::Generic(GenericFamily::SystemUi),
            QueryFamily::Generic(GenericFamily::Emoji),
        ]);
        if let Some(&script) = self.scripts.get(&ch.script()) {
            query.set_fallbacks(FallbackKey::new(script, None));
        }
        let mut found = None;
        query.matches_with(|font| {
            let covers = font
                .charmap()
                .and_then(|charmap| charmap.map(ch))
                .is_some_and(|glyph| glyph != 0);
            if !covers {
                return QueryStatus::Continue;
            }
            found = Some((font.blob.clone(), font.index));
            QueryStatus::Stop
        });
        found
    }
}

/// Glyph chosen for a character: index into `Fonts::faces` and glyph id.
type Choice = (usize, u16);

pub(crate) struct Fonts {
    /// The primary font first, then system fonts in the order they were first needed.
    faces: Vec<Face>,
    /// Created on first use. Enumerating installed fonts takes a while, and text that the
    /// primary font covers never needs it.
    system: Option<System>,
    /// Glyph found for each character looked up so far; `None` if no font has one.
    choices: HashMap<char, Option<Choice>>,
    scale: ScaleContext,
}

impl Fonts {
    /// Returns `None` if `primary` is not a TrueType or OpenType font.
    pub fn new(primary: Vec<u8>) -> Option<Self> {
        let primary = Face::new(Blob::from(primary), 0)?;
        Some(Self {
            faces: vec![primary],
            system: None,
            choices: HashMap::new(),
            scale: ScaleContext::new(),
        })
    }

    fn choose(&mut self, ch: char) -> Option<Choice> {
        if ch == MISSING {
            return Some((0, 0));
        }
        if let Some(&choice) = self.choices.get(&ch) {
            return choice;
        }
        let choice = self.search(ch);
        self.choices.insert(ch, choice);
        choice
    }

    fn search(&mut self, ch: char) -> Option<Choice> {
        let loaded = |faces: &[Face]| {
            faces
                .iter()
                .enumerate()
                .find_map(|(face, font)| Some((face, font.glyph(ch)?)))
        };
        if let Some(choice) = loaded(&self.faces) {
            return Some(choice);
        }
        let (data, index) = self.system.get_or_insert_with(System::new).find(ch)?;
        let face = Face::new(data, index)?;
        let glyph = face.glyph(ch)?;
        self.faces.push(face);
        Some((self.faces.len() - 1, glyph))
    }

    /// Rasterizes the request's characters into `pixels`, one byte of coverage per pixel in
    /// rows of `request.width`, and reports where each one went.
    pub fn rasterize(&mut self, request: &Request, pixels: &mut [u8]) -> Page {
        let px = request.px;
        let metrics = self.faces[0].font().metrics(&[]).scale(px);
        let line = Line {
            ascent: metrics.ascent.round(),
            descent: metrics.descent.round(),
        };

        let mut outcomes = Vec::with_capacity(request.chars.len());
        let mut chosen = Vec::with_capacity(request.chars.len());
        for &ch in &request.chars {
            match self.choose(ch) {
                Some((face, glyph)) => chosen.push((face, glyph, ch)),
                None => outcomes.push((ch, Outcome::Absent)),
            }
        }
        // One scaler serves every glyph of a face, so keep each face's glyphs together.
        chosen.sort_unstable();

        let mut images = Vec::with_capacity(chosen.len());
        let mut start = 0;
        while start < chosen.len() {
            let face = chosen[start].0;
            let run = chosen[start..]
                .iter()
                .take_while(|choice| choice.0 == face)
                .count();
            let font = self.faces[face].font();
            let advances = font.glyph_metrics(&[]).scale(px);
            let mut scaler = self.scale.builder(font).size(px).hint(true).build();
            let mut render = Render::new(&[Source::Outline]);
            render.format(Format::Alpha);
            for &(_, glyph, ch) in &chosen[start..start + run] {
                let advance = advances.advance_width(glyph).round();
                images.push((ch, advance, render.render(&mut scaler, glyph)));
            }
            start += run;
        }

        // Shelves waste the least space when their glyphs are of similar height.
        images.sort_by_key(|(_, _, image)| {
            std::cmp::Reverse(image.as_ref().map_or(0, |image| image.placement.height))
        });
        let mut packer = crate::atlas::Packer::new(request.width, request.height);
        for (ch, advance, image) in images {
            let blank = Placed {
                advance,
                ..Placed::default()
            };
            let Some(image) = image.filter(|image| !image.data.is_empty()) else {
                outcomes.push((ch, Outcome::Placed(blank)));
                continue;
            };
            let (width, height) = (image.placement.width, image.placement.height);
            let Some([x, y]) = packer.place(width, height) else {
                outcomes.push((ch, Outcome::Overflow));
                continue;
            };
            let stride = request.width as usize;
            for (row, coverage) in image.data.chunks_exact(width as usize).enumerate() {
                let at = (y as usize + row) * stride + x as usize;
                pixels[at..at + width as usize].copy_from_slice(coverage);
            }
            outcomes.push((
                ch,
                Outcome::Placed(Placed {
                    x: x as u16,
                    y: y as u16,
                    width: width as u16,
                    height: height as u16,
                    left: image.placement.left as i16,
                    top: -image.placement.top as i16,
                    advance,
                }),
            ));
        }

        Page {
            generation: request.generation,
            line,
            outcomes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fonts() -> Fonts {
        let mut collection = Collection::new(CollectionOptions {
            shared: false,
            system_fonts: true,
        });
        let mut sources = SourceCache::default();
        let mut query = collection.query(&mut sources);
        query.set_families([QueryFamily::Generic(GenericFamily::Monospace)]);
        let mut data = None;
        query.matches_with(|font| {
            if font.index == 0 {
                data = Some(font.blob.data().to_vec());
                return QueryStatus::Stop;
            }
            QueryStatus::Continue
        });
        Fonts::new(data.expect("system monospace font available for tests")).unwrap()
    }

    fn request(chars: impl IntoIterator<Item = char>, side: u32) -> Request {
        Request {
            generation: 7,
            px: 16.0,
            chars: chars.into_iter().collect(),
            width: side,
            height: side,
        }
    }

    fn placed(page: &Page, ch: char) -> Placed {
        match page.outcomes.iter().find(|(c, _)| *c == ch) {
            Some((_, Outcome::Placed(placed))) => *placed,
            other => panic!("{ch:?}: {other:?}"),
        }
    }

    #[test]
    fn rejects_data_that_is_not_a_font() {
        assert!(Fonts::new(b"not a font".to_vec()).is_none());
    }

    #[test]
    fn rasterizes_ascii_into_the_page() {
        let request = request([MISSING].into_iter().chain(' '..='~'), 256);
        let mut pixels = vec![0u8; 256 * 256];
        let page = fonts().rasterize(&request, &mut pixels);

        assert_eq!(page.generation, 7);
        assert!(page.line.ascent > 8.0 && page.line.descent > 1.0);
        assert_eq!(page.outcomes.len(), request.chars.len());

        let space = placed(&page, ' ');
        assert_eq!((space.width, space.height), (0, 0));
        assert!(space.advance > 0.0);

        for ch in [MISSING, 'A', 'g', '0', '@'] {
            let glyph = placed(&page, ch);
            assert!(glyph.width > 0 && glyph.height > 0, "{ch:?}");
            let rows = glyph.y as usize..(glyph.y + glyph.height) as usize;
            let ink: u32 = rows
                .flat_map(|row| &pixels[row * 256 + glyph.x as usize..][..glyph.width as usize])
                .map(|&coverage| coverage as u32)
                .sum();
            assert!(ink > 0, "{ch:?} is blank");
        }
        // 'A' stands on the baseline and 'g' hangs below it.
        let (a, g) = (placed(&page, 'A'), placed(&page, 'g'));
        let a_bottom = a.top + a.height as i16;
        let g_bottom = g.top + g.height as i16;
        assert!(a_bottom.abs() <= 1, "expected 'A' on baseline, got {a_bottom}");
        assert!(g_bottom > a_bottom, "expected 'g' descender below 'A' ({g_bottom} vs {a_bottom})");
    }

    #[test]
    fn digits_share_an_advance() {
        let request = request('0'..='9', 128);
        let page = fonts().rasterize(&request, &mut vec![0u8; 128 * 128]);
        let advance = placed(&page, '0').advance;
        assert_eq!(advance, advance.round());
        for digit in '1'..='9' {
            assert_eq!(placed(&page, digit).advance, advance, "{digit}");
        }
    }

    #[test]
    fn reports_glyphs_that_do_not_fit() {
        let request = request('A'..='Z', 32);
        let page = fonts().rasterize(&request, &mut vec![0u8; 32 * 32]);
        let count =
            |wanted: fn(&Outcome) -> bool| page.outcomes.iter().filter(|(_, o)| wanted(o)).count();
        let fitted = count(|outcome| matches!(outcome, Outcome::Placed(_)));
        let overflowed = count(|outcome| matches!(outcome, Outcome::Overflow));
        assert!(fitted > 0 && overflowed > 0);
        assert_eq!(fitted + overflowed, 26);
    }

    #[test]
    fn characters_without_a_glyph_are_absent() {
        // A noncharacter, which no font maps.
        let request = request(['\u{ffff}', 'x'], 64);
        let page = fonts().rasterize(&request, &mut vec![0u8; 64 * 64]);
        assert!(page.outcomes.contains(&('\u{ffff}', Outcome::Absent)));
        assert!(placed(&page, 'x').width > 0);
    }

    /// Depends on the fonts installed, so it only checks that the lookup completes.
    #[test]
    fn looks_beyond_the_primary_font() {
        let chars = ['한', '中', 'Ж', 'あ', '→'];
        let request = request(chars, 128);
        let page = fonts().rasterize(&request, &mut vec![0u8; 128 * 128]);
        for (ch, outcome) in &page.outcomes {
            println!("{ch}: {outcome:?}");
        }
        assert_eq!(page.outcomes.len(), chars.len());
    }
}
