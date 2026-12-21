//! Parsing and rendering of `&`-prefixed desktop menu mnemonics (e.g. `"&File"`, `"Save &As..."`,
//! `"&&"` for a literal `&`).

use std::ops::Range;

use egui::text::{LayoutJob, TextFormat};
use egui::{Color32, FontId, Key, Stroke};

/// A menu label with any `&` mnemonic markers parsed out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ParsedLabel {
    /// Display string with single `&` mnemonic markers removed and `&&` unescaped to `&`.
    pub display: String,
    /// Byte range of the mnemonic character inside `display`, if any.
    pub underline_range: Option<Range<usize>>,
    /// The `egui::Key` corresponding to the mnemonic character, if any.
    pub key: Option<Key>,
}

impl ParsedLabel {
    /// Parses standard `&`-prefixed mnemonic syntax:
    /// - `&X` (where `X` is ASCII alphanumeric) marks `X` as the first mnemonic key and omits `&`.
    /// - `&&` emits a literal `&`.
    /// - Additional `&` markers after the first mnemonic are stripped cleanly.
    pub fn parse(raw: &str) -> Self {
        let mut display = String::with_capacity(raw.len());
        let mut underline_range = None;
        let mut key = None;
        let mut chars = raw.chars().peekable();

        while let Some(ch) = chars.next() {
            if ch != '&' {
                display.push(ch);
                continue;
            }
            match chars.peek().copied() {
                Some('&') => {
                    chars.next();
                    display.push('&');
                }
                Some(next) if next.is_ascii_alphanumeric() => {
                    chars.next();
                    let start = display.len();
                    display.push(next);
                    if key.is_none()
                        && let Some(parsed_key) = ascii_to_key(next)
                    {
                        underline_range = Some(start..display.len());
                        key = Some(parsed_key);
                    }
                }
                _ => display.push('&'),
            }
        }

        Self {
            display,
            underline_range,
            key,
        }
    }

    /// Builds a `LayoutJob` for this label, underlining the mnemonic character when `show_underline`
    /// is true.
    pub fn layout_job(&self, font: FontId, color: Color32, show_underline: bool) -> LayoutJob {
        let mut job = LayoutJob::default();
        let normal = TextFormat::simple(font.clone(), color);
        let Some(range) = self.underline_range.as_ref().filter(|_| show_underline) else {
            job.append(&self.display, 0.0, normal);
            return job;
        };

        if range.start > 0 {
            job.append(&self.display[..range.start], 0.0, normal.clone());
        }
        let mut underlined = TextFormat::simple(font, color);
        underlined.underline = Stroke::new(1.0, color);
        job.append(&self.display[range.start..range.end], 0.0, underlined);
        if range.end < self.display.len() {
            job.append(&self.display[range.end..], 0.0, normal);
        }
        job
    }
}

fn ascii_to_key(ch: char) -> Option<Key> {
    match ch.to_ascii_uppercase() {
        'A' => Some(Key::A),
        'B' => Some(Key::B),
        'C' => Some(Key::C),
        'D' => Some(Key::D),
        'E' => Some(Key::E),
        'F' => Some(Key::F),
        'G' => Some(Key::G),
        'H' => Some(Key::H),
        'I' => Some(Key::I),
        'J' => Some(Key::J),
        'K' => Some(Key::K),
        'L' => Some(Key::L),
        'M' => Some(Key::M),
        'N' => Some(Key::N),
        'O' => Some(Key::O),
        'P' => Some(Key::P),
        'Q' => Some(Key::Q),
        'R' => Some(Key::R),
        'S' => Some(Key::S),
        'T' => Some(Key::T),
        'U' => Some(Key::U),
        'V' => Some(Key::V),
        'W' => Some(Key::W),
        'X' => Some(Key::X),
        'Y' => Some(Key::Y),
        'Z' => Some(Key::Z),
        '0' => Some(Key::Num0),
        '1' => Some(Key::Num1),
        '2' => Some(Key::Num2),
        '3' => Some(Key::Num3),
        '4' => Some(Key::Num4),
        '5' => Some(Key::Num5),
        '6' => Some(Key::Num6),
        '7' => Some(Key::Num7),
        '8' => Some(Key::Num8),
        '9' => Some(Key::Num9),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_leading_mid_escaped_and_plain_labels() {
        let file = ParsedLabel::parse("&File");
        assert_eq!(file.display, "File");
        assert_eq!(file.key, Some(Key::F));
        assert_eq!(file.underline_range, Some(0..1));

        let save_as = ParsedLabel::parse("Save &As...");
        assert_eq!(save_as.display, "Save As...");
        assert_eq!(save_as.key, Some(Key::A));
        assert_eq!(save_as.underline_range, Some(5..6));

        let escaped = ParsedLabel::parse("Links && &Badges");
        assert_eq!(escaped.display, "Links & Badges");
        assert_eq!(escaped.key, Some(Key::B));
        assert_eq!(escaped.underline_range, Some(8..9));

        let plain = ParsedLabel::parse("Plain Label");
        assert_eq!(plain.display, "Plain Label");
        assert_eq!(plain.key, None);
        assert_eq!(plain.underline_range, None);

        let digit = ParsedLabel::parse("&1 Korea");
        assert_eq!(digit.display, "1 Korea");
        assert_eq!(digit.key, Some(Key::Num1));
        assert_eq!(digit.underline_range, Some(0..1));
    }

    #[test]
    fn layout_job_underlines_only_when_enabled() {
        let parsed = ParsedLabel::parse("Save &As");
        let font = FontId::proportional(13.0);
        let hidden = parsed.layout_job(font.clone(), Color32::WHITE, false);
        assert_eq!(hidden.sections.len(), 1);
        assert_eq!(hidden.sections[0].format.underline, Stroke::NONE);

        let shown = parsed.layout_job(font, Color32::WHITE, true);
        assert_eq!(shown.sections.len(), 3);
        assert_eq!(shown.sections[0].format.underline, Stroke::NONE);
        assert_ne!(shown.sections[1].format.underline, Stroke::NONE);
        assert_eq!(shown.sections[2].format.underline, Stroke::NONE);
        let range = &shown.sections[1].byte_range;
        assert_eq!(&shown.text[range.start.0..range.end.0], "A");
    }
}
