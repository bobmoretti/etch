//! Traditional desktop-style full-row menu styling and item widgets for top menu bars,
//! submenus, and context menus.

use egui::{
    Color32, CornerRadius, FontId, Id, Pos2, Rect, Response, Sense, Stroke, Ui, Vec2, WidgetText,
};

const MENU_HOVER_BG: Color32 = Color32::from_rgba_unmultiplied_const(62, 104, 158, 145);
const MENU_ACTIVE_BG: Color32 = Color32::from_rgba_unmultiplied_const(78, 130, 196, 185);
const MENU_OPEN_BG: Color32 = Color32::from_rgba_unmultiplied_const(54, 88, 134, 125);
const MENU_TEXT: Color32 = Color32::from_rgb(0xe8, 0xee, 0xf6);
const MENU_TEXT_HOVER: Color32 = Color32::WHITE;
const MENU_TEXT_DISABLED: Color32 = Color32::from_rgb(0x6e, 0x7a, 0x8a);
const MENU_SHORTCUT: Color32 = Color32::from_rgb(0x8c, 0x9c, 0xb0);
const MENU_CHECK_ACCENT: Color32 = Color32::from_rgb(0x70, 0xb8, 0xff);

const PAD_X: f32 = 10.0;
const PAD_Y: f32 = 4.0;
const GUTTER_W: f32 = 16.0;
const SHORTCUT_GAP: f32 = 24.0;

#[derive(Clone, Copy)]
enum Leading {
    None,
    /// Blank gutter matching `Check` / `Radio` width so submenu rows align with checkable rows.
    Indent,
    Check(bool),
    Radio(bool),
}

/// Applies flat, borderless traditional-menu visuals to `ui` inside vertical dropdown and
/// context menus so no menu item renders a rounded pill around its text.
pub fn apply_menu_style(ui: &mut Ui) {
    let style = ui.style_mut();
    style.spacing.item_spacing = Vec2::new(4.0, 1.0);
    style.spacing.button_padding = Vec2::new(PAD_X, PAD_Y);
    apply_menu_visuals(ui);
}

/// Applies flat, borderless traditional-menu visuals and horizontal spacing for the top menu bar.
/// Must be called *inside* `egui::MenuBar::new().ui(...)`, because `MenuBar` resets
/// `button_padding` to `(2.0, 0.0)` before invoking its closure.
pub fn apply_menu_bar_style(ui: &mut Ui) {
    let style = ui.style_mut();
    style.spacing.item_spacing = Vec2::new(6.0, 4.0);
    style.spacing.button_padding = Vec2::new(8.0, 3.0);
    apply_menu_visuals(ui);
}

fn apply_menu_visuals(ui: &mut Ui) {
    let v = &mut ui.style_mut().visuals;
    // Keep `button_frame = true` so egui reserves `button_padding` on menu buttons;
    // setting `inactive` fill and stroke to transparent still removes the idle pill.
    v.button_frame = true;
    v.menu_corner_radius = CornerRadius::same(5);

    v.widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
    v.widgets.inactive.bg_fill = Color32::TRANSPARENT;
    v.widgets.inactive.bg_stroke = Stroke::NONE;
    v.widgets.inactive.corner_radius = CornerRadius::same(3);
    v.widgets.inactive.expansion = 0.0;

    v.widgets.hovered.weak_bg_fill = MENU_HOVER_BG;
    v.widgets.hovered.bg_fill = MENU_HOVER_BG;
    v.widgets.hovered.bg_stroke = Stroke::NONE;
    v.widgets.hovered.corner_radius = CornerRadius::same(3);
    v.widgets.hovered.expansion = 0.0;

    v.widgets.active.weak_bg_fill = MENU_ACTIVE_BG;
    v.widgets.active.bg_fill = MENU_ACTIVE_BG;
    v.widgets.active.bg_stroke = Stroke::NONE;
    v.widgets.active.corner_radius = CornerRadius::same(3);
    v.widgets.active.expansion = 0.0;

    v.widgets.open.weak_bg_fill = MENU_OPEN_BG;
    v.widgets.open.bg_fill = MENU_OPEN_BG;
    v.widgets.open.bg_stroke = Stroke::NONE;
    v.widgets.open.corner_radius = CornerRadius::same(3);
    v.widgets.open.expansion = 0.0;
}

const MENU_BAR_STATE_KEY: &str = "etch_menu_bar_state";
const MENU_BAR_COLLECTOR_KEY: &str = "etch_menu_bar_collector";

/// Renders the top menu bar with traditional desktop hover-to-switch behavior:
/// once any top-level menu is open, moving the pointer over sibling menus switches immediately.
pub fn bar(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui)) {
    let ctx = ui.ctx().clone();
    let state_id = Id::NULL.with(MENU_BAR_STATE_KEY);
    let collector_id = Id::NULL.with(MENU_BAR_COLLECTOR_KEY);

    // Pre-switch before drawing any menu button so left-to-right and right-to-left transitions
    // happen in 0 frames with no double-drawn dropdown.
    let mut state = ctx
        .data(|d| d.get_temp::<MenuBarState>(state_id))
        .unwrap_or_default();
    if let Some(open_id) = state.open_id {
        if egui::Popup::is_id_open(&ctx, open_id) {
            if !ctx.egui_is_using_pointer()
                && let Some(ptr) = ctx.pointer_hover_pos()
                && let Some(&(hovered_id, _)) = state.items.iter().find(|(_, r)| r.contains(ptr))
                && hovered_id != open_id
            {
                egui::Popup::close_id(&ctx, open_id);
                egui::Popup::open_id(&ctx, hovered_id);
                state.open_id = Some(hovered_id);
                ctx.request_repaint();
            }
        } else {
            state.open_id = None;
        }
    }

    ctx.data_mut(|d| {
        d.insert_temp(
            collector_id,
            MenuBarState {
                open_id: None,
                items: Vec::with_capacity(8),
            },
        );
    });

    egui::MenuBar::new().ui(ui, |ui| {
        apply_menu_bar_style(ui);
        add_contents(ui);
    });

    if let Some(next_state) = ctx.data_mut(|d| d.remove_temp::<MenuBarState>(collector_id)) {
        ctx.data_mut(|d| d.insert_temp(state_id, next_state));
    }
}

#[derive(Clone, Default)]
struct MenuBarState {
    open_id: Option<Id>,
    items: Vec<(Id, Rect)>,
}

/// Renders a top-level menu inside [`bar`] that switches on hover while any sibling menu is open.
pub fn bar_menu(ui: &mut Ui, label: &str, add_contents: impl FnOnce(&mut Ui)) -> Response {
    let ctx = ui.ctx().clone();
    let popup_id = ui.make_persistent_id(("menu_bar_popup", label));
    let is_open = egui::Popup::is_id_open(&ctx, popup_id);

    let mut btn = egui::Button::new(label);
    if is_open {
        btn = btn.fill(MENU_OPEN_BG);
    }
    let response = ui.add(btn);

    egui::Popup::menu(&response)
        .id(popup_id)
        .show(|ui| {
            apply_menu_style(ui);
            add_contents(ui);
        });

    let now_open = egui::Popup::is_id_open(&ctx, popup_id);
    let collector_id = Id::NULL.with(MENU_BAR_COLLECTOR_KEY);
    ctx.data_mut(|d| {
        let entry = d.get_temp_mut_or_default::<MenuBarState>(collector_id);
        entry.items.push((popup_id, response.rect));
        if now_open {
            entry.open_id = Some(popup_id);
        }
    });

    response
}

/// Renders a nested submenu with traditional full-row styling.
pub fn submenu(ui: &mut Ui, label: impl Into<WidgetText>, add_contents: impl FnOnce(&mut Ui)) {
    ui.menu_button(label, |ui| {
        apply_menu_style(ui);
        add_contents(ui);
    });
}

/// Renders a nested submenu whose label aligns with checkable rows in the same menu.
pub fn submenu_indented(ui: &mut Ui, label: &str, add_contents: impl FnOnce(&mut Ui)) {
    let prev = ui.style().spacing.button_padding;
    ui.style_mut().spacing.button_padding = Vec2::new(PAD_X + GUTTER_W, PAD_Y);
    ui.menu_button(label, |ui| {
        apply_menu_style(ui);
        add_contents(ui);
    });
    ui.style_mut().spacing.button_padding = prev;
}

/// Standard full-row clickable menu item.
pub fn item(ui: &mut Ui, label: &str) -> Response {
    row(ui, label, "", Leading::None, true, None)
}

/// Full-row menu item that can be disabled.
pub fn item_enabled(ui: &mut Ui, enabled: bool, label: &str) -> Response {
    row(ui, label, "", Leading::None, enabled, None)
}

/// Full-row menu item with a right-aligned shortcut, indented to align with checkable items.
pub fn item_shortcut_indented(ui: &mut Ui, label: &str, shortcut: &str) -> Response {
    row(ui, label, shortcut, Leading::Indent, true, None)
}

/// Full-row menu item indented to align with checkable items in the same menu.
pub fn item_indented(ui: &mut Ui, enabled: bool, label: &str) -> Response {
    row(ui, label, "", Leading::Indent, enabled, None)
}

/// Full-row menu item with custom foreground color (e.g. affiliation-colored contact name).
pub fn item_colored(ui: &mut Ui, label: &str, color: Color32) -> Response {
    row(ui, label, "", Leading::None, true, Some(color))
}

/// Full-row toggleable menu item with a checkmark gutter and optional right-aligned shortcut
/// (does not auto-close the menu, matching traditional multi-toggle layer menus).
pub fn checkbox(ui: &mut Ui, checked: &mut bool, label: &str) -> Response {
    checkbox_shortcut(ui, checked, label, "")
}

/// Full-row toggleable menu item with a checkmark gutter and right-aligned shortcut text.
pub fn checkbox_shortcut(
    ui: &mut Ui,
    checked: &mut bool,
    label: &str,
    shortcut: &str,
) -> Response {
    let mut resp = row(ui, label, shortcut, Leading::Check(*checked), true, None);
    if resp.clicked() {
        *checked = !*checked;
        resp.mark_changed();
    }
    resp
}

/// Full-row menu item showing a checkmark when `active` (e.g. toggling a floating window in View).
pub fn toggle_item(ui: &mut Ui, active: bool, label: &str, shortcut: &str) -> Response {
    row(ui, label, shortcut, Leading::Check(active), true, None)
}

/// Full-row radio menu item updating `*current = value` when clicked.
pub fn radio<T: PartialEq>(ui: &mut Ui, current: &mut T, value: T, label: &str) -> Response {
    let selected = *current == value;
    let mut resp = row(ui, label, "", Leading::Radio(selected), true, None);
    if resp.clicked() && !selected {
        *current = value;
        resp.mark_changed();
    }
    resp
}

/// Full-row radio menu item whose click action is handled by the caller.
pub fn radio_row(ui: &mut Ui, selected: bool, label: &str) -> Response {
    row(ui, label, "", Leading::Radio(selected), true, None)
}

fn row(
    ui: &mut Ui,
    label: &str,
    shortcut: &str,
    leading: Leading,
    enabled: bool,
    custom_fg: Option<Color32>,
) -> Response {
    let font = FontId::proportional(13.0);
    let shortcut_font = FontId::monospace(11.5);

    let has_gutter = !matches!(leading, Leading::None);
    let gutter = if has_gutter { GUTTER_W } else { 0.0 };

    let painter = ui.painter();
    let label_measure = painter.layout_no_wrap(label.to_owned(), font.clone(), MENU_TEXT);
    let shortcut_measure = (!shortcut.is_empty())
        .then(|| painter.layout_no_wrap(shortcut.to_owned(), shortcut_font.clone(), MENU_SHORTCUT));

    let min_w = PAD_X
        + gutter
        + label_measure.size().x
        + shortcut_measure
            .as_ref()
            .map_or(0.0, |sg| SHORTCUT_GAP + sg.size().x)
        + PAD_X;
    let row_h = label_measure.size().y.max(16.0) + PAD_Y * 2.0;

    let row_w = if ui.is_sizing_pass() {
        min_w
    } else {
        ui.available_width().max(min_w)
    };

    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(Vec2::new(row_w, row_h), sense);

    if ui.is_rect_visible(rect) {
        let hovered = enabled && response.hovered();
        let active = enabled && response.is_pointer_button_down_on();
        let bg = if active {
            MENU_ACTIVE_BG
        } else if hovered {
            MENU_HOVER_BG
        } else {
            Color32::TRANSPARENT
        };
        if bg != Color32::TRANSPARENT {
            ui.painter().rect_filled(rect, CornerRadius::same(3), bg);
        }

        let fg = if !enabled {
            MENU_TEXT_DISABLED
        } else if let Some(c) = custom_fg {
            c
        } else if hovered {
            MENU_TEXT_HOVER
        } else {
            MENU_TEXT
        };

        let cy = rect.center().y;
        let x_left = rect.left() + PAD_X;

        // Leading checkmark or radio bullet inside the fixed gutter.
        match leading {
            Leading::Check(true) => {
                let c = if enabled {
                    MENU_CHECK_ACCENT
                } else {
                    MENU_TEXT_DISABLED
                };
                draw_checkmark(ui.painter(), Pos2::new(x_left + 5.5, cy), c);
            }
            Leading::Radio(true) => {
                let c = if enabled {
                    MENU_CHECK_ACCENT
                } else {
                    MENU_TEXT_DISABLED
                };
                ui.painter().circle_filled(Pos2::new(x_left + 5.5, cy), 3.2, c);
            }
            Leading::None | Leading::Indent | Leading::Check(false) | Leading::Radio(false) => {}
        }

        // Primary label.
        let label_galley = ui
            .painter()
            .layout_no_wrap(label.to_owned(), font, fg);
        ui.painter().galley(
            Pos2::new(x_left + gutter, cy - label_galley.size().y * 0.5),
            label_galley,
            fg,
        );

        // Optional right-aligned shortcut.
        if shortcut_measure.is_some() {
            let sc_color = if !enabled {
                MENU_TEXT_DISABLED
            } else if hovered {
                Color32::from_rgb(0xd4, 0xe2, 0xf4)
            } else {
                MENU_SHORTCUT
            };
            let sc_galley = ui
                .painter()
                .layout_no_wrap(shortcut.to_owned(), shortcut_font, sc_color);
            let sx = rect.right() - PAD_X - sc_galley.size().x;
            ui.painter().galley(
                Pos2::new(sx, cy - sc_galley.size().y * 0.5),
                sc_galley,
                sc_color,
            );
        }
    }

    response
}

fn draw_checkmark(painter: &egui::Painter, center: Pos2, color: Color32) {
    let p0 = center + Vec2::new(-4.0, 0.2);
    let p1 = center + Vec2::new(-1.2, 3.2);
    let p2 = center + Vec2::new(4.2, -3.2);
    let stroke = Stroke::new(1.7, color);
    painter.line_segment([p0, p1], stroke);
    painter.line_segment([p1, p2], stroke);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn menu_bar_items_have_comfortable_padding_and_gaps() {
        let ctx = egui::Context::default();
        let mut r_file = egui::Rect::NOTHING;
        let mut r_view = egui::Rect::NOTHING;
        let mut text_file_w = 0.0_f32;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            egui::Panel::top("menu bar").show(ui, |ui| {
                egui::MenuBar::new().ui(ui, |ui| {
                    apply_menu_bar_style(ui);
                    text_file_w = ui
                        .painter()
                        .layout_no_wrap(
                            "File".to_owned(),
                            egui::TextStyle::Button.resolve(ui.style()),
                            Color32::WHITE,
                        )
                        .size()
                        .x;
                    r_file = ui.menu_button("File", |_| {}).response.rect;
                    r_view = ui.menu_button("View", |_| {}).response.rect;
                });
            });
        });
        out.textures_delta.clear();
        let pad_total = r_file.width() - text_file_w;
        let gap = r_view.left() - r_file.right();
        assert!(
            pad_total >= 14.0,
            "expected generous horizontal button padding (~16px total), got {pad_total:.1} (file={r_file:?}, text_w={text_file_w:.1})"
        );
        assert!(
            gap >= 5.0,
            "expected visible gap between top-level menu items, got {gap:.1} (file={r_file:?}, view={r_view:?})"
        );
    }

    #[test]
    fn hovering_sibling_menu_bar_item_switches_open_menu() {
        let ctx = egui::Context::default();

        let run = |input: egui::RawInput| {
            let mut r_file = egui::Rect::NOTHING;
            let mut r_view = egui::Rect::NOTHING;
            let mut file_open = false;
            let mut view_open = false;
            let mut out = ctx.run_ui(input, |ui| {
                egui::Panel::top("menu bar").show(ui, |ui| {
                    bar(ui, |ui| {
                        r_file = bar_menu(ui, "File", |ui| {
                            file_open = true;
                            let _ = item(ui, "Quit");
                        })
                        .rect;
                        r_view = bar_menu(ui, "View", |ui| {
                            view_open = true;
                            let _ = item(ui, "Settings");
                        })
                        .rect;
                    });
                });
            });
            out.textures_delta.clear();
            (r_file, r_view, file_open, view_open)
        };

        // Frame 0: layout to discover button rects.
        let (r_file, r_view, _, _) = run(egui::RawInput::default());

        // Frame 1 & 2: press & release on "File" to open it.
        let mut press = egui::RawInput::default();
        press.events.push(egui::Event::PointerMoved(r_file.center()));
        press.events.push(egui::Event::PointerButton {
            pos: r_file.center(),
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        });
        run(press);

        let mut release = egui::RawInput::default();
        release.events.push(egui::Event::PointerButton {
            pos: r_file.center(),
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        });
        run(release);
        let (_, _, file_open, _) = run(egui::RawInput::default());
        assert!(file_open, "File menu should be open after clicking");

        // Move mouse over "View" (no click!) -> should switch to View!
        let mut hover = egui::RawInput::default();
        hover.events.push(egui::Event::PointerMoved(r_view.center()));
        run(hover);
        let (_, _, file_open, view_open) = run(egui::RawInput::default());

        assert!(
            view_open && !file_open,
            "expected hovering View to switch open menu (file_open={file_open}, view_open={view_open})"
        );

        // Move mouse back left over "File" -> should switch back to File!
        let mut hover_back = egui::RawInput::default();
        hover_back.events.push(egui::Event::PointerMoved(r_file.center()));
        let (_, _, file_open, view_open) = run(hover_back);
        assert!(
            file_open && !view_open,
            "expected hovering back to File to switch immediately (file_open={file_open}, view_open={view_open})"
        );
    }
}
