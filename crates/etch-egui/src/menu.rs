//! Traditional desktop-style full-row menu styling, `&`-prefixed mnemonics, `Alt` accelerators,
//! and keyboard navigation for top menu bars, submenus, and context menus.

mod mnemonic;

use egui::containers::menu::{MenuConfig, MenuState, SubMenu, SubMenuButton};
use egui::{
    Color32, CornerRadius, FontId, Id, Key, Modifiers, Pos2, Rect, Response, Sense, Stroke,
    TextStyle, Ui, UiKind, UiStackInfo, Vec2, WidgetText,
};

use self::mnemonic::ParsedLabel;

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
const SUBMENU_ARROW_W: f32 = 12.0;

#[derive(Clone, Copy)]
enum Leading {
    None,
    /// Blank gutter matching `Check` / `Radio` width so submenu rows align with checkable rows.
    Indent,
    Check(bool),
    Radio(bool),
}

#[derive(Clone, Copy)]
enum Trailing<'a> {
    None,
    Shortcut(&'a str),
    SubmenuArrow,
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
const MENU_BAR_FRAME_KEY: &str = "etch_menu_bar_frame";

#[derive(Clone, Copy)]
struct MenuBarItem {
    id: Id,
    rect: Rect,
    mnemonic: Option<Key>,
}

#[derive(Clone, Default)]
struct MenuBarState {
    open_id: Option<Id>,
    items: Vec<MenuBarItem>,
    focused_is_submenu: bool,
}

#[derive(Clone, Copy, Default)]
struct MenuBarFrame {
    /// True while `Alt` is held or any menu-bar menu is open (underlines mnemonic letters).
    show_underlines: bool,
    /// True when a top-level menu was just opened/switched by keyboard this frame, so the newly
    /// opened dropdown won't immediately consume the same key as an in-menu mnemonic.
    opened_this_frame: bool,
}

/// Renders the top menu bar with traditional desktop hover-to-switch behavior, `&`-prefixed
/// `Alt+<key>` mnemonics, and `Left`/`Right` keyboard menu switching.
pub fn bar(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui)) {
    let ctx = ui.ctx().clone();
    let state_id = Id::NULL.with(MENU_BAR_STATE_KEY);
    let collector_id = Id::NULL.with(MENU_BAR_COLLECTOR_KEY);
    let frame_id = Id::NULL.with(MENU_BAR_FRAME_KEY);

    let mut state = ctx
        .data(|d| d.get_temp::<MenuBarState>(state_id))
        .unwrap_or_default();

    if let Some(open_id) = state.open_id
        && !egui::Popup::is_id_open(&ctx, open_id)
    {
        state.open_id = None;
    }

    let mut opened_this_frame = false;

    // 1. Alt+<letter> opens the matching top-level menu (`consume_key(Modifiers::ALT, ..)` requires
    //    exact Alt with no Ctrl/Command, so AltGr is never hijacked).
    let alt_only = ctx.input(|i| i.modifiers.alt && !i.modifiers.ctrl && !i.modifiers.command);
    for item in &state.items {
        let Some(key) = item.mnemonic else {
            continue;
        };
        if ctx.input_mut(|i| i.consume_key(Modifiers::ALT, key)) {
            open_bar_menu(&ctx, &mut state.open_id, item.id);
            opened_this_frame = true;
            break;
        }
    }

    // 2. Left / Right arrows switch between sibling top-level menus when no nested submenu is open.
    if !opened_this_frame
        && let Some(open_id) = state.open_id
        && is_deepest_menu(&ctx, open_id)
        && state.items.len() > 1
        && let Some(cur_idx) = state.items.iter().position(|it| it.id == open_id)
    {
        let switch_dir = if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::ArrowLeft)) {
            Some(-1isize)
        } else if !state.focused_is_submenu
            && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::ArrowRight))
        {
            Some(1isize)
        } else {
            None
        };
        if let Some(delta) = switch_dir {
            let len = state.items.len() as isize;
            let next_idx = (cur_idx as isize + delta).rem_euclid(len) as usize;
            let next_id = state.items[next_idx].id;
            open_bar_menu(&ctx, &mut state.open_id, next_id);
            opened_this_frame = true;
        }
    }

    // 3. Hovering a sibling top-level menu while one is already open switches immediately (0-frame lag).
    if !opened_this_frame
        && let Some(open_id) = state.open_id
        && egui::Popup::is_id_open(&ctx, open_id)
        && !ctx.egui_is_using_pointer()
        && let Some(ptr) = ctx.pointer_hover_pos()
        && let Some(hovered) = state.items.iter().find(|it| it.rect.contains(ptr))
        && hovered.id != open_id
    {
        egui::Popup::close_id(&ctx, open_id);
        egui::Popup::open_id(&ctx, hovered.id);
        state.open_id = Some(hovered.id);
        ctx.request_repaint();
    }

    let frame = MenuBarFrame {
        show_underlines: alt_only || state.open_id.is_some(),
        opened_this_frame,
    };

    ctx.data_mut(|d| {
        d.insert_temp(frame_id, frame);
        d.insert_temp(
            collector_id,
            MenuBarState {
                open_id: None,
                items: Vec::with_capacity(8),
                focused_is_submenu: false,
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

fn open_bar_menu(ctx: &egui::Context, current_open: &mut Option<Id>, target_id: Id) {
    if let Some(prev) = *current_open
        && prev != target_id
    {
        egui::Popup::close_id(ctx, prev);
    }
    // Surrender focus from any unrelated text input so arrow/mnemonic keys belong to the menu.
    ctx.memory_mut(|mem| {
        if let Some(focused) = mem.focused() {
            mem.surrender_focus(focused);
        }
    });
    egui::Popup::open_id(ctx, target_id);
    *current_open = Some(target_id);
    ctx.request_repaint();
}

fn bar_frame_state(ctx: &egui::Context) -> MenuBarFrame {
    ctx.data(|d| d.get_temp::<MenuBarFrame>(Id::NULL.with(MENU_BAR_FRAME_KEY)))
        .unwrap_or_default()
}

fn is_deepest_menu(ctx: &egui::Context, menu_id: Id) -> bool {
    MenuState::from_id(ctx, menu_id, |state| state.open_item.is_none())
}

/// Returns true while any top-level menu in [`bar`] is open. Applications can use this to
/// suppress canvas or global single-key hotkeys during keyboard menu navigation.
pub fn is_open(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<MenuBarState>(Id::NULL.with(MENU_BAR_STATE_KEY)))
        .and_then(|s| s.open_id)
        .is_some_and(|id| egui::Popup::is_id_open(ctx, id))
}

/// Renders a top-level menu inside [`bar`] that switches on hover while any sibling menu is open,
/// and opens on `Alt+<mnemonic>` when `label` contains a `&`-prefixed mnemonic (e.g. `"&File"`).
pub fn bar_menu(ui: &mut Ui, label: &str, add_contents: impl FnOnce(&mut Ui)) -> Response {
    let ctx = ui.ctx().clone();
    let parsed = ParsedLabel::parse(label);
    let popup_id = ui.make_persistent_id(("menu_bar_popup", &parsed.display));
    let is_open = egui::Popup::is_id_open(&ctx, popup_id);
    let frame = bar_frame_state(&ctx);

    let font = TextStyle::Button.resolve(ui.style());
    let text_color = if is_open {
        MENU_TEXT_HOVER
    } else {
        ui.visuals().text_color()
    };
    let job = parsed.layout_job(font, text_color, frame.show_underlines);

    let mut btn = egui::Button::new(job);
    if is_open {
        btn = btn.fill(MENU_OPEN_BG);
    }
    let response = ui.add(btn);

    let mut config = MenuConfig::find(ui);
    config.close_behavior = egui::PopupCloseBehavior::CloseOnClickOutside;

    egui::Popup::menu(&response)
        .id(popup_id)
        .close_behavior(config.close_behavior)
        .info(UiStackInfo::new(UiKind::Menu).with_tag_value(MenuConfig::MENU_CONFIG_TAG, config))
        .show(|ui| {
            apply_menu_style(ui);
            add_contents(ui);
        });

    let now_open = egui::Popup::is_id_open(&ctx, popup_id);
    let collector_id = Id::NULL.with(MENU_BAR_COLLECTOR_KEY);
    ctx.data_mut(|d| {
        let entry = d.get_temp_mut_or_default::<MenuBarState>(collector_id);
        entry.items.push(MenuBarItem {
            id: popup_id,
            rect: response.rect,
            mnemonic: parsed.key,
        });
        if now_open {
            entry.open_id = Some(popup_id);
        }
    });

    response
}

/// Renders a nested submenu with traditional full-row styling and `&`-prefixed mnemonic support.
pub fn submenu(ui: &mut Ui, label: impl Into<WidgetText>, add_contents: impl FnOnce(&mut Ui)) {
    let widget_text: WidgetText = label.into();
    submenu_row(ui, widget_text.text(), Leading::None, add_contents);
}

/// Renders a nested submenu whose label aligns with checkable rows in the same menu, with
/// `&`-prefixed mnemonic support.
pub fn submenu_indented(ui: &mut Ui, label: &str, add_contents: impl FnOnce(&mut Ui)) {
    submenu_row(ui, label, Leading::Indent, add_contents);
}

fn submenu_row(
    ui: &mut Ui,
    label: &str,
    leading: Leading,
    add_contents: impl FnOnce(&mut Ui),
) {
    let next_id = ui.next_auto_id();
    let sub_id = SubMenu::id_from_widget_id(next_id);
    let is_open = MenuState::from_ui(ui, |state, _| state.open_item == Some(sub_id));

    let response = row_inner(
        ui,
        label,
        RowOptions {
            trailing: Trailing::SubmenuArrow,
            leading,
            enabled: true,
            custom_fg: None,
            is_submenu_open: is_open,
        },
    );

    if response.has_focus() {
        let collector_id = Id::NULL.with(MENU_BAR_COLLECTOR_KEY);
        ui.ctx().data_mut(|d| {
            d.get_temp_mut_or_default::<MenuBarState>(collector_id)
                .focused_is_submenu = true;
        });
    }

    SubMenu::default().show(ui, &response, |ui| {
        apply_menu_style(ui);
        add_contents(ui);
    });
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

/// Full-row menu item with a right-aligned shortcut and no leading gutter.
pub fn item_shortcut(ui: &mut Ui, label: &str, shortcut: &str) -> Response {
    row(ui, label, shortcut, Leading::None, true, None)
}

/// Full-row menu item that can be disabled, with a right-aligned shortcut and no leading gutter.
pub fn item_enabled_shortcut(ui: &mut Ui, enabled: bool, label: &str, shortcut: &str) -> Response {
    row(ui, label, shortcut, Leading::None, enabled, None)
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

#[derive(Clone, Copy)]
struct RowOptions<'a> {
    trailing: Trailing<'a>,
    leading: Leading,
    enabled: bool,
    custom_fg: Option<Color32>,
    is_submenu_open: bool,
}

fn row(
    ui: &mut Ui,
    label: &str,
    shortcut: &str,
    leading: Leading,
    enabled: bool,
    custom_fg: Option<Color32>,
) -> Response {
    let trailing = if shortcut.is_empty() {
        Trailing::None
    } else {
        Trailing::Shortcut(shortcut)
    };
    row_inner(
        ui,
        label,
        RowOptions {
            trailing,
            leading,
            enabled,
            custom_fg,
            is_submenu_open: false,
        },
    )
}

fn row_inner(ui: &mut Ui, label: &str, opts: RowOptions<'_>) -> Response {
    let RowOptions {
        trailing,
        leading,
        enabled,
        custom_fg,
        is_submenu_open,
    } = opts;
    let font = FontId::proportional(13.0);
    let shortcut_font = FontId::monospace(11.5);
    let parsed = ParsedLabel::parse(label);
    let frame = bar_frame_state(ui.ctx());
    let show_underlines =
        frame.show_underlines || ui.ctx().input(|i| i.modifiers.alt && !i.modifiers.ctrl);

    let has_gutter = !matches!(leading, Leading::None);
    let gutter = if has_gutter { GUTTER_W } else { 0.0 };

    let painter = ui.painter();
    let label_measure = painter.layout_no_wrap(parsed.display.clone(), font.clone(), MENU_TEXT);
    let trailing_w = match trailing {
        Trailing::None => 0.0,
        Trailing::Shortcut(shortcut) => {
            let sg = painter.layout_no_wrap(shortcut.to_owned(), shortcut_font.clone(), MENU_SHORTCUT);
            SHORTCUT_GAP + sg.size().x
        }
        Trailing::SubmenuArrow => SHORTCUT_GAP + SUBMENU_ARROW_W,
    };

    let min_w = PAD_X + gutter + label_measure.size().x + trailing_w + PAD_X;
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
    let (rect, mut response) = ui.allocate_exact_size(Vec2::new(row_w, row_h), sense);

    // Activate enabled rows via their `&`-mnemonic key when this popup is the deepest open menu.
    if enabled
        && !ui.is_sizing_pass()
        && !frame.opened_this_frame
        && let Some(key) = parsed.key
        && is_deepest_menu(ui.ctx(), ui.layer_id().id)
        && ui.memory(|m| m.allows_interaction(ui.layer_id()))
        && !ui.ctx().text_edit_focused()
    {
        let triggered = ui.ctx().input_mut(|i| {
            i.consume_key(Modifiers::NONE, key) || i.consume_key(Modifiers::ALT, key)
        });
        if triggered {
            response
                .flags
                .set(egui::response::Flags::FAKE_PRIMARY_CLICKED, true);
            ui.ctx().request_repaint();
        }
    }

    if ui.is_rect_visible(rect) {
        let hovered = enabled && (response.hovered() || response.has_focus());
        let active = enabled && response.is_pointer_button_down_on();
        let bg = if active {
            MENU_ACTIVE_BG
        } else if hovered {
            MENU_HOVER_BG
        } else if is_submenu_open {
            MENU_OPEN_BG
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
        } else if hovered || is_submenu_open {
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

        // Primary label with optional mnemonic underline.
        let label_job = parsed.layout_job(font, fg, show_underlines);
        let label_galley = ui.painter().layout_job(label_job);
        ui.painter().galley(
            Pos2::new(x_left + gutter, cy - label_galley.size().y * 0.5),
            label_galley,
            fg,
        );

        // Optional right-aligned shortcut or submenu chevron.
        match trailing {
            Trailing::None => {}
            Trailing::Shortcut(shortcut) => {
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
            Trailing::SubmenuArrow => {
                let arrow_rect = Rect::from_center_size(
                    Pos2::new(rect.right() - PAD_X - SUBMENU_ARROW_W * 0.5, cy),
                    Vec2::splat(SUBMENU_ARROW_W),
                );
                let arrow_color = if hovered || is_submenu_open {
                    MENU_TEXT_HOVER
                } else {
                    MENU_SHORTCUT
                };
                ui.painter()
                    .add(SubMenuButton::arrow_shape(arrow_rect, arrow_color));
            }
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

    fn key_event(key: Key, modifiers: Modifiers) -> egui::Event {
        egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers,
        }
    }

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
                        r_file = bar_menu(ui, "&File", |ui| {
                            file_open = true;
                            let _ = item(ui, "&Quit");
                        })
                        .rect;
                        r_view = bar_menu(ui, "&View", |ui| {
                            view_open = true;
                            let _ = item(ui, "&Settings");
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

    #[test]
    fn alt_mnemonics_open_menus_switch_with_arrows_and_trigger_items() {
        let ctx = egui::Context::default();

        let run = |input: egui::RawInput| {
            let mut file_open = false;
            let mut view_open = false;
            let mut quit_clicked = false;
            let mut settings_clicked = false;
            let mut out = ctx.run_ui(input, |ui| {
                egui::Panel::top("menu bar").show(ui, |ui| {
                    bar(ui, |ui| {
                        bar_menu(ui, "&File", |ui| {
                            file_open = true;
                            if item(ui, "&Quit").clicked() {
                                quit_clicked = true;
                                ui.close();
                            }
                        });
                        bar_menu(ui, "&View", |ui| {
                            view_open = true;
                            if item(ui, "&Settings").clicked() {
                                settings_clicked = true;
                                ui.close();
                            }
                        });
                    });
                });
            });
            out.textures_delta.clear();
            (file_open, view_open, quit_clicked, settings_clicked)
        };

        // Frame 0: discover top-level menu mnemonics.
        let (file_open, view_open, _, _) = run(egui::RawInput::default());
        assert!(!file_open && !view_open);

        // Alt+F opens File (and does not trigger any item on the opening frame).
        let mut alt_f = egui::RawInput::default();
        alt_f.events.push(key_event(Key::F, Modifiers::ALT));
        let (file_open, view_open, quit_clicked, _) = run(alt_f);
        assert!(file_open && !view_open && !quit_clicked, "Alt+F should open File");

        // ArrowRight switches from File to View.
        let mut right = egui::RawInput::default();
        right.events.push(key_event(Key::ArrowRight, Modifiers::NONE));
        let (file_open, view_open, _, _) = run(right);
        assert!(!file_open && view_open, "ArrowRight should switch to View");

        // Pressing 'S' while View is open activates "&Settings".
        let mut press_s = egui::RawInput::default();
        press_s.events.push(key_event(Key::S, Modifiers::NONE));
        let (_, _, _, settings_clicked) = run(press_s);
        assert!(settings_clicked, "Mnemonic 'S' should trigger Settings inside View");

        // After ui.close(), View should be closed on next frame.
        let (file_open, view_open, _, _) = run(egui::RawInput::default());
        assert!(!file_open && !view_open, "Menu should close after mnemonic action");

        // Alt+F then 'Q' triggers "&Quit".
        let mut alt_f2 = egui::RawInput::default();
        alt_f2.events.push(key_event(Key::F, Modifiers::ALT));
        run(alt_f2);
        let mut press_q = egui::RawInput::default();
        press_q.events.push(key_event(Key::Q, Modifiers::NONE));
        let (_, _, quit_clicked, _) = run(press_q);
        assert!(quit_clicked, "Mnemonic 'Q' should trigger Quit inside File");
    }

    #[test]
    fn nested_submenu_opens_by_mnemonic_and_isolates_parent_mnemonics() {
        let ctx = egui::Context::default();

        let run = |input: egui::RawInput| {
            let mut sub_open = false;
            let mut parent_t_clicked = false;
            let mut child_t_clicked = false;
            let mut out = ctx.run_ui(input, |ui| {
                egui::Panel::top("menu bar").show(ui, |ui| {
                    bar(ui, |ui| {
                        bar_menu(ui, "&Layers", |ui| {
                            if item(ui, "&Trails").clicked() {
                                parent_t_clicked = true;
                            }
                            submenu_indented(ui, "&Color Mode", |ui| {
                                sub_open = true;
                                if item(ui, "&Tacview").clicked() {
                                    child_t_clicked = true;
                                    ui.close();
                                }
                            });
                        });
                    });
                });
            });
            out.textures_delta.clear();
            (sub_open, parent_t_clicked, child_t_clicked)
        };

        // Frame 0: discover bar mnemonics.
        run(egui::RawInput::default());

        // Alt+L opens Layers.
        let mut alt_l = egui::RawInput::default();
        alt_l.events.push(key_event(Key::L, Modifiers::ALT));
        run(alt_l);

        // Pressing 'C' opens the "&Color Mode" submenu.
        let mut press_c = egui::RawInput::default();
        press_c.events.push(key_event(Key::C, Modifiers::NONE));
        let (sub_open, _, _) = run(press_c);
        assert!(sub_open, "Mnemonic 'C' should open nested submenu");

        // Pressing 'T' while submenu is open activates child "&Tacview", NOT parent "&Trails".
        let mut press_t = egui::RawInput::default();
        press_t.events.push(key_event(Key::T, Modifiers::NONE));
        let (_, parent_t_clicked, child_t_clicked) = run(press_t);
        assert!(
            child_t_clicked && !parent_t_clicked,
            "Child submenu should receive 'T' without firing parent item (parent={parent_t_clicked}, child={child_t_clicked})"
        );
    }
}
