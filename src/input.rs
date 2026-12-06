//! Keyboard and mouse handling.

use crate::addons::usage::Column;
use crate::app::App;
use crate::namer::{NameResult, name_prompt, run_namer};
use crossterm::event::{Event, KeyCode, KeyEventKind, MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Position;
use std::sync::mpsc;
use std::{env, thread};

/// Handle one terminal event. Returns false when the app should quit.
/// Rows the body moves per mouse-wheel notch.
const WHEEL_ROWS: u16 = 3;

/// One screen minus one row, so a page up leaves the previous bottom line in
/// view.
fn page_size(rows: usize) -> u16 {
    rows.saturating_sub(1).min(u16::MAX as usize) as u16
}

fn handle_mouse(app: &mut App, mouse: MouseEvent) {
    let at = Position {
        x: mouse.column,
        y: mouse.row,
    };
    match mouse.kind {
        // A click on the header opens the stats view, and closes it again.
        MouseEventKind::Down(MouseButton::Left) if app.header_area.contains(at) => {
            app.usage.toggle();
        }
        // A click on the tab bar selects that chat, and leaves the stats view.
        MouseEventKind::Down(MouseButton::Left) if app.tab_area.contains(at) => {
            if let Some((_, _, index)) = app
                .tab_hits
                .iter()
                .find(|(start, end, _)| at.x >= *start && at.x < *end)
            {
                app.selected = *index;
                app.usage.open = false;
            }
        }
        // The stats view covers the chat panes, so their areas are stale
        // while it is open: the events below this arm must not see them.
        _ if app.usage.open => handle_usage_mouse(app, mouse.kind, at),
        // A click on the timeline jumps the body to that segment.
        MouseEventKind::Down(MouseButton::Left) if app.timeline_area.contains(at) => {
            let row = (mouse.row as usize).saturating_sub(app.timeline_area.y as usize + 1);
            if let Some(&Some(flat)) = app.timeline_segments.get(row)
                && let Some(&anchor) = app.body_anchors.get(flat)
                && let Some(c) = app.chats.get_mut(app.selected)
            {
                c.follow = false;
                c.scroll = anchor.min(u16::MAX as usize) as u16;
            }
        }
        // The wheel over the body scrolls it.
        MouseEventKind::ScrollUp if app.body_area.contains(at) => {
            if let Some(c) = app.chats.get_mut(app.selected) {
                c.scroll_up(WHEEL_ROWS);
            }
        }
        MouseEventKind::ScrollDown if app.body_area.contains(at) => {
            if let Some(c) = app.chats.get_mut(app.selected) {
                c.scroll_down(WHEEL_ROWS);
            }
        }
        // The wheel over the timeline scrolls it.
        MouseEventKind::ScrollUp if app.timeline_area.contains(at) => {
            if let Some(c) = app.chats.get_mut(app.selected) {
                c.timeline_scroll = c.timeline_scroll.saturating_sub(WHEEL_ROWS);
            }
        }
        MouseEventKind::ScrollDown if app.timeline_area.contains(at) => {
            if let Some(c) = app.chats.get_mut(app.selected) {
                c.timeline_scroll = c.timeline_scroll.saturating_add(WHEEL_ROWS);
            }
        }
        _ => {}
    }
}

/// The mouse over the stats view: a click selects a period, or uses a row of
/// the model column as Space does. The wheel scrolls the table.
fn handle_usage_mouse(app: &mut App, kind: MouseEventKind, at: Position) {
    match kind {
        MouseEventKind::Down(MouseButton::Left) => {
            if let Some((_, grain)) = app.usage_tab_hits.iter().find(|(hit, _)| hit.contains(at)) {
                app.usage.select(*grain);
                app.usage.focus(Column::Period);
            } else if let Some(row) = app.usage_model_hits.iter().position(|hit| hit.contains(at))
            {
                app.usage.pick_model_row(row);
                app.usage.focus(Column::Model);
            }
        }
        MouseEventKind::ScrollUp => scroll_usage(app, false, WHEEL_ROWS),
        MouseEventKind::ScrollDown => scroll_usage(app, true, WHEEL_ROWS),
        _ => {}
    }
}

/// Move the table of the stats view, inside the range the last frame measured.
fn scroll_usage(app: &mut App, down: bool, rows: u16) {
    app.usage.scroll = if down {
        app.usage.scroll.saturating_add(rows).min(app.usage_max_scroll)
    } else {
        app.usage.scroll.saturating_sub(rows)
    };
}

/// Keys while the stats view is open: `g` shows the model column, Tab and the
/// left and right arrows pick a column, the up and down arrows pick a row in
/// it, Space or Enter selects the model under the cursor or removes it from the
/// selection, PgUp/PgDn page the table by one screen of its height, the wheel
/// scrolls a few rows, Home/End go to the ends, and Esc goes back to the chats.
fn handle_usage_key(app: &mut App, code: KeyCode) {
    match code {
        KeyCode::Up => app.usage.step(false),
        KeyCode::Down => app.usage.step(true),
        KeyCode::Left => app.usage.focus(Column::Period),
        KeyCode::Right => app.usage.focus(Column::Model),
        KeyCode::Tab | KeyCode::BackTab => app.usage.switch_column(),
        KeyCode::Char(' ') | KeyCode::Enter => app.usage.pick(),
        KeyCode::Char('g') => app.usage.toggle_models(),
        KeyCode::PageUp => scroll_usage(app, false, page_size(app.usage_table_rows)),
        KeyCode::PageDown => scroll_usage(app, true, page_size(app.usage_table_rows)),
        KeyCode::Home => app.usage.scroll = 0,
        KeyCode::End => app.usage.scroll = app.usage_max_scroll,
        KeyCode::Esc | KeyCode::Char('S') => app.usage.open = false,
        KeyCode::Char('?') => app.help = !app.help,
        _ => {}
    }
}

/// Keys while the rename prompt is open.
fn handle_rename_key(app: &mut App, code: KeyCode) {
    let Some(buf) = app.rename.as_mut() else {
        return;
    };
    match code {
        KeyCode::Char(c) => buf.push(c),
        KeyCode::Backspace => {
            buf.pop();
        }
        KeyCode::Enter => app.rename_commit(),
        KeyCode::Esc => {
            app.rename = None;
            app.status = "rename cancelled".into();
        }
        _ => {}
    }
}

/// Keys while the filter prompt is open. Each change applies at once, so the
/// tab bar narrows while the user types. The arrows still move between the
/// chats that are left.
fn handle_filter_key(app: &mut App, code: KeyCode) {
    match code {
        KeyCode::Char(c) => app.filter.push(c),
        KeyCode::Backspace => {
            app.filter.pop();
        }
        KeyCode::Enter => {
            app.filter_edit = false;
            app.status = if app.filter.trim().is_empty() {
                "no filter".into()
            } else {
                format!("filter: {} · Esc clears", app.filter.trim())
            };
        }
        KeyCode::Esc => app.clear_filter(),
        _ => handle_navigation(app, code),
    }
    app.select_visible();
}

/// Ask the local model for a name; the answer comes back on `name_tx`.
fn start_ai_naming(app: &mut App, name_tx: &mpsc::Sender<NameResult>) {
    let Some(c) = app.chats.get(app.selected) else {
        app.status = "no chat to name".into();
        return;
    };
    let prompt = name_prompt(c);
    let id = c.id().to_owned();
    let model = env::var("SNIFF_NAMER").unwrap_or_else(|_| "gemma4:e2b".into());
    let tx = name_tx.clone();
    app.status = format!("ai-naming with {model}…");
    thread::spawn(move || {
        let res = run_namer(&model, &prompt);
        let _ = tx.send((id, res));
    });
}

/// Chat selection and body scrolling: the arrows, Home/End and page up/down.
fn handle_navigation(app: &mut App, code: KeyCode) {
    match code {
        KeyCode::Left => app.step(false),
        KeyCode::Right => app.step(true),
        KeyCode::Up => {
            if let Some(c) = app.chats.get_mut(app.selected) {
                c.scroll_up(1)
            }
        }
        KeyCode::Down => {
            if let Some(c) = app.chats.get_mut(app.selected) {
                c.scroll_down(1)
            }
        }
        KeyCode::End => {
            if let Some(c) = app.chats.get_mut(app.selected) {
                c.follow = true
            }
        }
        KeyCode::Home => {
            if let Some(c) = app.chats.get_mut(app.selected) {
                c.follow = false;
                c.scroll = 0;
            }
        }
        // One screen per notch, measured from the body pane's own height.
        KeyCode::PageUp => {
            if let Some(c) = app.chats.get_mut(app.selected) {
                c.scroll_up(page_size(app.body_rows));
            }
        }
        KeyCode::PageDown => {
            if let Some(c) = app.chats.get_mut(app.selected) {
                c.scroll_down(page_size(app.body_rows));
            }
        }
        _ => {}
    }
}

/// Panels and views: the help panel, the tab filter, the next running chat,
/// the request toggle, the stats view, and the llama.cpp slot rows in the header.
fn handle_view_toggle(app: &mut App, code: KeyCode) {
    match code {
        KeyCode::Char('?') => app.help = !app.help,
        // `/` opens the filter prompt with the current filter, so the user
        // can refine it. Esc removes the filter.
        KeyCode::Char('/') => app.filter_edit = true,
        KeyCode::Esc if !app.filter.is_empty() => app.clear_filter(),
        KeyCode::Char('n') => app.next_running(),
        KeyCode::Char('t') => app.toggle_requests(),
        KeyCode::Char('S') => app.usage.toggle(),
        // The header's llama.cpp rows: which model sits on which server, and
        // how many of its slots are busy.
        KeyCode::Char('s') => {
            app.llamacpp.show = !app.llamacpp.show;
            app.status = if app.llamacpp.show {
                "llama.cpp slot rows on".into()
            } else {
                "llama.cpp slot rows off".into()
            }
        }
        _ => {}
    }
}

/// What happens to a chat: close, clean, merge, group, ungroup, dump,
/// auto-clean, rename, and ask the local model for a name.
fn handle_chat_command(app: &mut App, code: KeyCode, name_tx: &mpsc::Sender<NameResult>) {
    match code {
        KeyCode::Char('x') => app.close(),
        KeyCode::Char('X') => app.clean_done(),
        KeyCode::Char('m') => app.merge_prev(),
        KeyCode::Char('g') => app.group(),
        KeyCode::Char('u') => app.ungroup(),
        KeyCode::Char('d') => app.dump(),
        KeyCode::Char('o') => app.open_transcript(),
        KeyCode::Char('c') => {
            app.auto_clean = !app.auto_clean;
            app.status = if app.auto_clean {
                "auto-clean: on".into()
            } else {
                "auto-clean: off".into()
            };
        }
        KeyCode::Char('r') => {
            if app.chats.is_empty() {
                app.status = "no chat to rename".into()
            } else {
                app.rename = Some(String::new());
                app.status = "rename".into()
            }
        }
        KeyCode::Char('R') => start_ai_naming(app, name_tx),
        _ => {}
    }
}

/// Returns false when the user quits.
pub(crate) fn handle_event(
    app: &mut App,
    event: Event,
    name_tx: &mpsc::Sender<NameResult>,
) -> bool {
    let code = match event {
        // The keymap modal covers the view: the mouse must not reach it.
        Event::Mouse(_) if app.help => return true,
        Event::Mouse(mouse) => {
            handle_mouse(app, mouse);
            return true;
        }
        Event::Key(k) if k.kind == KeyEventKind::Press => k.code,
        _ => return true,
    };
    // The keymap modal takes every key. Esc closes it, and so does `?`.
    if app.help {
        if matches!(code, KeyCode::Esc | KeyCode::Char('?')) {
            app.help = false;
        }
        return true;
    }
    if app.rename.is_some() {
        handle_rename_key(app, code);
        return true;
    }
    if app.filter_edit {
        handle_filter_key(app, code);
        return true;
    }
    if code == KeyCode::Char('q') {
        return false;
    }
    if app.usage.open {
        handle_usage_key(app, code);
        return true;
    }
    // If the filter keeps no chat, the panes are empty. The selection is then
    // a hidden chat, so only the view keys work: no key may scroll, close or
    // rename a chat the user cannot see.
    let hidden = !app.chats.is_empty() && app.shown().is_none();
    handle_view_toggle(app, code);
    if hidden {
        return true;
    }
    handle_navigation(app, code);
    handle_chat_command(app, code, name_tx);
    true
}
