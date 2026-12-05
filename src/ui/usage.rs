//! The stats view: what the usage plugin counted, for the whole machine.
//!
//! It opens from the header (a click, or `S`) and takes the place of the chat
//! panes. On the left, one vertical tab per period length: hour, day, week,
//! month, forever. A second column has one row per model, then a row that
//! selects all the models and a row that selects no model. Space or Enter selects the
//! model under the cursor, or removes it from the selection. `g` hides or
//! shows this column. Tab gives the arrows to the other column.
//! On the right, the global figures and one table row per period, the
//! newest first. The table scrolls: the wheel and Home/End move it a few
//! rows or to the ends, and PgUp/PgDn move it by one screen of its height.
//! The whole history (forever) is one row per year.

use crate::addons::usage::{Column, Grain, MODEL_NAME_MAX, summary_lines, table_lines};
use crate::app::App;
use crate::style::{CYAN, DIM};
use crate::text::middle_elide;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph};

/// Columns of the period pane, borders included.
const PERIOD_WIDTH: u16 = 15;
/// Columns a tab pane adds to its longest label: the marker, the borders, and
/// three empty columns on the right.
const TAB_EXTRA: usize = 7;
/// The two last rows of the model column.
const SELECT_ALL: &str = "select all";
const SELECT_NONE: &str = "select none";

pub(crate) fn render(frame: &mut ratatui::Frame, app: &mut App, area: Rect) {
    let names = app.usage.models();
    let models = app.usage.by_model.then(|| model_tabs(app, &names));
    let model_width = models.as_ref().map_or(0, |tabs| {
        let longest = tabs.iter().map(|(label, _)| label.chars().count()).max();
        (longest.unwrap_or(0) + TAB_EXTRA) as u16
    });
    let panes = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Length(PERIOD_WIDTH),
            Constraint::Length(model_width),
            Constraint::Min(1),
        ])
        .split(area);

    // A column shows that it has the arrows only when there are two columns.
    let focus = app.usage.by_model.then_some(app.usage.focus);
    let grain = app.usage.grain;
    let periods: Vec<(String, bool)> = Grain::ALL
        .iter()
        .map(|tab| (tab.label().to_owned(), *tab == grain))
        .collect();
    // In the period column the cursor is the selection.
    let cursor = Grain::ALL.iter().position(|tab| *tab == grain);
    let focused = focus == Some(Column::Period);
    let hits = render_tabs(frame, panes[0], " period ", focused, &periods, cursor);
    app.usage_tab_hits = hits.into_iter().zip(Grain::ALL).collect();
    app.usage_model_hits = match models {
        Some(tabs) => {
            let cursor = Some(app.usage.model_cursor);
            let focused = focus == Some(Column::Model);
            render_tabs(frame, panes[1], " model ", focused, &tabs, cursor)
        }
        None => Vec::new(),
    };

    let summary = summary_lines(&mut app.usage);
    let selected = app.usage.selected();
    let table = table_lines(&app.usage.rows(), selected.len() != 1);
    let model = match selected.as_slice() {
        _ if app.usage.off.is_empty() => "all models".to_owned(),
        [] => "no model".to_owned(),
        [model] => middle_elide(model, MODEL_NAME_MAX),
        many => format!("{} models", many.len()),
    };
    let block = Block::bordered().title(format!(
        " llama.cpp usage · {} · {model} · {} rows ",
        app.usage.grain.heading(),
        table.len()
    ));
    let inner = block.inner(panes[2]);
    frame.render_widget(block, panes[2]);
    // The global lines stay in place; only the table scrolls. One empty row
    // separates them.
    let parts = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(summary.len() as u16 + 1), Constraint::Min(0)])
        .split(inner);
    frame.render_widget(Paragraph::new(summary), parts[0]);
    app.usage_table_rows = parts[1].height as usize;
    app.usage_max_scroll = table
        .len()
        .saturating_sub(parts[1].height as usize)
        .min(u16::MAX as usize) as u16;
    app.usage.scroll = app.usage.scroll.min(app.usage_max_scroll);
    frame.render_widget(Paragraph::new(table).scroll((app.usage.scroll, 0)), parts[1]);
}

/// The rows of the model column: each model in alphabetical order with its
/// check box, then the row that selects all and the row that selects none.
/// The flag of a row is true when its model is selected.
fn model_tabs(app: &App, names: &[String]) -> Vec<(String, bool)> {
    let mut tabs: Vec<(String, bool)> = names
        .iter()
        .map(|model| {
            let on = !app.usage.off.contains(model);
            let mark = if on { 'x' } else { ' ' };
            (format!("[{mark}] {}", middle_elide(model, MODEL_NAME_MAX)), on)
        })
        .collect();
    tabs.push((SELECT_ALL.to_owned(), false));
    tabs.push((SELECT_NONE.to_owned(), false));
    tabs
}

/// One column of vertical tabs: a label and a selected flag for each row.
/// `cursor` is the row with the marker. Returns the hitbox of each row for
/// the mouse. The border of the focused column has the color of a selected
/// row.
fn render_tabs(
    frame: &mut ratatui::Frame,
    area: Rect,
    title: &str,
    focused: bool,
    tabs: &[(String, bool)],
    cursor: Option<usize>,
) -> Vec<Rect> {
    let lines: Vec<Line> = tabs
        .iter()
        .enumerate()
        .map(|(row, (label, selected))| {
            let marker = if cursor == Some(row) { '▸' } else { ' ' };
            let style = if *selected {
                CYAN.add_modifier(Modifier::BOLD)
            } else {
                DIM
            };
            Line::from(Span::styled(format!("{marker} {label}"), style))
        })
        .collect();
    let border = if focused { CYAN } else { Style::new() };
    frame.render_widget(
        Paragraph::new(lines).block(Block::bordered().title(title).border_style(border)),
        area,
    );
    (0..tabs.len())
        .map(|row| {
            let hit = Rect {
                x: area.x,
                y: area.y.saturating_add(1 + row as u16),
                width: area.width,
                height: 1,
            };
            hit.intersection(area)
        })
        .collect()
}
