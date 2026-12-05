//! The stats view: what the usage plugin counted, for the whole machine.
//!
//! It opens from the header (a click, or `S`) and takes the place of the chat
//! panes. On the left, one vertical tab per period length: hour, day, week,
//! month, all time. A second column has one vertical tab per model, then a tab
//! for all models. `g` hides or shows this column. In each column the tab that filters least is last.
//! On the right, the global figures and one table row per period.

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
/// The last tab of the model column: no model filter.
const ALL_MODELS: &str = "all models";

pub(crate) fn render(frame: &mut ratatui::Frame, app: &mut App, area: Rect) {
    let models = app.usage.by_model.then(|| model_tabs(app));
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
    let periods: Vec<(String, Grain)> = Grain::ALL
        .iter()
        .map(|grain| (grain.label().to_owned(), *grain))
        .collect();
    let grain = app.usage.grain;
    app.usage_tab_hits = render_tabs(
        frame,
        panes[0],
        " period ",
        focus == Some(Column::Period),
        &periods,
        &grain,
    );
    app.usage_model_hits = match models {
        Some(tabs) => {
            let model = app.usage.model.clone();
            let focused = focus == Some(Column::Model);
            render_tabs(frame, panes[1], " model ", focused, &tabs, &model)
        }
        None => Vec::new(),
    };

    let summary = summary_lines(&mut app.usage);
    let table = table_lines(&app.usage.rows(), app.usage.model.is_none());
    let model = match app.usage.model.as_deref() {
        Some(model) => middle_elide(model, MODEL_NAME_MAX),
        None => ALL_MODELS.to_owned(),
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
    app.usage_rows = parts[1].height;
    app.usage_max_scroll = table
        .len()
        .saturating_sub(parts[1].height as usize)
        .min(u16::MAX as usize) as u16;
    app.usage.scroll = app.usage.scroll.min(app.usage_max_scroll);
    frame.render_widget(Paragraph::new(table).scroll((app.usage.scroll, 0)), parts[1]);
}

/// The tabs of the model column: each model in alphabetical order, then all
/// models.
fn model_tabs(app: &mut App) -> Vec<(String, Option<String>)> {
    let mut tabs: Vec<(String, Option<String>)> = app
        .usage
        .models()
        .into_iter()
        .map(|model| (middle_elide(&model, MODEL_NAME_MAX), Some(model)))
        .collect();
    tabs.push((ALL_MODELS.to_owned(), None));
    tabs
}

/// One column of vertical tabs. Returns the hitbox of each tab for the mouse.
/// The border of the focused column has the color of the selected tab.
fn render_tabs<T: Clone + PartialEq>(
    frame: &mut ratatui::Frame,
    area: Rect,
    title: &str,
    focused: bool,
    tabs: &[(String, T)],
    selected: &T,
) -> Vec<(Rect, T)> {
    let lines: Vec<Line> = tabs
        .iter()
        .map(|(label, value)| {
            if value == selected {
                Line::from(Span::styled(
                    format!("▸ {label}"),
                    CYAN.add_modifier(Modifier::BOLD),
                ))
            } else {
                Line::from(Span::styled(format!("  {label}"), DIM))
            }
        })
        .collect();
    let border = if focused { CYAN } else { Style::new() };
    frame.render_widget(
        Paragraph::new(lines).block(Block::bordered().title(title).border_style(border)),
        area,
    );
    tabs.iter()
        .enumerate()
        .map(|(row, (_, value))| {
            let hit = Rect {
                x: area.x,
                y: area.y.saturating_add(1 + row as u16),
                width: area.width,
                height: 1,
            };
            (hit.intersection(area), value.clone())
        })
        .collect()
}
