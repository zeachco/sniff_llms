//! The stats view: what the usage plugin counted, for the whole machine.
//!
//! It opens from the header (a click, or `S`) and takes the place of the chat
//! panes. On the left, one vertical tab per period length: month, week, day,
//! hour. On the right, the global figures and one table row per period.

use crate::addons::usage::{Grain, summary_lines, table_lines};
use crate::app::App;
use crate::style::{CYAN, DIM};
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::Modifier;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph};

/// Columns of the vertical tab pane, borders included.
const TABS_WIDTH: u16 = 11;

pub(crate) fn render(frame: &mut ratatui::Frame, app: &mut App, area: Rect) {
    let panes = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Length(TABS_WIDTH), Constraint::Min(1)])
        .split(area);
    render_tabs(frame, app, panes[0]);

    let summary = summary_lines(&mut app.usage);
    let table = table_lines(&app.usage.rows());
    let block = Block::bordered().title(format!(
        " llama.cpp usage · per {} · {} rows ",
        app.usage.grain.label(),
        table.len()
    ));
    let inner = block.inner(panes[1]);
    frame.render_widget(block, panes[1]);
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

/// The vertical tabs, and their hitboxes for the mouse.
fn render_tabs(frame: &mut ratatui::Frame, app: &mut App, area: Rect) {
    let lines: Vec<Line> = Grain::ALL
        .iter()
        .map(|grain| {
            if *grain == app.usage.grain {
                Line::from(Span::styled(
                    format!("▸ {}", grain.label()),
                    CYAN.add_modifier(Modifier::BOLD),
                ))
            } else {
                Line::from(Span::styled(format!("  {}", grain.label()), DIM))
            }
        })
        .collect();
    app.usage_tab_hits = Grain::ALL
        .iter()
        .enumerate()
        .map(|(row, grain)| {
            let hit = Rect {
                x: area.x,
                y: area.y + 1 + row as u16,
                width: area.width,
                height: 1,
            };
            (hit.intersection(area), *grain)
        })
        .collect();
    frame.render_widget(
        Paragraph::new(lines).block(Block::bordered().title(" per ")),
        area,
    );
}
