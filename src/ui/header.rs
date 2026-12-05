//! The top header: what all the captured sessions produce right now, and the
//! llama.cpp plugin's rows underneath it.
//!
//! One row each, always trimmed to the terminal width: a wrapped header would
//! push the tab bar down and make the layout jump on every new chat.

use crate::app::App;
use crate::addons::llamacpp::{slot_bar, sparkline};
use crate::rate::format_rate;
use crate::style::{CYAN, DIM, GREEN, YELLOW};
use crate::text::human_count;
use ratatui::style::Modifier;
use ratatui::text::{Line, Span};

/// Cells of the throughput graph. Small enough that the rate, the session
/// counts and the slot summary share one row on an 80-column terminal; on a
/// narrow one the tail of the row is clipped rather than wrapped.
const RATE_GRAPH_CELLS: usize = 20;

/// The header: the total token rate of every session, then the plugin's slot
/// rows unless the user hid them with `s`.
pub(crate) fn lines(app: &App, width: usize) -> Vec<Line<'static>> {
    let mut lines = vec![throughput_line(app)];
    if app.llamacpp.show {
        lines.extend(app.llamacpp.rows(&mut |endpoint| app.server_rate(endpoint)));
    }
    lines.into_iter().map(|line| fit(line, width)).collect()
}

/// The first row: total tokens per second across the sessions that are not
/// external (see `Chat::is_external`), its graph, how
/// many sessions are live, and the llama.cpp slot summary.
fn throughput_line(app: &App) -> Line<'static> {
    let running = app.chats.iter().filter(|chat| chat.is_running()).count();
    let mut spans = vec![
        Span::styled(" ⚡ ", YELLOW),
        Span::styled(format_rate(app.rate()), YELLOW.add_modifier(Modifier::BOLD)),
        Span::styled(
            format!(
                " {}",
                sparkline(&app.rate_history(RATE_GRAPH_CELLS), RATE_GRAPH_CELLS)
            ),
            CYAN,
        ),
        Span::styled(
            if running > 0 {
                format!("  {running} running")
            } else {
                "  idle".to_owned()
            },
            if running > 0 { GREEN } else { DIM },
        ),
        Span::styled(format!(" · {} sessions", app.chats.len()), DIM),
    ];
    if let Some((busy, total)) = app.llamacpp.slots() {
        spans.push(Span::styled(
            format!(" · llama.cpp {}", slot_bar(busy, total)),
            if busy > 0 { GREEN } else { DIM },
        ));
        let servers = app.llamacpp.servers();
        let on = if servers > 1 {
            format!(" slots on {servers} servers")
        } else {
            " slots".to_owned()
        };
        spans.push(Span::styled(format!(" {busy}/{total}{on}"), DIM));
    }
    let seen = app.tokens_seen();
    if seen > 0 {
        spans.push(Span::styled(
            format!(" · {} tokens out", human_count(seen)),
            DIM,
        ));
    }
    // The stats view opens from this row, so the row names the key.
    spans.push(Span::styled(
        " · S stats",
        if app.usage.open { CYAN } else { DIM },
    ));
    Line::from(spans)
}

/// Trim a line to `width` cells: spans that no longer fit are dropped and the
/// one that straddles the edge is clipped.
fn fit(line: Line<'static>, width: usize) -> Line<'static> {
    let mut kept: Vec<Span<'static>> = Vec::new();
    let mut used = 0usize;
    for span in line.spans {
        let width_of_span = span.width();
        if used + width_of_span <= width {
            used += width_of_span;
            kept.push(span);
            continue;
        }
        if width > used {
            let clipped: String = span.content.chars().take(width - used).collect();
            kept.push(Span::styled(clipped, span.style));
        }
        break;
    }
    Line::from(kept)
}
