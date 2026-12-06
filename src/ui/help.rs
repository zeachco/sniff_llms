//! The keymap modal: `?` opens it over the view, Esc closes it.

use crate::style::{CYAN, DIM};
use ratatui::layout::Rect;
use ratatui::style::Modifier;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph};

/// One line of the keymap: a key and what it does. An empty key is a heading;
/// an empty line separates two groups.
type Entry = (&'static str, &'static str);

/// The left column: the keys of the chat view.
const CHAT_KEYS: [Entry; 21] = [
    ("", "chats"),
    ("←/→", "select chat"),
    ("↑/↓", "scroll"),
    ("PgUp/PgDn", "page"),
    ("Home/End", "top / follow"),
    ("/", "filter chats"),
    ("n", "next running chat"),
    ("x", "close chat"),
    ("X", "clean finished"),
    ("m", "merge into left"),
    ("g", "group"),
    ("u", "ungroup"),
    ("t", "requests on/off"),
    ("s", "slot rows on/off"),
    ("d", "dump"),
    ("o", "open transcript"),
    ("c", "auto-clean on/off"),
    ("r", "rename"),
    ("R", "ai-name"),
    ("wheel", "scroll a pane"),
    ("click", "tab, timeline row"),
];

/// The right column: the keys of the stats view, then the keys of every view.
const STATS_KEYS: [Entry; 13] = [
    ("", "stats view"),
    ("S", "open or close"),
    ("click", "header: the same"),
    ("↑/↓", "pick a row"),
    ("Tab/←/→", "switch column"),
    ("Space/Enter", "select a model"),
    ("g", "model column"),
    ("PgUp/PgDn", "page the table"),
    ("Esc", "back to chats"),
    ("", ""),
    ("", "everywhere"),
    ("?", "this help"),
    ("q", "quit"),
];

/// Cells of the key part of a line.
const KEY_CELLS: usize = 9;
/// Cells of one column: the key, a space, and the longest description.
const COLUMN_CELLS: usize = 28;
/// Cells between the two columns, and between a column and the border.
const GAP_CELLS: usize = 1;

fn entry_spans((key, text): Entry) -> Vec<Span<'static>> {
    if key.is_empty() {
        let heading = format!("{text:<COLUMN_CELLS$}");
        return vec![Span::styled(heading, CYAN.add_modifier(Modifier::BOLD))];
    }
    let rest = COLUMN_CELLS - KEY_CELLS - 1;
    vec![
        Span::styled(format!("{key:<KEY_CELLS$} "), CYAN),
        Span::raw(format!("{text:<rest$}")),
    ]
}

/// The lines of the modal: the two columns side by side.
pub(crate) fn lines() -> Vec<Line<'static>> {
    let gap = " ".repeat(GAP_CELLS);
    (0..CHAT_KEYS.len().max(STATS_KEYS.len()))
        .map(|row| {
            let mut spans = vec![Span::raw(gap.clone())];
            spans.extend(entry_spans(CHAT_KEYS.get(row).copied().unwrap_or(("", ""))));
            spans.push(Span::raw(gap.clone()));
            spans.extend(entry_spans(STATS_KEYS.get(row).copied().unwrap_or(("", ""))));
            Line::from(spans)
        })
        .collect()
}

/// Draw the modal in the middle of `area`, over what is there. A terminal that
/// is too small clips it.
pub(crate) fn render(frame: &mut ratatui::Frame, area: Rect) {
    let lines = lines();
    let width = (2 * COLUMN_CELLS + 3 * GAP_CELLS + 2) as u16;
    let height = lines.len() as u16 + 2;
    let modal = Rect {
        x: area.x + area.width.saturating_sub(width) / 2,
        y: area.y + area.height.saturating_sub(height) / 2,
        width: width.min(area.width),
        height: height.min(area.height),
    };
    let block = Block::bordered()
        .title(" keys ")
        .title_bottom(Line::from(Span::styled(" Esc close ", DIM)).right_aligned());
    frame.render_widget(Clear, modal);
    frame.render_widget(Paragraph::new(lines).block(block), modal);
}
