//! The tab bar: the window of tabs that fits, with overflow indicators, and
//! the column range of each visible tab so a mouse click can select it.

use crate::style::DIM;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

/// " │ " between tabs, and its width in character cells. The two must agree,
/// or the click hitboxes drift from the rendered tabs.
const SEP: &str = " │ ";
const SEP_W: usize = 3;

/// The tab line and, per visible tab, its `(start, end)` column range within
/// the line (content coordinates, 0-based) and its chat index.
pub(crate) fn build_tab_line(
    items: &[(String, Style)],
    selected: usize,
    available: usize,
) -> (Line<'static>, Vec<(usize, usize, usize)>) {
    let n = items.len();
    if n == 0 {
        return (Line::from(" no chats "), vec![]);
    }
    let (a, b) = visible_window(items, selected, available);
    let ind_text = |count: usize| format!(" +{count}");
    let mut spans: Vec<Span> = Vec::new();
    let mut hits: Vec<(usize, usize, usize)> = Vec::new();
    let mut col = 0usize;
    if a > 0 {
        spans.push(Span::styled(ind_text(a), DIM));
        spans.push(Span::raw(SEP));
        col += ind_text(a).chars().count() + SEP_W;
    }
    let sel_text = &items[selected.min(n - 1)].0;
    let mut first = true;
    for (offset, (text, style)) in items[a..b].iter().enumerate() {
        if !first {
            spans.push(Span::raw(SEP));
        }
        first = false;
        let style = if text == sel_text {
            style
                .add_modifier(Modifier::BOLD)
                .add_modifier(Modifier::UNDERLINED)
        } else {
            *style
        };
        spans.push(Span::styled(text.clone(), style));
        hits.push((col, col + text.chars().count(), a + offset));
        col += text.chars().count() + SEP_W;
    }
    if b < n {
        spans.push(Span::raw(SEP));
        spans.push(Span::styled(ind_text(n - b), DIM));
    }
    (Line::from(spans), hits)
}

/// The range `[a, b)` of tabs shown: the selected tab plus as many neighbours
/// as fit in `available` columns, counting the overflow indicators.
fn visible_window(items: &[(String, Style)], selected: usize, available: usize) -> (usize, usize) {
    let n = items.len();
    let widths: Vec<usize> = items.iter().map(|(t, _)| t.chars().count()).collect();
    let ind_width = |count: usize| format!(" +{count}").chars().count();
    let fits = |a: usize, b: usize| -> bool {
        let mut w = 0usize;
        if a > 0 {
            w += ind_width(a) + SEP_W;
        }
        w += widths[a..b].iter().sum::<usize>();
        w += SEP_W * (b - a - 1);
        if b < n {
            w += SEP_W + ind_width(n - b);
        }
        w <= available
    };
    let sel = selected.min(n - 1);
    let mut a = sel;
    let mut b = sel + 1;
    while b < n && fits(a, b + 1) {
        b += 1;
    }
    while a > 0 && fits(a - 1, b) {
        a -= 1;
    }
    (a, b)
}
