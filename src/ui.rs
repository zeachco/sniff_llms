//! Drawing the terminal UI.

pub(crate) mod body;
pub(crate) mod header;
pub(crate) mod help;
pub(crate) mod tab_bar;
pub(crate) mod timeline;
pub(crate) mod usage;

use crate::app::App;
use crate::chat::Chat;
use crate::chat::turn::SegKind;
use crate::style::{DIM, TOOL_ORANGE};
use crate::text::middle_elide;
use crate::transcript::stats_text;
use crate::ui::body::{render_body, segment_anchor_rows, wrapped_total};
use crate::ui::tab_bar::build_tab_line;
use crate::ui::timeline::{keep_row_visible, timeline_body, Timeline};
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Paragraph, Wrap};

impl SegKind {
    fn color(self) -> Color {
        match self {
            SegKind::Thinking => Color::DarkGray,
            SegKind::Answer => Color::White,
            SegKind::Tool => TOOL_ORANGE,
            SegKind::Encrypted => Color::Magenta,
        }
    }
}

impl Chat {
    /// Color of the last generated thing, for the tab bar.
    pub(crate) fn state_color(&self) -> Color {
        self.last()
            .segments
            .last()
            .map_or(Color::Green, |s| s.kind.color())
    }
}

/// Columns (or rows) a bordered block spends on its two borders.
const BORDER_CELLS: u16 = 2;

const TAB_LABEL_MAX_CHARS: usize = 22;

pub(crate) fn draw(frame: &mut ratatui::Frame, app: &mut App) {
    // The header is the metrics row: the token rate of every session at once,
    // and one row per loaded llama.cpp model while the plugin is shown (`s`
    // toggles those rows). It is built before the split because it reserves the
    // rows it takes.
    let areas_width = frame.area().width;
    // A chat can arrive, change or close between two keys. This keeps the
    // selection on a chat the filter keeps, whatever changed.
    app.select_visible();
    let header_lines = header::lines(app, areas_width as usize);
    // The stats view is for the whole machine, not for one chat: it takes the
    // rows of the tab bar too.
    let tab_bar = if app.usage.open { 0 } else { TAB_BAR_ROWS };
    let areas = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(header_lines.len() as u16),
            Constraint::Length(tab_bar),
            Constraint::Min(1),
            Constraint::Length(STATUS_ROWS),
        ])
        .split(frame.area());
    frame.render_widget(Paragraph::new(Text::from(header_lines)), areas[0]);
    app.header_area = areas[0];
    if app.usage.open {
        // The stats view takes the place of the tab bar and of the chat
        // panes. No tab is on the screen, so no click can select one.
        app.tab_area = Rect::default();
        app.tab_hits.clear();
        usage::render(frame, app, areas[2]);
        render_footer(frame, app, areas[3]);
        render_help(frame, app);
        return;
    }
    render_tab_bar(frame, app, areas[1]);
    let timeline_width = (areas[2].width / 3).clamp(24, 36);
    let content = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Length(timeline_width), Constraint::Min(1)])
        .split(areas[2]);
    render_chat_panes(frame, app, &content);
    render_footer(frame, app, areas[3]);
    render_help(frame, app);
}

/// The keymap modal, over the whole view, while it is open.
fn render_help(frame: &mut ratatui::Frame, app: &App) {
    if app.help {
        help::render(frame, frame.area());
    }
}

/// The tab bar: one item per chat the filter keeps, its line and hitboxes
/// recorded for mouse events, and the bordered block that renders it.
fn render_tab_bar(frame: &mut ratatui::Frame, app: &mut App, area: Rect) {
    let visible = app.visible();
    let items: Vec<(String, Style)> = visible
        .iter()
        .map(|&index| {
            let c = &app.chats[index];
            // Tab color tracks the last generated thing: orange for a tool
            // call, gray for thinking, white for an answer.
            let marker = if c.finish().is_none() { "●" } else { "✓" };
            let label = c.name.clone().unwrap_or_else(|| c.id().to_owned());
            let prefix = if c.parent.is_some() { "↳ " } else { "" };
            (
                format!(
                    " {prefix}{} {} ",
                    middle_elide(&label, TAB_LABEL_MAX_CHARS),
                    marker
                ),
                Style::default().fg(c.state_color()),
            )
        })
        .collect();
    let width = area.width.saturating_sub(BORDER_CELLS) as usize;
    // `draw` keeps the selection on a visible chat, so the position is
    // `None` only when the filter keeps no chat.
    let selected = visible.iter().position(|&index| index == app.selected);
    let (tab_line, tab_hits) = if items.is_empty() && !app.chats.is_empty() {
        (Line::from(" no chat matches the filter "), vec![])
    } else {
        build_tab_line(&items, selected.unwrap_or(0), width)
    };
    app.tab_area = area;
    app.tab_hits = tab_hits
        .into_iter()
        .map(|(start, end, index)| {
            // The line renders inside the block border.
            (
                start as u16 + area.x + 1,
                end as u16 + area.x + 1,
                visible[index],
            )
        })
        .collect();
    // The running count lives in the header, above this bar.
    let title = if app.filter.trim().is_empty() {
        " llama.cpp conversations ".to_owned()
    } else {
        format!(
            " llama.cpp conversations · filter: {} · {}/{} ",
            app.filter.trim(),
            visible.len(),
            app.chats.len()
        )
    };
    frame.render_widget(
        Paragraph::new(tab_line).block(Block::bordered().title(title)),
        area,
    );
}

/// The footer: the status line.
fn render_footer(frame: &mut ratatui::Frame, app: &mut App, area: Rect) {
    frame.render_widget(Paragraph::new(status_bar(app, area.width)), area);
}

/// Render the timeline/stats/body panes for the selected chat, and record the
/// pane geometry for mouse events. If the filter keeps no chat, the panes show
/// the same empty state as when no chat was captured.
fn render_chat_panes(frame: &mut ratatui::Frame, app: &mut App, content: &[Rect]) {
    let shown = app.shown();
    if let Some(c) = shown.and_then(|index| app.chats.get_mut(index)) {
        let stats = stats_text(c);
        let stats_height = stats
            .lines()
            .count()
            .saturating_add(BORDER_CELLS as usize)
            .min(u16::MAX as usize) as u16;
        let details = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(stats_height), Constraint::Min(1)])
            .split(content[1]);
        frame.render_widget(
            Paragraph::new(stats).block(Block::bordered().title(" stats ")),
            details[0],
        );
        let body = render_body(c);
        app.body_rows = details[1].height.saturating_sub(BORDER_CELLS) as usize;
        let (timeline, anchors) = scroll_state(c, &body, details[1], content[0]);
        frame.render_widget(
            Paragraph::new(timeline.text)
                .block(Block::bordered().title(" timeline "))
                .scroll((c.timeline_scroll, 0)),
            content[0],
        );
        frame.render_widget(
            Paragraph::new(body)
                .block(Block::bordered().title(body_title(c)))
                .wrap(Wrap { trim: false })
                .scroll((c.scroll, 0)),
            details[1],
        );
        // Keep the geometry and anchors for mouse events.
        app.timeline_area = content[0];
        app.body_area = details[1];
        app.timeline_segments = timeline.segments;
        app.body_anchors = anchors;
    } else {
        app.timeline_area = Rect::default();
        app.body_area = Rect::default();
        app.body_rows = 0;
        app.timeline_segments.clear();
        app.body_anchors.clear();
        frame.render_widget(
            Paragraph::new("(no chat)").block(Block::bordered().title(" timeline ")),
            content[0],
        );
        let message = if app.chats.is_empty() {
            "No conversations captured yet."
        } else {
            "No chat matches the filter."
        };
        frame.render_widget(
            Paragraph::new(message).block(Block::bordered()),
            content[1],
        );
    }
}

/// The scroll state of both panes for this frame: the body's range from its
/// wrapped rows, and the timeline's active entry with its underline position.
/// The body wraps at its inner width, so the range is measured in wrapped
/// display rows, not logical lines. Following pins the body to the end and
/// keeps the timeline underline on the active entry; wheel scrolling moves it
/// until the next snap.
fn scroll_state(
    c: &mut Chat,
    body: &Text<'static>,
    body_area: Rect,
    timeline_area: Rect,
) -> (Timeline, Vec<usize>) {
    let inner_width = body_area.width.saturating_sub(BORDER_CELLS) as usize;
    let visible = body_area.height.saturating_sub(BORDER_CELLS) as usize;
    let max = wrapped_total(&body.lines, inner_width)
        .saturating_sub(visible)
        .min(u16::MAX as usize) as u16;
    if c.follow {
        c.scroll = max
    }
    // The entry whose anchor starts the visible area is the scroll position
    // marker of the timeline.
    let anchors = segment_anchor_rows(c, body, inner_width as u16);
    let top = c.scroll.min(max) as usize;
    let active = anchors.iter().rposition(|&anchor| anchor <= top);
    let timeline = timeline_body(c, active);
    // The timeline follows the active entry while the body follows the
    // stream, so the underline never leaves the pane; wheel scrolling moves
    // it until the next snap.
    let tl_visible = timeline_area.height.saturating_sub(BORDER_CELLS) as usize;
    let tl_max = timeline.segments.len().saturating_sub(tl_visible) as u16;
    if c.follow
        && let Some(row) = active
    {
        c.timeline_scroll = keep_row_visible(row, tl_visible, tl_max);
    }
    c.timeline_scroll = c.timeline_scroll.min(tl_max);
    (timeline, anchors)
}

/// The body title: model, chunk count, state — plus a `paused` marker, because
/// a scrolled-back body stops moving without any other cue.
fn body_title(c: &Chat) -> Line<'static> {
    let mut title = vec![Span::raw(format!(
        " {} | {} chunks | {} ",
        c.model,
        c.chunks(),
        c.finish().unwrap_or("streaming")
    ))];
    if !c.follow {
        title.push(Span::styled(
            " paused ",
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ));
    }
    Line::from(title)
}

/// Rows the bordered tab bar block always takes.
const TAB_BAR_ROWS: u16 = 3;
/// Rows the footer takes: the status line only.
const STATUS_ROWS: u16 = 1;

/// The footer: the rename editor or the filter prompt when active, the status
/// message otherwise. The message gets the whole width, so long paths and ids
/// are not truncated on narrow terminals.
pub(crate) fn status_bar(app: &App, width: u16) -> Text<'static> {
    if let Some(buf) = app.rename.as_ref() {
        return Text::from(Line::from(vec![
            Span::styled(
                " rename ",
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(" {buf} ")),
            Span::styled("│ Enter=save  Esc=cancel", DIM),
        ]));
    }
    if app.filter_edit {
        return Text::from(Line::from(vec![
            Span::styled(
                " filter ",
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(" {} ", app.filter)),
            Span::styled("│ name, id, model, client or backend · Enter=keep  Esc=clear", DIM),
        ]));
    }
    // The stats view names its own keys: Space selects a model, `g` hides or
    // shows the model column.
    let hint = if app.usage.open {
        " Space select · g models · Tab column · Esc back · ? keys"
    } else {
        " ? keys"
    };
    let status = format!(" {}", app.status);
    let pad = width.saturating_sub((status.chars().count() + hint.chars().count()) as u16);
    let mut line = vec![Span::raw(status)];
    if pad > 0 {
        line.push(Span::raw(" ".repeat(pad as usize)));
    }
    line.push(Span::styled(hint, DIM));
    Text::from(Line::from(line))
}
