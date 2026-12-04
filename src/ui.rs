//! Drawing the terminal UI.

pub(crate) mod body;
pub(crate) mod header;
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

/// The keymap shown by the `?` panel; one wrap-friendly line.
const HELP_TEXT: &str = " ←/→ chat · / filter · n next running · ↑/↓ scroll · PgUp/PgDn page · Home top · End follow · wheel body or timeline · click a tab or timeline row · x close · X clean finished · m merge into left · g group · u ungroup · t requests on/off · s llama.cpp slots on/off · S or click the header: usage stats (↑/↓ period, Esc back) · d dump · o open transcript · a auto-clean · r rename · R ai-name · ? help · q quit ";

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
    // The keymap panel takes as many bottom rows as the wrapped help text
    // needs; the status message has the single row otherwise.
    let help = if app.help { help_rows(areas_width) } else { STATUS_ROWS };
    let areas = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(header_lines.len() as u16),
            Constraint::Length(TAB_BAR_ROWS),
            Constraint::Min(1),
            Constraint::Length(help),
        ])
        .split(frame.area());
    frame.render_widget(Paragraph::new(Text::from(header_lines)), areas[0]);
    app.header_area = areas[0];
    render_tab_bar(frame, app, areas[1]);
    if app.usage.open {
        // The stats view takes the place of the chat panes.
        usage::render(frame, app, areas[2]);
        render_footer(frame, app, areas[3]);
        return;
    }
    let timeline_width = (areas[2].width / 3).clamp(24, 36);
    let content = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Length(timeline_width), Constraint::Min(1)])
        .split(areas[2]);
    render_chat_panes(frame, app, &content);
    render_footer(frame, app, areas[3]);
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

/// The footer: the status line, wrapped while the keymap panel is open.
fn render_footer(frame: &mut ratatui::Frame, app: &mut App, area: Rect) {
    let status = Paragraph::new(status_bar(app, area.width));
    let status = if app.help {
        status.wrap(Wrap { trim: false })
    } else {
        status
    };
    frame.render_widget(status, area);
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

/// Rows the keymap panel needs at this width. The help text is one long line
/// that wraps, so a narrow terminal needs more rows for it. Seven at most: below
/// that the tail of the keymap is clipped rather than squeezing the body away.
/// Rows the bordered tab bar block always takes.
const TAB_BAR_ROWS: u16 = 3;
/// Rows the footer takes while the help panel is closed: the status line only.
const STATUS_ROWS: u16 = 1;
/// Narrowest width the wrap math assumes: below it the panel is already at its
/// minimum, so the tail of the keymap is clipped.
const HELP_MIN_WIDTH: usize = 20;
/// Most rows the keymap panel may take; beyond that the body would starve.
const HELP_MAX_ROWS: usize = 7;
/// Fewest rows the keymap panel takes, even for a wide terminal.
const HELP_MIN_ROWS: usize = 2;

fn help_rows(width: u16) -> u16 {
    let width = usize::from(width.max(HELP_MIN_WIDTH as u16));
    let mut rows = 1usize;
    let mut used = 0usize;
    for word in HELP_TEXT.split(' ') {
        let word = word.chars().count();
        // A word starts a new row when it no longer fits behind a space.
        let gap = usize::from(used > 0);
        if used > 0 && used + gap + word > width {
            rows += 1;
            used = word;
        } else {
            used += gap + word;
        }
    }
    let clamped = rows.clamp(HELP_MIN_ROWS, HELP_MAX_ROWS);
    u16::try_from(clamped).unwrap_or(HELP_MAX_ROWS as u16)
}

/// The footer: the rename editor or the filter prompt when active, the keymap
/// while the help is open, the status message otherwise. The message gets the whole width when
/// the help is closed, so long paths and ids are not truncated on narrow
/// terminals; when the help is open the footer grows to `help_rows` rows.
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
    if app.help {
        return Text::from(Line::from(Span::raw(HELP_TEXT)));
    }
    let hint = " ? keys";
    let status = format!(" {}", app.status);
    let pad = width.saturating_sub((status.chars().count() + hint.chars().count()) as u16);
    let mut line = vec![Span::raw(status)];
    if pad > 0 {
        line.push(Span::raw(" ".repeat(pad as usize)));
    }
    line.push(Span::styled(hint, DIM));
    Text::from(Line::from(line))
}
