//! The colour palette of the whole TUI.
//!
//! One place for the colours that several views reuse, so a theme change is one
//! file. Colours used by a single view stay in that view; `SegKind::color` stays
//! in `ui` too, because mapping a state to a colour is a different job from
//! owning the palette.

use ratatui::style::{Color, Style};

pub(crate) const DIM: Style = Style::new().fg(Color::DarkGray);
pub(crate) const GREEN: Style = Style::new().fg(Color::Green);
pub(crate) const RED: Style = Style::new().fg(Color::Red);
pub(crate) const CYAN: Style = Style::new().fg(Color::Cyan);
pub(crate) const YELLOW: Style = Style::new().fg(Color::Yellow);

/// Tool-call text. A `Color` and not a `Style`, because each caller picks its
/// own background and modifiers around it.
pub(crate) const TOOL_ORANGE: Color = Color::Rgb(255, 165, 0);
