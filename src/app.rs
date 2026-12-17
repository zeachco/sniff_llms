//! The application state: every open chat, the flows feeding them, and what
//! the user has selected.

mod encrypted;
mod filter;
mod ingest;
mod tabs;
mod threading;

use crate::chat::Chat;
use crate::addons::claudecode::ClaudeCode;
use crate::addons::codex::Codex;
use crate::flow::Flow;
use crate::addons::llamacpp::LlamaCpp;
use crate::addons::usage::Usage;
use crate::rate::Meter;
use ratatui::layout::Rect;
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

/// How far back the header's token rate looks. Short enough that a stopped
/// session stops moving the number, long enough that a stream of small chunks
/// does not make it flicker.
const RATE_WINDOW: Duration = Duration::from_secs(10);

/// Finish reasons auto-clean closes a session for, once the session is idle.
/// A session that is still streaming has no finish reason, so it is never
/// auto-cleaned.
const AUTO_CLEAN_REASONS: [&str; 3] = ["tool_calls", "stop", "end_turn"];

pub(crate) struct App {
    pub(crate) flows: HashMap<String, Flow>,
    pub(crate) chats: Vec<Chat>,
    pub(crate) selected: usize,
    pub(crate) ignored: HashSet<String>,
    pub(crate) status: String,
    /// When on, a session that finished with one of `AUTO_CLEAN_REASONS` is
    /// closed after the live-grace window. `c` toggles it.
    pub(crate) auto_clean: bool,
    pub(crate) rename: Option<String>,
    /// The tab filter: the tab bar shows only the chats that match this text.
    /// Empty means no filter.
    pub(crate) filter: String,
    /// The filter prompt is open and the keys edit `filter`.
    pub(crate) filter_edit: bool,
    /// The full keymap panel is shown instead of the status message.
    pub(crate) help: bool,
    /// Tab bar geometry for mouse events: the whole bar area and, per visible
    /// tab, its absolute column range and chat index.
    pub(crate) tab_area: Rect,
    pub(crate) tab_hits: Vec<(u16, u16, usize)>,
    /// Inner height of the body pane, so PgUp/PgDn page by one screen.
    pub(crate) body_rows: usize,
    /// First-turn id of the chat marked as a manual group parent.
    pub(crate) group_mark: Option<String>,
    /// Last frame's panel geometry and the timeline/body anchors of the
    /// selected chat, so mouse events can map to a timeline row or a body row.
    pub(crate) timeline_area: Rect,
    pub(crate) body_area: Rect,
    /// Timeline content row → flat segment index (None on turn separators).
    pub(crate) timeline_segments: Vec<Option<usize>>,
    /// Flat segment index → display row at which the segment's text starts in
    /// the body panel (after wrapping).
    pub(crate) body_anchors: Vec<usize>,
    /// Output tokens per second of every open chat that is not external, over
    /// `RATE_WINDOW`.
    rate: Meter,
    /// The same for each server endpoint the chats use.
    server_rates: HashMap<String, Meter>,
    /// The llama.cpp plugin: the servers the sessions talk to, and how many of
    /// their slots are busy.
    pub(crate) llamacpp: LlamaCpp,
    /// The Claude Code plugin: the encrypted sessions with the Anthropic API,
    /// their owning processes and their byte counts.
    pub(crate) claudecode: ClaudeCode,
    /// The Codex plugin: the OpenAI sessions, their owning processes and
    /// their rollout files on disk.
    pub(crate) codex: Codex,
    /// The usage plugin: the tokens llama.cpp logged per model and per hour,
    /// and the stats view that shows them.
    pub(crate) usage: Usage,
    /// Last frame's header area: a click on it opens the stats view.
    pub(crate) header_area: Rect,
    /// Last frame's stats view: the hitbox of each vertical tab.
    pub(crate) usage_tab_hits: Vec<(Rect, crate::addons::usage::Grain)>,
    /// The same for the model column: one hitbox per row, in row order.
    pub(crate) usage_model_hits: Vec<Rect>,
    /// Inner height of the table pane, so PgUp/PgDn page by one screen.
    pub(crate) usage_table_rows: usize,
    /// How far the table can scroll.
    pub(crate) usage_max_scroll: u16,
}

impl App {
    pub(crate) fn new() -> Self {
        Self {
            flows: HashMap::new(),
            chats: vec![],
            selected: 0,
            ignored: HashSet::new(),
            status: "waiting for traffic".into(),
            auto_clean: true,
            rename: None,
            filter: String::new(),
            filter_edit: false,
            help: false,
            tab_area: Rect::default(),
            tab_hits: Vec::new(),
            body_rows: 0,
            group_mark: None,
            timeline_area: Rect::default(),
            body_area: Rect::default(),
            timeline_segments: Vec::new(),
            body_anchors: Vec::new(),
            rate: Meter::new(RATE_WINDOW),
            server_rates: HashMap::new(),
            llamacpp: LlamaCpp::default(),
            claudecode: ClaudeCode::default(),
            codex: Codex::default(),
            usage: Usage::default(),
            header_area: Rect::default(),
            usage_tab_hits: Vec::new(),
            usage_model_hits: Vec::new(),
            usage_table_rows: 0,
            usage_max_scroll: 0,
        }
    }
    /// Index of the chat whose first turn has this id.
    fn index_of(&self, id: &str) -> Option<usize> {
        self.chats.iter().position(|c| c.id() == id)
    }
    /// Close each chat that finished with one of `AUTO_CLEAN_REASONS` and has
    /// been idle for the live-grace window, while `auto_clean` is on. The wait
    /// matters for a response that is not streamed: its one object is the
    /// first and the last, so closing at the finish reason would close the
    /// chat before it is ever drawn. It also keeps a chat that ended with
    /// `tool_calls` open for its next turn.
    pub(crate) fn auto_clean_finished(&mut self) {
        if !self.auto_clean {
            return;
        }
        let done: Vec<usize> = (0..self.chats.len())
            .rev()
            .filter(|&index| {
                let chat = &self.chats[index];
                chat.is_cleanable() && chat.finish().is_some_and(|f| AUTO_CLEAN_REASONS.contains(&f))
            })
            .collect();
        let Some(&last) = done.last() else {
            return;
        };
        self.status = match done.len() {
            1 => {
                let chat = &self.chats[last];
                format!("auto-cleaned {} ({})", chat.id(), chat.finish().unwrap_or_default())
            }
            count => format!("auto-cleaned {count} finished chats"),
        };
        for index in done {
            self.close_at(index);
        }
    }
    /// Estimated output tokens of every open chat that is not external: the
    /// header counts what this machine generates, not what a remote API does.
    fn output_tokens(&self) -> u64 {
        self.chats
            .iter()
            .filter(|chat| !chat.is_external())
            .map(Chat::out_tokens)
            .sum()
    }
    /// Fill in the backend a probe already proved. A stream names its backend
    /// only in its final chunk (llama.cpp's `timings`), so without this the
    /// stats pane would stay silent about it for the whole of a long stream.
    /// A marker seen on the wire still wins: this never overwrites one.
    pub(crate) fn apply_backend_verdicts(&mut self) {
        for chat in &mut self.chats {
            if chat.backend.is_some() {
                continue;
            }
            let Some(endpoint) = chat.server.as_deref() else {
                continue;
            };
            if self.llamacpp.is_llamacpp_endpoint(endpoint) {
                chat.backend = Some("llama.cpp".into());
            }
        }
    }
    /// Feed the throughput meters. Once per frame, so the header shows the mean
    /// over the window instead of the last frame's burst, and a chat that
    /// closed cannot make the rate go negative.
    pub(crate) fn sample_rates(&mut self, now: Instant) {
        self.rate.sample(self.output_tokens(), now);
        let mut by_server: HashMap<&str, u64> = HashMap::new();
        for chat in &self.chats {
            if let Some(endpoint) = chat.server.as_deref() {
                *by_server.entry(endpoint).or_default() += chat.out_tokens();
            }
        }
        for (endpoint, total) in by_server {
            self.server_rates
                .entry(endpoint.to_owned())
                .or_insert_with(|| Meter::new(RATE_WINDOW))
                .sample(total, now);
        }
    }
    /// Tokens per second the open sessions that are not external produce right
    /// now.
    pub(crate) fn rate(&self) -> f64 {
        self.rate.rate(Instant::now())
    }
    /// The same figure split into `cells` samples, oldest first: the header's
    /// graph.
    pub(crate) fn rate_history(&self, cells: usize) -> Vec<f64> {
        self.rate.history(cells, Instant::now())
    }
    /// Tokens per second of the sessions that use one server endpoint.
    pub(crate) fn server_rate(&self, endpoint: &str) -> f64 {
        self.server_rates
            .get(endpoint)
            .map_or(0.0, |meter| meter.rate(Instant::now()))
    }
    /// Output tokens counted since the program started, including the chats
    /// that have since been closed.
    pub(crate) fn tokens_seen(&self) -> u64 {
        self.rate.seen()
    }
}
