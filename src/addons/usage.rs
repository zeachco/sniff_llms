//! The llama.cpp usage plugin.
//!
//! llama.cpp keeps no total of the tokens it has produced. Its log does: each
//! finished request prints a `print_timing` block with the prompt tokens it
//! evaluated and the tokens it generated, and a router prints which model it
//! started on which port. This module reads that log from the systemd journal
//! (Linux with systemd), adds the tokens up per model and per hour, and keeps
//! the totals in a file, because the journal deletes its oldest entries.
//!
//! Where there is no journal (macOS), the journal reader fails at once and the
//! totals come from the server's `/metrics` counters instead: the llama.cpp
//! plugin polls them and reports the tokens each poll added. Two limits follow
//! from that source: the metrics cannot count requests, so the request column
//! stays empty, and the tokens produced while the program was not running are
//! not counted.
//!
//! The journal is read with `journalctl`, on its own thread: the whole history
//! once, then only the new entries. Nothing is asked of the server.
//!
//! The counts are what the server measured, with one limit: prompt tokens that
//! the server took from its prompt cache were not evaluated and are not in the
//! log.

use crate::style::{CYAN, DIM, YELLOW};
use crate::text::{human_count, middle_elide};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};
use std::{env, fs, thread};

/// The systemd user unit whose journal is read. `SNIFF_USAGE_UNIT` replaces it.
const DEFAULT_UNIT: &str = "llama-router.service";
/// How often the journal is asked for new entries.
const POLL_INTERVAL: Duration = Duration::from_secs(15);
/// How often changed totals are written to the store.
const SAVE_INTERVAL: Duration = Duration::from_secs(30);
/// Characters of an hour key: `2026-12-04T17`.
const HOUR_KEY_CHARS: usize = 13;
/// The model name of a server that is not a router: its log has no port.
const SINGLE_SERVER: &str = "llama-server";
/// The one bucket every model the router could not name lands in. Older builds
/// labelled each of them by its port, `port 33435`, which split the traffic of
/// all the unnamed models into one row per port.
const UNKNOWN_MODEL: &str = "unknown";
/// Cells of the bar that compares the periods of the table.
const BAR_CELLS: usize = 10;
/// Models named on one table row; the others are in the row total only.
const ROW_MODELS: usize = 3;
/// Longest model name on a table row before it is middle-elided.
pub(crate) const MODEL_NAME_MAX: usize = 24;
/// Hours in a mean month: 365.25 days / 12.
const MONTH_HOURS: f64 = 730.5;

// ------------------------------------------------------------------- counts

/// What the server measured for a group of requests.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Counts {
    pub(crate) requests: u64,
    /// Prompt tokens the server evaluated. Cached prompt tokens are not here.
    pub(crate) prompt: u64,
    pub(crate) generated: u64,
}

impl Counts {
    fn add(&mut self, other: Counts) {
        self.requests += other.requests;
        self.prompt += other.prompt;
        self.generated += other.generated;
    }
}

/// One measurement from the log: the local hour, the model, and the counts.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Sample {
    pub(crate) hour: String,
    pub(crate) model: String,
    pub(crate) counts: Counts,
}

/// What the reader thread reports.
pub(crate) enum Message {
    Sample(Sample),
    /// Tokens a poll of the server's `/metrics` added. The llama.cpp plugin
    /// sends these; they are folded only while the journal is down.
    Metrics(Sample),
    /// The journal cannot be read. The sentence is for the panel.
    Failed(String),
}

/// Totals per (hour, model). The hour is the local hour of the journal line,
/// `2026-12-04T17`, so the keys sort by time.
pub(crate) type Hours = BTreeMap<(String, String), Counts>;

// ------------------------------------------------------------------ parsing

/// Reads journal lines in order. It remembers which model a router started on
/// which port, because the timing lines carry only the port.
#[derive(Default)]
pub(crate) struct Parser {
    ports: HashMap<String, String>,
}

impl Parser {
    /// One line of `journalctl -o short-iso`. Returns a sample for the two
    /// timing lines that end a request; `None` for every other line.
    pub(crate) fn line(&mut self, line: &str) -> Option<Sample> {
        let (stamp, _) = line.split_once(' ')?;
        let hour = hour_key(stamp)?;
        let (_, message) = line.split_once("]: ")?;
        if let Some((name, port)) = spawned_model(message) {
            self.ports.insert(port.to_owned(), name.to_owned());
            return None;
        }
        let (port, message) = port_prefix(message);
        let tokens = timing_tokens(message)?;
        let model = match port {
            Some(port) => self.ports.get(port).cloned().unwrap_or_else(|| {
                UNKNOWN_MODEL.to_owned()
            }),
            None => SINGLE_SERVER.to_owned(),
        };
        let counts = if message.contains("prompt eval time") {
            Counts {
                prompt: tokens,
                ..Counts::default()
            }
        } else {
            Counts {
                requests: 1,
                generated: tokens,
                ..Counts::default()
            }
        };
        Some(Sample {
            hour,
            model,
            counts,
        })
    }
}

/// `2026-12-04T17:22:24-05:00` into `2026-12-04T17`. `None` when the text is
/// not a timestamp, which also drops the notes `journalctl` prints.
fn hour_key(stamp: &str) -> Option<String> {
    let key = stamp.get(..HOUR_KEY_CHARS)?;
    let shape_ok = key.char_indices().all(|(at, c)| match at {
        4 | 7 => c == '-',
        10 => c == 'T',
        _ => c.is_ascii_digit(),
    });
    shape_ok.then(|| key.to_owned())
}

/// The local hour key of this moment, `2026-12-04T17`, the shape the journal
/// lines carry. The metrics samples have no timestamp of their own, so they
/// take the hour they were counted in.
pub(crate) fn now_hour() -> String {
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|since| since.as_secs() as i64)
        .unwrap_or_default();
    // `localtime_r` fills the buffer the caller owns. The struct is read once
    // here, on the UI thread, so no other code touches the same buffer.
    let mut broken = std::mem::MaybeUninit::<libc::tm>::uninit();
    let filled = unsafe { libc::localtime_r(&seconds, broken.as_mut_ptr()) };
    let (year, month, day, hour) = if filled.is_null() {
        // A broken clock: fall back to the UTC date of the epoch seconds.
        let (year, month, day) = civil_from_days(seconds.div_euclid(86_400));
        (year, month, day, seconds.rem_euclid(86_400) / 3600)
    } else {
        let broken = unsafe { broken.assume_init() };
        (
            broken.tm_year as i64 + 1900,
            broken.tm_mon as i64 + 1,
            broken.tm_mday as i64,
            broken.tm_hour as i64,
        )
    };
    format!("{year:04}-{month:02}-{day:02}T{hour:02}")
}

/// The router's `spawning server instance with name=<model> on port <port>`.
fn spawned_model(message: &str) -> Option<(&str, &str)> {
    let (_, rest) = message.split_once("spawning server instance with name=")?;
    let (name, port) = rest.rsplit_once(" on port ")?;
    let port = port.trim();
    (!name.is_empty() && port.parse::<u16>().is_ok()).then_some((name, port))
}

/// A router prefixes the lines of a model's server with `[port] `.
fn port_prefix(message: &str) -> (Option<&str>, &str) {
    if let Some(rest) = message.strip_prefix('[')
        && let Some((port, rest)) = rest.split_once("] ")
        && port.parse::<u16>().is_ok()
    {
        return (Some(port), rest);
    }
    (None, message)
}

/// The token count of `… eval time = 60549.07 ms / 493 tokens (…`. The
/// progress lines (`prompt processing, n_tokens = …`) have no `eval time`.
fn timing_tokens(message: &str) -> Option<u64> {
    if !message.contains("print_timing") {
        return None;
    }
    let (_, rest) = message.split_once("eval time =")?;
    let (_, rest) = rest.split_once(" ms /")?;
    let mut words = rest.split_whitespace();
    let tokens = words.next()?.parse().ok()?;
    (words.next()? == "tokens").then_some(tokens)
}

// ---------------------------------------------------------------- the store

/// Where the totals are kept: `$XDG_STATE_HOME/sniff-llms/usage.tsv`, or the
/// same under `~/.local/state`.
pub(crate) fn default_store() -> Option<PathBuf> {
    let state = match env::var_os("XDG_STATE_HOME") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => PathBuf::from(env::var_os("HOME")?).join(".local/state"),
    };
    Some(state.join("sniff-llms").join("usage.tsv"))
}

/// The store as text: one `hour model requests prompt generated` line per
/// total, tab-separated.
pub(crate) fn store_text(hours: &Hours) -> String {
    let mut out = String::new();
    for ((hour, model), counts) in hours {
        let model = model.replace(['\t', '\n'], " ");
        out.push_str(&format!(
            "{hour}\t{model}\t{}\t{}\t{}\n",
            counts.requests, counts.prompt, counts.generated
        ));
    }
    out
}

/// The opposite of `store_text`. A line that does not parse is skipped.
pub(crate) fn parse_store(text: &str) -> Hours {
    let mut hours = Hours::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split('\t').collect();
        let [hour, model, requests, prompt, generated] = fields[..] else {
            continue;
        };
        let (Some(hour), Ok(requests), Ok(prompt), Ok(generated)) = (
            hour_key(hour).filter(|_| hour.len() == HOUR_KEY_CHARS),
            requests.parse(),
            prompt.parse(),
            generated.parse(),
        ) else {
            continue;
        };
        hours
            .entry((hour, normalize_model(model).to_owned()))
            .or_default()
            .add(Counts {
                requests,
                prompt,
                generated,
            });
    }
    hours
}

/// Older builds named a model the router could not identify by its port,
/// `port 33435`. Those are all one bucket now, so a stored line of that shape
/// is folded into `unknown` as the store is read.
fn normalize_model(model: &str) -> &str {
    match model.strip_prefix("port ") {
        Some(rest) if !rest.is_empty() && rest.bytes().all(|c| c.is_ascii_digit()) => {
            UNKNOWN_MODEL
        }
        _ => model,
    }
}

/// The totals of the store and of the journal as one set.
///
/// The journal is complete from its first hour on, and has nothing before it.
/// So the store wins before that hour and the journal wins after it. In that
/// first hour both can be partial: the journal may have deleted the start of
/// it, and the store may have been written before it ended. There the larger
/// count wins, per model.
pub(crate) fn merge(stored: &Hours, journal: &Hours) -> Hours {
    let Some(((first, _), _)) = journal.first_key_value() else {
        return stored.clone();
    };
    let mut merged: Hours = stored
        .iter()
        .filter(|((hour, _), _)| hour <= first)
        .map(|(key, counts)| (key.clone(), *counts))
        .collect();
    for (key, counts) in journal {
        let kept = merged.entry(key.clone()).or_default();
        if counts.generated >= kept.generated {
            *kept = *counts;
        }
    }
    merged
}

/// The totals of the store and of the metrics samples as one set, summed.
///
/// Unlike `merge`, this adds the two sources: the store holds what earlier
/// runs counted, and the metrics samples are fresh increments of this run, so
/// nothing overlaps and everything belongs in the total.
pub(crate) fn merge_summed(stored: &Hours, samples: &Hours) -> Hours {
    let mut merged = stored.clone();
    for (key, counts) in samples {
        merged.entry(key.clone()).or_default().add(*counts);
    }
    merged
}

// ----------------------------------------------------------------- calendar

/// Days from 1970-01-01 to a date of the proleptic Gregorian calendar.
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let year_of_era = year.rem_euclid(400);
    let day_of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// The opposite of `days_from_civil`.
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let days = days + 719_468;
    let era = days.div_euclid(146_097);
    let day_of_era = days.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

/// The day number of an hour key, and its hour of the day.
fn day_and_hour(hour: &str) -> Option<(i64, i64)> {
    let number = |range: std::ops::Range<usize>| hour.get(range)?.parse::<i64>().ok();
    let days = days_from_civil(number(0..4)?, number(5..7)?, number(8..10)?);
    Some((days, number(11..13)?))
}

/// How the table groups the hours.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Grain {
    /// The whole history as one period.
    All,
    Month,
    Week,
    Day,
    Hour,
}

impl Grain {
    /// The order of the vertical tabs: the shortest period first, the whole
    /// history last.
    pub(crate) const ALL: [Grain; 5] =
        [Grain::Hour, Grain::Day, Grain::Week, Grain::Month, Grain::All];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Grain::All => "forever",
            Grain::Month => "month",
            Grain::Week => "week",
            Grain::Day => "day",
            Grain::Hour => "hour",
        }
    }
    /// The tab above (`down` false) or below. The ends do not wrap.
    pub(crate) fn step(self, down: bool) -> Grain {
        let at = Grain::ALL.iter().position(|g| *g == self).unwrap_or(0);
        let next = if down {
            (at + 1).min(Grain::ALL.len() - 1)
        } else {
            at.saturating_sub(1)
        };
        Grain::ALL[next]
    }
    /// The words of the view title: `per day`, or `forever`.
    pub(crate) fn heading(self) -> String {
        match self {
            Grain::All => self.label().to_owned(),
            _ => format!("per {}", self.label()),
        }
    }
    /// Hours in one period, for the mean rate. `None` for the whole history:
    /// it has no mean per period.
    fn hours(self) -> Option<f64> {
        match self {
            Grain::All => None,
            Grain::Month => Some(MONTH_HOURS),
            Grain::Week => Some(168.0),
            Grain::Day => Some(24.0),
            Grain::Hour => Some(1.0),
        }
    }
    /// The period an hour belongs to, as a label that sorts by time. A week
    /// is named by its Monday, and the whole history is named by its year.
    pub(crate) fn period(self, hour: &str) -> String {
        match self {
            Grain::All => hour.get(..4).unwrap_or(hour).to_owned(),
            Grain::Month => hour.get(..7).unwrap_or(hour).to_owned(),
            Grain::Day => hour.get(..10).unwrap_or(hour).to_owned(),
            Grain::Hour => format!("{}h", hour.replace('T', " ")),
            Grain::Week => {
                let Some((days, _)) = day_and_hour(hour) else {
                    return hour.to_owned();
                };
                // 1970-01-01 was a Thursday, so day 4 was a Monday.
                let monday = days - (days - 4).rem_euclid(7);
                let (year, month, day) = civil_from_days(monday);
                format!("{year:04}-{month:02}-{day:02}")
            }
        }
    }
}

// -------------------------------------------------------------------- state

/// One row of the table: a period, its total, and its models, the one that
/// generated most first.
#[derive(Debug, PartialEq)]
pub(crate) struct Row {
    pub(crate) period: String,
    pub(crate) total: Counts,
    pub(crate) models: Vec<(String, Counts)>,
}

/// The totals grouped by a key: one row per key, in key order.
fn grouped(hours: &Hours, key: impl Fn(&str) -> String) -> Vec<Row> {
    let mut groups: BTreeMap<String, BTreeMap<&str, Counts>> = BTreeMap::new();
    for ((hour, model), counts) in hours {
        groups
            .entry(key(hour))
            .or_default()
            .entry(model)
            .or_default()
            .add(*counts);
    }
    groups
        .into_iter()
        .map(|(period, models)| {
            let mut total = Counts::default();
            let mut models: Vec<(String, Counts)> = models
                .into_iter()
                .map(|(model, counts)| {
                    total.add(counts);
                    (model.to_owned(), counts)
                })
                .collect();
            models.sort_by(|a, b| b.1.generated.cmp(&a.1.generated).then(a.0.cmp(&b.0)));
            Row {
                period,
                total,
                models,
            }
        })
        .collect()
}

/// The totals without the models in `off`.
fn without<'a>(hours: &'a Hours, off: &BTreeSet<String>) -> Cow<'a, Hours> {
    if off.is_empty() {
        return Cow::Borrowed(hours);
    }
    Cow::Owned(
        hours
            .iter()
            .filter(|((_, name), _)| !off.contains(name))
            .map(|(key, counts)| (key.clone(), *counts))
            .collect(),
    )
}

/// A column of vertical tabs in the stats view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Column {
    Period,
    Model,
}

/// The usage plugin's state: the totals, and the stats view that shows them.
pub(crate) struct Usage {
    /// The stats view is shown instead of the chat panes.
    pub(crate) open: bool,
    /// The selected tab of the period column.
    pub(crate) grain: Grain,
    /// The model column is shown. `g` changes this.
    pub(crate) by_model: bool,
    /// The models that are not selected in the model column. A new model is
    /// selected.
    pub(crate) off: BTreeSet<String>,
    /// The row of the model column the cursor is on: one row per model, then
    /// the `select all` row, then the `select none` row.
    pub(crate) model_cursor: usize,
    /// The column the up and down arrows move in.
    pub(crate) focus: Column,
    /// First table row shown.
    pub(crate) scroll: u16,
    /// What the store held when the program started.
    stored: Hours,
    /// What the journal reader has reported since.
    journal: Hours,
    /// What the `/metrics` samples have reported since, folded only while the
    /// journal is down.
    metrics: Hours,
    /// True once the journal reader failed: from then on the totals come from
    /// the metrics samples, because the journal cannot be read again.
    pub(crate) journal_down: bool,
    /// `merge(stored, journal)`, or `merge_summed(stored, metrics)` when the
    /// journal is down; rebuilt when `stale`.
    merged: Hours,
    stale: bool,
    /// The totals changed since the last write to the store.
    unsaved: bool,
    last_save: Instant,
    store: Option<PathBuf>,
    /// Why the journal cannot be read, if it cannot.
    pub(crate) error: Option<String>,
}

impl Default for Usage {
    fn default() -> Self {
        Self {
            open: false,
            grain: Grain::Day,
            by_model: true,
            off: BTreeSet::new(),
            model_cursor: 0,
            focus: Column::Period,
            scroll: 0,
            stored: Hours::new(),
            journal: Hours::new(),
            metrics: Hours::new(),
            journal_down: false,
            merged: Hours::new(),
            stale: false,
            unsaved: false,
            last_save: Instant::now(),
            store: None,
            error: None,
        }
    }
}

impl Usage {
    /// Read the store and keep its path for the later writes. A missing file
    /// is an empty store.
    pub(crate) fn load(&mut self, store: Option<PathBuf>) {
        if let Some(text) = store.as_deref().and_then(|path| fs::read_to_string(path).ok()) {
            self.stored = parse_store(&text);
            self.stale = true;
        }
        self.store = store;
    }
    pub(crate) fn apply(&mut self, message: Message) {
        match message {
            Message::Sample(sample) => {
                self.journal
                    .entry((sample.hour, sample.model))
                    .or_default()
                    .add(sample.counts);
                self.error = None;
                self.stale = true;
                self.unsaved = true;
            }
            Message::Metrics(sample) => {
                // The journal is the authoritative source while it works: the
                // same tokens would be counted twice otherwise. The samples
                // are dropped, not queued: they are deltas of the present.
                if self.journal_down {
                    self.metrics
                        .entry((sample.hour, sample.model))
                        .or_default()
                        .add(sample.counts);
                    self.stale = true;
                    self.unsaved = true;
                }
            }
            Message::Failed(reason) => {
                self.journal_down = true;
                self.error = Some(reason);
            }
        }
    }
    /// The totals per (hour, model). The UI calls this once per frame at most.
    pub(crate) fn hours(&mut self) -> &Hours {
        if self.stale {
            self.merged = if self.journal_down {
                merge_summed(&self.stored, &self.metrics)
            } else {
                merge(&self.stored, &self.journal)
            };
            self.stale = false;
        }
        &self.merged
    }
    /// Write the store when the totals changed and the last write is old
    /// enough. `force` drops the age condition: the program is closing.
    pub(crate) fn save(&mut self, force: bool) {
        if !self.unsaved || (!force && self.last_save.elapsed() < SAVE_INTERVAL) {
            return;
        }
        self.last_save = Instant::now();
        let Some(path) = self.store.clone() else {
            return;
        };
        let text = store_text(self.hours());
        if write_atomic(&path, &text).is_ok() {
            self.unsaved = false;
        }
    }
    pub(crate) fn toggle(&mut self) {
        self.open = !self.open;
    }
    pub(crate) fn select(&mut self, grain: Grain) {
        if grain != self.grain {
            self.grain = grain;
            self.scroll = 0;
        }
    }
    /// Use a row of the model column, and put the cursor on it. A model row
    /// selects the model, or removes it from the selection. The two last rows
    /// select all the models and no model.
    pub(crate) fn pick_model_row(&mut self, row: usize) {
        let models = self.models();
        match models.get(row) {
            Some(model) => {
                if !self.off.remove(model) {
                    self.off.insert(model.clone());
                }
            }
            None if row == models.len() => self.off.clear(),
            None if row == models.len() + 1 => self.off = models.into_iter().collect(),
            None => return,
        }
        self.model_cursor = row;
        self.scroll = 0;
    }
    /// Use the row under the cursor. Only the model column has rows to use:
    /// in the period column the cursor is the selection.
    pub(crate) fn pick(&mut self) {
        if self.focus == Column::Model {
            self.pick_model_row(self.model_cursor);
        }
    }
    /// The models that are selected, in the order of the model column.
    pub(crate) fn selected(&mut self) -> Vec<String> {
        let mut models = self.models();
        models.retain(|model| !self.off.contains(model));
        models
    }
    /// Show or hide the model column. The shown column gets the arrows. The
    /// hidden column filters nothing: all models are counted again.
    pub(crate) fn toggle_models(&mut self) {
        self.by_model = !self.by_model;
        if self.by_model {
            self.focus = Column::Model;
        } else {
            self.focus = Column::Period;
            self.off.clear();
            self.scroll = 0;
        }
    }
    /// Give the arrows to the other column. The model column must be shown.
    pub(crate) fn switch_column(&mut self) {
        self.focus(match self.focus {
            Column::Period => Column::Model,
            Column::Model => Column::Period,
        });
    }
    /// Give the arrows to a column. The model column must be shown.
    pub(crate) fn focus(&mut self, column: Column) {
        if column == Column::Period || self.by_model {
            self.focus = column;
        }
    }
    /// The row above (`down` false) or below in the focused column. The ends
    /// do not wrap. In the model column this moves the cursor only.
    pub(crate) fn step(&mut self, down: bool) {
        match self.focus {
            Column::Period => self.select(self.grain.step(down)),
            Column::Model => {
                // One row per model, then `select all` and `select none`.
                let last = self.models().len() + 1;
                self.model_cursor = if down {
                    (self.model_cursor + 1).min(last)
                } else {
                    self.model_cursor.saturating_sub(1)
                };
            }
        }
    }
    /// The models of the whole history, in alphabetical order. Capital
    /// letters do not change the order.
    pub(crate) fn models(&mut self) -> Vec<String> {
        let names: BTreeSet<&String> = self.hours().keys().map(|(_, model)| model).collect();
        let mut names: Vec<String> = names.into_iter().cloned().collect();
        names.sort_by_key(|name| (name.to_lowercase(), name.clone()));
        names
    }
    /// The table rows of the selected tab, the newest period first.
    pub(crate) fn rows(&mut self) -> Vec<Row> {
        let grain = self.grain;
        let off = self.off.clone();
        let hours = without(self.hours(), &off);
        let mut rows = grouped(&hours, |hour| grain.period(hour));
        rows.reverse();
        rows
    }
}

/// Write through a temporary file, so a reader never sees half a store.
fn write_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let temporary = path.with_extension("tsv.tmp");
    fs::write(&temporary, text)?;
    fs::rename(&temporary, path)
}

// ------------------------------------------------------------------- render

/// Hours from the first total to the last, both included.
fn span_hours(hours: &Hours) -> Option<f64> {
    let ((first, _), _) = hours.first_key_value()?;
    let ((last, _), _) = hours.last_key_value()?;
    let (first_day, first_hour) = day_and_hour(first)?;
    let (last_day, last_hour) = day_and_hour(last)?;
    Some(((last_day - first_day) * 24 + last_hour - first_hour + 1) as f64)
}

/// A share of a whole as a rounded percentage.
fn percent(part: u64, whole: u64) -> u64 {
    if whole == 0 {
        return 0;
    }
    (part as f64 * 100.0 / whole as f64).round() as u64
}

/// The global lines above the table: the whole history, its mean rate per
/// period of the selected tab, the busiest period, and the share of each model.
/// The first two lines count the selected models only. If some models are not
/// selected, the last line shows the selected models first.
pub(crate) fn summary_lines(usage: &mut Usage) -> Vec<Line<'static>> {
    let grain = usage.grain;
    let error = usage.error.clone();
    let journal_down = usage.journal_down;
    let off = usage.off.clone();
    let every_model = usage.hours();
    let hours = without(every_model, &off);
    let hours = hours.as_ref();
    let rows = grouped(hours, |hour| grain.period(hour));
    let Some(span) = span_hours(hours) else {
        let unit = env::var("SNIFF_USAGE_UNIT").unwrap_or_else(|_| DEFAULT_UNIT.into());
        let message = match error {
            _ if !every_model.is_empty() => " No model is selected.".to_owned(),
            Some(reason) => format!(" No usage data: {reason}"),
            None if journal_down => " No finished request counted yet.".to_owned(),
            None => format!(" No finished request in the journal of {unit} yet."),
        };
        return vec![Line::from(Span::styled(message, DIM))];
    };
    let total = grouped(hours, |_| String::new())
        .first()
        .map(|row| row.total)
        .unwrap_or_default();
    let since = hours
        .first_key_value()
        .map(|((hour, _), _)| Grain::Hour.period(hour))
        .unwrap_or_default();
    let bold = Style::new().add_modifier(Modifier::BOLD);
    let mut lines = vec![Line::from(vec![
        Span::styled(" forever   ", DIM),
        Span::styled(format!("{} generated", human_count(total.generated)), YELLOW.patch(bold)),
        Span::raw(format!(
            " · {} prompt · {} requests",
            human_count(total.prompt),
            human_count(total.requests)
        )),
        Span::styled(format!(" · since {since} · {:.1} days", span / 24.0), DIM),
    ])];
    if let Some(period_hours) = grain.hours() {
        let scale = period_hours / span;
        let rate = |count: u64| human_count((count as f64 * scale).round() as u64);
        let mut mean = vec![
            Span::styled(format!(" per {:<6}", grain.label()), DIM),
            Span::styled(format!("≈ {} generated", rate(total.generated)), YELLOW),
            Span::raw(format!(
                " · {} prompt · {} requests",
                rate(total.prompt),
                rate(total.requests)
            )),
        ];
        if let Some(peak) = rows.iter().max_by_key(|row| row.total.generated) {
            mean.push(Span::styled(
                format!(
                    " · peak {} in {}",
                    human_count(peak.total.generated),
                    peak.period
                ),
                DIM,
            ));
        }
        lines.push(Line::from(mean));
    }
    // The shares compare the models, so they are of all models always. If
    // some models are not selected, the selected models come first in the
    // color of their rows, and the others are dim.
    let all = grouped(every_model, |_| String::new());
    let (models, generated) = all
        .first()
        .map_or((&[][..], 0), |row| (row.models.as_slice(), row.total.generated));
    let mut models: Vec<&(String, Counts)> = models.iter().collect();
    models.sort_by_key(|(name, _)| off.contains(name));
    let mut shares = vec![Span::styled(" models    ", DIM)];
    for (at, (name, counts)) in models.into_iter().enumerate() {
        let style = if off.is_empty() {
            Style::new()
        } else if off.contains(name) {
            DIM
        } else {
            CYAN.patch(bold)
        };
        if at > 0 {
            shares.push(Span::styled(" · ", DIM));
        }
        shares.push(Span::styled(
            format!(
                "{} {} ({}%)",
                middle_elide(name, MODEL_NAME_MAX),
                human_count(counts.generated),
                percent(counts.generated, generated)
            ),
            style,
        ));
    }
    lines.push(Line::from(shares));
    if let Some(reason) = error {
        let fallback = if journal_down {
            " counting /metrics instead"
        } else {
            " showing the stored totals"
        };
        lines.push(Line::from(Span::styled(
            format!(" journal: {reason} —{fallback}"),
            DIM,
        )));
    }
    lines
}

/// The table: one line per period, the newest first. The bar compares the
/// generated tokens of a period with the busiest period of the table.
/// `name_models` adds the models of each period to its line.
pub(crate) fn table_lines(rows: &[Row], name_models: bool) -> Vec<Line<'static>> {
    let most = rows
        .iter()
        .map(|row| row.total.generated)
        .max()
        .unwrap_or(0)
        .max(1);
    let label_width = rows
        .iter()
        .map(|row| row.period.chars().count())
        .max()
        .unwrap_or(0);
    rows.iter()
        .map(|row| {
            let filled = (row.total.generated as f64 * BAR_CELLS as f64 / most as f64).ceil();
            let filled = (filled as usize).min(BAR_CELLS);
            let named = if name_models { ROW_MODELS } else { 0 };
            let mut models: Vec<String> = row
                .models
                .iter()
                .take(named)
                .map(|(model, counts)| {
                    format!(
                        "{} {}",
                        middle_elide(model, MODEL_NAME_MAX),
                        human_count(counts.generated)
                    )
                })
                .collect();
            if name_models && row.models.len() > ROW_MODELS {
                models.push(format!("+{}", row.models.len() - ROW_MODELS));
            }
            Line::from(vec![
                Span::raw(format!(" {:<label_width$} ", row.period)),
                Span::styled("█".repeat(filled), CYAN),
                Span::styled("░".repeat(BAR_CELLS - filled), DIM),
                Span::styled(
                    format!(" {:>6} out", human_count(row.total.generated)),
                    YELLOW,
                ),
                Span::raw(format!(
                    " {:>6} in {:>5} req",
                    human_count(row.total.prompt),
                    human_count(row.total.requests)
                )),
                Span::styled(format!("  {}", models.join(" · ")), DIM),
            ])
        })
        .collect()
}

// ------------------------------------------------------------------- reader

/// The cursor `journalctl --show-cursor` prints after the last entry.
fn cursor_of(line: &str) -> Option<&str> {
    line.strip_prefix("-- cursor: ").map(str::trim)
}

/// Run `journalctl` once and report the samples of its lines. `cursor` limits
/// it to the entries after the last run. Returns the new cursor.
fn read_journal(
    unit: &str,
    cursor: Option<&str>,
    parser: &mut Parser,
    send: &mpsc::Sender<Message>,
) -> Result<Option<String>, String> {
    let mut command = Command::new("journalctl");
    command
        .args(["--user", "-u", unit, "-o", "short-iso", "--no-pager", "--show-cursor"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    if let Some(cursor) = cursor {
        command.arg(format!("--after-cursor={cursor}"));
    }
    let mut child = command
        .spawn()
        .map_err(|err| format!("journalctl did not start ({err})"))?;
    let Some(stdout) = child.stdout.take() else {
        return Err("journalctl has no output".into());
    };
    let mut next = None;
    let mut reader = BufReader::new(stdout);
    let mut raw = Vec::new();
    // The log can hold bytes that are not UTF-8, so the lines are read as bytes.
    while reader.read_until(b'\n', &mut raw).is_ok_and(|read| read > 0) {
        let line = String::from_utf8_lossy(&raw);
        let line = line.trim_end();
        if let Some(found) = cursor_of(line) {
            next = Some(found.to_owned());
        } else if let Some(sample) = parser.line(line)
            && send.send(Message::Sample(sample)).is_err()
        {
            let _ = child.kill();
            break; // the UI thread is gone
        }
        raw.clear();
    }
    let status = child.wait().map_err(|err| format!("journalctl failed ({err})"))?;
    if !status.success() {
        return Err(format!("journalctl ended with {status}"));
    }
    Ok(next)
}

/// Read the journal on its own thread: the whole history once, then the new
/// entries every `POLL_INTERVAL`. The parser lives as long as the thread, so a
/// model started in an old entry still names the requests of a new one.
pub(crate) fn spawn(send: mpsc::Sender<Message>) {
    thread::spawn(move || {
        let unit = env::var("SNIFF_USAGE_UNIT").unwrap_or_else(|_| DEFAULT_UNIT.into());
        let mut parser = Parser::default();
        let mut cursor: Option<String> = None;
        loop {
            match read_journal(&unit, cursor.as_deref(), &mut parser, &send) {
                // With no new entry `journalctl` prints no cursor: keep the old one.
                Ok(next) => cursor = next.or(cursor),
                // A second full read would count every request twice, so
                // a failure ends the reader. The stored totals stay.
                Err(reason) => {
                    let _ = send.send(Message::Failed(reason));
                    return;
                }
            }
            thread::sleep(POLL_INTERVAL);
        }
    });
}
