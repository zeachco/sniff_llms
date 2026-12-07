//! The llama.cpp plugin.
//!
//! The sniffer already learns, from the packets, which server each session
//! talks to. This module turns those endpoints into llama.cpp facts: it asks
//! the server for its models (`/v1/models`, or the older `/models`), for its
//! build and slot count (`/props`), for the state of every slot (`/slots`),
//! and for the token counters (`/metrics`), then reports how many slots are
//! busy on each loaded model, keeps the last samples so the header can graph
//! them, and hands the tokens each poll added to the usage plugin.
//!
//! Two rules keep a passive tool passive:
//!
//! * Only loopback and private addresses are asked. An endpoint that belongs to
//!   a public host (a relay or API seen in the capture) is never contacted,
//!   unless the traffic itself already proved it is llama.cpp.
//! * Only the read-only control endpoints are used. Nothing is posted.
//!
//! The requests are plain HTTP/1.1 over `std::net`, so the crate needs no HTTP
//! dependency: these are local servers on one port.

use crate::chat::Chat;
use crate::json::str_field;
use crate::style::{CYAN, DIM, GREEN, RED};
use crate::text::{human_count, middle_elide};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::Read;
use std::io::Write;
use std::net::{IpAddr, TcpStream, ToSocketAddrs};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// How often the poller asks the servers.
const POLL_INTERVAL: Duration = Duration::from_millis(2000);
/// One control request must answer inside this, or the server is skipped.
const HTTP_TIMEOUT: Duration = Duration::from_millis(750);
/// Response bodies are read up to this size. `/props` carries a chat template,
/// which stays well below it.
const MAX_BODY_BYTES: usize = 512 * 1024;
/// Slot samples kept per model, for the small graphs.
const HISTORY: usize = 45;
/// Header rows the plugin may use; the rest collapses into a `+N` row.
const MAX_ROWS: usize = 4;
/// Servers asked per round, so a capture of many flows cannot fan out.
const MAX_SERVERS: usize = 8;
/// Cells of a model's slot graph, one per recent sample.
const SLOT_GRAPH_CELLS: usize = 12;
/// Longest model name shown before it is middle-elided.
const MODEL_NAME_MAX: usize = 30;
/// Slots drawn by the bar; beyond that the numbers carry the message.
const BAR_MAX: usize = 12;

const SPARK: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// The answer of a server that replied but is not llama.cpp. Replying this way
/// is a verdict: the plugin stops asking that endpoint.
pub(crate) const NOT_LLAMACPP: &str = "not a llama.cpp server";

// ---------------------------------------------------------------- endpoints

/// `127.0.0.1:7080` or `[::1]:7080` into host (without brackets) and port.
pub(crate) fn split_host_port(endpoint: &str) -> Option<(&str, u16)> {
    let (host, port) = match endpoint.strip_prefix('[') {
        Some(bracketed) => bracketed.split_once("]:")?,
        None => endpoint.rsplit_once(':')?,
    };
    let port = port.parse().ok()?;
    (!host.is_empty()).then_some((host, port))
}

/// The URL of a captured endpoint, as far as the plugin needs it.
pub(crate) fn base_url(endpoint: &str) -> Option<String> {
    let (host, port) = split_host_port(endpoint)?;
    let authority = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    Some(format!("http://{authority}:{port}"))
}

/// True for addresses this machine or its LAN owns. A public endpoint seen in
/// the capture is somebody else's server and is left alone. The codex
/// plugin's `is_local` is intentionally wider: it also admits link-local
/// addresses, which `ngrep` prints but a server address never is.
pub(crate) fn is_local(endpoint: &str) -> bool {
    let Some((host, _)) = split_host_port(endpoint) else {
        return false;
    };
    host.parse::<IpAddr>().is_ok_and(|ip| match ip {
        IpAddr::V4(v4) => v4.is_loopback() || v4.is_private() || v4.is_unspecified(),
        IpAddr::V6(v6) => v6.is_loopback() || v6.is_unique_local(),
    })
}

/// Percent-encode a model name for a query string: names carry `/`, `:` and
/// spaces, and a raw `/` in the value would be read as a path separator.
pub(crate) fn url_encode(value: &str) -> String {
    let mut out = String::new();
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

// -------------------------------------------------------------------- http

/// Ask one path of one server for JSON. The error is a sentence for the UI.
fn get_json(base: &str, path: &str) -> Option<Value> {
    let body = get(base, path).ok()?;
    let text = String::from_utf8_lossy(&body);
    json_value(&text)
}

fn get(base: &str, path: &str) -> Result<Vec<u8>, String> {
    let raw = get_raw(base, path)?;
    response_body(&raw).ok_or_else(|| format!("{base}{path}: no answer"))
}

/// Ask one path and return the whole response, head and body. The metrics
/// need the head, for its `Process-Start-Time-Unix` header.
fn get_raw(base: &str, path: &str) -> Result<Vec<u8>, String> {
    let authority = base
        .strip_prefix("http://")
        .ok_or_else(|| format!("{base} is not plain http"))?;
    let (host, port) =
        split_host_port(authority).ok_or_else(|| format!("{authority} has no port"))?;
    let address = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("cannot resolve {authority}: {e}"))?
        .next()
        .ok_or_else(|| format!("no address for {authority}"))?;
    let mut stream = TcpStream::connect_timeout(&address, HTTP_TIMEOUT)
        .map_err(|e| format!("{authority}: {e}"))?;
    let _ = stream.set_read_timeout(Some(HTTP_TIMEOUT));
    let _ = stream.set_write_timeout(Some(HTTP_TIMEOUT));
    let request = format!(
        "GET {path} HTTP/1.1\r\nHost: {authority}\r\nAccept: application/json\r\n\
         User-Agent: sniff-llms\r\nConnection: close\r\n\r\n"
    );
    stream
        .write_all(request.as_bytes())
        .map_err(|e| format!("{authority}{path}: send: {e}"))?;
    read_to_end(&mut stream)
}

fn read_to_end(stream: &mut TcpStream) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    let mut buffer = [0u8; 8192];
    loop {
        match stream.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => {
                bytes.extend_from_slice(&buffer[..read]);
                if bytes.len() >= MAX_BODY_BYTES {
                    break;
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(format!("read: {err}")),
        }
    }
    Ok(bytes)
}

pub(crate) fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// The body of an HTTP/1.1 response: status checked, headers dropped, chunked
/// framing undone. `None` on a non-2xx answer or a malformed head.
pub(crate) fn response_body(raw: &[u8]) -> Option<Vec<u8>> {
    response_parts(raw).map(|(_, body)| body)
}

/// The head and the body of an HTTP/1.1 response, split and status-checked,
/// chunked framing undone. `None` on a non-2xx answer or a malformed head.
pub(crate) fn response_parts(raw: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let head_end = find(raw, b"\r\n\r\n")?;
    let head = &raw[..head_end];
    let status_line = head.split(|&byte| byte == b'\n').next().unwrap_or_default();
    let status = core::str::from_utf8(status_line)
        .ok()?
        .split_whitespace()
        .nth(1)?
        .parse::<u16>()
        .ok()?;
    if !(200..300).contains(&status) {
        return None;
    }
    let body = &raw[head_end + 4..];
    let chunked = head.split(|&byte| byte == b'\n').any(|line| {
        let text = core::str::from_utf8(line).unwrap_or_default();
        let (name, value) = text.split_once(':').unwrap_or_default();
        name.trim().eq_ignore_ascii_case("transfer-encoding") && value.contains("chunked")
    });
    Some((
        head.to_vec(),
        if chunked { dechunk(body) } else { body.to_vec() },
    ))
}

/// Undo `Transfer-Encoding: chunked`, which llama.cpp uses for these replies.
/// Framing is byte-oriented, so this runs on bytes and stops as soon as the
/// stream ends or the framing stops looking like framing.
pub(crate) fn dechunk(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len());
    let mut rest = body;
    while let Some(end) = find(rest, b"\r\n") {
        let line = core::str::from_utf8(&rest[..end]).unwrap_or("");
        let Ok(size) = usize::from_str_radix(line.split(';').next().unwrap_or(line).trim(), 16)
        else {
            break;
        };
        if size == 0 {
            break;
        }
        let start = end + 2;
        let taken = size.min(rest.len().saturating_sub(start));
        out.extend_from_slice(&rest[start..start + taken]);
        rest = rest.get(start + taken + 2..).unwrap_or_default();
        if rest.is_empty() {
            break;
        }
    }
    out
}

/// The first complete JSON value in `text`, ignoring whatever trails it.
/// Tolerant of a body whose tail was cut by `MAX_BODY_BYTES`.
pub(crate) fn json_value(text: &str) -> Option<Value> {
    let bytes = text.as_bytes();
    let start = bytes.iter().position(|&b| b == b'{' || b == b'[')?;
    let mut depth = 0usize;
    let mut quoted = false;
    let mut escaped = false;
    for index in start..bytes.len() {
        let byte = bytes[index];
        if quoted {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                quoted = false;
            }
            continue;
        }
        match byte {
            b'"' => quoted = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return serde_json::from_str(&text[start..=index]).ok();
                }
            }
            _ => {}
        }
    }
    None
}

// ------------------------------------------------------------------ parsing

/// One model a server lists, and whether it says the model is resident.
#[derive(Clone, Debug)]
pub(crate) struct ModelEntry {
    pub(crate) name: String,
    pub(crate) loaded: Option<bool>,
}

/// The model list of `/v1/models`; the older servers use `data` too, and the
/// ollama-compatible ones add a `models` array, so `data` wins.
pub(crate) fn parse_models(value: &Value) -> Vec<ModelEntry> {
    let Some(list) = value
        .get("data")
        .or_else(|| value.get("models"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    list.iter()
        .filter_map(|entry| {
            let name = str_field(entry, "id")
                .or_else(|| str_field(entry, "name"))
                .or_else(|| str_field(entry, "model"))?;
            let loaded = entry
                .pointer("/status/value")
                .and_then(Value::as_str)
                .map(|state| state == "loaded");
            Some(ModelEntry {
                name: name.to_owned(),
                loaded,
            })
        })
        .collect()
}

/// What `/slots` says about one model: busy slots, total slots, per-slot
/// context.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SlotUse {
    pub(crate) busy: usize,
    pub(crate) total: usize,
    pub(crate) ctx: Option<u64>,
}

/// True while a slot holds a running task. Newer servers answer `is_processing`,
/// older ones a `state` string.
pub(crate) fn slot_is_busy(slot: &Value) -> bool {
    if let Some(busy) = slot.get("is_processing").and_then(Value::as_bool) {
        return busy;
    }
    slot.get("state")
        .and_then(Value::as_str)
        .is_some_and(|state| state == "processing")
}

pub(crate) fn parse_slots(value: &Value) -> Option<SlotUse> {
    let slots = value.as_array()?;
    Some(SlotUse {
        busy: slots.iter().filter(|slot| slot_is_busy(slot)).count(),
        total: slots.len(),
        ctx: slots
            .iter()
            .find_map(|slot| slot.get("n_ctx").and_then(Value::as_u64)),
    })
}

/// The two answers that identify llama.cpp: its own `/props` fields, and model
/// entries it labels or annotates.
pub(crate) fn is_llamacpp(props: Option<&Value>, models: Option<&Value>) -> bool {
    if props_fingerprint(props) {
        return true;
    }
    models_fingerprint(models)
}

/// A `/props` answer with at least one field only llama.cpp sends.
fn props_fingerprint(props: Option<&Value>) -> bool {
    let Some(props) = props else { return false };
    [
        "total_slots",
        "build_info",
        "role",
        "model_alias",
        "endpoint_slots",
    ]
    .iter()
    .any(|key| props.get(*key).is_some())
}

/// A model list containing an entry that llama.cpp labels or annotates.
fn models_fingerprint(models: Option<&Value>) -> bool {
    let Some(list) = models
        .and_then(|models| models.get("data"))
        .and_then(Value::as_array)
    else {
        return false;
    };
    list.iter().any(entry_is_llamacpp)
}

/// One model entry: labeled `owned_by` llama.cpp, or carrying the
/// `/status/value` or `memory` fields a llama.cpp server adds.
fn entry_is_llamacpp(entry: &Value) -> bool {
    let labeled = str_field(entry, "owned_by").is_some_and(|owner| {
        owner.eq_ignore_ascii_case("llamacpp") || owner.eq_ignore_ascii_case("llama.cpp")
    });
    labeled
        || entry.pointer("/status/value").is_some()
        || entry.get("memory").is_some()
}

/// A model with its slot counts, as the header shows it.
#[derive(Clone, Debug)]
pub(crate) struct SlotModel {
    pub(crate) name: String,
    pub(crate) loaded: bool,
    pub(crate) busy: usize,
    pub(crate) total: usize,
    pub(crate) ctx: Option<u64>,
}

/// Everything one server answered.
#[derive(Clone, Debug, Default)]
pub(crate) struct Info {
    pub(crate) models: Vec<SlotModel>,
    /// Extra server state worth one word, e.g. `sleeping`.
    pub(crate) note: Option<String>,
}

/// What one poll of one server produced.
pub(crate) struct Report {
    pub(crate) endpoint: String,
    pub(crate) outcome: Result<Info, String>,
    /// Tokens this poll added, per loaded model. Empty when the server keeps
    /// no `/metrics`, or when the poll could not ask it.
    pub(crate) metrics: Vec<MetricsDelta>,
}

/// The tokens one poll added on one model, as the usage plugin counts them.
/// The counters of `/metrics` are process-global and cumulative, so only the
/// change between two polls is new usage; this is that change.
#[derive(Clone, Debug, Default)]
pub(crate) struct MetricsDelta {
    pub(crate) model: String,
    pub(crate) prompt: u64,
    pub(crate) generated: u64,
}

pub(crate) fn probe(endpoint: &str, state: &mut MetricsState) -> Report {
    let base = base_url(endpoint);
    let outcome = base
        .as_deref()
        .ok_or_else(|| "endpoint has no port to ask".to_owned())
        .and_then(probe_base);
    // The metrics are asked only of a server that proved to be llama.cpp:
    // they are a read-only GET like `/slots`, and the endpoint gating in
    // `candidates` already decided this server may be asked at all.
    let metrics = match (&outcome, base.as_deref()) {
        (Ok(info), Some(base)) => metrics_deltas(base, &info.models, state),
        _ => Vec::new(),
    };
    Report {
        endpoint: endpoint.to_owned(),
        outcome,
        metrics,
    }
}

fn probe_base(base: &str) -> Result<Info, String> {
    let props = get_json(base, "/props");
    let models = get_json(base, "/v1/models").or_else(|| get_json(base, "/models"));
    if !is_llamacpp(props.as_ref(), models.as_ref()) {
        return Err(NOT_LLAMACPP.to_owned());
    }
    let listed = models.as_ref().map(parse_models).unwrap_or_default();
    Ok(Info {
        models: slot_usage(base, &listed, props.as_ref()),
        note: note_of(props.as_ref()),
    })
}

/// One round of `/slots`, one row per listed model that is not known to be
/// unloaded, plus a row for the server itself when it lists no models at all.
fn slot_usage(base: &str, listed: &[ModelEntry], props: Option<&Value>) -> Vec<SlotModel> {
    let declared = declared_slots(props);
    let mut ask_by_model = true;
    let mut models = Vec::new();
    for entry in listed {
        if entry.loaded == Some(false) {
            continue;
        }
        let (busy, total, ctx) = match slots_for(base, &entry.name, &mut ask_by_model) {
            Some(use_) => (use_.busy, use_.total, use_.ctx),
            // No slot list: fall back to the count `/props` declared.
            None => (0, declared, None),
        };
        models.push(SlotModel {
            name: entry.name.clone(),
            loaded: true,
            busy,
            total,
            ctx,
        });
    }
    if models.is_empty() && listed.is_empty() {
        // A server that lists no models but reports slots: show what `/props`
        // calls itself, otherwise the row would be empty.
        models.push(SlotModel {
            name: props
                .and_then(|props| str_field(props, "model_alias"))
                .unwrap_or("llama.cpp")
                .to_owned(),
            loaded: true,
            busy: 0,
            total: declared,
            ctx: None,
        });
    }
    models
}

/// Ask `/slots` for one model: the router form first, falling back to the
/// plain path and remembering the winner for the rest of the round. A router
/// needs `?model=` and refuses the plain path; a single-model server is the
/// other way round. One wasted request per poll is cheaper than remembering a
/// form per server across restarts of the poll.
fn slots_for(base: &str, model: &str, ask_by_model: &mut bool) -> Option<SlotUse> {
    let found = slots_of(base, model, *ask_by_model);
    if found.is_none() && *ask_by_model {
        *ask_by_model = false;
        slots_of(base, model, false)
    } else {
        found
    }
}

/// The total slot count `/props` declares, 0 when the answer has none.
fn declared_slots(props: Option<&Value>) -> usize {
    props
        .and_then(|props| props.get("total_slots"))
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(0)
}

/// The note the row shows: "sleeping" when the server is, else its role.
fn note_of(props: Option<&Value>) -> Option<String> {
    let sleeping = props
        .and_then(|props| props.get("is_sleeping"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    sleeping.then(|| "sleeping".to_owned()).or_else(|| {
        props
            .and_then(|props| str_field(props, "role"))
            .map(|role| role.to_owned())
    })
}

fn slots_of(base: &str, model: &str, with_model: bool) -> Option<SlotUse> {
    let path = if with_model {
        format!("/slots?model={}", url_encode(model))
    } else {
        "/slots".to_owned()
    };
    get_json(base, &path).and_then(|value| parse_slots(&value))
}

// ------------------------------------------------------------------- metrics

/// The two token counters of `/metrics` the usage plugin folds in. Both are
/// process-global and cumulative: they count from the server start and reset
/// when it restarts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct MetricsCounters {
    /// Prompt tokens evaluated; cached prompt tokens are not here.
    pub(crate) prompt: u64,
    /// Tokens generated.
    pub(crate) generated: u64,
}

/// The token counters of a `/metrics` body, in Prometheus text. `None` when
/// the body is empty. A counter the body lacks counts as 0.
pub(crate) fn parse_metrics(body: &[u8]) -> Option<MetricsCounters> {
    let text = String::from_utf8_lossy(body);
    if text.trim().is_empty() {
        return None;
    }
    let mut counters = MetricsCounters::default();
    for line in text.lines() {
        // `# HELP` and `# TYPE` lines are comments; a sample line is
        // `name[{labels}] value [timestamp]`.
        if line.starts_with('#') {
            continue;
        }
        // The name ends at the first space or at the label block. Matching is
        // exact, so `prompt_tokens_cached_total` cannot stand in for
        // `prompt_tokens_total`.
        let name = line.split([' ', '{']).next().unwrap_or_default();
        let field = match name {
            "llamacpp:prompt_tokens_total" => &mut counters.prompt,
            "llamacpp:tokens_predicted_total" => &mut counters.generated,
            _ => continue,
        };
        *field = metric_value(&line[name.len()..]);
    }
    Some(counters)
}

/// The value of a metric sample: the first number after the name, past an
/// optional label block. Prometheus prints floats; they are truncated.
fn metric_value(rest: &str) -> u64 {
    let rest = rest.split_once('}').map_or(rest, |(_, after)| after);
    let token = rest.split_whitespace().next().unwrap_or_default();
    if let Ok(value) = token.parse::<u64>() {
        return value;
    }
    token
        .parse::<f64>()
        .map(|value| value as u64)
        .unwrap_or(0)
}

/// The `Process-Start-Time-Unix` header of a response: when the server
/// process started, in seconds since the epoch. Counters read at two
/// different start times belong to two different server lives.
fn parse_start_time(head: &[u8]) -> Option<u64> {
    for line in head.split(|&byte| byte == b'\n') {
        let text = core::str::from_utf8(line).unwrap_or_default();
        let Some((name, value)) = text.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("process-start-time-unix") {
            return value.trim().parse().ok();
        }
    }
    None
}

/// The last counters seen per (endpoint, model), with the server start time
/// they were read at. The poller thread owns one for its whole life: the next
/// poll diffs against it, and only the difference is new usage.
#[derive(Default)]
pub(crate) struct MetricsState {
    last: HashMap<(String, String), (Option<u64>, MetricsCounters)>,
}

impl MetricsState {
    /// The tokens one poll added since the previous poll of the same endpoint
    /// and model, or `None` when this is the first sample, the server
    /// restarted (a new start time), or a counter went backwards. Every call
    /// re-baselines, so the next call diffs against this one.
    pub(crate) fn delta(
        &mut self,
        endpoint: &str,
        model: &str,
        start_time: Option<u64>,
        counters: MetricsCounters,
    ) -> Option<(u64, u64)> {
        let key = (endpoint.to_owned(), model.to_owned());
        let Some(&(previous_start, previous)) = self.last.get(&key) else {
            self.last.insert(key, (start_time, counters));
            return None;
        };
        let restarted = previous_start != start_time
            || counters.prompt < previous.prompt
            || counters.generated < previous.generated;
        self.last.insert(key, (start_time, counters));
        if restarted {
            return None;
        }
        Some((
            counters.prompt - previous.prompt,
            counters.generated - previous.generated,
        ))
    }
}

/// The tokens one poll of one server added, per loaded model. A server that
/// keeps no `/metrics` answers 501 and is skipped quietly: the endpoint stays
/// asked for its slots, and the usage plugin simply counts nothing from it.
fn metrics_deltas(base: &str, models: &[SlotModel], state: &mut MetricsState) -> Vec<MetricsDelta> {
    let mut ask_by_model = true;
    let mut out = Vec::new();
    for model in models.iter().filter(|model| model.loaded) {
        let Some((start_time, counters)) = metrics_for(base, &model.name, &mut ask_by_model)
        else {
            continue;
        };
        let Some((prompt, generated)) = state.delta(base, &model.name, start_time, counters)
        else {
            continue;
        };
        out.push(MetricsDelta {
            model: model.name.clone(),
            prompt,
            generated,
        });
    }
    out
}

/// Ask `/metrics` for one model: the router form first, falling back to the
/// plain path and remembering the winner for the rest of the round, like
/// `slots_for`. A router needs `?model=` and refuses the plain path; a
/// single-model server is the other way round.
fn metrics_for(
    base: &str,
    model: &str,
    ask_by_model: &mut bool,
) -> Option<(Option<u64>, MetricsCounters)> {
    let found = metrics_of(base, model, *ask_by_model);
    if found.is_none() && *ask_by_model {
        *ask_by_model = false;
        metrics_of(base, model, false)
    } else {
        found
    }
}

fn metrics_of(
    base: &str,
    model: &str,
    with_model: bool,
) -> Option<(Option<u64>, MetricsCounters)> {
    let path = if with_model {
        format!("/metrics?model={}", url_encode(model))
    } else {
        "/metrics".to_owned()
    };
    let raw = get_raw(base, &path).ok()?;
    let (head, body) = response_parts(&raw)?;
    let counters = parse_metrics(&body)?;
    Some((parse_start_time(&head), counters))
}

// -------------------------------------------------------------------- state

/// One server, as last seen.
#[derive(Default)]
pub(crate) struct Server {
    info: Option<Info>,
    error: Option<String>,
    /// Set when the last poll failed. Slots of a server that is only briefly
    /// unreachable stay on screen, because a loaded model does not unload
    /// because one request was lost; the row says the answer is old.
    stale: bool,
    checked: Option<Instant>,
    /// The last verdict. A server that denied being llama.cpp is dropped from
    /// the next rounds: it is someone else's API. Staying denied is safe, since
    /// an endpoint does not change its software between polls.
    denied: bool,
    /// Busy-slot samples per model name, newest last.
    history: HashMap<String, VecDeque<usize>>,
}

impl Server {
    /// Busy and total slots over the models this server holds loaded. Models it
    /// lists without a slot view are left out, so an unknown server does not
    /// add a false zero to the header.
    fn slots(&self) -> Option<(usize, usize)> {
        let info = self.info.as_ref()?;
        let loaded: Vec<&SlotModel> = info
            .models
            .iter()
            .filter(|model| model.loaded && model.total > 0)
            .collect();
        if loaded.is_empty() {
            return None;
        }
        Some((
            loaded.iter().map(|model| model.busy).sum(),
            loaded.iter().map(|model| model.total).sum(),
        ))
    }

    fn graph(&self, model: &str) -> Vec<f64> {
        self.history
            .get(model)
            .map(|samples| samples.iter().map(|&n| n as f64).collect())
            .unwrap_or_default()
    }
}

/// The plugin's view of the llama.cpp servers the captured sessions use.
pub(crate) struct LlamaCpp {
    /// `s` hides the plugin's rows when the terminal is short.
    pub(crate) show: bool,
    servers: BTreeMap<String, Server>,
}

impl Default for LlamaCpp {
    fn default() -> Self {
        Self {
            show: true,
            servers: BTreeMap::new(),
        }
    }
}

impl LlamaCpp {
    /// Endpoints worth asking: taken from the sessions, local or already known
    /// to be llama.cpp, and never a server that denied being llama.cpp.
    pub(crate) fn candidates(&self, chats: &[Chat]) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for chat in chats {
            let Some(endpoint) = chat.server.as_deref() else {
                continue;
            };
            if self
                .servers
                .get(endpoint)
                .is_some_and(|server| server.denied)
            {
                continue;
            }
            let proved = chat.backend.as_deref() == Some("llama.cpp");
            if !proved && !is_local(endpoint) {
                continue;
            }
            if !out.iter().any(|seen| seen == endpoint) {
                out.push(endpoint.to_owned());
            }
            if out.len() >= MAX_SERVERS {
                break;
            }
        }
        out
    }

    /// Fold one poll result in. A server that stops answering keeps its last
    /// rows and gains a stale mark; a server that denies being llama.cpp is
    /// dropped, because that verdict does not change.
    pub(crate) fn merge(&mut self, report: Report) {
        let server = self.servers.entry(report.endpoint).or_default();
        server.checked = Some(Instant::now());
        let info = match report.outcome {
            Ok(info) => info,
            Err(error) => {
                server.denied = error == NOT_LLAMACPP;
                // A server that has been showing models keeps showing them, with
                // a stale mark. A server that never answered has nothing to show.
                server.stale = server.info.is_some() && !server.denied;
                server.error = Some(error);
                return;
            }
        };
        server.denied = false;
        server.stale = false;
        server.error = None;
        for model in &info.models {
            if !model.loaded || model.total == 0 {
                continue;
            }
            push_sample(&mut server.history, &model.name, model.busy);
        }
        server.info = Some(info);
    }

    /// Busy and total slots over every server that answered.
    pub(crate) fn slots(&self) -> Option<(usize, usize)> {
        let mut found = Vec::new();
        for server in self.servers.values() {
            found.extend(server.slots());
        }
        if found.is_empty() {
            return None;
        }
        Some((
            found.iter().map(|(busy, _)| *busy).sum(),
            found.iter().map(|(_, total)| *total).sum(),
        ))
    }

    /// How many servers are known to be llama.cpp.
    pub(crate) fn servers(&self) -> usize {
        self.servers
            .values()
            .filter(|server| server.info.is_some())
            .count()
    }

    /// True when a successful probe proved this endpoint to be a llama.cpp
    /// server. A stream only names itself in its final chunk, so this verdict
    /// is what lets the chat show its backend while it is still streaming. A
    /// server that goes quiet keeps its last answer and stays proved; only a
    /// denial is final.
    pub(crate) fn is_llamacpp_endpoint(&self, endpoint: &str) -> bool {
        self.servers
            .get(endpoint)
            .is_some_and(|server| server.info.is_some() && !server.denied)
    }

    /// The plugin's header rows: one per loaded model, with its slot bar and
    /// its slot graph. `rate` reports what the sessions on an endpoint produce,
    /// in tokens per second.
    pub(crate) fn rows(&self, rate: &mut dyn FnMut(&str) -> f64) -> Vec<Line<'static>> {
        let mut rows = Vec::new();
        for (endpoint, server) in &self.servers {
            rows.extend(server_rows(endpoint, server, rate));
        }
        if rows.len() > MAX_ROWS {
            let hidden = rows.len() - MAX_ROWS;
            rows.truncate(MAX_ROWS);
            rows.push(Line::from(Span::styled(
                format!("  +{hidden} more (s hides these rows)"),
                DIM,
            )));
        }
        rows
    }
}

/// The rows for one server's last answer: the no-answer, stale and no-model
/// states, or a row per loaded model.
fn server_rows(
    endpoint: &str,
    server: &Server,
    rate: &mut dyn FnMut(&str) -> f64,
) -> Vec<Line<'static>> {
    let Some(info) = server.info.as_ref() else {
        // Never answered, or answered as something else: one quiet row.
        let message = server.error.clone().unwrap_or_else(|| "not asked yet".to_owned());
        return vec![endpoint_line(endpoint, &message, DIM)];
    };
    let mut rows = Vec::new();
    if server.stale {
        // The slots below are the last known ones, not a live answer.
        let age = server.checked.map_or(Duration::ZERO, |at| at.elapsed());
        let message = format!(
            "last answer {} ago · {}",
            crate::text::format_duration(age),
            server.error.clone().unwrap_or_default()
        );
        rows.push(endpoint_line(endpoint, &message, RED));
    }
    let loaded: Vec<&SlotModel> = info.models.iter().filter(|model| model.loaded).collect();
    if loaded.is_empty() {
        let note = info
            .note
            .as_deref()
            .map(|note| format!(" {note}"))
            .unwrap_or_default();
        rows.push(endpoint_line(
            endpoint,
            &format!("no model loaded · {} known{note}", info.models.len()),
            DIM,
        ));
    } else {
        for model in &loaded {
            rows.push(model_row(
                endpoint,
                model,
                &server.graph(&model.name),
                rate(endpoint),
            ));
        }
    }
    rows
}

/// One endpoint row: the endpoint name, then a message in the state's style.
fn endpoint_line(endpoint: &str, message: &str, style: Style) -> Line<'static> {
    Line::from(vec![
        Span::styled(format!(" {endpoint} "), DIM),
        Span::styled(message.to_owned(), style),
    ])
}

fn push_sample(history: &mut HashMap<String, VecDeque<usize>>, key: &str, busy: usize) {
    let samples = history.entry(key.to_owned()).or_default();
    samples.push_back(busy);
    while samples.len() > HISTORY {
        samples.pop_front();
    }
}

pub(crate) fn model_row(endpoint: &str, model: &SlotModel, history: &[f64], rate: f64) -> Line<'static> {
    let mut spans = vec![
        Span::styled(format!("  {endpoint} "), DIM),
        Span::styled(middle_elide(&model.name, MODEL_NAME_MAX), Style::default()),
        Span::raw("  "),
    ];
    if model.total == 0 {
        // The server lists this model but has no slots for it — a proxy can
        // name a model it does not run itself. `0/0` would read as an idle
        // server, so the row says what is actually known.
        spans.push(Span::styled("no slot data", DIM));
    } else {
        spans.push(Span::styled(
            slot_bar(model.busy, model.total),
            if model.busy > 0 { GREEN } else { DIM },
        ));
        spans.push(Span::raw(format!(" {}/{}", model.busy, model.total)));
    }
    if let Some(ctx) = model.ctx {
        spans.push(Span::styled(format!(" {} ctx", human_count(ctx)), DIM));
    }
    spans.push(Span::raw("  "));
    spans.push(Span::styled(sparkline(history, SLOT_GRAPH_CELLS), CYAN));
    if rate > 0.0 {
        spans.push(Span::raw(format!(" {}", crate::rate::format_rate(rate))));
    }
    Line::from(spans)
}

/// Filled cells for the busy slots, hollow cells for the free ones.
pub(crate) fn slot_bar(busy: usize, total: usize) -> String {
    let shown = total.min(BAR_MAX);
    let filled = busy.min(shown);
    format!("{}{}", "▰".repeat(filled), "▱".repeat(shown - filled))
}

/// A small graph: one block per sample, scaled to the largest sample. Short
/// histories are padded on the left, so the graph keeps its place while it
/// fills up.
pub(crate) fn sparkline(values: &[f64], cells: usize) -> String {
    if cells == 0 {
        return String::new();
    }
    let skip = values.len().saturating_sub(cells);
    let points = &values[skip..];
    let max = points
        .iter()
        .fold(0f64, |highest, &value| highest.max(value));
    let mut out = String::with_capacity(cells);
    for _ in points.len()..cells {
        out.push(SPARK[0]);
    }
    for &value in points {
        let level = if max <= 0.0 {
            0
        } else {
            ((value / max) * (SPARK.len() - 1) as f64).round() as usize
        };
        out.push(SPARK[level.min(SPARK.len() - 1)]);
    }
    out
}

/// Ask the servers on their own thread, and report each answer. The poller
/// takes the newest candidate list it has been sent, so the UI thread never
/// waits on a network.
pub(crate) fn spawn(receive: mpsc::Receiver<Vec<String>>, send: mpsc::Sender<Report>) {
    thread::spawn(move || {
        // The metrics baselines live as long as the poller: each poll diffs
        // against the one before, so the state must outlive the rounds.
        let mut metrics = MetricsState::default();
        loop {
            thread::sleep(POLL_INTERVAL);
            let Some(endpoints) = receive.try_iter().last() else {
                continue;
            };
            for endpoint in endpoints {
                if send.send(probe(&endpoint, &mut metrics)).is_err() {
                    return; // the UI thread is gone
                }
            }
        }
    });
}
