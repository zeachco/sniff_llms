//! The Codex plugin.
//!
//! Codex (the OpenAI coding agent) talks to the OpenAI API over TLS, so the
//! sniffer cannot read its prompts or answers on the wire. But Codex writes
//! every session to disk as a rollout file:
//!
//!     ~/.codex/sessions/YYYY/MM/DD/rollout-<timestamp>-<session id>.jsonl
//!
//! one JSON line per event. The session's messages, tool calls, token usage
//! and settings all appear there in clear text, so the module finds the codex
//! processes with `lsof`, opens the rollout files they hold, and follows them
//! like `tail -f`, handing each new response of the model to the chat.
//!
//! Unlike the Anthropic API, the OpenAI API has no stable published address:
//! it sits behind a CDN, so a connection cannot be recognized by its server
//! address alone. A connection counts as Codex traffic when a codex process
//! holds it, its remote end is off the local machine, and it uses the TLS
//! port. If no rollout file is readable (another user, no `lsof`), the
//! session is shown by its bytes only, marked as encrypted, like the Claude
//! Code sessions.
//!
//! The process scan runs on its own thread, like the llama.cpp poller, so a
//! slow `lsof` cannot stall the redraw loop.

use crate::capture::command_stdout;
use crate::json::str_field;
use crate::addons::llamacpp::split_host_port;
use crate::text::human_count;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

/// Host name of the API, as a TLS ClientHello carries it in clear text.
const API_HOST: &str = "api.openai.com";
/// The port the API answers on.
const TLS_PORT: u16 = 443;
/// How often the scan thread looks for codex processes.
const SCAN_INTERVAL: Duration = Duration::from_millis(500);
/// How much of an existing rollout is read when following starts: a long
/// session has megabytes of history, and the end is what matters.
const TAIL_START_BYTES: u64 = 256 * 1024;
/// Received bytes that count as one output token. This is an estimate, not a
/// measurement, for the same reason as in the Claude Code plugin.
pub(crate) const BYTES_PER_TOKEN: u64 = 50;
/// Characters per token, the same figure `Segment::tokens` divides by.
const CHARS_PER_TOKEN: u64 = 4;
/// A packet from the client at least this large is a new request, which ends
/// the answer in progress. Smaller ones are window updates and pings.
pub(crate) const REQUEST_MIN_BYTES: u64 = 1024;
/// Encrypted flows remembered; later ones are not admitted.
const MAX_FLOWS: usize = 2000;

// ---------------------------------------------------------------- detection

/// The bytes of a packet. A byte that is not text reaches us as one `.` or
/// one U+FFFD (see `capture::decode_lines`), so characters count bytes better
/// than the length of the string does.
fn packet_bytes(payload: &str) -> usize {
    payload.chars().count()
}

/// True for a TLS ClientHello that names the API host. A binary packet is
/// mostly `.` and U+FFFD; a plain-text body that only mentions the host is not.
pub(crate) fn names_api_host(payload: &str) -> bool {
    let binary = payload
        .chars()
        .filter(|&c| c == '.' || c == char::REPLACEMENT_CHARACTER)
        .count();
    binary * 3 > packet_bytes(payload) && payload.contains(API_HOST)
}

/// The output characters that `bytes` of encrypted answer stand for.
pub(crate) fn estimated_chars(bytes: u64) -> usize {
    (bytes * CHARS_PER_TOKEN / BYTES_PER_TOKEN) as usize
}

/// True when the endpoint is on the local machine: loopback, private,
/// link-local or unspecified. A connection of a local process always has one
/// local end; the other end is the remote server when it is not local.
pub(crate) fn is_local(endpoint: &str) -> bool {
    let host = endpoint.rsplit_once(':').map_or(endpoint, |(host, _)| host);
    let host = host.trim_matches(|c| c == '[' || c == ']');
    let host = host.split('%').next().unwrap_or(host);
    if let Ok(ip) = host.parse::<Ipv4Addr>() {
        return ip.is_unspecified()
            || ip.is_loopback()
            || ip.is_private()
            || ip.is_link_local();
    }
    if let Ok(ip) = host.parse::<Ipv6Addr>() {
        let octets = ip.octets();
        return ip.is_unspecified()
            || ip.is_loopback()
            || (octets[0] & 0xfe) == 0xfc // ULA fc00::/7
            || (octets[0] == 0xfe && (octets[1] & 0xc0) == 0x80) // fe80::/10
                ;
    }
    false
}

/// `lsof` prints IPv6 endpoints in brackets, `ngrep` does not. Strip the
/// brackets so the two agree on the flow key.
fn normalize(endpoint: &str) -> String {
    endpoint.replace(['[', ']'], "")
}

/// One line of `lsof` that shows an established TCP connection. `None` when
/// the connection does not go to a TLS server off the local machine.
fn api_flow(connection: &str) -> Option<(String, String)> {
    let (pair, state) = connection.rsplit_once(" (")?;
    if !state.ends_with("ESTABLISHED)") {
        return None;
    }
    let (local, remote) = pair.split_once("->")?;
    let (local, remote) = (normalize(local), normalize(remote));
    if !(is_local(&local) ^ is_local(&remote)) {
        return None;
    }
    let (local, remote) = if is_local(&local) { (local, remote) } else { (remote, local) };
    let port = split_host_port(&remote).map(|(_, port)| port)?;
    if port != TLS_PORT {
        return None;
    }
    let mut ends = [local, remote.clone()];
    ends.sort();
    Some((ends.join(" <-> "), remote))
}

/// True for a path that is a session rollout under `~/.codex/sessions`.
fn is_rollout(path: &str) -> bool {
    let Some(name) = path.rsplit('/').next() else {
        return false;
    };
    name.starts_with("rollout-") && name.ends_with(".jsonl") && path.contains("/.codex/sessions/")
}

/// The session id is the last 36 characters of the rollout file name:
/// `rollout-<timestamp>-<session id>.jsonl`.
pub(crate) fn rollout_uuid(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let stem = name.strip_prefix("rollout-")?.strip_suffix(".jsonl")?;
    let start = stem.len().checked_sub(36)?;
    if start == 0 || stem.as_bytes()[start - 1] != b'-' {
        return None;
    }
    Some(stem.get(start..)?.to_owned())
}

// ------------------------------------------------------------------ process

/// What the scan found for one codex process.
#[derive(Clone, Debug)]
pub(crate) struct Owner {
    pub(crate) pid: u32,
    /// The session rollout files the process holds open.
    pub(crate) rollouts: Vec<PathBuf>,
    /// The process's TLS connections to a remote server: the flow key and the
    /// remote endpoint.
    pub(crate) flows: Vec<(String, String)>,
}

/// Read the `lsof` listing of the codex processes into owners. Split from
/// `scan` so a test can feed a listing without running `lsof`.
type Findings = (Vec<PathBuf>, Vec<(String, String)>);

pub(crate) fn parse_listing(listed: &str) -> Vec<Owner> {
    let mut by_pid: HashMap<u32, Findings> = HashMap::new();
    for line in listed.lines().skip(1) {
        let mut fields = line.split_whitespace();
        let command = fields.next().unwrap_or("");
        let Some(field) = fields.next() else {
            continue;
        };
        let Ok(pid) = field.parse::<u32>() else {
            continue;
        };
        if command != "codex" {
            continue;
        }
        fields.next(); // user
        fields.next(); // fd
        let ty = fields.next().unwrap_or("");
        for _ in 0..3 {
            fields.next(); // device, size, node
        }
        let name: Vec<&str> = fields.collect();
        let entry = by_pid.entry(pid).or_default();
        match ty {
            "REG" => {
                let path = name.join(" ");
                if is_rollout(&path) {
                    entry.0.push(PathBuf::from(path));
                }
            }
            "IPv4" | "IPv6" => {
                // From the address on, after `TCP`: the connection and state.
                if let Some(at) = name.iter().position(|field| field.contains("->")) {
                    let conn = name[at..].join(" ");
                    if let Some(flow) = api_flow(&conn) {
                        entry.1.push(flow);
                    }
                }
            }
            _ => {}
        }
    }
    by_pid
        .into_iter()
        .map(|(pid, (rollouts, flows))| Owner { pid, rollouts, flows })
        .collect()
}

/// One pass of the scan: the codex processes, the rollouts they hold and the
/// remote connections they keep.
fn scan() -> Option<Vec<Owner>> {
    let listed = command_stdout("lsof", &["-nP", "-c", "codex"])?;
    Some(parse_listing(&listed))
}

/// Look for codex processes on a thread of their own, until the UI is gone.
pub(crate) fn spawn(owners: mpsc::Sender<Vec<Owner>>) {
    thread::spawn(move || {
        loop {
            thread::sleep(SCAN_INTERVAL);
            let found = scan().unwrap_or_default(); // lsof missing: no owners
            if owners.send(found).is_err() {
                return;
            }
        }
    });
}

/// The session name as Codex shows it, from `session_index.jsonl` in the
/// codex directory (`~/.codex`).
pub(crate) fn session_name(id: &str, codex_dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(codex_dir.join("session_index.jsonl")).ok()?;
    text.lines().find_map(|line| {
        let value: Value = serde_json::from_str(line).ok()?;
        str_field(&value, "thread_name")
            .filter(|_| str_field(&value, "id") == Some(id))
            .map(str::to_owned)
    })
}

fn codex_dir() -> Option<PathBuf> {
    Some(PathBuf::from(std::env::var_os("HOME")?).join(".codex"))
}

// --------------------------------------------------------------- transcript

/// One model response read from a rollout: its id, its request (the prompts
/// and tool results it answers) and its items.
#[derive(Debug)]
pub(crate) struct Reply {
    /// The id of the API response (`resp_…`).
    pub(crate) id: String,
    pub(crate) model: Option<String>,
    /// The user prompts and tool results written since the previous reply:
    /// what this response answers.
    pub(crate) request: Vec<Value>,
    /// The response's items: `message`, `reasoning` or a tool call.
    pub(crate) content: Vec<Value>,
    /// The token usage of this response, from the usage record.
    pub(crate) usage: Option<Value>,
}

/// The text of a list of `input_text`/`text` blocks, joined.
fn blocks_text(blocks: Option<&Value>) -> String {
    blocks
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    item.get("text")
                        .and_then(Value::as_str)
                        .or_else(|| item.as_str())
                })
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
}

/// Read one rollout line. Prompts and tool results wait in `pending` for the
/// response that answers them; the items of the response in progress
/// accumulate in `current`; a token usage record closes the response and
/// becomes a `Reply`. Settings lines only update `model`.
pub(crate) fn reply_of(
    line: &Value,
    pending: &mut Vec<Value>,
    current: &mut Vec<Value>,
    model: &mut Option<String>,
) -> Option<Reply> {
    let payload = line.get("payload")?;
    match (str_field(line, "type"), str_field(payload, "type")) {
        (Some("event_msg"), Some("thread_settings_applied")) => {
            *model = payload
                .pointer("/thread_settings/model")
                .and_then(Value::as_str)
                .map(str::to_owned);
        }
        (Some("event_msg"), Some("item_completed")) => {
            if payload.pointer("/item/type").and_then(Value::as_str) == Some("UserMessage") {
                let text = blocks_text(payload.get("item").and_then(|item| item.get("content")));
                if !text.is_empty() {
                    pending.push(json!({ "role": "user", "content": text }));
                }
            }
        }
        (Some("response_item"), Some("message")) => {
            if str_field(payload, "role") == Some("assistant") {
                current.push(payload.clone());
            }
        }
        (Some("response_item"), Some("reasoning")) => {
            if !payload.get("summary").and_then(Value::as_array).is_some_and(Vec::is_empty) {
                current.push(payload.clone());
            }
        }
        (Some("response_item"), Some("custom_tool_call") | Some("function_call")) => {
            current.push(payload.clone());
        }
        (Some("response_item"), Some("custom_tool_call_output") | Some("function_call_output")) => {
            let output = blocks_text(
                payload
                    .get("output")
                    .or_else(|| payload.get("content")),
            );
            let call = str_field(payload, "call_id").unwrap_or("a tool");
            pending.push(json!({ "role": "user", "content": format!("(result of {call})\n{output}") }));
        }
        (Some("token_usage_record"), _) => {
            return Some(Reply {
                id: str_field(payload, "response_id").unwrap_or("codex-response").to_owned(),
                model: std::mem::take(model),
                request: std::mem::take(pending),
                content: std::mem::take(current),
                usage: payload.get("usage").cloned(),
            });
        }
        _ => {}
    }
    None
}

/// A rollout that is followed: how far it was read, and what is waiting.
struct Tail {
    path: PathBuf,
    /// Where the next read starts.
    offset: u64,
    /// True until the first line is dropped: a read that starts inside the
    /// file starts inside a line.
    skip_partial: bool,
    /// Bytes after the last line end. Codex may be in the middle of a write,
    /// so a line counts only when its end is on disk.
    unfinished: Vec<u8>,
    /// Prompts and tool results that wait for the response that answers them.
    pending: Vec<Value>,
    /// The items of the response in progress.
    current: Vec<Value>,
    /// The model, from the latest settings line read.
    model: Option<String>,
}

impl Tail {
    fn new(path: PathBuf) -> Self {
        let length = std::fs::metadata(&path).map_or(0, |meta| meta.len());
        let offset = length.saturating_sub(TAIL_START_BYTES);
        Self {
            path,
            offset,
            skip_partial: offset > 0,
            unfinished: Vec::new(),
            pending: Vec::new(),
            current: Vec::new(),
            model: None,
        }
    }

    /// The responses written since the last read.
    fn read(&mut self) -> Vec<Reply> {
        let Ok(mut file) = File::open(&self.path) else {
            return Vec::new();
        };
        if file.seek(SeekFrom::Start(self.offset)).is_err() {
            return Vec::new();
        }
        let read = file.read_to_end(&mut self.unfinished).unwrap_or(0);
        self.offset += read as u64;
        let mut replies = Vec::new();
        while let Some(end) = self.unfinished.iter().position(|&byte| byte == b'\n') {
            let line: Vec<u8> = self.unfinished.drain(..=end).collect();
            if std::mem::take(&mut self.skip_partial) {
                continue;
            }
            if let Ok(value) = serde_json::from_slice::<Value>(&line)
                && let Some(reply) =
                    reply_of(&value, &mut self.pending, &mut self.current, &mut self.model)
                && (!reply.content.is_empty() || !reply.request.is_empty())
            {
                replies.push(reply);
            }
        }
        replies
    }
}

// -------------------------------------------------------------------- state

/// One Codex session: either a rollout readable on disk, or only the bytes of
/// its encrypted connections.
#[derive(Clone, Debug)]
pub(crate) struct Session {
    /// The id of the chat that shows this session.
    pub(crate) id: String,
    /// Who the client is, for the stats block.
    pub(crate) client: String,
    /// The remote endpoint the session talks to, when it is known.
    pub(crate) server: Option<String>,
    /// The rollout file of the session, when it is readable.
    pub(crate) rollout: Option<PathBuf>,
    /// The session's name, from `session_index.jsonl`.
    pub(crate) name: Option<String>,
    pub(crate) sent: u64,
    pub(crate) received: u64,
}

impl Session {
    pub(crate) fn request_note(&self) -> String {
        format!(
            "(encrypted with TLS · about {} bytes sent)",
            human_count(self.sent)
        )
    }

    pub(crate) fn answer_note(&self) -> String {
        format!(
            "(encrypted with TLS · about {} bytes received)\n\
             The token counts are estimates: {BYTES_PER_TOKEN} received bytes count as one token.",
            human_count(self.received)
        )
    }

    /// What the first turn of the chat shows instead of a captured request.
    pub(crate) fn first_turn_note(&self) -> String {
        match &self.rollout {
            Some(path) => format!(
                "(read from the rollout on disk (press o to open):\n{})",
                path.display()
            ),
            None => self.request_note(),
        }
    }
}

/// Bytes that were just added to a session, with the session's new totals.
pub(crate) struct Booked {
    pub(crate) session: Session,
    pub(crate) key: String,
    pub(crate) sent: u64,
    pub(crate) received: u64,
}

/// One TLS connection to the API.
struct TlsFlow {
    key: String,
    /// The remote end, for the direction of the bytes.
    server: Option<String>,
    /// The session this flow feeds, once it is known.
    session: Option<String>,
    /// Bytes not yet booked on the session.
    sent: u64,
    received: u64,
}

/// The plugin's view of the Codex sessions.
#[derive(Default)]
pub(crate) struct Codex {
    flows: HashMap<String, TlsFlow>,
    sessions: HashMap<String, Session>,
    /// The rollouts that are followed, by session id.
    tails: HashMap<String, Tail>,
    /// The flow keys a codex process holds, with their remote end. Packets on
    /// them count as API traffic before the scan has resolved the session.
    owned: HashMap<String, String>,
}

impl Codex {
    /// Count one packet. True when the packet was on a connection to the API,
    /// so the caller can treat it as encrypted Codex traffic.
    pub(crate) fn packet(&mut self, key: &str, src: &str, dst: &str, payload: &str) -> bool {
        if !self.owned.contains_key(key) && !self.flows.contains_key(key) && !names_api_host(payload)
        {
            return false;
        }
        if self.flows.len() >= MAX_FLOWS && !self.flows.contains_key(key) {
            return false;
        }
        let flow = self.flows.entry(key.to_owned()).or_insert_with(|| TlsFlow {
            key: key.to_owned(),
            server: self.owned.get(key).cloned(),
            session: None,
            sent: 0,
            received: 0,
        });
        let bytes = packet_bytes(payload) as u64;
        if flow.server.as_deref() == Some(src) {
            // The server is talking: the client receives the answer.
            flow.received += bytes;
        } else if flow.server.as_deref() == Some(dst) {
            // The client is talking to the server.
            flow.sent += bytes;
        } else {
            // The direction is not known yet: the first scan will say.
            flow.received += bytes;
        }
        true
    }

    /// What the scan found: the sessions a codex process runs. Rollouts are
    /// readable from disk and always win; the bytes of the encrypted
    /// connections only show when no rollout is readable at all.
    pub(crate) fn resolve(&mut self, owners: Vec<Owner>) {
        let readable = owners.iter().any(|owner| !owner.rollouts.is_empty());
        for owner in owners {
            for rollout in owner.rollouts {
                let Some(uuid) = rollout_uuid(&rollout) else {
                    continue;
                };
                let id = format!("codex-{uuid}");
                if self.sessions.contains_key(&id) {
                    continue;
                }
                let session = Session {
                    id: id.clone(),
                    client: format!("Codex (pid {})", owner.pid),
                    server: None,
                    rollout: Some(rollout.clone()),
                    name: codex_dir().and_then(|dir| session_name(&uuid, &dir)),
                    sent: 0,
                    received: 0,
                };
                self.tails.insert(id.clone(), Tail::new(rollout));
                self.sessions.insert(id, session);
            }
            if !readable {
                let id = format!("codex-{}", owner.pid);
                for (key, server) in owner.flows {
                    if self.owned.len() >= MAX_FLOWS {
                        break;
                    }
                    self.owned.insert(key.clone(), server.clone());
                    if !self.sessions.contains_key(&id) {
                        self.sessions.insert(
                            id.clone(),
                            Session {
                                id: id.clone(),
                                client: format!("Codex (pid {})", owner.pid),
                                server: Some(server.clone()),
                                rollout: None,
                                name: None,
                                sent: 0,
                                received: 0,
                            },
                        );
                    }
                    match self.flows.get_mut(&key) {
                        Some(flow) => {
                            flow.server = Some(server);
                            flow.session = Some(id.clone());
                        }
                        None => {
                            self.flows.insert(
                                key.clone(),
                                TlsFlow {
                                    key,
                                    server: Some(server),
                                    session: Some(id.clone()),
                                    sent: 0,
                                    received: 0,
                                },
                            );
                        }
                    }
                }
            }
        }
    }

    /// All the known sessions, so the app can open a chat for each of them.
    pub(crate) fn sessions(&self) -> Vec<Session> {
        self.sessions.values().cloned().collect()
    }

    /// Move the waiting bytes of every flow to its session.
    pub(crate) fn settle(&mut self) -> Vec<Booked> {
        let mut booked = Vec::new();
        for flow in self.flows.values_mut() {
            let Some(session_id) = flow.session.as_ref() else {
                continue;
            };
            let Some(session) = self.sessions.get_mut(session_id) else {
                continue;
            };
            let sent = std::mem::take(&mut flow.sent);
            let received = std::mem::take(&mut flow.received);
            if sent == 0 && received == 0 {
                continue;
            }
            session.sent += sent;
            session.received += received;
            booked.push(Booked {
                session: session.clone(),
                key: flow.key.clone(),
                sent,
                received,
            });
        }
        booked
    }

    /// The rollout on disk of the session a chat shows.
    pub(crate) fn transcript(&self, chat_id: &str) -> Option<&Path> {
        self.sessions.get(chat_id)?.rollout.as_deref()
    }

    /// The responses the followed rollouts gained since the last call, with
    /// the id of the session each belongs to.
    pub(crate) fn read_transcripts(&mut self) -> Vec<(String, Vec<Reply>)> {
        self.tails
            .iter_mut()
            .map(|(id, tail)| (id.clone(), tail.read()))
            .filter(|(_, replies)| !replies.is_empty())
            .collect()
    }
}
