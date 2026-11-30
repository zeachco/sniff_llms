//! The Claude Code plugin.
//!
//! Claude Code talks to the Anthropic API over TLS, so the sniffer cannot read
//! its prompts or its answers. Three facts stay visible, and this module turns
//! them into a session the UI can show:
//!
//! * Which connections go to the Anthropic API: the server address is in the
//!   range Anthropic publishes, or the TLS ClientHello names the API host.
//! * Which process owns each connection: `lsof` maps the client port to a pid,
//!   and `ps` names that pid. This is how a connection becomes "Claude Code"
//!   and not only "some client of the API".
//! * How many bytes travel each way. The received bytes give a rough token
//!   count, see `BYTES_PER_TOKEN`.
//!
//! Claude Code also writes `~/.claude/sessions/<pid>.json` for each running
//! process. That file names the session and leads to its transcript, so a
//! session that is unreadable on the wire can still be opened from disk.
//!
//! The process lookup runs on its own thread, like the llama.cpp poller, so a
//! slow `lsof` cannot stall the redraw loop. Bytes seen before the answer
//! arrives wait in the flow and are booked when the owner is known.

use crate::capture::command_stdout;
use crate::llamacpp::split_host_port;
use crate::json::str_field;
use crate::text::human_count;
use serde_json::Value;
use std::collections::HashMap;
use std::net::Ipv4Addr;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

/// Host names of the API, as a TLS ClientHello carries them in clear text.
const API_HOSTS: &[&str] = &["api.anthropic.com"];
const TLS_PORT: u16 = 443;
/// Encrypted flows remembered; later ones are not admitted.
const MAX_FLOWS: usize = 2000;
/// Received bytes that count as one output token. This is an estimate, not a
/// measurement: a streamed answer is a series of SSE events, and each event
/// spends about 150 bytes (event framing, HTTP/2 frame, TLS record) to carry a
/// few tokens of text. Compression on the stream, thinking blocks and tool
/// calls all move the real figure, so the result can be wrong by a factor of
/// two or three. Compare with the `output_tokens` of a known session to tune it.
pub(crate) const BYTES_PER_TOKEN: u64 = 50;
/// Characters per token, the same figure `Segment::tokens` divides by.
const CHARS_PER_TOKEN: u64 = 4;
/// A packet from the client at least this large is a new request, which ends
/// the answer in progress. Smaller ones are HTTP/2 window updates and pings.
pub(crate) const REQUEST_MIN_BYTES: u64 = 1024;

// ---------------------------------------------------------------- detection

/// True for the API addresses Anthropic publishes (160.79.104.0/23), port 443.
/// This finds a connection that was already open when the capture started.
pub(crate) fn is_api_address(endpoint: &str) -> bool {
    let Some((host, TLS_PORT)) = split_host_port(endpoint) else {
        return false;
    };
    host.parse::<Ipv4Addr>()
        .is_ok_and(|ip| matches!(ip.octets(), [160, 79, 104 | 105, _]))
}

/// The bytes of a packet. A byte that is not text reaches us as one `.` or one
/// U+FFFD (see `capture::decode_lines`), so characters count bytes better than
/// the length of the string does.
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
    binary * 3 > packet_bytes(payload) && API_HOSTS.iter().any(|host| payload.contains(host))
}

/// The output characters that `bytes` of encrypted answer stand for.
pub(crate) fn estimated_chars(bytes: u64) -> usize {
    (bytes * CHARS_PER_TOKEN / BYTES_PER_TOKEN) as usize
}

// ------------------------------------------------------------------ process

/// The process that owns the client end of a connection.
#[derive(Clone, Debug, Default)]
pub(crate) struct Process {
    pub(crate) pid: u32,
    /// The full command line, as `ps` prints it.
    pub(crate) command: String,
    /// What Claude Code recorded on disk for this pid, when it did.
    pub(crate) recorded: Option<Recorded>,
}

/// What `~/.claude/sessions/<pid>.json` says about a running Claude Code.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Recorded {
    /// The session's name, as Claude Code shows it.
    pub(crate) name: Option<String>,
    /// The transcript: one JSON line per message, under `~/.claude/projects`.
    pub(crate) transcript: Option<PathBuf>,
}

/// Read a session record. The transcript of session `<id>` started in `<cwd>`
/// is `<claude_dir>/projects/<cwd, every non-alphanumeric character as ->/<id>.jsonl`.
pub(crate) fn recorded_session(record: &Value, claude_dir: &Path) -> Recorded {
    let transcript = str_field(record, "sessionId")
        .zip(str_field(record, "cwd"))
        .map(|(id, cwd)| {
            let project: String = cwd
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
                .collect();
            claude_dir
                .join("projects")
                .join(project)
                .join(format!("{id}.jsonl"))
        });
    Recorded {
        name: str_field(record, "name").map(str::to_owned),
        transcript,
    }
}

/// The record of one pid, with the transcript only when the file exists.
fn recorded_for(pid: u32) -> Option<Recorded> {
    let claude_dir = PathBuf::from(std::env::var_os("HOME")?).join(".claude");
    let text = std::fs::read_to_string(claude_dir.join(format!("sessions/{pid}.json"))).ok()?;
    let mut recorded = recorded_session(&serde_json::from_str(&text).ok()?, &claude_dir);
    recorded.transcript = recorded.transcript.filter(|path| path.is_file());
    Some(recorded)
}

impl Process {
    /// The program name without its directory. The arguments are left out:
    /// they can hold a prompt.
    fn program(&self) -> &str {
        let first = self.command.split_whitespace().next().unwrap_or("?");
        first.rsplit('/').next().unwrap_or(first)
    }

    /// The native binary runs as `claude`; the npm package runs as `node` with
    /// a `claude-code` path in its arguments.
    pub(crate) fn is_claude_code(&self) -> bool {
        self.program() == "claude" || self.command.contains("claude-code")
    }
}

/// A question for the lookup thread: who owns this client endpoint?
pub(crate) struct Ask {
    key: String,
    client: String,
}

/// The answer. `None` when the process is not visible: `lsof` is missing, the
/// process belongs to another user, or the client is another machine.
pub(crate) struct Owner {
    pub(crate) key: String,
    pub(crate) process: Option<Process>,
}

/// The first pid in `lsof -Fp` output, which prints one `p<pid>` line per
/// process.
pub(crate) fn lsof_pid(listed: &str) -> Option<u32> {
    listed
        .lines()
        .find_map(|line| line.strip_prefix('p')?.parse().ok())
}

fn owner_of(client: &str) -> Option<Process> {
    let (host, port) = split_host_port(client)?;
    let address = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    let selector = format!("-iTCP@{address}:{port}");
    let listed = command_stdout("lsof", &["-nP", &selector, "-sTCP:ESTABLISHED", "-Fp"])?;
    let pid = lsof_pid(&listed)?;
    let command = command_stdout("ps", &["-p", &pid.to_string(), "-o", "args="])?;
    Some(Process {
        pid,
        command: command.trim().to_owned(),
        recorded: recorded_for(pid),
    })
}

/// Answer the process questions on their own thread, until the UI is gone.
pub(crate) fn spawn(asks: mpsc::Receiver<Ask>, owners: mpsc::Sender<Owner>) {
    thread::spawn(move || {
        for ask in asks {
            let owner = Owner {
                process: owner_of(&ask.client),
                key: ask.key,
            };
            if owners.send(owner).is_err() {
                return;
            }
        }
    });
}

// -------------------------------------------------------------------- state

/// One client of the API: a process, with the bytes of all its connections.
#[derive(Clone, Debug)]
pub(crate) struct Session {
    /// The id of the chat that shows this session.
    pub(crate) id: String,
    /// Who the client is, for the stats block.
    pub(crate) client: String,
    pub(crate) server: String,
    pub(crate) sent: u64,
    pub(crate) received: u64,
    /// The session's name and transcript, when Claude Code recorded them.
    pub(crate) recorded: Recorded,
}

impl Session {
    pub(crate) fn request_note(&self) -> String {
        format!(
            "(encrypted with TLS · about {} bytes sent)",
            human_count(self.sent)
        )
    }

    pub(crate) fn answer_note(&self) -> String {
        let mut note = format!(
            "(encrypted with TLS · about {} bytes received)\n\
             The token counts are estimates: {BYTES_PER_TOKEN} received bytes count as one token.",
            human_count(self.received)
        );
        if let Some(transcript) = &self.recorded.transcript {
            note.push_str(&format!(
                "\n\nThe readable transcript is on disk (press o to open it):\n{}",
                transcript.display()
            ));
        }
        note
    }
}

/// Bytes that were just added to a session, with the session's new totals.
pub(crate) struct Booked {
    pub(crate) session: Session,
    pub(crate) sent: u64,
    pub(crate) received: u64,
}

/// One TLS connection to the API.
struct TlsFlow {
    client: String,
    server: String,
    /// The session this flow feeds, once its owner is known.
    session: Option<String>,
    /// Bytes not yet booked on the session.
    sent: u64,
    received: u64,
}

/// The session id and the client label for a flow's owner.
fn identify(process: Option<&Process>, client: &str) -> (String, String) {
    match process {
        Some(process) if process.is_claude_code() => (
            format!("claude-code-{}", process.pid),
            format!("Claude Code (pid {})", process.pid),
        ),
        Some(process) => (
            format!("anthropic-client-{}", process.pid),
            format!("{} (pid {})", process.program(), process.pid),
        ),
        None => {
            let host = split_host_port(client).map_or(client, |(host, _)| host);
            (
                format!("anthropic-client-{host}"),
                format!("unknown process at {host}"),
            )
        }
    }
}

/// The plugin's view of the encrypted Anthropic API traffic.
#[derive(Default)]
pub(crate) struct ClaudeCode {
    flows: HashMap<String, TlsFlow>,
    sessions: HashMap<String, Session>,
    /// The lookup thread. `None` until `connect`, and in tests.
    asks: Option<mpsc::Sender<Ask>>,
}

impl ClaudeCode {
    pub(crate) fn connect(&mut self, asks: mpsc::Sender<Ask>) {
        self.asks = Some(asks);
    }

    /// Count one packet. False when the packet is not on an encrypted flow to
    /// the API, so the caller can treat it as ordinary traffic.
    pub(crate) fn packet(&mut self, key: &str, src: &str, dst: &str, payload: &str) -> bool {
        if !self.flows.contains_key(key) && !self.admit(key, src, dst, payload) {
            return false;
        }
        let flow = self.flows.get_mut(key).expect("the flow was just admitted");
        let bytes = packet_bytes(payload) as u64;
        if src == flow.server {
            flow.received += bytes;
        } else {
            flow.sent += bytes;
        }
        true
    }

    /// Remember a new flow when one of its ends is the API, and ask who owns
    /// the other end.
    fn admit(&mut self, key: &str, src: &str, dst: &str, payload: &str) -> bool {
        let (client, server) = if is_api_address(dst) || names_api_host(payload) {
            (src, dst)
        } else if is_api_address(src) {
            (dst, src)
        } else {
            return false;
        };
        if self.flows.len() >= MAX_FLOWS {
            return false;
        }
        if let Some(asks) = &self.asks {
            let _ = asks.send(Ask {
                key: key.to_owned(),
                client: client.to_owned(),
            });
        }
        self.flows.insert(
            key.to_owned(),
            TlsFlow {
                client: client.to_owned(),
                server: server.to_owned(),
                session: None,
                sent: 0,
                received: 0,
            },
        );
        true
    }

    /// Attach a flow to the session of its owner.
    pub(crate) fn resolve(&mut self, owner: Owner) {
        let Some(flow) = self.flows.get_mut(&owner.key) else {
            return;
        };
        let (id, client) = identify(owner.process.as_ref(), &flow.client);
        flow.session = Some(id.clone());
        let session = self.sessions.entry(id.clone()).or_insert(Session {
            id,
            client,
            server: flow.server.clone(),
            sent: 0,
            received: 0,
            recorded: Recorded::default(),
        });
        // Every new connection brings a fresh record: `/clear` and `/resume`
        // change the session of a process that keeps its pid.
        if let Some(recorded) = owner.process.and_then(|process| process.recorded) {
            session.recorded = recorded;
        }
    }

    /// The transcript on disk of the session a chat shows.
    pub(crate) fn transcript(&self, chat_id: &str) -> Option<&Path> {
        self.sessions.get(chat_id)?.recorded.transcript.as_deref()
    }

    /// Move a flow's waiting bytes to its session. `None` while the owner of
    /// the flow is not known yet.
    pub(crate) fn settle(&mut self, key: &str) -> Option<Booked> {
        let flow = self.flows.get_mut(key)?;
        let session = self.sessions.get_mut(flow.session.as_ref()?)?;
        let sent = std::mem::take(&mut flow.sent);
        let received = std::mem::take(&mut flow.received);
        session.sent += sent;
        session.received += received;
        Some(Booked {
            session: session.clone(),
            sent,
            received,
        })
    }
}
