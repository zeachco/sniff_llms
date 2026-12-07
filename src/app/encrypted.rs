//! Showing the sessions the sniffer cannot read: the Claude Code plugin counts
//! their bytes, and this turns each session into a chat marked as encrypted.

use crate::app::App;
use crate::chat::Chat;
use crate::chat::turn::{SegKind, Turn};
use crate::capture::resolve_binary;
use crate::addons::claudecode::{Owner, Reply};
use crate::addons::{REQUEST_MIN_BYTES, estimated_chars};
use crate::addons::codex::{Booked, Owner as CodexOwner, Reply as CodexReply};
use crate::json::str_field;
use serde_json::{Value, json};
use std::process::{Command, Stdio};
use std::time::Instant;

/// What an encrypted chat shows where a readable one shows its model and its
/// finish reason.
const ENCRYPTED: &str = "encrypted";

impl App {
    /// Hand a packet to the Claude Code plugin. True when the packet was on an
    /// encrypted flow to the Anthropic API, which ends its handling.
    pub(crate) fn encrypted_packet(&mut self, key: &str, src: &str, dst: &str, payload: &str) -> bool {
        // A flow that already carries readable LLM traffic is never encrypted.
        if self.flows.contains_key(key) || !self.claudecode.packet(key, src, dst, payload) {
            return false;
        }
        self.book_encrypted(key);
        true
    }

    /// Hand a packet to the Codex plugin. True when the packet was on a
    /// connection to the OpenAI API, which ends its handling. A flow already
    /// admitted as readable LLM traffic is left to the normal path.
    pub(crate) fn codex_packet(&mut self, key: &str, src: &str, dst: &str, payload: &str) -> bool {
        if self.flows.contains_key(key) || !self.codex.packet(key, src, dst, payload) {
            return false;
        }
        true
    }

    /// The scan thread found the codex processes and their rollout files and
    /// connections: open a chat for every session, and put the bytes of the
    /// unreadable sessions on their chats.
    pub(crate) fn codex_scan(&mut self, owners: Vec<CodexOwner>) {
        self.codex.resolve(owners);
        for session in self.codex.sessions() {
            self.open_codex_session(&session);
        }
        for booked in self.codex.settle() {
            self.book_codex(booked);
        }
    }

    /// The chat of a Codex session, opened on first sight. A session whose
    /// rollout is readable shows that file in the first turn; the others are
    /// the encrypted ones.
    fn open_codex_session(&mut self, session: &crate::addons::codex::Session) {
        if self.ignored.contains(&session.id) || self.index_of(&session.id).is_some() {
            return;
        }
        let model = if session.rollout.is_some() { String::new() } else { ENCRYPTED.to_owned() };
        let mut chat = Chat::new(
            session.id.clone(),
            None,
            model,
            String::new(),
            session.server.clone(),
            None,
            Some(session.client.clone()),
        );
        chat.backend = Some("openai".into());
        chat.name = session.name.clone();
        chat.turns
            .last_mut()
            .expect("a chat always has a turn")
            .request = Some(Value::String(session.first_turn_note()));
        self.place_chat(chat, None);
    }

    /// Put the flow's new bytes on the chat of an unreadable Codex session,
    /// opening the chat when it is the first traffic of that session.
    fn book_codex(&mut self, booked: Booked) {
        if booked.session.rollout.is_some() {
            return; // the rollout's text is the session's content
        }
        let session = &booked.session;
        if self.ignored.contains(&session.id) {
            return;
        }
        let index = match self.index_of(&session.id) {
            Some(index) => index,
            None => {
                let mut chat = Chat::new(
                    session.id.clone(),
                    None,
                    ENCRYPTED.into(),
                    booked.key.clone(),
                    session.server.clone(),
                    None,
                    Some(session.client.clone()),
                );
                chat.backend = Some("openai".into());
                chat.name = session.name.clone();
                self.place_chat(chat, None)
            }
        };
        let chat = &mut self.chats[index];
        chat.last_activity = Instant::now();
        let turn = &mut chat.turns[0];
        turn.chunks += 1;
        // A finish reason, so the chat counts as running only while bytes move.
        turn.finish = Some(ENCRYPTED.into());
        turn.request = Some(Value::String(session.request_note()));
        turn.answer = session.answer_note();
        if booked.sent >= REQUEST_MIN_BYTES {
            turn.close_active();
        }
        // The difference of two totals, so the rounding of one packet is not
        // lost on every packet.
        let before = estimated_chars(session.received - booked.received);
        turn.push_chars(
            SegKind::Encrypted,
            estimated_chars(session.received) - before,
        );
    }

    /// The lookup thread found (or did not find) the process behind a flow.
    pub(crate) fn encrypted_owner(&mut self, owner: Owner) {
        let key = owner.key.clone();
        self.claudecode.resolve(owner);
        self.book_encrypted(&key);
    }

    /// Put the flow's new bytes on the chat of its session, opening the chat
    /// when it is the first traffic of that session.
    fn book_encrypted(&mut self, key: &str) {
        let Some(booked) = self.claudecode.settle(key) else {
            return;
        };
        let session = &booked.session;
        if self.ignored.contains(&session.id) {
            return;
        }
        let index = match self.index_of(&session.id) {
            Some(index) => index,
            None => {
                let mut chat = Chat::new(
                    session.id.clone(),
                    None,
                    ENCRYPTED.into(),
                    key.into(),
                    Some(session.server.clone()),
                    None,
                    Some(session.client.clone()),
                );
                chat.backend = Some("anthropic".into());
                chat.name = session.recorded.name.clone();
                self.place_chat(chat, None)
            }
        };
        let chat = &mut self.chats[index];
        chat.last_activity = Instant::now();
        let turn = &mut chat.turns[0];
        turn.chunks += 1;
        // A finish reason, so the chat counts as running only while bytes move.
        turn.finish = Some(ENCRYPTED.into());
        turn.request = Some(Value::String(session.request_note()));
        turn.answer = session.answer_note();
        // A session with a transcript shows its real output in the next turns
        // (`follow_transcripts`); an estimate here would count it twice.
        if session.recorded.transcript.is_some() {
            return;
        }
        if booked.sent >= REQUEST_MIN_BYTES {
            turn.close_active();
        }
        // The difference of two totals, so the rounding of one packet is not
        // lost on every packet.
        let before = estimated_chars(session.received - booked.received);
        turn.push_chars(SegKind::Encrypted, estimated_chars(session.received) - before);
    }

    /// Auto-clean encrypted sessions the way finished readable chats are
    /// cleaned: an encrypted chat shows only a byte count, so once its bytes
    /// have stopped for the live-grace window there is nothing to see, and
    /// nothing to keep. A session whose bytes still move is running, and a
    /// chat a transcript fills with real content no longer finishes as
    /// `encrypted`, so neither is touched here.
    pub(crate) fn auto_clean_encrypted(&mut self) {
        if !self.auto_clean {
            return;
        }
        let done: Vec<usize> = self
            .chats
            .iter()
            .enumerate()
            .filter(|(_, chat)| chat.finish() == Some(ENCRYPTED) && chat.is_cleanable())
            .map(|(index, _)| index)
            .rev()
            .collect();
        if done.is_empty() {
            return;
        }
        let cleaned = done.len();
        for index in done {
            self.close_at(index);
        }
        self.status = format!(
            "auto-cleaned {cleaned} encrypted chat{} · nothing to see",
            if cleaned == 1 { "" } else { "s" }
        );
    }

    /// Read what the followed transcripts gained and add it to their chats:
    /// one turn for each API response, with its thinking, text and tool calls.
    pub(crate) fn follow_transcripts(&mut self) {
        for (id, replies) in self.claudecode.read_transcripts() {
            let Some(index) = self.index_of(&id) else {
                continue; // closed by the user
            };
            let chat = &mut self.chats[index];
            chat.last_activity = Instant::now();
            for reply in replies {
                apply_reply(chat, reply);
            }
        }
        for (id, replies) in self.codex.read_transcripts() {
            let Some(index) = self.index_of(&id) else {
                continue; // closed by the user
            };
            let chat = &mut self.chats[index];
            chat.last_activity = Instant::now();
            for reply in replies {
                apply_codex_reply(chat, reply);
            }
        }
    }

    /// Open the transcript Claude Code keeps on disk for the selected chat, in
    /// the desktop's text editor.
    pub(crate) fn open_transcript(&mut self) {
        let transcript = self
            .chats
            .get(self.selected)
            .and_then(|chat| {
                self.claudecode
                    .transcript(chat.id())
                    .or_else(|| self.codex.transcript(chat.id()))
            });
        let Some(path) = transcript else {
            self.status = "no transcript on disk for this chat".into();
            return;
        };
        // `open -t` picks the text editor: a `.jsonl` file has no default app.
        let (opener, flags): (&str, &[&str]) = if cfg!(target_os = "macos") {
            ("open", &["-t"])
        } else {
            ("xdg-open", &[])
        };
        let started = resolve_binary(opener).map(|program| {
            Command::new(program)
                .args(flags)
                .arg(path)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
        });
        self.status = match started {
            Some(Ok(_)) => format!("opened {}", path.display()),
            Some(Err(err)) => format!("{opener} failed: {err}"),
            None => format!("`{opener}` not found; the transcript is {}", path.display()),
        };
    }
}

/// Add one response read from a Codex rollout to its turn, opening the turn
/// when the response starts a new API response.
fn apply_codex_reply(chat: &mut Chat, reply: CodexReply) {
    if chat.last().id != reply.id {
        let request = json!({ "messages": reply.request });
        chat.turns.push(Turn::new(reply.id, Some(request)));
    }
    if let Some(model) = reply.model {
        chat.model = model;
    }
    let turn = chat.turns.last_mut().expect("a chat always has a turn");
    turn.chunks += 1;
    for block in &reply.content {
        render_codex_block(turn, block);
    }
    if reply.usage.is_some() {
        turn.usage = reply.usage;
    }
    turn.close_active();
}

/// One item of a Codex answer, as the turn shows it: the message text, the
/// thinking summaries, or a tool call.
fn render_codex_block(turn: &mut Turn, block: &Value) {
    match str_field(block, "type") {
        Some("message") => {
            if let Some(items) = block.get("content").and_then(Value::as_array) {
                for item in items {
                    if str_field(item, "type") == Some("output_text") {
                        turn.append_block(SegKind::Answer, str_field(item, "text").unwrap_or(""));
                    }
                }
            }
        }
        Some("reasoning") => {
            if let Some(summaries) = block.get("summary").and_then(Value::as_array) {
                for summary in summaries {
                    let text = summary
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| str_field(summary, "text").map(str::to_owned))
                        .unwrap_or_default();
                    if !text.is_empty() {
                        turn.append_block(SegKind::Thinking, &text);
                    }
                }
            }
        }
        Some("custom_tool_call") | Some("function_call") => {
            turn.append_tool_call(
                str_field(block, "call_id").unwrap_or_default(),
                str_field(block, "name").unwrap_or_default(),
                str_field(block, "input")
                    .or_else(|| str_field(block, "arguments"))
                    .map(str::to_owned)
                    .unwrap_or_default(),
            );
        }
        _ => {}
    }
}

/// Add one transcript line of the model to its turn, opening the turn when the
/// line is the first of a new API response.
fn apply_reply(chat: &mut Chat, reply: Reply) {
    if chat.last().id != reply.id {
        let request = json!({ "messages": reply.request });
        chat.turns.push(Turn::new(reply.id, Some(request)));
    }
    if let Some(model) = reply.model {
        chat.model = model;
    }
    let turn = chat.turns.last_mut().expect("a chat always has a turn");
    turn.chunks += 1;
    for block in &reply.content {
        match str_field(block, "type") {
            Some("thinking") => {
                turn.append_block(SegKind::Thinking, str_field(block, "thinking").unwrap_or(""))
            }
            Some("text") => {
                turn.append_block(SegKind::Answer, str_field(block, "text").unwrap_or(""))
            }
            Some("tool_use") => turn.append_tool_call(
                str_field(block, "id").unwrap_or_default(),
                str_field(block, "name").unwrap_or_default(),
                block.get("input").map(Value::to_string).unwrap_or_default(),
            ),
            _ => {}
        }
    }
    if reply.usage.is_some() {
        turn.usage = reply.usage;
    }
    if let Some(stop) = reply.stop {
        turn.finish = Some(stop);
        turn.close_active();
    }
}
