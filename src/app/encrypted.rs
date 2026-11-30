//! Showing the sessions the sniffer cannot read: the Claude Code plugin counts
//! their bytes, and this turns each session into a chat marked as encrypted.

use crate::app::App;
use crate::chat::Chat;
use crate::chat::turn::SegKind;
use crate::capture::resolve_binary;
use crate::claudecode::{Owner, REQUEST_MIN_BYTES, estimated_chars};
use serde_json::Value;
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
        if booked.sent >= REQUEST_MIN_BYTES {
            turn.close_active();
        }
        // The difference of two totals, so the rounding of one packet is not
        // lost on every packet.
        let before = estimated_chars(session.received - booked.received);
        turn.push_chars(SegKind::Encrypted, estimated_chars(session.received) - before);
    }

    /// Open the transcript Claude Code keeps on disk for the selected chat, in
    /// the desktop's text editor.
    pub(crate) fn open_transcript(&mut self) {
        let transcript = self
            .chats
            .get(self.selected)
            .and_then(|chat| self.claudecode.transcript(chat.id()));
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
