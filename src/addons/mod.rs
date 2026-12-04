//! Add-ons beyond the raw capture: the probes of the local llama.cpp
//! servers, and the encrypted sessions of the coding agents (Claude Code,
//! Codex) — what they say, and where their conversations live on disk.

pub(crate) mod claudecode;
pub(crate) mod codex;
pub(crate) mod llamacpp;
pub(crate) mod usage;

// ------------------------------------------------- shared agent-session rules

/// The port the agent APIs answer on.
pub(crate) const TLS_PORT: u16 = 443;
/// Encrypted flows remembered; later ones are not admitted.
pub(crate) const MAX_FLOWS: usize = 2000;
/// A packet from the client at least this large is a new request, which ends
/// the answer in progress. Smaller ones are HTTP/2 window updates and pings.
pub(crate) const REQUEST_MIN_BYTES: u64 = 1024;
/// Received bytes that count as one output token. This is an estimate, not a
/// measurement: a streamed answer is a series of SSE events, and each event
/// spends about 150 bytes (event framing, HTTP/2 frame, TLS record) to carry a
/// few tokens of text. Compression on the stream, thinking blocks and tool
/// calls all move the real figure, so the result can be wrong by a factor of
/// two or three. Compare with the `output_tokens` of a known session to tune it.
pub(crate) const BYTES_PER_TOKEN: u64 = 50;
/// Characters per token, the same figure `Segment::tokens` divides by.
pub(crate) const CHARS_PER_TOKEN: u64 = 4;

/// The bytes of a packet. A byte that is not text reaches us as one `.` or one
/// U+FFFD (see `capture::decode_lines`), so characters count bytes better than
/// the length of the string does.
pub(crate) fn packet_bytes(payload: &str) -> usize {
    payload.chars().count()
}

/// The output characters that `bytes` of encrypted answer stand for.
pub(crate) fn estimated_chars(bytes: u64) -> usize {
    (bytes * CHARS_PER_TOKEN / BYTES_PER_TOKEN) as usize
}
