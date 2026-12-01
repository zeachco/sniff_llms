//! Add-ons beyond the raw capture: the probes of the local llama.cpp
//! servers, and the encrypted sessions of the coding agents (Claude Code,
//! Codex) — what they say, and where their conversations live on disk.

pub(crate) mod claudecode;
pub(crate) mod codex;
pub(crate) mod llamacpp;
