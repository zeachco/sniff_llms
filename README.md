# sniff-llms

Passive llama.cpp HTTP/SSE inspector using `ngrep` and ratatui. The server does
not need to be restarted. Packet capture is the only privileged part, and the
program arranges it itself: `pkexec` where polkit exists, `sudo` otherwise, and
nothing at all when the account may already read the capture device (root, or
the macOS ChmodBPF drop-in). The dotfiles setup installs `ngrep` and provides a
`sniff_llms` shell alias, so the inspector can be launched from any directory:

```bash
sniff_llms                    # interfaces picked for you
sniff_llms --interface lo0    # only the local router
sniff_llms -i en0,utun3       # LAN and VPN, one ngrep each
```

The alias runs `cargo run --release --` against this project's manifest and
passes through all additional arguments.

https://github.com/user-attachments/assets/be4da6ce-6ed5-4b50-b328-16e78440332c

## Interfaces and capture rights

BSD/macOS libpcap has no `any` pseudo-device: interfaces have to be named and
one `ngrep` runs per interface. macOS therefore defaults to `lo0` (where a local
llama.cpp router usually lives) plus the interface carrying the default route,
and refuses `--interface any` with the list of names the machine actually has.
On Linux `any` still covers every leg in one capture and remains the default.
`--dry-run` prints the interfaces, the `ngrep` that was found, and how it would
be elevated, without starting anything; `--no-elevate` forbids `sudo`/`pkexec`
and reports what the device said instead.

Rights are read from the machine rather than assumed. On Linux capture is
`CAP_NET_RAW`, not a uid, and can be granted invisibly to this program — `setcap`
on the `ngrep` binary, an ambient capability in a unit — so a non-root first
attempt is made unprivileged and only a fast death escalates. `ngrep` is
`brew install ngrep` on macOS, `apt install ngrep` on Debian, `pacman -S ngrep`
(Arch, `extra`); `NGREP=/path/to/ngrep` overrides the search. Helpers are
located by absolute path before `sudo` runs, so a `secure_path` that omits the
Homebrew bin directory does not hide `ngrep` — or the `ollama` used by `R`.

Capture listens on **all local TCP ports**, not a single one. Every packet is
then classified by its HTTP framing (status line vs request line) or, for bare
SSE data, by its JSON shape (`choices`/`completion` ⇒ response, `messages`/
`prompt` ⇒ request). A cheap pre-filter (`/completions` path or LLM JSON keys)
drops non-LLM traffic before any flow is created, and a chat is only opened
when a response object carries both an `id` and a body (`choices`/`completion`/
`prompt`). The LLM server endpoint for each flow is learned from the first
framed packet, so requests and responses on any port pair up correctly. When a
router mirrors the same response ID across multiple port pairs, the first
observed flow owns one conversation tab and chunks from the other legs are
ignored, preventing duplicated streamed output.

llama.cpp's `/systemone` endpoint (a decision model, for example a classifier)
is also read. Its bodies have no `messages`, no `choices` and no response id,
so they are shown in the chat shape: the questions and their options as the
system message, the `state` as the user message, and the answer as the choice,
its confidence and the probability of each option. The chat id is made from
the response content.

Requests are composed into threads, and a response that continues a previous
one is appended to the same tab instead of opening a new one. The evidence, in
order:

1. **Declared thread id.** A request header (`x-session-id`, `x-session-affinity`,
   `session_id`, `x-conversation-id`, `conversation_id`, `x-thread-id`,
   `thread_id`, `x-chat-id`, `chat_id`) or body field (`prompt_cache_key`,
   `conversation_id`, `session_id`, `thread_id`, also under `metadata`). Values
   shorter than 8 characters are ignored as too generic. When a client declares
   one, it is authoritative: same id merges, different ids never merge, even if
   the content looks related. The stats panel shows it as `Thread:`.
2. **Tool-call id.** The new request echoes the assistant `tool_calls` that the
   previous turn emitted. Works when the previous request was never captured or
   the client rewrites its history between calls (dynamic system prompts). Ids
   are unique, so identical-looking parallel sessions stay apart.
3. **History prefix** followed by tool output.
4. **Same keep-alive connection** as a tool-call finish, when the request was
   missed entirely.

Each such response becomes a new *turn* in the chat, and only the messages it
added are rendered. If a conversation was still split (for example traffic
captured before capture was running), select the later tab and press `m` to
merge it into the one on its left.

A **subagent generation** is deliberately *not* merged into its parent: it is a
separate process with its own context and history. It gets its own tab, placed
right after the parent's tabs and prefixed with `↳`, so parent and child stay
one visual group without corrupting either transcript. Detection uses the
parent's unfinished tool call named `subagent` / `spawn_agent` / `task` /
`delegate`: the child request must carry a subagent profile prompt (or the
request was missed, which leaves timing and the open call), and the child
tool-call brief is matched against the parent's arguments when both bodies were
captured. Grouping is bounded to the last 5 minutes of parent activity. To
regroup tabs by hand, press `g` on the parent, select the child, then press `g`
again: the child's subtree moves right after the parent's. `u` ungroups the
selected tab; closing a parent reparents its children instead of
dropping them. When a router backend leg wins a response id, request metadata
from the mirrored client leg (including the declared thread id) is adopted
without appending the stream twice.

Keys: `Left/Right` switch chats, `/` filters the tabs (see below), `n` jumps
to the next running chat, `Up/Down`
scroll, `Home`/`PgUp`/`PgDn` jump to the top or page the body, `End` resumes
following, `x` closes and forgets a chat, `X` closes every finished chat at
once, `m` merges the selected chat into the previous one as a continuation,
`g` marks the selected tab as a group parent (press it again on the child to
attach it), `u` ungroups it, `t` hides or shows the request sections, `S` opens
the stats view, `d` writes
`~/chat-id-{id}.log`, `c` toggles auto-clean (on by default: closes sessions
that finished with `tool_calls`, `stop` or `end_turn` 30 seconds after their
last chunk, and encrypted sessions once their bytes stop — there is nothing to see in them anyway; never a
session still streaming), `r` renames the current chat (`Enter` saves, `Esc` cancels, blank
clears), `R` asks a local model for a short name, `?` toggles the full keymap,
and `q` quits. The
bottom line shows the status message; the keymap is one `?` press away.
Tabs are also selected by a click, the wheel scrolls the body or the timeline
under the pointer, and a click on a timeline row jumps the body to that
segment. When the body is scrolled away from the stream its title shows
`paused` until `End` resumes following.

`/` opens the filter prompt. The tab bar then shows only the chats whose name,
id, model, client or backend contains the text. Case is ignored. With more
than one word, a chat must contain each word: `anthropic ped-14883` keeps the
Anthropic chats that have `ped-14883` in their name. A word with the prefix
`!` removes the chats that contain it: `!claude` hides each chat that contains
`claude`, and `anthropic !opus` keeps the Anthropic chats that do not contain
`opus`. The tab bar narrows while
you type. `Enter` keeps the filter and closes the prompt, `Esc` removes the
filter. While a filter is set, `Left/Right`, `n` and `X` work on the visible
chats only.

The left column is a timeline of the selected chat: one entry per generated
run of **thinking**, **answer**, or **tool** call, in generation order. Each
entry shows its estimated token count (from characters) and the wall-clock time
it took to generate. The active entry is marked and bold. Turn boundaries are
shown when a chat has more than one turn. The timeline follows the active
entry while the body follows the stream, so the marker never leaves the pane;
the wheel over the timeline scrolls it independently.

The `t` key hides the `=== REQUEST ===` sections of the body pane behind a
one-line summary (`(hidden: N messages — press t to show)`), so long system
prompts stop burying the answer; the dump written by `d` always keeps the
full request regardless.

The sticky statistics panel shows the name (when set), model, completion
state, packet count, flow, declared thread id, parent id (for a grouped
subagent), token usage, tool-call count, turn count, and llama.cpp timing data
when those fields are present in the streamed JSON.
Conversation tabs use the custom name when set, otherwise middle-elided IDs.
A tab takes the color of the last generated thing: orange for a tool call, gray
for thinking, white for an answer, and green before any output. The selected tab
is underlined. When the tabs are wider than the terminal, the bar windows around
the selected one and shows a `+N` count on either side for the hidden tabs.

New chats never steal the selection; they are appended and shown in the tab
bar, and the status line records their captured ID.

## Claude Code and other encrypted sessions

Claude Code talks to the Anthropic API over TLS. The sniffer cannot read that
content, and it does not try to. It still shows each session as a tab:

- A connection counts as Anthropic API traffic if the server address is in the
  range Anthropic publishes (`160.79.104.0/23`, port 443), or if the TLS
  ClientHello names `api.anthropic.com`.
- `lsof` maps the client port to a process and `ps` names it. If the process is
  `claude`, the tab is `claude-code-<pid>`. Another process gets
  `anthropic-client-<pid>`. If the process is not visible (another user, another
  machine, no `lsof`), the tab is named after the client address.
- The body shows the bytes sent and received, marked as encrypted. All the
  connections of one process share one tab.
- Claude Code records each running process in `~/.claude/sessions/<pid>.json`.
  The tab takes its name from that record, and the record leads to the
  transcript under `~/.claude/projects`. The sniffer follows that file like
  `tail -f`: each API response becomes a turn with its request, thinking, text
  and tool calls. It starts with the last 256 kB of the file. Press `o` to open
  the whole transcript in the text editor.
- A tab that has a transcript counts the tokens of the real text. Only a tab
  without a transcript uses the estimate below.
- The token counts and the token rate of these tabs are estimates: 50 received
  bytes count as one token (`BYTES_PER_TOKEN` in `src/addons/claudecode.rs`). The real
  figure depends on compression, thinking blocks and tool calls, so the estimate
  can be wrong by a factor of two or three.

## Codex

Codex talks to `api.openai.com` over TLS. The traffic is encrypted, but OpenAI
sits behind a CDN without a stable published address range, so the sniffer
identifies it two other ways:

- The TLS ClientHello names `api.openai.com` in clear text in its binary body.
- A background `lsof` scan (every 500 ms, on its own thread) finds the codex
  processes and the established connections they keep to a remote server on
  port 443.

When the scan sees a rollout file the process holds open —
`~/.codex/sessions/YYYY/MM/DD/rollout-<timestamp>-<session id>.jsonl` — the
session is readable, and the tab is named `codex-<session id>`, taking its
label from the session's `thread_name` in `~/.codex/session_index.jsonl`. The
sniffer follows that file like `tail -f`: each API response, closed by a
token-usage record, becomes a turn with its prompt, thinking, text and tool
calls. It starts with the last 256 kB of the file. Press `o` to open the whole
file in the text editor, and the token counts are the real ones from the
records.

A codex process with no rollout yet (just started, or the file is not visible)
gets an encrypted tab named `codex-<pid>` that shows the bytes sent and
received, with the same token estimate as the Claude Code tabs.

## The header

The top row reports throughput for all sessions at once: estimated output tokens
per second over the last 10 seconds, a graph of that rate, the running and total
session counts, the llama.cpp slot summary when a server has answered, and the
total tokens counted since start. Token counts use the same estimate as the
timeline (four characters per token), so the rate compares sessions rather than
bills them. Output that leaves the window drops out, and closing a chat cannot
push the rate down.

Under it, one row per loaded llama.cpp model; `s` hides those rows when the
terminal is short. A row shows the endpoint, the model, a bar of busy slots,
`busy/total`, the per-slot context, a graph of the last 45 slot samples, and the
token rate of the sessions that use that endpoint. A server that stops answering
keeps its rows and marks the age of the last answer, because a loaded model does
not unload just because one request was lost. A model a server lists without a
slot view says `no slot data` rather than a false `0/0`.

The plugin learns what to ask from the sessions themselves: it takes the
endpoint each session talks to and asks `/props`, `/v1/models` (older servers:
`/models`) and `/slots`. It asks only loopback and private addresses, unless the
captured traffic already proved an endpoint is llama.cpp, and it uses only those
read-only control paths — nothing is posted. A server that answers as something
else is named as such and not asked again. A router needs the model name on
`/slots` and a single-model server does not, so the plugin tries the router form
first and falls back. Polls run every 2 seconds on their own thread, so a slow
server cannot stall the UI, and at most 8 endpoints are asked per round.

Auto-clean (key `c`, on by default) closes a chat that finished with
`tool_calls`, `stop` or `end_turn`, 30 seconds after its last chunk. The wait
keeps a response that is not streamed visible: it arrives as one object that
already carries its finish reason.

`X` cleans the tab bar in one press: it closes every chat that has finished and
keeps the others. `X` keeps a chat while its last turn is still streaming (no
`finish_reason` yet), or while its last chunk arrived less than 30 seconds ago —
the silent gap between two turns of a session you are still using, when nothing
is on the wire. A chat that ended with `tool_calls` is done streaming, so `X`
closes it after the same 30 seconds. The header and `n` still count that chat as
running. Each drop does exactly what `x` does for one
chat: the response ids are forgotten so late chunks cannot resurrect the tab,
the capture buffers of a connection nothing else uses are released, and a
subagent tab whose parent was cleaned becomes a root tab instead of disappearing
with it.

The `R` key sends the first 100 characters of the user's request and the last
1000 characters of the assistant output to `ollama run` (model `gemma4:e2b`,
override with `SNIFF_NAMER`) and applies the returned short name to the chat.
Tool calls are parsed from `delta.tool_calls` and rendered as an orange
`=== TOOL CALLS ===` section in the chat log and in `d` dumps.

## The stats view

`S` (or a click on the header) opens the stats view over the chat panes; `Esc`
or `S` closes it. The left column has one tab per period: hour, day, week,
month, forever. The middle column lists the models the journal knows; `Space`
or `Enter` keeps or drops the one under the cursor, `select all` counts every
model again, `select none` counts none, and `g` hides the column, which counts
every model again. The table counts the kept models only. Above it, the
global lines: the whole history (generated and prompt tokens, requests, the
first hour and its span in days), the mean per period with the busiest period,
and the share of each model of all the generated tokens — that line compares
every model, not only the kept ones. Then one row per period, the newest
first: a bar of generated tokens scaled to the busiest period of the table,
the request count, and the models behind the row. `Tab` switches column, the
wheel scrolls, `PgUp`/`PgDn` page, `Home`/`End` jump to the ends. The journal
lives in `~/.local/state/sniff-llms/usage.tsv` (or
`$XDG_STATE_HOME/sniff-llms/`), so the history survives restarts and
`forever` keeps counting across runs.

![The stats view: one row per hour, a bar of generated tokens per period, and the models behind each row](docs/stats.png)

Only plain HTTP can be decoded. Start capture before the request if you want its
system prompt and full message list included.
