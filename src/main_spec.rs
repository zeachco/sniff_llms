use crate::app::App;
use crate::capture::{requested_interfaces, resolve_binary};
use crate::chat::Chat;
use crate::chat::turn::SegKind;
use crate::flow::CapturedRequest;
use crate::addons::llamacpp::{
    Info, LlamaCpp, MetricsState, NOT_LLAMACPP, Report, SlotModel, base_url, find, is_llamacpp,
    is_local, json_value, model_row, parse_models, parse_slots, probe, response_body, slot_bar,
    sparkline, split_host_port, url_encode,
};
use crate::rate::{Meter, format_rate};
use crate::style::TOOL_ORANGE;
use crate::text::{first_chars, format_duration, human_count, last_chars, middle_elide};
use crate::transcript::{render_chat, stats_text, tool_calls_text};
use crate::ui::body::{render_body, segment_anchor_rows};
use crate::ui::status_bar;
use crate::ui::tab_bar::build_tab_line;
use crate::ui::timeline::{keep_row_visible, timeline_body};
use crate::wire::{
    Dir, Packet, classify, detect_backend, is_llm_response, looks_like_llm, thread_key_from_body,
    thread_key_from_headers, user_agent_from_headers,
};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Line;
use serde_json::{Value, json};
use std::time::{Duration, Instant};

#[test]
fn parses_repeated_and_comma_separated_interfaces() {
    let argv =
        |words: &[&str]| -> Vec<String> { words.iter().map(|word| word.to_string()).collect() };
    assert_eq!(
        requested_interfaces(&argv(&[
            "sniff-llms",
            "-i",
            "lo0,en0",
            "--interface",
            "utun3",
            "-i",
            "lo0"
        ])),
        ["lo0", "en0", "utun3"]
    );
    assert!(requested_interfaces(&argv(&["sniff-llms"])).is_empty());
}

#[test]
fn finds_helpers_on_path_or_in_an_install_prefix() {
    assert!(resolve_binary("/bin/sh").is_some());
    assert!(resolve_binary("sh").is_some());
    assert!(resolve_binary("definitely-not-a-real-helper").is_none());
}

#[test]
fn elides_the_middle_of_long_chat_ids() {
    assert_eq!(middle_elide("abcdefghijklmnopqrstuv", 11), "abcd...stuv");
    assert_eq!(middle_elide("short", 11), "short");
}

#[test]
fn retains_usage_only_stream_chunks() {
    let mut app = App::new();
    app.flows
        .entry("client <-> server".into())
        .or_default()
        .requests
        .push(CapturedRequest {
            body: json!({
                "model": "qwen3.8",
                "messages": []
            }),
            thread: None,
            user_agent: None,
            path: None,
        });
    app.response(
        "client <-> server",
        json!({
            "id": "chatcmpl-1234567890",
            "choices": [{"delta": {"content": "hello"}}]
        }),
    );
    app.response(
        "client <-> server",
        json!({
            "id": "chatcmpl-1234567890",
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
        }),
    );

    let chat = &app.chats[0];
    assert_eq!(chat.model, "qwen3.8");
    assert_eq!(chat.chunks(), 2);
    assert!(stats_text(chat).contains("prompt 10 | completion 2 | total 12"));
}

#[test]
fn groups_same_chat_id_across_ports_without_duplicating_stream() {
    let mut app = App::new();
    app.response(
        "client:5000 <-> router:8000",
        delta_response("c1", json!({"content": "hello"}), None),
    );
    app.response(
        "router:5001 <-> server:9000",
        delta_response("c1", json!({"content": "hello"}), None),
    );

    assert_eq!(app.chats.len(), 1, "same id must have only one tab");
    assert_eq!(
        app.chats[0].last().answer,
        "hello",
        "mirrored chunk must be ignored"
    );
    assert_eq!(
        app.chats[0].chunks(),
        1,
        "mirrored chunk must not affect stats"
    );
}

#[test]
fn detects_backend_from_response_markers() {
    assert_eq!(
        detect_backend(&json!({"timings": {"predicted_per_second": 1.0}})),
        Some("llama.cpp")
    );
    assert_eq!(
        detect_backend(
            &json!({"id": "c1", "choices": [], "prompt_eval_count": 10, "eval_count": 5})
        ),
        Some("ollama")
    );
    assert_eq!(
        detect_backend(&json!({"id": "gen-abc123", "choices": []})),
        Some("openrouter")
    );
    assert_eq!(
        detect_backend(&json!({"id": "msg_01abc", "type": "message"})),
        Some("anthropic")
    );
    assert_eq!(
        detect_backend(
            &json!({"id": "chatcmpl-1", "choices": [], "system_fingerprint": "abc"})
        ),
        None
    );
}

#[test]
fn tab_bar_shows_overflow_indicators_and_keeps_selected_visible() {
    let style = Style::default();
    let items: Vec<(String, Style)> = (0..6).map(|i| (format!(" tab{i} ● "), style)).collect();
    let (line, hits) = build_tab_line(&items, 3, 30);
    assert!(!hits.is_empty(), "visible tabs must report click targets");
    let text = line.to_string();
    assert!(
        text.contains("tab3"),
        "selected tab must be visible: {text}"
    );
    assert!(text.contains("+"), "overflow indicator expected: {text}");
}

#[test]
fn tab_bar_fits_all_tabs_when_wide_enough() {
    let style = Style::default();
    let items: Vec<(String, Style)> = (0..3).map(|i| (format!(" t{i} ● "), style)).collect();
    let (line, hits) = build_tab_line(&items, 1, 200);
    assert_eq!(hits.len(), 3, "every visible tab must be clickable");
    let text = line.to_string();
    assert!(text.contains("t0") && text.contains("t1") && text.contains("t2"));
    assert!(!text.contains("+"), "no overflow expected: {text}");
}

#[test]
fn tab_bar_click_ranges_cover_each_visible_tab_in_order() {
    let style = Style::default();
    let items: Vec<(String, Style)> = (0..4).map(|i| (format!(" tab{i} ● "), style)).collect();
    let (line, hits) = build_tab_line(&items, 1, 200);
    let width = line.width();
    assert_eq!(hits.len(), 4);
    for (i, (start, end, index)) in hits.iter().enumerate() {
        assert_eq!(*index, i, "hits map to the chat index in order");
        assert!(*end > *start, "a tab has a non-empty range");
        assert!(*start < width && *end <= width, "range must sit inside the line");
        if i > 0 {
            assert!(*start >= hits[i - 1].1, "ranges must not overlap");
        }
    }
}

#[test]
fn auto_clean_closes_chats_matching_finish_reason() {
    let mut app = App::new();
    for (index, reason) in ["tool_calls", "stop", "end_turn"].iter().enumerate() {
        // One flow each: on a shared flow, the response after a `tool_calls`
        // finish is the next turn of that chat.
        app.response(
            &format!("f{index}"),
            delta_response(
                &format!("c{index}"),
                json!({"content": "hi"}),
                Some(reason),
            ),
        );
    }
    assert_eq!(app.chats.len(), 3, "a finished chat stays for the grace window");
    app.auto_clean_finished();
    assert_eq!(app.chats.len(), 3, "a chat that just finished is not cleaned");
    for index in 0..3 {
        make_idle(&mut app, &format!("c{index}"));
    }
    app.auto_clean_finished();
    assert!(app.chats.is_empty(), "finished idle chats should be auto-cleaned");
    for index in 0..3 {
        assert!(app.ignored.contains(&format!("c{index}")));
    }
}

#[test]
fn auto_clean_keeps_streaming_chats() {
    let mut app = App::new();
    app.response("f", delta_response("c1", json!({"content": "hi"}), None));
    make_idle(&mut app, "c1");
    app.auto_clean_finished();
    assert_eq!(
        app.chats.len(),
        1,
        "a chat still streaming has no finish reason and is never cleaned"
    );
}

#[test]
fn auto_clean_off_keeps_finished_chats() {
    let mut app = App::new();
    app.auto_clean = false;
    app.response("f", delta_response("c1", json!({}), Some("tool_calls")));
    make_idle(&mut app, "c1");
    app.auto_clean_finished();
    assert_eq!(app.chats.len(), 1);
}

/// Push a chat's last chunk out of the live-grace window, so it reads as a
/// conversation nobody touched for a while.
fn make_idle(app: &mut App, id: &str) {
    let chat = app
        .chats
        .iter_mut()
        .find(|chat| chat.id() == id)
        .expect("chat to age");
    chat.last_activity = Instant::now() - Duration::from_secs(120);
}

/// A chat booked from an unreadable session: only a byte count to show, and
/// the `encrypted` finish reason the plugins set while its bytes move.
fn encrypted_chat(id: &str) -> Chat {
    let mut chat = Chat::new(
        id.into(),
        None,
        "encrypted".into(),
        "f".into(),
        None,
        None,
        None,
    );
    chat.turns
        .last_mut()
        .expect("a chat always has a turn")
        .finish = Some("encrypted".into());
    chat
}

#[test]
fn auto_clean_closes_idle_encrypted_chats() {
    let mut app = App::new();
    app.chats.push(encrypted_chat("e1"));
    make_idle(&mut app, "e1");

    app.auto_clean_encrypted();

    assert!(
        app.chats.is_empty(),
        "an encrypted chat with nothing to see is auto-cleaned"
    );
    assert!(app.ignored.contains("e1"), "cleaned id is forgotten");
    assert!(app.status.contains("auto-cleaned 1 encrypted"), "{}", app.status);
}

#[test]
fn auto_clean_keeps_encrypted_chats_that_still_move_bytes() {
    let mut app = App::new();
    app.chats.push(encrypted_chat("e1"));

    app.auto_clean_encrypted();

    assert_eq!(
        app.chats.len(),
        1,
        "an encrypted session inside the live-grace window is still running"
    );
}

#[test]
fn auto_clean_off_keeps_encrypted_chats() {
    let mut app = App::new();
    app.auto_clean = false;
    app.chats.push(encrypted_chat("e1"));
    make_idle(&mut app, "e1");

    app.auto_clean_encrypted();

    assert_eq!(app.chats.len(), 1, "auto-clean off keeps everything");
}

#[test]
fn auto_clean_encrypted_leaves_readable_chats_alone() {
    let mut app = App::new();
    app.auto_clean = false;
    app.response("f", delta_response("c1", json!({"content": "hi"}), Some("stop")));
    make_idle(&mut app, "c1");

    app.auto_clean_encrypted();

    assert_eq!(
        app.chats.len(),
        1,
        "a readable chat is cleaned by its own finish-reason path, not this one"
    );
}

#[test]
fn clean_done_keeps_only_streaming_chats() {
    let mut app = App::new();
    app.auto_clean = false;
    app.response(
        "f1",
        delta_response("streaming", json!({"content": "hi"}), None),
    );
    app.response(
        "f2",
        delta_response(
            "awaiting_tools",
            json!({"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "bash"}}]}),
            Some("tool_calls"),
        ),
    );
    app.response(
        "f3",
        delta_response("finished", json!({"content": "bye"}), Some("stop")),
    );
    make_idle(&mut app, "awaiting_tools");
    make_idle(&mut app, "finished");

    app.clean_done();

    let ids: Vec<&str> = app.chats.iter().map(|chat| chat.id()).collect();
    assert_eq!(
        ids,
        ["streaming"],
        "the streaming chat stays, the tool-waiting and stopped ones go"
    );
    assert!(app.ignored.contains("awaiting_tools"), "cleaned id is forgotten");
    assert!(app.ignored.contains("finished"), "cleaned id is forgotten");
    assert!(app.status.contains("cleaned 2 finished"), "{}", app.status);
}

#[test]
fn clean_done_keeps_a_tool_call_that_ended_moments_ago() {
    let mut app = App::new();
    app.auto_clean = false;
    app.response(
        "f",
        delta_response("c1", json!({}), Some("tool_calls")),
    );

    app.clean_done();

    assert_eq!(
        app.chats.len(),
        1,
        "the client is probably still executing the tool"
    );
}

#[test]
fn clean_done_keeps_a_session_that_stopped_moments_ago() {
    let mut app = App::new();
    app.auto_clean = false;
    app.response(
        "f",
        delta_response("c1", json!({"content": "bye"}), Some("stop")),
    );

    app.clean_done();

    assert_eq!(
        app.chats.len(),
        1,
        "a chat inside the grace window is still a live session"
    );
    assert!(app.status.contains("nothing finished"), "{}", app.status);
}

#[test]
fn clean_done_reparents_the_children_of_a_cleaned_parent() {
    let mut app = App::new();
    app.auto_clean = false;
    app.response(
        "f",
        subagent_parent_response("p1", "review the Caverace constructor wiring"),
    );
    app.response(
        "g",
        delta_response("s1", json!({"content": "reviewing"}), None),
    );
    // The parent collects the child's result and closes its own conversation.
    app.response(
        "f",
        delta_response("p2", json!({"content": "done"}), Some("stop")),
    );
    make_idle(&mut app, "p1");
    assert_eq!(app.chats[1].parent.as_deref(), Some("p1"));

    app.clean_done();

    assert_eq!(app.chats.len(), 1, "the running child survives");
    assert_eq!(app.chats[0].id(), "s1");
    assert!(app.chats[0].parent.is_none(), "orphans become roots");
}

#[test]
fn clean_done_clamps_the_selection() {
    let mut app = App::new();
    app.auto_clean = false;
    for i in 0..3 {
        app.response(
            "f",
            delta_response(&format!("c{i}"), json!({"content": "x"}), Some("stop")),
        );
        make_idle(&mut app, &format!("c{i}"));
    }
    app.selected = 2;

    app.clean_done();

    assert!(app.chats.is_empty());
    assert_eq!(app.selected, 0);
}

#[test]
fn next_running_jumps_to_the_next_live_chat_and_wraps() {
    let mut app = App::new();
    app.auto_clean = false;
    app.response(
        "f1",
        delta_response("done", json!({"content": "a"}), Some("stop")),
    );
    make_idle(&mut app, "done");
    app.response(
        "f2",
        delta_response("live", json!({"content": "b"}), None),
    );
    app.response(
        "f3",
        delta_response("tools", json!({"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "bash"}}]}), Some("tool_calls")),
    );
    app.selected = 0;

    app.next_running();
    assert_eq!(app.chats[app.selected].id(), "live");
    app.next_running();
    assert_eq!(app.chats[app.selected].id(), "tools");
    app.next_running();
    assert_eq!(app.chats[app.selected].id(), "live", "must wrap around");
}

/// Three chats for the filter tests: two on Anthropic, one local.
fn app_with_three_backends() -> App {
    let mut app = App::new();
    for (flow, id) in [("f1", "claude-code-16599"), ("f2", "chatcmpl-local"), ("f3", "claude-code-200")] {
        app.response(flow, delta_response(id, json!({"content": "a"}), None));
    }
    app.chats[0].name = Some("ped-14883-app-check".into());
    app.chats[0].backend = Some("anthropic".into());
    app.chats[0].client = Some("Claude Code (pid 16599)".into());
    app.chats[1].backend = Some("llama.cpp".into());
    app.chats[2].backend = Some("anthropic".into());
    app
}

#[test]
fn filter_matches_name_id_model_client_and_backend() {
    let app = app_with_three_backends();
    let chat = &app.chats[0];
    assert!(chat.matches(""), "an empty filter keeps every chat");
    assert!(chat.matches("PED-14883"), "name, case ignored");
    assert!(chat.matches("16599"), "id");
    assert!(chat.matches("claude code"), "client");
    assert!(chat.matches("anthropic"), "backend");
    assert!(chat.matches(&chat.model.clone()), "model");
    assert!(chat.matches("anthropic ped"), "each word must match");
    assert!(!chat.matches("anthropic llama"), "one missing word hides the chat");
}

#[test]
fn filter_word_with_a_bang_excludes_the_chats_that_contain_it() {
    let mut app = app_with_three_backends();
    let chat = &app.chats[0];
    assert!(!chat.matches("!claude"), "the chat contains the excluded word");
    assert!(!chat.matches("!CLAUDE"), "case ignored");
    assert!(chat.matches("!llama"), "the chat does not contain the excluded word");
    assert!(chat.matches("anthropic !llama"), "a plain word and an excluded word");
    assert!(!chat.matches("anthropic !ped"), "one excluded word hides the chat");
    assert!(chat.matches("!"), "a `!` with no text excludes nothing");

    app.filter = "!claude".into();
    assert_eq!(app.visible(), vec![1]);
    app.filter = "anthropic !ped".into();
    assert_eq!(app.visible(), vec![2]);
}

#[test]
fn filter_narrows_the_tabs_and_the_navigation() {
    let mut app = app_with_three_backends();
    app.selected = 1;
    app.filter = "anthropic".into();
    assert_eq!(app.visible(), [0, 2]);

    app.select_visible();
    assert_eq!(app.selected, 0, "a hidden selection moves to the first match");
    app.step(true);
    assert_eq!(app.selected, 2, "the hidden chat is skipped");
    app.step(true);
    assert_eq!(app.selected, 0, "must wrap around");
    app.step(false);
    assert_eq!(app.selected, 2);
    app.next_running();
    assert_eq!(app.selected, 0, "n skips the hidden running chat");

    app.filter = "no such chat".into();
    app.select_visible();
    app.step(true);
    assert_eq!(app.selected, 0, "no match leaves the selection alone");
}

#[test]
fn clean_done_leaves_the_chats_the_filter_hides() {
    let mut app = app_with_three_backends();
    for chat in app.chats.iter_mut() {
        chat.turns[0].finish = Some("stop".into());
        chat.last_activity = Instant::now() - Duration::from_secs(120);
    }
    app.filter = "anthropic".into();

    app.clean_done();

    let ids: Vec<&str> = app.chats.iter().map(|chat| chat.id()).collect();
    assert_eq!(ids, ["chatcmpl-local"]);
}

#[test]
fn draw_shows_only_the_tabs_that_match_the_filter() {
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    let mut app = app_with_three_backends();
    app.filter = "llama".into();
    app.filter_edit = true;
    let mut terminal = Terminal::new(TestBackend::new(120, 30)).unwrap();
    terminal.draw(|f| crate::ui::draw(f, &mut app)).unwrap();
    assert_eq!(app.selected, 1, "draw selects the first chat the filter keeps");
    let screen = terminal.backend().to_string();
    let tabs: String = screen.lines().skip(1).take(3).collect();
    assert!(tabs.contains("chatcmpl-local"), "{tabs}");
    assert!(!tabs.contains("ped-14883"), "{tabs}");
    assert!(tabs.contains("filter: llama · 1/3"), "{tabs}");
    assert!(app.tab_hits.iter().all(|(_, _, index)| *index == 1));
    assert!(status_bar(&app, 120).to_string().contains("Enter=keep"));

    app.filter = "no such chat".into();
    terminal.draw(|f| crate::ui::draw(f, &mut app)).unwrap();
    let screen = terminal.backend().to_string();
    assert!(screen.contains("no chat matches the filter"), "{screen}");
    assert!(screen.contains("(no chat)"), "the timeline is empty: {screen}");
    assert!(screen.contains("No chat matches the filter."), "{screen}");
    assert!(!screen.contains("┌ stats "), "no pane of a hidden chat: {screen}");
    assert_eq!(app.shown(), None);

    // A key must not change a chat the user cannot see.
    app.filter_edit = false;
    use crate::input::handle_event;
    use crossterm::event::{Event, KeyCode, KeyEvent};
    let (name_tx, _name_rx) = std::sync::mpsc::channel();
    let key = |code| Event::Key(KeyEvent::from(code));
    handle_event(&mut app, key(KeyCode::Char('x')), &name_tx);
    assert_eq!(app.chats.len(), 3, "x must not close a hidden chat");
    handle_event(&mut app, key(KeyCode::Esc), &name_tx);
    assert_eq!(app.shown(), Some(1), "Esc clears the filter");
}

#[test]
fn next_running_reports_when_no_chat_is_live() {
    let mut app = App::new();
    app.auto_clean = false;
    app.response(
        "f1",
        delta_response("done", json!({"content": "a"}), Some("stop")),
    );
    make_idle(&mut app, "done");

    app.next_running();

    assert_eq!(app.selected, 0, "selection must not move");
    assert!(app.status.contains("no running"), "{}", app.status);
}

#[test]
fn new_chats_do_not_steal_selection() {
    let mut app = App::new();
    app.response(
        "f",
        delta_response("c1", json!({"content": "a"}), None),
    );
    app.response(
        "f",
        delta_response("c2", json!({"content": "b"}), None),
    );
    assert_eq!(app.selected, 0, "selection should stay on the first chat");
    assert_eq!(app.chats.len(), 2);
}

#[test]
fn concatenates_streamed_tool_call_argument_fragments() {
    let mut app = App::new();
    // Two deltas stream the same tool call's arguments in pieces.
    app.response(
        "f",
        json!({
            "id": "c1",
            "choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call_1", "function": {"name": "get_weather", "arguments": "{\"city\":"}}
            ]}}]
        }),
    );
    app.response(
        "f",
        json!({
            "id": "c1",
            "choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": "\"Paris\"}"}}
            ]}}]
        }),
    );
    let chat = &app.chats[0];
    let calls: Vec<_> = chat.tool_calls().collect();
    assert_eq!(
        calls.len(),
        1,
        "must be one call, not one line per fragment"
    );
    assert_eq!(calls[0].id, "call_1");
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, "{\"city\":\"Paris\"}");
    assert!(stats_text(chat).contains("Tool calls: 1"));
}

#[test]
fn compacts_pretty_printed_tool_call_arguments() {
    let mut app = App::new();
    app.response(
        "f",
        json!({
            "id": "c1",
            "choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call_1",
                 "function": {"name": "read_file",
                              "arguments": "{\n  \"path\": \"/tmp/agent-home/.local/share/agent/workspace\"\n}"}}
            ]}}]
        }),
    );
    let chat = &app.chats[0];
    let text = tool_calls_text(chat.last());
    let lines: Vec<&str> = text.lines().collect();
    // Pretty-printed arguments must collapse to a single compact line.
    let open_braces = lines
        .iter()
        .filter(|l| l.trim_start().starts_with('{'))
        .count();
    assert_eq!(open_braces, 1, "args should be one line: {lines:?}");
    assert!(
        !lines.iter().any(|l| l.trim() == "}"),
        "no orphaned brace: {lines:?}"
    );
    assert!(text.contains("\"path\""));
    assert!(text.contains("/tmp/agent-home"));
}

#[test]
fn rename_commit_sets_and_clears_name() {
    let mut app = App::new();
    app.response(
        "f",
        delta_response("c1", json!({"content": "a"}), None),
    );
    app.rename = Some("my chat".into());
    app.rename_commit();
    assert_eq!(app.chats[0].name.as_deref(), Some("my chat"));
    app.rename = Some("   ".into());
    app.rename_commit();
    assert!(app.chats[0].name.is_none());
}

#[test]
fn char_helpers() {
    assert_eq!(first_chars("abcdef", 3), "abc");
    assert_eq!(last_chars("abcdef", 3), "def");
    assert_eq!(last_chars("ab", 5), "ab");
}

#[test]
fn classify_directions_by_http_and_json_shape() {
    assert_eq!(
        classify("HTTP/1.1 200 OK\r\ncontent-type: text/event-stream"),
        Some(Dir::Response)
    );
    assert_eq!(
        classify("POST /v1/chat/completions HTTP/1.1"),
        Some(Dir::Request)
    );
    assert_eq!(
        classify("data: {\"id\":\"c1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}"),
        Some(Dir::Response)
    );
    assert_eq!(
        classify("{\"model\":\"qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}"),
        Some(Dir::Request)
    );
    assert_eq!(classify("GET /index.html HTTP/1.1"), Some(Dir::Request));
    assert_eq!(classify("garbage that is not llm"), None);
}

#[test]
fn llm_response_requires_id_and_body() {
    assert!(is_llm_response(
        &json!({"id":"c1","choices":[{"delta":{}}]})
    ));
    assert!(is_llm_response(&json!({"id":"c1","choices":[],"usage":{}})));
    assert!(
        !is_llm_response(&json!({"choices":[{"delta":{}}]})),
        "missing id"
    );
    assert!(
        !is_llm_response(&json!({"id":"c1","messages":[]})),
        "missing body"
    );
}

#[test]
fn prefilter_keeps_llm_traffic_only() {
    assert!(looks_like_llm("POST /v1/chat/completions HTTP/1.1"));
    assert!(looks_like_llm("{\"choices\":[],\"id\":\"c1\"}"));
    assert!(looks_like_llm("{\"messages\":[{\"role\":\"user\"}]}"));
    assert!(!looks_like_llm("GET /index.html HTTP/1.1"));
}

#[test]
fn all_ports_packet_routes_by_content_not_port() {
    let mut app = App::new();
    // Request from client 5555 to server 8080 (no fixed port configured).
    app.packet(Packet {
        header: "T 192.168.1.50:5555 -> 192.168.1.50:8080".into(),
        payload: "{\"model\":\"qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}"
            .into(),
    });
    // Response back from the same server endpoint.
    app.packet(Packet {
        header: "T 192.168.1.50:8080 -> 192.168.1.50:5555".into(),
        payload: "{\"id\":\"c1\",\"model\":\"qwen\",\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}".into(),
    });
    assert_eq!(app.chats.len(), 1, "one chat expected");
    assert_eq!(app.chats[0].id(), "c1");
    assert_eq!(app.chats[0].model, "qwen");
    // The non-LLM flow must not have been created.
    assert!(
        !app.flows.keys().any(|k| !k.contains("8080")),
        "no stray flows"
    );
}

fn first_request() -> Value {
    json!({
        "model": "qwen",
        "messages": [{"role": "user", "content": "find the file"}]
    })
}
fn continuation_request() -> Value {
    json!({
        "model": "qwen",
        "messages": [
            {"role": "user", "content": "find the file"},
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "search", "arguments": "{\"q\":\"file\"}"}
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "found /tmp/file"}
        ]
    })
}

#[test]
fn continuation_after_tool_call_extends_the_same_chat() {
    let mut app = App::new();
    app.auto_clean = false;
    app.packet(request_body(5000, first_request()));
    app.packet(response_packet(
        5000,
        tool_call_response("c1", "call_1", "search", "{\"q\":\"file\"}"),
    ));
    // The client comes back on a fresh connection with the tool result.
    app.packet(request_body(5001, continuation_request()));
    app.packet(response_packet(
        5001,
        delta_response("c2", json!({"content": "the file is /tmp/file"}), Some("stop")),
    ));

    assert_eq!(app.chats.len(), 1, "continuation must reuse the tab");
    let chat = &app.chats[0];
    assert_eq!(chat.id(), "c1", "the tab keeps the first session id");
    assert_eq!(chat.turns.len(), 2);
    assert_eq!(chat.turns[1].id, "c2");
    assert_eq!(chat.last().answer, "the file is /tmp/file");
    let dump = render_chat(chat);
    assert!(dump.contains("=== TURN 2 ==="));
    assert!(
        dump.contains("found /tmp/file"),
        "only the new messages are rendered"
    );
    assert_eq!(
        dump.matches("find the file").count(),
        1,
        "history is not repeated"
    );
}

#[test]
fn continuation_matches_by_tool_call_id_without_a_previous_request() {
    let mut app = App::new();
    app.auto_clean = false;
    // The previous request was never captured (capture started mid-flight).
    app.response(
        "f",
        tool_call_response("c1", "call_1", "search", "{}"),
    );
    // The new request has different leading messages (dynamic system
    // prompt) but echoes the tool-call id emitted by turn 1.
    app.packet(Packet {
        header: "T 127.0.0.1:5001 -> 127.0.0.1:8080".into(),
        payload: json!({
            "model": "qwen",
            "messages": [
                {"role": "system", "content": "context changed"},
                {"role": "user", "content": "find the file"},
                {"role": "assistant", "content": null, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "search", "arguments": "{}"}
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": "found"}
            ]
        })
        .to_string(),
    });
    app.response(
        &flow_key(5001),
        delta_response("c2", json!({"content": "done"}), None),
    );

    assert_eq!(
        app.chats.len(),
        1,
        "the tool-call id must regroup the session"
    );
    assert_eq!(app.chats[0].turns.len(), 2);
}

/// A decision model has no `messages`, no `choices` and no response id. The
/// request and the response still make one chat, and the copy of the response
/// that a router shows on a second connection does not make a second chat.
#[test]
fn systemone_classification_shows_input_and_choices() {
    let mut app = App::new();
    let mut start = request_start(5000, &[]);
    start.payload = start.payload.replace("/v1/chat/completions", "/v1/systemone");
    app.packet(start);
    app.packet(request_body(5000, json!({
        "model": "nimble",
        "state": {"subject": "Your parcel", "body": "Tracking 123."},
        "questions": {"class": {"type": "choice", "instructions": "Which class?",
            "criteria": {"shipment": "A parcel notice.", "keep": "Anything else."}}},
    })));
    let answer = json!({
        "model": "nimble",
        "answers": {"class": {"type": "choice", "choice": "shipment", "confidence": 0.98,
            "probabilities": {"keep": 0.01, "shipment": 0.99}}},
        "usage": {"input_tokens": 208, "output_tokens": 0},
    });
    app.packet(response_packet(5000, answer.clone()));
    // The second connection of a router: same response, other port.
    app.packet(request_start(6000, &[]));
    app.packet(response_packet(6000, answer));
    assert_eq!(app.flows.len(), 2);
    assert_eq!(app.chats.len(), 1, "the mirrored copy makes no second chat");
    let chat = &app.chats[0];
    assert_eq!((chat.model.as_str(), chat.finish()), ("nimble", Some("stop")));
    assert_eq!(chat.last().answer, "class: shipment (confidence 0.98)\n  shipment   99.00%\n  keep        1.00%\n");
    let shown = render_chat(chat);
    for expected in ["Which class?", "- shipment: A parcel notice.", "subject: Your parcel", "prompt 208"] {
        assert!(shown.contains(expected), "missing {expected:?} in:\n{shown}");
    }
}

fn request_start(client_port: u16, headers: &[(&str, &str)]) -> Packet {
    let mut payload = String::from("POST /v1/chat/completions HTTP/1.1\r\n");
    for (name, value) in headers {
        payload.push_str(&format!("{name}: {value}\r\n"));
    }
    payload.push_str("\r\n");
    Packet {
        header: format!("T 127.0.0.1:{client_port} -> 127.0.0.1:8080"),
        payload,
    }
}
fn request_body(client_port: u16, body: Value) -> Packet {
    Packet {
        header: format!("T 127.0.0.1:{client_port} -> 127.0.0.1:8080"),
        payload: body.to_string(),
    }
}
fn delta_response(id: &str, delta: Value, finish: Option<&str>) -> Value {
    let mut choice = json!({ "delta": delta });
    if let Some(f) = finish {
        choice["finish_reason"] = json!(f);
    }
    json!({ "id": id, "choices": [choice] })
}
fn response_packet(client_port: u16, body: Value) -> Packet {
    Packet {
        header: format!("T 127.0.0.1:8080 -> 127.0.0.1:{client_port}"),
        payload: body.to_string(),
    }
}

/// A finished response whose only output is one tool call.
fn tool_call_response(id: &str, call_id: &str, name: &str, arguments: &str) -> Value {
    delta_response(
        id,
        json!({"tool_calls": [
            {"index": 0, "id": call_id, "function": {"name": name, "arguments": arguments}}
        ]}),
        Some("tool_calls"),
    )
}
fn subagent_parent_response(id: &str, brief: &str) -> Value {
    let arguments = json!({"agent": "reviewer", "task": brief}).to_string();
    tool_call_response(id, &format!("call_{id}"), "subagent", &arguments)
}
/// The flow key of a loopback client on `port` talking to the server on 8080.
fn flow_key(port: u16) -> String {
    format!("127.0.0.1:{port} <-> 127.0.0.1:8080")
}

#[test]
fn subagent_generation_is_grouped_under_its_parent() {
    let mut app = App::new();
    app.auto_clean = false;
    app.response(
        "f",
        subagent_parent_response("p1", "review the Caverace constructor wiring"),
    );
    // The child request was not captured; grouping falls back to the open
    // subagent tool call on the recent parent.
    app.response(
        "g",
        delta_response("s1", json!({"content": "reviewing"}), None),
    );

    assert_eq!(app.chats.len(), 2);
    assert_eq!(app.chats[0].id(), "p1");
    assert_eq!(app.chats[1].id(), "s1");
    assert_eq!(app.chats[1].parent.as_deref(), Some("p1"));
    assert_eq!(app.selected, 0, "grouping must not steal the selection");
}

#[test]
fn subagent_request_groups_to_the_parent_with_matching_brief() {
    let mut app = App::new();
    app.auto_clean = false;
    let brief_a = "review the login handler and report the token refresh bug";
    let brief_b = "review the Caverace constructor and report the missing callbacks";
    app.response("a", subagent_parent_response("p1", brief_a));
    app.response("b", subagent_parent_response("p2", brief_b));

    app.packet(request_start(5000, &[]));
    app.packet(request_body(
        5000,
        json!({
            "model": "qwen",
            "messages": [
                {"role": "system", "content": "You are a code review subagent. Review what you were asked to review."},
                {"role": "user", "content": brief_b}
            ]
        }),
    ));
    app.response(
        &flow_key(5000),
        delta_response("s1", json!({"content": "reviewing"}), None),
    );

    let child = app
        .chats
        .iter()
        .find(|c| c.id() == "s1")
        .expect("child chat");
    assert_eq!(
        child.parent.as_deref(),
        Some("p2"),
        "brief must pick the right parent"
    );
}

#[test]
fn shared_thread_id_is_disambiguated_by_tool_call_id() {
    let mut app = App::new();
    app.auto_clean = false;
    app.response(
        "f",
        tool_call_response("p1", "call_p", "search", "{}"),
    );
    app.response(
        "g",
        tool_call_response("s1", "call_s", "search", "{}"),
    );
    // A harness may send the same root session id for a parent and its
    // subagent. Content must still route each follow-up to its own chat.
    for chat in &mut app.chats {
        chat.thread = Some("thread:root-abcdefgh".into());
    }
    let next_request = |tool_id: &str| {
        json!({
            "model": "qwen",
            "prompt_cache_key": "root-abcdefgh",
            "messages": [
                {"role": "assistant", "content": null, "tool_calls": [{
                    "id": tool_id, "type": "function",
                    "function": {"name": "search", "arguments": "{}"}
                }]},
                {"role": "tool", "tool_call_id": tool_id, "content": "ok"}
            ]
        })
    };
    app.packet(request_start(5000, &[]));
    app.packet(request_body(5000, next_request("call_s")));
    app.response(
        &flow_key(5000),
        delta_response("c3", json!({"content": "child continued"}), None),
    );
    app.packet(request_start(5001, &[]));
    app.packet(request_body(5001, next_request("call_p")));
    app.response(
        &flow_key(5001),
        delta_response("c4", json!({"content": "parent continued"}), None),
    );

    assert_eq!(app.chats.len(), 2);
    assert_eq!(app.chats[0].turns.len(), 2);
    assert_eq!(app.chats[0].last().answer, "parent continued");
    assert_eq!(app.chats[1].turns.len(), 2);
    assert_eq!(app.chats[1].last().answer, "child continued");
}

#[test]
fn normal_conversation_is_not_grouped_under_a_waiting_parent() {
    let mut app = App::new();
    app.auto_clean = false;
    app.response(
        "f",
        subagent_parent_response("p1", "review the Caverace constructor wiring"),
    );
    app.packet(request_start(5000, &[]));
    app.packet(request_body(
        5000,
        json!({"model": "qwen", "messages": [{"role": "user", "content": "unrelated question"}]}),
    ));
    app.response(
        &flow_key(5000),
        delta_response("c2", json!({"content": "answer"}), None),
    );

    assert_eq!(app.chats.len(), 2);
    assert!(
        app.chats.iter().all(|c| c.parent.is_none()),
        "only subagent-shaped requests may be grouped"
    );
}

#[test]
fn closed_parent_reparents_its_children() {
    let mut app = App::new();
    app.auto_clean = false;
    app.response(
        "f",
        subagent_parent_response("p1", "review the Caverace constructor wiring"),
    );
    app.response(
        "g",
        delta_response("s1", json!({"content": "reviewing"}), None),
    );
    app.selected = 0;
    app.close();

    assert_eq!(app.chats.len(), 1);
    assert_eq!(app.chats[0].id(), "s1");
    assert!(app.chats[0].parent.is_none(), "orphans become roots");
}

#[test]
fn mirrored_leg_contributes_thread_id_and_request() {
    let mut app = App::new();
    // Router backend leg wins the response id first, with no request.
    app.response(
        "backend <-> upstream",
        delta_response("c1", json!({"content": "hello"}), None),
    );
    assert!(app.chats[0].thread.is_none());
    // Client leg carries the declared session and the request body.
    app.packet(request_start(5000, &[("x-session-id", "thread-abcdefgh")]));
    app.packet(request_body(
        5000,
        json!({"model": "qwen", "messages": [{"role": "user", "content": "hi"}]}),
    ));
    app.response(
        &flow_key(5000),
        delta_response("c1", json!({"content": "hello"}), None),
    );

    assert_eq!(app.chats.len(), 1);
    assert_eq!(
        app.chats[0].thread.as_deref(),
        Some("thread:thread-abcdefgh")
    );
    assert!(app.chats[0].last().request.is_some(), "request adopted");
    assert_eq!(
        app.chats[0].last().answer,
        "hello",
        "mirror not appended twice"
    );
}

#[test]
fn request_user_agent_labels_the_chat_and_the_stats_line() {
    let mut app = App::new();
    app.auto_clean = false;
    app.packet(request_start(5000, &[("User-Agent", "pi/1.4.0")]));
    app.packet(request_body(
        5000,
        json!({"model": "qwen", "messages": [{"role": "user", "content": "hi"}]}),
    ));
    app.response(
        &flow_key(5000),
        delta_response("c1", json!({"content": "hello"}), Some("stop")),
    );

    assert_eq!(app.chats[0].client.as_deref(), Some("pi/1.4.0"));
    assert!(stats_text(&app.chats[0]).contains("Client: pi/1.4.0"));

    let mut no_agent = App::new();
    no_agent.auto_clean = false;
    no_agent.response(
        "client <-> server",
        delta_response("c2", json!({"content": "x"}), Some("stop")),
    );
    assert!(no_agent.chats[0].client.is_none());
}

#[test]
fn a_proved_server_names_the_backend_while_the_stream_runs() {
    let mut app = App::new();
    app.packet(request_start(5000, &[]));
    app.packet(request_body(
        5000,
        json!({"model": "qwen3.8", "messages": [{"role": "user", "content": "hi"}]}),
    ));
    // The stream is running. Its chunks do not name the backend; that marker
    // arrives only in the final chunk.
    app.packet(response_packet(
        5000,
        delta_response("c1", json!({"content": "thinking"}), None),
    ));
    assert!(app.chats[0].backend.is_none());
    assert!(stats_text(&app.chats[0]).contains("Finish: streaming"));

    // The probe proves the server the stream talks to.
    app.llamacpp.merge(report(
        "127.0.0.1:8080",
        Ok(Info {
            models: vec![loaded("tiny", 1, 2)],
            note: None,
        }),
    ));
    app.apply_backend_verdicts();

    assert_eq!(app.chats[0].backend.as_deref(), Some("llama.cpp"));
    let stats = stats_text(&app.chats[0]);
    assert!(
        stats.contains("Backend: llama.cpp"),
        "the stats pane names the backend before the stream ends: {stats}"
    );
}

#[test]
fn a_wire_marker_wins_over_the_probe_verdict() {
    let mut app = App::new();
    app.packet(request_start(5000, &[]));
    app.packet(request_body(
        5000,
        json!({"model": "qwen3.8", "messages": [{"role": "user", "content": "hi"}]}),
    ));
    // A chunk that already names the backend on the wire.
    app.packet(response_packet(
        5000,
        json!({"id": "c1", "choices": [], "prompt_eval_count": 42}),
    ));
    assert_eq!(app.chats[0].backend.as_deref(), Some("ollama"));
    app.llamacpp.merge(report(
        "127.0.0.1:8080",
        Ok(Info {
            models: vec![loaded("tiny", 1, 2)],
            note: None,
        }),
    ));
    app.apply_backend_verdicts();
    assert_eq!(
        app.chats[0].backend.as_deref(),
        Some("ollama"),
        "the marker seen on the wire is not replaced by the verdict"
    );
}

#[test]
fn header_thread_id_groups_requests_across_connections() {
    let mut app = App::new();
    app.auto_clean = false;
    app.packet(request_start(5000, &[("x-session-id", "thread-abcdefgh")]));
    app.packet(request_body(
        5000,
        json!({"model": "qwen", "messages": [{"role": "user", "content": "start"}]}),
    ));
    app.packet(response_packet(
        5000,
        delta_response("c1", json!({"content": "one"}), Some("stop")),
    ));
    // A separate connection, a different request body, same declared thread.
    app.packet(request_start(5001, &[("X-Session-Id", "thread-abcdefgh")]));
    app.packet(request_body(
        5001,
        json!({"model": "qwen", "messages": [
            {"role": "user", "content": "totally different opening"},
            {"role": "assistant", "content": "one"},
            {"role": "user", "content": "follow up"}
        ]}),
    ));
    app.packet(response_packet(
        5001,
        delta_response("c2", json!({"content": "two"}), Some("stop")),
    ));

    assert_eq!(
        app.chats.len(),
        1,
        "the declared thread id is authoritative"
    );
    assert_eq!(app.chats[0].turns.len(), 2);
    assert_eq!(
        app.chats[0].thread.as_deref(),
        Some("thread:thread-abcdefgh")
    );
}

#[test]
fn different_header_thread_ids_never_merge_even_with_matching_tool_ids() {
    let mut app = App::new();
    app.auto_clean = false;
    app.packet(request_start(5000, &[("x-session-id", "thread-aaaaaaaa")]));
    app.packet(request_body(
        5000,
        json!({"model": "qwen", "messages": [{"role": "user", "content": "a"}]}),
    ));
    app.packet(response_packet(
        5000,
        tool_call_response("c1", "call_1", "search", "{}"),
    ));
    // Same tool-call id, but the client declares another thread.
    app.packet(request_start(5001, &[("x-session-id", "thread-bbbbbbbb")]));
    app.packet(request_body(
        5001,
        json!({"model": "qwen", "messages": [
            {"role": "user", "content": "b"},
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "search", "arguments": "{}"}
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "found"}
        ]}),
    ));
    app.packet(response_packet(
        5001,
        delta_response("c2", json!({"content": "two"}), None),
    ));

    assert_eq!(
        app.chats.len(),
        2,
        "different declared threads must stay apart"
    );
}

#[test]
fn prompt_cache_key_groups_requests_as_a_thread() {
    let mut app = App::new();
    let key = "cache-key-12345678";
    app.packet(request_start(5000, &[]));
    app.packet(request_body(
        5000,
        json!({"model": "qwen", "prompt_cache_key": key, "messages": [{"role": "user", "content": "start"}]}),
    ));
    app.packet(response_packet(
        5000,
        delta_response("c1", json!({"content": "one"}), None),
    ));
    app.packet(request_start(5001, &[]));
    app.packet(request_body(
        5001,
        json!({"model": "qwen", "prompt_cache_key": key, "messages": [{"role": "user", "content": "unrelated"}]}),
    ));
    app.packet(response_packet(
        5001,
        delta_response("c2", json!({"content": "two"}), None),
    ));

    assert_eq!(app.chats.len(), 1);
    assert_eq!(
        app.chats[0].thread.as_deref(),
        Some("thread:cache-key-12345678")
    );
}

#[test]
fn thread_keys_ignore_generic_short_values() {
    assert_eq!(
        thread_key_from_headers(
            "POST /v1/chat/completions HTTP/1.1\r\nx-session-id: abcdefgh\r\n\r\n"
        ),
        Some("thread:abcdefgh".into())
    );
    assert_eq!(
        thread_key_from_headers(
            "POST /v1/chat/completions HTTP/1.1\r\nx-session-id: default\r\n\r\n"
        ),
        None
    );
    assert_eq!(
        thread_key_from_body(&json!({"prompt_cache_key": "short"})),
        None
    );
    assert_eq!(
        thread_key_from_body(&json!({"metadata": {"session_id": "abcdefgh"}})),
        Some("thread:abcdefgh".into())
    );
}

#[test]
fn user_agent_header_is_parsed_from_the_request_block() {
    assert_eq!(
        user_agent_from_headers(
            "POST /v1/chat/completions HTTP/1.1\r\nUser-Agent: pi/1.4.0\r\nHost: x\r\n\r\n"
        ),
        Some("pi/1.4.0".into())
    );
    assert_eq!(
        user_agent_from_headers("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n"),
        None
    );
    assert_eq!(
        user_agent_from_headers("POST /v1/chat/completions HTTP/1.1\r\nUser-Agent:\r\n\r\n"),
        None
    );
}

#[test]
fn continuation_on_the_same_connection_regroups_when_request_was_missed() {
    let mut app = App::new();
    app.auto_clean = false;
    // Only the response side was captured.
    app.response(
        "client <-> server",
        tool_call_response("c1", "call_1", "search", "{}"),
    );
    // The follow-up runs on the same keep-alive connection.
    app.response(
        "client <-> server",
        delta_response("c2", json!({"content": "done"}), None),
    );

    assert_eq!(
        app.chats.len(),
        1,
        "same connection after tool calls = one session"
    );
    assert_eq!(app.chats[0].turns.len(), 2);
}

#[test]
fn unrelated_tool_call_ids_start_a_new_chat() {
    let mut app = App::new();
    app.auto_clean = false;
    app.response(
        "f",
        tool_call_response("c1", "call_1", "search", "{}"),
    );
    app.packet(Packet {
        header: "T 127.0.0.1:5002 -> 127.0.0.1:8080".into(),
        payload: json!({
            "model": "qwen",
            "messages": [
                {"role": "user", "content": "another task"},
                {"role": "assistant", "content": null, "tool_calls": [{
                    "id": "call_2", "type": "function",
                    "function": {"name": "search", "arguments": "{}"}
                }]},
                {"role": "tool", "tool_call_id": "call_2", "content": "found"}
            ]
        })
        .to_string(),
    });
    app.response(
        &flow_key(5002),
        delta_response("c2", json!({"content": "done"}), None),
    );
    assert_eq!(
        app.chats.len(),
        2,
        "a different tool id is a different session"
    );
}

#[test]
fn manual_grouping_marks_a_parent_then_moves_the_selected_subtree() {
    let mut app = App::new();
    for id in ["a", "b", "c"] {
        app.response(
            id,
            delta_response(id, json!({"content": id}), None),
        );
    }
    // Mark a as the group parent, then attach c to it.
    app.selected = 0;
    app.group();
    assert_eq!(app.group_mark.as_deref(), Some("a"));
    app.selected = 2;
    app.group();
    assert_eq!(app.chats[1].id(), "c");
    assert_eq!(app.chats[1].parent.as_deref(), Some("a"));
    assert_eq!(app.selected, 1);
    assert!(app.group_mark.is_none());

    // c is now a child of a; grouping a under c must be refused (cycle).
    app.selected = 1;
    app.group(); // mark c
    app.selected = 0;
    app.group(); // try to attach a under c
    assert_eq!(app.chats[0].parent, None, "cycle must be rejected");

    // Marking b then attaching c moves c's subtree under b.
    app.selected = 2; // b
    app.group();
    app.selected = 1; // c
    app.group();
    assert_eq!(app.chats[1].id(), "b");
    assert_eq!(app.chats[2].id(), "c");
    assert_eq!(app.chats[2].parent.as_deref(), Some("b"));
}

#[test]
fn merge_prev_regroups_two_open_chats() {
    let mut app = App::new();
    app.auto_clean = false;
    app.response(
        "f",
        tool_call_response("c1", "call_1", "search", "{}"),
    );
    app.response(
        "g",
        delta_response("c2", json!({"content": "done"}), None),
    );
    app.chats[1].thread = Some("thread:abcdefgh".into());
    app.selected = 1;
    app.merge_prev();

    assert_eq!(app.chats.len(), 1);
    assert_eq!(app.chats[0].turns.len(), 2);
    assert_eq!(app.chats[0].turns[1].id, "c2");
    assert_eq!(app.selected, 0);
    assert_eq!(app.chats[0].thread.as_deref(), Some("thread:abcdefgh"));
    assert!(app.chats[0].has_id("c2"));
}

#[test]
fn continuation_search_skips_chats_without_a_captured_request() {
    let mut app = App::new();
    app.auto_clean = false;
    // A chat captured mid-stream has no request to compare against.
    app.response(
        "f",
        delta_response("c0", json!({"content": "hi"}), None),
    );
    // A second, fully captured chat must still be found after skipping it.
    app.packet(request_body(5000, first_request()));
    app.response(
        &flow_key(5000),
        tool_call_response("c1", "call_1", "search", "{}"),
    );
    app.packet(request_body(5001, continuation_request()));
    app.response(
        &flow_key(5001),
        delta_response("c2", json!({"content": "done"}), None),
    );

    assert_eq!(app.chats.len(), 2, "no extra tab");
    assert_eq!(
        app.chats[1].turns.len(),
        2,
        "the captured chat must continue"
    );
}

#[test]
fn a_request_without_tool_output_starts_a_new_chat() {
    let mut app = App::new();
    app.packet(request_body(5000, first_request()));
    app.response(
        "a",
        delta_response("c1", json!({"content": "hi"}), None),
    );
    // Same first message but nothing added: a different conversation, not a continuation.
    app.packet(Packet {
        header: "T 127.0.0.1:5002 -> 127.0.0.1:8080".into(),
        payload: json!({
            "model": "qwen",
            "messages": [
                {"role": "user", "content": "find the file"},
                {"role": "user", "content": "another question"}
            ]
        })
        .to_string(),
    });
    app.response(
        "b",
        delta_response("c2", json!({"content": "yo"}), None),
    );
    assert_eq!(app.chats.len(), 2);
}

#[test]
fn timeline_tracks_thinking_answer_and_tool_segments() {
    let mut app = App::new();
    app.auto_clean = false;
    app.response(
        "f",
        delta_response("c1", json!({"reasoning_content": "pondering"}), None),
    );
    assert_eq!(app.chats[0].last().segments.len(), 1);
    assert_eq!(app.chats[0].state_color(), Color::DarkGray);
    app.response(
        "f",
        delta_response("c1", json!({"content": "answer"}), None),
    );
    app.response(
        "f",
        tool_call_response("c1", "call_1", "search", "{\"q\":\"x\"}"),
    );

    let chat = &app.chats[0];
    let segments = &chat.last().segments;
    assert_eq!(
        segments.iter().map(|s| s.kind).collect::<Vec<_>>(),
        vec![SegKind::Thinking, SegKind::Answer, SegKind::Tool]
    );
    assert!(
        segments.iter().all(|s| s.ended.is_some()),
        "finish must close the active segment"
    );
    assert_eq!(
        chat.state_color(),
        TOOL_ORANGE,
        "last output was a tool call"
    );
    let timeline = timeline_body(chat, None).text.to_string();
    assert!(timeline.contains("thinking"), "{timeline}");
    assert!(timeline.contains("answer"), "{timeline}");
    assert!(timeline.contains("tool"), "{timeline}");
}

fn chat_with_three_segments() -> Chat {
    let mut app = App::new();
    app.auto_clean = false;
    app.response(
        "f",
        delta_response("c1", json!({"reasoning_content": "pondering"}), None),
    );
    app.response(
        "f",
        delta_response("c1", json!({"content": "hello world"}), None),
    );
    app.response(
        "f",
        tool_call_response("c1", "call_1", "search", "{\"q\":\"x\"}"),
    );
    app.chats.remove(0)
}

#[test]
fn segment_anchors_point_at_the_start_of_each_segment_in_the_body() {
    let chat = chat_with_three_segments();
    let body = render_body(&chat);
    // Wider than every line here, so a logical line index is its row.
    let anchors = segment_anchor_rows(&chat, &body, 120);
    assert_eq!(anchors.len(), 3);
    let line_row = |needle: &str| -> usize {
        body.lines
            .iter()
            .position(|l| l.spans.iter().any(|s| s.content.as_ref() == needle))
            .unwrap_or_else(|| panic!("line {needle:?} not in body: {body:?}"))
    };
    assert_eq!(anchors[0], line_row("pondering"));
    assert_eq!(anchors[1], line_row("hello world"));
    assert_eq!(anchors[2], line_row("[call_1] search"));
    assert!(anchors[0] < anchors[1] && anchors[1] < anchors[2]);
}

#[test]
fn segment_anchors_count_wrapped_rows() {
    let mut app = App::new();
    app.response(
        "f",
        delta_response("c1", json!({"reasoning_content": "aaaaaaaaaa bbbbbbbbbb cccccccccc"}), None),
    );
    let chat = &app.chats[0];
    let body = render_body(chat);
    let anchors = segment_anchor_rows(chat, &body, 10);
    // Body at width 10: REQUEST header (2 rows) + no-capture line (3) +
    // blank (1) + REASONING header (2) = 8 rows before the thinking text.
    assert_eq!(anchors[0], 8);
}

#[test]
fn timeline_underlines_the_active_entry_only() {
    let chat = chat_with_three_segments();
    let tl = timeline_body(&chat, Some(1));
    assert_eq!(tl.segments, vec![Some(0), Some(1), Some(2)]);
    let underlined =
        |l: &Line<'static>| l.spans[0].style.add_modifier.contains(Modifier::UNDERLINED);
    assert!(underlined(&tl.text.lines[1]));
    assert!(
        tl.text
            .lines
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != 1)
            .all(|(_, l)| !underlined(l))
    );
    let none = timeline_body(&chat, None);
    assert!(none.text.lines.iter().all(|l| !underlined(l)));
}

#[test]
fn timeline_scroll_keeps_the_active_row_visible() {
    assert_eq!(keep_row_visible(3, 10, 50), 0, "row near the top: no scroll");
    assert_eq!(keep_row_visible(15, 10, 50), 6, "row past the window: pin it to the bottom");
    assert_eq!(keep_row_visible(99, 10, 20), 20, "never scroll past the end");
    assert_eq!(keep_row_visible(5, 0, 3), 3, "clamped by the content length");
}

#[test]
fn formats_durations_compactly() {
    assert_eq!(format_duration(Duration::from_millis(350)), "350ms");
    assert_eq!(format_duration(Duration::from_secs(12)), "12s");
    assert_eq!(format_duration(Duration::from_secs(125)), "2m05s");
}

#[test]
fn dump_and_body_share_one_layout() {
    let mut app = App::new();
    app.auto_clean = false;
    app.packet(request_body(5000, first_request()));
    app.packet(response_packet(
        5000,
        delta_response(
            "c1",
            json!({"content": "calling search"}),
            Some("tool_calls"),
        ),
    ));
    app.packet(request_body(5001, continuation_request()));
    app.packet(response_packet(
        5001,
        delta_response("c2", json!({"content": "done"}), Some("stop")),
    ));
    assert_eq!(app.chats.len(), 1);
    let chat = &app.chats[0];
    let dump = render_chat(chat);
    let body = render_body(chat);
    let dump_sections = &dump[dump.find("=== ").unwrap()..];
    let body_lines: Vec<String> = body
        .lines
        .iter()
        .map(|l| {
            l.spans
                .iter()
                .map(|s| s.content.to_string())
                .collect::<Vec<_>>()
                .join("")
        })
        .collect();
    assert_eq!(
        dump_sections.lines().collect::<Vec<_>>(),
        body_lines,
        "the dump and the body panel must render the same layout"
    );
}

#[test]
fn body_hides_requests_when_toggled_but_the_dump_keeps_them() {
    let mut app = App::new();
    app.auto_clean = false;
    app.packet(request_body(5000, first_request()));
    app.packet(response_packet(
        5000,
        delta_response("c1", json!({"content": "the answer"}), Some("stop")),
    ));
    let chat = &mut app.chats[0];

    chat.show_requests = false;
    let hidden = render_body(chat).to_string();
    assert!(
        !hidden.contains("find the file"),
        "the hidden request must not be rendered: {hidden}"
    );
    assert!(hidden.contains("press t to show"), "{hidden}");
    assert!(
        render_chat(chat).contains("find the file"),
        "the dump must keep the full request"
    );

    chat.show_requests = true;
    assert!(render_body(chat).to_string().contains("find the file"));
}

#[test]
fn draw_renders_every_ui_state_without_panic() {
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    // One chat with a captured request, then exercise the render pass in
    // every combination of the user-switchable states.
    let mut app = App::new();
    app.packet(request_body(5000, first_request()));
    app.packet(response_packet(
        5000,
        delta_response("c1", json!({"content": "hello world"}), None),
    ));
    app.status = "a status message that is reasonably long for the bar".into();

    for (width, height) in [(100u16, 30u16), (40u16, 10u16)] {
        for help in [false, true] {
            for follow in [false, true] {
                for show_requests in [false, true] {
                    app.help = help;
                    app.chats[0].follow = follow;
                    app.chats[0].show_requests = show_requests;
                    app.chats[0].scroll = 3;
                    app.chats[0].timeline_scroll = 2;
                    let backend = TestBackend::new(width, height);
                    let mut terminal = Terminal::new(backend).unwrap();
                    terminal
                        .draw(|f| crate::ui::draw(f, &mut app))
                        .unwrap();
                }
            }
        }
        // The no-chat branch must render too.
        let backend = TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut empty = App::new();
        terminal
            .draw(|f| crate::ui::draw(f, &mut empty))
            .unwrap();
    }
    // The rename editor replaces the status line.
    app.rename = Some("my chat".into());
    let backend = TestBackend::new(100, 30);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| crate::ui::draw(f, &mut app)).unwrap();
}

#[test]
fn status_line_shows_the_message_and_a_keys_hint() {
    let mut app = App::new();
    app.status = "captured abc".into();
    let line = status_bar(&app, 100).to_string();
    assert!(line.contains("captured abc"), "{line}");
    assert!(line.contains("? keys"), "{line}");
    // The stats view names its own keys in the hint.
    app.usage.open = true;
    let line = status_bar(&app, 100).to_string();
    assert!(line.contains("captured abc"), "{line}");
    assert!(line.contains("Space select · g models · Tab column"), "{line}");
}

// -------------------------------------------------- throughput (rate.rs)

fn secs(n: u64) -> Duration {
    Duration::from_secs(n)
}

#[test]
fn meter_averages_its_output_over_the_window() {
    let t0 = Instant::now();
    let mut meter = Meter::new(secs(10));
    meter.sample(0, t0);
    meter.sample(100, t0 + secs(2));
    // 100 tokens over the 2 seconds that have passed.
    assert!((meter.rate(t0 + secs(2)) - 50.0).abs() < 0.01);
    assert_eq!(meter.seen(), 100);
    meter.sample(100, t0 + secs(20));
    // The burst is out of the window now, so the rate reads the recent silence.
    assert!(meter.rate(t0 + secs(20)).abs() < 0.01);
}

#[test]
fn a_chat_closing_does_not_push_the_rate_negative() {
    let t0 = Instant::now();
    let mut meter = Meter::new(secs(10));
    meter.sample(400, t0);
    meter.sample(500, t0 + secs(1));
    // The chat with 400 tokens was closed: the total fell, and that output was
    // already counted while the chat was open.
    meter.sample(100, t0 + secs(2));
    assert_eq!(meter.seen(), 100, "only growth counts, never a fall");
    assert!(meter.rate(t0 + secs(2)) > 0.0);
}

#[test]
fn meter_history_splits_the_window_into_buckets() {
    let t0 = Instant::now();
    let mut meter = Meter::new(secs(10));
    meter.sample(0, t0);
    meter.sample(100, t0 + secs(10));
    let history = meter.history(5, t0 + secs(10));
    assert_eq!(history.len(), 5);
    assert_eq!(history[4], 10.0, "the newest bucket holds the output");
    assert_eq!(history[0], 0.0, "a quiet bucket reads as zero");
}

#[test]
fn formats_token_rates_with_one_decimal_below_a_hundred() {
    assert_eq!(format_rate(0.0), "0.0 tok/s");
    assert_eq!(format_rate(41.73), "41.7 tok/s");
    assert_eq!(format_rate(123.4), "123 tok/s");
}

#[test]
fn writes_large_counts_in_a_short_form() {
    assert_eq!(human_count(4), "4");
    assert_eq!(human_count(131_072), "131k");
    assert_eq!(human_count(1_250_000), "1.2M");
    assert_eq!(human_count(2_000_000), "2M");
}

// ------------------------------------------------ llama.cpp plugin

fn report(endpoint: &str, outcome: Result<Info, String>) -> Report {
    Report {
        endpoint: endpoint.to_owned(),
        outcome,
        metrics: Vec::new(),
    }
}

fn chat_on(endpoint: Option<&str>) -> Chat {
    Chat::new(
        "chat".into(),
        None,
        String::new(),
        "flow".into(),
        endpoint.map(str::to_owned),
        None,
        None,
    )
}

fn loaded(name: &str, busy: usize, total: usize) -> SlotModel {
    SlotModel {
        name: name.into(),
        loaded: true,
        busy,
        total,
        ctx: Some(131_072),
    }
}

#[test]
fn turns_a_captured_endpoint_into_a_server_url() {
    assert_eq!(
        base_url("127.0.0.1:7080").as_deref(),
        Some("http://127.0.0.1:7080")
    );
    assert_eq!(base_url("[::1]:7080").as_deref(), Some("http://[::1]:7080"));
    assert_eq!(base_url("127.0.0.1"), None, "no port to ask");
    assert_eq!(split_host_port("[fe80::1]:40317"), Some(("fe80::1", 40317)));
}

#[test]
fn asks_only_its_own_machine_and_lan() {
    assert!(is_local("127.0.0.1:7080"));
    assert!(is_local("[::1]:8080"));
    assert!(is_local("192.168.1.5:8080"));
    assert!(is_local("10.0.0.62:8080"));
    assert!(!is_local("140.82.113.3:443"), "someone else's server");
    assert!(!is_local("api.openai.com:443"), "a name is not an address");
}

#[test]
fn url_encodes_model_names() {
    assert_eq!(url_encode("Qwen3.8-Flash-Next"), "Qwen3.8-Flash-Next");
    assert_eq!(url_encode("ggml-org/model:q8"), "ggml-org%2Fmodel%3Aq8");
    assert_eq!(url_encode("two words"), "two%20words");
}

#[test]
fn reads_an_http_body_and_undoes_chunked_framing() {
    let plain = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"a\":1}";
    assert_eq!(response_body(plain).as_deref(), Some(&b"{\"a\":1}"[..]));
    let chunked =
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n7\r\n{\"a\":1}\r\n0\r\n\r\n";
    assert_eq!(response_body(chunked).as_deref(), Some(&b"{\"a\":1}"[..]));
    let two_chunks =
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\naaa\r\n4\r\nbbbb\r\n0\r\n\r\n";
    assert_eq!(response_body(two_chunks).as_deref(), Some(&b"aaabbbb"[..]));
    assert_eq!(
        response_body(b"HTTP/1.1 400 Bad Request\r\n\r\nnope"),
        None,
        "a refused request is not an answer"
    );
    assert_eq!(response_body(b"not http"), None);
}

#[test]
fn find_reports_the_first_match_position() {
    assert_eq!(find(b"\r\n\r\nbody", b"\r\n\r\n"), Some(0));
    assert_eq!(find(b"ab\r\nab", b"\r\n"), Some(2));
    assert_eq!(find(b"abc", b"abcd"), None, "a longer needle never fits");
}

#[test]
fn json_reads_the_first_value_and_ignores_the_tail() {
    assert_eq!(json_value("{\"a\":1}"), Some(json!({"a": 1})));
    assert_eq!(json_value("{\"a\":1} trailing"), Some(json!({"a": 1})));
    assert_eq!(json_value("[1,2] and more"), Some(json!([1, 2])));
    assert_eq!(
        json_value("cut mid {\"a\":1"),
        None,
        "a half value is not an answer"
    );
    assert_eq!(json_value("no json"), None);
}

#[test]
fn json_reads_a_value_inside_a_string_without_ending_early() {
    assert_eq!(
        json_value("{\"template\":\"a } brace { inside\"}"),
        Some(json!({"template": "a } brace { inside"}))
    );
    assert_eq!(
        json_value("{\"q\":\"say \\\"}\\\"\"}"),
        Some(json!({"q": "say \"}\""}))
    );
}

#[test]
fn counts_busy_slots_the_way_servers_report_them() {
    let modern = json!([
        {"id": 0, "is_processing": true, "n_ctx": 131072},
        {"id": 1, "is_processing": false, "n_ctx": 131072}
    ]);
    let use_ = parse_slots(&modern).unwrap();
    assert_eq!((use_.busy, use_.total, use_.ctx), (1, 2, Some(131_072)));
    let older = json!([
        {"id": 0, "state": "processing"},
        {"id": 1, "state": "idle"}
    ]);
    assert_eq!(parse_slots(&older).unwrap().busy, 1);
    assert_eq!(parse_slots(&older).unwrap().total, 2);
    assert!(
        parse_slots(&json!({"error": {"code": 400}})).is_none(),
        "a router without a model argument is not a slot list"
    );
}

#[test]
fn reads_model_lists_from_a_router_and_from_a_plain_server() {
    let router = json!({"object": "list", "data": [
        {"id": "Qwen3.8-Flash-Next", "status": {"value": "loaded"}},
        {"id": "glm-4.7-flash", "status": {"value": "unloaded"}}
    ]});
    let listed = parse_models(&router);
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0].name, "Qwen3.8-Flash-Next");
    assert_eq!(listed[0].loaded, Some(true));
    assert_eq!(listed[1].loaded, Some(false));
    let plain =
        json!({"models": [{"name": "tiny"}], "data": [{"id": "tiny", "owned_by": "llamacpp"}]});
    let plain = parse_models(&plain);
    assert_eq!(plain[0].name, "tiny");
    assert_eq!(
        plain[0].loaded, None,
        "no status means the server does not say"
    );
}

#[test]
fn tells_llama_cpp_servers_from_other_apis() {
    assert!(is_llamacpp(Some(&json!({"total_slots": 4})), None));
    assert!(is_llamacpp(Some(&json!({"role": "router"})), None));
    assert!(is_llamacpp(
        None,
        Some(&json!({"data": [{"id": "m", "owned_by": "llamacpp"}]}))
    ));
    assert!(is_llamacpp(
        None,
        Some(&json!({"data": [{"id": "m", "status": {"value": "loaded"}}]}))
    ));
    assert!(
        !is_llamacpp(
            Some(&json!({"openai": "api"})),
            Some(&json!({"data": [{"id": "gpt-4", "object": "model"}]}))
        ),
        "an OpenAI-shaped server is not ours to ask"
    );
    assert!(!is_llamacpp(None, None));
}

#[test]
fn candidates_are_the_session_endpoints_worth_asking() {
    let chats = vec![
        chat_on(Some("127.0.0.1:7080")),
        chat_on(Some("127.0.0.1:7080")),
        chat_on(Some("140.82.113.3:443")),
        chat_on(None),
        chat_on(Some("192.168.1.20:8080")),
    ];
    let plugin = LlamaCpp::default();
    assert_eq!(
        plugin.candidates(&chats),
        vec![
            "127.0.0.1:7080".to_string(),
            "192.168.1.20:8080".to_string()
        ],
        "once per endpoint, and no public host is asked"
    );
}

#[test]
fn a_proven_llama_cpp_endpoint_is_asked_even_when_far_away() {
    let mut chat = chat_on(Some("203.0.113.9:8080"));
    chat.backend = Some("llama.cpp".into());
    let plugin = LlamaCpp::default();
    assert_eq!(
        plugin.candidates(&[chat]),
        vec!["203.0.113.9:8080".to_string()]
    );
}

#[test]
fn a_server_that_denies_being_llama_cpp_is_not_asked_again() {
    let mut plugin = LlamaCpp::default();
    plugin.merge(report("127.0.0.1:9999", Err(NOT_LLAMACPP.into())));
    assert!(
        plugin
            .candidates(&[chat_on(Some("127.0.0.1:9999"))])
            .is_empty()
    );
    assert_eq!(plugin.slots(), None);
}

#[test]
fn a_proved_endpoint_stays_proved_until_denied() {
    let mut plugin = LlamaCpp::default();
    assert!(
        !plugin.is_llamacpp_endpoint("127.0.0.1:7070"),
        "an endpoint that was never asked is not proved"
    );
    plugin.merge(report(
        "127.0.0.1:7070",
        Ok(Info {
            models: vec![loaded("tiny", 1, 2)],
            note: None,
        }),
    ));
    assert!(plugin.is_llamacpp_endpoint("127.0.0.1:7070"));
    // A lost answer is not a denial: the server keeps its verdict.
    plugin.merge(report(
        "127.0.0.1:7070",
        Err("127.0.0.1:7070: connection refused".into()),
    ));
    assert!(
        plugin.is_llamacpp_endpoint("127.0.0.1:7070"),
        "a quiet server stays proved"
    );
    plugin.merge(report("127.0.0.1:7070", Err(NOT_LLAMACPP.into())));
    assert!(
        !plugin.is_llamacpp_endpoint("127.0.0.1:7070"),
        "a denial is final"
    );
}

#[test]
fn merge_counts_the_slots_of_the_loaded_models() {
    let mut plugin = LlamaCpp::default();
    plugin.merge(report(
        "127.0.0.1:7070",
        Ok(Info {
            models: vec![
                loaded("Qwen3.8-Flash-Next", 2, 4),
                SlotModel {
                    name: "glm-4.7-flash".into(),
                    loaded: false,
                    busy: 0,
                    total: 0,
                    ctx: None,
                },
            ],
            note: Some("router".into()),
        }),
    ));
    assert_eq!(
        plugin.slots(),
        Some((2, 4)),
        "an unloaded model has no slots"
    );
    assert_eq!(plugin.servers(), 1);
    let rows = plugin.rows(&mut |_| 12.5);
    assert_eq!(rows.len(), 1, "one row per loaded model");
    let row = rows[0].to_string();
    assert!(row.contains("Qwen3.8-Flash-Next"), "{row}");
    assert!(row.contains("2/4"), "{row}");
    assert!(row.contains("131k"), "{row}");
    assert!(row.contains("12.5 tok/s"), "{row}");
    assert!(row.contains("▰▰▱▱"), "{row}");
}

#[test]
fn a_model_without_a_slot_view_says_so_instead_of_0_of_0() {
    let unknown = |name: &str| SlotModel {
        name: name.into(),
        loaded: true,
        busy: 0,
        total: 0,
        ctx: None,
    };
    let mut plugin = LlamaCpp::default();
    plugin.merge(report(
        "127.0.0.1:7080",
        Ok(Info {
            models: vec![loaded("Qwen3.8-Flash-Next", 1, 4), unknown("auto")],
            note: Some("router".into()),
        }),
    ));
    let rows = plugin.rows(&mut |_| 0.0);
    let quiet = rows[1].to_string();
    assert!(quiet.contains("no slot data"), "{quiet}");
    assert!(!quiet.contains("0/0"), "{quiet}");
    assert_eq!(
        plugin.slots(),
        Some((1, 4)),
        "a model with no slot view adds no false zero"
    );
}

#[test]
fn a_server_that_goes_quiet_keeps_its_rows_and_says_the_answer_is_old() {
    let mut plugin = LlamaCpp::default();
    plugin.merge(report(
        "127.0.0.1:7070",
        Ok(Info {
            models: vec![loaded("Qwen3.8-Flash-Next", 1, 2)],
            note: None,
        }),
    ));
    plugin.merge(report(
        "127.0.0.1:7070",
        Err("127.0.0.1:7070: connection refused".into()),
    ));
    assert_eq!(plugin.slots(), Some((1, 2)), "still shown, marked old");
    let rows = plugin.rows(&mut |_| 0.0);
    let text: Vec<String> = rows.iter().map(|row| row.to_string()).collect();
    assert!(
        text.iter().any(|row| row.contains("last answer")),
        "{text:?}"
    );
    assert!(text.iter().any(|row| row.contains("1/2")), "{text:?}");
}

#[test]
fn a_server_that_lists_no_models_shows_what_props_calls_it() {
    let mut plugin = LlamaCpp::default();
    plugin.merge(report(
        "127.0.0.1:40317",
        Ok(Info {
            models: vec![SlotModel {
                name: "Qwen3.8-Flash-Next".into(),
                loaded: true,
                busy: 0,
                total: 4,
                ctx: None,
            }],
            note: None,
        }),
    ));
    assert_eq!(plugin.slots(), Some((0, 4)));
    let rows = plugin.rows(&mut |_| 0.0);
    let row = rows[0].to_string();
    assert!(row.contains("▱▱▱▱"), "{row}");
}

#[test]
fn many_models_collapse_into_one_row() {
    let mut plugin = LlamaCpp::default();
    plugin.merge(report(
        "127.0.0.1:7070",
        Ok(Info {
            models: (0..6)
                .map(|i| SlotModel {
                    name: format!("model-{i}"),
                    loaded: true,
                    busy: 0,
                    total: 1,
                    ctx: None,
                })
                .collect(),
            note: None,
        }),
    ));
    let rows = plugin.rows(&mut |_| 0.0);
    assert_eq!(rows.len(), 5, "four models and the count of the rest");
    let rest = rows[4].to_string();
    assert!(rest.contains("+2 more"), "{rest}");
}

#[test]
fn graphs_scale_to_their_largest_sample() {
    assert_eq!(sparkline(&[], 3), "▁▁▁");
    assert_eq!(sparkline(&[0.0, 4.0], 4), "▁▁▁█");
    assert_eq!(sparkline(&[4.0, 0.0], 2), "█▁");
    assert_eq!(
        sparkline(&[1.0, 2.0, 3.0, 4.0], 3),
        "▅▆█",
        "the newest cells win"
    );
}

#[test]
fn a_slot_bar_draws_one_cell_per_slot() {
    assert_eq!(slot_bar(2, 4), "▰▰▱▱");
    assert_eq!(slot_bar(0, 2), "▱▱");
    assert_eq!(slot_bar(4, 4), "▰▰▰▰");
    assert_eq!(
        slot_bar(20, 20),
        "▰".repeat(12),
        "the bar caps, the numbers do not"
    );
}

#[test]
fn a_model_row_shows_slots_context_and_rate() {
    let model = SlotModel {
        name: "gemma4:e2b".into(),
        loaded: true,
        busy: 1,
        total: 2,
        ctx: Some(1_500),
    };
    let line = model_row("http://10.0.0.1:8080", &model, &[0.0, 2.0], 12.5);
    assert_eq!(
        line.to_string(),
        "  http://10.0.0.1:8080 gemma4:e2b  ▰▱ 1/2 1k ctx  ".to_string()
            + &"▁".repeat(11)
            + "█ 12.5 tok/s"
    );
}

#[test]
fn a_model_row_without_slots_says_no_slot_data() {
    let model = SlotModel {
        name: "qwen3.8".into(),
        loaded: false,
        busy: 0,
        total: 0,
        ctx: None,
    };
    let line = model_row("http://127.0.0.1:7080", &model, &[], 0.0);
    assert_eq!(
        line.to_string(),
        "  http://127.0.0.1:7080 qwen3.8  no slot data  ".to_string() + &"▁".repeat(12)
    );
}

#[test]
fn a_model_row_elides_names_longer_than_thirty_chars() {
    let model = SlotModel {
        name: "very-long-model-name-that-goes-on-and-on".into(),
        loaded: true,
        busy: 0,
        total: 1,
        ctx: None,
    };
    let line = model_row("http://127.0.0.1:7080", &model, &[], 0.0);
    assert_eq!(
        line.to_string(),
        "  http://127.0.0.1:7080 very-long-mode...oes-on-and-on  ▱ 0/1  ".to_string()
            + &"▁".repeat(12)
    );
}

// --------------------------------------------------------- the top header

#[test]
fn the_header_shows_the_total_rate_then_the_plugin_rows() {
    let mut app = App::new();
    app.sample_rates(Instant::now());
    let lines = crate::ui::header::lines(&app, 80);
    assert_eq!(lines.len(), 1, "nothing polled yet: only the rate row");
    let rate_row = lines[0].to_string();
    assert!(rate_row.contains("0.0 tok/s"), "{rate_row}");
    assert!(rate_row.contains("idle"), "{rate_row}");
    assert!(rate_row.contains("0 sessions"), "{rate_row}");

    app.llamacpp.merge(report(
        "127.0.0.1:7070",
        Ok(Info {
            models: vec![loaded("Qwen3.8-Flash-Next", 1, 2)],
            note: None,
        }),
    ));
    let lines = crate::ui::header::lines(&app, 80);
    assert_eq!(lines.len(), 2, "one row per loaded model");
    let summary = lines[0].to_string();
    assert!(summary.contains("llama.cpp"), "{summary}");
    assert!(summary.contains("1/2 slots"), "{summary}");
    let model_row = lines[1].to_string();
    assert!(model_row.contains("Qwen3.8-Flash-Next"), "{model_row}");
}

#[test]
fn header_rows_never_wider_than_the_terminal() {
    let mut app = App::new();
    app.llamacpp.merge(report(
        "127.0.0.1:7070",
        Ok(Info {
            models: vec![loaded(
                "unsloth/Qwen3.8-Flash-Next-Reasoning-GGUF-Q6_K-Llama.cpp",
                1,
                2,
            )],
            note: None,
        }),
    ));
    for width in [4usize, 12, 20, 40, 80] {
        for line in crate::ui::header::lines(&app, width) {
            assert!(
                line.width() <= width,
                "width {width}: {} is {}",
                line,
                line.width()
            );
        }
    }
}

/// The address the two live checks ask. Override it to point at any llama.cpp
/// server: `LLAMA_PROBE=127.0.0.1:40317 cargo test -- --ignored`.
fn probed_endpoint() -> String {
    std::env::var("LLAMA_PROBE").unwrap_or_else(|_| "127.0.0.1:7070".into())
}

/// Live check against a llama.cpp server. Run it with `cargo test -- --ignored`
/// while a server is up: it is the only test that reads a real `/props`,
/// `/v1/models` and `/slots` answer, including the `?model=` form a router
/// needs and the plain form a single-model server needs.
#[test]
#[ignore = "needs a llama.cpp server on the probed address"]
fn asks_a_live_llama_cpp_server_for_its_slots() {
    let endpoint = probed_endpoint();
    let report = probe(&endpoint, &mut MetricsState::default());
    let info = match report.outcome {
        Ok(info) => info,
        Err(err) => panic!("{endpoint} did not answer as llama.cpp: {err}"),
    };
    println!("{endpoint} note: {:?}", info.note);
    for model in &info.models {
        println!(
            "  {} {}/{} busy, ctx {:?}",
            model.name, model.busy, model.total, model.ctx
        );
    }
    assert!(!info.models.is_empty(), "{endpoint} listed no model");
    for model in &info.models {
        assert!(
            model.busy <= model.total,
            "{} reports more busy than slots",
            model.name
        );
    }
}

/// The other half of the live check: a server on the probed address that is
/// not llama.cpp must be named as such and dropped from later polls. Start any
/// other HTTP server there first.
#[test]
#[ignore = "needs a NON-llama.cpp HTTP server on the probed address"]
fn leaves_a_server_that_is_not_llama_cpp_alone() {
    let endpoint = probed_endpoint();
    let mut plugin = LlamaCpp::default();
    let outcome = probe(&endpoint, &mut MetricsState::default()).outcome;
    let err = match outcome {
        Err(err) => err,
        Ok(info) => panic!("{endpoint} answered as llama.cpp: {info:?}"),
    };
    println!("{endpoint}: {err}");
    assert_eq!(err, NOT_LLAMACPP);
    plugin.merge(Report {
        endpoint: endpoint.clone(),
        outcome: Err(err),
        metrics: Vec::new(),
    });
    assert!(
        plugin.candidates(&[chat_on(Some(&endpoint))]).is_empty(),
        "{endpoint} is not llama.cpp, so it must not be asked again"
    );
}

/// Draw the real layout and read the cells back, so the header is checked in
/// place: above the tabs, pushing everything else down one row per model.
#[test]
fn draw_puts_the_header_above_the_tabs() {
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    let mut app = App::new();
    app.response(
        "f",
        delta_response(
            "c1",
            json!({"content": "hello world, this is an answer"}),
            None,
        ),
    );
    app.sample_rates(Instant::now());
    app.llamacpp.merge(report(
        "127.0.0.1:7070",
        Ok(Info {
            models: vec![loaded("Qwen3.8-Flash-Next", 1, 4)],
            note: None,
        }),
    ));
    let (w, h) = (80u16, 12u16);
    let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
    terminal.draw(|f| crate::ui::draw(f, &mut app)).unwrap();
    let buffer = terminal.backend().buffer().clone();
    let rows: Vec<String> = (0..h)
        .map(|y| {
            (0..w)
                .map(|x| buffer.cell((x, y)).unwrap().symbol())
                .collect::<String>()
                .trim_end()
                .to_string()
        })
        .collect();
    println!("\n{}", rows.join("\n"));
    assert!(
        rows[0].contains("tok/s"),
        "row 0 is the rate row: {}",
        rows[0]
    );
    assert!(
        rows[0].contains("1/2 slots") || rows[0].contains("llama.cpp"),
        "the rate row also sums up the slots: {}",
        rows[0]
    );
    assert!(
        rows[1].contains("Qwen3.8-Flash-Next"),
        "row 1 is the plugin's model row: {}",
        rows[1]
    );
    assert!(
        rows[2].contains("conversations"),
        "row 2 is the top of the tab box: {}",
        rows[2]
    );
    assert!(rows[3].contains("c1"), "row 3 lists the tabs: {}", rows[3]);
    assert!(
        rows[11].contains("? keys"),
        "the status line stays on the last row: {}",
        rows[11]
    );
}

/// The keymap modal must show its last key, not clip it, also on a small
/// terminal. Esc closes it, and no other key goes through it.
#[test]
fn the_keymap_modal_shows_every_key_and_esc_closes_it() {
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    for width in [60u16, 80, 120] {
        let mut app = App::new();
        app.help = true;
        let height = 24u16;
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal.draw(|f| crate::ui::draw(f, &mut app)).unwrap();
        let buffer = terminal.backend().buffer().clone();
        let rows: Vec<String> = (0..height)
            .map(|y| {
                (0..width)
                    .map(|x| buffer.cell((x, y)).unwrap().symbol())
                    .collect::<String>()
                    .trim_end()
                    .to_string()
            })
            .collect();
        // Compare with single spaces: the modal pads the key of each line.
        let shown: String = rows
            .join(" ")
            .split_whitespace()
            .collect::<Vec<&str>>()
            .join(" ");
        assert!(
            shown.contains("q quit"),
            "width {width}: the last key of the keymap is clipped\n{}",
            rows.join("\n")
        );
        assert!(
            shown.contains("g model column"),
            "width {width}: the new key is not listed\n{}",
            rows.join("\n")
        );
        assert!(shown.contains("? keys"), "width {width}: the status line stays");
    }

    use crate::input::handle_event;
    use crossterm::event::{Event, KeyCode, KeyEvent};
    let (name_tx, _name_rx) = std::sync::mpsc::channel();
    let key = |code| Event::Key(KeyEvent::from(code));
    let mut app = App::new();
    handle_event(&mut app, key(KeyCode::Char('?')), &name_tx);
    assert!(app.help);
    // The modal takes the keys: `S` does not open the stats view behind it,
    // and `q` does not quit.
    handle_event(&mut app, key(KeyCode::Char('S')), &name_tx);
    assert!(!app.usage.open);
    assert!(handle_event(&mut app, key(KeyCode::Char('q')), &name_tx));
    assert!(app.help);
    handle_event(&mut app, key(KeyCode::Esc), &name_tx);
    assert!(!app.help);
}

#[test]
fn the_stats_view_has_no_tab_bar() {
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    let mut app = app_with_three_backends();
    let mut terminal = Terminal::new(TestBackend::new(120, 30)).unwrap();
    terminal.draw(|f| crate::ui::draw(f, &mut app)).unwrap();
    assert!(terminal.backend().to_string().contains("llama.cpp conversations"));
    assert!(!app.tab_hits.is_empty());

    app.usage.open = true;
    terminal.draw(|f| crate::ui::draw(f, &mut app)).unwrap();
    let screen = terminal.backend().to_string();
    assert!(!screen.contains("llama.cpp conversations"), "{screen}");
    assert!(screen.contains("┌ period "), "{screen}");
    assert!(app.tab_hits.is_empty(), "no hidden tab takes a click");
}

// ------------------------------------------------------------- claude code

use crate::addons::claudecode::{
    Owner, Process, is_api_address, lsof_pid, names_api_host,
};
use crate::addons::BYTES_PER_TOKEN;

const API: &str = "160.79.104.10:443";

/// A TLS packet as `ngrep` prints it: every non-printable byte is a dot.
fn tls_packet(src: &str, dst: &str, bytes: usize) -> Packet {
    Packet {
        header: format!("T {src} -> {dst} [AP] #1"),
        payload: ".".repeat(bytes),
    }
}

fn claude_owner(client: &str, pid: u32) -> Owner {
    let mut ends = [client.to_owned(), API.to_owned()];
    ends.sort();
    Owner {
        key: ends.join(" <-> "),
        process: Some(Process {
            pid,
            command: "claude --permission-mode auto".into(),
            recorded: None,
        }),
    }
}

#[test]
fn recognizes_the_anthropic_api_by_address_or_by_client_hello() {
    assert!(is_api_address(API));
    assert!(is_api_address("160.79.105.200:443"));
    assert!(!is_api_address("160.79.104.10:80"), "only the TLS port");
    assert!(!is_api_address("140.82.113.3:443"), "someone else's server");

    let hello = format!("....{}api.anthropic.com{}", ".".repeat(60), ".".repeat(200));
    assert!(names_api_host(&hello));
    let chatter = r#"{"messages":[{"role":"user","content":"what is api.anthropic.com?"}]}"#;
    assert!(!names_api_host(chatter), "plain text that mentions the host");
}

#[test]
fn names_the_process_behind_a_connection() {
    assert_eq!(lsof_pid("p2694\nf12\n"), Some(2694));
    assert_eq!(lsof_pid(""), None);
    let native = Process { pid: 1, command: "claude --permission-mode auto".into(), recorded: None };
    let npm = Process {
        pid: 2,
        command: "node /usr/lib/node_modules/@anthropic-ai/claude-code/cli.js".into(),
        recorded: None,
    };
    let other = Process { pid: 3, command: "/usr/bin/python3 agent.py".into(), recorded: None };
    assert!(native.is_claude_code());
    assert!(npm.is_claude_code());
    assert!(!other.is_claude_code());
}

#[test]
fn an_encrypted_session_opens_a_chat_once_its_owner_is_known() {
    let mut app = App::new();
    let client = "10.0.0.5:64876";
    app.packet(tls_packet(client, API, 2000));
    app.packet(tls_packet(API, client, 500));
    assert!(app.chats.is_empty(), "the owner is still unknown");

    app.encrypted_owner(claude_owner(client, 2694));
    assert_eq!(app.chats.len(), 1);
    let chat = &app.chats[0];
    assert_eq!(chat.id(), "claude-code-2694");
    assert_eq!(chat.client.as_deref(), Some("Claude Code (pid 2694)"));
    assert_eq!(chat.backend.as_deref(), Some("anthropic"));
    // The bytes that waited for the owner are booked with it.
    assert_eq!(chat.out_tokens(), 500 / BYTES_PER_TOKEN);
    let text = render_chat(chat);
    assert!(text.contains("(encrypted with TLS · about 2k bytes sent)"), "{text}");
    assert!(text.contains("bytes received"), "{text}");
}

#[test]
fn encrypted_connections_of_one_process_share_a_chat_and_split_answers() {
    let mut app = App::new();
    let (first, second) = ("10.0.0.5:64876", "10.0.0.5:64884");
    app.packet(tls_packet(API, first, 1000));
    app.encrypted_owner(claude_owner(first, 2694));
    app.packet(tls_packet(API, second, 1000));
    app.encrypted_owner(claude_owner(second, 2694));
    assert_eq!(app.chats.len(), 1, "one process, one chat");
    assert_eq!(app.chats[0].last().segments.len(), 1, "one answer so far");

    // A large packet from the client is a new request: the next bytes from
    // the server start a new answer.
    app.packet(tls_packet(first, API, 4000));
    app.packet(tls_packet(API, first, 1000));
    let chat = &app.chats[0];
    assert_eq!(chat.last().segments.len(), 2);
    assert_eq!(chat.out_tokens(), 3000 / BYTES_PER_TOKEN);
    assert!(chat.last().segments.iter().all(|s| s.kind == SegKind::Encrypted));
}

#[test]
fn a_closed_encrypted_chat_stays_closed() {
    let mut app = App::new();
    let client = "10.0.0.5:64876";
    app.packet(tls_packet(API, client, 1000));
    app.encrypted_owner(claude_owner(client, 2694));
    app.close();
    app.packet(tls_packet(API, client, 1000));
    assert!(app.chats.is_empty());
}

#[test]
fn an_unknown_owner_is_shown_by_its_address() {
    let mut app = App::new();
    let client = "10.0.0.9:50000";
    app.packet(tls_packet(API, client, 1000));
    let mut owner = claude_owner(client, 0);
    owner.process = None;
    app.encrypted_owner(owner);
    assert_eq!(app.chats[0].id(), "anthropic-client-10.0.0.9");
    assert_eq!(app.chats[0].client.as_deref(), Some("unknown process at 10.0.0.9"));
}

#[test]
fn binary_ngrep_output_does_not_end_the_capture() {
    use crate::capture::{decode_lines, frame_packets};
    // What ngrep prints on macOS for a ClientHello and a data record: dots for
    // the low bytes, the bytes from 0xA0 up as they are.
    let mut output = b"T 10.0.0.5:50000 -> 160.79.104.10:443 [AP] #1\n....".to_vec();
    output.extend([0xa0, 0xff, 0xc3, 0x28, 0xe2].repeat(20));
    output.extend(b"api.anthropic.com");
    output.extend([0xfe, 0xa9].repeat(40));
    output.extend(b"\n\nT 160.79.104.10:443 -> 10.0.0.5:50000 [AP] #2\n");
    output.extend([0xb0u8; 300]);
    output.extend(b"\n");
    let (tx, rx) = std::sync::mpsc::channel();
    frame_packets(decode_lines(&output[..]), tx);
    let packets: Vec<Packet> = rx.iter().collect();
    assert_eq!(packets.len(), 2, "the reader went past the binary lines");
    assert!(names_api_host(&packets[0].payload));

    let mut app = App::new();
    let client = "10.0.0.5:50000";
    for packet in packets {
        app.packet(packet);
    }
    app.encrypted_owner(claude_owner(client, 2694));
    // 300 bytes and the line end, not three bytes for each replaced byte.
    assert_eq!(app.chats[0].out_tokens(), 301 / BYTES_PER_TOKEN);
}

#[test]
fn a_session_record_leads_to_the_transcript_on_disk() {
    use crate::addons::claudecode::{Recorded, recorded_session};
    use std::path::{Path, PathBuf};
    let record = json!({
        "pid": 2694,
        "sessionId": "0ef4c349-9261",
        "cwd": "/Users/me/dev/sniff_llms",
        "name": "sniff-llms-37",
    });
    let recorded = recorded_session(&record, Path::new("/Users/me/.claude"));
    let transcript =
        PathBuf::from("/Users/me/.claude/projects/-Users-me-dev-sniff-llms/0ef4c349-9261.jsonl");
    assert_eq!(recorded.name.as_deref(), Some("sniff-llms-37"));
    assert_eq!(recorded.transcript.as_deref(), Some(transcript.as_path()));
    assert_eq!(recorded_session(&json!({}), Path::new("/x")), Recorded::default());

    // The chat takes the session's name and shows where the transcript is.
    let mut app = App::new();
    let client = "10.0.0.5:64876";
    app.packet(tls_packet(API, client, 1000));
    let mut owner = claude_owner(client, 2694);
    owner.process.as_mut().unwrap().recorded = Some(recorded);
    app.encrypted_owner(owner);
    assert_eq!(app.chats[0].name.as_deref(), Some("sniff-llms-37"));
    let text = render_chat(&app.chats[0]);
    assert!(text.contains("(press o to open it):\n/Users/me/.claude/projects/"), "{text}");
    assert_eq!(app.claudecode.transcript("claude-code-2694"), Some(transcript.as_path()));
}

#[test]
fn a_followed_transcript_fills_the_chat_with_readable_turns() {
    use crate::addons::claudecode::Recorded;
    use std::io::Write;
    let path = std::env::temp_dir().join(format!("sniff-llms-tail-{}.jsonl", std::process::id()));
    let mut file = std::fs::File::create(&path).unwrap();
    let assistant = |block: Value, stop: &str| {
        json!({"type": "assistant", "isSidechain": false, "message": {
            "id": "msg_01", "model": "claude-fable-5-2", "content": [block],
            "stop_reason": stop, "usage": {"input_tokens": 12, "output_tokens": 34}}})
    };
    let lines = [
        json!({"type": "ai-title", "title": "ignored"}),
        json!({"type": "user", "isSidechain": false, "message": {"role": "user", "content": "list the files"}}),
        assistant(json!({"type": "thinking", "thinking": "I will run ls."}), "tool_use"),
        assistant(json!({"type": "text", "text": "Let me look."}), "tool_use"),
        assistant(json!({"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "ls"}}), "tool_use"),
    ];
    for line in &lines {
        writeln!(file, "{line}").unwrap();
    }

    let mut app = App::new();
    let client = "10.0.0.5:64876";
    app.packet(tls_packet(API, client, 1000));
    let mut owner = claude_owner(client, 2694);
    owner.process.as_mut().unwrap().recorded = Some(Recorded {
        name: None,
        transcript: Some(path.clone()),
    });
    app.encrypted_owner(owner);
    app.follow_transcripts();

    let chat = &app.chats[0];
    assert_eq!(chat.turns.len(), 2, "the wire turn, then one API response");
    assert_eq!(chat.model, "claude-fable-5-2");
    assert!(chat.turns[0].segments.is_empty(), "no estimate beside the real text");
    let turn = chat.last();
    assert_eq!(turn.id, "msg_01");
    assert_eq!(turn.reasoning, "I will run ls.");
    assert_eq!(turn.answer, "Let me look.");
    assert_eq!(turn.tool_calls[0].name, "Bash");
    assert_eq!(turn.finish.as_deref(), Some("tool_use"));
    let text = render_chat(chat);
    assert!(text.contains("[user]\nlist the files"), "{text}");
    assert!(text.contains("Tokens: prompt 12 | completion 34"), "{text}");

    // A line that is still being written waits for its end; the tool result
    // then becomes the request of the next response.
    let result = json!({"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "Cargo.toml"}]}});
    let next = json!({"type": "assistant", "message": {"id": "msg_02",
        "content": [{"type": "text", "text": "One file."}], "stop_reason": "end_turn"}});
    let half = next.to_string();
    write!(file, "{result}\n{}", &half[..20]).unwrap();
    app.follow_transcripts();
    assert_eq!(app.chats[0].turns.len(), 2, "half a line is not a line");
    writeln!(file, "{}", &half[20..]).unwrap();
    app.follow_transcripts();
    let chat = &app.chats[0];
    assert_eq!(chat.turns.len(), 3);
    assert_eq!(chat.last().answer, "One file.");
    assert!(render_chat(chat).contains("(result of toolu_1)\nCargo.toml"));
    let _ = std::fs::remove_file(&path);
}

// ------------------------------------------------------------------ codex

use crate::addons::codex::{
    is_local as codex_is_local,
    names_api_host as names_codex_host, parse_listing, rollout_uuid, session_name,
};

/// A TLS ClientHello as `ngrep` prints it: dots for the low bytes, and the
/// host name in clear text.
fn hello_packet(src: &str, dst: &str) -> Packet {
    Packet {
        header: format!("T {src} -> {dst} [AP] #1"),
        payload: format!("....{}api.openai.com{}", ".".repeat(60), ".".repeat(200)),
    }
}

fn codex_owner(client: &str, pid: u32) -> crate::addons::codex::Owner {
    let mut ends = [client.to_owned(), "104.18.32.47:443".to_owned()];
    ends.sort();
    crate::addons::codex::Owner {
        pid,
        rollouts: Vec::new(),
        flows: vec![(ends.join(" <-> "), "104.18.32.47:443".to_owned())],
    }
}

#[test]
fn recognizes_the_openai_api_by_client_hello_only() {
    let hello = hello_packet("10.0.0.5:64876", "104.18.32.47:443");
    assert!(names_codex_host(&hello.payload));
    let chatter = r#"{"messages":[{"role":"user","content":"what is api.openai.com?"}]}"#;
    assert!(!names_codex_host(chatter), "plain text that mentions the host");
}

#[test]
fn a_remote_end_is_the_only_end_that_is_not_local() {
    assert!(codex_is_local("127.0.0.1:443"), "loopback");
    assert!(codex_is_local("[::1]:45032"), "IPv6 loopback with brackets");
    assert!(codex_is_local("10.0.0.62:54321"), "private");
    assert!(codex_is_local("192.168.1.10:443"), "private");
    assert!(codex_is_local("169.254.10.10:443"), "link-local");
    assert!(codex_is_local("fe80::1%eth0:443"), "IPv6 link-local");
    assert!(codex_is_local("fd12:3456::1:443"), "ULA");
    assert!(!codex_is_local("104.18.32.47:443"), "public");
    assert!(!codex_is_local("2606:4700:7::f3:443"), "public IPv6");
}

#[test]
fn the_session_id_is_the_last_group_of_the_rollout_file_name() {
    let path = std::path::Path::new(
        "/x/rollout-2026-11-30T23-10-47-01a22fcc-4c10-74d3-93da-4e5d1e01b6aa.jsonl",
    );
    assert_eq!(rollout_uuid(path), Some("01a22fcc-4c10-74d3-93da-4e5d1e01b6aa".into()));
    assert_eq!(rollout_uuid(std::path::Path::new("/x/rollout-short.jsonl")), None);
    assert_eq!(rollout_uuid(std::path::Path::new("/x/notes.jsonl")), None);
}

#[test]
fn the_scan_listing_yields_rollouts_and_api_connections() {
    let listed = "COMMAND   PID  USER   FD     TYPE             DEVICE  SIZE/OFF      NODE NAME\n\
codex 252195 olivier  cwd    DIR                8,1       103         2 /home/olivier\n\
codex 252195 olivier   13u   REG  8,1  540047  1234567 /home/olivier/.codex/sessions/2026-11-30/rollout-2026-11-30T23-10-47-01a22fcc-4c10-74d3-93da-4e5d1e01b6aa.jsonl\n\
codex 252195 olivier    9u   IPv4  1234567      0t0         10 TCP 10.0.0.62:54321->104.18.32.47:443 (ESTABLISHED)\n\
codex 252195 olivier    8u   IPv6  1234568      0t0         11 TCP [::1]:45032->[::1]:39154 (ESTABLISHED)\n\
codex 1709435 olivier    7u   IPv4  1234569      0t0         12 TCP 10.0.0.62:50000->104.18.32.47:8080 (ESTABLISHED)\n\
other  999 olivier    1u   REG  8,1  10         3 /tmp/x\n";
    let owners = parse_listing(listed);
    assert!(owners.iter().all(|o| o.pid == 252195 || o.pid == 1709435), "only codex processes");
    let server = owners.iter().find(|o| o.pid == 252195).unwrap();
    assert_eq!(server.rollouts.len(), 1);
    assert!(server.rollouts[0].to_string_lossy().ends_with("01a22fcc-4c10-74d3-93da-4e5d1e01b6aa.jsonl"));
    assert_eq!(
        server.flows,
        vec![(
            "10.0.0.62:54321 <-> 104.18.32.47:443".to_owned(),
            "104.18.32.47:443".to_owned()
        )],
    );
    assert!(
        owners.iter().all(|o| o.flows.iter().all(|(key, _)| !key.contains("::1"))),
        "the loopback connection is not API traffic"
    );
    assert!(
        owners.iter().all(|o| o.flows.iter().all(|(key, _)| !key.contains(":8080"))),
        "only the TLS port counts"
    );
}

#[test]
fn an_unreadable_codex_session_is_shown_by_its_bytes() {
    let mut app = App::new();
    let client = "10.0.0.5:64876";
    let api = "104.18.32.47:443";
    let hello = hello_packet(client, api);
    app.packet(hello);
    assert!(app.chats.is_empty(), "no session until the scan finds one");
    app.codex_scan(vec![codex_owner(client, 252195)]);
    app.packet(tls_packet(api, client, 1500));
    app.codex_scan(Vec::new());
    assert_eq!(app.chats.len(), 1);
    let chat = &app.chats[0];
    assert_eq!(chat.id(), "codex-252195");
    assert_eq!(chat.client.as_deref(), Some("Codex (pid 252195)"));
    assert_eq!(chat.backend.as_deref(), Some("openai"));
    // The ClientHello bytes count in the estimate, too.
    let chars = (1500u64 + 278) * 4 / BYTES_PER_TOKEN;
    assert_eq!(chat.out_tokens(), chars.div_ceil(4));
    let text = render_chat(chat);
    assert!(text.contains("encrypted with TLS"), "{text}");
    assert!(text.contains("bytes received"), "{text}");
}

#[test]
fn a_readable_rollout_fills_the_chat_with_turns() {
    use std::io::Write;
    let dir = std::env::temp_dir().join(format!("sniff-llms-codex-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path =
        dir.join("rollout-2026-11-30T23-10-47-01a22fcc-4c10-74d3-93da-4e5d1e01b6aa.jsonl");
    let mut file = std::fs::File::create(&path).unwrap();
    let lines = [
        json!({"type": "session_meta", "payload": {"id": "01a22fcc-4c10-74d3-93da-4e5d1e01b6aa", "cwd": "/tmp/x", "originator": "codex-tui"}}),
        json!({"type": "event_msg", "payload": {"type": "thread_settings_applied", "thread_settings": {"model": "gpt-6-luna"}}}),
        json!({"type": "event_msg", "payload": {"type": "item_completed", "item": {"type": "UserMessage", "content": [{"type": "text", "text": "remove the analytics entry"}]}}}),
        json!({"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done, removed."}]}}),
        json!({"type": "token_usage_record", "payload": {"response_id": "resp_1", "usage": {"input_tokens": 10, "output_tokens": 5}}}),
        json!({"type": "response_item", "payload": {"type": "custom_tool_call", "call_id": "call_1", "name": "exec", "input": "ls"}}),
        json!({"type": "response_item", "payload": {"type": "custom_tool_call_output", "call_id": "call_1", "output": [{"type": "input_text", "text": "Cargo.toml"}]}}),
        json!({"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "One file."}]}}),
        json!({"type": "token_usage_record", "payload": {"response_id": "resp_2", "usage": {"input_tokens": 20, "output_tokens": 8}}}),
    ];
    for line in &lines {
        writeln!(file, "{line}").unwrap();
    }

    let owner = crate::addons::codex::Owner { pid: 252195, rollouts: vec![path.clone()], flows: Vec::new() };
    let mut app = App::new();
    app.codex_scan(vec![owner]);
    app.follow_transcripts();

    let chat = &app.chats[0];
    assert_eq!(chat.id(), "codex-01a22fcc-4c10-74d3-93da-4e5d1e01b6aa");
    assert_eq!(chat.model, "gpt-6-luna");
    assert_eq!(chat.turns.len(), 3, "the note turn, then two responses");
    assert_eq!(chat.turns[1].id, "resp_1");
    assert_eq!(chat.turns[1].answer, "Done, removed.");
    assert_eq!(chat.turns[2].answer, "One file.");
    assert_eq!(chat.turns[2].tool_calls[0].name, "exec");
    assert_eq!(app.codex.transcript(chat.id()), Some(path.as_path()));
    let text = render_chat(chat);
    assert!(text.contains("[user]\nremove the analytics entry"), "{text}");
    assert!(text.contains("(result of call_1)\nCargo.toml"), "{text}");
    assert!(text.contains("Tokens: prompt 20 | completion 8"), "{text}");
    assert!(text.contains("rollout on disk"), "{text}");

    // A line that is still being written waits for its end; then the new
    // response opens a new turn.
    let next = json!({"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Second pass done."}]}});
    let usage = json!({"type": "token_usage_record", "payload": {"response_id": "resp_3", "usage": {"input_tokens": 2, "output_tokens": 2}}});
    let half = usage.to_string();
    writeln!(file, "{next}").unwrap();
    write!(file, "{}", &half[..20]).unwrap();
    app.follow_transcripts();
    assert_eq!(app.chats[0].turns.len(), 3, "half a line is not a line");
    writeln!(file, "{}", &half[20..]).unwrap();
    app.follow_transcripts();
    assert_eq!(app.chats[0].turns.len(), 4);
    assert_eq!(app.chats[0].last().answer, "Second pass done.");
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn context_plumbing_in_a_rollout_is_not_shown_as_a_prompt() {
    use crate::addons::codex::reply_of;
    let mut pending = Vec::new();
    let mut current = Vec::new();
    let mut model = None;
    let context = json!({"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<environment_context>...</environment_context>"}]}});
    assert!(reply_of(&context, &mut pending, &mut current, &mut model).is_none());
    assert!(pending.is_empty(), "developer and user context is plumbing");
    assert!(current.is_empty(), "the user's own words come from the event");
    let prompt = json!({"type": "event_msg", "payload": {"type": "item_completed", "item": {"type": "UserMessage", "content": [{"type": "text", "text": "hi"}]}}});
    assert!(reply_of(&prompt, &mut pending, &mut current, &mut model).is_none());
    assert_eq!(pending.len(), 1);
    let usage = json!({"type": "token_usage_record", "payload": {"response_id": "resp_1", "usage": {"input_tokens": 1, "output_tokens": 1}}});
    let reply = reply_of(&usage, &mut pending, &mut current, &mut model).unwrap();
    assert_eq!(reply.id, "resp_1");
    assert_eq!(reply.request.len(), 1);
    assert_eq!(reply.content, Vec::<serde_json::Value>::new());
}

#[test]
fn the_session_index_names_the_session() {
    let dir = std::env::temp_dir().join(format!("sniff-llms-codex-name-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let index = json!({"id": "01a22fcc-4c10", "thread_name": "fix the lint errors"});
    let other = json!({"id": "01a22fff-9999", "thread_name": "nope"});
    std::fs::write(dir.join("session_index.jsonl"), format!("{index}\n{other}\n")).unwrap();
    assert_eq!(session_name("01a22fcc-4c10", &dir), Some("fix the lint errors".into()));
    assert_eq!(session_name("01a22fff-9999", &dir), Some("nope".into()));
    assert_eq!(session_name("missing", &dir), None);
    assert_eq!(session_name("01a22fcc-4c10", &dir.join("nowhere")), None);
    let _ = std::fs::remove_dir_all(&dir);
}

// -------------------------------------------------------------- stats view

use crate::addons::usage::{Column, Counts, Grain, Message, Sample};

/// An app with the stats view open and two models: `big` generated most.
fn app_with_usage() -> App {
    let mut app = App::new();
    let samples = [
        ("2026-12-01T10", "small", 10),
        ("2026-12-03T09", "big", 500),
        ("2026-12-04T17", "big", 300),
        ("2026-12-04T17", "small", 20),
    ];
    for (hour, model, generated) in samples {
        app.usage.apply(Message::Sample(Sample {
            hour: hour.into(),
            model: model.into(),
            counts: Counts {
                requests: 1,
                prompt: 5,
                generated,
            },
        }));
    }
    app.usage.open = true;
    app
}

#[test]
fn stats_view_forever_is_one_row_per_year() {
    let mut app = app_with_usage();
    app.usage.apply(Message::Sample(Sample {
        hour: "2025-06-01T08".into(),
        model: "big".into(),
        counts: Counts { requests: 1, prompt: 5, generated: 100 },
    }));
    app.usage.select(Grain::All);
    let rows = app.usage.rows();
    // One row per year, the newest first.
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].period, "2026");
    assert_eq!(rows[0].total.generated, 830);
    assert_eq!(rows[1].period, "2025");
    assert_eq!(rows[1].total.generated, 100);
    // The period column ends with it, and the ends do not wrap.
    assert_eq!(Grain::Month.step(true), Grain::All);
    assert_eq!(Grain::All.step(true), Grain::All);
    assert_eq!(Grain::Hour.step(false), Grain::Hour);
}

#[test]
fn stats_view_rows_are_all_periods_newest_first() {
    let mut app = app_with_usage();

    // hour: one row per hour, the newest first.
    app.usage.select(Grain::Hour);
    let rows = app.usage.rows();
    assert_eq!(
        rows.iter().map(|row| row.period.clone()).collect::<Vec<_>>(),
        vec!["2026-12-04 17h", "2026-12-03 09h", "2026-12-01 10h"]
    );
    assert_eq!(rows[0].total.generated, 320);

    // day: one row per day, the newest first.
    app.usage.select(Grain::Day);
    assert_eq!(
        app.usage.rows().iter().map(|row| row.period.clone()).collect::<Vec<_>>(),
        vec!["2026-12-04", "2026-12-03", "2026-12-01"]
    );

    // Older periods, so the table grows.
    for (hour, generated) in [
        ("2026-01-05T08", 10),
        ("2025-12-29T08", 10),
        ("2025-01-06T08", 10),
        ("2024-11-04T08", 10),
        ("2021-01-04T08", 10),
        ("2019-06-03T08", 10),
    ] {
        app.usage.apply(Message::Sample(Sample {
            hour: hour.into(),
            model: "big".into(),
            counts: Counts { requests: 1, prompt: 5, generated },
        }));
    }

    // week: one row per week, named by its Monday, the newest first.
    app.usage.select(Grain::Week);
    assert_eq!(
        app.usage
            .rows()
            .iter()
            .map(|row| row.period.clone())
            .collect::<Vec<_>>(),
        vec![
            "2026-11-30", "2026-01-05", "2025-12-29", "2025-01-06", "2024-11-04",
            "2021-01-04", "2019-06-03"
        ]
    );

    // month: one row per month, the newest first.
    app.usage.select(Grain::Month);
    assert_eq!(
        app.usage
            .rows()
            .iter()
            .map(|row| row.period.clone())
            .collect::<Vec<_>>(),
        vec![
            "2026-12", "2026-01", "2025-12", "2025-01", "2024-11", "2021-01", "2019-06"
        ]
    );
}

#[test]
fn stats_view_model_column_selects_many_models_and_g_hides_it() {
    use crate::input::handle_event;
    use crossterm::event::{Event, KeyCode, KeyEvent};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    let mut app = app_with_usage();
    let (name_tx, _name_rx) = std::sync::mpsc::channel();
    let key = |code| Event::Key(KeyEvent::from(code));
    let press = |app: &mut App, code| handle_event(app, key(code), &name_tx);
    let space = KeyCode::Char(' ');

    // The model column is shown at first. The period column has the arrows,
    // and Space does nothing there.
    assert!(app.usage.by_model);
    assert_eq!(app.usage.focus, Column::Period);
    press(&mut app, space);
    assert!(app.usage.off.is_empty(), "all models are selected at first");
    assert_eq!(app.usage.rows().len(), 3);

    // Tab gives the arrows to the other column, and back.
    press(&mut app, KeyCode::Tab);
    assert_eq!(app.usage.focus, Column::Model);
    press(&mut app, KeyCode::Tab);
    assert_eq!(app.usage.focus, Column::Period);
    press(&mut app, KeyCode::Right);
    assert_eq!(app.usage.focus, Column::Model);

    // The arrows move the cursor only. The rows are: big, small, select all,
    // select none. The ends do not wrap.
    assert_eq!(app.usage.model_cursor, 0);
    press(&mut app, KeyCode::Up);
    assert_eq!(app.usage.model_cursor, 0);
    assert!(app.usage.off.is_empty());

    // Space removes the model under the cursor from the selection.
    press(&mut app, space);
    assert_eq!(app.usage.selected(), ["small"]);
    assert_eq!(app.usage.grain, Grain::Day, "the period column did not move");
    let rows = app.usage.rows();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].total.generated, 20);
    // Space again selects it again.
    press(&mut app, space);
    assert_eq!(app.usage.selected(), ["big", "small"]);
    // Enter does what Space does.
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.usage.selected(), ["small"]);
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.usage.selected(), ["big", "small"]);

    // `select none`, then one model.
    for _ in 0..5 {
        press(&mut app, KeyCode::Down);
    }
    assert_eq!(app.usage.model_cursor, 3, "the end does not wrap");
    press(&mut app, space);
    assert!(app.usage.selected().is_empty());
    assert!(app.usage.rows().is_empty());
    press(&mut app, KeyCode::Up);
    press(&mut app, KeyCode::Up);
    press(&mut app, space);
    assert_eq!(app.usage.selected(), ["small"]);

    // Left gives the arrows to the period column. The selection stays.
    press(&mut app, KeyCode::Left);
    press(&mut app, KeyCode::Up);
    assert_eq!(app.usage.grain, Grain::Hour);
    assert_eq!(app.usage.selected(), ["small"]);
    press(&mut app, KeyCode::Tab);

    let mut terminal = Terminal::new(TestBackend::new(120, 20)).unwrap();
    terminal.draw(|f| crate::ui::draw(f, &mut app)).unwrap();
    let screen = terminal.backend().to_string();
    assert!(screen.contains("┌ period "), "{screen}");
    assert!(screen.contains("┌ model "), "{screen}");
    assert!(screen.contains("  [ ] big"), "{screen}");
    assert!(screen.contains("▸ [x] small"), "{screen}");
    assert!(screen.contains("select all"), "{screen}");
    assert!(screen.contains("select none"), "{screen}");
    assert!(!screen.contains("all models"), "{screen}");
    // The hour grain lists every hour of the selected model: two rows.
    assert!(screen.contains("usage · per hour · small · 2 rows"), "{screen}");
    // The models line shows the selected model first.
    assert!(screen.contains("models    small 30 (4%) · big 800 (96%)"), "{screen}");

    // A click on a model row does what Space does.
    let click = |app: &mut App, row: usize| {
        let hit = app.usage_model_hits[row];
        let event = Event::Mouse(crossterm::event::MouseEvent {
            kind: crossterm::event::MouseEventKind::Down(crossterm::event::MouseButton::Left),
            column: hit.x + 1,
            row: hit.y,
            modifiers: crossterm::event::KeyModifiers::NONE,
        });
        handle_event(app, event, &name_tx);
    };
    click(&mut app, 0);
    assert_eq!(app.usage.selected(), ["big", "small"]);
    assert_eq!(app.usage.model_cursor, 0);
    click(&mut app, 3);
    assert!(app.usage.selected().is_empty());
    terminal.draw(|f| crate::ui::draw(f, &mut app)).unwrap();
    let screen = terminal.backend().to_string();
    assert!(screen.contains("No model is selected."), "{screen}");
    assert!(screen.contains("· no model · 0 rows"), "{screen}");
    click(&mut app, 2);
    assert!(app.usage.off.is_empty());
    terminal.draw(|f| crate::ui::draw(f, &mut app)).unwrap();
    let screen = terminal.backend().to_string();
    // The grain is still hour: three rows, one per hour, both models.
    assert!(screen.contains("· all models · 3 rows"), "{screen}");
    assert!(screen.contains(" forever   "), "{screen}");

    // `g` hides the column and counts all models again.
    click(&mut app, 0);
    press(&mut app, KeyCode::Char('g'));
    assert!(!app.usage.by_model);
    assert!(app.usage.off.is_empty());
    assert_eq!(app.usage.focus, Column::Period);
    terminal.draw(|f| crate::ui::draw(f, &mut app)).unwrap();
    assert!(!terminal.backend().to_string().contains("┌ model "));
    assert!(app.usage_model_hits.is_empty());

    // Without the column, there is no column to go to.
    press(&mut app, KeyCode::Right);
    assert_eq!(app.usage.focus, Column::Period);
    press(&mut app, KeyCode::Tab);
    assert_eq!(app.usage.focus, Column::Period);
}

#[test]
fn the_header_rate_does_not_count_external_backends() {
    let mut app = App::new();
    let answer = || json!({"content": "hello world, this is an answer"});
    app.response("f1", delta_response("local", answer(), None));
    app.response("f2", delta_response("remote", answer(), None));
    app.response("f3", delta_response("unknown", answer(), None));
    app.chats[0].backend = Some("llama.cpp".into());
    app.chats[1].backend = Some("anthropic".into());
    assert!(!app.chats[0].is_external());
    assert!(app.chats[1].is_external());
    // llama.cpp names itself only at the end of a stream.
    assert!(!app.chats[2].is_external());

    let start = Instant::now();
    app.sample_rates(start);
    let before: Vec<u64> = app.chats.iter().map(Chat::out_tokens).collect();
    // Each chat generates the same text again.
    app.response("f1", delta_response("local", answer(), None));
    app.response("f2", delta_response("remote", answer(), None));
    app.response("f3", delta_response("unknown", answer(), None));
    app.sample_rates(start + Duration::from_secs(1));

    let grown = |index: usize| app.chats[index].out_tokens() - before[index];
    assert!(grown(1) > 0, "the external chat did generate");
    assert_eq!(app.tokens_seen(), grown(0) + grown(2));
}

// ------------------------------------------------------ metrics token source

use crate::addons::llamacpp::{MetricsCounters, parse_metrics};
use crate::addons::usage::{Hours, Parser, Usage, merge_summed, now_hour, parse_store};

#[test]
fn metrics_body_yields_the_two_counters() {
    // The shape of a real `/metrics` answer: help and type comments, the two
    // counters, a cached counter that must not stand in for the prompt one,
    // a gauge, and a labelled sample of another metric.
    let body = "\
# HELP llamacpp:prompt_tokens_total Prompt tokens evaluated
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 1234
llamacpp:prompt_tokens_cached_total 999
llamacpp:tokens_predicted_total 56
# HELP llamacpp:requests_processing Requests processing
# TYPE llamacpp:requests_processing gauge
llamacpp:requests_processing 0
llamacpp:labeled{slot=\"0\"} 7";
    assert_eq!(
        parse_metrics(body.as_bytes()),
        Some(MetricsCounters {
            prompt: 1234,
            generated: 56
        })
    );
    // A counter the plugin does not read cannot pollute the two it reads.
    let cached_only = b"llamacpp:prompt_tokens_cached_total 42\nllamacpp:tokens_predicted_total 3";
    assert_eq!(
        parse_metrics(cached_only),
        Some(MetricsCounters {
            prompt: 0,
            generated: 3
        })
    );
    // A labelled sample of a watched counter still gives its value.
    let labelled = b"llamacpp:prompt_tokens_total{slot=\"0\"} 25";
    assert_eq!(
        parse_metrics(labelled),
        Some(MetricsCounters {
            prompt: 25,
            generated: 0
        })
    );
    assert_eq!(parse_metrics(b""), None, "an empty body is no answer");
    assert_eq!(parse_metrics(b"  \n "), None);
}

#[test]
fn metrics_deltas_baseline_restart_and_regress() {
    let mut state = MetricsState::default();
    let key = ("127.0.0.1:7080", "small");
    let counters = |prompt: u64, generated: u64| MetricsCounters { prompt, generated };
    // First sight: a baseline, nothing to count.
    assert_eq!(state.delta(key.0, key.1, Some(100), counters(10, 4)), None);
    // Growth: the difference from the baseline.
    assert_eq!(
        state.delta(key.0, key.1, Some(100), counters(25, 9)),
        Some((15, 5))
    );
    // A restart (a new start time) re-baselines without counting.
    assert_eq!(state.delta(key.0, key.1, Some(200), counters(3, 1)), None);
    assert_eq!(
        state.delta(key.0, key.1, Some(200), counters(30, 10)),
        Some((27, 9))
    );
    // A counter that went backwards re-baselines too.
    assert_eq!(state.delta(key.0, key.1, Some(200), counters(5, 2)), None);
    // After a re-baseline, growth counts from the new baseline.
    assert_eq!(
        state.delta(key.0, key.1, Some(200), counters(8, 3)),
        Some((3, 1))
    );
    // Another endpoint keeps its own baseline.
    assert_eq!(
        state.delta("127.0.0.1:7081", "small", Some(100), counters(7, 7)),
        None
    );
}

#[test]
fn metrics_samples_sum_with_the_store() {
    let mut stored = Hours::new();
    stored.insert(
        ("2026-12-07T10".into(), "m".into()),
        Counts {
            requests: 1,
            prompt: 5,
            generated: 5,
        },
    );
    let mut samples = Hours::new();
    samples.insert(
        ("2026-12-07T10".into(), "m".into()),
        Counts {
            requests: 0,
            prompt: 0,
            generated: 3,
        },
    );
    samples.insert(
        ("2026-12-07T11".into(), "m".into()),
        Counts {
            requests: 0,
            prompt: 0,
            generated: 2,
        },
    );
    let merged = merge_summed(&stored, &samples);
    assert_eq!(
        merged[&("2026-12-07T10".to_owned(), "m".to_owned())].generated,
        8
    );
    assert_eq!(
        merged[&("2026-12-07T11".to_owned(), "m".to_owned())].generated,
        2
    );
}

#[test]
fn metrics_samples_fold_in_only_when_the_journal_is_down() {
    let mut usage = Usage::default();
    let sample = |prompt: u64| Sample {
        hour: "2026-12-07T10".into(),
        model: "m".into(),
        counts: Counts {
            requests: 1,
            prompt,
            generated: 9,
        },
    };
    // The journal works: the metrics sample is dropped, the journal counts.
    usage.apply(Message::Sample(sample(7)));
    usage.apply(Message::Metrics(sample(7)));
    let hours = usage.hours().clone();
    assert_eq!(hours[&("2026-12-07T10".to_owned(), "m".to_owned())].prompt, 7);

    // The journal fails: the metrics samples count from now on, and the
    // journal totals are set aside, so nothing is counted twice.
    usage.apply(Message::Failed("journalctl did not start".into()));
    usage.apply(Message::Metrics(sample(7)));
    usage.apply(Message::Metrics(sample(7)));
    let hours = usage.hours().clone();
    assert_eq!(hours[&("2026-12-07T10".to_owned(), "m".to_owned())].prompt, 14);
    assert!(usage.error.is_some(), "the reason stays for the panel");
}

#[test]
fn now_hour_has_the_shape_of_an_hour_key() {
    let hour = now_hour();
    assert_eq!(hour.len(), 13);
    let shaped = hour.char_indices().all(|(at, c)| match at {
        4 | 7 => c == '-',
        10 => c == 'T',
        _ => c.is_ascii_digit(),
    });
    assert!(shaped, "{hour} is not an hour key");
    assert!(
        hour[11..].parse::<u8>().is_ok_and(|hour| hour < 24),
        "{hour} has no hour of the day"
    );
}

#[test]
fn unidentified_ports_fold_into_one_unknown_bucket() {
    // The router names a model when it spawns it, and the timing lines that
    // follow carry only the port. A port with no spawn line is unidentified.
    let mut parser = Parser::default();
    let spawn = "2026-12-08T19:00:00.000000-05:00 box llama-router[1]: "
        .to_owned()
        + "spawning server instance with name=Qwen4-35B-A3B on port 33435";
    assert!(parser.line(&spawn).is_none(), "a spawn line names, no sample");
    // A port the spawn named uses that name.
    let known = "2026-12-08T19:00:01.000000-05:00 box llama-router[1]: "
        .to_owned()
        + "[33435] print_timing: eval time = 100.0 ms / 42 tokens (3.0 ms per token)";
    let sample = parser.line(&known).expect("a timing line is a sample");
    assert_eq!(sample.model, "Qwen4-35B-A3B");
    assert_eq!(sample.counts.generated, 42);
    // A port with no spawn line is the one generic bucket, not `port 54321`.
    let unknown = "2026-12-08T19:00:02.000000-05:00 box llama-router[1]: "
        .to_owned()
        + "[54321] print_timing: eval time = 100.0 ms / 7 tokens (3.0 ms per token)";
    let sample = parser.line(&unknown).expect("a timing line is a sample");
    assert_eq!(sample.model, "unknown");
}

#[test]
fn stored_port_rows_regroup_into_unknown() {
    // Older builds wrote one row per unidentified port. Reading the store folds
    // them all into the single `unknown` bucket, so they are not split again.
    let text = "2026-12-08T19\tport 33435\t1\t5\t42\n\
                2026-12-08T19\tport 54321\t1\t5\t7\n\
                2026-12-08T19\tQwen4-35B-A3B\t1\t5\t3";
    let hours = parse_store(text);
    let unknown = hours
        .iter()
        .filter(|((_, model), _)| model == "unknown")
        .map(|(_, counts)| counts.generated)
        .sum::<u64>();
    assert_eq!(unknown, 49, "both port rows fold into unknown");
    assert!(
        !hours.keys().any(|(_, model)| model.starts_with("port ")),
        "no `port N` row survives"
    );
    assert_eq!(
        hours[&("2026-12-08T19".to_owned(), "Qwen4-35B-A3B".to_owned())].generated,
        3,
        "a named model is untouched"
    );
}
