mod addons;
mod app;
mod capture;
mod chat;
mod flow;
mod input;
mod json;
mod namer;
mod rate;
mod style;
mod subagent;
mod systemone;
mod text;
mod transcript;
mod ui;
mod wire;

use crate::app::App;
use crate::addons::claudecode::Owner;
use crate::capture::{
    Elevation, check_interfaces, choose_elevation, default_interfaces, reap,
    requested_interfaces, resolve_binary, start_capture,
};
use crate::input::handle_event;
use crate::addons::llamacpp::Report;
use crate::namer::NameResult;
use crate::ui::draw;
use crate::wire::Packet;
use crossterm::event::{DisableMouseCapture, EnableMouseCapture};
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use crossterm::{event, execute};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use std::process::{Child, ExitCode};
use std::sync::mpsc;
use std::time::{Duration, Instant};
use std::{env, io};

const USAGE: &str = "Usage: sniff-llms [OPTIONS]\n\n  -i, --interface <name[,name…]>  Capture interface(s); repeatable and/or comma-separated.\n                                   Default: lo0 + the default-route interface on macOS/BSD,\n                                             \"any\" on Linux.\n      --no-elevate                 Do not run ngrep through sudo/pkexec.\n      --dry-run                    Print the resolved capture plan and exit.\n  -h, --help                       Show this help.\n\nPacket capture needs rights the average user does not have: sniff-llms asks\n`pkexec` (Linux desktops) or `sudo` for them once, before the terminal UI takes\nover the screen. On macOS the alternative is the ChmodBPF drop-in, which makes\n/dev/bpf* readable for a group and needs no password at all.\n";

fn restore(terminal: &mut Terminal<CrosstermBackend<io::Stdout>>) {
    let _ = disable_raw_mode();
    let _ = execute!(
        terminal.backend_mut(),
        DisableMouseCapture,
        LeaveAlternateScreen
    );
    let _ = terminal.show_cursor();
}

/// Capture failures are written as sentences rather than left to the default
/// `Termination`, which prints `io::Error` in debug form and buries the advice.
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("sniff-llms: {err}");
            ExitCode::FAILURE
        }
    }
}

/// What `--dry-run` shows: the capture that would start, without starting it.
fn print_capture_plan(interfaces: &[String], elevation: &Elevation, elevate: bool) {
    let helper = env::var("NGREP").unwrap_or_else(|_| "ngrep".into());
    println!("sniff-llms capture plan");
    println!("  interfaces: {}", interfaces.join(", "));
    println!(
        "  capture:    {}",
        resolve_binary(&helper)
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| format!("{helper} (not found)"))
    );
    println!(
        "  elevation:  {}",
        if elevate {
            elevation.describe()
        } else {
            "none (--no-elevate)".into()
        }
    );
}
/// How often the capture processes are checked for an early death.
const REAP_INTERVAL: Duration = Duration::from_secs(2);
/// How often the llama.cpp plugin is handed the endpoints to ask. The poller
/// sleeps the same length between rounds, so this only paces the UI thread.
const LLAMA_POLL_INTERVAL: Duration = Duration::from_secs(2);
/// How often the transcripts of the Claude Code sessions are read for new
/// lines.
const TRANSCRIPT_INTERVAL: Duration = Duration::from_millis(500);
/// How long the loop waits for input before redrawing.
const REDRAW_TICK: Duration = Duration::from_millis(33);

/// The resolved capture request: which interfaces, with what elevation, and
/// whether to stop after printing the plan.
struct Plan {
    interfaces: Vec<String>,
    elevation: Elevation,
    elevate: bool,
    dry_run: bool,
}

/// Everything the redraw loop needs: the terminal, the app, the capture
/// processes, and the channel ends it drains.
struct Tui {
    terminal: Terminal<CrosstermBackend<io::Stdout>>,
    app: App,
    captures: Vec<Child>,
    packets: mpsc::Receiver<Packet>,
    errors: mpsc::Receiver<String>,
    name_tx: mpsc::Sender<NameResult>,
    name_rx: mpsc::Receiver<NameResult>,
    probe_tx: mpsc::Sender<Vec<String>>,
    reports: mpsc::Receiver<Report>,
    owners: mpsc::Receiver<Owner>,
    codex_owners: mpsc::Receiver<Vec<addons::codex::Owner>>,
    usage: mpsc::Receiver<addons::usage::Message>,
    /// The usage channel's sender end: the metrics deltas of a poll join the
    /// usage stream through it.
    usage_tx: mpsc::Sender<addons::usage::Message>,
}

/// Parse the arguments and check the interfaces. `None` means the user asked
/// for help, which is already printed.
fn resolve_plan(args: &[String]) -> Result<Option<Plan>, Box<dyn std::error::Error>> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return Ok(None);
    }
    let requested = requested_interfaces(args);
    let explicit = !requested.is_empty();
    let interfaces = check_interfaces(
        if explicit {
            requested
        } else {
            default_interfaces()
        },
        explicit,
    )?;
    let elevation = choose_elevation();
    let elevate = !args.iter().any(|a| a == "--no-elevate");
    let dry_run = args.iter().any(|a| a == "--dry-run");
    Ok(Some(Plan {
        interfaces,
        elevation,
        elevate,
        dry_run,
    }))
}

/// Start the captures, take over the terminal, and wire the channels the loop
/// drains.
fn setup_tui(plan: &Plan) -> Result<Tui, Box<dyn std::error::Error>> {
    let (captures, packets, errors) =
        start_capture(&plan.interfaces, &plan.elevation, plan.elevate)?;
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
    let terminal = Terminal::new(CrosstermBackend::new(stdout))?;
    let mut app = App::new();
    let (name_tx, name_rx) = mpsc::channel::<NameResult>();
    // The llama.cpp plugin polls on its own thread: a server that does not
    // answer must not stall the redraw loop.
    let (probe_tx, probe_rx) = mpsc::channel::<Vec<String>>();
    let (report_tx, report_rx) = mpsc::channel::<Report>();
    addons::llamacpp::spawn(probe_rx, report_tx);
    // The Claude Code plugin asks the OS who owns a connection, also on its
    // own thread.
    let (ask_tx, ask_rx) = mpsc::channel();
    let (owner_tx, owner_rx) = mpsc::channel::<Owner>();
    addons::claudecode::spawn(ask_rx, owner_tx);
    app.claudecode.connect(ask_tx);
    // The Codex plugin scans for codex processes on its own thread, like the
    // llama.cpp poller.
    let (codex_tx, codex_rx) = mpsc::channel::<Vec<addons::codex::Owner>>();
    addons::codex::spawn(codex_tx);
    // The usage plugin reads the llama.cpp log from the systemd journal, also
    // on its own thread; where there is no journal, it takes the `/metrics`
    // deltas the poller reports instead. The stored totals are shown before
    // the first answer.
    let (usage_tx, usage_rx) = mpsc::channel::<addons::usage::Message>();
    app.usage.load(addons::usage::default_store());
    addons::usage::spawn(usage_tx.clone());
    Ok(Tui {
        terminal,
        app,
        captures,
        packets,
        errors,
        name_tx,
        name_rx,
        probe_tx,
        reports: report_rx,
        owners: owner_rx,
        codex_owners: codex_rx,
        usage: usage_rx,
        usage_tx,
    })
}

/// Stop the captures and put the terminal back the way it was.
fn teardown(tui: &mut Tui) {
    for capture in tui.captures.iter_mut() {
        let _ = capture.kill();
    }
    restore(&mut tui.terminal);
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let Some(plan) = resolve_plan(&env::args().collect::<Vec<_>>())? else {
        return Ok(());
    };
    if plan.dry_run {
        print_capture_plan(&plan.interfaces, &plan.elevation, plan.elevate);
        return Ok(());
    }
    let mut tui = setup_tui(&plan)?;
    let mut last_reap = Instant::now();
    let mut last_probe = Instant::now();
    let mut last_transcripts = Instant::now();
    let result = loop {
        while let Ok(p) = tui.packets.try_recv() {
            tui.app.packet(p)
        }
        while let Ok(owner) = tui.owners.try_recv() {
            tui.app.encrypted_owner(owner);
        }
        while let Ok(scan) = tui.codex_owners.try_recv() {
            tui.app.codex_scan(scan);
        }
        if last_transcripts.elapsed() >= TRANSCRIPT_INTERVAL {
            last_transcripts = Instant::now();
            tui.app.follow_transcripts();
        }
        while let Ok(report) = tui.reports.try_recv() {
            // The metrics deltas of a poll join the usage channel, so the
            // stats view folds them when the journal is down. The metrics
            // cannot count requests, so the request count stays 0.
            for delta in &report.metrics {
                let _ = tui.usage_tx.send(addons::usage::Message::Metrics(
                    addons::usage::Sample {
                        hour: addons::usage::now_hour(),
                        model: delta.model.clone(),
                        counts: addons::usage::Counts {
                            requests: 0,
                            prompt: delta.prompt,
                            generated: delta.generated,
                        },
                    },
                ));
            }
            tui.app.llamacpp.merge(report);
        }
        while let Ok(message) = tui.usage.try_recv() {
            tui.app.usage.apply(message);
        }
        tui.app.usage.save(false);
        // Name the backend a probe already proved, so the stats pane shows it
        // while the stream is still running.
        tui.app.apply_backend_verdicts();
        // Close the finished chats that have been idle for the grace window.
        tui.app.auto_clean_finished();
        // Encrypted sessions show only a byte count; clean them once their
        // bytes stop, the way a finished readable chat is auto-cleaned.
        tui.app.auto_clean_encrypted();
        // Feed the token-rate meters before drawing, so the header shows the
        // throughput of the packets that just arrived.
        tui.app.sample_rates(Instant::now());
        if last_probe.elapsed() >= LLAMA_POLL_INTERVAL {
            last_probe = Instant::now();
            let _ = tui.probe_tx.send(tui.app.llamacpp.candidates(&tui.app.chats));
        }
        if last_reap.elapsed() >= REAP_INTERVAL {
            last_reap = Instant::now();
            let (running, detail) = reap(&mut tui.captures, &tui.errors);
            if running == 0 {
                let detail = detail.trim().replace('\n', " · ");
                tui.app.status = if detail.is_empty() {
                    "capture stopped".into()
                } else {
                    format!("capture stopped: {detail}")
                };
            }
        }
        while let Ok(named) = tui.name_rx.try_recv() {
            tui.app.apply_name_result(named);
        }
        tui.terminal.draw(|f| draw(f, &mut tui.app))?;
        if !event::poll(REDRAW_TICK)? {
            continue;
        }
        if !handle_event(&mut tui.app, event::read()?, &tui.name_tx) {
            break Ok(());
        }
    };
    tui.app.usage.save(true);
    teardown(&mut tui);
    result
}

#[cfg(test)]
#[path = "main_spec.rs"]
mod tests;
