//! Clew as a standalone AEI engine: the search of `clew-search` with the
//! network run in Rust from an ONNX export (`python -m clew.export`).
//!
//!     clew [--net NET.onnx] [--backend NAME] [--threads N] [--visits N]
//!          [--setup-visits N] [--max-visits N]
//!     clew bench [--net NET.onnx] [--backend NAME] [--threads N] [--batches 1,8,32]
//!     clew eval [--net NET.onnx] [--backend NAME] N
//!
//! Without `--net` it loads `clew.onnx` next to the executable (and a
//! relative `--net` that isn't in the working directory is looked for
//! there too), and
//! `id version` names the net: Clew's version, the net's label in
//! brackets (the export's `--label`, `clew_label`; else the checkpoint it
//! came from, `clew_net`; else the file's stem) and the first 8 hex
//! digits of its sha256 (`0.1.0 [r025 9.1e17] 1f2e3d4c`). The `net` option
//! (this engine only, not Python's) changes the net: a label among the nets
//! beside the one loaded, or a path; `id version` is then sent again, before
//! the next `readyok`. The other AEI
//! options and time handling are those of Python's `clew.aei`: `visits`
//! (playouts a turn, or a decision with `whole_turn` 0, at most: the time
//! control still stops it sooner; 0, the default here, searches by time
//! alone), `max_visits`, `setup_visits`, `batch`, `turns_slope` (the turns-left utility's size,
//! 0 for off), `c_puct` (the exploration constant, 1.1) and KataGo's
//! dynamic cPUCT (`c_puct_log`, growth with the log of a
//! node's playouts, on the scale of `c_puct_base`, 500; `stdev_scale`,
//! how far to scale by the spread of a node's playouts against
//! `stdev_prior`, 0.13, mixed in as `stdev_prior_weight` playouts, 2; by
//! default the first is off, at 0, and the second on, at 0.85), `setup_temp` (sample setups from the search's visits at
//! this temperature, from a seed that differs each run; 0.3 by default, 0
//! plays the most visited), `move_temp` (sample each step of a move
//! from the search's visits at this temperature, or from the priors when
//! a step's search visited nothing, never a step proven lost; 0, the
//! default, plays the most visited), `whole_turn` (1, the default, searches a
//! move's whole turn from one root and plays the most visited path; 0 a
//! decision at a time), `whole_setup` (1, the default, the same for a
//! setup, with `setup_visits` in all, 16384 by default here; 0 that many a
//! placement), `setup_minimum` (the least move time a setup gets, in
//! seconds, raising AEI's standard `tcsetup`, which controllers send:
//! the larger of the two counts; 0 by default, so `tcsetup` decides), and
//! the standard time controls. A setup also stops at its move's time, so a
//! slow machine plays a shallower setup instead of losing on time.
//! `early_stop` (0, the default, is off) stops a timed move's search once
//! its turn couldn't change in that share of the playouts its time
//! allows (1 only when it can't change at all), and `time_factor` (1 by
//! default) multiplies a move's planned time, to spend what that saves;
//! the turn's limits still hold. `reserve_share` (0.05 by default) is the
//! share of the reserve a move plans to spend (before `time_factor`).
//! `reserve_floor` (seconds, 0 by default) is reserve a move plans to
//! keep, for lag the engine can't see (a server's slow sends); with no
//! move time it does nothing. `decided_share` (off by default, -1) is
//! the share a move plans instead once the game looks decided: when the
//! engine's last search for this side (its previous turn) ended at a value
//! of at least `decided_value` (0.9 by default) either way. Setups keep
//! all of these at their defaults. Only the defaults of `visits` and `setup_visits`
//! differ from Python's (1600 and 65536 there).
//!
//! A pace plays a game as if at a faster time control than its own:
//! `pace_move`, `pace_reserve`, `pace_percent` (100 by default),
//! `pace_max` and `pace_turntime`, in seconds, as AEI's `tcmove`,
//! `tcreserve`, `tcpercent`, `tcmax` and `tcturntime` (0 for none). With
//! `pace_move` or `pace_reserve` above 0, each side keeps a reserve of its
//! own under the pace, from `pace_reserve` at `newgame` or `setposition`,
//! changed after each of its turns by arimaa.com's rules from the turn's
//! time (`moveused` at `go` and the search's own), and a turn takes the
//! shorter of its plans under the pace and under the game's time control.
//! The game's own `tcmax` is then left alone: a game's reserve may grow
//! past its cap, since the pace spends less than it banks. Setups keep
//! their `tcsetup` and `setup_minimum` under the pace, as at that time
//! control.
//!
//! With `visits` 0 and no time control, `go` analyses (this engine only,
//! not Python's): it searches the position until `stop` (or `max_visits`
//! playouts, or a proven result), sends `info` lines with the score, the
//! playouts as `nodes`, `time`, the playouts' average depth in steps as
//! `depth` and the deepest as `seldepth` (as Lc0 reports them), and the PV
//! (later turns after `g`/`s`) twice a second, and answers `stop` with
//! the PV's first turn. `stop` during play moves now. With `runner_up` on
//! (off by default) each report also gives the turn closest to taking
//! the best one's place: `info runnerup` (the turn, cut short where the
//! search went no further), `info runnerup_lead` (how many root playouts
//! the best turn leads it by: the visits gap at the step where the two
//! turns part, over that step's share of the root's visits, so the gap
//! itself when they part at the first step), `info runnerup_visits` (its
//! visits and the best turn's at that step) and `info runnerup_winrate`
//! (the mover's chance through it, once searched). Of the turn's steps,
//! the one with the smallest lead gives the runner-up. With `keep_tree`
//! on (off by default) the search tree is kept, unpruned, across
//! `newgame` and `setposition`, so analysing a position again continues
//! its search, and a later position of the same game starts with what
//! earlier searches found there (nodes are keyed by the repetition
//! history, so only what holds for both is shared): `max_visits` then
//! counts the root's playouts, old and new, and `info nodes` only the
//! new ones. For analysing a game position by position. `max_memory`
//! (MB, 0 for no limit, the default) caps the tree: past it the search
//! prunes the least-visited nodes to 70% of the cap, keeping each pruned
//! subtree's value and visits at its top node (expanded again, with one
//! more evaluation, if a playout reaches it), and the searched roots
//! whole. Without a cap, memory only grows (100–400 bytes a playout).
//!
//! `go ponder` searches the opponent's turn until the next command (its
//! `makemove`, a `stop`, anything but `isready`), with no `bestmove`, so
//! the next turn's search starts with what it found. Controllers that
//! never send it lose nothing.
//!
//! Scores: `info winrate` is the mover's chance of winning, (value + 1) / 2,
//! and `info score` the same chance in centi-rabbits, 300 ln(p / (1 − p))
//! (Howdah's eval bar's scale, where a rabbit up is about 58%), with p kept
//! within 0.1% and 99.9%. A proven result also sends `info proven win N`
//! (N the mover's turns to it counting this one) or `info proven loss N`
//! (N the opponent's turns to it). Commands are read
//! on their own thread, so `isready` is answered during a search; others
//! wait for it to end.
//!
//! `bench` times the network alone on random inputs at each batch size.
//! `eval` reads N positions of float32 input planes (little endian) from
//! stdin and writes their logits and then their values to stdout, for
//! comparing backends with PyTorch.

mod net;

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::time::Instant;

use clew_core::NUM_ACTIONS;
use clew_search::player::{Analysis, Control, Player};

use net::Net;

/// A turn's playouts when searching by time, at most (memory, not time:
/// ~0.5 KB a playout, so ~4 GB).
const MAX_VISITS: u32 = 8_000_000;
/// Seconds between an analysis's reports, and before its first.
const REPORT_EVERY: f64 = 0.5;
const FIRST_REPORT: f64 = 0.1;

const TIME_OPTIONS: &[&str] = &[
    "tcmove",
    "tcreserve",
    "tcpercent",
    "tcmax",
    "tctotal",
    "tcturns",
    "tcturntime",
    "tcsetup",
    "greserve",
    "sreserve",
    "gused",
    "sused",
    "lastmoveused",
    "moveused",
];

struct Args {
    command: String,
    net: Option<PathBuf>,
    backend: String,
    threads: usize,
    visits: u32,
    setup_visits: u32,
    max_visits: u32,
    batches: Vec<usize>,
    count: usize,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        command: "aei".into(),
        net: None,
        backend: net::BACKENDS.first().copied().unwrap_or("").into(),
        threads: 0,
        visits: 0,
        setup_visits: 16384,
        max_visits: MAX_VISITS,
        batches: vec![1, 8, 32, 128],
        count: 0,
    };
    let mut it = std::env::args().skip(1);
    let mut first = true;
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().ok_or(format!("{name} needs a value"));
        let num = |s: String, name: &str| s.parse::<u64>().map_err(|_| format!("{name}: not a number: {s}"));
        match arg.as_str() {
            "bench" | "eval" | "aei" if first => a.command = arg,
            "--net" => a.net = Some(value("--net")?.into()),
            "--backend" => a.backend = value("--backend")?,
            "--threads" => a.threads = num(value("--threads")?, "--threads")? as usize,
            "--visits" => a.visits = num(value("--visits")?, "--visits")? as u32,
            "--setup-visits" => a.setup_visits = num(value("--setup-visits")?, "--setup-visits")? as u32,
            "--max-visits" => a.max_visits = num(value("--max-visits")?, "--max-visits")? as u32,
            "--batches" => {
                a.batches = value("--batches")?
                    .split(',')
                    .map(|s| s.parse().map_err(|_| format!("--batches: not a number: {s}")))
                    .collect::<Result<_, _>>()?
            }
            "-h" | "--help" => {
                println!(
                    "usage: clew [aei|bench|eval N] [--net NET.onnx] [--backend {}] [--threads N]\n\
                     \x20      [--visits N] [--setup-visits N] [--max-visits N] [--batches 1,8,32]",
                    net::BACKENDS.join("|")
                );
                std::process::exit(0);
            }
            s if a.command == "eval" && a.count == 0 && !s.starts_with('-') => {
                a.count = num(arg, "eval")? as usize
            }
            _ => return Err(format!("unknown argument {arg}")),
        }
        first = false;
    }
    Ok(a)
}

fn net_path(a: &Args) -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    Ok(find_net(a.net.as_deref(), &exe))
}

/// `--net` as given, or beside the executable when a relative path isn't in
/// the working directory: the release's manifests name `nets/...`, which is
/// found whichever directory a controller starts the engine in. Without
/// `--net`, `clew.onnx` beside the executable.
fn find_net(net: Option<&Path>, exe: &Path) -> PathBuf {
    let Some(net) = net else { return exe.with_file_name("clew.onnx") };
    let beside = exe.with_file_name("").join(net);
    if !net.exists() && beside.exists() { beside } else { net.to_path_buf() }
}

/// The net the `net` option's `value` names: the one in `dir` with that
/// label (`net_label`), or else a path as `--net` takes it.
fn choose_net(value: &str, dir: &Path, exe: &Path) -> Result<PathBuf, String> {
    let mut labels = Vec::new();
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|entries| entries.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    files.retain(|p| p.extension().is_some_and(|e| e == "onnx"));
    files.sort();
    for path in files {
        let Ok(bytes) = std::fs::read(&path) else { continue };
        let label = net_label(&path, &bytes);
        if label.eq_ignore_ascii_case(value) {
            return Ok(path);
        }
        labels.push(label);
    }
    let path = find_net(Some(Path::new(value)), exe);
    if path.is_file() {
        return std::path::absolute(&path).map_err(|e| e.to_string());
    }
    Err(format!("no net {value:?} (in {}: {})", dir.display(), labels.join(", ")))
}

fn load(a: &Args) -> Result<(Box<dyn Net>, PathBuf), String> {
    let path = net_path(a)?;
    Ok((load_net(&path, &a.backend, a.threads)?, path))
}

fn load_net(path: &Path, backend: &str, threads: usize) -> Result<Box<dyn Net>, String> {
    net::load(path, backend, threads).map_err(|e| format!("{}: {e}", path.display()))
}

/// `id version`: Clew's version, the net's label in brackets and the
/// first 8 hex digits of its sha256 (as in docs/NETS.md's Files table), so
/// analyses and results from different nets are told apart, even nets
/// whose files share a name: `0.1.0 [r025 9.1e17] 1f2e3d4c`.
fn engine_version(path: &Path, bytes: &[u8]) -> String {
    let label = net_label(path, bytes);
    let digest = hmac_sha256::Hash::hash(bytes);
    let short: String = digest[..4].iter().map(|b| format!("{b:02x}")).collect();
    format!("{VERSION} [{label}] {short}")
}

/// Clew's version: the release's date in the published builds
/// (`2026.12.22`; release.yml sets `CLEW_VERSION`), else the crate's.
const VERSION: &str = match option_env!("CLEW_VERSION") {
    Some(v) => v,
    None => env!("CARGO_PKG_VERSION"),
};

/// What a net is called: the export's `clew_label`, else the checkpoint it
/// came from (`clew_net`, without `.pt`), else the file's stem; one line,
/// without brackets.
fn net_label(path: &Path, bytes: &[u8]) -> String {
    let meta = onnx_metadata(bytes);
    let get = |key: &str| meta.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone());
    let label = get("clew_label")
        .or_else(|| get("clew_net").map(|n| n.strip_suffix(".pt").map(str::to_string).unwrap_or(n)))
        .filter(|l| !l.trim().is_empty())
        .unwrap_or_else(|| path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default());
    label.split_whitespace().collect::<Vec<_>>().join(" ").replace(['[', ']'], "")
}

/// An ONNX file's metadata (`ModelProto.metadata_props`, field 14: entries
/// of `key` 1 and `value` 2), read from its protobuf without a backend;
/// empty for anything it can't read.
fn onnx_metadata(bytes: &[u8]) -> Vec<(String, String)> {
    /// The fields of one message: number and, for length-delimited ones,
    /// the bytes (others are skipped); `None` if it doesn't parse.
    fn fields(mut b: &[u8]) -> Option<Vec<(u64, &[u8])>> {
        fn varint(b: &mut &[u8]) -> Option<u64> {
            let mut v = 0u64;
            for shift in (0..64).step_by(7) {
                let (&byte, rest) = b.split_first()?;
                *b = rest;
                v |= u64::from(byte & 0x7f) << shift;
                if byte & 0x80 == 0 {
                    return Some(v);
                }
            }
            None
        }
        let mut out = Vec::new();
        while !b.is_empty() {
            let tag = varint(&mut b)?;
            let skip = match tag & 7 {
                0 => {
                    varint(&mut b)?;
                    0
                }
                1 => 8,
                5 => 4,
                2 => {
                    let n = usize::try_from(varint(&mut b)?).ok()?;
                    let body = b.get(..n)?;
                    out.push((tag >> 3, body));
                    n
                }
                _ => return None,
            };
            b = b.get(skip..)?;
        }
        Some(out)
    }
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    let Some(model) = fields(bytes) else { return Vec::new() };
    model
        .into_iter()
        .filter(|(n, _)| *n == 14)
        .filter_map(|(_, entry)| {
            let f = fields(entry)?;
            let get = |n| f.iter().find(|(m, _)| *m == n).map(|(_, b)| text(b));
            Some((get(1)?, get(2).unwrap_or_default()))
        })
        .collect()
}

fn say(line: &str) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

struct Aei {
    net: Box<dyn Net>,
    /// The loaded net's file, as an absolute path.
    net_path: PathBuf,
    /// How nets are loaded (`--backend`, `--threads`).
    backend: String,
    threads: usize,
    /// `id version`: Clew's version and the net's (`engine_version`).
    version: String,
    player: Player,
    visits: u32,
    setup_visits: u32,
    max_visits: u32,
    batch: u32,
    /// The least move time a setup gets, in seconds (`setup_minimum`),
    /// if more than `tcsetup`.
    setup_minimum: f64,
    /// What a move's planned time is multiplied by (`time_factor`, 1 by
    /// default), to spend what `early_stop` saves.
    time_factor: f64,
    /// The share of the reserve a move plans to spend (`reserve_share`,
    /// 0.05 by default).
    reserve_share: f64,
    /// Seconds of reserve a move plans to keep (`reserve_floor`, 0 by
    /// default), for a server's lag.
    reserve_floor: f64,
    /// The share of the reserve a move plans once the game looks decided
    /// (`decided_share`; below 0, the default, is off).
    decided_share: f64,
    /// How far from even the last search's value must be for that
    /// (`decided_value`, 0.9 by default).
    decided_value: f64,
    /// The value each side's last search by `go` ended at, for that side,
    /// gold's then silver's (none since `newgame` or `setposition`).
    last_value: [Option<f32>; 2],
    tc: HashMap<String, f64>,
    /// The pace, if any (`pace_*`).
    pace: Pace,
    /// Each side's reserve under the pace, gold's then silver's (the
    /// pace's own reserve until a turn changes it).
    pace_left: [Option<f64>; 2],
    input: Input,
}

/// A time control to play at instead of the game's (`pace_*`), in
/// seconds; on when it has move time or reserve.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pace {
    move_time: f64,
    reserve: f64,
    percent: f64,
    max: f64,
    turntime: f64,
}

impl Default for Pace {
    fn default() -> Self {
        Pace { move_time: 0.0, reserve: 0.0, percent: 100.0, max: 0.0, turntime: 0.0 }
    }
}

impl Pace {
    fn on(&self) -> bool {
        self.move_time > 0.0 || self.reserve > 0.0
    }
}

/// Command lines, read on their own thread.
struct Input {
    lines: Receiver<String>,
    /// Lines that came during a search, for after it.
    queued: VecDeque<String>,
    /// `quit` came during a search, or input ended.
    quit: bool,
}

impl Input {
    /// The next command, or None at the end.
    fn next(&mut self) -> Option<String> {
        match self.queued.pop_front() {
            Some(line) => Some(line),
            None if self.quit => None,
            None => self.lines.recv().ok(),
        }
    }

    /// Reads what came in during a ponder: true when it should stop,
    /// which any command but `isready` does. A `stop` ends it with no
    /// reply (a ponder has no move to give); other commands are kept for
    /// after it.
    fn poll_ponder(&mut self) -> bool {
        loop {
            match self.lines.try_recv() {
                Ok(line) => match line.split_whitespace().next() {
                    Some("isready") => say("readyok"),
                    None => {}
                    Some("stop") => return true,
                    Some("quit") => {
                        self.quit = true;
                        return true;
                    }
                    _ => {
                        self.queued.push_back(line);
                        return true;
                    }
                },
                Err(TryRecvError::Empty) => return false,
                Err(TryRecvError::Disconnected) => {
                    self.quit = true;
                    return true;
                }
            }
        }
    }

    /// Reads what came in during a search: true when it should stop.
    fn poll(&mut self) -> bool {
        let mut stop = false;
        loop {
            match self.lines.try_recv() {
                Ok(line) => match line.split_whitespace().next() {
                    Some("stop") => stop = true,
                    Some("isready") => say("readyok"),
                    Some("quit") => {
                        self.quit = true;
                        stop = true;
                    }
                    _ => self.queued.push_back(line),
                },
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.quit = true;
                    stop = true;
                    break;
                }
            }
        }
        stop
    }
}

impl Aei {
    /// Time for this turn from the time control, or 0 for none. A time
    /// control with no time a move (reserve only, such as 0s/40s) still
    /// gets its share of the reserve. A setup's move time is at least
    /// `tcsetup` (or `setup_minimum`, if more), which a turn time limit
    /// doesn't cut short, as in arimaa.com's rules and AEI's.
    fn turn_seconds(&self) -> f64 {
        let in_setup = self.player.in_setup();
        let setup = if in_setup { setup_minimum(&self.tc, self.setup_minimum) } else { 0.0 };
        // Setups don't stop early, so they have nothing to spend more on.
        let (factor, share, floor) = if in_setup {
            (1.0, RESERVE_SHARE, 0.0)
        } else {
            // This side's own last search says how decided its move is (an
            // engine can be asked to play both sides).
            let value = self.last_value[side_index(self.player.side_to_move())];
            let share = planned_share(self.reserve_share, self.decided_share, self.decided_value, value);
            (self.time_factor, share, self.reserve_floor)
        };
        let side = self.player.side_to_move();
        if !self.pace.on() {
            return turn_seconds(&self.tc, side, setup, factor, share, floor);
        }
        let left = self.pace_left[side_index(side)].unwrap_or(self.pace.reserve);
        paced_seconds(&self.tc, &self.pace, left, side, setup, factor, share, floor)
    }

    /// After a turn of `secs` seconds' search: the side's reserve under
    /// the pace, with the time the turn had used before `go`.
    fn pace_turn(&mut self, side: &str, in_setup: bool, secs: f64) {
        if !self.pace.on() {
            return;
        }
        let i = side_index(side);
        let left = self.pace_left[i].unwrap_or(self.pace.reserve);
        let used = self.tc.get("moveused").copied().unwrap_or(0.0) + secs;
        let setup = if in_setup { setup_minimum(&self.tc, self.setup_minimum) } else { 0.0 };
        let after = pace_after(left, used, &self.pace, in_setup, setup);
        self.pace_left[i] = Some(after);
        say(&format!("log pace: {used:.1} s used, reserve {after:.1} s"));
    }

    fn go(&mut self) -> Result<(), String> {
        let seconds = self.turn_seconds();
        if self.visits == 0 && seconds <= 0.0 {
            return self.analyse();
        }
        let visits = if self.visits == 0 { self.max_visits } else { self.visits };
        let side = self.player.side_to_move();
        let in_setup = self.player.in_setup();
        let t0 = Instant::now();
        let input = &mut self.input;
        let mut stopped = false;
        let r = self.player.search_turn_until(
            &mut *self.net,
            visits,
            seconds,
            self.setup_visits,
            self.batch,
            &mut || {
                stopped = stopped || input.poll();
                stopped
            },
        )?;
        let secs = t0.elapsed().as_secs_f64();
        self.pace_turn(side, in_setup, secs);
        self.last_value[side_index(side)] = Some(r.value);
        say_value(r.value);
        say(&format!(
            "log playouts {} (root had {}), value {:+.3}, {:.0} evals/s",
            r.playouts,
            r.reused,
            r.value,
            r.evals as f64 / secs.max(1e-9)
        ));
        say(&format!("bestmove {}", r.notation));
        Ok(())
    }

    /// `go ponder`: searches the opponent's turn until the next command
    /// (usually the opponent's `makemove`, or `stop`), sending no
    /// `bestmove`, as Sharp does. What it found stays in the search graph
    /// for the next turn. Nothing to do in a setup.
    fn ponder(&mut self) -> Result<(), String> {
        let t0 = Instant::now();
        let input = &mut self.input;
        let (playouts, evals) =
            self.player.ponder(&mut *self.net, self.max_visits, self.batch, &mut || input.poll_ponder())?;
        if playouts > 0 {
            let secs = t0.elapsed().as_secs_f64();
            say(&format!(
                "log pondered {playouts} playouts in {secs:.1} s, {:.0} evals/s",
                evals as f64 / secs.max(1e-9)
            ));
        }
        Ok(())
    }

    /// `go` with no time control and `visits` 0: search until `stop`.
    fn analyse(&mut self) -> Result<(), String> {
        let t0 = Instant::now();
        let side = self.player.side_to_move();
        let input = &mut self.input;
        let mut next_report = FIRST_REPORT;
        let mut stopped = false;
        let r = self.player.analyse(
            &mut *self.net,
            self.max_visits,
            self.setup_visits,
            self.batch,
            &mut || {
                stopped = stopped || input.poll();
                if stopped {
                    return Control::Stop;
                }
                let t = t0.elapsed().as_secs_f64();
                if t >= next_report {
                    next_report = t + REPORT_EVERY;
                    return Control::Report;
                }
                Control::Continue
            },
            &mut |a| report(a, side),
        )?;
        let secs = t0.elapsed().as_secs_f64();
        let (bytes, shrinks, cutoff) = self.player.tree_memory();
        say(&format!(
            "log playouts {}, value {:+.3}, {:.0} evals/s, tree {} MB{}",
            r.playouts,
            r.value,
            r.evals as f64 / secs.max(1e-9),
            bytes >> 20,
            if shrinks > 0 {
                format!(", pruned {shrinks} times (last below {cutoff} visits)")
            } else {
                String::new()
            }
        ));
        say(&format!("bestmove {}", r.notation));
        Ok(())
    }

    fn say_net(&self) {
        let file = self.net_path.file_name().unwrap_or_default().to_string_lossy();
        say(&format!("log net {file} on {}", self.net.backend()));
    }

    /// Plays with the net at `path` from here on; on an error the net
    /// stays as it was. The game goes on; the search tree, the old net's,
    /// is dropped.
    fn set_net(&mut self, path: PathBuf) -> Result<(), String> {
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let net = load_net(&path, &self.backend, self.threads)?;
        let (single, features) = net::input_mode(net.in_planes())?;
        self.player.set_single(single);
        self.player.set_features(features);
        self.version = engine_version(&path, &bytes);
        self.net = net;
        self.net_path = path;
        self.last_value = [None; 2];
        Ok(())
    }

    /// Runs one command line, split into `cmd` and `args`.
    fn command(&mut self, line: &str, cmd: &str, args: &[&str]) -> Result<bool, String> {
        match cmd {
            "aei" => {
                say("protocol-version 1");
                say("id name Clew");
                say("id author Brian Haskin Jr.");
                say(&format!("id version {}", self.version));
                self.say_net();
                say("aeiok");
            }
            "isready" => say("readyok"),
            "newgame" => {
                self.player.new_game();
                self.last_value = [None; 2];
                self.pace_left = [None; 2];
            }
            "setposition" => {
                let side = args.first().ok_or("setposition needs a side")?;
                // The board as sent: its spaces are empty squares.
                let board = line.find('[').map_or("", |i| line[i..].trim_end());
                self.player.set_position(side, board)?;
                self.last_value = [None; 2];
                self.pace_left = [None; 2];
            }
            "setoption" => {
                let name = args.get(1).copied().unwrap_or("");
                let value = args.get(3).copied().unwrap_or("");
                let int = || value.parse::<u32>().map_err(|_| format!("{name}: not a number: {value}"));
                match name {
                    "net" => {
                        // A label may have spaces.
                        let value = args.get(3..).unwrap_or_default().join(" ");
                        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
                        let dir = self.net_path.parent().unwrap_or(Path::new("")).to_path_buf();
                        let path = choose_net(&value, &dir, &exe)?;
                        if path != self.net_path {
                            self.set_net(path)?;
                            // Another engine now, in effect: say so before
                            // the next `readyok` (AEI's "id").
                            say(&format!("id version {}", self.version));
                            self.say_net();
                        }
                    }
                    "visits" => self.visits = int()?,
                    "max_visits" => self.max_visits = int()?,
                    "setup_visits" => self.setup_visits = int()?,
                    "batch" => self.batch = int()?,
                    "setup_minimum" => {
                        self.setup_minimum =
                            value.parse().map_err(|_| format!("{name}: not a number: {value}"))?;
                    }
                    "setup_temp" => {
                        self.player.setup_temp =
                            value.parse().map_err(|_| format!("{name}: not a number: {value}"))?;
                    }
                    "move_temp" => {
                        self.player.move_temp =
                            value.parse().map_err(|_| format!("{name}: not a number: {value}"))?;
                    }
                    "whole_turn" => self.player.whole_turn = boolean(name, value)?,
                    "early_stop" => {
                        self.player.early_stop =
                            value.parse().map_err(|_| format!("{name}: not a number: {value}"))?;
                    }
                    "time_factor" => {
                        self.time_factor =
                            value.parse().map_err(|_| format!("{name}: not a number: {value}"))?;
                    }
                    "reserve_share" => {
                        self.reserve_share =
                            value.parse().map_err(|_| format!("{name}: not a number: {value}"))?;
                    }
                    "reserve_floor" => {
                        self.reserve_floor =
                            value.parse().map_err(|_| format!("{name}: not a number: {value}"))?;
                    }
                    "decided_share" => {
                        self.decided_share =
                            value.parse().map_err(|_| format!("{name}: not a number: {value}"))?;
                    }
                    "decided_value" => {
                        self.decided_value =
                            value.parse().map_err(|_| format!("{name}: not a number: {value}"))?;
                    }
                    "pace_move" | "pace_reserve" | "pace_percent" | "pace_max" | "pace_turntime" => {
                        let v: f64 = if value.is_empty() {
                            0.0
                        } else {
                            value.parse().map_err(|_| format!("{name}: not a number: {value}"))?
                        };
                        match name {
                            "pace_move" => self.pace.move_time = v,
                            "pace_reserve" => self.pace.reserve = v,
                            "pace_percent" => self.pace.percent = v,
                            "pace_max" => self.pace.max = v,
                            _ => self.pace.turntime = v,
                        }
                        self.pace_left = [None; 2];
                    }
                    "whole_setup" => self.player.whole_setup = boolean(name, value)?,
                    "runner_up" => self.player.runner_up = boolean(name, value)?,
                    "keep_tree" => self.player.keep_tree = boolean(name, value)?,
                    "max_memory" => {
                        let mb: usize =
                            value.parse().map_err(|_| format!("{name}: not a number: {value}"))?;
                        self.player.cfg.max_memory = mb << 20;
                    }
                    "c_puct" | "c_puct_log" | "c_puct_base" | "stdev_scale" | "stdev_prior"
                    | "stdev_prior_weight" => {
                        let v: f32 = value.parse().map_err(|_| format!("{name}: not a number: {value}"))?;
                        let positive = matches!(name, "c_puct_base" | "stdev_prior");
                        if !v.is_finite() || v < 0.0 || (positive && v == 0.0) {
                            return Err(format!("{name}: out of range: {value}"));
                        }
                        let cfg = &mut self.player.cfg;
                        match name {
                            "c_puct" => cfg.c_puct = v,
                            "c_puct_log" => cfg.c_puct_log = v,
                            "c_puct_base" => cfg.c_puct_base = v,
                            "stdev_scale" => cfg.stdev_scale = v,
                            "stdev_prior" => cfg.stdev_prior = v,
                            _ => cfg.stdev_prior_weight = v,
                        }
                    }
                    "turns_slope" => {
                        self.player.cfg.turns_slope =
                            value.parse().map_err(|_| format!("{name}: not a number: {value}"))?;
                    }
                    n if TIME_OPTIONS.contains(&n) => {
                        let v = if value.is_empty() {
                            0.0
                        } else {
                            value.parse().map_err(|_| format!("{n}: {value}"))?
                        };
                        self.tc.insert(n.to_string(), v);
                    }
                    _ => {}
                }
            }
            "makemove" => self.player.make_move(&args.join(" "))?,
            "go" => {
                if args.first() == Some(&"ponder") {
                    self.ponder()?;
                } else {
                    self.go()?;
                }
            }
            "stop" => {}
            "quit" => return Ok(false),
            _ => say(&format!("log Warning: unknown command {cmd}")),
        }
        Ok(true)
    }
}

/// The least move time a setup gets: AEI's `tcsetup` from `tc`, or the
/// `setup_minimum` option if that's more (0 for either is none).
fn setup_minimum(tc: &HashMap<String, f64>, option: f64) -> f64 {
    tc.get("tcsetup").copied().unwrap_or(0.0).max(option)
}

/// The share of the reserve a move plans to spend, unless
/// `reserve_share` says otherwise.
const RESERVE_SHARE: f64 = 0.05;

/// How far from even (either way) the last search's value must be for
/// `decided_share` to apply, unless `decided_value` says otherwise.
const DECIDED_VALUE: f64 = 0.9;

/// 0 for gold (`g`), 1 for silver.
fn side_index(side: &str) -> usize {
    usize::from(side != "g")
}

/// The share of the reserve a move plans: `decided` (when 0 or more) once
/// `value`, this side's last search's, is at least `threshold` from
/// even either way, and `share` otherwise (or with no search yet).
fn planned_share(share: f64, decided: f64, threshold: f64, value: Option<f32>) -> f64 {
    match value {
        Some(v) if decided >= 0.0 && v.abs() >= threshold as f32 => decided,
        _ => share,
    }
}

/// A turn's time from the time-control options `tc`, for `side` (`g` or
/// `s`), with `setup_minimum` the least move time this turn gets (0
/// unless it's a setup), or 0 with no time control.
///
/// The plan is 85% of the move time and `share` of the reserve (5%,
/// `RESERVE_SHARE`, by default), times `factor`. Less of the
/// move time is held back as `tcpercent` falls, since only that share of
/// what's left is banked: at 0 the plan is all of it. Out of a setup,
/// when what's left would overflow `tcmax`, the turn uses at least enough
/// that it doesn't. With `floor` above 0 and move time, a move plans to
/// leave at least `floor` seconds of reserve (once the reserve is under
/// it, a move plans no more than its move time). The turn never goes past
/// the most it can take (move time and reserve, and the turn limit), less
/// a margin for lag.
fn turn_seconds(
    tc: &HashMap<String, f64>,
    side: &str,
    setup_minimum: f64,
    factor: f64,
    share: f64,
    floor: f64,
) -> f64 {
    let get = |k: &str| tc.get(k).copied();
    let move_time = get("tcmove").unwrap_or(0.0);
    let reserve = get(if side == "g" { "greserve" } else { "sreserve" }).or(get("tcreserve")).unwrap_or(0.0);
    if move_time <= 0.0 && reserve <= 0.0 {
        return 0.0;
    }
    let banked = (get("tcpercent").unwrap_or(100.0) / 100.0).clamp(0.0, 1.0);
    let mv = move_time.max(setup_minimum);
    let used = get("moveused").unwrap_or(0.0);
    let mut budget = (mv * (1.0 - 0.15 * banked) + reserve * share) * factor - used;
    let turntime = get("tcturntime").unwrap_or(0.0);
    if turntime > 0.0 {
        budget = budget.min(turntime.max(setup_minimum) * 0.85);
    }
    budget -= 0.3;
    // Out of a setup, with move time, keep `floor` seconds of the reserve
    // back for lag the engine can't see: plan no more of the reserve than
    // what's above it.
    if setup_minimum <= 0.0 && move_time > 0.0 && floor > 0.0 {
        budget = budget.min(move_time + (reserve - floor).max(0.0) - used);
    }
    // Unused setup time is never banked, so only a move can overflow.
    let reserve_max = get("tcmax").unwrap_or(0.0);
    if setup_minimum <= 0.0 && reserve_max > 0.0 && banked > 0.0 {
        budget = budget.max(move_time - (reserve_max - reserve) / banked - used);
    }
    let mut limit = mv + reserve;
    if turntime > 0.0 {
        limit = limit.min(turntime.max(setup_minimum));
    }
    let lag = 0.3 + (0.1 * mv).min(2.7);
    budget.min(limit - used - lag).max(0.1)
}

/// The time-control options for a turn under `pace`: `tc`'s setup
/// minimum and time used this turn, with the pace's time control and
/// `left` as `side`'s reserve.
fn paced_tc(tc: &HashMap<String, f64>, pace: &Pace, side: &str, left: f64) -> HashMap<String, f64> {
    let mut out: HashMap<String, f64> =
        ["tcsetup", "moveused"].iter().filter_map(|&k| tc.get(k).map(|&v| (k.to_string(), v))).collect();
    out.insert("tcmove".into(), pace.move_time);
    out.insert("tcpercent".into(), pace.percent);
    out.insert("tcmax".into(), pace.max);
    out.insert("tcturntime".into(), pace.turntime);
    out.insert(if side == "g" { "greserve" } else { "sreserve" }.into(), left);
    out
}

/// A turn's time under `pace`, with `left` as `side`'s reserve under it:
/// the shorter of its plans under the pace and under the game's time
/// control `tc` (the pace's alone with none), the rest as `turn_seconds`.
/// The game's `tcmax` doesn't push a paced turn to spend.
#[allow(clippy::too_many_arguments)]
fn paced_seconds(
    tc: &HashMap<String, f64>,
    pace: &Pace,
    left: f64,
    side: &str,
    setup_minimum: f64,
    factor: f64,
    share: f64,
    floor: f64,
) -> f64 {
    let mut game = tc.clone();
    game.remove("tcmax");
    let real = turn_seconds(&game, side, setup_minimum, factor, share, floor);
    let paced = turn_seconds(&paced_tc(tc, pace, side, left), side, setup_minimum, factor, share, floor);
    if real > 0.0 { real.min(paced) } else { paced }
}

/// A side's reserve under `pace` after a turn of `used` seconds, from
/// `left`, by arimaa.com's rules: `pace_percent` of the move time left
/// over is banked, up to `pace_max`, and time past it comes out of the
/// reserve (never below 0: the pace has no loss on time). A setup's move
/// time is at least `setup_minimum`, and what it leaves isn't banked.
fn pace_after(left: f64, used: f64, pace: &Pace, in_setup: bool, setup_minimum: f64) -> f64 {
    let mv = pace.move_time.max(setup_minimum);
    let mut reserve = if used > mv {
        left - (used - mv)
    } else if in_setup {
        left
    } else {
        left + (mv - used) * (pace.percent / 100.0).clamp(0.0, 1.0)
    };
    reserve = reserve.max(0.0);
    if pace.max > 0.0 {
        reserve = reserve.min(pace.max.max(left));
    }
    reserve
}

/// An analysis's `info` lines. Turns after the first start with their
/// side, as AEI's PVs do.
fn report(a: &Analysis, side: &str) {
    say_value(a.value);
    // Each side's turn counts one in `turns`. A win's count is the
    // mover's own turns, this one first, every other one; a loss's is the
    // opponent's, every other one after this.
    let turns = a.turns.round().max(1.0) as u32;
    match a.proven {
        Some(true) => say(&format!("info proven win {}", turns.div_ceil(2))),
        Some(false) => say(&format!("info proven loss {}", (turns / 2).max(1))),
        None => {}
    }
    say(&format!("info depth {}", a.depth));
    say(&format!("info seldepth {}", a.seldepth));
    say(&format!("info nodes {}", a.playouts));
    say(&format!("info time {:.3}", a.seconds));
    let mut pv = String::new();
    let sides = if side == "g" { ["g", "s"] } else { ["s", "g"] };
    for (i, turn) in a.pv.iter().enumerate() {
        if i > 0 {
            pv.push_str(&format!(" {} ", sides[i % 2]));
        }
        pv.push_str(turn);
    }
    if !pv.is_empty() {
        say(&format!("info pv {pv}"));
    }
    if let Some(r) = &a.runner_up {
        say(&format!("info runnerup {}", r.turn));
        say(&format!("info runnerup_lead {}", r.lead));
        say(&format!("info runnerup_visits {} {}", r.visits, r.best_visits));
        if let Some(v) = r.value {
            say(&format!("info runnerup_winrate {:.3}", win_rate(v)));
        }
    }
}

/// An AEI option's boolean value.
fn boolean(name: &str, value: &str) -> Result<bool, String> {
    match value.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(format!("{name}: not a boolean: {value}")),
    }
}

/// The mover's chance of winning for a value in [-1, 1].
fn win_rate(value: f32) -> f64 {
    ((f64::from(value) + 1.0) / 2.0).clamp(0.0, 1.0)
}

/// A chance of winning in centi-rabbits, on Howdah's eval bar's scale: a
/// logistic, 300 a factor of e in the odds, the chance kept within 0.1%
/// and 99.9% (about ±2072).
fn centi_rabbits(win_rate: f64) -> i64 {
    let p = win_rate.clamp(0.001, 0.999);
    (300.0 * (p / (1.0 - p)).ln()).round() as i64
}

/// A value as `info score` and `info winrate`.
fn say_value(value: f32) {
    let p = win_rate(value);
    say(&format!("info score {}", centi_rabbits(p)));
    say(&format!("info winrate {p:.3}"));
}

fn run_aei(a: &Args) -> Result<(), String> {
    let (net, path) = load(a)?;
    let (single, features) = net::input_mode(net.in_planes())?;
    // The seed only matters to sampled setups and moves (`setup_temp`,
    // `move_temp`).
    let seed =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
            ^ ((std::process::id() as u64) << 32);
    let mut player = Player::new(seed);
    player.set_single(single);
    player.set_features(features);
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let version = engine_version(&path, &bytes);
    let mut aei = Aei {
        net,
        net_path: std::path::absolute(&path).map_err(|e| e.to_string())?,
        backend: a.backend.clone(),
        threads: a.threads,
        version,
        player,
        visits: a.visits,
        setup_visits: a.setup_visits,
        max_visits: a.max_visits,
        batch: 32,
        setup_minimum: 0.0,
        time_factor: 1.0,
        reserve_share: RESERVE_SHARE,
        reserve_floor: 0.0,
        decided_share: -1.0,
        decided_value: DECIDED_VALUE,
        last_value: [None; 2],
        tc: HashMap::new(),
        pace: Pace::default(),
        pace_left: [None; 2],
        input: Input { lines: rx, queued: VecDeque::new(), quit: false },
    };
    while let Some(line) = aei.input.next() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let Some((&cmd, args)) = parts.split_first() else { continue };
        // Report and keep going; the controller decides.
        match aei.command(&line, cmd, args) {
            Ok(true) => {}
            Ok(false) => break,
            Err(e) => say(&format!("log Error: {cmd}: {e}")),
        }
    }
    Ok(())
}

fn run_bench(a: &Args) -> Result<(), String> {
    let (mut net, path) = load(a)?;
    let planes = net.in_planes();
    println!("{} on {} ({} planes)", path.display(), net.backend(), planes);
    // Sparse 0/1 planes, like real inputs.
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut logits = Vec::new();
    let mut values = Vec::new();
    let mut turns = Vec::new();
    for &b in &a.batches {
        let input: Vec<f32> = (0..b * planes * 64)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                if seed.is_multiple_of(10) { 1.0 } else { 0.0 }
            })
            .collect();
        net.evaluate(&input, b, planes, &mut logits, &mut values, &mut turns)?; // warm up
        let t0 = Instant::now();
        let mut n = 0usize;
        let mut calls = 0usize;
        while t0.elapsed().as_secs_f64() < 2.0 || calls < 3 {
            net.evaluate(&input, b, planes, &mut logits, &mut values, &mut turns)?;
            n += b;
            calls += 1;
        }
        let secs = t0.elapsed().as_secs_f64();
        println!(
            "batch {b:5}: {:9.0} positions/s, {:8.3} ms a call",
            n as f64 / secs,
            secs * 1000.0 / calls as f64
        );
    }
    Ok(())
}

fn run_eval(a: &Args) -> Result<(), String> {
    let (mut net, _) = load(a)?;
    let planes = net.in_planes();
    let n = a.count;
    let mut bytes = Vec::new();
    std::io::stdin().read_to_end(&mut bytes).map_err(|e| e.to_string())?;
    if bytes.len() != n * planes * 64 * 4 {
        return Err(format!("expected {} bytes of input, got {}", n * planes * 64 * 4, bytes.len()));
    }
    let input: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    let (mut logits, mut values, mut turns) = (Vec::new(), Vec::new(), Vec::new());
    net.evaluate(&input, n, planes, &mut logits, &mut values, &mut turns)?;
    if logits.len() != n * NUM_ACTIONS || values.len() != n {
        return Err("the network's outputs don't match the batch".into());
    }
    let mut out = std::io::stdout().lock();
    for x in logits.iter().chain(&values) {
        out.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let result = parse_args().and_then(|a| match a.command.as_str() {
        "bench" => run_bench(&a),
        "eval" => run_eval(&a),
        _ => run_aei(&a),
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("clew: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_relative_net_is_found_beside_the_executable() {
        // The crate's directory is the tests' working directory.
        let exe = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join("clew");
        let find = |net: &str| find_net(Some(Path::new(net)), &exe);
        assert_eq!(find("main.rs"), exe.with_file_name("main.rs"));
        assert_eq!(find("Cargo.toml"), PathBuf::from("Cargo.toml"), "the working directory comes first");
        assert_eq!(find("missing.onnx"), PathBuf::from("missing.onnx"), "named as given in the error");
        assert_eq!(find_net(None, &exe), exe.with_file_name("clew.onnx"));
    }

    #[test]
    fn a_net_is_chosen_by_its_label_or_path() {
        let dir = std::env::temp_dir().join(format!("clew-nets-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = |name: &str, meta: &[(&str, &str)]| {
            std::fs::write(dir.join(name), model_with(meta)).unwrap();
            dir.join(name)
        };
        let a = file("a.onnx", &[("clew_label", "r009 1e17")]);
        let b = file("b.onnx", &[("clew_label", "r009 1.05e18")]);
        let c = file("c.onnx", &[]);
        let exe = dir.join("clew");
        let choose = |value: &str| choose_net(value, &dir, &exe);
        assert_eq!(choose("r009 1e17"), Ok(a));
        assert_eq!(choose("R009 1.05E18"), Ok(b.clone()));
        assert_eq!(choose("c"), Ok(c), "without a label, the file's stem");
        assert_eq!(choose("b.onnx"), Ok(b), "a path beside the executable");
        let e = choose("r001").unwrap_err();
        assert!(e.contains("r009 1e17, r009 1.05e18, c"), "says what there is: {e}");
        assert!(choose("").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_version_names_the_net() {
        let v = engine_version(Path::new("nets/net-000894-3.001e+17.onnx"), b"abc");
        // sha256("abc") starts ba7816bf.
        assert_eq!(v, format!("{VERSION} [net-000894-3.001e+17] ba7816bf"));
        let other = engine_version(Path::new("elsewhere/net-000894-3.001e+17.onnx"), b"abd");
        assert_ne!(v, other);
    }

    /// A model with `entries` as its metadata, after a graph field and an
    /// `ir_version`, as an ONNX file has them.
    fn model_with(entries: &[(&str, &str)]) -> Vec<u8> {
        fn field(n: u8, body: &[u8]) -> Vec<u8> {
            let mut out = vec![n << 3 | 2, body.len() as u8];
            out.extend_from_slice(body);
            out
        }
        let mut m = vec![1 << 3, 10]; // ir_version 10
        m.extend(field(7, b"a graph"));
        for (k, v) in entries {
            let mut e = field(1, k.as_bytes());
            e.extend(field(2, v.as_bytes()));
            m.extend(field(14, &e));
        }
        m
    }

    #[test]
    fn the_version_names_the_net_by_its_metadata() {
        let path = Path::new("clew.onnx");
        let net = ("clew_net", "net-002832-9.103e+17.pt");
        let label = ("clew_label", "r025 9.1e17");
        let version = |m: &[u8]| engine_version(path, m).split(' ').skip(1).collect::<Vec<_>>().join(" ");
        let labelled = model_with(&[net, ("clew_flops", "1"), label]);
        assert!(version(&labelled).starts_with("[r025 9.1e17] "));
        assert!(version(&model_with(&[net])).starts_with("[net-002832-9.103e+17] "));
        assert!(version(&model_with(&[])).starts_with("[clew] "));
        assert!(version(b"\xff not protobuf").starts_with("[clew] "));
    }

    #[test]
    fn scores_follow_the_win_rate() {
        assert_eq!((win_rate(0.0), centi_rabbits(0.5)), (0.5, 0));
        assert_eq!(win_rate(-1.0), 0.0);
        // A value of 0.27 is a 63.5% chance, +1.66 rabbits.
        assert_eq!(centi_rabbits(win_rate(0.27)), 166);
        assert_eq!(centi_rabbits(win_rate(-0.27)), -166);
        assert_eq!((centi_rabbits(1.0), centi_rabbits(0.0)), (2072, -2072));
    }

    #[test]
    fn setups_get_at_least_the_setup_minimum() {
        let tc: HashMap<String, f64> = [("tcmove", 2.0), ("greserve", 30.0), ("tcturntime", 10.0)]
            .map(|(k, v)| (k.to_string(), v))
            .into();
        let close = |a: f64, b: f64| (a - b).abs() < 1e-9;
        // A move: 85% of the move time and 5% of the reserve, less 0.3 s.
        assert!(close(turn_seconds(&tc, "g", 0.0, 1.0, RESERVE_SHARE, 0.0), 1.7 + 1.5 - 0.3));
        // A setup with a minute's minimum: the turn limit (10 s) doesn't
        // cut it below the minute, though 85% of that minute caps it.
        assert!(close(turn_seconds(&tc, "g", 60.0, 1.0, RESERVE_SHARE, 0.0), 51.0 - 0.3));
        let untimed_turns: HashMap<String, f64> =
            [("tcmove", 2.0), ("greserve", 30.0)].map(|(k, v)| (k.to_string(), v)).into();
        assert!(close(turn_seconds(&untimed_turns, "g", 60.0, 1.0, RESERVE_SHARE, 0.0), 51.0 + 1.5 - 0.3));
        // A minimum under the move time changes nothing.
        assert!(close(
            turn_seconds(&tc, "g", 1.0, 1.0, RESERVE_SHARE, 0.0),
            turn_seconds(&tc, "g", 0.0, 1.0, RESERVE_SHARE, 0.0)
        ));
        // No time control stays none (analysis), minimum or not.
        assert_eq!(turn_seconds(&HashMap::new(), "g", 60.0, 1.0, RESERVE_SHARE, 0.0), 0.0);
    }

    fn tc(pairs: &[(&str, f64)]) -> HashMap<String, f64> {
        pairs.iter().map(|&(k, v)| (k.to_string(), v)).collect()
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn a_full_reserve_uses_what_would_overflow() {
        // 30 s a move and a 60 s cap. 10 s under it, the plan (85% of the
        // move, 5% of the reserve, less 0.3 s) leaves room to spare.
        let roomy = tc(&[("tcmove", 30.0), ("greserve", 50.0), ("tcmax", 60.0)]);
        assert!(close(turn_seconds(&roomy, "g", 0.0, 1.0, RESERVE_SHARE, 0.0), 25.5 + 2.5 - 0.3));
        // At the cap, all of the move time goes: anything left is lost.
        let full = tc(&[("tcmove", 30.0), ("greserve", 60.0), ("tcmax", 60.0)]);
        assert!(close(turn_seconds(&full, "g", 0.0, 1.0, RESERVE_SHARE, 0.0), 30.0));
        // 1 s under it, all but that second.
        let near = tc(&[("tcmove", 30.0), ("greserve", 59.0), ("tcmax", 60.0)]);
        assert!(close(turn_seconds(&near, "g", 0.0, 1.0, RESERVE_SHARE, 0.0), 29.0));
        // At 50% only half of what's left is banked, so 0.2 s of room
        // allows 0.4 s left.
        let half = tc(&[("tcmove", 30.0), ("greserve", 39.8), ("tcmax", 40.0), ("tcpercent", 50.0)]);
        assert!(close(turn_seconds(&half, "g", 0.0, 1.0, RESERVE_SHARE, 0.0), 29.6));
        // Time already used this turn counts toward it.
        let mut started = full.clone();
        started.insert("moveused".into(), 10.0);
        assert!(close(turn_seconds(&started, "g", 0.0, 1.0, RESERVE_SHARE, 0.0), 20.0));
        // No cap, or a setup (unused setup time isn't banked): no floor.
        let uncapped = tc(&[("tcmove", 30.0), ("greserve", 60.0)]);
        assert!(close(turn_seconds(&uncapped, "g", 0.0, 1.0, RESERVE_SHARE, 0.0), 25.5 + 3.0 - 0.3));
        assert!(close(turn_seconds(&full, "g", 60.0, 1.0, RESERVE_SHARE, 0.0), 51.0 + 3.0 - 0.3));
    }

    #[test]
    fn less_is_held_back_when_less_is_banked() {
        let at = |percent: f64| {
            turn_seconds(
                &tc(&[("tcmove", 20.0), ("greserve", 60.0), ("tcpercent", percent)]),
                "g",
                0.0,
                1.0,
                RESERVE_SHARE,
                0.0,
            )
        };
        assert!(close(at(100.0), 17.0 + 3.0 - 0.3));
        assert!(close(at(50.0), 18.5 + 3.0 - 0.3));
        assert!(close(at(0.0), 20.0 + 3.0 - 0.3));
    }

    #[test]
    fn the_time_factor_scales_the_plan_within_the_limits() {
        let usual = tc(&[("tcmove", 20.0), ("greserve", 60.0)]);
        assert!(close(turn_seconds(&usual, "g", 0.0, 2.0, RESERVE_SHARE, 0.0), (17.0 + 3.0) * 2.0 - 0.3));
        // Not past the move time and the reserve, less the lag margin.
        assert!(close(turn_seconds(&usual, "g", 0.0, 5.0, RESERVE_SHARE, 0.0), 80.0 - 2.3));
        // Nor past the turn limit's 85%.
        let limited = tc(&[("tcmove", 20.0), ("greserve", 60.0), ("tcturntime", 30.0)]);
        assert!(close(turn_seconds(&limited, "g", 0.0, 2.0, RESERVE_SHARE, 0.0), 25.5 - 0.3));
    }

    #[test]
    fn the_reserve_share_sets_how_fast_the_reserve_is_spent() {
        let usual = tc(&[("tcmove", 2.0), ("greserve", 30.0)]);
        assert!(close(turn_seconds(&usual, "g", 0.0, 1.0, 0.1, 0.0), 1.7 + 3.0 - 0.3));
        assert!(close(turn_seconds(&usual, "g", 0.0, 2.0, 0.1, 0.0), (1.7 + 3.0) * 2.0 - 0.3));
        // None: the move time's plan alone.
        assert!(close(turn_seconds(&usual, "g", 0.0, 1.0, 0.0, 0.0), 1.7 - 0.3));
        // Still within what the turn has.
        assert!(close(turn_seconds(&usual, "g", 0.0, 1.0, 2.0, 0.0), 32.0 - 0.5));
    }

    #[test]
    fn a_decided_game_plans_the_decided_share() {
        // Off by default (below 0): always the usual share.
        assert_eq!(planned_share(0.08, -1.0, 0.9, Some(0.99)), 0.08);
        // On: the decided share at 0.9 or more either way.
        assert_eq!(planned_share(0.08, 0.01, 0.9, Some(0.95)), 0.01);
        assert_eq!(planned_share(0.08, 0.01, 0.9, Some(-0.9)), 0.01);
        assert_eq!(planned_share(0.08, 0.01, 0.9, Some(0.85)), 0.08);
        // No search yet this game.
        assert_eq!(planned_share(0.08, 0.01, 0.9, None), 0.08);
    }

    #[test]
    fn the_reserve_floor_keeps_reserve_for_lag() {
        // 10 s a move, 3 s left: f 1.5 would plan (8.5 + 0.15) x 1.5 - 0.3,
        // but a floor of 5 holds it to the move time.
        let low = tc(&[("tcmove", 10.0), ("greserve", 3.0)]);
        assert!(close(turn_seconds(&low, "g", 0.0, 1.5, RESERVE_SHARE, 5.0), 10.0));
        assert!(close(turn_seconds(&low, "g", 0.0, 1.5, RESERVE_SHARE, 0.0), 13.0 - 1.3));
        // Above it, only what's over the floor can go: 10 + (8 - 5).
        let some = tc(&[("tcmove", 10.0), ("greserve", 8.0)]);
        assert!(close(turn_seconds(&some, "g", 0.0, 1.5, RESERVE_SHARE, 5.0), 13.0));
        // Well above it, the plan as usual: (8.5 + 1) x 1.5 - 0.3.
        let roomy = tc(&[("tcmove", 10.0), ("greserve", 20.0)]);
        assert!(close(turn_seconds(&roomy, "g", 0.0, 1.5, RESERVE_SHARE, 5.0), 9.5 * 1.5 - 0.3));
        // Time used this turn counts.
        let used = tc(&[("tcmove", 10.0), ("greserve", 3.0), ("moveused", 4.0)]);
        assert!(close(turn_seconds(&used, "g", 0.0, 1.5, RESERVE_SHARE, 5.0), 6.0));
        // No move time (reserve only): no floor.
        let bare = tc(&[("tcmove", 0.0), ("greserve", 40.0)]);
        assert!(close(turn_seconds(&bare, "g", 0.0, 1.0, RESERVE_SHARE, 50.0), 2.0 - 0.3));
        // Setups aren't held back.
        let setup = tc(&[("tcmove", 10.0), ("greserve", 3.0)]);
        assert!(close(turn_seconds(&setup, "g", 60.0, 1.0, RESERVE_SHARE, 5.0), 51.0 + 0.15 - 0.3));
    }

    #[test]
    fn a_turn_never_runs_past_what_it_has() {
        // Nothing banked and no reserve: all the move time, less the lag
        // margin (0.3 s + a tenth of the move time, at most 3 s).
        let bare = tc(&[("tcmove", 10.0), ("tcpercent", 0.0)]);
        assert!(close(turn_seconds(&bare, "g", 0.0, 1.0, RESERVE_SHARE, 0.0), 10.0 - 1.3));
        let long = tc(&[("tcmove", 60.0), ("tcpercent", 0.0)]);
        assert!(close(turn_seconds(&long, "g", 0.0, 1.0, RESERVE_SHARE, 0.0), 60.0 - 3.0));
        // The turn limit counts time already used this turn.
        let limited = tc(&[("tcmove", 10.0), ("greserve", 300.0), ("tcturntime", 12.0), ("moveused", 5.0)]);
        assert!(close(turn_seconds(&limited, "g", 0.0, 1.0, RESERVE_SHARE, 0.0), 12.0 - 5.0 - 1.3));
        // At 100% with a reserve, the margin never binds.
        let usual = tc(&[("tcmove", 2.0), ("greserve", 30.0), ("tcturntime", 10.0)]);
        assert!(close(turn_seconds(&usual, "g", 0.0, 1.0, RESERVE_SHARE, 0.0), 1.7 + 1.5 - 0.3));
    }

    fn blitz() -> Pace {
        // 15s/2m30s/100/0/1h/2m30s
        Pace { move_time: 15.0, reserve: 150.0, percent: 100.0, max: 0.0, turntime: 150.0 }
    }

    #[test]
    fn a_pace_plans_at_its_own_time_control() {
        // A slow game (2m/6m/100/0) at a blitz pace plans as blitz would.
        let game = tc(&[("tcmove", 120.0), ("greserve", 360.0)]);
        let paced = paced_seconds(&game, &blitz(), 150.0, "g", 0.0, 1.0, RESERVE_SHARE, 0.0);
        assert!(close(paced, 12.75 + 7.5 - 0.3));
        let blitz_game = tc(&[("tcmove", 15.0), ("greserve", 150.0), ("tcturntime", 150.0)]);
        assert!(close(paced, turn_seconds(&blitz_game, "g", 0.0, 1.0, RESERVE_SHARE, 0.0)));
        // From its own reserve, not the game's.
        let low = paced_seconds(&game, &blitz(), 20.0, "s", 0.0, 1.0, RESERVE_SHARE, 0.0);
        assert!(close(low, 12.75 + 1.0 - 0.3));
        // The game's limits still hold: a lightning game at a slower pace.
        let lightning = tc(&[("tcmove", 8.0), ("greserve", 8.0), ("tcpercent", 100.0)]);
        let slow = Pace { move_time: 120.0, reserve: 360.0, ..Pace::default() };
        assert!(close(
            paced_seconds(&lightning, &slow, 360.0, "g", 0.0, 1.0, RESERVE_SHARE, 0.0),
            turn_seconds(&lightning, "g", 0.0, 1.0, RESERVE_SHARE, 0.0)
        ));
        // The game's cap doesn't make it spend: at a full 6m reserve with
        // a 6m cap, the plain game would use all 2m.
        let capped = tc(&[("tcmove", 120.0), ("greserve", 360.0), ("tcmax", 360.0)]);
        assert!(close(turn_seconds(&capped, "g", 0.0, 1.0, RESERVE_SHARE, 0.0), 120.0));
        assert!(close(paced_seconds(&capped, &blitz(), 150.0, "g", 0.0, 1.0, RESERVE_SHARE, 0.0), paced));
        // The pace's own cap does (with no reserve share, the plan would
        // be 12.75 - 0.3).
        let tight = Pace { max: 150.0, ..blitz() };
        assert!(close(paced_seconds(&game, &tight, 150.0, "g", 0.0, 1.0, 0.0, 0.0), 15.0));
        // A setup keeps its minute, as a blitz game's would.
        let setup = paced_seconds(&game, &blitz(), 150.0, "g", 60.0, 1.0, RESERVE_SHARE, 0.0);
        assert!(close(setup, 51.0 + 7.5 - 0.3));
        // No game time control (a bare controller): the pace's alone.
        assert!(close(
            paced_seconds(&HashMap::new(), &blitz(), 150.0, "g", 0.0, 1.0, RESERVE_SHARE, 0.0),
            paced
        ));
        // Time used this turn counts against both.
        let started = tc(&[("tcmove", 120.0), ("greserve", 360.0), ("moveused", 5.0)]);
        assert!(close(
            paced_seconds(&started, &blitz(), 150.0, "g", 0.0, 1.0, RESERVE_SHARE, 0.0),
            paced - 5.0
        ));
    }

    #[test]
    fn a_paced_reserve_follows_arimaa_coms_rules() {
        let p = blitz();
        // 5 s of a 15 s move: 10 s banked.
        assert!(close(pace_after(150.0, 5.0, &p, false, 0.0), 160.0));
        // 25 s: 10 s from the reserve, which never goes below 0.
        assert!(close(pace_after(150.0, 25.0, &p, false, 0.0), 140.0));
        assert!(close(pace_after(4.0, 25.0, &p, false, 0.0), 0.0));
        // Half banked at 50%, and no more than the cap.
        let half = Pace { percent: 50.0, max: 155.0, ..p };
        assert!(close(pace_after(150.0, 5.0, &half, false, 0.0), 155.0));
        assert!(close(pace_after(140.0, 5.0, &half, false, 0.0), 145.0));
        // A setup's minute: nothing banked, only time past it spent.
        assert!(close(pace_after(150.0, 30.0, &p, true, 60.0), 150.0));
        assert!(close(pace_after(150.0, 70.0, &p, true, 60.0), 140.0));
        assert!(Pace::default() == Pace { percent: 100.0, ..Pace::default() } && !Pace::default().on());
        assert!(p.on() && Pace { move_time: 0.0, ..p }.on());
    }

    #[test]
    fn tcsetup_sets_the_setup_minimum_and_the_option_raises_it() {
        let mut tc: HashMap<String, f64> = HashMap::new();
        assert_eq!(setup_minimum(&tc, 0.0), 0.0, "neither: the plain move time");
        assert_eq!(setup_minimum(&tc, 60.0), 60.0, "the option alone, for controllers without tcsetup");
        tc.insert("tcsetup".into(), 60.0);
        assert_eq!(setup_minimum(&tc, 0.0), 60.0);
        assert_eq!(setup_minimum(&tc, 30.0), 60.0, "the option doesn't lower it");
        assert_eq!(setup_minimum(&tc, 90.0), 90.0);
        assert!(TIME_OPTIONS.contains(&"tcsetup"));
    }
}
