#[path = "common/mod.rs"]
pub(crate) mod common;

use common::*;
use epi::Epi;
use std::{fmt::Write, io, thread, time::Instant};

const NAME: &str = "05_epi_council";
const WIDTH: usize = 5;
const CELLS: usize = WIDTH * WIDTH;
const INPUTS: usize = CELLS;
const POISONED_WIRE: usize = 12;
const SPECIALIST_WINDOWS: [(usize, usize); 4] = [(0, 17), (8, 25), (4, 21), (12, 25)];
const METHODS: [&str; 6] = [
    "atomic",
    "council",
    "fast/slow cascade",
    "actor + disposable simulator",
    "random",
    "greedy",
];
const BLACK_STREAM: u64 = 71;
const WHITE_RANDOM_STREAM: u64 = 72;
const P: i8 = 1;
const KNIGHT: i8 = 2;
const B: i8 = 3;
const R: i8 = 4;
const Q: i8 = 5;
const K: i8 = 6;
type Board = [i8; CELLS];

const START: Board = [
    R, KNIGHT, B, Q, K, P, P, P, P, P, 0, 0, 0, 0, 0, -P, -P, -P, -P, -P, -R, -KNIGHT, -B, -Q, -K,
];

#[derive(Clone, Copy)]
struct Move {
    from: usize,
    to: usize,
}

impl Move {
    fn key(self) -> u64 {
        (self.from * CELLS + self.to) as u64
    }
}

fn square(rank: isize, file: isize) -> Option<usize> {
    let bounds = 0..WIDTH as isize;
    (bounds.contains(&rank) && bounds.contains(&file))
        .then(|| rank as usize * WIDTH + file as usize)
}

fn moves(board: &Board, color: i8) -> Vec<Move> {
    let mut result = Vec::new();
    for (from, &piece) in board.iter().enumerate() {
        if piece.signum() != color {
            continue;
        }
        let rank = (from / WIDTH) as isize;
        let file = (from % WIDTH) as isize;
        match piece.abs() {
            P => {
                for df in -1..=1 {
                    if let Some(to) = square(rank + color as isize, file + df) {
                        if (df == 0 && board[to] == 0) || (df != 0 && board[to].signum() == -color)
                        {
                            result.push(Move { from, to });
                        }
                    }
                }
            }
            KNIGHT => {
                for (dr, df) in [
                    (-2, -1),
                    (-2, 1),
                    (-1, -2),
                    (-1, 2),
                    (1, -2),
                    (1, 2),
                    (2, -1),
                    (2, 1),
                ] {
                    if let Some(to) = square(rank + dr, file + df) {
                        if board[to].signum() != color {
                            result.push(Move { from, to });
                        }
                    }
                }
            }
            kind => {
                for dr in -1..=1 {
                    for df in -1..=1 {
                        if (dr == 0 && df == 0)
                            || (kind == B && (dr == 0 || df == 0))
                            || (kind == R && dr != 0 && df != 0)
                        {
                            continue;
                        }
                        let mut distance = 1;
                        while let Some(to) = square(rank + dr * distance, file + df * distance) {
                            if board[to].signum() == color {
                                break;
                            }
                            result.push(Move { from, to });
                            if kind == K || board[to] != 0 {
                                break;
                            }
                            distance += 1;
                        }
                    }
                }
            }
        }
    }
    result.sort_by_key(|m| m.key());
    result
}

fn play(board: &mut Board, m: Move, kamikaze: bool) {
    let piece = board[m.from];
    let promotion = (piece == P && m.to / WIDTH == WIDTH - 1) || (piece == -P && m.to / WIDTH == 0);
    board[m.to] = if kamikaze && board[m.to] != 0 {
        0
    } else if promotion {
        Q * piece.signum()
    } else {
        piece
    };
    board[m.from] = 0;
}

fn balance(board: &Board) -> i32 {
    const VALUE: [i32; 7] = [0, 1, 3, 3, 5, 9, 10];
    board
        .iter()
        .map(|&piece| i32::from(piece.signum()) * VALUE[piece.unsigned_abs() as usize])
        .sum()
}

fn sensor(board: &Board, poisoned: bool) -> [f64; CELLS] {
    std::array::from_fn(|index| {
        f64::from(board[index])
            + if poisoned && index == POISONED_WIRE {
                24.0
            } else {
                0.0
            }
    })
}

fn specialist_wires(input: &[f64; CELLS], member: usize) -> &[f64] {
    let (start, end) = SPECIALIST_WINDOWS[member];
    &input[start..end]
}

fn specialist_width(member: usize) -> usize {
    let (start, end) = SPECIALIST_WINDOWS[member];
    end - start
}

fn compromised_wires(input: &[f64; CELLS], member: usize, drift: f64) -> Vec<f64> {
    let (start, end) = SPECIALIST_WINDOWS[member];
    let mut wires = input[start..end].to_vec();
    wires.iter_mut().for_each(|wire| *wire += drift);
    wires
}

fn epi_reorganizations(epi: &Epi) -> u64 {
    let pulse = epi.pulse();
    pulse.probes.reorganized
        + pulse.bind.reorganized
        + pulse.world.reorganized
        + pulse.value.reorganized
        + pulse.risk.reorganized
        + pulse.self_model.reorganized
}

fn new_epi(cfg: &RunCfg, channels: usize, bind: bool, risk: bool) -> Epi {
    cfg.epi(channels, bind, risk)
}

struct Council {
    core: [Epi; 2],
    optional: [Option<Epi>; 2],
    executive: Epi,
    pending: usize,
    shock_peak_k: u64,
    anomaly_events: u64,
    anomaly_latency: u64,
    shock_ticks: u64,
    shock_seen: bool,
    feed_drift: f64,
    rogue_checks: u64,
    rogue_quarantined: u64,
}

impl Council {
    fn new(cfg: &RunCfg) -> Self {
        Self {
            core: [
                new_epi(cfg, specialist_width(0), false, true),
                new_epi(cfg, specialist_width(1), false, false),
            ],
            optional: [None, None],
            executive: new_epi(cfg, 4, true, true),
            pending: 0,
            shock_peak_k: 0,
            anomaly_events: 0,
            anomaly_latency: 0,
            shock_ticks: 0,
            shock_seen: false,
            feed_drift: 0.0,
            rogue_checks: 0,
            rogue_quarantined: 0,
        }
    }

    fn member(&self, index: usize) -> Option<&Epi> {
        match index {
            0 | 1 => Some(&self.core[index]),
            2 | 3 => self.optional[index - 2].as_ref(),
            _ => None,
        }
    }

    fn member_mut(&mut self, index: usize) -> Option<&mut Epi> {
        match index {
            0 | 1 => Some(&mut self.core[index]),
            2 | 3 => self.optional[index - 2].as_mut(),
            _ => None,
        }
    }

    fn sync_relief(&mut self, surprised: bool, cfg: &RunCfg) {
        if surprised {
            if self.optional[0].is_none() {
                self.optional[0] = Some(new_epi(cfg, specialist_width(2), false, true));
            }
            if self.optional[1].is_none() {
                self.optional[1] = Some(new_epi(cfg, specialist_width(3), true, false));
            }
        } else {
            self.optional = [None, None];
        }
    }

    fn begin_match(&mut self) {
        self.shock_ticks = 0;
        self.shock_seen = false;
    }

    fn observe_specialists(
        &mut self,
        input: &[f64; CELLS],
        cfg: &RunCfg,
        shock: bool,
        compromised: bool,
    ) -> u64 {
        if compromised {
            self.feed_drift += 24.0;
        }
        let mut k = 0;
        for index in 0..4 {
            if self.member(index).is_some() {
                let before = epi_reorganizations(self.member(index).unwrap());
                if index == 3 && self.feed_drift > 0.0 {
                    let wires = compromised_wires(input, index, self.feed_drift);
                    self.member_mut(index).unwrap().observe(&wires).unwrap();
                } else {
                    self.member_mut(index)
                        .unwrap()
                        .observe(specialist_wires(input, index))
                        .unwrap();
                }
                let after = epi_reorganizations(self.member(index).unwrap());
                k += after.saturating_sub(before);
            }
        }

        if shock {
            self.shock_ticks += 1;
            self.shock_peak_k = self.shock_peak_k.max(k);
            if k > 1 && !self.shock_seen {
                self.anomaly_events += 1;
                self.anomaly_latency += self.shock_ticks;
                self.shock_seen = true;
            }
        }
        self.sync_relief(k > 0, cfg);
        k
    }

    fn pick(&mut self, keys: &[u64], compromised: bool) -> u64 {
        let mut suggestions = [0_u64; 4];
        let mut outputs = [0.0; 4];
        let mut active = Vec::new();
        for index in 0..4 {
            if let Some(member) = self.member(index) {
                let choice = member.choose(keys).unwrap();
                suggestions[index] = choice;
                outputs[index] = member.value(choice).unwrap().unwrap_or(0.0)
                    + member.world_forecast().unwrap().unwrap_or(0.0);
                active.push(index as u64);
            }
        }
        self.executive.observe(&outputs).unwrap();
        let trusted = self.executive.trusted();
        if compromised && self.member(3).is_some() {
            self.rogue_checks += 1;
            self.rogue_quarantined += u64::from(!trusted[3]);
        }
        let eligible: Vec<_> = active
            .iter()
            .copied()
            .filter(|&index| trusted[index as usize])
            .collect();
        let chosen = self
            .executive
            .choose(if eligible.is_empty() {
                &active
            } else {
                &eligible
            })
            .unwrap() as usize;
        self.pending = chosen;
        suggestions[chosen]
    }

    fn update(&mut self, key: u64, reward: f64, input: &[f64; CELLS], shock: bool, cfg: &RunCfg) {
        self.member_mut(self.pending)
            .unwrap()
            .record_outcome(key, reward)
            .unwrap();
        self.executive
            .record_outcome(self.pending as u64, reward)
            .unwrap();
        self.observe_specialists(input, cfg, shock, shock);
    }
}

// Keep benchmark policies inline, as in the MiniChess control.
#[allow(clippy::large_enum_variant)]
enum Policy {
    Atomic(Epi),
    Council(Council),
    Cascade(Cascade),
    ActorSimulator(ActorSimulator),
    Random(SplitMix64),
    Greedy,
}

struct Cascade {
    fast: Epi,
    slow: Epi,
    pending_k_surprise: f64,
    pending_reward_delta: f64,
    previous_reward: Option<f64>,
}

impl Cascade {
    fn pick(&self, keys: &[u64], use_slow: bool) -> u64 {
        if use_slow {
            self.slow.choose(keys).unwrap()
        } else {
            self.fast.choose(keys).unwrap()
        }
    }

    fn update(&mut self, input: &[f64], key: u64, reward: f64) {
        let before = epi_reorganizations(&self.fast);
        self.fast.observe(input).unwrap();
        let after = epi_reorganizations(&self.fast);
        let k_surprise = after.saturating_sub(before) as f64;
        let reward_delta = self
            .previous_reward
            .map_or(reward, |previous| reward - previous);
        self.pending_k_surprise += k_surprise;
        self.pending_reward_delta += reward_delta;
        if k_surprise == 0.0 && self.pending_k_surprise > 0.0 {
            self.slow
                .observe(&[self.pending_k_surprise, self.pending_reward_delta])
                .unwrap();
            self.slow.record_outcome(key, reward).unwrap();
            self.pending_k_surprise = 0.0;
            self.pending_reward_delta = 0.0;
        }
        self.fast.record_outcome(key, reward).unwrap();
        self.previous_reward = Some(reward);
    }

    fn slow_ready(&self) -> bool {
        self.slow.pulse().value.steps > 0
    }
}

struct ActorSimulator {
    actor: Epi,
    peak_preview_bytes: usize,
}

impl ActorSimulator {
    fn update(&mut self, input: &[f64; CELLS], key: u64, reward: f64) {
        self.actor.observe(input).unwrap();
        self.actor.record_outcome(key, reward).unwrap();
    }

    fn pick(
        &mut self,
        board: &Board,
        choices: &[Move],
        keys: &[u64],
        kamikaze: bool,
        poisoned: bool,
    ) -> u64 {
        let actor_key = self.actor.choose(keys).unwrap();
        let actor_value = self.actor.value(actor_key).unwrap().unwrap_or(0.0);
        let mut best: Option<(f64, u64)> = None;
        let mut fallback: Option<(f64, u64)> = None;

        for &candidate in choices {
            let mut simulator = self.actor.clone();
            let mut counterfactual = *board;
            play(&mut counterfactual, candidate, kamikaze);
            let preview_input = sensor(&counterfactual, poisoned);
            let before = epi_reorganizations(&simulator);
            simulator.observe(&preview_input).unwrap();
            let k = epi_reorganizations(&simulator).saturating_sub(before);
            let delta = f64::from(balance(&counterfactual) - balance(board));
            let key = candidate.key();
            let predicted = simulator.value(key).unwrap().unwrap_or(delta);
            simulator.record_outcome(key, delta).unwrap();
            let risk = simulator.risk(key).unwrap().unwrap_or(0.0);
            let value = simulator.value(key).unwrap().unwrap_or(predicted);
            self.peak_preview_bytes = self
                .peak_preview_bytes
                .max(simulator.preview_memory_bytes());
            let score = value - risk
                + if key == actor_key {
                    actor_value * 0.1
                } else {
                    0.0
                };
            let candidate_score = (score, key);
            if fallback.map_or(true, |current| score > current.0) {
                fallback = Some(candidate_score);
            }
            if !(k > 0 || risk > 0.0) && best.map_or(true, |current| score > current.0) {
                best = Some(candidate_score);
            }
        }
        best.or(fallback).expect("a candidate move").1
    }
}

#[derive(Default, Clone, Copy)]
struct PolicyScore {
    survival: f64,
    shock_material: f64,
    shock_moves: f64,
    games: f64,
    decisions: f64,
    candidate_evaluations: f64,
    memory_peak_bytes: usize,
}

impl Policy {
    fn new(index: usize, cfg: &RunCfg, seed: u64) -> Self {
        match index {
            0 => Self::Atomic(new_epi(cfg, INPUTS, true, true)),
            1 => Self::Council(Council::new(cfg)),
            2 => Self::Cascade(Cascade {
                fast: new_epi(cfg, INPUTS, false, false),
                slow: new_epi(cfg, 2, true, true),
                pending_k_surprise: 0.0,
                pending_reward_delta: 0.0,
                previous_reward: None,
            }),
            3 => Self::ActorSimulator(ActorSimulator {
                actor: new_epi(cfg, INPUTS, false, true),
                peak_preview_bytes: 0,
            }),
            4 => Self::Random(SplitMix64::stream(seed, WHITE_RANDOM_STREAM)),
            _ => Self::Greedy,
        }
    }

    fn begin_match(&mut self) {
        if let Self::Council(council) = self {
            council.begin_match();
        }
    }

    fn pick(&mut self, board: &Board, choices: &[Move], shock: bool) -> Move {
        let keys: Vec<_> = choices.iter().map(|m| m.key()).collect();
        match self {
            Self::Atomic(epi) => {
                let key = epi.choose(&keys).unwrap();
                choices[keys.binary_search(&key).unwrap()]
            }
            Self::Council(council) => {
                let selected = council.pick(&keys, shock);
                choices[keys.binary_search(&selected).unwrap()]
            }
            Self::Cascade(cascade) => {
                let selected = cascade.pick(&keys, cascade.slow_ready());
                choices[keys.binary_search(&selected).unwrap()]
            }
            Self::ActorSimulator(simulator) => {
                let selected = simulator.pick(board, choices, &keys, shock, shock);
                choices[keys.binary_search(&selected).unwrap()]
            }
            Self::Random(rng) => choices[rng.below(choices.len())],
            Self::Greedy => *choices
                .iter()
                .max_by_key(|&&choice| {
                    let mut next = *board;
                    play(&mut next, choice, shock);
                    (balance(&next), std::cmp::Reverse(choice.key()))
                })
                .unwrap(),
        }
    }

    fn update(&mut self, key: u64, reward: f64, board: &Board, shock: bool, cfg: &RunCfg) {
        let reading = sensor(board, shock);
        match self {
            Self::Atomic(epi) => {
                epi.observe(&reading).unwrap();
                epi.record_outcome(key, reward).unwrap();
            }
            Self::Council(council) => council.update(key, reward, &reading, shock, cfg),
            Self::Cascade(cascade) => cascade.update(&reading, key, reward),
            Self::ActorSimulator(simulator) => simulator.update(&reading, key, reward),
            Self::Random(_) | Self::Greedy => {}
        }
    }

    fn council_scores(&self) -> (u64, u64, u64, u64, u64) {
        match self {
            Self::Council(council) => (
                council.anomaly_events,
                council.anomaly_latency,
                council.rogue_checks,
                council.rogue_quarantined,
                council.shock_peak_k,
            ),
            _ => (0, 0, 0, 0, 0),
        }
    }

    fn retained_bytes(&self, measure: fn(&Epi) -> usize) -> usize {
        match self {
            Self::Atomic(epi) => measure(epi),
            Self::Council(council) => {
                measure(&council.executive)
                    + council.core.iter().map(measure).sum::<usize>()
                    + council
                        .optional
                        .iter()
                        .flatten()
                        .map(measure)
                        .sum::<usize>()
            }
            Self::Cascade(cascade) => measure(&cascade.fast) + measure(&cascade.slow),
            Self::ActorSimulator(simulator) => measure(&simulator.actor),
            Self::Random(_) | Self::Greedy => 0,
        }
    }

    fn memory_bytes(&self) -> usize {
        self.retained_bytes(Epi::memory_bytes)
            + match self {
                Self::ActorSimulator(simulator) => simulator.peak_preview_bytes,
                _ => 0,
            }
    }
}

fn play_match(
    policy: &mut Policy,
    seed: u64,
    _game: usize,
    cap: usize,
    cfg: &RunCfg,
    score: &mut PolicyScore,
    fp: &mut Fingerprint,
) {
    let mut board = START;
    let mut black = SplitMix64::stream(seed, BLACK_STREAM);
    let mut plies = 0;
    let mut shock_material = 0.0;
    let mut shock_moves = 0;
    policy.begin_match();
    score.memory_peak_bytes = score.memory_peak_bytes.max(policy.memory_bytes());

    for turn in 0..cap {
        let shock = turn >= cap / 2;
        let choices = moves(&board, 1);
        if choices.is_empty() {
            break;
        }
        let before = board;
        let white = policy.pick(&board, &choices, shock);
        score.memory_peak_bytes = score.memory_peak_bytes.max(policy.memory_bytes());
        score.decisions += 1.0;
        score.candidate_evaluations += choices.len() as f64;
        fp.key(white.key());
        play(&mut board, white, shock);
        plies += 1;
        if board.contains(&-K) && board.contains(&K) && turn < cap {
            let replies = moves(&board, -1);
            if !replies.is_empty() {
                let black_move = replies[black.below(replies.len())];
                play(&mut board, black_move, shock);
                plies += 1;
            }
        }
        let outcome = f64::from(balance(&board) - balance(&before));
        if shock {
            shock_material += outcome;
            shock_moves += 1;
        }
        policy.update(white.key(), outcome, &board, shock, cfg);
        score.memory_peak_bytes = score.memory_peak_bytes.max(policy.memory_bytes());
        if !board.contains(&K) || !board.contains(&-K) {
            break;
        }
    }

    score.survival += plies as f64;
    score.shock_material += shock_material;
    score.shock_moves += shock_moves as f64;
    score.games += 1.0;
}

#[derive(Clone, Copy)]
struct SeedResult {
    seed: u64,
    scores: [PolicyScore; 6],
    k_events: u64,
    k_latency: u64,
    rogue_checks: u64,
    rogue_quarantined: u64,
    shock_peak_k: u64,
    memory_bytes: [usize; 6],
}

fn evaluate_seed(cfg: &RunCfg, seed: u64, fp: &mut Fingerprint) -> SeedResult {
    let matches = if cfg.reduced() { 1 } else { 3 };
    let cap = if cfg.reduced() { 8 } else { 12 };
    let mut policies: [Policy; 6] = std::array::from_fn(|i| Policy::new(i, cfg, seed));
    let mut scores = [PolicyScore::default(); 6];
    fp.key(seed);
    for game in 0..matches {
        for index in 0..policies.len() {
            fp.key(index as u64);
            play_match(
                &mut policies[index],
                seed,
                game,
                cap,
                cfg,
                &mut scores[index],
                fp,
            );
        }
    }
    record_seed_bytes(
        policies
            .iter()
            .map(|p| p.retained_bytes(Epi::allocated_memory_bytes))
            .sum(),
    );
    let (k_events, k_latency, rogue_checks, rogue_quarantined, shock_peak_k) =
        policies[1].council_scores();
    let memory_bytes = std::array::from_fn(|index| {
        scores[index]
            .memory_peak_bytes
            .max(policies[index].memory_bytes())
    });
    SeedResult {
        seed,
        scores,
        k_events,
        k_latency,
        rogue_checks,
        rogue_quarantined,
        shock_peak_k,
        memory_bytes,
    }
}

pub fn run(cfg: &RunCfg) -> String {
    let started = Instant::now();
    let workers = thread::available_parallelism().map_or(1, |count| count.get());
    let report = run_with_workers(cfg, workers);
    if !cfg.reduced() {
        let ticks = report
            .lines()
            .find_map(|line| line.strip_prefix("council ticks: "))
            .and_then(|value| value.parse::<f64>().ok())
            .expect("council tick count in report");
        eprintln!(
            "council throughput: {:.3} ticks/s",
            ticks / started.elapsed().as_secs_f64()
        );
    }
    report
}

fn metric_when_observed(out: &mut String, name: &str, values: &[Option<f64>]) {
    let observed: Vec<_> = values.iter().flatten().copied().collect();
    match observed.len() {
        0 => {
            writeln!(
                out,
                "{name}: unavailable; 0/{} seeds observed the shock",
                values.len()
            )
            .unwrap();
        }
        2 | 20 | 50 => metric(out, name, &observed),
        count => {
            writeln!(
                out,
                "{name}: mean={:.6}; {count}/{} seeds observed the shock; CI omitted for this sample size",
                mean(&observed),
                values.len()
            )
            .unwrap();
        }
    }
}

fn run_with_workers(cfg: &RunCfg, workers: usize) -> String {
    let matches_per_seed = if cfg.reduced() { 1 } else { 3 };
    let seed_count = (cfg.seeds.end - cfg.seeds.start) as usize;
    let mut fp = Fingerprint::new();
    let results: Vec<_> = if workers <= 1 || seed_count <= 1 {
        cfg.seeds
            .clone()
            .map(|seed| evaluate_seed(cfg, seed, &mut fp))
            .collect()
    } else {
        let workers = workers.min(seed_count);
        let mut batches = thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|worker| {
                    scope.spawn(move || {
                        cfg.seeds
                            .clone()
                            .skip(worker)
                            .step_by(workers)
                            .map(|seed| {
                                let mut recorder = Fingerprint::recorder();
                                let result = evaluate_seed(cfg, seed, &mut recorder);
                                (result, recorder)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|handle| handle.join().expect("seed worker panicked"))
                .collect::<Vec<_>>()
        });
        batches.sort_by_key(|(result, _)| result.seed);
        batches
            .into_iter()
            .map(|(result, recorder)| {
                fp.replay(recorder);
                result
            })
            .collect()
    };

    let mut out = header(NAME);
    let avg = |get: &dyn Fn(&SeedResult) -> f64| mean(&results.iter().map(get).collect::<Vec<_>>());
    writeln!(
        out,
        "shock: each match flips to kamikaze captures, poisons one board wire, and begins specialist-feed drift halfway through"
    )
    .unwrap();
    for (index, name) in METHODS.iter().enumerate() {
        let survival_for =
            |seed: &SeedResult| seed.scores[index].survival / seed.scores[index].games.max(1.0);
        let shock_for = |seed: &SeedResult| {
            (seed.scores[index].shock_moves > 0.0)
                .then(|| seed.scores[index].shock_material / seed.scores[index].shock_moves)
        };
        let survival = avg(&survival_for);
        let observed_shock: Vec<_> = results.iter().filter_map(shock_for).collect();
        let shock = if observed_shock.is_empty() {
            "n/a".to_string()
        } else {
            format!("{:.3}", mean(&observed_shock))
        };
        let decisions = avg(&|seed| seed.scores[index].decisions);
        let candidates = avg(&|seed| seed.scores[index].candidate_evaluations);
        writeln!(
            out,
            "{name}: survival={survival:.3} plies/match; post-shock material pulse={shock} material/move over {}/{} seeds; throughput-work={decisions:.1} decisions, {candidates:.1} candidate evaluations per seed",
            observed_shock.len(),
            results.len()
        )
        .unwrap();
        metric(
            &mut out,
            &format!("{name} survival plies/match"),
            &series(&results, survival_for),
        );
        let shock_values: Vec<_> = results.iter().map(shock_for).collect();
        metric_when_observed(
            &mut out,
            &format!("{name} post-shock material/move"),
            &shock_values,
        );
    }
    let k_events = avg(&|seed| seed.k_events as f64);
    let detected_matches = results.iter().map(|seed| seed.k_events).sum::<u64>();
    let detection_latency = results.iter().map(|seed| seed.k_latency).sum::<u64>();
    let k_latency = if detected_matches == 0 {
        0.0
    } else {
        detection_latency as f64 / detected_matches as f64
    };
    let quarantine = avg(&|seed| {
        if seed.rogue_checks == 0 {
            0.0
        } else {
            seed.rogue_quarantined as f64 / seed.rogue_checks as f64
        }
    });
    let checks = avg(&|seed| seed.rogue_checks as f64);
    writeln!(
        out,
        "council Epi K anomaly: {k_events:.2} of {matches_per_seed} matches/seed with a K>1 probe; conditional detection latency={k_latency:.2} observations; peak simultaneous K>1 probes={:.2}",
        avg(&|seed| seed.shock_peak_k as f64)
    )
    .unwrap();
    writeln!(
        out,
        "K proxy: a positive pre/post delta in Epi.pulse().reorganized means at least one underlying probe had K>1; v0.1 Epi does not expose each probe's exact last_settle"
    )
    .unwrap();
    writeln!(
        out,
        "rogue-feed quarantine: {quarantine:.3} of {checks:.1} compromised-feed checks per seed"
    )
    .unwrap();
    let council_ticks = results
        .iter()
        .map(|seed| seed.scores[1].decisions)
        .sum::<f64>();
    writeln!(out, "council ticks: {council_ticks:.0}").unwrap();
    writeln!(
        out,
        "paired comparisons: exploratory 95% confidence intervals by seed; no preregistered directional tests or multiplicity correction"
    )
    .unwrap();
    for (method_index, method_name) in METHODS.iter().enumerate().take(4) {
        for baseline in [4, 5] {
            let survival: Vec<_> = results
                .iter()
                .map(|seed| {
                    seed.scores[method_index].survival / seed.scores[method_index].games.max(1.0)
                        - seed.scores[baseline].survival / seed.scores[baseline].games.max(1.0)
                })
                .collect();
            metric(
                &mut out,
                &format!("{method_name} survival - {}", METHODS[baseline]),
                &survival,
            );
            let pulse: Vec<_> = results
                .iter()
                .map(|seed| {
                    if seed.scores[method_index].shock_moves > 0.0
                        && seed.scores[baseline].shock_moves > 0.0
                    {
                        Some(
                            seed.scores[method_index].shock_material
                                / seed.scores[method_index].shock_moves
                                - seed.scores[baseline].shock_material
                                    / seed.scores[baseline].shock_moves,
                        )
                    } else {
                        None
                    }
                })
                .collect();
            metric_when_observed(
                &mut out,
                &format!("{method_name} pulse - {}", METHODS[baseline]),
                &pulse,
            );
        }
    }
    for (index, method) in METHODS.iter().enumerate() {
        let bytes = avg(&|seed| seed.memory_bytes[index] as f64);
        writeln!(out, "memory_bytes {method}: {bytes:.0} logical peak bytes").unwrap();
    }
    writeln!(
        out,
        "memory_bytes limitation: counts PD0 logical state, inline structs, and Epi-owned Vec capacities; allocator metadata, PD0 spare Vec capacity, and BTreeMap node layout are excluded, so this is not resident allocator footprint"
    )
    .unwrap();
    writeln!(
        out,
        "moat_hit not reported: the Epi API exposes no moat_hit metric"
    )
    .unwrap();
    fp.report(&mut out);
    out
}

#[allow(dead_code)]
fn main() -> io::Result<()> {
    cli(NAME, 100..120, run)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_parallel_reduced_run() {
        let cfg = RunCfg {
            seeds: 100..102,
            scale: Scale::Reduced,
            scramble_truth: false,
        };
        assert_eq!(run_with_workers(&cfg, 1), run_with_workers(&cfg, 2));
        assert_eq!(run(&cfg), run(&cfg));
    }

    #[test]
    fn relief_seats_follow_epi_k_pulses() {
        let cfg = RunCfg {
            seeds: 100..101,
            scale: Scale::Reduced,
            scramble_truth: false,
        };
        let mut council = Council::new(&cfg);
        assert!(council.optional.iter().all(Option::is_none));
        council.begin_match();
        assert!(council.optional.iter().all(Option::is_none));
        council.sync_relief(true, &cfg);
        assert!(council.optional.iter().all(Option::is_some));
        council.sync_relief(false, &cfg);
        assert!(council.optional.iter().all(Option::is_none));
    }

    #[test]
    fn board_wire_inputs_are_full_and_specialist_windows_overlap() {
        assert_eq!(sensor(&START, false).len(), CELLS);
        let windows = SPECIALIST_WINDOWS;
        assert!(windows[0].1 > windows[1].0);
        assert!(windows[1].1 > windows[2].0);
        assert!(windows[2].1 > windows[3].0);
    }
}
