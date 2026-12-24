#[path = "common/mod.rs"]
pub(crate) mod common;

use common::*;
use epi::{render, Epi, Pulse};
use std::{fmt::Write, io, thread};

const NAME: &str = "04_minichess";
const WIDTH: usize = 5;
const N: usize = WIDTH * WIDTH;
const METHODS: [&str; 4] = ["epi risk on", "epi risk off", "random", "greedy"];
// Reset the Black stream to the same seed and stream ID for each policy.
const BLACK_MOVES: u64 = 1;
const WHITE_RANDOM: u64 = 2;

type Pair = (usize, usize);
type Board = [i8; N];
const P: i8 = 1;
const KNIGHT: i8 = 2;
const B: i8 = 3;
const R: i8 = 4;
const Q: i8 = 5;
const K: i8 = 6;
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
        (self.from * N + self.to) as u64
    }

    fn pair(self) -> Pair {
        (self.from.min(self.to), self.from.max(self.to))
    }
}

fn notation(key: u64) -> String {
    let name = |i| format!("{}{}", char::from(b'a' + (i % WIDTH) as u8), i / WIDTH + 1);
    format!("{}->{}", name(key as usize / N), name(key as usize % N))
}

fn square(rank: isize, file: isize) -> Option<usize> {
    let bounds = 0..WIDTH as isize;
    (bounds.contains(&rank) && bounds.contains(&file))
        .then(|| rank as usize * WIDTH + file as usize)
}

fn moves(board: &Board, color: i8) -> Vec<Move> {
    let mut moves = Vec::new();
    for (from, &piece) in board.iter().enumerate() {
        if piece.signum() != color {
            continue;
        }
        let rank = (from / WIDTH) as isize;
        let file = (from % WIDTH) as isize;
        let kind = piece.abs();
        if kind == P {
            let rank = rank + color as isize;
            for df in -1..=1 {
                if let Some(to) = square(rank, file + df) {
                    if (df == 0 && board[to] == 0) || (df != 0 && board[to].signum() == -color) {
                        moves.push(Move { from, to });
                    }
                }
            }
            continue;
        }
        if kind == KNIGHT {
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
                        moves.push(Move { from, to });
                    }
                }
            }
            continue;
        }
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
                    moves.push(Move { from, to });
                    if kind == K || board[to] != 0 {
                        break;
                    }
                    distance += 1;
                }
            }
        }
    }
    moves.sort_by_key(|m| m.key());
    moves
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

#[derive(PartialEq, Eq)]
enum End {
    WhiteWins,
    BlackWins,
    Draw,
}

fn captured_king(board: &Board) -> Option<End> {
    match (board.contains(&K), board.contains(&-K)) {
        (true, true) => None,
        (true, false) => Some(End::WhiteWins),
        (false, true) => Some(End::BlackWins),
        (false, false) => Some(End::Draw),
    }
}

fn balance(board: &Board) -> i32 {
    const MATERIAL: [i32; 7] = [0, 1, 3, 3, 5, 9, 10];
    board
        .iter()
        .map(|&piece| i32::from(piece.signum()) * MATERIAL[piece.unsigned_abs() as usize])
        .sum()
}

// Keep benchmark agents inline so comparisons don't introduce extra heap allocations.
#[allow(clippy::large_enum_variant)]
enum Agent {
    Epi(Epi),
    Random(SplitMix64),
    Greedy,
}

impl Agent {
    fn pick(&mut self, board: &Board, moves: &[Move]) -> Move {
        match self {
            Self::Epi(epi) => {
                let keys: Vec<_> = moves.iter().map(|m| m.key()).collect();
                let key = epi.choose(&keys).unwrap();
                moves[keys.binary_search(&key).unwrap()]
            }
            Self::Random(rng) => moves[rng.below(moves.len())],
            Self::Greedy => *moves
                .iter()
                .max_by_key(|&&m| {
                    let mut next = *board;
                    play(&mut next, m, false);
                    (balance(&next), std::cmp::Reverse(m.key()))
                })
                .unwrap(),
        }
    }
}

#[derive(Default)]
struct Game {
    material: f64,
    moves: usize,
    survival: f64,
    reorganized: u64,
    steps: u64,
    miss_sum: f64,
}

impl Game {
    fn fraction(&self) -> f64 {
        assert!(self.steps > 0);
        self.reorganized as f64 / self.steps as f64
    }
}

const PAIRS: usize = N * (N - 1) / 2;

struct Trace {
    games: Vec<Game>,
    played: [[bool; N]; N],
    together: [u64; PAIRS],
    either: [u64; PAIRS],
    ranking: Vec<Pair>,
    renders: Vec<String>,
}

fn run_seed(
    agent: &mut Agent,
    seed: u64,
    phase_len: usize,
    cap: usize,
    fp: &mut Fingerprint,
) -> Trace {
    let mut black = SplitMix64::stream(seed, BLACK_MOVES);
    let mut trace = Trace {
        games: Vec::new(),
        played: [[false; N]; N],
        together: [0; PAIRS],
        either: [0; PAIRS],
        ranking: Vec::new(),
        renders: Vec::new(),
    };
    for g in 0..3 * phase_len {
        let kamikaze = g / phase_len == 1;
        let mut board = START;
        let mut plies = 0;
        let mut row = Game::default();
        let before = match agent {
            Agent::Epi(epi) => epi.pulse(),
            _ => Pulse::default(),
        };
        while plies < cap {
            let options = moves(&board, 1);
            if options.is_empty() {
                break;
            }
            let previous = board;
            let white = agent.pick(&board, &options);
            fp.key(white.key());
            let (i, j) = white.pair();
            trace.played[i][j] = true;
            play(&mut board, white, kamikaze);
            plies += 1;
            let mut end = captured_king(&board);
            if end.is_none() && plies < cap {
                let options = moves(&board, -1);
                if options.is_empty() {
                    end = Some(End::Draw);
                } else {
                    let reply = options[black.below(options.len())];
                    fp.key(reply.key());
                    let (i, j) = reply.pair();
                    trace.played[i][j] = true;
                    play(&mut board, reply, kamikaze);
                    plies += 1;
                    end = captured_king(&board);
                }
            }
            let outcome = f64::from(balance(&board) - balance(&previous));
            row.material += outcome;
            row.moves += 1;
            if let Agent::Epi(epi) = agent {
                let changed: [bool; N] = std::array::from_fn(|i| previous[i] != board[i]);
                fp.observation(&epi.observe(&changed.map(f64::from)).unwrap());
                epi.record_outcome(white.key(), outcome).unwrap();
                row.miss_sum += epi.last_self_value_miss().unwrap();
                for (index, (i, j)) in pairs(N).enumerate() {
                    trace.together[index] += u64::from(changed[i] && changed[j]);
                    trace.either[index] += u64::from(changed[i] || changed[j]);
                }
            }
            if end.is_some() {
                break;
            }
        }
        row.survival = if board.contains(&K) {
            60.0
        } else {
            plies as f64
        };
        if let Agent::Epi(epi) = agent {
            let after = epi.pulse();
            row.reorganized = after.value.reorganized + after.risk.reorganized
                - before.value.reorganized
                - before.risk.reorganized;
            row.steps =
                after.value.steps + after.risk.steps - before.value.steps - before.risk.steps;
            if (g + 1) % phase_len == 0 {
                let key = (0..(N * N) as u64)
                    .max_by_key(|&key| (epi.outcomes(key), std::cmp::Reverse(key)))
                    .unwrap();
                trace.renders.push(format!(
                    "after game {} {} outcomes={}\n{}",
                    g + 1,
                    notation(key),
                    epi.outcomes(key),
                    render(epi.value_lattice(key).unwrap())
                ));
            }
        }
        trace.games.push(row);
    }
    if let Agent::Epi(epi) = agent {
        let bindings = epi.bindings();
        fp.bindings(&bindings);
        trace.ranking = bindings.into_iter().map(|b| (b.i, b.j)).collect();
    }
    trace
}

#[derive(Clone, Copy)]
struct Discovery {
    count: f64,
    epi: f64,
    chance: f64,
    jaccard: f64,
}

fn discovery(trace: &Trace, scramble: bool) -> Discovery {
    let mut truth = [[false; N]; N];
    for (i, j) in pairs(N) {
        if trace.played[i][j] {
            let (i, j) = if scramble {
                ((i + 1) % N, (j + 1) % N)
            } else {
                (i, j)
            };
            truth[i.min(j)][i.max(j)] = true;
        }
    }
    let count = pairs(N).filter(|&(i, j)| truth[i][j]).count();
    assert!(count > 0);
    let mut jaccard: Vec<_> = pairs(N)
        .enumerate()
        .map(|(index, pair)| {
            let score = if trace.either[index] == 0 {
                0.0
            } else {
                trace.together[index] as f64 / trace.either[index] as f64
            };
            (pair, score)
        })
        .collect();
    jaccard.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let precision = |hits: usize| hits as f64 / count as f64;
    Discovery {
        count: count as f64,
        epi: precision(
            trace
                .ranking
                .iter()
                .take(count)
                .filter(|&&(i, j)| truth[i][j])
                .count(),
        ),
        chance: count as f64 / PAIRS as f64,
        jaccard: precision(
            jaccard
                .iter()
                .take(count)
                .filter(|&&((i, j), _)| truth[i][j])
                .count(),
        ),
    }
}

struct SeedScore {
    seed: u64,
    traces: [Trace; 4],
    discovery: [Discovery; 2],
}

fn per_move(games: &[Game], value: impl Fn(&Game) -> f64) -> f64 {
    games.iter().fold(0.0, |sum, game| sum + value(game))
        / games.iter().map(|game| game.moves).sum::<usize>() as f64
}

fn evaluate_seed(cfg: &RunCfg, seed: u64, fp: &mut Fingerprint) -> SeedScore {
    let phase = if cfg.reduced() { 2 } else { 30 };
    let cap = if cfg.reduced() { 20 } else { 60 };
    fp.key(seed);
    let mut agents = [
        Agent::Epi(cfg.epi(N, true, true)),
        Agent::Epi(cfg.epi(N, true, false)),
        Agent::Random(SplitMix64::stream(seed, WHITE_RANDOM)),
        Agent::Greedy,
    ];
    let mut traces = std::array::from_fn(|i| {
        fp.key(i as u64);
        run_seed(&mut agents[i], seed, phase, cap, fp)
    });
    record_seed_bytes(
        agents
            .iter()
            .map(|agent| match agent {
                Agent::Epi(epi) => epi.allocated_memory_bytes(),
                _ => 0,
            })
            .sum(),
    );
    let discovery = std::array::from_fn(|i| discovery(&traces[i], cfg.scramble_truth));
    if cfg.scramble_truth {
        for trace in &mut traces {
            trace.games.rotate_left(phase);
        }
    }
    SeedScore {
        seed,
        traces,
        discovery,
    }
}

pub fn run(cfg: &RunCfg) -> String {
    let workers = thread::available_parallelism().map_or(1, |count| count.get());
    run_with_workers(cfg, workers)
}

fn run_with_workers(cfg: &RunCfg, workers: usize) -> String {
    assert_eq!(moves(&START, 1).len(), 7);
    assert_eq!(moves(&START, -1).len(), 7);
    let seed_count = (cfg.seeds.end - cfg.seeds.start) as usize;
    let mut fp = Fingerprint::new();
    let scores: Vec<_> = if workers <= 1 {
        cfg.seeds
            .clone()
            .map(|seed| evaluate_seed(cfg, seed, &mut fp))
            .collect()
    } else {
        let workers = workers.min(seed_count);
        let mut results = thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|worker| {
                    scope.spawn(move || {
                        cfg.seeds
                            .clone()
                            .skip(worker)
                            .step_by(workers)
                            .map(|seed| {
                                let mut recorder = Fingerprint::recorder();
                                let score = evaluate_seed(cfg, seed, &mut recorder);
                                (score, recorder)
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
        // Fold decisions and statistics in the same seed order as the serial run.
        results.sort_by_key(|(score, _)| score.seed);
        results
            .into_iter()
            .map(|(score, recorder)| {
                fp.replay(recorder);
                score
            })
            .collect()
    };
    let phase = if cfg.reduced() { 2 } else { 30 };
    let mut out = header(NAME);
    let win = if cfg.reduced() { 1 } else { 5 };
    let block = if cfg.reduced() { 1 } else { 10 };
    let pulse_diff = |s: &SeedScore, other: usize, from: usize, to: usize| {
        per_move(&s.traces[0].games[from..to], |g| g.material)
            - per_move(&s.traces[other].games[from..to], |g| g.material)
    };
    let jump = |s: &SeedScore, flip| {
        let games = &s.traces[0].games;
        mean(&series(&games[flip..flip + win], Game::fraction))
            - mean(&series(&games[flip - win..flip], Game::fraction))
    };
    hypothesis(
        &mut out,
        "H4.1",
        "A material pulse (epi risk on - random)",
        &series(&scores, |s| pulse_diff(s, 2, block, phase)),
        Hypothesis::Positive,
    );
    hypothesis(
        &mut out,
        "H4.2a",
        "A -> B change in reorganization fraction",
        &series(&scores, |s| jump(s, phase)),
        Hypothesis::Positive,
    );
    hypothesis(
        &mut out,
        "H4.2b",
        "B -> A change in reorganization fraction",
        &series(&scores, |s| jump(s, 2 * phase)),
        Hypothesis::Positive,
    );
    hypothesis(
        &mut out,
        "H4.3",
        "precision@M (epi risk on - chance)",
        &series(&scores, |s| s.discovery[0].epi - s.discovery[0].chance),
        Hypothesis::Positive,
    );
    hypothesis(
        &mut out,
        "H4.4",
        "signed reorganization jump (A -> B minus B -> A)",
        &series(&scores, |s| jump(s, phase) - jump(s, 2 * phase)),
        Hypothesis::Positive,
    );
    hypothesis(
        &mut out,
        "H4.5",
        "B material pulse (epi risk on - greedy)",
        &series(&scores, |s| pulse_diff(s, 3, phase + block, 2 * phase)),
        Hypothesis::Positive,
    );
    for (i, method) in METHODS.iter().enumerate() {
        writeln!(out, "\n{method}:").unwrap();
        for start in (0..3 * phase).step_by(block) {
            let end = start + block;
            let games = |s: &SeedScore| start..end.min(s.traces[i].games.len());
            metric(
                &mut out,
                &format!("material pulse {:02}-{end:02}", start + 1),
                &series(&scores, |s| {
                    per_move(&s.traces[i].games[games(s)], |g| g.material)
                }),
            );
            metric(
                &mut out,
                &format!("White survival {:02}-{end:02}", start + 1),
                &series(&scores, |s| {
                    mean(&series(&s.traces[i].games[games(s)], |g| g.survival))
                }),
            );
        }
        if i >= 2 {
            continue;
        }
        for flip in [phase, 2 * phase] {
            for start in [flip - win, flip] {
                let end = start + win;
                metric(
                    &mut out,
                    &format!("L_self value miss {:02}-{end:02}", start + 1),
                    &series(&scores, |s| {
                        per_move(&s.traces[i].games[start..end], |g| g.miss_sum)
                    }),
                );
            }
        }
        metric(&mut out, "M", &series(&scores, |s| s.discovery[i].count));
        metric(
            &mut out,
            "precision@M epi",
            &series(&scores, |s| s.discovery[i].epi),
        );
        metric(
            &mut out,
            "precision@M chance",
            &series(&scores, |s| s.discovery[i].chance),
        );
        metric(
            &mut out,
            "precision@M Jaccard",
            &series(&scores, |s| s.discovery[i].jaccard),
        );
        for g in 0..3 * phase {
            metric(
                &mut out,
                &format!("reorganization game {:02}", g + 1),
                &series(&scores, |s| s.traces[i].games[g].fraction()),
            );
        }
        for s in &scores {
            writeln!(out, "seed {} {method}:", s.seed).unwrap();
            for rendered in &s.traces[i].renders {
                out.push_str(rendered);
            }
        }
    }
    fp.report(&mut out);
    out
}

#[allow(dead_code)]
fn main() -> io::Result<()> {
    cli(NAME, 100..120, run)
}

#[cfg(test)]
mod rules_tests {
    use super::*;

    #[test]
    fn parallel_seeds_preserve_the_serial_report() {
        let cfg = RunCfg {
            seeds: 100..102,
            scale: Scale::Reduced,
            scramble_truth: false,
        };
        assert_eq!(run_with_workers(&cfg, 1), run_with_workers(&cfg, 2));
    }

    #[test]
    fn kamikaze_king_captures_resolve_all_three_endings() {
        for (mover, target, expected) in [
            (Q, -K, End::WhiteWins),
            (K, -Q, End::BlackWins),
            (K, -K, End::Draw),
        ] {
            let mut board = [0; N];
            if mover != K {
                board[0] = K;
            }
            if target != -K {
                board[N - 1] = -K;
            }
            board[1] = mover;
            board[2] = target;
            play(&mut board, Move { from: 1, to: 2 }, true);
            assert_eq!((board[1], board[2]), (0, 0));
            assert!(captured_king(&board) == Some(expected));
        }
    }
}
