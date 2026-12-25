//! Replay PostgreSQL measurements. Only a paid comparison exposes the second latency.
use epi::{patterns::CostRouter, PD0Scratch, Probe};
use std::collections::BTreeMap;
use std::error::Error;
use std::io::{self, BufRead, Write};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Copy)]
struct Frame {
    error: i32,
    costs: [f64; 2],
}

enum Gate {
    Period(usize),
    Change(Option<i32>),
    Delta {
        last: Option<i32>,
        total: f64,
    },
    Audit {
        signal: Box<Probe>,
        misses: Option<Box<Probe>>,
        previous: Option<f64>,
    },
}

impl Gate {
    fn new(name: &str) -> Result<Self> {
        match name {
            "audit" => Self::audit(true),
            "previous" => Self::audit(false),
            "change" => Ok(Self::Change(None)),
            "delta" => Ok(Self::Delta {
                last: None,
                total: 0.,
            }),
            "once" => Ok(Self::Period(usize::MAX)),
            p => {
                let period = p.parse()?;
                if period == 0 {
                    return Err("period must be positive".into());
                }
                Ok(Self::Period(period))
            }
        }
    }

    fn audit(second_order: bool) -> Result<Self> {
        Ok(Self::Audit {
            signal: Box::new(Probe::new(16, cfg!(debug_assertions))?),
            misses: second_order
                .then(|| Probe::new(16, cfg!(debug_assertions)))
                .transpose()?
                .map(Box::new),
            previous: None,
        })
    }

    fn check(&mut self, step: usize, error: i32) -> Result<bool> {
        Ok(match self {
            Self::Period(period) => step % *period == 0,
            Self::Change(last) => last.replace(error) != Some(error),
            Self::Delta { last, total } => {
                let Some(old) = last.replace(error) else {
                    return Ok(true);
                };
                let delta = f64::from(error.abs_diff(old));
                let test = delta > *total / step.saturating_sub(1).max(1) as f64;
                *total += delta;
                test
            }
            Self::Audit {
                signal,
                misses,
                previous,
            } => {
                let miss = signal.step(f64::from(error))?.miss;
                let prior = match misses {
                    Some(model) => model.step(miss)?.pred,
                    None => previous.replace(miss),
                };
                prior.map_or(true, |expected| miss > expected)
            }
        })
    }
}

enum Router {
    Last,
    Peak {
        average: Option<[f64; 2]>,
        maximum: [f64; 2],
    },
    Epi(Box<CostRouter>, PD0Scratch),
    Threshold(BTreeMap<i32, [f64; 2]>),
}

fn faster(costs: [f64; 2]) -> usize {
    usize::from(costs[1] < costs[0])
}

impl Router {
    fn new(name: &str) -> Result<Self> {
        Ok(match name {
            "last" => Self::Last,
            "peak" => Self::Peak {
                average: None,
                maximum: [0.; 2],
            },
            "epi" => Self::Epi(Box::new(CostRouter::new(0)?), PD0Scratch::default()),
            "cut" => Self::Threshold(BTreeMap::new()),
            _ => return Err("unknown router".into()),
        })
    }

    fn paired(&mut self, error: i32, costs: [f64; 2]) -> Result<usize> {
        Ok(match self {
            Self::Last => faster(costs),
            Self::Peak { average, maximum } => {
                if let Some(mean) = average {
                    for i in 0..2 {
                        maximum[i] = maximum[i].max((costs[i] - mean[i]).abs());
                        mean[i] = 0.25 * costs[i] + 0.75 * mean[i];
                    }
                }
                let mean = average.get_or_insert(costs);
                faster([mean[0] + maximum[0], mean[1] + maximum[1]])
            }
            Self::Epi(router, scratch) => {
                for (id, cost) in costs.into_iter().enumerate() {
                    router.record_cost(id as u64, cost, scratch)?;
                }
                router.choose(&[0, 1])? as usize
            }
            Self::Threshold(history) => {
                let totals = history.entry(error).or_default();
                totals[0] += costs[0];
                totals[1] += costs[1];
                // Start with hash everywhere, then move one observed level at a time to loop.
                let (mut delta, mut best, mut pick) = (0., 0., 1);
                for (&cut, pair) in history.iter() {
                    delta += pair[0] - pair[1];
                    if delta < best {
                        best = delta;
                        pick = usize::from(error > cut);
                    }
                }
                pick
            }
        })
    }
}

fn replay(
    frames: &[Frame],
    mut gate: Gate,
    mut router: Router,
    mut pick: usize,
) -> Result<(String, String)> {
    let mut chosen = String::with_capacity(frames.len());
    let mut tests = String::with_capacity(frames.len());
    for (step, frame) in frames.iter().enumerate() {
        chosen.push(if pick == 0 { '0' } else { '1' });
        // EXPLAIN exposes the row count only after the foreground query completes.
        let test = gate.check(step, frame.error)?;
        tests.push(if test { '1' } else { '0' });
        if test {
            pick = router.paired(frame.error, frame.costs)?;
        }
    }
    Ok((chosen, tests))
}

fn run(id: &str, frames: &[Frame], default: usize) -> Result<()> {
    let mut gates = vec![
        "audit".to_owned(),
        "previous".to_owned(),
        "change".to_owned(),
        "delta".to_owned(),
    ];
    let mut period = 1;
    while period < frames.len() {
        gates.push(period.to_string());
        period *= 2;
    }
    gates.push("once".to_owned());
    for name in gates {
        for method in ["last", "peak", "epi", "cut"] {
            let gate = Gate::new(&name)?;
            let router = Router::new(method)?;
            let start = Instant::now();
            let (chosen, tests) = replay(frames, gate, router, default)?;
            let ns = start.elapsed().as_nanos();
            println!("{id} {name} {method} {ns} {chosen} {tests}");
        }
    }
    Ok(())
}

fn latencies(nested: &str, hash: &str) -> Result<[f64; 2]> {
    let costs: [f64; 2] = [nested.parse()?, hash.parse()?];
    if costs.iter().any(|c| !c.is_finite() || *c <= 0.) {
        return Err("expected positive finite latencies".into());
    }
    Ok(costs)
}

// A live trial can finish the previous shadow query while the next foreground query runs.
fn live(mut gate: Gate, mut router: Router) -> Result<()> {
    let mut step = 0;
    let mut pending = None;
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields: Vec<_> = line.split_whitespace().collect();
        match fields.as_slice() {
            [value] if pending.is_none() => {
                let error = value.parse()?;
                let test = gate.check(step, error)?;
                pending = test.then_some(error);
                step += 1;
                println!("{}", u8::from(test));
            }
            [nested, hash] if pending.is_some() => {
                let error = pending.take().expect("paid comparison");
                println!("{}", router.paired(error, latencies(nested, hash)?)?);
            }
            _ => return Err("expected row error, then costs only when requested".into()),
        }
        io::stdout().flush()?;
    }
    if pending.is_some() || step == 0 {
        return Err("incomplete live trial".into());
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [] => {}
        [flag, gate, router] if flag == "--live" => {
            return live(Gate::new(gate)?, Router::new(router)?)
        }
        _ => return Err("expected --live GATE ROUTER or no arguments".into()),
    }
    let mut frames = Vec::new();
    let mut id = String::new();
    let mut default = 0;
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields: Vec<_> = line.split_whitespace().collect();
        let [name, plan, error, nested, hash] = fields.as_slice() else {
            return Err("expected trace default row_error nested_ms hash_ms".into());
        };
        let plan = plan.parse::<usize>()?;
        if id != *name {
            if !frames.is_empty() {
                run(&id, &frames, default)?;
                frames.clear();
            }
            id = name.to_string();
            default = plan;
        }
        if plan > 1 || default != plan {
            return Err("expected a fixed binary default".into());
        }
        frames.push(Frame {
            error: error.parse()?,
            costs: latencies(nested, hash)?,
        });
    }
    if frames.is_empty() {
        return Err("empty tape".into());
    }
    run(&id, &frames, default)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_includes_unchanged_counts_in_its_running_mean() -> Result<()> {
        let frames = [10, 20, 20, 24, 29, 34].map(|error| Frame {
            error,
            costs: [1., 2.],
        });
        let (_, checks) = replay(&frames, Gate::new("delta")?, Router::Last, 1)?;
        assert_eq!(checks, "110011");
        Ok(())
    }

    #[test]
    fn paid_result_only_changes_subsequent_choices() -> Result<()> {
        let frame = Frame {
            error: -5,
            costs: [1., 4.],
        };
        let mut frames = [frame; 4];
        frames[2].costs.swap(0, 1);
        let expected = replay(&frames, Gate::Period(2), Router::Last, 1)?;
        assert_eq!(expected, ("1001".into(), "1010".into()));
        frames[1].costs = [100., 1.];
        assert_eq!(expected, replay(&frames, Gate::Period(2), Router::Last, 1)?);
        Ok(())
    }

    #[test]
    fn audit_decisions_ignore_unobserved_times_and_future_errors() -> Result<()> {
        let run = |xs: &[Frame]| {
            replay(
                xs,
                Gate::audit(true)?,
                Router::Epi(Box::new(CostRouter::new(0)?), PD0Scratch::default()),
                1,
            )
        };
        let mut frames = [Frame {
            error: 3,
            costs: [1., 2.],
        }; 16];
        let before = run(&frames)?;
        assert!(before.1.contains('0'));
        for (frame, test) in frames.iter_mut().zip(before.1.bytes()) {
            if test == b'0' {
                frame.costs[1] = 0.01;
            }
        }
        assert_eq!(run(&frames)?, before);
        frames[8].error = 100;
        let after = run(&frames)?;
        assert_eq!(&after.0[..9], &before.0[..9]);
        assert_eq!(&after.1[..8], &before.1[..8]);
        Ok(())
    }
}
