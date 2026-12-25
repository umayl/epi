//! Replay comparable, prequential switch forecasts produced by run.py.
use epi::{patterns::CostRouter, Epi, Forecaster, PD0Scratch};
use std::error::Error;
use std::io::{self, BufRead};
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Frame {
    forecasts: Vec<f64>,
    switched: f64,
}

#[derive(Clone, Copy)]
enum Policy {
    Mean,
    Median,
    Bound,
    Cascade,
    Spaced(usize),
}

impl Policy {
    fn name(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Median => "median",
            Self::Bound => "epi",
            Self::Cascade => "pulse",
            Self::Spaced(_) => "spaced",
        }
    }
}

fn replay(id: &str, frames: &[Frame], width: usize, policy: Policy) -> Result<usize> {
    let start = Instant::now();
    let cascade = matches!(policy, Policy::Cascade | Policy::Spaced(_));
    let mut fast = cascade.then(|| Epi::new(3)).transpose()?;
    let mut full = match policy {
        Policy::Mean | Policy::Median => None,
        _ => Some(Epi::new(width)?),
    };
    let mut calls = 0;
    let mut loss = 0.;
    for (i, frame) in frames.iter().enumerate() {
        let x = &frame.forecasts[..width];
        let prediction = if let Some(fast) = &mut fast {
            let before = fast.pulse().bind.reorganized;
            let cheap = fast.observe(&x[..3])?;
            let expand = match policy {
                // Offline work-matched control, not a deployable gate.
                Policy::Spaced(n) => (i + 1) * n / frames.len() > i * n / frames.len(),
                _ => cheap.pulse.bind.reorganized > before,
            };
            if expand {
                calls += 1;
                full.as_mut().unwrap().observe(x)?.fused
            } else {
                cheap.fused
            }
        } else if let Some(full) = &mut full {
            calls += 1;
            full.observe(x)?.fused
        } else if matches!(policy, Policy::Median) {
            let mut buf = [0.; 5];
            buf[..width].copy_from_slice(x);
            buf[..width].sort_unstable_by(f64::total_cmp);
            Some(buf[width / 2])
        } else {
            Some(x.iter().sum::<f64>() / width as f64)
        };
        loss += (prediction.ok_or("missing fused forecast")? - frame.switched).powi(2);
    }
    let nanos = start.elapsed().as_nanos();
    let bytes: usize = [fast, full]
        .iter()
        .flatten()
        .map(Epi::allocated_memory_bytes)
        .sum();
    println!(
        "{id} {}{width} {loss:.16} {calls} {nanos} {bytes}",
        policy.name()
    );
    Ok(calls)
}

fn select(id: &str, frames: &[Frame], width: usize) -> Result<()> {
    let start = Instant::now();
    let keys: Vec<_> = (0..width as u64).collect();
    let mut router = CostRouter::new(1)?;
    let mut scratch = PD0Scratch::default();
    let mut loss = 0.;
    let mut leader_loss = 0.;
    let mut cumulative = [0_f64; 5];
    for frame in frames {
        let chosen = router.choose(&keys)? as usize;
        let leader = (0..width)
            .min_by(|&i, &j| cumulative[i].total_cmp(&cumulative[j]))
            .unwrap();
        // The next onset reveals the cost of *every* forecast, not just our choice.
        for (i, total) in cumulative[..width].iter_mut().enumerate() {
            let cost = (frame.forecasts[i] - frame.switched).powi(2);
            if i == chosen {
                loss += cost;
            }
            if i == leader {
                leader_loss += cost;
            }
            *total += cost;
            router.record_cost(i as u64, cost, &mut scratch)?;
        }
    }
    let nanos = start.elapsed().as_nanos();
    let bytes = router.allocated_memory_bytes() + scratch.allocated_bytes();
    println!("{id} router{width} {loss:.16} 0 {nanos} {bytes}");
    println!("{id} leader{width} {leader_loss:.16} 0 0 0");
    Ok(())
}

fn run(id: &str, frames: &[Frame]) -> Result<()> {
    if frames.is_empty() {
        return Err("empty replay".into());
    }
    for width in [3, 5] {
        if frames[0].forecasts.len() >= width {
            for policy in [Policy::Mean, Policy::Median, Policy::Bound] {
                replay(id, frames, width, policy)?;
            }
            select(id, frames, width)?;
        }
    }
    if frames[0].forecasts.len() == 5 {
        let n = replay(id, frames, 5, Policy::Cascade)?;
        replay(id, frames, 5, Policy::Spaced(n))?;
    }
    Ok(())
}

fn levels() -> Result<()> {
    let mut id = String::new();
    let mut models = [Epi::new(1)?, Epi::new(1)?];
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut fields = line.split_whitespace();
        let name = fields.next().ok_or("missing series id")?;
        if name != id {
            id = name.to_owned();
            models = [Epi::new(1)?, Epi::new(1)?];
        }
        let mut bits = [-1; 2];
        for (i, model) in models.iter_mut().enumerate() {
            let value = fields.next().ok_or("missing measurement")?.parse()?;
            if let Some(prior) = model.observe(&[value])?.world_forecast {
                bits[i] = i32::from(value > prior);
            }
        }
        if fields.next().is_some() {
            return Err("unexpected extra measurement".into());
        }
        println!("{} {}", bits[0], bits[1]);
    }
    Ok(())
}

/// One raw pd0 map per measurement, at the side `Epi::new` uses. Emits each map's own
/// pre-update state for the event: anchor hit, moat hit, reorganized (settle > 1) and miss.
fn map() -> Result<()> {
    let fresh = || -> Result<[Forecaster; 2]> {
        Ok([Forecaster::new(16, true)?, Forecaster::new(16, true)?])
    };
    let mut id = String::new();
    let mut models = fresh()?;
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut fields = line.split_whitespace();
        let name = fields.next().ok_or("missing series id")?;
        if name != id {
            id = name.to_owned();
            models = fresh()?;
        }
        let mut out = Vec::with_capacity(models.len());
        for model in &mut models {
            let value: f64 = fields.next().ok_or("missing measurement")?.parse()?;
            let seen = model.observe(value, cfg!(debug_assertions))?;
            out.push(match seen.pred {
                Some(_) => format!(
                    "{} {} {} {} {}",
                    u8::from(seen.anchor_hit),
                    u8::from(seen.moat_hit),
                    u8::from(seen.k > 1),
                    (seen.u - seen.u_hat).abs(),
                    seen.u
                ),
                None => format!("nan nan nan nan {}", seen.u),
            });
        }
        if fields.next().is_some() {
            return Err("unexpected extra measurement".into());
        }
        println!("{}", out.join(" "));
    }
    Ok(())
}

fn main() -> Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("--levels") => return levels(),
        Some("--map") => return map(),
        Some(_) => return Err("expected --levels, --map or no arguments".into()),
        None => {}
    }
    let mut id = String::new();
    let mut frames: Vec<Frame> = Vec::new();
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut fields = line.split_whitespace();
        let name = fields.next().ok_or("missing series id")?;
        if id != name {
            if !frames.is_empty() {
                run(&id, &frames)?;
                frames.clear();
            }
            id = name.to_owned();
        }
        let switched = match fields.next() {
            Some("1") => 1.,
            Some("0") => 0.,
            _ => return Err("expected binary outcome".into()),
        };
        let forecasts = fields
            .map(str::parse)
            .collect::<std::result::Result<Vec<f64>, _>>()?;
        if !matches!(forecasts.len(), 3 | 5)
            || forecasts.iter().any(|x| !(0.0..=1.0).contains(x))
            || frames
                .first()
                .is_some_and(|f| f.forecasts.len() != forecasts.len())
        {
            return Err("expected three or five comparable probabilities per series".into());
        }
        frames.push(Frame {
            forecasts,
            switched,
        });
    }
    run(&id, &frames)
}
