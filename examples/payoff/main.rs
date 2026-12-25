//! Fit on paired costs only. Test inputs and the planted coordinates stay in the scorer.
use epi::{patterns::CostRouter, Epi, EpiError, PD0Scratch};
use std::error::Error;
use std::io::{self, BufRead};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Rule {
    Fixed(usize),
    Split {
        i: usize,
        j: usize,
        cut: f64,
        low: usize,
    },
}

impl Rule {
    fn choose(self, x: &[f64]) -> usize {
        match self {
            Self::Fixed(k) => k,
            Self::Split { i, j, cut, low } => low ^ usize::from((x[i] - x[j]).abs() > cut),
        }
    }

    fn write(self, id: &str, name: &str) {
        match self {
            Self::Fixed(k) => println!("{id} {name} fixed {k}"),
            Self::Split { i, j, cut, low } => println!("{id} {name} split {i} {j} {cut} {low}"),
        }
    }
}

#[derive(Default)]
struct Edge {
    forecasts: [Option<f64>; 2],
    average_forecasts: [Option<f64>; 2],
    sums: [f64; 2],
    steps: [u64; 2],
    regret: [f64; 3],
}

impl Edge {
    fn rules(&self, i: usize, j: usize) -> [Option<Rule>; 3] {
        let means =
            [0, 1].map(|k| (self.steps[k] > 0).then(|| self.sums[k] / self.steps[k] as f64));
        [self.forecasts, self.average_forecasts, means].map(|centers| match centers {
            [Some(a), Some(b)] if a != b => Some(Rule::Split {
                i,
                j,
                cut: a + (b - a) / 2.,
                low: usize::from(a > b),
            }),
            _ => None,
        })
    }
}

struct Contest {
    worlds: [Epi; 2],
    edges: Vec<Edge>,
    fixed: [f64; 2],
    router: CostRouter,
    scratch: PD0Scratch,
}

impl Contest {
    fn new(width: usize) -> Result<Self> {
        let worlds = [Epi::new(width)?, Epi::new(width)?];
        let edges = worlds[0].pair_bindings().map(|_| Edge::default()).collect();
        Ok(Self {
            worlds,
            edges,
            fixed: [0.; 2],
            router: CostRouter::new(0)?,
            scratch: PD0Scratch::default(),
        })
    }

    fn constant(&self) -> usize {
        usize::from(self.fixed[1] < self.fixed[0])
    }

    fn learn(&mut self, x: &[f64], costs: [f64; 2]) -> Result<()> {
        let width = self.worlds[0].channels();
        if x.len() != width {
            return Err(EpiError::Width {
                expected: width,
                got: x.len(),
            }
            .into());
        }
        if x.first() != Some(&0.) || x.iter().any(|n| !n.is_finite() || *n < 0.) {
            return Err("expected nonnegative readings preceded by the origin".into());
        }
        let gap = costs[0] - costs[1];
        if !gap.is_finite() {
            return Err("expected a finite cost difference".into());
        }
        for (k, cost) in costs.into_iter().enumerate() {
            self.router.record_cost(k as u64, cost, &mut self.scratch)?;
        }
        if gap == 0. {
            return Ok(());
        }
        let winner = usize::from(gap > 0.);
        let fallback = Rule::Fixed(self.constant());
        for (edge, pair) in self.edges.iter_mut().zip(self.worlds[0].pair_bindings()) {
            let rules = edge.rules(pair.i, pair.j);
            for (loss, rule) in edge.regret.iter_mut().zip(rules) {
                if rule.unwrap_or(fallback).choose(x) != winner {
                    *loss += gap.abs();
                }
            }
        }
        self.fixed[1 - winner] += gap.abs();
        let world = &mut self.worlds[winner];
        world.observe_with_scratch(x, &mut self.scratch)?;
        for (edge, pair) in self.edges.iter_mut().zip(world.pair_bindings()) {
            // Match Epi's event clock: a repeated pair within this world does not step.
            if pair.steps != edge.steps[winner] {
                edge.sums[winner] += (x[pair.i] - x[pair.j]).abs();
                edge.steps[winner] = pair.steps;
                edge.forecasts[winner] = pair.gap_now;
                edge.average_forecasts[winner] = pair.gap_mean;
            }
        }
        Ok(())
    }

    fn best(&self, singles_only: bool) -> [Rule; 3] {
        let fixed = self.constant();
        let mut loss = [self.fixed[fixed]; 3];
        let mut best = [Rule::Fixed(fixed); 3];
        for (edge, pair) in self.edges.iter().zip(self.worlds[0].pair_bindings()) {
            if singles_only && pair.i != 0 {
                continue;
            }
            for (m, rule) in edge.rules(pair.i, pair.j).into_iter().enumerate() {
                if let Some(rule) = rule {
                    if edge.regret[m] < loss[m] {
                        best[m] = rule;
                        loss[m] = edge.regret[m];
                    }
                }
            }
        }
        best
    }

    fn report(&self, id: &str) -> Result<()> {
        Rule::Fixed(self.constant()).write(id, "fixed");
        Rule::Fixed(self.router.choose(&[0, 1])? as usize).write(id, "router");
        let [epi, _, mean] = self.best(true);
        epi.write(id, "epi-one");
        mean.write(id, "mean-one");
        let [epi, average, mean] = self.best(false);
        epi.write(id, "epi");
        average.write(id, "epi-avg");
        mean.write(id, "mean");
        Ok(())
    }
}

fn main() -> Result<()> {
    let mut current: Option<(String, Contest)> = None;
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut fields = line.split_whitespace();
        let id = fields.next().ok_or("missing training id")?;
        let values = fields
            .map(str::parse::<f64>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let [a, b, inputs @ ..] = values.as_slice() else {
            return Err("expected two costs and readings".into());
        };
        if inputs.is_empty() {
            return Err("missing readings".into());
        }
        let mut x = vec![0.];
        x.extend_from_slice(inputs);
        if current.as_ref().map(|(name, _)| name.as_str()) != Some(id) {
            if let Some((name, model)) = current {
                model.report(&name)?;
            }
            current = Some((id.to_owned(), Contest::new(x.len())?));
        }
        current
            .as_mut()
            .expect("initialized contest")
            .1
            .learn(&x, [*a, *b])?;
    }
    let (id, model) = current.ok_or("no training data")?;
    model.report(&id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_reversal_cannot_score_itself_and_ties_teach_neither_world() -> Result<()> {
        let mut m = Contest::new(2)?;
        m.learn(&[0., 9.], [2., 2.])?;
        m.learn(&[0., 1.], [1., 4.])?;
        m.learn(&[0., 8.], [4., 1.])?;
        assert_eq!(m.edges[0].steps, [1, 1]);
        assert_eq!(m.edges[0].regret, [3.; 3]);
        assert_eq!(m.best(false), [Rule::Fixed(0); 3]);
        m.learn(&[0., 8.], [4., 1.])?;
        m.learn(&[0., 1.], [1., 4.])?;
        assert_eq!(m.edges[0].steps, [1, 1]);
        for rule in m.best(false) {
            assert_eq!(rule.choose(&[0., 2.]), 0);
            assert_eq!(rule.choose(&[0., 7.]), 1);
        }
        Ok(())
    }

    #[test]
    fn common_cost_does_not_change_which_relationship_wins() -> Result<()> {
        let mut base = Contest::new(4)?;
        let mut shifted = Contest::new(4)?;
        for (a, b) in [(0., 0.), (0., 1.), (1., 1.), (1., 0.)]
            .into_iter()
            .cycle()
            .take(32)
        {
            let costs = if a == b { [0., 1.] } else { [1., 0.] };
            let x = [0., a, 1., b];
            base.learn(&x, costs)?;
            shifted.learn(&x, costs.map(|cost| cost + 100. * a))?;
        }
        assert_eq!(base.best(false), shifted.best(false));
        for rule in base.best(false) {
            assert!(matches!(rule, Rule::Split { i: 1, j: 3, .. }));
        }
        Ok(())
    }
}
