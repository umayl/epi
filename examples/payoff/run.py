"""Run from the repository root: python -B -m examples.payoff.run"""

import itertools
import math
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from examples.plan_recovery.run import read_blocks, schedule, workload


WIDTH = 6
TRIALS = 20
SAMPLES = 256
METHODS = ("fixed", "router", "epi-one", "mean-one", "epi", "epi-avg", "mean", "stump")
CHECKED = ("epi", "epi-avg", "mean", "stump")


@dataclass(frozen=True)
class Rule:
    low: int
    edge: tuple[int, int] | None = None
    cut: float = 0.

    def choose(self, x):
        if self.edge is None:
            return self.low
        i, j = self.edge
        return self.low ^ (abs(x[i] - x[j]) > self.cut)

    def agrees(self, other):
        return self.edge is not None and (self.edge, self.low) == (other.edge, other.low)


def synthetic(case, seed):
    draw = random.Random(f"world:{seed}")
    i, j, nuisance = draw.sample(range(1, WIDTH + 1), 3)
    threshold = draw.random()
    swap = draw.getrandbits(1)

    def generate(part):
        rng = random.Random(f"{part}:{seed}")
        for _ in range(SAMPLES):
            x = (0., *(rng.random() for _ in range(WIDTH)))
            coin = rng.getrandbits(1)
            if case == "single":
                a, b = x[i], threshold
            elif case == "xor":
                a = (x[i] > .5) ^ (x[j] > .5)
                b = 1 - a
            elif case == "order":
                a, b = x[i], x[j]
            elif case == "null":
                a, b = coin, 1 - coin
            else:
                raise ValueError(case)
            costs = (a + x[nuisance], b + x[nuisance])
            yield x, costs[::-1] if swap else costs

    target = (0, i) if case == "single" else tuple(sorted((i, j)))
    if case == "null":
        target = None
    return list(generate("train")), list(generate("test")), target


def postgres(blocks, order, seed):
    hidden = random.Random(f"column:{seed}").randrange(WIDTH)

    def generate(bank, permutation):
        trace = workload(bank, permutation)
        estimate = max(bank) - bank[max(bank)][0].error
        columns = [schedule(bank, f"decoy:{permutation}:{k}") for k in range(WIDTH)]
        columns[hidden] = [e.error + estimate for e in trace]
        # The current request's filter count is not yet available.
        for t in range(1, len(trace)):
            yield (0., *(col[t - 1] for col in columns)), trace[t].costs

    return (list(generate(blocks[order], seed)),
            list(generate(blocks[1 - order], seed + 4)), (0, hidden + 1))


def stump(rows):
    """Exact minimum training cost over the same gaps, both orientations and constants."""
    delta = sum(a - b for _, (a, b) in rows)
    best = min(0., delta)
    rule = Rule(int(delta > 0.))
    for i, j in itertools.combinations(range(len(rows[0][0])), 2):
        ordered = sorted((abs(x[i] - x[j]), a - b) for x, (a, b) in rows)
        prefix = 0.
        for k, (value, diff) in enumerate(ordered[:-1]):
            prefix += diff
            right = ordered[k + 1][0]
            if value == right:
                continue
            for low, score in enumerate((prefix, delta - prefix)):
                if score < best:
                    best = score
                    rule = Rule(low, (i, j), value + (right - value) / 2)
    return rule


def fit(training):
    lines = []
    for name, rows in training.items():
        for x, costs in rows:
            lines.append(" ".join(map(str, (name, *costs, *x[1:]))))
    result = subprocess.run(["cargo", "run", "--locked", "--quiet", "--release", "--example", "payoff"],
                            text=True, input="\n".join(lines), stdout=subprocess.PIPE, check=True)
    rules = {name: {} for name in training}
    for line in result.stdout.splitlines():
        name, method, *fields = line.split()
        match fields:
            case ["fixed", pick]:
                rule = Rule(int(pick))
            case ["split", i, j, cut, pick]:
                if not 0 <= int(i) < int(j) <= WIDTH or not math.isfinite(float(cut)):
                    raise ValueError(f"invalid split: {line}")
                rule = Rule(int(pick), (int(i), int(j)), float(cut))
            case _:
                raise ValueError(f"invalid rule: {line}")
        if method in rules[name] or rule.low not in (0, 1):
            raise ValueError(f"invalid policy: {line}")
        rules[name][method] = rule
    for name, rows in training.items():
        if set(rules[name]) != set(METHODS[:-1]):
            raise ValueError(f"incomplete training output: {name}")
        rules[name]["stump"] = stump(rows)
    return rules


def check(training):
    parts = {}
    for key, rows in training.items():
        middle = len(rows) // 2
        parts[key] = rows
        parts[key + ".early"] = rows[:middle]
        parts[key + ".late"] = rows[middle:]
    fitted = fit(parts)
    for key in training:
        model = fitted[key]
        for name in CHECKED:
            rule = model[name]
            agrees = all(rule.agrees(fitted[key + part][name]) for part in (".early", ".late"))
            model[name + "*"] = rule if agrees else model["fixed"]
    return {key: fitted[key] for key in training}


def regret(rule, test):
    return mean(costs[rule.choose(x)] - min(costs) for x, costs in test)


def report():
    blocks = read_blocks(Path("results") / "plan_recovery_measurements.txt")
    groups = {f"{case} {start}-{start + TRIALS - 1}":
              [synthetic(case, s) for s in range(start, start + TRIALS)]
              for start in (0, TRIALS) for case in ("single", "xor", "order", "null")}
    for order in blocks:
        groups[f"pg{order}->{1-order}"] = [postgres(blocks, order, s) for s in range(4)]
    fitted = check({f"{group}.{s}": train for group, trials in enumerate(groups.values())
                    for s, (train, _, _) in enumerate(trials)})
    print(f"{WIDTH} anonymous channels; paired outcomes in training only. Frozen held-out rules.")
    print("Regret = cost above faster action per test row (PG in ms). Lower is better.")
    print("use: nonconstant; exact: planted inputs; both: exact and better than training-best fixed.")
    print("W/T/L: paired held-out regret vs training-best fixed. Null has no planted inputs.")
    print("*: both chronological training halves must independently pick the same inputs")
    print("and direction as the full rule. Otherwise use the training-best fixed action.")
    for group, (case, trials) in enumerate(groups.items()):
        models = [fitted[f"{group}.{s}"] for s in range(len(trials))]
        scores = {m: [regret(model[m], test) for model, (_, test, _) in zip(models, trials, strict=True)]
                  for m in models[0]}
        print(f"\n{case} | {len(trials)} trials; {len(trials[0][0])} train, {len(trials[0][1])} test")
        print("method      regret   use exact  both     W/T/L")
        for m, losses in scores.items():
            used = sum(model[m].edge is not None for model in models)
            hits = [target is not None and model[m].edge == target
                    for model, (_, _, target) in zip(models, trials, strict=True)]
            wins, ties, defeats = compare(losses, scores["fixed"])
            both = sum(hit and a < b for hit, a, b in zip(hits, losses, scores["fixed"], strict=True))
            match = "    -     -" if case.startswith("null") else f"{sum(hits):5} {both:5}"
            print(f"{m:9} {mean(losses):8.6f} {used:5} {match}  {wins:2}/{ties:2}/{defeats:2}")
        print("epi vs matched mean W/T/L:", *compare(scores["epi"], scores["mean"]))
        if case.startswith("pg"):
            for s, (model, (_, _, target)) in enumerate(zip(models, trials, strict=True)):
                print(f"seed {s}, true input {target[1]}, split i:j/low-action/cut (0 = origin):")
                for name in CHECKED:
                    rule = model[name]
                    info = (f"{rule.edge[0]}:{rule.edge[1]}/{rule.low}/{rule.cut:.2f}" if rule.edge
                            else f"fixed {rule.low}")
                    print(f"  {name:8} {info:20} regret={scores[name][s]:.6f}")


def compare(a, b):
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    return sum(d < 0 for d in diffs), diffs.count(0), sum(d > 0 for d in diffs)


if __name__ == "__main__":
    report()
