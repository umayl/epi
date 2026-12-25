"""Replay measurements from measure.py, or a frozen tape. Run from the repository root."""

import argparse
import hashlib
import itertools
import math
import random
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean


@dataclass(frozen=True)
class Event:
    error: int
    default: int
    fresh: int
    winner: int
    cpu: tuple[float, float]
    costs: tuple[float, float]


def faster(costs):
    return int(costs[1] < costs[0])


def read_blocks(path):
    blocks = {0: {}, 1: {}}
    for line in path.read_text(encoding="ascii").splitlines():
        fields = line.split()
        order, count, estimate, default, fresh = map(int, fields[:5])
        ref0, ref1, cpu0, cpu1, *times = map(float, fields[5:])
        if (order not in blocks or default not in (0, 1) or fresh not in (0, 1) or count in blocks[order]
                or len(times) != 256 or ref0 == ref1 or estimate <= 0
                or not all(math.isfinite(x) and x > 0 for x in (ref0, ref1, cpu0, cpu1, *times))):
            raise ValueError(f"invalid block {order}, {count}")
        blocks[order][count] = [
            Event(count - estimate, default, fresh, faster((ref0, ref1)), (cpu0, cpu1), (a, b))
            for a, b in zip(times[:128], times[128:], strict=True)
        ]
    for bank in blocks.values():
        if sorted(bank) != [1 << i for i in range(16)]:
            raise ValueError("incomplete cardinality sweep")
        if len({(n - bank[n][0].error, bank[n][0].default) for n in bank}) != 1:
            raise ValueError("stale estimate or default was not held fixed")
        if len({rows[0].winner for rows in bank.values()}) < 2:
            raise ValueError("no plan crossover on this machine")
    return blocks


def schedule(levels, seed):
    runs = list(itertools.product(sorted(levels), (1, 1, 2, 4, 8, 16, 32, 64)))
    random.Random(seed).shuffle(runs)
    return [n for n, duration in runs for _ in range(duration)]


def resample(counts, rows, seed):
    """Draw Binomial(rows, count / rows) independently for each dyadic level."""
    rng = random.Random(f"rows:{seed}")
    if rows <= 0 or rows & (rows - 1):
        raise ValueError("expected a power-of-two table size")
    for count in counts:
        if not 0 < count <= rows or count & (count - 1):
            raise ValueError("expected a power-of-two level")
        # Each AND halves each bit's survival probability, one bit per row.
        mask = (1 << rows) - 1
        while count < rows:
            mask &= rng.getrandbits(rows)
            count *= 2
        yield mask.bit_count()


def workload(bank, seed):
    """Use every timing exactly once. Vary dwell length independently of cardinality."""
    streams = {k: iter(v) for k, v in bank.items()}
    return [next(streams[n]) for n in schedule(bank, seed)]


def score(trace, choices, tests):
    n = len(trace)
    if len(choices) != n or len(tests) != n or set(choices + tests) - {"0", "1"}:
        raise ValueError("invalid replay decisions")
    latency = []
    shadow = 0.
    missed = lag = episodes = 0
    seen = set()
    previous = None
    waiting = False
    for event, plan, test in zip(trace, map(int, choices), map(int, tests), strict=True):
        latency.append(event.costs[plan])
        shadow += test * event.cpu[1 - plan]
        # Score only a returning winner, including zero delay if already on it.
        if previous != event.winner:
            missed += waiting
            waiting = event.winner in seen
            episodes += waiting
            seen.add(event.winner)
            previous = event.winner
        waiting = waiting and plan != event.winner
        lag += waiting
    missed += waiting
    if not episodes:
        raise ValueError("no returning winner")
    latency.sort()
    return (tests.count("1"), shadow / n, mean(latency), latency[math.ceil(n * .99) - 1],
            mean(latency[-math.ceil(n * .01):]), lag / episodes, missed, episodes,
            100 * choices.count("1") / n)


def remember(trace, signals):
    """Pay only on the first occurrence of each distinct error. Reuse its winner thereafter."""
    cache = {}
    choices, checks = [], []
    plan = trace[0].default
    for event, error in zip(trace, signals, strict=True):
        choices.append(str(plan))
        checks.append("0" if error in cache else "1")
        if error not in cache:
            cache[error] = faster(event.costs)
        plan = cache[error]
    return "".join(choices), "".join(checks)


def replay(traces):
    lines = []
    for key, (trace, signals) in traces.items():
        for event, signal in zip(trace, signals, strict=True):
            lines.append(f"{key} {event.default} {signal} {event.costs[0]} {event.costs[1]}")
    result = subprocess.run(["cargo", "run", "--locked", "--quiet", "--release", "--example",
                             "plan_recovery"], input="\n".join(lines), text=True,
                            stdout=subprocess.PIPE, check=True)
    scores, runtime = defaultdict(dict), defaultdict(list)
    for line in result.stdout.splitlines():
        key, gate, router, ns, choices, tests = line.split()
        method = gate + "/" + router
        trace = traces[key][0]
        if method in scores[key] or choices[0] != str(trace[0].default) or not tests.startswith("1"):
            raise ValueError(f"unexpected policy or initialization: {key} {method}")
        scores[key][method] = score(trace, choices, tests)
        runtime[method].append(int(ns) / len(trace) / 1000)
    gates = ["audit", "previous", "change", "delta", "once"] + [str(1 << i) for i in range(11)]
    expected = {f"{g}/{r}" for g in gates for r in ("epi", "peak", "cut", "last")}
    for key, (trace, signals) in traces.items():
        if scores[key].keys() != expected:
            raise ValueError(f"incomplete replay: {key}")
        scores[key]["first/cache"] = score(trace, *remember(trace, signals))
        for name in ("default", "fresh", "winner"):
            plans = "".join(str(getattr(e, name)) for e in trace)
            scores[key][name] = score(trace, plans, "0" * len(trace))
        lagged = str(trace[0].default) + "".join(str(e.winner) for e in trace[:-1])
        scores[key]["lagged"] = score(trace, lagged, "0" * len(trace))
    for method, us in runtime.items():
        print(f"{method:16} replay_us/request={mean(us):.3f}", file=sys.stderr)
    return scores


def report(blocks):
    traces = {}
    for order, bank in blocks.items():
        estimate = max(bank) - bank[max(bank)][0].error
        for seed in range(4):
            trace = workload(bank, seed)
            errors = [e.error for e in trace]
            sampled = resample((x + estimate for x in errors), max(bank), seed)
            traces[f"{order}.{seed}.real"] = trace, errors
            traces[f"{order}.{seed}.sample"] = trace, [n - estimate for n in sampled]
            traces[f"{order}.{seed}.flat"] = trace, [0] * len(trace)
            traces[f"{order}.{seed}.shift"] = trace, errors[len(trace)//2:] + errors[:len(trace)//2]
    scores = replay(traces)
    print("PostgreSQL | 2048 requests/schedule, 4 permutations per measurement order")
    print("Controls keep costs fixed. sample: binomial count estimate; flat: hidden; shift: half rotation.")
    print("Privileged: fresh (refresh uncharged), winner (calibration), lagged (previous winner).")
    print("Mean over schedules: checks, shadow CPU ms/request, foreground ms (mean, p99,")
    print("slowest 21 mean), capped lag in requests/return, missed and total returns, % hash joins.")
    for order, bank in blocks.items():
        print(f"\nOrder {order} | {'loop' if order == 0 else 'hash'} measured first")
        print("Active rows: paired timings favoring the calibrated winner / total")
        print(" ".join(f"{n}:{sum(faster(e.costs) == e.winner for e in events)}/{len(events)}"
                       for n, events in sorted(bank.items())))
        print("signal policy             checks      CPU     mean      p99    tail1      lag   missed  returns    hash%")
        primary = None
        for signal in ("real", "sample", "flat", "shift"):
            batch = [scores[f"{order}.{seed}.{signal}"] for seed in range(4)]
            values = {m: tuple(map(mean, zip(*(s[m] for s in batch)))) for m in batch[0]}
            if signal == "real":
                primary = values
            for name, row in values.items():
                if signal != "real" and name.partition("/")[0] not in (
                        "audit", "previous", "change", "delta", "first"):
                    continue
                print(f"{signal:6} {name:16} " + " ".join(f"{v:8.3f}" for v in row))
        for method in ("audit/epi", "audit/last"):
            target = primary[method]
            feasible = {m: v for m, v in primary.items() if "/" in m and m != method
                        and v[1] <= target[1] and v[2] <= target[2]}
            print(f"{len(feasible)} alternatives at or below {method} shadow CPU and mean."
                  " Of those, no higher p99, tail1 or lag:")
            print(" ".join(m for m, v in feasible.items()
                           if all(v[i] <= target[i] for i in (3, 4, 5))) or "none")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    path = parser.parse_args().measurements
    print("Tape SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    report(read_blocks(path))
