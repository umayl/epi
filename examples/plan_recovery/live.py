"""Confirm the replay with overlapping foreground and shadow calls on two local backends."""

import argparse
import math
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from statistics import mean
from time import perf_counter

from measure import ROWS, cluster, cpu, force, load, sample, setup
from run import faster, resample, schedule


def execute(db, plan, count, estimate):
    force(db, plan)
    start = perf_counter()
    actual, expected, latency = sample(db, count)
    if (actual, expected) != (plan, estimate):
        raise ValueError("plan or stale estimate changed during trial")
    return latency, start, perf_counter()


def ask(policy, *values):
    print(*values, file=policy.stdin, flush=True)
    answer = policy.stdout.readline().strip()
    if answer not in ("0", "1"):
        raise ValueError(f"invalid live policy response: {answer!r}")
    return int(answer)


def check_space(counts, relation_bytes, free):
    # Budget for both copies even if the OS delays reclaiming truncated files.
    runs = 1 + sum(a != b for a, b in zip(counts, counts[1:]))
    writes = 2 * runs * relation_bytes
    if free < writes:
        raise OSError(f"live trial can rewrite {writes} bytes of picks; only {free} bytes free")


def trial(foreground, shadow, policy, counts, remember=False):
    import psutil

    for db in (foreground, shadow):
        setup(db)
        load(db, ROWS // 2)
        db.execute("ANALYZE picks")
    size = foreground.execute("SELECT pg_relation_size('picks')").fetchone()[0]
    check_space(counts, size, shutil.disk_usage(tempfile.gettempdir()).free)
    load(foreground, counts[0])
    plan, estimate, _ = sample(foreground, counts[0])
    backend = psutil.Process(shadow.info.backend_pid)
    cache = {}
    pending = shadow_rows = None
    current = counts[0]
    checks = overlaps = 0
    work = elapsed = 0.
    latency = []
    with ThreadPoolExecutor(max_workers=1) as worker:
        for count in counts:
            if count != current:
                load(foreground, count)
                current = count
            # Mirror the *previous* snapshot, not the next request's data.
            if pending and shadow_rows != pending[0]:
                shadow_rows = pending[0]
                load(shadow, shadow_rows)
            start = perf_counter()
            if pending:
                old_count, old_plan, paid = pending
                before = cpu(backend)
                other = worker.submit(execute, shadow, 1 - old_plan, old_count, estimate)
            duration, a, b = execute(foreground, plan, count, estimate)
            latency.append(duration)
            next_plan = plan
            if pending:
                extra, c, d = other.result()
                work += cpu(backend) - before
                overlaps += max(a, c) < min(b, d)
                costs = (paid, extra) if old_plan == 0 else (extra, paid)
                if remember:
                    next_plan = cache[old_count - estimate] = faster(costs)
                else:
                    next_plan = ask(policy, *costs)
            error = count - estimate
            if remember:
                check = error not in cache
                next_plan = cache.get(error, next_plan)
            else:
                check = ask(policy, error) if policy is not None else 0
            checks += check
            pending = (count, plan, duration) if check else None
            plan = next_plan
            elapsed += perf_counter() - start
    if pending:
        count, plan, paid = pending
        if shadow_rows != count:
            load(shadow, count)
        start = perf_counter()
        before = cpu(backend)
        extra, _, _ = execute(shadow, 1 - plan, count, estimate)
        work += cpu(backend) - before
        if policy is not None:
            ask(policy, *((paid, extra) if plan == 0 else (extra, paid)))
        elapsed += perf_counter() - start
    if policy is not None:
        policy.stdin.close()
        if policy.wait() != 0:
            raise RuntimeError("live policy failed")
    latency.sort()
    n = len(latency)
    return (checks, overlaps, work / n, mean(latency), latency[math.ceil(.99 * n) - 1],
            mean(latency[-math.ceil(.01 * n):]), 1000 * elapsed / n)


def confirm(bin_dir, noisy):
    methods = ["default", "audit/epi", "audit/last", "change/last", "delta/last", "16/last", "first/cache"]
    if noisy:
        methods = ["audit/last", "delta/last", "first/cache"]
    cargo = ["cargo", "run", "--release", "--quiet", "--locked", "--example", "plan_recovery", "--"]
    with cluster(bin_dir) as connect:
        with connect() as db:
            print(db.execute("SELECT version()").fetchone()[0])
        if noisy:
            print("Sensitivity | new binomial count per request at the same expected levels")
        print("Live | 2048 requests per trial; comparisons take effect two requests later")
        print("Overlap counts intersecting EXPLAIN client calls. CPU = shadow backend ms/request.")
        print("Foreground server ms: mean, p99, worst 21 mean. Cycle = wall ms/request excluding loads.")
        print("seed policy         checks overlap      CPU     mean      p99    tail1    cycle")
        for seed, order in ((4, methods), (5, reversed(methods))):
            counts = schedule([1 << i for i in range(ROWS.bit_length())], seed)
            if noisy:
                counts = list(resample(counts, ROWS, seed))
                print(f"Seed {seed}: {len(set(counts))} distinct counts", flush=True)
            for method in order:
                process = nullcontext()
                if method not in ("default", "first/cache"):
                    cmd = cargo + ["--live", *method.split("/")]
                    process = subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                with process as policy, connect() as fore, connect() as shadow:
                    row = trial(fore, shadow, policy, counts, method == "first/cache")
                print(f"{seed:4} {method:13} {row[0]:6} {row[1]:7}",
                      " ".join(f"{x:8.3f}" for x in row[2:]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pg_bin", type=Path)
    parser.add_argument("--resample", action="store_true", help="test the gates without fixed counts")
    args = parser.parse_args()
    confirm(args.pg_bin.resolve(), args.resample)
