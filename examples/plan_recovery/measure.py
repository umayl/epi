"""Measure a two-plan crossover in a new, disposable PostgreSQL cluster."""

import argparse
import secrets
import socket
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from statistics import median

ROWS = 32768
REPEATS = 128
QUERY = "SELECT sum(f.v) FROM picks p JOIN facts f ON f.id = p.id WHERE p.active"
EXPLAIN = "EXPLAIN (ANALYZE, TIMING OFF, FORMAT JSON) " + QUERY
PLANS = ("Nested Loop", "Hash Join")


@contextmanager
def cluster(bin_dir):
    import psycopg

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data = root / "db"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        password = secrets.token_hex(32)
        initial = root / "initial"
        initial.write_text(password, encoding="ascii")
        subprocess.run([bin_dir / "initdb", "--locale=C", "-E", "UTF8", "--auth=scram-sha-256",
                        "--pwfile", initial, "-U", "postgres", "-D", data],
                       check=True, stdout=subprocess.DEVNULL)
        initial.unlink()
        ctl = [bin_dir / "pg_ctl", "-D", data, "-w"]
        log = root / "postgres.log"
        try:
            subprocess.run(ctl + ["-l", log, "-o", f"-p {port} -h 127.0.0.1", "start"],
                           check=True, stdout=subprocess.DEVNULL)
            yield partial(psycopg.connect, host="127.0.0.1", port=port, dbname="postgres",
                          user="postgres", password=password, autocommit=True, prepare_threshold=None)
        except subprocess.CalledProcessError:
            if log.exists():
                print(log.read_text(errors="replace"), file=sys.stderr)
            raise
        finally:
            if (data / "postmaster.pid").exists():
                subprocess.run(ctl + ["stop"], check=True, stdout=subprocess.DEVNULL)


def nodes(plan):
    yield plan
    for child in plan.get("Plans", ()):
        yield from nodes(child)


def sample(db, active):
    result = db.execute(EXPLAIN).fetchone()[0][0]
    tree = list(nodes(result["Plan"]))
    join, = [p["Node Type"] for p in tree if p["Node Type"] in PLANS]
    scan, = [p for p in tree if p.get("Relation Name") == "picks"]
    if scan["Actual Loops"] != 1 or scan["Actual Rows"] != active:
        raise ValueError("expected a single fully consumed shared filter")
    return PLANS.index(join), scan["Plan Rows"], result["Planning Time"] + result["Execution Time"]


def load(db, active):
    db.execute("TRUNCATE picks")
    db.execute("INSERT INTO picks SELECT i, i <= %s FROM generate_series(1, %s) i", (active, ROWS))


def setup(db):
    for statement in ("SET jit = off", "SET max_parallel_workers_per_gather = 0",
                      "SET enable_mergejoin = off", "SET enable_memoize = off",
                      "CREATE TEMP TABLE facts (id int PRIMARY KEY, v int)",
                      "CREATE TEMP TABLE picks (id int, active boolean)",
                      # PostgreSQL samples up to 300 * target rows. Avoid sampling noise.
                      f"ALTER TABLE picks ALTER COLUMN active SET STATISTICS {(ROWS + 299) // 300}",
                      f"INSERT INTO facts SELECT i, i FROM generate_series(1, {ROWS}) i",
                      "ANALYZE facts"):
        db.execute(statement)


def cpu(backend):
    times = backend.cpu_times()
    return (times.user + times.system) * 1000


def force(db, plan):
    db.execute("SET enable_hashjoin = " + ("on" if plan else "off"))
    db.execute("SET enable_nestloop = " + ("off" if plan else "on"))


def measure(db):
    import psutil

    print(db.execute("SELECT version()").fetchone()[0], file=sys.stderr)
    setup(db)
    backend = psutil.Process(db.info.backend_pid)
    levels = [1 << i for i in range(ROWS.bit_length())]
    for order in (0, 1):
        for active in levels if order == 0 else reversed(levels):
            # Freeze the same stale statistics; the filter's true count is not a query parameter.
            load(db, ROWS // 2)
            db.execute("ANALYZE picks")
            load(db, active)
            db.execute("SET enable_hashjoin = on")
            db.execute("SET enable_nestloop = on")
            default, estimate, _ = sample(db, active)
            costs, work, reference = {}, {}, {}
            for plan in (order, 1 - order):
                force(db, plan)
                sample(db, active)
                reference[plan] = median(sample(db, active)[2] for _ in range(9))
                start = cpu(backend)
                batch = [sample(db, active) for _ in range(REPEATS)]
                work[plan] = (cpu(backend) - start) / REPEATS
                if work[plan] <= 0 or any((p, e) != (plan, estimate) for p, e, _ in batch):
                    raise ValueError("invalid CPU reading or inconsistent join/estimate")
                costs[plan] = [t for _, _, t in batch]
            db.execute("SET enable_hashjoin = on")
            db.execute("SET enable_nestloop = on")
            db.execute("ANALYZE picks")
            fresh, _, _ = sample(db, active)
            print(order, active, estimate, default, fresh, reference[0], reference[1],
                  work[0], work[1], *costs[0], *costs[1], flush=True)
            print("order", order, "active", active, "estimate", estimate, "median ms",
                  median(costs[0]), median(costs[1]), file=sys.stderr, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pg_bin", type=Path, help="directory containing initdb and pg_ctl")
    with cluster(parser.parse_args().pg_bin.resolve()) as connect, connect() as connection:
        measure(connection)
