"""Static opportunity audit, NOT a time-series replay. SPQD: Google Kepler, CC BY 4.0."""

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter
from zipfile import ZipFile


def audit(bindings, cover):
    """A win requires every completed repeat to beat every repeat of the other plan."""
    counts = Counter(cover_pairs=math.comb(len(cover), 2))
    observed, wins, double = set(), set(), set()
    for _, record in bindings:
        counts["bindings"] += 1
        results = record["results"]
        if "default_timed_out" in results:
            counts["default_timeout"] += 1
            continue
        bounds = {}
        for plan in cover:
            trials = results[plan]
            if not trials or any("skipped" in trial for trial in trials):
                raise ValueError("missing plan-cover measurement")
            if any("timed_out" in trial for trial in trials):
                counts["censored_plan_bindings"] += 1
                continue
            times = [trial["duration_ms"] for trial in trials]
            if not all(math.isfinite(t) and t >= 0 for t in times):
                raise ValueError("invalid execution duration")
            if len(times) < 2:
                counts["single_measurement"] += 1
                continue
            bounds[plan] = min(times), max(times)
        for a, b in itertools.combinations(bounds, 2):
            observed.add((a, b))
            if bounds[a][1] < bounds[b][0]:
                wins.add((a, b))
                if 2 * bounds[a][1] < bounds[b][0]:
                    double.add((a, b))
            elif bounds[b][1] < bounds[a][0]:
                wins.add((b, a))
                if 2 * bounds[b][1] < bounds[a][0]:
                    double.add((b, a))
    counts["observed_pairs"] = len(observed)
    counts["reversing_pairs"] = sum((a, b) in wins and (b, a) in wins for a, b in observed)
    counts["twofold_pairs"] = sum((a, b) in double and (b, a) in double for a, b in observed)
    return counts


def report(path):
    import ijson

    with open(path, "rb") as raw:
        digest = hashlib.file_digest(raw, "sha256").hexdigest()
    if digest != "2a000b5901bf5b49a683c01b30e9164103dd29b60b308b5bc49a852206824e44":
        raise ValueError("SPQD does not match the tested release")
    print("SPQD SHA256", digest)
    total = Counter()
    with ZipFile(path) as archive:
        files = sorted(n for n in archive.namelist() if "/execution_output/" in n
                       and n.endswith("_metadata.json"))
        if len(files) != 87:
            raise ValueError("expected 87 Kepler templates")
        for meta in files:
            name = meta.split("/")[-3]
            cover = json.loads(archive.read(meta))[name]["plan_cover"]
            if not cover or len(cover) != len(set(cover)):
                raise ValueError(f"{name}: invalid plan cover")
            with archive.open(meta.removesuffix("_metadata.json") + ".json") as data:
                counts = audit(ijson.kvitems(data, name, use_float=True), cover)
            if not counts["bindings"]:
                raise ValueError(f"{name}: no bindings")
            print(name, "plans", len(cover), dict(counts), flush=True)
            total.update(counts)
            total["templates"] += 1
            total["multi_plan"] += len(cover) > 1
            total["with_observed_pair"] += counts["observed_pairs"] > 0
            total["with_reversal"] += counts["reversing_pairs"] > 0
            total["with_twofold"] += counts["twofold_pairs"] > 0
    print("All templates", dict(total))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    report(parser.parse_args().archive)
