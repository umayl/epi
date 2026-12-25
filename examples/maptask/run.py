"""HCRC Map Task replay. Run from the repository root with Python 3.11+ and NumPy.

Online peers W/T/P/A/B predict a switch from the last word, own timing,
partner timing, own microphone and partner microphone respectively. No peer
sees the length of the upcoming gap. Rotations are offline controls only.
The separate transfer analysis fits a linear probability model with word
and role fixed effects on other speaker groups, not an online Epi model.
"""

import argparse
import hashlib
import io
import subprocess
import sys
import urllib.request
import wave
import xml.etree.ElementTree as ET
from bisect import bisect_right, insort
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np


BASE = "https://groups.inf.ed.ac.uk/maptask/"
ZIP = "hcrcmaptask.nxtformatv2-2.zip"
SHA = "d6126b417d111233806c6319b0c3fbddf58fa0ccb9c80405ba87f760b9504416"
DATA = "maptaskv2-2/Data/"
CARGO = ["cargo", "run", "--quiet", "--release", "--example", "maptask"]


def source(cache, name):
    if cache:
        return (cache / Path(name).name).open("rb")
    with urllib.request.urlopen(BASE + name, timeout=90) as response:
        return io.BytesIO(response.read())


@dataclass
class Run:
    start: int
    last: int
    end: int
    word: str
    boundary: bool


def runs(xml, audit, every_word=False):
    """Only explicit non-word units break runs; don't turn clock rounding into gaps."""
    result = []
    for unit in ET.fromstring(xml):
        if unit.tag in ("noi", "sil"):
            if result:
                result[-1].boundary = True
            continue
        if unit.tag != "tu" or not unit.text:
            raise ValueError(f"unexpected timed unit {unit.attrib}")
        start, end = (round(float(unit.attrib[k]) * 20000) for k in ("start", "end"))
        if end == start:
            audit["empty_words"] += 1
            continue
        if end < start or (result and start < result[-1].end):
            raise ValueError(f"invalid word clock {unit.attrib}")
        if every_word:
            result.append(Run(start, start, end, unit.text, True))
            continue
        onset = start
        if result and not result[-1].boundary:
            onset = result.pop().start
        result.append(Run(onset, start, end, unit.text, False))
    return result


def events(own, other, audit):
    onsets = [r.start for r in other]
    for i, r in enumerate(own):
        if not r.boundary:
            continue
        j = bisect_right(onsets, r.end)
        previous = other[j - 1] if j else None
        if previous and previous.end >= r.end:
            audit["overlap_or_tied_end"] += 1
            continue
        # Only the scorer sees these two future onsets.
        a = own[i + 1].start if i + 1 < len(own) else None
        b = onsets[j] if j < len(other) else None
        if a == b:
            audit["tied_or_terminal"] += 1
            continue
        yield r, previous, int(a is None or (b is not None and b < a))


def recording(cache, name, streams, audit):
    with source(cache, f"signals/dialogues/{name}.mix.wav") as file, wave.open(file) as w:
        if w.getparams()[:3] != (2, 2, 20000):
            raise ValueError(f"{name}: expected stereo PCM16 at 20 kHz")
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2)
        if len(x) != w.getnframes():
            raise ValueError(f"{name}: truncated audio")
    # Validate the fixed channel convention; do not use this statistic for forecasts.
    for side, stream in enumerate(streams):
        power = np.median([np.mean(x[r.last:r.end].astype(float) ** 2, axis=0)
                           for r in stream if r.end <= len(x)], axis=0)
        if not power[side] > power[1 - side]:
            raise ValueError(f"{name}: inconsistent channel order: {power}")
    audit["samples"] += len(x)
    return x


def acoustic(x):
    def measure(samples):
        energy = np.mean(samples ** 2, axis=0)
        change = np.mean(np.diff(samples, axis=0) ** 2, axis=0)
        return energy, np.divide(change, energy, out=np.zeros_like(energy), where=energy > 0)

    half = len(x) // 2
    if half < 2:
        raise ValueError("not enough samples for two first differences")
    left, right = measure(x[:half]), measure(x[half:])
    return (*measure(x), *(b > a for a, b in zip(left, right)))


def features(own, other, audio, side, audit):
    history = defaultdict(list)

    def level(key, value):
        if value is None:
            return None
        past = history[key]
        n = len(past)
        above = (value * 2 > past[(n - 1) // 2] + past[n // 2]) if n else None
        insort(past, value)
        return above

    for r, prev, switched in events(own, other, audit):
        row = {
            "W": r.word,
            "T": (level("word", r.end - r.last), level("run", r.end - r.start)),
            "P": (level("elapsed", r.end - prev.end if prev else None),
                  level("previous", prev.end - prev.start if prev else None)),
        }
        if audio is not None:
            if r.end > len(audio):
                raise ValueError("annotated boundary past end of audio")
            energy, roughness, rising, rougher = acoustic(audio[r.last:r.end].astype(float))
            row["raw"] = (energy[side], roughness[side])
            row["durations"] = (r.end - r.last, r.end - r.start,
                                r.end - prev.end if prev else None,
                                prev.end - prev.start if prev else None)
            for key, channel in (("A", side), ("B", 1 - side)):
                row[key] = (level(key + "e", energy[channel]),
                            level(key + "r", roughness[channel]),
                            rising[channel], rougher[channel])
        yield row, switched


def forecast(keys, labels):
    """One previous speaker-rate trial per context. No lookahead, including on first use."""
    counts = defaultdict(lambda: [0, 0])
    switches = 0
    p = np.empty(len(labels))
    for i, (key, y) in enumerate(zip(keys, labels, strict=True)):
        prior = (switches + 0.5) / (i + 1)
        count = counts[key]
        p[i] = (count[0] + prior) / (count[1] + 1)
        switches += y
        count[0] += y
        count[1] += 1
    return p


def predict(rows, labels):
    keys = {k: [r[k] for r in rows] for k in "WTPAB" if k in rows[0]}
    p = {k: forecast(v, labels) for k, v in keys.items()}
    p["speaker"] = (np.cumsum(labels) - labels + 0.5) / (np.arange(len(labels)) + 1)
    p["hold"] = np.zeros(len(labels))
    p["T+base"] = (p["T"] + p["speaker"]) / 2
    p["T+P"] = (p["T"] + p["P"]) / 2
    p["W+T"] = (p["W"] + p["T"]) / 2
    p["TP"] = forecast(zip(keys["T"], keys["P"]), labels)
    p["TP_lag"] = forecast(zip(keys["T"], [None] + keys["P"][:-1]), labels)
    # Offline negative control: break pairing, keep order within the shifted stream.
    mid = len(labels) // 2
    for k in ("P", "A", "B"):
        if k not in keys:
            continue
        shifted = keys[k][mid:] + keys[k][:mid]
        p[k + "_rot"] = forecast(shifted, labels)
        if k == "P":
            p["TP_rot"] = forecast(zip(keys["T"], shifted), labels)
    basic = p["W"] + p["T"] + p["P"]
    p["no_P"] = (p["W"] + p["T"] + p["P_rot"]) / 3
    if "A" in keys:
        p["add_A"] = (basic + p["A"]) / 4
        p["add_B"] = (basic + p["B"]) / 4
        p["no_AB"] = (basic + p["A_rot"] + p["B_rot"]) / 5
    return p


def maps(text):
    """Native pd0 readouts per row: (u, miss) per measurement, then (anchor, moat, settle > 1)."""
    out = subprocess.run(CARGO + ["--", "--map"], input=text, text=True,
                         stdout=subprocess.PIPE, check=True).stdout.splitlines()
    for line in out:
        v = [float(x) for x in line.split()]
        yield (v[4], v[3], v[9], v[8]), (*v[0:3], *v[5:8])


def rotated(rows, key):
    """Half-length rotation that keeps the cold-start row in place."""
    n = len(rows)
    return [rows[0 if i == 0 else 1 + (i - 1 + (n - 1) // 2) % (n - 1)][key] for i in range(n)]


def calibrate(series):
    measurements, logs, ordered = io.StringIO(), io.StringIO(), []
    for name, side, rows, _ in series:
        if "raw" not in rows[0]:
            continue
        total = np.zeros(2)
        for i, row in enumerate(rows):
            raw = np.asarray(row["raw"])
            row["mean"] = tuple(raw > total / i) if i else (None, None)
            total += raw
            print(name + str(side), *raw, file=measurements)
            # One squared PCM16 step is the smallest nonzero power.
            print(name + str(side), np.log1p(raw[0]), raw[1], file=logs)
            ordered.append(row)
    result = subprocess.run(CARGO + ["--", "--levels"], input=measurements.getvalue(),
                            text=True, stdout=subprocess.PIPE, check=True)
    for row, line in zip(ordered, result.stdout.splitlines(), strict=True):
        row["epi"] = tuple(None if k == "-1" else int(k) for k in line.split())
    for suffix, text in (("", measurements), ("_log", logs)):
        for row, (scalar, state) in zip(ordered, maps(text.getvalue()), strict=True):
            row["map" + suffix], row["state" + suffix] = scalar, state


def matched_pairs(held, words, target, prediction):
    """Opposite outcomes of the same word by the same talker in the same dialogue."""
    by_word = defaultdict(lambda: ([], []))
    for name, word, y, p in zip(held, words, target, prediction, strict=True):
        by_word[name, word][int(y)].append(p)
    pairs, wins = Counter(), Counter()
    for (name, _), (holds, switches) in by_word.items():
        if holds and switches:
            difference = np.subtract.outer(switches, holds)
            pairs[name] += difference.size
            wins[name] += (difference > 0).sum() + 0.5 * (difference == 0).sum()
    return pairs, wins


def transfer(series, scores, prefix, audit):
    """Hold out an entire four-person group. Fit only within-word/role contrasts."""
    stereo = prefix != "x:"
    ids, words, sides, target = [], [], [], []
    columns = defaultdict(list)
    for name, side, rows, labels in series:
        if stereo and "A" not in rows[0]:
            continue
        for i, (row, label) in enumerate(zip(rows, labels)):
            ids.append(name)
            words.append(str(side) + row["W"])
            sides.append(side)
            target.append(label)
            for k in ("TPAB" if stereo else "TP"):
                columns[k].append(row[k])
            if stereo:
                columns["R"].append(rows[(i + len(rows) // 2) % len(rows)]["A"])
            if prefix == "s:":
                for k in ("mean", "epi", "durations", "map", "state", "map_log", "state_log"):
                    columns[k].append(row[k])
        if prefix == "s:":
            for k in ("state", "state_log"):
                columns[k + "_rot"].extend(rotated(rows, k))

    # Missing histories get their own indicator, not a made-up rank.
    def encode(rows):
        v = np.array(rows, dtype=float)
        missing = np.isnan(v)
        return np.column_stack((np.nan_to_num(v), missing[:, missing.any(axis=0)]))

    t, p = encode(columns["T"]), encode(columns["P"])
    data = {"t": t, "p": p, "tp": t[:, :, None] * p[:, None, :]}
    models = {"word": (), "own": ("t",), "timing": ("t", "p"), "paired": ("t", "p", "tp")}
    if stereo:
        a, b = encode(columns["A"]), encode(columns["B"])
        data.update(a=a, b=b, rot=encode(columns["R"]),
                    cross=np.column_stack((t, a))[:, :, None] * np.column_stack((p, b))[:, None, :])
        models.update(voice=("t", "p", "a"), rotated=("t", "p", "rot"),
                      both=("t", "p", "a", "b"), joint=("t", "p", "a", "b", "cross"))
    if prefix == "s:":
        data.update(clock=encode(np.log(np.array(columns["durations"], dtype=float))),
                    motion=a[:, 2:4], levels=encode([r[:2] for r in columns["A"]]),
                    energy=encode([r[:1] for r in columns["A"]]),
                    change=encode([r[1:2] for r in columns["A"]]),
                    mean=encode(columns["mean"]), epi=encode(columns["epi"]))
        data.update({k: encode(columns[k]) for k in ("map", "state", "state_rot",
                                                      "map_log", "state_log", "state_log_rot")})
        timing = ("t", "p", "clock")
        models.update(clock=timing, levels=timing + ("levels",), motion=timing + ("motion",),
                      energy=timing + ("energy",), change=timing + ("change",),
                      median=timing + ("a",), mean=timing + ("motion", "mean"),
                      epi=timing + ("motion", "epi"))
        for suffix in ("", "_log"):
            scalar = timing + ("a", "map" + suffix)
            models.update({"scalar" + suffix: scalar, "map" + suffix: scalar + ("state" + suffix,),
                           "map" + suffix + "_rot": scalar + ("state" + suffix + "_rot",)})
    blocks, offsets = [np.array(target)[:, None]], {}
    offset = 1
    for key, values in data.items():
        block = values.reshape(len(ids), -1)
        blocks.append(block)
        offsets[key] = range(offset, offset + block.shape[1])
        offset += block.shape[1]
    values = np.column_stack(blocks)
    word = np.unique(words, return_inverse=True)[1] + 2
    side = np.array(sides)
    groups = np.array([k[:3] for k in ids])
    for group in np.unique(groups):
        train = groups != group
        test = ~train
        sums = np.zeros((word.max() + 1, values.shape[1]))
        for key in (word, side):
            np.add.at(sums, key[train], values[train])
        n = np.bincount(np.r_[word[train], side[train]], minlength=len(sums))
        key = np.where(n[word] > 0, word, side)
        center = sums[key] / n[key, None]
        within = values - center
        held = np.array(ids)[test]
        for model, features_used in models.items():
            idx = [i for k in features_used for i in offsets[k]]
            pred = center[test, 0].copy()
            if idx:
                design = within[:, idx]
                beta = np.linalg.lstsq(design[train], within[train, 0], rcond=None)[0]
                pred += design[test] @ beta
            pred = pred.clip(0, 1)
            errors = (pred - values[test, 0]) ** 2
            for name in np.unique(held):
                scores[name][prefix + model] = errors[held == name].mean()
            if prefix == "s:" and model in ("clock", "median"):
                pairs, wins = matched_pairs(held, word[test], values[test, 0], pred)
                if model == "clock":
                    audit["matched_pairs"] += sum(pairs.values())
                for name in pairs:
                    scores[name]["rank:" + model] = 1 - wins[name] / pairs[name]


def collect(cache, timing_only):
    audit, scores, sizes, outcomes = Counter(), defaultdict(Counter), Counter(), Counter()
    series, all_words = [], []
    replay = io.StringIO()
    with source(cache, ZIP) as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA:
            raise ValueError("annotation archive does not match the tested release")
        file.seek(0)
        z = ZipFile(file)
        corpus = ET.fromstring(z.read(DATA + "corpus-resources/maptask-corpus.xml"))
        audio_ids = sorted(c.attrib["id"] for c in corpus if c.attrib["conversation"] in ("1", "2"))
        if len(corpus) != 128 or len(audio_ids) != 32:
            raise ValueError("unexpected corpus size")
        participants = defaultdict(set)
        for c in corpus:
            for p in c:
                participants[p.attrib["href"]].add(c.attrib["id"][:3])
        if len(participants) != 64 or any(len(groups) != 1 for groups in participants.values()):
            raise ValueError("participant groups are not disjoint")
        for name in sorted(c.attrib["id"] for c in corpus):
            xml = [z.read(f"{DATA}timed-units/{name}.{s}.timed-units.xml") for s in "gf"]
            streams = [runs(x, audit) for x in xml]
            audio = None
            # The archive lists q6ec2 at 7.3 MiB, but its WAV header requires 62.3 MiB.
            if not timing_only and name in audio_ids and name != "q6ec2":
                audio = recording(cache, name, streams, audit)
                words = [runs(x, Counter(), every_word=True) for x in xml]
            for side in range(2):
                rows, labels = zip(*features(streams[side], streams[1 - side], audio, side, audit))
                series.append((name, side, rows, labels))
                if audio is not None:
                    points = features(words[side], words[1 - side], audio, side, Counter())
                    all_words.append((name, side, *zip(*points)))
                y = np.array(labels)
                predictions = predict(rows, y)
                sizes[name] += len(labels)
                outcomes[name] += sum(labels)
                for key, p in predictions.items():
                    scores[name][key] += float(np.sum((y - p) ** 2))
                peers = "WTP" if audio is None else "WTPAB"
                for label, *ps in zip(labels, *(predictions[k] for k in peers)):
                    print(name + str(side), label, *ps, file=replay)
        z.close()
    costs = fuse(scores, sizes, replay.getvalue())
    transfer(series, scores, "x:", audit)
    if all_words:
        calibrate(series)
        transfer(series, scores, "s:", audit)
        transfer(all_words, scores, "w:", audit)
        audit["all_word_points"] = sum(len(labels) for _, _, _, labels in all_words)
    return scores, sizes, outcomes, audit, costs


def fuse(scores, sizes, text):
    calls, nanos, memory = Counter(), Counter(), Counter()
    seen = set()
    proc = subprocess.run(CARGO, input=text, text=True, stdout=subprocess.PIPE, check=True)
    for line in proc.stdout.splitlines():
        series, policy, loss, steps, ns, size = line.split()
        name = series[:-1]
        if name not in sizes or (series, policy) in seen:
            raise ValueError(f"unexpected replay result {series} {policy}")
        seen.add((series, policy))
        scores[name][policy] += float(loss)
        if "A" in scores[name]:
            calls[policy] += int(steps)
            nanos[policy] += int(ns)
            memory[policy] = max(memory[policy], int(size))
    for name, methods in scores.items():
        policies = 12 if "A" in methods else 5
        for side in "01":
            if sum(s == name + side for s, _ in seen) != policies:
                raise ValueError(f"incomplete series {name}{side}")
        for key in methods:
            methods[key] /= sizes[name]
    if calls["pulse5"] != calls["spaced5"]:
        raise ValueError("unmatched gate workloads")
    return calls, nanos, memory


def report(scores, sizes, outcomes, audit, costs):
    print("HCRC Map Task | prediction: other speaker starts next | lower Brier is better")
    print("Input audit:", dict(sorted(audit.items())))
    for audio in (False, True):
        names = sorted(k for k in scores if not audio or "A" in scores[k])
        if not names:
            continue
        print("\n%s: %d dialogues, %d gaps, %d switches" %
              ("Stereo subset" if audio else "Full corpus", len(names),
               sum(sizes[k] for k in names), sum(outcomes[k] for k in names)))
        methods = ["hold", "speaker", "W", "T", "P", "P_rot", "T+P", "T+base", "TP", "TP_lag", "TP_rot",
                   "W+T", "no_P", "mean3", "median3", "epi3", "leader3", "router3"]
        tests = [("T", "speaker"), ("T+P", "T"), ("T+P", "T+base"), ("TP", "T+P"), ("TP", "TP_lag"),
                 ("TP", "TP_rot"), ("mean3", "W+T"), ("mean3", "no_P"),
                 ("epi3", "mean3"), ("epi3", "median3"), ("router3", "leader3")]
        if audio:
            methods.extend(["A", "A_rot", "B", "B_rot", "add_A", "add_B", "no_AB",
                            "mean5", "median5", "epi5", "leader5", "router5", "pulse5", "spaced5"])
            tests.extend([("A", "A_rot"), ("B", "B_rot"), ("add_A", "mean3"),
                          ("add_B", "mean3"), ("mean5", "mean3"), ("mean5", "no_AB"),
                          ("epi5", "mean5"), ("epi5", "median5"), ("epi5", "epi3"),
                          ("router5", "leader5"), ("pulse5", "epi5"), ("pulse5", "spaced5")])
        for prefix in (["s:", "w:"] if audio else ["x:"]):
            order = ["word", "own", "timing", "paired"]
            pairs = [("own", "word"), ("timing", "own"), ("paired", "timing")]
            if audio:
                order.extend(["voice", "rotated", "both", "joint"])
                pairs.extend([("voice", "timing"), ("voice", "rotated"),
                              ("both", "voice"), ("joint", "both")])
            if prefix == "s:":
                order.extend(["clock", "energy", "change", "levels", "motion", "median", "mean", "epi",
                              "scalar", "map", "map_rot", "scalar_log", "map_log", "map_log_rot"])
                pairs.extend([("levels", "clock"), ("motion", "clock"), ("median", "clock"),
                              ("energy", "clock"), ("change", "clock"), ("median", "motion"),
                              ("epi", "median"), ("epi", "mean"),
                              ("scalar", "median"), ("map", "scalar"), ("map", "median"),
                              ("map", "map_rot"), ("scalar_log", "median"),
                              ("map_log", "scalar_log"), ("map_log", "median"),
                              ("map_log", "map_log_rot")])
            methods.extend(prefix + m for m in order)
            tests.extend((prefix + a, prefix + b) for a, b in pairs)
        if not all(set(methods) <= scores[k].keys() for k in names):
            raise ValueError("incomplete replay")
        loss = {m: np.array([scores[k][m] for k in names]) for m in methods}
        for m in methods:
            print(f"{m:12} {loss[m].mean():.7f}")
        if audio:
            print("Same-speaker, same-word ranking error (ties count half, not Brier):")
            for m in ("rank:clock", "rank:median"):
                if not all(m in scores[k] for k in names):
                    raise ValueError("no matched pairs in a dialogue")
                loss[m] = np.array([scores[k][m] for k in names])
                print(f"{m:12} {loss[m].mean():.7f}")
            tests.append(("rank:median", "rank:clock"))
        print("A minus B (negative favors A)          delta     dialogue wins  group wins")
        groups = np.array([k[:3] for k in names])
        for a, b in tests:
            delta = loss[a] - loss[b]
            wins = sum(delta[groups == g].mean() < 0 for g in np.unique(groups))
            print(f"{a:12} - {b:12}    {delta.mean():+.7f}       "
                  f"{sum(delta < 0):3}/{len(names):3}        {wins:2}/16")
        if audio:
            calls, nanos, memory = costs
            print(f"Five-peer calls: pulse={calls['pulse5']} spaced={calls['spaced5']} full={calls['epi5']}")
            for m in sorted(nanos):
                if nanos[m]:
                    print(f"{m:10} full_calls={calls[m]:5} peak_end_bytes={memory[m]:8} "
                          f"replay_ms={nanos[m] / 1e6:.3f}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="read local NXT ZIP and WAVs instead of downloading")
    parser.add_argument("--timing-only", action="store_true", help="omit stereo recordings")
    args = parser.parse_args()
    report(*collect(args.cache, args.timing_only))
