"""Compare two route estimators with the new reconstruction on identical inputs.

Run python3 -m audit.bridge_eval --workers 2 to regenerate all scores. Use
--collection uji, pendigits or screened to run a single partition, followed
by --summarize after all partitions finish. Rerunning an interrupted command
reuses complete shards of 40 recordings. --check verifies results offline.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import os
from pathlib import Path
from time import perf_counter, thread_time_ns

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import cv2
import numpy as np
from scipy.stats import binomtest

import bridge_fit
from audit.pendigits import digits, PAIRS, VIEWS
from audit.ranking import save
from audit.transfer_check import all_views, read, uji, OUT
from examples import uniform
from stress import external
from stress.evaluate import verify
from stress.render import CONDITIONS, observations

SOURCES = {"uji": ("uji_compare_raw", 2480, 20),
           "pendigits": ("pendigits_raw", 3498, 14),
           "screened": ("traversal_raw", 1253, 21)}
SEED, DRAWS, BLOCK = 529431, 4000, 40
COLUMNS = ("writer", "index", "condition", "replay", "linked", "bridge", "cpu_ns", "predictor_sha256")


def fingerprint():
    return sha256(Path(bridge_fit.__file__).read_bytes()).hexdigest()


def dataset(name):
    if name == "uji":
        yield from uji()
    elif name == "pendigits":
        for w, j, _, strokes in digits():
            yield w, j, strokes
    else:
        for w, j, strokes, selected in external.extra_jobs():
            assert selected
            yield w, j, strokes


def views(name, w, j, strokes):
    if name == "screened":
        for c, obs, target, _ in observations(w, j, strokes, True):
            yield c, obs, target
    else:
        offset = 10000 if name == "pendigits" else 0
        yield from all_views(w + offset, j, strokes)


def score(name, w, j, strokes):
    cache = {}
    for c, obs, target in views(name, w, j, strokes):
        # Standard and one of clean or noisy are identical in each recording.
        key = tuple(x.tobytes() for x in obs)
        if key not in cache:
            t = thread_time_ns()
            paths = bridge_fit.stages(*obs)
            path = paths[-1]
            elapsed = thread_time_ns() - t
            assert elapsed > 0 and np.isfinite(path).all()
            assert np.array_equal(path[[0, -1]], [obs[2][-1], obs[3][0]])
            cache[key] = [uniform(p, 101) for p in paths], elapsed
        sampled, cpu_ns = cache[key]
        ref = uniform(target, 101)
        errors = [np.linalg.norm(p - ref, axis=1).mean() for p in sampled]
        assert np.isfinite(errors).all()
        yield w, j, c, *errors, cpu_ns


def shard(task):
    name, jobs, path, digest = task
    if not path.exists():
        temp = path.with_suffix(".partial")
        with temp.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            for job in jobs:
                for row in score(name, *job):
                    writer.writerow((*row, digest))
        temp.replace(path)
    return len(jobs)


def generate(name, workers):
    start = perf_counter()
    digest = fingerprint()
    version = sha256(Path(__file__).read_bytes() + digest.encode()).hexdigest()
    folder = OUT / (".bridge_" + name + "_" + version + ".partial")
    folder.mkdir(exist_ok=True)
    jobs = list(dataset(name))
    assert len(jobs) == SOURCES[name][1]
    tasks = [(name, jobs[i:i+BLOCK], folder / f"{i}.csv", digest)
             for i in range(0, len(jobs), BLOCK)]
    n = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for size in pool.map(shard, tasks):
            n += size
            if n % (BLOCK * 5) == 0 or n == len(jobs):
                print(name, n, "of", len(jobs), "in", round(perf_counter()-start, 1),
                      "seconds", flush=True)
    assert digest == fingerprint(), "Predictor changed while scoring"
    path = OUT / f"bridge_{name}_raw.csv"
    temp = folder / "merged.csv"
    with temp.open("w", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerow(COLUMNS)
        for _, _, part, _ in tasks:
            stream.write(part.read_text())
    with temp.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = list(summarize(name, rows))
    temp.replace(path)
    for _, _, part, _ in tasks:
        part.unlink()
    folder.rmdir()
    return result


def indexed(rows):
    data = {}
    for r in rows:
        key = int(r["writer"]), int(r["index"]), r["condition"]
        assert key not in data, key
        data[key] = r
    return data


def summarize(name, rows):
    source, size, count = SOURCES[name]
    full = indexed(read(source))
    earlier = indexed(read("additional")) if name == "screened" else full
    new = indexed(rows)
    ids = sorted({key[:2] for key in full})
    conditions = CONDITIONS if name == "screened" else VIEWS
    assert len(ids) == size and len(set(w for w, _ in ids)) == count
    if name == "pendigits":
        assert set(ids) == PAIRS
    assert new.keys() == full.keys() == earlier.keys() == {
        (w, j, c) for w, j in ids for c in conditions}
    digest = fingerprint()
    assert all(r["predictor_sha256"] == digest and int(r["cpu_ns"]) > 0 for r in rows)
    assert all(abs(float(new[k]["replay"])-float(earlier[k]["proposed"])) < 1e-7 for k in new)
    for w, j in ids:
        assert new[w, j, "standard"]["bridge"] in (
            new[w, j, "clean"]["bridge"], new[w, j, "noise"]["bridge"])
    _, owner = np.unique([w for w, _ in ids], return_inverse=True)
    # Each draw resamples whole writers and recomputes the pooled recording mean.
    weights = np.random.default_rng(SEED).multinomial(count, np.full(count, 1/count), DRAWS)
    denom = weights @ np.bincount(owner)
    column = "graph_footprint" if name == "screened" else "global_fit"
    for c in conditions:
        keys = [(w, j, c) for w, j in ids]
        values = {"bridge": np.array([float(new[k]["bridge"]) for k in keys]),
                  "linked": np.array([float(new[k]["linked"]) for k in keys]),
                  "original": np.array([float(new[k]["replay"]) for k in keys]),
                  "global": np.array([float(full[k][column]) for k in keys])}
        row = dict(collection=name, condition=c, n=size, writers=count)
        for method, x in values.items():
            assert np.isfinite(x).all() and x.min() >= 0
            row[method + "_mean"] = x.mean()
            row[method + "_median"] = np.median(x)
            row[method + "_p90"] = np.quantile(x, .9)
            row[method + "_gt5"] = int((x > 5).sum())
            if method == "bridge":
                continue
            d = x - values["bridge"]
            severe = 100 * ((x > 5).astype(int) - (values["bridge"] > 5).astype(int))
            severe_boot = (weights @ np.bincount(owner, weights=severe)) / denom
            row[method + "_risk_pp"] = severe.mean()
            row[method + "_risk_lo"], row[method + "_risk_hi"] = np.quantile(severe_boot, [.025, .975])
            totals = np.bincount(owner, weights=d)
            boot = (weights @ totals) / denom
            row[method + "_gain"] = d.mean()
            row[method + "_lo"], row[method + "_hi"] = np.quantile(boot, [.025, .975])
            wins, losses = int((totals > 0).sum()), int((totals < 0).sum())
            row[method + "_wins"], row[method + "_losses"] = wins, losses
            row[method + "_ties"] = count - wins - losses
            row[method + "_sign_p"] = binomtest(wins, wins + losses).pvalue if wins + losses else 1.
        row["global_holm_p"] = ""
        yield row


def adjust(rows):
    primary = [r for r in rows if r["collection"] in ("uji", "pendigits")
               and r["condition"] in ("occlusion", "mixed")]
    assert len(primary) == 4
    high = 0.
    for rank, row in enumerate(sorted(primary, key=lambda r: r["global_sign_p"])):
        high = max(high, min(1., (4 - rank) * row["global_sign_p"]))
        row["global_holm_p"] = high


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collection", choices=tuple(SOURCES))
    mode.add_argument("--summarize", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    verify()
    assert sha256(Path(external.__file__).read_bytes()).hexdigest() == external.LOCK.read_text().strip()
    cv2.setNumThreads(1)
    rows = []
    for name in ([args.collection] if args.collection else SOURCES):
        if args.check or args.summarize:
            rows.extend(summarize(name, read("bridge_" + name + "_raw")))
        else:
            rows.extend(generate(name, args.workers))
    if not args.collection:
        adjust(rows)
        save("bridge", rows, args.check)
    for row in rows:
        print(row["collection"], row["condition"],
              *(f"{m} {row[m+'_mean']:.5f} ({row[m+'_gt5']})"
                for m in ("original", "global", "bridge")))


if __name__ == "__main__":
    main()
