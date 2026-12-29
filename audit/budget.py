"""Does the footprint improve on a second point fit with the same update cap?

From the project root after make build, run PYTHONPATH=.local:. python3 -B -m audit.budget.
Add --check to verify the stored pairs, replay predictions and recompute summaries.
Use --summarize to rebuild the tables from raw scores without retiming inference.
Each view has a shared initial fit and two branches.
The branch timings are added to that same measured prefix, with fresh mask
constraints for the footprint branch and the existing cloud for the point branch.
The two branch calls alternate order by observation. Scoring and rendering are
outside both timers. This diagnostic matches initialization and iteration caps.
It neither matches elapsed time nor establishes a hardware-independent speedup.

The main sample is the familiar-writer timing subset (eight matched records per
writer). Screened rows use all seven original views from the screened writers
(1,253 records). Never pool repeated views. Positive gain favors the footprint.
The secondary first_minus_second field is the original point error minus the
repeated point error. Both intervals resample whole writers with replacement
via stress.stats.bootstrap, retaining all recordings of each drawn writer.
"""
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import csv
import hashlib
import io
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np

from audit.geometry import OUT, select
from examples import uniform
from method import cloud_data, fast_fit, initialize, orders
from recover import constraints
from stress import external
from stress.evaluate import jobs, verify
from stress.render import CONDITIONS, observations
from stress.stats import bootstrap

RAW = OUT / "budget_raw.csv"
SUMMARY = OUT / "budget.csv"
VIEWS = {
    "main": CONDITIONS,
    "additional": CONDITIONS,
}
NAMES = {"main": "Familiar", "additional": "Screened"}
METHODS = ("points", "second", "proposed")


def references():
    """Use original matched predictions as independent sequence and score checks."""
    verify()
    src = Path(external.__file__)
    assert hashlib.sha256(src.read_bytes()).hexdigest() == external.LOCK.read_text().strip()
    pairs = {}
    for study, conditions in VIEWS.items():
        with (OUT / (study + ".csv")).open() as fp:
            for row in csv.DictReader(fp):
                if row["condition"] not in conditions:
                    continue
                key = (study, int(row["writer"]), int(row["index"]), row["condition"])
                assert key not in pairs
                pairs[key] = (float(row["points"]), float(row["proposed"]))
    assert len(pairs) == (520 + 1253) * len(CONDITIONS)
    return pairs


def views(keys=None):
    """All frozen paired observation IDs for these groups, excluding geometry changes."""
    for study, source in zip(VIEWS, (jobs, external.extra_jobs)):
        for writer, index, strokes, paired in source():
            if study == "main" and (not paired or index not in select(writer)):
                continue
            if keys is not None and (study, writer, index) not in keys:
                continue
            seq = observations(writer, index, strokes, paired)
            for condition, obs, target, *_ in seq:
                yield (study, writer, index, condition), obs, target


def evaluate(obs, target, flip):
    """Reset optimizer damping for each branch, without changing traversal."""
    _, _, left, right = obs
    start = perf_counter_ns()
    b, a, seed, _ = initialize(*obs)
    cloud = cloud_data(b, a)
    point = orders(seed, left, right, cloud, fast_fit, True)
    prefix_ns = perf_counter_ns() - start
    point.setflags(write=False)
    paths = {"points": point}
    extra = {}
    for brush in ((True, False) if flip else (False, True)):
        t = perf_counter_ns()
        data = constraints(b, a) if brush else cloud
        path, _, _ = fast_fit(point, left, right, data, brush)
        elapsed = perf_counter_ns() - t
        key = "proposed" if brush else "second"
        paths[key] = path
        extra[key] = elapsed
    assert paths["second"].shape == paths["proposed"].shape
    truth = uniform(target, 101)
    scores = {}
    for key in METHODS:
        path = paths[key]
        assert np.isfinite(path).all() and np.array_equal(path[[0, -1]], [left[-1], right[0]])
        scores[key] = np.linalg.norm(uniform(path, 101) - truth, axis=1).mean()
    return scores, (prefix_ns, extra["second"], extra["proposed"])


def infer():
    refs = references()
    start = perf_counter()
    temp = RAW.with_suffix(".partial")
    with temp.open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        # The first and proposed scores are independently stored in each study.
        out.writerow(("study", "writer", "index", "condition", "second", "prefix_ns",
                      "extra_second_ns", "extra_proposed_ns"))
        for i, (key, obs, target) in enumerate(views()):
            scores, timing = evaluate(obs, target, i % 2)
            assert np.allclose([scores["points"], scores["proposed"]], refs.pop(key),
                               atol=1e-7, rtol=0), key
            out.writerow((*key, scores["second"], *timing))
            if (i+1) % 1500 == 0:
                print(i+1, key[0], round(perf_counter()-start, 1), "s", flush=True)
    assert not refs
    temp.replace(RAW)


def groups(replay):
    refs = references()
    data = {(s, c): [] for s in VIEWS for c in VIEWS[s]}
    with RAW.open() as f:
        for row in csv.DictReader(f):
            s, w, j, c = row["study"], int(row["writer"]), int(row["index"]), row["condition"]
            first, proposed = refs.pop((s, w, j, c))
            second = float(row["second"])
            t = int(row["prefix_ns"])
            dt = int(row["extra_second_ns"])
            db = int(row["extra_proposed_ns"])
            assert min(t, dt, db) > 0 and second >= 0 and np.isfinite(second)
            data[s, c].append((w, j, first, second, proposed, t, t+dt, t+db))
    assert not refs
    if replay:
        # Re-run the largest second-fit error in each table row.
        samples = {}
        for (s, c), rows in data.items():
            w, j, *metrics = max(rows, key=lambda r: r[3])
            samples[s, w, j, c] = metrics[:3]
        for key, obs, target in views({k[:3] for k in samples}):
            if key in samples:
                scores, _ = evaluate(obs, target, False)
                assert np.allclose([scores[m] for m in METHODS], samples.pop(key), atol=1e-7, rtol=0)
        assert not samples
    return data


def summarize(data):
    result = []
    for (study, condition), rows in data.items():
        array = np.array(sorted(rows))
        n = len(array)
        assert n == {"main": 520, "additional": 1253}[study]
        writers, ids = np.unique(array[:, 0], return_inverse=True)
        assert len(writers) == {"main": 65, "additional": 21}[study]
        err, ms = array[:, 2:5], array[:, 5:8] * 1e-6
        means, p90 = bootstrap(err, ids, len(writers))
        r = dict(study=study, condition=condition, n=n, writers=len(writers))
        for k, m in enumerate(METHODS):
            r[m] = err[:, k].mean()
            r[m+"_median"] = np.median(err[:, k])
            r[m+"_p90"] = np.quantile(err[:, k], .9)
            r[m+"_gt5"] = int((err[:, k] > 5).sum())
            r[m+"_ms"] = np.median(ms[:, k])
        diff = err[:, 1] - err[:, 2]
        r["gain"] = diff.mean()
        r["low"], r["high"] = np.quantile(means[:, 1]-means[:, 2], [.025, .975])
        r["p90_low"], r["p90_high"] = np.quantile(p90[:, 1]-p90[:, 2], [.025, .975])
        r["first_minus_second"] = (err[:, 0] - err[:, 1]).mean()
        r["extra_point_low"], r["extra_point_high"] = np.quantile(
            means[:, 0]-means[:, 1], [.025, .975])
        r["proposed_wins"] = int((diff > 0).sum())
        r["second_wins"] = int((diff < 0).sum())
        result.append(r)
    return result




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    check = args.check
    if not check and not args.summarize:
        infer()
    rows = summarize(groups(check))
    out = io.StringIO()
    sink = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    sink.writeheader()
    sink.writerows(rows)
    for path, content in ((SUMMARY, out.getvalue()),):
        if check:
            assert path.read_text() == content, path
        else:
            path.write_text(content)
    print("Checked 12,411 paired views across 14 group-condition rows.", flush=True)


if __name__ == "__main__":
    main()
