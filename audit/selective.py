"""Apply one earlier-ink rejection threshold, without refitting the estimator."""
import argparse
import csv
import hashlib
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from audit.bound import crossings
from audit.masks_risk import risk_scores
from stress import external
from stress.evaluate import RESULTS, jobs, verify
from stress.render import observations


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SOURCES = {
    "development": (RESULTS / "raw.csv", 65, {"combined": 4030}),
    "screened": (RESULTS / "additional.csv", 21, {"standard": 1253, "occlusion": 1253, "combined": 1253}),
}
DRAWS, RNG = 4000, 654783


def score_inputs(study):
    """Record only observable quantities before computing a cut or looking up error."""
    jobs_iter = {"development": jobs, "screened": external.extra_jobs}
    conditions = SOURCES[study][2]
    for w, j, strokes, flag in jobs_iter[study]():
        if study == "development" and not flag:
            continue
        views = observations(w, j, strokes, flag)
        for c, obs, target, *_ in views:
            if c not in conditions:
                continue
            disconnected, _, fraction = risk_scores(obs)
            hits = round(fraction * 101)
            assert hits / 101 == fraction and 0 <= hits <= 101
            yield (w, j, c), (hits, disconnected), target


def measure(study):
    # Reference paths are used only to describe errors after the decision.
    scores, paths = {}, {}
    for key, observation, trace in score_inputs(study):
        assert key not in scores
        scores[key] = observation
        paths[key[:2]] = trace
    _, writers, sizes = SOURCES[study]
    assert len({k[0] for k in scores}) == writers
    for c, expected in sizes.items():
        assert sum(k[2] == c for k in scores) == expected
    return scores, paths


def join(study, scores, paths, cutoff):
    path, _, sizes = SOURCES[study]
    rows = {c: [] for c in sizes}
    errors = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            w, j, c = int(r["writer"]), int(r["index"]), r["condition"]
            if c not in sizes:
                continue
            hits, broken = scores.pop((w, j, c))
            if "disconnected" in r:
                assert broken == bool(int(r["disconnected"]))
            retained = hits < cutoff
            y = float(r["proposed"])
            assert np.isfinite(y) and y >= 0
            errors[w, j, c] = y
            crossing = ""
            if y > 5:
                crossing = int(next(crossings(paths[w, j]), None) is not None)
            rows[c].append(dict(study=study, writer=w, index=j, condition=c, old_hits=hits,
                                retained=int(retained), disconnected=int(broken),
                                severe_crossing=crossing))
    assert not scores
    return rows, errors


def roc(idx, hits, bad, weights):
    """AUC with half credit for ties, indexed by the two writers in each pair."""
    n = weights.shape[1]
    p = np.bincount(idx[bad], minlength=n)
    q = np.bincount(idx[~bad], minlength=n)
    wins = np.zeros((n, n))
    for j in range(n):
        negatives = np.sort(hits[(idx == j) & ~bad])
        a = np.searchsorted(negatives, hits[bad], side="left")
        b = np.searchsorted(negatives, hits[bad], side="right")
        wins[:, j] = np.bincount(idx[bad], (a + b) / 2, minlength=n)
    m = bad.sum()
    auc = (rankdata(hits)[bad].sum() - m * (m + 1) / 2) / (m * (len(idx) - m))
    assert abs(wins.sum() / (p.sum() * q.sum()) - auc) < 1e-10
    pairs = (weights @ p) * (weights @ q)
    valid = pairs > 0
    values = (weights @ wins * weights).sum(axis=1)
    lo, hi = np.quantile(values[valid] / pairs[valid], [0.025, 0.975])
    return dict(auroc=auc, auroc_low=lo, auroc_high=hi, auroc_draws=valid.sum())


def analyze(study, c, group, cutoff, errors):
    def col(k):
        return np.array([r[k] for r in group])

    keys, idx = np.unique(col("writer"), return_inverse=True)
    n = len(keys)
    assert n == SOURCES[study][1]
    hits = col("old_hits")
    keep = hits < cutoff
    assert np.array_equal(keep, col("retained")) and 0 < keep.sum() < len(group)
    y = np.array([errors[r["writer"], r["index"], c] for r in group])
    bad = y > 5
    assert 0 < bad.sum() < len(group)
    removed = ~keep
    result = dict(study=study, condition=c, writers=n, n=len(y), cutoff_hits=cutoff,
                  threshold=cutoff / 101, ties=(hits == cutoff).sum(), retained=keep.sum(),
                  rejected=removed.sum(), full_severe=bad.sum(), retained_severe=bad[keep].sum(),
                  rejected_severe=bad[removed].sum(), rejected_risk=bad[removed].mean(),
                  rejected_mean_px=y[removed].mean(),
                  retained_severe_crossings=sum(r["severe_crossing"] == 1 and r["retained"] == 1
                                                for r in group),
                  retained_severe_breaks=(bad & keep & col("disconnected").astype(bool)).sum())
    # Each draw resamples whole writers once and uses identical multiplicities
    # for full and selected means. The source cutoff remains fixed throughout.
    weights = np.random.default_rng(RNG).multinomial(n, np.ones(n) / n, DRAWS)
    all_weights = np.vstack((np.ones((1, n), dtype=int), weights))

    def weighted(v):
        return all_weights @ np.bincount(idx, weights=v, minlength=n)

    full = weighted(np.ones(len(y)))
    selected = weighted(keep)
    assert np.all(selected > 0)
    rate, sel_rate = weighted(bad) / full, weighted(bad & keep) / selected
    mean, sel_mean = weighted(y) / full, weighted(y * keep) / selected
    for field, values in (("coverage", selected / full), ("full_risk", rate),
                          ("retained_risk", sel_rate), ("risk_reduction", rate - sel_rate),
                          ("full_mean_px", mean), ("retained_mean_px", sel_mean),
                          ("mean_reduction_px", mean - sel_mean)):
        result[field] = values[0]
        result[field + "_low"], result[field + "_high"] = np.quantile(values[1:], [.025, .975])
    assert np.isclose(result["retained_mean_px"], y[keep].mean())
    result.update(roc(idx, hits, bad, weights))
    return result


def run():
    verify()
    path = Path(external.__file__)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == external.LOCK.read_text().strip()
    # Construct the threshold from development inputs alone. The lower order
    # statistic is consistent with the earlier within-condition analysis.
    scores, paths = measure("development")
    cutoff = int(np.quantile([r[0] for r in scores.values()], .90, method="lower"))
    print("Cutoff, hits of 101", cutoff, flush=True)
    raw, summary = [], []
    for study in SOURCES:
        if study != "development":
            scores, paths = measure(study)
        groups, errors = join(study, scores, paths, cutoff)
        for c, group in groups.items():
            raw.extend(group)
            row = analyze(study, c, group, cutoff, errors)
            print(study, c, "retained", row["retained"], "of", row["n"],
                  "severe", row["retained_severe"], "of", row["full_severe"], flush=True)
            summary.append(row)
    return raw, summary


def encode(rows):
    s = StringIO()
    w = csv.DictWriter(s, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: f"{v:.9f}" if isinstance(v, (float, np.floating)) else v
                    for k, v in r.items()})
    return s.getvalue()




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw, summary = run()
    outputs = {OUT / "selective_scores.csv": encode(raw),
               OUT / "selective.csv": encode(summary)}
    for path, content in outputs.items():
        if args.check:
            assert path.read_text() == content, path
        else:
            path.write_text(content)
        print(path.name, "verified" if args.check else "written")


if __name__ == "__main__":
    main()
