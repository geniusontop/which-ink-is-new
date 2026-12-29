"""Exploratory failure ranking. Run python3 -m audit.ranking [--check].

Only frozen inferences on previously scored cases enter the comparisons.
No calibration, threshold selection, plot library or typesetting is involved.
"""
import argparse
import csv
import hashlib
from io import StringIO
import os
from pathlib import Path

for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy.stats import rankdata

from examples import length, uniform
from method import cloud_data, fast_fit, initialize, joins, orders
from recover import constraints, turns
from stress import external
from stress.evaluate import RESULTS, verify
from stress.render import observations

OUT = Path(__file__).resolve().parent / "results"
STUDIES = (("screened", "combined", 21, 1253),)
SCORES = ("overlap", "length", "curvature", "uncovered", "competition")
SEED, DRAWS = 654783, 4000


def uncovered_fraction(mask, path, radius):
    """Fraction of new pixel centers outside all fitted closed capsules."""
    y, x = np.nonzero(mask)
    if not len(x):
        return 0.0
    edges = np.diff(path, axis=0)
    q = np.column_stack((x, y))[:, None, :] - path[:-1]
    denom = np.einsum("ij,ij->i", edges, edges)
    frac = np.einsum("ijk,jk->ij", q, edges) / np.where(denom > 0, denom, 1)
    q -= np.clip(frac, 0, 1)[:, :, None] * edges
    d2 = np.einsum("ijk,ijk->ij", q, q)
    return float(np.mean(d2.min(axis=1) > radius * radius))


def total_curvature(path):
    """Sum unsigned interior turn angles in radians, ignoring zero-length edges."""
    edges = np.diff(path, axis=0)
    edges = edges[np.any(edges != 0, axis=1)]
    a, b = edges[:-1], edges[1:]
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return float(np.arctan2(np.abs(cross), (a * b).sum(axis=1)).sum())


def inference(obs):
    """Form scores without access to target, condition, writer or recorded error."""
    old, after, seed, _ = initialize(*obs)
    l, r = obs[2:]
    x, y = np.rint(uniform(seed, 101)).astype(int).T
    ok = (x >= 0) & (x < old.shape[1]) & (y >= 0) & (y < old.shape[0])
    hits = int(old[y[ok], x[ok]].sum())
    candidates = []

    def trace(route, left, right, cloud, brush):
        # Log all candidates in the frozen order search. Only excursion
        # deletions receive a shorter input than the first fitted point path.
        assert not brush
        q, cost, radius = fast_fit(route, left, right, cloud, brush)
        deletion = bool(candidates) and len(route) < len(candidates[0][0])
        rank = cost + 6 * turns(q, left, right) + 9 * joins(q, left, right)
        candidates.append((q, rank + 3 * deletion))
        return q, cost, radius

    point = orders(seed, l, r, cloud_data(old, after), trace, True)
    candidates.sort(key=lambda item: item[1])
    assert point is candidates[0][0]
    competition = 0.0
    if len(candidates) > 1:
        margin = candidates[1][1] - candidates[0][1]
        competition = 1.0 / (1.0 + margin)
    path, _, radius = fast_fit(point, l, r, constraints(old, after))
    return path, dict(overlap=hits / 101, length=length(path),
                      curvature=total_curvature(path),
                      uncovered=uncovered_fraction(after & ~old, path, radius),
                      competition=competition, candidate_count=len(candidates))


def read(path, condition, study):
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["condition"] == condition and row.get("study", study) == study:
                yield (int(row["writer"]), int(row["index"])), row


def replay(study, condition, n_writers, n):
    assert study == "screened"
    truth = dict(read(RESULTS / "additional.csv", condition, study))
    logged = dict(read(OUT / "selective_scores.csv", condition, study))
    assert len(logged) == n and truth.keys() == logged.keys()
    assert len({w for w, _ in truth}) == n_writers
    records = external.extra_jobs()
    data = []
    for w, j, strokes, flag in records:
        if (w, j) not in truth:
            continue
        views = observations(w, j, strokes, flag)
        _, obs, target, *_ = next(s for s in views if s[0] == condition)
        path, scores = inference(obs)
        err = float(np.linalg.norm(uniform(path, 101) - uniform(target, 101), axis=1).mean())
        original = float(truth.pop((w, j))["proposed"])
        assert abs(original - err) < 1e-7
        assert scores["overlap"] == int(logged.pop((w, j))["old_hits"]) / 101
        assert np.isfinite(list(scores.values())).all()
        data.append(dict(study=study, condition=condition, writer=w, index=j,
                         error_px=original, severe=int(original > 5), **scores))
    assert len(data) == n and not truth and not logged
    print(study, "replayed", n, flush=True)
    return sorted(data, key=lambda r: (r["writer"], r["index"]))


def metrics(positive, negative):
    """Tiers descend by score. Rows are draws. Ties are always handled as a block."""
    tp = positive.cumsum(axis=1)
    seen = tp + negative.cumsum(axis=1)
    precision = np.divide(tp, seen, out=np.zeros_like(tp, dtype=float), where=seen > 0)
    p, q = positive.sum(axis=1), negative.sum(axis=1)
    assert np.all(p > 0) and np.all(q > 0)
    ap = (precision * positive).sum(axis=1) / p
    # For each negative, count higher positives and half the positives tied with it.
    auc = ((tp - 0.5 * positive) * negative).sum(axis=1) / (p * q)
    return ap, auc


def evaluate(rows):
    def values(key):
        return np.array([r[key] for r in rows])

    dataset = dict(study=rows[0]["study"], condition=rows[0]["condition"])
    writers, idx = np.unique(values("writer"), return_inverse=True)
    n, nw = len(rows), len(writers)
    severe = values("severe").astype(bool)
    m = int(severe.sum())
    # Shared whole-writer bootstrap draws make the differences paired.
    draw = np.random.default_rng(SEED).multinomial(nw, np.ones(nw) / nw, DRAWS)
    weights = np.vstack([np.ones((1, nw), dtype=int), draw])
    curves, summary, baseline = [], [], {}
    for name in SCORES:
        score = values(name)
        levels, groups = np.unique(-score, return_inverse=True)
        positives = np.zeros((nw, len(levels)), dtype=float)
        negatives = np.zeros_like(positives)
        np.add.at(positives, (idx[severe], groups[severe]), 1)
        np.add.at(negatives, (idx[~severe], groups[~severe]), 1)
        # Bound peak memory even for continuous scores with many unique levels.
        ap, auc = np.concatenate([
            np.stack(metrics(w @ positives, w @ negatives), axis=1)
            for w in np.array_split(weights, 32)
        ], axis=0).T
        check = (rankdata(score)[severe].sum() - m * (m + 1) / 2) / (m * (n - m))
        assert abs(auc[0] - check) < 1e-10
        row = dict(**dataset, score=name, n=n, writers=nw, severe=m, prevalence=m/n,
                   levels=len(levels), zero=int((score == 0).sum()), draws=DRAWS, seed=SEED)
        for metric, samples in (("ap", ap), ("auroc", auc)):
            if name == "overlap":
                baseline[metric] = samples
            for field, stats in ((metric, samples), ("overlap_minus_" + metric, baseline[metric] - samples)):
                row[field] = stats[0]
                row[field + "_low"], row[field + "_high"] = np.quantile(stats[1:], [.025, .975])
        summary.append(row)
        tp = np.r_[0, positives.sum(axis=0).cumsum()].astype(int)
        flagged = tp + np.r_[0, negatives.sum(axis=0).cumsum()].astype(int)
        # One row per attainable cut, including the no-rejection endpoint.
        area = 0.0
        for i, (hits, rejected) in enumerate(zip(tp, flagged)):
            kept = n - rejected
            curves.append(dict(
                **dataset, score=name, threshold=-levels[i-1] if i else "",
                flagged=rejected, detected=hits, retained=kept, missed=m-hits,
                precision=hits/rejected if rejected else "", recall=hits/m,
                coverage=kept/n, risk=(m-hits)/kept if kept else ""))
            if i:
                area += (hits - tp[i-1]) / m * (hits / rejected)
        assert abs(area - ap[0]) < 1e-10
    return summary, curves


def save(name, rows, check):
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".17g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    path = OUT / (name + ".csv")
    if check:
        assert buf.getvalue() == path.read_text(), path
    else:
        path.write_text(buf.getvalue())
    print(name, len(rows), "rows verified" if check else "rows written")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    verify()
    path = Path(external.__file__)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == external.LOCK.read_text().strip()
    assert np.allclose(np.ravel(metrics(np.array([[1, 1]]), np.array([[0, 2]]))), (0.75, 0.75))
    assert np.allclose(np.ravel(metrics(np.array([[2]]), np.array([[3]]))), (0.4, 0.5))
    raw, summary, curves = [], [], []
    for study in STUDIES:
        data = replay(*study)
        table, cutoffs = evaluate(data)
        raw.extend(data)
        summary.extend(table)
        curves.extend(cutoffs)
    for name, rows in (("ranking_raw", raw), ("ranking", summary), ("ranking_curves", curves)):
        save(name, rows, args.check)


if __name__ == "__main__":
    main()
