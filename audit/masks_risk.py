"""Compare two observable risk scores on the separate 21-writer sample."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from audit.masks import HERE, anchor_distance, write
from examples import uniform
from method import initialize
from stress import external
from stress.evaluate import CONDITIONS, RESULTS, verify
from stress.render import observations


def risk_scores(obs):
    """Use only the inference inputs. No access to target, errors or condition."""
    old, after, seed, disconnected = initialize(*obs)
    x, y = np.rint(uniform(seed, 101)).astype(int).T
    inside = (x >= 0) & (y >= 0) & (x < old.shape[1]) & (y < old.shape[0])
    old_fraction = np.count_nonzero(old[y[inside], x[inside]]) / 101
    gap = anchor_distance(after & ~old, *obs[2:])
    return disconnected, gap, old_fraction


def interval(writer, risk, severe):
    # AUC is the probability of ranking a severe error above a non-severe one,
    # counting ties at half credit. Resample participants with all their records.
    _, labels = np.unique(writer, return_inverse=True)
    n = labels.max() + 1
    assert n == 21
    positive = np.bincount(labels[severe], minlength=n)
    negative = np.bincount(labels[~severe], minlength=n)
    wins = np.zeros((n, n))
    for j in range(n):
        reference = np.sort(risk[(labels == j) & ~severe])
        left = np.searchsorted(reference, risk[severe], side="left")
        right = np.searchsorted(reference, risk[severe], side="right")
        wins[:, j] = np.bincount(labels[severe], (left + right) * 0.5, minlength=n)
    m = severe.sum()
    auc = wins.sum() / (positive.sum() * negative.sum())
    direct = (rankdata(risk)[severe].sum() - m * (m + 1) / 2) / (m * (len(risk) - m))
    assert abs(auc - direct) < 1e-10
    weights = np.random.default_rng(654783).multinomial(n, np.ones(n) / n, 4000)
    pairs = (weights @ positive) * (weights @ negative)
    values = (weights @ wins * weights).sum(axis=1)
    valid = pairs > 0
    lo, hi = np.quantile(values[valid] / pairs[valid], [0.025, 0.975])
    return dict(auroc=auc, ci_low=lo, ci_high=hi, valid_bootstraps=valid.sum())


def compute():
    verify()
    assert external.LOCK.read_text().strip() == hashlib.sha256(Path(external.__file__).read_bytes()).hexdigest()
    with (RESULTS / "additional.csv").open() as f:
        rows = {(int(r["writer"]), int(r["index"]), r["condition"]): r for r in csv.DictReader(f)}
    assert len(rows) == 1253 * 7
    groups = {c: [] for c in CONDITIONS}
    for w, j, strokes, selected in external.extra_jobs():
        for c, obs, _, _ in observations(w, j, strokes, selected):
            disconnected, gap, old_fraction = risk_scores(obs)
            baseline = rows.pop((w, j, c))
            assert bool(int(baseline["disconnected"])) == disconnected
            groups[c].append((w, float(baseline["proposed"]), gap, old_fraction))
    assert not rows
    result = []
    for c, records in groups.items():
        writer, error, gap, old_fraction = np.asarray(records).T
        assert len(writer) == 1253
        bad = error > 5
        for name, score in (("anchor", gap), ("old", old_fraction)):
            cutoff = np.quantile(score, 0.9, method="lower")
            high = score >= cutoff
            result.append(dict(
                condition=c, score=name, n=len(bad), over5=bad.sum(),
                **interval(writer, score, bad),
                cutoff=cutoff, flagged=high.sum(), flagged_over5=bad[high].sum(),
                flagged_rate=bad[high].mean(), remaining=(~high).sum(),
                remaining_over5=bad[~high].sum(), remaining_rate=bad[~high].mean()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    HERE.mkdir(exist_ok=True)
    write("risk_extra", compute(), args.check)
