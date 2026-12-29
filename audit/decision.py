"""Rebuild the original DigiLeTs decision breakdown from saved paired scores.

Run python3 -m audit.decision to write results/decision.csv. Use --check to
verify it offline. The primary comparator is cloud_order. Positive gains favor
the proposed method. Sign tests are reported separately from the pass rules.
"""
import argparse
import csv
import io
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "stress" / "results"
TARGET = ROOT / "results" / "decision.csv"
CONDITIONS = ("standard", "clean", "pressure", "noise", "shift", "occlusion", "combined")
DRAWS, SEED = 4000, 20261228


def read_scores(file, screened):
    """Check paired IDs and writer coverage without downloading handwriting."""
    groups = {c: {} for c in CONDITIONS}
    with (SOURCE / file).open(newline="") as fp:
        for r in csv.DictReader(fp):
            data = groups[r["condition"]]
            key = int(r["writer"]), int(r["index"])
            assert key not in data
            data[key] = tuple(float(r[k]) for k in
                              ("cloud_order", "proposed", "reference_ms", "proposed_ms"))
    standard = groups["standard"].keys()
    ids = groups["clean"].keys()
    assert all(groups[c].keys() == ids for c in CONDITIONS[1:])
    if screened:
        assert len(ids) == 1253 and ids == standard
        assert len({(w, j // 5) for w, j in ids}) == len(ids)
    else:
        writers = {w for w, _ in standard}
        assert standard == {(w, j) for w in writers for j in range(310)}
        assert ids == {(w, 5 * k + j) for w in writers
                       for k, j in enumerate(np.random.default_rng([779262, w]).integers(5, size=62))}
    return groups


def intervals(errors, owners, writers):
    """Resample complete writers, preserving unequal recording counts.

    Traverse each pooled error distribution in increasing order. Cumulative
    multiplicities give the two order statistics for the interpolated P90.
    This calculation is independent of the frozen stress.stats implementation.
    """
    draws = np.random.default_rng(SEED).integers(writers, size=(DRAWS, writers))
    weights = np.stack([np.bincount(row, minlength=writers) for row in draws]).astype(np.int32)
    sizes = weights @ np.bincount(owners)
    totals = np.bincount(owners, weights=errors[:, 0] - errors[:, 1])
    mean_gain = (weights @ totals) / sizes
    ranks = 0.9 * (sizes - 1)
    lower = np.floor(ranks).astype(int)
    targets = np.column_stack((lower, np.ceil(ranks).astype(int)))
    p90 = np.empty((DRAWS, 2))
    for col, values in enumerate(errors.T):
        order = np.argsort(values)
        sorted_values, who = values[order], owners[order]
        for start in range(0, DRAWS, 32):
            batch = weights[start:start + 32, who]
            batch.cumsum(axis=1, out=batch)
            for i, counts in enumerate(batch, start):
                lo, hi = sorted_values[counts.searchsorted(targets[i], side="right")]
                p90[i, col] = lo + (ranks[i] - lower[i]) * (hi - lo)
    for i in (0, DRAWS - 1):
        pooled = errors.repeat(weights[i, owners], axis=0)
        np.testing.assert_allclose(p90[i], np.quantile(pooled, .9, axis=0))
    return np.quantile([mean_gain, p90[:, 0] - p90[:, 1]], [.025, .975], axis=1)


def compute(group, condition, records):
    keys = sorted(records)
    writers, owners = np.unique([w for w, _ in keys], return_inverse=True)
    assert len(writers) == (65 if group == "familiar" else 21)
    values = np.array([records[key] for key in keys])
    assert np.isfinite(values).all() and values.min() >= 0
    e = values[:, :2]
    row = dict(group=group, condition=condition, n=len(e), writers=len(writers))
    metrics = dict(mean=e.mean(axis=0), median=np.median(e, axis=0),
                   p90=np.quantile(e, .9, axis=0), gt1=(e > 1).sum(axis=0),
                   gt5=(e > 5).sum(axis=0), ms=np.median(values[:, 2:], axis=0))
    for name, (ref, ours) in metrics.items():
        row["ref_" + name], row["proposed_" + name] = ref, ours
    bounds = intervals(e, owners, len(writers))
    for name, (lo, hi) in zip(("mean", "p90"), bounds.T):
        row[name + "_gain"] = metrics[name][0] - metrics[name][1]
        row[name + "_lo"], row[name + "_hi"] = lo, hi
    totals = np.bincount(owners, weights=e[:, 0] - e[:, 1])
    wins, losses = int((totals > 0).sum()), int((totals < 0).sum())
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.
    row.update(writer_wins=wins, writer_losses=losses, writer_ties=len(writers) - wins - losses,
               sign_p=p, holm_p=None)
    for name in ("mean", "median", "p90"):
        row[name + "_pass"] = int(metrics[name][1] < metrics[name][0])
    for name in ("mean", "p90"):
        row[name + "_ci_pass"] = int(row[name + "_lo"] > 0)
    row["gt1_pass"] = int(row["proposed_gt1"] < row["ref_gt1"])
    row["gt5_pass"] = int(row["proposed_gt5"] <= row["ref_gt5"])
    row["accuracy_pass"] = int(all(row[k + "_pass"] for k in
                                   ("mean", "median", "p90", "mean_ci", "p90_ci")))
    row["tails_pass"] = row["gt1_pass"] * row["gt5_pass"]
    row["speed_pass"] = int(row["proposed_ms"] < row["ref_ms"])
    row["full_pass"] = row["accuracy_pass"] * row["tails_pass"] * row["speed_pass"]
    return row


def family(group, file, effects):
    rows = [compute(group, c, scores)
            for c, scores in read_scores(file, group == "screened").items()]
    adjusted = 0.
    for i, row in enumerate(sorted(rows, key=lambda r: r["sign_p"])):
        adjusted = min(1., max(adjusted, (len(rows) - i) * row["sign_p"]))
        row["holm_p"] = adjusted
    with (SOURCE / effects).open(newline="") as fp:
        saved = {s["condition"]: s for s in csv.DictReader(fp) if s["method"] == "cloud_order"}
    assert set(saved) == set(CONDITIONS)
    for row in rows:
        s = saved[row["condition"]]
        assert int(s["draws"]) == DRAWS and int(s["seed"]) == SEED
        for k in ("n", "writers", "writer_wins", "writer_losses", "writer_ties",
                  "accuracy_pass", "tails_pass", "speed_pass", "full_pass"):
            assert row[k] == int(s[k]), (group, row["condition"], k)
        for k in ("sign_p", "holm_p"):
            np.testing.assert_allclose(row[k], float(s[k]), atol=0, rtol=1e-12)
        for m in ("mean", "p90"):
            for a, b in (("gain", "diff_px"), ("lo", "ci_low_px"), ("hi", "ci_high_px")):
                np.testing.assert_allclose(row[m + "_" + a], float(s[m + "_" + b]),
                                           rtol=1e-12, atol=1e-12)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Keep assertions enabled for score verification.")
    rows = family("familiar", "raw.csv", "effects.csv")
    rows += family("screened", "additional.csv", "additional_effects.csv")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    if args.check:
        assert buf.getvalue() == TARGET.read_text(), f"Recomputed table differs from {TARGET}"
    else:
        TARGET.write_text(buf.getvalue())
    for group in ("familiar", "screened"):
        passed = sum(row["full_pass"] for row in rows if row["group"] == group)
        print(f"{group}  {passed}/{len(CONDITIONS)} conditions meet the full criterion")


if __name__ == "__main__":
    main()
