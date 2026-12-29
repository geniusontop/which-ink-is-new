"""Writer-paired analysis of the DigiLeTs standard and robustness trials.

All summary statistics pool recordings. A bootstrap draw keeps every recording
of each selected writer, with multiplicity. Gains subtract the proposed score
from the reference. Degradation subtracts the proposed clean score from the
proposed stressed score, so positive values indicate worse performance.
"""

import argparse
import csv
import io
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from stress.evaluate import CONDITIONS, expected_keys, verify

RESULTS = Path(__file__).resolve().parent / "results"
METHODS = ("proposed", "cloud_order", "niels", "points")
TIMES = ("proposed_ms", "reference_ms", "niels_ms")
DRAWS = 4000
SEED = 20261228


def read_rows():
    """Enforce the complete planned selection and index matched perturbations."""
    verify()
    missing = set(expected_keys())
    groups = {name: {} for name in CONDITIONS}
    fields = ("writer", "index", "condition", *METHODS, *TIMES, "niels_status")
    with (RESULTS / "raw.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        if not set(fields) <= set(header) or len(header) != len(set(header)):
            raise ValueError("Missing or duplicate raw.csv columns")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Wrong field count at line {reader.line_num}")
            w, j, name = int(row["writer"]), int(row["index"]), row["condition"]
            key = w, j, name
            if key not in missing or name not in groups:
                raise ValueError(f"Unexpected or repeated observation {key}")
            missing.remove(key)
            status = row["niels_status"].strip()
            if not status:
                raise ValueError(f"Missing ideal-path status in {key}")
            groups[name][w, j] = (*[float(row[k]) for k in METHODS + TIMES], status != "ok")
    if missing:
        raise ValueError(f"Missing {len(missing)} observations, including {min(missing)}")
    paired = groups["clean"].keys()
    if not paired or not paired <= groups["standard"].keys():
        raise ValueError("Expected a nonempty clean subset of the standard recordings")
    for name, rows in groups.items():
        if name != "standard" and rows.keys() != paired:
            raise ValueError(f"Unpaired stress records in {name}")
    return groups


def weighted_p90(errors, owners, weights, sizes):
    """Compute exact pooled 90th percentiles without expanding repeated writers.

    At a sorted position, the counts of each writer up to that position give
    the rank in every draw by a dot product. Binary search finds the first
    cumulative count greater than each zero-based rank. Interpolate the two
    neighboring values as in numpy.quantile.
    """
    order = np.argsort(errors)
    counts = np.zeros((len(errors), weights.shape[1]), dtype=np.int32)
    counts[np.arange(len(errors)), owners[order]] = 1
    counts.cumsum(axis=0, out=counts)
    rank = 0.90 * (sizes - 1)
    floor = np.floor(rank).astype(int)
    targets = np.column_stack((floor, np.ceil(rank).astype(int)))
    left = np.zeros_like(targets)
    right = np.full_like(targets, len(order) - 1)
    while np.any(left < right):
        mid = (left + right) // 2
        total = np.einsum("ijk,ik->ij", counts[mid], weights)
        above = total > targets
        left = np.where(above, left, mid + 1)
        right = np.where(above, mid, right)
    lo, hi = errors[order[left]].T
    return lo + (rank - floor) * (hi - lo)


def bootstrap(errors, owners, n_writers):
    # Writers have identical numeric order and draws across the paired stresses.
    rng = np.random.default_rng(SEED)
    picks = rng.integers(n_writers, size=(DRAWS, n_writers))
    weights = np.zeros_like(picks, dtype=np.int32)
    np.add.at(weights, (np.arange(DRAWS)[:, None], picks), 1)
    sizes = weights @ np.bincount(owners)
    sums = np.zeros((n_writers, errors.shape[1]))
    np.add.at(sums, owners, errors)
    means = (weights @ sums) / sizes[:, None]
    p90s = np.column_stack([weighted_p90(x, owners, weights, sizes) for x in errors.T])
    return means, p90s


def difference(mean, p90, boot_mean, boot_p90):
    """Intervals on the differences of paired statistics, including the P90s."""
    ml, mh = np.quantile(boot_mean, [0.025, 0.975])
    pl, ph = np.quantile(boot_p90, [0.025, 0.975])
    return dict(
        mean_diff_px=mean,
        mean_ci_low_px=ml,
        mean_ci_high_px=mh,
        p90_diff_px=p90,
        p90_ci_low_px=pl,
        p90_ci_high_px=ph,
    )


def analyze(name, rows):
    ids = sorted(rows)
    writers, owners = np.unique([w for w, j in ids], return_inverse=True)
    values = np.array([rows[key] for key in ids])
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Invalid errors or times in {name}")
    errors = values[:, : len(METHODS)]
    times = np.median(values[:, len(METHODS) : -1], axis=0)
    niels_ok = values[:, -1] == 0
    means = errors.mean(axis=0)
    medians, p90 = np.quantile(errors, [0.5, 0.9], axis=0)
    gt1 = (errors > 1).sum(axis=0)
    gt5 = (errors > 5).sum(axis=0)
    boot_mean, boot_p90 = bootstrap(errors, owners, len(writers))
    summary, effects = [], []
    for j, method in enumerate(METHODS):
        info = dict(condition=name, method=method, n=len(ids), writers=len(writers))
        summary.append(
            dict(
                **info,
                mean_px=means[j],
                median_px=medians[j],
                p90_px=p90[j],
                n_gt1=gt1[j],
                n_gt5=gt5[j],
                median_ms=times[j] if j < len(times) else "",
                fallbacks=int((~niels_ok).sum()) if method == "niels" else 0,
            )
        )
        if j == 0:
            continue
        diff = difference(
            means[j] - means[0],
            p90[j] - p90[0],
            boot_mean[:, j] - boot_mean[:, 0],
            boot_p90[:, j] - boot_p90[:, 0],
        )
        gain = errors[:, j] - errors[:, 0]
        totals = np.bincount(owners, weights=gain)
        wins, losses = int((totals > 0).sum()), int((totals < 0).sum())
        p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
        accuracy = (
            means[0] < means[j]
            and medians[0] < medians[j]
            and p90[0] < p90[j]
            and diff["mean_ci_low_px"] > 0
            and diff["p90_ci_low_px"] > 0
        )
        tails = gt1[0] < gt1[j] and gt5[0] <= gt5[j]
        timed = j < len(times)
        speed = timed and times[0] < times[j]
        valid = niels_ok if method == "niels" else np.ones(len(ids), dtype=bool)
        effects.append(
            dict(
                **info,
                reference="proposed",
                draws=DRAWS,
                seed=SEED,
                baseline_mean_px=means[j],
                proposed_mean_px=means[0],
                reduction_percent=100 * (1 - means[0] / means[j]) if means[j] else "",
                **diff,
                proposed_wins=int((gain > 0).sum()),
                baseline_wins=int((gain < 0).sum()),
                ties=int((gain == 0).sum()),
                writer_wins=wins,
                writer_losses=losses,
                writer_ties=len(writers) - wins - losses,
                sign_p=p,
                holm_p="",
                accuracy_pass=int(accuracy),
                tails_pass=int(tails),
                speed_pass=int(speed) if timed else "",
                full_pass=int(accuracy and tails and speed) if timed else "",
                valid_cases=int(valid.sum()),
                baseline_valid_px=errors[valid, j].mean() if valid.any() else "",
                proposed_valid_px=errors[valid, 0].mean() if valid.any() else "",
            )
        )
    return summary, effects, (means[0], p90[0], boot_mean[:, 0], boot_p90[:, 0])


def tables(groups):
    summaries, effects, degradation = [], [], []
    proposed = {}
    for name in CONDITIONS:
        rows, comparisons, proposed[name] = analyze(name, groups[name])
        summaries.extend(rows)
        effects.extend(comparisons)
    family = [r for r in effects if r["method"] == "cloud_order"]
    adjusted = 0.0
    for i, row in enumerate(sorted(family, key=lambda x: x["sign_p"])):
        adjusted = max(adjusted, min(1.0, (len(family) - i) * row["sign_p"]))
        row["holm_p"] = adjusted
    clean = proposed["clean"]
    for name in CONDITIONS:
        if name in ("standard", "clean"):
            continue
        stressed = proposed[name]
        delta = difference(*(a - b for a, b in zip(stressed, clean)))
        degradation.append(
            dict(
                condition=name,
                n=len(groups[name]),
                clean_mean_px=clean[0],
                stressed_mean_px=stressed[0],
                **delta,
            )
        )
    return dict(summary=summaries, effects=effects, degradation=degradation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the existing tables")
    args = parser.parse_args()
    outputs = tables(read_rows())
    for name, rows in outputs.items():
        path = RESULTS / (name + ".csv")
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        if args.check:
            if path.read_text() != buf.getvalue():
                raise ValueError(f"Recomputed table differs from {path}")
        else:
            path.write_text(buf.getvalue())

    print("Mean path error (px), point fit minus proposed. Positive gains favor proposed.")
    print("condition       n    point     ours      gain [95% CI]        writers  Holm p    full")
    for row in outputs["effects"]:
        if row["method"] != "cloud_order":
            continue
        print(
            f"{row['condition']:<11}{row['n']:6} {row['baseline_mean_px']:8.3f}"
            f" {row['proposed_mean_px']:8.3f} {row['mean_diff_px']:8.3f}"
            f" [{row['mean_ci_low_px']:6.3f}, {row['mean_ci_high_px']:6.3f}]"
            f"   {row['writer_wins']:2}/{row['writers']:<3} {row['holm_p']:8.2g}"
            f"   {'pass' if row['full_pass'] else 'fail'}"
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required for source verification")
    main()
