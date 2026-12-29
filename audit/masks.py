"""Measure mask and registration performance, then stratify frozen path errors.

Usage from the project root after make build with .local available:
    python3 -m audit.masks
    python3 -m audit.masks --check
"""
import argparse
import csv
from io import StringIO
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import rankdata

from examples import example, length, uniform
from method import initialize, persistence, reconstruct
from stress.evaluate import CONDITIONS, RESULTS, jobs, verify
from stress.render import OFFSET, observations, translate

HERE = Path(__file__).resolve().parent / "results"
SHIFTS = ((2, 0), (-2, 0), (0, 2), (0, -2))


def inspect_ink(before, after, left):
    """Observe the frozen function at return without patching it or its source."""
    state = {}

    def capture(frame, event, _):
        if event == "return" and frame.f_code is persistence.__code__:
            state.update(frame.f_locals)

    previous = sys.getprofile()
    try:
        sys.setprofile(capture)
        b, a = persistence(before, after, left)
    finally:
        sys.setprofile(previous)
    # Independent union of shifted input arrays. Out-of-frame preimages
    # could explain an observation and are treated as possibly old ink.
    if state["envelope"] is None:
        chosen, admitted, envelope = (0, 0), {(0, 0)}, before
    else:
        radius = state["N"]
        chosen = (state["ix"] - radius, state["iy"] - radius)
        admitted = {(x - radius, y - radius) for y, x in np.argwhere(state["keep"])}
        assert chosen in admitted
        padded = np.pad(before, radius, constant_values=True)
        envelope = np.zeros_like(after)
        h, w = after.shape
        for dx, dy in admitted:
            y, x = radius - dy, radius - dx
            envelope |= padded[y : y + h, x : x + w]
        assert np.array_equal(envelope, state["envelope"])
        assert np.array_equal(translate(before, *chosen), state["old"])
    early = after & ~envelope
    final = a & ~b
    assert np.array_equal(state["accepted"], final)
    assert not np.any(final & ~early)
    return chosen, admitted, early, final


def geometry(trace, clean_old):
    """Post hoc ground-truth descriptors. Never used for confidence or fitting."""
    # Strict crossing excludes tangency, shared vertices and collinear overlap.
    a, b = trace[:-1], trace[1:]
    i, j = np.triu_indices(len(a), 2)

    def side(p, q, r):
        u, v = q - p, r - p
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    def opposite(i, j):
        return side(a[i], b[i], a[j]) * side(a[i], b[i], b[j]) < 0

    crossing = np.any(opposite(i, j) & opposite(j, i))
    q = uniform(trace, 101)
    arc = np.linspace(0, length(trace), len(q))
    # Detect returns to a nearby point after a nontrivial excursion.
    revisit = np.any((pdist(q) <= 2.5) & (pdist(arc[:, None]) >= 20))
    x, y = np.rint(q[arc >= 6]).astype(int).T
    contact = np.mean(clean_old[y, x]) >= 0.1
    return dict(crossing=crossing, revisit=revisit, old_contact=contact)


def anchor_distance(final, left, right):
    """Observable gap in support near either end, with no labels or targets."""
    y, x = np.nonzero(final)
    if not len(x):
        return float("inf")
    return float(max(np.sqrt(((x - u) ** 2 + (y - v) ** 2).min())
                     for u, v in (left[-1], right[0])))


def labels(w, j, strokes, samples):
    # Match width to the evaluation condition. The hidden motion is unchanged.
    if "clean" in samples:
        clean, trace = samples["clean"][:2]
    elif not samples["standard"][2]["noisy"]:
        clean, trace = samples["standard"][:2]
    else:
        clean, trace = example((w + OFFSET, j, [q[:, :2].copy() for q in strokes]))
    assert np.array_equal(trace, samples["standard"][1])
    b, a = clean[:2]
    additions = a & ~b
    shape = geometry(trace, b)
    offset = (0, 0)
    visible = pressure = None
    if "pressure" in samples:
        bp, ap = samples["pressure"][0][:2]
        pressure = ap & ~bp
        # Independently recover the exact shift sign and missing disk.
        rng = np.random.default_rng([761030, w, j])
        dx, dy = SHIFTS[rng.integers(4)]
        assert np.array_equal(translate(b, dx, dy), samples["shift"][0][0])
        offset = (-dx, -dy)
        fresh = np.argwhere(additions)
        cy, cx = fresh[rng.integers(len(fresh))] if len(fresh) else (64, 64)
        y, x = np.ogrid[:128, :128]
        visible = (y - cy) ** 2 + (x - cx) ** 2 > 64
        assert np.array_equal(samples["occlusion"][0][1], a & visible)
        assert np.array_equal(samples["occlusion"][0][0], b & visible)
    for c, (obs, path, _) in samples.items():
        assert np.array_equal(path, trace)
        target = pressure if c in ("pressure", "combined") else additions
        true_delta = offset if c in ("shift", "combined") else (0, 0)
        view = visible if c in ("occlusion", "combined") else None
        yield c, obs, trace, shape, target, true_delta, view


def count_pixels(truth, estimate):
    return (np.count_nonzero(truth & estimate), np.count_nonzero(~truth & estimate),
            np.count_nonzero(truth & ~estimate))


def large_case(record, obs, trace, final):
    """Re-run every processing stage for the largest error per condition."""
    b, a, seed, disconnected = initialize(*obs)
    assert np.array_equal(a & ~b, final)
    assert disconnected == record["disconnected"]
    pred, point, _ = reconstruct(seed, b, a, *obs[2:])
    target = uniform(trace, 101)
    row = dict(writer=record["writer"], index=record["index"], condition=record["condition"],
               true_length=length(trace), disconnected=int(disconnected),
               correct_registration=int(record["correct"]), size=record["size"],
               max_anchor_distance=record["risk"])
    for label, curve in (("seed", seed), ("point", point), ("pred", pred)):
        q = uniform(curve, 101)
        x, y = np.rint(q).astype(int).T
        inside = (x >= 0) & (x < 128) & (y >= 0) & (y < 128)
        row[label + "_length"] = length(curve)
        row[label + "_error"] = np.linalg.norm(q - target, axis=1).mean()
        row[label + "_old_of_101"] = np.count_nonzero(b[y[inside], x[inside]])
        row[label + "_new_of_101"] = np.count_nonzero(final[y[inside], x[inside]])
    assert abs(row["pred_error"] - record["error"]) < 1e-7
    return row


def compute():
    verify()
    start = perf_counter()
    with (RESULTS / "raw.csv").open() as f:
        rows = {(int(r["writer"]), int(r["index"]), r["condition"]): r
                for r in csv.DictReader(f)}
    assert len(rows) == 44330
    largest = {max((k for k in rows if k[2] == c), key=lambda k: float(rows[k]["proposed"]))
               for c in CONDITIONS}
    focus = []
    out = {c: [] for c in CONDITIONS}
    for i, (w, j, strokes, selected) in enumerate(jobs(), 1):
        samples = {c: (o, t, m) for c, o, t, m in observations(w, j, strokes, selected)}
        for c, obs, path, shape, target, delta, visible in labels(w, j, strokes, samples):
            original = rows.pop((w, j, c))
            chosen, admitted, early, final = inspect_ink(*obs[:3])
            if visible is not None:
                assert not (early & ~visible).any()
            record = dict(writer=w, index=j, condition=c, **shape,
                          error=float(original["proposed"]),
                          reference=float(original["cloud_order"]),
                          disconnected=bool(int(original["disconnected"])),
                          correct=chosen == delta, retained=delta in admitted,
                          size=len(admitted), shift_error=float(np.hypot(
                              chosen[0] - delta[0], chosen[1] - delta[1])),
                          early=count_pixels(target, early),
                          final=count_pixels(target, final),
                          risk=anchor_distance(final, *obs[2:]))
            if visible is not None:
                record["early_visible"] = count_pixels(target & visible, early)
                record["final_visible"] = count_pixels(target & visible, final)
            if (w, j, c) in largest:
                focus.append(large_case(record, obs, path, final))
            out[c].append(record)
        if i % 2000 == 0:
            print(i, "recordings,", round(perf_counter() - start, 1), "s", flush=True)
    assert not rows and len(focus) == len(CONDITIONS)
    print("Audited 44,330 views in", round(perf_counter() - start, 1), "s", flush=True)
    return out, focus


def summarize(groups, focus):
    registration, pixel, severe, rank = [], [], [], []
    for condition, records in groups.items():
        n = len(records)
        assert n == (20150 if condition == "standard" else 4030)

        def values(key):
            return np.asarray([r[key] for r in records])

        def total(key):
            return int(values(key).sum())

        size = values("size")
        error = values("error")
        bad = error > 5
        ref_bad = values("reference") > 5
        registration.append(dict(
            condition=condition, n=n, correct=total("correct"), included=total("retained"),
            exact_rate=values("correct").mean(), inclusion_rate=values("retained").mean(),
            mean_error_px=values("shift_error").mean(), multiple=(size > 1).sum(),
            mean_size=size.mean(), max_size=size.max()))
        for stage in ("early", "final", "early_visible", "final_visible"):
            if stage not in records[0]:
                continue
            tp, fp, fn = values(stage).sum(axis=0)
            pixel.append(dict(
                condition=condition, stage=stage, n=n, tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp), recall=tp / (tp + fn),
                f1=2 * tp / (2 * tp + fp + fn), iou=tp / (tp + fp + fn)))
        tags = {k: values(k) for k in ("crossing", "revisit", "old_contact", "disconnected")}
        tags["wrong_shift"] = ~values("correct")
        tags["multiple"] = size > 1
        for name, flag in tags.items():
            for present, keep in ((1, flag), (0, ~flag)):
                severe.append(dict(
                    condition=condition, descriptor=name, present=present,
                    n=keep.sum(), over5=bad[keep].sum(),
                    rate=bad[keep].mean() if keep.any() else "",
                    mean_px=error[keep].mean() if keep.any() else "",
                    ours_only=(bad & ~ref_bad & keep).sum(),
                    reference_only=(ref_bad & ~bad & keep).sum(),
                    both=(ref_bad & bad & keep).sum()))
        # Average ranks give half credit for risk ties. The inclusive cut at
        # the empirical 90th percentile includes all ties at the boundary.
        risk = values("risk")
        m = bad.sum()
        auc = (rankdata(risk)[bad].sum() - m * (m + 1) / 2) / (m * (n - m))
        threshold = np.quantile(risk, 0.9, method="lower")
        high = risk >= threshold
        rank.append(dict(
            condition=condition, n=n, over5=m, no_additions=np.isinf(risk).sum(),
            auroc=auc, cutoff_px=threshold, flagged=high.sum(),
            flagged_over5=bad[high].sum(), flagged_rate=bad[high].mean(),
            remaining=(~high).sum(), remaining_over5=bad[~high].sum(),
            remaining_rate=bad[~high].mean()))
    return dict(registration=registration, pixel=pixel, severe=severe, risk=rank,
                worst=sorted(focus, key=lambda row: CONDITIONS.index(row["condition"])))


def write(name, rows, check):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.8f}" if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    path = HERE / ("masks_" + name + ".csv")
    if check:
        assert path.read_text() == stream.getvalue(), path
    else:
        path.write_text(stream.getvalue())
    print(name, len(rows), "rows", "verified" if check else "saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    HERE.mkdir(exist_ok=True)
    for name, table in summarize(*compute()).items():
        write(name, table, args.check)
