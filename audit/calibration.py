"""Fixed tablet calibration on the 1,253 previously screened DigiLeTs records.

From project root after make build, run PYTHONPATH=.local:. python3 -B -m audit.calibration.
Use --check to validate tables, replay the paired clean predictions and replay
all branches on selected examples. Neither mode changes any earlier scores.

Both designs render at 96 pixels per tablet unit in a 128-square sensor.
The paired design repeats scale.fixed, including legacy context timing.
The native design selects the gap using arc length and fixed sensor margins.
Its two context samples on each side are 1.25 and 2.5 sensor pixels from the
boundary along the stroke. A 2.5-pixel margin fits both sides even at the
largest gap fraction on the shortest selected stroke. After observation
generation, a scale ratio (full rotated span / 99) is used only for reporting
the error in reference-grid units. No estimator receives the ratio or stroke.

All branches see identical endpoint tracks. Both skeletons use the chosen
translation from the frozen solver, then subtract the registered earlier mask
or its 3x3 square dilation from the observed later mask. The Niels adaptation
traces those additions, returning the endpoint segment on failure. The EDT
control shares the inferred masks and initial path with the point and brush
fits. Squared foreground clearance reweights new pixels at constant total mass.
The oracle is diagnostic. It replaces the added-ink set with the clean set,
restoring any missing positives to the reconciled later mask while retaining
the remaining clutter. It reruns graph construction and fitting without
changing the observed tracks. It has neither true ordering nor a true path.
"""
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import csv
import hashlib
from pathlib import Path
from time import perf_counter
from types import FunctionType

import cv2
import numpy as np

from audit import scale
from audit.masks import SHIFTS, inspect_ink
from comparison.niels import niels
from examples import draw, interp, length, uniform
import method
from stress import external
from stress.evaluate import RESULTS, verify
from stress.render import OFFSET, jitter, translate

OUT = Path(__file__).resolve().parent / "results"
RAW = OUT / "calibration_raw.csv"
SUMMARY = OUT / "calibration.csv"
DESIGNS = ("paired", "native")
VIEWS = ("clean", "noise", "shift_noise")
METHODS = ("points", "proposed", "subtract", "morph", "edt", "oracle")
STEP = 1.25
# Reuse exactly the frozen route initializer after supplying the diagnostic masks.
oracle_init = FunctionType(method.initialize.__code__,
                           dict(vars(method), persistence=lambda b, a, left: (b, a)))


def native(w, j, strokes):
    rng = np.random.default_rng([801724, w + OFFSET, j])
    theta = rng.uniform(-.23, .23)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    paths = [(q[:, :2] - .5) @ rot * 96 + 63.5 for q in strokes]
    index = int(np.argmax([length(q[:, :2]) for q in strokes]))
    p = paths[index]
    total = length(p)
    assert total * .30 > 4 * STEP
    size = rng.uniform(.35, .7) * total
    start = rng.uniform(2 * STEP, total - size - 2 * STEP)
    end = start + size
    left = interp(p, start + STEP * np.array([-2., -1., 0.]))
    right = interp(p, end + STEP * np.array([0., 1., 2.]))
    d = np.r_[0., np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    target = np.vstack([left[-1], p[(d > start) & (d < end)], right[0]])
    prefix = np.vstack([p[d < start], left[-1]])
    width = int(rng.choice([6, 8, 10]))
    before = draw(paths[:index] + [prefix], 3, width) >= 128
    after = before | (draw([target], 3, width) >= 128)
    obs = before, after, np.round(left * 4)/4, np.round(right * 4)/4
    # This factor is never used for placement, context, masks or predictions.
    return obs, target, np.ptp(p, axis=0).max() / 99


def views(w, j, strokes):
    paired = scale.fixed(w, j, strokes)
    independent = native(w, j, strokes)
    np.testing.assert_allclose(paired[2], independent[2], rtol=0, atol=1e-12)
    np.testing.assert_allclose(length(paired[1]), length(independent[1]), rtol=0, atol=1e-8)
    for design, (clean, target, ratio) in zip(DESIGNS, (paired, independent)):
        assert ratio > 0 and target.min() >= 0 and target.max() <= 127
        additions = clean[1] & ~clean[0]
        yield design, "clean", clean, target, ratio, additions, (0, 0)
        rng = np.random.default_rng([774511, w + OFFSET, j])
        rng.random()  # Same draw schedule as the existing all-noise condition.
        noisy = jitter(clean, rng)
        yield design, "noise", noisy, target, ratio, additions, (0, 0)
        generator = np.random.default_rng([761030, w, j])
        dx, dy = SHIFTS[generator.integers(4)]
        shifted = (translate(noisy[0], dx, dy), *noisy[1:])
        yield design, "shift_noise", shifted, target, ratio, additions, (-dx, -dy)


def init_kind(b, a, left, right, disconnected):
    if not disconnected:
        return "connected"
    return "cubic" if method.bridge(b, a, left, right) is None else "bridge"


def predict(obs, additions, displacement):
    before, after, left, right = obs
    selected, admitted, _, inferred = inspect_ink(before, after, left)
    b, a, seed, disconnected = method.initialize(*obs)
    assert np.array_equal(a & ~b, inferred)
    paths, meta = {}, {}
    meta.update(exact=int(selected == displacement), admitted=int(displacement in admitted),
                mask_tp=int((inferred & additions).sum()), mask_fp=int((inferred & ~additions).sum()),
                mask_fn=int((~inferred & additions).sum()),
                init=init_kind(b, a, left, right, disconnected))
    paths["proposed"], paths["points"], _ = method.reconstruct(seed, b, a, left, right)
    obs_points = method.cloud_data(b, a)
    if len(obs_points):
        distances = cv2.distanceTransform(np.pad(a.astype(np.uint8), 1), cv2.DIST_L2,
                                           cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        weights = distances[inferred].astype(float)**2
        obs_points[:, 3] *= weights / weights.mean()
    paths["edt"] = method.orders(seed, left, right, obs_points, method.fast_fit, True)

    registered = translate(before, *selected)
    expanded = cv2.dilate(registered.astype(np.uint8), method.K).astype(bool)
    for name, old in (("subtract", registered), ("morph", expanded)):
        path, status = niels(old, after, left, right, return_status=True)
        if status != "ok":
            np.testing.assert_array_equal(path, np.stack([left[-1], right[0]]))
        paths[name], meta[name + "_status"] = path, status

    # Preserve non-additions in the observed, reconciled graph. Change only
    # attribution and restore clean additions erased by noise.
    if np.array_equal(additions, inferred):
        paths["oracle"], meta["oracle_init"] = paths["proposed"], meta["init"]
    else:
        ob, oa, oseed, broken = oracle_init(a & ~additions, a | additions, left, right)
        assert np.array_equal(oa & ~ob, additions)
        paths["oracle"] = method.reconstruct(oseed, ob, oa, left, right)[0]
        meta["oracle_init"] = init_kind(ob, oa, left, right, broken)
    for p in paths.values():
        assert np.isfinite(p).all() and np.array_equal(p[[0, -1]], [left[-1], right[0]])
    return paths, meta


def err(path, ref):
    return np.linalg.norm(uniform(path, 101) - ref, axis=1).mean()


def score(w, j, design, condition, obs, target, ratio, additions, displacement):
    paths, meta = predict(obs, additions, displacement)
    truth = uniform(target, 101)
    row = dict(writer=w, index=j, design=design, condition=condition, ratio=ratio, **meta)
    row.update({k: err(paths[k], truth) for k in METHODS})
    return row


def run(source):
    rows = []
    start = perf_counter()
    for i, (w, j, strokes, _) in enumerate(source, 1):
        rows.extend(score(w, j, *v) for v in views(w, j, strokes))
        if i % 150 == 0:
            print(i, "of 1253", round(perf_counter() - start, 1), "s", flush=True)
    return rows


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def check_scale(paired):
    # Reproduce the published paired calibration result, including both units,
    # strict thresholds and the independently seeded writer interval.
    refs = {(int(r["writer"]), int(r["index"])): float(r["proposed"])
            for r in read(RESULTS / "additional.csv") if r["condition"] == "clean"}
    old = []
    for (w, j), r in sorted(paired.items()):
        loss = float(r["proposed"])
        old.append((w, j, refs.pop((w, j)), loss, loss / float(r["ratio"]), 0))
    assert not refs
    reference, = read(OUT / "scale.csv")
    for name, val in scale.analyze(old).items():
        assert abs(float(reference[name]) - val) < 1e-8, name


def summaries(design, condition, records):
    keys = sorted(records)
    rows = [records[key] for key in keys]
    writers, ids = np.unique([w for w, _ in keys], return_inverse=True)
    n = len(writers)
    assert n == 21 and len(keys) == 1253
    draws = np.random.default_rng(863041).integers(0, n, size=(4000, n))
    counts = np.bincount(ids)[draws].sum(axis=1)

    def sample(x):
        return np.bincount(ids, weights=x)[draws].sum(axis=1) / counts

    def ci(x):
        return np.quantile(sample(x), [.025, .975])

    def col(k):
        return np.array([float(r[k]) for r in rows])

    ratio = col("ratio")
    assert np.isfinite(ratio).all() and ratio.min() > 0
    tp, fp, fn = (int(col("mask_" + part).sum()) for part in ("tp", "fp", "fn"))
    for name in METHODS:
        skeleton = name in ("subtract", "morph")
        state = "oracle_init" if name == "oracle" else "init"
        failed = np.array([r[name+"_status"] != "ok" if skeleton else False for r in rows])
        item = dict(design=design, condition=condition, method=name, n=len(keys), writers=n,
                    reg_exact=int(col("exact").sum()), reg_admitted=int(col("admitted").sum()),
                    frozen_addition_f1=2*tp/(2*tp+fp+fn), segment_fallback=int(failed.sum()),
                    cubic_seed="" if skeleton else sum(r[state] == "cubic" for r in rows),
                    bridge_seed="" if skeleton else sum(r[state] == "bridge" for r in rows))
        for unit, factor in (("raw", 1.), ("common", ratio)):
            y = col(name)/factor
            ref = col("proposed")/factor
            assert np.isfinite(y).all() and y.min() >= 0
            gain = y-ref
            item[unit+"_mean"] = y.mean()
            item[unit+"_lo"], item[unit+"_hi"] = ci(y)
            item[unit+"_median"] = np.median(y)
            item[unit+"_p90"] = np.quantile(y, .9)
            item[unit+"_gt5"] = int((y>5).sum())
            item[unit+"_gain"] = gain.mean()
            item[unit+"_gain_lo"], item[unit+"_gain_hi"] = ci(gain)
            item[unit+"_valid"] = y[~failed].mean() if (~failed).any() else ""
            item[unit+"_proposed_valid"] = ref[~failed].mean() if (~failed).any() else ""
        yield item


def summarize(rows, source):
    expected = {(w, j) for w, j, _, _ in source}
    groups = {(d, c): {} for d in DESIGNS for c in VIEWS}
    for r in rows:
        key = int(r["writer"]), int(r["index"])
        group = groups[r["design"], r["condition"]]
        assert key not in group
        group[key] = r
    assert all(group.keys() == expected for group in groups.values())
    check_scale(groups["paired", "clean"])
    return [r for k, records in groups.items() for r in summaries(*k, records)]


def replay(rows, source):
    records = {(int(r["writer"]), int(r["index"]), r["design"], r["condition"]): r for r in rows}
    selected = set()
    for d in DESIGNS:
        for c in VIEWS:
            keys = [k for k in records if k[2:] == (d, c)]
            for method_name in METHODS:
                selected.add(max(keys, key=lambda k: float(records[k][method_name])))
    for w, j, strokes, _ in source:
        # Replay the legacy paired clean estimator on all screened recordings.
        obs, target, _ = scale.fixed(w, j, strokes)
        expected = records[w, j, "paired", "clean"]
        assert abs(err(method.predict(*obs), uniform(target, 101)) - float(expected["proposed"])) < 1e-7
        if not any(k[:2] == (w, j) for k in selected):
            continue
        for v in views(w, j, strokes):
            key = (w, j, *v[:2])
            if key in selected:
                record = records[key]
                for name, value in score(w, j, *v).items():
                    assert equal(record[name], value), (key, name)
                selected.remove(key)
    assert not selected


def equal(a, b):
    if isinstance(b, str):
        return a == b
    return abs(float(a) - float(b)) < 1e-7


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    verify()
    assert hashlib.sha256(Path(external.__file__).read_bytes()).hexdigest() == external.LOCK.read_text().strip()
    source = list(external.extra_jobs())
    assert len(source) == 1253
    if args.check:
        rows = read(RAW)
        fresh = summarize(rows, source)
        saved = read(SUMMARY)
        assert len(fresh) == len(saved)
        for r, ref in zip(fresh, saved):
            for key, val in r.items():
                assert equal(ref[key], val), (key, val, ref[key])
        replay(rows, source)
    else:
        rows = run(source)
        summary = summarize(rows, source)
        write(RAW, rows)
        write(SUMMARY, summary)
    print("Verified paired clean calibration, 7,518 views and 36 method summaries.")


if __name__ == "__main__":
    main()
