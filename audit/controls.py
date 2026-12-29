"""Post-study paired controls and complementary path scores on frozen DigiLeTs inputs.

Run with python3 -m audit.controls.  Use --check to verify the tables from
the stored record scores without evaluating the methods again.
"""
import csv
import io
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from baselines import _cubic, _tangent
from comparison.niels import niels
from examples import draw, interp, length, uniform
from method import cloud_data, fast_fit, initialize, orders, reconstruct
from recover import constraints
from stress.evaluate import CONDITIONS, RESULTS, jobs, observations, paired_indices, prepare, verify

OUT = Path(__file__).resolve().parent / "results"
N = 101
M = 4
METHODS = ("hermite", "skeleton", "edt", "points", "pixels", "augmented", "proposed")
DIAGONALS = []
for total in range(2, 2 * N + 1):
    ids = np.arange(max(1, total - N), min(N, total - 1) + 1)
    DIAGONALS.append((ids, total - ids))


def predict(obs):
    _, _, left, right = obs
    incoming = _tangent(left[-1] - left[-2], left[-2] - left[0])
    outgoing = _tangent(right[1] - right[0], right[2] - right[1])
    hermite = _cubic(left[-1], right[0], incoming, outgoing)

    # All ink-aware methods use the identical inferred old and final masks.
    b, a, seed, _ = initialize(*obs)
    skeleton, status = niels(b, a, left, right, return_status=True)
    if status != "ok":
        skeleton = seed
    point_obs = cloud_data(b, a)
    if len(point_obs):
        # Weight medial pixels more heavily, preserving total observation mass.
        dist = cv2.distanceTransform(
            np.pad(a.astype(np.uint8), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )[1:-1, 1:-1]
        weights = dist[a & ~b].astype(float) ** 2
        point_obs[:, 3] *= weights / weights.mean()
    edt = orders(seed, left, right, point_obs, fast_fit, True)

    proposed, points, _ = reconstruct(seed, b, a, left, right)
    # Background pixels constrain the distance from below. Existing ink is
    # always explained by the prefix. New ink constrains it from above.
    y, x = np.nonzero(~a)
    paper = np.column_stack((x, y, -np.ones(len(x)), np.full(len(x), 0.28)))
    sparse = constraints(b, a)
    foreground = sparse[sparse[:, 2] > 0]
    assert len(foreground) + len(paper) + b.sum() == a.size
    pixels = fast_fit(points, left, right, np.vstack((foreground, paper)))[0]
    augmented = fast_fit(points, left, right, np.vstack((sparse, paper)))[0]
    paths = (hermite, skeleton, edt, points, pixels, augmented, proposed)
    assert all(p.shape[1] == 2 and np.isfinite(p).all() for p in paths)
    return paths, status


def frechet(distances):
    """Discrete Fréchet DP over a batch of N x N pairwise distance matrices."""
    cost = np.full((len(distances), N + 1, N + 1), np.inf)
    cost[:, 0, 0] = 0
    cost[:, 1:, 1:] = distances
    for i, j in DIAGONALS:
        parent = np.minimum(np.minimum(cost[:, i - 1, j], cost[:, i, j - 1]),
                            cost[:, i - 1, j - 1])
        cost[:, i, j] = np.maximum(cost[:, i, j], parent)
    return cost[:, -1, -1]


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def area(q):
    return 0.5 * cross(q, np.roll(q, -1, axis=0)).sum()


def excursion(q):
    """Largest absolute signed area between proper self-intersection visits."""
    steps = np.diff(q, axis=0)
    dist = np.r_[0.0, np.cumsum(np.linalg.norm(steps, axis=1))]
    i, j = np.triu_indices(len(steps), 2)
    det = cross(steps[i], steps[j])
    keep = np.abs(det) > 1e-10
    i, j, det = i[keep], j[keep], det[keep]
    t = cross(q[j] - q[i], steps[j]) / det
    u = cross(q[j] - q[i], steps[i]) / det
    valid = (0 < t) & (t < 1) & (0 < u) & (u < 1)
    largest = None
    for k in np.flatnonzero(valid):
        a, b = i[k], j[k]
        start = dist[a] + t[k] * (dist[a + 1] - dist[a])
        end = dist[b] + u[k] * (dist[b + 1] - dist[b])
        part = np.vstack((q[a] + t[k] * steps[a], q[a + 1 : b + 1]))
        value = area(part)
        if abs(value) >= 10 and (largest is None or abs(value) > abs(largest[2])):
            largest = start / dist[-1], end / dist[-1], value
    return largest


def loop_score(path, loop):
    if loop is None:
        return ""
    a, b, sign = loop
    subpath = interp(path, np.linspace(a, b, N) * length(path))
    closed = np.linalg.norm(subpath[0] - subpath[-1]) <= 5.2
    return int(closed and sign * area(subpath) > 0)


def scores(paths, truth):
    # Oracle path enters only here, after prediction.
    curve = uniform(truth, N)
    distances = np.stack([cdist(uniform(p, N), curve) for p in paths])
    ordered = np.diagonal(distances, axis1=1, axis2=2).mean(axis=1)
    chamfer = 0.5 * (distances.min(axis=1).mean(axis=1) + distances.min(axis=2).mean(axis=1))
    leash = frechet(distances)
    relative = np.abs(np.array([length(p) for p in paths]) / length(truth) - 1)
    reference = draw([truth], 3, 8) >= 128
    iou = []
    for path in paths:
        estimate = draw([path], 3, 8) >= 128
        iou.append(np.sum(reference & estimate) / np.sum(reference | estimate))
    loop = excursion(truth)
    return zip(ordered, chamfer, leash, relative, iou, [loop_score(p, loop) for p in paths])


def sample():
    return {
        (w, int(i))
        for w in prepare()[12:]
        for i in np.random.default_rng([142803, w]).choice(
            sorted(paired_indices(w)), M, replace=False
        )
    }


def evaluate(keys):
    for w, j, strokes, selected in jobs():
        if (w, j) not in keys:
            continue
        assert selected
        for condition, obs, target, _ in observations(w, j, strokes, selected):
            paths, status = predict(obs)
            for method, values in zip(METHODS, scores(paths, target)):
                error, chamfer, leash, rel, iou, loop = values
                yield dict(
                    writer=w, index=j, condition=condition, method=method,
                    ordered_px=error, chamfer_px=chamfer, frechet_px=leash,
                    abs_relative_length=rel, path_iou=iou, loop_ok=loop,
                    skeleton_status=status if method == "skeleton" else "",
                )


def save(rows, path, check=False):
    text = io.StringIO()
    writer = None
    for row in rows:
        if writer is None:
            writer = csv.DictWriter(text, fieldnames=row, lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
    if check:
        assert text.getvalue() == path.read_text(), path.name
    else:
        path.write_text(text.getvalue())


def summarize(keyset, raw):
    with (RESULTS / "raw.csv").open() as f:
        stored = {(int(r["writer"]), int(r["index"]), r["condition"]): r
                  for r in csv.DictReader(f) if (int(r["writer"]), int(r["index"])) in keyset}
    with raw.open() as f:
        rows = list(csv.DictReader(f))
    grouped = {(c, m): {} for c in CONDITIONS for m in METHODS}
    assert len(rows) == len(stored) * len(METHODS) == 65 * M * len(CONDITIONS) * len(METHODS)
    for row in rows:
        c, m = row["condition"], row["method"]
        k = (int(row["writer"]), int(row["index"]))
        assert k in keyset and k not in grouped[c, m]
        grouped[c, m][k] = row
        if m in ("points", "proposed"):
            assert abs(float(row["ordered_px"]) - float(stored[k + (c,)][m])) <= 1e-7
        assert 0 <= float(row["path_iou"]) <= 1
        assert 0 <= float(row["chamfer_px"]) <= float(row["ordered_px"]) + 1e-9
    # Equal count per writer makes the pooled mean a writer-balanced average.
    keys = sorted(keyset)
    draws = np.random.default_rng(142804).integers(0, 65, (4000, 65))
    for c in CONDITIONS:
        def metric(method, name):
            vals = np.asarray([float(grouped[c, method][k][name]) for k in keys])
            assert np.all(np.isfinite(vals))
            return vals
        reference = metric("proposed", "ordered_px")
        for m in METHODS:
            subset = grouped[c, m]
            errors = metric(m, "ordered_px")
            diff = (errors - reference).reshape(65, M).mean(axis=1)
            low, high = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
            loops = [int(r["loop_ok"]) for r in subset.values() if r["loop_ok"]]
            fallbacks = sum(r["skeleton_status"] not in ("", "ok") for r in subset.values())
            yield dict(
                condition=c, method=m, n=len(errors), mean_px=errors.mean(),
                gain_px=diff.mean(), gain_ci_low=low, gain_ci_high=high,
                chamfer_px=metric(m, "chamfer_px").mean(),
                frechet_px=metric(m, "frechet_px").mean(),
                abs_relative_length=metric(m, "abs_relative_length").mean(),
                path_iou=metric(m, "path_iou").mean(), loops=len(loops),
                loops_ok=sum(loops), fallback_count=fallbacks,
            )




def selftest():
    q = np.array([[0., 0.], [10., 10.], [0., 10.], [10., 0.]])
    l = excursion(q)
    assert l and loop_score(q, l) == 1 and loop_score(q[::-1], l) == 0
    path = uniform(q, N)
    d = np.stack([cdist(path, other) for other in (path, path + [3, 4], path[::-1])])
    np.testing.assert_allclose(frechet(d), [0., 5., 10.], atol=1e-10)
    # A direct double loop verifies the batched DP on arbitrary distances.
    matrix = np.random.default_rng(123).random((N, N))
    cost = np.full((N + 1, N + 1), np.inf)
    cost[0, 0] = 0
    for i in range(1, N + 1):
        for j in range(1, N + 1):
            cost[i, j] = max(matrix[i - 1, j - 1], min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1]))
    assert frechet(matrix[None])[0] == cost[N, N]


if __name__ == "__main__":
    verify()
    selftest()
    keys = sample()
    check = "--check" in sys.argv
    raw = OUT / "controls_raw.csv"
    if not check:
        OUT.mkdir(exist_ok=True)
        save(evaluate(keys), raw)
    rows = list(summarize(keys, raw))
    save(rows, OUT / "controls.csv", check)
    print(f"Checked {len(keys)} recordings, {len(CONDITIONS)} conditions and {len(METHODS)} methods.")
