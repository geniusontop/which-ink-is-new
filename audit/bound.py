"""Two-path lower bounds for a single reversed closed excursion.

Run python3 -m audit.bound to regenerate.  With --check, verify the summary
and replay each maximizing example from the original recording.
"""
import csv
import io
from pathlib import Path
import sys

import numpy as np

from examples import draw, example, interp, uniform
from stress.evaluate import RESULTS, jobs, verify
from stress.render import OFFSET

OUT = Path(__file__).parent / "results"
RAW = OUT / "bound_pairs.csv"
SUMMARY = OUT / "bound.csv"
MODES = ("ideal", "split_equal_masks", "original_vertices")
EPS = 1e-10


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def crossings(p):
    """Transverse intersections strictly inside two nonadjacent edges."""
    v = np.diff(p, axis=0)
    i, j = np.triu_indices(len(v), 2)
    det = cross(v[i], v[j])
    ok = np.abs(det) > EPS
    i, j, det = i[ok], j[ok], det[ok]
    delta = p[j] - p[i]
    u, w = cross(delta, v[j]) / det, cross(delta, v[i]) / det
    for k in np.flatnonzero((EPS < u) & (u < 1 - EPS) & (EPS < w) & (w < 1 - EPS)):
        x = p[i[k]] + u[k] * v[i[k]]
        assert np.linalg.norm(x - p[j[k]] - w[k] * v[j[k]]) < 1e-8
        yield i[k], j[k], x


def repeated(p):
    """Exact equality of original interior vertices, with a changed route."""
    seen = {}
    for j, vertex in enumerate(p[1:-1], 1):
        entries = seen.setdefault(tuple(vertex), [])
        for i in entries:
            if j - i < 3:
                continue
            # Repeated samples or retracing the very same line at different
            # spacings can change vertex order without changing the curve.
            # Check the original knots. Reflection tests their images too.
            part = p[i:j+1]
            d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(part, axis=0), axis=1))]
            if np.max(np.abs(part - interp(part, d[-1] - d))) > EPS:
                yield i, j
        entries.append(j)


def reverse(p, i, j):
    assert np.array_equal(p[i], p[j]) and 0 < i < j < len(p) - 1
    r = p.copy()
    r[i:j+1] = p[i:j+1][::-1]
    return r


def half_distance(p, i, j, truth):
    """Reflect arc distance inside the excursion and check an explicit reversal."""
    r = reverse(p, i, j)
    d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0., d[-1], 101)
    t = np.where((t >= d[i]) & (t <= d[j]), d[i] + d[j] - t, t)
    reflected = interp(p, t)
    assert np.max(np.abs(uniform(r, 101) - reflected)) < 1e-8
    assert np.max(np.abs(uniform(p, 101) - truth)) < 1e-8
    value = 0.5 * np.linalg.norm(truth - reflected, axis=1).mean()
    return (value if value > EPS else 0.), r


def candidates(q, before, after, width):
    hits = list(crossings(q))
    vertices = list(repeated(q))
    if not hits and not vertices:
        return
    truth = uniform(q, 101)

    def same(p):
        # The frozen after image thresholds max(prefix, hidden) at 128.
        return np.array_equal(before | (draw([p], 3, width) >= 128), after)

    assert same(q)
    for i, j, x in hits:
        # Split both edges at the same exact vertex, retaining every original point.
        split = np.vstack([q[:i+1], x, q[i+1:j+1], x, q[j+1:]])
        bound, r = half_distance(split, i + 1, j + 2, truth)
        yield "ideal", i, j, bound
        # Conservatively require agreement of *all three* binary masks.
        if same(split) and same(r):
            yield "split_equal_masks", i, j, bound
    for i, j in vertices:
        bound, r = half_distance(q, i, j, truth)
        if same(r):
            yield "original_vertices", i, j, bound


def measure(w, j, strokes):
    obs, q = example((w + OFFSET, j, [x[:, :2].copy() for x in strokes]))
    # In the frozen renderer, angle, length fraction and offset precede width.
    rng = np.random.default_rng([801724, w + OFFSET, j])
    rng.random(3)
    width = int(rng.choice([6, 8, 10]))
    best = {}
    for mode, a, b, value in candidates(q, obs[0], obs[1], width):
        if mode not in best or value > best[mode]["bound_px"]:
            best[mode] = dict(writer=w, index=j, mode=mode, first=a, second=b,
                              bound_px=value)
    return best.values()


def rows():
    for w, j, strokes, _ in jobs():
        yield from measure(w, j, strokes)


def encode(items):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=items[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(items)
    return stream.getvalue()


def summarize():
    with (RESULTS / "raw.csv").open() as f:
        reference = {(int(r["writer"]), int(r["index"])) for r in csv.DictReader(f)
                     if r["condition"] == "standard"}
    assert len(reference) == 20150
    bounds = {mode: {} for mode in MODES}
    with RAW.open() as f:
        for row in csv.DictReader(f):
            key = int(row["writer"]), int(row["index"])
            store = bounds[row["mode"]]
            assert key in reference and key not in store
            store[key] = float(row["bound_px"])
            assert np.isfinite(store[key]) and store[key] >= 0.
    for k, x in bounds["split_equal_masks"].items():
        assert x <= bounds["ideal"][k]
    for mode, records in bounds.items():
        values = np.array(list(records.values()))
        w, j = max(records, key=records.get) if records else ("", "")
        yield dict(
            mode=mode, n=len(reference), eligible=len(values),
            positive=int((values > 0).sum()), gt1=int((values > 1).sum()),
            gt5=int((values > 5).sum()), mean_all_px=values.sum() / len(reference),
            mean_eligible_px=values.mean() if len(values) else "",
            max_px=values.max(initial=0.), max_writer=w, max_index=j,
        )


def selftest():
    p = np.array([[8., 8.], [28., 28.], [8., 28.], [28., 8.]])
    assert len(list(crossings(p))) == 1 and not list(repeated(p))
    x = np.array([18., 18.])
    q = np.vstack([p[0], x, p[1:3], x, p[-1]])
    assert not list(crossings(q)) and list(repeated(q)) == [(1, 4)]
    assert np.array_equal(reverse(reverse(q, 1, 4), 1, 4), q)
    empty = np.zeros((128, 128), bool)
    # This repeated-vertex pair is also a collision in the binary raster.
    a = list(candidates(q, empty, draw([q], 3, 8) >= 128, 8))
    assert len(a) == 1 and a[0][0] == "original_vertices" and a[0][-1] > 0
    b = list(candidates(p, empty, draw([p], 3, 8) >= 128, 8))
    assert b[0][0] == "ideal" and abs(a[0][-1] - b[0][-1]) < 1e-10
    # Direct sampled distances obey the two-hypothesis lower bound.
    first, second = uniform(q, 101), uniform(reverse(q, 1, 4), 101)
    third = np.linspace(q[0], q[-1], 101)
    dist = lambda a, b: np.linalg.norm(a - b, axis=1).mean()
    assert abs(dist(first, second) / 2 - a[0][-1]) < 1e-10
    assert max(dist(first, third), dist(second, third)) >= a[0][-1]
    assert not list(crossings(np.array([[1., 0.], [2., 0.], [1., 0.], [4., 0.]])))
    assert not list(repeated(np.array([[1., 0.], [2., 0.], [3., 0.], [2., 0.], [4., 0.]])))
    assert not list(repeated(np.array([[1., 0.], [2., 0.], [2., 0.], [3., 0.], [2., 0.], [4., 0.]])))


def check_maxima(summary):
    expected = {(r["max_writer"], r["max_index"], r["mode"]): r["max_px"]
                for r in summary if r["eligible"]}
    for w, j, strokes, _ in jobs():
        if any((w, j, mode) in expected for mode in MODES):
            for result in measure(w, j, strokes):
                key = w, j, result["mode"]
                if key in expected:
                    assert abs(result["bound_px"] - expected.pop(key)) < 1e-8
    assert not expected


if __name__ == "__main__":
    verify()
    selftest()
    check = "--check" in sys.argv
    if not check:
        OUT.mkdir(exist_ok=True)
        RAW.write_text(encode(list(rows())))
    summary = list(summarize())
    if check:
        assert SUMMARY.read_text() == encode(summary)
        check_maxima(summary)
    else:
        SUMMARY.write_text(encode(summary))
    print(encode(summary), end="")
