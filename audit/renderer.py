"""Alternative rasterization and field of view on the screened DigiLeTs panel.

Run python3 -B -m audit.renderer after make build.  The default regenerates
all raw errors and paired summaries.  --check validates the complete design,
recomputes the summaries, and reruns a selection of predictions.

This exploratory analysis reuses the 1,253 fixed-spacing gaps from
audit.calibration.native.  The independent renderer uses only NumPy.
A pixel is on if its center belongs to the continuous sweep of an inclined
elliptical nib.  Both axes change with zoom, so the nib is fixed per tablet
unit.  No polyline quantization, high-resolution canvas or image resizing
is involved.  The OpenCV control deliberately reproduces the original draw.

The sensor always has 128 x 128 pixels. Scale and placement do not depend on
the hidden stroke. A 35-pixel displacement puts new ink on the image border
in some records. Both snapshots get the same displacement. The displacements
and scale levels stress the field of view, not registration. All six tablet
positions are supplied even if outside the crop. Only after viewing the whole
panel do we stratify by border additions and position visibility. Full hidden
paths, including any parts outside the crop, enter the scoring reference.
"""
import os

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import hashlib
from pathlib import Path

import numpy as np

from audit import calibration
from examples import interp, length, uniform
import method
from stress import external
from stress.evaluate import verify
from stress.render import OFFSET

OUT = Path(__file__).resolve().parent / "results"
RAW = OUT / "renderer_raw.csv"
SUMMARY = OUT / "renderer.csv"
DESIGN = (("opencv", 96, 0), ("ellipse", 96, 0), ("ellipse", 144, 0),
          ("ellipse", 96, 35), ("ellipse", 144, 35))
DIRECTIONS = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
CENTER = 63.5


def sweep(paths, radius):
    """Set-union of swept ellipses. Projection is in nib-normalized coordinates."""
    c, s = np.sqrt(3.) / 2, .5
    xform = np.array([[c, -s], [s, c]]) / (radius * np.array([1.25, .8]))
    mask = np.zeros((128, 128), dtype=bool)
    for p in paths:
        # Include singleton strokes as zero-length segments.
        p = p if len(p) > 1 else np.repeat(p, 2, axis=0)
        lo = np.floor(np.minimum(p[:-1], p[1:]) - radius * 1.25).astype(int).clip(0, 128)
        hi = (np.ceil(np.maximum(p[:-1], p[1:]) + radius * 1.25).astype(int) + 1).clip(0, 128)
        # A small rectangular region per segment suffices, including the caps.
        # Visit all eligible centers together, then union duplicate pixel hits.
        size = hi - lo
        area = size[:, 0] * size[:, 1]
        ids = np.repeat(np.arange(len(area)), area)
        if not len(ids):
            continue
        offsets = np.arange(len(ids)) - (np.cumsum(area) - area)[ids]
        dy, dx = np.divmod(offsets, size[ids, 0])
        xy = lo[ids] + np.column_stack((dx, dy))
        delta = (xy - p[ids]) @ xform
        v = (np.diff(p, axis=0) @ xform)[ids]
        norm = (v*v).sum(axis=1)
        t = np.divide((v*delta).sum(axis=1), norm, out=np.zeros_like(norm), where=norm > 0)
        residual = delta - v * t.clip(0, 1)[:, None]
        x, y = xy[(residual**2).sum(axis=1) <= 1].T
        mask[y, x] = True
    return mask


def native_geometry(w, j, strokes):
    """Use the same native gap, tablet positions and nominal width at all settings."""
    rng = np.random.default_rng([801724, w + OFFSET, j])
    theta = rng.uniform(-.23, .23)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    paths = [(q[:, :2] - .5) @ rot * 96 + CENTER for q in strokes]
    index = int(np.argmax([length(q[:, :2]) for q in strokes]))
    p = paths[index]
    total = length(p)
    size = rng.uniform(.35, .7) * total
    step = calibration.STEP
    start = rng.uniform(2*step, total - size - 2*step)
    end = start + size
    left = interp(p, start + step * np.array([-2., -1., 0.]))
    right = interp(p, end + step * np.array([0., 1., 2.]))
    d = np.r_[0., np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    hidden = np.vstack([left[-1], p[(d > start) & (d < end)], right[0]])
    earlier = paths[:index] + [np.vstack([p[d < start], left[-1]])]
    width = int(rng.choice([6, 8, 10]))
    return earlier, hidden, left, right, width


def displacement(w, j, pixels):
    k = np.random.default_rng([57243, w, j]).integers(4)
    return pixels * DIRECTIONS[k]


def outside(track):
    return int(track.min() < 0 or track.max() > 127)


def score(w, j, strokes):
    control, truth, ratio = calibration.native(w, j, strokes)
    earlier, hidden, left, right, width = native_geometry(w, j, strokes)
    np.testing.assert_array_equal(hidden, truth)
    for engine, scale, shift in DESIGN:
        zoom = scale / 96
        offset = displacement(w, j, shift)

        def image(p):
            return (p - CENTER) * zoom + CENTER + offset

        target = image(hidden)
        l, r = (np.round(4 * image(q)) / 4 for q in (left, right))
        if engine == "opencv":
            before, after = control[:2]
            np.testing.assert_array_equal(l, control[2])
            np.testing.assert_array_equal(r, control[3])
        else:
            radius = (width + 1) * zoom / 6
            before = sweep([image(p) for p in earlier], radius)
            after = before | sweep([target], radius)
        b, a, seed, _ = method.initialize(before, after, l, r)
        curve, points, _ = method.reconstruct(seed, b, a, l, r)
        for p in (points, curve):
            assert np.isfinite(p).all() and np.array_equal(p[[0, -1]], [l[-1], r[0]])
        reference = uniform(target, 101)
        new = after & ~before
        touch = new[[0, -1], :].any() or new[:, [0, -1]].any()
        yield dict(writer=w, index=j, engine=engine, scale=scale, displacement=shift,
                   dx=offset[0], dy=offset[1], width=width, ratio=ratio*zoom,
                   context_out=outside(np.vstack([l, r])), target_out=outside(target),
                   new_at_border=int(touch), new_pixels=int(new.sum()),
                   points=calibration.err(points, reference),
                   proposed=calibration.err(curve, reference))


def run(source):
    rows = []
    for i, (w, j, strokes, _) in enumerate(source, 1):
        rows.extend(score(w, j, strokes))
        if i % 250 == 0:
            print(i, "of", len(source), flush=True)
    return rows


def key(row):
    return int(row["writer"]), int(row["index"])


def condition(row):
    return row["engine"], int(row["scale"]), int(row["displacement"])


def validate(rows, source):
    expected = {(w, j) for w, j, _, _ in source}
    assert len(expected) == 1253 and len({w for w, j in expected}) == 21
    groups = {d: {} for d in DESIGN}
    for row in rows:
        w, j = key(row)
        group = groups[condition(row)]
        assert (w, j) not in group
        group[w, j] = row
        np.testing.assert_array_equal([int(row["dx"]), int(row["dy"])],
                                      displacement(w, j, int(row["displacement"])))
        assert 0 <= int(row["new_pixels"]) <= 128**2
        for code in ("context_out", "target_out", "new_at_border"):
            assert int(row[code]) in (0, 1)
        assert int(row["width"]) in (6, 8, 10)
        assert float(row["ratio"]) > 0
    assert all(g.keys() == expected for g in groups.values())
    # Validate the original rendering and estimators independently of this run.
    previous = {key(r): r for r in calibration.read(calibration.RAW)
                if r["design"] == "native" and r["condition"] == "clean"}
    assert previous.keys() == expected
    for k, ref in previous.items():
        for col in ("points", "proposed"):
            assert abs(float(groups[DESIGN[0]][k][col]) - float(ref[col])) < 1e-7
        for d, g in groups.items():
            assert abs(float(g[k]["ratio"])*96/d[1] - float(ref["ratio"])) < 1e-10
            assert g[k]["width"] == groups[DESIGN[0]][k]["width"]
    return groups


def summaries(groups):
    keys = sorted(groups[DESIGN[0]])
    _, ids = np.unique([w for w, j in keys], return_inverse=True)
    draws = np.random.default_rng(863041).integers(0, 21, size=(4000, 21))
    counts = np.bincount(ids)[draws].sum(axis=1)

    def ci(x):
        estimates = np.bincount(ids, weights=x)[draws].sum(axis=1) / counts
        return np.quantile(estimates, [.025, .975])

    for (engine, scale, shift), group in groups.items():
        def col(k):
            return np.array([float(group[i][k]) for i in keys])

        edge = col("new_at_border").astype(bool)
        visible = ~col("context_out").astype(bool)
        inside = ~col("target_out").astype(bool)
        subsets = {"all": np.ones(len(keys), dtype=bool)}
        if shift or scale != 96:
            subsets.update(context_in=visible, context_out=~visible,
                           border=edge, border_context_in=edge & visible,
                           border_context_and_path_in=edge & visible & inside,
                           interior_context_in=~edge & visible)
        for subset, keep in subsets.items():
            n = int(keep.sum())
            if not n:
                continue
            result = dict(engine=engine, scale=scale, displacement=shift, subset=subset, n=n,
                          writers=len(np.unique(ids[keep])), context_out=int((~visible & keep).sum()),
                          target_out=int((~inside & keep).sum()), new_at_border=int((edge & keep).sum()),
                          blank_changes=int((col("new_pixels")[keep] == 0).sum()))
            for unit, divisor in (("frame", 1.), ("tablet96", scale/96), ("common", col("ratio"))):
                p, f = (col(name)/divisor for name in ("points", "proposed"))
                for method_name, loss in (("points", p), ("proposed", f)):
                    assert np.isfinite(loss).all() and loss.min() >= 0
                    result[unit+"_"+method_name] = loss[keep].mean()
                    result[unit+"_"+method_name+"_gt5"] = int((loss[keep] > 5).sum())
                result[unit+"_gain"] = (p-f)[keep].mean()
                # Only the complete panel receives inferential intervals.
                lo, hi = ci(p-f) if subset == "all" else ("", "")
                result[unit+"_lo"], result[unit+"_hi"] = lo, hi
            yield result


def replay(groups, source):
    selected = {(w, j) for w, j, _, _ in source[::61]}
    for group in groups.values():
        for col in ("points", "proposed"):
            selected.add(max(group, key=lambda k: float(group[k][col])))
        for code in ("context_out", "new_at_border"):
            selected.update([k for k, row in group.items() if int(row[code])][:2])
    for w, j, strokes, _ in source:
        if (w, j) in selected:
            for r in score(w, j, strokes):
                saved = groups[condition(r)][w, j]
                assert saved.keys() == r.keys()
                assert all(calibration.equal(saved[k], v) for k, v in r.items())
            selected.remove((w, j))
    assert not selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    verify()
    assert hashlib.sha256(Path(external.__file__).read_bytes()).hexdigest() == external.LOCK.read_text().strip()
    source = list(external.extra_jobs())
    rows = calibration.read(RAW) if args.check else run(source)
    groups = validate(rows, source)
    report = list(summaries(groups))
    if args.check:
        saved = calibration.read(SUMMARY)
        assert len(saved) == len(report)
        for r, ref in zip(report, saved):
            assert ref.keys() == r.keys()
            for name, value in r.items():
                assert calibration.equal(ref[name], value), (name, value, ref[name])
        replay(groups, source)
    else:
        calibration.write(RAW, rows)
        calibration.write(SUMMARY, report)
    print("Verified", len(rows), "views of 1,253 fixed-spacing gaps and", len(report), "summaries.")


if __name__ == "__main__":
    main()
