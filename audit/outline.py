"""Paired ablations of the footprint objective on native fixed-calibration gaps.

Run python3 -m audit.outline after make build for all 3,759 views. The raster
control compiles a temporary variant of optimize.cpp with the same solver
and regularization. --check verifies the recorded scores and all paired
writer intervals offline. Neither mode modifies the calibrated estimator.
"""
import argparse
import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from types import FunctionType

from audit import calibration as cal
import cv2
import numpy as np

import method
from examples import uniform
from recover import constraints
from stress import external
from stress.evaluate import verify

RAW = cal.OUT / "outline_raw.csv"
SUMMARY = cal.OUT / "outline.csv"
METHODS = ("full", "omit_earlier", "symmetric", "omit_coverage", "raster")


def raster_engine(directory):
    """Share the checked C++ optimizer and change only the observation term.

    On pixels outside the earlier mask, minimize squared error between the
    restored image and sigmoid(2*(r-d)). The implied union is exactly one on
    earlier ink, where the target is also one. No cutoffs or local crops.
    """
    source = (cal.OUT.parents[1] / "optimize.cpp").read_text()
    old = source.index("            if (o[2]*delta<0.)")
    end = source.index("        }\n        return value;", old)
    # All pixel observations have o[2]=0, so both sign-specific shortcuts
    # are disabled. Normal::add uses a fixed -1 radius Jacobian for d-r.
    # Fold the logistic derivative into the weight and residual instead.
    source = source[:old] + """
            double prob = 1. / (1. + std::exp(2. * delta));
            double e = prob - o[3];
            value += e * e;
            double slope = -2. * prob * (1. - prob);
            if (slope == 0.) continue;
            double a=(1.-best.t)/d, b=best.t/d;
            double jac[]={a*best.x,a*best.y,b*best.x,b*best.y};
            sys.add(2*best.index,jac,2.*slope*slope,e/slope,true);
""" + source[end:]
    lib = Path(directory) / "raster.so"
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-fPIC",
                    "-shared", "-x", "c++", "-", "-o", str(lib)],
                   input=source.encode(), check=True)
    engine = ctypes.CDLL(str(lib))
    engine.optimize.argtypes = method.engine.optimize.argtypes
    engine.optimize.restype = method.engine.optimize.restype
    verify_raster(engine)
    return engine


def verify_raster(engine):
    """Check the objective and one radius-only update against a scalar solve."""
    line = np.array([[0., 0.], [4., 0.]])
    direction = np.array([[4., 0.], [4., 0.]])
    obs = np.array([[2., 2., 0., 1.], [2., 3., 0., 0.], [1., 3., 0., 0.]])
    radius = np.array([2.6])
    value = engine.optimize(line, 2, obs, len(obs), radius, direction, 4., 1, 1)
    distance = np.sqrt(obs[:, 1]**2 + 1e-12)
    p = 1 / (1 + np.exp(2 * (distance - 2.6)))
    slope = 2 * p * (1 - p)
    step = -2 * (p - obs[:, 3]) @ slope / (1.6 + .025 + 2 * slope @ slope)
    assert abs(radius[0] - (2.6 + step)) < 1e-10
    predicted = 1 / (1 + np.exp(2 * (distance - radius[0])))
    loss = .07 * 4 + .8 * step**2 + np.sum((predicted - obs[:, 3])**2)
    assert abs(value - loss) < 1e-10


def variants(b, a):
    """Only change which constraints enter the final fit or how they act."""
    assert not np.any(b & ~a)
    c = constraints(b, a)
    sign = c[:, 2]                 # earlier=-1, new outline=0, new pixel=1
    yield "full", c
    yield "omit_earlier", c[sign >= 0]
    symmetric = c.copy()
    symmetric[sign < 0, 2] = 0
    yield "symmetric", symmetric
    yield "omit_coverage", c[sign <= 0]
    y, x = np.nonzero(~b)
    yield "raster", np.column_stack((x, y, np.zeros(len(x)), a[y, x]))


def measure(w, j, condition, obs, target, raster):
    _, _, left, right = obs
    b, a, seed, _ = method.initialize(*obs)
    points = method.orders(seed, left, right, method.cloud_data(b, a), method.fast_fit, True)
    # Every variant calls the same fast_fit code on this read-only polyline:
    # identical resampling, endpoints, initial radius, damping and update cap.
    points.flags.writeable = False
    row = dict(writer=w, index=j, condition=condition)
    fits = {}
    for key, data in variants(b, a):
        solver = raster if key == "raster" else method.fast_fit
        path, _, radius = solver(points, left, right, data)
        assert radius > 0 and np.isfinite(path).all()
        assert np.array_equal(path[[0, -1]], [left[-1], right[0]])
        fits[key] = path
    ref = uniform(target, 101)
    row["points"] = cal.err(points, ref)
    row.update({k: cal.err(v, ref) for k, v in fits.items()})
    return row


def generate(engine):
    raster = FunctionType(method.fast_fit.__code__, dict(vars(method), engine=engine),
                          argdefs=method.fast_fit.__defaults__)
    start = perf_counter()
    for i, (w, j, strokes, _) in enumerate(external.extra_jobs(), 1):
        for design, view, obs, target, *_ in cal.views(w, j, strokes):
            if design == "native":
                yield measure(w, j, view, obs, target, raster)
        if i == 10 or i % 100 == 0:
            print(i, "of 1253", round(perf_counter() - start, 1), "s", flush=True)


def summarize(rows):
    def key(row):
        return int(row["writer"]), int(row["index"]), row["condition"]

    source = {key(r): r for r in cal.read(cal.RAW) if r["design"] == "native"}
    records = {key(r): r for r in rows}
    assert len(rows) == len(records) == len(source) == 3759
    assert records.keys() == source.keys()
    for k, r in records.items():
        for method_name, ref in (("full", "proposed"), ("points", "points")):
            assert cal.equal(source[k][ref], float(r[method_name])), (k, method_name)
    for view in cal.VIEWS:
        keys = sorted(k for k in records if k[-1] == view)
        writers, ids = np.unique([k[0] for k in keys], return_inverse=True)
        assert len(writers) == 21 and len(keys) == 1253
        draws = np.random.default_rng(863041).integers(0, 21, size=(4000, 21))
        n = np.bincount(ids)[draws].sum(axis=1)
        for name in METHODS:
            values = np.array([float(records[k][name]) for k in keys])
            assert np.all(np.isfinite(values)) and values.min() >= 0
            gain = values - [float(records[k]["full"]) for k in keys]
            boot = np.bincount(ids, weights=gain)[draws].sum(axis=1) / n
            low, high = np.quantile(boot, [.025, .975])
            yield dict(condition=view, method=name, n=len(keys), writers=len(writers),
                       mean=values.mean(), median=np.median(values), gt5=int((values > 5).sum()),
                       gain=gain.mean(), gain_lo=low, gain_hi=high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    verify()
    assert hashlib.sha256(Path(external.__file__).read_bytes()).hexdigest() == external.LOCK.read_text().strip()
    cv2.setNumThreads(1)
    if args.check:
        new = list(summarize(cal.read(RAW)))
        saved = cal.read(SUMMARY)
        for row, expected in zip(new, saved, strict=True):
            assert row.keys() == expected.keys()
            for k, x in row.items():
                assert cal.equal(expected[k], x), (k, x, expected[k])
    else:
        with TemporaryDirectory() as directory:
            rows = list(generate(raster_engine(directory)))
        new = list(summarize(rows))
        cal.write(RAW, rows)
        cal.write(SUMMARY, new)
    print("Checked 3,759 native views, both frozen fits and 15 objective summaries.")


if __name__ == "__main__":
    main()
