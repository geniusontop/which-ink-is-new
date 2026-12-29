"""Fit a swept pen to two snapshots with different rules for changed and old ink."""

import ctypes as C
from pathlib import Path


import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d

from examples import length, uniform


native = C.CDLL(str(Path(__file__).resolve().parent / "distance.so"))
arr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
native.evaluate.argtypes = [arr, C.c_int, arr, C.c_int, C.c_double, arr, arr]
native.evaluate.restype = C.c_double


def constraints(before, after):
    points = []
    for axis in (0, 1):
        # Midpoint of each pixel edge between ink and paper.
        y, x = np.nonzero(np.diff(after, axis=axis))
        dy, dx = 1 - axis, axis
        old = np.where(after[y, x], before[y, x], before[y + dy, x + dx])
        points.append(
            np.column_stack([x + 0.5 * dx, y + 0.5 * dy, -old.astype(float), np.ones(len(y))])
        )
    y, x = np.nonzero(after & ~before)
    points.append(np.column_stack([x, y, np.ones(len(x)), np.full(len(x), 0.28)]))
    return np.ascontiguousarray(np.vstack(points), dtype=float)


def energy(z, first, last, direction, obs, step, fit_width=True):
    q = np.vstack([first, z[:-1].reshape(-1, 2), last])
    grad = np.zeros_like(q)
    dr = np.zeros(1)
    r = z[-1] if fit_width else 0.0
    value = native.evaluate(q, len(q), obs, len(obs), r, grad, dr)
    if fit_width:
        value += 0.8 * (r - 2.6) ** 2
        dr[0] += 1.6 * (r - 2.6)
    else:
        dr[0] = 0.0
    # Near-uniform spacing, a small length penalty and robust curvature.
    v = np.diff(q, axis=0)
    d = np.maximum(np.linalg.norm(v, axis=1), 1e-8)
    value += np.sum(0.46 * (d - step) ** 2 + 0.07 * d)
    gv = ((0.92 * (d - step) + 0.07) / d)[:, None] * v
    dd = np.diff(np.vstack([direction[0], v, direction[1]]), axis=0)
    scale = np.sqrt(1 + (dd**2).sum(axis=1) / 1.5)
    value += 0.84 * np.sum(scale - 1)
    bend = 0.56 * dd / scale[:, None]
    gv += bend[:-1] - bend[1:]
    grad[:-1] -= gv
    grad[1:] += gv
    return value, np.r_[grad[1:-1].ravel(), dr]


def smooth(route):
    p = uniform(route, max(4, int(length(route) + 1)))
    out = gaussian_filter1d(p, 1.45, axis=0, mode="nearest")
    out[[0, -1]] = p[[0, -1]]
    return out


def fit(path, left, right, obs, fit_width=True):
    n = int(np.clip(round(length(path) / 2.8), 3, 180))
    step = max(0.2, length(path) / n)
    q = uniform(path, n + 1)
    q[0], q[-1] = left[-1], right[0]
    d = np.array([left[-1] - left[-2], right[1] - right[0]])
    direction = d * step / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 0.1)
    init = np.r_[q[1:-1].ravel(), 2.6]
    result = minimize(
        energy,
        init,
        args=(q[0], q[-1], direction, obs, step, fit_width),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 32, "ftol": 1e-7, "maxcor": 6},
    )
    assert result.x[-1] > 0 and np.isfinite(result.fun)
    q[1:-1] = result.x[:-1].reshape(-1, 2)
    return q, result.fun, result.x[-1]


def turns(q, left, right):
    """Compare continuation errors over three spatial scales."""
    p = np.vstack([left[:-1], q, right[1:]])
    value = 0.0
    for lag in (1, 2, 3):
        d = p[lag:] - p[:-lag]
        d /= np.maximum(1e-6, np.linalg.norm(d, axis=1, keepdims=True))
        bend = 1 - (d[lag:] * d[:-lag]).sum(axis=1)
        value += np.sum(np.maximum(bend, 0) ** 1.5) / lag
    return value
