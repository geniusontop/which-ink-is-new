"""Recover ordered pen motion by fitting a constrained finite-width stroke."""

import ctypes as C
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial.distance import cdist

from baselines import _cubic, _tangent
from fast_seed import coverage
from gap import seed as bridge
from examples import uniform, length
from recover import smooth, constraints, turns, arr, fit


def reconcile(before, after):
    # If old ink disappears, tolerate a one-pixel threshold shift.
    old, new = np.asarray(before, bool), np.asarray(after, bool)
    if np.any(old & ~new):
        band = cv2.dilate(old.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        old = old | (band & new)
        new = new | old
    return old, new


def fast_fit(path, left, right, obs, brush=True):
    n = int(np.clip(round(length(path) / 2.8), 3, 180))
    step = max(0.2, length(path) / n)
    p = np.ascontiguousarray(uniform(path, n + 1), dtype=float)
    p[0], p[-1] = left[-1], right[0]
    d = np.array([left[-1] - left[-2], right[1] - right[0]])
    direction = d * step / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 0.1)
    r = np.array([2.6 if brush else 0.0])
    value = engine.optimize(p, len(p), obs, len(obs), r, direction, step, int(brush), 7)
    assert np.isfinite(value) and (not brush or r[0] > 0)
    return p, value, r[0]


def joins(p, left, right):
    """Align extrapolated directions at both ends over a short arc."""
    t = np.array([left[-1] - left[0], right[-1] - right[0]])
    weights = np.clip(np.linalg.norm(t, axis=1) / 6, 0, 1)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 0.1)
    value = 0.0
    for k in (2, 4):
        k = min(k, len(p) - 1)
        pdir = np.array([p[k] - p[0], p[-1] - p[-1 - k]])
        pdir /= np.maximum(np.linalg.norm(pdir, axis=1, keepdims=True), 0.1)
        value += np.sum(weights * (1 - (pdir * t).sum(axis=1)) ** 2)
    return value


def orders(seed, left, right, cloud, solver, anchor):
    q, loss, _ = solver(seed, left, right, cloud, False)
    if len(q) < 10:
        return q
    ids = np.arange(len(q))
    d = cdist(q, q)
    d[ids[None, :] - ids[:, None] < 8] = np.inf
    pairs = np.argwhere((d <= 5.2) & (d == minimum_filter(d, size=7)))
    if not len(pairs):
        return q

    def rank(p, value):
        return value + 6 * turns(p, left, right) + (9 * joins(p, left, right) if anchor else 0.0)

    best = rank(q, loss)
    path = q
    for i, j in pairs[:6]:
        alt = q.copy()
        alt[i + 1 : j] = q[i + 1 : j][::-1]
        p, cost, _ = solver(alt, left, right, cloud, False)
        score = rank(p, cost)
        if score < best:
            path, best = p, score
        # A return into old ink may also represent a spurious excursion.
        # Consider deleting it if its interior adds little new support.
        if anchor:
            keep = np.vstack([q[: i + 1], q[j:]])
            removed = q[i + 1 : j]
            near = cdist(removed, keep).min(axis=1) < 4.0
            if len(keep) >= 4 and near.mean() > 0.5:
                trial, raw, _ = solver(keep, left, right, cloud, False)
                trial_score = rank(trial, raw) + 3.0
                if trial_score < best:
                    path, best = trial, trial_score
    return path


def cloud_data(before, after):
    y, x = np.nonzero(after & ~before)
    return np.column_stack([x, y, np.zeros(len(x)), np.full(len(x), 0.25)])


def point_reference(seed, b, a, left, right):
    return orders(seed, left, right, cloud_data(b, a), fit, False)


def reconstruct(seed, b, a, left, right, anchor=True):
    point = orders(seed, left, right, cloud_data(b, a), fast_fit, anchor)
    curve, _, r = fast_fit(point, left, right, constraints(b, a))
    return curve, point, r


engine = C.CDLL(str(Path(__file__).resolve().parent / "optimize.so"))
engine.optimize.argtypes = [arr, C.c_int, arr, C.c_int, arr, arr, C.c_double, C.c_int, C.c_int]
engine.optimize.restype = C.c_double


K = np.ones((3, 3), np.uint8)


def persistence(before, after, left):
    old = before.astype(np.uint8)
    gone = np.count_nonzero(before & ~after)
    envelope = None
    if gone >= 4:
        # A registration can explain a later pixel only if it preserves prior ink.
        N = 4
        a = after.astype(np.uint8)
        padded = cv2.copyMakeBorder(a, N, N, N, N, cv2.BORDER_CONSTANT)
        score = np.rint(cv2.matchTemplate(padded, old, cv2.TM_CCORR))
        if score.max() >= score[N, N] + 4:
            # Preserve ambiguity where more than one translation fits the observations.
            margin = score.max() - score
            keep = margin <= min(2, 0.10 * (int(old.sum()) - score.max()))
            costs = np.arange(-N, N + 1) ** 2
            score -= 0.002 * (costs[None, :] + costs[:, None])
            px, py = np.rint(left).astype(int).T
            if px.min() >= 0 and py.min() >= 0 and px.max() < a.shape[1] and py.max() < a.shape[0]:
                field = cv2.copyMakeBorder(old, N, N, N, N, cv2.BORDER_CONSTANT)
                for x, y in zip(px, py):
                    score += 0.2 * field[y : y + 2 * N + 1, x : x + 2 * N + 1][::-1, ::-1]
            iy, ix = np.unravel_index(score.argmax(), score.shape)
            # Dilation by an irregular footprint gives the union of possible old masks.
            envelope = cv2.dilate(
                old,
                keep[::-1, ::-1].astype(np.uint8),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=1,
            ).astype(bool)
            old = cv2.warpAffine(
                old,
                np.array([[1, 0, ix - N], [0, 1, iy - N]], float),
                a.shape[::-1],
                flags=cv2.INTER_NEAREST,
            )
    b = old.astype(bool)
    if envelope is not None:
        b |= envelope & after
    if np.any(b & ~after):
        b |= cv2.dilate(b.astype(np.uint8), K).astype(bool) & after
        after = after | b
    # Propagate evidence along connected fragments. A narrow retrace can be
    # reliable even if several of its pixels have no local interior witness.
    additions = after & ~b
    core = additions & ~cv2.dilate(b.astype(np.uint8), K).astype(bool)
    accepted = core
    if np.any(additions & ~core):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            additions.astype(np.uint8), connectivity=8
        )
        support = np.bincount(labels[core], minlength=n) > 0
        # A coherent narrow fragment can be disconnected from the core by a
        # crossing. Retain it if it spans a brush diameter and has cap-sized area.
        support |= (stats[:, cv2.CC_STAT_AREA] >= 6) & (stats[:, 2:4].max(axis=1) >= 4)
        support[0] = False
        accepted = support[labels]
    return b | (after & ~accepted), after


def initialize(before, after, left, right):
    b, a = persistence(before, after, left)
    route = coverage(b, a, left, right)
    if route is None:
        p = bridge(b, a, left, right)
        if p is None:
            incoming = _tangent(left[-1] - left[-2], left[-2] - left[-3])
            outgoing = _tangent(right[1] - right[0], right[2] - right[1])
            p = smooth(_cubic(left[-1], right[0], incoming, outgoing))
        return b, a, p, True
    p = smooth(route)
    return b, a, p, False


def predict(before, after, left, right):
    """Estimate a single missing path without pressure or shift metadata."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    b, a, p, _ = initialize(np.asarray(before, bool), np.asarray(after, bool), left, right)
    return reconstruct(p, b, a, left, right)[0]
