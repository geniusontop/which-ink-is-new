"""Recover pen motion when the visibility of the writing surface can change.

The solver receives two binary observations and two triples of positions.
It does not receive a hand mask, frame number, symbol or interior trajectory.
Distances below assume the paper's 128 by 128 grid.
"""
import cv2
import numpy as np

from baselines import _unit, _tangent, _cubic
from bridge_fit import predict as repair
from method import persistence


def _arc(start, end, tangent):
    """Sample the circular arc from start tangent to the given direction."""
    normal = np.array([-tangent[1], tangent[0]])
    delta = end - start
    offset = delta @ normal
    if abs(offset) < 1e-8:
        return np.stack([start, end])
    radius = (delta @ delta) / (2 * offset)
    angle = 2 * np.arctan2(offset, delta @ tangent)
    t = np.linspace(0., angle, 65)[:, None]
    arc = start + radius * (tangent * np.sin(t) + normal * (1 - np.cos(t)))
    arc[-1] = end
    return arc


def motion(left, right, shape=(128, 128)):
    """Use a forward ray intersection for a turn, or an equal-handle biarc."""
    x, y = left[-1], right[0]
    d = y - x
    u, v = _unit(x - left[0]), _unit(right[-1] - y)
    bounds = np.array(shape[::-1]) - 1

    def inside(p):
        return np.all((p >= 0) & (p <= bounds))

    # One tangent points away from the opposite end. A corner may explain it.
    if min(d @ u, d @ v) < 0:
        matrix = np.column_stack([u, v])
        if abs(np.linalg.det(matrix)) > 1e-8:
            a, b = np.linalg.solve(matrix, d)
            tip = x + a * u
            if min(a, b) > 0 and inside(tip) and a + b <= 3 * np.linalg.norm(d):
                return np.stack([x, tip, y])
    else:
        # For an arc, estimate the tangent at each endpoint locally.
        u, v = _unit(x - left[-2]), _unit(right[1] - y)

    # Equal handle lengths at both ends give a tangent-continuous join.
    s = d @ (u + v)
    if min(u @ u, v @ v) > .99 and s > 1e-8:
        h = (d @ d) / (s + np.sqrt(s*s + 2 * max(0., 1 - u @ v) * (d @ d)))
        join = .5 * (x + y + h * (u - v))
        path = np.vstack([_arc(x, join, u)[:-1], _arc(y, join, -v)[::-1]])
        if inside(path):
            return path
    # Stationary or inconsistent directions need no unstable extrapolation.
    return _cubic(x, y, _tangent(x-left[1], left[1]-left[0]),
                  _tangent(right[1]-y, right[2]-right[1]))


def _anchored(mask, left, right):
    """Break a possible earlier tail just behind the start, then keep
    components that meet the nearest ink neighborhood of either endpoint.
    """
    start = left[-1]
    xy = np.argwhere(mask)[:, ::-1]
    if not np.any(np.linalg.norm(xy - start, axis=1) <= 1.5):
        return mask
    u = _unit(start - left[0])
    along = (xy - start) @ u
    across = (xy - start) @ np.array([-u[1], u[0]])
    cut = (along < -1) & (along >= -4) & (np.abs(across) < 3)
    mask = mask.copy()
    mask[tuple(xy[cut, ::-1].T)] = False
    xy = np.argwhere(mask)[:, ::-1]
    if not len(xy):
        return mask
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    retain = np.zeros(n, bool)
    for anchor in (start, right[0]):
        dist = np.linalg.norm(xy - anchor, axis=1)
        close = dist <= max(3., dist.min() + 1.)
        retain[labels[tuple(xy[close, ::-1].T)]] = True
    return retain[labels]


def _sparse(mask, x, y):
    """Little spatial extent, or no progress past the starting cap."""
    xy = np.argwhere(mask)[:, ::-1]
    if not len(xy):
        return True
    d = y - x
    chord = np.linalg.norm(d)
    return (np.linalg.norm(np.ptp(xy, axis=0)) < .25 * chord or
            (chord > 6 and np.max((xy - x) @ d) <= 3 * chord))


def _solve(before, after, left, right, repaired, ablation):
    before, after = np.asarray(before, bool), np.asarray(after, bool)
    left, right = np.asarray(left, float), np.asarray(right, float)
    start, end = left[-1], right[0]

    def present(m, p):
        i, j = np.rint(p[::-1]).astype(int)
        return 0 <= i < m.shape[0] and 0 <= j < m.shape[1] and m[i, j]

    def original():
        nonlocal repaired
        if repaired is None:
            repaired = repair(before, after, left, right)
        return repaired

    first = present(before, start)
    if first and present(after, end):
        return (original(),) * 3 if ablation else original()

    b, a = persistence(before, after, left)
    added = a & ~b
    kept = added if first else _anchored(added, left, right)
    sparse = _sparse(kept, start, end)
    if sparse and not ablation:
        return motion(left, right, a.shape)
    filtered = (original() if np.array_equal(added, kept)
                else repair(b, b | kept, left, right))
    if not ablation:
        return filtered
    prior_only = motion(left, right, a.shape) if _sparse(added, start, end) else original()
    full = motion(left, right, a.shape) if sparse else filtered
    return filtered, prior_only, full


def variants(before, after, left, right, *, repaired=None):
    """Return component filtering alone, sparse fallback alone, and both."""
    return _solve(before, after, left, right, repaired, True)


def predict(before, after, left, right):
    """Estimate the missing ordered path, including both observed endpoints."""
    return _solve(before, after, left, right, None, False)
