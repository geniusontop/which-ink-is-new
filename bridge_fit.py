"""Reconstruct a stroke with temporary links and evidence-preserving shortcuts.

Inputs are the two masks and boundary tracks. The solver receives no missing
region, image condition, recording identifier, or reference trajectory.
Only route proposals use artificial pixels. Both fits see the original
reconciled masks. The reference implementation in method.py is unchanged.
"""
import cv2
import numpy as np
from scipy.spatial.distance import cdist

from examples import length, uniform
from fast_seed import coverage
from method import cloud_data, initialize, joins, reconstruct
from recover import smooth, turns

CLEARANCE = 4.5
MAX_COMPONENTS = 32


def link_mask(earlier, later, left, right):
    """Kruskal tree of closest pairs on fragments and the two anchors."""
    mask = (later & ~earlier).astype(np.uint8)
    ends = np.rint([left[-1], right[0]]).astype(int).clip(0, np.array(mask.shape[::-1])-1)
    mask[ends[:, 1], ends[:, 0]] = 1
    n, labels = cv2.connectedComponents(mask, connectivity=8)
    if not 2 <= n-1 <= MAX_COMPONENTS:
        return None
    pts = np.argwhere(mask)
    ids = labels[tuple(pts.T)]
    groups = [pts[ids == k] for k in range(1, n)]
    edges = []
    for i, x in enumerate(groups):
        for j, y in enumerate(groups[:i]):
            distances = cdist(x, y, "sqeuclidean")
            u, v = divmod(int(distances.argmin()), len(y))
            edges.append((distances[u, v], i, j, u, v))
    components = np.arange(n-1)
    for _, i, j, u, v in sorted(edges):
        if components[i] == components[j]:
            continue
        components[components == components[i]] = components[j]
        cv2.line(mask, tuple(groups[i][u, ::-1]), tuple(groups[j][v, ::-1]), 1, 2)
    return mask.astype(bool)


def shortcuts(path, additions, clearance):
    """Propose up to three chords across repeated portions of the fitted path.

    For each possible cut at i, find the last feasible rejoining index.
    A pixel that the prefix through i does not already explain must still
    have a nearby knot in the suffix. This test needs no new fit per pair.
    """
    n = len(path)
    if n < 13 or not len(additions):
        return
    arc = np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    chord = cdist(path, path)
    span = arc[None, :] - arc[:, None]
    repeated = np.any((chord < 3.5) & (np.abs(span) > 15), axis=1)
    if repeated.sum() < 6:
        return

    # One end must be a sharp reversal or an observed endpoint.
    k = np.arange(n)
    forward = path[np.minimum(k+2, n-1)] - path
    backward = path[np.maximum(k-2, 0)] - path
    tip = (forward * backward).sum(axis=1) > 0
    tip[[0, -1]] = True
    i, j = np.nonzero((span-chord >= 12) & (chord > 5) & (chord < 36)
                      & (tip[:, None] | tip[None, :]))
    if not len(i):
        return

    distances = cdist(path, additions)
    tolerance = np.maximum(3.4, distances.min(axis=0) + .75)
    covers = distances <= tolerance
    last = n - 1 - covers[::-1].argmax(axis=0)
    prefix = np.logical_or.accumulate(covers, axis=0)
    limit = np.where(prefix, n, last[None, :]).min(axis=1)
    feasible = j <= limit[i]
    i, j = i[feasible], j[feasible]
    if not len(i):
        return

    t = np.linspace(.12, .88, 9)[:, None]
    samples = (1-t)*path[i, None] + t*path[j, None]
    pix = np.rint(samples).astype(int).clip(0, np.array(clearance.shape[::-1])-1)
    x, y = pix.transpose(2, 0, 1)
    crosses = clearance[y, x].max(axis=1) >= CLEARANCE
    i, j = i[crosses], j[crosses]
    savings = span[i, j] - chord[i, j]
    tried = []
    for _, s, e in sorted(zip(savings, i, j), reverse=True):
        if any(abs(s-u) + abs(e-v) < 6 for u, v in tried):
            continue
        tried.append((s, e))
        yield np.vstack((path[:s+1], path[e:]))
        if len(tried) == 3:
            break


def route_cost(path, left, right, additions):
    """Penalize travel, turns, boundary disagreement and missed new ink."""
    size = length(path)
    samples = uniform(path, max(4, 1 + int(size)))
    uncovered = np.maximum(cdist(additions, samples).min(axis=1)-2.8, 0.).sum()
    return size + 6*turns(path, left, right) + 9*joins(path, left, right) + uncovered


def stages(before, after, left, right):
    """Return the reference, the selected route before shortcuts, and the result."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    b, a, seed, _ = initialize(np.asarray(before, bool), np.asarray(after, bool), left, right)
    base = reconstruct(seed, b, a, left, right)[0]
    if not np.any(a & ~b):
        return base, base, base

    additions = cloud_data(b, a)[:, :2]
    distance = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)
    mask = link_mask(b, a, left, right)
    chosen = base
    best = None
    if mask is not None and distance[mask].max() >= CLEARANCE:
        route = coverage(np.zeros_like(b), mask, left, right)
        if route is not None:
            linked = reconstruct(smooth(route), b, a, left, right)[0]
            best = route_cost(base, left, right, additions)
            value = route_cost(linked, left, right, additions)
            if value < best:
                chosen, best = linked, value

    result = chosen
    for proposal in shortcuts(chosen, additions, distance):
        trial = reconstruct(smooth(proposal), b, a, left, right)[0]
        if best is None:
            best = route_cost(chosen, left, right, additions)
        value = route_cost(trial, left, right, additions)
        if value < best:
            result, best = trial, value
    return base, chosen, result


def predict(before, after, left, right):
    """Return the final ordered polyline with both observed endpoints fixed."""
    return stages(before, after, left, right)[-1]
