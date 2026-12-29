"""Ordered stroke initialization when a foreground path is disconnected."""

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import cdist

from recover import smooth


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-10)


def _graph(b, a, start, end):
    """Keep both anchor observations even when one lies off foreground."""
    ink = a.astype(np.uint8)
    anchors = np.rint([start, end]).astype(int).clip(0, np.array(a.shape[::-1]) - 1)
    ink[anchors[:, 1], anchors[:, 0]] = 1
    y, x = np.nonzero(ink)
    xy = np.column_stack((x, y)).astype(float)
    ids = np.full((a.shape[0] + 2, a.shape[1] + 2), -1, dtype=np.int32)
    ids[y + 1, x + 1] = np.arange(len(xy))
    start_id, end_id = ids[anchors[:, 1] + 1, anchors[:, 0] + 1]
    nbr = ids[y[:, None] + [1, 2, 2, 2], x[:, None] + [2, 2, 1, 0]]
    u, k = np.nonzero(nbr >= 0)
    v = nbr[u, k]
    clear = cv2.distanceTransform(ink, cv2.DIST_L2, 5)[y, x]
    old = cv2.blur(b.astype(np.float32), (5, 5))[y, x]
    cost = 1 + 0.20 * old + 0.23 * np.maximum(2.25 - clear, 0) ** 2
    edges = (cost[u] + cost[v]) * np.array([0.5, 0.70710678, 0.5, 0.70710678])[k]
    graph = csr_matrix((np.r_[edges, edges], (np.r_[u, v], np.r_[v, u])), shape=(len(xy),) * 2)
    return graph, xy, start_id, end_id, a[y, x] & ~b[y, x], clear


def _bridge(p, q, left, right):
    """Continue each side across the break using its local orientation."""
    x, y = p[-1], q[0]
    size = np.linalg.norm(y - x)
    incoming = p[-6] if len(p) >= 6 else left[0]
    outgoing = q[5] if len(q) >= 6 else right[-1]
    d1 = _unit(x - incoming)
    d2 = _unit(outgoing - y)
    t = np.linspace(0, 1, int(size) + 2)[1:-1, None]
    s = 1 - t
    return x + (3 * t * t - 2 * t**3) * (y - x) + size * s * t * (s * d1 - t * d2)


def seed(b, a, left, right):
    """Return a smoothed route stretching inward from each visible anchor."""
    if not np.any(a & ~b):
        return None
    graph, xy, start, end, fresh, clear = _graph(b, a, left[-1], right[0])
    dist, pred = dijkstra(graph, indices=[start, end], return_predecessors=True)
    if np.isfinite(dist[0, end]):
        return None

    def tips(i, anchor):
        valid = fresh & np.isfinite(dist[i])
        if not valid.any():
            return np.array([anchor])
        # A break should occur after following the visible branches as
        # far as possible, avoiding a shortcut across their nearest flanks.
        quality = dist[i] + 2 * np.minimum(clear, 2.5)
        return np.flatnonzero(valid & (quality >= quality[valid].max() - 0.42 * max(a.shape)))

    u, v = tips(0, start), tips(1, end)
    gap = cdist(xy[u], xy[v])
    if gap.min() > 0.42 * max(a.shape):
        return None
    span = dist[0, u, None] + dist[1, v]
    support = np.minimum(clear, 2.5)
    cost = gap - 1.35 * span - 2.1 * (support[u, None] + support[v])
    cost[gap > min(0.38 * max(a.shape), gap.min() + 21)] = np.inf
    i, j = np.unravel_index(cost.argmin(), cost.shape)
    if not np.isfinite(cost[i, j]):
        return None

    def leg(parent, origin, dst):
        chain = [dst]
        while chain[-1] != origin:
            chain.append(parent[chain[-1]])
        return chain[::-1]

    def branch(anchor, tip, d0, pred0):
        stops = [anchor, tip]
        trees = {anchor: (d0, pred0)}
        route = leg(pred0, anchor, tip)
        eligible = np.flatnonzero(fresh & np.isfinite(d0))
        if not len(eligible):
            return xy[route]
        for _ in range(5):
            miss = cdist(xy[eligible], xy[route]).min(axis=1)
            if miss.max() <= 4.2:
                break
            waypoint = eligible[(miss + 1.5 * support[eligible]).argmax()]
            tree = dijkstra(graph, indices=waypoint, return_predecessors=True)
            trees[waypoint] = tree
            ds = tree[0][stops]
            extra = ds[:-1] + ds[1:] - np.array([trees[x][0][y] for x, y in zip(stops, stops[1:])])
            stops.insert(extra.argmin() + 1, waypoint)
            route = [anchor]
            for x, y in zip(stops, stops[1:]):
                route.extend(leg(trees[x][1], x, y)[1:])
        return xy[route]

    p = branch(start, u[i], dist[0], pred[0])
    q = branch(end, v[j], dist[1], pred[1])[::-1]
    p[0], q[-1] = left[-1], right[0]
    extra = fresh & ~np.isfinite(dist).any(axis=0)
    pieces = [p]
    # A stroke may have crossed the erased region more than once. Visit
    # disconnected intermediate evidence in the inferred gap, if present.
    for _ in range(3):
        indices = np.flatnonzero(extra)
        if len(indices) < 3:
            break
        d = cdist(np.stack((pieces[-1][-1], q[0])), xy[indices])
        src = indices[d[0].argmin()]
        if d[0].min() > 0.35 * max(a.shape):
            break
        costs, tree = dijkstra(graph, indices=src, return_predecessors=True)
        valid = np.isfinite(costs[indices])
        extra &= ~np.isfinite(costs)
        if valid.sum() < 3:
            continue
        dst = indices[valid][d[1, valid].argmin()]
        pieces.append(branch(src, dst, costs, tree))
    pieces.append(q)
    route = [p]
    for x, y in zip(pieces, pieces[1:]):
        route.extend([_bridge(x, y, left, right), y])
    return smooth(np.vstack(route))
