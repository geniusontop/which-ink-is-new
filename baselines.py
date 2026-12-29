"""CPU comparison methods for completing a missing pen segment.

Use PYTHONPATH=.local with Python 3, NumPy, SciPy and OpenCV. All methods return
ordered (x, y) coordinates, including both observed endpoints. They never use
the gap length. The fixed distances below assume a nominal 5 px stroke.
"""

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _tangent(near, far):
    # Bias the endpoint direction toward the last observed step.
    return _unit(near + 0.25 * far)


def _cubic(start, end, incoming, outgoing):
    # The handle length interpolates from one third of the chord for equal
    # tangents to two thirds for opposing tangents (a circular semicircle).
    cosine_half_angle = np.sqrt(np.clip((1 + incoming @ outgoing) / 2, 0, 1))
    handle = 2 * np.linalg.norm(end - start) / (3 * (1 + cosine_half_angle))
    t = np.linspace(0, 1, 65)[:, None]
    s = 1 - t
    return (
        s**3 * start
        + 3 * s**2 * t * (start + handle * incoming)
        + 3 * s * t**2 * (end - handle * outgoing)
        + t**3 * end
    )


def _graph(ink, before):
    """Eight-neighbor graph with soft clearance and old-ink costs."""
    y, x = np.nonzero(ink)
    xy = np.column_stack((x, y))
    ids = np.full((ink.shape[0] + 2, ink.shape[1] + 2), -1, dtype=np.int32)
    ids[y + 1, x + 1] = np.arange(len(xy), dtype=np.int32)
    neighbors = ids[y[:, None] + np.array([1, 2, 2, 2]), x[:, None] + np.array([2, 2, 1, 0])]
    i, k = np.nonzero(neighbors >= 0)
    j = neighbors[i, k]
    clear = cv2.distanceTransform(np.pad(ink.astype(np.uint8), 1), cv2.DIST_L2, 5)[y + 1, x + 1]
    # Old ink can remain the right route, for instance across an intersection.
    # Prefer the middle of the pen footprint and, secondarily, newly added ink.
    old = cv2.blur(before.astype(np.float32), (5, 5))[y, x]
    edge_penalty = np.maximum(0, 3.5 - clear)
    weight = 1 + 0.4 * edge_penalty**2 + 0.65 * old
    step = np.array([1.0, np.sqrt(2), 1.0, np.sqrt(2)])[k]
    costs = step * (weight[i] + weight[j]) / 2
    graph = csr_matrix((np.r_[costs, costs], (np.r_[i, j], np.r_[j, i])), shape=(len(xy), len(xy)))
    return xy, graph, edge_penalty, ~before[y, x]


def _ink_paths(before, after, start, end, incoming, outgoing):
    """Return a shortest path and a route covering unexplained added ink."""
    xy, graph, penalty, fresh = _graph(after, before)
    if not len(xy):
        return None

    def nearest(point):
        return int(np.argmin(np.sum((xy - point) ** 2, axis=1)))

    first, last = nearest(start), nearest(end)
    trees = {}
    paths = {}
    leg_costs = {}

    def expand(node):
        trees[node] = dijkstra(graph, indices=node, return_predecessors=True)

    expand(first)
    connected = np.isfinite(trees[first][0])
    if not connected[last]:
        return None
    candidates = fresh & connected

    def leg(a, b):
        if (a, b) not in paths:
            parent = trees[a][1]
            chain = [b]
            while chain[-1] != a:
                chain.append(int(parent[chain[-1]]))
            paths[a, b] = xy[chain[::-1]]
        return paths[a, b]

    def cost(a, b):
        if (a, b) not in leg_costs:
            value = trees[a][0][b]
            if a == first:
                p = leg(a, b)
                direction = _unit(p[min(5, len(p) - 1)] - p[0])
                value += 5 * (1 - incoming @ direction)
            if b == last:
                p = leg(a, b)
                direction = _unit(p[-1] - p[max(0, len(p) - 6)])
                value += 5 * (1 - outgoing @ direction)
            leg_costs[a, b] = value
        return leg_costs[a, b]

    def route_cost(route):
        return sum(cost(a, b) for a, b in zip(route, route[1:]))

    def route_points(route):
        pieces = [leg(a, b)[:-1] for a, b in zip(route, route[1:])]
        return np.vstack(pieces + [xy[last]])

    def smooth(p):
        # A single binomial filter softens the staircase of a discrete path.
        q = p.astype(float)
        if len(q) < 2:
            return np.stack([start, end])
        q[0], q[-1] = start, end
        q[1:-1] = 0.25 * (q[:-2] + 2 * q[1:-1] + q[2:])
        return q

    anchors = [first, last]
    path = route_points(anchors)
    shortest = smooth(path)
    # A route between adjacent endpoints can skip an entire loop. Add a
    # center-biased, farthest unexplained pixel and insert it at the least
    # extra geodesic cost, including a soft endpoint direction preference.
    for _ in range(6):
        canvas = np.ones_like(after, dtype=np.uint8)
        canvas[path[:, 1], path[:, 0]] = 0
        dist = cv2.distanceTransform(canvas, cv2.DIST_L2, 5)[xy[:, 1], xy[:, 0]]
        if not np.any(candidates & (dist > 4.5)):
            break
        priority = np.where(candidates, dist - 1.6 * penalty, -np.inf)
        node = int(np.argmax(priority))
        if priority[node] <= 2.5:
            break
        expand(node)
        options = [anchors[:i] + [node] + anchors[i:] for i in range(1, len(anchors))]
        options += [[first] + q[-2:0:-1] + [last] for q in options]
        anchors = min(options, key=route_cost)
        path = route_points(anchors)
    return shortest, smooth(path)


def baselines(before, after, left, right):
    """Complete a gap using two binary ink masks and three samples on either side.

    Ordered samples run into the gap in left and out of the gap in right.
    With no connected ink path, both graph methods fall back to the cubic.
    """
    before, after = np.asarray(before, bool), np.asarray(after, bool)
    left, right = np.asarray(left, float), np.asarray(right, float)
    start, end = left[-1], right[0]
    incoming = _tangent(left[-1] - left[-2], left[-2] - left[-3])
    outgoing = _tangent(right[1] - right[0], right[2] - right[1])
    cubic = _cubic(start, end, incoming, outgoing)
    paths = _ink_paths(before, after, start, end, incoming, outgoing)
    shortest, coverage = paths if paths is not None else (cubic.copy(), cubic.copy())
    return {
        "line": np.stack([start, end]),
        "cubic": cubic,
        "shortest": shortest,
        "coverage": coverage,
    }
