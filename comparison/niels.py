"""Known-endpoint adaptation of Niels and Vuurpijl's ideal-path algorithm.

R. Niels and L. Vuurpijl, Automatic Trajectory Extraction And Validation Of
Scanned Handwritten Characters, IWFHR 2006, pp. 343–348, Sections 2.1–2.2.2.
https://static.aminer.org/pdf/PDF/000/294/989/recovery_of_drawing_order_from_scanned_images_of_multi_stroke.pdf

Independent reimplementation. The paper assumes one isolated connected stroke
with two visible boundary nodes. Here we thin newly deposited ink (Zhang–Suen
instead of Huang et al.), add the supplied endpoints and join pieces by a
minimum spanning tree of shortest paths inside the final ink. Forced endpoint
nodes may fall at junctions. To break ambiguity there, the observed incoming
trace supplies the initial direction. The paper's separate prototype-based DTW
classifier requires character labels and exemplars and is not part of this
ideal-path method. No gap length, writer or character labels enter this code.
"""

from collections import defaultdict, deque
from functools import lru_cache

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def _thinning_lut():
    # Zhang and Suen, CACM 1984, https://doi.org/10.1145/357994.358023
    # Bits run clockwise from north.
    bits = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)
    n, e, s, w = bits[:, ::2].T
    count = bits.sum(axis=1)
    transitions = (bits & ~np.roll(bits, 1, axis=1)).sum(axis=1)
    eligible = (count >= 2) & (count <= 6) & (transitions == 1)
    return (
        eligible & ~(n & e & s) & ~(e & s & w),
        eligible & ~(n & e & w) & ~(n & s & w),
    )


_LUT = _thinning_lut()
_KERNEL = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], np.float32)


def _thin(mask):
    ink = mask.astype(np.uint8)
    while True:
        count = cv2.countNonZero(ink)
        for lut in _LUT:
            code = cv2.filter2D(ink, -1, _KERNEL, borderType=cv2.BORDER_CONSTANT)
            ink[lut[code]] = 0
        if cv2.countNonZero(ink) == count:
            return ink


def _connect(ink, skel, endpoints):
    """Adapt snapshots to a single stroke. No trajectory data are used."""
    y, x = np.nonzero(ink)
    if not len(x):
        return None
    xy = np.column_stack((x, y))
    a, b = [np.argmin(((xy - p) ** 2).sum(axis=1)) for p in endpoints]
    skel[y[[a, b]], x[[a, b]]] = 1
    count, components = cv2.connectedComponents(skel, connectivity=8)
    anchors = [(int(y[i]), int(x[i])) for i in (a, b)]
    if count == 2:
        return anchors
    # Find shortest bridges across old ink via a multi-source geodesic
    # Voronoi diagram. A Kruskal sweep across its interfaces yields the MST.
    ids = np.full(np.array(ink.shape) + 2, -1, dtype=np.int32)
    ids[y + 1, x + 1] = np.arange(len(x))
    neighbors = ids[y[:, None] + [1, 2, 2, 2], x[:, None] + [2, 1, 0, 2]]
    u, k = np.nonzero(neighbors >= 0)
    v = neighbors[u, k]
    costs = np.sqrt(1.0 + (k >= 2))
    graph = csr_matrix((np.r_[costs, costs], (np.r_[u, v], np.r_[v, u])), shape=(len(x), len(x)))
    d, prev, root = dijkstra(
        graph, indices=np.flatnonzero(skel[y, x]), min_only=True, return_predecessors=True
    )
    labels = components[y, x][root.clip(min=0)]
    border = np.flatnonzero((labels[u] != labels[v]) & np.isfinite(d[u]))
    distances = d[u[border]] + d[v[border]] + costs[border]
    tree = list(range(count))

    def find(i):
        while tree[i] != i:
            tree[i] = tree[tree[i]]
            i = tree[i]
        return i

    for i in border[np.argsort(distances, kind="stable")]:
        left, right = find(labels[u[i]]), find(labels[v[i]])
        if left == right:
            continue
        tree[right] = left
        count -= 1
        for j in (u[i], v[i]):
            while j >= 0:
                skel[y[j], x[j]] = 1
                j = prev[j]
        if count == 2:
            return anchors
    return None


def _graph(skel, anchors):
    """Niels and Vuurpijl §2.1. Keep junction pixels on each traced path."""
    skel = np.pad(skel, 1)
    w = skel.shape[1]
    offsets = np.array([-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1])
    pixels = np.flatnonzero(skel)
    near = pixels[:, None] + offsets
    ii, jj = np.nonzero(skel.ravel()[near])
    adj = {i: [] for i in pixels.tolist()}
    for i, j in zip(pixels[ii].tolist(), near[ii, jj].tolist()):
        adj[i].append(j)
    markers = np.zeros_like(skel)
    markers.ravel()[pixels[np.bincount(ii, minlength=len(pixels)) != 2]] = 1
    start, end = [(y + 1) * w + x + 1 for y, x in anchors]
    markers.ravel()[[start, end]] = 1
    # Treat one-pixel triangular detours inside an 8-connected blob as
    # part of that blob. They enclose no paper and are not true loops.
    flags = markers.ravel()
    for i, nb in adj.items():
        if len(nb) == 2 and flags[nb[0]] and flags[nb[1]] and nb[0] in adj[nb[1]]:
            flags[i] = 1
    _, labels = cv2.connectedComponents(markers, connectivity=8)
    node = labels.ravel().tolist()

    @lru_cache(None)
    def inside(p, q):
        # Shortest pixel walk inside the junction between two incident arcs.
        if p == q:
            return [p]
        pending = deque([p])
        prev = {p: None}
        while pending:
            i = pending.popleft()
            for j in adj[i]:
                if node[j] == node[p] and j not in prev:
                    prev[j] = i
                    if j == q:
                        path = [q]
                        while path[-1] != p:
                            path.append(prev[path[-1]])
                        return path[::-1]
                    pending.append(j)
        raise AssertionError("Invalid junction")

    def join(path, tail):
        return path + inside(path[-1], tail[0])[1:] + tail[1:]

    # Follow all degree-two chains. Only keep one orientation of each here.
    edges = {}
    for i in np.flatnonzero(markers).tolist():
        for j in adj[i]:
            if node[j]:
                continue
            path = [i, j]
            while not node[path[-1]]:
                p, q = adj[path[-1]]
                path.append(q if p == path[-2] else p)
            if (path[0], path[1]) < (path[-1], path[-2]):
                edges[len(edges)] = path
    # Merge blobs with just two incident lines unless they mark an endpoint.
    incident = defaultdict(list)
    for i, path in edges.items():
        incident[node[path[0]]].append(i)
        incident[node[path[-1]]].append(i)
    for v, ids in incident.items():
        if v in (node[start], node[end]) or len(ids) != 2 or ids[0] == ids[1]:
            continue
        i, j = ids
        head, tail = edges[i], edges.pop(j)
        if node[head[-1]] != v:
            head = head[::-1]
        if node[tail[0]] != v:
            tail = tail[::-1]
        edges[i] = join(head, tail)
        other = incident[node[tail[-1]]]
        other[other.index(j)] = i

    def points(path):
        y, x = np.divmod(path, w)
        return np.column_stack((x - 1, y - 1)).astype(float)

    return list(edges.values()), node, start, end, join, points


def _curvature(path, junction=None):
    """§2.2.1(iii). Use the longest interval for ties in y extrema."""
    y = path[:, 1]
    lo, hi = np.flatnonzero(y == y.min()), np.flatnonzero(y == y.max())
    a, b = max(((lo[0], hi[-1]), (hi[0], lo[-1])), key=lambda ab: ab[1] - ab[0])
    # If the extrema clip away the turn itself, keep the whole pair.
    if junction is not None and not a < junction < b:
        a, b = 0, len(path) - 1
    p = path[a : b + 1]
    d = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    if d[-1] == 0:
        return np.inf
    s = np.linspace(0.0, d[-1], 30)
    vx, vy = (np.diff(np.interp(s, d, c)) for c in p.T)
    valid = vx * vx + vy * vy > 1.0e-18
    vx, vy = vx[valid], vy[valid]
    if len(vx) < 2:
        return np.inf
    cross = vx[:-1] * vy[1:] - vy[:-1] * vx[1:]
    dot = vx[:-1] * vx[1:] + vy[:-1] * vy[1:]
    return float(np.arctan2(abs(cross), dot).mean())


def _trace(graph, incoming, max_states):
    """§2.2.2. First valid theory in local curvature order, backtracking
    if a choice violates §2.2's coverage or direction restrictions.
    """
    edges, node, start, end, join, points = graph
    arcs = []
    out = defaultdict(list)
    for e in edges:
        for path in (e, e[::-1]):
            out[node[path[0]]].append(len(arcs))
            arcs.append(path)
    target = [node[p[-1]] for p in arcs]
    banned = [1 << i if node[p[0]] != target[i] else 3 << (i & ~1) for i, p in enumerate(arcs)]
    all_edges = (1 << len(edges)) - 1
    if len(edges) >= 350:
        return None, "limit"

    @lru_cache(None)
    def rank(prev, i):
        if prev < 0:
            pair = np.vstack([incoming, points(join([start], arcs[i]))])
        else:
            pair = points(join(arcs[prev], arcs[i]))
        # Equal curvatures prefer continuing over an immediate reversal.
        junction = len(incoming) if prev < 0 else len(arcs[prev]) - 1
        return _curvature(pair, junction), int(i == (prev ^ 1)), i

    @lru_cache(None)
    def options(v, prev):
        if len(out[v]) < 2:
            return out[v]
        return sorted(out[v], key=lambda i: rank(prev, i))

    dead = set()
    states = 0

    def search(v, prev, used, covered):
        nonlocal states
        if v == node[end] and covered == all_edges:
            return []
        if (v, used) in dead:
            return None
        states += 1
        if states > max_states:
            raise OverflowError
        for i in options(v, prev):
            if used & (1 << i):
                continue
            trail = search(target[i], i, used | banned[i], covered | (1 << (i // 2)))
            if trail is not None:
                return [i] + trail
        dead.add((v, used))
        return None

    try:
        sequence = search(node[start], -1, 0, 0)
    except OverflowError:
        return None, "limit"
    if sequence is None:
        return None, "no_theory"
    path = [start]
    for i in sequence:
        path = join(path, arcs[i])
    return points(join(path, [end])), "ok"


def niels(before, after, left, right, *, return_status=False, max_states=20000):
    """Return ordered (x, y). Optionally return (path, status).

    'ok' denotes a completed graph traversal. When the setup is unsupported,
    return the straight segment and an explicit reason for auditability.
    """
    before, after = np.asarray(before, bool), np.asarray(after, bool)
    left, right = np.asarray(left, float), np.asarray(right, float)
    ends = np.stack([left[-1], right[0]])
    skel = _thin(after & ~before)
    path = None
    if skel.any():
        anchors = _connect(after, skel, ends)
        if anchors is None:
            status = "disconnected"
        else:
            path, status = _trace(_graph(skel, anchors), left, max_states)
    else:
        status = "no_visible_skeleton"
    if path is None or len(path) < 2:
        if status == "ok":
            status = "degenerate"
        path = ends
    else:
        path[[0, -1]] = ends
    return (path, status) if return_status else path
