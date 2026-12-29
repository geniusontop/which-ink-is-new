"""Task-matched global traversal control on all seven screened DigiLeTs views.

The motivation is the global continuity and retracing question in Qiao,
Nishiara and Yasuhara (2006), doi:10.1109/TPAMI.2006.216. This independent
comparator uses an explicit arc-coverage state and a turn cost. It does not
implement their local classifier, weighted matching or SLALOM algorithm.

Run python3 -m audit.traversal after make build. With --check, verify all
paired records and summaries offline. Use --check --replay for additional
checks against the source archives, including at least one case per view.
"""
import argparse
import csv
import io
from collections import defaultdict
from heapq import heappop, heappush
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from baselines import _cubic, _tangent, _unit
from comparison.niels import _graph, _thin, _trace
from examples import length, uniform
from method import cloud_data, fast_fit, persistence
from recover import constraints, smooth
from stress.evaluate import verify
from stress.external import extra_jobs
from stress.render import CONDITIONS, observations
from stress.stats import bootstrap

OUT = Path(__file__).resolve().parent / "results"
RAW = OUT / "traversal_raw.csv"
SUMMARY = OUT / "traversal.csv"
LIMIT = 40000
METHODS = ("graph", "graph_point", "graph_footprint", "local", "local_point",
           "local_footprint", "points", "proposed")
INFO = ("status", "branches", "states", "repeated", "local_status")


def connect(mask, ends):
    """Add rounded anchors and a Euclidean minimum spanning tree of bridges.

    Anchors can lie inside the occluder. Use straight connections across
    missing ink. Form a graph after rasterizing all bridges so intersecting
    lines allow a change of branch there too.
    """
    skeleton = _thin(mask)
    anchors = [tuple(p) for p in np.clip(np.rint(ends[:, ::-1]).astype(int), 0,
                                          np.array(mask.shape) - 1)]
    for p in anchors:
        skeleton[p] = 1
    n, labels = cv2.connectedComponents(skeleton, connectivity=8)
    if n > 2:
        coords = np.argwhere(skeleton)
        pieces = [coords[labels[tuple(coords.T)] == k] for k in range(1, n)]
        # Prim's algorithm with deterministic lexicographic tie breaking.
        remaining = set(range(1, n-1))
        links = {}
        i = 0
        while remaining:
            for j in sorted(remaining):
                d = cdist(pieces[i], pieces[j], metric="sqeuclidean")
                u, v = np.unravel_index(d.argmin(), d.shape)
                candidate = (d[u, v], i, j, u, v)
                if j not in links or candidate < links[j]:
                    links[j] = candidate
            _, k, i, u, v = min(links.values())
            cv2.line(skeleton, tuple(pieces[k][u, ::-1]), tuple(pieces[i][v, ::-1]), 1)
            remaining.remove(i)
            del links[i]
    return _graph(skeleton, anchors)


def walk(graph, incoming, outgoing, limit=LIMIT):
    """Minimize repeated arc length + 5 * sum(1 - cos(turn)).

    State is the last directed arc and the bitmask of visited undirected
    branches. Both orientations stay available, even for a repeated branch.
    Entering the goal incurs the final turn cost. Every transition is
    nonnegative, so Dijkstra gives a global minimum on this fixed graph
    whenever the terminal state is popped. The first traversal of every
    branch costs no length, a constant subtraction from complete walks.
    """
    edges, node, start, end, join, points = graph
    if not edges:
        return None, "empty", 0, 0
    full = (1 << len(edges)) - 1
    paths, spans, first, last = [], [], [], []
    options = defaultdict(list)
    for edge in edges:
        xy = points(edge)
        size = float(length(xy))
        # End directions over up to one nominal pen width.
        for arc, p in ((edge, xy), (edge[::-1], xy[::-1])):
            options[node[arc[0]]].append(len(paths))
            paths.append(arc)
            spans.append(size)
            first.append(_unit(p[min(5, len(p)-1)] - p[0]))
            last.append(_unit(p[-1] - p[max(-6, -len(p))]))
    source, goal = (-1, 0), (-2, full)
    best, parent, queue = {source: 0.0}, {}, [(0.0, source)]
    # Look up turns by direction. The final row and column are for the two
    # joins to the observed context, indexed by -1.
    costs = 5 * np.maximum(0.0, 1 - np.array(last+[incoming]) @ np.array(first+[outgoing]).T)
    states = 0
    while queue:
        cost, state = heappop(queue)
        if best[state] != cost:
            continue
        if state == goal:
            seq = []
            prev = parent[state]
            while prev != source:
                seq.append(prev[0])
                prev = parent[prev]
            route = [start]
            for k in reversed(seq):
                route = join(route, paths[k])
            return points(join(route, [end])), "ok", states, len(seq)-len(edges)
        if states >= limit:
            return None, "limit", states, 0
        states += 1
        i, covered = state
        v = node[start] if i < 0 else node[paths[i][-1]]
        if v == node[end] and covered == full:
            score = cost + costs[i, -1]
            if score < best.get(goal, np.inf):
                best[goal], parent[goal] = score, state
                heappush(queue, (score, goal))
        for j in options[v]:
            bit = 1 << (j // 2)
            nxt = (j, covered | bit)
            score = cost + costs[i, j] + (spans[j] if covered & bit else 0.0)
            if score < best.get(nxt, np.inf):
                best[nxt], parent[nxt] = score, state
                heappush(queue, (score, nxt))
    raise AssertionError("Connected graph must admit a walk with retracing")


def predict(before, after, left, right):
    b, a = persistence(before, after, left)
    ends = np.stack((left[-1], right[0]))
    incoming = _tangent(left[-1]-left[-2], left[-2]-left[0])
    outgoing = _tangent(right[1]-right[0], right[2]-right[1])
    graph = connect(a & ~b, ends)
    path, status, states, repeated = walk(graph, incoming, outgoing)
    # Niels and Vuurpijl (IWFHR 2006), local preference with backtracking.
    # The same contracted graph and continuous fits isolate the route choice.
    local, local_status = _trace(graph, left, LIMIT)
    if not graph[0]:
        local, local_status = None, "empty"
    cloud, brush = cloud_data(b, a), constraints(b, a)

    def refine(path):
        if path is None:
            path = _cubic(*ends, incoming, outgoing)
        path[[0, -1]] = ends
        curve = smooth(path)
        curve[[0, -1]] = ends
        # One point and one footprint pass, no order reversal or deletion.
        point = fast_fit(curve, left, right, cloud, False)[0]
        foot = fast_fit(point, left, right, brush)[0]
        for p in (curve, point, foot):
            assert np.isfinite(p).all() and np.array_equal(p[[0, -1]], ends)
        return curve, point, foot

    same = np.array_equal(path, local)
    global_paths = refine(path)
    local_paths = global_paths if same else refine(local)
    info = (status, len(graph[0]), states, repeated, local_status)
    return global_paths + local_paths, info


def evaluate(obs, target):
    paths, info = predict(*obs)
    truth = uniform(target, 101)
    errors = [np.linalg.norm(uniform(p, 101) - truth, axis=1).mean() for p in paths]
    return (*info, *errors)


def infer():
    t = perf_counter()
    with RAW.open("w", newline="") as fp:
        out = csv.writer(fp, lineterminator="\n")
        out.writerow(("writer", "index", "condition", *INFO, *METHODS[:-2]))
        for i, job in enumerate(extra_jobs(), 1):
            for c, obs, target, _ in observations(*job):
                out.writerow((*job[:2], c, *evaluate(obs, target)))
            if i % 100 == 0:
                fp.flush()
                print("Scored", i, "records in", round(perf_counter()-t, 1), "s", flush=True)
    print("Completed", i, "recordings in", round(perf_counter()-t, 1), "s")


def validate(replay):
    """Validate every score key and optionally rerun the hardest searches."""
    def read(path):
        result = {}
        with path.open() as f:
            for row in csv.DictReader(f):
                key = int(row["writer"]), int(row["index"]), row["condition"]
                assert key not in result
                result[key] = row
        return result

    records = read(RAW)
    refs = read(OUT / "additional.csv")
    ids = sorted({k[:2] for k in refs})
    assert len(ids) == 1253 and len({w for w, _ in ids}) == 21
    assert records.keys() == refs.keys() == {(w, j, c) for w, j in ids for c in CONDITIONS}
    for key, row in records.items():
        row.update((k, refs[key][k]) for k in METHODS[-2:])
        assert row["status"] in ("ok", "empty", "limit")
        assert row["local_status"] in ("ok", "empty", "limit", "no_theory")
        assert int(row["branches"]) >= 0 and int(row["repeated"]) >= 0
        assert 0 <= int(row["states"]) <= LIMIT
        assert (row["status"] == "empty") == (int(row["branches"]) == 0)
        assert (row["status"] == "ok") or int(row["repeated"]) == 0
        assert all(0 <= float(row[k]) < np.inf for k in METHODS)
    if replay:
        pending = set()
        for c in CONDITIONS:
            keys = [(w, j, c) for w, j in ids]
            pending.add(max(keys, key=lambda k: int(records[k]["states"])))
            pending.add(max(keys, key=lambda k: abs(float(records[k]["local_footprint"]) -
                                                   float(records[k]["graph_footprint"]))))
        selected = {key[:2] for key in pending}
        for job in extra_jobs():
            if job[:2] not in selected:
                continue
            for c, obs, target, _ in observations(*job):
                key = (*job[:2], c)
                if key in pending:
                    pending.remove(key)
                    values = evaluate(obs, target)
                    assert [str(x) for x in values[:5]] == [records[key][k] for k in INFO]
                    assert np.allclose(values[5:], [float(records[key][k]) for k in METHODS[:-2]],
                                       rtol=0, atol=1e-7)
        assert not pending
    return ids, records


def summarize(ids, records):
    """Paired mean differences, pooled over records, resampling whole writers."""
    writers, owners = np.unique([w for w, _ in ids], return_inverse=True)
    for c in CONDITIONS:
        data = [records[w, j, c] for w, j in ids]
        values = np.array([[float(r[k]) for k in METHODS] for r in data])
        means, _ = bootstrap(values, owners, len(writers))
        row = dict(condition=c, n=len(ids), writers=len(writers),
                   multi=sum(int(r["branches"]) > 1 for r in data),
                   retrace=sum(int(r["repeated"]) > 0 for r in data),
                   max_states=max(int(r["states"]) for r in data),
                   fallback=sum(r["status"] != "ok" for r in data),
                   local_fallback=sum(r["local_status"] != "ok" for r in data))
        for k, y in zip(METHODS, values.T):
            row[k] = y.mean()
            row[k+"_gt5"] = int((y > 5).sum())
        for name, a, b in (
            ("graph_minus_proposed", "graph_footprint", "proposed"),
            ("local_minus_proposed", "local_footprint", "proposed"),
            ("local_minus_graph", "local_footprint", "graph_footprint"),
            ("graph_point_minus_points", "graph_point", "points"),
            ("graph_point_minus_graph_footprint", "graph_point", "graph_footprint"),
        ):
            i, j = METHODS.index(a), METHODS.index(b)
            row[name] = row[a] - row[b]
            row[name+"_lo"], row[name+"_hi"] = np.quantile(means[:, i]-means[:, j], [.025, .975])
        yield row


def smoke():
    """A single spur forces one retrace, regardless of its turn penalty."""
    mask = np.zeros((128, 128), bool)
    mask[60, 10:101] = True
    mask[32:60, 58] = True
    ends = np.array([[10., 60.], [100., 60.]])
    direction = np.array([1., 0.])
    g = connect(mask, ends)
    path, status, _, repeats = walk(g, direction, direction)
    assert status == "ok" and repeats == 1 and np.array_equal(path[[0, -1]], ends)
    assert np.any((path == [58, 32]).all(axis=1))
    assert walk(g, direction, direction, limit=1)[1] == "limit"

    # A loop admits both orders. Opposite boundary tangents must reverse
    # the optimum even though the graph has the same vertex and edges.
    square = np.array([(x, 0) for x in range(6)] + [(6, y) for y in range(6)] +
                      [(x, 6) for x in range(6, 0, -1)] + [(0, y) for y in range(6, 0, -1)])
    arc = list(range(len(square))) + [0]
    loop = ([arc], [1], 0, 0, lambda p, q: p + q[1:], lambda ids: square[ids])
    up = np.array([0., -1.])
    assert np.array_equal(walk(loop, direction, up)[0], square[arc])
    assert np.array_equal(walk(loop, -up, -direction)[0], square[arc[::-1]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the stored summary.")
    parser.add_argument("--replay", action="store_true", help="Check selected predictions from source.")
    parser.add_argument("--summarize", action="store_true", help="Rebuild summary from raw scores.")
    args = parser.parse_args()
    verify()
    smoke()
    if not (args.check or args.summarize):
        infer()
    rows = list(summarize(*validate(args.replay)))
    fp = io.StringIO()
    out = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n", restval="")
    out.writeheader()
    for r in rows:
        out.writerow({k: f"{v:.9f}" if isinstance(v, (float, np.floating)) else v
                      for k, v in r.items()})
    if args.check:
        assert SUMMARY.read_text() == fp.getvalue()
    else:
        SUMMARY.write_text(fp.getvalue())
    print("Validated", sum(r["n"] for r in rows), "global and local traversal pairs.")


if __name__ == "__main__":
    main()
