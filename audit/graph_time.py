"""Compare paired CPU costs of the two complete estimators on UCI inputs.

Run python3 -m audit.graph_time after make build to replace the timings.
Use --check for an offline consistency check against the full paired scores.
Measured times describe this implementation and hardware, not a speed bound.
"""
import argparse
from collections import defaultdict
import os
from time import thread_time_ns

# Set these before importing NumPy or OpenCV when run as a module.
for setting in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[setting] = "1"

import cv2
import numpy as np

from audit.pendigits import digits, PAIRS, VIEWS
from audit.ranking import save
from audit.transfer_check import all_views, uji, read
from audit.traversal import connect, walk, LIMIT
from baselines import _cubic, _tangent
from examples import uniform
from method import cloud_data, fast_fit, initialize, orders, persistence
from recover import constraints, smooth
from stress.evaluate import verify

SEED = 360719
COUNT = 12
FILES = {"uji": "uji_compare_raw", "pendigits": "pendigits_raw"}
TIMES = ("proposed_init", "global_init", "proposed_total", "global_total")


def plan(collection):
    """Select recordings using identifiers only, preserving all six views."""
    full = read(FILES[collection])
    ids = defaultdict(set)
    lookup = {}
    for record in full:
        w, j = int(record["writer"]), int(record["index"])
        key = w, j, record["condition"]
        assert key not in lookup
        ids[w].add(j)
        lookup[key] = record
    if collection == "uji":
        assert len(ids) == 20 and all(sorted(js) == list(range(124)) for js in ids.values())
    else:
        assert {(w, j) for w in ids for j in ids[w]} == PAIRS
    assert len(lookup) == len(VIEWS) * sum(map(len, ids.values()))
    subset = {}
    for w in sorted(ids):
        rng = np.random.default_rng([SEED, int(collection == "pendigits"), w])
        for j in rng.choice(sorted(ids[w]), size=COUNT, replace=False):
            for view in VIEWS:
                key = w, int(j), view
                subset[key] = lookup[key]
    return subset


def global_seed(obs):
    # Global branch of audit.traversal.predict, with no separate local search.
    before, after, left, right = obs
    b, a = persistence(before, after, left)
    ends = np.stack((left[-1], right[0]))
    incoming = _tangent(left[-1]-left[-2], left[-2]-left[0])
    outgoing = _tangent(right[1]-right[0], right[2]-right[1])
    graph = connect(a & ~b, ends)
    path, status, states, _ = walk(graph, incoming, outgoing)
    if path is None:
        path = _cubic(*ends, incoming, outgoing)
    path[[0, -1]] = ends
    path = smooth(path)
    path[[0, -1]] = ends
    return b, a, path, status, len(graph[0]), states


def measure(kind, obs):
    """Both pipelines pay for registration and their own graph and fits."""
    _, _, left, right = obs
    t0 = thread_time_ns()
    if kind == "global":
        b, a, path, status, edges, states = global_seed(obs)
    else:
        b, a, path, disconnected = initialize(*obs)
    t1 = thread_time_ns()
    cloud = cloud_data(b, a)
    if kind == "global":
        point = fast_fit(path, left, right, cloud, False)[0]
    else:
        point = orders(path, left, right, cloud, fast_fit, True)
    fitted = fast_fit(point, left, right, constraints(b, a))[0]
    t2 = thread_time_ns()
    assert t0 < t1 < t2 and np.array_equal(fitted[[0, -1]], [left[-1], right[0]])
    info = (dict(global_status=status, branches=edges, states=states)
            if kind == "global" else dict(proposed_disconnected=int(disconnected)))
    return fitted, info, t1-t0, t2-t0


def generate(collection):
    subset = plan(collection)
    records = uji() if collection == "uji" else digits()
    offset = 0 if collection == "uji" else 10000
    number = 0
    for w, j, *data in records:
        if (w, j, VIEWS[0]) not in subset:
            continue
        views = list(all_views(w + offset, j, data[-1]))
        if not number:
            # One full untimed recording per collection before taking samples.
            for _, obs, _ in views:
                for kind in ("proposed", "global"):
                    measure(kind, obs)
        assert tuple(view for view, _, _ in views) == VIEWS
        for c, obs, target in views:
            ref = uniform(target, 101)
            methods = ("proposed", "global")
            first = methods if number % 2 == 0 else methods[::-1]
            for rep, order in enumerate((first, first[::-1])):
                measured = {kind: measure(kind, obs) for kind in order}
                row = dict(collection=collection, writer=w, index=j, condition=c,
                           repetition=rep, first=order[0])
                for kind in methods:
                    path, info, init, total = measured[kind]
                    row.update(info)
                    row[kind + "_init_ns"] = init
                    row[kind + "_total_ns"] = total
                    row[kind + "_error"] = np.linalg.norm(uniform(path, 101) - ref, axis=1).mean()
                yield row
        number += 1
    assert number * len(VIEWS) == len(subset)
    print(collection, number, "recordings timed", flush=True)


def summarize(rows):
    pending = {}
    for row in rows:
        key = (row["collection"], int(row["writer"]), int(row["index"]),
               row["condition"], int(row["repetition"]))
        assert key not in pending
        pending[key] = row
    for collection in FILES:
        subset = plan(collection)
        for c in VIEWS:
            values = []
            branches, states = [], []
            disconnected = fallback = 0
            for (w, j, view), ref in subset.items():
                if c != view:
                    continue
                pair = [pending.pop((collection, w, j, c, r)) for r in range(2)]
                assert {row["first"] for row in pair} == {"proposed", "global"}
                for row in pair:
                    assert row["global_status"] == ref["global_status"]
                    assert row["global_status"] in {"ok", "limit", "empty"}
                    assert 0 <= int(row["states"]) <= LIMIT and int(row["branches"]) >= 0
                    assert int(row["proposed_disconnected"]) in (0, 1)
                    for kind, metric in (("proposed", "proposed"), ("global", "global_fit")):
                        assert abs(float(row[kind + "_error"]) - float(ref[metric])) < 1e-7
                        assert 0 < int(row[kind+"_init_ns"]) < int(row[kind+"_total_ns"])
                for name in ("proposed_disconnected", "branches", "states"):
                    assert pair[0][name] == pair[1][name]
                branches.append(int(pair[0]["branches"]))
                states.append(int(pair[0]["states"]))
                fallback += pair[0]["global_status"] != "ok"
                disconnected += int(pair[0]["proposed_disconnected"])
                values.append([sum(int(r[k+"_ns"]) for r in pair) / 2e6 for k in TIMES])
            result = dict(collection=collection, condition=c, n=len(values),
                          writers=len(values)//COUNT, global_fallback=fallback,
                          proposed_disconnected=disconnected, max_branches=max(branches),
                          max_states=max(states))
            for k, sample in zip(TIMES, np.asarray(values).T):
                for q, value in zip((50, 90), np.percentile(sample, (50, 90))):
                    result[f"{k}_p{q}_ms"] = round(float(value), 6)
            yield result
    assert not pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    verify()
    if not args.check:
        cv2.setNumThreads(1)
        rows = [row for name in FILES for row in generate(name)]
        summary = list(summarize(rows))
        save("graph_time_raw", rows, False)
        save("graph_time", summary, False)
    save("graph_time", list(summarize(read("graph_time_raw"))), True)


if __name__ == "__main__":
    main()
