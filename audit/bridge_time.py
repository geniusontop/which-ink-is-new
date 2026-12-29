"""Paired end-to-end CPU cost on the fixed sample from audit.graph_time.

Run python3 -m audit.bridge_time after scoring both UCI collections. Use
--check to verify saved errors, sampling, paired repetitions and summaries
without fetching recordings. The timer excludes rendering, I/O and scoring.
"""
import argparse
import os
from time import thread_time_ns

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import cv2
import numpy as np

import bridge_fit
from audit import graph_time
from audit.bridge_eval import dataset, fingerprint, indexed, views
from audit.pendigits import VIEWS
from audit.ranking import save
from audit.transfer_check import read
from examples import uniform
from stress.evaluate import verify

METHODS = ("bridge", "global")


def measure(method, obs):
    if method == "global":
        path, info, _, total = graph_time.measure("global", obs)
        return path, total, info["global_status"]
    start = thread_time_ns()
    path = bridge_fit.predict(*obs)
    elapsed = thread_time_ns() - start
    assert np.array_equal(path[[0, -1]], [obs[2][-1], obs[3][0]])
    return path, elapsed, None


def generate(name):
    subset = graph_time.plan(name)
    number = 0
    for w, j, strokes in dataset(name):
        if (w, j, VIEWS[0]) not in subset:
            continue
        batch = list(views(name, w, j, strokes))
        assert tuple(c for c, _, _ in batch) == VIEWS
        if not number:
            for _, obs, _ in batch:
                for method in METHODS:
                    measure(method, obs)
        first = METHODS if number % 2 == 0 else METHODS[::-1]
        for c, obs, target in batch:
            ref = uniform(target, 101)
            for rep, order in enumerate((first, first[::-1])):
                results = {m: measure(m, obs) for m in order}
                row = dict(collection=name, writer=w, index=j, condition=c,
                           repetition=rep, first=order[0], global_status=results["global"][2])
                for m in METHODS:
                    path, total, _ = results[m]
                    row[m + "_total_ns"] = total
                    row[m + "_error"] = np.linalg.norm(uniform(path, 101) - ref, axis=1).mean()
                yield row
        number += 1
    assert number * len(VIEWS) == len(subset)
    print(name, number, "recordings timed", flush=True)


def summarize(rows):
    pending = {}
    order = {}
    for row in rows:
        name, w, j = row["collection"], int(row["writer"]), int(row["index"])
        ids = order.setdefault(name, {})
        i = ids.setdefault((w, j), len(ids))
        rep = int(row["repetition"])
        assert row["first"] == METHODS[(i + rep) % 2]
        key = (name, w, j, row["condition"], rep)
        assert key not in pending
        pending[key] = row
    digest = fingerprint()
    for name in graph_time.FILES:
        subset = graph_time.plan(name)
        bridge = indexed(read("bridge_" + name + "_raw"))
        for c in VIEWS:
            values = []
            for (w, j, view), ref in subset.items():
                if view != c:
                    continue
                other = bridge[w, j, c]
                assert other["predictor_sha256"] == digest
                pair = [pending.pop((name, w, j, c, rep)) for rep in (0, 1)]
                for row in pair:
                    assert row["global_status"] == ref["global_status"]
                    assert abs(float(row["global_error"]) - float(ref["global_fit"])) < 1e-7
                    assert abs(float(row["bridge_error"]) - float(other["bridge"])) < 1e-7
                    assert all(int(row[m + "_total_ns"]) > 0 for m in METHODS)
                # Convert the average of the two measurements to milliseconds.
                values.append([sum(int(r[m + "_total_ns"]) for r in pair) / 2e6 for m in METHODS])
            result = dict(collection=name, condition=c, n=len(values),
                          writers=len(values) // graph_time.COUNT)
            for method, sample in zip(METHODS, np.asarray(values).T, strict=True):
                for q, value in zip((50, 90), np.percentile(sample, (50, 90))):
                    result[f"{method}_total_p{q}_ms"] = round(float(value), 6)
            yield result
    assert not pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    verify()
    if not args.check:
        cv2.setNumThreads(1)
        rows = [r for name in graph_time.FILES for r in generate(name)]
        summary = list(summarize(rows))
        save("bridge_time_raw", rows, False)
        save("bridge_time", summary, False)
    save("bridge_time", list(summarize(read("bridge_time_raw"))), True)


if __name__ == "__main__":
    main()
