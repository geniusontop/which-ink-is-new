"""Frozen method and matched controls on held-out writer trajectories."""

import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys
import time

import numpy as np
from baselines import baselines
from comparison.niels import niels
from examples import uniform
from method import (
    point_reference,
    reconcile,
    predict,
    initialize,
    cloud_data,
    orders,
    fast_fit,
    smooth,
)
from stress.data import records, prepare
from stress.render import CONDITIONS, observations

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
LOCK = HERE / "lock.json"


def verify(freeze=False):
    if not __debug__:
        raise RuntimeError("Assertions required")
    names = (
        "protocol.md",
        "data.py",
        "render.py",
        "evaluate.py",
        "stats.py",
        "sld_transfer.py",
        "sld_stats.py",
        "../comparison/evaluate.py",
        "../comparison/sld.py",
        "../comparison/niels.py",
        "../examples.py",
        "../method.py",
        "../baselines.py",
        "../recover.py",
        "../fast_seed.py",
        "../coverage.cpp",
        "../gap.py",
        "../optimize.cpp",
        "../distance.cpp",
    )
    hashes = {k: hashlib.sha256((HERE / k).read_bytes()).hexdigest() for k in names}
    if freeze:
        with LOCK.open("x") as f:
            json.dump(hashes, f, indent=2)
            f.write("\n")
    assert json.loads(LOCK.read_text()) == hashes


@lru_cache(None)
def paired_indices(w):
    offsets = np.random.default_rng([779262, w]).integers(0, 5, 62)
    return frozenset((np.arange(62) * 5 + offsets).tolist())


def expected_keys():
    return {
        (w, j, c)
        for w in prepare()[12:]
        for j in range(310)
        for c in (CONDITIONS if j in paired_indices(w) else ("standard",))
    }


def jobs():
    for w, j, strokes in records():
        if w > 22:
            yield w, j, strokes, j in paired_indices(w)


def score(w, j, c, obs, target, metadata):
    row = dict(writer=w, index=j, condition=c, **metadata)
    before, after, left, right = obs
    paths = {}
    for ours in (j % 2, 1 - j % 2):
        start = time.perf_counter()
        if ours:
            paths["proposed"] = predict(*obs)
            row["proposed_ms"] = (time.perf_counter() - start) * 1000
        else:
            b, a = reconcile(before, after)
            initial = baselines(b, a, left, right)
            seed = smooth(initial["coverage"])
            paths["cloud_order"] = point_reference(seed, b, a, left, right)
            row["reference_ms"] = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    paths["niels"], status = niels(*reconcile(before, after), left, right, return_status=True)
    row["niels_ms"] = (time.perf_counter() - start) * 1000
    row["niels_status"] = status
    # Matched point-only control with our registration and initialization.
    paired_b, paired_a, p, disconnected = initialize(*obs)
    row["disconnected"] = int(disconnected)
    cloud = cloud_data(paired_b, paired_a)
    paths["points"] = orders(p, left, right, cloud, fast_fit, True)
    truth = uniform(target, 101)
    for k in ("proposed", "cloud_order", "points", "niels"):
        error = np.linalg.norm(uniform(paths[k], 101) - truth, axis=1).mean()
        assert np.isfinite(error)
        row[k] = error
    return row


def process(job):
    w, j, strokes, selected = job
    return [score(w, j, *sample) for sample in observations(w, j, strokes, selected)]


def run(workers):
    verify()
    expected = expected_keys()
    assert len(expected) == 44330
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "raw.csv"
    temp = out.with_suffix(".partial")
    done = set()
    if temp.exists():
        with temp.open() as f:
            for r in csv.DictReader(f):
                expected.remove((int(r["writer"]), int(r["index"]), r["condition"]))
                done.add((int(r["writer"]), int(r["index"])))
        assert all((w, j) not in done for w, j, _ in expected)
    todo = (job for job in jobs() if job[:2] not in done)
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool, temp.open("a", newline="") as f:
        writer = None
        for i, rows in enumerate(pool.map(process, todo, chunksize=6), 1):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                if not done:
                    writer.writeheader()
            for row in rows:
                expected.remove((row["writer"], row["index"], row["condition"]))
            writer.writerows(rows)
            if i % 100 == 0:
                f.flush()
            if i % 500 == 0:
                print(
                    "DigiLeTs",
                    44330 - len(expected),
                    44330,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    assert not expected
    temp.replace(out)
    print("Complete", 44330, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        verify(True)
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]))
