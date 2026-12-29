"""Run the locked SLDvec adaptation on one prespecified stress recording per writer.

Use the inference environment from comparison/run_sld.sh. The same classifier
seed is reused across conditions so an unchanged observation stays comparable.
"""

from concurrent.futures import ProcessPoolExecutor
import csv
import time

import numpy as np

from comparison import evaluate as reference
from stress.evaluate import CONDITIONS, RESULTS, jobs, observations, verify

FIELDS = (
    "writer",
    "index",
    "condition",
    "seed",
    "sld",
    "sld_status",
    "sld_ms",
    "sld_length",
    "sld_calls",
)


def sample():
    """Choose using only the planned eligibility flags and recording IDs."""
    verify()
    groups = {}
    for w, j, strokes, selected in jobs():
        if selected:
            group = groups.setdefault(w, {})
            assert j not in group
            group[j] = strokes
    assert len(groups) == 65
    picks = {}
    for w, candidates in sorted(groups.items()):
        assert len(candidates) == 62
        j = int(np.random.default_rng([987123, w]).choice(sorted(candidates)))
        picks[w, j] = candidates[j]
    return picks


def classifier_seed(w, j):
    return int(np.random.SeedSequence([987124, w, j]).generate_state(1)[0])


def keys(picks):
    return {(w, j, cond) for w, j in picks for cond in CONDITIONS}


def read_rows(path, expected):
    """Validate scores and seeds, including previously completed rows on resume."""
    rows = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or []) == FIELDS
        for row in reader:
            w, j = int(row["writer"]), int(row["index"])
            key = w, j, row["condition"]
            assert key in expected and key not in rows, key
            assert int(row["seed"]) == classifier_seed(w, j)
            assert None not in row and row["sld_status"].strip()
            assert int(row["sld_calls"]) >= 0
            for field in ("sld", "sld_ms", "sld_length"):
                assert 0 <= float(row[field]) < np.inf, (key, field)
            rows[key] = row
    return rows


def pending(picks, done):
    for (w, j), strokes in picks.items():
        seen = set()
        for cond, obs, truth, _ in observations(w, j, strokes, True):
            assert cond in CONDITIONS and cond not in seen
            seen.add(cond)
            if (w, j, cond) not in done:
                yield (w, j, cond, obs, truth)
        assert seen == set(CONDITIONS)


def predict(task):
    w, j, cond, obs, truth = task
    seed = classifier_seed(w, j)
    row = dict(writer=w, index=j, condition=cond, seed=seed)
    row.update(reference.score(obs, truth, "sld", seed))
    return row


def run():
    picks = sample()
    expected = keys(picks)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "sld.csv"
    partial = out.with_suffix(".partial")
    done = read_rows(partial, expected) if partial.exists() and partial.stat().st_size else {}
    start = time.monotonic()
    print("SLDvec", len(done), "of", len(expected), "already saved", flush=True)
    with (
        ProcessPoolExecutor(max_workers=2, initializer=reference.init_sld) as pool,
        partial.open("a", newline="") as f,
    ):
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        if not f.tell():
            writer.writeheader()
            f.flush()
        for n, row in enumerate(pool.map(predict, pending(picks, done)), len(done) + 1):
            writer.writerow(row)
            f.flush()
            if n % 10 == 0 or n == len(expected):
                print("SLDvec", n, len(expected), round(time.monotonic() - start, 1), flush=True)
    assert set(read_rows(partial, expected)) == expected
    partial.replace(out)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    run()
