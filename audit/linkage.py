"""Retrospective link between exact loop reversals and standard-view errors.

Run after audit.bound and stress.evaluate. The reference identifies and scores
loops after prediction. --check validates the released record scores and
recomputes all summaries without the original handwriting archives.
"""
import csv
import io
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist

from audit.bound import RAW as PAIRS, crossings, reverse
from audit.controls import N, area, excursion, loop_score
from examples import interp, length, uniform
from method import predict
from stress.evaluate import RESULTS, jobs, observations, verify

OUT = Path(__file__).resolve().parent / "results"
RAW = OUT / "linkage_raw.csv"
SUMMARY = OUT / "linkage.csv"


def read(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def encode(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def key(row):
    return int(row["writer"]), int(row["index"])


def sources():
    scores = {key(r): float(r["proposed"]) for r in read(RESULTS / "raw.csv")
              if r["condition"] == "standard"}
    pairs = {key(r): r for r in read(PAIRS)
             if r["mode"] == "split_equal_masks" and float(r["bound_px"]) > 0}
    assert len(scores) == 20150 and len(pairs) == 837 and pairs.keys() <= scores.keys()
    return scores, pairs


def traversal(path, truth):
    """Use the complementary-score proxy. Separate open and opposite loops."""
    loop = excursion(truth)
    if loop is None:
        return ""
    if loop_score(path, loop):
        return "correct"
    a, b, sign = loop
    segment = interp(path, np.linspace(a, b, N) * length(path))
    if np.linalg.norm(segment[0] - segment[-1]) > 5.2:
        return "open"
    return "opposite" if sign * area(segment) < 0 else "flat"


def alternate(truth, pair):
    """Reconstruct the exact mask-equivalent reversal selected by audit.bound."""
    a, b = int(pair["first"]), int(pair["second"])
    x = next(x for i, j, x in crossings(truth) if (i, j) == (a, b))
    split = np.vstack((truth[:a+1], x, truth[a+1:b+1], x, truth[b+1:]))
    other = uniform(reverse(split, a+1, b+2), N)
    d = np.linalg.norm(other - uniform(truth, N), axis=1).mean()
    assert abs(d - 2 * float(pair["bound_px"])) < 1e-8
    return other


def evaluate(scores, pairs):
    for count, (w, j, strokes, _) in enumerate(jobs(), 1):
        name, obs, truth, _ = next(observations(w, j, strokes, False))
        assert name == "standard"
        path = predict(*obs)
        points = uniform(path, N)
        distances = cdist(points, uniform(truth, N))
        ordered = np.diag(distances).mean()
        assert abs(ordered - scores[w, j]) < 1e-7
        chamfer = (distances.min(axis=0).mean() + distances.min(axis=1).mean()) / 2
        bound, rival = "", ""
        if (w, j) in pairs:
            pair = pairs[w, j]
            bound = pair["bound_px"]
            rival = np.linalg.norm(points - alternate(truth, pair), axis=1).mean()
        yield dict(writer=w, index=j, bound_px=bound, ordered_px=scores[w, j],
                   chamfer_px=chamfer, loop=traversal(path, truth), reversal_px=rival)
        if count % 2000 == 0:
            print("Scored", count, flush=True)


def summarize(scores, pairs, rows):
    assert len(rows) == len(scores) and {key(r) for r in rows} == set(scores)
    rows = sorted(rows, key=key)
    writer = np.asarray([key(r)[0] for r in rows])
    assert len(np.unique(writer)) == 65
    for r in rows:
        k = key(r)
        err = float(r["ordered_px"])
        assert err == scores[k] and 0 <= float(r["chamfer_px"]) <= err + 1e-8
        assert r["loop"] in {"", "open", "opposite", "correct", "flat"}
        if k in pairs:
            bound = float(r["bound_px"])
            other = float(r["reversal_px"])
            assert bound == float(pairs[k]["bound_px"]) and np.isfinite(other)
            assert abs(err-other) <= 2 * bound + 1e-7
            assert 2 * bound <= err + other + 1e-7
        else:
            assert not r["bound_px"] and not r["reversal_px"]
    # Independent cross-check against the previously released geometric audit.
    lookup = {key(r): r for r in rows}
    overlap = 0
    for r in read(OUT / "controls_raw.csv"):
        if r["condition"] == "standard" and r["method"] == "proposed":
            row = lookup[key(r)]
            assert abs(float(r["chamfer_px"]) - float(row["chamfer_px"])) < 1e-7
            assert r["loop_ok"] == (str(int(row["loop"] == "correct")) if row["loop"] else "")
            overlap += 1
    assert overlap == 260

    def values(name):
        return np.asarray([float(r[name]) if r[name] else np.nan for r in rows])
    d, c = values("ordered_px"), values("chamfer_px")
    b, r = values("bound_px"), values("reversal_px")
    status = np.asarray([row["loop"] for row in rows])
    certified = np.isfinite(b)
    severe = d > 5
    # Common resampled writers preserve dependence across the two groups.
    authors, index = np.unique(writer, return_inverse=True)
    draws = np.random.default_rng(491503).integers(0, len(authors), (4000, len(authors)))
    def means(mask, value):
        n = np.bincount(index, weights=mask, minlength=len(authors))[draws].sum(axis=1)
        totals = np.bincount(index, weights=value*mask, minlength=len(authors))[draws].sum(axis=1)
        assert np.all(n > 0)
        return totals / n
    contrasts = {}
    for name, value in (("ordered_px", d), ("chamfer_px", c), ("severe_pp", 100*severe)):
        diff = means(certified, value) - means(~certified, value)
        lo, hi = np.quantile(diff, [0.025, 0.975])
        contrasts["delta_"+name] = value[certified].mean() - value[~certified].mean()
        contrasts["lo_"+name] = lo
        contrasts["hi_"+name] = hi
    for label, mask in (("none_found", ~certified), ("detected", certified),
                        ("up_to_1", b <= 1), ("over_1_to_5", (b > 1) & (b <= 5)),
                        ("over_5", b > 5)):
        eligible = mask & (status != "")
        opposite = mask & (status == "opposite")
        result = dict(
            group=label, n=int(mask.sum()), writers=len(np.unique(writer[mask])),
            ordered_px=d[mask].mean(), median_px=np.median(d[mask]), chamfer_px=c[mask].mean(),
            severe=int(severe[mask].sum()), severe_pct=100*severe[mask].mean(),
            severe_chamfer_lt1=int(np.sum(mask & severe & (c < 1))),
            eligible_loops=int(eligible.sum()), correct=int(np.sum(mask & (status=="correct"))),
            open=int(np.sum(mask & (status=="open"))), opposite=int(opposite.sum()),
            flat=int(np.sum(mask & (status=="flat"))),
            opposite_severe=int(np.sum(opposite & severe)),
            opposite_severe_chamfer_lt1=int(np.sum(opposite & severe & (c < 1))),
            nearer_reversal=int(np.sum(mask & (r < d))) if label != "none_found" else "",
            reversal_severe=int(np.sum(mask & (r > 5))) if label != "none_found" else "",
        )
        result.update(contrasts if label == "detected" else dict.fromkeys(contrasts, ""))
        yield result


def main(check):
    verify()
    scores, pairs = sources()
    if not check:
        RAW.write_text(encode(list(evaluate(scores, pairs))))
    contents = encode(list(summarize(scores, pairs, list(read(RAW)))))
    if check:
        assert contents == SUMMARY.read_text()
    else:
        SUMMARY.write_text(contents)
    print(contents, end="")


if __name__ == "__main__":
    main("--check" in sys.argv)
