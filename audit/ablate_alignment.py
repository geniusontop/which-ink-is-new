"""Exhaustive single-vs-multiple alignment comparison on every familiar-writer view."""
import argparse
import csv
from time import perf_counter

from audit.ablate import HERE, ROOT, RAW, function, write
from audit.masks import inspect_ink
import method
import numpy as np
from examples import uniform
from stress.evaluate import jobs, prepare, verify
from stress.render import CONDITIONS, observations

OUT = HERE / "results"
DELTAS = OUT / "ablate_alignment_raw.csv"
SUMMARY = OUT / "ablate_alignment.csv"


def original():
    with (ROOT / "stress/results/raw.csv").open() as fp:
        records = {(int(r["writer"]), int(r["index"]), r["condition"]): float(r["proposed"])
                   for r in csv.DictReader(fp)}
    assert len(records) == 44330
    return records


def evaluate():
    single = function(method.persistence, [
        ("# Dilation by", "keep[:] = False\n            keep[iy, ix] = True\n            # Dilation by")
    ])
    init = function(method.initialize, persistence=single)
    alt = function(method.predict, initialize=init)
    start = perf_counter()
    records = original()
    cases = []
    for i, (w, j, strokes, paired) in enumerate(jobs(), 1):
        views = {c: (o, trace) for c, o, trace, _ in observations(w, j, strokes, paired)}
        for c, (obs, trace) in views.items():
            full = records.pop((w, j, c))
            # The no-shift branch and all singleton sets produce identical masks.
            # With fewer than four disappearing pixels, registration never runs.
            before, after, left, right = obs
            if np.count_nonzero(before & ~after) < 4:
                continue
            chosen, admitted, _, union_mask = inspect_ink(before, after, left)
            assert chosen in admitted
            if len(admitted) < 2:
                continue
            b, a = single(before, after, left)
            single_mask = a & ~b
            target = uniform(trace, 101)

            def error(path):
                return np.linalg.norm(uniform(path, 101) - target, axis=1).mean()

            assert abs(error(method.predict(*obs)) - full) < 1e-8
            changed = np.count_nonzero(single_mask != union_mask)
            alt_error = error(alt(*obs))
            row = dict(writer=w, index=j, condition=c, size=len(admitted),
                       changed_pixels=changed, full=full, single=alt_error)
            cases.append(row)
        if i % 5000 == 0:
            print(i, len(cases), round(perf_counter() - start, 1), flush=True)
    assert not records
    return cases


def summarize(rows):
    with (OUT / "masks_registration.csv").open() as fp:
        checks = {r["condition"]: r for r in csv.DictReader(fp)}
    records = original()
    # Independent instrumented reproduction of this variant on a balanced subset.
    ambiguous = {(int(r["writer"]), int(r["index"]), r["condition"]): r for r in rows}
    assert len(ambiguous) == len(rows)
    with RAW.open() as fp:
        for r in csv.DictReader(fp):
            key = int(r["writer"]), int(r["index"]), r["condition"]
            value = float(ambiguous[key]["single"]) if key in ambiguous else records[key]
            assert abs(value - float(r["single"])) < 1e-8
    writers = {w: k for k, w in enumerate(prepare()[12:])}
    boot = np.random.default_rng(839524).multinomial(65, [1/65]*65, size=4000) / 65.
    out = []
    for c in CONDITIONS:
        subset = [r for r in rows if r["condition"] == c]
        n = int(checks[c]["n"])
        assert len(subset) == int(checks[c]["multiple"])
        assert sum(k[2] == c for k in records) == n
        sums = np.zeros(65)
        gaps = []
        for r in subset:
            w, j = int(r["writer"]), int(r["index"])
            assert int(r["size"]) > 1
            assert abs(float(r["full"]) - records.pop((w, j, c))) < 1e-8
            gap = float(r["single"]) - float(r["full"])
            assert np.isfinite(gap)
            sums[writers[w]] += gap
            gaps.append(gap)
        change = np.array(gaps)
        lo, hi = np.quantile(boot @ (sums / (n / 65)), [.025, .975])
        out.append(dict(condition=c, n=n, multiple=len(subset),
                        masks_changed=sum(int(r["changed_pixels"]) > 0 for r in subset),
                        single_worse=int((change > 1e-8).sum()),
                        single_better=int((change < -1e-8).sum()),
                        single_gt5_if_multiple=sum(float(r["single"]) > 5 for r in subset),
                        full_gt5_if_multiple=sum(float(r["full"]) > 5 for r in subset),
                        delta_if_multiple_px=change.mean() if len(change) else "",
                        delta_all_px=change.sum()/n, ci_low_px=lo, ci_high_px=hi))
    assert sum(r["multiple"] for r in out) == len(rows)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    verify()
    if args.check:
        with DELTAS.open() as fp, SUMMARY.open() as ff:
            expected = summarize(list(csv.DictReader(fp)))
            saved = list(csv.DictReader(ff))
        assert len(expected) == len(saved)
        for row, ref in zip(expected, saved):
            for key, v in row.items():
                if isinstance(v, str):
                    assert ref[key] == v
                else:
                    assert abs(float(ref[key]) - v) < 1e-8
        print("Verified alignment deltas against registration counts and frozen errors.")
    else:
        pairs = evaluate()
        summary = summarize(pairs)
        write(DELTAS, pairs)
        write(SUMMARY, summary)


if __name__ == "__main__":
    main()
