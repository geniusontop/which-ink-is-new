"""Descriptive paired SLDvec comparison, one recording per writer.

No inference packages or model weights needed. Bootstrap all 65 writers with
replacement, retaining an identical set of draws across the seven conditions.
Positive differences favor our method. Intervals are pointwise.
"""

import argparse
import csv
import io

import numpy as np

from stress.sld_transfer import CONDITIONS, RESULTS, keys, read_rows, sample


def paired():
    expected = keys(sample())
    refs = read_rows(RESULTS / "sld.csv", expected)
    assert set(refs) == expected
    pairs = {c: {} for c in CONDITIONS}
    with (RESULTS / "raw.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            w, j, condition = int(row["writer"]), int(row["index"]), row["condition"]
            key = w, j, condition
            if key not in expected:
                continue
            ref = refs.pop(key)
            proposed = float(row["proposed"])
            assert 0 <= proposed < np.inf
            assert w not in pairs[condition]
            pairs[condition][w] = (
                proposed,
                float(ref["sld"]),
                ref["sld_status"] == "ok",
                int(ref["sld_calls"]),
            )
    assert not refs
    return pairs


def summary(cond, scores, draws):
    ours, sld, valid, calls = np.array([scores[w] for w in sorted(scores)]).T
    ok = valid.astype(bool)
    assert ok.any()
    gain = sld - ours
    mean_gain = gain[draws].mean(axis=1)
    lo, hi = np.quantile(mean_gain, [0.025, 0.975])
    p90_gain = np.quantile(sld[draws], 0.9, axis=1) - np.quantile(ours[draws], 0.9, axis=1)
    lo90, hi90 = np.quantile(p90_gain, [0.025, 0.975])
    return dict(
        condition=cond,
        writers=len(ours),
        proposed_mean_px=ours.mean(),
        sld_mean_px=sld.mean(),
        mean_gain_px=gain.mean(),
        mean_ci_low_px=lo,
        mean_ci_high_px=hi,
        proposed_median_px=np.median(ours),
        sld_median_px=np.median(sld),
        proposed_p90_px=np.quantile(ours, 0.9),
        sld_p90_px=np.quantile(sld, 0.9),
        p90_gain_px=np.quantile(sld, 0.9) - np.quantile(ours, 0.9),
        p90_ci_low_px=lo90,
        p90_ci_high_px=hi90,
        proposed_wins=int((gain > 0).sum()),
        sld_wins=int((gain < 0).sum()),
        ties=int((gain == 0).sum()),
        sld_fallbacks=int((~ok).sum()),
        valid_cases=int(ok.sum()),
        proposed_valid_mean_px=ours[ok].mean(),
        sld_valid_mean_px=sld[ok].mean(),
        classified_cases=int((calls > 0).sum()),
        classifier_calls=int(calls.sum()),
    )


def run(check):
    pairs = paired()
    draws = np.random.default_rng(20261228).integers(65, size=(4000, 65))
    rows = [summary(c, pairs[c], draws) for c in CONDITIONS]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    report = RESULTS / "sld_summary.csv"
    if check:
        assert stream.getvalue() == report.read_text(), report
    else:
        report.write_text(stream.getvalue())
    print("Condition   Proposed   SLDvec    Mean gain [95% interval]     Wins   Fallbacks")
    for row in rows:
        print(
            "{condition:<11} {proposed_mean_px:8.3f} {sld_mean_px:8.3f} {mean_gain_px:8.3f} "
            "[{mean_ci_low_px:7.3f}, {mean_ci_high_px:7.3f}] "
            "{proposed_wins:3d}/{writers} {sld_fallbacks:6d}".format(**row)
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify saved table without writing")
    run(parser.parse_args().check)
