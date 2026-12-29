"""Check source fingerprints, stored results and synthetic prediction without downloads."""
import csv
from pathlib import Path

import numpy as np

from audit.budget import groups
from examples import uniform
from method import predict
from stress.evaluate import RESULTS, verify
from test_recover import fixture


def verify_raw():
    """Compute condition and method metrics independently of stress.stats."""
    cases = {}
    with (RESULTS / "raw.csv").open() as fp:
        for r in csv.DictReader(fp):
            key = int(r["writer"]), int(r["index"])
            scores = cases.setdefault(r["condition"], {})
            assert key not in scores
            scores[key] = tuple(float(r[m]) for m in ("points", "proposed"))
    assert len(cases) == 7 and len(cases["standard"]) == 20150
    assert len(cases["clean"]) == 4030 and cases["clean"].keys() <= cases["standard"].keys()
    assert all(scores.keys() == cases["clean"].keys() for c, scores in cases.items() if c != "standard")
    with (RESULTS / "summary.csv").open() as fp:
        saved = {(r["condition"], r["method"]): r for r in csv.DictReader(fp)}
    for c, records in cases.items():
        assert len(set(k[0] for k in records)) == 65
        for method, errors in zip(("points", "proposed"), np.array(list(records.values())).T):
            r = saved[c, method]
            assert int(r["n"]) == len(errors) and np.isfinite(errors).all() and errors.min() >= 0
            np.testing.assert_allclose(
                [np.mean(errors), np.median(errors), np.quantile(errors, .9)],
                [float(r[k]) for k in ("mean_px", "median_px", "p90_px")], atol=1e-8, rtol=0)
            assert sum(errors > 1) == int(r["n_gt1"]) and sum(errors > 5) == int(r["n_gt5"])
    print("Verified 44,330 scored views and both main error distributions in all seven conditions.")


def verify_refinement():
    """Join independent saved point and footprint scores to the second-fit rows."""
    data = groups(replay=False)
    path = Path(__file__).resolve().parent / "results/budget.csv"
    with path.open() as fp:
        for r in csv.DictReader(fp):
            values = np.array(data.pop((r["study"], r["condition"])))
            assert len(values) == int(r["n"])
            assert len(np.unique(values[:, 0])) == int(r["writers"])
            means = values[:, 2:5].mean(axis=0)
            assert np.isfinite(means).all()
            np.testing.assert_allclose(means, [float(r[k]) for k in ("points","second","proposed")],
                                       atol=1e-8, rtol=0)
            assert abs(means[1] - means[2] - float(r["gain"])) < 1e-8
            if r["condition"] == "standard":
                print("%-11s  n=%4d  points=%.4f  second=%.4f  footprint=%.4f px" %
                      (r["study"], len(values), *means))
    assert not data


if __name__ == "__main__":
    verify()
    obs, target = fixture()
    pred = predict(*obs)
    error = np.linalg.norm(uniform(pred, 101) - uniform(target, 101), axis=1).mean()
    assert error < 2.0
    print("Synthetic path error %.4f px" % error)
    verify_raw()
    verify_refinement()
