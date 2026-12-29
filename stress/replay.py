"""Replay the prediction and controls separately from statistical verification."""

import csv
import sys
import numpy as np
from stress.evaluate import jobs, observations, score, RESULTS, CONDITIONS, verify


def replay():
    verify()
    with (RESULTS / "raw.csv").open() as f:
        rows = {(int(r["writer"]), int(r["index"]), r["condition"]): r for r in csv.DictReader(f)}
    ids = set()
    rng = np.random.default_rng(902019)
    for condition in CONDITIONS:
        keys = [k for k in rows if k[2] == condition]
        ids.add(max(keys, key=lambda k: float(rows[k]["proposed"])))
        ids.update(keys[i] for i in rng.choice(len(keys), 6, replace=False))
    count = len(ids)
    assert len(rows) == 44330
    for w, j, strokes, selected in jobs():
        if not any((w, j, c) in ids for c in CONDITIONS):
            continue
        samples = list(observations(w, j, strokes, selected))
        assert [c for c, *_ in samples] == list(CONDITIONS if selected else ("standard",))
        for c, obs, truth, metadata in samples:
            np.testing.assert_array_equal(truth, samples[0][2])
            k = w, j, c
            if k not in ids:
                continue
            row = score(w, j, c, obs, truth, metadata)
            for name, v in row.items():
                if name.endswith("_ms"):
                    continue
                if name in ("proposed", "points", "cloud_order", "niels"):
                    np.testing.assert_allclose(v, float(rows[k][name]), rtol=0, atol=1e-7)
                else:
                    assert str(v) == rows[k][name], (k, name, v, rows[k][name])
            ids.remove(k)
    assert not ids
    for (w, j, c), r in rows.items():
        if c == "clean":
            standard = rows[w, j, "standard"]
            expected = rows[w, j, "noise"] if int(standard["noisy"]) else r
            for m in ("proposed", "points", "cloud_order", "niels"):
                assert abs(float(expected[m]) - float(standard[m])) < 1e-7
    print(
        "Replayed",
        count,
        "predictions and controls including each worst case. Matched observations verified.",
    )


def sld_replay():
    from stress.sld_transfer import sample, read_rows, pending, keys, predict
    from comparison.evaluate import init_sld

    picks = sample()
    scores = read_rows(RESULTS / "sld.csv", keys(picks))
    selected = {next(k for k in scores if k[2] == c) for c in CONDITIONS}
    selected.add(next(k for k, r in scores.items() if int(r["sld_calls"])))
    selected.update(k for k, r in scores.items() if r["sld_status"] != "ok")
    init_sld()
    for item in pending(picks, set(scores) - selected):
        k = item[:3]
        r = predict(item)
        for field in ("sld", "sld_length"):
            np.testing.assert_allclose(r[field], float(scores[k][field]), rtol=0, atol=1e-7)
        assert r["sld_status"] == scores[k]["sld_status"]
        assert r["sld_calls"] == int(scores[k]["sld_calls"])
        selected.remove(k)
        print("SLD replay", k, r["sld_status"], flush=True)
    assert not selected


if __name__ == "__main__":
    if "--sld" in sys.argv:
        sld_replay()
    else:
        replay()
