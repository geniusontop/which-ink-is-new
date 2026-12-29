"""Print paired Adaptive comparisons from the archived errors."""
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from audit.decision import CONDITIONS, intervals

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "audit" / "results"
ARCHIVE = ROOT / "stress" / "results"


def read(path):
    rows = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("collection", "screened") != "screened":
                continue
            key = int(row["writer"]), int(row["index"]), row["condition"]
            assert key not in rows and key[2] in CONDITIONS, (path, key)
            rows[key] = row
    return rows


def samples(screened):
    """Check all paired IDs, the shared base scores and the SLDvec draws."""
    source = read(ARCHIVE / ("additional.csv" if screened else "raw.csv"))
    predictions = read(DATA / ("adaptive_transfer_raw.csv" if screened
                               else "adaptive_familiar_raw.csv"))
    static = read((DATA if screened else ARCHIVE) / "sld.csv")
    assert predictions.keys() == source.keys()
    digest = sha256((ROOT / "camera_fit.py").read_bytes()).hexdigest()
    for key, row in predictions.items():
        assert row["predictor_sha256"] == digest
        assert float(row["base" if screened else "proposed"]) == float(source[key]["proposed"])
        if not screened:
            for name in ("niels", "cloud_order"):
                assert float(row[name]) == float(source[key][name])
    ids = {c: sorted((w, j) for w, j, view in source if view == c) for c in CONDITIONS}
    writers = sorted({w for w, _ in ids["standard"]})
    assert len(writers) == (21 if screened else 65)
    assert all(ids[c] == ids["clean"] for c in CONDITIONS[1:])
    if screened:
        assert len(ids["standard"]) == 1253 and ids["standard"] == ids["clean"]
        assert len({(w, j // 5) for w, j in ids["clean"]}) == 1253
    else:
        assert ids["standard"] == [(w, j) for w in writers for j in range(310)]
        assert ids["clean"] == [(w, 5*k + j) for w in writers
                                for k, j in enumerate(np.random.default_rng([779262, w]).integers(5, size=62))]
    picks = []
    for w in writers:
        eligible = [j for owner, j in ids["clean"] if owner == w]
        j = int(np.random.default_rng([987123, w]).choice(eligible))
        picks.append((w, j))
        seed = np.random.SeedSequence([987124, w, j]).generate_state(1)[0]
        for c in CONDITIONS:
            assert int(static[w, j, c]["seed"]) == seed
    assert set(static) == {(w, j, c) for w, j in picks for c in CONDITIONS}
    for c in CONDITIONS:
        full = [(w, j, c) for w, j in ids[c]]
        subset = [(w, j, c) for w, j in picks]
        yield c, full, subset, source, predictions, static


def pair(keys, records, name, predictions):
    values = np.array([(float(records[k][name]), float(predictions[k]["adaptive"])) for k in keys])
    assert np.isfinite(values).all() and values.min() >= 0
    return values


def line(*cells):
    return " | ".join(map(str, cells)) + "\n"


def adapter(c, keys, records, name, predictions):
    values = pair(keys, records, name, predictions)
    status = np.array([records[k][name+"_status"] for k in keys])
    assert set(status) <= {"ok", "disconnected" if name == "niels" else "IndexError"}
    ok = status == "ok"
    assert ok.any()
    cells = [c.capitalize(), len(keys), int((~ok).sum())]
    for part in (values, values[ok]):
        cells.extend(f"{x:.3f}" for x in part.mean(axis=0))
        cells.append(int((part[:, 0] > part[:, 1]).sum()))
    return line(*cells)


def decision(c, keys, records, predictions):
    e = pair(keys, records, "cloud_order", predictions)
    writers, owners = np.unique([w for w, _, _ in keys], return_inverse=True)
    bounds = intervals(e, owners, len(writers))
    metrics = np.array([e.mean(axis=0), np.median(e, axis=0), np.quantile(e, .9, axis=0)])
    accuracy = np.all(metrics[:, 1] < metrics[:, 0]) and np.all(bounds[0] > 0)
    gains = [f"[{lo:.3f},{hi:.3f}]" for lo, hi in bounds.T]
    stats = line(c.capitalize(), *(f"{x:.3f}" for x in metrics.flat), *gains)
    one, five = [(e > t).sum(axis=0) for t in (1, 5)]
    tails = one[1] < one[0] and five[1] <= five[0]
    totals = np.bincount(owners, weights=e[:, 0] - e[:, 1])
    wins, losses = int((totals > 0).sum()), int((totals < 0).sum())
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.
    return stats, [c.capitalize(), *one, *five, wins, losses], p, accuracy, tails


def render():
    out = dict.fromkeys(("niels", "sld", "metrics", "counts"), "")
    for screened in (False, True):
        group = "Screened writers (21)" if screened else "Familiar writers (65)"
        for name in out:
            out[name] += group + "\n"
        rows = []
        for c, full, subset, source, predictions, static in samples(screened):
            out["niels"] += adapter(c, full, source, "niels", predictions)
            out["sld"] += adapter(c, subset, static, "sld", predictions)
            rows.append(decision(c, full, source, predictions))
        # Holm adjustment within each seven-condition group. No p-value gate.
        adjusted = [0.] * len(rows)
        running = 0.
        for i, k in enumerate(sorted(range(len(rows)), key=lambda k: rows[k][2])):
            running = min(1., max(running, (len(rows)-i) * rows[k][2]))
            adjusted[k] = running
        for (stats, cells, _, accuracy, tails), p in zip(rows, adjusted, strict=True):
            value = f"{p:.6g}"
            out["metrics"] += stats
            out["counts"] += line(*cells, value, "Yes" if accuracy else "No", "Yes" if tails else "No")
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled for score verification.")
    for name, text in render().items():
        print(name.upper(), text, sep="\n")
