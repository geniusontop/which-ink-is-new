"""All 3,498 original UNIPEN Pendigits writer-independent test records.

Alpaydin and Alimoglu, UCI, doi:10.24432/C5MG6K, CC BY 4.0.
Use the original variable-length test sequences, retaining each PEN_DOWN
section. The second and third numbers in .COMMENT are the writer ID and
within-writer record ID. Each ID runs from 1. Writers 2 and 14 each have
249 records. The other 12 have 250. No records were removed.

Run python3 -m audit.pendigits to score all six views after make build.
GNU gzip is needed to decompress the original .Z member on regeneration.
--check validates the scores and recomputes the summary offline.
Static review cutoffs are transferred from the development-only cutoffs.csv.
"""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import re
import subprocess
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.stats import rankdata

from audit.ranking import total_curvature
from audit.transfer_check import all_views, read, thresholds
from audit.traversal import predict as graph_paths
from examples import DATA, length, uniform
from method import cloud_data, fast_fit, initialize, orders
from recover import constraints
from stress.evaluate import verify

OUT = Path(__file__).resolve().parent / "results"
URL = "https://archive.ics.uci.edu/static/public/81/pen+based+recognition+of+handwritten+digits.zip"
DIGEST = "1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64"
VIEWS = ("standard", "clean", "noise", "shift", "occlusion", "mixed")
KEYS = ("points", "second", "proposed", "global_fit", "local_fit")
PAIRS = {(w, j) for w in range(1, 15) for j in range(1, 251)} - {(2, 250), (14, 250)}


def digits():
    archive = DATA / "digits.zip"
    if not archive.exists():
        with urlopen(URL, timeout=120) as response:
            data = response.read()
        assert hashlib.sha256(data).hexdigest() == DIGEST
        DATA.mkdir(exist_ok=True)
        archive.write_bytes(data)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == DIGEST
    with ZipFile(archive) as z:
        packed = z.read("pendigits-orig.tes.Z")
    raw = subprocess.run(["gzip", "-dc"], input=packed, stdout=subprocess.PIPE,
                         check=True).stdout.decode("ascii")
    remaining = PAIRS.copy()
    blocks = raw.split(".SEGMENT DIGIT")[1:]
    assert len(blocks) == 3498
    for block in blocks:
        head, comment, body = block.split("\n", 2)
        tag, digit, writer, record = comment.split()
        assert tag == ".COMMENT" and head.strip().endswith('"'+digit+'"') and re.fullmatch(r"[0-9]", digit)
        w, j = int(writer), int(record)
        remaining.remove((w, j))
        strokes = [np.fromstring(chunk, sep=" ").reshape(-1, 2)
                   for chunk in re.findall(r"\.PEN_DOWN\s+(.*?)\.PEN_UP", body, re.S)]
        assert len(strokes) == body.count(".PEN_DOWN") == body.count(".PEN_UP")
        assert all(len(p) and np.isfinite(p).all() for p in strokes) and max(map(length, strokes)) > 0
        yield w, j, int(digit), strokes
    assert not remaining


def score(obs, target):
    # Same three fit branches as audit.budget.evaluate. Keep the returned
    # path to measure the review scores, with no additional inference pass.
    _, _, left, right = obs
    b, a, seed, _ = initialize(*obs)
    cloud = cloud_data(b, a)
    point = orders(seed, left, right, cloud, fast_fit, True)
    second = fast_fit(point, left, right, cloud, False)[0]
    foot = fast_fit(point, left, right, constraints(b, a))[0]
    graph, status = graph_paths(*obs)
    ref = uniform(target, 101)
    scores = {}
    for k, p in zip(KEYS, (point, second, foot, graph[2], graph[5])):
        assert np.isfinite(p).all() and np.array_equal(p[[0, -1]], [left[-1], right[0]])
        scores[k] = np.linalg.norm(uniform(p, 101) - ref, axis=1).mean()
    return dict(**scores, global_status=status[0], local_status=status[-1],
                curvature=total_curvature(foot), length=length(foot), ref_turn=total_curvature(ref))


def compute():
    start = perf_counter()
    for i, (w, j, digit, strokes) in enumerate(digits(), 1):
        cache = {}
        for c, obs, target in all_views(w+10000, j, strokes):
            # Standard repeats either the clean or noisy observation exactly.
            key = tuple(x.tobytes() for x in obs)
            if key not in cache:
                cache[key] = score(obs, target)
            yield dict(writer=w, index=j, digit=digit, condition=c, **cache[key])
        if not i % 250:
            print(i, "of 3498 in", round(perf_counter()-start, 1), "s", flush=True)


def generate():
    with (OUT / "pendigits_raw.csv").open("w", newline="") as fp:
        for i, row in enumerate(compute()):
            if not i:
                out = csv.DictWriter(fp, fieldnames=row, lineterminator="\n")
                out.writeheader()
            out.writerow(row)


def review(row, subset, y, owner, weights, cuts):
    """Transferred thresholds with count, episode and writer-bootstrap outcomes."""
    def distribute(values):
        return np.bincount(owner, weights=values, minlength=14)

    def interval(name, numerator, denominator):
        ok = denominator > 0
        row[name+"_draws"] = int(ok.sum())
        if ok.any():
            row[name+"_lo"], row[name+"_hi"] = np.quantile(
                numerator[ok] / denominator[ok], [.025, .975])

    ref = np.array([float(r["ref_turn"]) for r in subset])
    positives = weights @ distribute(y)
    negatives = weights @ distribute(~y)
    for score_name, cut in cuts.items():
        scores = np.array([float(r[score_name]) for r in subset])
        flag = scores >= cut
        hit = flag & y
        kept = ~flag
        tp = weights @ distribute(hit)
        flagged = weights @ distribute(flag)
        key = score_name + "_"
        row[key+"threshold"] = cut
        for suffix, values in (("flagged", flag), ("caught", hit),
                               ("remaining", y & kept), ("kept", kept)):
            row[key+suffix] = int(values.sum())
        row[key+"recall"] = hit.sum()/y.sum() if y.any() else ""
        row[key+"precision"] = hit.sum()/flag.sum() if flag.any() else ""
        interval(key+"recall", tp, positives)
        interval(key+"precision", tp, flagged)
        # Each writer pair contributes a fixed number of concordant pairs.
        # Reweight the matrix in every draw, retaining ties at half credit.
        pairs = np.zeros((14,14))
        for j in range(14):
            neg = np.sort(scores[~y & (owner == j)])
            wins = (np.searchsorted(neg, scores[y], side="left") +
                    np.searchsorted(neg, scores[y], side="right")) / 2
            pairs[:,j] = np.bincount(owner[y], weights=wins, minlength=14)
        denom = int(y.sum()) * int((~y).sum())
        if denom:
            auc = pairs.sum()/denom
            pos = int(y.sum())
            assert np.isclose(auc, (rankdata(scores)[y].sum()-pos*(pos+1)/2)/denom)
            row[key+"auroc"] = auc
            interval(key+"auroc", ((weights @ pairs)*weights).sum(axis=1), positives*negatives)
        # Offline diagnostic only. Ground truth is never an input to a flag.
        for suffix, use in (("false_positive", flag & ~y), ("true_negative", kept & ~y)):
            row[key+"ref_turn_"+suffix] = np.median(ref[use]) if use.any() else ""


def summary(rows):
    assert len(rows) == 3498*len(VIEWS)
    cuts = thresholds(read("cutoffs"))
    rng = np.random.default_rng(531927)
    weights = rng.multinomial(14, np.ones(14)/14, size=4000)
    ordered = sorted(PAIRS)
    owner = np.array([w-1 for w, _ in ordered])
    total = weights @ np.bincount(owner)
    labels = None
    signatures = {}
    for c in VIEWS:
        subset = sorted((r for r in rows if r["condition"] == c),
                        key=lambda r: (int(r["writer"]), int(r["index"])))
        assert [(int(r["writer"]), int(r["index"])) for r in subset] == ordered
        assert all(r["global_status"] in {"ok", "limit", "empty"} and
                   r["local_status"] in {"ok", "limit", "empty", "no_theory"} for r in subset)
        current = [(int(r["digit"]), float(r["ref_turn"])) for r in subset]
        assert labels is None or current == labels
        # Compare with the writer-independent histogram in pendigits-orig.names.
        assert np.bincount([d for d, _ in current]).tolist() == [
            363, 364, 364, 336, 364, 335, 336, 364, 336, 336]
        labels = current
        errors = np.array([[float(r[k]) for k in KEYS] for r in subset])
        assert np.isfinite(errors).all() and np.min(errors) >= 0
        for col in ("curvature", "length", "ref_turn"):
            assert all(0 <= float(r[col]) < np.inf for r in subset)
        if c in ("clean", "noise", "standard"):
            signatures[c] = errors
        row = dict(condition=c, n=len(subset), writers=14,
                   global_fb=sum(r["global_status"] != "ok" for r in subset),
                   local_fb=sum(r["local_status"] != "ok" for r in subset))
        for i, key in enumerate(KEYS):
            row[key] = errors[:,i].mean()
            row[key+"_severe"] = int((errors[:,i] > 5).sum())
            if key == "proposed":
                continue
            for label, x in (("gain", errors), ("risk_pp", 100*(errors > 5))):
                diff = x[:,i]-x[:,2]
                # Two writers have 249 test instances, the others have 250.
                # Each writer is sampled intact. Pool observations in each draw.
                values = (weights @ np.bincount(owner, weights=diff)) / total
                name = key+"_"+label
                row[name] = diff.mean()
                row[name+"_lo"], row[name+"_hi"] = np.quantile(values, [.025,.975])
        if c in ("clean", "mixed"):
            review(row, subset, errors[:,2] > 5, owner, weights, cuts)
        yield row
    assert np.all(np.all(signatures["standard"] == signatures["clean"], axis=1) |
                  np.all(signatures["standard"] == signatures["noise"], axis=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    verify()
    if not (args.check or args.summarize):
        generate()
    table = list(summary(read("pendigits_raw")))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in table for k in row)),
                            lineterminator="\n")
    writer.writeheader()
    for row in table:
        writer.writerow({key: format(v, ".10g") if isinstance(v, (float, np.floating)) else v
                         for key, v in row.items()})
    output = OUT / "pendigits.csv"
    if args.check:
        assert output.read_text() == stream.getvalue()
    else:
        output.write_text(stream.getvalue())
    print("Pendigits validated", sum(r["n"] for r in table), "paired views from 14 writers.")


if __name__ == "__main__":
    main()
