"""Verify all paired IDs, recompute the new score tables from the scored records."""
import csv
import io
import sys
import numpy as np

from audit.geometry import OUT, select
from stress.data import prepare
from stress.stats import bootstrap
from stress.evaluate import CONDITIONS, RESULTS, verify

CHECK = "--check" in sys.argv
GEOMETRY = ("native64", "resized64", "native256", "resized256", "shift4",
            "shift6", "rotate2", "rotate5", "tracks", "trapezoid")
HERE = OUT.parent


def save(path, text):
    if CHECK:
        assert path.read_text() == text, path
    else:
        path.write_text(text)


def read(path):
    rows = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            key = (int(r["writer"]), int(r["index"]), r["condition"])
            assert key not in rows
            rows[key] = r
    return rows


def analyze(study, rows, name, methods, do_ci):
    keys = sorted(k for k in rows if k[-1] == name)
    data = [rows[k] for k in keys]
    writers, idx = np.unique([k[0] for k in keys], return_inverse=True)
    x = np.array([[float(r[m]) for m in methods] for r in data])
    assert np.isfinite(x).all() and x.min() >= 0
    if do_ci:
        means, tails = bootstrap(x[:, :2], idx, len(writers))
    results = []
    for i,method in enumerate(methods):
        y = x[:,i]
        time_key = "reference_ms" if method == "cloud_order" else method + "_ms"
        status = method + "_status"
        times = [float(r[time_key]) for r in data if time_key in r]
        assert not times or (len(times) == len(data) and min(times)>0)
        low, high, p, q = ("",)*4
        if i == 1 and do_ci:
            low, high = np.quantile(means[:,1]-means[:,0],[.025,.975])
            p,q = np.quantile(tails[:,1]-tails[:,0],[.025,.975])
        results.append(dict(study=study, condition=name, method=method, writers=len(writers),
            n=len(y), mean=y.mean(), median=np.median(y), p90=np.quantile(y,.9),
            gt1=sum(y>1), gt5=sum(y>5), ms=np.median(times) if times else "",
            fallbacks=sum(r.get(status,"ok")!="ok" for r in data), ci_low=low,
            ci_high=high, p90_low=p, p90_high=q))
    return results


def collect():
    verify()
    raw = read(RESULTS/"raw.csv")
    extra = read(RESULTS/"additional.csv")
    results = []
    for study, original in (("main",raw),("additional",extra)):
        rows = read(OUT / (study+".csv"))
        keys = (set(extra) if study == "additional" else
                {(w,j,c) for w in prepare()[12:] for j in select(w) for c in CONDITIONS + GEOMETRY})
        conds = CONDITIONS if study == "additional" else CONDITIONS + GEOMETRY
        for k,r in rows.items():
            if k[2] in CONDITIONS:
                assert all(abs(float(r[m])-float(original[k][m])) < 1e-7 for m in ("points","proposed"))
        assert rows.keys() == keys
        for c in conds:
            results.extend(analyze(study, rows, c, ["proposed", "points"], True))
    for c in CONDITIONS:
        results.extend(analyze("screened_original",extra,c,["proposed","cloud_order","niels","points"],False))
    out = io.StringIO()
    w = csv.DictWriter(out,fieldnames=results[0],lineterminator="\n")
    w.writeheader()
    w.writerows(results)
    save(OUT/"summary.csv",out.getvalue())
    return {(r["study"],r["condition"],r["method"]):r for r in results}




if __name__=="__main__":
    collect()
    print("Verified paired identities and reconstructed the summary for both DigiLeTs cohorts.")
