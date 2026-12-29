"""Reconstruct large errors from source records, independently measuring the paths."""
import csv
from math import dist, fsum
from itertools import accumulate
from collections import Counter
import numpy as np
from stress.evaluate import jobs, verify, RESULTS
from stress.external import extra_jobs
from stress.render import observations
from audit.geometry import matched
from method import predict


def samples(p):
    # Walk the segments in order with a scalar cursor, skipping zero-length segments.
    d = list(accumulate((dist(a,b) for a,b in zip(p,p[1:])), initial=0.0))
    pos = 0
    for j in range(101):
        t = d[-1] * j / 100
        while pos+1 < len(p) and d[pos+1] <= t:
            pos += 1
        if pos+1 == len(p):
            yield tuple(p[-1])
        else:
            f = (t-d[pos])/(d[pos+1]-d[pos])
            yield tuple((1-f)*a+f*b for a,b in zip(p[pos],p[pos+1]))


def audit(name, source, records):
    selected = {}
    with source.open() as f:
        for r in csv.DictReader(f):
            k = int(r["writer"]),int(r["index"])
            if max(float(r[m]) for m in ("points","proposed")) > 5:
                group = selected.setdefault(k,{})
                assert r["condition"] not in group
                group[r["condition"]] = r
    counts = Counter()
    for w,j,strokes,meta in records:
        group = selected.pop((w,j),None)
        if not group:
            continue
        data = observations(w,j,strokes,meta)
        truth = None
        for c,x,y,*_ in data:
            if truth is None:
                truth = y
            assert np.array_equal(y,truth)
            if c not in group:
                continue
            r=group.pop(c)
            assert x[0].shape==x[1].shape==(128,128)
            assert x[2].shape==x[3].shape==(3,2)
            if c in ("clean","shift","occlusion","pressure"):
                assert dist(x[2][-1],y[0])<.18 and dist(x[3][0],y[-1])<.18
            for field,f in [("proposed",predict),("points",matched)]:
                p=f(*x)
                assert np.isfinite(p).all()
                assert np.allclose(p[[0,-1]],[x[2][-1],x[3][0]],atol=1e-9,rtol=0)
                value=fsum(dist(a,b) for a,b in zip(samples(p),samples(y)))/101
                assert abs(value-float(r[field]))<1e-7,(name,w,j,c,field,value,r[field])
                counts[field]+=int(value>5)
            counts["paired"]+=1
        assert not group
    assert not selected and counts["paired"]
    print(name,dict(counts),flush=True)


if __name__=="__main__":
    verify()
    audit("main",RESULTS/"raw.csv",jobs())
    audit("screened",RESULTS/"additional.csv",extra_jobs())
