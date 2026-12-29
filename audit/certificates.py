"""One-sided support bounds and simultaneous reversals on the frozen DigiLeTs gaps."""
import csv
import io
import sys
from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np
from examples import interp, uniform
from stress.evaluate import jobs, observations, verify, CONDITIONS
from audit.bound import crossings
from audit.masks import inspect_ink
from stress.render import translate

OUT = Path(__file__).resolve().parent / 'results'


def core(obs):
    before, after, left, _ = obs
    _, shifts, initial, accepted = inspect_ink(before, after, left)
    if shifts == {(0, 0)}:
        env = before
        max_add = int((after & ~before).sum())
    else:
        old = np.pad(before, 4, constant_values=True)
        env = np.zeros_like(before)
        max_add = 0
        for x,y in shifts:
            env |= old[4-y:132-y, 4-x:132-x]
            max_add = max(max_add, int((after & ~translate(before, x,y)).sum()))
    assert np.array_equal(initial,after & ~env)
    inside = after & ~cv2.dilate(env.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    assert not (inside & ~accepted).any()
    assert inside.sum() <= accepted.sum() <= max_add
    return int(inside.sum()), int(accepted.sum()), max_add


def schedule(items):
    """Maximum-weight family of pairwise interior-disjoint intervals."""
    best = [(0., [])]
    ends = []
    for a,b,gain in sorted(items, key=lambda x:x[1]):
        score, part = best[bisect_right(ends, a)]
        candidate = (score+gain, part+[(a,b)])
        best.append(max(best[-1], candidate, key=lambda x:x[0]))
        ends.append(b)
    return best[-1]


def multiple(p):
    hits = list(crossings(p))
    if not hits:
        return 0.,0.,0
    d = np.r_[0.,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
    t = np.linspace(0.,d[-1],101)
    base = uniform(p,101)
    items = []
    for i,j,x in hits:
        a,b = [d[k]+np.linalg.norm(x-p[k]) for k in (i,j)]
        mask = (t>a)&(t<b)
        gain = np.linalg.norm(interp(p, a+b-t[mask])-base[mask],axis=1).sum()/202
        if gain>1e-10:
            items.append((a,b,gain))
    total, chosen = schedule(items)
    changed = t.copy()
    for a,b in chosen:
        pick = (t>a)&(t<b)
        changed[pick] = a+b-t[pick]
    check = .5*np.linalg.norm(base-interp(p, changed),axis=1).mean()
    assert abs(check-total)<1e-8
    return max((x[-1] for x in items),default=0.),total,len(chosen)


def run():
    verify()
    assert schedule([(1,3,3),(1,5,4),(3,6,2)])[0] == 5
    with (OUT/'bound_pairs.csv').open() as f:
        single = {(int(r['writer']),int(r['index'])):float(r['bound_px'])
                  for r in csv.DictReader(f) if r['mode']=='ideal'}
    by_view = {c:[] for c in CONDITIONS}
    summary = []
    for w,j,strokes,sel in jobs():
        for c,obs,p,_ in observations(w,j,strokes,sel):
            by_view[c].append(core(obs))
            if c=='standard':
                v,t,k = multiple(p)
                assert abs(single.pop((w,j),0)-v)<1e-7 and t+1e-10>=v
                summary.append((v,t,k))
    assert not single and len(summary)==20150
    v,t,k = np.array(summary).T
    stream = io.StringIO()
    out = csv.writer(stream,lineterminator='\n')
    out.writerow(['view','n','nonempty_core','core_pixels','accepted_pixels','max_additions','pooled_core_fraction'])
    for c,values in by_view.items():
        x,y,z = np.array(values).T
        out.writerow([c,len(x),sum(x>0),x.sum(),y.sum(),z.sum(),round(x.sum()/z.sum(),6)])
    result = {'certificates':stream.getvalue()}
    stream = io.StringIO()
    out = csv.writer(stream,lineterminator='\n')
    out.writerow(['n','multi','strict_improvements','gt1','gt5','mean','max','max_change'])
    out.writerow([len(v),sum(k>1),sum(t>v+1e-8),sum(t>1),sum(t>5),t.mean(),t.max(),(t-v).max()])
    result['disjoint'] = stream.getvalue()
    for name,content in result.items():
        print(content,end='')
        path = OUT/(name+'.csv')
        if '--check' in sys.argv:
            assert content==path.read_text()
        else:
            path.write_text(content)


if __name__ == '__main__':
    run()
