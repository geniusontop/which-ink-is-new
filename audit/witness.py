"""Construct two exact explanations of a clean pair without the recorded gap.

Only the generator reads recordings. Search is conditional on the supplied early
mask and tracks, and on the constant-width digital ink model. Hidden lengths,
directions, width, identities and writer dynamics are unavailable to search.
"""
import csv
import io
import sys
from pathlib import Path

import numpy as np

from audit.scale import fixed
from examples import draw, example, length, uniform
from method import predict
from stress.evaluate import verify
from stress.external import extra_jobs
from stress.render import OFFSET

OUT = Path(__file__).resolve().parent / 'results'


def raster(before, path, d):
    return before | (draw([path], 3, d) >= 128)


def search(before, after, left, right):
    """Greedy finite search. Return a verified pair or abstain."""
    curve = predict(before, after, left, right)
    def mismatch(path, d):
        return int(np.count_nonzero(raster(before, path, d) ^ after))
    initial, width = min((mismatch(curve, d), d) for d in (6, 8, 10))
    # Restrict compute, not validity. Only exact re-renderings can be witnesses.
    if initial > 20 or not np.any(after & ~before):
        return None
    cost = initial
    for order in (range(1,len(curve)-1), range(len(curve)-2,0,-1)):
        for i in order:
            if not cost:
                break
            keep = curve[i].copy()
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)):
                curve[i] = keep + np.array([dx,dy])/3
                value = mismatch(curve, width)
                if value < cost:
                    cost,keep = value,curve[i].copy()
                    break
            curve[i] = keep
    if cost or len(curve)<6:
        return None
    assert np.allclose(curve[[0,-1]], [left[-1],right[0]],atol=1e-8,rtol=0)
    # Choose an interior interval [a,c] no longer than 1/4 of this fit.
    # At b, visit a and c out-and-back, once in each possible order.
    dist = np.r_[0.,np.linalg.norm(np.diff(curve,axis=0),axis=1).cumsum()]
    choices = []
    for a in range(1,len(curve)-3):
        c = min(len(curve)-2, np.searchsorted(dist,dist[a]+dist[-1]/4,side='right')-1)
        if c > a+1:
            b = min(range(a+1,c),key=lambda j: abs(2*dist[j]-dist[a]-dist[c]))
            choices.append((dist[c]-dist[a],a,b,c))
    for _,a,b,c in sorted(choices, reverse=True):
        back = np.r_[np.arange(b-1,a-1,-1),np.arange(a+1,b+1)]
        onward = np.r_[np.arange(b+1,c+1),np.arange(c-1,b-1,-1)]
        def walk(first,second):
            return np.vstack((curve[:b+1],curve[first],curve[second],curve[b+1:]))
        x,y = walk(back,onward),walk(onward,back)
        if mismatch(x,width) or mismatch(y,width):
            continue
        assert np.array_equal(x[[0,-1]], y[[0,-1]])
        assert abs(length(x)-length(y)) < 1e-8 and length(x) <= 1.5*length(curve)+1e-8
        bound = np.linalg.norm(uniform(x,101)-uniform(y,101),axis=1).mean()/2
        if bound>1e-8:
            return width,initial,a,b,c,bound,length(curve),length(x)
    return None


def run():
    verify()
    found = []
    count = 0
    for w,j,strokes,_ in extra_jobs():
        clean = example((w+OFFSET,j,[s[:,:2].copy() for s in strokes]))[0]
        for view,obs in [('normalized',clean),('fixed',fixed(w,j,strokes)[0])]:
            r=search(*obs)
            if r is not None:
                found.append((view,w,j,*r))
        count+=1
    assert count==1253
    buf=io.StringIO()
    out=csv.writer(buf,lineterminator='\n')
    out.writerow('view writer index width initial_mismatch a b c bound_px fit_length pair_length'.split())
    out.writerows(found)
    dest=OUT/'witness.csv'
    if '--check' in sys.argv:
        assert dest.read_text()==buf.getvalue()
    else:
        dest.write_text(buf.getvalue())
    for view in ['normalized','fixed']:
        b=[row[-3] for row in found if row[0]==view]
        print(view,len(b),count,np.median(b) if b else None,max(b,default=None),flush=True)


if __name__=='__main__':
    run()
