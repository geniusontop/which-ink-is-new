"""Compare whole-stroke normalization with a fixed tablet-to-image map on the same hidden intervals."""
import csv
import io
import sys
from pathlib import Path

import numpy as np

from examples import draw, example, interp, length, uniform
from method import predict
from stress.external import extra_jobs
from stress.evaluate import verify, RESULTS
from stress.render import OFFSET

OUT = Path(__file__).parent / "results"


def fixed(w, j, strokes):
    raw = [x[:,:2] for x in strokes]
    rng = np.random.default_rng([801724,w+OFFSET,j])
    theta = rng.uniform(-.23,.23)
    c,s = np.cos(theta),np.sin(theta)
    rot = np.array([[c,-s],[s,c]])
    # One calibration for all observations. Both snapshots use this same frame.
    paths = [(q - .5) @ rot * 96 + 63.5 for q in raw]
    i = int(np.argmax([length(p) for p in raw]))
    p = paths[i]
    # Retain the original evaluation gap and six sample times for pairing.
    # The ratio is used for the split and scoring, never to transform the masks.
    ratio = np.ptp(p,axis=0).max()/99
    total = length(p)
    gap = rng.uniform(.35,.7)*total
    left = rng.uniform(8*ratio,total-gap-8*ratio)
    right = left+gap
    x = interp(p,left+ratio*np.array([-6.,-3.,0.]))
    y = interp(p,right+ratio*np.array([0.,3.,6.]))
    d = np.r_[0.,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
    target = np.vstack([x[-1],p[(d>left)&(d<right)],y[0]])
    prefix = np.vstack([p[d<left],x[-1]])
    width = int(rng.choice([6,8,10]))
    before = draw(paths[:i]+[prefix],3,width)>=128
    after = before | (draw([target],3,width)>=128)
    obs = before,after,np.round(x*4)/4,np.round(y*4)/4
    canonical = example((w+OFFSET,j,raw))[1]
    assert np.allclose((target-target[0])/ratio,canonical-canonical[0],atol=1e-8,rtol=0)
    return obs,target,ratio


def analyze(rows):
    assert len(rows)==1253
    w,j,base,px,scaled,outside = np.array(rows).T
    ids,owners = np.unique(w,return_inverse=True)
    assert len(ids)==21 and len(set(zip(w,j)))==1253
    rng = np.random.default_rng(627921)
    sample = rng.integers(0,len(ids),size=(4000,len(ids)))
    delta = np.bincount(owners,weights=scaled-base)[sample].sum(1)/np.bincount(owners)[sample].sum(1)
    return dict(n=len(rows),outside=int(outside.sum()),original_mean=base.mean(),
                fixed_raw_px=px.mean(),fixed_common_px=scaled.mean(),original_gt5=(base>5).sum(),
                fixed_gt5=(scaled>5).sum(),delta=(scaled-base).mean(),
                lo=np.quantile(delta,.025),hi=np.quantile(delta,.975))


def run():
    verify()
    with (RESULTS/'additional.csv').open() as f:
        refs = {(int(r['writer']),int(r['index'])):float(r['proposed'])
                for r in csv.DictReader(f) if r['condition']=='clean'}
    rows = []
    for w,j,strokes,_ in extra_jobs():
        obs,target,ratio=fixed(w,j,strokes)
        loss=np.linalg.norm(uniform(predict(*obs),101)-uniform(target,101),axis=1).mean()
        rows.append((w,j,refs.pop((w,j)),loss,loss/ratio,int(target.min()<0 or target.max()>127)))
    assert not refs
    data = analyze(rows)
    print(data)
    f=io.StringIO()
    wr=csv.DictWriter(f,fieldnames=list(data),lineterminator='\n')
    wr.writeheader()
    wr.writerow(data)
    out=OUT/'scale.csv'
    if '--check' in sys.argv:
        assert f.getvalue()==out.read_text()
    else:
        out.write_text(f.getvalue())


if __name__=='__main__':
    run()
