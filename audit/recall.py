"""Per-view conditional recall bounds for clean and shift-only observations."""
import csv
import sys
import numpy as np

from audit.certificates import core, OUT
from audit.masks import inspect_ink, SHIFTS
from audit.ranking import save
from stress.evaluate import jobs, verify
from stress.render import observations, translate


def collect():
    for w,j,strokes,paired in jobs():
        if not paired:
            continue
        for c,obs,_,_ in observations(w,j,strokes,paired):
            if c not in ('clean','shift'):
                continue
            if c=='clean':
                clean=obs[0]
                shift=(0,0)
            else:
                x,y=SHIFTS[np.random.default_rng([761030,w,j]).integers(4)]
                assert np.array_equal(obs[0], translate(clean,x,y))
                shift=(-x,-y)
            _,admitted,_,accepted=inspect_ink(*obs[:3])
            if shift not in admitted:
                continue
            # Only pixels with earlier preimages for every candidate are scored.
            field=np.ones_like(clean)
            for delta in admitted:
                field &= translate(np.ones_like(clean),*delta)
            truth=obs[1]&~clean&field
            lo,n,hi=core(obs)
            assert not (accepted&~truth).any()
            assert 0<=lo<=n<=truth.sum()<=hi and truth.any()
            yield dict(condition=c,writer=w,index=j,shifts=len(admitted),core=lo,
                       n=n,max_add=hi,truth=int(truth.sum()))


def summarize(rows):
    for c,multi,count in [('clean',False,4030),('shift',False,3982),('shift',True,None)]:
        group=[r for r in rows if r['condition']==c and (not multi or int(r['shifts'])>1)]
        assert len(group)==len({(r['writer'],r['index']) for r in group})
        assert count is None or len(group)==count
        low,n,high,g=np.array([[int(r[k]) for k in ('core','n','max_add','truth')]
                               for r in group]).T
        assert (low<=n).all() and (n<=g).all() and (g<=high).all() and min(g)>0
        for name,values in [('core',low/high),('retained',n/high),('recall',n/g)]:
            yield dict(view=c,multiple_only=int(multi),observations=len(group),measure=name,
                       minimum=min(values),p05=np.quantile(values,.05),median=np.median(values),
                       p95=np.quantile(values,.95),maximum=max(values),under_half=sum(values<.5))


if __name__=='__main__':
    verify()
    check='--check' in sys.argv
    if not check:
        save('recall_raw',list(collect()),False)
    with (OUT/'recall_raw.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==8012
    save('recall',list(summarize(rows)),check)
