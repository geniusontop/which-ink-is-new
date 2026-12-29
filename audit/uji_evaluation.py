"""Within-alphabet transfer using all 2,480 UJI test letter and digit records."""
import csv
import sys
from pathlib import Path
import numpy as np

from audit.budget import evaluate
from audit.ranking import save
from audit.transfer_check import uji, all_views, read
from audit.traversal import predict as graph_paths
from examples import uniform
from stress.evaluate import verify

VIEWS=('standard','clean','noise','shift','occlusion','mixed')
KEYS=('points','second','proposed','global_fit','local_fit')


def compute():
    for w,j,strokes in uji():
        for c,obs,target in all_views(w,j,strokes):
            scores,_=evaluate(obs,target,j%2)
            paths,status=graph_paths(*obs)
            ref=uniform(target,101)
            for k,path in zip(KEYS[-2:],(paths[2],paths[5])):
                scores[k]=np.linalg.norm(uniform(path,101)-ref,axis=1).mean()
            yield dict(writer=w,index=j,condition=c,**scores,global_status=status[0],
                       local_status=status[-1])


def summary(rows):
    expected={(int(r['writer']),int(r['index']),r['condition']):float(r['error_px'])
              for r in read('uji_raw')}
    assert len(rows)==2480*len(VIEWS)
    ids=None
    for c in VIEWS:
        subset=sorted((r for r in rows if r['condition']==c),
                      key=lambda r:(int(r['writer']),int(r['index'])))
        pairs=[(int(r['writer']),int(r['index'])) for r in subset]
        assert len(subset)==len(set(pairs))==2480
        assert ids is None or pairs==ids
        ids=pairs
        assert len({w for w,j in ids})==20
        for (w,j),r in zip(ids,subset):
            if c in ('clean','mixed'):
                assert abs(float(r['proposed'])-expected.pop((w,j,c)))<1e-7
        errors=np.array([[float(r[k]) for k in KEYS] for r in subset])
        assert np.isfinite(errors).all() and np.min(errors)>=0
        assert all(pairs[i][0]==pairs[i//124*124][0] for i in range(len(subset)))
        writer=errors.reshape(20,124,-1)
        rng=np.random.default_rng(531927)
        weights=rng.multinomial(20,np.ones(20)/20,size=4000)/20
        row=dict(condition=c,n=len(subset),writers=20,
                 global_fb=sum(r['global_status']!='ok' for r in subset),
                 local_fb=sum(r['local_status']!='ok' for r in subset))
        for i,key in enumerate(KEYS):
            row[key]=errors[:,i].mean()
            row[key+'_severe']=int(sum(errors[:,i]>5))
            if key=='proposed':
                continue
            for label,x in [('gain',writer),('risk_pp',100*(writer>5))]:
                diff=x[:,:,i]-x[:,:,2]
                values=weights@diff.mean(axis=1)
                name=key+'_'+label
                row[name]=diff.mean()
                row[name+'_lo'],row[name+'_hi']=np.quantile(values,[.025,.975])
        yield row
    assert not expected


if __name__=='__main__':
    verify()
    check='--check' in sys.argv
    if not check:
        save('uji_compare_raw',list(compute()),False)
    save('uji_compare',list(summary(read('uji_compare_raw'))),check)
