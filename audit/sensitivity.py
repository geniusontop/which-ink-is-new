"""Paired gap and boundary-track interventions plus writer intervals for severe errors."""
import csv
import io
import sys
from pathlib import Path

import numpy as np
from examples import draw, length, uniform, interp
from method import initialize, reconstruct
from stress.evaluate import RESULTS, verify
from stress.external import extra_jobs
from stress.render import OFFSET, observations

OUT = Path(__file__).resolve().parent / 'results'


def cases(w,j,strokes):
    rng=np.random.default_rng([801724,w+OFFSET,j])
    angle=rng.uniform(-.23,.23)
    c,s=np.cos(angle),np.sin(angle)
    rotated=[p[:,:2] @ np.array([[c,-s],[s,c]]) for p in strokes]
    idx=int(np.argmax([length(p) for p in rotated]))
    x=rotated[idx]
    scale=99/np.ptp(x,axis=0).max()
    center=(x.max(axis=0)+x.min(axis=0))*.5
    x=(x-center)*scale+63.5
    prior=[(p-center)*scale+63.5 for p in rotated[:idx]]
    d=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))]
    original=rng.uniform(.35,.70)
    start_rank=rng.random()
    width=int(rng.choice([6,8,10]))
    clean,truth=next((obs,t) for name,obs,t,_ in observations(w,j,strokes,True) if name=='clean')
    for frac in (original,.35,.50,.70):
        left=8+start_rank*(d[-1]*(1-frac)-16)
        right=left+frac*d[-1]
        l=interp(x,left+np.array([-6.,-3.,0.]))
        r=interp(x,right+np.array([0.,3.,6.]))
        prefix=np.vstack([x[d<left],l[-1]])
        target=np.vstack([l[-1],x[(d>left)&(d<right)],r[0]])
        before=draw(prior+[prefix],3,width)>=128
        after=before | (draw([target],3,width)>=128)
        obs=(before,after,np.round(4*l)/4,np.round(4*r)/4)
        if frac==original:
            assert all(np.array_equal(a,b) for a,b in zip(obs,clean))
            assert np.allclose(target,truth,rtol=0,atol=1e-8)
            yield "clean",obs,target
            z=np.random.default_rng([602053,w,j]).normal(size=(2,3,2))
            for sigma in (.4,1.5):
                yield "tracks"+str(sigma),(before,after,obs[2]+sigma*z[0],obs[3]+sigma*z[1]),target
        else:
            yield 'gap'+str(round(100*frac)),obs,target


def data():
    for w,j,strokes,_ in extra_jobs():
        for name,obs,t in cases(w,j,strokes):
            b,a,seed,_=initialize(*obs)
            pred,pts,_=reconstruct(seed,b,a,*obs[2:])
            target=uniform(t,101)
            err=[np.linalg.norm(uniform(q,101)-target,axis=1).mean() for q in [pts,pred]]
            yield dict(writer=w,index=j,condition=name,points=err[0],proposed=err[1])


def write(name,rows):
    f=io.StringIO()
    wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    wr.writeheader()
    wr.writerows(rows)
    dst=OUT/(name+'.csv')
    if '--check' in sys.argv:
        assert dst.read_text()==f.getvalue()
    else:
        dst.write_text(f.getvalue())


def summary(study,view,records):
    part=[r for r in records if r['condition']==view]
    ids=np.array([(int(r['writer']),int(r['index'])) for r in part])
    assert len(part)==len(np.unique(ids,axis=0))
    writers,who=np.unique(ids[:,0],return_inverse=True)
    rng=np.random.default_rng(831514)
    idx=rng.integers(len(writers),size=(4000,len(writers)))
    counts=np.bincount(who)[idx].sum(axis=1)
    point,fit=np.array([[float(r[k]) for r in part] for k in ('points','proposed')])
    row=dict(study=study,view=view,writers=len(writers),n=len(fit),
             points_gt5=int(sum(point>5)),proposed_gt5=int(sum(fit>5)))
    for key,values in [('points',point),('proposed',fit),('gain',point-fit),
                       ('points_pct',100.*(point>5)),('proposed_pct',100.*(fit>5)),
                       ('gain_pp',100.*(point>5)-100.*(fit>5))]:
        row[key]=values.mean()
        draws=np.bincount(who,weights=values)[idx].sum(axis=1)/counts
        row[key+'_lo'],row[key+'_hi']=np.quantile(draws,[.025,.975])
    return row


def run():
    verify()
    paired=list(data())
    assert len(paired)==1253*6
    rows=[]
    for label,src,views in [('screened',RESULTS/'additional.csv',['standard','combined']),
                            ('familiar',RESULTS/'raw.csv',['standard','combined'])]:
        with src.open() as f:
            scored=list(csv.DictReader(f))
        rows.extend(summary(label,v,scored) for v in views)
        if label=='screened':
            truth={(int(r['writer']),int(r['index'])):r for r in scored if r['condition']=='clean'}
            for r in paired:
                if r['condition']=='clean':
                    old=truth.pop((r['writer'],r['index']))
                    assert all(abs(float(old[m])-r[m])<1e-7 for m in ['points','proposed'])
            assert not truth
    for v in ['clean','gap35','gap50','gap70','tracks0.4','tracks1.5']:
        rows.append(summary('intervention',v,paired))
    write('sensitivity_raw',paired)
    write('sensitivity',rows)
    for row in rows:
        print(*(row[k] for k in ['study','view','points','proposed','points_gt5','proposed_gt5']))


if __name__=='__main__':
    run()
