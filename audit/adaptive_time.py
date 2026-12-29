"""Paired single-thread CPU costs of Adaptive and the global graph control.

Generate after building the solvers. --check uses no recording archives.
Use --measure-only to save new timings before the main rerun has finished.
"""
import argparse
import os
from time import thread_time_ns
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k] = '1'

import numpy as np
import cv2
import camera_fit
from audit import anchor_stress, bridge_eval, graph_time
from audit.ranking import save
from audit.transfer_check import read
from examples import uniform
from stress.evaluate import verify

METHODS = ('global','adaptive')


def panels():
    for name in graph_time.FILES:
        keys = graph_time.plan(name)
        for w,j,strokes in bridge_eval.dataset(name):
            if (w,j,'clean') in keys:
                for c,obs,target in bridge_eval.views(name,w,j,strokes):
                    yield name,w,j,c,obs,target
    for job in anchor_stress.jobs():
        for row,obs,target in anchor_stress.views(job):
            yield row['collection'], job[1], job[2], 'hand_'+row['condition'], obs, target


def run(m, obs):
    if m=='global':
        p,status,_,t = graph_time.measure(m,obs)
        return p,t,status['global_status']
    t = thread_time_ns()
    p = camera_fit.predict(*obs)
    return p,thread_time_ns()-t,None


def measure():
    warmed=set()
    for i,(name,w,j,c,obs,target) in enumerate(panels()):
        if (name,c) not in warmed:
            for m in METHODS:
                run(m,obs)
            warmed.add((name,c))
        for rep in (0,1):
            order = METHODS if (i+rep)%2==0 else METHODS[::-1]
            output = {m:run(m,obs) for m in order}
            row=dict(collection=name,writer=w,index=j,condition=c,repetition=rep,
                     first=order[0],status=output['global'][2])
            truth=uniform(target,101)
            for m in METHODS:
                path, ns, _ = output[m]
                assert np.array_equal(path[[0,-1]],[obs[2][-1],obs[3][0]])
                row[m+'_ns'] = ns
                row[m+'_error'] = np.linalg.norm(uniform(path,101)-truth,axis=1).mean()
            yield row
        if (i+1)%500==0:
            print('timed',i+1, 'paired inputs',flush=True)


def summary(rows):
    def key(r):
        return (r['collection'],int(r['writer']),int(r['index']),r['condition'])
    data={}
    for i,row in enumerate(rows):
        k=key(row)
        assert int(row['repetition'])==i%2 and row['first']==METHODS[(i//2+i%2)%2]
        pair=data.setdefault(k,[])
        assert len(pair)==i%2
        pair.append(row)
    ref={}
    transfer={key(r):r for r in read('adaptive_transfer_raw')}
    for name in graph_time.FILES:
        for ix,r in graph_time.plan(name).items():
            k=(name,*ix)
            ref[k]=(r['global_status'],float(r['global_fit']),float(transfer[k]['adaptive']))
    for r in read('anchor/raw'):
        k=key(r)
        ref[(*k[:3],'hand_'+k[3])] = (r['global_status'],float(r['global_fit']),float(r['camera']))
    assert ref.keys()==data.keys() and len(data)==5168 and len(rows)==10336
    timed={}
    for k,(status,g,a) in ref.items():
        pair=data[k]
        for r in pair:
            assert r['status']==status and len(pair)==2
            for m,score in zip(METHODS,(g,a)):
                assert abs(float(r[m+'_error'])-score)<1e-7 and int(r[m+'_ns'])>0
        t=[sum(int(r[m+'_ns']) for r in pair)/2e6 for m in METHODS]
        timed.setdefault((k[0],k[-1]),[]).append(t)
    for (name,c),t in timed.items():
        row=dict(collection=name,condition=c,n=len(t))
        for m,times in zip(METHODS,np.asarray(t).T):
            row[m+'_median'],row[m+'_p90'] = np.quantile(times,[.5,.90])
        yield row


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--measure-only',action='store_true')
    mode.add_argument('--summarize',action='store_true')
    opt=p.parse_args()
    verify()
    if not (opt.check or opt.summarize):
        cv2.setNumThreads(1)
        save('adaptive_time_raw',list(measure()),False)
    if not opt.measure_only:
        save('adaptive_time',list(summary(read('adaptive_time_raw'))),opt.check)
