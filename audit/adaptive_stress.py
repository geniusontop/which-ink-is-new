"""Direct Adaptive inference under changes in geometry, gap length and tracking.

Run after the original geometry and sensitivity studies. Use --check to
verify pairing and recompute summaries without the handwriting archives.
"""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

import camera_fit
from audit import geometry, sensitivity
from audit.ranking import save
from audit.transfer_check import read
from examples import uniform
from stress import evaluate, external
from stress.render import observations

GROUPS = {
    'geometry': ('main', 65, 520, ('clean', 'native64', 'resized64', 'native256', 'resized256',
                                  'shift4', 'shift6', 'rotate2', 'rotate5', 'tracks', 'trapezoid')),
    'sensitivity': ('sensitivity_raw', 21, 1253, ('clean', 'gap35', 'gap50', 'gap70',
                                                  'tracks0.4', 'tracks1.5'))
}


def digest():
    return sha256(Path(camera_fit.__file__).read_bytes()).hexdigest()


def cases():
    for w, j, strokes, paired in evaluate.jobs():
        if not paired or j not in geometry.select(w):
            continue
        _, obs, target, _ = next(x for x in observations(w, j, strokes, True) if x[0] == 'clean')
        for condition, obs, scale in geometry.changes(strokes, w, j, obs, target):
            yield 'geometry', w, j, condition, obs, (target+.5)*scale-.5, scale
    for w, j, strokes, _ in external.extra_jobs():
        for condition, obs, target in sensitivity.cases(w, j, strokes):
            yield 'sensitivity', w, j, condition, obs, target, 1.


def predict():
    source = digest()
    for i, (panel, w, j, c, obs, target, scale) in enumerate(cases()):
        path = camera_fit.predict(*obs)
        if not np.array_equal(path[[0,-1]], [obs[2][-1], obs[3][0]]):
            raise ValueError('Invalid endpoints')
        err = np.linalg.norm(uniform(path,101)-uniform(target,101),axis=1).mean()/scale
        yield dict(panel=panel, writer=w, index=j, condition=c, adaptive=err,
                   predictor_sha256=source)
        if (i+1)%1000 == 0:
            print(panel, i+1, flush=True)
    assert source == digest()


def summary(rows):
    source = digest()
    def key(r):
        return int(r['writer']), int(r['index']), r['condition']
    scores = {}
    for r in rows:
        k = (r['panel'], *key(r))
        assert k not in scores and r['predictor_sha256'] == source
        scores[k] = float(r['adaptive'])
    for study, (file, writers, count, views) in GROUPS.items():
        entries = [r for r in read(file) if r['condition'] in views]
        ref = {key(r):r for r in entries}
        ids = sorted({k[:2] for k in ref})
        assert len(ids) == count and len(entries) == len(ref) == len(ids)*len(views)
        owners, index = np.unique([w for w, _ in ids], return_inverse=True)
        assert len(owners) == writers
        idx = np.random.default_rng(831514).integers(writers, size=(4000, writers))
        sizes = np.bincount(index)[idx].sum(axis=1)
        for c in views:
            keys = [(w,j,c) for w,j in ids]
            x = np.array([scores.pop((study,*k)) for k in keys])
            points, base = [np.array([float(ref[k][m]) for k in keys]) for m in ('points','proposed')]
            assert np.isfinite([points, base, x]).all() and min(x) >= 0
            gain = np.bincount(index,weights=points-x)[idx].sum(axis=1)/sizes
            lo,hi = np.quantile(gain,[.025,.975])
            yield dict(panel=study,condition=c,writers=writers,n=count,points=points.mean(),
                       base=base.mean(),adaptive=x.mean(),median=np.median(x),p90=np.quantile(x,.9),
                       gt5=(x>5).sum(),gain=(points-x).mean(),lo=lo,hi=hi,
                       changed=(np.abs(x-base)>1e-7).sum())
    assert not scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    evaluate.verify()
    name = 'adaptive_stress'
    trials = read(name+'_raw') if args.check else list(predict())
    stats = list(summary(trials))
    if not args.check:
        save(name+'_raw', trials, False)
    save(name, stats, args.check)


if __name__ == '__main__':
    main()
