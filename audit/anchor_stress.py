"""Fixed offline sensitivity study of moving foreground near the observed tips.

Run after make build from the project root.
  python3 -m audit.anchor_stress --workers 2 --out audit/results/anchor
  python3 -m audit.anchor_stress --check
Generation requires the locally cached UJI and Pendigits source archives.
The offline check verifies hashes, independently reconstructs the sampling
plan, validates all paired rows and recomputes the eight summaries. It does
not run estimators. Use --out with a fresh directory to reproduce inference.
The trim and motion variants isolate the filter and prior respectively.

Independent protocol. One simple random sample without replacement of 20
examples per writer in each official test split. No performance filters.
The writers were studied previously. New rendered gaps and foregrounds
test sensitivity to this specific simulated corruption. They cannot
establish real camera performance or constitute new independent writers.

Seed 920731. Streams keyed by (seed, stream, dataset, writer, recording)
use stream 1 for the random sample, 2 for the foreground, 3 for paired
writer bootstrap. Stream 1 omits recording and stream 3 omits both IDs.
Gap generation uses examples.example seeds [801724, writer+offset, index]
with new offsets 71000 (UJI) and 81000 (Pendigits). This preserves the
paper's 128x128 masks, three observations per end, 99-pixel stroke span,
35-70% gap and quarter-pixel context rounding.

In the primary moving view both endpoint snapshots lose pixels under
a geometric marker plus palm, moving rigidly with the tip, with a small
relative rotation. Geometry never depends on prior ink, stroke direction,
visibility or estimates. The silhouette independently intersects each
image at its own observed endpoint. Clipping at the boundary is natural.
All six positions stay available. Thus the missing area may remove old
ink in only one frame or cover part of the new stroke. It does not model
segmentation noise, shadows, tracked-tip drift or arbitrary hand anatomy.
Secondary views are unmasked, first snapshot only and second snapshot only.
All four views reuse the same example. Do not pool them.

Primary estimand per collection is mean ordered error repair minus camera
under moving occlusion. Other contrasts are descriptive. Positive gains
favor camera. Confidence limits are pointwise 95% percentiles from 4000
paired cluster bootstrap draws resampling whole writers. Report every
condition, no threshold search. Scores use 101 equal arc fractions in
normalized pixels. No condition label, occluder geometry, truth or true
path length is passed to any solver.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

for envvar in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[envvar] = '1'
sys.dont_write_bytecode = True
import numpy as np

SEED, N, DRAWS = 920731, 20, 4000
SETS = ('uji', 'pendigits')
COUNTS = (20, 14)
VIEWS = ('moving','clean','early','late')
METHODS = ('line', 'cubic', 'local', 'global_fit', 'base', 'repair', 'trim', 'motion', 'camera')
ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'audit' / 'results' / 'anchor'
UJI_TEST = (12, 13, 14, 15, 16, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60)
SOURCES = ('audit/anchor_stress.py', 'comparison/niels.py', 'baselines.py',
           'method.py', 'recover.py', 'bridge_fit.py', 'camera_fit.py', 'gap.py',
           'fast_seed.py', 'distance.cpp', 'optimize.cpp', 'coverage.cpp')
PIXELS = ('lost_before', 'lost_after', 'exposed_old', 'hidden_new', 'original_new')
FIELDS = ('collection', 'writer', 'index', 'condition', *PIXELS,
          'global_status', 'local_status', *METHODS)
Y, X = np.ogrid[:128, :128]


def plan():
    # Explicit, complete official test IDs permit checks without the archives.
    for ds, writers in enumerate((UJI_TEST, range(1, 15))):
        for w in writers:
            ids = range(124) if ds == 0 else range(1, 250 if w in (2, 14) else 251)
            rng = np.random.default_rng([SEED, 1, ds, w])
            for j in sorted(rng.choice(list(ids), N, replace=False).tolist()):
                yield ds, w, j


def jobs():
    from examples import DATA
    from audit.transfer_check import uji
    from audit.pendigits import digits

    for name in ('uji2.zip', 'digits.zip'):
        if not (DATA / name).is_file():
            raise FileNotFoundError(f'Offline run requires data/{name}')
    # Each reader authenticates the source bytes and validates the full split.
    partition = ({(w,j):s for w,j,s in uji()}, {(w,j):s for w,j,_,s in digits()})
    for ds, w, j in plan():
        yield ds, w, j, partition[ds][w,j]


def foreground(anchor, angle, scale, side):
    # Local coordinates in normalized pixels. A round nib, tapered barrel,
    # and ellipse overlap. The ellipse extends from +14 to +58 along u.
    dx,dy = side*(X-anchor[0])/scale, (Y-anchor[1])/scale
    c,s = np.cos(angle),np.sin(angle)
    u,v = c*dx+s*dy, c*dy-s*dx
    nib = u*u+v*v <= 2**2
    barrel = (u>=0)&(u<=26)&(np.abs(v)<=2+u/5)
    palm = ((u-36)/22)**2 + (v/15)**2 <= 1
    return nib | barrel | palm


def views(job):
    from examples import example
    ds,w,j,strokes=job
    (b,a,L,R),trace=example((w+(71000,81000)[ds],j,strokes))
    rng=np.random.default_rng([SEED,2,ds,w,j])
    side=int(rng.choice([-1,1]))
    angle,delta=np.deg2rad([rng.uniform(20,80),rng.uniform(-15,15)])
    scale=rng.uniform(.75,1.25)
    first=foreground(L[-1],angle,scale,side)
    second=foreground(R[0],angle+delta,scale,side)
    assert first[tuple(np.rint(L[-1][::-1]).astype(int))]
    assert second[tuple(np.rint(R[0][::-1]).astype(int))]
    for cond in VIEWS:
        b0=b&~first if cond in ('early','moving') else b.copy()
        a0=a&~second if cond in ('late','moving') else a.copy()
        assert not (b0&~b).any() and not (a0&~a).any()
        if cond in ('late','clean'): assert np.array_equal(b0,b)
        if cond in ('early','clean'): assert np.array_equal(a0,a)
        row = dict(collection=SETS[ds], writer=w, index=j, condition=cond,
                   lost_before=int((b&~b0).sum()), lost_after=int((a&~a0).sum()),
                   exposed_old=int((b&~b0&a0).sum()), hidden_new=int((a&~b&~a0).sum()),
                   original_new=int((a&~b).sum()))
        yield row,(b0,a0,L,R),trace


def measure(job):
    from examples import uniform
    from baselines import _cubic, _tangent
    from bridge_fit import stages
    from camera_fit import variants
    from audit.traversal import predict as graph

    answer = []
    for row, obs, trace in views(job):
        def inputs():
            return tuple(x.copy() for x in obs)

        # Same endpoint interpolation as baselines.baselines, independent of
        # visibility. Avoid that routine's two unused graph searches.
        left, right = obs[2:]
        ends = np.stack((left[-1], right[0]))
        if not answer:
            incoming = _tangent(left[-1]-left[-2], left[-2]-left[-3])
            outgoing = _tangent(right[1]-right[0], right[2]-right[1])
            cubic = _cubic(*ends, incoming, outgoing)
        curves, info = graph(*inputs())
        base, _, repair = stages(*inputs())
        trim, motion, camera = variants(*inputs(), repaired=repair.copy())
        paths = (ends, cubic, curves[5], curves[2], base, repair, trim, motion, camera)
        row['global_status'], row['local_status'] = info[0], info[4]
        ref = uniform(trace, 101)
        for name, p in zip(METHODS, paths, strict=True):
            p = np.asarray(p)
            if (p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all()
                    or not np.array_equal(p[[0, -1]], ends)):
                raise ValueError(f'Invalid {name} path for {row}')
            row[name] = float(np.linalg.norm(uniform(p, 101) - ref, axis=1).mean())
        answer.append(row)
    return answer


def summary(rows):
    for ds,name in enumerate(SETS):
        k=COUNTS[ds]
        rng=np.random.default_rng([SEED,3,ds])
        weights=rng.multinomial(k,np.full(k,1/k),size=DRAWS)/k
        writer_ids=sorted({r['writer'] for r in rows if r['collection']==name})
        assert len(writer_ids)==k
        for cond in VIEWS:
            part=[r for r in rows if r['collection']==name and r['condition']==cond]
            assert [r['writer'] for r in part] == [w for w in writer_ids for _ in range(N)]
            result=dict(collection=name,condition=cond,n=len(part),writers=k,
                        exposed_old_n=sum(r['exposed_old']>0 for r in part),
                        hidden_new_n=sum(r['hidden_new']>0 for r in part),
                        global_fallback=sum(r['global_status']!='ok' for r in part),
                        local_fallback=sum(r['local_status']!='ok' for r in part))
            err={key:np.array([r[key] for r in part]) for key in METHODS}
            for key,x in err.items():
                result[key]=x.mean()
                result[key+'_median']=np.median(x)
                result[key+'_p90']=np.quantile(x,.90)
                result[key+'_gt5']=int((x>5).sum())
                if key=='camera':
                    continue
                delta=(x-err['camera']).reshape(k,N).mean(axis=1)
                result[key+'_gain']=delta.mean()
                result[key+'_lo'],result[key+'_hi']=np.quantile(weights@delta,[.025,.975])
                result[key+'_writers_better']=int((delta>0).sum())
                result[key+'_writers_worse']=int((delta<0).sum())
            yield result


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance():
    return {name: digest(ROOT/name) for name in SOURCES}


def validate(rows):
    expected = ((SETS[ds], w, j, c) for ds,w,j in plan() for c in VIEWS)
    for row, key in zip(rows, expected, strict=True):
        if tuple(row) != FIELDS or tuple(row[k] for k in FIELDS[:4]) != key:
            raise ValueError(f'Unexpected columns or missing observation at {key}')
        if any(not 0 <= row[k] < np.inf for k in METHODS):
            raise ValueError(f'Invalid error at {key}')
        if any(not 0 <= row[k] <= 128**2 for k in PIXELS):
            raise ValueError(f'Invalid pixel count at {key}')
        if row['global_status'] not in ('ok','limit','empty') or row['local_status'] not in (
                'ok','limit','empty','no_theory'):
            raise ValueError(f'Invalid traversal status at {key}')
        if row['condition'] == 'moving':
            paired = row
        if any(paired[k] != row[k] for k in ('line', 'cubic', 'original_new')):
            raise ValueError(f'Inconsistent gap at {key}')
        first = row['condition'] in ('moving','early')
        last = row['condition'] in ('moving','late')
        if (row['lost_before'] != first * paired['lost_before']
                or row['lost_after'] != last * paired['lost_after']
                or row['hidden_new'] != last * paired['hidden_new']
                or row['hidden_new'] > min(row['original_new'], row['lost_after'])
                or row['exposed_old'] > row['lost_before']):
            raise ValueError(f'Inconsistent mask counts at {key}')


def manifest(out, sources):
    return dict(seed=SEED, sources=sources,
                outputs={f:digest(out/f) for f in ('raw.csv','summary.csv')})


def check(out):
    with (out/'versions.json').open() as fp:
        if json.load(fp) != manifest(out, provenance()):
            raise ValueError('Source or output digest mismatch. Regenerate in a fresh directory.')
    with (out/'raw.csv').open() as fp:
        rows = list(csv.DictReader(fp))
    for row in rows:
        for k in ('writer','index', *PIXELS):
            row[k] = int(row[k])
        for k in METHODS:
            row[k] = float(row[k])
    validate(rows)
    summaries = list(summary(rows))
    with (out/'summary.csv').open() as fp:
        for truth, saved in zip(summaries, csv.DictReader(fp), strict=True):
            if tuple(truth) != tuple(saved):
                raise ValueError('Summary schema mismatch')
            for key, value in truth.items():
                if isinstance(value, str):
                    if saved[key] != value:
                        raise ValueError('Summary labels do not match')
                elif not np.isclose(value, float(saved[key]), rtol=1e-11, atol=1e-12):
                    raise ValueError(f'Summary mismatch at {key}')
    print('Verified', len(rows), 'paired observations and', len(summaries), 'summaries.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true',help='Audit saved scores and summaries offline')
    mode.add_argument('--design-only',action='store_true',help='Check inputs without running predictors')
    parser.add_argument('--out',type=Path,default=DEFAULT)
    args=parser.parse_args()
    if args.workers<1 or not __debug__:
        parser.error('Use positive workers and enable Python assertions')
    if args.check:
        check(args.out)
        return
    batch=list(jobs())
    assert len(batch)==sum(COUNTS)*N
    if args.design_only:
        rows=[r for job in batch for r,_,_ in views(job)]
        for name in SETS:
            part=[r for r in rows if r['collection']==name and r['condition']=='moving']
            print(name,'n',len(part),'exposed old ink',sum(r['exposed_old']>0 for r in part),
                  'hidden new ink',sum(r['hidden_new']>0 for r in part))
        print('Checked',len(rows),'paired views. No predictors run.')
        return
    hashes = provenance()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError('Choose a fresh --out directory to preserve prior runs')
    args.out.mkdir(parents=True,exist_ok=True)
    print('Scoring',len(batch),'examples with',args.workers,'workers',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[]
        for i,block in enumerate(pool.map(measure,batch,chunksize=4),1):
            rows.extend(block)
            if i%100==0: print(i,'examples',flush=True)
    assert hashes == provenance(), 'Source changed during scoring'
    validate(rows)
    summaries=list(summary(rows))
    for f,items in [('raw.csv',rows),('summary.csv',summaries)]:
        with (args.out/f).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(items[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(items)
    (args.out/'versions.json').write_text(json.dumps(manifest(args.out,hashes),indent=2)+'\n')
    check(args.out)
    for r in summaries:
        print(r['collection'],r['condition'],*(f"{key} {r[key]:.3f}" for key in METHODS),
              f"repair minus camera {r['repair_gain']:.3f} [{r['repair_lo']:.3f}, {r['repair_hi']:.3f}]")
    print('Saved',args.out)


if __name__=='__main__':
    main()
