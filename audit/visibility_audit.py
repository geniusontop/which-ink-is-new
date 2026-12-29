"""Follow-up evaluation of the frozen estimator on paired masks and new writers.

Use --out DIR --workers 2 to regenerate from the two UCI archives after
building the kernels. Use --check [--out DIR] to validate offline without data.
No input is selected by the size of a loss or by the presence of ink.

Use the original 680 paired gaps unchanged. For each, repeat the foreground
with a radius-three disk about the rounded start exempt from masking, then
exempt the end in the other snapshot as well. Never paint synthetic ink.
Record actual endpoint presence. The separate Pendigits training partition
supplies all 7,494 records of 30 additional writers. Its local writer IDs
restart at 1. Add 10000 to the test writer seed for both rendering and masking.
Only the original moving geometry is used in that partition.

The pixel reference is the visible change in surface ink in the original grid.
Classify a later pixel as fresh iff absent from the unmasked earlier image.
An earlier pixel hidden initially and visible later is a revealed pixel.
The reference is never given to a predictor. Measure raw differences,
reconciled additions N and retained K *before* any fallback or refit. Count
all false positives including earlier pixels outside the raw difference.
Precision/recall pool counts, without treating pixels as independent trials.

Path summaries use per-record means and 4,000 paired whole-writer bootstrap
replicates. The interval is for Route minus Adaptive in pixels, with selected
writers' record counts retained. Changes within 1e-7 px are ties. These are
descriptive follow-up tests and share the original camera simulation.
"""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_var] = '1'

import numpy as np
from audit import anchor_stress as anchor
from audit.unused_digits import TRAIN_COUNTS

ROOT = anchor.ROOT
DEFAULT = ROOT / 'audit/results/visibility'
TRAIN = 'pendigits_train'
MASKS = ('moving', 'start_visible', 'both_visible')
GROUPS = [(s, m) for s in anchor.SETS for m in MASKS] + [(TRAIN, 'moving')]
TOL = 1e-7
STAGES = ('raw', 'n', 'k')
KEY = ('collection', 'writer', 'index', 'condition')
COUNTS = ('start_ink', 'end_ink', 'changed', 'fallback', 'fresh', 'revealed',
          *(s+'_'+k for s in STAGES for k in ('tp', 'fp', 'old')))
FIELDS = (*KEY, *COUNTS, 'global_status', 'local_status', *anchor.METHODS)
SOURCES = (*anchor.SOURCES, 'examples.py', 'audit/visibility_audit.py',
           'audit/unused_digits.py', 'audit/results/anchor/raw.csv')


def plan():
    for ds, w, j in anchor.plan():
        for view in MASKS:
            yield anchor.SETS[ds], w, j, view
    for w, size in sorted(TRAIN_COUNTS.items()):
        for j in range(1, size + 1):
            yield TRAIN, w, j, 'moving'


def jobs():
    from audit.unused_digits import writers
    for ds, w, j, strokes in anchor.jobs():
        yield anchor.SETS[ds], w, j, strokes
    for w, j, strokes in sorted(writers(), key=lambda item: item[:2]):
        yield TRAIN, w, j, strokes


def protect(masked, clean, point):
    x, y = np.rint(point).astype(int)
    disk = (anchor.X-x)**2 + (anchor.Y-y)**2 <= 9
    return np.where(disk, clean, masked)


def measure(job):
    from baselines import _cubic, _tangent
    from bridge_fit import stages
    from camera_fit import _anchored, _sparse, variants
    from method import persistence
    from examples import uniform
    from audit.traversal import predict as graph

    name, writer, index, strokes = job
    train = name == TRAIN
    ds = 1 if train else anchor.SETS.index(name)
    trial = (ds, writer + (10000 if train else 0), index, strokes)
    views = anchor.views(trial)
    _, (first, last, left, right), trace = next(views)
    _, (before, after, _, _), _ = next(views)
    start, end = left[-1], right[0]
    ends = np.stack([start, end])
    cubic = _cubic(*ends, _tangent(start-left[1], left[1]-left[0]),
                   _tangent(right[1]-end, right[2]-right[1]))
    target = uniform(trace, 101)
    rows = []
    for cond in (MASKS[:1] if train else MASKS):
        b = first if cond == 'moving' else protect(first, before, start)
        a = protect(last, after, end) if cond == 'both_visible' else last
        args = (b, a, left, right)
        present = bool(b[tuple(np.rint(start[::-1]).astype(int))])
        finish = bool(a[tuple(np.rint(end[::-1]).astype(int))])
        prev, curr = persistence(b, a, left)
        n = curr & ~prev
        k = n if present else _anchored(n, left, right)
        fallback = not (present and finish) and _sparse(k, start, end)
        assert not np.any((k & ~n) | (n & ~a))
        # The clean images below are used for scoring and for generating
        # the two specified views. Only masks and tip triples reach solvers.
        fresh = a & ~before
        revealed = a & before & ~b
        row = dict(collection=name, writer=writer, index=index, condition=cond,
                   start_ink=int(present), end_ink=int(finish),
                   changed=int(not np.array_equal(n, k)), fallback=int(fallback),
                   fresh=int(fresh.sum()), revealed=int(revealed.sum()))
        for tag, mask in zip(STAGES, (a & ~b, n, k), strict=True):
            row[tag+'_tp'] = int((mask & fresh).sum())
            row[tag+'_fp'] = int((mask & before).sum())
            row[tag+'_old'] = int((mask & revealed).sum())
        paths, status = graph(*args)
        base, _, route = stages(*args)
        filt, motion, adaptive = variants(*args, repaired=route.copy())
        row.update(global_status=status[0], local_status=status[4])
        values = (ends, cubic, paths[5], paths[2], base, route, filt, motion, adaptive)
        for key, p in zip(anchor.METHODS, values, strict=True):
            assert np.isfinite(p).all() and np.array_equal(p[[0, -1]], ends)
            row[key] = float(np.linalg.norm(uniform(p, 101)-target, axis=1).mean())
        rows.append(row)
    return rows


def collect(workers):
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(measure, jobs(), chunksize=8), 1):
            rows.extend(batch)
            if i in (1, 680) or i % 500 == 0:
                print('Scored', i, 'recordings,', len(rows), 'views', flush=True)
    return rows


def save(file, rows):
    with file.open('w', newline='') as handle:
        out = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def read(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if tuple(row) != FIELDS:
            raise ValueError('Unexpected visibility columns')
        for key in ('writer', 'index', *COUNTS):
            row[key] = int(row[key])
        for key in anchor.METHODS:
            row[key] = float(row[key])
    return rows


def validate(rows):
    with (anchor.DEFAULT/'raw.csv').open(newline='') as stream:
        ref = {(r['collection'], int(r['writer']), int(r['index'])): r
               for r in csv.DictReader(stream) if r['condition'] == 'moving'}
    assert len(ref) == 680
    for row, key in zip(rows, plan(), strict=True):
        assert tuple(row) == FIELDS and tuple(row[x] for x in KEY) == key, key
        assert all(0 <= row[k] <= 128**2 for k in COUNTS)
        assert all(0 <= row[k] < np.inf for k in anchor.METHODS)
        assert row['global_status'] in ('ok', 'limit', 'empty')
        assert row['local_status'] in ('ok', 'limit', 'empty', 'no_theory')
        for k in ('start_ink', 'end_ink', 'changed', 'fallback'):
            assert row[k] in (0, 1)
        assert row['fresh'] == row['raw_tp'] >= row['n_tp'] >= row['k_tp']
        assert row['revealed'] == row['raw_fp'] == row['raw_old'] >= row['n_old'] >= row['k_old']
        assert row['n_fp'] >= row['k_fp'] >= row['k_old']
        assert row['n_fp'] - row['n_old'] >= row['k_fp'] - row['k_old']
        changed = (row['n_tp'] + row['n_fp']) > (row['k_tp'] + row['k_fp'])
        assert changed == bool(row['changed'])
        if row['start_ink']:
            assert not changed
            if row['end_ink']:
                assert not row['fallback']
        if not changed:
            assert row['repair'] == row['trim']
        if not row['fallback']:
            assert row['camera'] == row['trim']
        if row['condition'] == 'moving':
            paired = row
            assert not row['start_ink'] and not row['end_ink']
            if key[0] != TRAIN:
                original = ref.pop(key[:3])
                assert row['fresh'] == int(original['original_new']) - int(original['hidden_new'])
                assert row['revealed'] == int(original['exposed_old'])
                for k in anchor.METHODS:
                    assert abs(row[k] - float(original[k])) < TOL, (key, k)
                for k in ('global_status', 'local_status'):
                    assert row[k] == original[k]
        else:
            assert row['line'] == paired['line'] and row['cubic'] == paired['cubic']
            if row['condition'] == 'start_visible':
                start_view = row
                assert row['end_ink'] == 0 and row['fresh'] == paired['fresh']
                assert row['revealed'] <= paired['revealed']
            else:
                assert row['start_ink'] == start_view['start_ink']
                assert row['fresh'] >= start_view['fresh'] and row['revealed'] >= start_view['revealed']
    assert not ref


def summarize(rows):
    for i, (name, cond) in enumerate(GROUPS):
        block = [r for r in rows if (r['collection'], r['condition']) == (name, cond)]
        x = {k: np.array([r[k] for r in block]) for k in ('writer', *COUNTS, *anchor.METHODS)}
        writers, ids = np.unique(x['writer'], return_inverse=True)
        m = len(writers)
        # Match the sampling streams in the original two test cohorts.
        rng = np.random.default_rng([anchor.SEED, 3, i // 3])
        weights = rng.multinomial(m, np.full(m, 1/m), size=anchor.DRAWS)

        def grouped(values):
            return np.bincount(ids, weights=values, minlength=m)

        def ratio(key, num, den):
            a, b = grouped(num), grouped(den)
            out[key] = a.sum() / b.sum()
            draws = weights @ b
            assert np.min(draws) > 0, key
            out[key+'_lo'], out[key+'_hi'] = np.quantile((weights @ a) / draws, [.025, .975])

        out = dict(collection=name, condition=cond, gaps=len(block), writers=m)
        for k in COUNTS:
            out[k] = int(x[k].sum())
        for flag in ('global_status', 'local_status'):
            out[flag+'_nonok'] = sum(r[flag] != 'ok' for r in block)
        exposed = x['revealed'] > 0
        out['revealed_gaps'] = int(exposed.sum())
        out['start_and_revealed'] = int(np.sum(exposed & (x['start_ink'] == 1)))
        out['both_ink'] = int(np.sum(x['start_ink'] * x['end_ink']))
        out['no_visible_additions'] = int(np.sum(x['fresh'] == 0))
        for s in STAGES:
            tp, fp = x[s+'_tp'], x[s+'_fp']
            ratio(s+'_precision', tp, tp+fp)
            ratio(s+'_recall', tp, x['fresh'])
            ratio(s+'_rejection', x['revealed']-x[s+'_old'], x['revealed'])
        ratio('filter_rejection', x['n_old']-x['k_old'], x['n_old'])
        ratio('filter_loss', x['n_tp']-x['k_tp'], x['n_tp'])
        for k in anchor.METHODS:
            out[k] = x[k].mean()
            out[k+'_p90'] = np.quantile(x[k], .9)
            out[k+'_gt5'] = int((x[k] > 5).sum())
        for k in ('repair', 'global_fit'):
            diff = x[k] - x['camera']
            ratio(k+'_gain', diff, np.ones(len(diff)))
            for unit, values in [('records', diff), ('writers', grouped(diff)/np.bincount(ids))]:
                out[k+'_'+unit+'_wins'] = int((values > TOL).sum())
                out[k+'_'+unit+'_ties'] = int((np.abs(values) <= TOL).sum())
                out[k+'_'+unit+'_losses'] = int((values < -TOL).sum())
        yield out


def signature():
    return {k: anchor.digest(ROOT/k) for k in SOURCES}


def manifest(folder):
    return dict(sources=signature(), results={k:anchor.digest(folder/k)
                                             for k in ('raw.csv','summary.csv')})


def check(folder):
    if manifest(folder) != json.loads((folder/'versions.json').read_text()):
        raise ValueError('Visibility source or result checksum mismatch')
    rows = read(folder/'raw.csv')
    validate(rows)
    with (folder/'summary.csv').open(newline='') as stream:
        for actual, saved in zip(summarize(rows), csv.DictReader(stream), strict=True):
            assert tuple(actual) == tuple(saved)
            for k, val in actual.items():
                if isinstance(val, str):
                    assert val == saved[k]
                else:
                    assert np.isclose(val, float(saved[k]), rtol=1e-11, atol=1e-12), k
    print(f'Verified {len(rows)} views, {len(GROUPS)} summaries and all 680 original paired results.')


def write_results(folder, rows):
    validate(rows)
    folder.mkdir(parents=True, exist_ok=True)
    save(folder/'raw.csv', rows)
    save(folder/'summary.csv', list(summarize(rows)))
    (folder/'versions.json').write_text(json.dumps(manifest(folder), indent=2)+'\n')
    check(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or not __debug__:
        parser.error('Use positive workers and enable Python assertions')
    if args.check:
        check(args.out)
        return
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Specify a fresh output directory')
    before = signature()
    rows = collect(args.workers)
    assert before == signature()
    write_results(args.out, rows)


if __name__ == '__main__':
    main()
