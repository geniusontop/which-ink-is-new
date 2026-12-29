"""Direct paired evaluation of Adaptive on the four normalized partitions.

Run python3 -m audit.adaptive_transfer --workers 3 after building the native
modules. Identical inputs within a recording share a prediction. A complete
rerun evaluates camera_fit.predict for every distinct input. Use --check to
verify paired identities, scores and summary statistics without downloading
images. Use --resume to reuse a previous interrupted run's complete shards.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import os
from pathlib import Path
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'audit' / 'results'
RAW = OUT / 'adaptive_transfer_raw.csv'
TABLE = OUT / 'adaptive_transfer.csv'
NAMES = ('uji', 'pendigits', 'screened', 'fresh')
FIELDS = ('collection', 'writer', 'index', 'condition', 'adaptive', 'base',
          'linked', 'bridge', 'global_fit', 'predictor_sha256')
BLOCK = 32


def fingerprint():
    return sha256((ROOT / 'camera_fit.py').read_bytes()).hexdigest()


def measure(name, job):
    from audit import bridge_eval, bridge_fresh
    from examples import uniform
    import camera_fit
    import bridge_fit
    w, j, _ = job
    views = (bridge_fresh.views(*job) if name == 'fresh'
             else bridge_eval.views(name, *job))
    cache = {}
    for condition, obs, target in views:
        key = tuple(x.tobytes() for x in obs)
        if key not in cache:
            # All four input arrays are the original observations.
            path = camera_fit.predict(*obs)
            # The earlier additional-writer run did not save the linked
            # stage. Independently measure all three stages here.
            stages = bridge_fit.stages(*obs) if name == 'fresh' else ()
            paths = (path, *stages)
            for p in paths:
                if not np.isfinite(p).all() or not np.array_equal(p[[0, -1]], [obs[2][-1], obs[3][0]]):
                    raise ValueError(f'Invalid path for {name} {w} {j} {condition}')
            cache[key] = [uniform(p, 101) for p in paths]
        ref = uniform(target, 101)
        scores = [np.linalg.norm(p-ref, axis=1).mean() for p in cache[key]]
        # If both boundary pixels are observed, Adaptive returns Repair.
        b, a, left, right = obs
        (x,y),(u,v) = np.rint([left[-1], right[0]]).astype(int)
        direct = (0 <= x < 128 and 0 <= y < 128 and 0 <= u < 128 and 0 <= v < 128
                  and b[y,x] and a[v,u])
        yield (w, j, condition, int(direct), *scores)


def shard(args):
    name, jobs, path, resume = args
    if not (resume and path.exists()):
        temp = path.with_suffix('.tmp')
        with temp.open('w', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            for job in jobs:
                writer.writerows(measure(name, job))
        temp.replace(path)
    return len(jobs)


def workdir():
    files = ('camera_fit.py', 'bridge_fit.py', 'audit/bridge_eval.py',
             'audit/bridge_fresh.py', 'method.py', 'examples.py')
    stamp = sha256(b''.join((ROOT / name).read_bytes() for name in files)).hexdigest()
    return OUT / ('.adaptive_' + stamp + '.partial')


def generate(workers, resume=False):
    import cv2
    from audit import bridge_eval, bridge_fresh
    from stress.evaluate import verify
    from stress import external
    verify()
    if sha256(Path(external.__file__).read_bytes()).hexdigest() != external.LOCK.read_text().strip():
        raise ValueError('Screened partition reader changed')
    cv2.setNumThreads(1)
    folder = workdir()
    folder.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name in NAMES:
            source = bridge_fresh.records() if name == 'fresh' else bridge_eval.dataset(name)
            jobs = sorted(source, key=lambda job: job[:2])
            total = 4960 if name == 'fresh' else bridge_eval.SOURCES[name][1]
            if len(jobs) != total:
                raise ValueError(f'Unexpected record count for {name}')
            tasks = [(name, jobs[i:i+BLOCK], folder / f'{name}_{i:05d}.csv', resume)
                     for i in range(0, len(jobs), BLOCK)]
            count = 0
            for n in pool.map(shard, tasks):
                count += n
                if count % (10*BLOCK) == 0 or count == total:
                    print(name, count, 'of', total, 'after', round(perf_counter()-start,1),
                          'seconds', flush=True)
    if folder != workdir():
        raise ValueError('Predictor or input reader changed during generation')
    return folder


UCI = ('standard', 'clean', 'noise', 'shift', 'occlusion', 'mixed')
SCREENED = ('standard', 'clean', 'pressure', 'noise', 'shift', 'occlusion', 'combined')
SPECS = {
    'uji': (2480, 20, UCI, 'uji_compare_raw'),
    'pendigits': (3498, 14, UCI, 'pendigits_raw'),
    'screened': (1253, 21, SCREENED, 'traversal_raw'),
    'fresh': (4960, 40, ('disk6', 'ellipse12x9'), 'bridge_fresh_raw'),
}


def indexed(filename):
    rows = {}
    with (OUT / (filename + '.csv')).open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = int(row['writer']), int(row['index']), row['condition']
            if key in rows:
                raise ValueError(f'Duplicate record {key} in {filename}')
            rows[key] = row
    return rows


def archive(name):
    """Read original scores by record ID, independently of prediction."""
    size, count, conditions, source = SPECS[name]
    full = indexed(source)
    ids = sorted({k[:2] for k in full})
    expected = {(w, j, c) for w, j in ids for c in conditions}
    if (len(ids) != size or len(set(w for w, _ in ids)) != count or
            expected != full.keys()):
        raise ValueError(f'Invalid original record coverage for {name}')
    if name == 'fresh':
        # The earlier replay sidecar is an independent check on every
        # direct prediction, never an input to Adaptive.
        changed = indexed('static_changes')
        if not changed.keys() <= expected or len(changed) != 8:
            raise ValueError('Unexpected fixed-mask audit records')
        for k, row in full.items():
            row['adaptive_check'] = changed[k]['camera'] if k in changed else row['bridge']
        return ids, full
    stages = indexed(f'bridge_{name}_raw')
    base = indexed('additional') if name == 'screened' else full
    if stages.keys() != expected or base.keys() != expected:
        raise ValueError(f'Unpaired archived scores for {name}')
    digest = sha256((ROOT / 'bridge_fit.py').read_bytes()).hexdigest()
    for key, row in stages.items():
        if (row['predictor_sha256'] != digest or
                abs(float(row['replay']) - float(base[key]['proposed'])) > 1e-7):
            raise ValueError(f'Inconsistent stage replay for {key}')
        full[key].update(original=row['replay'], linked=row['linked'], bridge=row['bridge'])
        if name == 'screened':
            full[key]['global_fit'] = full[key]['graph_footprint']
    return ids, full


def read_parts(folder, name):
    scores = {}
    for offset in range(0, SPECS[name][0], BLOCK):
        with (folder / f'{name}_{offset:05d}.csv').open(newline='') as stream:
            for w, j, c, both_present, *values in csv.reader(stream):
                key = int(w), int(j), c
                if key in scores or len(values) != (4 if name == 'fresh' else 1):
                    raise ValueError(f'Invalid or duplicate result for {key}')
                scores[key] = (int(both_present), *map(float, values))
    return scores


def combine(folder, path):
    digest = fingerprint()
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(FIELDS)
        for name in NAMES:
            ids, paired = archive(name)
            scores = read_parts(folder, name)
            if scores.keys() != paired.keys():
                raise ValueError(f'Incomplete predictions for {name}')
            for w, j in ids:
                for c in SPECS[name][2]:
                    key = w, j, c
                    both, adaptive, *stages = scores[key]
                    old = paired[key]
                    if not stages:
                        stages = [float(old[k]) for k in ('original', 'linked', 'bridge')]
                    if both and abs(adaptive - float(old['bridge'])) > 1e-7:
                        raise ValueError(f'Unexpected change on observed endpoints for {name} {key}')
                    writer.writerow((name, *key, adaptive, *stages, old['global_fit'], digest))


def summarize(name, records):
    size, count, conditions, _ = SPECS[name]
    ids, paired = archive(name)
    if records.keys() != paired.keys():
        raise ValueError(f'Missing or extra {name} predictions')
    # Paired whole-writer percentile intervals. Retain each original study's
    # seed and pool all records belonging to the sampled writers.
    _, owner = np.unique([w for w, _ in ids], return_inverse=True)
    seed = 315729 if name == 'fresh' else 529431
    weights = np.random.default_rng(seed).multinomial(count, np.full(count, 1/count), 4000)
    denom = weights @ np.bincount(owner)
    if name != 'fresh':
        for w, j in ids:
            if records[w, j, 'standard'] not in (records[w, j, 'clean'], records[w, j, 'noise']):
                raise ValueError(f'Unmatched standard view for {name} {w} {j}')
    for c in conditions:
        keys = [(w, j, c) for w, j in ids]
        x = np.array([records[k] for k in keys])
        if not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError(f'Invalid ordered error for {name} {c}')
        for col, label in enumerate(('adaptive_check', 'original', 'linked', 'bridge', 'global_fit')):
            if label in paired[keys[0]]:
                ref = [float(paired[k][label]) for k in keys]
                np.testing.assert_allclose(x[:, col], ref, rtol=0, atol=1e-7, err_msg=f'{name} {c} {label}')
        row = dict(collection=name, condition=c, n=size, writers=count)
        for method, values in zip(('adaptive', 'base', 'linked', 'bridge', 'global'), x.T, strict=True):
            row[method + '_mean'] = values.mean()
            row[method + '_median'] = np.median(values)
            row[method + '_p90'] = np.quantile(values, .9)
            row[method + '_gt5'] = int((values > 5).sum())
        gain = x[:, 4] - x[:, 0]
        risk = 100 * ((x[:, 4] > 5).astype(int) - (x[:, 0] > 5).astype(int))
        totals = np.bincount(owner, weights=gain)
        row['global_gain'] = gain.mean()
        row['global_lo'], row['global_hi'] = np.quantile((weights @ totals) / denom, [.025, .975])
        row['global_risk_pp'] = risk.mean()
        boot = (weights @ np.bincount(owner, weights=risk)) / denom
        row['global_risk_lo'], row['global_risk_hi'] = np.quantile(boot, [.025, .975])
        wins, losses = int((totals > 0).sum()), int((totals < 0).sum())
        row.update(global_wins=wins, global_losses=losses, global_ties=count-wins-losses,
                   global_sign_p=binomtest(wins, wins+losses).pvalue if wins+losses else 1.,
                   global_holm_p='', changed=int((np.abs(x[:, 0]-x[:, 3]) > 1e-7).sum()))
        yield row


def summaries(path):
    digest = fingerprint()
    scores = {name: {} for name in NAMES}
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != FIELDS:
            raise ValueError('Unexpected raw score columns')
        for row in reader:
            partition = scores[row['collection']]
            key = int(row['writer']), int(row['index']), row['condition']
            if row['predictor_sha256'] != digest or key in partition:
                raise ValueError(f'Invalid predictor or duplicate key {key}')
            partition[key] = tuple(float(row[col]) for col in FIELDS[4:9])
    if {k[0] for k in scores['uji']} & {k[0] for k in scores['fresh']}:
        raise ValueError('Overlapping UJI writers')
    result = [r for name in NAMES for r in summarize(name, scores[name])]
    # Separate Holm families match the earlier four UCI comparisons and
    # the two fixed-mask comparisons on the additional writers.
    for family in ([r for r in result if r['collection'] in ('uji', 'pendigits')
                    and r['condition'] in ('occlusion', 'mixed')],
                   [r for r in result if r['collection'] == 'fresh']):
        bound = 0.
        for rank, r in enumerate(sorted(family, key=lambda a: a['global_sign_p'])):
            bound = max(bound, min(1., (len(family) - rank)*r['global_sign_p']))
            r['global_holm_p'] = bound
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--resume', action='store_true')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Provide a positive worker count')
    if args.check:
        rows = summaries(RAW)
        with TABLE.open(newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(rows[0]):
                raise ValueError('Unexpected summary columns')
            for actual, saved in zip(rows, reader, strict=True):
                for field, value in actual.items():
                    if isinstance(value, str):
                        if value != saved[field]:
                            raise ValueError(f'Mismatched {field}')
                    else:
                        np.testing.assert_allclose(value, float(saved[field]), rtol=1e-11, atol=0)
    else:
        folder = generate(args.workers, args.resume)
        combined, summary = folder / RAW.name, folder / TABLE.name
        combine(folder, combined)
        rows = summaries(combined)
        with summary.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        combined.replace(RAW)
        summary.replace(TABLE)
        for name in NAMES:
            for offset in range(0, SPECS[name][0], BLOCK):
                (folder / f'{name}_{offset:05d}.csv').unlink()
        folder.rmdir()
    for r in rows:
        print(r['collection'], r['condition'], r['n'], 'Adaptive vs Global',
              f"{r['adaptive_mean']:.6f} vs {r['global_mean']:.6f}",
              'changes vs Repair', r['changed'])
    print(sum(r['n'] for r in rows), 'paired views verified')


if __name__ == '__main__':
    main()
