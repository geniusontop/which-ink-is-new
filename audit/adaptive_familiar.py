"""Full adaptive rerun on the familiar DigiLeTs writers and locked stress views.

Run python3 -m audit.adaptive_familiar --workers 2 after make build.
Use --check to audit all results offline against the archived reference rows.
The generator resumes complete shards of 32 recordings after interruption.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import os
from pathlib import Path
from time import monotonic

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from examples import uniform
from stress.evaluate import jobs, verify, paired_indices, RESULTS
from stress.render import observations, CONDITIONS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'audit' / 'results'
RAW = OUT / 'adaptive_familiar_raw.csv'
SUMMARY = OUT / 'adaptive_familiar.csv'
CONTROLS = ('cloud_order', 'points', 'proposed', 'niels')
FIELDS = ('writer', 'index', 'condition', 'noisy', 'adaptive', *CONTROLS, 'predictor_sha256')
BLOCK = 32


def fingerprint():
    return sha256((ROOT / 'camera_fit.py').read_bytes()).hexdigest()


def score(job):
    from camera_fit import predict
    w, j, strokes, selected = job
    seen = {}
    for cond, obs, trace, meta in observations(w, j, strokes, selected):
        # Exact duplicates occur when standard is identical to clean or noise.
        key = tuple(x.tobytes() for x in obs)
        if key not in seen:
            path = predict(*obs)
            if (not np.isfinite(path).all() or
                    not np.array_equal(path[[0,-1]], [obs[2][-1], obs[3][0]])):
                raise ValueError(f'Invalid output at {(w, j, cond)}')
            seen[key] = uniform(path, 101)
        error = np.linalg.norm(seen[key] - uniform(trace, 101), axis=1).mean()
        if not np.isfinite(error):
            raise ValueError(f'Invalid score at {(w,j,cond)}')
        yield (w,j,cond,meta['noisy'],float(error))


def shard(args):
    batch, destination = args
    if not destination.exists():
        temp = destination.with_suffix('.partial')
        with temp.open('w', newline='') as out:
            writer = csv.writer(out, lineterminator='\n')
            for record in batch:
                writer.writerows(score(record))
        temp.replace(destination)
    return len(batch)


def generate(workers):
    verify()
    controls = archive()
    start = monotonic()
    digest = fingerprint()
    # The locked render and solver sources are checked by stress.evaluate.verify.
    code = (ROOT/'bridge_fit.py').read_bytes() + digest.encode() + Path(__file__).read_bytes()
    folder = OUT / ('.adaptive_familiar_' + sha256(code).hexdigest() + '.partial')
    folder.mkdir(parents=True, exist_ok=True)
    records = list(jobs())
    assert len(records) == 20150
    tasks = [(records[k:k+BLOCK], folder/f'{k}.csv') for k in range(0,len(records),BLOCK)]
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for size in pool.map(shard, tasks):
            done += size
            if done % (BLOCK*25) == 0 or done == len(records):
                print('DigiLeTs', done, '/', len(records), 'records',
                      round(monotonic()-start,1), 's', flush=True)
    verify()
    assert digest == fingerprint()
    assert code == (ROOT/'bridge_fit.py').read_bytes() + digest.encode() + Path(__file__).read_bytes()
    assert controls == archive(), 'Archived reference rows changed during the run'
    return [p for _,p in tasks], digest, controls


# Complete evaluation writer list, for independent offline validation of the
# saved keys when the original tablet source archive is unavailable.
WRITERS = (25,26,30,31,32,33,36,38,40,41,43,45,49,51,53,54,55,56,57,58,
           60,62,64,65,66,67,68,69,70,71,72,74,75,76,77,78,79,80,81,82,
           83,84,85,86,87,88,89,90,91,92,93,94,95,96,98,99,100,102,103,
           104,105,106,107,110,111)


def plan():
    for w in WRITERS:
        for j in range(310):
            for name in CONDITIONS if j in paired_indices(w) else ('standard',):
                yield w, j, name


def archive():
    """Index archived controls by the full key, without recalculating them."""
    indexed = {}
    with (RESULTS/'raw.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = int(row['writer']), int(row['index']), row['condition']
            if key in indexed:
                raise ValueError(f'Duplicate control row {key}')
            indexed[key] = (int(row['noisy']), *(float(row[k]) for k in CONTROLS))
    if len(indexed) != 44330 or set(indexed) != set(plan()):
        raise ValueError('Archived controls do not cover the locked sample')
    return indexed


def merged(paths, digest, controls):
    for part in paths:
        with part.open(newline='') as stream:
            for writer, index, condition, noisy, error in csv.reader(stream):
                key = int(writer), int(index), condition
                if key not in controls or int(noisy) != controls[key][0]:
                    raise ValueError(f'Mismatched view at {key}')
                yield dict(zip(FIELDS, (*key, int(noisy), float(error),
                                       *controls[key][1:], digest), strict=True))


def summarize(rows, controls):
    """Use the archived stress protocol's paired whole-writer bootstrap."""
    from scipy.stats import binomtest
    from stress.stats import bootstrap, DRAWS, SEED

    names = ('adaptive', *CONTROLS)
    digest = fingerprint()
    repair_digest = sha256((ROOT/'bridge_fit.py').read_bytes()).hexdigest()
    control_digest = sha256()
    groups = {name: [] for name in CONDITIONS}
    for row, key in zip(rows, plan(), strict=True):
        if tuple(row) != FIELDS or key != (int(row['writer']), int(row['index']), row['condition']):
            raise ValueError(f'Missing, repeated or misordered record at {key}')
        values = tuple(float(row[k]) for k in names)
        noisy = int(row['noisy'])
        if (noisy, *values[1:]) != controls[key] or row['predictor_sha256'] != digest:
            raise ValueError(f'Unmatched controls, noise flag or predictor at {key}')
        control_digest.update(repr((*key, *controls[key])).encode() + b'\n')
        if any(not 0 <= x < np.inf for x in values):
            raise ValueError(f'Invalid score at {key}')
        if key[2] == 'standard':
            matching = 'noise' if noisy else 'clean'
            paired_score = values[0]
        elif key[2] == matching and values[0] != paired_score:
            raise ValueError(f'Different predictions for identical inputs at {key}')
        groups[key[2]].append(values)

    results = []
    for name, group in groups.items():
        count = 310 if name == 'standard' else 62
        owners = np.repeat(np.arange(len(WRITERS)), count)
        x = np.array(group)
        if x.shape != (len(owners), len(names)):
            raise ValueError(f'Paired observation count mismatch in {name}')
        means, p90s = bootstrap(x, owners, len(WRITERS))
        row = dict(condition=name, n=len(group), writers=len(WRITERS), draws=DRAWS, seed=SEED)
        for k, method in enumerate(names):
            e = x[:,k]
            row[method+'_mean'] = e.mean()
            row[method+'_median'] = np.median(e)
            row[method+'_p90'] = np.quantile(e, .9)
            row[method+'_gt1'] = int((e>1).sum())
            row[method+'_gt5'] = int((e>5).sum())
            if not k:
                continue
            # Gains are control minus adaptive. A win means a smaller
            # within-writer mean for the adaptive estimator.
            delta = e-x[:,0]
            writer_mean = delta.reshape(len(WRITERS), count).mean(axis=1)
            row[method+'_gain'] = delta.mean()
            row[method+'_lo'], row[method+'_hi'] = np.quantile(means[:,k]-means[:,0], [.025,.975])
            row[method+'_p90_gain'] = np.quantile(e,.9) - np.quantile(x[:,0],.9)
            row[method+'_p90_lo'], row[method+'_p90_hi'] = np.quantile(p90s[:,k]-p90s[:,0], [.025,.975])
            wins = int((writer_mean>0).sum())
            losses = int((writer_mean<0).sum())
            row[method+'_wins'] = wins
            row[method+'_losses'] = losses
            row[method+'_ties'] = len(WRITERS) - wins - losses
        a, b = row['cloud_order_wins'], row['cloud_order_losses']
        row['cloud_order_sign_p'] = binomtest(a, a+b).pvalue if a+b else 1.
        row['controls_sha256'] = control_digest.hexdigest()
        row['repair_sha256'] = repair_digest
        results.append(row)
    adjusted = 0.
    for rank, row in enumerate(sorted(results, key=lambda r:r['cloud_order_sign_p'])):
        adjusted = max(adjusted, min(1., (len(results)-rank)*row['cloud_order_sign_p']))
        row['cloud_order_holm_p'] = adjusted
    return results


def save(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def check():
    verify()
    controls = archive()
    with RAW.open(newline='') as stream:
        results = summarize(csv.DictReader(stream), controls)
    with SUMMARY.open(newline='') as stream:
        for row, prior in zip(results, csv.DictReader(stream), strict=True):
            if tuple(row) != tuple(prior) or row['condition'] != prior['condition']:
                raise ValueError('Summary columns or conditions differ')
            for k, v in row.items():
                if isinstance(v, str):
                    if prior[k] != v:
                        raise ValueError(f'Mismatched source or control digest: {k}')
                elif not np.isclose(float(prior[k]), v, rtol=1e-11, atol=1e-12):
                    raise ValueError(f'Summary mismatch in {row["condition"]} for {k}')
    return results


def finish(shards, digest, controls):
    rows = list(merged(shards, digest, controls))
    results = summarize(rows, controls)
    temp = shards[0].parent
    save(temp/RAW.name, rows)
    save(temp/SUMMARY.name, results)
    (temp/RAW.name).replace(RAW)
    (temp/SUMMARY.name).replace(SUMMARY)
    for shard_path in shards:
        shard_path.unlink()
    temp.rmdir()
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    if args.workers < 1:
        p.error('Workers must be positive')
    results = check() if args.check else finish(*generate(args.workers))
    for row in results:
        print(row['condition'],row['n'], *(f"{m} {row[m+'_mean']:.5f} ({row[m+'_gt5']})"
                                         for m in ('adaptive', *CONTROLS)))


if __name__ == '__main__':
    main()
