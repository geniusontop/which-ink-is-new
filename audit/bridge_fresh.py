"""Additional UJI evaluation on 40 writers outside the prior test comparison.

Run python3 -m audit.bridge_fresh --workers 2 after make build.
Use --check to recompute summaries offline from the paired score file.
The archive's trn partition is a holdout for this training-free experiment.
Do not pool its two related views or regard it as an official UJI task.
"""
import argparse
import csv
from io import StringIO
from multiprocessing import Pool
import os
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from scipy.stats import binomtest

from audit.transfer_check import ALPHABET, uji
from audit.traversal import predict as graph
from examples import DATA, example, length, uniform
from method import predict as original
from stress.evaluate import verify

OUT = Path(__file__).resolve().parent / 'results'
TEST = {12, 13, 14, 15, 16, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60}
WRITERS = sorted(set(range(1, 61)) - TEST)
PER_WRITER = 2 * len(ALPHABET)
OFFSET = 53000
CONDITIONS = ('disk6', 'ellipse12x9')
METHODS = ('original', 'global_fit', 'bridge')


def records():
    # The original UJI reader checks the full archive digest and reads tst.
    prior = {(w, j) for w, j, _ in uji()}
    assert prior == {(w, j) for w in TEST for j in range(PER_WRITER)}
    with ZipFile(DATA / 'uji2.zip') as archive:
        raw = archive.read('ujipenchars2.txt').decode('latin-1')
    expected = {(w, j) for w in WRITERS for j in range(PER_WRITER)}
    assert not prior.intersection(expected)
    for block in re.split(r'(?m)^WORD ', raw)[1:]:
        head, *rows = block.splitlines()
        key = re.fullmatch(r'([a-zA-Z0-9]) trn_(?:UJI|UPV)_W(\d+)-0([12])', head.strip())
        if not key:
            continue
        char, writer, repeat = key.groups()
        w, j = int(writer), 2 * ALPHABET.index(char) + int(repeat) - 1
        expected.remove((w, j))
        strokes = []
        for row in rows:
            if row.strip().startswith('POINTS'):
                n, coords = row.split('#')
                points = np.fromstring(coords, sep=' ').reshape(-1, 2)
                assert len(points) == int(n.split()[1]) and np.isfinite(points).all()
                strokes.append(points)
        assert len(strokes) == int(rows[0].split()[1]) and max(map(length, strokes)) > 0
        yield w, j, strokes
    assert not expected


def views(w, j, strokes):
    inputs, trace = example((w + OFFSET, j, strokes))
    b, a, left, right = inputs
    rng = np.random.default_rng([761030, w + OFFSET, j])
    fresh = np.argwhere(a & ~b)
    y, x = fresh[rng.integers(len(fresh))] if len(fresh) else (64, 64)
    theta = rng.uniform(0, np.pi)
    row, col = np.ogrid[:a.shape[0], :a.shape[1]]
    dx, dy = col - x, row - y
    c, s = np.cos(theta), np.sin(theta)
    u, v = dx*c + dy*s, dy*c - dx*s
    keep_disk = dx**2 + dy**2 > 6**2
    keep_ellipse = (u/12)**2 + (v/9)**2 > 1
    assert not np.any(keep_ellipse & ~keep_disk)
    for name, mask in zip(CONDITIONS, (keep_disk, keep_ellipse), strict=True):
        yield name, (b & mask, a & mask, left, right), trace


def measure(job):
    from bridge_fit import predict
    w, j, strokes = job
    rows = []
    for name, inputs, trace in views(w, j, strokes):
        ends = np.array([inputs[2][-1], inputs[3][0]])
        # Neither the trace nor the occlusion type is given to any predictor.
        paths, status = graph(*(x.copy() for x in inputs))
        estimates = (original(*(x.copy() for x in inputs)), paths[2],
                     predict(*(x.copy() for x in inputs)))
        row = dict(writer=w, index=j, condition=name, global_status=status[0])
        reference = uniform(trace, 101)
        for method, path in zip(METHODS, estimates, strict=True):
            assert np.isfinite(path).all() and np.array_equal(path[[0, -1]], ends)
            row[method] = np.linalg.norm(uniform(path, 101) - reference, axis=1).mean()
        rows.append(row)
    return rows


def summarize(rows):
    keys = [(int(r['writer']), int(r['index']), r['condition']) for r in rows]
    expected = [(w, j, c) for w in WRITERS for j in range(PER_WRITER) for c in CONDITIONS]
    assert keys == expected
    # Each writer has the same number of records. Whole-writer bootstrap
    # means thus coincide with the pooled means over resampled records.
    n = len(WRITERS)
    weights = np.random.default_rng(315729).multinomial(n, np.full(n, 1/n), 4000) / n
    results = []
    for c in CONDITIONS:
        selected = [r for r in rows if r['condition'] == c]
        x = np.array([[float(r[k]) for k in METHODS] for r in selected])
        assert np.isfinite(x).all() and x.min() >= 0
        row = dict(condition=c, n=len(selected), writers=n,
                   global_fallback=sum(r['global_status'] != 'ok' for r in selected))
        for col, method in enumerate(METHODS):
            e = x[:, col]
            row[method] = e.mean()
            row[method + '_median'] = np.median(e)
            row[method + '_p90'] = np.quantile(e, .90)
            row[method + '_gt5'] = int((e > 5).sum())
            if method == 'bridge':
                continue
            for suffix, values in (('gain', x), ('risk_pp', 100 * (x > 5))):
                d = (values[:, col] - values[:, -1]).reshape(n, PER_WRITER).mean(axis=1)
                key = method + '_' + suffix
                row[key] = d.mean()
                row[key + '_lo'], row[key + '_hi'] = np.quantile(weights @ d, [.025, .975])
                if method == 'global_fit' and suffix == 'gain':
                    wins, losses = int((d > 0).sum()), int((d < 0).sum())
                    row.update(writer_wins=wins, writer_losses=losses, writer_ties=n-wins-losses)
                    row['sign_p'] = binomtest(wins, wins+losses).pvalue if wins+losses else 1.
        results.append(row)
    adjusted = 0.
    for idx, row in enumerate(sorted(results, key=lambda r: r['sign_p'])):
        adjusted = min(1., max(adjusted, (len(results)-idx)*row['sign_p']))
        row['holm_p'] = adjusted
    return results


def save(path, rows):
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, '.17g') if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    path.write_text(buf.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Workers must be positive')
    verify()
    raw, summary = OUT/'bridge_fresh_raw.csv', OUT/'bridge_fresh.csv'
    if args.check:
        with raw.open() as f:
            results = summarize(list(csv.DictReader(f)))
        with summary.open() as f:
            for row, old in zip(results, csv.DictReader(f), strict=True):
                assert row.keys() == old.keys() and row['condition'] == old['condition']
                for k in row.keys() - {'condition'}:
                    np.testing.assert_allclose(row[k], float(old[k]), rtol=1e-12, atol=0.)
    else:
        start = perf_counter()
        jobs = sorted(records(), key=lambda r: r[:2])
        rows = []
        with Pool(args.workers) as pool:
            for i, pair in enumerate(pool.imap(measure, jobs, chunksize=8), 1):
                rows.extend(pair)
                if i % 500 == 0:
                    print(i, 'of', len(jobs), 'recordings,', round(perf_counter()-start, 1), 's', flush=True)
        results = summarize(rows)
        OUT.mkdir(exist_ok=True)
        save(raw, rows)
        save(summary, results)
    for row in results:
        print(row['condition'], row['n'], 'views verified')


if __name__ == '__main__':
    main()
