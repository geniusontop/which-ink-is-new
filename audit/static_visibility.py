"""Check the camera extension on the two fixed-mask UJI experiments.

python3 -m audit.static_visibility --check recomputes the table offline from
the archived scores and eight exceptions. Omit --check to regenerate the
9,920 views, verify mask persistence and replay the exceptions. This uses
the UJI archive, downloading it if absent. Use --write to rebuild the CSV.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / 'results'
CHANGES = OUT / 'static_changes.csv'
KEY = ('writer', 'index', 'condition')
METHODS = ('global_fit', 'bridge', 'filtered', 'motion', 'camera')
CONDITIONS = ('disk6', 'ellipse12x9')


def load(path, columns):
    rows = {}
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = int(row['writer']), int(row['index']), row['condition']
            if key in rows:
                raise ValueError(f'Duplicate record {key}')
            rows[key] = tuple(float(row[c]) for c in columns)
    return rows


def replay(base):
    import camera_fit
    from audit.bridge_fresh import records, views
    from examples import uniform

    remaining = set(base)
    changes = {}
    absent = dict.fromkeys(CONDITIONS, 0)
    # variants returns the supplied repair object unchanged on a default
    # branch. This avoids recomputing the archived repair for every image.
    marker = object()
    for w, j, strokes in records():
        for condition, obs, target in views(w, j, strokes):
            key = w, j, condition
            remaining.remove(key)
            before, after, left, right = obs
            if np.any(before & ~after):
                raise ValueError(f'Lost earlier ink in a fixed-mask view {key}')
            ends = np.stack((left[-1], right[0]))
            (x, y), (u, v) = np.rint(ends).astype(int)
            absent[condition] += int(not before[y, x] and not after[v, u])
            paths = camera_fit.variants(*obs, repaired=marker)
            if all(path is marker for path in paths):
                continue
            direct = camera_fit.predict(*obs)
            ref = uniform(target, 101)

            def score(path):
                if path is marker:
                    return base[key][1]
                np.testing.assert_array_equal(path[[0, -1]], ends)
                return float(np.linalg.norm(uniform(path, 101) - ref, axis=1).mean())

            changes[key] = tuple(map(score, paths))
            np.testing.assert_allclose(score(direct), changes[key][-1], rtol=0, atol=1e-7)
    if remaining or absent != {'disk6': 2, 'ellipse12x9': 8}:
        raise ValueError('The regenerated paired inputs differ from the reported experiment')
    print('Every earlier mask is a subset of its later mask. Both endpoints absent', absent)
    return changes


def report(base, changes):
    writers = sorted({w for w, _, _ in base})
    expected = {(w, j, c) for w in writers for j in range(124) for c in CONDITIONS}
    if len(writers) != 40 or base.keys() != expected or not changes.keys() <= expected:
        raise ValueError('Invalid writer, recording or condition coverage')
    for c, n, means, severe in (
            ('disk6', 2, [1.446416, .528196, .527860, .528196, .527860], [386, 86, 86, 86, 86]),
            ('ellipse12x9', 6, [2.192105, .870459, .874907, .877451, .881899], [675, 220, 221, 222, 223])):
        keys = sorted(k for k in base if k[2] == c)
        values = np.array([base[k] + changes.get(k, (base[k][1],)*3) for k in keys])
        if np.any(values < 0) or not np.isfinite(values).all():
            raise ValueError('Invalid ordered error')
        counts = (values > 5).sum(axis=0)
        wins = ((values[:, 0] - values[:, -1]).reshape(40, 124).mean(axis=1) > 0).sum()
        np.testing.assert_allclose(values.mean(axis=0), means, rtol=0, atol=5.1e-7)
        np.testing.assert_array_equal(counts, severe)
        if sum(k in changes for k in keys) != n or wins != 40:
            raise ValueError('Unexpected number of changes or writer wins')
        print(c, len(keys), 'views,', n, 'changes,', wins, 'writers better than global search')
        for method, avg, count in zip(METHODS, values.mean(axis=0), counts):
            print(f'  {method:12s} {avg:.6f} px mean, {count} over 5 px')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='verify archived scores offline')
    mode.add_argument('--write', action='store_true', help='regenerate the eight changed rows')
    args = parser.parse_args()
    base = load(OUT / 'bridge_fresh_raw.csv', METHODS[:2])
    changes = load(CHANGES, METHODS[2:]) if args.check else replay(base)
    if not args.check and not args.write:
        saved = load(CHANGES, METHODS[2:])
        if changes.keys() != saved.keys():
            raise ValueError('Replayed exceptions differ from the archive')
        for key in changes:
            np.testing.assert_allclose(changes[key], saved[key], rtol=0, atol=1e-7)
    report(base, changes)
    if args.write:
        with CHANGES.open('w', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(KEY + METHODS[2:])
            for key in sorted(changes):
                writer.writerow(key + changes[key])


if __name__ == '__main__':
    main()
