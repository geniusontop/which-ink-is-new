"""Apply additional endpoint occlusions to the eight visible whiteboard gaps.

Run python3 -m audit.board.placements --check after make build. Use --write
to replace just the two placement tables. The main whiteboard results, tip
positions and camera-derived masks stay unchanged.

Each draw adds the same type of moving foreground as the tablet stress test,
using an independent stream [920731, 4, symbol, interval, placement] with
zero-based indices in the orders below. The baseline here is the observed
board mask, which may already be partly obscured. Keep every draw, including
those removing no visible pixels. Summary rows describe repeated perturbations
of one gap each. They are dependent observations from a single writer.
"""
import argparse
import csv

from audit.anchor_stress import DEFAULT, SEED, foreground
from audit.board.extract import ROOT, annotations, intervals, normalize, settings
from audit.whiteboard import compare, errors

import cv2
import numpy as np

SYMBOLS = ('infinity', 'star', 'triangle', 'eight')
INTERVALS = ('primary', 'additional')
METHODS = ('line', 'cubic', 'local', 'global_fit', 'base', 'repair', 'camera')
COUNT = 32


def cases():
    """Use only the standard masks and the initial tip annotation."""
    for si, symbol in enumerate(SYMBOLS):
        cfg = settings(symbol)
        pos = {i: normalize(p, cfg) for i, p in annotations(ROOT / symbol / 'tip.csv').items()}

        def mask(i):
            raw = cv2.imread(str(ROOT / symbol / f'{i}.png'), cv2.IMREAD_GRAYSCALE)
            if raw is None or raw.shape != (128, 128) or not np.isin(raw, [0, 255]).all():
                raise ValueError(f'Invalid mask for {symbol} frame {i}')
            return raw > 0

        for gi, interval in enumerate(INTERVALS):
            start, end = intervals(cfg)[interval]
            left = np.array([pos[i] for i in range(start-2, start+1)])
            right = np.array([pos[i] for i in range(end, end+3)])
            reference = np.array([pos[i] for i in range(start, end+1)])
            yield si, gi, start, end, mask(start), mask(end), left, right, reference


def score(case):
    si, gi, start, end, before, after, left, right, reference = case
    for placement in range(COUNT):
        rng = np.random.default_rng([SEED, 4, si, gi, placement])
        side = int(rng.choice([-1, 1]))
        angle, delta = np.deg2rad([rng.uniform(20, 80), rng.uniform(-15, 15)])
        scale = rng.uniform(.75, 1.25)
        b = before & ~foreground(left[-1], angle, scale, side)
        a = after & ~foreground(right[0], angle+delta, scale, side)
        paths, status = compare(b, a, left.copy(), right.copy())
        values = errors(paths, reference)
        if set(values) != set(METHODS) or any(not 0 <= v < np.inf for v in values.values()):
            raise ValueError(f'Invalid scores at {(si, gi, placement)}')
        yield dict(symbol=SYMBOLS[si], interval=INTERVALS[gi], start=start, end=end,
                   placement=placement, lost_before=int((before & ~b).sum()),
                   lost_after=int((after & ~a).sum()), global_status=status['status'],
                   local_status=status['local_status'], **{m: values[m] for m in METHODS})


def summarize(rows):
    for symbol in SYMBOLS:
        for interval in INTERVALS:
            part = [r for r in rows if (r['symbol'], r['interval']) == (symbol, interval)]
            if [r['placement'] for r in part] != list(range(COUNT)):
                raise ValueError(f'Missing or duplicated placements for {symbol} {interval}')
            row = dict(symbol=symbol, interval=interval, n=len(part),
                       unchanged=sum(r['lost_before'] + r['lost_after'] == 0 for r in part))
            for m in METHODS:
                x = np.array([r[m] for r in part])
                row[m + '_mean'] = float(x.mean())
                row[m + '_median'] = float(np.median(x))
                row[m + '_gt5'] = int((x > 5).sum())
            yield row


def table(path, rows, write):
    columns = list(rows[0])
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, columns, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns:
            raise ValueError(f'{path.name} has different columns')
        for n, (actual, saved) in enumerate(zip(rows, reader, strict=True), 2):
            if list(saved) != columns:
                raise ValueError(f'{path.name} row {n} has extra fields')
            for k, v in actual.items():
                if isinstance(v, float):
                    valid = np.isclose(v, float(saved[k]), rtol=0, atol=1e-6)
                else:
                    valid = str(v) == saved[k]
                if not valid:
                    raise ValueError(f'{path.name} row {n} differs in {k}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--write', action='store_true', help='rebuild both placement tables')
    mode.add_argument('--check', action='store_true', help='replay and check both tables (default)')
    args = parser.parse_args()
    rows = [row for case in cases() for row in score(case)]
    summary = list(summarize(rows))
    table(DEFAULT / 'placements.csv', rows, args.write)
    table(DEFAULT / 'placement_summary.csv', summary, args.write)
    print('Mean ordered errors in pixels, followed by counts above five pixels')
    for result in summary:
        print(result['symbol'], result['interval'],
              *(f"{m} {result[m+'_mean']:.3f} ({result[m+'_gt5']})" for m in METHODS))
    print('Verified', len(rows), 'placements across', len(summary), 'whiteboard intervals.')


if __name__ == '__main__':
    main()
