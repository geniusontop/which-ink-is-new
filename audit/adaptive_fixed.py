"""Paired Adaptive comparisons on screened DigiLeTs with fixed image scales.

Run python3 -m audit.adaptive_fixed after building the native libraries.
Use --check for offline verification against the archived scores. Only the
default run needs local DigiLeTs files. Every row runs camera_fit.predict on
the original pair of masks and the two observed triples. No reference path,
calibration factor or cropping label enters prediction.

The raw file stores frame errors. Controls are joined by writer, recording
and exact condition from the calibration, renderer and normalized archives.
The base fit is replayed on every observation as an independent pairing check.
The normalized clean panel is paired with the fixed-scale paired design at
the original sampling positions. Their physical units differ, so comparisons
between them use the common 99-pixel span only. Renderer groups overlap.
The 1,253 OpenCV renderer controls repeat the clean fixed-spacing panel.

Filter and prior are the filtering-only and sparse-completion-only ablations.
Points and all earlier diagnostic controls retain their original definitions.
In particular, Oracle uses clean addition labels in the base estimator.
New pixel counts refer to observed later-minus-earlier pixels before registration.
Each control gain subtracts Adaptive from that control. Unavailable comparisons
and intervals on descriptive subsets are blank.
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import cv2
import numpy as np

import bridge_fit
import camera_fit
from audit import calibration as cal, renderer
from examples import uniform
from stress import external
from stress.evaluate import RESULTS, verify
from stress.render import observations

RAW = cal.OUT / 'adaptive_fixed_raw.csv'
SUMMARY = cal.OUT / 'adaptive_fixed.csv'
SPEC = ('design', 'condition', 'engine', 'scale', 'displacement')
CONTROLS = ('edt', 'subtract', 'morph', 'oracle')
METHODS = ('points', 'base', 'repair', 'filter', 'prior', 'adaptive', *CONTROLS)
FLAGS = ('context_out', 'target_out', 'new_at_border', 'new_pixels')
NORM = ('normalized', 'clean', 'opencv', 99, 0)
PAIRED = ('paired', 'clean', 'opencv', 96, 0)
NATIVE = ('native', 'clean', 'opencv', 96, 0)
SPECS = ([(d, c, 'opencv', 96, 0) for d in cal.DESIGNS for c in cal.VIEWS]
         + [('renderer', 'clean', *s) for s in renderer.DESIGN] + [NORM])


def fingerprint():
    return sha256(Path(camera_fit.__file__).read_bytes()).hexdigest()


def spec(row):
    return (row['design'], row['condition'], *renderer.condition(row))


def archives():
    groups = {key: {} for key in SPECS}

    def add(key, row):
        idx = renderer.key(row)
        assert idx not in groups[key]
        groups[key][idx] = row

    for row in cal.read(cal.RAW):
        add((row['design'], row['condition'], 'opencv', 96, 0), row)
    for row in cal.read(renderer.RAW):
        add(('renderer', 'clean', *renderer.condition(row)), row)
    for row in cal.read(RESULTS / 'additional.csv'):
        if row['condition'] == 'clean':
            add(NORM, row)
    keys = groups[NATIVE].keys()
    assert len(keys) == 1253 and len({w for w, _ in keys}) == 21
    assert all(group.keys() == keys for group in groups.values())
    return groups


def views(w, j, strokes):
    for d, c, obs, target, ratio, *_ in cal.views(w, j, strokes):
        yield (d, c, 'opencv', 96, 0), obs, target, ratio
        if d == 'native' and c == 'clean':
            control = obs
            hidden = target
            native_ratio = ratio

    earlier, truth, left, right, width = renderer.native_geometry(w, j, strokes)
    np.testing.assert_array_equal(hidden, truth)
    for engine, scale, shift in renderer.DESIGN:
        zoom = scale / 96
        offset = renderer.displacement(w, j, shift)

        def image(p):
            return (p - renderer.CENTER) * zoom + renderer.CENTER + offset

        target = image(truth)
        l, r = (np.round(4 * image(p)) / 4 for p in (left, right))
        if engine == 'opencv':
            before, after = control[:2]
            np.testing.assert_array_equal(l, control[2])
            np.testing.assert_array_equal(r, control[3])
        else:
            radius = (width + 1) * zoom / 6
            before = renderer.sweep([image(p) for p in earlier], radius)
            after = before | renderer.sweep([target], radius)
        yield ('renderer', 'clean', engine, scale, shift), (before, after, l, r), target, native_ratio * zoom

    _, obs, target, _ = next(v for v in observations(w, j, strokes, True) if v[0] == 'clean')
    yield NORM, obs, target, 1.


def score(w, j, key, obs, target, ratio, ref, digest):
    before, after, left, right = obs
    adaptive = camera_fit.predict(*obs)
    base, _, repair = bridge_fit.stages(*obs)
    filtered, prior, full = camera_fit.variants(*obs, repaired=repair)
    np.testing.assert_array_equal(adaptive, full)
    new = after & ~before
    row = dict(writer=w, index=j, **dict(zip(SPEC, key)), ratio=ratio,
               context_out=renderer.outside(np.vstack([left, right])),
               target_out=renderer.outside(target),
               new_at_border=int(new[[0, -1]].any() or new[:, [0, -1]].any()),
               new_pixels=int(new.sum()), points=float(ref['points']))
    truth = uniform(target, 101)
    for name, path in zip(('base', 'repair', 'filter', 'prior', 'adaptive'),
                          (base, repair, filtered, prior, adaptive)):
        assert np.isfinite(path).all()
        np.testing.assert_array_equal(path[[0, -1]], [left[-1], right[0]])
        row[name] = cal.err(path, truth)
    row.update({k: ref.get(k, '') for k in CONTROLS})
    row['predictor_sha256'] = digest
    check_pair(row, ref, digest)
    return row


def check_pair(row, ref, digest):
    assert row['predictor_sha256'] == digest
    assert cal.equal(row['ratio'], float(ref.get('ratio', 1.)))
    for key, control in [('points', 'points'), ('base', 'proposed')]:
        assert cal.equal(row[key], float(ref[control])), (renderer.key(row), spec(row), key)
    for name in CONTROLS:
        assert row[name] == ref.get(name, '')
    if row['design'] == 'renderer':
        assert all(int(row[k]) == int(ref[k]) for k in FLAGS)
    assert all(int(row[k]) in (0, 1) for k in FLAGS[:-1])
    assert 0 <= int(row['new_pixels']) <= 128**2


def generate(archived):
    start = perf_counter()
    digest = fingerprint()
    rows = []
    for n, (w, j, strokes, selected) in enumerate(external.extra_jobs(), 1):
        assert selected
        for key, obs, target, ratio in views(w, j, strokes):
            rows.append(score(w, j, key, obs, target, ratio, archived[key][w, j], digest))
        if n % 100 == 0 or n == 1253:
            print(n, 'of 1253 records in', round(perf_counter()-start, 1), 's', flush=True)
    assert digest == fingerprint() and len(rows) == 1253 * len(SPECS)
    return rows


def validate(rows, archived):
    """Verify complete identities and pairing, including the repeated OpenCV view."""
    groups = {key: {} for key in SPECS}
    digest = fingerprint()
    for row in rows:
        key, idx = spec(row), renderer.key(row)
        group = groups[key]
        assert idx not in group, (key, idx)
        check_pair(row, archived[key][idx], digest)
        group[idx] = row
    for key, group in groups.items():
        assert group.keys() == archived[key].keys()
    # These are independently rerun duplicate observations, never pooled.
    repeated = groups[('renderer', 'clean', *renderer.DESIGN[0])]
    for idx, record in groups[NATIVE].items():
        for name in (*FLAGS, 'ratio', 'points', 'base', 'repair', 'filter', 'prior', 'adaptive'):
            assert cal.equal(repeated[idx][name], float(record[name])), (idx, name)
    bridge = {renderer.key(r): r for r in cal.read(cal.OUT / 'bridge_screened_raw.csv')
              if r['condition'] == 'clean'}
    assert bridge.keys() == groups[NORM].keys()
    for idx, row in groups[NORM].items():
        assert cal.equal(row['repair'], float(bridge[idx]['bridge']))
    cal.check_scale({i: {'ratio': r['ratio'], 'proposed': r['base']}
                     for i, r in groups[PAIRED].items()})
    return groups


def subsets(key, flags):
    """Use exactly the pre-existing renderer strata, with every out-of-view target retained."""
    all_rows = np.ones(len(flags['target_out']), dtype=bool)
    yield 'all', all_rows
    if key[0] != 'renderer' or (key[3] == 96 and not key[4]):
        return
    edge = flags['new_at_border'].astype(bool)
    visible = ~flags['context_out'].astype(bool)
    inside = ~flags['target_out'].astype(bool)
    yield 'context_in', visible
    yield 'context_out', ~visible
    yield 'border', edge
    yield 'border_context_in', edge & visible
    yield 'border_context_and_path_in', edge & visible & inside
    yield 'interior_context_in', ~edge & visible


def summaries(groups):
    """Gains are comparator minus Adaptive. Intervals are for full panels only.

    Each resample draws 21 whole writers with replacement and reweights by
    their recording counts. The common-scale contrast is fixed minus normalized
    using the separate draw seed of audit.scale, identical to the original test.
    """
    keys = sorted(groups[NATIVE])
    writers, ids = np.unique([w for w, _ in keys], return_inverse=True)
    assert len(writers) == 21 and len(keys) == 1253
    draws = np.random.default_rng(863041).integers(0, 21, size=(4000, 21))
    counts = np.bincount(ids)[draws].sum(axis=1)

    def bounds(x):
        means = np.bincount(ids, weights=x)[draws].sum(axis=1) / counts
        return np.quantile(means, [.025, .975])

    normalized = groups[NORM]
    for key, group in groups.items():
        def col(k):
            return np.array([float(group[idx][k]) for idx in keys])

        design = key[0]
        flags = {k: col(k).astype(int) for k in FLAGS}
        factors = {'frame': 1., 'common': col('ratio')}
        if design == 'renderer':
            factors['tablet96'] = key[3] / 96
        methods = METHODS if design in cal.DESIGNS else METHODS[:-len(CONTROLS)]
        scores = {k: col(k) for k in methods}
        for values in scores.values():
            assert np.isfinite(values).all() and values.min() >= 0

        for subset, keep in subsets(key, flags):
            if not keep.any():
                continue
            label = dict(zip(SPEC, key))
            label.update(subset=subset, n=int(keep.sum()), writers=len(np.unique(ids[keep])))
            label.update({k: int(flags[k][keep].sum()) for k in FLAGS[:-1]})
            label['blank_changes'] = int((flags['new_pixels'][keep] == 0).sum())
            for unit, factor in factors.items():
                a = (scores['adaptive'] / factor)[keep]
                full = subset == 'all'
                item = dict(**label, unit=unit)
                for k in METHODS:
                    stats = dict.fromkeys(('mean', 'median', 'p90', 'gt1', 'gt5',
                                           'gain', 'lo', 'hi'), '')
                    if k in scores:
                        y = (scores[k] / factor)[keep]
                        stats.update(mean=y.mean(), median=np.median(y), p90=np.quantile(y, .9),
                                     gt1=int((y > 1).sum()), gt5=int((y > 5).sum()),
                                     gain=(y-a).mean())
                        if full:
                            stats['lo'], stats['hi'] = bounds(y-a)
                    item.update({f'{k}_{name}': x for name, x in stats.items()})

                delta = (scores['repair'] / factor)[keep] - a
                item['better_than_repair'] = int((delta > 1e-7).sum())
                item['worse_than_repair'] = int((delta < -1e-7).sum())
                item['adaptive_mean_lo'], item['adaptive_mean_hi'] = bounds(a) if full else ('', '')
                item['scale_delta'] = item['scale_lo'] = item['scale_hi'] = ''
                if key == PAIRED and unit == 'common':
                    values = [(w, j, float(normalized[w, j]['adaptive']),
                               scores['adaptive'][i], a[i], flags['target_out'][i])
                              for i, (w, j) in enumerate(keys)]
                    comparison = cal.scale.analyze(values)
                    for name in ('delta', 'lo', 'hi'):
                        item['scale_' + name] = comparison[name]
                yield item


def check_summaries(report):
    """Check every archived comparison mean and the original group sizes."""
    calibration = {(r['design'], r['condition'], r['method']): r
                   for r in cal.read(cal.SUMMARY)}
    rendered = {(*renderer.condition(r), r['subset']): r for r in cal.read(renderer.SUMMARY)}
    for item in report:
        design, condition, engine, scale, displacement = spec(item)
        unit = item['unit']
        if design in cal.DESIGNS:
            original = 'raw' if unit == 'frame' else unit
            for method in cal.METHODS:
                expected = calibration[design, condition, method]
                k = 'base' if method == 'proposed' else method
                for statistic in ('mean', 'median', 'p90', 'gt5'):
                    assert cal.equal(expected[original+'_'+statistic], item[k+'_'+statistic])
        elif design == 'renderer':
            expected = rendered[engine, scale, displacement, item['subset']]
            for k in ('n', 'writers', *FLAGS[:-1], 'blank_changes'):
                assert int(expected[k]) == item[k]
            for k, name in (('points', 'points'), ('base', 'proposed')):
                assert cal.equal(expected[unit+'_'+name], item[k+'_mean'])
                assert cal.equal(expected[unit+'_'+name+'_gt5'], item[k+'_gt5'])
    assert len(report) == 2 * len(cal.DESIGNS) * len(cal.VIEWS) + 3 * len(rendered) + 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true',
                        help='check the archived identities, controls and paired summaries offline')
    args = parser.parse_args()
    verify()
    assert sha256(Path(external.__file__).read_bytes()).hexdigest() == external.LOCK.read_text().strip()
    cv2.setNumThreads(1)
    archived = archives()
    rows = cal.read(RAW) if args.check else generate(archived)
    report = list(summaries(validate(rows, archived)))
    check_summaries(report)
    if args.check:
        for row, saved in zip(report, cal.read(SUMMARY), strict=True):
            assert row.keys() == saved.keys()
            for k, value in row.items():
                assert cal.equal(saved[k], value), (spec(row), row['subset'], row['unit'], k)
    else:
        cal.write(RAW, rows)
        cal.write(SUMMARY, report)
    for r in report:
        if r['unit'] == 'frame' and r['subset'] == 'all':
            print(*spec(r), f"Points {r['points_mean']:.6f} Adaptive {r['adaptive_mean']:.6f}"
                  f" gain {r['points_gain']:.6f} [{r['points_lo']:.6f}, {r['points_hi']:.6f}]"
                  f" severe {r['points_gt5']} / {r['adaptive_gt5']}")
    print('Checked', len(rows), 'paired views including the repeated renderer control and',
          len(report), 'summary rows for 1,253 recordings.')


if __name__ == '__main__':
    main()
