"""Offline replay of one preselected UJI character per test writer, clean and mixed.

Use --build only to regenerate the small derived sample from the UCI archive.
The source attribution, transformations and CC BY 4.0 terms are in README.md.
"""
import csv
import json
from pathlib import Path
import sys
import numpy as np

from audit.transfer_check import read, measurement, uji, test_views
from camera_fit import predict
from examples import uniform

SAMPLE=Path(__file__).with_name('sample.json')


def build():
    rows=[]
    for w,j,strokes in uji():
        # First repetition of one character, cycling through letters by writer ID.
        if j!=2*((w-1)%52):
            continue
        for c,(b,a,l,r),target in test_views(w,j,strokes):
            rows.append(dict(writer=w,index=j,condition=c,
                 masks=[np.packbits(mask).tobytes().hex() for mask in (b,a)],
                 left=l.tolist(),right=r.tolist(),target=target.tolist()))
    assert len(rows)==40
    SAMPLE.write_text(json.dumps(rows,separators=(',',':'))+'\n')


def mini():
    """Replay Adaptive and independently check the original footprint diagnostics."""
    records = json.loads(SAMPLE.read_text())
    base = {(int(r['writer']), int(r['index']), r['condition']): r for r in read('uji_raw')}
    expected = {}
    with (SAMPLE.parent / 'results' / 'adaptive_transfer_raw.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['collection'] == 'uji' and row['condition'] in ('clean', 'mixed'):
                key = int(row['writer']), int(row['index']), row['condition']
                assert key not in expected
                expected[key] = float(row['adaptive'])
    assert len(expected) == 2 * 2480 and len(records) == 40
    print('UJI mini benchmark  |  n  |  Adaptive mean (px)  |  errors over 5 px')
    for condition in ('clean', 'mixed'):
        errors = []
        writers = set()
        for r in records:
            if r['condition'] != condition:
                continue
            key = r['writer'], r['index'], condition
            writers.add(r['writer'])
            masks = [np.unpackbits(np.frombuffer(bytes.fromhex(value), np.uint8))
                     .reshape(128, 128).astype(bool) for value in r['masks']]
            obs = *masks, np.array(r['left']), np.array(r['right'])
            path = predict(*obs)
            np.testing.assert_array_equal(path[[0, -1]], [obs[2][-1], obs[3][0]])
            target = np.array(r['target'])
            error = np.linalg.norm(uniform(path, 101) - uniform(target, 101), axis=1).mean()
            np.testing.assert_allclose(error, expected.pop(key), atol=1e-7, rtol=0)
            errors.append(error)
            original = measurement(*key, obs, target)
            for field in ('error_px', 'curvature', 'length', 'ref_turn'):
                assert abs(original[field] - float(base[key][field])) < 1e-7
        assert len(errors) == len(writers) == 20
        print(f"{condition:19s} | 20  | {np.mean(errors):20.4f}  | "
              f"{np.count_nonzero(np.array(errors) > 5):16d}")


if __name__=='__main__':
    if '--build' in sys.argv:
        build()
    mini()
