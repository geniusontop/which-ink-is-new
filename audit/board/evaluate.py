"""Compare seven estimators on a whiteboard recording."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from audit.whiteboard import compare, errors
from .extract import ROOT, settings, intervals, annotations, normalize


def trials(symbol, track='tip', shared=False):
    folder = ROOT/symbol
    cfg = settings(symbol)
    prefix = 'shared_' if shared else ''
    positions = {k: normalize(xy, cfg) for k,xy in annotations(folder / (track+'.csv')).items()}
    for gap,(first,last) in intervals(cfg).items():
        def points(a,b):
            return np.array([positions[i] for i in range(a, b+1)])
        def image(i):
            raw = cv2.imread(str(folder/f'{prefix}{i}.png'), cv2.IMREAD_GRAYSCALE)
            if raw is None or raw.shape != (128,128) or not np.isin(raw,[0,255]).all():
                raise ValueError(f'Invalid ink mask for frame {i}')
            return raw > 0
        obs = image(first), image(last), points(first-2,first), points(last,last+2)
        paths, graph = compare(*obs)
        # Only request interior positions after all predictions have been computed.
        if gap == 'occluded':
            if any(i in positions for i in range(first+1,last)):
                raise ValueError('Unexpected annotations during hand occlusion')
            ref, scores = None, None
        else:
            ref = points(first,last)
            scores = errors(paths, ref)
        yield gap, obs, paths, graph, ref, scores


def rows(symbol):
    cfg = settings(symbol)
    for vis in (["standard","shared"] if "foreground" in cfg else ["standard"]):
        for track in ('tip','alt'):
            for gap, obs, paths, graph, ref, scores in trials(symbol,track,vis=="shared"):
                start,end = intervals(cfg)[gap]
                yield dict(visibility=vis,track=track, interval=gap, start=start, end=end,
                           **{k: '' if scores is None else format(scores[k],'.8f') for k in paths},
                           **graph)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("symbol")
    p.add_argument('--write', action='store_true', help='regenerate the per-interval scores')
    p.add_argument('--export', type=Path, help='save the inputs, recovered paths and available reference tracks')
    args=p.parse_args()
    result = list(rows(args.symbol))
    output = ROOT / args.symbol / 'scores.csv'
    if args.write:
        with output.open('w') as fp:
            writer = csv.DictWriter(fp, fieldnames=result[0].keys(),lineterminator='\n')
            writer.writeheader()
            writer.writerows(result)
    with output.open() as fp:
        prior = list(csv.DictReader(fp))
    for a,b in zip(result,prior,strict=True):
        for k,v in a.items():
            if str(v) != b[k] and (not b[k] or v == '' or not np.isclose(float(v),float(b[k]),rtol=0,atol=1e-6)):
                raise ValueError(f'Disagreement in {k} for {a["interval"]}')
        print(args.symbol,a['visibility'],a['track'],a['interval'],*(a[k] or '-' for k in ('line','cubic','local','global_fit','base','repair','camera')))
    if args.export:
        for gap,obs,paths,graph,ref,scores in trials(args.symbol):
            folder=args.export/gap
            folder.mkdir(exist_ok=True,parents=True)
            np.savez(folder/'input.npz', **dict(zip(('before','after','left','right'),obs)))
            if ref is not None:
                np.savetxt(folder/'reference.csv', ref, delimiter=',')
            (folder/'paths.json').write_text(json.dumps(dict(ordered_px=scores,graph=graph,
                                 paths={k:v.tolist() for k,v in paths.items()}),allow_nan=False)+'\n')


if __name__=='__main__':
    main()
