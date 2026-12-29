"""Derive two masks per interval from a fixed crop of the author's recording."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


def settings(symbol):
    return json.loads((ROOT/symbol/'clip.json').read_text())


def intervals(cfg):
    runs = cfg['runs']
    if len(runs) != 2 or not (0 <= runs[0][0] < runs[0][1] < runs[1][0] < runs[1][1] < cfg['frames']):
        raise ValueError('Expected two ordered visible runs bracketing a single occlusion')
    idx = max(range(len(runs)), key=lambda j: runs[j][1]-runs[j][0])
    pairs = {}
    for j, (a, b) in enumerate(runs):
        # Nearest frame with ties upward. Keep stationary turns inside a stroke.
        u, v = a + (b-a+2)//4, a + (3*(b-a)+2)//4
        if min(u-a, b-v) < 2 or v-u < 6:
            continue
        pairs['primary' if j == idx else 'additional'] = (u, v)
    pairs['occluded'] = tuple(cfg.get('edges', [runs[0][1], runs[1][0]]))
    return pairs


def annotations(path):
    return {int(i): np.array([x, y]) for i,x,y in np.loadtxt(path, delimiter=',', skiprows=1)}


def normalize(xy, cfg):
    x, y, side = cfg['crop']
    uv = (np.array(xy) - [x, y] + .5) * (128/side) - .5
    return np.stack([127 - uv[..., 1], uv[..., 0]], axis=-1)


def crop(frame, cfg):
    x, y, side = cfg['crop']
    return cv2.rotate(frame[y:y+side, x:x+side], cv2.ROTATE_90_CLOCKWISE)


def extract(frame, number, xy, cfg):
    b, _, r = cv2.split(frame.astype(np.int16))
    ink = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) < 150) & (b-r >= 6)
    for rectangle in cfg['exclude'][str(number)]:
        x, y, x1, y1 = (rectangle + [1024, 576])[:4]
        ink[y:y1, x:x1] = False
    # Suppress the visible nib with a three-source-pixel radius disk.
    y, x = np.ogrid[:frame.shape[0], :frame.shape[1]]
    ink[(x-xy[0])**2 + (y-xy[1])**2 <= 9] = False
    binary = crop(ink.astype(np.uint8), cfg)
    _, ids, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 24
    keep[0] = False
    return cv2.resize(keep[ids].astype(np.float32), (128,128), interpolation=cv2.INTER_AREA) >= .5


def frames(path, cfg):
    if hashlib.sha256(path.read_bytes()).hexdigest() != cfg['digest']:
        raise ValueError('Expected the original video')
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    try:
        for i in range(cfg['frames']):
            ok, frame = cap.read()
            if not ok or frame.shape != (576,1024,3):
                raise ValueError(f'Check frame {i} and video orientation')
            yield i, frame
    finally:
        cap.release()


def exclusion(cfg, margin=2):
    """Exploratory common visibility mask for the first recording only."""
    x,y,side = cfg['crop']
    block = {}
    for i, poly in cfg.get('foreground',{}).items():
        m = np.zeros((side,side),np.uint8)
        cv2.fillPoly(m, [np.int32(poly)-[x,y]], 1)
        block[int(i)] = cv2.dilate(m, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2*margin+1,2*margin+1)))
    return block


def write(symbol, path, out):
    cfg = settings(symbol)
    tips = annotations(ROOT/symbol/'tip.csv')
    block = exclusion(cfg)
    x,y,side = cfg['crop']
    partner = {i:j for a,b in intervals(cfg).values() for i,j in [(a,b),(b,a)]}
    if set(partner) != set(map(int,cfg['exclude'])):
        raise ValueError('Check boundary frame selection')
    out.mkdir(exist_ok=True,parents=True)
    for i, frame in frames(path, cfg):
        if i not in partner:
            continue
        for prefix in (['','shared_'] if block else ['']):
            if prefix:
                roi = frame[y:y+side, x:x+side]
                roi[(block[i] | block[partner[i]]) > 0] = 255
            mask = extract(frame, i, tips[i], cfg)
            if not cv2.imwrite(str(out/f'{prefix}{i}.png'), mask.astype(np.uint8)*255):
                raise OSError('Unable to write mask')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('symbol')
    p.add_argument('video', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    write(args.symbol, args.video, args.out)
