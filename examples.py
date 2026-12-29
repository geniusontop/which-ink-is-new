"""Human pen demonstrations with one missing interval and rendered ink snapshots."""

from pathlib import Path
from zipfile import ZipFile

import hashlib
import urllib.request
import cv2
import numpy as np


cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SOURCES = {}


def archive(code):
    slug, fingerprint = SOURCES[code]
    DATA.mkdir(exist_ok=True)
    p = DATA / (code + ".zip")
    if not p.exists():
        blob = urllib.request.urlopen(
            "https://archive.ics.uci.edu/static/public/" + slug + ".zip", timeout=120
        ).read()
        assert hashlib.sha256(blob).hexdigest() == fingerprint
        p.write_bytes(blob)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == fingerprint
    return ZipFile(p)


def length(x):
    return np.linalg.norm(np.diff(x, axis=0), axis=1).sum()


def interp(x, distances):
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    return np.column_stack([np.interp(distances, lengths, c) for c in x.T])


def uniform(x, n):
    return interp(x, np.linspace(0, length(x), n))


def draw(strokes, scale, thickness):
    canvas = np.zeros((128 * scale, 128 * scale), np.uint8)
    for segment in strokes:
        p = np.rint((segment + 0.5) * scale - 0.5).astype(np.int32)
        if len(p) == 1:
            cv2.circle(canvas, tuple(p[0]), thickness // 2, 255, -1)
        else:
            cv2.polylines(canvas, [p], False, 255, thickness, lineType=cv2.LINE_8)
    return cv2.resize(canvas, (128, 128), interpolation=cv2.INTER_AREA)


def example(sample):
    w, j, strokes = sample
    rng = np.random.default_rng([801724, w, j])
    focus = int(np.argmax([length(x) for x in strokes]))
    raw = strokes[focus]
    angle = rng.uniform(-0.23, 0.23)
    c, s = np.cos(angle), np.sin(angle)
    matrix = np.array([[c, -s], [s, c]])
    x = raw @ matrix
    scale = 99 / np.ptp(x, axis=0).max()
    center = (x.min(axis=0) + x.max(axis=0)) * 0.5

    def normalize(points):
        return (points @ matrix - center) * scale + 63.5

    x = normalize(raw)
    size = length(x)
    # A single draw independent of labels, with 8 pixels of context at each end.
    gap = rng.uniform(0.35, 0.7) * size
    start = rng.uniform(8, size - gap - 8)
    end = start + gap
    left = interp(x, start + np.array([-6.0, -3.0, 0.0]))
    right = interp(x, end + np.array([0.0, 3.0, 6.0]))
    dist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    trace = np.vstack([left[-1], x[(dist > start) & (dist < end)], right[0]])
    prefix = np.vstack([x[dist < start], left[-1]])
    prior = [normalize(q) for q in strokes[:focus]] + [prefix]
    # Keep the prefix raster exactly the same in both snapshots.
    factor, thick = 3, int(rng.choice([6, 8, 10]))
    before = draw(prior, factor, thick)
    after = np.maximum(before, draw([trace], factor, thick))
    # Quantize the supplied context to quarter pixels.
    return (before >= 128, after >= 128, np.round(left * 4) / 4, np.round(right * 4) / 4), trace
