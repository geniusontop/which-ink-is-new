"""Paired stroke recovery on annotated whiteboard frames.

The original video and annotation files stay local. See whiteboard.md.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import bridge_fit
import camera_fit
from audit import traversal
from baselines import baselines
from examples import uniform, length


def read_frames(movie, indices):
    """Decode exactly the requested zero-based frames, including on interframe codecs."""
    wanted = set(indices)
    if not wanted or min(wanted) < 0:
        raise ValueError("Provide nonnegative frame numbers")
    stream = cv2.VideoCapture(str(movie))
    stream.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    frames = {}
    try:
        if not stream.isOpened():
            raise OSError(f"Cannot open {movie}")
        for i in range(max(wanted) + 1):
            if not stream.grab():
                raise OSError(f"Cannot decode frame {i}")
            if i in wanted:
                ok, frame = stream.retrieve()
                if not ok:
                    raise OSError(f"Cannot retrieve frame {i}")
                frames[i] = frame
    finally:
        stream.release()
    return frames


def compare(before, after, left, right):
    """Use only the two masks and six observed positions, never the hidden track."""
    for mask in (before, after):
        if mask.dtype != np.bool_ or mask.shape != (128, 128):
            raise ValueError("Each ink mask must be a Boolean 128 by 128 array")
    for xy in (left, right):
        if xy.shape != (3, 2) or not np.isfinite(xy).all() or np.any((xy < 0) | (xy > 127)):
            raise ValueError("Expected three in-frame (x, y) positions on each side")
    obs = before, after, left.astype(float), right.astype(float)
    simple = baselines(*obs)
    graphs, info = traversal.predict(*obs)
    base, _, repair = bridge_fit.stages(*obs)
    paths = dict(line=simple["line"], cubic=simple["cubic"], local=graphs[5],
                 global_fit=graphs[2], base=base, repair=repair,
                 camera=camera_fit.predict(*obs))
    for name, path in paths.items():
        if not np.isfinite(path).all() or not np.array_equal(path[[0, -1]], [left[-1], right[0]]):
            raise ValueError(f"Invalid path from {name}")
    return paths, dict(zip(traversal.INFO, info, strict=True))


def errors(paths, reference, *, endpoint_tolerance=1e-6):
    """Ordered mean distance in normalized pixels, using the paper's 101 samples."""
    if (reference.ndim != 2 or reference.shape[1] != 2 or len(reference) < 3
            or not np.isfinite(reference).all() or length(reference) <= 0):
        raise ValueError("Expected an observed nonstationary path including interior samples")
    target = uniform(reference, 101)
    scores = {}
    for name, path in paths.items():
        if not np.allclose(path[[0, -1]], reference[[0, -1]], rtol=0, atol=endpoint_tolerance):
            raise ValueError("Reference and observations disagree at the gap boundaries")
        scores[name] = float(np.linalg.norm(uniform(path, 101) - target, axis=1).mean())
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ with before, after, left and right")
    parser.add_argument("--reference", type=Path, help="Observed gap including endpoints, x,y CSV")
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as case:
        if set(case.files) != {"before", "after", "left", "right"}:
            parser.error("Keep reference coordinates separate from the four inputs")
        paths, status = compare(**case)
    scores = None
    if args.reference is not None:
        scores = errors(paths, np.loadtxt(args.reference, delimiter=",", ndmin=2))
    print(json.dumps(dict(ordered_px=scores, graph=status,
                          paths={name: p.tolist() for name, p in paths.items()}),
                     allow_nan=False))


if __name__ == "__main__":
    main()
