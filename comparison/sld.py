"""Run the authors' SLDvec pipeline in memory, followed by endpoint alignment."""

from functools import partial
from unittest.mock import patch
import random

import cv2
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
import torch

from SLDvec.fitting import fit_all_curves
from SLDvec.ordering import get_predictor, get_stroke_order
from SLDvec.preprocessing import binarize_image, potrace_vectorize
from SLDvec.skeleton import get_medial_axis

from examples import length, uniform


class Classifier:
    def __init__(self):
        torch.set_num_threads(1)
        torch.set_flush_denormal(True)
        with patch.object(torch, "load", partial(torch.load, map_location="cpu")):
            self.model = get_predictor()
        assert str(self.model.device) == "cpu"
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return self.model(x)


def curves(ink, model, seed, zoom=2):
    """SLDvec.run.run without the file and SVG I/O or progress threads."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    image = cv2.resize((~ink).astype(float), None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)
    binary, _ = binarize_image(image)
    outlines = potrace_vectorize(binary)
    _, g = get_medial_axis(outlines, multiple_lines=False)
    g = g.subgraph(max(nx.connected_components(g), key=len))
    node_lists, terminating = get_stroke_order(
        G=g, image=image, model=model, force_single_line=True
    )
    paths = fit_all_curves(g, terminating_node=terminating, node_lists=node_lists)
    # Potrace uses pixel corners, while our coordinate system uses centers.
    t = np.linspace(0.0, 1.0, 65)[:, None]
    weights = np.hstack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t**2 * (1 - t), t**3])
    return [(weights @ p).reshape(-1, 2) / zoom - 0.5 for p in paths if len(p)]


def segment_options(path, start, end):
    # Locate a range on either traversal using local minima of endpoint distance.
    p = uniform(path, max(3, 1 + round(3 * length(path))))

    def matches(anchor):
        d = np.linalg.norm(p - anchor, axis=1)
        ix = np.where((d <= np.r_[np.inf, d[:-1]]) & (d <= np.r_[d[1:], np.inf]))[0]
        ix = ix[d[ix] <= d.min() + 3]
        return ix[np.argsort(d[ix])[:4]]

    yield p
    yield p[::-1]
    for a in matches(start):
        for b in matches(end):
            if a != b:
                yield p[a : b + 1] if a < b else p[b : a + 1][::-1]
            if np.linalg.norm(p[0] - p[-1]) < 1.0:
                yield (
                    np.vstack((p[a:], p[: b + 1]))
                    if a >= b
                    else np.vstack((p[b:], p[: a + 1]))[::-1]
                )


def align(paths, before, after, left, right):
    start, end = left[-1], right[0]
    new = np.argwhere(after & ~before)[:, ::-1]
    best = None
    lowest = np.inf
    for path in paths:
        if not np.isfinite(path).all() or length(path) < 0.5:
            continue
        for p in segment_options(path, start, end):
            if len(p) < 2:
                continue
            # Score using only visible evidence. No use of latent path or length.
            dist = np.linalg.norm(start - p[0]) + np.linalg.norm(end - p[-1])
            missed = np.maximum(cKDTree(p).query(new)[0] - 2.0, 0.0).mean() if len(new) else 0.0
            cost = dist + 4 * missed + 0.002 * length(p)
            if cost < lowest:
                lowest = cost
                best = p.copy()
    if best is None:
        raise ValueError("No usable stroke")
    best[[0, -1]] = start, end
    return best
