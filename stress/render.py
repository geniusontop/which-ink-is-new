"""Paired mask changes. Pressure is only available to the renderer."""

import cv2
import numpy as np
from examples import length, example, interp

CONDITIONS = ("standard", "clean", "pressure", "noise", "shift", "occlusion", "combined")
OFFSET = 8000


def jitter(obs, rng):
    def perturb(mask):
        x = cv2.GaussianBlur(mask.astype(float), (5, 5), 0.9)
        return x + rng.normal(0, 0.09, x.shape) >= 0.5

    b, a, left, right = obs
    return (
        perturb(b),
        perturb(a),
        left + rng.normal(0, 0.4, left.shape),
        right + rng.normal(0, 0.4, right.shape),
    )


def varying_ink(paths, base):
    # Interpolate pressure along each segment using the original thickness convention.
    canvas = np.zeros((384, 384), np.uint8)
    for xy, pr in paths:
        fine = np.rint((xy + 0.5) * 3 - 0.5).astype(np.int32)
        widths = np.clip(base + 2 * np.rint(5 * (np.clip(pr, 0, 1) - 0.45)), 4, 14).astype(int)
        if len(xy) == 1:
            cv2.circle(canvas, tuple(fine[0]), int(widths[0]) // 2, 255, -1)
        for k in range(len(xy) - 1):
            a, b = fine[k], fine[k + 1]
            start, end = int(widths[k]), int(widths[k + 1])
            n = 1 + abs(end - start) // 2
            if n == 1:
                cv2.line(canvas, tuple(a), tuple(b), 255, start, cv2.LINE_8)
            else:
                points = np.rint(np.linspace(a, b, n + 1)).astype(np.int32)
                for d in range(n):
                    cv2.line(
                        canvas,
                        tuple(points[d]),
                        tuple(points[d + 1]),
                        255,
                        start + (end - start) * d // (n - 1),
                        cv2.LINE_8,
                    )
    return cv2.resize(canvas, (128, 128), interpolation=cv2.INTER_AREA) >= 128


def pressure_masks(w, j, strokes, trace):
    # Replay exactly the geometry and random draws in the locked examples.example.
    rng = np.random.default_rng([801724, w + OFFSET, j])
    focus = int(np.argmax([length(q[:, :2]) for q in strokes]))
    raw = strokes[focus]
    angle = rng.uniform(-0.23, 0.23)
    c, s = np.cos(angle), np.sin(angle)
    matrix = np.array([[c, -s], [s, c]])
    y = raw[:, :2] @ matrix
    scale = 99 / np.ptp(y, axis=0).max()
    center = (y.min(axis=0) + y.max(axis=0)) * 0.5

    def xy(q):
        return (q[:, :2] @ matrix - center) * scale + 63.5

    x = xy(raw)
    size = length(x)
    gap = rng.uniform(0.35, 0.7) * size
    start = rng.uniform(8, size - gap - 8)
    end = start + gap
    thick = int(rng.choice([6, 8, 10]))
    dist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    prior = dist < start
    within = (dist > start) & (dist < end)
    ps, pe = np.interp([start, end], dist, raw[:, 2])
    assert np.allclose(interp(x, [start, end]), trace[[0, -1]], rtol=0, atol=1e-9)
    assert np.array_equal(trace[1:-1], x[within])
    prefix = [(xy(q), q[:, 2]) for q in strokes[:focus]]
    prefix.append((np.vstack([x[prior], trace[0]]), np.r_[raw[prior, 2], ps]))
    b = varying_ink(prefix, thick)
    a = b | varying_ink([(trace, np.r_[ps, raw[within, 2], pe])], thick)
    return b, a


def translate(b, dx, dy):
    t = np.array([[1, 0, dx], [0, 1, dy]], float)
    return cv2.warpAffine(
        b.astype(np.uint8), t, (128, 128), flags=cv2.INTER_NEAREST, borderValue=0
    ).astype(bool)


def observations(w, j, strokes, selected):
    clean, trace = example((w + OFFSET, j, [x[:, :2].copy() for x in strokes]))
    b, a, left, right = clean
    rng = np.random.default_rng([774511, w + OFFSET, j])
    noisy = rng.random() < 0.25
    perturbed = jitter(clean, rng) if noisy or selected else None
    yield "standard", perturbed if noisy else clean, trace, dict(noisy=int(noisy))
    if not selected:
        return
    yield "clean", clean, trace, dict(noisy=0)
    bp, ap = pressure_masks(w, j, strokes, trace)
    yield "pressure", (bp, ap, left, right), trace, dict(noisy=0)
    yield "noise", perturbed, trace, dict(noisy=1)
    variation = np.random.default_rng([761030, w, j])
    dx, dy = [(2, 0), (-2, 0), (0, 2), (0, -2)][variation.integers(4)]
    yield "shift", (translate(b, dx, dy), a, left, right), trace, dict(noisy=0)
    visible = np.argwhere(a & ~b)
    cy, cx = visible[variation.integers(len(visible))] if len(visible) else (64, 64)
    rows, cols = np.ogrid[:128, :128]
    keep = (rows - cy) ** 2 + (cols - cx) ** 2 > 8**2
    yield "occlusion", (b & keep, a & keep, left, right), trace, dict(noisy=0)
    rng = np.random.default_rng([774511, w + OFFSET, j])
    rng.random()
    mix = jitter((translate(bp, dx, dy), ap, left, right), rng)
    yield "combined", (mix[0] & keep, mix[1] & keep, *mix[2:]), trace, dict(noisy=1)
