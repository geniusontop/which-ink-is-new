"""Paired matched timings and geometric stresses, frozen estimator."""
from types import FunctionType
from pathlib import Path
from time import perf_counter_ns
import csv
import cv2
import numpy as np
from examples import example, uniform
from method import cloud_data, fast_fit, initialize, orders, predict
from stress.evaluate import jobs, paired_indices, RESULTS, verify
from stress.external import extra_jobs
from stress.render import observations, translate, OFFSET

OUT = Path(__file__).resolve().parent / "results"


def matched(before, after, left, right):
    b, a, seed, _ = initialize(before, after, left, right)
    return orders(seed, left, right, cloud_data(b, a), fast_fit, True)


def pair(obs, target, flip):
    truth = uniform(target, 101)
    row = {}
    for method in (("points", "proposed") if flip else ("proposed", "points")):
        f = matched if method == "points" else predict
        start = perf_counter_ns()
        path = f(*obs)
        row[method + "_ms"] = (perf_counter_ns() - start) * 1e-6
        row[method] = np.linalg.norm(uniform(path, 101) - truth, axis=1).mean()
    return row


def select(w):
    rng = np.random.default_rng([608041, w])
    return rng.choice(sorted(paired_indices(w)), 8, replace=False)


def render(w,j,strokes,side):
    # Keep frozen sampling logic, replacing its rasterizer only.
    scale = side / 128
    def draw(paths, factor, thickness):
        img = np.zeros((side*factor, side*factor), np.uint8)
        width = round(thickness * scale)
        for p in paths:
            v = np.rint((p+.5)*scale*factor-.5).astype(np.int32)
            if len(v) == 1:
                cv2.circle(img, tuple(v[0]), width//2, 255, -1)
            else:
                cv2.polylines(img, [v], False, 255, width)
        return cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)
    sample = FunctionType(example.__code__, dict(example.__globals__, draw=draw))
    obs, gt = sample((w+OFFSET,j,[p[:,:2] for p in strokes]))
    return (*obs[:2], *((p+.5)*scale-.5 for p in obs[2:])),gt


def changes(strokes, w, j, obs, gt):
    b,a,l,r = obs
    base,target = render(w,j,strokes,128)
    assert np.array_equal(gt,target) and all(np.array_equal(x,y) for x,y in zip(base,obs))
    yield "clean", obs, 1
    for side in (64,256):
        native,t = render(w,j,strokes,side)
        assert np.array_equal(t,gt)
        yield f"native{side}", native, side/128
        resize = lambda p: cv2.resize(p.astype(float), (128,128), interpolation=cv2.INTER_AREA)>=.5
        yield f"resized{side}", (resize(native[0]),resize(native[1]),l,r), 1
    rng = np.random.default_rng([760132, w, j])
    dx,dy = [(1,0),(-1,0),(0,1),(0,-1)][rng.integers(4)]
    for step in (4,6):
        yield f"shift{step}", (translate(b,dx*step,dy*step),a,l,r), 1
    sign = rng.choice([-1,1])
    for angle in (2,5):
        rot = cv2.getRotationMatrix2D((63.5,63.5), sign*angle, 1)
        z = cv2.warpAffine(b.astype(np.uint8),rot,(128,128),flags=cv2.INTER_NEAREST)
        yield f"rotate{angle}", (z.astype(bool),a,l,r), 1
    yield "tracks", (b,a,l+rng.normal(0,1.5,l.shape),r+rng.normal(0,1.5,r.shape)), 1
    src = np.float32([[0,0],[127,0],[0,127],[127,127]])
    dst = np.float32([[8,4],[119,4],[0,127],[127,127]])
    warp = cv2.getPerspectiveTransform(src,dst)
    z = cv2.warpPerspective(b.astype(np.uint8),warp,(128,128),flags=cv2.INTER_NEAREST)
    yield "trapezoid", (z.astype(bool),a,l,r), 1


def run(study, source, recordings):
    rows = {}
    with (RESULTS / source).open() as f:
        for r in csv.DictReader(f):
            rows[int(r["writer"]),int(r["index"]),r["condition"]] = r
    out = OUT / (study + ".csv")
    n = 0
    with out.with_suffix(".partial").open("w",newline="") as f:
        for w,j,strokes,paired in recordings:
            if not paired or (study == "main" and j not in select(w)):
                continue
            for name, obs, gt, _ in observations(w,j,strokes,True):
                variants = [(name,obs,1)]
                if name == "clean" and study == "main":
                    variants = changes(strokes,w,j,obs,gt)
                for c, x, scale in variants:
                    row = dict(writer=w,index=j,condition=c)
                    row.update(pair(x,(gt+.5)*scale-.5,n%2))
                    for m in ("points","proposed"):
                        row[m] /= scale
                        if c == name:
                            assert abs(float(rows[w,j,c][m])-row[m]) < 1e-7
                    if not n:
                        output = csv.DictWriter(f,fieldnames=row,lineterminator="\n")
                        output.writeheader()
                    output.writerow(row)
                    n += 1
                    if n%1500 == 0:
                        print(study,n,flush=True)
    assert n == (65*8*17 if study=="main" else 1253*7)
    out.with_suffix(".partial").replace(out)


if __name__ == "__main__":
    verify()
    OUT.mkdir(exist_ok=True)
    run("main","raw.csv",jobs())
    run("additional","additional.csv",extra_jobs())
