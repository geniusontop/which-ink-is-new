"""Pinned official SLDvec inference adapter for the transfer comparison."""

import hashlib
import sys
import time
import numpy as np
from pathlib import Path
from examples import uniform, length
from method import reconcile

MODEL = "0f92225feadbc2ed0051b476b19ea39632c39e2926b5cf0740a085a8e69add0d"
model = None


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def init_sld():
    global model
    from SLDvec.constant import MODEL_PATH
    from comparison.sld import Classifier

    assert sha(Path(MODEL_PATH)) == MODEL
    model = Classifier()


def score(obs, target, name, seed):
    b, a, left, right = obs
    status = "ok"
    calls = 0
    t = time.perf_counter()
    assert name == "sld"
    from comparison.sld import align, curves

    assert model is not None
    model.calls = 0
    b, a = reconcile(b, a)
    try:
        p = align(curves(a, model, seed), b, a, left, right)
        if not np.isfinite(p).all():
            raise ValueError("invalid path")
    except Exception as exc:
        status = type(exc).__name__
        print("SLD exception", seed, repr(exc), file=sys.stderr, flush=True)
        p = np.vstack((left[-1], right[0]))
    calls = model.calls
    elapsed = (time.perf_counter() - t) * 1000
    err = np.linalg.norm(uniform(p, 101) - uniform(target, 101), axis=1).mean()
    rel = abs(length(p) / length(target) - 1)
    assert np.isfinite(err + rel)
    return {
        name: err,
        name + "_status": status,
        name + "_ms": elapsed,
        name + "_length": rel,
        name + "_calls": calls,
    }
