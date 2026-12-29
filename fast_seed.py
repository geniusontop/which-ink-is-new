"""Optional single-threaded replacement for the coverage seed in baselines.py.

Compile beside this file with
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared coverage.cpp -o _coverage.so
"""

import ctypes as C
from pathlib import Path

import numpy as np

_lib = C.CDLL(str(Path(__file__).resolve().with_name("_coverage.so")))
_native = _lib.coverage_seed
_native.argtypes = [
    C.c_void_p,
    C.c_void_p,
    C.c_int,
    C.c_int,
    C.c_void_p,
    C.c_void_p,
    C.c_void_p,
    C.c_int,
]
_native.restype = C.c_int


def coverage(before, after, left, right):
    """Return coverage after the baseline's binomial smoothing, or None.

    Inputs are the same two binary masks and context coordinates as baselines().
    The caller keeps its original handling of disconnected masks.
    """
    b = np.ascontiguousarray(before, dtype=np.bool_)
    a = np.ascontiguousarray(after, dtype=np.bool_)
    if a.ndim != 2 or b.shape != a.shape:
        raise ValueError("Expected two equally sized two-dimensional masks")
    h, w = a.shape
    if not a.size:
        return None
    if (h + 8) * (w + 8) > (2**31 - 1) // 16:
        raise ValueError("Mask too large for native pixel indices")
    l = np.ascontiguousarray(left, dtype=np.float64)
    r = np.ascontiguousarray(right, dtype=np.float64)
    if l.shape[1:] != (2,) or r.shape[1:] != (2,) or len(l) < 3 or len(r) < 3:
        raise ValueError("Expected at least three (x, y) points on each side")
    capacity = 2 * (h + w)
    while True:
        out = np.empty((capacity, 2), dtype=np.float64)
        n = _native(
            b.ctypes.data,
            a.ctypes.data,
            w,
            h,
            l.ctypes.data + 16 * (len(l) - 3),
            r.ctypes.data,
            out.ctypes.data,
            capacity,
        )
        if n < 0:
            if n == -1:
                raise ValueError("Invalid input or nonfinite endpoint context")
            raise MemoryError("Native graph allocation failed")
        if n == 0:
            return None
        if n <= capacity:
            return out[:n].copy()
        capacity = n
