"""Small stand-ins for the scipy calls N3DR uses (scipy is ~115 MB installed; these need ~1 MB).

Same results as scipy.ndimage / scipy.spatial for the way N3DR calls them (2D masks, default cross structure,
border value 0), checked against scipy on the test fixtures:
- binary_erosion / binary_dilation / binary_closing: numpy shifts.
- binary_fill_holes, label: background components via connected-components-3d (4-connected, like scipy's default).
- distance_transform_edt: `edt` (exact Euclidean distance transform).
- gaussian_filter: separable kernel, truncate 4.0, mode 'reflect' (numpy 'symmetric'), like scipy.
- KDTree: `pykdtree`, nearest neighbour only (k = 1).
- ConvexHull: 2D monotone chain, counter-clockwise vertices.
"""
from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------ morphology (cross structure, border 0)
def _neighbours(m: np.ndarray, fill: bool):
    p = np.pad(m, 1, constant_values=fill)
    return p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]


def binary_erosion(m, iterations: int = 1):
    m = np.asarray(m, bool)
    for _ in range(iterations):
        c, u, d, l, r = _neighbours(m, False)
        m = c & u & d & l & r
    return m


def binary_dilation(m, iterations: int = 1):
    m = np.asarray(m, bool)
    for _ in range(iterations):
        c, u, d, l, r = _neighbours(m, False)
        m = c | u | d | l | r
    return m


def binary_closing(m, iterations: int = 1):
    return binary_erosion(binary_dilation(m, iterations), iterations)


# ------------------------------------------------------------------ components
def label(m):
    """Label 4-connected True regions. Returns (labels, n); label numbers may differ from scipy's order."""
    import cc3d
    lab = cc3d.connected_components(np.ascontiguousarray(m, np.uint8), connectivity=4)
    return lab.astype(np.int32), int(lab.max())


def binary_fill_holes(m):
    """Fill background regions that do not touch the border (4-connected background, as scipy)."""
    m = np.asarray(m, bool)
    if m.size == 0:
        return m.copy()
    lab, n = label(~m)
    if n == 0:
        return m.copy()
    outside = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    keep = np.zeros(n + 1, bool)
    keep[outside] = True
    keep[0] = False
    return ~keep[lab]


# ------------------------------------------------------------------ distances, smoothing
def distance_transform_edt(m):
    """Euclidean distance from each True pixel to the nearest False pixel (False pixels get 0)."""
    import edt as _edt
    sq = _edt.edtsq(np.ascontiguousarray(m, np.uint8), black_border=False)   # whole numbers: exact in float32
    return np.sqrt(sq.astype(np.float64))                                      # float64 root, as scipy


def gaussian_filter(f, sigma: float):
    """Bit-identical to scipy.ndimage.gaussian_filter(f, sigma) (truncate 4, mode 'reflect'): same kernel formula and
    the same symmetric summation order. It must be exact, not just close: outlines are traced at the 0.5 level and
    pixels sitting exactly on 0.5 (round parts) flip with a last-digit difference."""
    f = np.asarray(f, np.float64)
    r = int(4.0 * float(sigma) + 0.5)
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 / (float(sigma) * float(sigma)) * x ** 2)
    k = k / k.sum()
    for ax in range(f.ndim):
        p = np.pad(f, [(r, r) if a == ax else (0, 0) for a in range(f.ndim)], mode="symmetric")
        n = f.shape[ax]
        tap = lambda o: p[(slice(None),) * ax + (slice(r + o, r + o + n),)]      # views, no copies
        out = tap(0) * k[r]
        for j in range(r, 0, -1):                       # outside in, as scipy's C loop
            t = tap(-j) + tap(j)
            t *= k[r - j]
            out += t
        f = out
    return f


# ------------------------------------------------------------------ spatial
class KDTree:
    """Nearest-neighbour tree; query(x) like scipy.spatial.cKDTree.query(x) with k = 1."""

    def __init__(self, data):
        from pykdtree.kdtree import KDTree as _KD
        self.data = np.ascontiguousarray(np.asarray(data, np.float64))
        if self.data.ndim == 1:
            self.data = self.data.reshape(-1, 1)
        self._t = _KD(self.data)

    def query(self, x):
        x = np.asarray(x, np.float64)
        single = x.ndim == 1
        X = np.ascontiguousarray(x.reshape(-1, self.data.shape[1]))
        d, i = self._t.query(X, k=1)
        d, i = np.asarray(d, np.float64), np.asarray(i, np.int64)
        return (float(d[0]), int(i[0])) if single else (d, i)


class ConvexHull:
    """2D convex hull; .vertices = indices into the points, counter-clockwise."""

    def __init__(self, points):
        P = np.asarray(points, np.float64)
        order = np.lexsort((P[:, 1], P[:, 0]))

        def cross(o, a, b):
            return (P[a, 0] - P[o, 0]) * (P[b, 1] - P[o, 1]) - (P[a, 1] - P[o, 1]) * (P[b, 0] - P[o, 0])

        lower, upper = [], []
        for i in order:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], i) <= 0:
                lower.pop()
            lower.append(int(i))
        for i in order[::-1]:
            while len(upper) >= 2 and cross(upper[-2], upper[-1], i) <= 0:
                upper.pop()
            upper.append(int(i))
        hull = lower[:-1] + upper[:-1]
        if len(hull) < 3:
            raise ValueError("degenerate hull")
        self.vertices = np.array(hull, np.int64)
