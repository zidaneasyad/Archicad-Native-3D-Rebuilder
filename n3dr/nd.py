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


def split_mesh(m):
    """Connected pieces of a trimesh mesh (faces sharing an edge), in order of their first face, small holes closed.
    Same as m.split(only_watertight=False), which needs networkx installed."""
    if not len(m.faces):
        return []
    return [_close_loops(p) for p in m.submesh(_groups(len(m.faces), np.asarray(m.face_adjacency).reshape(-1, 2)),
                                               append=False, repair=False)]


def mesh_pieces(v, faces):
    """(face count, min corner, max corner) of every connected piece of a triangle mesh; equal points are one point.
    Plain numpy: loading trimesh costs each worker process seconds."""
    _, same = np.unique(np.round(np.asarray(v) * 1e8).astype(np.int64), axis=0, return_inverse=True)
    F = same.ravel()[faces]
    E = np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    two = np.argsort(inv, kind="stable")
    two = two[cnt[inv[two]] == 2].reshape(-1, 2) // 3    # edges shared by exactly two faces
    P = np.asarray(v)[faces]
    return [(len(g), P[g].min((0, 1)), P[g].max((0, 1))) for g in _groups(len(F), two)]


def _groups(n, e):
    """Items 0 .. n-1 linked by the pairs e -> index array per connected group, in order of its first item."""
    lab = np.arange(n)
    while True:                                          # smallest face number spreads over each piece
        low = np.minimum(lab[e[:, 0]], lab[e[:, 1]])
        new = lab.copy()
        for c in (0, 1):
            np.minimum.at(new, lab[e[:, c]], low)
            np.minimum.at(new, e[:, c], low)
        new = new[new]
        if np.array_equal(new, lab):
            break
        lab = new
    order = np.argsort(lab, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(lab[order])) + 1)


def _close_loops(p):
    """Close simple open loops with a fan of faces (what trimesh's fill_holes does, without networkx)."""
    F = np.asarray(p.faces)
    if len(F) < 4 or p.is_watertight:
        return p
    E = F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, inv, cnt = np.unique(np.sort(E, axis=1), axis=0, return_inverse=True, return_counts=True)
    nxt, twice = {}, set()
    for a, b in E[cnt[inv.ravel()] == 1].tolist():       # edges with a face on one side only
        twice |= {a} & nxt.keys()
        nxt[a] = b
    new, seen = [], set()
    for a in nxt:
        loop, q = [], a
        while q in nxt and q not in seen and q not in twice:
            seen.add(q)
            loop.append(q)
            q = nxt[q]
        if len(loop) in (3, 4) and q == a:               # (bigger: an open skin, not a hole); faces run the other way
            new += [(loop[0], loop[i + 1], loop[i]) for i in range(1, len(loop) - 1)]
    return type(p)(p.vertices, np.vstack([F, new]), process=False) if new else p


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
