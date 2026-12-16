"""Stage 2 DESCRIBE, the CAD lens (docs/ENGINE.md sections 3 and 5).

A part is read as three silhouettes (PLAN / FRONT / SIDE) in the part's own frame, and each silhouette outline is
reduced to lines and arcs only (Archicad's vocabulary). Detail below `min_feature` (5 mm) is dropped.
Units: metres. Sil = {mask, lo (u, v), res}; Loop = {"segs": [...], "concave": [[u, v], ...]}.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from n3dr.dense import _raster, fit_loop  # noqa: F401  (_raster kept as the reference raster)

MAX_PX = 3000          # long side of any silhouette mask
SNAP_DEG = 1.0
VIEWS = {"PLAN": (0, 1), "FRONT": (0, 2), "SIDE": (1, 2)}   # frame axes of (u, v)


# ------------------------------------------------------------------ frame
def _min_rect_yaw(P):
    """Yaw (rad, in [-45, 45) deg) of the minimum-area rectangle around 2D points P."""
    from n3dr.nd import ConvexHull
    try:
        H = P[ConvexHull(P).vertices]
    except Exception:
        return 0.0
    e = np.diff(np.vstack([H, H[:1]]), axis=0)
    ang = np.unique(np.round(np.mod(np.arctan2(e[:, 1], e[:, 0]), np.pi / 2), 9))
    best, by = np.inf, 0.0
    for a in ang:
        c, s = np.cos(a), np.sin(a)
        q = H @ np.array([[c, -s], [s, c]])
        area = np.ptp(q[:, 0]) * np.ptp(q[:, 1])
        if area < best - 1e-12:
            best, by = area, a
    return (by + np.pi / 4) % (np.pi / 2) - np.pi / 4


def frame_of(V):
    """{"o", "x", "y", "z"}: z = world up, x/y = OBB yaw of the plan points (snapped to world within 1 deg),
    origin = min corner of V in the frame."""
    V = np.asarray(V, float)
    yaw = _min_rect_yaw(V[:, :2])
    if abs(yaw) < np.radians(SNAP_DEG):
        yaw = 0.0
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    y = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    z = np.array([0.0, 0.0, 1.0])
    R = np.stack([x, y, z])
    lo = (V @ R.T).min(0)
    o = lo @ R
    return {"o": o.tolist(), "x": x.tolist(), "y": y.tolist(), "z": z.tolist()}


def to_frame(V, frame):
    R = np.stack([frame["x"], frame["y"], frame["z"]])
    return (np.asarray(V, float) - np.asarray(frame["o"])) @ R.T


# ------------------------------------------------------------------ silhouettes
def _polys_idx(polys):
    return [(p["vertexIds"] if isinstance(p, dict) else p) for p in polys]


def _raster_polys(Q, polys, res, lo, shape):
    """Raster n-gons (PIL, even-odd, outline included so edge-on faces still mark their edge)."""
    from PIL import Image, ImageDraw
    img = Image.new("L", (shape[1], shape[0]), 0)
    dr = ImageDraw.Draw(img)
    px = [tuple(q) for q in ((Q - lo) / res).tolist()]
    for ids in polys:
        if len(ids) < 3:
            continue
        dr.polygon([px[i] for i in ids], fill=255, outline=255)
    return np.array(img) > 0


def _clean_mask(raw, res, min_feature):
    """Fill rasterisation pinholes; real through-holes stay. Outline-only meshes (no solid interior) are closed
    <= 18 mm and filled, like dense.plan_silhouette."""
    from n3dr import nd as ndimage
    if raw.sum() == 0:
        return raw
    if ndimage.binary_erosion(raw, iterations=2).sum() < 0.2 * raw.sum():
        it = max(1, int(round(0.009 / res)))
        return ndimage.binary_fill_holes(ndimage.binary_closing(raw, iterations=it)) | raw
    lab, n = ndimage.label(~raw)
    if n <= 1:
        return raw
    sizes = np.bincount(lab.ravel())
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    tiny = (min_feature / res) ** 2                   # a hole smaller than 5 x 5 mm is not a hole
    fill = np.zeros(n + 1, bool)
    for k in range(1, n + 1):
        if k not in border and sizes[k] < tiny:
            fill[k] = True
    return raw | fill[lab]


def silhouettes(V, polys, frame, res=0.001, min_feature=0.005):
    """{"PLAN","FRONT","SIDE": {"mask","lo","res"}} of the part's own polygons, in the part frame."""
    Q = to_frame(V, frame)
    ids = _polys_idx(polys)
    out = {}
    for name, (iu, iv) in VIEWS.items():
        P = Q[:, [iu, iv]]
        ext = np.ptp(P, axis=0)
        r = max(res, float(ext.max()) / MAX_PX)
        lo = P.min(0) - 3 * r
        shape = (int(np.ceil(ext[1] / r)) + 7, int(np.ceil(ext[0] / r)) + 7)
        raw = _raster_polys(P, ids, r, lo, shape)
        out[name] = {"mask": _clean_mask(raw, r, min_feature), "lo": (float(lo[0]), float(lo[1])), "res": float(r)}
    return out


# ------------------------------------------------------------------ outline -> lines + arcs
def _mask_polygons(sil, min_feature):
    """Mask -> list of shapely polygons (u, v metres), detail < min_feature dropped, corners kept sharp."""
    from contourpy import contour_generator
    from n3dr import nd as ndimage
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    res, lo = sil["res"], np.array(sil["lo"])
    f = ndimage.gaussian_filter(sil["mask"].astype(float), 0.7)
    polys = []
    for line in contour_generator(z=f).lines(0.5):
        if len(line) >= 4:
            pg = Polygon(line * res + lo)
            if pg.is_valid and pg.area > 4e-6:
                polys.append(pg)
    # the raster includes the polygon outline: contour sits ~0.5 px outside the true edge; undo it (holes grow)
    polys = [q for g in polys for q in getattr(g.buffer(-0.5 * res, join_style=2, mitre_limit=4), "geoms",
                                                [g.buffer(-0.5 * res, join_style=2, mitre_limit=4)])
             if not q.is_empty and q.geom_type == "Polygon" and q.area > 4e-6]   # a pinch splits, never drops
    polys.sort(key=lambda g: -g.area)
    out = []                                           # even-odd: holes inside outers
    for g in polys:
        for i, o in enumerate(out):
            if o.contains(g.representative_point()):
                out[i] = o.difference(g)
                break
        else:
            out.append(g)
    M = min_feature / 2
    clean = []
    for g in out:
        m = min(M, 0.3 * 2 * g.area / max(g.length, 1e-9))
        g = g.buffer(m, join_style=2, mitre_limit=4).buffer(-2 * m, join_style=2, mitre_limit=4).buffer(
            m, join_style=2, mitre_limit=4)
        for q in getattr(g, "geoms", [g]):
            if not q.is_empty and q.area > 4e-6:
                clean.append(q)
    merged = unary_union(clean) if clean else None
    if merged is None:
        return []
    return [q for q in getattr(merged, "geoms", [merged]) if q.geom_type == "Polygon"]


def _arc_centre(a, b, sweep):
    a, b = np.asarray(a), np.asarray(b)
    d = np.linalg.norm(b - a)
    m = (a + b) / 2
    nl = np.array([-(b - a)[1], (b - a)[0]]) / max(d, 1e-12)
    h = (d / 2) / np.tan(sweep / 2)
    c = m + nl * h
    r = d / (2 * abs(np.sin(sweep / 2)))
    return c, float(r)


DP_TOL = 0.0005        # Douglas-Peucker tolerance (0.5 mm) before primitives are read
SHORT_EDGE = 0.003     # edges shorter than this are collapsed (corner chamfers from the pixel contour)
ARC_RMS = 0.0007       # circle-fit rms accepted as an arc
ARC_MIN_SWEEP = np.radians(12)
ARC_MAX_TURN = np.radians(65)


def _circle_fit(P):
    """Algebraic (Kasa) circle fit -> (centre, r, rms)."""
    P = np.asarray(P, float)
    m = P.mean(0)
    Q = P - m
    A = np.c_[2 * Q, np.ones(len(Q))]
    b = (Q ** 2).sum(1)
    try:
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
    except Exception:
        return m, 0.0, np.inf
    c = sol[:2]
    r = float(np.sqrt(max(sol[2] + c @ c, 0)))
    rms = float(np.sqrt(np.mean((np.linalg.norm(Q - c, axis=1) - r) ** 2)))
    return c + m, r, rms


def _isect(p0, d0, p1, d1):
    den = d0[0] * d1[1] - d0[1] * d1[0]
    if abs(den) < 1e-9:
        return None
    t = ((p1[0] - p0[0]) * d1[1] - (p1[1] - p0[1]) * d1[0]) / den
    return p0 + d0 * t


def _dp_vertices(P):
    """Indices of a Douglas-Peucker simplification of closed ring P (corners survive, arcs become chords)."""
    from shapely.geometry import LinearRing
    S = LinearRing(P).simplify(DP_TOL, preserve_topology=False)
    key = {q: i for i, q in enumerate(map(tuple, P.tolist()))}      # simplify keeps original points, bit for bit
    idx = []
    for x, y in list(S.coords)[:-1]:
        i = key.get((x, y))
        if i is not None:
            idx.append(i)
    return sorted(set(idx))


def _collapse_short(V):
    """Collapse edges < SHORT_EDGE: both ends replaced by the intersection of the neighbouring edges."""
    V = [np.array(v) for v in V]
    changed = True
    while changed and len(V) > 3:
        changed = False
        n = len(V)
        for i in range(n):
            a, b = V[i], V[(i + 1) % n]
            if np.linalg.norm(b - a) < SHORT_EDGE:
                p, q = V[(i - 1) % n], V[(i + 2) % n]
                d0, d1 = a - p, q - b
                x = _isect(p, d0, b, d1)
                mid = (a + b) / 2
                if x is None or np.linalg.norm(x - mid) > 4 * SHORT_EDGE:
                    x = mid
                j = (i + 1) % n
                V[i] = x
                V.pop(j)
                changed = True
                break
    return V


def _turns(V):
    n = len(V)
    t = np.zeros(n)
    for i in range(n):
        d0 = V[i] - V[i - 1]
        d1 = V[(i + 1) % n] - V[i]
        t[i] = np.arctan2(d0[0] * d1[1] - d0[1] * d1[0], d0 @ d1)
    return t


def _loop_from_ring(coords):
    """Closed ring -> Loop: DP vertices, short edges collapsed, runs of same-sign turning read as circle arcs."""
    P = np.array(coords, float)
    if np.allclose(P[0], P[-1]):
        P = P[:-1]
    Pn = np.roll(P, -1, axis=0)                           # densify to 1 mm so fits see real samples
    num = np.maximum(1, np.ceil(np.linalg.norm(Pn - P, axis=1) / 0.001).astype(int))
    P = np.vstack([a[None] if m == 1 else np.linspace(a, b, m, endpoint=False) for a, b, m in zip(P, Pn, num)])
    # whole ring is one circle?
    c, r, rms = _circle_fit(P)
    if r > 0.004 and rms < ARC_RMS and np.ptp(P, axis=0).min() > 1.2 * 0.004:
        th = np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0])
        a = c + r * np.array([np.cos(th[0]), np.sin(th[0])])
        b = c - r * np.array([np.cos(th[0]), np.sin(th[0])])
        segs = [{"t": "arc", "a": a.tolist(), "b": b.tolist(), "c": c.tolist(), "r": r, "sweep": float(np.pi)},
                {"t": "arc", "a": b.tolist(), "b": a.tolist(), "c": c.tolist(), "r": r, "sweep": float(np.pi)}]
        area = np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]) / 2
        if area < 0:                                    # clockwise ring (hole): arcs run CW
            for s_ in segs:
                s_["sweep"] = -np.pi
        return {"segs": segs, "concave": []}
    idx = _dp_vertices(P)
    if len(idx) < 3:
        idx = list(np.linspace(0, len(P) - 1, 4, dtype=int))
    V = _collapse_short([P[i] for i in idx])
    # map collapsed vertices back to the nearest contour point index for arc fitting
    from n3dr.nd import KDTree as cKDTree
    tree = cKDTree(P)
    vi = [int(tree.query(v)[1]) for v in V]
    n = len(V)
    t = _turns(V)
    L = np.array([np.linalg.norm(V[(i + 1) % n] - V[i]) for i in range(n)])      # edge i: V[i] -> V[i+1]
    sgn = np.sign(t) * (np.abs(t) > np.radians(3)) * (np.abs(t) < ARC_MAX_TURN)
    NP = len(P)

    def span_pts(lo_e, hi_e):
        a_i, b_i = vi[lo_e % n], vi[(hi_e + 1) % n]
        k = (b_i - a_i) % NP
        return P[(a_i + np.arange(k + 1)) % NP]

    def fit(lo_e, hi_e):
        if hi_e - lo_e + 1 >= n:
            return None
        pts = span_pts(lo_e, hi_e)
        if len(pts) < 5:
            return None
        c, r, rms = _circle_fit(pts)
        return (c, r, rms) if (0.002 < r < 20 and rms < ARC_RMS) else None

    arcs = []                                           # (first edge, last edge, c, r, sweep, a, b)
    covered = set()
    for i0 in range(n):                                 # seed: two consecutive same-sign turn vertices = 3 edges
        if sgn[i0] == 0 or sgn[(i0 + 1) % n] != sgn[i0]:
            continue
        lo_e, hi_e = i0 - 1, i0 + 1
        if any((e % n) in covered for e in (lo_e, hi_e, i0)):
            continue
        cf = fit(lo_e, hi_e)
        if cf is None:
            continue
        s_ = int(sgn[i0])
        grow = True
        while grow:
            grow = False
            for side in (-1, 1):
                e = lo_e - 1 if side < 0 else hi_e + 1
                if (e % n) in covered or hi_e - lo_e + 2 >= n:
                    continue
                tj = t[lo_e % n] if side < 0 else t[(hi_e + 1) % n]         # junction vertex being absorbed
                if np.sign(tj) == -s_ and abs(tj) > np.radians(8):
                    continue
                nl, nh = (lo_e - 1, hi_e) if side < 0 else (lo_e, hi_e + 1)
                c2 = fit(nl, nh)
                if c2 is not None:
                    lo_e, hi_e, cf, grow = nl, nh, c2, True
        c, r, _ = cf
        a_i, b_i = vi[lo_e % n], vi[(hi_e + 1) % n]
        va = c + r * (P[a_i] - c) / np.linalg.norm(P[a_i] - c)
        vb = c + r * (P[b_i] - c) / np.linalg.norm(P[b_i] - c)
        ang = np.arctan2((vb - c)[1], (vb - c)[0]) - np.arctan2((va - c)[1], (va - c)[0])
        sweep = (ang % (2 * np.pi)) if s_ > 0 else -((-ang) % (2 * np.pi))
        if abs(sweep) < ARC_MIN_SWEEP:
            continue
        arcs.append((lo_e, hi_e, c, r, sweep, va, vb))
        covered |= {e % n for e in range(lo_e, hi_e + 1)}
    # build segments: walk edges, arcs replace their edge span
    arc_start = {a[0] % n: a for a in arcs}
    arc_cover = set()
    for a in arcs:
        for e in range(a[0], a[1] + 1):
            arc_cover.add(e % n)
    segs = []
    e = 0
    # start at an edge not inside an arc (or at an arc start)
    if arcs and len(arc_cover) == n:
        e = arcs[0][0] % n
    else:
        e = next((k for k in range(n) if k not in arc_cover), 0)
    pos = V[e % n].copy() if e not in arc_start else arc_start[e][5]
    k, cnt = e, 0
    first = None
    while cnt < n:
        if k % n in arc_start and (k % n) in arc_start:
            a = arc_start[k % n]
            span = a[1] - a[0] + 1
            segs.append({"t": "arc", "a": list(map(float, a[5])), "b": list(map(float, a[6])), "c": list(map(float, a[2])),
                         "r": float(a[3]), "sweep": float(a[4])})
            k += span
            cnt += span
        else:
            segs.append({"t": "line", "a": V[k % n].tolist(), "b": V[(k + 1) % n].tolist()})
            k += 1
            cnt += 1
    # join: make each segment start where the previous ended (arc endpoints win)
    m = len(segs)
    for i in range(m):
        cur, nxt = segs[i], segs[(i + 1) % m]
        if cur["t"] == "line" and nxt["t"] == "arc":
            cur["b"] = list(nxt["a"])
        elif cur["t"] == "arc" and nxt["t"] == "line":
            nxt["a"] = list(cur["b"])
        elif cur["t"] == "line" and nxt["t"] == "line":
            nxt["a"] = list(cur["b"])
        else:
            nxt["a"] = list(cur["b"])
    segs = [s for s in segs if s["t"] == "arc" or np.linalg.norm(np.array(s["b"]) - np.array(s["a"])) > 1e-6]
    return {"segs": segs, "concave": _concave(segs)}


def _tan(s, end):
    a, b = np.array(s["a"]), np.array(s["b"])
    if s["t"] == "line":
        d = b - a
        return d / max(np.linalg.norm(d), 1e-12)
    p = np.array(s["b"] if end else s["a"]) - np.array(s["c"])
    t = np.sign(s["sweep"]) * np.array([-p[1], p[0]])
    return t / max(np.linalg.norm(t), 1e-12)


def _concave(segs, thr=np.radians(10)):
    """Corners where the material (on the left of travel) turns away: right turns > 10 deg, plus where an arc meets
    a different tangent. Loops are oriented material-left (outer CCW, holes CW)."""
    out = []
    n = len(segs)
    for i in range(n):
        t0, t1 = _tan(segs[i], True), _tan(segs[(i + 1) % n], False)
        cr = t0[0] * t1[1] - t0[1] * t1[0]
        ang = np.arctan2(cr, float(t0 @ t1))
        if ang < -thr:
            out.append(list(map(float, segs[i]["b"])))
    return out


# ------------------------------------------------------------------ fillet snap (L9 doubt applied to arcs)
SNAP_LINE_MIN = 0.008      # a straight run this long is a real edge of the shape
SNAP_AXIS_DEG = 1.0        # long lines within this of the frame axes are snapped onto them
FILLET_MIN_R = 0.005       # below this a rounded corner is detail (L7): sharp corner
SNAP_TURN_MIN = np.radians(3)
SNAP_TURN_MAX = np.radians(150)


def _dense_ring(coords, step=0.0005):
    P = np.array(coords, float)
    if np.allclose(P[0], P[-1]):
        P = P[:-1]
    Pn = np.roll(P, -1, axis=0)
    return np.vstack([np.linspace(a, b, max(1, int(np.ceil(np.linalg.norm(b - a) / step))), endpoint=False)
                      for a, b in zip(P, Pn)])


def _seg_len(s):
    if s["t"] == "line":
        return float(np.linalg.norm(np.subtract(s["b"], s["a"])))
    return abs(s["sweep"]) * s["r"]


def _seg_dist(E, A, B):
    AB = B - A
    L2 = float(AB @ AB)
    t = np.clip(((E - A) @ AB) / L2, 0, 1) if L2 > 1e-18 else np.zeros(len(E))
    return np.linalg.norm(E - (A + t[:, None] * AB), axis=1)


def _fillet_dist(E, X, d0, d1, th, r, w):
    """Distance of points E to: line 0 (w back from the corner X) -> tangent fillet r (turn th) -> line 1."""
    tl = r * np.tan(abs(th) / 2)
    TA, TB = X - d0 * tl, X + d1 * tl
    L = max(w, tl)
    d = np.minimum(_seg_dist(E, X - d0 * L, TA), _seg_dist(E, TB, X + d1 * L))
    if r > 0:
        c = TA + np.array([-d0[1], d0[0]]) * np.sign(th) * r
        a0 = np.arctan2(TA[1] - c[1], TA[0] - c[0])
        rel = ((np.arctan2(E[:, 1] - c[1], E[:, 0] - c[0]) - a0) * np.sign(th)) % (2 * np.pi)
        inside = rel <= abs(th)
        da = np.abs(np.linalg.norm(E - c, axis=1) - r)
        d = np.where(inside, np.minimum(d, da), d)
    return d


def _fillet_curve(X, d0, d1, th, r, w, step=0.0005):
    """Polyline: along line 0 up to the tangent point, the tangent fillet of radius r, then along line 1 (w each way)."""
    tl = r * np.tan(abs(th) / 2)
    TA, TB = X - d0 * tl, X + d1 * tl
    n0 = np.array([-d0[1], d0[0]]) * np.sign(th)
    pts = [np.linspace(X - d0 * max(w, tl), TA, max(2, int(max(w, tl) / step)))]
    if r > 0:
        c = TA + n0 * r
        a0 = np.arctan2(*(TA - c)[::-1])
        t = a0 + np.linspace(0, th, max(3, int(abs(th) * r / step)))
        pts.append(c + r * np.c_[np.cos(t), np.sin(t)])
    pts.append(np.linspace(TB, X + d1 * max(w, tl), max(2, int(max(w, tl) / step))))
    return np.vstack(pts), TA, TB


def snap_loop(loop, ring, res=0.001):
    """Fillet snap: between two long straight runs, whatever the fitter left (a short / long arc, chords, a step) is
    replaced by ONE tangent fillet whose sweep is the exact turn between the two lines and whose radius is the best
    fit to the mask contour (`ring`, same orientation as the loop), rounded to 1 mm; r < 5 mm -> sharp corner.
    A middle line whose removal lets one fillet explain the whole corner is absorbed (a corner split in two partial
    arcs). A corner the fillet cannot explain within max(2 mm, 2.5 px) keeps the fitter's segments.
    Long lines within 1 deg of the frame axes are snapped onto them. Returns a new Loop."""
    from n3dr.nd import KDTree as cKDTree
    segs = [dict(s) for s in loop["segs"]]
    n = len(segs)
    long = [i for i, s in enumerate(segs) if s["t"] == "line" and _seg_len(s) >= SNAP_LINE_MIN]
    if len(long) < 2 or len(ring) < 8:
        return loop
    tol = max(0.002, 2.5 * res)
    R = np.asarray(ring, float)
    NR = len(R)
    tree = cKDTree(R)
    L = {}
    for i in long:                                       # infinite lines (mid point, unit dir), axis-snapped
        a, b = np.array(segs[i]["a"]), np.array(segs[i]["b"])
        d = (b - a) / np.linalg.norm(b - a)
        ang = np.degrees(np.arctan2(d[1], d[0]))
        q = round(ang / 90.0) * 90.0
        if abs(ang - q) <= SNAP_AXIS_DEG:
            d = np.array([np.cos(np.radians(q)), np.sin(np.radians(q))])
            d[np.abs(d) < 1e-12] = 0.0
        L[i] = ((a + b) / 2, d, a, b)

    def isect(i, j):
        p0, d0 = L[i][0], L[i][1]
        p1, d1 = L[j][0], L[j][1]
        den = d0[0] * d1[1] - d0[1] * d1[0]
        if abs(den) < 1e-9:
            return None
        t = ((p1[0] - p0[0]) * d1[1] - (p1[1] - p0[1]) * d1[0]) / den
        return p0 + d0 * t

    proj = lambda i, p: L[i][0] + L[i][1] * float((np.asarray(p) - L[i][0]) @ L[i][1])
    turn = lambda i, j: float(np.arctan2(L[i][1][0] * L[j][1][1] - L[i][1][1] * L[j][1][0], L[i][1] @ L[j][1]))

    def X_of(i, j):
        return isect(i, j) if SNAP_TURN_MIN <= abs(turn(i, j)) <= SNAP_TURN_MAX else None

    def span(i, lg):
        k = lg.index(i)
        pv, nx = lg[k - 1], lg[(k + 1) % len(lg)]
        s0 = X_of(pv, i)
        e0 = X_of(i, nx)
        s0 = proj(i, L[i][2]) if s0 is None else s0
        e0 = proj(i, L[i][3]) if e0 is None else e0
        return float((e0 - s0) @ L[i][1])

    def cap(i, j):
        """Antiparallel long lines joined by a round end: one exact semicircle, r = half their spacing,
        slid along the lines to fit the contour."""
        d0 = L[i][1]
        nl = np.array([-d0[1], d0[0]])
        w = float((L[j][0] - L[i][0]) @ nl)
        sg = np.sign(w)
        r = abs(w) / 2
        if r < FILLET_MIN_R / 2:
            return None
        Pe, Ps = np.asarray(segs[i]["b"]), np.asarray(segs[j]["a"])
        ia, ib = int(tree.query(Pe)[1]), int(tree.query(Ps)[1])
        kk = (ib - ia) % NR
        if kk < 3 or kk > NR / 2:
            return None
        E = R[(ia + np.arange(kk + 1)) % NR]
        base = proj(i, Pe)
        reg_len = sum(_seg_len(segs[z]) for z in region(i, j))
        if reg_len > 1.5 * np.pi * r + 0.004:             # the lines are not joined by a round end
            return None
        best = None
        span_ = min(r, 0.005)
        for sl in np.arange(-span_, span_ + 1e-9, 0.00025):
            TA = base + d0 * sl
            c = TA + sg * nl * r
            TB = c + sg * nl * r
            d = np.minimum(_seg_dist(E, TA - d0 * 0.004, TA), _seg_dist(E, TB, TB - d0 * 0.004))
            rel = ((np.arctan2(E[:, 1] - c[1], E[:, 0] - c[0]) - np.arctan2(*(TA - c)[::-1])) * sg) % (2 * np.pi)
            d = np.where(rel <= np.pi, np.minimum(d, np.abs(np.linalg.norm(E - c, axis=1) - r)), d)
            sc = float(np.mean(d ** 2))
            if best is None or sc < best[0]:
                best = (sc, TA, c, float(d.max()))
        _, TA, c, dmax = best
        if dmax > tol:
            return None
        return {"mode": "fillet", "r": float(r), "TA": TA, "TB": c + sg * nl * r, "th": float(sg * np.pi)}

    def region(i, j):
        return [(i + 1 + q) % n for q in range((j - i - 1) % n)]

    def fit(i, j, lg, allow_cap=True):
        """Best tangent fillet at the corner of long lines i -> j, or None (keep the fitter's segments).
        A corner the fitter left without an arc stays sharp when the sharp corner explains the contour within
        tolerance; otherwise (or when it fitted an arc) r is fitted around the estimate from the corner gap."""
        X = X_of(i, j)
        si, sj = span(i, lg), span(j, lg)
        if X is None and allow_cap and abs(turn(i, j)) > np.radians(170) and si > 0 and sj > 0:
            return cap(i, j)
        if X is None or si <= 0 or sj <= 0:
            return None
        d0, d1, th = L[i][1], L[j][1], turn(i, j)
        tmax = 0.5 * min(si, sj)
        rmax = tmax / np.tan(abs(th) / 2)
        k_gap = 1 / np.cos(abs(th) / 2) - 1               # corner-to-arc-midpoint gap = r * k_gap
        dX = float(tree.query(X)[0])
        r_est = min(dX / max(k_gap, 1e-6), rmax)
        tl_est = r_est * np.tan(abs(th) / 2)
        w = min(0.95 * min(si, sj), max(1.5 * tl_est, tl_est + 0.004, 0.004))
        ia, ib = int(tree.query(X - d0 * w)[1]), int(tree.query(X + d1 * w)[1])
        kk = (ib - ia) % NR
        if kk < 3 or kk > NR / 2:
            return None
        E = R[(ia + np.arange(kk + 1)) % NR]
        had_arc = any(segs[q]["t"] == "arc" for q in region(i, j))
        d_sharp = float(_fillet_dist(E, X, d0, d1, th, 0.0, w).max())
        if not had_arc and d_sharp <= tol:
            return {"mode": "sharp", "r": 0.0, "TA": X, "TB": X, "th": th}
        rs = np.unique(np.round(np.clip(np.r_[np.linspace(0.5, 1.5, 41) * r_est], 0, rmax), 4))
        best = None
        for r in rs:
            if r <= 0:
                continue
            dist = _fillet_dist(E, X, d0, d1, th, r, w)
            sc = float(np.mean(dist ** 2))
            if best is None or sc < best[0]:
                best = (sc, r)
        if best is None:
            return None
        r = min(round(best[1] * 1000) / 1000, rmax)
        if r < FILLET_MIN_R:                             # detail below 5 mm: a sharp corner, if that explains it
            r = 0.0
        dmax = float(_fillet_dist(E, X, d0, d1, th, r, w).max())
        if dmax > tol:
            return None
        tl = r * np.tan(abs(th) / 2)
        return {"mode": "fillet" if r > 0 else "sharp", "r": float(r), "TA": X - d0 * tl, "TB": X + d1 * tl,
                "th": th}

    # absorb middle lines that are part of one rounded corner: a fitter split (an arc next to them) or chords /
    # a zigzag much shorter than the two lines they join; up to 3 in a row, longest run first
    changed = True
    while changed and len(long) > 3:
        changed = False
        for k in range(len(long)):
            for q in (3, 2, 1):
                if len(long) - q < 3:
                    continue
                i = long[k]
                mids = [long[(k + 1 + x) % len(long)] for x in range(q)]
                j = long[(k + q + 1) % len(long)]
                lim = 0.4 * min(_seg_len(segs[i]), _seg_len(segs[j]))
                near_arc = any(segs[z]["t"] == "arc" for z in region(i, j))
                if not all(_seg_len(segs[m]) < lim for m in mids) and not (q == 1 and near_arc):
                    continue
                lg = [x for x in long if x not in mids]
                f = fit(i, j, lg, allow_cap=False)
                if f is not None and (f["mode"] == "fillet" or q > 1 or not near_arc):
                    long = lg
                    changed = True
                    break
            if changed:
                break
    corners = []
    for k, i in enumerate(long):
        j = long[(k + 1) % len(long)]
        reg = [(i + 1 + q) % n for q in range((j - i - 1) % n)]
        c = {"i": i, "j": j, "reg": reg, "mode": "keep"}
        f = fit(i, j, long)
        if f is not None:
            c.update(f)
        corners.append(c)
    if not any(c["mode"] != "keep" for c in corners):
        return loop
    cin = {c["j"]: c for c in corners}
    cout = {c["i"]: c for c in corners}

    def entry(i):                                        # where line i starts
        c = cin[i]
        return c["TB"] if c["mode"] != "keep" else proj(i, L[i][2])

    def exit_(i):
        c = cout[i]
        return c["TA"] if c["mode"] != "keep" else proj(i, L[i][3])

    out = []
    for c in corners:
        i = c["i"]
        out.append({"t": "line", "a": list(map(float, entry(i))), "b": list(map(float, exit_(i)))})
        if c["mode"] == "fillet":
            d0 = L[i][1]
            cc = np.asarray(c["TA"]) + np.array([-d0[1], d0[0]]) * np.sign(c["th"]) * c["r"]
            out.append({"t": "arc", "a": list(map(float, c["TA"])), "b": list(map(float, c["TB"])),
                        "c": list(map(float, cc)), "r": c["r"], "sweep": float(c["th"]), "snap": True})
        elif c["mode"] == "keep":
            rs = [dict(segs[q]) for q in c["reg"]]
            if rs:
                rs[0]["a"] = list(map(float, exit_(i)))
                rs[-1]["b"] = list(map(float, entry(c["j"])))
                out += rs
            elif np.linalg.norm(exit_(i) - entry(c["j"])) > 1e-6:
                out.append({"t": "line", "a": list(map(float, exit_(i))), "b": list(map(float, entry(c["j"])))})
    out = [s for s in out if s["t"] == "arc" or np.linalg.norm(np.subtract(s["b"], s["a"])) > 1e-6]
    new = {"segs": out, "concave": _concave(out)}
    try:                                                 # sanity: same shape, valid ring
        from shapely.geometry import Polygon
        A, B = Polygon(sample_loop(loop)), Polygon(sample_loop(new))
        if not B.is_valid or abs(B.area - A.area) > 0.03 * A.area + 2e-6:
            return loop
    except Exception:
        return loop
    return new


def _rot(v, a):
    c, s_ = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]])


def _ang(u, v):
    return float(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v))


def _tangents(s):
    """(start, end) unit tangents of a segment."""
    a, b = np.array(s["a"]), np.array(s["b"])
    d = (b - a) / max(np.linalg.norm(b - a), 1e-12)
    if s["t"] == "line":
        return d, d
    return _rot(d, -s["sweep"] / 2), _rot(d, s["sweep"] / 2)


def snap_end_arcs(loop, ring, res=0.001, axis_tol=np.radians(25), tan_tol=np.radians(20)):
    """One-sided arcs (a band end: line -> arc -> square cap corner): the arc keeps the tangent point on its long
    line, its free end tangent is snapped to the nearest frame axis (within 25 deg) and the radius is refit to the
    contour. A short (< 5 mm) line between the arc and its long line is fit noise and is absorbed."""
    from n3dr.nd import KDTree as cKDTree
    segs = [dict(x) for x in loop["segs"]]
    R = np.asarray(ring, float)
    NR = len(R)
    if NR < 8 or not any(x["t"] == "arc" for x in segs):
        return loop
    tree = cKDTree(R)
    tol = max(0.002, 2.5 * res)
    is_long = lambda x: x["t"] == "line" and _seg_len(x) >= SNAP_LINE_MIN
    is_short = lambda x: x["t"] == "line" and _seg_len(x) < 0.005
    changed = False
    k = 0
    while k < len(segs):
        n = len(segs)
        s_ = segs[k]
        if s_["t"] != "arc" or abs(s_["sweep"]) > SNAP_TURN_MAX:
            k += 1
            continue
        ts, te = _tangents(s_)
        pv, nx = segs[(k - 1) % n], segs[(k + 1) % n]
        nx2 = segs[(k + 2) % n]
        pv2 = segs[(k - 2) % n]
        start_long = pv if is_long(pv) else (pv2 if is_short(pv) and is_long(pv2) else None)
        start_ok = start_long is not None and abs(_ang(_tangents(start_long)[1], ts)) <= tan_tol
        end_long = nx if is_long(nx) else (nx2 if is_short(nx) and is_long(nx2) else None)
        end_ok = end_long is not None and abs(_ang(te, _tangents(end_long)[0])) <= tan_tol
        if start_ok == end_ok:                           # both: a two-sided fillet (snap_loop); none: free arc
            k += 1
            continue
        sg = np.sign(s_["sweep"])
        if start_ok:
            d0 = _tangents(start_long)[1]
            P0 = np.array(start_long["b"])
            q = round(np.degrees(np.arctan2(te[1], te[0])) / 90.0) * 90.0
            tq = np.array([np.cos(np.radians(q)), np.sin(np.radians(q))])
            if abs(_ang(te, tq)) > axis_tol:
                k += 1
                continue
            th = _ang(d0, tq)
            if np.sign(th) != sg or abs(th) < SNAP_TURN_MIN:
                k += 1
                continue
            ia, ib = int(tree.query(P0)[1]), int(tree.query(s_["b"])[1])
        else:
            d1 = _tangents(end_long)[0]
            P1 = np.array(end_long["a"])
            q = round(np.degrees(np.arctan2(ts[1], ts[0])) / 90.0) * 90.0
            tq = np.array([np.cos(np.radians(q)), np.sin(np.radians(q))])
            if abs(_ang(ts, tq)) > axis_tol:
                k += 1
                continue
            th = _ang(tq, d1)
            if np.sign(th) != sg or abs(th) < SNAP_TURN_MIN:
                k += 1
                continue
            ia, ib = int(tree.query(s_["a"])[1]), int(tree.query(P1)[1])
        kk = (ib - ia) % NR
        if kk < 3 or kk > NR / 2:
            k += 1
            continue
        E = R[(ia + np.arange(kk + 1)) % NR]
        cr = lambda u, v: float(u[0] * v[1] - u[1] * v[0])
        skip = None                                      # a < 5 mm line on the free side is absorbed too
        if start_ok:                                     # tangent point slides on line pv; free end on nx's line
            dL, L0 = d0, np.array(start_long["a"])
            other = nx
            if is_short(nx) and nx2["t"] == "line":
                other, skip = nx2, (k + 1) % n
        else:                                            # tangent point slides on end_long; free end on pv's line
            dL, L0 = d1, np.array(end_long["a"])
            other = pv
            if is_short(pv) and pv2["t"] == "line":
                other, skip = pv2, (k - 1) % n
        other = other if other["t"] == "line" else None
        Q, e_ = None, None
        if other is not None:
            e_ = np.subtract(other["b"], other["a"])
            e_ = e_ / max(np.linalg.norm(e_), 1e-12)
            Q = np.array(other["b"] if start_ok else other["a"])
        par_r = None                                     # free end on a line parallel to the tangent line:
        if Q is not None and abs(cr(dL, e_)) < 0.2:      # the spacing fixes r, the fit picks the tangent point
            nl = np.array([-dL[1], dL[0]])
            c1 = sg * np.array([-dL[1], dL[0]])
            off1 = c1 + _rot(-c1, th if start_ok else -th)
            den = float(off1 @ nl)
            dist_q = float((Q - L0) @ nl)
            par_r = dist_q / den if abs(den) > 1e-6 and dist_q / den > 0 else None
            Q = None
        Lmax = float(np.linalg.norm(np.subtract((start_long if start_ok else end_long)["b"],
                                                (start_long if start_ok else end_long)["a"])))

        def geom(r, slide=0.0):
            c_rel = sg * r * np.array([-dL[1], dL[0]])
            off = c_rel + _rot(-c_rel, th if start_ok else -th)
            if Q is None:
                T = (P0 if start_ok else P1) + slide * dL
            else:
                s_t = -cr(L0 - Q + off, e_) / cr(dL, e_)
                if not (0.0 < s_t < Lmax + 0.002) if start_ok else not (-0.002 < s_t < Lmax):
                    return None
                T = L0 + s_t * dL
            return T, T + c_rel, T + off            # tangent point, centre, free end

        best = None
        if par_r is not None:
            pr = round(par_r * 1000) / 1000
            trials = [(pr, sl) for sl in np.arange(-0.5 * pr, 0.5 * pr + 1e-9, 0.0005)]
        else:
            trials = [(r, 0.0) for r in np.arange(max(0.001, 0.5 * s_["r"]), 1.5 * s_["r"] + 1e-9, 0.0005)]
        for r, sl in trials:
            g = geom(r, sl)
            if g is None:
                continue
            T, c, F = g
            a0 = np.arctan2(*((T if start_ok else F) - c)[::-1])
            t = a0 + np.linspace(0, th, max(3, int(abs(th) * r / 0.0005)))
            C = c + r * np.c_[np.cos(t), np.sin(t)]
            rel = (np.arctan2(E[:, 1] - c[1], E[:, 0] - c[0]) - t[0]) * sg % (2 * np.pi)
            Ein = E[rel <= abs(th) + 1e-6]                # evidence inside the arc's own sector only
            if len(Ein) < 0.3 * len(E) or len(Ein) < 3:
                continue
            dist = cKDTree(C).query(Ein)[0]
            sc = float(np.mean(dist ** 2))
            if best is None or sc < best[0]:
                best = (sc, r, float(dist.max()), sl)
        if best is None:
            k += 1
            continue
        _, r, dmax, sl = best
        r = round(r * 1000) / 1000
        g = geom(r, sl) if r > 0 else None
        if dmax > tol + 0.0005 or g is None:
            k += 1
            continue
        T, c, F = g
        A_, B_ = (T, F) if start_ok else (F, T)
        segs[k] = {"t": "arc", "a": list(map(float, A_)), "b": list(map(float, B_)), "c": list(map(float, c)),
                   "r": float(r), "sweep": float(th), "snap": True}
        def setp(i, key, p):
            segs[i % n][key] = list(map(float, p))

        def kill(i, p):                                  # absorbed short line: degenerate, filtered below
            segs[i % n] = {"t": "line", "a": list(map(float, p)), "b": list(map(float, p))}

        if start_ok:
            if start_long is not pv:
                kill(k - 1, T)
                setp(k - 2, "b", T)
            else:
                setp(k - 1, "b", T)
            if skip is None:
                setp(k + 1, "a", F)
            else:
                kill(k + 1, F)
                setp(k + 2, "a", F)
        else:
            if end_long is not nx:
                kill(k + 1, T)
                setp(k + 2, "a", T)
            else:
                setp(k + 1, "a", T)
            if skip is None:
                setp(k - 1, "b", F)
            else:
                kill(k - 1, F)
                setp(k - 2, "b", F)
        changed = True
        k += 1
    if not changed:
        return loop
    segs = [x for x in segs if x["t"] == "arc" or np.linalg.norm(np.subtract(x["b"], x["a"])) > 1e-6]
    new = {"segs": segs, "concave": _concave(segs)}
    try:
        from shapely.geometry import Polygon
        A, B = Polygon(sample_loop(loop)), Polygon(sample_loop(new))
        if not B.is_valid or abs(B.area - A.area) > 0.03 * A.area + 2e-6:
            return loop
    except Exception:
        return loop
    return new


def _unit_mid(s):
    c, a = np.array(s["c"]), np.array(s["a"])
    t = np.arctan2(*(a - c)[::-1]) + s["sweep"] / 2
    return np.array([np.cos(t), np.sin(t)])


def outline(sil, min_feature=0.005, snap=True):
    """[{"outer": Loop, "holes": [Loop]}] in frame (u, v) metres. snap: fillet snap on every loop (snap_loop)."""
    from shapely.geometry import polygon as _sp
    res = []
    for g in _mask_polygons(sil, min_feature):
        g = _sp.orient(g, 1.0)                          # outer CCW, holes CW
        outer = _loop_from_ring(g.exterior.coords)
        holes = [(_loop_from_ring(h.coords), h.coords) for h in g.interiors if len(h.coords) >= 4]
        if snap:
            ro = _dense_ring(g.exterior.coords)
            outer = snap_end_arcs(snap_loop(outer, ro, sil["res"]), ro, sil["res"])
            holes = [snap_end_arcs(snap_loop(h, rh, sil["res"]), rh, sil["res"])
                     for h, rh in ((h, _dense_ring(hc)) for h, hc in holes)]
        else:
            holes = [h for h, _ in holes]
        res.append({"outer": outer, "holes": holes})
    return res


# ------------------------------------------------------------------ compare helpers
def sample_loop(loop, step=0.001):
    """Loop -> (n, 2) points spaced ~step along its lines and arcs."""
    pts = []
    for s in loop["segs"]:
        a, b = np.array(s["a"]), np.array(s["b"])
        if s["t"] == "line":
            n = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
            pts.append(np.linspace(a, b, n)[:-1])
        else:
            c = np.array(s["c"])
            a0 = np.arctan2(*(a - c)[::-1])
            n = max(2, int(np.ceil(abs(s["sweep"]) * s["r"] / step)) + 1)
            t = a0 + np.linspace(0, s["sweep"], n)[:-1]
            pts.append(c + s["r"] * np.c_[np.cos(t), np.sin(t)])
    return np.vstack(pts) if pts else np.zeros((0, 2))


def predict_mask(items, like_sil):
    """Rasterise outline items ([{"outer","holes"}]) onto the grid of like_sil. Returns bool mask."""
    from PIL import Image, ImageDraw
    mask = like_sil["mask"]
    img = Image.new("L", (mask.shape[1], mask.shape[0]), 0)
    dr = ImageDraw.Draw(img)
    lo, res = np.array(like_sil["lo"]), like_sil["res"]

    def poly(loop, fill):
        P = (sample_loop(loop, max(res, 0.0005)) - lo) / res
        if len(P) >= 3:
            dr.polygon([(float(x), float(y)) for x, y in P], fill=fill, outline=fill)
    for it in items:
        poly(it["outer"], 255)
        for h in it["holes"]:
            poly(h, 0)
    return np.array(img) > 0


def iou(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def edge_mm(loop_a, loop_b):
    """Mean symmetric outline distance (mm), both sampled at 1 mm. Loops, or lists of Loops."""
    from n3dr.nd import KDTree as cKDTree
    la = [loop_a] if "segs" in loop_a else loop_a
    lb = [loop_b] if "segs" in loop_b else loop_b
    A = np.vstack([sample_loop(l) for l in la])
    B = np.vstack([sample_loop(l) for l in lb])
    if not len(A) or not len(B):
        return float("inf")
    da = cKDTree(B).query(A)[0]
    db = cKDTree(A).query(B)[0]
    return float((da.mean() + db.mean()) / 2 * 1000)


def mask_edge_mm(items, sil):
    """Mean distance (mm) from fitted outline to the mask's own pixel boundary (accuracy check)."""
    from n3dr import nd as ndimage
    from n3dr.nd import KDTree as cKDTree
    m = sil["mask"]
    bd = m & ~ndimage.binary_erosion(m)
    ij = np.argwhere(bd)
    B = np.c_[ij[:, 1], ij[:, 0]] * sil["res"] + np.array(sil["lo"])
    loops = [it["outer"] for it in items] + [h for it in items for h in it["holes"]]
    A = np.vstack([sample_loop(l) for l in loops]) if loops else np.zeros((0, 2))
    if not len(A) or not len(B):
        return float("nan"), float("nan")
    da = cKDTree(B).query(A)[0] * 1000
    return float(da.mean()), float(da.max())


# ------------------------------------------------------------------ describe a part
def describe(V, polys, res=0.001, min_feature=0.005):
    fr = frame_of(V)
    sils = silhouettes(V, polys, fr, res, min_feature)
    views = {}
    for k, s in sils.items():
        t0 = time.time()
        items = outline(s, min_feature)
        views[k] = {"sil": s, "items": items, "seconds": time.time() - t0}
    return fr, views


def _summary(items, sil):
    segs = [s for it in items for l in [it["outer"]] + it["holes"] for s in l["segs"]]
    m = sil["mask"]
    mean_e, max_e = mask_edge_mm(items, sil)
    pm = predict_mask(items, sil)
    return {"loops": len(items), "holes": sum(len(it["holes"]) for it in items),
            "lines": sum(s["t"] == "line" for s in segs), "arcs": sum(s["t"] == "arc" for s in segs),
            "area_m2": float(m.sum() * sil["res"] ** 2),
            "concave": sum(len(l["concave"]) for it in items for l in [it["outer"]] + it["holes"]),
            "res": sil["res"], "iou": iou(pm, m), "edge_mean_mm": mean_e, "edge_max_mm": max_e}


def _plot(path, name, views):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.5))
    for ax, (k, v) in zip(axs, views.items()):
        s = v["sil"]
        h, w = s["mask"].shape
        lo, r = s["lo"], s["res"]
        ax.imshow(s["mask"], origin="lower", cmap="Greys", alpha=0.35,
                  extent=(lo[0] - r / 2, lo[0] + (w - .5) * r, lo[1] - r / 2, lo[1] + (h - .5) * r))
        for it in v["items"]:
            for l in [it["outer"]] + it["holes"]:
                for sg in l["segs"]:
                    if sg["t"] == "line":
                        ax.plot(*zip(sg["a"], sg["b"]), color="tab:blue", lw=1.0)
                    else:
                        P = sample_loop({"segs": [sg]}, 0.002)
                        P = np.vstack([P, sg["b"]])
                        ax.plot(P[:, 0], P[:, 1], color="tab:red", lw=1.4)
                for p in l["concave"]:
                    ax.plot(*p, "o", ms=4, mfc="none", mec="tab:green")
        sm = v["summary"]
        ax.set_title(f"{k}  {sm['lines']}L {sm['arcs']}A  edge {sm['edge_mean_mm']:.2f}/{sm['edge_max_mm']:.1f} mm "
                     f"iou {sm['iou']:.3f}", fontsize=9)
        ax.set_aspect("equal")
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main(argv):
    if not argv:
        print("usage: python -m n3dr.engine.cad fixtures/<name>.json [part ...]")
        return 1
    fx = Path(argv[0])
    data = json.load(open(fx))
    sel = [int(a.lstrip("#")) for a in argv[1:]] or range(len(data["parts"]))
    out_dir = Path("out") / f"{fx.stem}.engine"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {"source": str(fx), "parts": {}}
    t_all = time.time()
    for k in sel:
        p = data["parts"][k]
        V = np.array([[v["x"], v["y"], v["z"]] for v in p["vertices"]], float)
        t0 = time.time()
        fr, views = describe(V, p["polygons"])
        for v in views.values():
            v["summary"] = _summary(v["items"], v["sil"])
        dt = time.time() - t0
        rep["parts"][str(k)] = {"frame": fr, "seconds": dt,
                                "views": {n: dict(v["summary"], seconds=v["seconds"]) for n, v in views.items()}}
        _plot(out_dir / f"cad_{k}.png", f"part #{k}  {p['meta'].get('layer')}  {dt:.2f}s", views)
        print(k, f"{dt:.2f}s", {n: f"{v['summary']['lines']}L/{v['summary']['arcs']}A "
                                 f"e{v['summary']['edge_mean_mm']:.2f}" for n, v in views.items()}, flush=True)
    rep["seconds"] = time.time() - t_all
    json.dump(rep, open(out_dir / "cad.json", "w"), indent=1)
    print("total", f"{rep['seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))


# ------------------------------------------------------------------ SPLIT (minima rule)
SPLIT_CONCAVE_DEG = 20.0     # a concave crease: the outline turns away from the material by more than this
SPLIT_MAX_CONCAVE = 8
SPLIT_MAX_CELLS = 8


def _ray_cut(poly, X, d, segs, snaps=(), tol=0.0):
    """Segment from concave vertex X along d to the first crossing of the loop's own lines / arcs (exact, not the
    sampled ring: a ray running along a collinear edge must stop at that edge's end), if it runs inside.
    A ray that passes within `tol` of another concave vertex (snaps) before its hit ends there: a 1 mm jog in a
    drawn edge (two faces 1 mm apart) must not turn one crease cut into a sliver."""
    from shapely.geometry import Point
    best = np.inf
    for s in segs:
        a, b = np.array(s["a"], float), np.array(s["b"], float)
        if s["t"] == "line":
            e = b - a
            den = d[0] * (-e[1]) - d[1] * (-e[0])
            r = a - X
            if abs(den) < 1e-12:                         # parallel / collinear: its end points are hits
                for q in (a, b):
                    w = q - X
                    if abs(w[0] * d[1] - w[1] * d[0]) < 1e-7 and w @ d > 1e-6:
                        best = min(best, float(w @ d))
                continue
            t = (r[0] * (-e[1]) - r[1] * (-e[0])) / den
            u = (d[0] * r[1] - d[1] * r[0]) / den
            if t > 1e-6 and -1e-7 <= u <= 1 + 1e-7:
                best = min(best, float(t))
        else:
            c, rr = np.array(s["c"], float), float(s["r"])
            f = X - c
            B, C = float(f @ d), float(f @ f) - rr * rr
            disc = B * B - C
            if disc < 0:
                continue
            a0 = np.arctan2(a[1] - c[1], a[0] - c[0])
            for t in (-B - np.sqrt(disc), -B + np.sqrt(disc)):
                if t <= 1e-6:
                    continue
                q = X + t * d
                rel = ((np.arctan2(q[1] - c[1], q[0] - c[0]) - a0) * np.sign(s["sweep"])) % (2 * np.pi)
                if rel <= abs(s["sweep"]) + 1e-9:
                    best = min(best, float(t))
    near = [(float((np.asarray(S, float) - X) @ d), np.asarray(S, float)) for S in snaps]
    near = [(al, S) for al, S in near if 1e-6 < al <= best + tol
            and abs((S - X)[0] * d[1] - (S - X)[1] * d[0]) <= tol]
    if near:                                            # the nearest concave vertex on (or just past) the ray
        best, Y = min(near, key=lambda x: x[0])
    elif np.isfinite(best):
        Y = X + best * d
    else:
        return None
    if not poly.buffer(1e-6).contains(Point((X + Y) / 2)):
        return None
    return (np.asarray(X, float), np.asarray(Y, float))


def _split_poly(poly, cuts):
    """Cells = polygon minus hairline (2 um) strips along the cuts (robust where a cut runs along a collinear edge)."""
    from shapely.geometry import LineString
    from shapely.ops import unary_union
    knife = unary_union([LineString([X, Y]).buffer(1e-6, cap_style=3) for X, Y in cuts])
    g = poly.difference(knife)
    return [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and q.area > 1e-10]


def split_cells(loop, min_side=0.004, top=None):
    """Minima rule on one outline loop: cut at the concave creases by extending one of the two edges meeting there
    to the far boundary (classic rectilinear partition). Of all choices (one extension per crease) keep the one whose
    largest cell is largest (the main member stays whole), then the fewest cells. Every cell must be >= min_side in
    its narrow direction (drawing tolerance) and there are at most SPLIT_MAX_CELLS cells.
    Returns (cells [shapely Polygon], cuts [(X, Y)]) or None; with top = n a list of up to n different
    partitions, best first (the scoring decides between them), or []."""
    import itertools
    from shapely.geometry import Polygon
    poly = Polygon(sample_loop(loop, 0.0005)).buffer(0)
    if poly.geom_type != "Polygon" or poly.area <= 0:
        return None
    segs = loop["segs"]
    n = len(segs)
    verts = []
    for i in range(n):
        t0, t1 = _tan(segs[i], True), _tan(segs[(i + 1) % n], False)
        ang = np.arctan2(t0[0] * t1[1] - t0[1] * t1[0], float(t0 @ t1))
        if ang < -np.radians(SPLIT_CONCAVE_DEG):
            verts.append((np.array(segs[i]["b"], float), t0, -t1))
    if not verts or len(verts) > SPLIT_MAX_CONCAVE:
        return None
    opts = []
    tips = [v[0] for v in verts]
    for X, d1, d2 in verts:
        sn = [t for t in tips if np.linalg.norm(t - X) > 1e-9]
        o = [c for c in (_ray_cut(poly, X, d1, segs, sn, 0.5 * min_side),
                         _ray_cut(poly, X, d2, segs, sn, 0.5 * min_side)) if c is not None]
        if not o:
            return None
        opts.append(o)
    found = {}
    for combo in itertools.product(*opts):
        uniq = []
        for c in combo:                                  # one cut can close two creases (X -> Y = another crease)
            if not any(min(np.linalg.norm(c[0] - u[0]) + np.linalg.norm(c[1] - u[1]),
                           np.linalg.norm(c[0] - u[1]) + np.linalg.norm(c[1] - u[0])) < 1e-5 for u in uniq):
                uniq.append(c)
        cells = _split_poly(poly, uniq)
        if not 2 <= len(cells) <= SPLIT_MAX_CELLS:
            continue
        ok = True
        for c in cells:
            mr = c.minimum_rotated_rectangle
            xy = np.array(mr.exterior.coords)[:4]
            sides = np.linalg.norm(np.roll(xy, -1, 0) - xy, axis=1)
            if sides.min() < min_side:
                ok = False
                break
        if not ok:
            continue
        key = (round(max(c.area for c in cells), 10), -len(cells))
        sig = tuple(sorted(round(c.area, 9) for c in cells))
        if sig not in found or key > found[sig][0]:
            found[sig] = (key, cells, uniq)
    ranked = sorted(found.values(), key=lambda x: x[0], reverse=True)
    if top is not None:
        return [(c, u) for _, c, u in ranked[:top]]
    if not ranked:
        return None
    return ranked[0][1], ranked[0][2]


def _cell_triangles(V, P, tris, iu, iv, own, near, res):
    """Per triangle: 0 drop, 1 keep whole, 2 touches one of the cell's cuts (clip it). Same tests as the clipping loop
    of clip_to_cell, done for all triangles at once (only a few per cent of a dense mesh touch a cut)."""
    import shapely
    if not len(tris):
        return np.zeros(0, int)
    P2 = P[tris]
    cut = np.zeros(len(tris), bool)
    if own:
        ring = shapely.linestrings(P2[:, [0, 1, 2, 0]])
        for _, _, zone in own:
            shapely.prepare(zone)
            cut |= shapely.intersects(zone, ring)
    cen = P2.mean(axis=1)
    nv = np.cross(V[tris[:, 1]] - V[tris[:, 0]], V[tris[:, 2]] - V[tris[:, 0]])
    nn = np.linalg.norm(nv, axis=1)
    n2 = np.divide(nv[:, [iu, iv]], nn[:, None], out=np.zeros((len(tris), 2)), where=nn[:, None] > 0)
    ln = np.linalg.norm(n2, axis=1)
    edge_on = ln > 0.9
    cen[edge_on] -= n2[edge_on] / ln[edge_on, None] * 1.5 * res
    return np.where(cut, 2, shapely.contains_xy(near, cen[:, 0], cen[:, 1]).astype(int))


def clip_to_cell(V, polys, frame, view, cell, cuts, res):
    """The part's faces that belong to one 2D cell of `view`, as a sub-mesh (vertices, triangles).
    A cell is a prism along the view's depth axis. Faces near one of the cell's own cuts are clipped by the cut's
    plane (it contains the depth axis), then every face piece is kept when its projected centroid lies in the cell.
    The cut faces are left open: the piece's silhouettes do not need the cap (its far side covers it)."""
    from shapely.geometry import LineString, Point
    iu, iv = VIEWS[view]
    F = to_frame(V, frame)
    near = cell.buffer(0.25 * res)
    own = []
    rp = np.array(cell.representative_point().coords[0])
    for X, Y in cuts:
        if cell.boundary.distance(Point((X + Y) / 2)) > 1e-4:
            continue
        d = (Y - X) / max(np.linalg.norm(Y - X), 1e-12)
        nrm = np.array([-d[1], d[0]])
        if float((rp - X) @ nrm) < 0:
            nrm = -nrm
        own.append((X, nrm, LineString([X, Y]).buffer(2 * res)))
    outV, outT = [], []
    tris = np.array([(ids[0], ids[q], ids[q + 1]) for ids in _polys_idx(polys) for q in range(1, len(ids) - 1)],
                    int).reshape(-1, 3)                      # fan
    state = _cell_triangles(V, F[:, [iu, iv]], tris, iu, iv, own, near, res)
    for tri, st in zip(tris.tolist(), state.tolist()):
        if st == 0:                                          # away from every cut and outside the cell
            continue
        if st == 1:                                          # away from every cut and inside the cell: whole triangle
            base = len(outV)
            outV += [V[i] for i in tri]
            outT.append([base, base + 1, base + 2])
            continue
        if True:
            P3 = [V[i] for i in tri]
            P2 = [F[i][[iu, iv]] for i in tri]
            pg = list(zip(P3, P2))
            sliver = None
            for X, nrm, zone in own:
                if not zone.intersects(LineString(P2 + [P2[0]])):
                    continue
                new = []
                for j in range(len(pg)):
                    a, b2 = pg[j], pg[(j + 1) % len(pg)]
                    sa, sb = float((a[1] - X) @ nrm), float((b2[1] - X) @ nrm)
                    if sa >= 0:
                        new.append(a)
                    if sa * sb < 0:
                        t = sa / (sa - sb)
                        new.append((a[0] + t * (b2[0] - a[0]), a[1] + t * (b2[1] - a[1])))
                pg = new
                if len(pg) < 3:
                    break
                sd = [float((q[1] - X) @ nrm) for q in pg]
                if max(sd) < 1.5 * res:                      # clipped down to a hairline along the cut (1 px jog)
                    sliver = nrm
            if len(pg) < 3:
                continue
            cen = np.mean([p[1] for p in pg], axis=0)
            nv = np.cross(P3[1] - P3[0], P3[2] - P3[0])
            nn = np.linalg.norm(nv)
            n2 = nv[[iu, iv]] / nn if nn > 0 else np.zeros(2)
            if sliver is not None and abs(float(n2 @ sliver)) <= 0.9:   # (a face IN the cut plane: kept below)
                continue
            if np.linalg.norm(n2) > 0.9:                     # edge-on in this view: it bounds the material behind it
                cen = cen - n2 / np.linalg.norm(n2) * 1.5 * res
            if not near.contains(Point(cen)):
                continue
            base = len(outV)
            outV += [p[0] for p in pg]
            outT += [[base, base + j, base + j + 1] for j in range(1, len(pg) - 1)]
    for X, nrm, _ in own:                                    # cap: the solid's section on the cut plane
        Y = next(y for x, y in cuts if np.allclose(x, X))
        cv, ct = _cut_cap(V, polys, frame, iu, iv, X, Y)
        base = len(outV)
        outV += list(cv)
        outT += [[base + a, base + b, base + c] for a, b, c in ct]
    return np.array(outV, float), outT


def _cut_cap(V, polys, frame, iu, iv, X, Y, m=0.002):
    """Section of the closed mesh by the cut plane (through cut X -> Y, containing the view's depth axis), limited to
    the cut's length: the face a fused joint leaves on the cut (an arm welded to both sides of a band would otherwise
    leave a notch in the band's side view). Only where material runs on through the plane (also m to either side):
    a face that grazes a slightly slanted cut is no joint. Returns (world vertices, triangles)."""
    from shapely import constrained_delaunay_triangles
    from shapely.geometry import LineString, box
    from shapely.ops import polygonize, unary_union
    F = to_frame(V, frame)
    L = float(np.linalg.norm(Y - X))
    if L < 1e-6:
        return np.zeros((0, 3)), []
    dc = (Y - X) / L
    nrm = np.array([-dc[1], dc[0]])
    dax = 3 - iu - iv
    tris = np.array([(ids[0], ids[q], ids[q + 1]) for ids in _polys_idx(polys) for q in range(1, len(ids) - 1)],
                    int).reshape(-1, 3)

    def section(off):
        Xo = X + off * nrm
        sd = (F[:, [iu, iv]] - Xo) @ nrm
        lines = []
        st = sd[tris]
        for tri in tris[(st.max(1) > 1e-9) & (st.min(1) < -1e-9)] if len(tris) else []:   # only faces that cross
            s = sd[tri]
            pts = []
            for a_, b_ in ((0, 1), (1, 2), (2, 0)):
                sa, sb = s[a_], s[b_]
                if (sa < 0) != (sb < 0) and abs(sa - sb) > 1e-15:
                    t = sa / (sa - sb)
                    p = F[tri[a_]] + t * (F[tri[b_]] - F[tri[a_]])
                    pts.append((round(float((p[[iu, iv]] - Xo) @ dc), 7), round(float(p[dax]), 7)))
            if len(pts) == 2 and pts[0] != pts[1]:
                lines.append(LineString(pts))
        if not lines:
            return None
        return unary_union(list(polygonize(unary_union(lines))))

    reg = section(0.0)
    for off in (m, -m):
        if reg is None or reg.is_empty:
            return np.zeros((0, 3)), []
        o = section(off)
        reg = reg.intersection(o) if o is not None else None
    if reg is None or reg.is_empty:
        return np.zeros((0, 3)), []
    reg = reg.intersection(box(-1e-6, -1e9, L + 1e-6, 1e9))
    outV, outT = [], []
    R = np.stack([frame["x"], frame["y"], frame["z"]])
    for g in getattr(reg, "geoms", [reg]):
        if g.geom_type != "Polygon" or g.area < 1e-8:
            continue
        for tr in getattr(constrained_delaunay_triangles(g), "geoms", []):
            c3 = []
            for t, dep in list(tr.exterior.coords)[:3]:
                f = np.zeros(3)
                f[[iu, iv]] = X + t * dc
                f[dax] = dep
                c3.append(np.asarray(frame["o"]) + f @ R)
            outT.append([len(outV), len(outV) + 1, len(outV) + 2])
            outV += c3
    return np.array(outV, float).reshape(-1, 3), outT
