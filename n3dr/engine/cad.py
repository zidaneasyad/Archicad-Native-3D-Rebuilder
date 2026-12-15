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
    from scipy.spatial import ConvexHull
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
    px = (Q - lo) / res
    for ids in polys:
        if len(ids) < 3:
            continue
        pts = px[list(ids)]
        dr.polygon([(float(a), float(b)) for a, b in pts], fill=255, outline=255)
    return np.array(img) > 0


def _clean_mask(raw, res, min_feature):
    """Fill rasterisation pinholes; real through-holes stay. Outline-only meshes (no solid interior) are closed
    <= 18 mm and filled, like dense.plan_silhouette."""
    from scipy import ndimage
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
    from scipy import ndimage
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
    polys = [q for q in (g.buffer(-0.5 * res, join_style=2, mitre_limit=4) for g in polys)
             if not q.is_empty and q.geom_type == "Polygon" and q.area > 4e-6]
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
    key = {(round(x, 9), round(y, 9)): i for i, (x, y) in enumerate(P)}
    idx = []
    for x, y in list(S.coords)[:-1]:
        i = key.get((round(x, 9), round(y, 9)))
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
    P = np.vstack([np.linspace(a, b, max(1, int(np.ceil(np.linalg.norm(b - a) / 0.001))), endpoint=False)
                   for a, b in zip(P, Pn)])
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
    from scipy.spatial import cKDTree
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


def outline(sil, min_feature=0.005):
    """[{"outer": Loop, "holes": [Loop]}] in frame (u, v) metres."""
    from shapely.geometry import polygon as _sp
    res = []
    for g in _mask_polygons(sil, min_feature):
        g = _sp.orient(g, 1.0)                          # outer CCW, holes CW
        outer = _loop_from_ring(g.exterior.coords)
        holes = [_loop_from_ring(h.coords) for h in g.interiors if len(h.coords) >= 4]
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
    from scipy.spatial import cKDTree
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
    from scipy import ndimage
    from scipy.spatial import cKDTree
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
