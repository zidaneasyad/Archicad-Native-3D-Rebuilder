"""Dense / sculpted meshes (rules A9-A12, found on cabinet.glb 2026-12-14).

Face count says how finely a file was tessellated, not what a part is. A dense panel is still a board when two
opposite parallel planes carry most of its area: that pair is the PLATE (real, measured thickness). Geometry outside
the plate (edge strips, feet) is RESIDUAL: split into clusters, each becomes its own board / column.
Parts without volume (fragments, edge bands between boards) are skipped and logged, not turned into Morphs.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DEBRIS_MAX = 0.025        # fragment: every dimension under this
BAND_AREA = 0.25          # open part whose surface < this share of its box's largest face -> edge band
PLATE_SHARE = 0.60        # plane pair must carry this share of the area
PLATE_T = (0.003, 0.060)  # plate thickness range
RES_MIN = 0.005           # residual clusters thinner than this are bevel noise
FOOT_PLAN = 0.120         # residual under a horizontal plate, plan <= this -> foot (Column)


def _tri(v, polys):
    F = np.array([p["vertexIds"][:3] for p in polys])
    a, b, c = v[F[:, 0]], v[F[:, 1]], v[F[:, 2]]
    n = np.cross(b - a, c - a)
    A = np.linalg.norm(n, axis=1) / 2
    return F, n / np.maximum(2 * A[:, None], 1e-15), A, (a + b + c) / 3


def no_volume(v, polys, closed):
    """Rule A9/A11: reason string if the part has no volume of its own."""
    ext = v.max(0) - v.min(0)
    if ext.max() < DEBRIS_MAX and not closed:               # closed tiny parts are real (studs, pins)
        return "debris: mesh fragment under 25 mm (A9)"
    if np.sort(ext)[1] < 0.005:
        return "edge line: sliver under 5 mm across (A11)"
    if closed or not polys:
        return None
    _, _, A, _ = _tri(v, polys)
    s = np.sort(ext)
    if A.sum() < BAND_AREA * s[1] * s[2]:
        return f"edge band: surface without volume, {A.sum() / (s[1] * s[2]):.0%} of its box face (A11)"
    return None


def hardware(v):
    """Rule A7 (revised): judged by shape, not face count. Two dims < 40 mm and length < 250 mm, or all < 40 mm."""
    s = np.sort(v.max(0) - v.min(0))
    return s[1] < 0.040 and s[2] < 0.250


def plate(v, polys, centre):
    """Rule A10/A12: plate + residual. Returns sub specs (world coordinates) or None."""
    from .carcass import _slab, _wall
    import trimesh

    F, n, A, c = _tri(v, polys)
    tot = A.sum()
    best = None
    for ax in range(3):
        al = np.abs(n[:, ax]) > 0.98
        pos = np.round(c[al, ax] * 2000) / 2000                     # 0.5 mm bins
        sg = np.sign(n[al, ax])
        lo_pl, hi_pl = {}, {}
        for p_, s_, w in zip(pos, sg, A[al]):
            (lo_pl if s_ < 0 else hi_pl)[p_] = (lo_pl if s_ < 0 else hi_pl).get(p_, 0) + w
        for p0, w0 in sorted(lo_pl.items(), key=lambda x: -x[1])[:4]:
            for p1, w1 in sorted(hi_pl.items(), key=lambda x: -x[1])[:4]:
                t = p1 - p0
                if PLATE_T[0] <= t <= PLATE_T[1] and (best is None or w0 + w1 > best[0]):
                    best = (w0 + w1, ax, p0, p1)
    if not best or best[0] < PLATE_SHARE * tot:
        return None
    _, ax, p0, p1 = best
    on = (np.abs(n[:, ax]) > 0.98) & ((np.abs(c[:, ax] - p0) < 5e-4) | (np.abs(c[:, ax] - p1) < 5e-4))
    used = np.unique(F[on])
    lo, hi = v[used].min(0), v[used].max(0)
    lo[ax], hi[ax] = p0, p1
    subs = [_board(lo, hi, centre, f"plate {1000 * (p1 - p0):.0f} mm (measured, {best[0] / tot:.0%} of area)")]
    res = F[(c[:, ax] < p0 - 5e-4) | (c[:, ax] > p1 + 5e-4)]
    if len(res):
        m = trimesh.Trimesh(v, res, process=True)
        for piece in m.split(only_watertight=False):
            if len(piece.faces) < 20:
                continue
            blo, bhi = piece.bounds[0].copy(), piece.bounds[1].copy()
            if blo[ax] < p1 < bhi[ax] and blo[ax] >= p0 - 1e-3:     # trim the overlap with the plate
                blo[ax] = p1
            elif blo[ax] < p0 < bhi[ax] and bhi[ax] <= p1 + 1e-3:
                bhi[ax] = p0
            e = bhi - blo
            if e.min() < RES_MIN:
                continue
            if ax == 2 and bhi[2] <= p0 + 1e-3 and max(e[0], e[1]) <= FOOT_PLAN:
                subs.append({"tool": "COLUMN", "box": [blo.tolist(), bhi.tolist()], "revise": [],
                             "why": f"foot {1000 * e[0]:.0f}x{1000 * e[1]:.0f}x{1000 * e[2]:.0f} (residual; taper dropped)"})
            else:
                subs.append(_board(blo, bhi, centre, f"edge strip {1000 * min(e):.0f} mm (residual)"))
    return subs


def _board(lo, hi, centre, why):
    """Box -> Slab (thin in z) or Wall (thin in x/y), reference face away from the object centre (B4)."""
    from .carcass import _slab, _wall
    e = hi - lo
    a = int(np.argmin(e))
    if a == 2:
        return _slab([(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])], hi[2], e[2], why)
    j = 1 - a
    out_hi = centre[a] < (lo[a] + hi[a]) / 2
    f = hi[a] if out_hi else lo[a]
    p0, p1 = np.zeros(2), np.zeros(2)
    p0[a] = p1[a] = f
    p0[j], p1[j] = lo[j], hi[j]
    inward = np.zeros(2)
    inward[a] = -1 if out_hi else 1
    return _wall(p0, p1, inward, lo[2], e[2], e[a], why)


# ------------------------------------------------------------------ macro read (rule G0 + A13)
STEP = 0.004              # cut every 4 mm
SNAP = 0.005              # band ends snap to a strong horizontal plane within this


def fast_bands(v, polys):
    """Plan cuts of a dense mesh (vectorised), merged into bands of constant plan shape; ends snapped to the
    object's horizontal planes. Same format as boards.z_bands."""
    import trimesh
    from shapely.geometry import LineString, Polygon
    from shapely.ops import polygonize, unary_union
    from .boards import SIMILAR

    F, n, A, c = _tri(v, polys)
    m = trimesh.Trimesh(v, F, process=False)
    z0, z1 = v[:, 2].min(), v[:, 2].max()
    hz = np.abs(n[:, 2]) > 0.98
    planes = {}
    for zz, w in zip(np.round(c[hz, 2], 4), A[hz]):
        planes[zz] = planes.get(zz, 0) + w
    strong = sorted(z for z, w in planes.items() if w > 0.02 * A.sum()) + [z0, z1]
    hs = np.arange(z0 + STEP / 2, z1, STEP)
    lines, _, _ = trimesh.intersections.mesh_multiplane(m, [0, 0, 0], [0, 0, 1], hs)
    cuts = []
    for seg in lines:
        if len(seg) == 0:
            cuts.append(None)
            continue
        g = unary_union([LineString(q[:, :2]) for q in seg])
        faces = list(polygonize(g))
        outers = [Polygon(f.exterior) for f in faces]
        solid = [f for f in faces if sum(1 for o, h in zip(outers, faces) if h is not f
                                         and o.contains(f.representative_point())) % 2 == 0]
        cuts.append(unary_union(solid) if solid else None)
    bands = []
    for h, g in zip(hs, cuts):
        if g is None or g.is_empty:
            continue
        if bands and abs(bands[-1][1] - (h - STEP / 2)) < 1e-6 and \
                bands[-1][2].symmetric_difference(g).area < max(2e-6, SIMILAR * g.area):
            bands[-1][1] = float(h + STEP / 2)
            if g.area > bands[-1][2].area:
                bands[-1][2] = g
        else:
            bands.append([float(h - STEP / 2), float(h + STEP / 2), g])
    snap = lambda z: min(strong, key=lambda p: abs(p - z)) if min(abs(p - z) for p in strong) < SNAP else z
    out = []
    for b in bands:
        b[0], b[1] = snap(b[0]), snap(b[1])
        if b[1] - b[0] > 1e-3:
            out.append(b)
    return out


# ------------------------------------------------------------------ silhouettes (rule G0: read the shape visually)
RES = 0.001               # 1 mm pixels
MACRO = 0.005             # plan features smaller than this are detail, not shape (close + open) ...
MACRO_MAX = 0.012         # ... scaled to 30 % of the shape's plan thickness, up to this
ROW_TOL = 2               # px: an elevation row "changes" when an edge moves more than this


def _raster(P2, res, lo, shape):
    from PIL import Image, ImageDraw
    img = Image.new("L", (shape[1], shape[0]), 0)
    dr = ImageDraw.Draw(img)
    for t in ((P2 - lo) / res).tolist():
        dr.polygon([tuple(q) for q in t], fill=255, outline=255)
    return np.array(img) > 0


_PS_LOG = []


def plan_silhouette(T):
    """Filled plan silhouette of triangles T (n,3,3) -> shapely geometry in world metres."""
    from contourpy import contour_generator
    from n3dr import nd as ndimage
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    lo = T[:, :, :2].reshape(-1, 2).min(0) - 3 * RES
    hi = T[:, :, :2].reshape(-1, 2).max(0) + 3 * RES
    shape = (int(np.ceil((hi[1] - lo[1]) / RES)) + 1, int(np.ceil((hi[0] - lo[0]) / RES)) + 1)
    raw = _raster(T[:, :, :2], RES, lo, shape)
    m = ndimage.binary_fill_holes(raw)
    if ndimage.binary_erosion(m, iterations=2).sum() < 0.2 * m.sum():   # only outlines, not closed: close <= 18 mm
        m = ndimage.binary_fill_holes(ndimage.binary_closing(raw, iterations=9)) | raw
    f = ndimage.gaussian_filter(m.astype(float), 0.7)
    polys = []
    for line in contour_generator(z=f).lines(0.5):
        if len(line) >= 4:
            pg = Polygon(line * RES + lo)
            if pg.is_valid and pg.area > 4e-6:
                polys.append(pg.simplify(2e-4))
    # even-odd: holes inside outers
    polys.sort(key=lambda g: -g.area)
    out = []
    for g in polys:
        for i, o in enumerate(out):
            if o.contains(g.representative_point()):
                out[i] = o.difference(g)
                break
        else:
            out.append(g)
    clean = []                                            # macro read: ignore features under MACRO
    for g in out:
        M = min(MACRO_MAX, MACRO * max(1.0, 0.3 * (2 * g.area / g.length) / MACRO))   # scale with the shape
        M = min(M, 0.3 * 2 * g.area / g.length)
        g = g.buffer(M, join_style=1).buffer(-2 * M, join_style=1).buffer(M, join_style=1)
        for q in getattr(g, "geoms", [g]):
            if q.is_empty or q.area < 4e-6:
                continue
            ext = Polygon(q.exterior)
            thin = 2 * ext.area / ext.length <= 0.04
            keep = [h for h in q.interiors if Polygon(h).area > (0.5 if thin else 0.01) * ext.area]
            clean.append(Polygon(q.exterior, keep))
    return unary_union(clean) if clean else None


def silhouette_bands(v, polys):
    """Bands of constant plan shape, read from the elevation silhouettes; plan shape per band from the plan
    silhouette of the triangles in it. Same format as boards.z_bands."""
    F = np.array([p["vertexIds"][:3] for p in polys])
    T = v[F]
    z0, z1 = v[:, 2].min(), v[:, 2].max()
    rows = int(np.ceil((z1 - z0) / RES)) + 1
    sig = np.zeros((rows, 4))
    for c, ax in enumerate((0, 1)):                                  # front (x-z) and side (y-z) silhouettes
        P2 = np.stack([T[:, :, ax], z1 - T[:, :, 2]], -1)
        lo = np.array([P2[..., 0].min() - 3 * RES, 0])
        width = int(np.ceil((P2[..., 0].max() - lo[0]) / RES)) + 4
        m = _raster(P2, RES, lo, (rows + 2, width))[:rows]
        for r in range(rows):
            idx = np.flatnonzero(m[r])
            sig[r, 2 * c: 2 * c + 2] = (idx[0], idx[-1]) if len(idx) else (-1, -1)
    cuts = [0]
    for r in range(1, rows):
        if np.abs(sig[r] - sig[cuts[-1]]).max() > ROW_TOL:
            cuts.append(r)
    cuts.append(rows)
    spans = []
    zc = T[:, :, 2]
    for a, b in zip(cuts, cuts[1:]):
        za, zb = z1 - b * RES, z1 - a * RES                       # rows run top-down
        za, zb = max(za, z0), min(zb, z1)
        if zb - za < 1e-3:
            continue
        sel = (zc.max(1) > za + 2e-4) & (zc.min(1) < zb - 2e-4)
        if not sel.any():
            continue
        spans.append((za, zb, sel))
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as ex:      # numpy / GEOS release the GIL: real parallel work
        plans = list(ex.map(lambda q: plan_silhouette(T[q[2]]), spans))
    bands = [[float(za), float(zb), g] for (za, zb, _), g in zip(spans, plans) if g is not None and not g.is_empty]
    bands.sort(key=lambda x: x[0])
    out = []                                                  # slivers under 5 mm join the band below
    for b in bands:
        if out and b[1] - b[0] < 0.005:
            out[-1][1] = b[1]
        elif out and out[-1][1] - out[-1][0] < 0.005:
            b[0] = out[-1][0]
            out[-1] = b
        else:
            out.append(b)
    return out


# ------------------------------------------------------------------ primitive fit (the "simple shape" of an outline)
FIT_STEP = 0.004          # resample spacing
STRAIGHT_R = 1.5          # radius above this reads as straight
MIN_ARC = 3               # samples
CORNER_R = 0.020          # turns tighter than this are corners


def fit_loop(coords, closed=True):
    """Outline -> straight runs + one arc per constant-turn run. Returns {"points", "arcs"} (arcs as _arc_loop:
    arcAngle = signed CCW sweep). Noise-proof: curvature is read on a resampled, smoothed polyline."""
    P = np.array(coords, float)
    if closed and np.allclose(P[0], P[-1]):
        P = P[:-1]
    seg = np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0)
    L = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    tot = L[-1]
    s_ = np.arange(0, tot, FIT_STEP)
    Pc = np.vstack([P, P[:1]]) if closed else P
    Q = np.c_[np.interp(s_, L, Pc[:, 0]), np.interp(s_, L, Pc[:, 1])]
    n = len(Q)
    d = (np.roll(Q, -1, 0) - Q) if closed else np.diff(Q, axis=0)
    th = np.arctan2(d[:, 1], d[:, 0])
    dt = (np.roll(th, -1) - th) if closed else np.diff(th)
    dt = (dt + np.pi) % (2 * np.pi) - np.pi
    k = np.convolve(np.r_[dt[-3:], dt, dt[:3]] if closed else np.r_[dt[:1].repeat(3), dt, dt[-1:].repeat(3)],
                    np.ones(7) / 7, "valid") / FIT_STEP
    lab = np.where(np.abs(k) < 1 / STRAIGHT_R, 0, np.sign(k)).astype(int)
    lab[np.abs(k) > 1 / CORNER_R] = 9                       # tight turn: a corner / end cap, not an arc
    m = len(lab)
    # runs
    runs, i = [], 0
    while i < m:
        j = i
        while j + 1 < m and lab[j + 1] == lab[i]:
            j += 1
        runs.append([lab[i], i, j])
        i = j + 1
    for r in runs:                                           # short curved runs are noise
        if r[0] != 0 and r[2] - r[1] + 1 < MIN_ARC:
            r[0] = 0
    merged = []
    for r in runs:
        if merged and merged[-1][0] == r[0]:
            merged[-1][2] = r[2]
        else:
            merged.append(list(r))
    if closed and len(merged) > 1 and merged[0][0] == merged[-1][0]:
        merged[0][1] = merged[-1][1] - m
        merged.pop()
    if closed and merged[0][0] != 0:                         # start on a straight run
        st = next((q for q in range(len(merged)) if merged[q][0] == 0), 0)
        merged = merged[st:] + merged[:st]
    pts, arcs = [], []
    idx = lambda q: Q[q % n]
    for lab_, a, b in merged:
        if lab_ == 0:
            if not pts:
                pts.append(idx(a))
            continue
        if lab_ == 9:                                         # corner: its two ends become vertices
            for q in (a, b + 1):
                if not pts or np.linalg.norm(pts[-1] - idx(q)) > 1e-3:
                    pts.append(idx(q))
            continue
        pa, pb = idx(a), idx(b + 1)
        ang = float(dt[np.arange(a, b + 1) % len(dt)].sum())
        if abs(ang) < np.radians(15):                         # a slight bend reads as straight
            for q in (a, b + 1):
                if not pts or np.linalg.norm(pts[-1] - idx(q)) > 1e-3:
                    pts.append(idx(q))
            continue
        if not pts or np.linalg.norm(pts[-1] - pa) > 1e-3:
            pts.append(pa)
        pts.append(pb)
        arcs.append({"begIndex": len(pts) - 2, "endIndex": len(pts) - 1, "arcAngle": ang})
    if not closed:
        if np.linalg.norm(pts[-1] - Q[-1]) > 1e-3:
            pts.append(Q[-1])
    else:
        if arcs and arcs[-1]["endIndex"] == len(pts) - 1 and np.linalg.norm(pts[-1] - pts[0]) < FIT_STEP * 1.5:
            pts.pop()
            arcs[-1]["endIndex"] = 0
    if closed and len(pts) > 2 and np.linalg.norm(pts[-1] - pts[0]) < 1e-3:   # loop closes onto its start
        pts.pop()
        arcs = [dict(a, endIndex=0) if a["endIndex"] == len(pts) else a for a in arcs]
    return {"points": [tuple(map(float, p)) for p in pts], "arcs": arcs}


def scene_parts(V):
    """Rule A15: scene props, not object. A flat sheet (< 1 mm thick) whose plan is > 2x the plan of everything else
    (ground plane, backdrop) -> skip, before looking and before classifying. Returns the indices to skip."""
    if len(V) < 2:
        return set()
    lo = np.array([v.min(0) for v in V])
    hi = np.array([v.max(0) for v in V])
    out = set()
    for k in range(len(V)):
        e = hi[k] - lo[k]
        if e.min() > 0.001:
            continue
        m = np.arange(len(V)) != k
        re = hi[m].max(0) - lo[m].min(0)
        if e[0] * e[1] > 2 * re[0] * re[1] and max(e[0], e[1]) > 2 * max(re[0], re[1]):
            out.add(k)
    return out
