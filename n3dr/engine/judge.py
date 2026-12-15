"""Stages 3-5 of the N3DR engine: PROPOSE, JUDGE, DECIDE (docs/ENGINE.md sections 1, 3, 4, 5).

    decisions, info = judge(data, views=None)

PROPOSE  per source part, tool candidates:
           rules  what classify() + boards.expand() produce today (wrapped, not edited);
           geon   three-view hypotheses built from cad.outline loops (L5/L6):
                  plan swept up -> SLAB (outline + arcs) / thin plan band -> WALL path (C, L, ring shapes too);
                  front or side profile swept horizontally -> WALL (rectangle, thin), Extruded SHELL (band or flat
                  board with contour), BEAM (rod; Profile last resort);
                  circle swept -> COLUMN (plan) / BEAM (elevation); small square plan rod -> COLUMN;
           morph  MORPH, exact body, always valid.
JUDGE    every candidate is turned into prisms (final geometry, i.e. after the Writer's pass-2 revisions),
         rasterised on the same grid as the part's real PLAN / FRONT / SIDE silhouettes and scored:
         fit = 0.45 iou + 0.35 edge + 0.20 simple, plus critics MAKER / DRAWING / DOUBT, minus EDIT (tool cost).
DECIDE   winner = best score; runner-up = best candidate with a DIFFERENT tool signature (agreement between
         generators is not doubt); confidence = fit * (0.6 + 0.4 margin) * (0.8 + 0.2 visibility);
         action build >= 0.80, flag >= 0.55, ask below. A MORPH winner is never "build" (L8: it is the fallback).

Decisions match n3dr.engine.lower.lower(): winner carries "part" (single element) or "subparts" (several).
The engine never reads the hand model. No Archicad calls.
"""
from __future__ import annotations

import time
from dataclasses import replace as dc_replace

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from ..boards import _trim_stubs, _wall_path, expand
from ..classify import Part, _band, _is_closed, _mesh_volume, _obb, _square_loop, bodies_of, classify
from . import cad

# ------------------------------------------------------------------ weights (ENGINE.md section 4)
W_FIT = (0.45, 0.35, 0.20)          # iou, edge, simple
W_FIT_THIN = (0.20, 0.60, 0.20)     # thinnest dim < 15 mm: one pixel is a big share of the IoU -> trust the edge
THIN = 0.015                        # m
THIN_RES = 0.0005                   # m: silhouette resolution for thin parts
EDGE_TOL_MM = 5.0                   # drawing tolerance at 1:50
STOCK_MM = (6, 9, 12, 15, 16, 18, 19, 25, 36)
BAND_MAX = 0.060                    # m: a plan / profile band this thin is a board
EDIT_COST = {"SLAB": 0.0, "WALL": 0.0, "COLUMN": 0.0, "BEAM": 0.0, "SHELL": 0.03, "MORPH": 0.15}
EDIT_PROFILE = 0.05
DATUM_TOL = 0.003                   # m
BUILD, FLAG = 0.80, 0.55
MARGIN_SPAN = 0.10
EXTRA_ELEMENT_SEGS = 2              # simple: each extra element of a decomposition costs like 2 more segments
VIS_FLOOR = 0.5
RING_DRAW = 0.006                   # m: a closed plan band thinner than this reads at 1:50 as its filled outline (L7)
OVERFILL = 1.20                     # a solid part's candidate this much bigger than the mesh volume: MAKER -0.05
ARC_TOL_DEG = 2.0                   # an arc closes its corner when |sweep - turn| <= this
ARC_CONF = 0.30                     # confidence *= (1 - ARC_CONF) + ARC_CONF * arc consistency
Z3 = np.array([0.0, 0.0, 1.0])


def _clamp(x, lo=0.0, hi=1.0):
    return float(min(hi, max(lo, x)))


def _V(body):
    return np.array([[p["x"], p["y"], p["z"]] for p in body["vertices"]], float)


# ------------------------------------------------------------------ loops: Archicad points/arcs <-> dense
def _dense(points, arcs, closed=True, step=0.002):
    """points/arcs loop (arcAngle = signed CCW sweep from beg to end) -> dense (n, 2) polyline."""
    P = [np.asarray(p, float)[:2] for p in points]
    m = len(P)
    if m == 0:
        return np.zeros((0, 2))
    amap = {a["begIndex"]: a for a in arcs or []}
    out = []
    for i in range(m if closed else m - 1):
        a, b = P[i], P[(i + 1) % m]
        out.append(a)
        arc = amap.get(i)
        if arc is not None and arc["endIndex"] % m == (i + 1) % m and abs(arc["arcAngle"]) > 1e-6 \
                and np.linalg.norm(b - a) > 1e-9:
            ang = float(arc["arcAngle"])
            c, r = cad._arc_centre(a, b, ang)
            a0 = np.arctan2(*(a - c)[::-1])
            n = max(2, int(np.ceil(abs(ang) * r / step)))
            t = a0 + np.linspace(0, ang, n + 1)[1:-1]
            out.extend(list(c + r * np.c_[np.cos(t), np.sin(t)]))
    if not closed:
        out.append(P[-1])
    return np.array(out)


def _signed_area(P):
    P = np.asarray(P)
    return 0.5 * float(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))


def _reverse(pa):
    P = list(pa["points"])[::-1]
    m = len(P)
    arcs = [{"begIndex": (m - 1 - ((a["begIndex"] + 1) % m)) % m, "endIndex": (m - 1 - a["begIndex"]) % m,
             "arcAngle": -a["arcAngle"]} for a in pa["arcs"]]
    return {"points": P, "arcs": arcs}


def _simplify_pa(pa, tol=0.001):
    """Drop vertices between two line edges that sit < tol off the chord of their neighbours (contour zigzag noise);
    arc edges are kept as they are. Closed loops only."""
    P = [np.asarray(p, float) for p in pa["points"]]
    arcb = {a["begIndex"]: a["arcAngle"] for a in pa["arcs"]}
    m = len(P)
    is_arc = [i in arcb for i in range(m)]                 # edge i: P[i] -> P[i+1]
    ang = [arcb.get(i) for i in range(m)]
    changed = True
    while changed and len(P) > 4:
        changed = False
        m = len(P)
        for i in range(m):
            if is_arc[i] or is_arc[i - 1]:
                continue
            a, b, c = P[i - 1], P[i], P[(i + 1) % m]
            ac = c - a
            ln = np.linalg.norm(ac)
            d = abs(ac[0] * (b - a)[1] - ac[1] * (b - a)[0]) / ln if ln > 1e-12 else np.linalg.norm(b - a)
            if d < tol:
                P.pop(i)
                is_arc.pop(i)
                ang.pop(i)
                changed = True
                break
    m = len(P)
    return {"points": [list(map(float, p)) for p in P],
            "arcs": [{"begIndex": i, "endIndex": (i + 1) % m, "arcAngle": ang[i]} for i in range(m) if is_arc[i]]}


def _segs_to_pa(loop, xf, mirror=False, ccw=True):
    """cad Loop (segs) -> {"points", "arcs"} through point map xf; mirror flips arc signs; oriented CCW / CW;
    contour zigzag below 1 mm removed."""
    segs = loop["segs"]
    circ = _is_circle(loop)
    if circ is not None and len(segs) < 4:       # Archicad polygons need >= 3 points: circle = 4 quarter arcs
        c, r = circ
        sg = 1.0 if segs[0]["sweep"] > 0 else -1.0
        segs = [{"t": "arc", "a": [c[0] + r * np.cos(sg * q * np.pi / 2), c[1] + r * np.sin(sg * q * np.pi / 2)],
                 "c": list(c), "r": r, "sweep": sg * np.pi / 2} for q in range(4)]
    n = len(segs)
    pts = xf(np.array([s["a"] for s in segs], float))
    arcs = [{"begIndex": i, "endIndex": (i + 1) % n, "arcAngle": float(-s["sweep"] if mirror else s["sweep"])}
            for i, s in enumerate(segs) if s["t"] == "arc"]
    pa = _simplify_pa({"points": [list(map(float, p)) for p in pts], "arcs": arcs})
    if len(pa["points"]) >= 2 and (_signed_area(_dense(pa["points"], pa["arcs"])) > 0) != ccw:
        pa = _reverse(pa)
    return pa


def _edge_len(P, i, arcb):
    a, b = np.asarray(P[i]), np.asarray(P[(i + 1) % len(P)])
    ch = float(np.linalg.norm(b - a))
    ang = arcb.get(i)
    if ang is None or abs(ang) < 1e-9:
        return ch
    return ch * abs(ang) / 2 / max(abs(np.sin(ang / 2)), 1e-9)


def _band_path(outer, holes, t_est, gc):
    """Thin plan band (points/arcs, CCW) -> wall reference path on its outer face + thickness, or None.
    Ring: the outer loop, closed. Open strip (C / L / U / straight): split at the two end caps (line edges ~ t);
    the reference chain is the longer one (outer face of a C / L), or the one farther from the object's centre
    when both are equal (B3 / B4). The loop is CCW, so the chain taken in loop order has the material on its left."""
    if holes:
        if len(holes) != 1:
            return None
        return {"points": [list(p) for p in outer["points"]], "arcs": [dict(a) for a in outer["arcs"]],
                "closed": True}, t_est
    P = [np.asarray(p, float) for p in outer["points"]]
    m = len(P)
    arcb = {a["begIndex"]: a["arcAngle"] for a in outer["arcs"]}
    L = [_edge_len(P, i, arcb) for i in range(m)]
    caps = [i for i in range(m) if i not in arcb and abs(L[i] - t_est) <= 0.5 * t_est + 0.002]
    best = None
    for x in range(len(caps)):
        for y in range(x + 1, len(caps)):
            i, j = caps[x], caps[y]
            if min((j - i) % m, (i - j) % m) < 2:
                continue
            ea = [(i + 1 + q) % m for q in range((j - i - 1) % m)]
            eb = [(j + 1 + q) % m for q in range((i - j - 1) % m)]
            la, lb = sum(L[e] for e in ea), sum(L[e] for e in eb)
            if min(la, lb) < 2 * t_est:
                continue
            if best is None or min(la, lb) > best[0]:
                best = (min(la, lb), i, j, ea, eb, la, lb)
    if best is None:
        return None
    _, i, j, ea, eb, la, lb = best
    chains = [(ea, la), (eb, lb)]
    if abs(la - lb) > max(0.002, 0.5 * t_est):
        edges = max(chains, key=lambda c: c[1])[0]
    else:
        mid = lambda es: np.mean([P[e] for e in es] + [P[(es[-1] + 1) % m]], axis=0)
        edges = max(chains, key=lambda c: np.linalg.norm(mid(c[0]) - gc))[0]
    vid = edges + [(edges[-1] + 1) % m]
    arcs = [{"begIndex": q, "endIndex": q + 1, "arcAngle": arcb[e]} for q, e in enumerate(edges) if e in arcb]
    return {"points": [list(map(float, P[v])) for v in vid], "arcs": arcs, "closed": False}, \
        float((L[i] + L[j]) / 2)


def _drop_end_arcs(path, t):
    """F5: an arc at an open path END shorter than the band thickness is a rounded board end, not a wall: the
    end becomes the straight continuation of its neighbour (the arc's chord projected on it)."""
    if path.get("closed") or len(path["points"]) < 3 or not path.get("arcs"):
        return path
    P = [np.asarray(p, float) for p in path["points"]]
    arcs = [dict(a) for a in path["arcs"]]
    arcb = {a["begIndex"]: a for a in arcs}
    alen = lambda i: (np.linalg.norm(P[i + 1] - P[i]) * abs(arcb[i]["arcAngle"]) /
                      max(2 * np.sin(abs(arcb[i]["arcAngle"]) / 2), 1e-9))
    changed = False
    m = len(P)
    if m >= 3 and (m - 2) in arcb and (m - 3) not in arcb and alen(m - 2) < t:     # last edge
        d = P[m - 2] - P[m - 3]
        d = d / max(np.linalg.norm(d), 1e-12)
        P[m - 1] = P[m - 2] + d * float((P[m - 1] - P[m - 2]) @ d)
        P.pop(m - 2)
        arcs = [a for a in arcs if a["begIndex"] != m - 2]
        changed = True
    m = len(P)
    arcb = {a["begIndex"]: a for a in arcs}
    if m >= 3 and 0 in arcb and 1 not in arcb and alen(0) < t:                     # first edge
        d = P[2] - P[1]
        d = d / max(np.linalg.norm(d), 1e-12)
        P[0] = P[1] - d * float((P[1] - P[0]) @ d)
        P.pop(1)
        arcs = [{**a, "begIndex": a["begIndex"] - 1, "endIndex": a["endIndex"] - 1} for a in arcs if a["begIndex"] != 0]
        changed = True
    if not changed:
        return path
    return {**path, "points": [list(map(float, p)) for p in P], "arcs": arcs}


def _wall_q_drop_end_arcs(q):
    """WALL params with end-cap arcs dropped (F5), or None when nothing changes."""
    if "path" not in q:
        return None
    path = _drop_end_arcs(q["path"], float(q["thickness"]))
    if path is q["path"]:
        return None
    rev = [o for o in q.get("revise", []) if o.get("op") != "wall_arcs"]
    if path["arcs"]:
        rev = [{"op": "wall_arcs"}] + rev
    return {**q, "path": path, "revise": rev}


def _shift(pa, o):
    return {"points": [list(map(float, np.asarray(p, float) - o)) for p in pa["points"]],
            "arcs": [dict(a) for a in pa["arcs"]]}


def _polygon(outer, holes=()):
    """points/arcs loops -> valid shapely Polygon, or None."""
    try:
        A = _dense(outer["points"], outer["arcs"])
        if len(A) < 3:
            return None
        g = Polygon(A, [d for d in (_dense(h["points"], h["arcs"]) for h in holes) if len(d) >= 3]).buffer(0)
    except Exception:
        return None
    if g.is_empty or g.geom_type != "Polygon":
        return None
    return g


def _is_circle(loop):
    s = loop["segs"]
    if not s or any(x["t"] != "arc" for x in s) or len(s) > 2:
        return None
    c = np.array(s[0]["c"])
    if any(np.linalg.norm(np.array(x["c"]) - c) > 1e-3 for x in s):
        return None
    return c, float(np.mean([x["r"] for x in s]))


# ------------------------------------------------------------------ prisms: the predicted solid of a member
def _prism(o, e1, e2, d, l0, l1, outer, holes=()):
    return {"o": np.asarray(o, float), "e1": np.asarray(e1, float), "e2": np.asarray(e2, float),
            "d": np.asarray(d, float), "l0": float(l0), "l1": float(l1), "outer": np.asarray(outer, float),
            "holes": [np.asarray(h, float) for h in holes if len(h) >= 3]}


def _poly_prisms(g, z0, z1):
    out = []
    for q in getattr(g, "geoms", [g]):
        if q.geom_type == "Polygon" and not q.is_empty and q.area > 1e-8:
            out.append(_prism((0, 0, 0), (1, 0, 0), (0, 1, 0), Z3, z0, z1, np.array(q.exterior.coords)[:-1],
                              [np.array(h.coords)[:-1] for h in q.interiors]))
    return out


def _footprint(path, origin, t, ref):
    """Plan footprint of a wall path (final geometry: arcs on). ref Outside: material LEFT of the reference line."""
    P = _dense(path["points"], path.get("arcs", []), closed=bool(path.get("closed"))) + np.asarray(origin)[:2]
    if len(P) < 2:
        return Polygon()
    if path.get("closed"):
        ring = Polygon(P).buffer(0)
        if ring.is_empty:
            return Polygon()
        if ref == "Outside":
            return (ring.difference(ring.buffer(-t, join_style=2, mitre_limit=10)) if _signed_area(P) > 0
                    else ring.buffer(t, join_style=2, mitre_limit=10).difference(ring))
        return ring.buffer(t / 2, join_style=2, mitre_limit=10).difference(ring.buffer(-t / 2, join_style=2,
                                                                                         mitre_limit=10))
    ln = LineString(P)
    if ref == "Outside":
        return ln.buffer(t, single_sided=True, join_style=2, mitre_limit=10)
    return ln.buffer(t / 2, cap_style=2, join_style=2, mitre_limit=10)


def _band_region(side, side_b, closed):
    A = _dense(side["points"], side["arcs"], closed=closed)
    B = _dense(side_b["points"], side_b["arcs"], closed=closed)
    if len(A) < 2 or len(B) < 2:
        return Polygon()
    if closed:
        pa, pb = Polygon(A).buffer(0), Polygon(B).buffer(0)
        return pa.symmetric_difference(pb)
    return Polygon(np.vstack([A, B[::-1]])).buffer(0)


def member_prisms(tool, q, part, V, virtual):
    """Prisms (final geometry) + segment count + loop points (for the DRAWING critic) of one Writer element."""
    zlo, zhi = float(V[:, 2].min()), float(V[:, 2].max())
    loops = []
    if tool == "SLAB":
        top = float(q["top"]) if virtual else zhi
        th = float(q["thickness"]) if virtual else zhi - zlo
        holes = [np.asarray(h, float)[:, :2] for h in (q.get("holes") or [])]
        sa = next((o for o in q.get("revise", []) if o["op"] == "slab_arcs"), None)
        if sa:
            og = np.asarray(sa["origin"])[:2]
            outer = _dense(sa["loops"][0]["points"], sa["loops"][0]["arcs"]) + og
            holes += [_dense(h["points"], h["arcs"]) + og for h in sa["loops"][1:]]
            nseg = len(sa["loops"][0]["points"]) + sum(len(h["points"]) for h in sa["loops"][1:])
            loops.append({**sa["loops"][0], "closed": True})
        else:
            ol = q.get("outline")
            if not ol:
                ax = np.array(part.axes)
                kz = int(np.argmax(np.abs(ax[:, 2])))
                h = [i for i in range(3) if i != kz]
                c, d = np.array(part.center), np.array(part.dims)
                ol = [tuple((c + s1 * ax[h[0]] * d[h[0]] / 2 + s2 * ax[h[1]] * d[h[1]] / 2)[:2])
                      for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            outer = np.asarray(ol, float)[:, :2]
            nseg = len(outer) + sum(len(h) for h in holes)
            loops.append({"points": outer.tolist(), "arcs": [], "closed": True})
        for o in q.get("revise", []):
            if o["op"] == "openings":
                holes += [np.asarray(x["loop"], float)[:, :2] for x in o["openings"]]
        return [_prism((0, 0, 0), (1, 0, 0), (0, 1, 0), Z3, top - th, top, outer, holes)], nseg, loops
    if tool == "WALL":
        if "path" in q:
            path = q["path"]
            fp = _footprint(path, q["origin"], float(q["thickness"]), q.get("ref"))
            z0, h = float(q["z0"]), float(q["height"])
            n = len(path["points"]) - (0 if path.get("closed") else 1)
            loops.append({"points": path["points"], "arcs": path.get("arcs", []), "closed": bool(path.get("closed"))})
            return _poly_prisms(fp, z0, z0 + h), 2 * n + (0 if path.get("closed") else 2), loops
        d = np.array(q["direction"], float)[:2]
        d /= np.linalg.norm(d)
        c = np.array(part.center)
        L = float(np.ptp((V[:, :2] - c[:2]) @ d))
        t = float(q["thickness"])
        nr = np.array([-d[1], d[0]])
        rect = [c[:2] + s1 * d * L / 2 + s2 * nr * t / 2 for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        return [_prism((0, 0, 0), (1, 0, 0), (0, 1, 0), Z3, zlo, zhi, rect)], 4, loops
    if tool == "COLUMN":
        B = np.asarray(q["box"], float) if "box" in q else V
        lo, hi = B.min(0), B.max(0)
        c = (lo + hi) / 2
        if q.get("section") == "circle":
            r = float(q["diameter"]) / 2
            t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
            outer = c[:2] + r * np.c_[np.cos(t), np.sin(t)]
        else:
            outer = [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])]
        return [_prism((0, 0, 0), (1, 0, 0), (0, 1, 0), Z3, lo[2], hi[2], outer)], 4, loops
    if tool == "BEAM":
        a = np.array(q.get("axis") or part.axes[2], float)[:2]
        a /= np.linalg.norm(a)
        c = np.array(part.center)
        L = float(np.ptp((V[:, :2] - c[:2]) @ a))
        perp = np.array([-a[1], a[0]])
        a3, p3 = np.r_[a, 0.0], np.r_[perp, 0.0]
        prof = next((o for o in q.get("revise", []) if o["op"] == "profile"), None)
        nseg = 4
        if q.get("section") == "circle":
            r = float(q["diameter"]) / 2
            t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
            sec = r * np.c_[np.cos(t), np.sin(t)]
        elif prof:
            sec = _dense(prof["loops"][0]["points"], prof["loops"][0]["arcs"])
            nseg = len(prof["loops"][0]["points"])
            loops.append({**prof["loops"][0], "closed": True})
        else:
            w, h = float(np.ptp(V[:, :2] @ perp)), float(np.ptp(V[:, 2]))
            sec = np.array([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)])
        o = np.r_[c[:2], c[2]]
        return [_prism(o, p3, Z3, a3, -L / 2, L / 2, sec)], nseg, loops
    if tool == "SHELL":
        f = q["frame"]
        u, n = np.array(f["u"], float), np.array(f["n"], float)
        ou, ow = f["origin_uw"]
        o = u * ou + Z3 * ow
        if q["kind"] == "board":
            con = next((x for x in q.get("revise", []) if x["op"] == "shell_contour"), None)
            if con:
                sec = _dense(con["loops"][0]["points"], con["loops"][0]["arcs"])
                nseg = len(con["loops"][0]["points"])
                loops.append({**con["loops"][0], "closed": True})
            else:
                W, H = q["width"], q["height"]
                sec = np.array([(-W / 2, -H / 2), (W / 2, -H / 2), (W / 2, H / 2), (-W / 2, H / 2)])
                nseg = 4
            return [_prism(o, u, Z3, n, f["nmin"], f["nmin"] + float(q["thickness"]), sec)], nseg, loops
        reg = _band_region(q["side"], q["side_b"], bool(q["closed"]))
        k = len(q["side"]["points"])
        nseg = 2 * k + (0 if q["closed"] else 2)
        loops.append({**q["side"], "closed": bool(q["closed"])})
        out = []
        for g in getattr(reg, "geoms", [reg]):
            if g.geom_type == "Polygon" and g.area > 1e-8:
                out.append(_prism(o, u, Z3, n, f["nmin"], f["nmin"] + f["ext"], np.array(g.exterior.coords)[:-1],
                                  [np.array(h.coords)[:-1] for h in g.interiors]))
        return out, nseg, loops
    raise ValueError(tool)


def _edge_tangents(P, i, arcb):
    """(start tangent, end tangent) unit vectors of edge i of a points/arcs loop."""
    a, b = np.asarray(P[i], float)[:2], np.asarray(P[(i + 1) % len(P)], float)[:2]
    d = b - a
    th = np.arctan2(d[1], d[0])
    s = arcb.get(i, 0.0) or 0.0
    t0, t1 = th - s / 2, th + s / 2
    return np.array([np.cos(t0), np.sin(t0)]), np.array([np.cos(t1), np.sin(t1)])


def arc_errors(pa, one_sided=True):
    """Per arc of a loop / path: |sweep - turn| (deg) where turn = signed angle from the previous edge's end tangent
    to the next edge's start tangent. 0 = the arc is tangent to both neighbours and closes the corner exactly.
    Arcs at the open ends of a path have no corner to close: skipped."""
    P = pa["points"]
    m = len(P)
    closed = pa.get("closed", True)
    arcb = {a["begIndex"]: float(a["arcAngle"]) for a in pa.get("arcs", [])}
    out = []
    for i, s in arcb.items():
        if m < 3 or (not closed and (i == 0 or i >= m - 2)):
            continue
        _, tin = _edge_tangents(P, (i - 1) % m, arcb)
        tout, _ = _edge_tangents(P, (i + 1) % m, arcb)
        a0, a1 = _edge_tangents(P, i, arcb)
        ang = lambda u, v: abs(np.arctan2(u[0] * v[1] - u[1] * v[0], float(u @ v)))
        turn = np.arctan2(tin[0] * tout[1] - tin[1] * tout[0], float(tin @ tout))
        err = abs((s - turn + np.pi) % (2 * np.pi) - np.pi)
        tol = np.radians(ARC_TOL_DEG)
        if one_sided and (ang(tin, a0) <= tol) != (ang(a1, tout) <= tol):   # tangent on one side only: a fillet that used up
            q = abs(s) / (np.pi / 2)                           # its straight edge (a sharp corner beside it)
            if round(q) >= 1:                                  # closes a quarter turn (or two)
                err = min(err, abs(q - round(q)) * np.pi / 2)
        out.append(float(np.degrees(err)))
    return out


def _has_detail(pa, tol=0.005):
    """DRAWING lens: a straight edge shorter than 5 mm between two straight edges (a step / notch kept as shape).
    Short tangent stubs next to arcs are fit leftovers, not detail."""
    P = [np.asarray(p, float)[:2] for p in pa["points"]]
    m = len(P)
    closed = pa.get("closed", True)
    arcb = {a["begIndex"] for a in pa.get("arcs", [])}
    n = m if closed else m - 1
    for i in range(n):
        if i in arcb:
            continue
        pv, nx = (i - 1) % m, (i + 1) % m
        if not closed and (i == 0 or i == n - 1):
            continue
        if pv in arcb or nx in arcb:
            continue
        if np.linalg.norm(P[(i + 1) % m] - P[i]) < tol:
            return True
    return False


def _prism_volume(pr):
    try:
        a = Polygon(pr["outer"], pr["holes"]).buffer(0).area
    except Exception:
        a = abs(_signed_area(pr["outer"]))
    return a * (pr["l1"] - pr["l0"])


def _prism_z(pr):
    pts = []
    for l in (pr["l0"], pr["l1"]):
        P = pr["o"] + pr["outer"][:, :1] * pr["e1"] + pr["outer"][:, 1:2] * pr["e2"] + l * pr["d"]
        pts.append(P[:, 2])
    z = np.concatenate(pts)
    return float(z.min()), float(z.max())


def _raster_prisms(prisms, frame, view, like):
    """Union of prisms rasterised on the grid of the real silhouette `like` (same convention as cad)."""
    iu, iv = cad.VIEWS[view]
    w = 3 - iu - iv
    R = np.stack([frame["x"], frame["y"], frame["z"]])
    lo, res = np.array(like["lo"]), like["res"]
    H, Wd = like["mask"].shape
    total = np.zeros((H, Wd), bool)
    for pr in prisms:
        img = Image.new("L", (Wd, H), 0)
        dr = ImageDraw.Draw(img)

        def px(loop, l):
            P3 = pr["o"] + loop[:, :1] * pr["e1"] + loop[:, 1:2] * pr["e2"] + l * pr["d"]
            Q = cad.to_frame(P3, frame)[:, [iu, iv]]
            return [(float(a), float(b)) for a, b in (Q - lo) / res]

        dw = abs(float((R @ pr["d"])[w]))
        if dw > 0.999:                                   # looking along the sweep: the section, holes cut
            dr.polygon(px(pr["outer"], pr["l0"]), fill=255, outline=255)
            for h in pr["holes"]:
                dr.polygon(px(h, pr["l0"]), fill=0, outline=0)
        else:                                            # across the sweep: side faces + caps
            for loop in [pr["outer"]]:
                b0, b1 = px(loop, pr["l0"]), px(loop, pr["l1"])
                m = len(b0)
                for i in range(m):
                    j = (i + 1) % m
                    dr.polygon([b0[i], b0[j], b1[j], b1[i]], fill=255, outline=255)
                if dw > 0.02:
                    dr.polygon(b0, fill=255, outline=255)
                    dr.polygon(b1, fill=255, outline=255)
        total |= np.array(img) > 0
    return total


# ------------------------------------------------------------------ scoring
def _boundary(m):
    return m & ~ndimage.binary_erosion(m)


class _RealView:
    def __init__(self, sil):
        self.sil = sil
        self.mask = sil["mask"]
        self.bd = _boundary(self.mask)
        self.dt = ndimage.distance_transform_edt(~self.bd) if self.bd.any() else None


def _edge_mm(pred, rv):
    if rv.dt is None:
        return 0.0 if not pred.any() else float("inf")
    bp = _boundary(pred)
    if not bp.any():
        return float("inf")
    d1 = float(rv.dt[bp].mean())
    d2 = float(ndimage.distance_transform_edt(~bp)[rv.bd].mean())
    return (d1 + d2) / 2 * rv.sil["res"] * 1000


def _iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


# ------------------------------------------------------------------ candidates
def _cand(source, geon, members, k, part=None, subparts=None):
    tools = sorted(m[0] for m in members)
    tool = tools[0] if len(set(tools)) == 1 and len(tools) == 1 else ("BOARDS" if len(tools) > 1 else tools[0])
    return {"part": k, "source": source, "geon": geon, "tool": tool, "members": members, "sig": tuple(tools),
            "rules_part": part, "subparts": subparts}


def _rules_candidates(k, p, subs):
    if p.tool == "BOARDS":
        subs2 = []
        for b, sp in subs:                                    # F5 on the rules board paths too
            q2 = _wall_q_drop_end_arcs(sp.params) if sp.tool == "WALL" else None
            subs2.append((b, dc_replace(sp, params=q2) if q2 is not None else sp))
        subs = subs2
        members = [(sp.tool, sp.params, sp, True) for _, sp in subs]
        if not members:
            return []
        return [_cand("rules", p.reason, members, k, subparts=subs)]
    if p.tool in EDIT_COST and p.tool != "MORPH":
        q2 = _wall_q_drop_end_arcs(p.params) if p.tool == "WALL" else None
        if q2 is not None:
            p = dc_replace(p, params=q2)
        return [_cand("rules", p.reason, [(p.tool, p.params, p, False)], k, part=p)]
    if p.tool == "MORPH":
        return [_cand("rules", p.reason, [("MORPH", {}, p, False)], k, part=p)]
    return []


def _base_part(k, V, tool, reason, params, center=None):
    d, ax, c = _obb(V)
    return Part(index=k, tool=tool, reason=reason, dims=[float(x) for x in d],
                center=[float(x) for x in (c if center is None else center)], axes=ax.tolist(),
                volume=float(np.prod(d)), params=params)


def _single_or_subs(source, geon, k, body, V, members):
    """members [(tool, params, center|None)] -> candidate with Writer-ready Parts."""
    parts = [(t, q, _base_part(k, V, t, f"geon: {geon}", q, c)) for t, q, c in members]
    if len(parts) == 1:
        t, q, P = parts[0]
        return _cand(source, geon, [(t, q, P, False)], k, part=P)
    subs = [({**body, "meta": {**body.get("meta", {}), "src": k, "sub": j}}, P) for j, (_, _, P) in enumerate(parts)]
    return _cand(source, geon, [(t, q, P, True) for t, q, P in parts], k, subparts=subs)


def _plan_candidates(k, body, V, frame, items, gc):
    out = []
    if not items:
        return out
    o = np.asarray(frame["o"])
    X, Y = np.asarray(frame["x"])[:2], np.asarray(frame["y"])[:2]
    xf = lambda P: o[:2] + P[:, :1] * X + P[:, 1:2] * Y
    zlo, zhi = float(V[:, 2].min()), float(V[:, 2].max())
    H = zhi - zlo
    # (1) plan profile swept up -> SLAB
    slabs, bands = [], []
    for it in items:
        outer = _segs_to_pa(it["outer"], xf, ccw=True)
        holes = [_segs_to_pa(h, xf, ccw=False) for h in it["holes"]]
        og = np.mean(np.asarray(outer["points"]), axis=0)
        rel = [_shift(outer, og)] + [_shift(h, og) for h in holes]
        sq = [tuple(np.array(p) + og) for p in _square_loop(rel[0])] if rel[0]["arcs"] else \
            [tuple(map(float, p)) for p in outer["points"]]
        if len(sq) < 3 or not Polygon(sq).is_valid:
            sq = [tuple(map(float, p)) for p in outer["points"]]
        openings = []
        for h, hr in zip(holes, rel[1:]):
            hs = [np.array(p) + og for p in (_square_loop(hr) if hr["arcs"] else hr["points"])]
            if len(hs) < 3:
                continue
            mrr = Polygon(hs).minimum_rotated_rectangle
            openings.append({"loop": [list(map(float, p)) for p in hs],
                             "rect": Polygon(hs).area / max(mrr.area, 1e-12) > 0.98,
                             "round": len(hr["arcs"]) > 0 and len(hr["points"]) <= 4})
        rev = ([{"op": "slab_arcs", "origin": og.tolist(), "loops": [rel[0]]}] if rel[0]["arcs"] else []) + \
              ([{"op": "openings", "openings": openings}] if openings else [])
        slabs.append(("SLAB", {"outline": sq, "holes": [], "top": zhi, "thickness": H, "revise": rev}, None))
        # (2) thin plan band -> WALL path along the band (C / L / ring shapes)
        poly = _polygon(outer, holes)
        if poly is None:
            bands = None
            continue
        t = 2 * poly.area / max(poly.length, 1e-9)
        long_band = poly.length / (2 if not holes else 4) >= 4.5 * t     # a disk / square is not a band
        if bands is not None and t <= BAND_MAX and H >= t and long_band:
            org = np.array(poly.centroid.coords[0])
            res = _band_path(outer, holes, t, gc)
            if res is not None:
                path, tw = res
                path = {**path, "points": [list(np.asarray(p) - org) for p in path["points"]]}
            else:                                          # rounded ends: the board rule's silhouette splitter
                try:
                    path, tw = _wall_path(orient(poly, 1.0), org, {"fit": True}, gc)
                except Exception:
                    path = None
                if path is not None and not path["closed"]:
                    path = _trim_stubs(path, tw)
            if path is None or len(path["points"]) < 2:
                bands = None
                continue
            path = _drop_end_arcs(path, tw)
            bands.append(("WALL", {"path": path, "origin": org.tolist(), "z0": zlo, "height": H, "thickness": tw,
                                   "ref": "Outside", "revise": [{"op": "wall_arcs"}] if path["arcs"] else []}, None))
        else:
            bands = None
    pmax = float(max(np.ptp(V[:, 0]), np.ptp(V[:, 1])))
    if bands and len(bands) == len(items):
        out.append(_single_or_subs("geon", "plan band swept up -> WALL path", k, body, V, bands))
    elif H < 4 * pmax:                                    # a tall thin prism is a rod (column), not a slab
        out.append(_single_or_subs("geon", "plan profile swept up -> SLAB", k, body, V, slabs))
    # (3) circle / small plan swept up -> COLUMN
    if len(items) == 1 and not items[0]["holes"]:
        lo, hi = V.min(0), V.max(0)
        circ = _is_circle(items[0]["outer"])
        if circ is not None and H >= 1.5 * 2 * circ[1]:
            out.append(_single_or_subs("geon", "circle swept up -> COLUMN", k, body, V, [
                ("COLUMN", {"box": [lo.tolist(), hi.tolist()], "section": "circle", "diameter": 2 * circ[1]}, None)]))
        elif circ is None and len(items[0]["outer"]["segs"]) == 4 and max(hi[:2] - lo[:2]) <= 0.12 \
                and H >= 4 * max(hi[:2] - lo[:2]) and max(hi[:2] - lo[:2]) < 2 * min(hi[:2] - lo[:2]):
            # compact plan only (boards._compact): a thin plan rectangle is a board standing up, not a column
            out.append(_single_or_subs("geon", "small rectangle swept up -> COLUMN", k, body, V, [
                ("COLUMN", {"box": [lo.tolist(), hi.tolist()], "section": "rect"}, None)]))
    return out


def _profile_candidates(k, body, V, frame, view, items, gc):
    """Front (frame x, z) or side (frame y, z) profile swept along the remaining horizontal axis."""
    if not items:
        return []
    ax = {"x": np.asarray(frame["x"]), "y": np.asarray(frame["y"])}
    iu = cad.VIEWS[view][0]
    a_u = ax["x"] if iu == 0 else ax["y"]
    n = ax["y"] if iu == 0 else ax["x"]
    u = np.array([-n[1], n[0], 0.0])                      # base plane stays right-handed (Writer.shell)
    mirror = float(a_u @ u) < 0
    o = np.asarray(frame["o"])

    def xf(P):
        P3 = o + P[:, :1] * a_u + P[:, 1:2] * Z3
        return np.c_[P3 @ u, P3[:, 2]]

    s = V @ n
    nmin, ext = float(s.min()), float(np.ptp(s))
    gcn = float(np.r_[gc, 0] @ n) if gc is not None else None
    members, kinds = [], []
    for it in items:
        outer = _segs_to_pa(it["outer"], xf, mirror, ccw=True)
        holes = [_segs_to_pa(h, xf, mirror, ccw=True) for h in it["holes"]]
        poly = _polygon(outer, holes)
        if poly is None:
            return []
        (u0, z0, u1, z1) = poly.bounds
        W, Hh = u1 - u0, z1 - z0
        rect = not holes and not outer["arcs"] and len(outer["points"]) == 4 and \
            poly.area > 0.97 * poly.minimum_rotated_rectangle.area
        circ = _is_circle(it["outer"]) if not holes else None
        t = 2 * poly.area / max(poly.length, 1e-9)
        cu, cz = (u0 + u1) / 2, (z0 + z1) / 2
        centre = cu * u + (nmin + ext / 2) * n
        centre[2] = cz
        frm = {"origin_uw": [cu, cz], "u": u.tolist(), "n": n.tolist(), "nmin": nmin, "ext": ext}
        panel = min(W, Hh) >= 3 * ext                      # classify panel_ratio: a board, not a rod
        if rect and ext <= BAND_MAX and panel:             # rectangle, thin -> a vertical board (Wall)
            far_max = gcn is None or abs(nmin + ext - gcn) >= abs(nmin - gcn)
            nf = nmin + ext if far_max else nmin
            dd = u if far_max else -u                      # material (towards the other face) on the left
            ua, ub = (u0, u1) if far_max else (u1, u0)
            b = (ua * u + nf * n)[:2]
            e = (ub * u + nf * n)[:2]
            og = (b + e) / 2
            members.append(("WALL", {"path": {"points": [(b - og).tolist(), (e - og).tolist()], "arcs": [],
                                              "closed": False}, "origin": og.tolist(), "z0": z0, "height": Hh,
                                     "thickness": ext, "ref": "Outside", "revise": []}, None))
            kinds.append("rectangle -> WALL")
        elif rect and ext >= 4 * max(W, Hh) and max(W, Hh) < 3 * min(W, Hh):    # rod section, not a board
            members.append(("BEAM", {"section": "rect", "axis": n.tolist(), "width": W, "height": Hh}, centre))
            kinds.append("rectangle rod -> BEAM")
        elif circ is not None and ext >= 1.5 * 2 * circ[1]:
            members.append(("BEAM", {"section": "circle", "diameter": 2 * circ[1], "axis": n.tolist()}, centre))
            kinds.append("circle rod -> BEAM")
        elif t <= BAND_MAX and (holes or not rect):
            og = np.array([cu, cz])
            if len(holes) == 1:
                side = _shift(outer, og)
                side_b = _shift(holes[0], og)
                sq = _square_loop(side) if side["arcs"] else side["points"]
                members.append(("SHELL", {"kind": "band", "frame": frm, "side": side, "side_b": side_b,
                                          "side_square": [list(map(float, p)) for p in sq], "closed": True,
                                          "thickness": t, "revise": [{"op": "shell_profile"}]}, None))
                kinds.append("ring band -> SHELL")
            elif not holes:
                band = _band([_shift(outer, og)])
                if band is None:
                    return []
                members.append(("SHELL", {"kind": "band", "frame": frm, "side": band["side"],
                                          "side_b": band["side_b"], "side_square": band["side_square"],
                                          "closed": False, "thickness": band["thickness"],
                                          "revise": [{"op": "shell_profile"}]}, None))
                kinds.append("open band -> SHELL")
            else:
                return []
        elif not holes and not rect and ext <= BAND_MAX:   # flat board shaped in its own plane
            rel = _shift(outer, np.array([cu, cz]))
            members.append(("SHELL", {"kind": "board", "frame": frm, "width": W, "height": Hh, "thickness": ext,
                                      "revise": [{"op": "shell_contour", "loops": [rel]}]}, None))
            kinds.append("shaped flat board -> SHELL")
        elif not holes and not rect:                       # thick shaped section: Profile (last resort)
            rel = _shift(outer, np.array([cu, cz]))
            members.append(("BEAM", {"section": "rect", "axis": n.tolist(), "width": W, "height": Hh,
                                     "revise": [{"op": "profile", "elem": "beam", "loops": [rel]}]}, centre))
            kinds.append("shaped section -> BEAM + Profile")
        else:
            return []
    geon = f"{view.lower()} profile swept horizontally: " + ", ".join(sorted(set(kinds)))
    return [_single_or_subs("geon", geon, k, body, V, members)]


# ------------------------------------------------------------------ the judge
def _feature_thickness(outl):
    t = np.inf
    for items in outl.values():
        for it in items:
            try:
                g = Polygon(cad.sample_loop(it["outer"]), [cad.sample_loop(h) for h in it["holes"]]).buffer(0)
            except Exception:
                continue
            if g.area > 0:
                t = min(t, 2 * g.area / g.length)
    return float(t)


def _visibility(V, polys, views_info, k):
    if not views_info:
        return 1.0, {}
    seen = views_info.get("visible", {}).get(str(k), {})
    ids = cad._polys_idx(polys)
    best, per = 0.0, {}
    for v in views_info["views"]:
        if not (v["name"].startswith("ELEVATION") or v["name"] == "KEY PLAN"):
            continue
        res = float(v.get("res_m", views_info.get("res_m", 0.004)))
        P = np.c_[V @ np.asarray(v["u_axis"]), V @ np.asarray(v["v_axis"])]
        lo = P.min(0) - 2 * res
        shape = (int(np.ceil(np.ptp(P[:, 1]) / res)) + 5, int(np.ceil(np.ptp(P[:, 0]) / res)) + 5)
        exp = int(cad._raster_polys(P, ids, res, lo, shape).sum())
        if exp:
            sh = min(1.0, seen.get(v["name"], 0) / exp)
            per[v["name"]] = round(sh, 3)
            best = max(best, sh)
    return max(VIS_FLOOR, best), per


def _score(c, real, frame, V, ctx):
    prisms, nseg, loops = [], 0, []
    tools = [m[0] for m in c["members"]]
    morph = tools == ["MORPH"]
    if morph:
        pred = {vn: rv.mask.copy() for vn, rv in real.items()}
        nseg = ctx["morph_faces"]
    else:
        for tool, q, P, virtual in c["members"]:
            pr, ns, lp = member_prisms(tool, q, P, V, virtual)
            prisms += pr
            nseg += ns
            loops += lp
        pred = {vn: _raster_prisms(prisms, frame, vn, rv.sil) for vn, rv in real.items()}
    ious = {vn: _iou(pred[vn], rv.mask) for vn, rv in real.items()}
    edges = {vn: _edge_mm(pred[vn], rv) for vn, rv in real.items()}
    iou = min(ious.values())
    em = float(np.mean(list(edges.values())))
    edge = 1 - _clamp(em / EDGE_TOL_MM)
    nmem = max(1, len(c["members"]))
    seg_eff = nseg / nmem + EXTRA_ELEMENT_SEGS * (nmem - 1)     # per-element shape + a cost per extra element
    simple = _clamp(1 / (1 + 0.05 * (seg_eff - 4)))
    wi, we, ws = W_FIT_THIN if ctx["thin"] else W_FIT
    fit = wi * iou + we * edge + ws * simple
    crit = {}
    # MAKER: stock board thickness, or a hollow part built as boards; a solid standing for a hollow part
    if not morph:
        th = [float(q["thickness"]) for t, q, _, _ in c["members"] if t in ("SLAB", "WALL", "SHELL") and "thickness" in q]
        vol = sum(_prism_volume(p) for p in prisms)
        maker = 0.0
        if th and all(min(abs(x * 1000 - s) for s in STOCK_MM) <= 2 for x in th):
            maker = 0.05
        if not ctx["hollow"] and ctx["volume"] and vol > OVERFILL * ctx["volume"]:
            maker = -0.05                                 # a solid part built > 20 % bigger: material that is not there
        if ctx["hollow"] and ctx["volume"]:
            if vol > 1.6 * ctx["volume"]:
                maker = -0.10
            elif all(t in ("SLAB", "WALL", "SHELL") for t in tools):
                maker = max(maker, 0.05)
        if maker:
            crit["MAKER"] = maker
        crit["_vol_ratio"] = round(vol / ctx["volume"], 3) if ctx["volume"] else None
    # DRAWING: detail under 5 mm kept; a real plan / profile corner radius >= 5 mm dropped (shape, not detail)
    unexp = 0
    if not morph:
        dts = {}
        for vn, mid, thr in ctx.get("fillets", []):
            rv = real[vn]
            if vn not in dts:
                bp = _boundary(pred[vn])
                dts[vn] = ndimage.distance_transform_edt(~bp) if bp.any() else None
            if dts[vn] is None:
                unexp += 1
                continue
            res = rv.sil["res"]
            col, row = np.round((mid - np.asarray(rv.sil["lo"])) / res).astype(int)
            row, col = min(max(row, 0), rv.mask.shape[0] - 1), min(max(col, 0), rv.mask.shape[1] - 1)
            if dts[vn][row, col] * res > thr:
                unexp += 1
    drawing = 0.0
    if morph:
        if ctx["morph_small_edges"]:
            drawing -= 0.05
    elif any(_has_detail(pa) for pa in loops):
        drawing -= 0.05
    if unexp:
        drawing -= 0.05
    if drawing:
        crit["DRAWING"] = drawing
    # arc consistency (F4): arcs that close their corner / (arcs checked + real fillets the candidate drops)
    errs = [e for pa in loops for e in arc_errors(pa)]
    n_ok = sum(e <= ARC_TOL_DEG for e in errs)
    arc_ok = 1.0 if not errs and not unexp else n_ok / (len(errs) + unexp)
    # DOUBT: heights on the datums
    if not morph and ctx["datums"] is not None and prisms:
        zs = [z for p in prisms for z in _prism_z(p)]
        if all(np.min(np.abs(ctx["datums"] - z)) <= DATUM_TOL for z in zs):
            crit["DOUBT"] = 0.02
    edit = max(EDIT_COST.get(t, 0.15) for t in tools)
    if any(o.get("op") == "profile" for _, q, _, _ in c["members"] for o in (q.get("revise") or [])):
        edit = max(edit, EDIT_PROFILE)
    crit["EDIT"] = -edit
    total = fit + sum(v for kk, v in crit.items() if not kk.startswith("_"))
    c["pred"] = pred
    c["score"] = {"iou": {vn: round(v, 4) for vn, v in ious.items()}, "iou_min": round(iou, 4),
                  "edge_mm": {vn: round(v, 2) for vn, v in edges.items()}, "edge": round(edge, 4),
                  "segments": int(nseg), "segments_eff": round(seg_eff, 1), "simple": round(simple, 4), "fit": round(fit, 4),
                  "critics": crit, "total": round(total, 4),
                  "arcs": len(errs), "arcs_ok": int(n_ok), "fillets_real": len(ctx.get("fillets", [])),
                  "fillets_dropped": int(unexp), "arc_ok": round(arc_ok, 4)}
    return c


def _winner_for_lower(c):
    w = {"tool": c["tool"], "params": {}, "geon": c["geon"], "source": c["source"], "score": c["score"]}
    if c["subparts"]:
        w["subparts"] = c["subparts"]
    else:
        tool, q, P, _ = c["members"][0]
        w["tool"], w["params"] = tool, q
        if tool != "MORPH" or c["source"] == "rules":
            w["part"] = P
    return w


def _ring_t(it):
    try:
        g = Polygon(cad.sample_loop(it["outer"]), [cad.sample_loop(h) for h in it["holes"]]).buffer(0)
        return 2 * g.area / max(g.length, 1e-12)
    except Exception:
        return np.inf


def _real_fillets(outl, sils):
    """Snapped fillets (r >= 5 mm) of the real outlines: (view, arc mid point (u, v), tolerance m). A candidate whose
    predicted boundary misses the mid point by more than half the sharp-corner gap r (1 - cos(turn / 2)), capped at
    2 mm, floored at 1.5 px, drops that corner."""
    out = []
    for vn, items in outl.items():
        res = sils[vn]["res"]
        for it in items:
            for lp in [it["outer"]] + it["holes"]:
                for sg in lp["segs"]:
                    if sg["t"] != "arc" or not sg.get("snap") or sg["r"] < cad.FILLET_MIN_R:
                        continue
                    mid = np.asarray(sg["c"]) + sg["r"] * cad._unit_mid(sg)
                    gap = sg["r"] * (1 - np.cos(min(abs(sg["sweep"]), np.pi) / 2))
                    out.append((vn, mid, max(1.5 * res, min(0.002, 0.5 * gap))))
    return out


def judge(data: dict, views: dict | None = None, log=print, only=None):
    """Stages 3-5. Returns (decisions for lower(), info {per-part candidates summary, seconds})."""
    t0 = time.time()
    bodies = bodies_of(data)
    rules = classify(data)                                    # sets meta.group_center on the bodies
    t_cls = time.time() - t0
    edata, eparts = expand(data, rules)                       # rules BOARDS -> (virtual body, Part) per board
    ebodies = bodies_of(edata)
    subs_of: dict[int, list] = {}
    for j in range(len(bodies), len(ebodies)):
        subs_of.setdefault(ebodies[j]["meta"]["src"], []).append((ebodies[j], eparts[j]))
    datums = None
    if views and views.get("datums_mm") is not None:
        datums = float(views["lo"][2]) + np.array(views["datums_mm"], float) / 1000.0
    from ..writer import merge_coplanar
    decisions, info = [], {}
    for k, body in enumerate(bodies):
        p = rules[k]
        if only is not None and k not in only:
            continue
        if p.tool in ("SKIP", "OBJECT"):
            w = {"tool": p.tool, "params": {}, "geon": p.reason, "source": "rules", "part": p}
            decisions.append({"part": k, "winner": w, "runner_up": None, "confidence": 1.0,
                              "action": "skip" if p.tool == "SKIP" else "object",
                              "why": [f"rules: {p.tool} ({p.reason})", "not judged (out of scope for native tools)"]})
            continue
        V = _V(body)
        polys = body.get("polygons", [])
        frame = cad.frame_of(V)
        ext = np.ptp(cad.to_frame(V, frame), axis=0)
        sils = cad.silhouettes(V, polys, frame, 0.001)
        outl = {vn: cad.outline(s) for vn, s in sils.items()}
        feat = _feature_thickness(outl)                       # thinnest band in any view (a sheet, not the bbox)
        thin = min(float(ext.min()), feat) < THIN
        if thin:                                              # one pixel is a big share of a thin band: re-read
            sils = cad.silhouettes(V, polys, frame, THIN_RES)
            outl = {vn: cad.outline(s) for vn, s in sils.items()}
        filled = False
        rings = [it for it in outl["PLAN"] if it["holes"]]
        if rings and all(_ring_t(it) < RING_DRAW for it in rings):   # F3 / L7: a sheet ring encloses its plan
            sils["PLAN"] = {**sils["PLAN"], "mask": ndimage.binary_fill_holes(sils["PLAN"]["mask"])}
            outl["PLAN"] = cad.outline(sils["PLAN"])
            filled = True
        real = {vn: _RealView(s) for vn, s in sils.items()}
        closed = _is_closed(polys)
        vol = _mesh_volume(V, polys) if closed else 0.0
        fill = vol / max(float(np.prod(ext)), 1e-12)
        merged = merge_coplanar(V, [q["vertexIds"] for q in polys])
        small = False
        for f in polys:
            Q = V[f["vertexIds"]]
            if (np.linalg.norm(np.roll(Q, -1, 0) - Q, axis=1) < 0.005).any():
                small = True
                break
        ctx = {"thin": thin, "hollow": closed and fill < 0.6, "volume": vol, "datums": datums,
               "morph_faces": len(merged), "morph_small_edges": small, "fillets": _real_fillets(outl, sils)}
        gc = np.asarray(body.get("meta", {}).get("group_center", V.mean(0)))[:2]
        cands = _rules_candidates(k, p, subs_of.get(k, []))
        try:
            cands += _plan_candidates(k, body, V, frame, outl["PLAN"], gc)
        except Exception as e:                                # a failed hypothesis is just not proposed
            log(f"  #{k} plan geon failed: {e!r}")
        for vn in ("FRONT", "SIDE"):
            try:
                cands += _profile_candidates(k, body, V, frame, vn, outl[vn], gc)
            except Exception as e:
                log(f"  #{k} {vn} geon failed: {e!r}")
        if not any(c["sig"] == ("MORPH",) for c in cands):
            cands.append(_cand("morph", "exact body (always valid)", [("MORPH", {}, None, False)], k))
        scored = []
        for c in cands:
            try:
                scored.append(_score(c, real, frame, V, ctx))
            except Exception as e:
                log(f"  #{k} candidate {c['source']}/{c['tool']} not scored: {e!r}")
        scored.sort(key=lambda c: -c["score"]["total"])
        best = scored[0]
        other = next((c for c in scored[1:] if c["sig"] != best["sig"]), None)
        margin = 1.0 if other is None else _clamp((best["score"]["total"] - other["score"]["total"]) / MARGIN_SPAN)
        vis, vis_per = _visibility(V, polys, views, k)
        arc_ok = best["score"]["arc_ok"]
        conf = best["score"]["fit"] * (0.6 + 0.4 * margin) * (0.8 + 0.2 * vis) * (1 - ARC_CONF + ARC_CONF * arc_ok)
        action = "build" if conf >= BUILD else "flag" if conf >= FLAG else "ask"
        if best["sig"] == ("MORPH",) and action == "build":
            action = "flag"                                    # L8: the fallback is reported, not trusted
        if arc_ok < 1 and action == "build":
            action = "flag"                                    # F4: unclosed arcs / dropped fillets are not trusted
        sc = best["score"]
        why = [f"{best['source']}: {best['tool']} x{len(best['members'])} - {best['geon']}",
               f"fit {sc['fit']:.2f} (iou {sc['iou_min']:.2f}, edge {sc['edge']:.2f}, simple {sc['simple']:.2f}"
               f"{', thin-part weights' if thin else ''}); critics "
               + ", ".join(f"{a} {b:+.2f}" for a, b in sc["critics"].items() if not a.startswith('_')),
               (f"runner-up {other['source']}: {other['tool']} {other['score']['total']:.2f} vs "
                f"{sc['total']:.2f} (margin {margin:.2f})") if other else "no rival tool signature",
               f"visibility {vis:.2f}",
               f"arcs {sc['arcs_ok']}/{sc['arcs']} close their corner, real fillets {sc['fillets_real']} "
               f"(dropped {sc['fillets_dropped']}) -> arc consistency {arc_ok:.2f}"]
        if filled:
            why.append("plan read filled: a closed band < 6 mm encloses its plan (L7)")
        if best["sig"] == ("MORPH",):
            why.append("MORPH winner: no native hypothesis explains the three views well enough")
        dec = {"part": k, "winner": _winner_for_lower(best),
               "runner_up": None if other is None else {"tool": other["tool"], "source": other["source"],
                                                         "geon": other["geon"], "score": other["score"]},
               "confidence": round(float(conf), 4), "action": action, "why": why,
               "margin": round(margin, 4), "visibility": round(vis, 4)}
        decisions.append(dec)
        info[k] = {"thin": thin, "hollow": ctx["hollow"], "plan_filled": filled, "fill": round(fill, 3), "visibility_per_view": vis_per,
                   "candidates": [{"source": c["source"], "tool": c["tool"], "members": list(c["sig"]),
                                   "geon": c["geon"], "score": c["score"]} for c in scored]}
        log(f"#{k:3d} {best['source']:5s} {best['tool']:7s} x{len(best['members']):<2d} conf {conf:.2f} {action:5s} "
            + " | ".join(f"{c['source']}/{c['tool']}x{len(c['members'])} {c['score']['total']:.2f}" for c in scored))
    return decisions, {"parts": info, "seconds": {"classify": round(t_cls, 1), "total": round(time.time() - t0, 1)}}
