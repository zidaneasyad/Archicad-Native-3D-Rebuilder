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

import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import replace as dc_replace

import numpy as np
from PIL import Image, ImageDraw
from n3dr import nd as ndimage
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from ..boards import _trim_stubs, _wall_path, expand
from ..carcass import BOARD_T
from ..openings import built, cut
from ..classify import Part, _band, _is_closed, _mesh_volume, _obb, _square_loop, bodies_of, classify
from . import cad, habits, slicer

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
EDIT_SEO = 0.05                     # per Solid Element Operation operator (carve / subtract readings)
DATUM_TOL = 0.003                   # m
BUILD, FLAG = 0.80, 0.55
MARGIN_SPAN = 0.10
EXTRA_ELEMENT_SEGS = 2              # simple: each extra element of a decomposition costs like 2 more segments
VIS_FLOOR = 0.5
RING_DRAW = 0.006                   # m: a closed plan band thinner than this reads at 1:50 as its filled outline (L7)
SPLIT_FIT = 0.85                    # no native candidate fits this well -> try the SPLIT stage (minima rule)
SPLIT_MIN_SIDE = 0.004              # m: a split cell narrower than this is not a member
SPLIT_SKIP_RULES = 0.97             # a rules candidate this exact (IoU and edge; carcass boards, frames) is not split
SPLIT_PARTITIONS = 1                # cut sets that compete (minima rule first); 2 only added near-duplicate readings
# (no time budget: it made the answer depend on the computer. The search is bounded by SPLIT_PARTITIONS x cells x views.)
STUB_ROD = 1.5                      # an attached split member is a rod when its run >= 1.5 x its section
OVERFILL = 1.20                     # a solid part's candidate this much bigger than the mesh volume: MAKER -0.05
ARC_TOL_DEG = 2.0                   # an arc closes its corner when |sweep - turn| <= this
SPOT = 0.015            # m: a spot this wide where the winner and the part differ is never `build` (GAPS 40)
ONE_OFF, ONE_STEP, ONE_MIN = 0.015, 0.020, 0.45   # A27 (user, 2026-12-29): one native element, up to this far off (m), comes before a
                                    # Morph or more elements; nowhere further than ONE_STEP (a stepped edge stays), and not below this score
ONE_MATERIAL = 1.6                  # ... and it must not hold more than this times the material of the pieces (a filled box)
OUT_MAX = 0.025                     # A33: no reading sticks out of the part's own box further than this (m)
TINY, TINY_OFF, TINY_ROUND = 0.050, 0.0015, 0.005      # A27: a part this small stays a Morph unless a native element is this close to it (m)
HOLLOW_SIZE, HOLLOW_OFF = 0.150, 0.020   # a part this thick, a reading with faces this far from any face of it: filled up
ONE_PIECE = 0.03                    # a split reading must beat the one-piece shaped Shell by more than this
LEG_PIECE = 0.120                   # m: a collar / cap / foot on a leg is at most this wide (A13, A21)
LIMB = "round or square in every cut"
UPRIGHT = "circle swept up -> COLUMN"    # A23: round and taller than wide = a Column, never a Slab or a Wall
CORNERS_ROUND = 0.00025             # m: all corners this close to one circle: that circle is the true size
POCKET_DEEP = 0.020                 # m: a recess this deep is shape: the reading must keep it
POCKET_MIN = 0.005                  # m: shallower is detail (L7)
POCKET_SHARE = 0.01                 # ... and its floor covers at least this share of the face
SLICE_FREE, SLICE_MAX = 0.03, 0.25  # critic: material in the cuts that a reading misses or adds, beyond this share; its cap
SLICE_DRIFT = 0.004                 # m: a run that is one element keeps its outline within this (drawing tolerance)
SLICE_MEMBERS = 10                  # more pieces than this is not how anyone would build it
RECESS = 0.15                       # critic: a reading that fills a real recess with material
LEAN_MIN, LEAN_MAX = np.radians(3), np.radians(60)    # a round leg leaning this much -> slanted Column
HARDWARE_BAR = 0.030                # m: depth and band width both under this = a handle, never a plate
MICRO_SHARE = 0.12                  # A20: a bevel / edge radius <= 12 % of its section's small side is negligible
MICRO_MAX = 0.020                   # m: ... and never more than 20 mm (0.4 mm on a 1:50 drawing)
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


def _open_simplify(pa, tol):
    """Open path version of _simplify_pa: drop a vertex between two line edges that sits < tol off the chord."""
    P = [np.asarray(p, float) for p in pa["points"]]
    arcb = {a["begIndex"]: a["arcAngle"] for a in pa["arcs"]}
    ang = [arcb.get(i) for i in range(len(P) - 1)]
    i = 1
    while i < len(P) - 1:
        if ang[i - 1] is None and ang[i] is None:
            a, b, c = P[i - 1], P[i], P[i + 1]
            ac = c - a
            ln = np.linalg.norm(ac)
            d = abs(ac[0] * (b - a)[1] - ac[1] * (b - a)[0]) / ln if ln > 1e-12 else np.linalg.norm(b - a)
            if d < tol:
                P.pop(i)
                ang.pop(i)
                continue
        i += 1
    return {"points": [list(map(float, p)) for p in P],
            "arcs": [{"begIndex": i, "endIndex": i + 1, "arcAngle": float(g)} for i, g in enumerate(ang) if g is not None]}


def _open_band(loop, xf, mirror, og):
    """L5 band, open strip with ROUND or square end caps (a bent board / tube seen side-on): constant width w along
    one path. Returns {side, side_b (same direction), side_square, thickness w} in the shell's (u, Z) frame shifted
    by og, or None. The shell is ONE open profile (a face of the strip) + thickness w, not the closed double outline.
    Width: the strip's area A and perimeter L give w (A = w Lc, L = 2 Lc + 2 w); constant when the strip survives an
    inward offset of 0.4 w and is gone at 0.62 w. Caps: an arc >= 120 deg with r 0.3-0.75 w, or a line 0.6-1.4 w
    long; the pair that splits the outline into two sides of most equal length."""
    G = Polygon(cad.sample_loop(loop, 0.001)).buffer(0)
    if G.geom_type != "Polygon" or G.area <= 0:
        return None
    A, L = G.area, G.length
    disc = L * L / 4 - 4 * A
    if disc <= 0:
        return None
    w = (L / 2 - np.sqrt(disc)) / 2
    if not 0.002 < w <= BAND_MAX:
        return None
    inner = G.buffer(-0.40 * w)
    parts = sorted((g.area for g in getattr(inner, "geoms", [inner])), reverse=True)
    if inner.is_empty or parts[0] < 0.9 * inner.area or G.buffer(-0.62 * w).area > 0.03 * A:
        return None                                        # one strip (a noise pinch may split off a crumb)
    segs = loop["segs"]
    n = len(segs)
    def turn(t0, t1):
        return abs(np.arctan2(t0[0] * t1[1] - t0[1] * t1[0], float(t0 @ t1)))

    caps, soft = [], set()
    for i, sg in enumerate(segs):
        if sg["t"] == "arc" and abs(sg["sweep"]) >= np.radians(75) and 0.3 * w <= sg["r"] <= 1.2 * w:
            caps.append(i)                                   # round end (>= 150 deg) or an end cut on a curve
            if abs(sg["sweep"]) < np.radians(150):
                soft.add(i)
        elif sg["t"] == "line" and 0.6 * w <= cad._seg_len(sg) <= 1.4 * w:
            d = cad._tan(sg, False)
            if turn(cad._tan(segs[i - 1], True), d) >= np.radians(60) and \
                    turn(d, cad._tan(segs[(i + 1) % n], False)) >= np.radians(60):
                caps.append(i)                               # square end: both corners turn
                soft.add(i)
    lens = [cad._seg_len(sg) for sg in segs]
    best = None
    for x in range(len(caps)):
        for y in range(x + 1, len(caps)):
            i, j = caps[x], caps[y]
            la, lb = sum(lens[i + 1:j]), sum(lens[j + 1:]) + sum(lens[:i])
            if min(la, lb) < 2 * w:
                continue
            key = abs(la - lb) / (la + lb) + 0.05 * ((i in soft) + (j in soft))
            if best is None or key < best[0]:
                best = (key, i, j)
    if best is None or best[0] > 0.35:
        return None
    _, i, j = best

    def open_pa(ss):
        if not ss:
            return None
        pts = xf(np.array([q["a"] for q in ss] + [ss[-1]["b"]], float))
        arcs = [{"begIndex": m, "endIndex": m + 1, "arcAngle": float(-q["sweep"] if mirror else q["sweep"])}
                for m, q in enumerate(ss) if q["t"] == "arc"]
        pa = _open_simplify({"points": [list(map(float, p)) for p in pts], "arcs": arcs}, max(0.0015, 0.04 * w))
        return _shift(pa, og)

    sa = open_pa(segs[i + 1:j])
    sb = open_pa(segs[j + 1:] + segs[:i])
    if sa is None or sb is None:
        return None
    if len(sa["points"]) <= 2 and len(sb["points"]) <= 2 and not sa["arcs"] and not sb["arcs"]:
        return None                                        # a straight bar: a board / column / beam, not a band
    from shapely.geometry import Point
    la_ = LineString(_dense(sa["points"], sa["arcs"], closed=False))
    dd = [la_.distance(Point(q)) for q in _dense(sb["points"], sb["arcs"], closed=False)[1:-1]]
    if dd and (np.percentile(dd, 10) < 0.8 * w or np.percentile(dd, 90) > 1.25 * w):
        return None                                        # the two faces are not a constant w apart (a taper)
    P = sb["points"][::-1]
    m = len(P)
    sb = {"points": P, "arcs": [{"begIndex": m - 2 - a["begIndex"], "endIndex": m - 1 - a["begIndex"],
                                 "arcAngle": -a["arcAngle"]} for a in sb["arcs"]]}
    if len(sb["points"]) > len(sa["points"]):              # the cleaner face is the profile
        sa, sb = sb, sa
    return {"side": sa, "side_b": sb, "side_square": [list(p) for p in sa["points"]], "thickness": float(w)}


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


def _corner_circle(V):
    """Diameter of the circle all corners of an upright round piece lie on, or None (tapered, leaning, turned). Facets cut
    across the circle they stand for: a fit through the outline reads an 8-sided 25 mm leg as 23 mm."""
    P = np.unique(np.round(np.asarray(V, float)[:, :2], 6), axis=0)
    c = (P.min(0) + P.max(0)) / 2
    d = np.hypot(*(P - c).T)
    ring = P[d > 0.5 * d.max()]                              # without the middle point of a fan-shaped cap
    if len(ring) < 6:
        return None
    c, _, _ = cad._circle_fit(ring)
    r = np.hypot(*(ring - c).T)
    return float(2 * r.mean()) if np.ptp(r) <= CORNERS_ROUND else None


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
                holes += [built(x if "round" in x else cut(x["loop"])) for x in o["openings"]]
        return [_prism((0, 0, 0), (1, 0, 0), (0, 1, 0), Z3, top - th, top, outer, holes)], nseg, loops
    if tool == "WALL":
        if q.get("row"):                                     # A31: what the row's cutters leave of the plain Wall
            w = q["row"]
            return [_prism(w["o"], w["u"], Z3, w["n"], w["l0"], w["l1"], w["outline"])], 4, loops
        if "path" in q:
            path = q["path"]
            n = len(path["points"]) - (0 if path.get("closed") else 1)
            loops.append({"points": path["points"], "arcs": path.get("arcs", []), "closed": bool(path.get("closed"))})
            if "profile" in q:                               # A24: a shaped section along the path
                from .section import prisms
                loops.append({**q["profile"], "closed": True})
                return prisms(q), 2 * n + 2 + max(0, len(q["profile"]["points"]) - 4), loops
            fp = _footprint(path, q["origin"], float(q["thickness"]), q.get("ref"))
            z0, h = float(q["z0"]), float(q["height"])
            return _poly_prisms(fp, z0, z0 + h), 2 * n + (0 if path.get("closed") else 2), loops
        d = np.array(q["direction"], float)[:2]
        d /= np.linalg.norm(d)
        c = np.array(part.center)
        L = float(np.ptp((V[:, :2] - c[:2]) @ d))
        t = float(q["thickness"])
        nr = np.array([-d[1], d[0]])
        cuts = [x for o in q.get("revise", []) if o["op"] == "wall_openings" for x in o["openings"]]
        if cuts:                                             # A29: seen from its face, so that the holes show
            holes = []
            for x in cuts:
                s, z, w, h = float((np.asarray(x["point"][:2]) - c[:2]) @ d), float(x["point"][2]), x["width"] / 2, x["height"] / 2
                a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
                holes.append(np.c_[s + w * np.cos(a), z + w * np.sin(a)] if x["shape"] == "Circular" else
                             np.array([(s - w, z - h), (s + w, z - h), (s + w, z + h), (s - w, z + h)]))
            return [_prism((c[0], c[1], 0), np.r_[d, 0], Z3, np.r_[nr, 0], -t / 2, t / 2,
                           [(-L / 2, zlo), (L / 2, zlo), (L / 2, zhi), (-L / 2, zhi)], holes)], 4 + 4 * len(cuts), loops
        rect = [c[:2] + s1 * d * L / 2 + s2 * nr * t / 2 for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        return [_prism((0, 0, 0), (1, 0, 0), (0, 1, 0), Z3, zlo, zhi, rect)], 4, loops
    if tool == "COLUMN" and "taper" in q:
        return _frustum_prisms(q), 4, loops
    if tool == "COLUMN" and "limb" in q:
        return _limb_prisms(q), 4, loops
    if tool == "COLUMN" and "lean" in q:
        return _lean_prisms(q), 4, loops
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
                cut = [_dense(h["points"], h["arcs"]) for h in con["loops"][1:]]
                nseg = sum(len(lp["points"]) for lp in con["loops"])
                loops.append({**con["loops"][0], "closed": True})
            else:
                W, H = q["width"], q["height"]
                sec = np.array([(-W / 2, -H / 2), (W / 2, -H / 2), (W / 2, H / 2), (-W / 2, H / 2)])
                nseg, cut = 4, []
            t = float(q["thickness"])
            if con and con.get("pockets"):                   # blind holes: one layer of material per depth
                nseg += 2 * len(con["pockets"])              # one more edit each, like an extra element
                pk = [(*((0.0, h["depth"]) if h["side"] == "near" else (t - h["depth"], t)),
                       Polygon(_dense(h["loop"]["points"], h["loop"]["arcs"])).buffer(0)) for h in con["pockets"]]
                zs, out = sorted({0.0, t, *(x for a, b, _ in pk for x in (a, b))}), []
                for a, b in zip(zs, zs[1:]):
                    g = Polygon(sec, cut).buffer(0).difference(
                        unary_union([p_ for c, d, p_ in pk if c < (a + b) / 2 < d]))
                    out += [_prism(o, u, Z3, n, f["nmin"] + a, f["nmin"] + b, np.array(x.exterior.coords)[:-1],
                                   [np.array(h.coords)[:-1] for h in x.interiors])
                            for x in getattr(g, "geoms", [g]) if x.geom_type == "Polygon" and x.area > 1e-8]
                return out, nseg, loops
            return [_prism(o, u, Z3, n, f["nmin"], f["nmin"] + t, sec, cut)], nseg, loops
        if q.get("operator"):                              # SEO operator: a solid prism of its closed profile
            sec = _dense(q["side"]["points"], q["side"]["arcs"])
            loops.append({**q["side"], "closed": True})
            return [_prism(o, u, Z3, n, f["nmin"], f["nmin"] + f["ext"], sec)], len(q["side"]["points"]), loops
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
    fit = {a["begIndex"] for a in pa.get("arcs", []) if a.get("fit")}   # a curve fitted through facets: no corner
    out = []
    for i, s in arcb.items():
        if i in fit or m < 3 or (not closed and (i == 0 or i >= m - 2)):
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


def _is_board(prs, t):
    """A member is a board when its middle 3D extent is >= 3x its thickness (a 10 x 10 mm bar is not a 10 mm board:
    stock board thickness is no evidence for it)."""
    pts = []
    for pr in prs:
        o2 = np.asarray(pr["outer"], float)
        base = pr["o"] + o2[:, :1] * pr["e1"] + o2[:, 1:2] * pr["e2"]
        pts += [base + pr["l0"] * pr["d"], base + pr["l1"] * pr["d"]]
    if not pts:
        return True
    ext = np.sort(np.ptp(np.vstack(pts), axis=0))
    return bool(ext[1] >= 3 * t)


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


# ------------------------------------------------------------------ SUBTRACT (solid element operation)
SEO_OPERATION = "Subtraction"       # a solid through-prism operator: plain subtraction (Downwards would also cut
                                    # whatever lies below the hole, e.g. a runner under a front leg opening)
SEO_MARGIN = 0.010                  # m: an operator runs this far past the part on both sides of its depth
VOX_MAX = 2e6                       # voxels (at most) when an operator must be judged in another view


def _vox_prisms(prisms, frame, lo, vr, shape):
    """Prisms swept along a frame axis -> bool voxel grid (frame axes order), or None (a slanted sweep)."""
    R = np.stack([frame["x"], frame["y"], frame["z"]])
    fo = np.asarray(frame["o"], float)
    grid = np.zeros(shape, bool)
    for pr in prisms:
        o = R @ (pr["o"] - fo)
        e1, e2, d = R @ pr["e1"], R @ pr["e2"], R @ pr["d"]
        a = int(np.argmax(np.abs(d)))
        if abs(d[a]) < 0.999:
            return None
        b, cc = [i for i in range(3) if i != a]
        img = Image.new("L", (shape[cc], shape[b]), 0)
        dr = ImageDraw.Draw(img)

        def px(loop):
            Q = o[[b, cc]] + loop[:, :1] * e1[[b, cc]] + loop[:, 1:2] * e2[[b, cc]]
            Q = (Q - lo[[b, cc]]) / vr - 0.5
            return [(float(y), float(x)) for x, y in Q]

        dr.polygon(px(pr["outer"]), fill=1, outline=1)
        for h in pr["holes"]:
            dr.polygon(px(h), fill=0, outline=0)
        m2 = np.array(img) > 0
        z0, z1 = sorted((o[a] + d[a] * pr["l0"], o[a] + d[a] * pr["l1"]))
        i0, i1 = int(np.ceil((z0 - lo[a]) / vr - 0.5)), int(np.floor((z1 - lo[a]) / vr - 0.5))
        sl = [slice(None)] * 3
        sl[a] = slice(max(i0, 0), max(min(i1 + 1, shape[a]), 0))
        grid[tuple(sl)] |= np.expand_dims(m2, a)
    return grid


def _subtract_pred(prisms, ops, frame, V, real, pred):
    """Predicted views of (main minus operators). In an operator's own view (it runs through the whole depth) it
    removes exactly its projection. In the other views a pixel goes only when every bit of main material along the
    line of sight lies inside an operator: judged on a coarse voxel grid (<= VOX_MAX voxels, >= 1.5 mm).
    Returns (pred, removed share of the stock volume)."""
    R = np.stack([frame["x"], frame["y"], frame["z"]])
    pts = [V] + [pr["o"] + pr["outer"][:, :1] * pr["e1"] + pr["outer"][:, 1:2] * pr["e2"] + l * pr["d"]
                 for pr in prisms for l in (pr["l0"], pr["l1"])]
    F = cad.to_frame(np.vstack(pts), frame)               # the stock may stand out of the part (a carve)
    lo = F.min(0) - 0.02
    ext = F.max(0) + 0.02 - lo
    vr = max(float(np.prod(ext) / VOX_MAX) ** (1 / 3), 0.0015)
    shape = tuple(int(np.ceil(e / vr)) for e in ext)
    main, op = _vox_prisms(prisms, frame, lo, vr, shape), _vox_prisms(ops, frame, lo, vr, shape)
    out = dict(pred)
    removed_vol = 0.0
    if main is not None and op is not None:
        rest = main & ~op
        removed_vol = float((main & op).sum()) / max(float(main.sum()), 1.0)   # share of the stock cut away
    for vn, rv in real.items():
        iu, iv = cad.VIEWS[vn]
        w = 3 - iu - iv
        own = [pr for pr in ops if abs(float((R @ pr["d"])[w])) > 0.999]
        if own:
            out[vn] = out[vn] & ~_raster_prisms(own, frame, vn, rv.sil)
            continue
        if main is None or op is None:
            continue
        gone = main.any(axis=w) & ~rest.any(axis=w)            # [u index, v index]
        if not gone.any():
            continue
        sl, res = np.asarray(rv.sil["lo"], float), rv.sil["res"]
        H, Wd = rv.mask.shape
        cu = np.clip(((sl[0] + np.arange(Wd) * res) - lo[iu]) / vr, 0, gone.shape[0] - 1).astype(int)
        cv = np.clip(((sl[1] + np.arange(H) * res) - lo[iv]) / vr, 0, gone.shape[1] - 1).astype(int)
        out[vn] = out[vn] & ~gone[cu[None, :], cv[:, None]]
    return out, removed_vol


def _inradius(poly):
    lo_, hi_ = 0.0, max(poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1]) / 2
    for _ in range(20):
        mid = (lo_ + hi_) / 2
        if poly.buffer(-mid).is_empty:
            hi_ = mid
        else:
            lo_ = mid
    return hi_


def _operator_member(k, body, V, frame, view, hole):
    """A through-hole of a FRONT / SIDE outline -> SHELL operator member (closed profile = the hole, extruded along
    the view's depth over the whole part + SEO_MARGIN, thickness = the hole's inradius so the tube walls meet: a
    solid prism) and its virtual body (the prism's box corners). PLAN holes are not here: SLAB holes / Openings."""
    ax = {"x": np.asarray(frame["x"]), "y": np.asarray(frame["y"])}
    iu = cad.VIEWS[view][0]
    a_u = ax["x"] if iu == 0 else ax["y"]
    n = ax["y"] if iu == 0 else ax["x"]
    u = np.array([-n[1], n[0], 0.0])
    mirror = float(a_u @ u) < 0
    o = np.asarray(frame["o"])

    def xf(P):
        P3 = o + P[:, :1] * a_u + P[:, 1:2] * Z3
        return np.c_[P3 @ u, P3[:, 2]]

    sn = V @ n
    nmin, ext = float(sn.min()) - SEO_MARGIN, float(np.ptp(sn)) + 2 * SEO_MARGIN
    pa = _segs_to_pa(hole, xf, mirror, ccw=True)
    poly = _polygon(pa)
    if poly is None or poly.area < (2 * SPLIT_MIN_SIDE) ** 2:
        return None
    u0, z0, u1, z1 = poly.bounds
    og = np.array([(u0 + u1) / 2, (z0 + z1) / 2])
    side = _shift(pa, og)
    sq = _square_loop(side) if side["arcs"] else side["points"]
    frm = {"origin_uw": og.tolist(), "u": u.tolist(), "n": n.tolist(), "nmin": nmin, "ext": ext}
    q = {"kind": "band", "frame": frm, "side": side, "side_b": _reverse(side),
         "side_square": [list(map(float, p)) for p in sq], "closed": True, "thickness": float(_inradius(poly)),
         "revise": [{"op": "shell_profile"}], "operator": {"operation": SEO_OPERATION, "target_sub": 0}}
    corners = np.array([u * uu + Z3 * zz + n * nn for uu in (u0, u1) for zz in (z0, z1)
                        for nn in (nmin, nmin + ext)])
    Pop = _base_part(k, corners, "SHELL", f"subtract: {view.lower()} through-hole operator (SEO)", q)
    return q, Pop, corners


def _subtract_candidates(k, body, V, frame, outl, real, scored, log=print, top=3):
    """SUBTRACT reading: a FRONT / SIDE outline with through-holes whose filled outline is explained by a sweep the
    other way -> that sweep + one operator per hole (Solid Element Operation, SEO_OPERATION). Only base candidates
    whose prediction fills >= half of the hole are extended; scoring decides against them."""
    out = []
    base = sorted([c for c in scored if c["sig"] != ("MORPH",) and "pred" in c
                   and not any(q.get("operator") for _, q, _, _ in c["members"])
                   and not {"WALL", "SLAB"} & set(c["sig"])],   # a hole in a wall / slab is an Opening (user rule)
                  key=lambda c: -c["score"]["total"])[:top]
    for vh in ("FRONT", "SIDE"):
        items = outl.get(vh) or []
        if len(items) != 1 or not items[0]["holes"]:
            continue
        rv = real[vh]
        for c in base:
            ops = []
            for h in items[0]["holes"]:
                hm = cad.predict_mask([{"outer": h, "holes": []}], rv.sil)
                if hm.sum() == 0 or (c["pred"][vh] & hm).sum() < 0.5 * hm.sum():
                    continue
                r = _operator_member(k, body, V, frame, vh, h)
                if r is not None:
                    ops.append(r)
            if not ops:
                continue
            if c["subparts"]:
                subs = list(c["subparts"])
                members = list(c["members"])
                mV = list(c.get("member_V") or [V] * len(members))
            else:
                t, q, P, vf = c["members"][0]
                subs = [({**body, "meta": {**body.get("meta", {}), "src": k, "sub": 0}}, P)]
                members = [(t, q, P, vf)]
                mV = [V]
            for q, Pop, corners in ops:
                q = {**q, "operator": {**q["operator"], "target_sub": 0}}
                ob = {**body, "vertices": [{"x": float(a), "y": float(b), "z": float(z)} for a, b, z in corners],
                      "polygons": [], "meta": {**body.get("meta", {}), "src": k, "sub": len(subs)}}
                Pop = dc_replace(Pop, params=q)
                subs.append((ob, Pop))
                members.append(("SHELL", q, Pop, True))
                mV.append(corners)
            nc = _cand("subtract", f"{c['geon']} minus {len(ops)} {vh.lower()} through-hole operator(s) (SEO)",
                       members, k, subparts=subs)
            nc["member_V"] = mV
            nc["tool"] = "ASSEMBLY"                         # main member(s) + operator(s), linked by SEO
            out.append(nc)
    return out


# ------------------------------------------------------------------ TAPER / CARVE (columns)
TAPER_SLICES = 16                   # a tapered column is judged as this many stacked prisms (0.6 mm steps on a leg)
TAPER_MIN = 0.001                   # m: a section change below this is a plain column
OP_SLAB_T = 0.02                    # m: thickness of a SubtractionDownwards operator slab laid on the part top


def _hsection(V, tris, z):
    """Horizontal section of a closed mesh at height z -> shapely (Multi)Polygon or None."""
    from shapely.ops import polygonize
    sd = V[:, 2] - z
    lines = []
    for tri in tris:
        s_ = sd[tri]
        if s_.max() <= 1e-9 or s_.min() >= -1e-9:
            continue
        pts = []
        for a_, b_ in ((0, 1), (1, 2), (2, 0)):
            sa, sb = s_[a_], s_[b_]
            if (sa < 0) != (sb < 0):
                t = sa / (sa - sb)
                p_ = V[tri[a_]] + t * (V[tri[b_]] - V[tri[a_]])
                pts.append((round(float(p_[0]), 7), round(float(p_[1]), 7)))
        if len(pts) == 2 and pts[0] != pts[1]:
            lines.append(LineString(pts))
    if not lines:
        return None
    g = unary_union(list(polygonize(unary_union(lines))))
    return None if g.is_empty else g


def _section_kind(g):
    x0, y0, x1, y1 = g.bounds
    w, d = x1 - x0, y1 - y0
    if w <= 0 or d <= 0:
        return None
    if abs(w - d) <= 0.05 * max(w, d) and 0.93 <= g.area / (np.pi * w * d / 4) <= 1.05:
        return "circle"
    if g.area / (w * d) >= 0.85:
        return "rect"
    return None


_ANCH = {("L", "B"): "BottomLeft", ("C", "B"): "BottomCenter", ("R", "B"): "BottomRight",
         ("L", "M"): "MiddleLeft", ("C", "M"): "Center", ("R", "M"): "MiddleRight",
         ("L", "T"): "TopLeft", ("C", "T"): "TopCenter", ("R", "T"): "TopRight"}


def _frustum_prisms(q):
    """Tapered column (q: section, taper w0 d0 w1 d1, origin + anchor or centre, z0 z1) -> stacked prisms."""
    tp = q["taper"]
    z0, z1 = float(q["z0"]), float(q["z1"])
    ox, oy = q["origin"]
    ax, ay = q["anchor_xy"]                                 # -1 / 0 / +1: the origin is the min / centre / max edge
    out = []
    for i in range(TAPER_SLICES):
        t = (i + 0.5) / TAPER_SLICES
        w, d = tp["w0"] + t * (tp["w1"] - tp["w0"]), tp["d0"] + t * (tp["d1"] - tp["d0"])
        cx, cy = ox - ax * w / 2, oy - ay * d / 2
        if q["section"] == "circle":
            a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
            outer = np.c_[cx + w / 2 * np.cos(a), cy + d / 2 * np.sin(a)]
        else:
            outer = [(cx - w / 2, cy - d / 2), (cx + w / 2, cy - d / 2), (cx + w / 2, cy + d / 2), (cx - w / 2, cy + d / 2)]
        out.append(_prism((0, 0, 0), (1, 0, 0), (0, 1, 0), Z3, z0 + (z1 - z0) * i / TAPER_SLICES,
                          z0 + (z1 - z0) * (i + 1) / TAPER_SLICES, outer))
    return out


def _limb_prisms(q):
    """A straight piece of a leg that may lean and taper -> stacked prisms."""
    b = q["limb"]
    c0, c1, s0, s1 = (np.array(b[x], float) for x in ("c0", "c1", "s0", "s1"))
    m = 1 if np.allclose(c0, c1) and np.allclose(s0, s1) else \
        int(np.clip(np.ceil((np.hypot(*(c1 - c0)) + np.abs(s1 - s0).max()) / 0.001), 4, 40))
    X = np.array([np.cos(b["yaw"]), np.sin(b["yaw"])])
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    E = np.c_[np.cos(a), np.sin(a)] / 2 if q["section"] == "circle" else np.array([(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)])
    out = []
    for i in range(m):
        t = (i + 0.5) / m
        S = E * (s0 + t * (s1 - s0))
        out.append(_prism((0, 0, 0), (1, 0, 0), (0, 1, 0), Z3, b["z0"] + (b["z1"] - b["z0"]) * i / m,
                          b["z0"] + (b["z1"] - b["z0"]) * (i + 1) / m,
                          c0 + t * (c1 - c0) + S[:, :1] * X + S[:, 1:] * [-X[1], X[0]]))
    return out


def _lean_prisms(q):
    """Slanted round column (horizontal ends) -> stacked horizontal slices."""
    z0, z1, (bx, by) = float(q["z0"]), float(q["z1"]), q["origin"]
    lean, r = float(q["lean"]), float(q["diameter"]) / 2
    d = np.array(q["lean_dir"], float)
    run = np.tan(lean) * (z1 - z0)
    m = int(np.clip(np.ceil(run / 0.0005), 8, 200))
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    E = np.outer(r / np.cos(lean) * np.cos(a), d) + np.outer(r * np.sin(a), [-d[1], d[0]])      # the sloped cut is an ellipse
    return [_prism((0, 0, 0), (1, 0, 0), (0, 1, 0), Z3, z0 + (z1 - z0) * i / m, z0 + (z1 - z0) * (i + 1) / m,
                   E + [bx, by] + d * run * (i + 0.5) / m) for i in range(m)]


def _lean_candidates(k, body, V, polys):
    """A round member of constant section on a leaning axis (a splayed leg) -> one slanted round COLUMN."""
    zlo, zhi = float(V[:, 2].min()), float(V[:, 2].max())
    H = zhi - zlo
    if len(polys) > 2000 or H < 0.02:
        return []
    tris = [[ids[0], ids[q], ids[q + 1]] for ids in cad._polys_idx(polys) for q in range(1, len(ids) - 1)]
    fr, secs = (0.1, 0.3, 0.5, 0.7, 0.9), []
    for f in fr:
        g = _hsection(V, tris, zlo + f * H)
        if g is None or g.geom_type != "Polygon":
            return []
        secs.append(Polygon(g.exterior))
    C = np.array([g.centroid.coords[0] for g in secs])
    slope = (C[-1] - C[0]) / (0.8 * H)
    lean = float(np.arctan(np.hypot(*slope)))
    if not LEAN_MIN <= lean <= LEAN_MAX:
        return []
    d = slope / np.hypot(*slope)
    dia = []
    for f, g, c in zip(fr, secs, C):
        P = np.array(g.exterior.coords)[:-1] - c
        a, b = P @ d * np.cos(lean), P @ np.array([-d[1], d[0]])             # seen along the axis
        if _section_kind(Polygon(np.c_[a, b])) != "circle":
            return []
        dia.append((np.ptp(a) + np.ptp(b)) / 2)
        if np.hypot(*(c - C[0] - slope * (f - fr[0]) * H)) > 0.05 * dia[-1]:
            return []                                                        # a bent leg
    D = float(np.mean(dia))
    if np.ptp(dia) > 0.06 * D or H / np.cos(lean) < 2 * D:
        return []                                                            # tapered or stubby
    q = {"section": "circle", "diameter": D, "lean": lean, "lean_dir": d.tolist(), "z0": zlo, "z1": zhi,
         "origin": (C[0] - slope * fr[0] * H).tolist()}
    return [_single_or_subs("geon", f"round member leaning {np.degrees(lean):.1f} deg -> slanted COLUMN d {D * 1000:.0f}",
                            k, body, V, [("COLUMN", q, None)])]


def _turned_candidates(k, body, V, polys):
    """A32: a straight leaning leg or spindle with round cuts that swell and narrow (turned) -> ONE slanted round COLUMN of its
    usual thickness, tapered when it narrows from end to end. The rings are left out: AC30's API makes no Column of several
    segments (GAPS 34). A bent one stays with A26, one of constant section with _lean_candidates."""
    zlo, zhi = float(V[:, 2].min()), float(V[:, 2].max())
    H = zhi - zlo
    if len(polys) > 2000 or H < habits.TURNED_MIN:
        return []
    tris = [[ids[0], ids[q], ids[q + 1]] for ids in cad._polys_idx(polys) for q in range(1, len(ids) - 1)]
    cuts = []                                                  # (height, centre, cut)
    for f in np.linspace(0.04, 0.96, 24):
        g = _hsection(V, tris, zlo + f * H)
        if g is None or g.geom_type != "Polygon":
            return []
        g = Polygon(g.exterior)
        cuts.append((f * H, np.array(g.centroid.coords[0]), np.array(g.exterior.coords)[:-1]))
    z, C = np.array([c[0] for c in cuts]), np.array([c[1] for c in cuts])
    fit = [np.polyfit(z, C[:, i], 1) for i in (0, 1)]
    slope, c0 = np.array([f[0] for f in fit]), np.array([f[1] for f in fit])
    lean = float(np.arctan(np.hypot(*slope)))
    if not LEAN_MIN <= lean <= LEAN_MAX:
        return []
    d = slope / np.hypot(*slope)
    dia, rnd = [], 0
    for _, c, P in cuts:
        a, b = (P - c) @ d * np.cos(lean), (P - c) @ np.array([-d[1], d[0]])     # seen along the axis
        dia.append((np.ptp(a) + np.ptp(b)) / 2)
        rnd += _section_kind(Polygon(np.c_[a, b])) == "circle"
    dia = np.array(dia)
    D = float(np.sqrt(np.mean(dia ** 2)))                      # same material as the leg
    if rnd < habits.TURNED_ROUND * len(cuts) or np.linalg.norm(C - c0 - z[:, None] * slope, axis=1).max() > habits.TURNED_BENT * D \
            or H / np.cos(lean) < habits.ROD_RUN * D or np.ptp(dia) <= 0.06 * D:
        return []
    t1, t0 = np.polyfit(z, dia, 1)
    a, b = float(t0), float(t0 + t1 * H)
    deg = f"{habits.TURNED}, {np.degrees(lean):.0f} deg -> slanted COLUMN"
    if abs(a - b) < habits.TURNED_TAPER * D or min(a, b) < 0.3 * D:
        q = {"section": "circle", "diameter": D, "lean": lean, "lean_dir": d.tolist(), "z0": zlo, "z1": zhi, "origin": c0.tolist()}
        deg += f" d {D * 1000:.0f}"
    else:
        q = {"section": "circle", "limb": {"yaw": 0.0, "z0": zlo, "z1": zhi, "c0": c0.tolist(), "c1": (c0 + H * slope).tolist(),
                                           "s0": [a, a], "s1": [b, b]},
             "revise": [{"op": "column_taper", "endWidth": b, "endDepth": b}]}
        deg += f" d {a * 1000:.0f} to {b * 1000:.0f}"
    return [_single_or_subs("habit", deg, k, body, V, [("COLUMN", q, None)])]


def _pockets(V, polys, frame, view, sil):
    """Blind recesses seen along the axis across `view` (niches, drawer bays): [{"mask", "side", "depth", "grid"}].
    Silhouettes cannot show them. Read from a depth map: flat floors >= POCKET_MIN deep that do not reach the edge."""
    from .render import Mesh, depth_buffer
    iu, _ = cad.VIEWS[view]
    u, n = (np.asarray(frame["x"]), np.asarray(frame["y"])) if iu == 0 else (np.asarray(frame["y"]), np.asarray(frame["x"]))
    s = V @ n
    nmin, ext = float(s.min()), float(np.ptp(s))
    if ext < 2 * POCKET_MIN:
        return []
    m = Mesh([{"vertices": [dict(zip("xyz", p)) for p in V.tolist()],
               "polygons": [{"vertexIds": ids} for ids in cad._polys_idx(polys)]}])
    flat = np.abs(m.N @ n) > 0.99
    off = m.o @ n - nmin
    inside = flat & (off > POCKET_MIN) & (off < ext - POCKET_MIN)
    face = sil["mask"].sum() * sil["res"] ** 2
    if m.area[inside].sum() < POCKET_SHARE * face and (ext < HOLLOW_SIZE or _is_closed(polys)):
        return []
    res, (H, W), o = sil["res"], sil["mask"].shape, np.asarray(frame["o"])
    u0, v1 = sil["lo"][0] - res / 2 + o @ u, sil["lo"][1] + (H - 0.5) * res + o[2]
    rim = sil["mask"] & ~ndimage.binary_erosion(sil["mask"], iterations=2)
    out = []
    for side, w, base in (("near", n, nmin), ("far", -n, -(nmin + ext))):
        pb, zb = depth_buffer(m, u, Z3, w, u0, v1, res, H, W)
        pb, dep = pb[::-1], zb[::-1] - base                                  # rows upwards, as in the silhouettes
        hit = pb >= 0
        fl = hit & flat[pb] & (dep > POCKET_MIN) & (dep < ext - 1e-4)
        lev, cnt = np.unique(np.round(dep[fl], 3), return_counts=True)
        last = -1.0
        for L in lev[cnt * res ** 2 >= max(POCKET_SHARE * face, 4e-4)]:
            if L - last < 0.0015:
                continue
            last = L
            lab, k = ndimage.label(hit & (dep > L - 0.001))
            for i in range(1, k + 1):
                r = lab == i
                own = r & (np.abs(dep - L) < 0.0015)
                if own.sum() < 0.1 * r.sum() or own.sum() * res ** 2 < 4e-4 or (r & rim).any():
                    continue                                                 # deeper floors only, or a step at the edge
                out.append({"mask": r, "side": side, "depth": float(np.median(dep[own]))})
        # A28: a bay of a skin: no floor at all, one looks at the INSIDE of the far skin. As deep as a board leaves it
        back = hit & (m.N[pb] @ w > 0.2) & (dep > max(POCKET_DEEP, 0.5 * ext))
        if ext < HOLLOW_SIZE or back.sum() > 0.8 * hit.sum():               # (nearly all: the faces run the other way)
            continue
        lab, k = ndimage.label(ndimage.binary_dilation(ndimage.binary_erosion(back, 2), 2))
        for i in range(1, k + 1):
            r = lab == i
            if r.sum() * res ** 2 >= max(POCKET_SHARE * face, 4e-4) and not (r & rim).any():
                out.append({"mask": r, "side": side, "depth": ext - BOARD_T, "assumed": True})
    return out


def _fills_pocket(prisms, frame, view, sil, ext_n, pockets):
    """Share of the deep recesses' volume a candidate fills with material."""
    from .joints import _inside
    iu, _ = cad.VIEWS[view]
    P = []
    for p in pockets:
        if p["depth"] < POCKET_DEEP:
            continue
        rc = np.argwhere(p["mask"])
        rc = rc[np.linspace(0, len(rc) - 1, 60).astype(int)]
        for t in (0.35, 0.7):
            F = np.zeros((len(rc), 3))
            F[:, iu] = sil["lo"][0] + rc[:, 1] * sil["res"]
            F[:, 2] = sil["lo"][1] + rc[:, 0] * sil["res"]
            F[:, 1 - iu] = t * p["depth"] if p["side"] == "near" else ext_n - t * p["depth"]
            P.append(F @ np.stack([frame["x"], frame["y"], frame["z"]]) + np.asarray(frame["o"]))
    P = np.vstack(P)
    return float(np.any([_inside(P, pr) for pr in prisms], axis=0).mean()) if prisms else 0.0


def _taper_candidates(k, body, V, polys, log=print):
    """A vertical prism whose horizontal section grows linearly (a tapered leg) -> COLUMN with a segment taper
    (Archicad column segments taper: width/depth at the base, endWidth/endDepth at the top), anchored where the
    sections stay put (centre, an edge or a corner). When a corner stays put, also the CARVE reading: a round tapered
    column centred on that corner (radius = the sides) minus an L-shaped operator slab on the top (SubtractionDownwards)
    that keeps one quadrant (the user's hand build of a quarter-round leg)."""
    zlo, zhi = float(V[:, 2].min()), float(V[:, 2].max())
    H = zhi - zlo
    if H < 2 * float(np.ptp(V[:, :2], axis=0).max()) or len(polys) > 2000:
        return []                                           # not a slender vertical member: no sectioning
    tris = [[ids[0], ids[q], ids[q + 1]] for ids in cad._polys_idx(polys) for q in range(1, len(ids) - 1)]
    secs = []
    for f in (0.02, 0.5, 0.98):
        g = _hsection(V, tris, zlo + f * H)
        if g is None or g.geom_type != "Polygon":
            return []
        secs.append(g)
    kinds = {_section_kind(g) for g in secs}
    if len(kinds) != 1 or None in kinds:
        return []
    kind = kinds.pop()
    B = np.array([g.bounds for g in secs])                  # rows x0 y0 x1 y1 at 2 / 50 / 98 %
    if np.abs(B[1] - (B[0] + B[2]) / 2).max() > max(0.001, 0.03 * float(np.ptp(B[:, [0, 2]]))):
        return []                                           # not linear
    bot = B[0] + (B[0] - B[2]) * 0.02 / 0.96                # extrapolate to the ends
    top = B[2] + (B[2] - B[0]) * 0.02 / 0.96
    w0, d0, w1, d1 = bot[2] - bot[0], bot[3] - bot[1], top[2] - top[0], top[3] - top[1]
    if max(abs(w1 - w0), abs(d1 - d0)) < TAPER_MIN or H < 2 * max(w0, d0, w1, d1):
        return []
    tol = max(0.0007, 0.02 * max(w0, d0, w1, d1))

    def fixed(i0, i1):
        if abs(bot[i0] - top[i0]) <= tol:
            return -1
        if abs(bot[i1] - top[i1]) <= tol:
            return 1
        if abs((bot[i0] + bot[i1]) - (top[i0] + top[i1])) / 2 <= tol:
            return 0
        return None
    fx, fy = fixed(0, 2), fixed(1, 3)
    if fx is None or fy is None:
        return []                                           # the axis leans: a slanted column, not here
    ox = {-1: top[0], 1: top[2], 0: (top[0] + top[2]) / 2}[fx]
    oy = {-1: top[1], 1: top[3], 0: (top[1] + top[3]) / 2}[fy]
    anchor = _ANCH[({-1: "L", 0: "C", 1: "R"}[fx], {-1: "B", 0: "M", 1: "T"}[fy])]
    q = {"section": kind, "taper": {"w0": float(w0), "d0": float(d0), "w1": float(w1), "d1": float(d1)},
         "origin": [float(ox), float(oy)], "anchor_xy": [fx, fy], "anchor": anchor, "z0": zlo, "z1": zhi,
         "revise": [{"op": "column_taper", "endWidth": float(w1), "endDepth": float(d1)}]}
    if kind == "circle":
        q["diameter"] = float(w0)
    out = [_single_or_subs("geon", f"tapered {kind} column {w0 * 1000:.0f}x{d0 * 1000:.0f} -> {w1 * 1000:.0f}x"
                                   f"{d1 * 1000:.0f} (anchor {anchor}) -> COLUMN segment taper", k, body, V,
                           [("COLUMN", q, None)])]
    if fx != 0 and fy != 0:                                 # CARVE: round column on the fixed corner, 3 quadrants cut
        r0, r1 = max(w0, d0), max(w1, d1)
        qc = {"section": "circle", "diameter": float(2 * r0),
              "taper": {"w0": float(2 * r0), "d0": float(2 * r0), "w1": float(2 * r1), "d1": float(2 * r1)},
              "origin": [float(ox), float(oy)], "anchor_xy": [0, 0], "anchor": "Center", "z0": zlo, "z1": zhi,
              "revise": [{"op": "column_taper", "endWidth": float(2 * r1), "endDepth": float(2 * r1)}]}
        R = r1 + SEO_MARGIN
        sx, sy = -fx, -fy                                   # the kept quadrant runs away from the fixed edges
        L = [(ox - sx * R, oy - sy * R), (ox + sx * R, oy - sy * R), (ox + sx * R, oy), (ox, oy),
             (ox, oy + sy * R), (ox - sx * R, oy + sy * R)]
        L = [tuple(map(float, p_)) for p_ in L]
        if Polygon(L).exterior.is_ccw is False:
            L = L[::-1]
        qo = {"outline": L, "holes": [], "top": zhi + OP_SLAB_T, "thickness": OP_SLAB_T,
              "operator": {"operation": "SubtractionDownwards", "target_sub": 0, "reach": zlo - SEO_MARGIN}}
        c = _single_or_subs("carve", f"round tapered column {2 * r0 * 1000:.0f} -> {2 * r1 * 1000:.0f} on the fixed "
                                     f"corner minus L operator slab (SubtractionDownwards) keeping one quadrant",
                            k, body, V, [("COLUMN", qc, None), ("SLAB", qo, None)])
        cz = np.array([[x_, y_, z_] for x_, y_ in L for z_ in (zhi, zhi + OP_SLAB_T)])
        c["member_V"] = [V, cz]
        c["subparts"][1] = ({**c["subparts"][1][0], "vertices": [{"x": float(a_), "y": float(b_), "z": float(z_)}
                                                                 for a_, b_, z_ in cz], "polygons": []},
                            c["subparts"][1][1])
        c["tool"] = "ASSEMBLY"
        out.append(c)
    return out


# ------------------------------------------------------------------ scoring
def _boundary(m):
    return m & ~ndimage.binary_erosion(m)


class _RealView:
    def __init__(self, sil):
        self.sil = sil
        self.mask = sil["mask"]
        self.bd = _boundary(self.mask)
        self.px = np.argwhere(self.bd).astype(float)       # outline pixels; distances are asked only there
        self.tree = ndimage.KDTree(self.px) if len(self.px) else None


def _edge_mm(pred, rv):
    if rv.tree is None:
        return 0.0 if not pred.any() else float("inf")
    bp = _boundary(pred)
    if not bp.any():
        return float("inf")
    pp = np.argwhere(bp).astype(float)                     # same numbers as a distance transform of the whole image,
    d1 = float(rv.tree.query(pp)[0].mean())                # read at the outline pixels only
    d2 = float(ndimage.KDTree(pp).query(rv.px)[0].mean())
    return (d1 + d2) / 2 * rv.sil["res"] * 1000


def _worst(pred, real):
    """Widest spot, m, where a reading and the part differ in a view: a mean over a whole board hides one bad hole."""
    out = 0.0
    for vn, rv in real.items():
        x = pred[vn] ^ rv.mask
        if x.any():
            out = max(out, 2 * float(ndimage.distance_transform_edt(np.pad(x, 1)).max() - 0.5) * rv.sil["res"])
    return out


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


def _section_candidates(k, body, V, polys, items, gc, cands):
    """A24: one shaped section along a line in plan -> WALL with a profile. (candidates, share of its box the section fills)"""
    from . import section
    if len(items) != 1:
        return [], 1.0
    poly = _polygon(_segs_to_pa(items[0]["outer"], lambda P: P))
    if poly is None or 2 * poly.area / max(poly.length, 1e-9) > BAND_MAX:
        return [], 1.0
    paths = [q for c in cands for t, q, _, _ in c["members"] if t == "WALL" and "path" in q and len(c["members"]) == 1]
    hit = section.read(V, polys, paths, gc, (body.get("source") or {}).get("profile"))
    return ([_single_or_subs("geon", section.GEON, k, body, V, [("WALL", hit[0], None)])], hit[1]) if hit else ([], 1.0)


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


def _plan_candidates(k, body, V, frame, items, gc, leg=False):
    out, skin = [], (body.get("meta") or {}).get("covers")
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
            openings.append(cut(hs, _dense(h["points"], h["arcs"])))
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
        if skin and len(items) == 1 and not holes:           # A30: the block a cabinet is drawn as
            ring = habits.few_pieces(_dense(rel[0]["points"], rel[0]["arcs"])) if len(rel[0]["points"]) > 8 else rel[0]
            out.append(_single_or_subs("geon", f"{habits.RING} -> {len(ring['points'])} WALL", k, body, V, [
                ("WALL", {"path": {**ring, "closed": True}, "origin": og.tolist(), "z0": zlo, "height": H, "thickness": skin,
                          "ref": "Outside", "revise": [{"op": "wall_arcs"}] if ring["arcs"] else []}, None)]))
    pmax = float(max(np.ptp(V[:, 0]), np.ptp(V[:, 1])))
    if bands and len(bands) == len(items):
        out.append(_single_or_subs("geon", "plan band swept up -> WALL path", k, body, V, bands))
        if habits.plate_with_hole(items) and H < pmax:      # A28
            out.append(_single_or_subs("geon", "plate with a hole -> SLAB", k, body, V, slabs))
    elif H < 4 * pmax:                                    # a tall thin prism is a rod (column), not a slab
        out.append(_single_or_subs("geon", "plan profile swept up -> SLAB", k, body, V, slabs))
    # (3) circle / small plan swept up -> COLUMN
    if len(items) == 1 and not items[0]["holes"]:
        lo, hi = V.min(0), V.max(0)
        circ = _is_circle(items[0]["outer"])
        pe = np.ptp(cad.to_frame(V, frame)[:, :2], axis=0)
        if circ is not None and (leg or H > pe.max()):                # A23: taller than wide
            out.append(_single_or_subs("geon", UPRIGHT, k, body, V, [
                ("COLUMN", {"box": [lo.tolist(), hi.tolist()], "section": "circle",      # else never wider than the plan box
                            "diameter": _corner_circle(V) or float(min(2 * circ[1], pe.min()))}, None)]))
        elif circ is None and len(items[0]["outer"]["segs"]) == 4 and max(hi[:2] - lo[:2]) <= 0.12 \
                and (leg or H >= 4 * max(hi[:2] - lo[:2])) and max(hi[:2] - lo[:2]) < 2 * min(hi[:2] - lo[:2]):
            # compact plan only (boards._compact): a thin plan rectangle is a board standing up, not a column
            out.append(_single_or_subs("geon", "small rectangle swept up -> COLUMN", k, body, V, [
                ("COLUMN", {"box": [lo.tolist(), hi.tolist()], "section": "rect"}, None)]))
    return out


def _profile_candidates(k, body, V, frame, view, items, gc, stub=False):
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
        elif rect and ext >= (STUB_ROD if stub else 4) * max(W, Hh) and max(W, Hh) < 3 * min(W, Hh):  # rod, not a board
            members.append(("BEAM", {"section": "rect", "axis": n.tolist(), "width": W, "height": Hh}, centre))
            kinds.append("rectangle rod -> BEAM")
        elif circ is not None and ext >= 1.5 * 2 * circ[1]:   # a round section is read round before any box rule
            members.append(("BEAM", {"section": "circle", "diameter": 2 * circ[1], "axis": n.tolist()}, centre))
            kinds.append("circle rod -> BEAM")
        elif stub and not holes and ext >= STUB_ROD * max(W, Hh) and max(W, Hh) < 3 * min(W, Hh) \
                and poly.area > 0.6 * W * Hh:              # attached rod (standoff): its section box, swept along its run
            members.append(("BEAM", {"section": "rect", "axis": n.tolist(), "width": W, "height": Hh}, centre))
            kinds.append("attached rod -> BEAM")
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
                kind = "open band -> SHELL"
                if band is None:                           # round end caps / noisy faces: one face + thickness
                    band = _open_band(it["outer"], xf, mirror, og)
                    kind = "open band (one face + thickness) -> SHELL"
                if band is None:
                    return []
                members.append(("SHELL", {"kind": "band", "frame": frm, "side": band["side"],
                                          "side_b": band["side_b"], "side_square": band["side_square"],
                                          "closed": False, "thickness": band["thickness"],
                                          "revise": [{"op": "shell_profile"}]}, None))
                kinds.append(kind)
            else:
                return []
        elif not holes and not rect and ext <= BAND_MAX:   # flat board shaped in its own plane
            box = _true_size([outer], np.c_[V @ u, V[:, 2]]) if len(items) == 1 else None
            if box:
                (cu, cz), (W, Hh) = (box[0] + box[1]) / 2, box[1] - box[0]
                frm = {**frm, "origin_uw": [float(cu), float(cz)]}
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


# ------------------------------------------------------------------ shaped plates and rods (F2), micro bevels (A20)
def micro(size, smin):
    """A20 (user, 2026-12-16): a bevel / edge radius this small against its section is negligible (never shape)."""
    return size <= max(cad.FILLET_MIN_R, min(MICRO_MAX, MICRO_SHARE * smin))


def _clean_ring(P, smin, arcs):
    """Dense ring -> {"points", "arcs"} the way a modeller traces it: nicks and raster steps dropped, micro bevels back
    to the sharp corner, and (arcs=True) a faceted curve read as one arc. CCW; the closing edge is a line if any is."""
    g = Polygon(P).buffer(0)
    m = min(0.005, 0.08 * smin)
    g = g.buffer(m, join_style=2, mitre_limit=4).buffer(-2 * m, join_style=2, mitre_limit=4).buffer(
        m, join_style=2, mitre_limit=4)
    g = max(getattr(g, "geoms", [g]), key=lambda x: x.area)
    R = np.array(g.exterior.coords)[:-1]
    s = int(np.argmax(np.linalg.norm(R - R.mean(0), axis=1)))            # start on a real corner, not mid-edge
    R = np.roll(R, -s, axis=0)
    Q = np.array(Polygon(R).simplify(min(0.002, 0.04 * smin)).exterior.coords)[:-1]
    if _signed_area(Q) < 0:
        Q = Q[::-1]
    i = 0
    while i < len(Q) and len(Q) > 4:                                     # micro bevel -> sharp corner
        n = len(Q)
        a, b, c, d = Q[i - 1], Q[i], Q[(i + 1) % n], Q[(i + 2) % n]
        e0, e1, e2 = b - a, c - b, d - c
        l0, l1, l2 = (float(np.hypot(*e)) for e in (e0, e1, e2))
        cr = lambda p, q: float(p[0] * q[1] - p[1] * q[0])
        t0, t1 = np.arctan2(cr(e0, e1), e0 @ e1), np.arctan2(cr(e1, e2), e1 @ e2)
        if micro(l1 / np.sqrt(2), smin) and min(l0, l2) > 2 * l1 and t0 * t1 > 0 \
                and np.radians(60) <= abs(t0 + t1) <= np.radians(120):
            X = b + e0 * cr(c - b, e2) / cr(e0, e2)
            Q[i] = X
            Q = np.delete(Q, (i + 1) % n, axis=0)
            i = 0
            continue
        i += 1
    n = len(Q)
    out_arcs = []
    if arcs and n >= 5:
        E = np.roll(Q, -1, 0) - Q
        L = np.linalg.norm(E, axis=1)
        F = np.roll(E, 1, 0)
        turn = np.arctan2(F[:, 0] * E[:, 1] - F[:, 1] * E[:, 0], (F * E).sum(1))       # at vertex i
        soft = np.abs(turn) < np.radians(40)
        hard = [i for i in range(n) if not soft[i]]
        if hard:
            Q, L, turn, soft = (np.roll(x, -hard[0], axis=0) for x in (Q, L, turn, soft))
        pts, i = [], 0
        while i < n:
            best = None
            for j in range(min(n, i + n - 1), i + 2, -1):                # arc over the edges i .. j-1 (>= 3 facets)
                mid = [k % n for k in range(i + 1, j)]
                if not all(soft[k] for k in mid) or not (all(turn[k] > 0 for k in mid) or all(turn[k] < 0 for k in mid)):
                    continue
                K = Q[[k % n for k in range(i, j + 1)]]
                A = np.c_[2 * K, np.ones(len(K))]
                cx, cy, w = np.linalg.lstsq(A, (K ** 2).sum(1), rcond=None)[0]
                r = float(np.sqrt(max(w + cx * cx + cy * cy, 1e-12)))
                ch = float(np.hypot(*(K[-1] - K[0])))
                if r > 5 or ch >= 1.98 * r:
                    continue
                sweep = 2 * np.arcsin(ch / (2 * r)) * np.sign(turn[mid[0]])
                tot = sum(turn[k] for k in mid)
                if abs(tot) > np.pi * 0.9 or abs(sweep) < np.radians(12):
                    continue
                c, _ = cad._arc_centre(K[0], K[-1], sweep)
                dev = np.abs(np.linalg.norm(K - np.asarray(c), axis=1) - r).max()
                if dev <= 0.003 and max(L[k % n] for k in range(i, j)) ** 2 / (8 * r) <= 0.006:
                    best = (j, float(sweep))
                    break
            pts.append(Q[i])
            if best:
                out_arcs.append((len(pts) - 1, best[1]))
                i = best[0]
            else:
                i += 1
        Q = np.array(pts)
        n = len(Q)
        if n < 3:
            return None
        isarc = {i for i, _ in out_arcs}
        s = next((i for i in range(n) if (i - 1) % n not in isarc), 0)
        Q = np.roll(Q, -s, axis=0)
        out_arcs = [((i - s) % n, a) for i, a in out_arcs]
    return {"points": Q.tolist(), "arcs": [{"begIndex": int(i), "endIndex": int((i + 1) % n), "arcAngle": float(a),
                                            "fit": True} for i, a in sorted(out_arcs)]}


def _true_size(loops, P):
    """Scale the loops so that the first one's box is the box of the real points P: pixels and cleaning lose 1-3 mm, and
    neighbours must meet exactly. Left alone when they differ more (the outline is not the whole part)."""
    B = np.array(loops[0]["points"])
    b0, b1, t0, t1 = B.min(0), B.max(0), P.min(0), P.max(0)
    if _line_extents(loops[0], b0, b1) and max(np.abs(b0 - t0).max(), np.abs(b1 - t1).max()) <= 0.003:
        for x in loops:
            x["points"] = (t0 + (np.array(x["points"]) - b0) * (t1 - t0) / (b1 - b0)).tolist()
        return t0, t1
    return None


def _line_extents(pa, b0, b1):
    """True when no arc bulges past the box of the loop's points (so scaling the points scales the outline's box)."""
    D = _dense(pa["points"], pa["arcs"])
    return bool((D.min(0) > b0 - 5e-4).all() and (D.max(0) < b1 + 5e-4).all())


def _shaped_candidates(k, body, V, frame, view, items, gc, pockets=(), sil=None):
    """F2: one shaped FRONT / SIDE profile, cleaned like a modeller traces it, pushed along the other axis.
    Plate (depth <= half the profile's long side, ANY thickness) -> flat Extruded Shell cut by the profile, through-holes
    as native Shell holes, niches as native blind holes (F5). Long rod (run >= 3 x its section) -> Beam + Profile."""
    if len(items) != 1:
        return []
    it = items[0]
    ax = {"x": np.asarray(frame["x"]), "y": np.asarray(frame["y"])}
    iu = cad.VIEWS[view][0]
    a_u, n = (ax["x"], ax["y"]) if iu == 0 else (ax["y"], ax["x"])
    u = np.array([-n[1], n[0], 0.0])
    o = np.asarray(frame["o"])

    def ring(loop):
        P = np.asarray(cad.sample_loop(loop), float)
        P3 = o + P[:, :1] * a_u + P[:, 1:2] * Z3
        return np.c_[P3 @ u, P3[:, 2]]

    outer = ring(it["outer"])
    g = Polygon(outer).buffer(0)
    u0, z0, u1, z1 = g.bounds
    W, Hh = u1 - u0, z1 - z0
    if g.area > 0.97 * W * Hh and not it["holes"] and not pockets:
        return []                                            # a rectangle: boards / bars already read it
    s = V @ n
    nmin, ext = float(s.min()), float(np.ptp(s))
    if max(ext, 2 * g.area / max(g.length, 1e-9)) <= HARDWARE_BAR:
        return []                                            # a bent bar (handle): grip Column + standoff Beams (split)
    plate, rod = ext <= 0.5 * max(W, Hh), ext >= 3 * max(W, Hh) and not it["holes"]
    if not (plate or rod):
        return []
    og = np.array([(u0 + u1) / 2, (z0 + z1) / 2])
    frm = {"origin_uw": og.tolist(), "u": u.tolist(), "n": n.tolist(), "nmin": nmin, "ext": ext}
    out, seen = [], set()
    wells = []
    for p in pockets if plate else ():
        r = cad.outline({**sil, "mask": p["mask"]})
        if len(r) != 1 or r[0]["holes"]:                     # an island in the recess: not one hole
            continue
        wells.append((ring(r[0]["outer"]), p))
    for arcs in (True, False):
        loops = [_clean_ring(outer, min(W, Hh), arcs)]
        for h in it["holes"]:
            H = ring(h)
            smin = float(np.ptp(H, axis=0).min())
            if not micro(smin, min(W, Hh)):                  # a pin hole is detail
                loops.append(_clean_ring(H, smin, arcs))
        if any(x is None for x in loops):
            continue
        box = _true_size(loops, np.c_[V @ u, V[:, 2]])
        if box:                                              # the base board is as big: the contour can only cut it
            og, (W, Hh) = (box[0] + box[1]) / 2, box[1] - box[0]
            frm = {**frm, "origin_uw": og.tolist()}
        loops = [_shift(x, og) for x in loops]
        pk = []
        for P, p in wells:
            x = _clean_ring(P, float(np.ptp(P, axis=0).min()), arcs)
            if x is None:
                continue
            X = np.array(x["points"])
            c0, c1 = X.min(0), X.max(0)
            near = [[float(a[np.argmin(np.abs(a - q_))]) for a, q_ in zip((V @ u, V[:, 2]), c_)] for c_ in (c0, c1)]
            s0, s1 = (np.where(np.abs(np.array(a) - b) <= 0.0025, a, b) for a, b in zip(near, (c0, c1)))   # true walls
            x["points"] = (s0 + (X - c0) * (s1 - s0) / (c1 - c0)).tolist()
            pk.append({"loop": _shift(x, og), "side": p["side"], "depth": p["depth"],
                       **({"assumed": True} if p.get("assumed") else {})})
        key = tuple(len(x["points"]) for x in loops)
        if key in seen or len(loops[0]["points"]) < 3:
            continue
        seen.add(key)
        what = f"{len(loops[0]['points'])} points, {len(loops[0]['arcs'])} arcs"
        if plate:
            q = {"kind": "board", "frame": frm, "width": W, "height": Hh, "thickness": ext,
                 "revise": [{"op": "shell_contour", "loops": loops, **({"pockets": pk} if pk else {})}]}
            geon = f"{view.lower()} profile extruded {ext * 1000:.0f} mm -> flat SHELL ({what}, {len(loops) - 1} hole(s)" + \
                (f", {len(pk)} recess(es) {', '.join(f'{h['depth'] * 1000:.0f}' for h in pk)} mm deep)" if pk else ")")
            out.append(_single_or_subs("shaped", geon, k, body, V, [("SHELL", q, None)]))
        else:
            c = og[0] * u + (nmin + ext / 2) * n
            c[2] = og[1]
            q = {"section": "rect", "axis": n.tolist(), "width": W, "height": Hh,
                 "revise": [{"op": "profile", "elem": "beam", "loops": loops[:1]}]}
            out.append(_single_or_subs("shaped", f"{view.lower()} profile swept as a rod -> BEAM + Profile ({what})",
                                       k, body, V, [("BEAM", q, c)]))
    return out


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
        mV = c.get("member_V")
        boardy, ops = [], []
        for i, (tool, q, P, virtual) in enumerate(c["members"]):
            pr, ns, lp = member_prisms(tool, q, P, mV[i] if mV else V, virtual)
            nseg += ns
            loops += lp
            if q.get("operator"):
                reach = q["operator"].get("reach")
                if reach is not None:                        # SubtractionDownwards: cuts everything below it
                    for pr_ in pr:
                        pr_["l0"] = min(pr_["l0"], float(reach) - float(pr_["o"][2]))
                ops += pr
                continue
            if tool in ("SLAB", "WALL", "SHELL") and "thickness" in q:
                boardy.append(_is_board(pr, float(q["thickness"])))
            prisms += pr
        pred = {vn: _raster_prisms(prisms, frame, vn, rv.sil) for vn, rv in real.items()}
        removed_vol = 0.0
        if ops:
            pred, removed_vol = _subtract_pred(prisms, ops, frame, V, real, pred)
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
        th = [float(q["thickness"]) for t, q, _, _ in c["members"]
              if t in ("SLAB", "WALL", "SHELL") and "thickness" in q and not q.get("operator")]
        vol = sum(_prism_volume(p) for p in prisms) * (1.0 - removed_vol)
        maker = 0.0
        if th and all(boardy) and all(min(abs(x * 1000 - s) for s in STOCK_MM) <= 2 for x in th):
            maker = 0.05
        if not ctx["hollow"] and ctx["volume"] and vol > OVERFILL * ctx["volume"]:
            maker = -0.05                                 # a solid part built > 20 % bigger: material that is not there
        if ctx["hollow"] and ctx["volume"]:
            if vol > 1.6 * ctx["volume"]:
                maker = -0.10
            elif all(t in ("SLAB", "WALL", "SHELL") for t in tools) and all(boardy):
                maker = max(maker, 0.05)                  # a hollow part built as boards (bars are no boards)
        if maker:
            crit["MAKER"] = maker
        crit["_vol_ratio"] = round(vol / ctx["volume"], 3) if ctx["volume"] else None
        for vn, pk in ctx.get("pockets", {}).items():       # RECESS: a niche is shape, not something to fill in
            fr_ = cad.VIEWS[vn][0]
            if any(p["depth"] >= POCKET_DEEP for p in pk) and \
                    _fills_pocket(prisms, frame, vn, real[vn].sil, ctx["ext"][1 - fr_], pk) > 0.3:
                crit["RECESS"] = -RECESS
    seen = 1.0
    if ctx.get("samples") is not None and not morph:        # SLICE (A26): the inside, which no outside view shows
        seen = None if ops else slicer.agreement(ctx["samples"], prisms)    # (a cut-away reading is judged by its views)
        if seen is not None and 1 - seen > SLICE_FREE:
            crit["SLICE"] = -round(min(SLICE_MAX, 0.5 * (1 - seen - SLICE_FREE)), 4)
    # DRAWING: detail under 5 mm kept; a real plan / profile corner radius >= 5 mm dropped (shape, not detail)
    unexp, limb = 0, all("limb" in q for _, q, _, _ in c["members"])
    if not morph:
        dts = {}
        slack = 0.0035 if any(a.get("fit") for pa in loops for a in pa.get("arcs", [])) else 0.0    # facets read as one arc
        for vn, pts, thr in ctx.get("fillets", []):
            if limb and vn != "PLAN":                        # A26: a bend of a leg is no rounded corner, its cuts were measured
                continue
            thr = max(thr, slack)
            rv = real[vn]
            if vn not in dts:
                bp = _boundary(pred[vn])
                dts[vn] = ndimage.distance_transform_edt(~bp) if bp.any() else None
            if dts[vn] is None:
                unexp += 1
                continue
            res = rv.sil["res"]
            for mid in pts:
                col, row = np.round((mid - np.asarray(rv.sil["lo"])) / res).astype(int)
                row, col = min(max(row, 0), rv.mask.shape[0] - 1), min(max(col, 0), rv.mask.shape[1] - 1)
                if dts[vn][row, col] * res > thr:
                    unexp += 1
                    break
    drawing = 0.0
    if morph:
        if ctx["morph_small_edges"]:
            drawing -= 0.05
    elif any(_has_detail(pa) for pa in loops):
        drawing -= 0.05
    if unexp:
        drawing -= 0.05
        if unexp >= 3 and unexp == len(ctx["fillets"]):      # a rounded object read square: its character is lost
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
    nops = sum(bool(q.get("operator")) for _, q, _, _ in c["members"])
    edit = max(EDIT_COST.get(t, 0.15) for (t, q, _, _) in c["members"] if not q.get("operator"))
    if any("profile" in q or any(o.get("op") == "profile" for o in (q.get("revise") or [])) for _, q, _, _ in c["members"]):
        edit = max(edit, EDIT_PROFILE)
    edit += EDIT_SEO * nops                                 # each operator + its SEO link is one more edit
    crit["EDIT"] = -edit
    total = fit + sum(v for kk, v in crit.items() if not kk.startswith("_"))
    c["pred"] = pred
    c["score"] = {"iou": {vn: round(v, 4) for vn, v in ious.items()}, "iou_min": round(iou, 4),
                  "edge_mm": {vn: round(v, 2) for vn, v in edges.items()}, "edge": round(edge, 4),
                  "slices": None if seen is None or ctx.get("samples") is None else round(seen, 4),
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


def _solids(c, V):
    """Prisms of a reading, cutters left out."""
    mV = c.get("member_V")
    return [p for i, (tool, q, P, virtual) in enumerate(c["members"]) if tool not in ("SKIP", "MORPH") and not q.get("operator")
            for p in member_prisms(tool, q, P, mV[i] if mV else V, virtual)[0]]


def _surface(c, V):
    """Triangles of a reading, where they sit. None: there is nothing to draw."""
    from .coverage import _prism_mesh
    T = [np.asarray(t).reshape(-1, 3, 3) for t in map(_prism_mesh, _solids(c, V)) if len(t)]
    return np.concatenate(T) if T else None


def _off(body, T):
    """How far a reading is from the part, m: (part's faces -> reading, 95 %; the same, 99.5 %; reading's faces -> part, 95 %)."""
    from . import coverage as cv
    n = len(T) * 3
    P = T.reshape(-1, 3)
    b = {"vertices": [dict(zip("xyz", p)) for p in P.tolist()], "polygons": [{"vertexIds": [i, i + 1, i + 2]} for i in range(0, n, 3)]}
    there, back = cv._Surface(T).distance(cv._samples(body)), cv._Surface(cv._mesh(body)).distance(cv._samples(b))
    return (*map(float, np.percentile(there, (95, 99.5))), float(np.percentile(back, 95)))


def _outside(c, V):
    """How far a reading sticks out of the part's own box, m."""
    T = _surface(c, V)
    if T is None:
        return 0.0
    P = T.reshape(-1, 3)
    return float(max((V.min(0) - P.min(0)).max(), (P.max(0) - V.max(0)).max(), 0.0))


def _one_first(scored, body, V):
    """A27: the reading a person takes: one native element before many or a Morph; a Morph only for the tiny ones."""
    best = scored[0]
    if float(np.ptp(V, axis=0).max()) <= TINY:
        morph = next((c for c in scored if c["sig"] == ("MORPH",)), None)
        if best is morph or morph is None:
            return best, None
        T = _surface(best, V)
        off = _off(body, T)[0] if T is not None else 1.0
        m = best["members"]                                      # a round cup or peg stays a Column, a crooked bracket does not
        near = TINY_ROUND if len(m) == 1 and m[0][0] in ("COLUMN", "BEAM") and m[0][1].get("section") == "circle" else TINY_OFF
        return (morph, f"tiny part, the best native element is {1000 * off:.1f} mm off") if off > near else (best, None)
    if len(best["members"]) == 1 and best["sig"] != ("MORPH",):
        return best, None
    vol = lambda c: sum(map(_prism_volume, _solids(c, V)))
    for c in scored[1:]:                                         # best first
        if len(c["members"]) > 1 or c["sig"] == ("MORPH",) or c["score"]["total"] < ONE_MIN:
            continue
        T = _surface(c, V)
        if T is None:
            continue
        off, step, _ = _off(body, T)
        if off <= ONE_OFF and step <= ONE_STEP and (best["sig"] == ("MORPH",) or vol(c) <= ONE_MATERIAL * vol(best)):
            return c, f"one {c['tool']} {1000 * off:.1f} mm off instead of {' + '.join(sorted(best['sig']))} x{len(best['members'])}"
    return best, None


def _choices(scored, shaped=None, top=6):
    """The best reading of every distinct tool set, best first: what a person may pick instead (engine/intent.py). A Wall
    with its true section (shaped) stands for the plain one."""
    best = {}
    path = next((c for c in scored if c["sig"] == ("WALL",) and c["source"] != "slice" and "path" in (c["members"][0][1] or {})), None)
    for c in scored:
        w = c["sig"] == ("WALL",)
        if w and shaped is None and c["source"] == "slice" and path and c["score"]["total"] - path["score"]["total"] < 0.05:
            c = path                                         # as good, and it can go on round a corner (A24)
        best.setdefault(c["sig"], shaped if w and shaped is not None else c)
    return [{**_winner_for_lower(c), "sig": list(sig)} for sig, c in list(best.items())[:top]]


def _piece_body(body, Vp, T, k, j):
    return {**body, "vertices": [{"x": float(a), "y": float(b), "z": float(c)} for a, b, c in Vp],
            "polygons": [{"vertexIds": list(map(int, t))} for t in T],
            "meta": {**body.get("meta", {}), "src": k, "sub": j}}


DEPTH_VIEW = {0: "SIDE", 1: "FRONT", 2: "PLAN"}         # frame axis -> the view that looks along it


def _judge_piece(k, pb, frame, res, gc, run_axis=None, log=print, exact=None):
    """Best single-geon candidate for one split piece, scored on the piece's own silhouettes. An attached member
    (run_axis given: the normal of the cut that freed it) is swept along that axis: it runs away from the main
    member (a standoff, a leg, a rail end), so only the generator that sweeps along it is asked."""
    Vp = _V(pb)
    polys = pb["polygons"]
    sils = cad.silhouettes(Vp, polys, frame, res, min_feature=0.002)
    outl = {vn: cad.outline(sv, 0.002) for vn, sv in sils.items()}
    if exact:                                                # A26: a cut gives the true lines and arcs of the outline
        outl[DEPTH_VIEW[run_axis]] = exact
    real = {vn: _RealView(sv) for vn, sv in sils.items()}
    ext = np.ptp(cad.to_frame(Vp, frame), axis=0)
    ctx = {"thin": float(ext.min()) < THIN, "hollow": False, "volume": 0.0, "datums": None, "morph_faces": 0,
           "morph_small_edges": False, "fillets": _real_fillets(outl, sils)}
    views = ["PLAN", "FRONT", "SIDE"] if run_axis is None else [DEPTH_VIEW[run_axis]]
    cands = []
    for vn in views:
        try:
            if vn == "PLAN":
                cands += _plan_candidates(k, pb, Vp, frame, outl["PLAN"], gc)
            else:
                cands += _profile_candidates(k, pb, Vp, frame, vn, outl[vn], gc, stub=run_axis is not None)
        except Exception as e:
            log(f"  #{k} split piece {vn} geon failed: {e!r}")
    scored = []
    for c in cands:
        try:
            scored.append(_score(c, real, frame, Vp, ctx))
        except Exception as e:
            log(f"  #{k} split piece candidate {c['tool']} not scored: {e!r}")
    scored = [c for c in scored if c["sig"] != ("MORPH",)]
    if run_axis is None:
        try:
            for c in _subtract_candidates(k, pb, Vp, frame, outl, real, scored, log):
                scored.append(_score(c, real, frame, Vp, ctx))
        except Exception as e:
            log(f"  #{k} split piece subtract failed: {e!r}")
    if not scored and run_axis is not None:                  # nothing sweeps along the run: ask every generator
        return _judge_piece(k, pb, frame, res, gc, None, log)
    return max(scored, key=lambda c: c["score"]["total"]) if scored else None


def _assembly(k, pcs, source, geon):
    """Pieces [(body, vertices, best reading)] -> (one candidate of all their members, its subparts)."""
    members, mV, subs = [], [], []
    for pb, Vp, best in pcs:
        first = len(subs)
        bsubs = best.get("subparts") or []
        bmV = best.get("member_V") or []
        for i, (t, q, P, _) in enumerate(best["members"]):
            b0 = bsubs[i][0] if i < len(bsubs) else pb
            sb = {**b0, "meta": {**pb["meta"], "sub": len(subs)}}
            if q.get("operator"):                            # SEO operator: its target = this piece's first member
                q = {**q, "operator": {**q["operator"], "target_sub": first}}
                P = dc_replace(P, params=q)
            members.append((t, q, P, True))
            mV.append(bmV[i] if i < len(bmV) else Vp)
            subs.append((sb, P))
    asm = _cand(source, geon, members, k, subparts=subs)
    asm["member_V"] = mV
    asm["tool"] = "ASSEMBLY"                                # members of different tools, one object group
    return asm, subs


def _slice_candidates(k, body, V, frame, sl, gc, log=print):
    """A26: what the cuts say. A stack of round cuts on one upright line -> tapered COLUMNs (a turned leg); along each axis
    every run of equal cuts is one outline carried along that axis, read by the generator that sweeps that way."""
    out = []
    lb = slicer.limb(sl)
    if lb is not None:
        kind, P = lb
        zs = P[:, 0].copy()
        for i in range(1, len(zs)):                         # closer than MIN_BAND: a step, not a cone
            if zs[i] - zs[i - 1] < slicer.MIN_BAND:
                zs[i] = zs[i - 1]
        zs[zs == zs[-1]] = P[-1, 0]
        C = np.asarray(frame["o"])[:2] + P[:, 1:2] * np.asarray(frame["x"])[:2] + P[:, 2:3] * np.asarray(frame["y"])[:2]
        mem = []
        for i in range(len(P) - 1):
            if zs[i + 1] - zs[i] < 1e-4:
                continue
            a, b = np.maximum(P[i, 3:], 0.002), np.maximum(P[i + 1, 3:], 0.002)
            if np.abs(a - b).max() < 0.001:
                a = b = (a + b) / 2
            c0, c1 = C[i], C[i + 1]
            if np.hypot(*(c1 - c0)) < 0.0005:
                c0 = c1 = (c0 + c1) / 2
            q = {"section": kind, "limb": {"yaw": float(np.arctan2(frame["x"][1], frame["x"][0])), "z0": float(zs[i] + frame["o"][2]),
                                           "z1": float(zs[i + 1] + frame["o"][2]), "c0": c0.tolist(), "c1": c1.tolist(),
                                           "s0": a.tolist(), "s1": b.tolist()}}
            if np.abs(a - b).max() > 0:
                q["revise"] = [{"op": "column_taper", "endWidth": float(b[0]), "endDepth": float(b[1])}]
            mem.append(("COLUMN", q, None))
        if mem and len(mem) <= 2 * SLICE_MEMBERS:
            c = _single_or_subs("slice", f"{LIMB}: {len(mem)} straight runs -> COLUMN each", k, body, V, mem)
            c["tool"] = "ASSEMBLY" if len(mem) > 1 else "COLUMN"
            out.append(c)
    for a, ax in sl["axes"].items():
        if ax["bands"] is None or ax["open"] > slicer.OPEN_MAX:
            continue
        cells = [(b, g) for b in ax["bands"] for g in slicer.pieces(b["mid"]) if g.area > 1e-5]
        if not 1 <= len(cells) <= SLICE_MEMBERS:
            continue
        if not all(slicer.same(b["mid"], b[e], SLICE_DRIFT) for b in ax["bands"] for e in "ab"):
            continue                                        # the outline wanders: one element per run would be a staircase
        pcs = []
        for j, (b, g) in enumerate(cells):
            Vp, T = slicer.solid(g, b["t0"], b["t1"], a, frame)
            pb = _piece_body(body, Vp, T, k, j)
            best = _judge_piece(k, pb, frame, 0.0005 if min(np.ptp(Vp, axis=0)) < THIN else 0.001, gc, a, log, slicer.outline(g))
            if best is None:
                pcs = None
                break
            pcs.append((pb, Vp, best))
        if pcs:
            c = _assembly(k, pcs, "slice", f"{ax['cuts']} cuts across {'xyz'[a]}: {len(ax['bands'])} runs -> "
                                           + ", ".join(b["tool"] for _, _, b in pcs))[0]
            if len(c["members"]) == 1:
                c["tool"] = c["members"][0][0]
            out.append(c)
    return out


def _split_assembly(k, body, V, polys, frame, vn, cells, cuts, res, gc, log, tag):
    """One partition -> ([assembly candidate(s)], pieces, subs) or None (a cell without faces or without a native
    geon). When attached rods (BEAM) butt into a rod main member (COLUMN / BEAM) along their own run, a second
    assembly runs them on to the main member's axis (how a bent / mitred rod is modelled: members meet at axes);
    the scoring decides which one the drawing supports."""
    from shapely.geometry import Point
    iu, iv = cad.VIEWS[vn]
    cells = sorted(cells, key=lambda c: -c.area)
    pieces, meta = [], []
    for j, cell in enumerate(cells):
        Vp, T = cad.clip_to_cell(V, polys, frame, vn, cell, cuts, res)
        if len(T) < 4:
            log(f"  #{k} split {tag}: cell {j} of {vn} has no faces")
            return None
        pb = _piece_body(body, Vp, T, k, j)
        run = None
        pe = np.ptp(cad.to_frame(Vp, frame), axis=0)
        stub = pe[3 - iu - iv] <= 1.5 * min(pe[iu], pe[iv])  # a rod-like stub: no deeper than its own section
        if j > 0 and stub:                                   # attached stub: its run = its long side in this view,
            bx0, by0, bx1, by1 = cell.bounds                 # else (near square) the normal of its own cut
            lu, lv = bx1 - bx0, by1 - by0
            if max(lu, lv) >= 1.2 * min(lu, lv):
                run = iu if lu > lv else iv
            else:
                for X, Y in cuts:
                    if cell.boundary.distance(Point((X + Y) / 2)) < 1e-4:
                        d = (Y - X) / max(np.linalg.norm(Y - X), 1e-12)
                        nrm2 = np.array([-d[1], d[0]])
                        run = [iu, iv][int(np.argmax(np.abs(nrm2)))]
                        break
        best = _judge_piece(k, pb, frame, res, gc, run, log)
        if best is None:
            log(f"  #{k} split {tag}: no native geon for cell {j} of {vn}")
            return None
        pieces.append((pb, Vp, best))
        meta.append((cell, run, T))

    def build(pcs, label):
        kinds = ", ".join(f"{b['tool']}" for _, _, b in pcs)
        return _assembly(k, pcs, "split", f"split in {vn.lower()} ({label}) at {len(cuts)} concave crease cut(s) -> "
                                          f"{len(pcs)} members: {kinds}")

    asm, subs = build(pieces, tag)
    out = [asm]
    # joined variant: attached rods run on to the main rod's axis
    joined, changed = list(pieces), False
    if pieces[0][2]["tool"] in ("COLUMN", "BEAM"):
        axes3 = [np.asarray(frame["x"], float), np.asarray(frame["y"], float), np.asarray(frame["z"], float)]
        dom_b = cells[0].bounds
        for j in range(1, len(pieces)):
            pb, Vp, best = pieces[j]
            cell, run, T = meta[j]
            if best["tool"] != "BEAM":
                continue
            for X, Y in cuts:
                if cell.boundary.distance(Point((X + Y) / 2)) >= 1e-4:
                    continue
                d = (Y - X) / max(np.linalg.norm(Y - X), 1e-12)
                nax = int(np.argmax(np.abs([-d[1], d[0]])))
                if [iu, iv][nax] != run:
                    continue
                c0 = float(((X + Y) / 2)[nax])
                m = (dom_b[nax] + dom_b[nax + 2]) / 2
                dist = m - c0
                if abs(dist) < 2 * res or not (min(dom_b[nax], dom_b[nax + 2]) - res <= c0
                                                <= max(dom_b[nax], dom_b[nax + 2]) + res):
                    continue
                Vf = cad.to_frame(Vp, frame)[:, [iu, iv][nax]]
                on = np.where(np.abs(Vf - c0) < 1.5 * res)[0]
                if len(on) < 3:
                    continue
                remap = {int(i): len(Vp) + n for n, i in enumerate(on)}
                Vx = np.vstack([Vp, Vp[on] + dist * axes3[[iu, iv][nax]]])
                Tx = [list(t) for t in T] + [[remap[int(i)] for i in t] for t in T if all(int(i) in remap for i in t)]
                pbx = _piece_body(body, Vx, Tx, k, j)
                bx = _judge_piece(k, pbx, frame, res, gc, run, log)
                if bx is not None and bx["tool"] == "BEAM":
                    joined[j] = (pbx, Vx, bx)
                    changed = True
                break
    if changed:
        out.append(build(joined, tag + ", rods joined at the main axis")[0])
    return out, pieces, subs


def _split_candidates(k, body, V, polys, frame, outl, sils, gc, log=print):
    """SPLIT stage (minima rule): the view whose single outline has the most concave creases is partitioned into
    cells (cad.split_cells). The two best different partitions (first: the main member stays whole; second: the
    other way of closing the creases) are lifted to sub-meshes (cad.clip_to_cell), each cell judged alone. Returns
    the assembly candidates + the dominant member alone of the first one (source 'split'), or []; scoring decides."""
    order = []
    for vn, items in outl.items():                         # holes are filled: the cut runs on the outer outline
        if len(items) == 1:                                # (a through-hole is the SUBTRACT reading's business)
            order.append((len(items[0]["outer"]["concave"]), vn))
    order.sort(key=lambda x: -x[0])
    found = []
    for nc, vn in order:                                   # every view with a crease competes (round 5): the best
        if nc < 1:                                         # scoring assembly wins, not the most creases
            continue
        r = cad.split_cells(outl[vn][0]["outer"], SPLIT_MIN_SIDE, top=SPLIT_PARTITIONS)
        if r:
            found.append((vn, r))
    if not found:
        log(f"  #{k} split: no view with a partitionable outline (concave creases {[o[0] for o in order]})")
        return []
    out, first = [], None
    for vn, parts in found:
        res = sils[vn]["res"]
        good = False
        for rank, (cells, cuts) in enumerate(parts):
            r = _split_assembly(k, body, V, polys, frame, vn, cells, cuts, res, gc, log,
                                "main member whole" if rank == 0 else f"partition {rank + 1}")
            if r is None:
                continue
            out += r[0]
            if first is None:
                first = r
            good = good or min(b["score"]["fit"] for _, _, b in r[1]) >= SPLIT_FIT
        if good:
            break                                          # this view already explains every member: done
    if first is not None:
        _, pieces, subs = first
        pb, Vp, best = pieces[0]
        n0 = len(best["members"])
        dom = _cand("split", f"dominant member only ({best['tool']}; attached members dropped)",
                    [(t, q, P, True) for t, q, P, _ in best["members"]], k, subparts=subs[:n0])
        dom["member_V"] = [Vp] * n0
        out.append(dom)
    return out


def _ring_t(it):
    try:
        g = Polygon(cad.sample_loop(it["outer"]), [cad.sample_loop(h) for h in it["holes"]]).buffer(0)
        return 2 * g.area / max(g.length, 1e-12)
    except Exception:
        return np.inf


def _real_fillets(outl, sils):
    """Snapped fillets (r >= 5 mm) and round ends (sweep >= 120 deg, r >= 2.5 mm: a bar >= 5 mm read round) of the
    real outlines: (view, test points (u, v), tolerance m). A fillet is tested at its mid point; a round end at the
    two points 45 deg either side of it (its mid point lies ON the squared end, so it proves nothing). A candidate whose
    predicted boundary misses a test point by more than half the squared gap (r (1 - cos(turn / 2)) for a fillet,
    r (1 - cos 45) for a round end), capped at 2 mm, floored at 1.5 px, drops that round shape."""
    out = []
    for vn, items in outl.items():
        res = sils[vn]["res"]
        for it in items:
            smin = float(np.ptp(np.asarray(cad.sample_loop(it["outer"])), axis=0).min())
            for lp in [it["outer"]] + it["holes"]:
                for sg in lp["segs"]:
                    if sg["t"] != "arc" or not sg.get("snap"):
                        continue
                    c, um = np.asarray(sg["c"]), cad._unit_mid(sg)
                    if abs(sg["sweep"]) >= np.radians(120) and sg["r"] >= cad.FILLET_MIN_R / 2:
                        pts = [c + sg["r"] * cad._rot(um, a) for a in (np.pi / 4, -np.pi / 4)]
                        gap = sg["r"] * (1 - np.cos(np.pi / 4))
                    elif sg["r"] >= cad.FILLET_MIN_R and not micro(sg["r"], smin):      # A20: edge bevels are no shape
                        pts = [c + sg["r"] * um]
                        gap = sg["r"] * (1 - np.cos(min(abs(sg["sweep"]), np.pi) / 2))
                    else:
                        continue
                    out.append((vn, pts, max(1.5 * res, min(0.002, 0.5 * gap))))
    return out


def _leg_pieces(bodies, decisions):
    """Small compact parts that sit on the end of a COLUMN (collar, cap, foot): pieces of that leg (A21). A collar on a
    collar counts too, so the search repeats until nothing is added. -> {piece: (leg, "top" / "bottom" of the leg)}"""
    box = lambda V: (V.min(0), V.max(0))
    legs = [(d["part"], _V(bodies[d["part"]])) for d in decisions if d["winner"]["tool"] == "COLUMN"]
    rest = {d["part"]: _V(bodies[d["part"]]) for d in decisions if d["winner"]["tool"] in ("SLAB", "SHELL")}
    out, grew = {}, True
    while grew and legs:
        grew = False
        for k, V in list(rest.items()):
            lo, hi = box(V)
            w = (hi - lo)[:2]
            if w.max() > LEG_PIECE or w.max() >= 2 * w.min():
                continue
            for j, L in legs:
                a, b = box(L)
                for end, z, face in (("bottom", a[2], hi[2]), ("top", b[2], lo[2])):
                    e = L[np.abs(L[:, 2] - z) < 0.002]
                    c, we = (e.min(0) + e.max(0))[:2] / 2, np.ptp(e[:, :2], axis=0).max()
                    if abs(z - face) < 0.002 and np.abs(c - (lo + hi)[:2] / 2).max() < 0.25 * w.max() and w.max() <= 3 * we:
                        break
                else:
                    continue
                out[k] = (j, end)
                legs.append((k, rest.pop(k)))
                grew = True
                break
    return out


def _meet(leg, piece, end):
    """The leg ends exactly at the flat face of its collar / foot. In the file that face may be tilted a degree or two:
    the leg was cut to the tilt, the piece is built flat, and they would overlap by a millimetre."""
    if "box" not in piece:
        return
    z = float(piece["box"][0 if end == "top" else 1][2])
    if "box" in leg:
        leg["box"][1 if end == "top" else 0][2] = z
    elif end == "top":
        leg["z1"] = z
    else:
        if "lean" in leg:                                    # its origin lies on the axis at the bottom
            run = np.tan(leg["lean"]) * (z - leg["z0"])
            leg["origin"] = [o + d * run for o, d in zip(leg["origin"], leg["lean_dir"])]
        leg["z0"] = z


def _judge_part(k, body, p, subs, datums, views, leg=False, log=print):
    """Stages 3-5 for one part. Needs nothing from the other parts, so parts can run in parallel."""
    from ..writer import merge_coplanar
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
    if rings and not habits.plate_with_hole(outl["PLAN"]) and all(_ring_t(it) < RING_DRAW for it in rings):   # F3 / L7: a sheet ring encloses its plan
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
           "morph_faces": len(merged), "morph_small_edges": small, "fillets": _real_fillets(outl, sils),
           "ext": ext, "pockets": {vn: _pockets(V, polys, frame, vn, sils[vn]) for vn in ("FRONT", "SIDE")}}
    gc = np.asarray(body.get("meta", {}).get("group_center", V.mean(0)))[:2]
    sl = None
    try:                                                  # A26: cuts across the part's own axes
        sl = slicer.read(V, polys, frame)
        ctx["samples"] = slicer.samples(sl)
    except Exception as e:
        log(f"  #{k} slices failed: {e!r}")
    if "skin model" in p.reason:                          # a cut through a skin reads as solid: it says nothing of the inside
        ctx["samples"] = None
    cands = _rules_candidates(k, p, subs)
    try:                                                  # A28: what a person would call it
        cands += habits.candidates(k, body, V, frame, outl, sils, vol) + habits.holed_boards(k, V, frame, outl)
    except Exception as e:
        log(f"  #{k} habit readings failed: {e!r}")
    try:
        cands += _plan_candidates(k, body, V, frame, outl["PLAN"], gc, leg)
    except Exception as e:                                # a failed hypothesis is just not proposed
        log(f"  #{k} plan geon failed: {e!r}")
    for vn in ("FRONT", "SIDE"):
        try:
            cands += _profile_candidates(k, body, V, frame, vn, outl[vn], gc)
        except Exception as e:
            log(f"  #{k} {vn} geon failed: {e!r}")
        try:
            cands += _shaped_candidates(k, body, V, frame, vn, outl[vn], gc, ctx["pockets"][vn], sils[vn])
        except Exception as e:
            log(f"  #{k} {vn} shaped profile failed: {e!r}")
    filled_box = 1.0
    try:
        more, filled_box = _section_candidates(k, body, V, polys, outl["PLAN"], gc, cands)
        cands += more
    except Exception as e:
        log(f"  #{k} section failed: {e!r}")
    try:
        cands += _lean_candidates(k, body, V, polys)
    except Exception as e:
        log(f"  #{k} lean failed: {e!r}")
    try:
        cands += _turned_candidates(k, body, V, polys)
    except Exception as e:
        log(f"  #{k} turned leg failed: {e!r}")
    if sl is not None:
        try:
            cands += _slice_candidates(k, body, V, frame, sl, gc, log)
        except Exception as e:
            log(f"  #{k} slice readings failed: {e!r}")
    if leg and any(c["sig"] == ("COLUMN",) for c in cands):    # A21: one leg, one tool
        cands = [c for c in cands if c["sig"] in (("COLUMN",), ("MORPH",))]
    if not any(c["sig"] == ("MORPH",) for c in cands):
        cands.append(_cand("morph", "exact body (always valid)", [("MORPH", {}, None, False)], k))
    scored = []
    for c in cands:
        try:
            scored.append(_score(c, real, frame, V, ctx))
        except Exception as e:
            log(f"  #{k} candidate {c['source']}/{c['tool']} not scored: {e!r}")
    if closed:
        try:                                              # TAPER / CARVE: tapered column (+ quadrant carve)
            for c in _taper_candidates(k, body, V, polys, log):
                scored.append(_score(c, real, frame, V, ctx))
                log(f"  #{k} {c['source']}: {c['geon']} -> {scored[-1]['score']['total']}")
        except Exception as e:
            log(f"  #{k} taper failed: {e!r}")
    try:                                                  # SUBTRACT: a sweep minus through-hole operators
        for c in _subtract_candidates(k, body, V, frame, outl, real, scored, log):
            scored.append(_score(c, real, frame, V, ctx))
            log(f"  #{k} subtract: {c['geon']} -> {scored[-1]['score']['total']}")
    except Exception as e:
        log(f"  #{k} subtract failed: {e!r}")
    nat_c = [c for c in scored if c["sig"] != ("MORPH",)]
    nat = [max(nat_c, key=lambda c: c["score"]["total"])["score"]["fit"]] if nat_c else []   # the best native
    split_tried = False
    rules_fit = max([min(c["score"]["iou_min"], c["score"]["edge"]) for c in scored
                     if c["source"] == "rules" and c["sig"] != ("MORPH",)], default=0.0)   # geometry explained
    creased = any(len(it) == 1 and not it[0]["holes"] and len(it[0]["outer"]["concave"]) >= 1
                  for it in outl.values())
    if closed and rules_fit < SPLIT_SKIP_RULES and (not nat or max(nat) < SPLIT_FIT or creased):
        # SPLIT always competes when an outline has a concave crease; rules boards that fit already are left alone
        split_tried = True
        try:
            sc_ = _split_candidates(k, body, V, polys, frame, outl, sils, gc, log)
            for c in sc_:
                scored.append(_score(c, real, frame, V, ctx))
            for c in sc_:
                log(f"  #{k} split: {c['geon']}")
        except Exception as e:
            log(f"  #{k} split failed: {e!r}")
    wild = [c for c in scored if c["sig"] != ("MORPH",) and _outside(c, V) > OUT_MAX]
    for c in wild:                                               # A33: what reaches beyond the part is a misread, however well it covers
        log(f"  #{k} left out: {c['geon']} sticks {1000 * _outside(c, V):.0f} mm out of the part")
        scored.remove(c)
    scored.sort(key=lambda c: -c["score"]["total"])
    best = scored[0]
    if best["source"] == "slice" and len(best["members"]) > 1:   # A26: layers have to be worth an extra element
        one = next((c for c in scored if len(c["members"]) == 1 and c["sig"] != ("MORPH",)), None)
        if one is not None and best["score"]["total"] - one["score"]["total"] <= ONE_PIECE:
            one["score"]["critics"]["ONE_PIECE"] = round(best["score"]["total"] - one["score"]["total"] + 1e-4, 4)
            one["score"]["total"] = round(best["score"]["total"] + 1e-4, 4)
            scored.remove(one)
            scored.insert(0, one)
            best = one
    if best["source"] == "split" and len(best["members"]) > 1:   # one solid piece stays one element (F2)
        one = next((c for c in scored if c["source"] == "shaped" and c["sig"] == ("SHELL",)), None)
        if one is not None and best["score"]["total"] - one["score"]["total"] <= ONE_PIECE:
            one["score"]["critics"]["ONE_PIECE"] = round(best["score"]["total"] - one["score"]["total"] + 1e-4, 4)
            one["score"]["total"] = round(best["score"]["total"] + 1e-4, 4)
            scored.remove(one)
            scored.insert(0, one)
            best = one
    one, one_why = _one_first(scored, body, V)
    if one is not best:
        one["score"]["critics"]["ONE_FIRST"] = round(best["score"]["total"] - one["score"]["total"] + 1e-4, 4)
        one["score"]["total"] = round(best["score"]["total"] + 1e-4, 4)
        scored.remove(one)
        scored.insert(0, one)
        best = one
    from .section import GEON, SHAPED
    shaped = next((c for c in scored if c["geon"] == GEON), None)  # A24: at 1:50 a plain board looks the same, but the section
    if shaped is not None:                                         # is what the piece is about. A straight one that is no
        scored.remove(shaped)                                      # plain board here keeps its tool: only its neighbours can
        best, path = scored[0], shaped["members"][0][1]["path"]    # tell an edging from a rod (section.edging)
        more = best["score"]["total"] - shaped["score"]["total"]
        if filled_box <= SHAPED and best["sig"] in (("SLAB",), ("WALL",)):
            if more >= 0:
                shaped["score"]["critics"]["SECTION"] = round(more + 1e-4, 4)
                shaped["score"]["total"] = round(best["score"]["total"] + 1e-4, 4)
            best = shaped
        elif more < 0 and (path["arcs"] or len(path["points"]) > 2):
            best = shaped
        scored.insert(0 if best is shaped else next((i for i, c in enumerate(scored) if i and c["score"]["total"]
                                                     < shaped["score"]["total"]), len(scored)), shaped)
    up = next((c for c in scored if c["geon"] == UPRIGHT), None)   # A23: a Slab or a Wall is the same solid here, so the
    if up is not None and best["sig"] in (("SLAB",), ("WALL",)):   # shape cannot choose: what it is does. They stay as choices
        up["score"]["critics"]["UPRIGHT"] = round(best["score"]["total"] - up["score"]["total"] + 1e-4, 4)
        up["score"]["total"] = round(best["score"]["total"] + 1e-4, 4)
        scored.remove(up)
        scored.insert(0, up)
        best = up
    fills = None                                                   # new faces inside an open body: it would be solid
    if best is not shaped and len(best["members"]) == 1 and best["sig"] != ("MORPH",) and np.ptp(V, axis=0).min() >= HOLLOW_SIZE:
        fills = _off(body, _surface(best, V))[2]
        cuts = [o for o in best["members"][0][1].get("revise") or [] if any(h.get("assumed") for h in o.get("pockets") or [])]
        if cuts:                                                   # its bays are open: a rounded one stays one Shell with cuts,
            fills = None if cuts[0]["loops"][0]["arcs"] else np.inf     # a straight one is Walls and Slabs
    habit, habit_why = (None, None) if best is shaped else habits.prefer(
        scored, lambda c: _off(body, _surface(c, V)), float(np.ptp(V, axis=0).max()) <= TINY,
        fills is not None and fills > HOLLOW_OFF, habits.plate_with_hole(outl["PLAN"]), ext, vol)
    if habit is not None:
        habit["score"]["critics"]["HABIT"] = round(best["score"]["total"] - habit["score"]["total"] + 1e-4, 4)
        habit["score"]["total"] = round(best["score"]["total"] + 1e-4, 4)
        scored.remove(habit)
        scored.insert(0, habit)
        best, fills = habit, None
    extra = _off(body, _surface(best, V))[2] if fills is None and len(best["members"]) == 1 and best["sig"] != ("MORPH",) else 0.0
    straight = up is not None and best["sig"] == ("COLUMN",) and _corner_circle(V) is not None
    same = (("SLAB",), ("WALL",)) if straight else ()              # a bottle or a glass stays a question
    if best["sig"] == ("BEAM",) and any(c["geon"].startswith(habits.ROD) for c in scored):   # A28: the same bar
        same = (("SLAB",), ("WALL",))
    if best["sig"] == ("COLUMN",) and habits.is_slat(ext, vol):    # A30: the same solid as a Wall
        same = (("SLAB",), ("WALL",))
    if best is shaped:                                             # the same solid with its section left out, or as a rod
        same = (("SLAB",), ("BEAM",))
    other = next((c for c in scored[1:] if c["sig"] != best["sig"] and c["sig"] not in same and c is not shaped
                  and not ("ONE_PIECE" in best["score"]["critics"] and c["source"] in ("split", "slice"))
                  and not ("ONE_FIRST" in best["score"]["critics"] and (len(c["members"]) > 1 or "MORPH" in (*c["sig"], *best["sig"])))),
                 None)
    if habit is not None:                                          # the others are the same piece under another name
        other = None
    margin = 1.0 if other is None else _clamp((best["score"]["total"] - other["score"]["total"]) / MARGIN_SPAN)
    vis, vis_per = _visibility(V, polys, views, k)
    arc_ok = best["score"]["arc_ok"]
    conf = best["score"]["fit"] * (0.6 + 0.4 * margin) * (0.8 + 0.2 * vis) * (1 - ARC_CONF + ARC_CONF * arc_ok)
    if best["score"].get("slices") is not None:              # material the cuts show and the reading does not (or adds)
        conf *= 0.5 + 0.5 * best["score"]["slices"]
    action = "build" if conf >= BUILD else "flag" if conf >= FLAG else "ask"
    if best["sig"] == ("MORPH",) and action == "build":
        action = "flag"                                    # L8: the fallback is reported, not trusted
    if arc_ok < 1 and action == "build":
        action = "flag"                                    # F4: unclosed arcs / dropped fillets are not trusted
    if fills is not None and fills > HOLLOW_OFF and action == "build":
        action = "ask"
    if extra > HOLLOW_OFF and action == "build":           # A33: the same look back for thin parts
        action = "ask"
    assumed = "skin model" in best["geon"] or any(h.get("assumed") for _, q, _, _ in best["members"]
                                                  for o in q.get("revise") or [] for h in o.get("pockets") or [])
    spot = 0.0 if best["sig"] == ("MORPH",) else _worst(best["pred"], real)
    if spot > SPOT and action == "build":
        action = "flag"
    if best["geon"].startswith(habits.RING) or best["geon"].startswith(habits.TURNED) and action == "build":   # A30: hollow is ours, the file has a block; A32: its rings are gone
        action = "flag"
    if assumed and action == "build":
        action = "flag"                                    # the board thickness is ours, not the file's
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
    if one_why and best is one:
        why.append(f"{one_why} (A27)")
    if habit_why:
        why.append(f"{habit_why} ({'A32' if habit_why.startswith(habits.TURNED) else 'A30' if habit_why.startswith(habits.A30) else 'A29' if habit_why.startswith(habits.A29) else 'A28'})")
    if spot > SPOT:
        why.append(f"one spot is {1000 * spot:.0f} mm wide where the part and this reading differ")
    if assumed:
        why.append(f"hollow with boards of an assumed {1000 * BOARD_T:.0f} mm (A28)")
    if fills is not None and fills > HOLLOW_OFF:
        why.append("open bays in a straight box (build it from boards?)" if np.isinf(fills) else f"may fill a hollow: faces {1000 * fills:.0f} mm from any face of the part (build it from boards?)")
    if extra > HOLLOW_OFF:
        why.append(f"adds material: faces {1000 * extra:.0f} mm from any face of the part (A33)")
    if filled:
        why.append("plan read filled: a closed band < 6 mm encloses its plan (L7)")
    if best["sig"] == ("MORPH",):
        why.append("MORPH winner: no native hypothesis explains the three views well enough")
    dec = {"part": k, "winner": _winner_for_lower(best),
           "runner_up": None if other is None else {"tool": other["tool"], "source": other["source"],
                                                     "geon": other["geon"], "score": other["score"]},
           "confidence": round(float(conf), 4), "action": action, "why": why,
           "margin": round(margin, 4), "visibility": round(vis, 4)}
    inf = {"thin": thin, "hollow": ctx["hollow"], "plan_filled": filled, "fill": round(fill, 3), "visibility_per_view": vis_per,
               "candidates": [{"source": c["source"], "tool": c["tool"], "members": list(c["sig"]),
                               "geon": c["geon"], "score": c["score"]} for c in scored],
           "choices": _choices(scored, shaped if filled_box <= SHAPED else None)}
    log(f"#{k:3d} {best['source']:5s} {best['tool']:7s} x{len(best['members']):<2d} conf {conf:.2f} {action:5s} "
        + " | ".join(f"{c['source']}/{c['tool']}x{len(c['members'])} {c['score']['total']:.2f}" for c in scored))
    return dec, inf


def _judge_job(args):
    """Worker process: one part, its log lines kept in order for the parent to print."""
    lines = []
    dec, inf = _judge_part(*args, log=lines.append)
    return dec, inf, lines


MAX_WORKERS = 12       # each one loads the geometry libraries (~1 s, ~150 MB)


def _workers(jobs, parts):
    limit = (os.cpu_count() or 2) - 2 if jobs is None else jobs
    return max(1, min(limit, parts, MAX_WORKERS if jobs is None else limit))


@contextmanager
def _pool(n):
    """Worker processes, or None for n <= 1. One thread each: the parts are the parallel work."""
    if n <= 1:
        yield None
        return
    keep = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    os.environ.update({v: "1" for v in keep})
    try:
        with ProcessPoolExecutor(n) as ex:
            yield ex
    finally:
        for v, old in keep.items():
            if old is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = old


def _run_jobs(todo, ex, progress=None):
    """(dec, info, log lines) per part, in part order. Biggest parts start first, so no worker ends on a long one.
    progress(dec, info) is called for every part as soon as it is read, in any order."""
    def tell(r):
        if progress:
            progress(r[0], r[1])
        return r
    if ex is None:
        return (tell(_judge_job(a)) for a in todo)
    fut = {a[0]: ex.submit(_judge_job, a) for a in sorted(todo, key=lambda a: -len(a[1].get("polygons", [])))}
    for f in as_completed(fut.values()) if progress else ():
        tell(f.result())
    return [fut[a[0]].result() for a in todo]


def judge(data: dict, views: dict | None = None, log=print, only=None, jobs=1, progress=None):
    """Stages 3-5. jobs: worker processes (None = automatic; the calling script needs a __main__ guard). Returns (decisions for lower(), info {per-part candidates summary, seconds})."""
    with _pool(_workers(jobs, len(bodies_of(data)))) as ex:
        return _judge(data, views, log, only, ex, progress)


def _judge(data, views, log, only, ex, progress=None):
    t0 = time.time()
    bodies = bodies_of(data)
    rules = classify(data, ex and ex.map)                     # sets meta.group_center on the bodies
    t_cls = time.time() - t0
    edata, eparts = expand(data, rules)                       # rules BOARDS -> (virtual body, Part) per board
    ebodies = bodies_of(edata)
    subs_of: dict[int, list] = {}
    for j in range(len(bodies), len(ebodies)):
        subs_of.setdefault(ebodies[j]["meta"]["src"], []).append((ebodies[j], eparts[j]))
    if callable(views):                                       # LOOK may still be rendering while the parts are read
        views = views()
    datums = None
    if views and views.get("datums_mm") is not None:
        datums = float(views["lo"][2]) + np.array(views["datums_mm"], float) / 1000.0
    decisions, info = [], {}
    todo, slim = [], None if views is None else {kk: views.get(kk) for kk in ("visible", "views", "res_m") if kk in views}
    for k, body in enumerate(bodies):
        p = rules[k]
        if only is not None and k not in only:
            continue
        if p.tool in ("SKIP", "OBJECT"):
            w = {"tool": p.tool, "params": {}, "geon": p.reason, "source": "rules", "part": p}
            decisions.append({"part": k, "winner": w, "runner_up": None, "confidence": 1.0,
                              "action": "skip" if p.tool == "SKIP" else "object",
                              "why": [f"rules: {p.tool} ({p.reason})", "not judged (out of scope for native tools)"]})
            if progress:
                progress(decisions[-1], {})
            continue
        todo.append((k, body, p, subs_of.get(k, []), datums, slim))
    for (k, *_), (dec, inf, lines) in zip(todo, _run_jobs(todo, ex, progress)):
        decisions.append(dec)
        info[k] = inf
        for ln in lines:
            log(ln)
    chosen = {d["part"]: d["winner"]["source"] for d in decisions}
    back = []                                                 # A14: a cut-out left out for a reading that lost is a part again
    for k, body in enumerate(bodies):
        m = re.match(r"cut-out in #(\d+) ", rules[k].reason) if rules[k].tool == "SKIP" else None
        if m and k in chosen and chosen.get(int(m[1])) != "rules":
            back.append((k, body, dc_replace(rules[k], tool="MORPH", reason="small part (no cut-out in what was chosen)"),
                         [], datums, slim))
    for (k, *_), (dec, inf, lines) in zip(back, _run_jobs(back, ex, progress)):
        decisions[next(i for i, d in enumerate(decisions) if d["part"] == k)], info[k] = dec, inf
        for ln in lines:
            log(ln)
    again = _leg_pieces(bodies, decisions) if only is None else {}
    redo = [(*t, True) for t in todo if t[0] in again]
    for (k, *_), (dec, inf, lines) in zip(redo, _run_jobs(redo, ex, progress)):
        if dec["winner"]["tool"] == "COLUMN":
            decisions[next(i for i, d in enumerate(decisions) if d["part"] == k)], info[k] = dec, inf
            log(f"  #{k} sits on the end of a leg: COLUMN, not a slab (A21)")
    decisions.sort(key=lambda d: d["part"])
    won = {d["part"]: d["winner"] for d in decisions}
    for k, (j, end) in again.items():
        if won[k]["tool"] == won[j]["tool"] == "COLUMN":
            _meet(won[j]["params"], won[k]["params"], end)
    from .section import edging
    edging(decisions, info, log)
    return decisions, {"parts": info, "seconds": {"classify": round(t_cls, 1), "total": round(time.time() - t0, 1)}}
