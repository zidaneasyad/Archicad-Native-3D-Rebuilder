"""Hollow parts -> boards (user's hand model, 2026-12-14).

A drawer, carcass, channel or tray is not one solid: it is walls along its outer face plus slabs between them.
Method: slice the part horizontally at every vertex level, merge equal slices into z-bands, then
  - a thin slice component (ring or open strip, t <= board_max) -> walls on the outer face
    (reference line Outside, thickness inward, outer loop counter-clockwise), square first, arcs in pass 2;
  - a solid slice under / over / between those walls -> a slab inside the walls (walls run full height);
  - holes in such a slab -> Opening tool (pass 2), not slab holes.
"""
from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

BOARD_MAX = 0.040        # m: a slice component this thin (2 * area / perimeter) is a board in plan
SIMILAR = 0.06           # consecutive slices differing by less than this share of area are one band (edge fillets)
FACET_MAX = 0.025        # m: render-mesh facets of a fillet are shorter than this
MAX_LEVELS = 80          # more vertex levels than this: curved in elevation, not a board assembly


def section(v, polys, z, zr=None) -> list[Polygon]:
    """Solid faces of the mesh cut at height z (even-odd over the polygonized cut lines). zr: (lowest, highest) z per
    polygon, for callers that cut the same mesh many times: only the faces that cross z are visited."""
    segs = []
    if zr is not None:
        polys = [polys[i] for i in np.flatnonzero((zr[0] < z) & (zr[1] >= z))]
    for p in polys:
        q = v[p["vertexIds"]]
        d = q[:, 2] - z
        pts = []
        for a in range(len(q)):
            b = (a + 1) % len(q)
            if (d[a] < 0) != (d[b] < 0):
                t = d[a] / (d[a] - d[b])
                pts.append(q[a, :2] + t * (q[b, :2] - q[a, :2]))
        if len(pts) == 2 and np.linalg.norm(pts[0] - pts[1]) > 1e-7:
            segs.append(LineString(pts))
    faces = list(polygonize(unary_union(segs))) if segs else []
    outers = [Polygon(f.exterior) for f in faces]
    solid = []
    for f in faces:
        rp = f.representative_point()
        depth = sum(1 for o, g in zip(outers, faces) if g is not f and o.contains(rp))
        if depth % 2 == 0:
            solid.append(f)
    return solid


def z_bands(v, polys):
    zs = np.unique(np.round(v[:, 2], 4))
    if len(zs) < 2 or len(zs) > MAX_LEVELS:
        return None
    bands = []
    zl = v[:, 2].tolist()
    fz = [[zl[i] for i in p["vertexIds"]] for p in polys]
    zr = np.array([min(f) for f in fz]), np.array([max(f) for f in fz])
    for a, b in zip(zs, zs[1:]):
        g = unary_union(section(v, polys, (a + b) / 2, zr))
        if g.is_empty:
            return None
        if bands and bands[-1][2].symmetric_difference(g).area < max(2e-6, SIMILAR * g.area):
            bands[-1][1] = float(b)
        else:
            bands.append([float(a), float(b), g])
    return bands


def comps(g) -> list[Polygon]:
    return [c for c in getattr(g, "geoms", [g]) if c.area > 1e-7]


def thickness(c: Polygon) -> float:
    return 2 * c.area / c.length


def find_circles(pts, tol=3e-4, max_turn=np.radians(35)):
    """Circles through runs of >= 3 short, evenly turning edges of a closed loop (render-mesh fillet facets)."""
    P = np.array(pts)
    m = len(P)
    if m < 5:
        return []
    e = np.roll(P, -1, axis=0) - P
    L = np.linalg.norm(e, axis=1)
    ang = np.arctan2(e[:, 1], e[:, 0])
    turn = (np.roll(ang, -1) - ang + np.pi) % (2 * np.pi) - np.pi        # turn at vertex i+1
    short = L < FACET_MAX
    smooth = (np.abs(turn) > 1e-3) & (np.abs(turn) < max_turn) & short & np.roll(short, -1)
    if smooth.all() or not smooth.any():
        start = 0
    else:
        start = int(np.argmin(smooth)) + 1
    out, run = [], []
    for s in range(m + 1):
        k = (start + s) % m
        if s < m and smooth[k] and (not run or np.sign(turn[k]) == np.sign(turn[run[-1]])):
            run.append(k)
            continue
        if len(run) >= 2:                                     # run of smooth vertices k -> points k..k+1
            idx = [run[0]] + [(r + 1) % m for r in run]
            Q = P[idx]
            A = np.c_[2 * Q, np.ones(len(Q))]
            sol, *_ = np.linalg.lstsq(A, (Q ** 2).sum(1), rcond=None)
            c = sol[:2]
            r = float(np.sqrt(sol[2] + c @ c))
            if np.all(np.abs(np.linalg.norm(Q - c, axis=1) - r) < tol):
                out.append((c, r))
        run = [k] if (s < m and smooth[k]) else []
    return out


# ------------------------------------------------------------------ part -> boards
def _circles(P, meta):
    cs = find_circles(P)
    for f in meta.get("fillets") or []:
        if f.get("ok") and abs(abs(f["axis"][2]) - 1) < 1e-3:
            cs.append((np.array(f["point"][:2], float), float(f["radius"])))
    return cs


def _drop_collinear(P, tol=1e-6):
    out = []
    m = len(P)
    for i in range(m):
        a, b, c = P[i - 1], P[i], P[(i + 1) % m]
        ac = c - a
        if abs(ac[0] * (b - a)[1] - ac[1] * (b - a)[0]) > tol * max(np.linalg.norm(ac), 1e-12):
            out.append(b)
    return out


def _loop(coords, origin, meta):
    from .classify import _arc_loop
    if meta.get("fit"):                                     # silhouette outlines: fit straight runs + arcs
        from .dense import fit_loop
        f = fit_loop([tuple(np.array(c) - origin) for c in coords])
        return f
    P = _drop_collinear([np.array(c, float) for c in list(coords)[:-1]])
    circ = [(c - origin, r) for c, r in _circles(P, meta)]
    return _arc_loop([tuple(p - origin) for p in P], circ)


def _wall_path(c: Polygon, origin, meta, away=None):
    """Reference line = the outer face, in counter-clockwise order (material on its left)."""
    from shapely.geometry.polygon import orient
    c = orient(c, 1.0)
    t = thickness(c)
    al = _loop(c.exterior.coords, origin, meta)
    if c.interiors:                                         # ring: the whole outer loop
        return {"points": al["points"], "arcs": al["arcs"], "closed": True}, t
    P = np.array(al["points"])
    m = len(P)
    arc_edges = {(a["begIndex"], a["endIndex"] % m) for a in al["arcs"]}
    caps = sorted((abs(np.linalg.norm(P[(k + 1) % m] - P[k]) - t), k) for k in range(m)
                  if (k, (k + 1) % m) not in arc_edges)
    pick = None
    for a_ in range(len(caps)):
        for b_ in range(a_ + 1, len(caps)):
            (e1, k1), (e2, k2) = caps[a_], caps[b_]
            if e1 < 0.3 * t + 1e-3 and e2 < 0.3 * t + 1e-3 and min((k1 - k2) % m, (k2 - k1) % m) >= 2:
                pick = (k1, k2)
                break
        if pick:
            break
    if pick:
        k1, k2 = pick
        A = [(k1 + 1 + j) % m for j in range((k2 - k1) % m)]
        B = [(k2 + 1 + j) % m for j in range((k1 - k2) % m)]
    else:                                                   # radial / rounded ends (silhouettes): split the
        D = np.linalg.norm(P[:, None] - P[None], axis=2)    # outline at its two farthest points
        k1, k2 = sorted(np.unravel_index(int(np.argmax(D)), D.shape))
        if k1 == k2:
            return None, t
        A = list(range(k1, k2 + 1))
        B = list(range(k2, m)) + list(range(0, k1 + 1))
    ln = lambda ch: sum(np.linalg.norm(P[ch[j + 1]] - P[ch[j]]) for j in range(len(ch) - 1))
    if (not pick or meta.get("fit")) and away is not None:  # arc-ended / silhouette strip: chain farther out
        from shapely.geometry import LineString as _LS
        far = lambda ch: np.linalg.norm(np.array(_LS(P[ch]).centroid.coords[0]) + origin - away)
        ch = max((A, B), key=far)
    elif abs(ln(A) - ln(B)) < 0.002 and away is not None:   # plain board: reference on the face away from the object
        mid = lambda ch: P[ch].mean(0) + origin
        ch = max((A, B), key=lambda ch: np.linalg.norm(mid(ch) - away))
    else:
        ch = max((A, B), key=ln)                            # C / U: the longer chain is the outer face
    if not pick:
        t = c.area / max(ln(ch), 1e-9)                      # strip thickness = area / reference length
    pos = {g: j for j, g in enumerate(ch)}
    arcs = [{"begIndex": pos[a["begIndex"]], "endIndex": pos[a["endIndex"] % m], "arcAngle": a["arcAngle"]}
            for a in al["arcs"] if a["begIndex"] in pos and a["endIndex"] % m in pos
            and pos[a["endIndex"] % m] == pos[a["begIndex"]] + 1]
    return {"points": [tuple(map(float, P[g])) for g in ch], "arcs": arcs, "closed": False}, t


def _trim_stubs(path, t):
    pts, arcs = list(path["points"]), [dict(a) for a in path["arcs"]]
    is_arc = lambda i: any(a["begIndex"] == i for a in arcs)
    while len(pts) > 2 and not is_arc(0) and np.linalg.norm(np.subtract(pts[1], pts[0])) < t:
        pts.pop(0)
        arcs = [dict(a, begIndex=a["begIndex"] - 1, endIndex=a["endIndex"] - 1) for a in arcs]
    while len(pts) > 2 and not is_arc(len(pts) - 2) and np.linalg.norm(np.subtract(pts[-1], pts[-2])) < t:
        pts.pop()
    return {**path, "points": pts, "arcs": arcs}


def _rect_like(loop_pts):
    q = np.array(loop_pts)
    mrr = Polygon(q).minimum_rotated_rectangle
    return Polygon(q).area / max(mrr.area, 1e-12) > 0.98, mrr


def _compact(c, size=0.12):
    """Small, roughly square plan piece (a leg cut): Column, not a board."""
    r = c.minimum_rotated_rectangle
    xs, ys = r.exterior.coords.xy
    e = sorted(np.hypot(np.diff(xs), np.diff(ys))[:2])
    return e[1] <= size and e[1] < 2.0 * max(e[0], 1e-9)


def decompose(v, polys, meta, bands=None, columns=False):
    """Sub-element specs for a hollow part, or None when it is not a board assembly.
    bands: precomputed (z0, z1, plan geometry) cuts (dense meshes); columns: compact cuts become Columns."""
    from .classify import _square_loop
    bands = bands or z_bands(v, polys)
    if not bands:
        return None
    small = lambda c: max(c.bounds[2] - c.bounds[0], c.bounds[3] - c.bounds[1]) <= 0.12
    items = [{"kind": "column" if columns and small(c) else ("wall" if thickness(c) <= BOARD_MAX else "slab"),
              "c": c, "z0": z0, "z1": z1} for z0, z1, g in bands for c in comps(g)
             if not columns or (thickness(c) >= 0.003 and c.area > 1e-4)]   # silhouette slivers are noise
    walls = []
    for w in (x for x in items if x["kind"] == "wall"):
        for m_ in walls:
            ov = m_["c"].intersection(w["c"]).area / max(m_["c"].area, w["c"].area)
            if abs(m_["z1"] - w["z0"]) < 1e-4 and ov > 0.7:      # same board continuing up (fillet zones)
                if w["c"].area > m_["c"].area:
                    m_["c"] = w["c"]
                m_["z1"] = w["z1"]
                break
        else:
            walls.append(dict(w))
    if columns and not walls:                               # dense part: slabs / legs without walls are fine
        pass
    elif not walls or sum(w["z1"] - w["z0"] < 0.03 for w in walls) > 1:
        return None                                         # fragments: curved in elevation, not boards
    slabs = [dict(x, cut=[]) for x in items if x["kind"] == "slab"]
    changed = True
    while changed:                                          # walls run full height over the slabs they enclose
        changed = False
        for s in slabs:
            for w in walls:
                touch = abs(w["z0"] - s["z1"]) < 1e-4 or abs(w["z1"] - s["z0"]) < 1e-4
                if touch and w["c"].convex_hull.intersection(s["c"]).area > 0.5 * s["c"].area:
                    w["z0"], w["z1"] = min(w["z0"], s["z0"]), max(w["z1"], s["z1"])
                    s["cut"].append(w["c"])
                    changed = True
    away = np.array(meta["group_center"][:2]) if meta.get("group_center") else None
    subs = []
    legs = []                                               # leg cuts stacked in z -> one Column each
    for c in sorted((x for x in items if x["kind"] == "column"), key=lambda x: x["z0"]):
        b = list(c["c"].bounds)
        h = c["z1"] - c["z0"]
        for L in legs:                                      # same leg: plan overlaps the leg's grown envelope
            if b[0] < L[6][2] + 0.03 and b[2] > L[6][0] - 0.03 and b[1] < L[6][3] + 0.03 and b[3] > L[6][1] - 0.03:
                L[2], L[5] = min(L[2], c["z0"]), max(L[5], c["z1"])
                L[6] = [min(L[6][0], b[0]), min(L[6][1], b[1]), max(L[6][2], b[2]), max(L[6][3], b[3])]
                if h > L[7] and _compact(c["c"]):                # footprint = the tallest plain section
                    L[0], L[1], L[3], L[4], L[7] = b[0], b[1], b[2], b[3], h
                break
        else:
            legs.append([b[0], b[1], c["z0"], b[2], b[3], c["z1"], list(b), h if _compact(c["c"]) else 0.0])
    for L in legs:
        subs.append({"tool": "COLUMN", "box": [L[:3], L[3:6]], "revise": [],
                     "why": f"leg {1000 * (L[3] - L[0]):.0f}x{1000 * (L[4] - L[1]):.0f}x{1000 * (L[5] - L[2]):.0f}"
                            " (splay / taper simplified)"})
    for w in walls:
        o = np.array(w["c"].centroid.coords[0])
        path, t = _wall_path(w["c"], o, meta, away)
        if path is None:
            return None                                     # T-junctions etc.: not a simple board ring/strip
        if meta.get("fit") and not path["closed"]:          # end stubs shorter than the board are fit noise
            path = _trim_stubs(path, t)
        subs.append({"tool": "WALL", "path": path, "origin": o.tolist(), "z0": w["z0"], "height": w["z1"] - w["z0"],
                     "thickness": t, "ref": "Outside", "revise": [{"op": "wall_arcs"}] if path["arcs"] else []})
    for s in slabs:
        g = s["c"]
        for c in s["cut"]:
            g = g.difference(c.buffer(1e-5))
        pieces = sorted(comps(g), key=lambda q: -q.area)
        if not pieces or pieces[0].area < 1e-5:
            continue
        from shapely.geometry.polygon import orient
        g = pieces[0]
        if meta.get("fit") and not g.interiors and g.area > 0.97 * g.convex_hull.area:
            g = g.convex_hull                               # macro: a nearly convex outline reads as its hull
        g = orient(g.simplify(1e-5), 1.0)                   # CCW: arcs positive, square loop valid
        o = np.array(g.centroid.coords[0])
        outer = _loop(g.exterior.coords, o, meta)
        holes = [_loop(h.coords, o, meta) for h in g.interiors]
        openings = []
        for h in holes:
            sq = [np.array(p) + o for p in _square_loop(h)]
            rect, mrr = _rect_like(sq)
            openings.append({"loop": [p.tolist() for p in sq], "rect": rect,
                             "round": len(h["arcs"]) > 0 and len(h["points"]) <= 4})
        sq = [tuple(np.array(p) + o) for p in _square_loop(outer)]
        if not Polygon(sq).is_valid:                        # close arcs: tangent corners cross -> use the chords
            sq = [tuple(np.array(p) + o) for p in outer["points"]]
        subs.append({"tool": "SLAB", "outline": sq,
                     "holes": [], "top": s["z1"], "thickness": s["z1"] - s["z0"],
                     "revise": ([{"op": "slab_arcs", "origin": o.tolist(), "loops": [outer]}] if outer["arcs"] else [])
                     + ([{"op": "openings", "openings": openings}] if openings else [])})
    return subs


def expand(data: dict, parts: list) -> tuple[dict, list]:
    """BOARDS parts become one virtual part per sub-element (same source body, same group); the parent is skipped."""
    from .classify import Part, bodies_of
    bodies = list(bodies_of(data))
    parts = list(parts)
    groups = [list(g) for g in (data.get("groups") or [list(range(len(parts)))])]
    for k in range(len(parts)):
        p = parts[k]
        if p.tool != "BOARDS":
            continue
        for j, s in enumerate(p.params["subs"]):
            nk = len(bodies)
            bodies.append({**bodies[k], "meta": {**bodies[k].get("meta", {}), "src": k, "sub": j}})
            prm = {kk: vv for kk, vv in s.items() if kk != "tool"}
            parts.append(Part(tool=s["tool"], reason=f"board of #{k}: {p.reason}", params=prm, index=nk,
                              dims=p.dims, center=p.center, axes=p.axes, volume=p.volume / len(p.params["subs"]),
                              round=False, surface=p.surface))
            for g in groups:
                if k in g:
                    g.append(nk)
        parts[k] = Part(tool="SKIP", reason=f"rebuilt as {len(p.params['subs'])} boards", params={},
                        index=k, dims=p.dims, center=p.center, axes=p.axes, volume=0.0, surface=p.surface)
    return {**data, "parts": bodies, "groups": groups}, parts


# ------------------------------------------------------------------ constant section along an edge -> profile wall
def _hcut_lines(v, polys, z):
    from shapely.ops import linemerge
    segs = []
    for p in polys:
        q = v[p["vertexIds"]]
        d = q[:, 2] - z
        pts = [q[a, :2] + d[a] / (d[a] - d[(a + 1) % len(q)]) * (q[(a + 1) % len(q), :2] - q[a, :2])
               for a in range(len(q)) if (d[a] < 0) != (d[(a + 1) % len(q)] < 0)]
        if len(pts) == 2 and np.linalg.norm(pts[0] - pts[1]) > 1e-7:
            segs.append(LineString(pts))
    g = linemerge(unary_union(segs)) if segs else None
    return [] if g is None else list(getattr(g, "geoms", [g]))


def _vcut(v, polys, m, d, nL, z0):
    """Section of the mesh in the vertical plane through m with normal d: rings in (s = along nL, z - z0)."""
    from shapely.ops import linemerge
    segs = []
    for p in polys:
        q = v[p["vertexIds"]]
        dd = (q[:, :2] - m) @ d
        pts = []
        for a in range(len(q)):
            b = (a + 1) % len(q)
            if (dd[a] < 0) != (dd[b] < 0):
                r = q[a] + dd[a] / (dd[a] - dd[b]) * (q[b] - q[a])
                pts.append(((r[:2] - m) @ nL, r[2] - z0))
        if len(pts) == 2 and np.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]) > 1e-7:
            segs.append(LineString(pts))
    g = linemerge(unary_union(segs)) if segs else None
    return [] if g is None else [ln for ln in getattr(g, "geoms", [g]) if ln.is_ring]


def sweep(v, polys, meta):
    """An open edge band (nosing, lip) whose vertical section is constant along a plan path -> one profile wall
    run on the outer face, the section as a Profile Manager profile (the user's method for stone edges)."""
    from .classify import _arc_loop
    lo, hi = v.min(0), v.max(0)
    H = float(hi[2] - lo[2])
    lines = sorted(_hcut_lines(v, polys, lo[2] + 0.1 * H), key=lambda ln: -ln.length)
    if len(lines) != 2 or lines[0].is_ring:
        return None
    A, B = np.array(lines[0].coords), np.array(lines[1].coords)
    if np.linalg.norm(A[-1] - B[-1]) < np.linalg.norm(A[-1] - B[0]):
        B = B[::-1]
    foot = Polygon(np.r_[A, B])
    if not foot.is_valid or thickness(foot) > BOARD_MAX:
        return None
    o = np.array(foot.centroid.coords[0])
    away = np.array(meta["group_center"][:2]) if meta.get("group_center") else None
    path, t = _wall_path(foot, o, meta, away)
    if path is None:
        return None
    P = np.array(path["points"]) + o
    arc_seg = {a["begIndex"] for a in path["arcs"]}
    segs = [(np.linalg.norm(P[i + 1] - P[i]), i) for i in range(len(P) - 1) if i not in arc_seg]
    if not segs:
        return None
    L, i = max(segs)
    d = (P[i + 1] - P[i]) / L
    nL = np.array([-d[1], d[0]])                               # inward: material is left of the CCW reference
    rings = _vcut(v, polys, (P[i] + P[i + 1]) / 2, d, nL, lo[2])
    if not rings:
        return None
    ring = min(rings, key=lambda r: abs(np.mean(np.array(r.coords)[:, 0])))
    from shapely.geometry.polygon import orient
    ring = orient(Polygon(ring), 1.0)
    pts = _drop_collinear([np.array(c) for c in list(ring.exterior.coords)[:-1]])
    prof = _arc_loop([tuple(p) for p in pts], find_circles(pts))
    sec = Polygon(prof["points"])
    if abs(sec.area - t * H) < 0.02 * t * H:                   # a plain rectangle: an ordinary wall does it
        prof = None
    return [{"tool": "WALL", "path": path, "origin": o.tolist(), "z0": float(lo[2]), "height": H,
             "thickness": t, "ref": "Outside", "profile": prof,
             "revise": [{"op": "wall_arcs"}] if path["arcs"] else []}]
