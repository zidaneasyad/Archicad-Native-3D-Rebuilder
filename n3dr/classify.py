"""Rule-based part classifier: one solid body -> one native Archicad tool (dry run, no writes).

Each body gets an oriented bounding box (PCA) plus a few shape tests, then a rule table maps it to
SLAB / WALL / COLUMN / BEAM / MORPH. MORPH is the always-valid fallback (exact faces), so geometry
coverage is 100 %; the metric that matters is the NATIVE share (non-Morph) by count and volume.
Thresholds live in RULES so they can be tuned per office / object family.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import numpy as np

RULES = {
    "panel_max": 0.060,      # m: thickest board still treated as a panel
    "panel_ratio": 3.0,      # second dim / thinnest dim for a panel
    "rod_ratio": 4.0,        # longest dim / second dim for a rod (beam/column)
    "tiny": 0.040,           # m: parts with all dims below this are hardware -> Morph
    "axis_tol": 0.985,       # |cos| for "vertical" / "horizontal"
    "round_min_sides": 8,    # n-gon caps at least this many sides -> round section
    "near_box_fill": 0.90,   # a part filling >= this share of its OBB is rebuilt as the box (radius edges, grooves)
    "object_faces": 2000,   # denser meshes are decor / FF&E -> library object (Object Creator), not rebuilt
}

Z = np.array([0.0, 0.0, 1.0])


@dataclass
class Part:
    index: int
    tool: str
    reason: str
    dims: list            # sorted OBB extents, m (thin -> long)
    center: list
    axes: list            # OBB axes matching dims (unit vectors)
    volume: float         # OBB volume, m3 (proxy)
    round: bool = False
    surface: str | None = None
    params: dict = field(default_factory=dict)


def _obb(v: np.ndarray):
    c = v.mean(axis=0)
    w, vec = np.linalg.eigh(np.cov((v - c).T) if len(v) > 1 else np.eye(3))   # 3x3: fast, 3 axes always
    axes = vec[:, ::-1].T.copy()                 # rows = principal axes, largest spread first
    # snap near-world axes so boxes aligned to the world stay exact
    for i, a in enumerate(axes):
        k = np.argmax(np.abs(a))
        if abs(a[k]) > 0.9999:
            axes[i] = np.eye(3)[k] * np.sign(a[k])
    proj = (v - c) @ axes.T
    lo, hi = proj.min(axis=0), proj.max(axis=0)
    dims = hi - lo
    center = c + ((lo + hi) / 2) @ axes
    order = np.argsort(dims)
    return dims[order], axes[order], center


def _is_vertical(a):
    return abs(a @ Z) >= RULES["axis_tol"]


def _is_horizontal(a):
    return abs(a @ Z) <= 1 - RULES["axis_tol"]


def _levels(x, tol=0.0005):
    xs = np.sort(x)
    return 1 + int(np.sum(np.diff(xs) > tol))


def classify_body(i: int, body: dict) -> Part:
    v = np.array([[p["x"], p["y"], p["z"]] for p in body["vertices"]], float)
    dims, axes, center = _obb(v)
    t, m, L = dims
    polys = body.get("polygons", [])
    meta = body.get("meta", {})
    max_sides = max((len(p["vertexIds"]) for p in polys), default=0)
    is_round = bool(meta.get("round")) or max_sides >= RULES["round_min_sides"]
    surf = polys[0].get("surfaceId", {}).get("guid") if polys else meta.get("layer")
    proj = (v - center) @ axes.T
    is_box = all(_levels(proj[:, k]) == 2 for k in range(3))
    closed = _is_closed(polys)
    fill = _mesh_volume(v, polys) / max(float(np.prod(dims)), 1e-12) if closed else 0.0
    simplified = ""
    if not is_box and closed and RULES["near_box_fill"] <= fill <= 1.02 and not is_round:
        is_box, simplified = True, f" [simplified to box: fills {fill:.0%} of it; edge radius / groove dropped]"
    z_prism = _levels(v[:, 2]) == 2 and not meta.get("curved")
    base = dict(index=i, dims=dims.round(4).tolist(), center=center.round(4).tolist(),
                axes=axes.round(4).tolist(), volume=float(np.prod(dims)), round=is_round, surface=surf)

    def part(tool, reason, **params):
        if tool not in ("MORPH", "OBJECT"):
            reason += simplified
            params["simplified"] = bool(simplified)
        return Part(tool=tool, reason=reason, params=params, **base)

    heavy = meta.get("mesh_faces", 0) > RULES["object_faces"] or len(polys) > RULES["object_faces"]
    if heavy:
        return part("OBJECT", "dense mesh (decor / FF&E): keep as library object via Object Creator")
    if L < RULES["tiny"]:
        return part("MORPH", "hardware-size part (all dims < tiny)")
    pr = _prism_route(i, v, polys, meta, base)
    if pr is not None and (pr.tool in ("SHELL", "BEAM") or pr.round):
        return pr
    from .boards import decompose                       # hollow part -> walls on its outer face + slabs between
    solid_board = closed and fill >= RULES["near_box_fill"] and t <= RULES["panel_max"]
    subs = None if solid_board else decompose(v, polys, meta)   # slicing is for hollow parts only
    if subs and any(s_["tool"] == "WALL" for s_ in subs):
        kinds = ", ".join(f"{sum(s_['tool'] == t_ for s_ in subs)} {t_.lower()}" for t_ in ("WALL", "SLAB"))
        return Part(tool="BOARDS", reason=f"board assembly from horizontal sections: {kinds} (walls Outside, "
                    "slabs between)", params={"subs": subs}, **base)
    if pr is not None:
        return pr
    if not is_round and not is_box:
        if z_prism:
            loops = _top_loops(v, polys)
            if loops:
                return part("SLAB", "Z-prism with shaped outline", thickness=float(np.ptp(v[:, 2])),
                            top=float(v[:, 2].max()), outline=loops[0], holes=loops[1:])
        if not closed:
            return part("MORPH", "open surface (not a solid)")
        if t <= RULES["panel_max"] and _levels(proj[:, 0]) == 2:
            return part("MORPH", "board with shaped outline in its own plane (M5: Wall/Slab + cut)")
        return part("MORPH", "not a box or Z-prism (notches, chamfers, curves)")
    if is_round:
        long_axis = L / max(m, 1e-9) >= 1.5                     # rod-like: axis = longest dim
        ax = axes[2] if long_axis else axes[0]                   # else disc-like: axis = thinnest dim
        d = float(m) if long_axis else float(L)
        if not long_axis and _is_vertical(ax) and d > 0:
            return part("MORPH", "round disc (M5: round slab via arc outline)")
        if _is_vertical(ax):
            return part("COLUMN", "round prism, vertical axis", section="circle", diameter=d)
        if _is_horizontal(ax):
            return part("BEAM", "round prism, horizontal axis", section="circle", diameter=d)
        return part("MORPH", "round prism, tilted axis")

    # thin board
    if t <= RULES["panel_max"] and m >= RULES["panel_ratio"] * t:
        n = axes[0]                                   # board normal
        if _is_vertical(n):
            return part("SLAB", "horizontal board", thickness=float(t), top=float(center[2] + t / 2))
        if _is_horizontal(n):
            ref = axes[2] if _is_horizontal(axes[2]) else axes[1]   # wall reference-line direction
            h = float(np.ptp(v[:, 2]))
            return part("WALL", "vertical board", thickness=float(t), height=h,
                        length=float(L if ref is axes[2] else m), direction=ref.round(4).tolist())
        return part("MORPH", "tilted board (slabs cannot tilt; roof plane is an option)")

    # rod
    if L >= RULES["rod_ratio"] * m:
        if _is_vertical(axes[2]):
            return part("COLUMN", "vertical rod", section="rect", width=float(m), depth=float(t))
        if _is_horizontal(axes[2]):
            return part("BEAM", "horizontal rod", section="rect", width=float(m), height=float(t))
        return part("MORPH", "tilted rod")

    # chunky block that is a vertical extrusion of its footprint -> slab with that outline
    vert_faces_ok = all(_face_is_horizontal_or_vertical(v, p["vertexIds"]) for p in polys)
    if vert_faces_ok:
        return part("SLAB", "Z-extruded block (plinth / solid)", thickness=float(np.ptp(v[:, 2])),
                    top=float(v[:, 2].max()))
    return part("MORPH", "free-form block")


# ------------------------------------------------------------------ build simple, then revise (prisms with fillets)
def _world_snap(a):
    k = int(np.argmax(np.abs(a)))
    return np.eye(3)[k] * np.sign(a[k]) if abs(a[k]) > 0.999 else a / np.linalg.norm(a)


def _prism_route(i, v, polys, meta, base):
    """A Brep whose every curved face is a fillet on ONE axis n is a prism along n: section loops + arcs.

    Pass 1 (build simple): the tool is created square (each arc replaced by its sharp corner).
    Pass 2 (revise): the arcs go back on (slab outline arcs, a Profile Manager section, or arc walls).
    """
    fil = meta.get("fillets")
    if not fil or not all(f["ok"] for f in fil) or not _is_closed(polys):
        return None
    if len(fil) == 1 and fil[0]["sweep"] >= 359:              # one full cylinder + caps: a round rod / tube
        a = _world_snap(np.array(fil[0]["axis"], float))
        d = 2 * fil[0]["radius"]
        world = {**base, "round": True}
        if abs(a[2]) > 0.999:
            return Part(tool="COLUMN", reason="round rod, vertical axis", params={"section": "circle", "diameter": d},
                        **world)
        if abs(a[2]) < 1e-3:
            return Part(tool="BEAM", reason="round rod / tube, horizontal axis",
                        params={"section": "circle", "diameter": d, "axis": a.tolist()}, **world)
        return None
    n = _world_snap(np.array(fil[0]["axis"], float))
    if any(abs(np.dot(n, f["axis"])) < 0.999 for f in fil):
        return None                                          # fillets on several axes: M5
    t = v @ n
    for p in polys:                                          # straight prism along n: caps _|_ n, sides // n
        q = v[p["vertexIds"]]
        nf = np.cross(q, np.roll(q, -1, axis=0)).sum(0)       # Newell normal: robust on sliver triangles
        nn = np.linalg.norm(nf)
        if nn > 1e-9 and 0.02 < abs(nf @ n) / nn < 0.98 and not _on_fillet(q, fil):
            return None                                       # (staggered render-mesh facets of a fillet are fine)
    vertical = abs(n[2]) > 0.999
    if not vertical and abs(n[2]) > 1e-3:
        return None
    u = np.array([1.0, 0.0, 0.0]) if vertical else np.array([-n[1], n[0], 0.0])
    w = np.cross(n, u) if vertical else np.array([0.0, 0.0, 1.0])
    lo, hi = v.min(0), v.max(0)
    c3 = (lo + hi) / 2
    loops = _top_loops(v, polys, n, u, w)
    if not loops:
        return None
    oc = np.array([c3 @ u, c3 @ w])
    circles = [(np.array([np.dot(f["point"], u), np.dot(f["point"], w)]), f["radius"]) for f in fil]
    arc_loops = [_arc_loop([tuple(np.array(p) - oc) for p in lp], [(cc - oc, r) for cc, r in circles])
                 for lp in loops]
    square = [_square_loop(al) for al in arc_loops]
    ext = float(np.ptp(t))
    du, dw = float(np.ptp(v @ u)), float(np.ptp(v @ w))
    n_arcs = sum(len(al["arcs"]) for al in arc_loops)
    world = {**base, "center": c3.round(4).tolist()}
    dims = sorted([(ext, n), (du, u), (dw, w)], key=lambda x: x[0])
    world.update(dims=[round(d, 4) for d, _ in dims], axes=[a.round(4).tolist() for _, a in dims])

    def mk(tool, reason, **params):
        params["revise"] = params.get("revise", [])
        return Part(tool=tool, reason=reason + f" [build square, revise {n_arcs} arcs]", params=params, **world)

    rel = lambda al: {"points": [list(map(float, p)) for p in al["points"]], "arcs": al["arcs"]}
    loops_rel = [rel(a) for a in arc_loops]
    band = _band(arc_loops)
    nmin = float(t.min())
    # Priority (user rule 2026-12-14): a native tool that carries arcs itself (Slab outline, Wall arc segments,
    # Shell profile / clipping contour) first; a new Profile (Profile Manager) only as last resort; Morph never here.
    if vertical:
        plan_min = min(du, dw)
        if ext <= RULES["panel_max"] or (ext <= 0.5 * plan_min and not band):   # horizontal board / low plinth
            return mk("SLAB", "Z-prism board, rounded plan corners", thickness=ext, top=float(hi[2]),
                      outline=[tuple(np.array(p) + oc) for p in square[0]],
                      holes=[[tuple(np.array(p) + oc) for p in s] for s in square[1:]],
                      revise=[{"op": "slab_arcs", "origin": oc.tolist(), "loops": loops_rel}])
        if band:                                                          # walls, then arc walls at the corners
            return mk("WALL", f"thin plan band ({'ring' if band['closed'] else 'open'}): square walls, "
                      "then arc walls at the corners", path=band, origin=oc.tolist(), z0=float(lo[2]),
                      height=ext, thickness=band["thickness"], revise=[{"op": "wall_arcs"}])
        if len(arc_loops) != 1:
            return None
        return mk("COLUMN", "vertical prism, solid rounded plan section: square column, then Profile "
                  "(last resort)", section="rect", width=du, depth=dw,
                  revise=[{"op": "profile", "elem": "column", "loops": loops_rel}])
    frame = {"origin_uw": oc.tolist(), "u": u.tolist(), "n": n.tolist(), "nmin": nmin, "ext": ext}
    if band:                                                              # frame in elevation -> extruded shell
        return mk("SHELL", "thin band in a vertical plane: extruded Shell along one face (square profile, "
                  "then arcs)", kind="band", frame=frame, side=band["side"], side_b=band["side_b"], side_square=band["side_square"],
                  closed=band["closed"], thickness=band["thickness"], revise=[{"op": "shell_profile"}])
    if ext <= RULES["panel_max"] and len(arc_loops) == 1:                 # flat vertical board, rounded corners
        return mk("SHELL", "vertical board, rounded corners in its plane: flat Shell, then clipping contour",
                  kind="board", frame=frame, width=du, height=dw, thickness=ext,
                  revise=[{"op": "shell_contour", "loops": loops_rel}])
    if len(arc_loops) != 1:
        return None                                        # hollow section, not a thin band: Morph (last resort)
    return mk("BEAM", "horizontal prism, solid rounded section: square beam, then Profile (last resort)",
              section="rect", axis=n.tolist(), width=du, height=dw,
              revise=[{"op": "profile", "elem": "beam", "loops": loops_rel}])


def _on_fillet(q, fil, tol=3e-4):
    """All points lie on one measured fillet cylinder."""
    for f in fil:
        a, c, r = np.array(f["axis"]), np.array(f["point"]), f["radius"]
        d = q - c
        dist = np.linalg.norm(d - np.outer(d @ a, a), axis=1)
        if np.all(np.abs(dist - r) < max(tol, 0.03 * r)):
            return True
    return False


def _arc_loop(pts, circles, tol=3e-4):
    """Collapse runs of loop vertices lying on a fillet circle into one arc edge.

    Returns {"points": [...], "arcs": [{"begIndex", "endIndex", "arcAngle"}]} with arcAngle signed as Archicad wants
    it (positive = arc on the right of beg->end): the CCW angle swept around the centre from beg to end.
    """
    P = [np.array(p, float) for p in pts]
    n = len(P)
    on = [-1] * n
    for k, p in enumerate(P):
        for ci, (cc, r) in enumerate(circles):
            if abs(np.linalg.norm(p - cc) - r) < max(tol, 0.03 * r):
                on[k] = ci
                break
    # rotate so the loop does not start inside a run
    start = next((k for k in range(n) if on[k] == -1 or on[k - 1] != on[k]), 0)
    P, on = P[start:] + P[:start], on[start:] + on[:start]
    out, arcs, k = [], [], 0
    while k < n:
        ci = on[k]
        j = k
        while ci != -1 and j + 1 < n and on[j + 1] == ci:
            j += 1
        if ci != -1 and j - k >= 2:                         # a real run: >= 3 points on the circle
            cc = circles[ci][0]
            ang = 0.0
            for q in range(k, j):
                a, b = P[q] - cc, P[q + 1] - cc
                ang += np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)
            out.append(P[k])
            arcs.append({"begIndex": len(out) - 1, "endIndex": len(out), "arcAngle": float(ang)})
            out.append(P[j])
            k = j + 1
        else:
            out.append(P[k])
            k += 1
    m = len(out)
    for a in arcs:
        a["endIndex"] %= m
    return {"points": [tuple(map(float, p)) for p in out], "arcs": arcs}


def _dedupe(pts, closed=True, tol=1e-4):
    out = []
    for q in pts:
        if not out or np.linalg.norm(np.array(q) - np.array(out[-1])) > tol:
            out.append(q)
    if closed and len(out) > 1 and np.linalg.norm(np.array(out[0]) - np.array(out[-1])) <= tol:
        out.pop()
    return out


def _square_loop(al):
    return _dedupe(_square_loop_raw(al))


def _square_loop_raw(al):
    """Pass-1 outline: each arc replaced by the sharp corner(s) its tangent edges meet at (semicircle -> 2)."""
    P = [np.array(p) for p in al["points"]]
    m = len(P)
    arc_at = {a["begIndex"]: a for a in al["arcs"]}
    out, k = [], 0
    skip = set()
    for k in range(m):
        if k in skip:
            continue
        a = arc_at.get(k)
        if a is None:
            out.append(tuple(P[k]))
            continue
        e = a["endIndex"]
        p0, p1 = P[k], P[e]
        din = p0 - P[k - 1]
        dout = P[(e + 1) % m] - p1
        din /= max(np.linalg.norm(din), 1e-12)
        dout /= max(np.linalg.norm(dout), 1e-12)
        r = np.linalg.norm(p1 - p0) / (2 * np.sin(min(abs(a["arcAngle"]), np.pi) / 2) or 1)
        A, B = p0 + din * r, p1 - dout * r
        out.append(tuple(A))
        if np.linalg.norm(A - B) > 1e-6:
            out.append(tuple(B))
        skip.add(e)
        if e == 0:
            out.pop(0) if out and np.allclose(out[0], P[0]) else None
    return out


def _band(arc_loops):
    """A thin band of constant thickness: a ring (outer + one hole) or an open strip (one loop with two short caps).

    Returns the centreline {points, arcs, closed}, thickness, and one face ('side') with its square version, or None.
    Offset curves keep their arc angles, so the centreline arc i -> i+1 takes the side's arc angle.
    """
    def ccw(P):
        return _area(P) > 0

    if len(arc_loops) == 2:
        A, B = [np.array(al["points"]) for al in arc_loops]
        if len(A) != len(B):
            return None
        if ccw(A) != ccw(B):
            B = B[::-1]
        k0 = int(np.argmin(np.linalg.norm(B - A[0], axis=1)))
        B = np.roll(B, -k0, axis=0)
        arcsA = arc_loops[0]["arcs"]
        ends = sorted({a["begIndex"] for a in arcsA} | {a["endIndex"] for a in arcsA})
        d = np.linalg.norm(A - B, axis=1)
        t = float(np.median(d[ends])) if ends else float(np.median(d) / np.sqrt(2))
        if not (0 < t <= RULES["panel_max"]) or (ends and np.ptp(d[ends]) > 1e-3):
            return None
        C = (A + B) / 2
        return {"closed": True, "thickness": t,
                "points": C.tolist(), "arcs": [dict(a) for a in arcsA],
                "side": {"points": A.tolist(), "arcs": [dict(a) for a in arcsA]},
                "side_b": {"points": B.tolist(), "arcs": [dict(a) for a in arcsA]},
                "side_square": [list(p) for p in _square_loop(arc_loops[0])]}
    if len(arc_loops) != 1:
        return None
    al = arc_loops[0]
    P = np.array(al["points"])
    m = len(P)
    arc_edges = {(a["begIndex"], a["endIndex"] % m) for a in al["arcs"]}
    straight = [(np.linalg.norm(P[(k + 1) % m] - P[k]), k) for k in range(m) if (k, (k + 1) % m) not in arc_edges]
    if len(straight) < 2:
        return None
    straight.sort()
    (l1, c1), (l2, c2) = straight[:2]
    if abs(l1 - l2) > 1e-3 or l1 > RULES["panel_max"] or min(abs(c1 - c2), m - abs(c1 - c2)) < 2:
        return None
    t = float((l1 + l2) / 2)
    # chain A runs from the end of cap 1 to the start of cap 2; chain B back from the end of cap 2
    ia = [(c1 + 1 + j) % m for j in range((c2 - c1) % m)]
    ib = [(c2 + 1 + j) % m for j in range((c1 - c2) % m)]
    if len(ia) != len(ib):
        return None
    A, B = P[ia], P[ib][::-1]
    dd = np.linalg.norm(A - B, axis=1)                  # t at tangent points / caps, t*sqrt2 at square corners
    if not np.all(np.minimum(abs(dd - t), abs(dd - t * np.sqrt(2))) < 1e-3):
        return None
    pos = {g: j for j, g in enumerate(ia)}
    arcs = [{"begIndex": pos[a["begIndex"]], "endIndex": pos[a["endIndex"] % m], "arcAngle": a["arcAngle"]}
            for a in al["arcs"] if a["begIndex"] in pos and a["endIndex"] % m in pos]
    side = {"points": A.tolist(), "arcs": arcs}
    return {"closed": False, "thickness": t, "points": ((A + B) / 2).tolist(), "arcs": arcs,
            "side": side, "side_b": {"points": B.tolist(), "arcs": [dict(a, arcAngle=a["arcAngle"]) for a in arcs]}, "side_square": [list(p) for p in _square_path(side)]}


def _square_path(path, closed=False):
    """Square version of an (open) path: each arc replaced by the corner its tangent lines meet at."""
    if closed:
        return _square_loop(path)
    P = [np.array(p) for p in path["points"]]
    arc_at = {a["begIndex"]: a for a in path["arcs"]}
    out, k = [], 0
    while k < len(P):
        a = arc_at.get(k)
        if a is None or k == 0 or a["endIndex"] >= len(P) - 1:
            out.append(tuple(P[k]))
            k += 1
            continue
        e = a["endIndex"]
        din = P[k] - P[k - 1]
        dout = P[e + 1] - P[e]
        din /= np.linalg.norm(din)
        dout /= np.linalg.norm(dout)
        r = np.linalg.norm(P[e] - P[k]) / (2 * np.sin(min(abs(a["arcAngle"]), np.pi) / 2))
        A, B = P[k] + din * r, P[e] - dout * r
        out.append(tuple(A))
        if np.linalg.norm(A - B) > 1e-6:
            out.append(tuple(B))
        k = e + 1
    return _dedupe(out, closed=False)


def _top_loops(v, polys, n=Z, u=np.array([1.0, 0, 0]), w=np.array([0, 1.0, 0])):
    """Boundary loops (in the (u, w) basis, metres) of the faces on the far cap along n; largest first."""
    tn = v @ n
    ztop = tn.max()
    v2 = np.c_[v @ u, v @ w]
    edges: dict[tuple, int] = {}
    for p in polys:
        ids = p["vertexIds"]
        if np.all(np.abs(tn[ids] - ztop) < 5e-4):
            for a, b in zip(ids, ids[1:] + ids[:1]):
                k = (min(a, b), max(a, b))
                edges[k] = edges.get(k, 0) + 1
    nxt: dict[int, list[int]] = {}
    for (a, b), n in edges.items():
        if n == 1:
            nxt.setdefault(a, []).append(b)
            nxt.setdefault(b, []).append(a)
    loops, seen = [], set()
    for start in nxt:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            cand = [n for n in nxt[cur] if n != prev]
            if not cand or cand[0] == start:
                break
            prev, cur = cur, cand[0]
            if cur in seen:
                break
            seen.add(cur)
            loop.append(cur)
        if len(loop) >= 3:
            loops.append(_simplify([(float(v2[k, 0]), float(v2[k, 1])) for k in loop]))
    loops = [l for l in loops if len(l) >= 3]
    loops.sort(key=lambda l: -abs(_area(l)))
    return loops


def _is_closed(polys) -> bool:
    """Every edge shared by exactly two faces (watertight)."""
    a = np.array([i for p in polys for i in p["vertexIds"]], np.int64)
    if not len(a):
        return False
    b = np.array([i for p in polys for i in p["vertexIds"][1:] + p["vertexIds"][:1]], np.int64)
    _, n = np.unique(np.minimum(a, b) * (max(a.max(), b.max()) + 1) + np.maximum(a, b), return_counts=True)
    return bool((n == 2).all())


def _mesh_volume(v, polys) -> float:
    """Enclosed volume (divergence theorem, fan-triangulated faces). abs(): face winding may be either way."""
    F = [(p["vertexIds"][0], b, c) for p in polys for b, c in zip(p["vertexIds"][1:-1], p["vertexIds"][2:])]
    if not F:
        return 0.0
    F = np.array(F)
    return abs(float(np.einsum("ij,ij->i", v[F[:, 0]], np.cross(v[F[:, 1]], v[F[:, 2]])).sum())) / 6.0


def _area(pts):
    a = np.array(pts)
    return 0.5 * float(np.dot(a[:, 0], np.roll(a[:, 1], -1)) - np.dot(a[:, 1], np.roll(a[:, 0], -1)))


def _simplify(pts, tol=1e-5):
    """Drop collinear points (render meshes split straight edges)."""
    out = []
    n = len(pts)
    for k in range(n):
        p0, p1, p2 = np.array(pts[k - 1]), np.array(pts[k]), np.array(pts[(k + 1) % n])
        a, b = p1 - p0, p2 - p1
        if abs(a[0] * b[1] - a[1] * b[0]) > tol * max(np.linalg.norm(p2 - p0), 1e-9):
            out.append(pts[k])
    return out


def _face_is_horizontal_or_vertical(v, ids):
    if len(ids) < 3:
        return True
    p = v[ids]
    n = np.cross(p[1] - p[0], p[2] - p[0])
    nn = np.linalg.norm(n)
    if nn < 1e-12:
        return True
    c = abs((n / nn) @ Z)
    return c > RULES["axis_tol"] or c < 1 - RULES["axis_tol"]


def bodies_of(data: dict) -> list[dict]:
    """Common parts list from any route: Rhino fixture ('parts') or Archicad dump ('geometries3D')."""
    if "parts" in data:
        return data["parts"]
    for g, e in zip(data["geometries3D"], data.get("details", [])):        # what Archicad says about the element
        pid = ((e.get("details") or {}).get("profileId") or {}).get("guid")
        for b in g.get("bodies", []):
            b.setdefault("source", {"type": e.get("type"), "id": e.get("id"),
                                    **({"profile": {"guid": pid, **data["profiles"][pid]}} if pid in data.get("profiles", {}) else {})})
    return [b for g in data["geometries3D"] for b in g.get("bodies", [])]


def _dense_read(v, polys, gc):
    """G0: read the silhouette of a dense mesh and fit the simple shape; else plate + residual. (subs, source)."""
    from .boards import decompose
    from .dense import plate, silhouette_bands
    try:
        subs = decompose(v, polys, {"group_center": gc, "fit": True}, bands=silhouette_bands(v, polys), columns=True)
        for s_ in subs or []:
            s_.setdefault("why", {"WALL": "board (silhouette)", "SLAB": "board (silhouette)"}.get(s_["tool"], ""))
        if subs and not any(s_["tool"] in ("WALL", "SLAB") for s_ in subs):
            subs = None                                      # legs alone (bottles, vases): not a board assembly
    except Exception:
        subs = None
    return (subs, "silhouette") if subs else (plate(v, polys, np.array(gc)), "plate + residual")


PLAIN_FILL = 0.95                                             # a dense mesh filling this share of its outline x length is simple


def _plain_dense(v, polys):
    """A30: a closed fine mesh that is one outline pushed straight along an axis is a simple shape, not decor."""
    from .dense import plan_silhouette
    if not _is_closed(polys):
        return False
    vol = _mesh_volume(v, polys)
    if vol >= 0.85 * float(np.prod(_obb(v)[0])):
        return True                                          # (a small section is too coarse for the outline below)
    F = v[np.array([(q[0], a, b) for q in (p["vertexIds"] for p in polys) for a, b in zip(q[1:], q[2:])])]
    for ax in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        g = plan_silhouette(F[:, :, ax])
        if g is not None and not g.is_empty and vol >= PLAIN_FILL * g.area * float(np.ptp(v[:, ax[2]])):
            return True
    return False


def _covered(k, box, solid):
    """A30: thickness of the thickest board on top of a big block that also stands on a board, else None."""
    lo, hi = box[k]
    if (hi - lo).min() < 0.25:
        return None
    area = float(np.prod((hi - lo)[:2]))
    up, down = [], []
    for j, (a, b) in enumerate(box):
        t = float(b[2] - a[2])
        if j == k or not 0.002 < t <= RULES["panel_max"] or \
                float(np.prod(np.maximum(np.minimum(b, hi) - np.maximum(a, lo), 0)[:2])) < 0.9 * area:
            continue
        if -0.010 <= a[2] - hi[2] <= RULES["panel_max"]:      # on it, or on the board that is on it
            up.append((float(a[2] - hi[2]), t))
        if abs(b[2] - lo[2]) <= 0.010:
            down.append(t)
    if not (up and down) or min(g for g, _ in up) > 0.010 or not solid(k):
        return None
    return round(max(t for _, t in up), 4)


def classify(data: dict, pmap=None) -> list[Part]:
    """pmap: map(fn, *lists) used for the per-part work (default: the built-in map; judge() passes its worker pool)."""
    pmap = pmap or map
    bodies = bodies_of(data)
    for g in data.get("groups") or []:                  # reference faces sit away from the object's centre
        V = np.vstack([[[q["x"], q["y"], q["z"]] for q in bodies[k]["vertices"]] for k in g])
        for k in g:
            bodies[k].setdefault("meta", {})["group_center"] = ((V.min(0) + V.max(0)) / 2).tolist()
    parts = list(pmap(classify_body, range(len(bodies)), bodies))
    from .carcass import carcass, stepped_top               # skin models: boards of an assumed thickness
    V = [np.array([[q["x"], q["y"], q["z"]] for q in b["vertices"]]) for b in bodies]
    for k, p in enumerate(parts):
        if p.tool != "MORPH" or not p.reason.startswith("open surface"):
            continue
        group = next((g for g in data.get("groups") or [] if k in g), range(len(bodies)))
        others = [(V[o].min(0), V[o].max(0)) for o in group if o != k and parts[o].tool not in ("MORPH", "OBJECT")]
        polys = bodies[k].get("polygons", [])
        subs = stepped_top(V[k], polys) or carcass(V[k], polys, others)
        if subs:
            what = ", ".join(sorted({s_["why"].split(" (")[0] for s_ in subs}))
            parts[k] = Part(tool="BOARDS", reason=f"skin model -> {len(subs)} boards of assumed thickness: {what}",
                            params={"subs": subs, "assumed": True},
                            **{f: getattr(p, f) for f in ("index", "dims", "center", "axes", "volume", "round", "surface")})
    from .dense import hardware, no_volume, scene_parts       # dense meshes: A7, A9-A15, G0
    allv = np.vstack(V) if V else np.zeros((1, 3))
    keep = ("index", "dims", "center", "axes", "volume", "round", "surface")
    box = [(V[i].min(0), V[i].max(0)) for i in range(len(V))]
    cuts = []
    # ---- simplify (A16-A18): fragments out, a panel is one board, a box behind fronts is a carcass
    from .carcass import box_carcass
    bb = [(V[i].min(0), V[i].max(0)) for i in range(len(V))]
    ext = [h - l for l, h in bb]
    soft = lambda p: p.tool in ("MORPH", "OBJECT") or (p.tool == "BOARDS" and ("skin model" in p.reason))
    panel = lambda i: ext[i].min() <= 0.04 and np.sort(ext[i])[1] >= 0.25
    from .dense import hardware as _hw
    for i, p in enumerate(parts):
        b = bodies[i]
        if p.tool == "BOARDS" and "board assembly" in p.reason and _hw(V[i]):   # A7: hardware is not a board
            parts[i] = Part(tool="MORPH", reason="hardware-size part by shape (A7)", params={},
                            **{f: getattr(p, f) for f in keep})
        elif p.tool in ("MORPH", "OBJECT") and len(b.get("polygons", [])) <= 4:   # double-sided quads say "closed"
            parts[i] = Part(tool="SKIP", reason="surface fragment: single face, groove / slat line (A16)", params={},
                            **{f: getattr(p, f) for f in keep if f != "volume"}, volume=0.0)
        elif soft(p) and panel(i):
            ax = int(np.argmin(ext[i]))
            from .dense import _board
            gc = np.array(b.get("meta", {}).get("group_center") or ((allv.min(0) + allv.max(0)) / 2).tolist())
            sub = _board(bb[i][0].copy(), bb[i][1].copy(), gc, f"panel {1000 * ext[i][ax]:.0f} mm (A17: one board, "
                         "grooves / slats dropped)")
            parts[i] = Part(tool="BOARDS", reason=f"panel -> one board (A17)", params={"subs": [sub]},
                            **{f: getattr(p, f) for f in keep})
    for i, p in enumerate(parts):
        wide_door = p.tool == "BOARDS" and "skin model" in p.reason and any(
            "door" in s_["why"] and float(s_["why"].split("door in ")[1].split(" mm")[0]) > 1000 for s_ in p.params["subs"]
            if "door in" in s_["why"])
        if not ((p.tool in ("MORPH", "OBJECT") or wide_door) and ext[i].min() >= 0.25):
            continue
        lo, hi = bb[i]
        best = None                                          # front = side with most panel area against it
        for k_ in (0, 1):
            for s_ in (-1, 1):
                f = hi[k_] if s_ > 0 else lo[k_]
                area, dep = 0.0, 0.0
                for q in range(len(V)):
                    if q == i or not panel(q) or int(np.argmin(ext[q])) != k_:
                        continue
                    ql, qh = bb[q]
                    if abs((ql[k_] if s_ > 0 else qh[k_]) - f) < 0.04 and qh[1 - k_] > lo[1 - k_] and ql[1 - k_] < hi[1 - k_] \
                            and qh[2] > lo[2] and ql[2] < hi[2]:
                        area += ext[q][1 - k_] * ext[q][2]
                        dep = max(dep, (f - ql[k_]) if s_ > 0 else (qh[k_] - f))   # how deep the front sits inside
                if best is None or area > best[0]:
                    best = (area, k_, s_, dep)
        if best and best[0] > 0.25 * ext[i][1 - best[1]] * ext[i][2]:
            parts[i] = Part(tool="BOARDS", reason="box behind front panels -> carcass boards 18 mm (A18)",
                            params={"subs": box_carcass(lo, hi, best[1], best[2], max(0.0, best[3])),
                                    "assumed": True},
                            **{f: getattr(p, f) for f in keep})
    for k in scene_parts(V):                                 # A15: ground plane / backdrop
        p = parts[k]
        parts[k] = Part(tool="SKIP", reason="scene prop: ground plane, not object (A15)", params={},
                        **{f: getattr(p, f) for f in keep if f != "volume"}, volume=0.0)
    read = []
    for k, p in enumerate(parts):
        if p.tool == "SKIP":
            continue
        dense = p.tool == "OBJECT" and p.reason.startswith("dense mesh")
        tiny = p.tool == "MORPH" and p.reason.startswith("hardware-size part (all dims")
        if not (dense or tiny or (p.tool == "MORPH" and p.reason.startswith("open surface"))):
            continue
        b = bodies[k]
        polys = b.get("polygons", [])
        why = no_volume(V[k], polys, bool(b.get("meta", {}).get("closed")))
        if why:
            parts[k] = Part(tool="SKIP", reason=why, params={}, **{f: getattr(p, f) for f in keep if f != "volume"},
                            volume=0.0)
            continue
        if tiny:
            continue
        if hardware(V[k]):                                   # A14: a small part inside another part = a cut
            lo, hi = box[k]
            host = [h for h in range(len(V)) if h != k and np.all(lo >= box[h][0] - 0.002)
                    and np.all(hi <= box[h][1] + 0.002) and np.prod(box[h][1] - box[h][0]) > 10 * np.prod(hi - lo)]
            if host:
                cuts.append((k, min(host, key=lambda h: np.prod(box[h][1] - box[h][0]))))
            continue
        gc = b.get("meta", {}).get("group_center") or ((allv.min(0) + allv.max(0)) / 2).tolist()
        read.append((k, V[k], polys, gc))
    for (k, *_), (subs, src) in zip(read, pmap(_dense_read, *zip(*[r[1:] for r in read])) if read else []):
        p = parts[k]
        if subs:
            what = ", ".join(sorted({s_["why"].split(" (")[0].split(" 1")[0].split(" 4")[0] for s_ in subs}))
            parts[k] = Part(tool="BOARDS", reason=f"dense mesh -> {src}, {len(subs)} elements: {what}",
                            params={"subs": subs}, **{f: getattr(p, f) for f in keep})
    # A19: a handle (cluster of hardware-size parts) is one bar: the longest part's box; standoffs dropped
    from .dense import _board as _bd
    def _small(i):                                           # hardware, or a grip / collar up to 50 mm on it
        e = np.sort(box[i][1] - box[i][0])
        return _hw(V[i]) or (e[1] < 0.05 and e[2] < 0.25)
    hw = [i for i, p in enumerate(parts) if p.tool in ("MORPH", "OBJECT") and _small(i)]
    seen = set()
    for i in hw:
        if i in seen:
            continue
        cl, todo = [], [i]
        while todo:
            q = todo.pop()
            if q in seen:
                continue
            seen.add(q)
            cl.append(q)
            todo += [r for r in hw if r not in seen and np.all(box[r][0] <= box[q][1] + 0.002)
                     and np.all(box[q][0] <= box[r][1] + 0.002)]
        long_ = {q: float((box[q][1] - box[q][0]).max()) for q in cl}
        bar = max(cl, key=long_.get)
        if len(cl) > 1 and (long_[bar] < 2 * np.sort(box[bar][1] - box[bar][0])[1]
                            or any(long_[q] > 0.6 * long_[bar] for q in cl if q != bar)):
            for q in cl:                                     # no bar with standoffs: a castor, a tap, the reeds of a leg.
                if parts[q].tool == "OBJECT":                # Each piece is a part of its own, however fine its mesh is
                    parts[q] = Part(tool="MORPH", reason="small part, fine mesh", params={},
                                    **{f: getattr(parts[q], f) for f in keep})
            continue
        env = np.vstack([box[q][0] for q in cl] + [box[q][1] for q in cl])
        gc = np.array(bodies[bar].get("meta", {}).get("group_center") or ((allv.min(0) + allv.max(0)) / 2).tolist())
        sub = _bd(box[bar][0].copy(), box[bar][1].copy(), gc, "handle bar (A19: one bar, standoffs / ends dropped)")
        for q in cl:
            p = parts[q]
            if q == bar:
                parts[q] = Part(tool="BOARDS", reason=f"handle -> one bar (A19), {len(cl)} parts, envelope "
                                f"{np.round(1000 * (env.max(0) - env.min(0))).astype(int).tolist()} mm",
                                params={"subs": [sub]}, **{f: getattr(p, f) for f in keep})
            else:
                parts[q] = Part(tool="SKIP", reason=f"handle part, in bar #{bar} (A19)", params={},
                                **{f: getattr(p, f) for f in keep if f != "volume"}, volume=0.0)
    fine = [i for i, p in enumerate(parts) if p.tool == "OBJECT" and p.reason.startswith("dense mesh")]
    for i, ok in zip(fine, pmap(_plain_dense, [V[i] for i in fine], [bodies[i].get("polygons", []) for i in fine]) if fine else []):
        if ok:                                               # A30: the judge reads it like any other part
            parts[i] = Part(tool="MORPH", reason="simple shape, fine mesh (A30)", params={}, **{f: getattr(parts[i], f) for f in keep})

    def solid(i):
        q = bodies[i].get("polygons", [])
        return parts[i].tool not in ("OBJECT", "SKIP") and _plain_dense(V[i], q)
    for i in range(len(V)):
        t = _covered(i, box, solid)
        if t:
            bodies[i].setdefault("meta", {})["covers"] = t
    for k, h in cuts:                                        # A14: host board gets an Opening
        lo, hi = box[k]
        c = (lo + hi) / 2
        hp = parts[h]
        tgt = None
        for s_ in hp.params.get("subs", []) if hp.tool == "BOARDS" else []:
            if s_["tool"] != "WALL" or not (s_["z0"] - 1e-3 <= c[2] <= s_["z0"] + s_["height"] + 1e-3):
                continue
            o = np.array(s_["origin"])
            P_ = np.array(s_["path"]["points"]) + o
            dmin = min(np.linalg.norm(np.cross(np.r_[P_[i + 1] - P_[i], 0], np.r_[P_[i] - c[:2], 0]))[()] /
                       max(np.linalg.norm(P_[i + 1] - P_[i]), 1e-9) for i in range(len(P_) - 1))
            if dmin < s_["thickness"] + 0.01:
                tgt = s_
                break
        if tgt is None:
            continue
        e = hi - lo
        w = float(np.sort(e[:2])[-1])
        top = tgt["z0"] + tgt["height"]
        if abs(hi[2] - top) < 0.004:                         # notch from the top edge: circle segment
            dep = float(e[2])
            r = (w * w / 4 + dep * dep) / (2 * dep)
            op = {"point": [float(c[0]), float(c[1]), float(top - dep + r)], "shape": "Circular", "width": 2 * r,
                  "height": 2 * r, "why": f"finger pull {1000 * w:.0f}x{1000 * dep:.0f} -> circle R{1000 * r:.0f}"}
        else:
            op = {"point": c.tolist(), "shape": "Rectangular", "width": w, "height": float(e[2]),
                  "why": f"cut-out {1000 * w:.0f}x{1000 * e[2]:.0f}"}
        tgt.setdefault("revise", []).append({"op": "wall_openings", "openings": [op]})
        parts[k] = Part(tool="SKIP", reason=f"cut-out in #{h} -> Opening (A14): {op['why']}", params={},
                        **{f: getattr(p, f) for f in keep if f != "volume"}, volume=0.0)
    return parts


def summary(parts: list[Part]) -> dict:
    n = len(parts)
    vol = sum(p.volume for p in parts) or 1.0
    parts = [p for p in parts if p.tool not in ("OBJECT", "SKIP")]          # library objects are out of scope
    n = len(parts)
    vol = sum(p.volume for p in parts) or 1.0
    native = [p for p in parts if p.tool != "MORPH"]
    by_tool: dict[str, int] = {}
    for p in parts:
        by_tool[p.tool] = by_tool.get(p.tool, 0) + 1
    return {"bodies": n, "by_tool": by_tool,
            "native_count_pct": round(100 * len(native) / max(n, 1), 1),
            "native_volume_pct": round(100 * sum(p.volume for p in native) / vol, 1)}


def to_json(parts: list[Part]) -> list[dict]:
    return [asdict(p) for p in parts]
