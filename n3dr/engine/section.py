"""Shaped sections (docs/RULES.md A24): a board whose cross-section is a shape and not a rectangle, carried along a line in
plan: an edging, a nosing, a cornice, a skirting. In Archicad that is a Wall with a Profile, and every piece of the edging uses
the same Profile attribute.

A section is a closed loop {"points", "arcs"} in metres, counter-clockwise: x = distance from the reference line into the
material (the left of the path), y = height above the foot of the board. It sits in a WALL reading as params["profile"].
"""
from __future__ import annotations

import numpy as np
from shapely.affinity import translate
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import polygonize, unary_union

from ..boards import find_circles
from .cad import _arc_centre, _circle_fit
from .judge import BAND_MAX, BUILD, _dense, _prism, _reverse

GEON = "shaped section along a line -> WALL with a profile"
FULL = 0.97                 # a section that fills this much of its box is a rectangle: a basic Wall
SHAPED = 0.92               # ... and below this the shape is what the piece is about: never a basic Wall or a Slab
SAME = 0.95                 # overlap (IoU) of two sections that are one profile
NODES = 40                  # corners a person would still draw: more is a ribbed or louvred surface on a plain board
CONSTANT = 0.97             # overlap of the cuts along one piece: less is not one section
ARC_OFF = 0.00015           # m: corners this close to one circle are one arc
ARC_TURN = np.radians(50)   # facets that turn more are corners
LINE_OFF = 0.0002           # m: scan noise on a straight side
FACE = 0.002                # m: the outer face is taller than the other one by more than this
REACH = 1.5                 # x thickness: two ends this close meet at their corner
MANY = 20000                # faces: a heavier part is no edging
Z = np.array([0.0, 0.0, 1.0])


def _left(d):
    return np.array([-d[1], d[0]])


def polygon(sec):
    return Polygon(_dense(sec["points"], sec["arcs"], step=0.0005)).buffer(0)


def _iou(a, b):
    return a.intersection(b).area / max(a.union(b).area, 1e-15)


def same(a, b):
    """Two sections are one profile."""
    a, b = polygon(a), polygon(b)
    return max(abs(x - y) for x, y in zip(a.bounds, b.bounds)) <= 0.001 and _iou(a, b) >= SAME


# ------------------------------------------------------------------ the line in plan (absolute points, material on its left)
def _plan(V, polys):
    """Exact plan outline of the part, or None when it is not one piece."""
    F = [Polygon(V[p["vertexIds"]][:, :2]) for p in polys if len(p["vertexIds"]) > 2]
    g = unary_union([f if f.is_valid else f.buffer(0) for f in F if f.area > 1e-10]).buffer(2e-5, join_style=2).buffer(-2e-5, join_style=2).simplify(2e-5)
    return g if g.geom_type == "Polygon" else None


def _straight(S):
    R = np.array(orient(S.minimum_rotated_rectangle, 1.0).exterior.coords)[:-1]
    if len(R) != 4:
        return None
    L = np.linalg.norm(np.roll(R, -1, 0) - R, axis=1)
    i = int(np.argmax(L))
    if S.area < 0.85 * L.max() * L.min() or L.min() > BAND_MAX or L.max() < 2.5 * L.min():
        return None
    return R[[i, (i + 1) % 4]], [], False, float(L.min())


def _bow(S):
    """A piece of a ring: two arcs round one centre, the outer one carries the reference line. Only the four end corners lie on
    the real circles: between them a mesh runs inside the curve, and Archicad's own runs outside it."""
    P = np.array(S.exterior.coords)[:-1]
    cs = sorted(find_circles(P), key=lambda q: -q[1])
    for i, (c, r) in enumerate(cs):
        for c2, r2 in cs[i + 1:]:
            if np.linalg.norm(c - c2) > 0.001 or not 0.002 <= r - r2 <= BAND_MAX:
                continue
            rad, ang = np.linalg.norm(P - c, axis=1), np.arctan2(*(P - c).T[::-1])
            if rad.min() < r2 - 0.001 or rad.max() > r + 0.001:
                continue
            ends = []
            for on in (np.flatnonzero(rad > (r + r2) / 2), np.flatnonzero(rad <= (r + r2) / 2)):
                on = on[np.argsort(ang[on])]
                gap = np.diff(np.r_[ang[on], ang[on[0]] + 2 * np.pi])
                j = int(np.argmax(gap))                      # the ring is open where no corner is
                if len(on) < 4 or gap[j] < np.radians(20):
                    break
                ends.append((P[on[(j + 1) % len(on)]], P[on[j]]))
            if len(ends) < 2:
                continue
            (A, B), (a, b) = ends
            u, v = a - A, b - B
            den = u[0] * v[1] - u[1] * v[0]
            if abs(den) > 0.05 * np.linalg.norm(u) * np.linalg.norm(v):
                x = A + u * ((B - A)[0] * v[1] - (B - A)[1] * v[0]) / den      # square ends point at the centre
                c = x if np.linalg.norm(x - c) < 0.001 else c
            a0, a1 = (np.arctan2(*(q - c)[::-1]) for q in (A, B))
            r, sweep = float(np.linalg.norm(A - c)), float((a1 - a0) % (2 * np.pi))
            return c + r * np.array([[np.cos(t), np.sin(t)] for t in (a0, a0 + sweep)]), \
                [{"begIndex": 0, "endIndex": 1, "arcAngle": sweep}], False, float(np.linalg.norm(u))
    return None


def _edges(C, arcs, closed):
    """[(i, j, arc angle or 0)] along the path."""
    on = {a["begIndex"]: a["arcAngle"] for a in arcs}
    m = len(C)
    return [(i, (i + 1) % m, on.get(i, 0.0)) for i in range(m if closed else m - 1)]


def _way(a, b, ang, end=False):
    """Direction of an edge at its start (or its end)."""
    d = (b - a) / np.linalg.norm(b - a)
    t = (ang if end else -ang) / 2
    return np.array([d[0] * np.cos(t) - d[1] * np.sin(t), d[0] * np.sin(t) + d[1] * np.cos(t)])


def _parallel(C, arcs, closed, s):
    """The path moved to its left by s, or None when an arc would vanish."""
    E, m = _edges(C, arcs, closed), len(C)
    for i, j, ang in E:
        if ang > 0 and _arc_centre(C[i], C[j], ang)[1] <= s + 1e-4 or ang < 0 and _arc_centre(C[i], C[j], ang)[1] <= 1e-4 - s:
            return None
    out = []
    for k in range(m):
        u = next((_way(C[i], C[j], a, True) for i, j, a in E if j == k), None)
        v = next((_way(C[i], C[j], a) for i, j, a in E if i == k), None)
        u, v = v if u is None else u, u if v is None else v
        n = _left(u) + _left(v)
        n /= max(np.linalg.norm(n), 1e-9)
        out.append(C[k] + n * s / max(n @ _left(u), 0.2))
    return np.array(out)


def _true(C, arcs, closed, shift):
    """Straight pieces moved onto the real outer face, corners and round corners set out again from them."""
    E = _edges(C, arcs, closed)
    flat = [e for e in E if not e[2]]
    if max((abs(shift.get(i, 0.0)) for i, *_ in flat), default=0.0) < 5e-5:
        return C
    line = {i: (C[i] + _left(_way(C[i], C[j], 0)) * shift.get(i, 0.0), _way(C[i], C[j], 0)) for i, j, _ in flat}
    out, m = C.copy(), len(C)

    def cross(a, b):
        (p, d), (q, e) = a, b
        den = d[0] * e[1] - d[1] * e[0]
        return None if abs(den) < 0.05 else p + d * ((q - p)[0] * e[1] - (q - p)[1] * e[0]) / den
    before = {j: (i, a) for i, j, a in E}
    after = {i: (j, a) for i, j, a in E}
    for k in range(m):
        b, a = before.get(k), after.get(k)
        if b and a and not b[1] and not a[1]:                # a sharp corner
            x = cross(line[b[0]], line[k])
            if x is not None:
                out[k] = x
        elif b and a and not b[1] and a[1] and a[0] in line:  # a round corner starts here
            r, (p, d), nxt = _arc_centre(C[k], C[a[0]], a[1])[1], line[b[0]], line[a[0]]
            x = cross(line[b[0]], nxt)
            if x is not None:
                out[k], out[a[0]] = x - d * r * np.tan(abs(a[1]) / 2), x + nxt[1] * r * np.tan(abs(a[1]) / 2)
        elif (b is None or a is None) and (k in line or b and b[0] in line):
            p, d = line[k] if k in line else line[b[0]]
            out[k] = p + d * ((C[k] - p) @ d)
    return out


# ------------------------------------------------------------------ the cut across it
def _cut(V, polys, at, d, w, z0):
    """The solid cut by the upright plane through `at`, square to d: a polygon in (left of the line, height), or None."""
    n, segs = _left(d), []
    D, X = (V[:, :2] - at) @ d, (V[:, :2] - at) @ n
    for p in polys:
        q = p["vertexIds"]
        side = [D[i] < 0 for i in q]
        if all(side) or not any(side):
            continue
        hit = []
        for a, b, sa, sb in zip(q, q[1:] + q[:1], side, side[1:] + side[:1]):
            if sa != sb:
                f = D[a] / (D[a] - D[b])
                hit.append((round(X[a] + f * (X[b] - X[a]), 6), round(V[a, 2] + f * (V[b, 2] - V[a, 2]) - z0, 6)))
        hit.sort()
        segs += [LineString(s) for s in zip(hit[::2], hit[1::2]) if s[0] != s[1] and -0.01 < min(s[0][0], s[1][0])
                 and max(s[0][0], s[1][0]) < w + 0.01]
    faces = list(polygonize(unary_union(segs))) if segs else []
    if not faces or any(sum(Polygon(r).area for r in f.interiors) > 0.02 * f.area for f in faces):
        return None                                          # open, or hollow: a tube is no shaped board
    g = unary_union(faces)
    return max(getattr(g, "geoms", [g]), key=lambda x: x.area)


def _stations(C, arcs, closed, V, w):
    """[(edge, point on the line, direction)]: up to five cuts per piece, two of them just inside its ends (a framed door has
    one section in the middle and another one there). On an arc where the mesh touches the real curve: right
    beside a corner when the corners are on it, in the middle of a facet when they lie outside (Archicad's own curves)."""
    out = []
    for i, j, ang in _edges(C, arcs, closed):
        if not ang:
            L, d = np.linalg.norm(C[j] - C[i]), _way(C[i], C[j], 0)
            e = max(1.6 * w, 0.04 * L) / L                   # (clear of a mitre)
            out += [(i, C[i] + d * L * f, d) for f in ((0.5, 0.25, 0.75, e, 1 - e) if L > 4 * w else (0.5,))]
            continue
        c, r = _arc_centre(C[i], C[j], ang)
        Q, a0, s = V[:, :2] - c, np.arctan2(*(C[i] - c)[::-1]), np.sign(ang)
        rad = np.linalg.norm(Q, axis=1)
        near = np.abs(rad - r) < 0.02 * r
        rel = (s * (np.arctan2(Q[near, 1], Q[near, 0]) - a0)) % (2 * np.pi) / abs(ang)
        rel, rad = rel[(rel > 0.02) & (rel < 0.98)], rad[near][(rel > 0.02) & (rel < 0.98)]
        if len(rel) > 2 and np.median(rad) > r + 3e-5:
            rel = np.sort(rel)
            rel = ((rel[1:] + rel[:-1]) / 2)[np.diff(rel) > 0.01]
        for f in (0.5, 0.25, 0.75):
            f = float(rel[np.argmin(np.abs(rel - f))]) if len(rel) else f
            t = a0 + ang * f + 3e-4
            out.append((i, c + r * np.array([np.cos(t), np.sin(t)]), s * np.array([-np.sin(t), np.cos(t)])))
    return out


def trace(g) -> dict | None:
    """The cut as a person would draw it: straight sides and true arcs. None for a full circle."""
    P = np.array(orient(g.simplify(5e-5), 1.0).exterior.coords)[:-1]
    n = len(P)
    if n < 3:
        return None
    e = np.roll(P, -1, 0) - P
    L = np.linalg.norm(e, axis=1)
    turn = np.array([np.arctan2(e[k - 1][0] * e[k][1] - e[k - 1][1] * e[k][0], e[k - 1] @ e[k]) for k in range(n)])
    runs = []
    for i in range(n):                                       # the longest run on one circle from every corner
        for m in range(3, n):
            ids = [(i + q) % n for q in range(m + 1)]
            T = turn[ids[1:-1]]
            if np.abs(T).max() > ARC_TURN or (np.sign(T) != np.sign(T[0])).any():
                break
            c, r, _ = _circle_fit(P[ids])
            if np.abs(np.linalg.norm(P[ids] - c, axis=1) - r).max() > ARC_OFF:
                break
            a, b = P[ids[0]] - c, P[ids[-1]] - c
            sweep = float((T[0] and np.sign(T[0])) * ((np.sign(T[0]) * np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)) % (2 * np.pi)))
            even = m >= 6 or L[ids[:-1]].max() <= 1.35 * L[ids[:-1]].min()      # three facets prove an arc when they are equal
            if even and abs(sweep) >= np.radians(12 if m >= 4 else 40):
                runs.append((abs(sweep), m, i, sweep))
    free, arcs = set(range(n)), []
    for size, m, i, sweep in sorted(runs, reverse=True):
        inner = {(i + q) % n for q in range(1, m)}
        if size > np.radians(330):
            return None
        if inner <= free and i in free and (i + m) % n in free:
            free -= inner
            arcs.append((i, (i + m) % n, sweep))
    keep, ends = sorted(free), {a for a, *_ in arcs} | {b for _, b, _ in arcs}
    beg = {a for a, *_ in arcs}
    while len(keep) > 3:                                     # corners that are only noise on a straight side
        off = [(abs((P[b] - P[a])[0] * (P[c] - P[a])[1] - (P[b] - P[a])[1] * (P[c] - P[a])[0]) / max(np.linalg.norm(P[c] - P[a]), 1e-9), b)
               for a, b, c in zip(keep[-1:] + keep[:-1], keep, keep[1:] + keep[:1]) if b not in ends and a not in beg]
        if not off or min(off)[0] > LINE_OFF:
            break
        keep.remove(min(off)[1])
    at = {k: q for q, k in enumerate(keep)}
    return {"points": P[keep].tolist(), "arcs": sorted(({"begIndex": at[a], "endIndex": at[b], "arcAngle": s, "fit": True} for a, b, s in arcs),
                                                       key=lambda a: a["begIndex"])}


def _moved(sec, dx, dy=0.0):
    return {**sec, "points": [[float(x + dx), float(y + dy)] for x, y in sec["points"]]}


def _face(sec, x0):
    """Height of the upright side at x0: the face a reference line would lie on."""
    P, on, n = sec["points"], {a["begIndex"] for a in sec["arcs"]}, len(sec["points"])
    return sum(abs(P[(i + 1) % n][1] - P[i][1]) for i in range(n) if i not in on
               and abs(P[i][0] - x0) < 3e-4 and abs(P[(i + 1) % n][0] - x0) < 3e-4)


def _native(raw) -> list[tuple]:
    """[(section, polygon)] of a profile as Archicad reports it, and its mirror image: x >= 0, y >= 0, counter-clockwise."""
    s = (raw or {}).get("skins") or []
    if len(s) != 1 or len(s[0].get("outlineSubPolyEnds", [])) != 2:              # more skins: read the body instead
        return []
    P = np.array([(p["x"], p["y"]) for p in s[0]["outlineCoords"]], float)[1:-1]  # (point 0 stands ahead of the closed outline)
    arcs = [{"begIndex": a["begIndex"] - 1, "endIndex": a["endIndex"] - 1, "arcAngle": a["arcAngle"]} for a in s[0].get("outlineArcs", [])]
    out = []
    for m in (1, -1):
        pa = {"points": P * [m, 1], "arcs": [{**a, "endIndex": a["endIndex"] % len(P), "arcAngle": m * a["arcAngle"]} for a in arcs]}
        D = _dense(pa["points"], pa["arcs"], step=0.0005)
        if (D[:, 0] * np.roll(D[:, 1], -1) - D[:, 1] * np.roll(D[:, 0], -1)).sum() < 0:
            pa = _reverse(pa)
        sec = {"points": np.round(np.array(pa["points"]) - D.min(0), 6).tolist(), "arcs": [{**a, "fit": True} for a in pa["arcs"]],
               "name": raw.get("name"), "guid": raw["guid"]}
        out.append((sec, polygon(sec)))
    return out


def _whole(cut, native):
    """(section, polygon, dx, dy) of the element's own profile laid over a cut through its body: Archicad shows a joint, such as
    a top that runs into the edging, as a notch in the body. None when the cut is not this profile with something taken off."""
    hits = [(cut.difference(translate(g, x, y)).area, abs(x) + abs(y), i, x, y) for i, (_, g) in enumerate(native)
            for x in (0.0, cut.bounds[2] - g.bounds[2]) for y in (0.0, cut.bounds[3] - g.bounds[3])]
    lost, _, i, x, y = min(hits, default=(1.0, 0, 0, 0, 0))
    return (*native[i], x, y) if lost < 0.01 * cut.area and cut.area > 0.5 * native[i][1].area else None


def read(V, polys, guesses=(), gc=None, raw=None) -> tuple[dict, float] | None:
    """(WALL params with a profile, share of its box the section fills) when the part is one shaped section along a line in
    plan, else None. guesses: [WALL params] with a path from the plan outline, for lines with more than one piece.
    raw: the profile of the Archicad element the body comes from; it is the section when the body agrees with it."""
    if len(polys) > MANY:
        return None
    z0, H = float(V[:, 2].min()), float(np.ptp(V[:, 2]))
    S = _plan(V, polys)
    lines = [f(S) for f in (_straight, _bow)] if S is not None else []
    for q in guesses:
        if q.get("ref") == "Outside" and len(q["path"]["points"]) > 1:
            lines.append((np.array(q["path"]["points"], float)[:, :2] + np.array(q["origin"], float)[:2],
                          [dict(a) for a in q["path"]["arcs"]], bool(q["path"].get("closed")), float(q["thickness"])))
    for C, arcs, closed, w in filter(None, lines):
        cuts = []
        for i, at, d in _stations(C, arcs, closed, V, w):
            g = _cut(V, polys, at, d, w, z0)
            if g is None:
                break
            cuts.append((i, g.bounds[0], translate(g, -g.bounds[0], 0)))
        else:
            main = max(cuts, key=lambda c: np.linalg.norm(C[(c[0] + 1) % len(C)] - C[c[0]]))[2]
            if any(_iou(main, g) < CONSTANT for *_, g in cuts):
                continue
            t, h = main.bounds[2], main.bounds[3]
            fill = main.area / (t * h)
            sec = trace(main) if fill < FULL and t <= BAND_MAX and abs(h - H) < 0.002 else None
            if sec is None or len(sec["points"]) > NODES:
                continue
            own = _whole(main, _native(raw)) if raw else None
            dx = dz = 0.0
            if own:
                sec, (_, _, t, H), dx, dz = own[0], own[1].bounds, own[2], own[3]
                fill = own[1].area / (t * H)
            shift = {i: dx + float(np.median([x for j, x, _ in cuts if j == i])) for i, *_ in cuts}
            C = _true(C, arcs, closed, shift)
            tall = _face(sec, t) - _face(sec, 0.0)           # the outer face is the taller one; equal: away from the middle
            mid = C[:2].mean(0)
            away = gc is not None and not closed and (np.asarray(gc, float)[:2] - mid) @ _left(_way(C[0], C[1], 0)) < -1e-6
            B = _parallel(C, arcs, closed, t) if tall > FACE or abs(tall) <= FACE and away else None
            if B is not None:
                m = len(C) - 1
                C, arcs = B[::-1], [{"begIndex": m - a["endIndex"], "endIndex": m - a["begIndex"], "arcAngle": -a["arcAngle"]}
                                    for a in arcs if not closed][::-1]
                sec = {**sec, **_reverse({"points": [[t - x, y] for x, y in sec["points"]],
                                          "arcs": [{**a, "arcAngle": -a["arcAngle"]} for a in sec["arcs"]]})}
            o = C.mean(0)
            return {"path": {"points": (C - o).tolist(), "arcs": arcs, "closed": closed}, "origin": o.tolist(), "z0": z0 + dz,
                    "height": float(H), "thickness": float(t), "ref": "Outside", "revise": [{"op": "wall_arcs"}] if arcs else [],
                    "profile": sec}, float(fill)
    return None


# ------------------------------------------------------------------ the solid it makes
def prisms(q) -> list[dict]:
    """The section carried along the path. An arc is cut in short straight pieces, long enough to leave no gap outside."""
    C = np.array(q["path"]["points"], float)[:, :2] + np.array(q["origin"], float)[:2]
    sec, z0, out = _dense(q["profile"]["points"], q["profile"]["arcs"]), float(q["z0"]), []
    for i, j, ang in _edges(C, q["path"].get("arcs", []), bool(q["path"].get("closed"))):
        P = [C[i], C[j]]
        if ang:
            c, _ = _arc_centre(C[i], C[j], ang)
            T = np.linspace(0, ang, max(2, int(np.ceil(abs(ang) / np.radians(8)))) + 1)
            P = [c + np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ (C[i] - c) for t in T]
        more = abs(np.tan(ang / (len(P) - 1) / 2)) * max(sec[:, 0].max() if ang < 0 else -sec[:, 0].min(), 0.0)
        for s, (a, b) in enumerate(zip(P, P[1:])):
            L = float(np.linalg.norm(b - a))
            d = (b - a) / L
            out.append(_prism(np.r_[a, z0], np.r_[_left(d), 0.0], Z, np.r_[d, 0.0], -more if s else 0.0,
                              L + (more if s < len(P) - 2 else 0.0), sec))
    return out


def as_path(q, part, V, gc=None) -> dict:
    """A plain straight Wall as a path on its outer face (Writer.wall places it the same way), so it can take a profile."""
    if "path" in q:
        return q
    d = np.array(q["direction"], float)[:2]
    d /= np.linalg.norm(d)
    c, t = np.array(part.center, float)[:2], float(q["thickness"])
    L = float(np.ptp((V[:, :2] - c) @ d))
    if gc is None or (c - np.asarray(gc, float)[:2]) @ _left(d) >= 0:      # material on the left of beg -> end
        d = -d
    f = c - _left(d) * t / 2
    return {**q, "path": {"points": [(-d * L / 2).tolist(), (d * L / 2).tolist()], "arcs": [], "closed": False}, "origin": f.tolist(),
            "z0": float(V[:, 2].min()), "height": float(np.ptp(V[:, 2])), "ref": "Outside"}


# ------------------------------------------------------------------ one edging, one tool, one profile (A24)
def _ends(q):
    """((start, direction there), (end, direction there), straight at both ends) of an open path."""
    C = np.array(q["path"]["points"], float)[:, :2] + np.array(q["origin"], float)[:2]
    E = _edges(C, q["path"]["arcs"], False)
    (i, j, a), (m, n, b) = E[0], E[-1]
    return (C[i], _way(C[i], C[j], a)), (C[n], _way(C[m], C[n], b, True)), (not a, not b)


def _set_end(q, last, p):
    o = np.array(q["origin"], float)[:2]
    q["path"]["points"][-1 if last else 0] = (np.asarray(p) - o).tolist()


def _take(d, w, ch, mates, what):
    """The Wall reading w becomes the decision d, sure of its tool because its neighbours say so."""
    sc = w["score"]
    conf = sc["fit"] * (0.8 + 0.2 * d["visibility"]) * (0.7 + 0.3 * sc["arc_ok"])
    d["confidence"] = round(float(conf), 4)
    d["action"] = "build" if sc["arc_ok"] == 1 and conf >= BUILD else "flag"
    d["why"].append(f"one edging with part {', '.join(map(str, mates))}: {what} (A24)")
    d["winner"] = {a: v for a, v in w.items() if a != "sig"}
    ch.remove(w)
    ch.insert(0, w)


def _plain(decisions, info, log):
    """A straight rod that goes on round a corner from a Wall with the same plain section is that Wall's next piece (a
    curved Wall is the corner itself). Rods that only meet rods stay Beams: a frame of stretchers is no edging."""
    can = {}
    for d in decisions:
        ch = (info.get(d["part"]) or {}).get("choices", [])
        w = next((c for c in ch if c["sig"] == ["WALL"]), None)
        if not w or d["winner"]["tool"] not in ("WALL", "BEAM"):
            continue
        one = w.get("subparts") or []                        # a reading from the cuts keeps its outline in its one piece
        q = one[0][1].params if len(one) == 1 else w["params"]
        if "path" in q and "profile" not in q and not q["path"]["closed"] and not q.get("operator"):
            can[d["part"]] = (d, w, ch, q, _ends(q)[:2])
    walls = {k for k, v in can.items() if v[0]["winner"]["tool"] == "WALL"}
    grown = True
    while grown:
        grown = False
        for k in sorted(set(can) - walls):
            d, w, ch, q, E = can[k]
            for j in sorted(walls):
                p, F = can[j][3:]
                if any(abs(p[x] - q[x]) > 0.001 for x in ("thickness", "height", "z0")):
                    continue
                if any(np.linalg.norm(a - b) <= REACH * q["thickness"]
                       and (p["path"]["arcs"] or abs(u[0] * v[1] - u[1] * v[0]) > 0.17) for a, u in E for b, v in F):
                    log(f"  #{k} goes on round the corner from #{j} with the same section: BEAM -> WALL (A24)")
                    _take(d, w, ch, [j], "the same board round the corner")
                    walls.add(k)
                    grown = True
                    break


def edging(decisions, info, log=print):
    """A24, over all parts: pieces with one section that meet at a corner are one edging, so every one of them is a Wall, and
    all Walls with the same section share one profile. Decisions and choices are changed in place."""
    _plain(decisions, info, log)
    can = {}
    for d in decisions:
        ch = (info.get(d["part"]) or {}).get("choices", [])
        w = next((c for c in ch if c["sig"] == ["WALL"] and "profile" in c["params"]), None)
        if w and d["winner"]["tool"] in ("WALL", "BEAM", "SLAB", "MORPH"):
            can[d["part"]] = (d, w, ch)
    q = {k: w["params"] for k, (_, w, _) in can.items()}
    run, corner, meets = {k: k for k in can}, set(), []

    def root(k):
        while run[k] != k:
            k = run[k]
        return k
    opened = {k: _ends(p) for k, p in q.items() if not p["path"]["closed"]}
    for a, (_, (pa, da), sa) in opened.items():
        for b, ((pb, db), _, sb) in opened.items():
            t = max(q[a]["thickness"], q[b]["thickness"])
            if a == b or np.linalg.norm(pa - pb) > REACH * t or abs(q[a]["z0"] - q[b]["z0"]) > 0.001 \
                    or not same(q[a]["profile"], q[b]["profile"]):
                continue
            turns = abs(da[0] * db[1] - da[1] * db[0]) > 0.17
            if turns or q[a]["path"]["arcs"] or q[b]["path"]["arcs"]:
                corner |= {a, b}
            meets.append((a, b, pa, da, sa[1], pb, db, sb[0], turns))
            run[root(a)] = root(b)
    bent = {root(k) for k in corner}
    for a, b, pa, da, fa, pb, db, fb, turns in meets:       # both lines run to the corner, where Archicad mitres them
        if root(a) not in bent:
            continue
        x = (pa + pb) / 2
        if turns and fa and fb:
            x = pa + da * ((pb - pa)[0] * db[1] - (pb - pa)[1] * db[0]) / (da[0] * db[1] - da[1] * db[0])
        elif fa != fb:                                       # the arc is measured, the straight piece follows
            x = pb if fa else pa
        if fa:
            _set_end(q[a], True, x)
        if fb:
            _set_end(q[b], False, x)
    for k, (d, w, ch) in can.items():
        if root(k) not in bent:
            continue
        q[k]["run"] = int(root(k))
        mates = [j for j in can if j != k and root(j) == root(k)]
        if d["winner"]["tool"] != "WALL" or "profile" not in d["winner"]["params"]:
            log(f"  #{k} has one section with {', '.join(f'#{j}' for j in mates)} and meets them at a corner: "
                f"{d['winner']['tool']} -> WALL with a profile (A24)")
        _take(d, w, ch, mates, "Walls with one profile")
    groups = []                                              # one Profile attribute per section, over the whole object
    for d in decisions:
        p = d["winner"].get("params") or {}
        if d["winner"]["tool"] == "WALL" and "profile" in p:
            g = next((g for g in groups if same(g[0][1]["profile"], p["profile"])), None)
            g.append((d, p)) if g else groups.append([(d, p)])
    size = lambda p: float(np.linalg.norm(np.diff(np.array(p["path"]["points"], float)[:, :2], axis=0), axis=1).max()) \
        - (1e3 if p["path"]["arcs"] and len(p["path"]["points"]) == 2 else 0)
    for i, g in enumerate(groups, 1):
        best = max((p for _, p in g), key=lambda p: ("guid" in p["profile"], size(p)))["profile"]   # the element's own profile;
        #                                                      else the longest straight piece shows the section best
        for d, p in g:
            p["profile"] = {**best, "points": [list(x) for x in best["points"]], "arcs": [dict(a) for a in best["arcs"]], "id": f"P{i}"}
            for c in (info.get(d["part"]) or {}).get("choices", []):
                if c["sig"] == ["WALL"] and "profile" in c["params"]:
                    c["params"]["profile"] = p["profile"]
        x = np.array(_dense(best["points"], best["arcs"]))
        log(f"  profile P{i}{' = ' + repr(best['name']) + ' of the project' if best.get('guid') else ''}: {np.ptp(x[:, 0]) * 1000:.0f} x {np.ptp(x[:, 1]) * 1000:.0f} mm, {len(best['points'])} corners, "
            f"{len(best['arcs'])} arcs, used by part {', '.join(str(d['part']) for d, _ in g)}")
