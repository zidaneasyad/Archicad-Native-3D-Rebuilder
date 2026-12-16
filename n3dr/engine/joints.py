"""G02: parts are read one by one, but built together: no element may sit inside its neighbour.

trim_buried(data)  BEFORE reading: an end that stops inside a neighbour (a leg sunk 37 mm into its foot: usual in game
                   models, nobody sees it) is cut off at the neighbour's face. Hidden volume only, so the look is the same.
clashes(prisms)    AFTER lowering: overlaps left between the planned elements, reported (crossings, missed joints).
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import polygonize, unary_union

from ..classify import bodies_of

SINK_MIN = 0.0001      # m: less than this is contact, not overlap
SINK_MAX = 0.060       # m: deeper is a real crossing or another construction: reported, not trimmed
SINK_SHARE = 0.35      # ... and never more than this share of the trimmed part's own length
FACE_FLAT = 0.0005     # m: a host face is flat within this
COVER = 0.97           # the host's face covers this much of the buried footprint (a real mortise is a hole: no trim)
HOLLOW = 0.03          # a hollow part (glass, tube) fills only this much of the slot it stands in
SWALLOW = 0.8          # a cut may not take more than this share of an element
CLASH_DEPTH = 0.002    # m: planned elements may overlap this much (the live check's tolerance)


def _arrays(b):
    V = np.array([[q["x"], q["y"], q["z"]] for q in b["vertices"]], float).reshape(-1, 3)
    T = np.array([(i[0], i[q], i[q + 1]) for i in (p["vertexIds"] for p in b.get("polygons", []))
                  for q in range(1, len(i) - 1)], int).reshape(-1, 3)
    return V, T


def _basis(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def _outer_faces(V, T, top=12):
    """Flat faces that bound the whole body (all of it on one side): [(outward normal, offset, face triangles)]."""
    if not len(T):
        return []
    N = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    A = np.linalg.norm(N, axis=1) / 2
    ok = A > 1e-10
    N = np.divide(N, 2 * A[:, None], where=ok[:, None], out=np.zeros_like(N))
    out, left = [], ok.copy()
    for _ in range(top):
        if not left.any():
            break
        i = int(np.argmax(np.where(left, A, 0)))
        same = left & (np.abs(N @ N[i]) > 0.99999)
        left &= ~same
        for n in (N[i], -N[i]):
            s = V @ n
            h = float(s.max())
            f = same & (s[T].min(1) > h - FACE_FLAT)
            if f.any():
                out.append((n, h, T[f]))
    return out


def _clip(body, V, n, h):
    """The body cut by the plane V.n = h, the side V.n > h kept and capped; shared vertices, so a closed body stays closed."""
    s = V @ n - h
    s[np.abs(s) < 1e-7] = 0.0
    P, new, cuts = [tuple(v) for v in V], {}, []

    def at(a, b):
        k = (min(a, b), max(a, b))
        if k not in new:
            t = s[k[0]] / (s[k[0]] - s[k[1]])
            new[k] = len(P)
            P.append(tuple(V[k[0]] + t * (V[k[1]] - V[k[0]])))
        return new[k]
    polys = []
    for p in body["polygons"]:
        ids = p["vertexIds"]
        if all(s[i] <= 0 for i in ids):
            continue
        q = []
        for a, b in zip(ids, ids[1:] + ids[:1]):
            if s[a] >= 0:
                q.append(a)
            if s[a] * s[b] < 0:
                q.append(at(a, b))
        if len(q) >= 3:
            polys.append({**p, "vertexIds": q})
        on = [i for i in q if i >= len(V) or s[i] == 0]
        if len(on) == 2 and len(q) >= 3:
            cuts.append(on)
    u, w = _basis(n)
    key = lambda x, y: (round(float(x), 7), round(float(y), 7))
    Q = {i: key(np.dot(P[i], u), np.dot(P[i], w)) for c in cuts for i in c}
    idx = {v: k for k, v in Q.items()}
    lines = [shapely.LineString([Q[a], Q[b]]) for a, b in cuts if Q[a] != Q[b]]
    for g in polygonize(unary_union(lines)) if lines else []:
        ring = [idx.get(key(*c)) for c in list(g.exterior.coords)[:-1]]
        if not g.interiors and None not in ring:
            polys.append({"vertexIds": ring[::-1]})
        else:
            for t in shapely.constrained_delaunay_triangles(g).geoms:
                tri = [idx.get(key(*c)) for c in list(t.exterior.coords)[:3]]
                if None not in tri:
                    polys.append({"vertexIds": tri})
    used = sorted({i for p in polys for i in p["vertexIds"]})
    m = {i: j for j, i in enumerate(used)}
    return {**body, "vertices": [dict(zip("xyz", map(float, P[i]))) for i in used],
            "polygons": [{**p, "vertexIds": [m[i] for i in p["vertexIds"]]} for p in polys]}


def trim_buried(data: dict, log=print):
    """(data with buried ends cut off, [{part, host, depth_mm}]). The input is not changed."""
    bodies = list(bodies_of(data))
    if "parts" not in data or len(bodies) < 2:
        return data, []
    arr = [_arrays(b) for b in bodies]
    lo = np.array([a[0].min(0) if len(a[0]) else np.full(3, np.inf) for a in arr])
    hi = np.array([a[0].max(0) if len(a[0]) else np.full(3, -np.inf) for a in arr])
    faces: dict[int, list] = {}
    done = []

    def sink(a, b):
        """How part a's end sits in part b: (depth share, depth, normal, offset) or None."""
        V = arr[a][0]
        best = None
        for n, h, F in faces.setdefault(b, _outer_faces(*arr[b])):
            s = V @ n - h
            depth, length = -float(s.min()), float(np.ptp(s))
            if not SINK_MIN < depth <= min(SINK_MAX, SINK_SHARE * length) or depth >= np.ptp(arr[b][0] @ n) - SINK_MIN:
                continue                                     # no overlap, too deep, or right through the host
            if best and depth / length >= best[0]:
                continue
            T = arr[a][1]
            sT = s[T]
            T = T[sT.min(1) < -1e-7]
            E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
            sa, sb = s[E[:, 0]], s[E[:, 1]]
            x = sa * sb < 0
            t = (sa[x] / (sa[x] - sb[x]))[:, None]
            low = np.vstack([V[s < 0], V[E[x, 0]] + t * (V[E[x, 1]] - V[E[x, 0]])])
            u, w = _basis(n)
            foot = MultiPoint(np.c_[low @ u, low @ w]).convex_hull
            face = unary_union([g for g in (Polygon(np.c_[arr[b][0][f] @ u, arr[b][0][f] @ w]) for f in F) if g.area > 0])
            if foot.area <= 0 or foot.intersection(face.buffer(1e-4)).area < COVER * foot.area:
                continue
            best = (depth / length, depth, n, h)
        return best

    for a in range(len(bodies)):
        near = np.where(np.all(lo < hi[a] - SINK_MIN, axis=1) & np.all(hi > lo[a] + SINK_MIN, axis=1))[0]
        for b in near[near > a]:
            b = int(b)
            r = [(x, i, j) for x, i, j in ((sink(a, b), a, b), (sink(b, a), b, a)) if x]
            if not r:
                continue
            (_, depth, n, h), i, j = min(r, key=lambda q: q[0][0])
            bodies[i] = _clip(bodies[i], arr[i][0], n, h)
            arr[i] = _arrays(bodies[i])
            faces.pop(i, None)
            lo[i], hi[i] = arr[i][0].min(0), arr[i][0].max(0)
            done.append({"part": i, "host": j, "depth_mm": round(depth * 1000, 1)})
            if depth >= CLASH_DEPTH:
                log(f"  #{i} ends {depth * 1000:.1f} mm inside #{j}: trimmed to its face (G02)")
    return ({**data, "parts": bodies} if done else data), done


def _inside(P, pr):
    r = P - pr["o"]
    l = r @ pr["d"]
    g = Polygon(pr["outer"], pr["holes"]).buffer(0).buffer(-CLASH_DEPTH / 2)
    return (l > pr["l0"] + CLASH_DEPTH / 2) & (l < pr["l1"] - CLASH_DEPTH / 2) & \
        shapely.contains_xy(g, r @ pr["e1"], r @ pr["e2"])


def _in_mesh(P, body):
    """Share of the points inside the body's mesh (generalised winding number: fine for open meshes too)."""
    V, T = _arrays(body)
    if not len(T):
        return 0.0
    n = 0
    for p in P:
        a, b, c = (V[T[:, i]] - p for i in range(3))
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        num = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = la * lb * lc + (a * b).sum(1) * lc + (b * c).sum(1) * la + (c * a).sum(1) * lb
        n += abs(np.arctan2(num, den).sum() / (2 * np.pi)) > 0.5
    return n / len(P)


def _volume(prisms):
    return max(sum(Polygon(p["outer"], p["holes"]).buffer(0).area * (p["l1"] - p["l0"]) for p in prisms), 1e-12)


def clashes(solids: dict[int, list], source=None):
    """{element: prisms} -> [{a, b, size_mm, in_source}] for every pair that overlaps by more than CLASH_DEPTH in all
    directions. source(element) -> (part id, source body): pairs of one part are skipped (a standoff runs into its own
    round grip). in_source: both source parts have material there (a real crossing). Else cut = (target, cutter): the
    target's source has a slot / recess there, filled in the simple element, and the cutter is the part sitting in it
    (None when neither source part has material there: no one to cut with)."""
    box = {}
    for k, prs in solids.items():
        C = np.vstack([p["o"] + np.outer(p["outer"][:, 0], p["e1"]) + np.outer(p["outer"][:, 1], p["e2"]) + l * p["d"]
                       for p in prs for l in (p["l0"], p["l1"])])
        box[k] = C.min(0), C.max(0)
    ks, out = sorted(solids), []
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            if source and source(a)[0] == source(b)[0]:
                continue
            lo, hi = np.maximum(box[a][0], box[b][0]), np.minimum(box[a][1], box[b][1])
            if (hi - lo).min() <= CLASH_DEPTH:
                continue
            m = np.clip(np.ceil((hi - lo) / 0.001), 8, 48).astype(int)
            ax = [lo[c] + (np.arange(m[c]) + 0.5) / m[c] * (hi[c] - lo[c]) for c in range(3)]
            P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
            hit = np.any([_inside(P, p) for p in solids[a]], axis=0) & np.any([_inside(P, p) for p in solids[b]], axis=0)
            if hit.any():
                c = {"a": a, "b": b, "size_mm": (np.ptp(P[hit], axis=0) * 1000).round(0).tolist()}
                if source:
                    H = P[hit][np.linspace(0, hit.sum() - 1, min(160, int(hit.sum()))).astype(int)]
                    ma, mb = _in_mesh(H, source(a)[1]), _in_mesh(H, source(b)[1])     # material share of the overlap
                    c["in_source"] = min(ma, mb) >= 0.5
                    guest = lambda x, y: x >= 0.5 > y or (x >= HOLLOW and y < 0.01)    # (a hollow cup in a round hole)
                    c["cut"] = (b, a) if guest(ma, mb) else (a, b) if guest(mb, ma) else None
                    ov = hit.sum() * float(np.prod((hi - lo) / m))
                    sa, sb = ov / _volume(solids[a]), ov / _volume(solids[b])          # share of itself in the overlap
                    if c["cut"] and max(sa, sb) > SWALLOW:   # wholly inside the other (water in a bottle): it is the
                        c["cut"] = None if min(sa, sb) > SWALLOW else (b, a) if sa > sb else (a, b)     # guest, never cut
                out.append(c)
    return out
