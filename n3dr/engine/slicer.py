"""Adaptive slices (docs/RULES.md A26, docs/ENGINE.md "Slices"): every part is cut across its own three axes, and only where cuts tell something new.

    r = read(V, polys, frame)      V in metres, frame = cad.frame_of(V)
    r["axes"][a]                   a = 0, 1, 2 (frame x, y, z): {"bands", "cuts", "held", "open"}
    band                           {"t0", "t1", "kind": same | taper | free, "a", "b", "mid"}: sections at both ends and halfway

A run of equal slices is one outline carried along a direction, which is what every native tool draws. Method per axis:
start at the large flat faces, compare the cuts just inside both ends of a stretch with cuts between them, and halve the
stretch only where they differ. The place of a change is snapped to the nearest corner of the part. The number of cuts
follows the shape, not the number of triangles. `held` = share of extra cuts, never used before, that the bands foresee.
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

TOL = 0.001              # m: two outlines are the same when neither leaves the other by more than this
FIND = 0.0004            # m: a change is located this closely (then snapped to a corner of the part)
MIN_BAND = 0.005         # m: a thinner layer is detail (L7)
MAX_CUTS = (120, 120, 400)     # per axis: beyond this the part is sculpted (upright pieces may be turned on a lathe: more)
DENSE = 20000              # triangles: a mesh this fine is carved or rounded all over, a third of the cuts tells that
OPEN_MAX = 0.25          # share of a section's outline that may be missing (skin meshes) before it is not trusted
FLAT_SHARE = 0.02        # a flat face this big (share of the part's box face) is a place to start


class _Axis:
    """Cuts across one frame axis, kept so that no place is cut twice."""

    def __init__(self, F, T, axis):
        self.limit = MAX_CUTS[axis] // (3 if len(T) > DENSE else 1)
        self.iu, self.iv = [i for i in range(3) if i != axis]
        self.F, self.T, self.h = F, T, F[:, axis]
        th = self.h[T]
        self.lo, self.hi = th.min(1), th.max(1)
        self.corners = np.unique(np.round(self.h, 5))
        self.kept, self.open = {}, 0.0

    def cut(self, t):
        t = round(float(t), 7)
        if t not in self.kept:
            self.kept[t] = self._cut(t)
        return self.kept[t]

    def _cut(self, t):
        T = self.T[(self.lo < t) & (self.hi >= t)]
        if not len(T):
            return Polygon()
        E = np.stack([T, np.roll(T, -1, 1)], 2)                             # (n, 3, 2) edges
        up = self.h[E] >= t
        hit = up[:, :, 0] != up[:, :, 1]
        E = np.sort(E, 2)                                                   # one direction per edge: equal end points
        a, b = E[..., 0], E[..., 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            f = (t - self.h[a]) / (self.h[b] - self.h[a])
        a, b, f = a[hit], b[hit], f[hit][:, None]
        P = self.F[a][:, [self.iu, self.iv]] + f * (self.F[b] - self.F[a])[:, [self.iu, self.iv]]
        S = np.round(P.reshape(-1, 2, 2), 6)
        S = S[np.any(S[:, 0] != S[:, 1], 1)]
        if len(S) < 2:
            return Polygon()
        q, i = np.unique(S.reshape(-1, 2), axis=0, return_inverse=True)
        i = i.reshape(-1, 2)
        ends = np.flatnonzero(np.bincount(i.ravel(), minlength=len(q)) % 2)   # loose ends: the mesh is open here
        gap, total = 0.0, float(np.linalg.norm(S[:, 0] - S[:, 1], axis=1).sum())
        extra = []
        if 0 < len(ends) <= 60:
            D = np.linalg.norm(q[ends][:, None] - q[ends][None], axis=2)
            np.fill_diagonal(D, np.inf)
            while np.isfinite(D).any():                                     # nearest loose ends belong together
                m, n = np.unravel_index(np.argmin(D), D.shape)
                extra.append([q[ends[m]], q[ends[n]]])
                gap += float(D[m, n])
                D[[m, n], :] = D[:, [m, n]] = np.inf
        elif len(ends):
            gap = total
        self.open = max(self.open, gap / max(total + gap, 1e-9))
        lines = shapely.linestrings(np.vstack([S, np.array(extra)]) if extra else S)
        g = shapely.build_area(shapely.multilinestrings(lines))
        if g.is_empty:                                                      # the surface crosses itself: node it first
            g = shapely.build_area(unary_union(list(lines)))
        g = shapely.make_valid(g.simplify(0.0001))
        g = unary_union([p for p in getattr(g, "geoms", [g]) if p.geom_type in ("Polygon", "MultiPolygon")])
        return g if g.area > 1e-7 else Polygon()


def pieces(g):
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 1e-7]


def same(a, b, tol=TOL):
    if a.is_empty or b.is_empty:
        return a.is_empty and b.is_empty
    if np.abs(np.subtract(a.bounds, b.bounds)).max() > tol or len(pieces(a)) != len(pieces(b)):
        return False
    return a.difference(b.buffer(tol)).is_empty and b.difference(a.buffer(tol)).is_empty


def between(a, b, f):
    """The section a share f of the way from a to b when it only moves, grows or shrinks evenly."""
    A, B = np.array(a.bounds), np.array(b.bounds)
    M = A + f * (B - A)
    s = (M[2:] - M[:2]) / np.maximum(A[2:] - A[:2], 1e-9)
    return affinity.affine_transform(a, [s[0], 0, 0, s[1], M[0] - s[0] * A[0], M[1] - s[1] * A[1]])


def _kind(ax, t0, t1, tol=TOL):
    a, b = ax.cut(t0), ax.cut(t1)
    inner = [(f, ax.cut(t0 + f * (t1 - t0))) for f in (0.5, 0.27)]           # not evenly spaced: a pattern cannot hide
    if all(same(a, m, tol) for _, m in inner) and same(a, b, tol):
        return "same"
    if a.is_empty or b.is_empty or len(pieces(a)) != 1 or len(pieces(b)) != 1:
        return None
    if all(same(between(a, b, f), m, tol) and same(between(b, a, 1 - f), m, tol) for f, m in inner):
        return "taper"
    return None


def _bands(ax, starts):
    out = []
    todo = [(p, q) for p, q in zip(starts, starts[1:])][::-1]
    while todo:
        p, q = todo.pop()
        if len(ax.kept) > ax.limit:
            return None
        e = min(1e-4, (q - p) / 10)
        k = _kind(ax, p + e, q - e)
        if k or q - p <= FIND:
            out.append([p, q, k])
        else:
            m = (p + q) / 2
            todo += [(m, q), (p, m)]
    grown = []                                                              # the unnamed slivers hold the changes
    for p, q, k in out:
        if k is None:
            c = ax.corners[np.argmin(np.abs(ax.corners - (p + q) / 2))]
            q = c if abs(c - (p + q) / 2) <= 2 * FIND else (p + q) / 2
            if grown:
                grown[-1][1] = q
            nxt = q
        else:
            grown.append([nxt if grown or out[0][2] is None else p, q, k])
            nxt = q
    if not grown:
        return None
    grown[0][0], grown[-1][1] = starts[0], starts[-1]
    i = 0
    while i + 1 < len(grown):                                               # halving also cuts where nothing changes
        p, q = grown[i][0], grown[i + 1][1]
        e = min(1e-4, (q - p) / 10)
        k = _kind(ax, p + e, q - e)
        if k and same(ax.cut(grown[i][1] - e), ax.cut(grown[i + 1][0] + e), 2 * TOL):
            grown[i] = [p, q, k]
            del grown[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return grown


def _absorb(b):
    """Layers thinner than MIN_BAND go to the longer neighbour."""
    b = [list(x) for x in b]
    while len(b) > 1:
        i = min(range(len(b)), key=lambda j: b[j][1] - b[j][0])
        if b[i][1] - b[i][0] >= MIN_BAND:
            break
        j = max((j for j in (i - 1, i + 1) if 0 <= j < len(b)), key=lambda j: b[j][1] - b[j][0])
        b[j][0], b[j][1] = min(b[i][0], b[j][0]), max(b[i][1], b[j][1])
        del b[i]
    return b


def read(V, polys, frame):
    from .cad import _polys_idx, to_frame
    F = to_frame(V, frame)
    T = np.array([[p[0], p[i], p[i + 1]] for p in _polys_idx(polys) for i in range(1, len(p) - 1)], int)
    N = np.cross(F[T[:, 1]] - F[T[:, 0]], F[T[:, 2]] - F[T[:, 0]])
    A = np.linalg.norm(N, axis=1) / 2
    N = N / np.maximum(2 * A[:, None], 1e-15)
    ext = np.ptp(F, axis=0)
    out = {"frame": frame, "ext": ext, "axes": {}}
    for a in range(3):
        ax = _Axis(F, T, a)
        lo, hi = float(ax.h.min()), float(ax.h.max())
        if hi - lo < 0.001:
            continue
        flat = np.abs(N[:, a]) > 0.999
        lev, inv = np.unique(np.round(ax.h[T[flat, 0]], 4), return_inverse=True)
        big = lev[np.bincount(inv, A[flat], len(lev)) > FLAT_SHARE * float(np.prod(np.delete(ext, a)))] if len(lev) else lev
        starts = [lo] + [float(x) for x in big if lo + 0.001 < x < hi - 0.001] + [hi]
        starts = [x for i, x in enumerate(starts) if i == 0 or x - starts[i - 1] > 0.001 or x == hi]
        raw = _bands(ax, starts)
        used = len(ax.kept)
        if raw is None:
            out["axes"][a] = {"bands": None, "cuts": used, "held": 0.0, "open": ax.open, "cut": ax.cut}
            continue
        bands, good = [], []
        for p, q, k in _absorb(raw):
            e = min(3e-4, (q - p) / 10)
            s0, s1, m = ax.cut(p + e), ax.cut(q - e), ax.cut((p + q) / 2)
            k = _kind(ax, p + e, q - e, 1.5 * TOL) or "free"
            bands.append({"t0": p, "t1": q, "kind": k, "a": s0, "b": s1, "mid": m})
            for f in (0.12, 0.41, 0.83):                                     # cuts nobody has looked at yet
                g = ax.cut(p + e + f * (q - p - 2 * e))
                ok = same(m, g, 2 * TOL) if k == "same" else k == "taper" and same(between(s0, s1, f), g, 2 * TOL)
                good.append((q - p, ok))
        w = sum(x for x, _ in good)
        out["axes"][a] = {"bands": bands, "cuts": used, "held": sum(x for x, ok in good if ok) / max(w, 1e-9),
                          "open": ax.open, "cut": ax.cut}
    return out


# ------------------------------------------------------------------ the critic: what the outside views cannot show
def samples(r, n=2500, rows=14):
    """Points in horizontal cuts and whether each one is material: (world points, inside, weight) or None (open mesh)."""
    z = r["axes"].get(2)
    if z is None or z["open"] > 0.02:
        return None
    fr, ext = r["frame"], r["ext"]
    if z["bands"] is not None and len(z["bands"]) <= rows:
        k = max(1, rows // len(z["bands"]))
        at = [(b["t0"] + (i + 0.5) / k * (b["t1"] - b["t0"]), (b["t1"] - b["t0"]) / k) for b in z["bands"] for i in range(k)]
    else:
        at = [((i + 0.5) / rows * ext[2], ext[2] / rows) for i in range(rows)]
    P, I, W = [], [], []
    for t, w in at:
        g = z["cut"](t)
        if g.is_empty:
            continue
        x0, y0, x1, y1 = g.bounds
        s = max(np.sqrt((x1 - x0) * (y1 - y0) / n), 2e-4)
        if g.area < 0.25 * (x1 - x0) * (y1 - y0):                            # thin boards: closer points
            s = max(s / 2, 2e-4)
        X, Y = np.meshgrid(np.arange(x0 + s / 2, x1, s), np.arange(y0 + s / 2, y1, s))
        q = np.c_[X.ravel(), Y.ravel(), np.full(X.size, t)]
        P.append(q)
        I.append(shapely.contains_xy(g, q[:, 0], q[:, 1]))
        W.append(np.full(len(q), w * s * s))
    if not P:
        return None
    R = np.stack([fr["x"], fr["y"], fr["z"]])
    return np.vstack(P) @ R + np.asarray(fr["o"]), np.concatenate(I), np.concatenate(W)


def agreement(smp, prisms):
    """Shared material / all material, over the sampled cuts."""
    P, I, W = smp
    got = np.zeros(len(P), bool)
    for p in prisms:
        d = P - p["o"]
        l = d @ p["d"]
        on = np.flatnonzero((l >= p["l0"]) & (l <= p["l1"]) & ~got)
        if len(on):
            g = Polygon(p["outer"], p["holes"]).buffer(0)
            got[on] = shapely.contains_xy(g, d[on] @ p["e1"], d[on] @ p["e2"])
    return float(W[got & I].sum() / max(W[got | I].sum(), 1e-15))


# ------------------------------------------------------------------ bands -> solids
def solid(g, t0, t1, axis, frame):
    """One outline carried from t0 to t1 along a frame axis: (world vertices, triangles)."""
    iu, iv = [i for i in range(3) if i != axis]
    g = shapely.set_precision(g, 1e-6)
    rings = [g.exterior, *g.interiors]
    pts = np.vstack([np.array(r.coords)[:-1] for r in rings])
    at = {tuple(p): i for i, p in enumerate(np.round(pts, 6).tolist())}
    n, T, k = len(pts), [], 0
    for r in rings:
        m = len(r.coords) - 1
        for i in range(m):
            a, b = k + i, k + (i + 1) % m
            T += [[a, b, b + n], [a, b + n, a + n]]
        k += m
    for t in shapely.constrained_delaunay_triangles(g).geoms:
        c = [at.get(tuple(p)) for p in np.round(np.array(t.exterior.coords)[:3], 6).tolist()]
        if None not in c:
            T += [c[::-1], [i + n for i in c]]
    F = np.zeros((2 * n, 3))
    F[:, iu], F[:, iv] = np.tile(pts[:, 0], 2), np.tile(pts[:, 1], 2)
    F[:n, axis], F[n:, axis] = t0, t1
    return F @ np.stack([frame["x"], frame["y"], frame["z"]]) + np.asarray(frame["o"]), T


def roundness(g):
    """1 = a circle. Flutes and facets are filled in first (convex hull)."""
    h = g.convex_hull
    w, d = h.bounds[2] - h.bounds[0], h.bounds[3] - h.bounds[1]
    return min(4 * np.pi * h.area / h.length ** 2, min(w, d) / max(w, d, 1e-9))


def limb(r, tol=0.0025):
    """A long upright piece whose every cut is round, or a rectangle that does not turn (a turned, bent or tapered leg):
    ("circle" | "rectangle", points (n, 5): height, centre x, centre y, width, depth), straight in between, with as few
    points as keep every side within tol. A sudden step is two points at one height. None when it is something else."""
    z = r["axes"].get(2)
    if z is None or not z["bands"] or z["open"] > OPEN_MAX:
        return None
    P, rnd, box = [], True, True
    for b in z["bands"]:
        n = 1 if b["kind"] != "free" else 6
        e = min(3e-4, (b["t1"] - b["t0"]) / 10)
        for i in range(n + 1):
            g = z["cut"](b["t0"] + e + i / n * (b["t1"] - b["t0"] - 2 * e))
            if len(pieces(g)) != 1:
                return None
            x0, y0, x1, y1 = g.bounds
            rnd, box = rnd and roundness(g) >= 0.93, box and g.area >= 0.93 * (x1 - x0) * (y1 - y0)
            if not (rnd or box):
                return None
            c, d = g.convex_hull.centroid, 2 * np.sqrt(g.area / np.pi)
            P.append((b["t0"] + i / n * (b["t1"] - b["t0"]),
                      *((c.x, c.y, d, d) if rnd else ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))))
    P = np.array(P)
    if r["ext"][2] < 1.5 * P[:, 3:].max():
        return None                                                         # as wide as it is high: a block or a disk
    if rnd and np.abs(P[:, 1:3] - np.average(P[:, 1:3], axis=0, weights=P[:, 3] ** 2)).max() < 0.004:
        P[:, 1:3] = np.average(P[:, 1:3], axis=0, weights=P[:, 3] ** 2)     # turned on a lathe: one axis
    keep, todo = {0, len(P) - 1}, [(0, len(P) - 1)]
    while todo:                                                             # Douglas-Peucker on centre and size together
        i, j = todo.pop()
        if j - i < 2:
            continue
        s = P[i + 1:j]
        d = np.abs(s[:, 1:] - (P[i, 1:] + (s[:, :1] - P[i, 0]) / max(P[j, 0] - P[i, 0], 1e-9) * (P[j, 1:] - P[i, 1:])))
        d = (d[:, :2] + d[:, 2:] / 2).max(1)
        m = int(np.argmax(d))
        if d[m] > tol:
            keep.add(i + 1 + m)
            todo += [(i, i + 1 + m), (i + 1 + m, j)]
    return "circle" if rnd else "rectangle", P[sorted(keep)]


# ------------------------------------------------------------------ a cut -> true lines and arcs
ARC_FACETS = 3           # this many facets turning evenly the same way are one arc (as F2)
ARC_TURN = np.radians(40)     # a sharper turn is a corner (45 deg = a chamfer)
ARC_OFF = (0.0005, 0.025)     # the corners lie on one circle within this (m, share of the radius)


def _ring(coords, ccw):
    """Corners of a ring -> [{"t": "line" | "arc", "a", "b", ("c", "r", "sweep")}], material on the left."""
    P = np.array(coords, float)[:-1]
    if (np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]) > 0) != ccw:
        P = P[::-1]
    while len(P) > 3:                                                       # points on a straight side
        a, b = np.roll(P, 1, 0), np.roll(P, -1, 0)
        d = b - a
        off = np.abs(d[:, 0] * (P - a)[:, 1] - d[:, 1] * (P - a)[:, 0]) / np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        i = int(np.argmin(off))
        if off[i] > 0.0002:
            break
        P = np.delete(P, i, 0)
    n = len(P)
    e = np.roll(P, -1, 0) - P                                               # edge i: corner i -> i + 1
    L, h = np.linalg.norm(e, axis=1), np.arctan2(e[:, 1], e[:, 0])
    turn = (h - np.roll(h, 1) + np.pi) % (2 * np.pi) - np.pi                # at corner i
    soft = (np.abs(turn) > np.radians(1)) & (np.abs(turn) < ARC_TURN)

    def circle(i, m):
        """Corners i .. i + m on one circle? (centre, radius)"""
        Q = P[[(i + j) % n for j in range(m + 1)]]
        A = np.c_[2 * Q, np.ones(len(Q))]
        x = np.linalg.lstsq(A, (Q ** 2).sum(1), rcond=None)[0]
        r = float(np.sqrt(max(x[2] + x[:2] @ x[:2], 0)))
        l = L[[(i + j) % n for j in range(m)]]
        if np.abs(np.linalg.norm(Q - x[:2], axis=1) - r).max() > max(ARC_OFF[0], ARC_OFF[1] * r) or l.max() > 2.5 * np.median(l):
            return None
        return x[:2], r

    if soft.all() and np.ptp(np.sign(turn)) == 0 and circle(0, n - 1):      # a full circle: two halves
        c, r = circle(0, n - 1)
        a, s = P[0], np.sign(turn[0]) * np.pi
        b = 2 * c - a
        return [{"t": "arc", "a": p.tolist(), "b": q.tolist(), "c": c.tolist(), "r": r, "sweep": float(s)}
                for p, q in ((a, b), (b, a))]
    out, i0 = [], next((i for i in range(n) if not soft[i]), int(np.argmax(L)))
    i = 0
    while i < n:
        k, m = (i0 + i) % n, 1                                              # edges k .. k + m - 1
        while i + m < n and soft[(k + m) % n] and turn[(k + m) % n] * turn[(k + 1) % n] > 0:
            m += 1
        fit, lead = None, 0
        if m > ARC_FACETS:                                                  # a straight side running into the arc turns half
            tn = np.abs(turn[[(k + j) % n for j in range(1, m)]])           # as much as one facet to the next
            lead = int(tn[0] < 0.75 * np.median(tn) or L[k] > 2.5 * np.median(L[[(k + j) % n for j in range(m)]]))
            m -= int(m - lead > ARC_FACETS and tn[-1] < 0.75 * np.median(tn))
        while m - lead >= ARC_FACETS and fit is None:                       # the straight sides next to it are not facets
            fit = circle((k + lead) % n, m - lead)
            m -= fit is None
        if fit is None:
            m, lead = 1, 1
        if lead:
            out.append({"t": "line", "a": P[k].tolist(), "b": P[(k + 1) % n].tolist()})
            if fit is None:
                i += 1
                continue
        a, b, (c, r) = P[(k + lead) % n], P[(k + m) % n], fit
        s = sum(turn[(k + lead + j) % n] for j in range(1, m - lead))
        w = np.arctan2(*(b - c)[::-1]) - np.arctan2(*(a - c)[::-1])
        w = (w % (2 * np.pi)) if s > 0 else -((-w) % (2 * np.pi))
        out.append({"t": "arc", "a": a.tolist(), "b": b.tolist(), "c": np.asarray(c).tolist(), "r": r, "sweep": float(w)})
        i += m
    return out


def outline(g):
    """One piece of a cut as cad.outline gives it: [{"outer": loop, "holes": [loop]}], from its exact corners."""
    return [{"outer": {"segs": _ring(g.exterior.coords, True), "concave": []},
             "holes": [{"segs": _ring(h.coords, False), "concave": []} for h in g.interiors]}]
