"""Rows of ribs (A31): the only step that looks ACROSS parts. Runs after every part has been read by itself.

A waffle bench, a slatted sofa: many upright boards of one thickness, one step apart, each with its own curved outline. Read one
by one they are as many Shells. A person models them as ONE plain rectangular Wall repeated along the row, cut by two bodies that
run through all of them: one along the top, one along the bottom (Solid Element Operations).

    find(bodies, decisions) -> [row]        measured only
    apply(r)                                lays the rows over a read() result (decisions and choices of the ribs)
    attach(decisions, rows, bodies)         gives each row's cutters to its first rib that is still a Wall of the row

A row needs MIN_ROW ribs, equal thickness, equal steps, neighbours that look alike, and outlines that are neither plain boxes (those
are plain boards already) nor all the same (that is one shape repeated). Every rib must come back out of its box within ROW_MAX.
Cutters: SMOOTH when that keeps every rib within SMOOTH_MAX (few faces, a person can reshape it), else STEPPED: level across each
rib, stepping in the gaps (where a rib is much higher than the next, a smooth cutter slants its edges).
No Archicad calls here.
"""
from __future__ import annotations

import copy
from collections import Counter

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union

from ..classify import Part, bodies_of

MIN_ROW = 5            # ribs
THICK_MAX = 0.050      # m: a rib is a board, not a block
SLIM = 4.0             # its shorter side is this many times its thickness
FLAT = 0.0003          # m: every vertex lies in one of its two faces within this
SAME_T = 0.001         # m: equal thickness
STEP_TOL = 0.10        # steps differ at most this share of the usual one
STEP_MAX = 12.0        # step / thickness
ALIKE = 0.60           # neighbours: overlap / union of their outlines
BOXY = 0.97            # outline fills this much of its own box: a plain board, no row needed
VARY = 0.002           # m: the outlines differ more than this somewhere in the row
CURVE = (0.001, 0.0015)  # m: how close a cutter's polyline follows the ribs: smooth, stepped
SMOOTH_MAX = 0.005     # m
ROW_MAX = 0.010        # m
OVER = 0.050           # m: a cutter reaches this far past the row on every side
CONFIDENCE = 0.75      # one object approved by a person so far: always "flag"
TAKES = ("SHELL", "MORPH", "WALL", "SLAB", "COLUMN", "BEAM")


def _rib(k, body):
    """{part, n, t, at (middle along n), outline (u, z)} of an upright flat board, else None."""
    V = np.array([[q["x"], q["y"], q["z"]] for q in body["vertices"]], float).reshape(-1, 3)
    if len(V) < 6:
        return None
    F = np.array([(i[0], i[q], i[q + 1]) for i in (p["vertexIds"] for p in body.get("polygons", [])) for q in range(1, len(i) - 1)],
                 int).reshape(-1, 3)
    if not len(F):
        return None
    T = V[F]
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    A = np.linalg.norm(N, axis=1)
    ok = A > 1e-12
    T, N, A = T[ok], N[ok] / A[ok, None], A[ok]
    up = np.abs(N[:, 2]) < 1e-3
    if not up.any():
        return None
    N[N[:, 0] < -1e-6] *= -1                                   # a face and its opposite count together
    N[(np.abs(N[:, 0]) <= 1e-6) & (N[:, 1] < 0)] *= -1
    key = Counter()
    for n, a in zip(np.round(N[up][:, :2], 3).tolist(), A[up]):
        key[tuple(n)] += a
    n = np.array([*key.most_common(1)[0][0], 0.0])
    n /= np.linalg.norm(n)
    s = V @ n
    lo, hi = float(s.min()), float(s.max())
    t = hi - lo
    if not 1e-3 < t <= THICK_MAX or np.minimum(s - lo, hi - s).max() > FLAT:
        return None
    u = np.array([-n[1], n[0], 0.0])
    Q = np.stack([T @ u, T[:, :, 2]], 2)
    cap = (np.abs(T @ n - lo).max(1) < FLAT)
    if not cap.any():
        return None
    g = unary_union(shapely.make_valid(shapely.polygons(Q[cap]))).buffer(1e-5).buffer(-1e-5)
    if g.geom_type != "Polygon" or any(Polygon(h).area > 1e-6 for h in g.interiors):
        return None                                            # a hole is not made by a cut from above or below
    g = Polygon(g.exterior)
    b = g.bounds
    if min(b[2] - b[0], b[3] - b[1]) < SLIM * t:
        return None
    return {"part": k, "n": n, "u": u, "t": t, "at": (lo + hi) / 2, "outline": g}


def _runs(ribs):
    """Chains of neighbours: next along n, outlines alike, equal steps."""
    ribs = sorted(ribs, key=lambda r: r["at"])
    nxt, used = {}, set()
    for i, a in enumerate(ribs):
        for j in range(i + 1, len(ribs)):
            b = ribs[j]
            d = b["at"] - a["at"]
            if d > STEP_MAX * a["t"]:
                break
            if d < a["t"] - 1e-4 or j in used or abs(a["t"] - b["t"]) > SAME_T:
                continue
            both = a["outline"].intersection(b["outline"]).area
            if both >= ALIKE * (a["outline"].area + b["outline"].area - both):
                nxt[i] = j
                used.add(j)
                break
    out = []
    for i in range(len(ribs)):
        if i in used:
            continue
        run = [i]
        while run[-1] in nxt:
            run.append(nxt[run[-1]])
        cur = [ribs[run[0]]]
        steps = np.diff([ribs[q]["at"] for q in run])
        mid = float(np.median(steps)) if len(steps) else 0.0
        for q, s in zip(run[1:], steps):                      # a wider gap ends the row
            if abs(s - mid) > STEP_TOL * mid:
                out.append(cur)
                cur = []
            cur.append(ribs[q])
        out.append(cur)
    return [r for r in out if len(r) >= MIN_ROW]


def _chains(g):
    """(upper, lower) edge of an outline, both from its first to its last point along u."""
    C = np.array(g.exterior.coords)[:-1]
    n, a, b = len(C), C[:, 0].argmin(), C[:, 0].argmax()
    f = lambda i, j: C[[(i + k) % n for k in range((j - i) % n + 1)]]
    c, d = f(a, b), f(b, a)[::-1]
    return (c, d) if not Polygon(np.vstack([c, d[::-1]])).exterior.is_ccw else (d, c)


def _at(C, s):
    l = np.r_[0, np.cumsum(np.hypot(*np.diff(C, axis=0).T))]
    l /= l[-1]
    return np.c_[np.interp(s, l, C[:, 0]), np.interp(s, l, C[:, 1])]


def _marks(D, tol):
    """Shared positions along the curve (0..1): more where any rib bends, so that every rib is followed within tol."""
    U = np.linspace(0, 1, D.shape[1])
    s = [0, len(U) - 1]
    while True:
        more = []
        for a, b in zip(s, s[1:]):
            if b - a < 2:
                continue
            q = D[:, a:b + 1]
            d = q[:, -1] - q[:, 0]
            t = np.clip(((q - q[:, :1]) * d[:, None]).sum(2) / np.maximum((d * d).sum(1), 1e-18)[:, None], 0, 1)
            e = np.linalg.norm(q - q[:, :1] - t[..., None] * d[:, None], axis=2).max(0)
            if e.max() > tol:
                more.append(a + int(e.argmax()))
        if not more:
            return U[s]
        s = sorted({*s, *more})


def _solid(rows3, at, frame):
    """Closed body through one ring per position. rows3 (m, n, 2): (u, z) rings; at: position along n."""
    n, u = frame
    R = np.asarray(rows3)
    m, c = R.shape[:2]
    V = np.asarray(at)[:, None, None] * n + R[..., :1] * u + R[..., 1:] * np.array([0, 0, 1.0])
    V = V.reshape(-1, 3)
    r, i = np.arange(m - 1)[:, None] * c, np.arange(c)[None]
    j = (i + 1) % c
    Q = np.stack([r + i, r + j, r + c + j, r + c + i], 2).reshape(-1, 4)
    a, b, p, q = (V[Q[:, x]] for x in range(4))
    nn = np.cross(b - a, q - a)
    L = np.linalg.norm(nn, axis=1)
    flat = (L > 1e-12) & (np.abs(((p - a) * nn).sum(1)) < 1e-7 * L)
    F = []
    for f, e in zip(Q.tolist(), flat.tolist()):
        F += [f] if e else [[f[0], f[1], f[2]], [f[0], f[2], f[3]]]
    F += [list(range(c))[::-1], [(m - 1) * c + x for x in range(c)]]
    T = np.array([(f[0], f[x], f[x + 1]) for f in F for x in range(1, len(f) - 1)])
    a, b, p = (V[T[:, x]] - V.mean(0) for x in range(3))
    vol = float((a * np.cross(b, p)).sum())
    if vol < 0:
        F = [f[::-1] for f in F]
    E = Counter((f[i], f[(i + 1) % len(f)]) for f in F for i in range(len(f)))
    if any(x != 1 or E.get((b, a)) != 1 for (a, b), x in E.items()):
        return None                                            # not closed
    return {"vertices": [{"x": float(x), "y": float(y), "z": float(z)} for x, y, z in V], "polygons": [{"vertexIds": f} for f in F]}


def _cut(up, lo):
    """What two cutters leave of the Wall."""
    g = Polygon(np.vstack([up, lo[::-1]])).buffer(0)
    return max(g.geoms, key=lambda q: q.area) if g.geom_type == "MultiPolygon" else g


def _measure(ribs):
    """The row: common box, cutters and the cut outline of every rib; None when it cannot be followed."""
    n, u = ribs[0]["n"], ribs[0]["u"]
    G = [r["outline"] for r in ribs]
    b = np.array([g.bounds for g in G])
    u0, z0, u1, z1 = *b[:, :2].min(0), *b[:, 2:].max(0)
    CH = [_chains(g) for g in G]
    X = np.array([r["at"] for r in ribs])
    t = float(np.median([r["t"] for r in ribs]))
    m = len(ribs)
    D = [np.stack([_at(c[w], np.linspace(0, 1, 1500)) for c in CH]) for w in (0, 1)]
    off = lambda g, h: g.exterior.hausdorff_distance(h.exterior) if g.geom_type == "Polygon" and not g.is_empty else 9.0

    def curves(tol):
        s = [_marks(D[w], tol) for w in (0, 1)]
        return [np.stack([_at(c[w], s[w]) for c in CH]) for w in (0, 1)]

    def result(kind, C, at, faces):
        """C: [upper, lower] rings per position; faces(k): the cut outlines at the two faces of rib k."""
        cut, err = [], 0.0
        for k in range(m):
            q = [_cut(*f) for f in faces(k)]
            err = max(err, *(off(g, G[k]) for g in q))
            cut.append(q)
            if err > (SMOOTH_MAX if kind == "smooth" else ROW_MAX):
                return None
        solids = []
        for w in (0, 1):
            far = z1 + OVER if w == 0 else z0 - OVER
            P = np.concatenate([C[w][:1], C[w], C[w][-1:]])
            A = np.r_[at[0] - OVER, at, at[-1] + OVER]
            c = P.shape[1]
            R = np.zeros((len(P), c + 4, 2))
            R[:, 2:-2] = P
            R[:, 0], R[:, -1] = (u0 - OVER, far), (u1 + OVER, far)
            R[:, 1] = np.c_[np.full(len(P), u0 - OVER), P[:, 0, 1]]
            R[:, -2] = np.c_[np.full(len(P), u1 + OVER), P[:, -1, 1]]
            if not all(Polygon(r).is_valid for r in R):
                return None                                    # the curve folds back over itself: not one surface
            s = _solid(R, A, (n, u))
            if s is None:
                return None
            solids.append(s)
        return {"kind": kind, "err": err, "cut": [q[0] if off(q[0], g) >= off(q[1], g) else q[1] for q, g in zip(cut, G)],
                "solids": solids, "profiles": len(at)}

    best = None
    C = curves(CURVE[0])
    for skip in (4, 2, 1):                                     # smooth: a profile on every 4th, 2nd or every rib
        i = np.unique(np.r_[np.arange(0, m, skip), m - 1])
        S = [c[i] for c in C]
        # sampled where the faces of rib k really are
        def faces(k, S=S, xi=X[i]):
            out = []
            for x in (X[k] - t / 2, X[k] + t / 2):
                j = int(np.clip(np.searchsorted(xi, x) - 1, 0, len(xi) - 2))
                f = float(np.clip((x - xi[j]) / (xi[j + 1] - xi[j]), 0, 1))
                out.append([(1 - f) * c[j] + f * c[j + 1] for c in S])
            return out
        best = result("smooth", S, X[i], faces)
        if best:
            break
    if not best:
        C = curves(CURVE[1])
        S = [np.repeat(c, 2, axis=0) for c in C]
        at = np.stack([X - t / 2, X + t / 2], 1).ravel()
        if np.any(np.diff(at) <= 0):
            return None                                        # ribs touch: nowhere to step
        best = result("stepped", S, at, lambda k: [[c[k] for c in C]] * 2)
    if not best:
        return None
    return {**best, "parts": [r["part"] for r in ribs], "n": n, "u": u, "t": t, "at": X, "box": (u0, z0, u1, z1),
            "step": float(np.median(np.diff(X)))}


def find(bodies, decisions) -> list[dict]:
    """Rows among the parts the engine wants to build. Parts of a person's own choice are not asked here (see attach)."""
    dec = {d["part"]: d for d in decisions}
    ribs = [x for k, b in enumerate(bodies) if k in dec and dec[k]["winner"]["tool"] in (*TAKES, "BOARDS")
            for x in [_rib(k, b)] if x]
    kinds: list[list] = []
    for r in ribs:                                             # same direction, same thickness
        g = next((g for g in kinds if abs(g[0]["n"] @ r["n"]) > 0.99999 and abs(g[0]["t"] - r["t"]) <= SAME_T), None)
        if g:
            r["n"], r["u"] = g[0]["n"], g[0]["u"]
            g.append(r)
        else:
            kinds.append([r])
    rows = []
    for g in kinds:
        for run in _runs(g) if len(g) >= MIN_ROW else []:
            O = [r["outline"] for r in run]
            fill = [o.area / ((o.bounds[2] - o.bounds[0]) * (o.bounds[3] - o.bounds[1])) for o in O]
            if np.median(fill) >= BOXY or max(O[0].exterior.hausdorff_distance(o.exterior) for o in O[1:]) <= VARY:
                continue
            row = _measure(run)
            if row:
                rows.append({"id": len(rows), **row})
    return rows


def _winner(row, i, bodies) -> dict:
    k = row["parts"][i]
    n, u, (u0, z0, u1, z1) = row["n"], row["u"], row["box"]
    c, t = float(row["at"][i]), row["t"]
    o = c * n + u0 * u
    tag = {"id": row["id"], "o": [0.0, 0.0, 0.0], "u": u.tolist(), "n": n.tolist(), "l0": c - t / 2, "l1": c + t / 2,
           "outline": np.array(row["cut"][i].exterior.coords)[:-1].tolist()}
    prm = {"path": {"points": [[0.0, 0.0], ((u1 - u0) * u[:2]).tolist()], "arcs": [], "closed": False}, "origin": o[:2].tolist(),
           "z0": float(z0), "height": float(z1 - z0), "thickness": float(t), "drawn": True, "row": tag}
    geon = f"rib of a row of {len(row['parts'])}: one plain Wall repeated, cut by 2 {row['kind']} bodies (A31)"
    d = [float(t), float(z1 - z0), float(u1 - u0)]
    p = Part(index=k, tool="WALL", reason=geon, dims=sorted(d), center=[*(c * n + (u0 + u1) / 2 * u)[:2].tolist(), float((z0 + z1) / 2)],
             axes=np.array([n, u, [0, 0, 1.0]]).tolist(), volume=float(row["cut"][i].area * t), params=prm)
    b = {**bodies[k], "meta": {**bodies[k].get("meta", {}), "src": k, "sub": 0}}
    return {"tool": "BOARDS", "params": {}, "geon": geon, "source": "row", "score": None, "sig": ["WALL"], "subparts": [(b, p)],
            "row": row["id"]}


def apply(r: dict, log=print) -> dict:
    """r of run.read() with its rows: every rib is a Wall of the row, its own best reading stays as a choice."""
    bodies = list(bodies_of(r["data"]))
    rows = find(bodies, r["decisions"])
    if not rows:
        return {**r, "rows": []}
    of = {k: (row, i) for row in rows for i, k in enumerate(row["parts"])}
    decisions, choices = [], dict(r["choices"])
    for d in r["decisions"]:
        k = d["part"]
        if k in of:
            row, i = of[k]
            w = _winner(row, i, bodies)
            old = d["winner"]
            own = [p.tool for _, p in old.get("subparts") or []] or [old["tool"]]
            why = f"A31 row {row['id']}: {len(row['parts'])} ribs, {row['t'] * 1000:.0f} mm thick, every {row['step'] * 1000:.0f} mm; " \
                  f"worst rib {row['err'] * 1000:.1f} mm off"
            d = {**d, "winner": w, "runner_up": own[0], "confidence": CONFIDENCE, "action": "flag", "margin": None, "why": [why, *d["why"]]}
            choices[k] = [w, *(c for c in choices.get(k, []) if list(c["sig"]) != ["WALL"])]
        decisions.append(d)
    for row in rows:
        f = [len(s["polygons"]) for s in row["solids"]]
        log(f"  ROW {row['id']}: {len(row['parts'])} ribs, {row['t'] * 1000:.1f} mm thick, every {row['step'] * 1000:.1f} mm -> 1 Wall repeated + "
            f"2 {row['kind']} cutters ({f[0]} and {f[1]} faces); worst rib {row['err'] * 1000:.1f} mm off")
    return {**r, "decisions": decisions, "choices": choices, "rows": rows}


def attach(decisions, rows, bodies) -> list[dict]:
    """After a person's own choices: the cutters go to the first rib that is still a Wall of its row."""
    out = list(decisions)
    for row in rows:
        i = next((i for i, d in enumerate(out) if d["part"] in row["parts"] and d["winner"].get("row") == row["id"]), None)
        if i is None:
            continue
        d = out[i]
        k = d["part"]
        subs = list(d["winner"]["subparts"])
        for name, s in zip(("top", "bottom"), row["solids"]):
            V = np.array([[q["x"], q["y"], q["z"]] for q in s["vertices"]])
            p = Part(index=k, tool="MORPH", reason=f"{name} cutter of row {row['id']} (A31)", dims=sorted(np.ptp(V, axis=0).tolist()),
                     center=((V.min(0) + V.max(0)) / 2).tolist(), axes=np.eye(3).tolist(), volume=0.0,
                     params={"operator": {"row": row["id"], "operation": "Subtraction"}})
            subs.append(({**s, "meta": {**copy.deepcopy(bodies[k].get("meta", {})), "src": k, "sub": len(subs), "faces": "ready"}}, p))
        out[i] = {**d, "winner": {**d["winner"], "subparts": subs}}
    return out


def tidy(rows) -> list[dict]:
    """The rows as they are written to the report."""
    return [{"id": r["id"], "parts": r["parts"], "thickness_mm": round(r["t"] * 1000, 1), "step_mm": round(r["step"] * 1000, 1),
             "wall_mm": [round(float(r["box"][x + 2] - r["box"][x]) * 1000, 1) for x in (0, 1)],
             "cutters": r["kind"], "faces": [len(s["polygons"]) for s in r["solids"]], "worst_mm": round(float(r["err"]) * 1000, 1)} for r in rows]
