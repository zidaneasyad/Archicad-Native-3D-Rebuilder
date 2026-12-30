"""What the person means, laid over what the engine read (docs/RULES.md A22). Written by scripts/preview.py, obeyed by
engine/run.plan() in every later run and build.

intent/<object>.json   {"object", "parts": {"<part>": {"key", "tool", "curves", "profile", "shape", "note", "pin"}}}
  key      fingerprint of the part's mesh: an intent never lands on another part after a re-import
  tool     ["WALL"] = take the best reading with these tools (judge keeps one per tool set), "MORPH" exact body, "SKIP"
  curves   [{"from", "to", "via": points on the object (m, file coordinates), "as": "arc" | "line", "bulge": m}]:
           the outline between two corners is ONE arc / one straight line. Anchored to points, not to vertex numbers, so
           it survives changes in how outlines are read. bulge: rise of the arc over its chord; absent = best fit;
           on a straight edge it rises away from the inside, negative = into it.
  profile  {"on": "WALL" | "BEAM", "points", "arcs"}: the cross-section as the person drew it, for a Wall or a Beam (A24).
           Wall: x from the reference line into the material, y from the foot. Beam: from the middle. Parts with the same
           section share one Archicad profile, so the preview writes an edit to each of them.
  shape    {"<outline>": {"tool", "o", "e1", "e2", "depth", "points", "arcs", "t"}}: outlines edited node by node, side by side
           or face by face with the pet palette. The outline as it now is, where it sits (m, file coordinates), how far it
           reaches to its other face, and for a Wall its thickness. A shape holds the curves too. A Beam with a profile
           keeps its points in "profile"; its shape only says where it runs.
  note     free text for the modeller / agent, with an optional pin on the object. Never changes geometry.

An intent that cannot be applied is reported, never dropped in silence.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from ..classify import bodies_of
from .cad import _arc_centre
from .judge import _dense, _signed_area, member_prisms
from .section import as_path

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "intent"
ANCHOR = 0.005                    # m: an intent's end point is a corner of the outline within this
MIRROR = 0.020                    # m: ... and the other half of a symmetric outline within this
FLAT = 0.0005                     # m: a stretch this straight has no curve to fit
RUN_TURN = np.radians(50)         # a corner that turns more is a corner, not a facet of a curve
RUN_DEV = (0.004, 0.05)           # m, share of the chord: a run of facets this close to one arc is worth asking about
                                  # (corners and middles: a board with two round corners has its corners near an arc too)
RUN_FACET = 0.5                   # one facet longer than this share of the run: a side with chamfered ends, not a curve
RUN_MIN = 0.050                   # m: shorter runs are detail (1 mm on a 1:50 drawing)
Z = np.array([0.0, 0.0, 1.0])


# ------------------------------------------------------------------ file
def path_of(src) -> Path:
    return DIR / f"{Path(src).stem}.json"


def load(src) -> dict:
    p = path_of(src)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"object": Path(src).stem, "parts": {}}


def save(src, intent: dict):
    p = path_of(src)
    intent = {**intent, "parts": {k: v for k, v in sorted(intent["parts"].items(), key=lambda q: int(q[0]))
                                  if set(v) - {"key"}}}
    if not intent["parts"] and not p.exists():
        return
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(intent, indent=1), encoding="utf-8")


def key_of(body: dict) -> str:
    V = np.array([[q["x"], q["y"], q["z"]] for q in body["vertices"]], float).reshape(-1, 3)
    return hashlib.sha1(np.round(V, 3).astype("<f4").tobytes()).hexdigest()[:12]


# ------------------------------------------------------------------ the outlines of a reading, where they sit in 3D
def _verts(body):
    return np.array([[q["x"], q["y"], q["z"]] for q in body["vertices"]], float)


def members(w: dict, body: dict) -> list[tuple]:
    """[(tool, params, Part, vertices, virtual)] of a reading; params is the dict lower() will use."""
    if w.get("subparts"):
        return [(p.tool, p.params, p, _verts(b), True) for b, p in w["subparts"]]
    return [(w["tool"], w["params"], w.get("part"), _verts(body), False)]


def _box(w, h):
    return {"points": [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], "arcs": []}


def _ring(r):
    return {"points": [[-r, 0.0], [r, 0.0]], "arcs": [{"begIndex": a, "endIndex": 1 - a, "arcAngle": float(np.pi)} for a in (0, 1)]}


def _rect(loop):
    """(low corner, high corner) of an outline that is an upright rectangle, else None."""
    P = np.array(loop["points"], float)
    if len(P) != 4 or loop["arcs"] or np.abs(np.roll(P, -1, 0) - P).min(1).max() > 1e-6:
        return None
    return P.min(0), P.max(0)


def outlines(w: dict, body: dict) -> list[dict]:
    """Every outline a person may reshape: {id, tool, loop, closed, o, e1, e2 (2D -> 3D), depth (to the other face)}.
    loop holds the reading's own lists; a plain box, a rod or a round leg gets the outline of its box or circle. Tapered and
    leaning legs, and bent Shells, give none: their tool has no outline to edit."""
    out = []
    for m, (tool, q, part, V, virtual) in enumerate(members(w, body)):
        rev = {o["op"]: o for o in q.get("revise") or []}
        put = lambda j, lp, o, e1, e2, depth, closed=True, **more: out.append(
            {"id": f"{m}.{j}", "tool": tool, "loop": lp, "closed": closed, "o": np.asarray(o, float), "e1": np.asarray(e1, float),
             "e2": np.asarray(e2, float), "depth": np.asarray(depth, float), **more})
        X, Y = np.eye(3)[:2]
        if q.get("operator") or q.get("row"):                # (a rib's curve belongs to the cutters of its whole row, A31)
            continue
        if tool == "SHELL" and q.get("kind") == "board":
            f = q["frame"]
            u, n = np.array(f["u"], float), np.array(f["n"], float)
            o = u * f["origin_uw"][0] + Z * f["origin_uw"][1] + n * f["nmin"]
            op = rev.get("shell_contour") or {"loops": [_box(float(q["width"]), float(q["height"]))]}
            for j, lp in enumerate([*op["loops"], *(h["loop"] for h in op.get("pockets", []))]):
                put(j, lp, o, u, Z, n * float(q["thickness"]))
        elif tool == "BEAM":
            a = np.array(q.get("axis") or part.axes[2], float)[:2]
            a /= np.linalg.norm(a)
            c, e1 = np.array(part.center, float), np.array([-a[1], a[0], 0.0])
            L = float(np.ptp((V[:, :2] - c[:2]) @ a))
            lp = rev["profile"]["loops"][0] if "profile" in rev else _ring(float(q["diameter"]) / 2) if q.get("section") == "circle" \
                else _box(float(np.ptp(V @ e1)), float(np.ptp(V[:, 2])))
            put(0, lp, c - np.r_[a, 0.0] * L / 2, e1, Z, np.r_[a, 0.0] * L)
        elif tool == "SLAB":
            top = float(q["top"]) if virtual else float(V[:, 2].max())
            th = float(q["thickness"]) if virtual else float(np.ptp(V[:, 2]))
            if "slab_arcs" in rev:
                lp, og = rev["slab_arcs"]["loops"][0], np.array(rev["slab_arcs"]["origin"], float)[:2]
            else:                                            # a plain polygon: gets its arcs op when it is reshaped
                P = np.array(q["outline"], float)[:, :2] if q.get("outline") else \
                    np.asarray(member_prisms(tool, q, part, V, virtual)[0][0]["outer"], float)[:, :2]
                og = P.mean(0)
                lp = {"points": (P - og).tolist(), "arcs": []}
            put(0, lp, np.r_[og, top], X, Y, -Z * th)
        elif tool == "WALL":
            r = as_path(q, part, V, body.get("meta", {}).get("group_center"))
            put(0, r["path"], np.r_[np.array(r["origin"], float)[:2], float(r["z0"])], X, Y, Z * float(r["height"]),
                bool(r["path"].get("closed")), t=float(r["thickness"]), outside=r.get("ref") == "Outside")
        elif tool == "COLUMN" and "taper" not in q and "lean" not in q:
            B = np.asarray(q["box"], float) if "box" in q else V
            lo, hi = B.min(0), B.max(0)
            lp = _ring(float(q["diameter"]) / 2) if q.get("section") == "circle" else _box(*(hi - lo)[:2])
            put(0, lp, np.r_[(lo + hi)[:2] / 2, lo[2]], X, Y, Z * (hi[2] - lo[2]))
    return out


def _to2(ol, P):
    d = np.asarray(P, float) - ol["o"]
    return np.stack([d @ ol["e1"], d @ ol["e2"]], -1)


def to3(ol, P):
    P = np.asarray(P, float).reshape(-1, 2)
    return ol["o"] + P[:, :1] * ol["e1"] + P[:, 1:] * ol["e2"]


def _own_body(w, body, m, part, q, P):
    """Member m with a body of its own (the corners P): from here on the source mesh no longer says how big it is."""
    P = np.asarray(P, float)
    d = P.max(0) - P.min(0)
    b = {**body, "vertices": [dict(zip("xyz", map(float, p))) for p in P], "polygons": [],
         "meta": {**body.get("meta", {}), "src": part.index, "sub": m}}
    new = (b, replace(part, params=q, center=((P.max(0) + P.min(0)) / 2).tolist(), dims=sorted(map(float, d))))
    if w.get("subparts"):
        w["subparts"][m] = new
    else:
        w["subparts"] = [new]


def _write_back(w, body, ol, loops, o=None, depth=None, t=None):
    """Put reshaped outlines of one member back into the reading, with what the Writer needs to build it. loops: {number:
    outline}. o, depth, t: where the member now sits, how far it reaches, its Wall thickness (None = nothing of it moved)."""
    m = int(ol["id"].split(".")[0])
    tool, q, part, V, virtual = members(w, body)[m]
    moved = o is not None
    o, depth = np.array(ol["o"] if o is None else o, float), np.array(ol["depth"] if depth is None else depth, float)
    by, loop, size = o - ol["o"], loops.get(0, ol["loop"]), float(np.linalg.norm(depth))
    if tool == "WALL" and "path" not in q:
        q.update(as_path(q, part, V, body.get("meta", {}).get("group_center")))
    rev = q.setdefault("revise", [])
    op = {x["op"]: x for x in rev}
    if moved:
        q["drawn"] = True                                    # lower(): no snapping of a height the person has set
        for x in (c for r in rev for c in r.get("openings", [])):              # cut-outs go with their board
            if "loop" in x:
                x["loop"] = (np.array(x["loop"], float)[:, :2] + by[:2]).tolist()
            if "point" in x:
                x["point"] = (np.array(x["point"], float) + by).tolist()
    if tool == "SHELL":
        con = op.get("shell_contour")
        if con is None:
            con = {"op": "shell_contour", "loops": [loop]}
            rev.insert(0, con)
        pockets = con.get("pockets", [])
        for j, lp in loops.items():
            if j < len(con["loops"]):
                con["loops"][j] = lp
            else:
                pockets[j - len(con["loops"])]["loop"] = lp
        f = q["frame"]
        u, n = np.array(f["u"], float), np.array(f["n"], float)
        if moved:
            f["origin_uw"], f["nmin"], q["thickness"] = [float(o @ u), float(o[2])], float(o @ n), size
        D = _dense(con["loops"][0]["points"], con["loops"][0]["arcs"])
        half = np.array([q["width"], q["height"]], float) / 2
        r = _rect(con["loops"][0]) if len(con["loops"]) == 1 and not pockets else None
        lo, hi = r or (np.minimum(D.min(0), -half), np.maximum(D.max(0), half))
        if r or (hi - lo > 2 * half + 1e-6).any():           # the contour can only cut the base board: make that big enough
            c = (lo + hi) / 2
            for lp in [*con["loops"], *(h["loop"] for h in pockets)]:
                lp["points"] = (np.array(lp["points"], float) - c).tolist()
            f["origin_uw"] = [f["origin_uw"][0] + float(c[0]), f["origin_uw"][1] + float(c[1])]
            q["width"], q["height"] = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        if r:                                                # a plain board needs no contour
            rev.remove(con)
    elif tool == "BEAM":
        r = _rect(loop) if "profile" not in op else None
        D = _dense(loop["points"], loop["arcs"])
        mid = np.zeros(2)
        if "profile" in op:
            op["profile"]["loops"][0] = loop
        elif q.get("section") == "circle":
            q["diameter"], mid = float(np.ptp(D[:, 0])), (D.min(0) + D.max(0)) / 2
        elif r is None:
            rev.insert(0, {"op": "profile", "elem": "beam", "loops": [loop]})
        else:
            mid = (r[0] + r[1]) / 2
        if moved:
            a, h = depth / size, np.abs(D - mid).max(0)
            q["axis"] = a.tolist()
            c = to3({**ol, "o": o}, mid)[0] + depth / 2
            _own_body(w, body, m, part, q, [c + a * size / 2 * i + ol["e1"] * h[0] * j + ol["e2"] * h[1] * k
                                            for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    elif tool == "SLAB":
        if "slab_arcs" in op:
            op["slab_arcs"]["loops"][0] = loop
            op["slab_arcs"]["origin"] = [float(o[0]), float(o[1])]
        elif loop["arcs"] or not moved:
            rev.insert(0, {"op": "slab_arcs", "origin": [float(o[0]), float(o[1])], "loops": [loop]})
        if moved or not q.get("outline"):                    # pass 1 builds the corners, pass 2 the arcs
            P = loop["points"] if len(loop["points"]) > 2 else _dense(loop["points"], loop["arcs"], step=0.05)
            q["outline"] = (np.array(P, float)[:, :2] + o[:2]).tolist()
        if moved:
            q["holes"] = [(np.array(h, float)[:, :2] + by[:2]).tolist() for h in q.get("holes") or []]
            q["top"], q["thickness"] = float(max(o[2], o[2] + depth[2])), size
            P = to3({**ol, "o": o}, _dense(loop["points"], loop["arcs"]))
            _own_body(w, body, m, part, q, np.vstack([P, P + depth]))
    elif tool == "WALL":
        q["path"] = {**q["path"], **loop}
        q["revise"] = ([{"op": "wall_arcs"}] if loop["arcs"] else []) + [x for x in rev if x["op"] != "wall_arcs"]
        if moved:
            q["origin"], q["z0"] = o[:2].tolist(), float(o[2])
            if "profile" not in q:                           # a profile has its own height and thickness
                q["height"], q["thickness"] = size, float(t or q["thickness"])
    elif tool == "COLUMN":
        D = to3({**ol, "o": o}, _dense(loop["points"], loop["arcs"]))
        q["box"] = np.vstack([D.min(0), D.max(0) + depth]).tolist()
        if q.get("section") == "circle":
            q["diameter"] = float(np.ptp(D[:, 0]))


# ------------------------------------------------------------------ one arc through a run of facets
def _span(loop, i, j):
    """Points the outline passes between corner i and corner j, going forward (both ends in): corners, and samples on arcs
    that are there already. Not the middles of facets: those cut across the curve they stand for."""
    P, n = np.array(loop["points"], float), len(loop["points"])
    arc = {a["begIndex"]: a["arcAngle"] for a in loop["arcs"]}
    out, k = [P[i]], i
    while k != j:
        k2 = (k + 1) % n
        if k in arc:
            out += list(_dense([P[k], P[k2]], [{"begIndex": 0, "endIndex": 1, "arcAngle": arc[k]}], closed=False, step=0.01)[1:-1])
        out.append(P[k2])
        k = k2
    return np.array(out)


def _sweep(a, b, rise):
    """Archicad arc angle (CCW positive) of the arc a -> b that rises `rise` over its chord, to the right of a -> b."""
    return 4 * np.arctan2(2 * rise, max(float(np.hypot(*(b - a))), 1e-12))


def _off(K, a, b, sweep):
    if abs(sweep) < 1e-4:
        d = (b - a) / max(float(np.hypot(*(b - a))), 1e-12)
        return float(np.abs((K - a) @ np.array([-d[1], d[0]])).max())
    c, r = _arc_centre(a, b, sweep)
    return float(np.abs(np.linalg.norm(K - c, axis=1) - r).max())


def fit_arc(K, bulge=None, out=1.0):
    """The one arc from K[0] to K[-1] nearest to the points between: (sweep, rise, largest distance). bulge fixes the rise.
    A straight stretch shows no side to rise to: it rises to `out` (+1 right, -1 left of the way); bulge < 0 turns it in."""
    a, b = K[0], K[-1]
    d = (b - a) / max(float(np.hypot(*(b - a))), 1e-12)
    right = (K - a) @ np.array([d[1], -d[0]])
    side = out if np.abs(right).max() < FLAT else 1.0 if right[np.argmax(np.abs(right))] >= 0 else -1.0
    if bulge is not None:
        s = _sweep(a, b, side * float(bulge))
        return s, float(bulge), _off(K, a, b, s)
    top = max(float(np.abs(right).max()), 1e-4)
    lo, hi = 0.3 * top, 1.7 * top
    for _ in range(4):                                       # largest distance is smooth in the rise: zoom on the best
        x = np.linspace(lo, hi, 41)
        e = [_off(K, a, b, _sweep(a, b, side * t)) for t in x]
        i = int(np.argmin(e))
        lo, hi = x[max(i - 1, 0)], x[min(i + 1, 40)]
    return _sweep(a, b, side * x[i]), float(x[i]), float(e[i])


def set_span(loop, i, j, sweep=None):
    """The outline with everything between corner i and corner j (forward) replaced by one arc, or one line."""
    n = len(loop["points"])
    gone, k = set(), (i + 1) % n
    while k != j:
        gone.add(k)
        k = (k + 1) % n
    keep = [k for k in range(n) if k not in gone]
    new = {k: m for m, k in enumerate(keep)}
    arcs = [{**a, "begIndex": new[a["begIndex"]], "endIndex": new[a["endIndex"] % n]} for a in loop["arcs"]
            if a["begIndex"] in new and a["endIndex"] % n in new and a["begIndex"] != i]
    if sweep is not None and abs(sweep) > 1e-4:
        arcs.append({"begIndex": new[i], "endIndex": new[j], "arcAngle": float(sweep), "fit": True})
    return {**loop, "points": [list(map(float, loop["points"][k])) for k in keep],
            "arcs": sorted(arcs, key=lambda a: a["begIndex"])}


def _forward(loop, closed, i, j, via):
    """(first, last) so that going forward from first to last passes via."""
    def far(a, b):
        K = _span(loop, a, b)
        L = [K] if len(K) < 2 else [np.linspace(p, q, 9) for p, q in zip(K, K[1:])]
        return float(np.linalg.norm(np.vstack(L) - via, axis=1).min())
    if not closed:
        return (i, j) if i < j else (j, i)
    return (i, j) if far(i, j) <= far(j, i) else (j, i)


def runs(ol) -> list[dict]:
    """Runs of facets that may be one curve: [{i, j, dev, rise}], longest first. A question for the person, never applied by
    itself: only they know whether big facets are a coarse curve or a faceted design."""
    loop, closed = ol["loop"], ol["closed"]
    P, n = np.array(loop["points"], float), len(loop["points"])
    if n < 4:
        return []
    arc = {a["begIndex"]: a["arcAngle"] for a in loop["arcs"]}
    X, own = [], []                                          # the outline as corners; long arcs give corners too
    for k in range(n if closed else n - 1):
        X.append(P[k])
        own.append(k)
        if k in arc:
            m = max(2, int(np.ceil(abs(arc[k]) / np.radians(15))))
            c, _ = _arc_centre(P[k], P[(k + 1) % n], arc[k])
            for t in np.arange(1, m) / m * arc[k]:
                R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
                X.append(c + R @ (P[k] - c))
                own.append(None)
    if not closed:
        X.append(P[-1])
        own.append(n - 1)
    X, N = np.array(X), len(X)
    d0, d1 = X - np.roll(X, 1, 0), np.roll(X, -1, 0) - X
    turn = np.arctan2(d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0], (d0 * d1).sum(1))
    if not closed:
        turn[[0, -1]] = np.pi
    soft = np.where(np.abs(turn) <= RUN_TURN, np.sign(turn) * (np.abs(turn) > np.radians(1)), 0).astype(int)
    if soft.all() and len(set(soft)) == 1:
        return []                                            # all of it is one round shape already
    start = next(k for k in range(N) if soft[k] == 0 or soft[k] != soft[k - 1])
    found, k = [], 0
    while k < N:
        a = (start + k) % N
        if soft[a] == 0:
            k += 1
            continue
        e = k
        while e + 1 < N and soft[(start + e + 1) % N] == soft[a]:
            e += 1
        ids = [(start + q) % N for q in range(k - 1, e + 2)]        # the run and the corner on each side of it
        ends = [q for q, t in enumerate(ids) if own[t] is not None]
        best = None
        for x in ends:
            for y in ends:
                if y - x < 3 or own[ids[x]] == own[ids[y]]:
                    continue
                i, j = own[ids[x]], own[ids[y]]
                if (j - i) % n < 2:                          # one edge: a single arc or line already
                    continue
                K = X[[ids[q] for q in range(x, y + 1)]]
                s, rise, dev = fit_arc(K)
                ch = float(np.hypot(*(K[-1] - K[0])))
                size = float(np.linalg.norm(np.diff(K, axis=0), axis=1).sum())
                C = np.array([P[(i + q) % n] for q in range((j - i) % n + 1)])
                flat = [(a, b) for q, (a, b) in enumerate(zip(C, C[1:])) if (i + q) % n not in arc]
                straight = [float(np.hypot(*(b - a))) for a, b in flat]
                mid = _off(np.array([(a + b) / 2 for a, b in flat]), K[0], K[-1], s) if flat else 0.0
                if size < RUN_MIN or max(straight, default=0) > RUN_FACET * size:
                    continue
                if max(dev, mid) <= max(RUN_DEV[0], RUN_DEV[1] * ch) and rise > 2 * dev and (best is None or size > best["size"]):
                    best = {"i": i, "j": j, "dev": dev, "rise": rise, "size": size}
        if best:
            found.append(best)
        k = e + 1
    return sorted(found, key=lambda r: -r["size"])


# ------------------------------------------------------------------ apply
def _near(loop, p, tol):
    d = np.linalg.norm(np.array(loop["points"], float) - p, axis=1)
    i = int(np.argmin(d))
    return i if d[i] <= tol else None


def curve(w, body, c) -> tuple[bool, str]:
    """One curve intent on a reading (changed in place)."""
    tol = MIRROR if c.get("mirror") else ANCHOR
    ends = np.array([c["from"], c["to"]], float)
    for ol in outlines(w, body):
        n = np.cross(ol["e1"], ol["e2"])
        slack = tol + float(np.linalg.norm(ol["depth"]))
        if np.abs((ends - ol["o"]) @ n).max() > slack:
            continue
        a, b, via = _to2(ol, [c["from"], c["to"], c["via"]])
        loop = {**ol["loop"], "points": [list(p) for p in ol["loop"]["points"]]}
        i, j = _near(loop, a, tol), _near(loop, b, tol)
        if i is None or j is None or i == j:
            continue
        i2, j2 = _forward(loop, ol["closed"], i, j, via)
        K = _span(loop, i2, j2)
        if c.get("mirror"):                                  # the other half ends exactly opposite
            loop["points"][i], loop["points"][j] = a.tolist(), b.tolist()
            K[0], K[-1] = loop["points"][i2], loop["points"][j2]
        if c["as"] == "line":
            sweep, dev = None, _off(K, K[0], K[-1], 0.0)
        else:
            out = 1.0 if not ol["closed"] or _signed_area(loop["points"]) > 0 else -1.0       # away from the inside
            sweep, _, dev = fit_arc(K, c.get("bulge"), out)
        _write_back(w, body, ol, {int(ol["id"].split(".")[1]): set_span(loop, i2, j2, sweep)})
        return True, (f"one arc, {abs(np.degrees(sweep)):.0f} deg" if sweep is not None else "straight") + \
            f", at most {dev * 1000:.1f} mm from the source corners"
    return False, f"{c['as']}: no outline of this reading has corners at both ends"


def set_profile(w, body, pr) -> tuple[bool, str]:
    """The person's cross-section on a reading (changed in place)."""
    M = members(w, body)
    tool, q, part, V, _ = M[0]
    if len(M) > 1 or tool != pr.get("on"):
        return False, f"profile: it was drawn for a {pr.get('on')}, and this part is now {' + '.join(m[0] for m in M)}"
    P = np.array(pr["points"], float).reshape(-1, 2)
    arcs = [{k: a[k] for k in ("begIndex", "endIndex", "arcAngle")} for a in pr["arcs"]]
    D = _dense(P, arcs)
    if len(P) < 3 or not Polygon(D).is_valid or np.ptp(D, 0).min() < 1e-4 or _signed_area(D) <= 0:
        return False, "profile: its outline crosses itself or has no area"
    sec = {"points": P.tolist(), "arcs": arcs}
    if tool == "WALL":
        q = as_path(q, part, V, body.get("meta", {}).get("group_center"))
        q["profile"] = {**sec, "id": (q.get("profile") or {}).get("id"), "drawn": True}
        if D.max(0).min() < 1e-4:
            return False, "profile: all of it lies behind the reference line or below the foot of the Wall"
        q["thickness"], q["height"] = map(float, D.max(0))
        w["params"] = q
        if w.get("part") is not None:
            w["part"] = replace(w["part"], params=q)
    else:
        q["revise"] = [o for o in q.get("revise") or [] if o["op"] != "profile"] + [{"op": "profile", "elem": "beam", "loops": [sec]}]
    return True, f"profile drawn by hand, {np.ptp(D[:, 0]) * 1000:.0f} x {np.ptp(D[:, 1]) * 1000:.0f} mm"


def set_shape(w, body, sh) -> tuple[bool, str]:
    """The outlines as the person edited them, on a reading (changed in place)."""
    ols, by_member = {o["id"]: o for o in outlines(w, body)}, {}
    for i, s in sh.items():
        ol = ols.get(i)
        if ol is None or ol["tool"] != s["tool"] or max(np.abs(np.array(s[e]) - ol[e]).max() for e in ("e1", "e2")) > 1e-4:
            return False, f"shape: it was edited on a {s['tool'].capitalize()}, and this part is not read that way now"
        lp = {"points": [list(map(float, p)) for p in s["points"]],
              "arcs": [{**{k: a[k] for k in ("begIndex", "endIndex", "arcAngle")}, "fit": True} for a in s["arcs"]]} if "points" in s else ol["loop"]
        D = _dense(lp["points"], lp["arcs"], closed=ol["closed"])
        if np.linalg.norm(s["depth"]) < 1e-4 or (ol["closed"] and (not Polygon(D).is_valid or Polygon(D).area < 1e-7)) \
                or (not ol["closed"] and len(D) < 2):
            return False, "shape: its outline crosses itself or has no size"
        by_member.setdefault(i.split(".")[0], []).append((i, s, lp))
    for m, S in by_member.items():
        i, s, _ = S[0]
        _write_back(w, body, ols[i], {int(i.split(".")[1]): lp for i, _, lp in S}, s["o"], s["depth"], s.get("t"))
    return True, f"shape edited by hand ({len(sh)} outline{'s' * (len(sh) > 1)})"


def apply(d: dict, choices: list, body: dict, it: dict) -> tuple[dict, list[dict]]:
    """(decision with the person's intent, notes). The engine's own decision is not changed."""
    k, notes = d["part"], []
    note = lambda ok, what: notes.append({"part": k, "ok": ok, "what": what})
    w = d["winner"]
    tool = it.get("tool")
    if tool in ("SKIP", "MORPH"):
        w = {"tool": tool, "params": {}, "geon": "left out" if tool == "SKIP" else "exact body", "source": "intent"}
        note(True, "left out" if tool == "SKIP" else "kept as its exact body (Morph)")
    elif tool:
        hit = next((c for c in choices if c["sig"] == list(tool)), None)
        note(hit is not None, f"read as {' + '.join(tool)}" + ("" if hit else ": the engine has no such reading"))
        w = hit or w
    if w["tool"] not in ("SKIP", "MORPH", "OBJECT"):
        w = copy.deepcopy(w)
        for c in it.get("curves", []):
            note(*curve(w, body, c))
        if it.get("profile"):
            note(*set_profile(w, body, it["profile"]))
        if it.get("shape"):
            note(*set_shape(w, body, it["shape"]))
    elif it.get("curves") or it.get("shape"):
        note(False, f"{len(it.get('curves') or it['shape'])} edited outline(s): a {w['tool']} has no outline")
    if it.get("note"):
        note(True, f"note: {it['note']}")
    act = "skip" if w["tool"] == "SKIP" else "build" if all(n["ok"] for n in notes) else "ask"
    if not (tool or it.get("curves") or it.get("profile") or it.get("shape")):                       # a note alone decides nothing
        act = d["action"]
    return {**d, "winner": w, "action": act, "intent": notes,
            "why": [*d["why"], *(f"intent: {n['what']}" for n in notes)]}, notes


def apply_all(r: dict, intent: dict | None) -> tuple[list[dict], list[dict]]:
    """The decisions of a read() with every intent laid over them, and what happened to each intent."""
    parts, out, notes = dict((intent or {}).get("parts", {})), [], []
    bodies = bodies_of(r["data"])
    for d in r["decisions"]:
        it = parts.pop(str(d["part"]), None)
        if it and set(it) - {"key"}:
            if it.get("key") not in (None, r["keys"][d["part"]]):
                n = [{"part": d["part"], "ok": False, "what": "the object changed: this part is not the one that was annotated"}]
            else:
                d, n = apply(d, r["choices"].get(d["part"], []), bodies[d["part"]], it)
            notes += n
        out.append(d)
    notes += [{"part": int(k), "ok": False, "what": "no such part"} for k in parts]
    return out, notes
