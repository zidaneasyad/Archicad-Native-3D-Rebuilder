"""Coverage check: no source part may disappear without a word, and no element may reach far beyond the part it stands for.

check(data, decisions, report, writer, items, solids, joined) looks at every source part of a plan:
  status   built    at least one element of its own is planned
           merged   another part's element stands for it (a joined run, a handle bar, an Opening)
           dropped  nothing stands for it (with the rule's reason)
  p95_mm   95 % of its surface is this close to the surface of the planned WHOLE object (native prisms, SEO operator
           prisms, Morph meshes). Point-to-triangle distances (to the nearest candidates: within 0.5 mm of testing every
           triangle), so the sample spacing is never counted as error.
A dropped part that is bigger than MISS and further than MISS from everything planned is an error of the engine: its
decision becomes "flag". Scene props (A15), mesh debris (A9) and what a person left out stay dropped and are only listed.
  extra_mm its elements stick this far out of its own box (of all its parts for a joined run). More than EXTRA: "build"
           becomes "flag" (A33). The distances above only look from the part to the plan, so a giant disc covers an armrest.
No judging happens here and no Archicad is called.
"""
from __future__ import annotations

import re
import time

import numpy as np
import shapely
from shapely.geometry import Polygon

from ..classify import bodies_of
from ..nd import KDTree
from .judge import member_prisms

MISS = 0.005                        # m: further than this is not covered; smaller than this is nothing to miss
EXTRA = 0.020                       # m: an element sticks out of its own part at most this much
EXPECTED = ("(A15)", "(A9)")        # reasons that are meant to leave a part out
SPACING = 0.004                     # m: aimed distance between surface samples ...
SAMPLES = (300, 2000)               # ... within these counts per part
EDGE = (0.015, 0.060)               # m: planned triangles are split to this longest edge (by the size of the object)
NEAR = (24, 192)                    # candidate triangles per sample: first pass, second pass for the doubtful ones
NATIVE = ("SLAB", "WALL", "SHELL", "COLUMN", "BEAM")


def _mesh(body):
    """(n, 3, 3) triangles of a body."""
    V = np.array([[q["x"], q["y"], q["z"]] for q in body["vertices"]], float).reshape(-1, 3)
    T = [(i[0], i[q], i[q + 1]) for i in (p["vertexIds"] for p in body.get("polygons", [])) for q in range(1, len(i) - 1)]
    return V[np.array(T, int).reshape(-1, 3)]


def _prism_mesh(p):
    """(n, 3, 3) triangles of a prism's surface: two caps and the walls of every ring."""
    g = Polygon(p["outer"], p["holes"])
    if not g.is_valid:
        g = g.buffer(0)
    at = lambda uv, l: p["o"] + uv[..., :1] * p["e1"] + uv[..., 1:2] * p["e2"] + l * p["d"]
    out = []
    for q in getattr(g, "geoms", [g]):
        if q.geom_type != "Polygon" or q.is_empty:
            continue
        cap = [np.array(t.exterior.coords)[:3] for t in shapely.constrained_delaunay_triangles(q).geoms]
        if cap:
            out += [at(np.array(cap), p["l0"]), at(np.array(cap), p["l1"])]
        for ring in (q.exterior, *q.interiors):
            c = np.array(ring.coords)
            a, b = c[:-1], c[1:]
            a0, b0, a1, b1 = at(a, p["l0"]), at(b, p["l0"]), at(a, p["l1"]), at(b, p["l1"])
            out += [np.stack([a0, b0, b1], 1), np.stack([a0, b1, a1], 1)]
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def _split(T, edge):
    """Triangles bisected at their longest edge until none is longer than edge."""
    done = []
    while len(T):
        L = np.linalg.norm(T - np.roll(T, -1, axis=1), axis=2)       # edges 01, 12, 20
        big = L.max(1) > edge
        done.append(T[~big])
        T, i = T[big], L[big].argmax(1)
        r = np.arange(len(T))
        a, b, c = T[r, i], T[r, (i + 1) % 3], T[r, (i + 2) % 3]
        m = (a + b) / 2
        T = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
    return np.concatenate(done) if done else np.zeros((0, 3, 3))


def _dist(P, T):
    """Distance of points P (n, 3) to triangles T (n, k, 3, 3): the smallest of the k, per point."""
    P = P[:, None, :]
    a, b, c = T[:, :, 0], T[:, :, 1], T[:, :, 2]
    dot = lambda x, y: np.einsum("...i,...i->...", x, y)

    def seg(a, b):
        d = b - a
        t = np.clip(dot(P - a, d) / np.maximum(dot(d, d), 1e-18), 0, 1)
        return np.linalg.norm(P - a - t[..., None] * d, axis=-1)
    edge = np.minimum(np.minimum(seg(a, b), seg(b, c)), seg(c, a))
    n = np.cross(b - a, c - a)
    nn = dot(n, n)
    inside = (nn > 1e-18) & (dot(np.cross(b - a, P - a), n) >= 0) & (dot(np.cross(c - b, P - b), n) >= 0) \
        & (dot(np.cross(a - c, P - c), n) >= 0)
    plane = np.abs(dot(P - a, n)) / np.sqrt(np.maximum(nn, 1e-18))
    return np.where(inside, plane, edge).min(1)


class _Surface:
    """Distance from points to the surface made of triangles T."""

    def __init__(self, T):
        area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum() / 2
        self.edge = float(np.clip(np.sqrt(area / 1.2e5), *EDGE))
        self.T = _split(T, self.edge)
        self.tree = KDTree(self.T.mean(1)) if len(self.T) else None

    def distance(self, P):
        if self.tree is None:
            return np.full(len(P), np.inf)

        def near(X, k):
            k = min(k, len(self.T))
            d, i = self.tree._t.query(np.ascontiguousarray(X, np.float64), k=k)     # (nd.KDTree gives the first only)
            d, i = np.reshape(d, (len(X), k)), np.reshape(i, (len(X), k)).astype(int)
            out = np.concatenate([_dist(X[s:s + 4000], self.T[i[s:s + 4000]]) for s in range(0, len(X), 4000)])
            sure = (k == len(self.T)) | (d[:, -1] - 2 * self.edge / 3 >= out)       # no nearer one can be left
            return out, sure
        out, sure = near(P, NEAR[0])
        doubt = ~sure & (out > 0.0005)
        if doubt.any():
            out[doubt] = near(P[doubt], NEAR[1])[0]
        return out


def _samples(body):
    """Points spread evenly by area over a body's surface (the same every run); its vertices when it has no area."""
    T = _mesh(body)
    A = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2 if len(T) else np.zeros(0)
    if A.sum() <= 0:
        return np.array([[q["x"], q["y"], q["z"]] for q in body["vertices"]], float).reshape(-1, 3)
    n = int(np.clip(A.sum() / SPACING ** 2, *SAMPLES))
    i = np.arange(n) + 0.5
    t = np.minimum(np.searchsorted(np.cumsum(A), i / n * A.sum()), len(T) - 1)
    u, v = (i * 0.7548776662) % 1.0, (i * 0.5698402910) % 1.0                # R2 sequence
    s = np.sqrt(u)
    w = np.c_[1 - s, s * (1 - v), s * v]
    return np.einsum("ij,ijk->ik", w, T[t])


def _elements(w, items):
    """[(element index, tool)] per element of the plan: the pass-1 payloads, plus the arc walls of pass 2 (a path that is
    only arcs has no pass-1 wall at all)."""
    out = [(k, tool) for tool, lst in items.items() for k, _ in lst]
    for k, p in enumerate(w.parts):
        if p.tool == "WALL" and any(o["op"] == "wall_arcs" for o in p.params.get("revise", [])):
            out += [(k, "WALL")] * len(w.pending.get(k, {}).get("arcs", []))
    return out


def _planned(w, items, solids, log):
    """(triangles of the planned object, elements that could not be measured)."""
    kinds = dict(_elements(w, items))
    tris, blind = [], []
    for k, tool in kinds.items():
        b, p = w.bodies[k], w.parts[k]
        if (p.params.get("operator") or {}).get("row") is not None:
            continue                                     # A31: the ribs are already measured as the cutters leave them
        if tool == "MORPH":
            tris.append(_mesh(b))
            continue
        if tool not in NATIVE:
            continue
        prisms = solids.get(k)
        if not prisms and p.params.get("operator"):       # an SEO operator makes the faces of the cut it leaves
            try:
                V = np.array([[q["x"], q["y"], q["z"]] for q in b["vertices"]], float)
                prisms = member_prisms(p.tool, p.params, p, V, "src" in b.get("meta", {}))[0]
            except Exception as e:
                log(f"  coverage: {w._id(k)} has no solid: {e!r}")
        if prisms:
            tris += [_prism_mesh(q) for q in prisms]
        else:
            blind.append(k)
    return (np.concatenate(tris) if tris else np.zeros((0, 3, 3))), blind


def check(data, decisions, report, w, items, solids, joined=(), log=print) -> dict:
    """{parts, built, merged, dropped, missing [part], unmeasured [element], by_part {part: row}, seconds}. The decision of
    a missing part is changed in place to "flag"."""
    t0 = time.time()
    order = report["order"]
    src = bodies_of(data)                                  # the parts as the engine read them (buried ends cut off)
    src_of = lambda k: order[w.bodies[k].get("meta", {}).get("src", k)]
    T, blind = _planned(w, items, solids, log)
    surface = _Surface(T)
    tools: dict[int, dict] = {}
    for k, tool in _elements(w, items):
        m = tools.setdefault(src_of(k), {})
        m[tool] = m.get(tool, 0) + 1
    into = {src_of(j): (src_of(g["part"]), k_id) for g in joined for k_id in [w._id(g["part"])] for j in g["joined"]}
    first = {}                                             # source part -> its own entry in the lowered list
    for new, old in enumerate(order):
        if old < len(src):
            first[old] = new
    P = [_samples(b) for b in src]
    d = surface.distance(np.concatenate([p for p in P if len(p)])) if any(len(p) for p in P) else np.zeros(0)
    dec = {x["part"]: x for x in decisions}
    rows, at, missing, extra = {}, 0, [], []
    joined_to: dict[int, list[int]] = {}                   # a joined run stands for all its parts
    for j, (g, _) in into.items():
        joined_to.setdefault(g, []).append(j)
    ends: dict[int, list] = {}                             # source part -> corners of its planned elements
    for e, prisms in solids.items():
        for q in prisms:
            o = np.asarray(q["outer"], float)
            base = q["o"] + o[:, :1] * q["e1"] + o[:, 1:2] * q["e2"]
            ends.setdefault(src_of(e), []).extend([base + q["l0"] * q["d"], base + q["l1"] * q["d"]])
    for k, b in enumerate(src):
        n = len(P[k])
        p95 = float(np.percentile(d[at:at + n], 95)) if n else None
        at += n
        V = np.array([[q["x"], q["y"], q["z"]] for q in b["vertices"]], float).reshape(-1, 3)
        size = float(np.ptp(V, axis=0).max()) if len(V) else 0.0
        row = {"status": "built", "p95_mm": None if p95 is None or not np.isfinite(p95) else round(p95 * 1000, 2),
               "size_mm": round(size * 1000, 1)}
        if k in ends:
            own = np.concatenate([V, *(np.array([[q["x"], q["y"], q["z"]] for q in src[j]["vertices"]], float).reshape(-1, 3)
                                       for j in joined_to.get(k, []))])
            E = np.concatenate(ends[k])
            out = float(max((own.min(0) - E.min(0)).max(), (E.max(0) - own.max(0)).max(), 0.0))
            row["extra_mm"] = round(out * 1000, 1)
            if out > EXTRA:
                extra.append(k)
                x, said = dec.get(k), f"its element sticks {out * 1000:.0f} mm out of the part"
                log(f"  EXTRA #{k} ({row['size_mm']} mm): {said}")
                if x:
                    x["action"] = "flag" if x["action"] == "build" else x["action"]
                    x["why"].append(f"coverage: {said} (A33)")
        if k in tools:
            row["tools"] = tools[k]
        else:
            x = dec.get(k)
            reason = w.parts[first[k]].reason if k in first else ""
            reason = reason or (x["winner"].get("geon") if x else None) or "no decision"
            if k in first and w.parts[first[k]].tool in NATIVE:
                reason = f"{w.parts[first[k]].tool} planned, but it gives no element ({reason})"
            m = re.search(r"(?:in bar|cut-out in) #(\d+)", reason)
            if k in into:
                row.update(status="merged", into={"part": into[k][0], "element": into[k][1]}, why=reason)
            elif m and int(m[1]) in tools:
                row.update(status="merged", into={"part": int(m[1])}, why=reason)
            else:
                row.update(status="dropped", why=reason)
                meant = any(e in reason for e in EXPECTED) or (x or {}).get("winner", {}).get("source") == "intent"
                if not meant and size > MISS and n and not (p95 <= MISS):
                    row["missing"] = True
                    missing.append(k)
                    far = "nothing is planned near it" if row["p95_mm"] is None else f"{row['p95_mm']} mm from everything planned"
                    log(f"  MISSING #{k} ({row['size_mm']} mm): {far}; left out as: {reason}")
                    if x:
                        x["action"] = "flag"
                        x["why"].append(f"coverage: this part is missing, {far}")
        rows[k] = row
    count = lambda s: sum(r["status"] == s for r in rows.values())
    return {"parts": len(src), "built": count("built"), "merged": count("merged"), "dropped": count("dropped"),
            "missing": missing, "extra": extra, "unmeasured": [w._id(k) for k in blind], "by_part": rows,
            "seconds": round(time.time() - t0, 1)}
