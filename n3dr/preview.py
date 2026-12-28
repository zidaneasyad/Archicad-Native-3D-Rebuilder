"""What the 3D preview page (n3dr/preview.html) draws: only what Archicad will get. Every reading the engine kept per part, the
outlines a person may reshape and the runs of facets worth asking about. Lengths in metres, relative to the object's lowest
corner ("lo"); the page adds lo back when it writes an intent."""
from __future__ import annotations

import base64

import numpy as np
import shapely
from shapely.geometry import Polygon

from .classify import bodies_of
from .engine import intent as I
from .engine.judge import _dense, member_prisms
from .engine.section import as_path

LIGHT = 3000                             # triangles: a heavier Morph is drawn thinned
TWIN = 0.002                             # m: parts this equal in size get the same intent


def _b64(a, t):
    return base64.b64encode(np.asarray(a, t).tobytes()).decode("ascii")


def _pack(V, T, E):
    return {"v": _b64(V, "<f4"), "t": _b64(T, "<u4"), "e": _b64(E, "<u4")}


def _tri_poly(P3):
    """Triangles (corner numbers) of one flat polygon in space; concave ones are cut properly."""
    n = np.cross(P3 - P3[0], np.roll(P3, -1, 0) - P3[0]).sum(0)
    n /= max(np.linalg.norm(n), 1e-15)
    fan = [(0, i, i + 1) for i in range(1, len(P3) - 1)]
    if len(P3) == 3 or all(np.cross(P3[b] - P3[a], P3[c] - P3[a]) @ n >= -1e-12 for a, b, c in fan):
        return fan
    a = np.eye(3)[int(np.argmin(np.abs(n)))]
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    Q = np.c_[P3 @ u, P3 @ np.cross(n, u)]
    g = Polygon(Q)
    if not g.is_valid:
        return fan
    at = {tuple(q): i for i, q in enumerate(Q.tolist())}
    return [[at[tuple(c)] for c in t.exterior.coords[:3]] for t in shapely.constrained_delaunay_triangles(g).geoms]


def morph_mesh(body, lo):
    """A Morph is the source mesh itself. The page gets it whole when it is light, else a stand-in with its corners pulled
    together on a grid: only this drawing is thinned, never the Morph that gets built."""
    V = np.array([[q["x"], q["y"], q["z"]] for q in body["vertices"]], float).reshape(-1, 3) - lo
    T = np.array([[ids[a] for a in t] for ids in (p["vertexIds"] for p in body.get("polygons", [])) if len(ids) > 2
                  for t in (_tri_poly(V[ids]) if len(ids) > 3 else [(0, 1, 2)])], int).reshape(-1, 3)
    v, t, grid = V, T, 96
    while len(t) > LIGHT and grid > 2:
        _, first, to = np.unique(np.floor((V - V.min(0)) / (np.ptp(V, 0).max() / grid)), axis=0, return_index=True, return_inverse=True)
        v, t = V[first], np.unique(np.sort(to.reshape(-1)[T], 1), axis=0)
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2])]
        grid = grid * 3 // 4
    used, t = np.unique(t, return_inverse=True)
    return _pack(v[used], t.reshape(-1, 3), [])


def _prism(p, lo):
    """(vertices, triangles, edges) of one prism; edges along its length only at real corners, so an arc reads as smooth."""
    g = Polygon(p["outer"], p["holes"])
    if not g.is_valid:
        g = max(getattr(g.buffer(0), "geoms", [g.buffer(0)]), key=lambda q: q.area)
    g = g.simplify(5e-5)
    rings = [np.array(r.coords)[:-1] for r in (g.exterior, *g.interiors)]
    P = np.vstack(rings)
    n, at = len(P), {tuple(q): i for i, q in enumerate(P.tolist())}
    base = p["o"] + P[:, :1] * p["e1"] + P[:, 1:] * p["e2"] - lo
    T, E, s = [], [], 0
    for t in shapely.constrained_delaunay_triangles(g).geoms:
        a, b, c = (at[tuple(q)] for q in t.exterior.coords[:3])
        T += [(a, b, c), (a + n, b + n, c + n)]
    for R in rings:
        d0, d1 = R - np.roll(R, 1, 0), np.roll(R, -1, 0) - R
        hard = np.abs(np.arctan2(d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0], (d0 * d1).sum(1))) > np.radians(12)
        for i in range(len(R)):
            a, b = s + i, s + (i + 1) % len(R)
            T += [(a, b, b + n), (a, b + n, a + n)]
            E += [(a, b), (a + n, b + n)] + ([(a, a + n)] if hard[i] else [])
        s += len(R)
    return np.vstack([base + p["d"] * p["l0"], base + p["d"] * p["l1"]]), np.array(T), np.array(E)


def _loft(ps, lo):
    """A leaning or tapered Column is measured in thin slices (its outline at the middle of each); it is one element, so it is
    drawn as one: first outline to last. None when the slices do not run straight."""
    if len(ps) < 3 or len({len(p["outer"]) for p in ps}) > 1 or any(p["holes"] for p in ps) \
            or any(abs(a["l1"] - b["l0"]) > 1e-6 or not np.allclose(a["d"], b["d"]) for a, b in zip(ps, ps[1:])):
        return None
    R = np.array([np.asarray(p["outer"], float)[:, :2] for p in ps])
    z = np.array([(p["l0"] + p["l1"]) / 2 for p in ps])
    at = lambda q: R[0] + (R[-1] - R[0]) * (q - z[0]) / (z[-1] - z[0])
    if max(np.abs(at(q) - r).max() for q, r in zip(z, R)) > 5e-4:
        return None
    p, m, i = ps[0], R.shape[1], np.arange(R.shape[1])
    j = (i + 1) % m
    V = np.vstack([p["o"] + at(q)[:, :1] * p["e1"] + at(q)[:, 1:] * p["e2"] + p["d"] * q - lo for q in (ps[0]["l0"], ps[-1]["l1"])])
    fan = np.c_[np.zeros(m - 2, int), i[1:-1], i[2:]]
    return V, np.vstack([fan, fan + m, np.c_[i, j, j + m], np.c_[i, j + m, i + m]]), np.vstack([np.c_[i, j], np.c_[i, j] + m])


def _prisms_mesh(prisms, lo):
    one = _loft(prisms, lo)
    if one:
        return _pack(*one)
    V, T, E, n = [np.zeros((0, 3))], [np.zeros((0, 3), int)], [np.zeros((0, 2), int)], 0
    for p in prisms:
        v, t, e = _prism(p, lo)
        V, T, E, n = V + [v], T + [t + n], E + [e + n], n + len(v)
    return _pack(np.vstack(V), np.vstack(T), np.vstack(E))


# ------------------------------------------------------------------ readings
def _r(a, k=6):
    return np.round(np.asarray(a, float), k).tolist()


def _outline(ol, tool, q, lo):
    """An outline the page can reshape and turn into a solid by itself (engine/intent.py does the same for the build)."""
    lp, j = ol["loop"], int(ol["id"].split(".")[1])
    out = {"id": ol["id"], "tool": tool, "closed": ol["closed"], "o": _r(ol["o"] - lo), "e1": _r(ol["e1"]), "e2": _r(ol["e2"]),
           "depth": _r(ol["depth"]), "points": _r(lp["points"]), "arcs": [{k: a[k] for k in ("begIndex", "endIndex", "arcAngle")}
                                                                          for a in lp["arcs"]], "role": "outer"}
    if tool == "SHELL":
        con = next((o for o in q.get("revise") or [] if o["op"] == "shell_contour"), {"loops": [lp]})
        n = len(con["loops"])
        out["role"] = "outer" if j == 0 else "hole" if j < n else "pocket"
        if j >= n:
            h = con["pockets"][j - n]
            out["pocket"] = {"near": h["side"] == "near", "depth": float(h["depth"])}
    elif tool == "SLAB":
        og = ol["o"][:2]
        out["fixed"] = [_r(np.asarray(h, float)[:, :2] - og) for h in
                        [*(q.get("holes") or []), *(x["loop"] for o in q.get("revise") or [] if o["op"] == "openings" for x in o["openings"])]]
    elif tool == "WALL":
        out["wall"] = {"t": ol["t"], "outside": ol["outside"]}
    if tool in ("BEAM", "COLUMN") and q.get("section") == "circle":
        out["round"] = True
    out["runs"] = []
    for r in I.runs(ol):
        K = I._span(lp, r["i"], r["j"])
        D = _dense([K[0], K[-1]], [{"begIndex": 0, "endIndex": 1, "arcAngle": I.fit_arc(K)[0]}], closed=False)
        at = lambda p: _r(I.to3(ol, p)[0] - lo)
        out["runs"].append({"from": at(K[0]), "to": at(K[-1]), "via": at(K[len(K) // 2]), "dev": round(r["dev"], 5),
                            "facets": (r["j"] - r["i"]) % len(lp["points"]), "mid": at(D[len(D) // 2])})
    return out


def _section(tool, q, part, V, body, lo):
    """(cross-section, the line it runs along) of a Wall or a Beam whose section a person may draw anew, else None. The page
    carries one along the other by itself; engine/intent.set_profile does the same for the build."""
    if q.get("operator") or any(o["op"] not in ("wall_arcs", "profile") for o in q.get("revise") or []):
        return None
    if tool == "WALL":
        q = as_path(q, part, V, body.get("meta", {}).get("group_center"))
        if q.get("ref") != "Outside":
            return None
        t, h, pr = float(q["thickness"]), float(q["height"]), q.get("profile")
        box = [[0, 0], [t, 0], [t, h], [0, h]]
        o, path = [*np.array(q["origin"], float)[:2], float(q["z0"])], q["path"]
    elif tool == "BEAM" and q.get("section") != "circle":
        a = np.array(q.get("axis") or part.axes[2], float)[:2]
        a /= np.linalg.norm(a)
        c, n = np.array(part.center, float), np.array([-a[1], a[0]])
        L = float(np.ptp((V[:, :2] - c[:2]) @ a))
        t, h = float(np.ptp(V[:, :2] @ n)) / 2, float(np.ptp(V[:, 2])) / 2
        op = next((o for o in q.get("revise") or [] if o["op"] == "profile"), None)
        if op and len(op["loops"]) > 1:
            return None
        pr, box = op and op["loops"][0], [[-t, -h], [t, -h], [t, h], [-t, h]]
        o, path = [*(c[:2] - a * L / 2), c[2]], {"points": [[0, 0], (a * L).tolist()], "arcs": []}
    else:
        return None
    arcs = lambda A: [{k: a[k] for k in ("begIndex", "endIndex", "arcAngle")} for a in A]
    return {"on": tool, "id": (pr or {}).get("id"), "name": (pr or {}).get("name"), "custom": bool(pr), "points": _r(pr["points"] if pr else box),
            "arcs": arcs(pr["arcs"]) if pr else []}, \
        {"o": _r(np.array(o, float) - lo), "points": _r(np.array(path["points"], float)[:, :2]), "arcs": arcs(path["arcs"]),
         "closed": bool(path.get("closed"))}


def _reading(w, body, lo):
    ols = I.outlines(w, body)
    mem, M = [], I.members(w, body)
    for m, (tool, q, part, V, virtual) in enumerate(M):
        sec = _section(tool, q, part, V, body, lo) if len(M) == 1 else None
        drawn = sec and sec[0]["custom"] and tool == "WALL"        # the page makes this solid itself, with clean corners
        mem.append({"tool": tool, "cut": bool(q.get("operator")), **(dict(zip(("sec", "run"), sec)) if sec else {}),
                    **({} if drawn else _prisms_mesh(member_prisms(tool, q, part, V, virtual)[0], lo)),
                    "outlines": [_outline(o, tool, q, lo) for o in ols if o["id"].split(".")[0] == str(m)]})
    sc = w.get("score") or {}
    return {"sig": w["sig"], "score": sc.get("total"), "how": w.get("geon") or "", "members": mem}


def boxes(data, name) -> dict:
    """Every part as its box: enough to draw while the parts are still being read. The source mesh never goes to the page."""
    A = [np.array([[q["x"], q["y"], q["z"]] for q in b["vertices"]], float).reshape(-1, 3) for b in bodies_of(data)]
    lo, hi = np.min([a.min(0) for a in A], 0), np.max([a.max(0) for a in A], 0)
    return {"name": name, "lo": lo.tolist(), "size": (hi - lo).tolist(), "read": False,
            "parts": [{"id": k, "lo": _r(a.min(0) - lo), "hi": _r(a.max(0) - lo)} for k, a in enumerate(A)]}


def scene(r: dict, name: str, raw: dict, ids: dict | None = None) -> dict:
    """boxes() plus everything the engine read. ids: {part: element ID in Archicad}."""
    out = boxes(raw, name)
    lo, bodies = np.array(out["lo"]), bodies_of(r["data"])
    dims = {}
    for d in r["decisions"]:
        k, p = d["part"], out["parts"][d["part"]]
        w = d["winner"]
        p["source"] = {a: (bodies[k].get("source") or {}).get(a) for a in ("type", "id")} if bodies[k].get("source") else None
        p.update(key=r["keys"][k], tool=w["tool"], action=d["action"], confidence=d["confidence"], element=(ids or {}).get(k),
                 why=w.get("geon") or "", readings=[])
        for c in r["choices"].get(k, []):
            if c["tool"] in ("MORPH", "SKIP", "OBJECT"):         # always on offer: an exact body, or nothing
                if not p["readings"]:
                    p["morph"] = True                            # ... and here the engine's own answer
                continue
            try:
                p["readings"].append(_reading(c, bodies[k], lo))
            except Exception as e:
                p.setdefault("undrawn", []).append(f"{c['tool']}: {e!r}")
        if w["tool"] == "MORPH":
            p["mesh"] = morph_mesh(bodies[k], lo)
        best = r["choices"].get(k)
        dims[k] = (tuple(best[0]["sig"]) if best else (), np.array(p["hi"]) - np.array(p["lo"]))
    for k, (sig, size) in dims.items():
        out["parts"][k]["twins"] = [j for j, (s2, z2) in dims.items() if j != k and sig and s2 == sig and np.abs(z2 - size).max() <= TWIN]
    out["read"] = True
    return out
