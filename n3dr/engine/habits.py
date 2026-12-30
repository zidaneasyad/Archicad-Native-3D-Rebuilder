"""A28: readings a person takes that no silhouette rule proposes, because the tool says what the piece IS (2026-12-29).

- a round piece lying on its axis (knob, wheel)                      -> round BEAM
- a lying rod, about as thick as high, however lumpy                 -> plain rectangular BEAM, not a WALL or a SLAB
- posts with rails between them (an H or a ladder of rods)           -> COLUMN per post, BEAM per rail
- a plate with a hole smaller than what is left of it                -> SLAB with the hole, not a ring of WALLs
- a hollow box of which only the skin is drawn                       -> its boards (carcass.py), never one solid SHELL

A29 (2026-12-30, from the blind test on CAD furniture):
- a small U of rods (a handle)                                       -> one member per side: 2 BEAM + COLUMN, or 3 BEAM
- an open C or L of boards standing on edge (a plinth)               -> one WALL per side, not a SLAB with a bite out of it
- an upright board with a hole                                       -> WALL + Opening, not a SHELL

A30 (2026-12-30, from the blind test on a slatted TV stand):
- a thin plain upright strip (a slat)                                -> COLUMN, not a WALL
- a closed block between a board on top and one below                -> WALLs round its outline, as thick as the top board

A32 (2026-12-30, from the blind test on a rocking chair):
- a straight leaning leg or spindle, round but turned                -> one slanted round COLUMN (judge._turned_candidates)

candidates() proposes, the judge scores them like any other reading, prefer() says which one the habit takes.
"""
from __future__ import annotations

import numpy as np

from .. import nd as ndimage
from . import cad

ROUND_MAX = 0.100       # m: a lying round piece up to this wide is a knob or a wheel; bigger ones are read by their outline
ROUND_IOU = 0.93        # its outline and a circle share this much
ROD_RUN = 4.0           # a rod is this many times longer than its section (classify.rod_ratio)
ROD_SQUARE = 2.05       # ... and its section at most this much higher than wide (or the other way): else it is a board
POST_FULL = 0.90        # a post fills this share of the height
RAIL_FULL = 0.75        # a rail fills this share of its own box
PLATE_HOLE = 0.5        # hole / outline area: below this it is a plate with a hole, above it a ring of boards
HANDLE_MAX = 0.40       # m: a bent bar up to this long is a handle
HANDLE_FILL = 0.70      # ... and it fills at most this share of its own box: a bar with ends, not a block
HANDLE_OFF = 0.003      # m: its members (and the boards of a plinth) have to follow it closely
BOARD_MAX = 0.060       # m: an upright board is at most this thick
SLAT_MAX = 0.040        # m: a slat is at most this wide ...
SLAT_MIN = 0.003        # ... at least this thick (else it is a sheet or an edge band)
SLAT_FLAT = 4.0         # ... at most this many times wider than thick
SLAT_FULL = 0.85        # ... and a plain rectangle: a shaped strip (a handle, 0.73) is a WALL with its own profile
SLAT, RING = "upright slat", "closed body between boards"
ROUND, ROD, FRAME, PLATE = "round piece on its side", "lying rod", "posts and rails", "plate with a hole"
HOLED = "upright board with a hole"
TURNED = "turned leg that leans"
TURNED_MIN = 0.060      # m: high
TURNED_ROUND = 0.75     # this share of its cuts is round ...
TURNED_BENT = 0.15      # ... and their centres lie on one line within this share of its thickness
TURNED_TAPER = 0.15     # it narrows from end to end by more than this: a tapered Column
A29 = (HOLED, "a handle", "boards on edge")
A30 = (SLAT, RING)


def is_slat(d, vol):
    """d: the part's extents in its own frame (x, y, up)."""
    s = sorted(d[:2])
    return s[0] >= SLAT_MIN and s[1] <= min(SLAT_MAX, SLAT_FLAT * s[0]) and d[2] >= ROD_RUN * s[1] \
        and vol >= SLAT_FULL * float(np.prod(d))


def few_pieces(P, tol=0.005):
    """A closed outline (many points) as few long straight and curved pieces, each within tol: {"points", "arcs"}.
    A body that a file draws in 60 facets and small arcs is a handful of Walls to a person."""
    P = np.asarray(P, float)
    P = P[::max(1, len(P) // 240)]
    n = len(P)

    def piece(i, j):
        """Sweep (rad, 0 = straight) of the piece through P[i..j], None when nothing fits."""
        Q = P[np.arange(i, j + 1) % n]
        a, c = Q[0], Q[-1] - Q[0]
        L = float(np.hypot(*c))
        if L < 1e-6:
            return None
        nrm = np.array([-c[1], c[0]]) / L
        h = (Q - a) @ nrm
        if np.abs(h).max() <= tol:
            return 0.0
        best = (tol, None)
        for s in np.linspace(0.9, 1.1, 9) * h[np.abs(h).argmax()]:
            r = (L * L / 4 + s * s) / (2 * abs(s))
            e = np.abs(np.linalg.norm(Q - (a + c / 2 + nrm * (s - np.sign(s) * r)), axis=1) - r).max()
            if e <= best[0]:
                best = (e, float(-4 * np.arctan2(2 * s, L)))
        return best[1]
    out = None
    for s0 in range(0, n, max(1, n // 12)):
        i, S = s0, []
        while i < s0 + n:
            lo, hi = i + 1, s0 + n
            while lo < hi:
                m = (lo + hi + 1) // 2
                lo, hi = (m, hi) if piece(i, m) is not None else (lo, m - 1)
            S.append((i % n, piece(i, lo) or 0.0))
            i = lo
        out = S if out is None or len(S) < len(out) else out
    return {"points": [P[i].tolist() for i, _ in out],
            "arcs": [{"begIndex": q, "endIndex": (q + 1) % len(out), "arcAngle": a} for q, (_, a) in enumerate(out) if a]}


def _box(body, frame, lo, hi, k, j):
    """A box given in the part's own frame -> (body, its corners)."""
    from .judge import _piece_body
    C = np.array([[(lo, hi)[(i >> a) & 1][a] for a in range(3)] for i in range(8)], float)
    V = C @ np.stack([frame["x"], frame["y"], frame["z"]]) + np.asarray(frame["o"])
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return _piece_body(body, V, quads, k, j), V


def _beam(body, frame, lo, hi, a, k, j, geon, diameter=None):
    """One BEAM along frame axis a (0, 1) filling the box: (body, corners, reading)."""
    from .judge import _base_part
    pb, V = _box(body, frame, lo, hi, k, j)
    d = np.asarray(hi, float) - lo
    q = {"section": "rect", "axis": np.asarray(frame["xy"[a]]).tolist(), "width": float(d[1 - a]), "height": float(d[2])}
    if diameter:
        q = {"section": "circle", "diameter": float(diameter), "axis": q["axis"]}
    return pb, V, {"members": [("BEAM", q, _base_part(k, V, "BEAM", geon, q, V.mean(0)), False)]}


def _post(body, frame, lo, hi, k, j):
    from .judge import _base_part
    pb, V = _box(body, frame, lo, hi, k, j)
    c, s = V.mean(0)[:2].tolist(), [float(hi[0] - lo[0]), float(hi[1] - lo[1])]
    q = {"section": "rect", "limb": {"yaw": float(np.arctan2(frame["x"][1], frame["x"][0])), "z0": float(V[:, 2].min()),
                                     "z1": float(V[:, 2].max()), "c0": c, "c1": c, "s0": s, "s1": s}}
    return pb, V, {"members": [("COLUMN", q, _base_part(k, V, "COLUMN", FRAME, q), False)]}


def _one(k, piece, geon):
    """One element that stands for the whole part. It keeps its own box: the Writer measures a Beam on its body."""
    from .judge import _assembly
    c = _assembly(k, [piece], "habit", geon)[0]
    c["tool"] = c["members"][0][0]
    return c


def _runs(on):
    e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    return list(zip(e[::2], e[1::2]))


def _frame(k, body, frame, lo, hi, vn, sil):
    """Posts over the full height, rods between them -> COLUMNs + BEAMs. None: not a frame of rods."""
    from .judge import _assembly
    iu = cad.VIEWS[vn][0]
    M, res, L = np.asarray(sil["mask"], bool), sil["res"], np.asarray(sil["lo"], float)
    rows = np.flatnonzero(M.any(1))
    if not len(rows):
        return None
    H = rows[-1] - rows[0] + 1
    at = lambda i, a: L[a] - res / 2 + i * res                    # edge of pixel i
    full = M.sum(0) / H
    posts = [(a, b) for a, b in _runs(full >= 0.5) if b - a >= 3 and full[a:b].max() >= POST_FULL]   # (half: it may lean a little)
    depth = hi[1 - iu] - lo[1 - iu]
    if not 2 <= len(posts) <= 6:
        return None
    pcs = []

    def add(u0, u1, z0, z1, post):
        a, b = np.array(lo, float), np.array(hi, float)
        a[iu], b[iu], a[2], b[2] = u0, u1, z0, z1
        s = sorted([u1 - u0 if post else z1 - z0, depth])
        run = (z1 - z0) if post else (u1 - u0)
        if s[1] > ROD_SQUARE * s[0] or run < ROD_RUN * s[1]:
            return False                                           # a board or a block: no frame of rods
        pcs.append(_post(body, frame, a, b, k, len(pcs)) if post else _beam(body, frame, a, b, iu, k, len(pcs), FRAME))
        return True

    for a, b in posts:
        if not add(at(a, 0), at(b, 0), lo[2], hi[2], True):
            return None
    rails = 0
    if M[:, :posts[0][0]].sum() > 0.1 * M.sum() or M[:, posts[-1][1]:].sum() > 0.1 * M.sum():
        return None                                                # something sticks out beside the frame
    for (_, a), (b, _) in zip(posts, posts[1:]):
        e = (b - a) // 8                                           # clear of the posts' own slope
        gap = M[:, a + e:b - e]
        if not gap.size:
            return None
        lab, n = ndimage.label(gap)
        for i in range(1, n + 1):
            m = lab == i
            if m.sum() < 0.02 * gap.size:
                continue
            if not (m[:, 0].any() and m[:, -1].any()):
                continue                                           # a swelling of a post, not a rail
            z = np.flatnonzero(m.any(1))
            z0, z1 = z[0], z[-1] + 1
            hgt = np.median(m.sum(0))                              # a rail that sags or leans a little keeps its own height
            if hgt < RAIL_FULL * (z1 - z0):
                return None
            if not add(at(a, 0), at(b, 0), at(z0, 1), at(z1, 1), False):
                return None
            rails += 1
    if not rails:
        return None
    return _assembly(k, pcs, "habit", f"{FRAME}: {len(posts)} COLUMN + {rails} BEAM")[0]


def candidates(k, body, V, frame, outl, sils, vol=0.0):
    F = cad.to_frame(V, frame)
    lo, hi = F.min(0), F.max(0)
    d = hi - lo
    out = []
    a = int(np.argmax(d[:2]))                                      # the longer way it lies
    s = sorted([d[1 - a], d[2]])
    if d[a] >= ROD_RUN * s[1] and s[1] <= ROD_SQUARE * s[0]:
        out.append(_one(k, _beam(body, frame, lo, hi, a, k, 0, ROD), f"{ROD}, {1000 * d[a]:.0f} long -> BEAM"))
    if is_slat(d, vol):
        out.append(_one(k, _post(body, frame, lo, hi, k, 0), f"{SLAT}, {1000 * min(d[:2]):.0f} x {1000 * max(d[:2]):.0f} -> COLUMN"))
    for vn in ("FRONT", "SIDE"):
        iu = cad.VIEWS[vn][0]
        w, h = d[iu], d[2]
        D = max(w, h)
        if D <= ROUND_MAX and min(w, h) >= 0.88 * D:
            m = np.asarray(sils[vn]["mask"], bool)
            r, c = np.nonzero(m)
            if len(r):
                cy, cx = (r.min() + r.max()) / 2, (c.min() + c.max()) / 2
                Y, X = np.ogrid[:m.shape[0], :m.shape[1]]
                R = np.sqrt(m.sum() / np.pi)                       # a polygon standing for a circle: same area
                disc = (Y - cy) ** 2 + (X - cx) ** 2 <= R * R
                if (disc & m).sum() >= ROUND_IOU * (disc | m).sum():
                    out.append(_one(k, _beam(body, frame, lo, hi, 1 - iu, k, 0, ROUND, 2 * R * sils[vn]["res"]),
                                    f"{ROUND}, {2000 * R * sils[vn]['res']:.0f} mm -> round BEAM"))
        c = _frame(k, body, frame, lo, hi, vn, sils[vn])
        if c is not None:
            out.append(c)
    return out


def holed_boards(k, V, frame, outl):
    """A29: a plain upright board with round or square holes through it -> WALL + Openings."""
    from shapely.geometry import Polygon
    from ..openings import cut, size
    from .judge import _base_part, _cand
    F = cad.to_frame(V, frame)
    lo, hi = F.min(0), F.max(0)
    d = hi - lo
    R = np.stack([frame["x"], frame["y"], frame["z"]])
    out = []
    for vn in ("FRONT", "SIDE"):
        iu, items = cad.VIEWS[vn][0], outl[vn]
        t = float(d[1 - iu])
        if len(items) != 1 or not items[0]["holes"] or t > BOARD_MAX or min(d[iu], d[2]) < 3 * t:
            continue
        ring = lambda loop: np.asarray(cad.sample_loop(loop), float)[:, :2]
        outer = Polygon(ring(items[0]["outer"])).buffer(0)
        holes = [ring(h) for h in items[0]["holes"]]
        if outer.area < 0.98 * d[iu] * d[2] or sum(Polygon(h).area for h in holes) > PLATE_HOLE * outer.area:
            continue
        cuts = [cut(h) for h in holes]
        if any(not (c["round"] or Polygon(c["loop"]).area > 0.95 * np.prod(size(c)[1:])) for c in cuts):
            continue                                               # some other shape: an Opening cannot cut it
        ops = []
        for c in cuts:
            (u, z), w, h = size(c)
            P = (lo + hi) / 2
            P[iu], P[2] = u, z
            ops.append({"point": (P @ R + np.asarray(frame["o"])).tolist(), "shape": "Circular" if c["round"] else "Rectangular",
                        "width": w, "height": w if c["round"] else h, "why": f"hole {1000 * w:.0f}x{1000 * h:.0f}"})
        q = {"direction": np.asarray(frame["xy"[iu]]).tolist(), "thickness": t, "revise": [{"op": "wall_openings", "openings": ops}]}
        P = _base_part(k, V, "WALL", HOLED, q, ((lo + hi) / 2) @ R + np.asarray(frame["o"]))
        out.append(_cand("habit", f"{HOLED} -> WALL + {len(ops)} Opening", [("WALL", q, P, False)], k, part=P))
    return out


def plate_with_hole(items):
    """Plan outlines: a plate whose holes take less than PLATE_HOLE of it."""
    from shapely.geometry import Polygon
    if len(items) != 1 or not items[0]["holes"]:
        return False
    A = lambda loop: Polygon(np.asarray(cad.sample_loop(loop), float)[:, :2]).buffer(0).area
    return sum(map(A, items[0]["holes"])) < PLATE_HOLE * A(items[0]["outer"])


def prefer(scored, off, tiny, fills, plate, ext=None, vol=0.0):
    """(reading a person takes instead of scored[0], why) or (None, None). off(c) -> (95 %, 99.5 %, back) in m."""
    from .judge import ONE_OFF, ONE_STEP, TINY_ROUND
    best = scored[0]
    of = lambda word: next((c for c in scored if c["source"] == "habit" and c["geon"].startswith(word)), None)
    mm = lambda x: f"{1000 * x:.1f} mm off"
    single = len(best["members"]) == 1
    c = next((c for c in scored if c["geon"].startswith(RING)), None)
    if c is not None:                                              # A30
        return c, f"{RING}: Walls round it, {1000 * c['members'][0][1]['thickness']:.0f} mm like the board on top (solid in the file)"
    c = of(TURNED)
    if c is not None and best["sig"] != ("COLUMN",):               # A32
        o = off(c)
        if o[0] <= ONE_OFF and o[1] <= ONE_STEP:
            return c, f"{TURNED}: one slanted Column without its rings, {mm(o[0])}"
    c = of(SLAT)
    if c is not None and ext is not None and best["sig"] in (("WALL",), ("SLAB",)) and is_slat(ext, vol):
        return c, f"{SLAT} is a Column, {mm(off(c)[0])}"
    if fills:                                                      # one solid where the part is a skin round a hollow
        c = next((c for c in scored if c["source"] == "rules" and "skin model" in c["geon"]), None)
        return (c, f"hollow: {len(c['members'])} boards of assumed thickness, not one solid") if c is not None else (None, None)
    if ext is not None and vol and max(ext) <= HANDLE_MAX and vol <= HANDLE_FILL * float(np.prod(ext)):
        c = next((c for c in scored if len(c["members"]) == 3 and set(c["sig"]) <= {"BEAM", "COLUMN"}
                  and not any(q.get("operator") for _, q, _, _ in c["members"])), None)
        if c is not None:                                          # A29
            o = off(c)
            if max(o[0], o[2]) <= HANDLE_OFF:
                return (c, f"a handle: a bar and its two ends, {mm(o[0])}") if c is not best else (None, None)
    c = of(HOLED)
    if c is not None and c is not best and single and best["sig"] != ("COLUMN",):
        o = off(c)
        if o[0] <= ONE_OFF and o[1] <= ONE_STEP:
            return c, f"{HOLED}: Wall + Opening, {mm(o[0])}"
    if best["sig"] in (("SLAB",), ("WALL",)):                      # A29: the boards of a plinth, one Wall each
        def bends(c):
            q = c["members"][0][1]
            pa = q.get("path") or {}
            return len(pa.get("points", ())) - 2 if c["sig"] == ("WALL",) and "profile" not in q and not pa.get("closed") \
                and q.get("height", 0) >= 2 * q["thickness"] else 0
        if bends(best) < 1 and not (best["members"][0][1].get("path") or {}).get("arcs"):   # a curved Wall is one already
            c = next((c for c in scored if bends(c) >= 1), None)
            if c is not None:
                o = off(c)
                if max(o) <= HANDLE_OFF:
                    return c, f"boards on edge round a corner: one Wall each, {mm(o[0])}"
    c = of(FRAME)
    if c is not None and best["sig"] != c["sig"]:
        o = off(c)
        if o[0] <= ONE_OFF and o[1] <= ONE_STEP:
            return c, f"made of rods: {c['geon'].split(': ')[1]}, {mm(o[0])}"
    c = of(ROUND)
    if c is not None and best["sig"] != ("BEAM",) and not (single and best["members"][0][1].get("section") == "circle"):
        o = off(c)
        if o[0] <= (TINY_ROUND if tiny else ONE_OFF):
            return c, f"round piece on its side, {mm(o[0])}"
    c = of(ROD)
    if c is not None and best["sig"] != ("BEAM",) and not tiny:
        o = off(c)
        if o[0] <= ONE_OFF and o[1] <= ONE_STEP:
            return c, f"a lying rod is a Beam, {mm(o[0])}"
    if plate and best["sig"] == ("WALL",):
        c = next((c for c in scored if c["sig"] == ("SLAB",)), None)
        if c is not None:
            return c, "a plate with a hole, not a ring of Walls"
    return None, None
