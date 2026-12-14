"""Skin models (game / visualisation assets) -> boards of an assumed thickness (user rule 2026-12-14).

A skin carcass has only its outer faces: the board thickness is not in the file. Boards are BOARD_T (18 mm); a solid
member the skin shows thicker than 1.5 x BOARD_T becomes a double board (2 x BOARD_T). Every board is flagged
'assumed'. Read from the skin's axis-aligned planar faces:
  front = the vertical side with the most recessed outward faces; toe-kick = a recessed front face at the bottom;
  bays = the shallowest front recesses; door splits = side faces inside a bay; open niche = a deep front recess.
A bay that another piece of the object already fills (drawer fronts) gets no door.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

BOARD_T = 0.018
DOUBLE_OVER = 1.5          # member thicker than this many boards -> double board
RECESS_MAX = 0.060         # front recess deeper than this is an open niche
MIN_SIZE = 0.25            # m: every dimension of a skin carcass is at least this


def regions(v, polys):
    """Axis-aligned planar regions: (axis, sign, offset mm) -> {bbox lo/hi, area}."""
    reg = defaultdict(lambda: {"lo": np.full(3, np.inf), "hi": np.full(3, -np.inf), "area": 0.0})
    for p in polys:
        ids = p["vertexIds"]
        q = v[ids]
        n = np.cross(q, np.roll(q, -1, axis=0)).sum(0) / 2
        a = np.linalg.norm(n)
        if a < 1e-10:
            continue
        n = n / a
        k = int(np.argmax(np.abs(n)))
        if abs(n[k]) < 0.99:
            continue
        r = reg[(k, int(np.sign(n[k])), round(float(q[:, k].mean()) * 1000))]
        r["lo"] = np.minimum(r["lo"], q.min(0))
        r["hi"] = np.maximum(r["hi"], q.max(0))
        r["area"] += a
    return reg


def _member(t):
    return 2 * BOARD_T if t > DOUBLE_OVER * BOARD_T else BOARD_T


def _wall(p0, p1, inward, z0, h, t, why):
    """Straight board: reference line on its outer face p0-p1, thickness towards `inward` (left of the path)."""
    p0, p1, inward = np.asarray(p0, float), np.asarray(p1, float), np.asarray(inward, float)
    d = p1 - p0
    if np.dot([-d[1], d[0]], inward) < 0:
        p0, p1 = p1, p0
    o = (p0 + p1) / 2
    return {"tool": "WALL", "path": {"points": [tuple(p0 - o), tuple(p1 - o)], "arcs": [], "closed": False},
            "origin": o.tolist(), "z0": float(z0), "height": float(h), "thickness": float(t), "ref": "Outside",
            "revise": [], "why": why}


def _slab(pts, top, t, why):
    return {"tool": "SLAB", "outline": [tuple(map(float, p)) for p in pts], "holes": [], "top": float(top),
            "thickness": float(t), "revise": [], "why": why}


def carcass(v, polys, others=()):
    """Sub-element specs for a skin carcass, or None. `others`: (lo, hi) boxes of the object's other pieces."""
    lo, hi = v.min(0), v.max(0)
    ext = hi - lo
    if ext.min() < MIN_SIZE:
        return None
    reg = regions(v, polys)
    # front: the vertical side (axis k, outward sign s) with most outward faces set back inside the envelope
    best = None
    for k in (0, 1):
        for s in (-1, 1):
            env = lo[k] if s < 0 else hi[k]
            area = sum(r["area"] for (kk, ss, off), r in reg.items()
                       if kk == k and ss == s and 0.002 < abs(off / 1000 - env) < 0.5 * ext[k])
            if best is None or area > best[0]:
                best = (area, k, s)
    if not best or best[0] <= 0:
        return None
    _, k, s = best
    j = 1 - k                                   # length axis
    env = lo[k] if s < 0 else hi[k]
    D, W = ext[k], ext[j]
    U = np.eye(3)[k] * -s                       # depth direction: front -> back

    def depth(off):
        return abs(off / 1000 - env)

    front = [(depth(off), r) for (kk, ss, off), r in reg.items() if kk == k and ss == s]
    main = [r for d_, r in front if d_ < 0.002]
    if not main:
        return None
    top = hi[2]
    zb = min(r["lo"][2] for r in main) if main else lo[2]          # body bottom; below it: toe-kick
    kick = [(d_, r) for d_, r in front if 0.002 < d_ < RECESS_MAX and r["hi"][2] <= zb + 0.002]
    H = top - zb
    recess = [(d_, r) for d_, r in front if 0.002 < d_ <= RECESS_MAX and r["hi"][2] - r["lo"][2] > 0.4 * H]
    niche = [(d_, r) for d_, r in front if d_ > RECESS_MAX and r["hi"][2] > zb]
    bays = []
    for d_, r in sorted(recess, key=lambda x: x[0]):               # shallowest recess per w-range = a bay
        a, b = r["lo"][j], r["hi"][j]
        if not any(a >= ba - 1e-3 and b <= bb + 1e-3 for ba, bb, *_ in bays):
            bays.append((a, b, d_, r["lo"][2], r["hi"][2]))
    bays.sort()
    pt = lambda u, w: _pt(lo, hi, k, s, j, u + f0, w)       # D8: start behind the real fronts
    D = D - f0
    subs = []
    # members between / beside the bays: ends and dividers (double board where the skin member is thicker)
    edges = [lo[j]] + [x for b in bays for x in (b[0], b[1])] + [hi[j]]
    gaps = [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]
    zbot = zb + BOARD_T
    for gi, (a, b) in enumerate(gaps):
        t = _member(b - a)
        if gi == 0:                                                # end panel, outer face on the envelope
            subs.append(_wall(pt(0, a), pt(D, a), _dir(j, +1), zb, H, t, f"end panel (skin member {1000*(b-a):.0f} mm)"))
        elif gi == len(gaps) - 1:
            subs.append(_wall(pt(0, b), pt(D, b), _dir(j, -1), zb, H, t, f"end panel (skin member {1000*(b-a):.0f} mm)"))
        else:                                                      # divider centred in the stile
            c = (a + b) / 2
            subs.append(_wall(pt(0, c - t / 2), pt(D - BOARD_T, c - t / 2), _dir(j, +1), zbot, top - zbot, t,
                              f"bay divider (stile {1000*(b-a):.0f} mm)"))
    tl, tr = _member(gaps[0][1] - gaps[0][0]), _member(gaps[-1][1] - gaps[-1][0])
    w0, w1 = lo[j] + tl, hi[j] - tr
    subs.append(_wall(pt(D, w0), pt(D, w1), U[:2] * -1, zb, H, BOARD_T, "back"))
    subs.append(_slab([pt(0, w0), pt(D - BOARD_T, w0), pt(D - BOARD_T, w1), pt(0, w1)], zbot, BOARD_T, "bottom"))
    if kick and zb - lo[2] > 0.01:
        d_, r = min(kick, key=lambda x: x[0])
        subs.append(_wall(pt(d_, r["lo"][j]), pt(d_, r["hi"][j]), U[:2], lo[2], zb - lo[2], BOARD_T,
                          f"toe-kick, set back {1000*d_:.0f} mm"))
    # open niches: line the cavity with boards behind its faces
    for d_, r in niche:
        a, b, z0, z1 = r["lo"][j], r["hi"][j], r["lo"][2], r["hi"][2]
        for olo, ohi in others:                                   # rule D8: real pieces outrank assumed boards;
            if olo[j] >= a - 0.01 and ohi[j] <= b + 0.01 and olo[2] >= z0 - 0.01 and ohi[2] <= z1 + 0.01:
                deep = (ohi[k] - lo[k]) if s < 0 else (hi[k] - olo[k])     # the niche back moves behind them
                if deep > d_:
                    d_ = deep
        subs.append(_wall(pt(d_, a), pt(d_, b), U[:2], z0, z1 - z0, BOARD_T, "niche back"))
        subs.append(_wall(pt(0, a), pt(d_, a), _dir(j, -1), z0, z1 - z0, BOARD_T, "niche side"))
        subs.append(_wall(pt(0, b), pt(d_, b), _dir(j, +1), z0, z1 - z0, BOARD_T, "niche side"))
        out = [pt(0, a - BOARD_T), pt(d_ + BOARD_T, a - BOARD_T), pt(d_ + BOARD_T, b + BOARD_T), pt(0, b + BOARD_T)]
        subs.append(_slab(out, z0, BOARD_T, "niche bottom"))
        subs.append(_slab(out, z1 + BOARD_T, BOARD_T, "niche top"))
    # doors: bays that are not open niches and not filled by another piece
    for a, b, d_, z0, z1 in bays:
        open_ = any(r["lo"][j] >= a - 0.01 and r["hi"][j] <= b + 0.01 for _, r in niche)
        box_lo = np.minimum(_pt3(lo, hi, k, s, j, 0, a, z0), _pt3(lo, hi, k, s, j, d_ + 0.03, b, z1))
        box_hi = np.maximum(_pt3(lo, hi, k, s, j, 0, a, z0), _pt3(lo, hi, k, s, j, d_ + 0.03, b, z1))
        filled = any(np.all(olo >= box_lo - 0.02) and np.all(ohi <= box_hi + 0.02) for olo, ohi in others)
        if open_ or filled:
            continue
        cuts = sorted({round(r["lo"][j], 4) for (kk, ss, off), r in reg.items() if kk == j
                       and a + 0.01 < off / 1000 < b - 0.01 and r["hi"][2] - r["lo"][2] > 0.4 * (z1 - z0)})
        xs = [a] + cuts + [b]
        leaves = [(xs[i], xs[i + 1]) for i in range(0, len(xs) - 1, 2)] if len(cuts) % 2 == 0 else [(a, b)]
        for la, lb in leaves:
            subs.append(_wall(pt(d_, la), pt(d_, lb), U[:2], z0, z1 - z0, BOARD_T,
                              f"door in {1000*(lb-la):.0f} mm recess (assumed from the skin)"))
    return subs


def _dir(j, sign):
    e = np.zeros(2)
    e[j] = sign
    return e


def _pt(lo, hi, k, s, j, u, w):
    p = np.zeros(2)
    p[k] = lo[k] + u if s < 0 else hi[k] - u
    p[j] = w
    return p


def _pt3(lo, hi, k, s, j, u, w, z):
    p = _pt(lo, hi, k, s, j, u, w)
    return np.array([p[0], p[1], z])


def stepped_top(v, polys):
    """Open horizontal skin (worktop): each upward face level -> a slab, a narrow raised strip -> an upstand wall."""
    lo, hi = v.min(0), v.max(0)
    ext = hi - lo
    if ext[2] > 0.2 or min(ext[:2]) < MIN_SIZE:
        return None
    ups = [r for (k, s, off), r in regions(v, polys).items() if k == 2 and s > 0]
    if not ups:
        return None
    snap = lambda x, a, b: a if abs(x - a) < 0.01 else (b if abs(x - b) < 0.01 else x)
    levels = sorted(ups, key=lambda r: r["hi"][2])
    base = levels[0]
    if base["area"] < 0.6 * ext[0] * ext[1]:                       # an edge band / nosing, not a worktop
        return None
    subs = []
    for r in levels[1:]:
        w = r["hi"][:2] - r["lo"][:2]
        k = int(np.argmin(w))                                       # narrow direction of the raised strip
        if w[k] > 0.06:
            continue
        side = +1 if hi[k] - r["hi"][k] < r["lo"][k] - lo[k] else -1   # strip on the high or low envelope side
        j = 1 - k
        e_out = hi[k] if side > 0 else lo[k]
        e_in = e_out - side * max(w[k], abs(e_out - (r["lo"][k] if side > 0 else r["hi"][k])))
        p0, p1 = np.zeros(2), np.zeros(2)
        p0[k] = p1[k] = e_out
        p0[j], p1[j] = lo[j], hi[j]
        subs.append(_wall(p0, p1, _dir(k, -side), lo[2], r["hi"][2] - lo[2], abs(e_out - e_in), "upstand"))
        base = dict(base, cut=(k, side, e_in))
    blo, bhi = lo[:2].copy(), hi[:2].copy()
    if "cut" in base:
        k, side, e_in = base["cut"]
        if side > 0:
            bhi[k] = e_in
        else:
            blo[k] = e_in
    subs.insert(0, _slab([blo, (bhi[0], blo[1]), bhi, (blo[0], bhi[1])], base["hi"][2], base["hi"][2] - lo[2],
                         "worktop (edge bevel dropped)"))
    return subs


def box_carcass(lo, hi, k, s, f0=0.0):
    """Rule A18: a large box whose front (axis k, outward sign s) is covered by separate front panels -> 18 mm boards:
    2 end Walls, back Wall, bottom and top Slabs. Nothing inside is invented."""
    j = 1 - k
    t = BOARD_T
    D, H = hi[k] - lo[k], hi[2] - lo[2]
    pt = lambda u, w: _pt(lo, hi, k, s, j, u + f0, w)       # D8: start behind the real fronts
    D = D - f0
    U = np.eye(3)[k][:2] * -s                                  # front -> back
    a, b = lo[j], hi[j]
    subs = [_wall(pt(0, a), pt(D, a), _dir(j, +1), lo[2], H, t, "carcass end (A18)"),
            _wall(pt(0, b), pt(D, b), _dir(j, -1), lo[2], H, t, "carcass end (A18)"),
            _wall(pt(D, a + t), pt(D, b - t), -U, lo[2], H, t, "carcass back (A18)")]
    out = [pt(0, a + t), pt(D - t, a + t), pt(D - t, b - t), pt(0, b - t)]
    subs.append(_slab(out, lo[2] + t, t, "carcass bottom (A18)"))
    subs.append(_slab(out, hi[2], t, "carcass top (A18)"))
    return subs
