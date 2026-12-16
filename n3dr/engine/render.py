"""Stage 0 LOOK of the N3DR engine: survey views of a fixture, drawn with a numpy depth buffer (no Blender, no GPU).

    python -m n3dr.engine.render fixtures/<name>.json [--res 0.004] [--out out/<name>.engine]

Output (out/<name>.engine/): views.json + <view>.beauty.png + <view>.id.png. Contract: docs/ENGINE.md section 5.
ID pass: part k is flat colour RGB = (k + 1) as 24-bit int (R high byte), background 0, no anti-aliasing.
Beauty: flat light grey with black lines where the part, the depth or the surface direction changes.
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CAP = 4000                # px: longest image side
MARGIN = 0.1              # m around the object
NEAR = 0.0005             # m: a cut view shows what lies behind the cut plane by at least this
CHUNK = 4_000_000         # pixels drawn at once
CREASE = 0.94             # surfaces meeting at more than ~20 deg get a line


class Mesh:
    """All polygons of a fixture as flat arrays: normal, plane, area, centre, part per polygon; fan triangles."""

    def __init__(self, parts):
        vc = np.array([len(p["vertices"]) for p in parts], int)
        self.V = np.array([(v["x"], v["y"], v["z"]) for p in parts for v in p["vertices"]], float).reshape(-1, 3)
        n_poly = [len(p.get("polygons", [])) for p in parts]
        ids = [q["vertexIds"] for p in parts for q in p.get("polygons", [])]
        self.part = np.repeat(np.arange(len(parts)), n_poly)
        tot = np.array([len(i) for i in ids], int)
        start = np.concatenate([[0], np.cumsum(tot)])[:-1]
        loop = np.fromiter(chain.from_iterable(ids), int, int(tot.sum()))
        owner = np.repeat(np.arange(len(tot)), tot)
        loop = loop + np.concatenate([[0], np.cumsum(vc)])[self.part[owner]]
        nxt = np.arange(len(loop)) + 1
        nxt[start + tot - 1] = start
        P, o = self.V[loop], self.V[loop[start]]
        R = P - o[owner]                                     # relative to the polygon's first point: exact far from 0
        cr = np.cross(R, R[nxt])
        N = np.stack([np.bincount(owner, cr[:, i], len(tot)) for i in range(3)], 1)
        ln = np.linalg.norm(N, axis=1)
        self.N = N / np.maximum(ln, 1e-15)[:, None]
        self.area, self.o = ln / 2, o
        self.cen = np.stack([np.bincount(owner, P[:, i], len(tot)) for i in range(3)], 1) / tot[:, None]
        fan = np.arange(len(loop))                            # loop positions 1 .. n-2 of every polygon start a triangle
        k = fan - start[owner]
        fan = fan[(k >= 1) & (k <= tot[owner] - 2)]
        self.tri = np.stack([loop[start[owner[fan]]], loop[fan], loop[fan + 1]], 1)
        self.tri_poly = owner[fan]
        T = self.V[self.tri]                                  # a fan triangle turning the other way = a concave polygon
        back = (np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]) * self.N[self.tri_poly]).sum(1) < -1e-12
        self.concave = np.zeros(len(tot), bool)
        self.concave[self.tri_poly[back]] = True


def depth_buffer(m: Mesh, u, v, w, u0, v1, res, H, W, near=None):
    """Polygon index seen at every pixel centre (-1 = background) and its depth along w. Scan lines: each triangle row
    gives one span of pixels. A pixel of a concave polygon counts when an odd number of its fan triangles cover it."""
    X, Y = (m.V @ u - u0) / res, (v1 - m.V @ v) / res         # pixels: x right, y down
    nw = m.N @ w
    ok = np.abs(nw[m.tri_poly]) > 1e-6                        # edge-on faces cover nothing
    tri, poly = m.tri[ok], m.tri_poly[ok]
    order = np.argsort(m.concave[poly], kind="stable")        # concave ones last, whole polygons together
    tri, poly = tri[order], poly[order]
    y = Y[tri]
    r0 = np.clip(np.ceil(y.min(1) - 0.5).astype(int), 0, H)
    r1 = np.clip(np.ceil(y.max(1) - 0.5).astype(int), 0, H)   # rows r0 .. r1 - 1 have their centre inside
    rows = np.maximum(r1 - r0, 0)
    width = np.ceil(np.ptp(X[tri], axis=1)) + 1
    zb, pb = np.full(H * W, np.inf), np.full(H * W, -1, int)
    gu, gv = -(m.N @ u) * res / np.where(nw == 0, 1, nw), (m.N @ v) * res / np.where(nw == 0, 1, nw)   # depth per px
    ox, oy, oz = (m.o @ u - u0) / res, (v1 - m.o @ v) / res, m.o @ w
    cost = np.cumsum(rows * width)
    cuts, i = [0], 0
    while i < len(tri):                                       # chunks end where a polygon ends
        j = max(i + 1, int(np.searchsorted(cost, (cost[i - 1] if i else 0) + CHUNK)))
        while j < len(tri) and poly[j] == poly[j - 1]:
            j += 1
        cuts.append(min(j, len(tri)))
        i = cuts[-1]
    for a, b in zip(cuts, cuts[1:]):
        n = rows[a:b]
        t = np.repeat(np.arange(a, b), n)
        if not len(t):
            continue
        row = r0[t] + np.arange(len(t)) - np.repeat(np.cumsum(n) - n, n)
        yc = row + 0.5
        lo, hi = np.full(len(t), np.inf), np.full(len(t), -np.inf)
        for p, q in ((0, 1), (1, 2), (2, 0)):
            A, B = tri[t, p], tri[t, q]
            up = (Y[A] > Y[B]) | ((Y[A] == Y[B]) & (A > B))   # same edge, same arithmetic, whichever way it runs
            A, B = np.where(up, B, A), np.where(up, A, B)
            hit = (Y[A] <= yc) & (yc < Y[B])
            x = X[A] + (yc - Y[A]) * (X[B] - X[A]) / np.where(hit, Y[B] - Y[A], 1)
            lo, hi = np.where(hit, np.minimum(lo, x), lo), np.where(hit, np.maximum(hi, x), hi)
        good = hi > lo
        t, row, lo, hi = t[good], row[good], lo[good], hi[good]
        c0 = np.clip(np.ceil(lo - 0.5).astype(int), 0, W)
        n = np.maximum(np.clip(np.ceil(hi - 0.5).astype(int), 0, W) - c0, 0)
        s = np.repeat(np.arange(len(t)), n)
        col = c0[s] + np.arange(len(s)) - np.repeat(np.cumsum(n) - n, n)
        pix, pl = row[s] * W + col, poly[t[s]]
        odd = m.concave[pl]
        if odd.any():
            key, cnt = np.unique(pl[odd] * (H * W) + pix[odd], return_counts=True)
            key = key[cnt % 2 == 1]
            pl, pix = np.r_[pl[~odd], key // (H * W)], np.r_[pix[~odd], key % (H * W)]
        z = oz[pl] + gu[pl] * (pix % W + 0.5 - ox[pl]) + gv[pl] * (pix // W + 0.5 - oy[pl])
        if near is not None:
            keep = z >= near
            pix, pl, z = pix[keep], pl[keep], z[keep]
        before = zb[pix]
        np.minimum.at(zb, pix, z)
        win = (z == zb[pix]) & (z < before)
        pb[pix[win][::-1]] = pl[win][::-1]
    return pb.reshape(H, W), zb.reshape(H, W)


def datums_and_cuts(m: Mesh, lo, ext):
    """Datums from the area of horizontal faces, plan cuts between them, section lines where the plan is densest."""
    c = m.cen - lo
    hz = np.abs(m.N[:, 2]) > 0.95
    b = np.round(c[hz, 2] / 0.002).astype(int)
    lv = []
    if hz.any():
        acc = np.bincount(b - b.min(), weights=m.area[hz])
        z01 = np.round(c[hz, 2], 4)
        for i in np.nonzero(acc >= 0.02 * ext[0] * ext[1])[0]:     # the real height of the level's biggest face area,
            q = b == i + b.min()                                   # not its 2 mm step (95 mm became 94 or 96)
            h, inv = np.unique(z01[q], return_inverse=True)
            lv.append(float(h[np.argmax(np.bincount(inv, m.area[hz][q]))]))
    datums = []
    for z in [0.0] + sorted(lv) + [float(ext[2])]:
        if not datums or z - datums[-1] > 0.010:
            datums.append(round(float(z), 4))
    plan = [round((p + q) / 2, 4) for p, q in zip(datums, datums[1:]) if q - p >= 0.15]
    G = 0.05
    occ = np.zeros((int(ext[1] / G) + 2, int(ext[0] / G) + 2), bool)
    occ[(c[m.area > 0, 1] / G).astype(int), (c[m.area > 0, 0] / G).astype(int)] = True
    sections = []
    for axis, prof in ((0, occ.sum(0)), (1, occ.sum(1))):
        picked = []
        for k in np.argsort(-prof, kind="stable"):           # ties: the first one, on every computer
            q = (k + 0.5) * G
            if prof[k] and all(abs(q - r) > 0.6 for r in picked) and 0.1 < q < ext[axis] - 0.1:
                picked.append(q)
            if len(picked) == 2:
                break
        sections += [(axis, round(float(q), 3)) for q in sorted(picked)]
    return datums, plan, sections


def _lines(pb, zb, ids, N, res):
    """Line drawing: black where part, depth or surface direction changes between neighbouring pixels."""
    n = np.where(pb[..., None] >= 0, N[pb], 0.0)
    z = np.where(pb >= 0, zb, 1e3)
    line = np.zeros(pb.shape, bool)
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])):
        bend = np.abs((n[a] * n[b]).sum(-1)) < CREASE
        e = (ids[a] != ids[b]) | ((bend | (np.abs(z[a] - z[b]) > max(0.01, 4 * res))) & (pb[a] >= 0) & (pb[b] >= 0))
        line[a] |= e
    return np.where(line, 0, np.where(pb >= 0, 235, 255)).astype(np.uint8)


def render(fixture_path, outdir, res=0.004, skip=()) -> dict:
    """Draw the survey views. skip: part indices left out (scene props)."""
    t0 = time.time()
    fixture_path, outdir = Path(fixture_path).resolve(), Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    d = json.loads(fixture_path.read_text(encoding="utf-8"))
    parts = d.get("parts") or [b for g in d["geometries3D"] for b in g.get("bodies", [])]
    m = Mesh([{"vertices": [], "polygons": []} if k in skip else p for k, p in enumerate(parts)])
    lo, hi = m.V.min(0), m.V.max(0)
    ext = hi - lo
    datums, plan, sections = datums_and_cuts(m, lo, ext)
    t_read = time.time() - t0
    X, Y, Z = np.eye(3)
    jobs = [("ELEVATION SOUTH", X, Z, Y, None), ("ELEVATION EAST", Y, Z, -X, None), ("ELEVATION NORTH", -X, Z, -Y, None),
            ("ELEVATION WEST", -Y, Z, X, None), ("KEY PLAN", X, Y, -Z, None)]
    jobs += [(f"PLAN CUT +{1000 * z:.0f}", X, Y, -Z, -(lo[2] + z)) for z in plan]
    for q, (axis, c) in zip("ABCDEFGH", sections):
        jobs.append((f"SECTION {q}-{q} ({'xy'[axis]} = {1000 * c:.0f})",) +
                    ((Y, Z, X, lo[0] + c) if axis == 0 else (-X, Z, Y, lo[1] + c)))

    def shot(job):
        name, u, v, w, at = job
        pu, pv = np.sort(np.array([lo, hi]) @ u), np.sort(np.array([lo, hi]) @ v)
        u0, u1, v0, v1 = pu[0] - MARGIN, pu[1] + MARGIN, pv[0] - MARGIN, pv[1] + MARGIN
        r = max(res, max(u1 - u0, v1 - v0) / CAP)
        W, H = int(round((u1 - u0) / r)), int(round((v1 - v0) / r))
        pb, zb = depth_buffer(m, u, v, w, u0, v1, r, H, W, None if at is None else at + NEAR)
        ids = np.where(pb >= 0, m.part[pb] + 1, 0)
        safe = name.translate(str.maketrans(" ", "_", "=()"))
        Image.fromarray(_lines(pb, zb, ids, m.N, r)).save(outdir / f"{safe}.beauty.png")
        Image.fromarray(np.stack([ids >> 16, (ids >> 8) & 255, ids & 255], -1).astype(np.uint8)).save(outdir / f"{safe}.id.png")
        return {"name": name, "beauty": f"{safe}.beauty.png", "id": f"{safe}.id.png", "u_axis": u.tolist(),
                "v_axis": v.tolist(), "w_axis": w.tolist(), "u_range": [float(u0), float(u1)],
                "v_range": [float(v0), float(v1)], "px": [W, H], "res_m": float(r)}, np.bincount(ids.ravel(), minlength=len(parts) + 1)

    with ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as ex:
        shots = list(ex.map(shot, jobs))
    visible: dict[str, dict] = {}
    for v, cnt in shots:
        for k in np.nonzero(cnt[1:])[0]:
            visible.setdefault(str(int(k)), {})[v["name"]] = int(cnt[k + 1])
    info = {"lo": lo.tolist(), "overall_mm": np.round(ext * 1000).tolist(), "datums_mm": [round(1000 * z, 1) for z in datums],
            "plan_cuts_mm": [round(1000 * z) for z in plan],
            "sections": [{"name": q, "plane": "xy"[ax], "at_mm": round(1000 * c)} for q, (ax, c) in zip("ABCDEFGH", sections)],
            "faces": int(len(m.area)), "res_m": res, "views": [v for v, _ in shots], "visible": visible,
            "source": fixture_path.name, "seconds": {"read": round(t_read, 1), "total": round(time.time() - t0, 1)}}
    (outdir / "views.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture")
    ap.add_argument("--res", type=float, default=0.004)
    ap.add_argument("--out")
    a = ap.parse_args()
    info = render(a.fixture, a.out or ROOT / "out" / f"{Path(a.fixture).stem}.engine", a.res)
    print(f"views {len(info['views'])}  parts seen {len(info['visible'])}  seconds {info['seconds']}")
