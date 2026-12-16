"""Score a rebuild against the user's hand-made 'intended' model (acceptance metric).

Usage: python scripts/compare.py out/<rebuild>.json [--intended out/intended_raw.json] [--dx-intended -1.682]
The intended model is read only here, for scoring; the rebuild never reads it.
Per Rhino part: element types of both (Jaccard). Per intended straight wall: same reference line
(both ends within 15 mm, either direction) and same thickness side.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n3dr.tapir import Tapir  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("rebuild")
ap.add_argument("--fixture", default="fixtures/msqm_park_royal.json")
ap.add_argument("--intended", default="out/intended_raw.json")
ap.add_argument("--v1", default="out/msqm_park_royal_v1.rebuild.json", help="the run the intended model was aligned to")
ap.add_argument("--dx-intended", type=float, default=-1.682)
ap.add_argument("--project", help="open Archicad project to read (needed when several are open)")
a = ap.parse_args()

ac = Tapir.for_project(a.project) if a.project else Tapir()
fx = json.load(open(ROOT / a.fixture))
r = json.load(open(ROOT / a.rebuild))
mine_shift = np.array(r["shift"])
int_shift = np.array(json.load(open(ROOT / a.v1))["shift"]) + [a.dx_intended, 0, 0]
skip_layers = ("Water", "Glass", "Label", "Default")
S = {}
for k, b in enumerate(fx["parts"]):
    if any(s in b["meta"].get("layer", "") for s in skip_layers) and k != 27:
        continue
    if b["meta"].get("mesh_faces", 0) > 2000:
        continue
    v = np.array([[q["x"], q["y"], q["z"]] for q in b["vertices"]])
    S[k] = (v.min(0), v.max(0))


def info(guids):
    det = ac.call("GetDetailsOfElements", {"elements": [{"elementId": {"guid": g}} for g in guids]})["detailsOfElements"]
    bb = ac.call("Get3DBoundingBoxes", {"elements": [{"elementId": {"guid": g}} for g in guids]})["boundingBoxes3D"]
    out = []
    for g, d, b in zip(guids, det, bb):
        x = b.get("boundingBox3D")
        if x and d["type"] not in ("BeamSegment", "ColumnSegment"):
            out.append({"guid": g, "type": d["type"], "d": d["details"],
                        "bbox": np.array([x["xMin"], x["yMin"], x["zMin"], x["xMax"], x["yMax"], x["zMax"]])})
    return out


def iou(a0, a1, b0, b1, F=0.005):
    pad = lambda lo, hi: (lo - F / 2 * (hi - lo < F), hi + F / 2 * (hi - lo < F))
    a0, a1 = pad(a0, a1)
    b0, b1 = pad(b0, b1)
    s = np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0, None)
    i = np.prod(s)
    return i / (np.prod(a1 - a0) + np.prod(b1 - b0) - i)


def assign(els, shift, known=None):
    per = defaultdict(list)
    for e in els:
        lo, hi = e["bbox"][:3] - shift, e["bbox"][3:] - shift
        if known is not None:
            k = known.get(e["guid"])
        else:                                    # smallest part that contains it, else best overlap
            inside = [(np.prod(S[k][1] - S[k][0] + 1e-3), k) for k in S
                      if np.all(lo >= S[k][0] - 0.006) and np.all(hi <= S[k][1] + 0.006)]
            if inside:
                k = min(inside)[1]
            else:
                sc = max(((iou(lo, hi, *S[k]), k) for k in S), default=(0, None))
                k = sc[1] if sc[0] > 0.15 else None
        if k in S:
            per[k].append(e)
    return per


def ref_line(e, shift):
    w = e["d"]
    if e["type"] != "Wall" or abs(w.get("arcAngle", 0)) > 1e-6:
        return None
    b = np.array([w["begCoordinate"]["x"], w["begCoordinate"]["y"]]) - shift[:2]
    en = np.array([w["endCoordinate"]["x"], w["endCoordinate"]["y"]]) - shift[:2]
    c = (e["bbox"][:2] + e["bbox"][3:5]) / 2 - shift[:2]
    d = en - b
    side = np.sign(d[0] * (c - b)[1] - d[1] * (c - b)[0])          # +1: material left of beg -> end
    nrm = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9) * side
    return b, en, nrm, w["referenceLineLocation"]


I = [e for e in json.load(open(ROOT / a.intended)) if e["bbox"][0] > -0.1]
INT = info([e["guid"] for e in I])
known = {} if r.get("source") else None
for k, src in (r.get("source") or {}).items():
    for g in r["guids"].get(str(k), []):
        known[g] = int(src)
MINE = info([g for v in r["guids"].values() for g in v])
pi, pm = assign(INT, int_shift), assign(MINE, mine_shift, known)

rows, jac = [], []
for k in sorted(S):
    ci = Counter(e["type"] for e in pi.get(k, []))
    cm = Counter(e["type"] for e in pm.get(k, []))
    if not ci:
        continue
    j = sum((ci & cm).values()) / max(sum((ci | cm).values()), 1)
    jac.append(j)
    rows.append((k, dict(ci), dict(cm), round(j, 2)))
lines_i = [(e, ref_line(e, int_shift)) for es in pi.values() for e in es]
lines_m = [ref_line(e, mine_shift) for es in pm.values() for e in es]
lines_m = [x for x in lines_m if x]
ok_pos = ok_side = n = 0
miss = []
for e, li in lines_i:
    if not li:
        continue
    n += 1
    best = None
    for lm in lines_m:
        dpos = min(max(np.linalg.norm(li[0] - lm[0]), np.linalg.norm(li[1] - lm[1])),
                   max(np.linalg.norm(li[0] - lm[1]), np.linalg.norm(li[1] - lm[0])))
        if dpos < 0.015 and (best is None or dpos < best[0]):
            best = (dpos, lm)
    if best:
        ok_pos += 1
        ok_side += best[1][2] @ li[2] > 0.5
    else:
        miss.append(np.round(np.r_[li[0], li[1]] * 1000).astype(int).tolist())
print("part  intended -> mine  (jaccard)")
for row in rows:
    print(*row)
print(f"\nTOOL MATCH (mean Jaccard over {len(jac)} parts the user built): {np.mean(jac):.2f};"
      f" exact {sum(j == 1 for j in jac)}/{len(jac)}")
print(f"REF LINES: {ok_pos}/{n} intended straight walls have my wall on the same line; {ok_side} also same side")
json.dump({"rows": rows, "jaccard": float(np.mean(jac)), "ref_pos": ok_pos, "ref_side": int(ok_side), "walls": n,
           "missing_lines_mm": miss}, open(ROOT / "out" / (Path(a.rebuild).stem + ".compare.json"), "w"),
          indent=1, default=str)
