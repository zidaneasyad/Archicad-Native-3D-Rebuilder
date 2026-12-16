"""Rule-trace proof of a rebuild: every element -> the rulebook rule(s) that made it -> live checks in Archicad.

Usage: python scripts/prove.py fixtures/<name>.json [<project name>]   (the name is needed when several are open)
Checks per element: lies inside its source piece (<= 2 mm; 2.5 mm for silhouette reads, 1 mm pixels), Wall = Basic + Outside + flipped + expected thickness (B2),
Slab = reference plane Top (B1); and no two boards overlap in plan footprint (walls: real arc/line footprint; segments of one wall path excluded). Rules: docs/RULES.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n3dr.boards import expand  # noqa: E402
from n3dr.classify import classify  # noqa: E402
from n3dr.tapir import Tapir  # noqa: E402

RULE = [("handle bar", "A19 A7"), ("panel ", "A17 A1"), ("carcass", "A18 D1 D3"), ("leg ", "G0 A13"), ("silhouette", "G0 B3 B5"), ("plate", "A12"), ("niche", "A3 D6"), ("door", "A3 D6"), ("end panel", "A3 D1 D3"), ("bay divider", "A3 D1 D4"),
        ("back", "A3 D3"), ("bottom", "A3 D3"), ("toe-kick", "A3 D5"), ("worktop", "D7"), ("upstand", "D7"),
        ("board assembly", "A2 C1 C2"), ("thin plan band", "B5 C1"), ("Z-prism board", "B1 B5"),
        ("horizontal board", "A1"), ("vertical board", "A1 B4"), ("round", "A6"), ("Shell", "A5 F1"),
        ("hardware", "A7"), ("dense mesh", "A7"), ("", "-")]

def _foot(x, a, c):
    from shapely.geometry import Polygon, box
    dt = x["details"]
    if x["type"] != "Wall":
        return box(a[0], a[1], c[0], c[1])
    b = np.array([dt["begCoordinate"]["x"], dt["begCoordinate"]["y"]])
    e = np.array([dt["endCoordinate"]["x"], dt["endCoordinate"]["y"]])
    ang = dt.get("arcAngle") or 0.0
    t = dt["begThickness"]
    if abs(ang) < 1e-6:
        ref = [b, e]
    else:                                                    # arc on the right of beg->end for positive angles
        ch = e - b
        L = np.linalg.norm(ch)
        r = L / (2 * np.sin(abs(ang) / 2))
        m = (b + e) / 2
        nl = np.array([-ch[1], ch[0]]) / L
        cen = m + nl * np.sign(ang) * r * np.cos(ang / 2)
        a0 = np.arctan2(*(b - cen)[::-1])
        ref = [cen + r * np.array([np.cos(a0 + ang * u), np.sin(a0 + ang * u)]) for u in np.linspace(0, 1, 24)]
    ref = np.array(ref)
    d = np.gradient(ref, axis=0)
    nrm = np.c_[-d[:, 1], d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
    side = 1.0 if dt.get("flipped") else -1.0                # flipped Outside: material on the left
    return Polygon(np.vstack([ref, (ref + side * nrm * t)[::-1]])).buffer(0)


fx = Path(sys.argv[1])
d = json.loads(fx.read_text(encoding="utf-8"))
d2, P = expand(d, classify(d))
r = json.loads((ROOT / "out" / f"{fx.stem}.rebuild.json").read_text(encoding="utf-8"))
sh = np.array(r["shift"])
ac = Tapir.for_project(sys.argv[2]) if len(sys.argv) > 2 else Tapir()   # refuses when several are open
rows, boxes = [], {}
for k, gs in r["guids"].items():
    k = int(k)
    p = P[k]
    src = d2["parts"][k]["meta"].get("src", k)
    why = p.params.get("why") or p.reason
    rule0 = next(v for key, v in RULE if key in why)
    v = np.array([[q["x"], q["y"], q["z"]] for q in d["parts"][src]["vertices"]]) + sh
    lo, hi = v.min(0), v.max(0)
    for g in gs:
        e = [{"elementId": {"guid": g}}]
        x = ac.call("GetDetailsOfElements", {"elements": e})["detailsOfElements"][0]
        if x["type"] == "Opening":                          # A14: must exist and cut its host wall
            od = ac.call("GetOpeningDetails", {"elements": e})["openings"][0]
            ok = od.get("exists") and any(c["elementId"]["guid"] in gs for c in od.get("cutElements", []))
            ex = od["extrusionParameters"]
            rows.append({"id": x["id"], "type": "Opening", "rules": "A14", "what": "cut-out (finger pull)",
                         "settings": f'{ex["shapeType"]} {1000 * ex["width"]:.0f}, cuts host {bool(ok)}',
                         "outside_mm": 0.0, "ok": bool(ok)})
            continue
        b = ac.call("Get3DBoundingBoxes", {"elements": e})["boundingBoxes3D"][0]["boundingBox3D"]
        x = ac.call("GetDetailsOfElements", {"elements": e})["detailsOfElements"][0]
        dt = x["details"]
        a = np.array([b["xMin"], b["yMin"], b["zMin"]])
        c = np.array([b["xMax"], b["yMax"], b["zMax"]])
        out = (np.maximum(lo - a, 0).max() + np.maximum(c - hi, 0).max()) * 1000
        tol = 2.5 if "G0" in rule0 else 2.0                  # silhouette reads: 1 mm pixels + smoothing
        checks, setting, rule = [out <= tol], "-", rule0
        if x["type"] == "Wall":
            rule += " B2"
            checks += [dt["referenceLineLocation"] == "Outside", dt["flipped"] is True, dt["structureType"] == "Basic",
                       abs(dt["begThickness"] - p.params["thickness"]) < 1e-4]
            setting = f'{dt["referenceLineLocation"]}, flipped {dt["flipped"]}, t{dt["begThickness"] * 1000:.0f}'
        elif x["type"] == "Slab":
            rule += " B1" if "B1" not in rule else ""
            checks.append(dt.get("referencePlaneLocation") == "Top")
            setting = f'ref {dt.get("referencePlaneLocation")}, t{dt["thickness"] * 1000:.0f}'
        rows.append({"id": x["id"], "type": x["type"], "rules": rule, "what": why.split(" [")[0][:48],
                     "settings": setting, "outside_mm": round(out, 1), "ok": all(checks)})
        if x["type"] != "Morph":
            boxes.setdefault(src, []).append((x["id"], a, c, _foot(x, a, c)))
clash = []
# footprints: walls = reference line / arc offset by the thickness to the left (Outside + flipped); others = box
allb = [b for bl in boxes.values() for b in bl]                  # every pair, across source pieces too
for bl in [allb]:
    for i in range(len(bl)):
        for j in range(i + 1, len(bl)):
            if bl[i][0].rsplit("-", 1)[0] == bl[j][0].rsplit("-", 1)[0] and bl[i][0].count("-") >= 5:
                continue                                     # segments of one wall path: Archicad joins them
            dz = min(bl[i][2][2], bl[j][2][2]) - max(bl[i][1][2], bl[j][1][2])
            if dz <= 0.0005:
                continue
            ov = bl[i][3].intersection(bl[j][3]).area
            if ov > 5e-5:                                    # > 50 mm2 in plan
                clash.append((bl[i][0], bl[j][0], f"{ov * 1e6:.0f} mm2 x {dz * 1000:.0f} mm"))
for row in rows:
    print(" | ".join(str(v) for v in row.values()))
n_ok = sum(x["ok"] for x in rows)
print(f"\nchecks pass: {n_ok}/{len(rows)}   board overlaps: {len(clash)} {clash}")
(ROOT / "out" / f"{fx.stem}.proof.json").write_text(json.dumps({"rows": rows, "clash": clash, "pass": n_ok,
                                                                 "total": len(rows)}, indent=1), encoding="utf-8")
