"""FreeCAD / STEP / BREP -> N3DR fixture JSON (exact B-rep input route, like Rhino).

Usage: python -I scripts/read_freecad.py <file.FCStd|.step|.stp|.brep> <name> [--dev 0.0005]
- FCStd: the document is NOT opened (it can reference scripted objects). The zip is read as data: GuiDocument.xml
  gives the visible objects, only their stored shapes (<obj>.Shape.brp) are loaded. Sketches / 2D shapes are dropped.
- Every compound is split into solids: one solid = one part (PathArrays / arrays give their repeated members).
- Tessellation runs in headless FreeCADCmd (shape.tessellate, deviation --dev metres). FreeCAD units mm -> metres.
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def find_freecad():
    """FreeCADCmd: $FREECADCMD, then PATH, then the usual install folders (newest first)."""
    for c in (os.environ.get("FREECADCMD"), shutil.which("FreeCADCmd"), shutil.which("freecadcmd")):
        if c and Path(c).exists():
            return Path(c)
    found = [*Path(os.environ.get("ProgramFiles", "C:/Program Files")).glob("FreeCAD*/bin/FreeCADCmd.exe"),
             *Path("/Applications").glob("FreeCAD*.app/Contents/Resources/bin/freecadcmd")]
    return sorted(found)[-1] if found else None



INNER = r'''
import json, os, Part
job = json.load(open(os.environ["N3DR_JOB"]))
parts = []
for src in job["shapes"]:
    s = Part.Shape()
    s.read(src["path"])
    for i, so in enumerate(s.Solids):
        if so.Volume < 1e-3:                      # mm3: degenerate
            continue
        V, F = so.tessellate(job["dev_mm"])
        parts.append({"vertices": [[v.x, v.y, v.z] for v in V], "faces": [list(f) for f in F],
                      "name": src["name"] + ("" if len(s.Solids) == 1 else "_%02d" % i), "group": src["name"],
                      "colour": src.get("colour"), "volume_mm3": so.Volume})
json.dump(parts, open(job["out"], "w"))
'''


def visible_shapes(fc: Path, tmp: Path) -> list[dict]:
    z = zipfile.ZipFile(fc)
    names = set(z.namelist())
    gui = ET.fromstring(z.read("GuiDocument.xml"))
    doc = ET.fromstring(z.read("Document.xml"))
    types = {o.get("name"): o.get("type") for o in doc.iter("Object") if o.get("type")}
    shape_file = {}                                # object -> stored shape file (0.20: PartShapeN.brp; 0.21+: <obj>.Shape.brp)
    od = doc.find("ObjectData")
    for o in (od if od is not None else []):
        for p in o.iter("Property"):
            if p.get("name") == "Shape":
                part = p.find("Part")
                if part is not None and part.get("file"):
                    shape_file[o.get("name")] = part.get("file")
    # a visible PartDesign Body already holds its tip feature's result: skip its features
    in_body = set()
    for o in (od if od is not None else []):
        if types.get(o.get("name")) == "PartDesign::Body":
            for p in o.iter("Property"):
                if p.get("name") == "Group":
                    in_body |= {lk.get("value") for lk in p.iter("Link")}
    out = []
    for vp in gui.iter("ViewProvider"):
        n = vp.get("name")
        vis, colour = False, None
        for p in vp.iter("Property"):
            if p.get("name") == "Visibility":
                b = p.find("Bool")
                vis = b is not None and b.get("value") == "true"
            elif p.get("name") == "ShapeColor" and p.find("PropertyColor") is not None:
                c = int(p.find("PropertyColor").get("value"))
                colour = [((c >> 24) & 255) / 255, ((c >> 16) & 255) / 255, ((c >> 8) & 255) / 255]
        f = shape_file.get(n, f"{n}.Shape.brp")
        if (not vis or f not in names or z.getinfo(f).file_size == 0 or "Sketch" in (types.get(n) or "")
                or n in in_body or (types.get(n) or "").startswith("App::")):
            continue
        dst = tmp / f
        dst.write_bytes(z.read(f))
        out.append({"name": n, "path": str(dst), "colour": colour})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("name")
    ap.add_argument("--dev", type=float, default=0.0005)
    a = ap.parse_args()
    src = Path(a.file).resolve()
    exe = find_freecad()
    if exe is None:
        raise SystemExit("FreeCAD not found: install FreeCAD 1.x, or set FREECADCMD to its FreeCADCmd")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if src.suffix.lower() == ".fcstd":
            shapes = visible_shapes(src, tmp)
        else:
            shapes = [{"name": src.stem, "path": str(src)}]
        job = {"shapes": shapes, "dev_mm": a.dev * 1000, "out": str(tmp / "parts.json")}
        (tmp / "job.json").write_text(json.dumps(job), encoding="utf-8")
        (tmp / "inner.py").write_text(INNER, encoding="utf-8")
        r = subprocess.run([str(exe), str(tmp / "inner.py")], capture_output=True, text=True,
                           env={**os.environ, "N3DR_JOB": str(tmp / "job.json")}, cwd=td)
        if not (tmp / "parts.json").exists():
            print(r.stdout[-2000:], r.stderr[-2000:])
            raise SystemExit("FreeCAD tessellation failed")
        raw = json.loads((tmp / "parts.json").read_text(encoding="utf-8"))
    parts, materials = [], {}
    for p in raw:
        layer = p["group"].rstrip("0123456789") or p["group"]
        if p["colour"]:
            layer = "colour_" + "".join(f"{int(c * 255):02x}" for c in p["colour"])
            materials[layer] = {"name": layer, "colour": p["colour"]}
        parts.append({"vertices": [{"x": x / 1000, "y": y / 1000, "z": z / 1000} for x, y, z in p["vertices"]],
                      "polygons": [{"vertexIds": f} for f in p["faces"]],
                      "meta": {"name": p["name"], "layer": layer, "rhino_type": "Brep", "mesh_faces": len(p["faces"]),
                               "closed": True, "index": len(parts), "source_group": p["group"]}})
    groups = {}
    for k, p in enumerate(parts):
        groups.setdefault(p["meta"]["source_group"], []).append(k)
    out = {"source": "freecad", "path": str(src), "unit_scale": 0.001, "parts": parts,
           "groups": [list(range(len(parts)))], "source_groups": groups, "materials": materials}
    (ROOT / "fixtures" / f"{a.name}.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"{len(shapes)} visible shapes -> {len(parts)} solid parts -> fixtures/{a.name}.json")


if __name__ == "__main__":
    main()
