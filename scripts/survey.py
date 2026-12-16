"""Rule G00, survey before analysis: look at the object like a measured survey before any part-by-part reading.

Usage:  python scripts/survey.py <model.glb|.obj|.stl | fixtures/<name>.json> <name> [--res 0.005]
A model file is first read into fixtures/<name>.json (scripts/read_mesh.py). Views: 4 elevations, key plan, plan cuts at
the datums, sections (n3dr/engine/render.py), laid out as one sheet with datum lines and section marks:
out/<name>.survey.png (read by the agent), .pdf (for the user), .json. Ground planes are left out (A15).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n3dr.classify import bodies_of  # noqa: E402
from n3dr.dense import scene_parts  # noqa: E402
from n3dr.engine.render import MARGIN, render  # noqa: E402
from n3dr.sheet import font, panel, sheet  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("name")
ap.add_argument("--res", type=float, default=0.005)
ap.add_argument("--unit", help="metres per unit of the model file (see the size warning of read_mesh.py)")
a = ap.parse_args()
src = Path(a.model)
if src.suffix.lower() != ".json":
    if src.suffix.lower() == ".fbx":
        raise SystemExit("FBX: export it as GLB first (e.g. from Blender), then run this on the GLB")
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "read_mesh.py"), str(src.resolve()), a.name]
                   + (["--unit", a.unit] if a.unit else []), check=True)
    src = ROOT / "fixtures" / f"{a.name}.json"
bodies = bodies_of(json.loads(src.read_text(encoding="utf-8")))
props = scene_parts([np.array([[q["x"], q["y"], q["z"]] for q in b["vertices"]]) for b in bodies])
shots = ROOT / "out" / f"{a.name}.survey_views"
info = render(src, shots, a.res, skip=props)
ext = info["overall_mm"]


def marks(v):
    """Datum lines on elevations and sections, section lines on the key plan (mm from the object's near corner)."""
    r, H, m = v["res_m"] * 1000, v["px"][1], MARGIN * 1000
    x, y = (lambda mm: (mm + m) / r), (lambda mm: H - (mm + m) / r)

    def draw(d, px, box):
        if v["name"].startswith(("ELEVATION", "SECTION")):
            last = 1e9
            for z in info["datums_mm"]:
                py = px(0, y(z))[1]
                for q in range(int(box[0]), int(box[2]), 8):
                    d.line([q, py, q + 3, py], fill=(60, 60, 230))
                if last - py >= 12:                          # labels never overlap
                    d.text((64, py), f"{z:g}", fill=(60, 60, 230), font=font(12), anchor="rm")
                    last = py
        elif v["name"] == "KEY PLAN":
            for s in info["sections"]:
                at = s["at_mm"]
                p, q = (px(x(at), y(ext[1] + 80)), px(x(at), y(-80))) if s["plane"] == "x" else \
                    (px(x(-80), y(at)), px(x(ext[0] + 80), y(at)))
                d.line([p, q], fill=(220, 30, 30))
                d.text(p, s["name"], fill=(220, 30, 30), font=font(16), anchor="mb" if s["plane"] == "x" else "rm")
    return draw


cells = [panel(Image.open(shots / v["beauty"]), 620, 500, v["name"], marks(v)) for v in info["views"]]
img = sheet(cells, 4, f"{a.name}: survey sheet (G00)   overall {ext[0]:.0f} x {ext[1]:.0f} x {ext[2]:.0f} mm   "
                      f"datums {', '.join(f'{z:g}' for z in info['datums_mm'])} mm   plan cuts {info['plan_cuts_mm']}   ({info['faces']} faces)")
out = ROOT / "out" / f"{a.name}.survey"
img.save(f"{out}.png")
img.save(f"{out}.pdf", resolution=110)
Path(f"{out}.json").write_text(json.dumps({k: info[k] for k in info if k not in ("views", "visible")}, indent=1), encoding="utf-8")
print(info["seconds"], info["datums_mm"], info["plan_cuts_mm"], info["sections"])
print(f"{out}.png")
