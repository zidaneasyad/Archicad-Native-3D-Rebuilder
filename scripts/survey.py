"""Rule G00, survey before analysis: look at the object like a measured survey before any part-by-part reading.

Usage:  python scripts/survey.py <model.glb|.fbx|.obj> <name> [--res 0.005]
Blender (headless, factory settings, auto-exec off) takes viewport screenshots with orthographic cameras:
4 elevations, key plan, plan cuts at the datums, sections (the camera's clip plane is the cut).
This script lays them out as one sheet with datum lines and section marks:
out/<name>.survey.png (read by the agent), out/<name>.survey.pdf (for the user), out/<name>.survey.json.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("name")
ap.add_argument("--res", default="0.005")
a = ap.parse_args()

t0 = time.time()
shots = ROOT / "out" / f"{a.name}.survey_views"
r = subprocess.run([str(BLENDER), "--factory-startup", "--disable-autoexec", "-b", "--python",
                    str(ROOT / "scripts" / "survey_blender.py"), "--", str(Path(a.model).resolve()), str(shots), a.res],
                   capture_output=True, text=True)
if "SURVEY_DONE" not in r.stdout:
    print(r.stdout[-3000:], r.stderr[-3000:])
    raise SystemExit("blender survey failed")
info = json.loads((shots / "views.json").read_text(encoding="utf-8"))
t_blender = time.time() - t0

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

V = info["views"]
cols = 4
rows = int(np.ceil(len(V) / cols))
fig, axs = plt.subplots(rows, cols, figsize=(cols * 6, rows * 5.0))
LO = np.array(info["lo"])
for axx in axs.ravel():
    axx.axis("off")
for axx, v in zip(axs.ravel(), V):
    axx.axis("on")
    img = np.asarray(Image.open(shots / v["file"]).convert("L"))
    m_mm = 100.0                                             # shot margin; 0 = object's own near corner
    w_mm, h_mm = (v["u"][1] - v["u"][0]) * 1000, (v["v"][1] - v["v"][0]) * 1000
    ou, ov = -m_mm, -m_mm
    axx.imshow(img, cmap="gray", vmin=0, vmax=255, extent=[ou, ou + w_mm, ov, ov + h_mm], interpolation="bilinear")
    if v["name"].startswith(("ELEVATION", "SECTION")):
        for z in info["datums_mm"]:
            axx.axhline(z, color="b", lw=0.5, ls=":")
        axx.set_yticks(info["datums_mm"])
    if v["name"] == "KEY PLAN":
        ex = info["overall_mm"]
        for s in info["sections"]:
            if s["plane"] == "x":
                axx.plot([s["at_mm"]] * 2, [-150, ex[1] + 150], "r--", lw=1)
                axx.text(s["at_mm"], ex[1] + 200, s["name"], color="r", ha="center", fontsize=11, weight="bold")
            else:
                axx.plot([-150, ex[0] + 150], [s["at_mm"]] * 2, "r--", lw=1)
                axx.text(-300, s["at_mm"], s["name"], color="r", va="center", fontsize=11, weight="bold")
    axx.set_aspect("equal")
    axx.set_title(v["name"], fontsize=10, loc="left", weight="bold")
    axx.tick_params(labelsize=7)
ex = info["overall_mm"]
fig.suptitle(f"{a.name}: survey sheet (G00)   overall {ex[0]:.0f} x {ex[1]:.0f} x {ex[2]:.0f} mm   "
             f"datums {info['datums_mm']} mm   plan cuts {info['plan_cuts_mm']}   ({info['faces']} faces)",
             fontsize=12, x=0.01, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.97])
out = ROOT / "out" / f"{a.name}.survey"
fig.savefig(str(out) + ".png", dpi=110)
fig.savefig(str(out) + ".pdf")
info["seconds"]["blender_total"] = round(t_blender, 1)
info["seconds"]["total"] = round(time.time() - t0, 1)
Path(str(out) + ".json").write_text(json.dumps({k: info[k] for k in info if k != "views"}, indent=1), encoding="utf-8")
print(json.dumps(info["seconds"]), info["datums_mm"], info["plan_cuts_mm"], info["sections"])
print(str(out) + ".png")
