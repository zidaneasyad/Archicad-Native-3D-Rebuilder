"""Look first (rule G0): render a fixture as front / side / top / iso views so the macro shapes are read visually
before any measuring. Flat-shaded painter's render, orthographic. Usage: python scripts/look.py fixtures/<name>.json
-> out/<name>.look.png
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
fx = Path(sys.argv[1])
d = json.loads(fx.read_text(encoding="utf-8"))
sys.path.insert(0, str(ROOT))
from n3dr.dense import scene_parts  # noqa: E402
VV = [np.array([[q["x"], q["y"], q["z"]] for q in b["vertices"]]) for b in d["parts"]]
skip = scene_parts(VV)                                       # rule A15: ground planes are scene, not object
tris = []
for i, b in enumerate(d["parts"]):
    if i in skip:
        continue
    v = np.array([[q["x"], q["y"], q["z"]] for q in b["vertices"]])
    for p in b.get("polygons", []):
        ids = p["vertexIds"]
        for i in range(1, len(ids) - 1):
            tris.append(v[[ids[0], ids[i], ids[i + 1]]])
T = np.array(tris)
lo, hi = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0)
T = T - (lo + hi) / 2
R = float(np.linalg.norm(hi - lo)) / 2

# view: (right, up, towards viewer) unit vectors
def view(az, el):
    a, e = np.radians(az), np.radians(el)
    f = np.array([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)])   # towards viewer
    r = np.cross([0, 0, 1], f)
    r = r / np.linalg.norm(r) if np.linalg.norm(r) > 1e-6 else np.array([1.0, 0, 0])
    return r, np.cross(f, r), f

VIEWS = [("FRONT", 0, 0), ("SIDE (right)", 90, 0), ("TOP", 0, 89.9), ("ISO", 35, 25)]
S = 520
light = np.array([0.4, -0.6, 0.7])
light /= np.linalg.norm(light)
n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-15)
sheet = Image.new("RGB", (2 * S, 2 * S + 40), "white")
for i, (name, az, el) in enumerate(VIEWS):
    r, u, f = view(az, el)
    img = Image.new("RGB", (S, S), "white")
    dr = ImageDraw.Draw(img)
    px = np.stack([T @ r, T @ u], -1) / R * (S * 0.46) + S / 2
    px[..., 1] = S - px[..., 1]
    depth = (T @ f).mean(1)
    facing = n @ f
    shade = 0.25 + 0.75 * np.abs(n @ light)
    for t in np.argsort(depth):
        if abs(facing[t]) < 1e-3:
            continue
        g = int(70 + 170 * shade[t])
        dr.polygon([tuple(p) for p in px[t]], fill=(g, g, int(g * 0.97)))
    sheet.paste(img, ((i % 2) * S, (i // 2) * S + 40))
    ImageDraw.Draw(sheet).text(((i % 2) * S + 8, (i // 2) * S + 44), name, fill="black")
ImageDraw.Draw(sheet).text((8, 12), f"{fx.stem}: {np.round((hi - lo) * 1000).astype(int).tolist()} mm, "
                                     f"{len(T)} triangles", fill="black")
out = ROOT / "out" / f"{fx.stem}.look.png"
sheet.save(out)
print(out)
