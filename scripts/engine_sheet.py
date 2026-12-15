"""Confidence sheet (docs/ENGINE.md s5): the survey views tinted per source part by the engine's decision.

Usage:  python scripts/engine_sheet.py <name>        reads out/<name>.engine.json + out/<name>.engine/views.json
Green = build (confidence >= 0.80), amber = flag, red = ask, grey = skip / object. Writes out/<name>.engine.png.
The part-ID pass makes this exact: pixel colour (k + 1) is source part k.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
name = sys.argv[1]
eng = json.loads((ROOT / "out" / f"{name}.engine.json").read_text(encoding="utf-8"))
vdir = ROOT / "out" / f"{name}.engine"
views = json.loads((vdir / "views.json").read_text(encoding="utf-8"))
COL = {"build": (46, 160, 67), "flag": (230, 160, 20), "ask": (210, 50, 40),
       "skip": (170, 170, 170), "object": (170, 170, 170)}
lut = np.zeros((1 << 16, 3), np.uint8) + 255                 # id -> colour (white = background / no decision)
conf = {}
for d in eng["decisions"]:
    lut[d["part"] + 1] = COL.get(d["action"], (120, 120, 120))
    conf[d["part"]] = d.get("confidence")

V = [v for v in views["views"] if not v["name"].startswith("PLAN CUT")] + \
    [v for v in views["views"] if v["name"].startswith("PLAN CUT")][:2]
cols = 3
rows = int(np.ceil(len(V) / cols))
fig, axs = plt.subplots(rows, cols, figsize=(cols * 7, rows * 4.6))
for ax in axs.ravel():
    ax.axis("off")
for ax, v in zip(axs.ravel(), V):
    rgb = np.asarray(Image.open(vdir / v["id"]).convert("RGB")).astype(np.int64)
    ids = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    tint = lut[np.clip(ids, 0, len(lut) - 1)].astype(float)
    line = np.asarray(Image.open(vdir / v["beauty"]).convert("L"), float)[..., None] / 255
    img = (tint * (0.35 + 0.65 * line)).astype(np.uint8)       # keep the drawn edges readable
    ax.imshow(img)
    ax.set_title(v["name"], loc="left", fontsize=10, weight="bold")
t = eng["totals"]["decisions_by_action"]
fig.legend(handles=[Patch(color=np.array(COL[k]) / 255, label=f"{k} ({t.get(k, 0)})")
                    for k in ("build", "flag", "ask", "skip")], loc="upper right", ncol=4, fontsize=11)
lt = eng["totals"]["lowered"]
fig.suptitle(f"{name}: engine confidence   native share {lt['native_share']:.1%}   "
             f"build >= 0.80, flag >= 0.55, ask below", x=0.01, ha="left", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = ROOT / "out" / f"{name}.engine.png"
fig.savefig(out, dpi=100)
print(out)
