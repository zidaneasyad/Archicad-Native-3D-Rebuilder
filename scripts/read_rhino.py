"""Route A: .3dm -> fixtures/<name>.json (common parts format + object clusters).

Usage:  python scripts/read_rhino.py "<file.3dm>" <name>
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n3dr.rhino_in import read_3dm  # noqa: E402

data = read_3dm(sys.argv[1])
name = sys.argv[2] if len(sys.argv) > 2 else Path(sys.argv[1]).stem
out = ROOT / "fixtures" / f"{name}.json"
out.write_text(json.dumps(data), encoding="utf-8")
print(f"{len(data['parts'])} parts in {len(data['groups'])} objects -> {out}")
for gi, g in enumerate(data["groups"]):
    import numpy as np
    V = np.array([[v["x"], v["y"], v["z"]] for i in g for v in data["parts"][i]["vertices"]])
    size = (V.max(0) - V.min(0)) * 1000
    names = {data["parts"][i]["meta"]["block"] or "" for i in g} - {""}
    print(f"  G{gi:02d} {len(g):3d} parts  size {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm  min z {V[:,2].min():.3f} {sorted(names)}")
