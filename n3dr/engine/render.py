"""Stage 0 LOOK of the N3DR engine: beauty + part-ID passes per survey view, rendered from the fixture JSON.

    python -m n3dr.engine.render fixtures/<name>.json [--res 0.004] [--out out/<name>.engine]

Output (out/<name>.engine/): views.json + <view>.beauty.png + <view>.id.png. Contract: docs/ENGINE.md section 5.
ID pass: part k is flat colour RGB = (k + 1) as 24-bit int (R high byte), background 0, no anti-aliasing.
"""
import argparse
import json
import subprocess
import time
from itertools import chain
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BLENDER = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
SCRIPT = ROOT / "scripts" / "engine_render_blender.py"


def _pack(fixture: Path, npz: Path) -> int:
    """Fixture JSON -> flat arrays (one pass over vertices/polygon ids, no per-face geometry work)."""
    d = json.loads(fixture.read_text(encoding="utf-8"))
    s = float(d.get("unit_scale", 1.0))
    parts = d["parts"]
    vc = [len(p["vertices"]) for p in parts]
    V = np.array([(v["x"], v["y"], v["z"]) for p in parts for v in p["vertices"]], dtype=np.float64).reshape(-1, 3)
    pl = [[len(q["vertexIds"]) for q in p["polygons"]] for p in parts]
    fc = [len(x) for x in pl]
    loops = np.fromiter(chain.from_iterable(q["vertexIds"] for p in parts for q in p["polygons"]), dtype=np.int64)
    tot = np.fromiter(chain.from_iterable(pl), dtype=np.int64)
    np.savez(npz, V=V, vc=np.array(vc), loops=loops, tot=tot, fc=np.array(fc), unit=np.array(1.0))
    return len(parts)


def _decode(png: Path, n_parts: int):
    a = np.asarray(Image.open(png).convert("RGB")).astype(np.int64)
    ids = (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]
    return np.bincount(ids.ravel(), minlength=n_parts + 1)


def render(fixture_path, outdir, res=0.004) -> dict:
    t0 = time.time()
    fixture_path, outdir = Path(fixture_path).resolve(), Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    npz = outdir / "_parts.npz"
    n = _pack(fixture_path, npz)
    t_pack = time.time() - t0
    r = subprocess.run([str(BLENDER), "--factory-startup", "--disable-autoexec", "-b", "--python", str(SCRIPT), "--",
                        str(npz), str(outdir), str(res)], capture_output=True, text=True)
    if "ENGINE_RENDER_DONE" not in r.stdout:
        raise RuntimeError("blender failed\n" + r.stdout[-3000:] + r.stderr[-3000:])
    info = json.loads((outdir / "views_raw.json").read_text(encoding="utf-8"))
    t_dec = time.time()
    visible = {str(k): {} for k in range(n)}
    bad = 0
    for v in info["views"]:
        cnt = _decode(outdir / v["id"], n)
        bad += int(cnt[n + 1:].sum())                        # decoded ids above the last part = corrupt
        for k in np.nonzero(cnt[1:n + 1])[0]:
            visible[str(int(k))][v["name"]] = int(cnt[k + 1])
    info["visible"] = {k: v for k, v in visible.items() if v}
    info["invalid_id_pixels"] = bad
    info["source"] = fixture_path.name
    info["seconds"] = {"pack": round(t_pack, 1), "blender": info["seconds"], "decode": round(time.time() - t_dec, 1),
                       "total": round(time.time() - t0, 1)}
    (outdir / "views.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    (outdir / "views_raw.json").unlink()
    npz.unlink()
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture")
    ap.add_argument("--res", type=float, default=0.004)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or ROOT / "out" / f"{Path(a.fixture).stem}.engine"
    info = render(a.fixture, out, a.res)
    vis = info["visible"]
    print(f"views {len(info['views'])}  parts seen {len(vis)}  invalid-id px {info['invalid_id_pixels']}  "
          f"seconds {info['seconds']}")
