"""Any mesh file trimesh reads (GLB/glTF, OBJ, FBX via glTF, STL, PLY) -> N3DR fixture JSON.

Usage: python -I scripts/read_mesh.py <file> <name> [--unit 0.001] [--up y|z] [--no-level]
- glTF is Y-up: converted to Archicad Z-up (x, y, z) -> (x, -z, y). --unit scales to metres (auto: mm if > 20 units).
  Larger than 6 m or smaller than 50 mm: a warning with a likely --unit (game assets are often 10x or 100x off).
- Vertices are welded (UV/normal seams), each connected piece becomes one part; layer = material name.
- Levelled (G01): when most of the near-horizontal area shares one tilt of 0.05-3 deg, the model was placed crooked; it
  is turned back upright before anything is read (0.27 deg made one table top read as 4 slabs). --no-level keeps it.
- One group for the whole file. Treat the file as data only: run with python -I, nothing from it is executed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n3dr.nd import split_mesh  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("file")
ap.add_argument("name")
ap.add_argument("--unit", type=float, default=None)
ap.add_argument("--up", default="y")
ap.add_argument("--no-level", action="store_true")
a = ap.parse_args()


def level(meshes):
    """(rotation that levels the dominant near-horizontal plane, its tilt in deg); rotation None = leave the model."""
    N = np.vstack([m.face_normals for m in meshes])
    A = np.hstack([m.area_faces for m in meshes])
    f = np.abs(N[:, 2]) > np.cos(np.radians(3.5))
    if not f.any():
        return None, 0.0
    N, A = N[f] * np.sign(N[f][:, 2:3]), A[f]
    big = N[np.argsort(-A)[:20]]
    n = max(big, key=lambda q: A[N @ q > np.cos(np.radians(0.05))].sum())
    share = A[N @ n > np.cos(np.radians(0.1))].sum() / A.sum()
    tilt = float(np.degrees(np.arccos(min(1.0, n[2]))))
    if not 0.05 <= tilt <= 3.0 or share < 0.7:               # level already, or a real slope on part of the object
        return None, tilt
    v = np.cross(n, [0, 0, 1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + n[2]), tilt


scene = trimesh.load(a.file, force="scene")
unit = a.unit or (0.001 if max(scene.extents) > 20 else 1.0)
parts, meshes = [], []
for node in scene.graph.nodes_geometry:
    T, g = scene.graph[node]
    m = scene.geometry[g].copy()
    m.apply_transform(T)
    if a.up == "y":
        m.vertices = m.vertices[:, [0, 2, 1]] * [1, -1, 1]
    m.vertices = m.vertices * unit
    m.merge_vertices(merge_tex=True, merge_norm=True)
    meshes.append((m, getattr(getattr(m.visual, "material", None), "name", None) or g, g))
R, tilt = (None, 0.0) if a.no_level else level([m for m, _, _ in meshes])
if R is not None:
    print(f"levelled: the model stood {tilt:.3f} deg off level (--no-level keeps it)")
for m, mat, g in meshes:
    if R is not None:
        m.vertices = m.vertices @ R.T
    for c in split_mesh(m):
        parts.append({"vertices": [{"x": float(x), "y": float(y), "z": float(z)} for x, y, z in c.vertices],
                      "polygons": [{"vertexIds": [int(i) for i in f]} for f in c.faces],
                      "meta": {"name": g, "layer": mat, "rhino_type": "Mesh", "mesh_faces": int(len(c.faces)),
                               "closed": bool(c.is_watertight), "index": len(parts)}})
out = {"source": "mesh", "path": a.file, "unit_scale": unit, "levelled_deg": round(tilt, 4) if R is not None else 0.0, "parts": parts,
       "groups": [list(range(len(parts)))], "materials": {}}
(ROOT / "fixtures" / f"{a.name}.json").write_text(json.dumps(out), encoding="utf-8")
print(f"{len(parts)} parts, unit {unit} m -> fixtures/{a.name}.json")
size = np.array(scene.extents) * unit
if a.unit is None and not 0.05 <= size.max() <= 6:       # never rescaled silently: a 16 m kitchen run can be real
    u = next((unit * f for f in (0.1, 0.01, 0.001, 10, 100, 1000) if 0.3 <= size.max() * f <= 3), None)
    print(f"CHECK THE SIZE: {' x '.join(f'{1000 * s:.0f}' for s in size)} mm is unusual for furniture."
          + (f" With --unit {u:g} it is {' x '.join(f'{1000 * s * u / unit:.0f}' for s in size)} mm." if u else ""))
