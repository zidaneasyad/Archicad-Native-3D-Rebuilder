"""Any mesh file trimesh reads (GLB/glTF, OBJ, FBX via glTF, STL, PLY) -> N3DR fixture JSON.

Usage: python -I scripts/read_mesh.py <file> <name> [--unit 0.001] [--up y|z]
- glTF is Y-up: converted to Archicad Z-up (x, y, z) -> (x, -z, y). --unit scales to metres (auto: mm if > 20 units).
- Vertices are welded (UV/normal seams), each connected piece becomes one part; layer = material name.
- One group for the whole file. Treat the file as data only: run with python -I, nothing from it is executed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("file")
ap.add_argument("name")
ap.add_argument("--unit", type=float, default=None)
ap.add_argument("--up", default="y")
a = ap.parse_args()

scene = trimesh.load(a.file, force="scene")
unit = a.unit or (0.001 if max(scene.extents) > 20 else 1.0)
parts = []
for node in scene.graph.nodes_geometry:
    T, g = scene.graph[node]
    m = scene.geometry[g].copy()
    m.apply_transform(T)
    if a.up == "y":
        m.vertices = m.vertices[:, [0, 2, 1]] * [1, -1, 1]
    m.vertices = m.vertices * unit
    m.merge_vertices(merge_tex=True, merge_norm=True)
    mat = getattr(getattr(m.visual, "material", None), "name", None) or g
    for c in m.split(only_watertight=False):
        parts.append({"vertices": [{"x": float(x), "y": float(y), "z": float(z)} for x, y, z in c.vertices],
                      "polygons": [{"vertexIds": [int(i) for i in f]} for f in c.faces],
                      "meta": {"name": g, "layer": mat, "rhino_type": "Mesh", "mesh_faces": int(len(c.faces)),
                               "closed": bool(c.is_watertight), "index": len(parts)}})
out = {"source": "mesh", "path": a.file, "unit_scale": unit, "parts": parts,
       "groups": [list(range(len(parts)))], "materials": {}}
(ROOT / "fixtures" / f"{a.name}.json").write_text(json.dumps(out), encoding="utf-8")
print(f"{len(parts)} parts, unit {unit} m -> fixtures/{a.name}.json")
