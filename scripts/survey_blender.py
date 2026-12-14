"""Runs INSIDE Blender (called by scripts/survey.py). Draws the survey views of a 3D file with real cameras:
orthographic elevations, top plan, plan cuts and sections (the camera's clip plane is the cut).
Writes PNGs + views.json into the out folder given after '--'.

blender --factory-startup --disable-autoexec -b --python survey_blender.py -- <model.glb|fbx> <outdir> [res_m]
"""
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

t0 = time.time()
argv = sys.argv[sys.argv.index("--") + 1:]
src, outdir = Path(argv[0]), Path(argv[1])
RES = float(argv[2]) if len(argv) > 2 else 0.005
outdir.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
if src.suffix.lower() in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=str(src))
elif src.suffix.lower() == ".fbx":
    bpy.ops.import_scene.fbx(filepath=str(src))
else:
    bpy.ops.wm.obj_import(filepath=str(src))
print("STEP imported", flush=True)
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
W0 = {o.name: o.matrix_world.copy() for o in meshes}
for o in meshes:                                               # instances share one mesh: copy before baking
    o.parent = None
    if o.data.users > 1:
        o.data = o.data.copy()
for o in meshes:                                               # bake transforms: world coordinates in the data
    o.data.transform(W0[o.name])
    o.matrix_world = Matrix.Identity(4)
    o.data.update()


def box(o):
    n = len(o.data.vertices)
    c = np.empty(n * 3)
    o.data.vertices.foreach_get("co", c)
    c = c.reshape(-1, 3)
    return c.min(0), c.max(0)


print("STEP baked", flush=True)
B = {o.name: box(o) for o in meshes if len(o.data.vertices)}
# A15: a flat sheet whose plan is > 2x everything else is scene, not object
for o in list(meshes):
    if o.name not in B:
        continue
    lo, hi = B[o.name]
    e = hi - lo
    rest = [B[k] for k in B if k != o.name]
    if e.min() <= 0.001 and rest:
        rl, rh = np.min([r[0] for r in rest], 0), np.max([r[1] for r in rest], 0)
        re = rh - rl
        if e[0] * e[1] > 2 * re[0] * re[1]:
            del B[o.name]
            bpy.data.objects.remove(o)
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
print("STEP scene-removed", flush=True)
LO = np.min([B[o.name][0] for o in meshes], 0)
HI = np.max([B[o.name][1] for o in meshes], 0)
EXT, CEN = HI - LO, (LO + HI) / 2

# ---- datums from the area of horizontal faces; section lines from plan density ----------------------------
nrm, area, cen = [], [], []
for o in meshes:
    p = o.data.polygons
    n = len(p)
    a_ = np.empty(n * 3)
    p.foreach_get("normal", a_)
    nrm.append(a_.reshape(-1, 3))
    a_ = np.empty(n)
    p.foreach_get("area", a_)
    area.append(a_)
    a_ = np.empty(n * 3)
    p.foreach_get("center", a_)
    cen.append(a_.reshape(-1, 3))
nrm, area, cen = np.concatenate(nrm), np.concatenate(area), np.concatenate(cen) - LO
hz = np.abs(nrm[:, 2]) > 0.95
bins = np.round(cen[hz, 2] / 0.002).astype(int)
acc = np.bincount(bins - bins.min(), weights=area[hz]) if hz.any() else np.zeros(1)
lv = [(i + bins.min()) * 0.002 for i in np.nonzero(acc >= 0.02 * EXT[0] * EXT[1])[0]]
datums = []
for z in [0.0] + sorted(lv) + [float(EXT[2])]:
    if not datums or z - datums[-1] > 0.010:
        datums.append(round(float(z), 4))
plan_cuts = [round((datums[i] + datums[i + 1]) / 2, 4) for i in range(len(datums) - 1)
             if datums[i + 1] - datums[i] >= 0.15]
G = 0.05
pm = np.zeros((int(EXT[1] / G) + 2, int(EXT[0] / G) + 2))
np.add.at(pm, ((cen[:, 1] / G).astype(int), (cen[:, 0] / G).astype(int)), area)
occ = pm > 0
sections = []
for axis, prof in ((0, occ.sum(0)), (1, occ.sum(1))):
    picked = []
    for k in np.argsort(-prof):
        c = (k + 0.5) * G
        if prof[k] and all(abs(c - q) > 0.6 for q in picked) and 0.1 < c < EXT[axis] - 0.1:
            picked.append(c)
        if len(picked) == 2:
            break
    sections += [(axis, round(float(c), 3)) for c in sorted(picked)]
print("STEP datums", flush=True)
t_geo = time.time() - t0

# ---- render setup: Workbench, flat white, outlines + ridges = line drawing ----------------------------------
print("STEP setup", flush=True)
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sh = sc.display.shading
sh.light = "FLAT"
sh.color_type = "SINGLE"
sh.single_color = (0.92, 0.92, 0.92)
sh.show_object_outline = True
sh.object_outline_color = (0, 0, 0)
sh.show_cavity = True
sh.cavity_type = "SCREEN"
sh.curvature_ridge_factor = 2.0
sh.curvature_valley_factor = 2.0
sh.show_backface_culling = False
sc.world = bpy.data.worlds.new("W")
sc.world.color = (1, 1, 1)
sc.render.film_transparent = False
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "PNG"
cam_d = bpy.data.cameras.new("C")
cam_d.type = "ORTHO"
cam = bpy.data.objects.new("C", cam_d)
sc.collection.objects.link(cam)
sc.camera = cam
X, Y, Z = np.eye(3)
L = float(np.linalg.norm(EXT)) + 1.0


def shot(name, u, v, w, depth_at=None):
    """u right, v up, w = viewing direction. depth_at: cut plane (along w, world coordinate of the plane)."""
    pu, pv = np.array([LO, HI]) @ u, np.array([LO, HI]) @ v
    u0, u1, v0, v1 = pu.min(), pu.max(), pv.min(), pv.max()
    m = 0.1
    W, H = (u1 - u0) + 2 * m, (v1 - v0) + 2 * m
    c = u * (u0 + u1) / 2 + v * (v0 + v1) / 2
    if depth_at is None:
        pos = c + w * (np.dot(CEN, w) - L)
        cam_d.clip_start, cam_d.clip_end = 0.001, 3 * L
    else:
        pos = c + w * depth_at
        cam_d.clip_start, cam_d.clip_end = 0.0005, 3 * L
    R = Matrix(np.stack([u, v, -w], 1).tolist())
    cam.matrix_world = Matrix.Translation(Vector(pos.tolist())) @ R.to_4x4()
    cam_d.sensor_fit = "AUTO"
    cam_d.ortho_scale = max(W, H)
    sc.render.resolution_x = int(round(W / RES))
    sc.render.resolution_y = int(round(H / RES))
    sc.render.resolution_percentage = 100
    print("SHOT", name, sc.render.resolution_x, sc.render.resolution_y, flush=True)
    f = outdir / f"{name}.png"
    sc.render.filepath = str(f)
    bpy.ops.render.render(write_still=True)
    return {"name": name, "file": f.name, "u": [float(u0 - m), float(u1 + m)], "v": [float(v0 - m), float(v1 + m)],
            "u_axis": u.tolist(), "v_axis": v.tolist()}


print("STEP render-setup", flush=True)
views = []
views.append(shot("ELEVATION SOUTH", X, Z, Y))
views.append(shot("ELEVATION EAST", Y, Z, -X))
views.append(shot("ELEVATION NORTH", -X, Z, -Y))
views.append(shot("ELEVATION WEST", -Y, Z, X))
views.append(shot("KEY PLAN", X, Y, -Z))
for z in plan_cuts:
    views.append(shot(f"PLAN CUT +{1000 * z:.0f}", X, Y, -Z, depth_at=-(LO[2] + z)))
for n_, (axis, c) in zip("ABCDEFGH", sections):
    if axis == 0:
        views.append(shot(f"SECTION {n_}-{n_} (x = {1000 * c:.0f})", Y, Z, X, depth_at=LO[0] + c))
    else:
        views.append(shot(f"SECTION {n_}-{n_} (y = {1000 * c:.0f})", -X, Z, Y, depth_at=LO[1] + c))
info = {"source": src.name, "lo": LO.tolist(), "overall_mm": np.round(EXT * 1000).tolist(),
        "datums_mm": [round(1000 * z) for z in datums], "plan_cuts_mm": [round(1000 * z) for z in plan_cuts],
        "sections": [{"name": n_, "plane": "x" if ax == 0 else "y", "at_mm": round(1000 * c)}
                     for n_, (ax, c) in zip("ABCDEFGH", sections)],
        "faces": int(len(area)), "views": views,
        "seconds": {"import+datums": round(t_geo, 1), "render": round(time.time() - t0 - t_geo, 1)}}
(outdir / "views.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
print("SURVEY_DONE", json.dumps(info["seconds"]))
