"""Runs INSIDE Blender (called by n3dr/engine/render.py). Builds one mesh object per fixture part, then renders per
survey view a beauty PNG and a flat part-ID PNG (RGB = part index + 1, 24-bit, no anti-aliasing).

blender --factory-startup --disable-autoexec -b --python engine_render_blender.py -- <parts.npz> <outdir> <res_m>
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
npz, outdir, RES0 = Path(argv[0]), Path(argv[1]), float(argv[2])
CAP = 4000

bpy.ops.wm.read_factory_settings(use_empty=True)
D = np.load(npz)
V, vc, loops, tot, fc = D["V"], D["vc"], D["loops"], D["tot"], D["fc"]
vo, fo = np.concatenate([[0], np.cumsum(vc)]), np.concatenate([[0], np.cumsum(fc)])
lo_ = np.concatenate([[0], np.cumsum(tot)])                  # loop offset per polygon (global)
meshes = []
for k in range(len(vc)):
    me = bpy.data.meshes.new(f"P{k:04d}")
    nv, nf = int(vc[k]), int(fc[k])
    me.vertices.add(nv)
    me.vertices.foreach_set("co", V[vo[k]:vo[k + 1]].ravel())
    t = tot[fo[k]:fo[k + 1]]
    l0, l1 = lo_[fo[k]], lo_[fo[k + 1]]
    me.loops.add(int(l1 - l0))
    me.loops.foreach_set("vertex_index", loops[l0:l1])
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(t)[:-1]]))
    me.polygons.foreach_set("loop_total", t)
    me.update(calc_edges=True)
    ob = bpy.data.objects.new(f"P{k:04d}", me)
    bpy.context.scene.collection.objects.link(ob)
    meshes.append(ob)
print("STEP built", len(meshes), flush=True)

LO, HI = V.min(0), V.max(0)
EXT, CEN = HI - LO, (LO + HI) / 2

# ---- datums from the area of horizontal faces; section lines from plan density (as survey_blender.py) -------------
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
lv = [(i + bins.min() if hz.any() else 0) * 0.002 for i in np.nonzero(acc >= 0.02 * EXT[0] * EXT[1])[0]]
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

# ---- render setup: Workbench (flat shading, AA off for the ID pass) ----------------------------------------------
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sh = sc.display.shading
sc.world = bpy.data.worlds.new("W")
sc.world.color = (1, 1, 1)
sc.render.film_transparent = False
sc.render.dither_intensity = 0.0
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
sc.render.image_settings.color_depth = "8"
cam_d = bpy.data.cameras.new("C")
cam_d.type = "ORTHO"
cam = bpy.data.objects.new("C", cam_d)
sc.collection.objects.link(cam)
sc.camera = cam
X, Y, Z = np.eye(3)
L = float(np.linalg.norm(EXT)) + 1.0
for k, o in enumerate(meshes):                               # ID colour: Raw view transform, so value = byte / 255
    i = k + 1
    o.color = (((i >> 16) & 255) / 255.0, ((i >> 8) & 255) / 255.0, (i & 255) / 255.0, 1.0)


def mode(idpass):
    if idpass:
        sc.display.render_aa = "OFF"
        sc.view_settings.view_transform = "Raw"
        sc.view_settings.look = "None"
        sh.light = "FLAT"
        sh.color_type = "OBJECT"
        sh.show_object_outline = False
        sh.show_cavity = False
        sh.show_specular_highlight = False
        sh.show_shadows = False
        sh.show_xray = False
        sc.world.color = (0, 0, 0)
    else:
        sc.display.render_aa = "FXAA"
        sc.view_settings.view_transform = "Standard"
        sh.light = "FLAT"
        sh.color_type = "SINGLE"
        sh.single_color = (0.92, 0.92, 0.92)
        sh.show_object_outline = True
        sh.object_outline_color = (0, 0, 0)
        sh.show_cavity = True
        sh.cavity_type = "SCREEN"
        sh.curvature_ridge_factor = 2.0
        sh.curvature_valley_factor = 2.0
        sc.world.color = (1, 1, 1)
    sh.show_backface_culling = False


def shot(name, u, v, w, depth_at=None):
    """u right, v up, w = viewing direction. depth_at: cut plane (along w, world coordinate of the plane)."""
    pu, pv = np.array([LO, HI]) @ u, np.array([LO, HI]) @ v
    u0, u1, v0, v1 = pu.min(), pu.max(), pv.min(), pv.max()
    m = 0.1
    W, H = (u1 - u0) + 2 * m, (v1 - v0) + 2 * m
    res = max(RES0, max(W, H) / CAP)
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
    sc.render.resolution_x = int(round(W / res))
    sc.render.resolution_y = int(round(H / res))
    sc.render.resolution_percentage = 100
    safe = name.replace(" ", "_").replace("=", "").replace("(", "").replace(")", "")
    out = {}
    for idpass, key in ((False, "beauty"), (True, "id")):
        mode(idpass)
        f = outdir / f"{safe}.{key}.png"
        sc.render.filepath = str(f)
        bpy.ops.render.render(write_still=True)
        out[key] = f.name
    print("SHOT", name, sc.render.resolution_x, sc.render.resolution_y, flush=True)
    return {"name": name, **out, "u_axis": u.tolist(), "v_axis": v.tolist(), "w_axis": w.tolist(),
            "u_range": [float(u0 - m), float(u1 + m)], "v_range": [float(v0 - m), float(v1 + m)],
            "px": [sc.render.resolution_x, sc.render.resolution_y], "res_m": float(res)}


views = [shot("ELEVATION SOUTH", X, Z, Y), shot("ELEVATION EAST", Y, Z, -X), shot("ELEVATION NORTH", -X, Z, -Y),
         shot("ELEVATION WEST", -Y, Z, X), shot("KEY PLAN", X, Y, -Z)]
for z in plan_cuts:
    views.append(shot(f"PLAN CUT +{1000 * z:.0f}", X, Y, -Z, depth_at=-(LO[2] + z)))
for n_, (axis, c) in zip("ABCDEFGH", sections):
    if axis == 0:
        views.append(shot(f"SECTION {n_}-{n_} (x = {1000 * c:.0f})", Y, Z, X, depth_at=LO[0] + c))
    else:
        views.append(shot(f"SECTION {n_}-{n_} (y = {1000 * c:.0f})", -X, Z, Y, depth_at=LO[1] + c))
info = {"lo": LO.tolist(), "overall_mm": np.round(EXT * 1000).tolist(),
        "datums_mm": [round(1000 * z) for z in datums], "res_m": RES0, "views": views,
        "seconds": {"build+datums": round(t_geo, 1), "render": round(time.time() - t0 - t_geo, 1)}}
(outdir / "views_raw.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
print("ENGINE_RENDER_DONE")
