"""Route A: read a .3dm with rhino3dm (no Rhino needed) into the common parts format.

Every visible top-level Brep / Extrusion / Mesh (and every object inside a block instance, transformed) becomes
one body {vertices, polygons, meta}. Geometry comes from the render meshes Rhino caches in the file (rhino3dm cannot
mesh Breps itself). Exact hints are read before meshing: Extrusion path + profile, cylinder faces, face counts.
Parts that touch are clustered into objects (union-find on bounding boxes).
"""
from __future__ import annotations

import numpy as np
import rhino3dm as r

UNIT_TO_M = {r.UnitSystem.Millimeters: 0.001, r.UnitSystem.Centimeters: 0.01,
             r.UnitSystem.Meters: 1.0, r.UnitSystem.Inches: 0.0254, r.UnitSystem.Feet: 0.3048}
CURVES = ("Curve", "PolyCurve", "ArcCurve", "LineCurve", "PolylineCurve", "NurbsCurve", "Point", "TextDot")


def _mesh_arrays(m: "r.Mesh"):
    V = np.array([[v.X, v.Y, v.Z] for v in m.Vertices], float)
    F = []
    for i in range(len(m.Faces)):
        a, b, c, d = m.Faces[i]
        F.append([a, b, c] if c == d else [a, b, c, d])
    return V, F


def _geometry_mesh(g):
    """Render mesh(es) of a Brep / Extrusion / Mesh -> (V, F) or None."""
    t = type(g).__name__
    if t == "Mesh":
        return _mesh_arrays(g)
    if t == "Extrusion":
        m = g.GetMesh(r.MeshType.Any)
        return _mesh_arrays(m) if m else None
    if t == "Brep":
        Vs, Fs, off = [], [], 0
        for fc in g.Faces:
            m = fc.GetMesh(r.MeshType.Any)
            if m is None:
                return None
            V, F = _mesh_arrays(m)
            Vs.append(V)
            Fs += [[i + off for i in f] for f in F]
            off += len(V)
        return (np.vstack(Vs), Fs) if Vs else None
    return None


def _hints(g) -> dict:
    t = type(g).__name__
    h = {"rhino_type": t}
    if t == "Extrusion":
        ps, pe = g.PathStart, g.PathEnd
        h["path"] = [[ps.X, ps.Y, ps.Z], [pe.X, pe.Y, pe.Z]]
        try:
            h["round"] = bool(g.Profile3d(0, 0.0).IsCircle())
        except Exception:
            pass
    elif t == "Brep":
        faces = list(g.Faces)
        h["brep_faces"] = len(faces)
        cyl = sum(1 for f in faces if f.IsCylinder())
        planar = sum(1 for f in faces if f.IsPlanar())
        h["planar_faces"] = planar
        h["round"] = cyl >= 1 and cyl + planar == len(faces) and planar <= 2
        h["curved"] = planar < len(faces) and not h["round"]
    elif t == "Mesh":
        h["mesh_faces"] = len(g.Faces)
    return h


def _fillets(g, M=None, s=1.0) -> list[dict]:
    """Every non-planar Brep face measured as a cylinder piece (a fillet / rounded edge), in metres, world frame.

    axis: unit direction; point: on the axis, mid-extent; radius; sweep (deg, 90 = corner, 180 = half-round end);
    extent: length along the axis. ok False when the face is not a cylinder (double-curved, freeform).
    """
    out = []
    for fc in g.Faces:
        if fc.IsPlanar():
            continue
        m = fc.GetMesh(r.MeshType.Any)
        if m is None or len(m.Normals) != len(m.Vertices) or len(m.Vertices) < 3:
            out.append({"ok": False})
            continue
        V = np.array([[v.X, v.Y, v.Z] for v in m.Vertices], float)
        N = np.array([[n.X, n.Y, n.Z] for n in m.Normals], float)
        if M is not None:
            V = (np.c_[V, np.ones(len(V))] @ M.T)[:, :3]
            N = N @ M[:3, :3].T
        V = V * s
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        a = np.linalg.svd(N, full_matrices=False)[2][2]            # normals of a cylinder lie in the plane _|_ axis
        a /= np.linalg.norm(a)
        t = V @ a
        Vp, Np = V - np.outer(t, a), N - np.outer(N @ a, a)
        nn = np.linalg.norm(Np, axis=1)
        if nn.min() < 0.5:                                          # normals tilt along the axis: not a cylinder
            out.append({"ok": False})
            continue
        Np /= nn[:, None]
        A = np.hstack([np.tile(np.eye(3), (len(V), 1)), Np.reshape(-1, 1)])
        sol, *_ = np.linalg.lstsq(A, Vp.reshape(-1), rcond=None)
        c, rad = sol[:3], abs(float(sol[3]))
        resid = float(np.sqrt(np.mean(np.sum((Vp - c - np.outer(np.sign(sol[3]) * rad, [1, 1, 1]) * Np) ** 2, 1))))
        e1 = Np[0]
        e2 = np.cross(a, e1)
        ang = np.sort(np.mod(np.arctan2(Np @ e2, Np @ e1), 2 * np.pi))
        gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi])
        sweep = float(np.degrees(2 * np.pi - gaps.max()))             # 360 - largest gap: full tube reads ~360
        if gaps.max() < np.radians(45):
            sweep = 360.0
        ok = resid < 0.1 * rad + 2e-4 and sweep > 10
        c = c - (c @ a) * a + a * float(t.mean())
        out.append({"ok": bool(ok), "axis": a.round(6).tolist(), "point": c.round(6).tolist(),
                    "radius": round(rad, 6), "sweep": round(sweep, 1), "extent": round(float(np.ptp(t)), 6)})
    return out


def _weld(V, F, tol=1e-6):
    key = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    F2 = []
    for f in F:
        g = [int(inv[i]) for i in f]
        g = [x for k, x in enumerate(g) if x != g[k - 1]]     # drop collapsed edges
        if len(set(g)) >= 3:
            F2.append(g)
    return V[first], F2


def read_3dm(path: str) -> dict:
    f = r.File3dm.Read(path)
    if f is None:
        raise IOError(f"cannot read {path}")
    s = UNIT_TO_M.get(f.Settings.ModelUnitSystem, 0.001)
    layers = {l.Index: l.FullPath for l in f.Layers}
    idefs = {str(d.Id): d for d in f.InstanceDefinitions}
    by_id = {str(o.Attributes.Id): o for o in f.Objects}

    parts = []

    def add(obj, g, xform=None, block=None):
        t = type(g).__name__
        if t in CURVES or t == "InstanceReference":
            return
        mesh = _geometry_mesh(g)
        if mesh is None:
            return
        V, F = mesh
        M = None
        if xform is not None:
            M = np.array([[getattr(xform, f"M{i}{j}") for j in range(4)] for i in range(4)])
            V = (np.c_[V, np.ones(len(V))] @ M.T)[:, :3]
        V, F = _weld(V * s, F)
        a = obj.Attributes
        meta = {"rhino_id": str(a.Id), "name": a.Name or "", "layer": layers.get(a.LayerIndex, ""),
                "block": block, **_hints(g)}
        if t == "Brep" and meta.get("planar_faces", 0) < meta.get("brep_faces", 0):
            meta["fillets"] = _fillets(g, M, s)
        parts.append({
            "vertices": [{"x": x, "y": y, "z": z} for x, y, z in V.tolist()],
            "polygons": [{"vertexIds": p} for p in F],
            "meta": meta,
        })

    def expand(obj, xform, depth=0):
        g = obj.Geometry
        d = idefs.get(str(g.ParentIdefId))
        if d is None or depth > 8:
            return
        x = xform * g.Xform if xform is not None else g.Xform
        for oid in d.GetObjectIds():
            child = by_id.get(str(oid))
            if child is None:
                continue
            if type(child.Geometry).__name__ == "InstanceReference":
                expand(child, x, depth + 1)
            else:
                add(child, child.Geometry, x, d.Name)

    for o in f.Objects:
        a = o.Attributes
        if a.IsInstanceDefinitionObject or not a.Visible:
            continue
        if type(o.Geometry).__name__ == "InstanceReference":
            expand(o, None)
        else:
            add(o, o.Geometry)

    for i, p in enumerate(parts):
        p["meta"]["index"] = i
    groups = cluster(parts)
    return {"source": "rhino", "path": path, "unit_scale": s, "parts": parts, "groups": groups,
            "materials": _materials(f)}


KEYWORD_COLOURS = {"oak": [0.66, 0.50, 0.34], "wood": [0.60, 0.45, 0.30], "beige": [0.80, 0.75, 0.66],
                   "stone": [0.72, 0.70, 0.66], "bronze": [0.42, 0.31, 0.17], "carpet": [0.72, 0.66, 0.56],
                   "chrome": [0.80, 0.80, 0.82]}


def _local_texture(p: str | None) -> str | None:
    """Rhino stores the texture path of whoever saved last (often a Mac). Re-root it on the local Dropbox."""
    if not p:
        return None
    q = p.replace("\\", "/")
    from pathlib import Path
    root, box, rest = q.partition("Dropbox/")            # saved on another computer: the same file in this one's Dropbox
    if box:
        q = f"{Path.home().as_posix()}/{root.rsplit('/', 1)[-1]}{box}{rest}"
    return str(Path(q)) if Path(q).exists() else None


def _avg_colour(path: str | None):
    if not path:
        return None
    try:
        from PIL import Image
        im = Image.open(path).convert("RGB").resize((32, 32))
        a = np.asarray(im, float).reshape(-1, 3).mean(0) / 255
        return [round(float(x), 4) for x in a]
    except Exception:
        return None


def _materials(f) -> dict:
    """Layer full path -> {name, colour (0..1), texture (local path or None)}. Layers act as materials in these files."""
    out = {}
    for l in f.Layers:
        mi = l.RenderMaterialIndex
        m = f.Materials[mi] if 0 <= mi < len(f.Materials) else None
        tex = None
        if m is not None and m.GetBitmapTexture() is not None:
            tex = _local_texture(m.GetBitmapTexture().FileName)
        dc = m.DiffuseColor if m is not None else l.Color
        col = _avg_colour(tex)
        source = "texture average" if col else "rhino diffuse"
        if col is None:
            col = [round(c / 255, 4) for c in tuple(dc)[:3]]
            grey = max(col) - min(col) < 0.03
            key = next((k for k in KEYWORD_COLOURS if k in l.FullPath.lower()), None)
            if grey and key:
                col, source = KEYWORD_COLOURS[key], f"keyword '{key}' (texture not found locally)"
        out[l.FullPath] = {"name": l.FullPath.split("::")[-1], "colour": col, "texture": tex,
                           "colour_source": source}
    return out


def cluster(parts, tol=0.005) -> list[list[int]]:
    """Union-find: parts whose bounding boxes touch (within tol) belong to one object."""
    bb = []
    for p in parts:
        V = np.array([[v["x"], v["y"], v["z"]] for v in p["vertices"]])
        bb.append((V.min(0) - tol, V.max(0) + tol))
    parent = list(range(len(parts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            if np.all(bb[i][0] <= bb[j][1]) and np.all(bb[j][0] <= bb[i][1]):
                parent[find(i)] = find(j)
    out: dict[int, list[int]] = {}
    for i in range(len(parts)):
        out.setdefault(find(i), []).append(i)
    return sorted(out.values(), key=lambda g: -len(g))
