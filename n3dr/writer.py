"""M1 writer: classified parts -> native Archicad elements through Tapir (metres, absolute Z).

One Create* call per tool, then one Group per object. Every element gets Element ID N3DR-<prefix>-G<gg>-<nnn>
(nnn = source part index), a matched Building Material (drives the cut fill in sections) and the imported
Rhino surface as override. Parts classified OBJECT are skipped (library objects, Object Creator).
"""
from __future__ import annotations

import re

import numpy as np

from .classify import Part, bodies_of, _top_loops  # noqa: F401  (_top_loops reused for morph faces)
from .tapir import Tapir

BM_KEYWORDS = [("oak", "Plywood"), ("wood", "Plywood"), ("timber", "Plywood"), ("stone", "Stone - Finish"),
               ("marble", "Stone - Finish"), ("bronze", "Steel"), ("metal", "Steel"), ("chrome", "Steel - Stainless"),
               ("glass", "Glass"), ("water", "Water")]
BM_DEFAULT = "GENERIC - INTERNAL CLADDING"
SURFACE_TYPE = [("metal", "Metal"), ("bronze", "Metal"), ("chrome", "Metal"), ("glass", "Glass")]


def surface_data(name: str, stype: str, colour) -> dict:
    """CreateSurfaces item. Colour alone renders black in the 3D window: ambient/diffuse default to 0."""
    r, g, b = colour
    d = {"name": name, "materialType": stype, "surfaceColor": {"red": r, "green": g, "blue": b},
         "ambientReflection": 60, "diffuseReflection": 80, "specularReflection": 15, "shine": 800}
    if stype == "Metal":
        d.update(specularReflection=60, shine=3000, specularColor={"red": r, "green": g, "blue": b})
    if stype == "Glass":
        d.update(transparency=75, specularReflection=80, shine=6000)
    return d


def line_last(points, arcs):
    """(points, arcs) of a closed loop, started so that its closing edge is a straight line: Archicad silently drops an
    arc there (Shell contours, holes: the corner came out cut off). A loop of arcs only repeats its first point."""
    n = len(points)
    on = {a["begIndex"] % n for a in arcs}
    s = next((i for i in range(n) if (i - 1) % n not in on), None)
    if s is None:
        return list(points) + [points[0]], [{"begIndex": a["begIndex"], "endIndex": a["begIndex"] + 1, "arcAngle": a["arcAngle"]}
                                            for a in arcs]
    return [points[(i + s) % n] for i in range(n)], sorted(
        ({"begIndex": (a["begIndex"] - s) % n, "endIndex": (a["begIndex"] - s) % n + 1, "arcAngle": a["arcAngle"]} for a in arcs),
        key=lambda a: a["begIndex"])


def same_skin(old, skin, tol=2e-5):
    """Is a profile as GetProfiles reports it (skins) exactly this one skin: outline, arcs and Building Material?"""
    def near(a, b):
        return len(a) == len(b) and all(min(np.abs(np.subtract(x, y)).max() for y in b) < tol for x in a)

    if len(old) != 1 or len(skin["contours"]) != 1 or len(old[0].get("outlineSubPolyEnds", [])) != 2:
        return False
    if "buildingMaterialId" in skin and old[0].get("buildingMaterialId") != skin["buildingMaterialId"]:
        return False
    c = skin["contours"][0]
    new = [(q["x"], q["y"]) for q in c["polygonCoordinates"]]
    if new[0] == new[-1]:
        new.pop()
    O = [(q["x"], q["y"]) for q in old[0]["outlineCoords"]]        # (Archicad lists a point 0 ahead of the closed outline)
    A = [(*new[a["begIndex"]], *new[a["endIndex"] % len(new)], a["arcAngle"] / 50) for a in c["polygonArcs"]]    # 0.001 rad
    B = [(*O[a["begIndex"]], *O[a["endIndex"]], a["arcAngle"] / 50) for a in old[0].get("outlineArcs", [])]
    return near(new, O[1:-1]) and (near(A, B) if A else not B)


def _V(body) -> np.ndarray:
    return np.array([[p["x"], p["y"], p["z"]] for p in body["vertices"]], float)


class Writer:
    def __init__(self, data: dict, parts: list[Part], ac: Tapir | None = None, prefix: str = "OBJ",
                 origin=(2.0, 0.0), dry: bool = False, layer: str | None = None, cuts=()):
        if ac is None and not dry:
            raise ValueError("a live Writer needs ac=Tapir.for_project(<name>): the target project is never guessed")
        self.data, self.parts, self.prefix, self.dry = data, parts, prefix, dry
        self.ac, self.layer = ac, layer
        self.cuts = list(cuts)                           # (target, cutter) elements: a slot cut by the part in it (G02)
        self.bodies = bodies_of(data)
        keep = [k for k, p in enumerate(parts) if p.tool not in ("OBJECT", "SKIP")] or range(len(parts))   # A15: scene props do not anchor
        allv = np.vstack([_V(self.bodies[k]) for k in keep])
        lo = allv.min(0)
        self.shift = np.array([origin[0] - lo[0], origin[1] - lo[1], -lo[2]])
        self.group_of = {}
        for gi, g in enumerate(data.get("groups") or [list(range(len(parts)))]):
            for k in g:
                self.group_of[k] = gi
        self.log: list[dict] = []
        self.known_profiles = None                       # name -> ID of the project's profiles, read when the first is made

    # ---------------------------------------------------------------- attributes
    def _attr_index(self, kind: str) -> dict[str, dict]:
        r = self.ac.call("GetAttributesByType", {"attributeType": kind})
        return {a["name"]: a["attributeId"] for a in r["attributes"]}

    def prepare_attributes(self):
        """Import every used Rhino material as an Archicad Surface (same name); match a Building Material."""
        mats = self.data.get("materials", {})
        used = sorted({self.bodies[k].get("meta", {}).get("layer", "") for k, p in enumerate(self.parts)
                       if p.tool != "OBJECT"} - {""})
        self.surface_of, self.bm_of = {}, {}
        if self.dry:
            return used
        surfaces = self._attr_index("Surface")
        bms = self._attr_index("BuildingMaterial")
        new, names = [], set()
        for layer in used:
            m = mats.get(layer, {"name": layer.split("::")[-1], "colour": [0.7, 0.7, 0.7]})
            low = layer.lower()
            if layer == "Default":                      # Rhino's default layer carries no material
                self.bm_of[layer] = bms.get(BM_DEFAULT)
                continue
            if m["name"] not in surfaces and m["name"] not in names:
                names.add(m["name"])
                stype = next((t for k, t in SURFACE_TYPE if k in low), "General")
                new.append(surface_data(m["name"], stype, m["colour"]))
            bm = next((v for k, v in BM_KEYWORDS if k in low), BM_DEFAULT)
            self.bm_of[layer] = bms.get(bm) or bms.get(BM_DEFAULT)
        if new:
            self.ac.call("CreateSurfaces", {"surfaceDataArray": new})
            surfaces = self._attr_index("Surface")
        for layer in used:
            name = mats.get(layer, {}).get("name", layer.split("::")[-1])
            self.surface_of[layer] = surfaces.get(name)
        self.log.append({"surfaces_created": [n["name"] for n in new],
                         "building_materials": {l: next((v for k, v in BM_KEYWORDS if k in l.lower()), BM_DEFAULT)
                                                for l in used}})
        return used

    # ---------------------------------------------------------------- helpers
    def _xy(self, p):
        return {"x": float(p[0] + self.shift[0]), "y": float(p[1] + self.shift[1])}

    def _z(self, z):
        return float(z + self.shift[2])

    def _id(self, k):
        m = self.bodies[k].get("meta", {})
        op = "-OP" if self.parts[k].params.get("operator") else ""   # SEO operator: tagged, hidden later by layer
        if "src" in m:                                   # board of a decomposed part: <source>-<board nn>
            return f"N3DR-{self.prefix}-G{self.group_of.get(k, 0):02d}-{m['src']:03d}-{m['sub'] + 1:02d}{op}"
        return f"N3DR-{self.prefix}-G{self.group_of.get(k, 0):02d}-{k:03d}{op}"

    def seo_links(self) -> list[dict]:
        """Solid Element Operation links: operator part -> its target part (same source object, sub = target_sub)."""
        out = []
        for k, p in enumerate(self.parts):
            o = p.params.get("operator")
            if not o:
                continue
            if o.get("row") is not None:                     # A31: one cutter through every rib of its row
                out += [{"operator": k, "target": j, "operation": o.get("operation", "Subtraction")} for j, q in enumerate(self.parts)
                        if q.tool == "WALL" and (q.params.get("row") or {}).get("id") == o["row"]]
                continue
            m = self.bodies[k].get("meta", {})
            kt = next((j for j, b in enumerate(self.bodies) if j != k and "src" in m
                       and b.get("meta", {}).get("src") == m["src"] and b.get("meta", {}).get("sub") == o["target_sub"]
                       and self.parts[j].tool not in ("SKIP", "OBJECT")), None)
            out.append({"operator": k, "target": kt, "operation": o.get("operation", "Subtraction")})
        return out

    def _mat(self, k):
        layer = self.bodies[k].get("meta", {}).get("layer", "")
        return self.surface_of.get(layer) if hasattr(self, "surface_of") else None, \
            self.bm_of.get(layer) if hasattr(self, "bm_of") else None

    @staticmethod
    def _ovr(sid):
        return {"overridden": True, "attributeId": sid} if sid else None

    def _make_profile(self, name, loops, k, **use):
        """A new Profile Manager profile (one skin, the part's Building Material and Surface) -> its attribute ID."""
        sid, bm = self._mat(k)
        skin = {"contours": [{"polygonCoordinates": [{"x": float(x), "y": float(y)} for x, y in pts], "polygonArcs": arcs}
                             for pts, arcs in (line_last(lp["points"], lp["arcs"]) for lp in loops)]}
        if bm:
            skin["buildingMaterialId"] = {"attributeId": bm}
        if sid:
            skin["surfaceId"] = {"attributeId": sid}
        name, have = self._profile_name(name, skin)
        if have:
            return have
        r = self.ac.call("CreateProfiles", {"profileDataArray": [{
            "name": name, **{t: bool(use.get(t)) for t in ("wallType", "beamType", "coluType")}, "newSkins": [skin]}],
            "overwriteExisting": False})
        self.known_profiles[name] = r["attributeIds"][0]["attributeId"]
        return self.known_profiles[name]

    def _has_profile(self, guid) -> bool:
        if self.known_profiles is None:
            self.known_profiles = self._attr_index("Profile")
        return guid.upper() in {p["guid"].upper() for p in self.known_profiles.values()}

    def _profile_name(self, name, skin):
        """(free name, None), or (name, its ID) when the project has this very profile from an earlier build. A profile
        that is there is never overwritten: older elements may use it, and Archicad would ADD the new skin to its old one."""
        if self.known_profiles is None:
            self.known_profiles = self._attr_index("Profile")
        free, n = name, 1
        while free in self.known_profiles:
            pid = self.known_profiles[free]
            old = self.ac.call("GetProfiles", {"attributeIds": [{"attributeId": pid}], "fields": ["skins", "skinOutlines"]})
            if same_skin(old["profiles"][0].get("skins") or [], skin):
                return free, pid
            n += 1
            free = f"{name} ({n})"
        return free, None

    def prepare_profiles(self):
        """A24: one new profile per section and material, shared by every Wall that has it. It must exist before the Walls
        do: ModifyWalls cannot give a profile to a Wall (GAPS 9)."""
        self.profiles, self.profile_of = [], {}
        for k, p in enumerate(self.parts):
            sec = p.params.get("profile") if p.tool == "WALL" else None
            if not sec:
                continue
            P = np.round(np.array(sec["points"], float), 6)
            key = (P.tolist(), [(a["begIndex"], round(a["arcAngle"], 5)) for a in sec["arcs"]],
                   self.bodies[k].get("meta", {}).get("layer", ""))
            hit = next((x for x in self.profiles if x["key"] == key), None)
            if hit is None:
                # a Profile Wall with its line outside and flipped has the material at x < 0 (GAPS 18): mirror the section
                loop = {"points": [[-x, y] for x, y in P.tolist()], "arcs": [{**a, "arcAngle": -a["arcAngle"]} for a in sec["arcs"]]}
                hit = {"key": key, "name": f"N3DR {self.prefix} P{len(self.profiles) + 1}", "loop": loop, "parts": [],
                       "size_mm": [round(p.params[x] * 1000, 1) for x in ("thickness", "height")]}
                if sec.get("guid"):                              # the source's own profile, as it is: no copy of it
                    hit["reused"] = self.dry or self._has_profile(sec["guid"])
                    hit["name"] = sec["name"] if hit["reused"] else hit["name"]
                hit["id"] = {"guid": f"<{hit['name']}>"}         # dry run: the name stands in for the ID
                if not self.dry:
                    try:
                        hit["id"] = {"guid": sec["guid"]} if hit.get("reused") else self._make_profile(hit["name"], [loop], k, wallType=True)
                    except Exception as e:                       # the Walls still come, as plain boards
                        hit["id"] = None
                        self.log.append({"profile": hit["name"], "note": "not created: basic Walls instead", "error": str(e)[:300]})
                self.profiles.append(hit)
            hit["parts"].append(k)
            self.profile_of[k] = hit["id"]

    # ---------------------------------------------------------------- per tool
    def slab(self, k, p: Part):
        v = _V(self.bodies[k])
        outline = p.params.get("outline")
        holes = p.params.get("holes") or []
        if not outline:
            ax = np.array(p.axes)
            kz = int(np.argmax(np.abs(ax[:, 2])))
            h = [i for i in range(3) if i != kz]
            c, d = np.array(p.center), np.array(p.dims)
            outline = [tuple((c + s1 * ax[h[0]] * d[h[0]] / 2 + s2 * ax[h[1]] * d[h[1]] / 2)[:2])
                       for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        sid, bm = self._mat(k)
        virtual = "src" in self.bodies[k].get("meta", {})
        top = p.params["top"] if virtual else v[:, 2].max()
        thick = p.params["thickness"] if virtual else np.ptp(v[:, 2])
        if holes:                                        # user rule: cut-outs are Opening elements, not slab holes
            p.params.setdefault("revise", [])
            for op in p.params["revise"]:
                if op["op"] == "slab_arcs":
                    op["loops"] = op["loops"][:1]
            p.params["revise"] = [o for o in p.params["revise"] if not o.get("from_holes")] + [   # (a second build of the
                {"op": "openings", "from_holes": True,                      # same parts must not cut every hole twice)
                 "openings": [{"loop": [list(map(float, q)) for q in hl]} for hl in holes]}]
            holes = []
        item = {"id": self._id(k), "level": self._z(top), "thickness": float(thick),
                "structureType": "Basic", "referencePlaneLocation": "Top",
                "polygonCoordinates": [self._xy(q) for q in outline]}
        if holes:
            item["holes"] = [{"polygonOutline": [self._xy(q) for q in hl]} for hl in holes]
        if bm:
            item["buildingMaterialId"] = bm
        if sid:
            item.update(topMaterial=self._ovr(sid), sideMaterial=self._ovr(sid), bottomMaterial=self._ovr(sid))
        return item

    def _wall_item(self, k, beg, end, z0, h, t, n=None, ref=None, flipped=True):
        """ref 'Outside': the reference line is the outer face and the thickness goes to its left (flipped)."""
        sid, bm = self._mat(k)
        item = {"id": self._id(k) + (f"-{n:02d}" if n is not None else ""), "begCoordinate": self._xy(beg),
                "endCoordinate": self._xy(end), "zCoordinate": self._z(z0), "height": float(h),
                "thickness": float(t), "structureType": "Basic", "referenceLineLocation": ref or "Center"}
        if ref == "Outside":
            item["flipped"] = bool(flipped)
        pid = getattr(self, "profile_of", {}).get(k)
        if pid:                                          # thickness and material are the profile's own
            item.update(structureType="Profile", profileId=pid)
            del item["thickness"]
            bm = None
        if bm:
            item["buildingMaterialId"] = bm
        if sid:
            item.update(referenceMaterial=self._ovr(sid), oppositeMaterial=self._ovr(sid),
                        sideMaterial=self._ovr(sid))
        return item

    def wall_path(self, k, p: Part):
        """Pass 1: straight walls along the band centreline, each extended to the square corner of its arcs.
        Pass 2 (revise) pulls them back to the tangent points and adds the arc walls."""
        path, o = p.params["path"], np.array(p.params["origin"])
        C = [np.array(q) + o for q in path["points"]]
        m, closed = len(C), path["closed"]
        starts = {a["begIndex"]: a for a in path["arcs"]}
        ends = {a["endIndex"] % m: a for a in path["arcs"]}

        def rad(a):
            return np.linalg.norm(C[a["endIndex"] % m] - C[a["begIndex"]]) / (2 * np.sin(min(abs(a["arcAngle"]), np.pi) / 2))

        items, tangent, arcs = [], [], []
        for i in range(m if closed else m - 1):
            j = (i + 1) % m
            if i in starts and starts[i]["endIndex"] % m == j:
                a = starts[i]
                arcs.append((C[i], C[j], a["arcAngle"]))
                continue
            d = (C[j] - C[i]) / np.linalg.norm(C[j] - C[i])
            b = C[i] - d * rad(ends[i]) if i in ends else C[i]
            e = C[j] + d * rad(starts[j]) if j in starts else C[j]
            if np.linalg.norm(e - b) < 1e-3:              # sliver segment of a chamfer: no wall
                continue
            items.append(self._wall_item(k, b, e, p.params["z0"], p.params["height"], p.params["thickness"], len(items),
                                         ref=p.params.get("ref")))
            tangent.append((C[i], C[j]))
        self.pending[k] = {"tangent": tangent, "arcs": arcs}
        return items

    def wall(self, k, p: Part):
        if "path" in p.params:
            return self.wall_path(k, p)
        v = _V(self.bodies[k])
        d = np.array(p.params["direction"], float)[:2]
        d /= np.linalg.norm(d)
        c = np.array(p.center)
        L = float(np.ptp((v[:, :2] - c[:2]) @ d))
        sid, bm = self._mat(k)
        t = float(p.params["thickness"])
        nrm = np.array([-d[1], d[0]])                   # rules B2/B4: reference line on the face away from the
        gc = self.bodies[k].get("meta", {}).get("group_center")   # object's centre, thickness inward (left)
        side = 1.0 if gc is None or np.dot(c[:2] - np.array(gc[:2]), nrm) >= 0 else -1.0
        face = c[:2] + side * nrm * t / 2
        b, e = face - d * L / 2, face + d * L / 2
        if side > 0:                                     # material must be on the left of beg -> end
            b, e = e, b
        item = {"id": self._id(k), "begCoordinate": self._xy(b), "endCoordinate": self._xy(e),
                "zCoordinate": self._z(v[:, 2].min()), "height": float(np.ptp(v[:, 2])), "thickness": t,
                "structureType": "Basic", "referenceLineLocation": "Outside", "flipped": True}
        if bm:
            item["buildingMaterialId"] = bm
        if sid:
            item.update(referenceMaterial=self._ovr(sid), oppositeMaterial=self._ovr(sid),
                        sideMaterial=self._ovr(sid))
        return item

    def column(self, k, p: Part):
        v = _V(self.bodies[k])
        if "box" in p.params:                                   # virtual column (e.g. a foot under a plate)
            v = np.array(p.params["box"])
        c = (v.min(0) + v.max(0)) / 2
        rnd = p.params.get("section") == "circle"
        _, bm = self._mat(k)
        tp = p.params.get("taper")
        if tp:                                              # tapered column: base size + anchor; the taper is a revise
            ox, oy = p.params["origin"]
            item = {"id": self._id(k), "coordinates": {**self._xy(np.array([ox, oy, 0.0])), "z": self._z(p.params["z0"])},
                    "height": float(p.params["z1"] - p.params["z0"]), "circleBased": rnd,
                    "width": float(tp["w0"]), "depth": float(tp["d0"]), "coreAnchor": p.params.get("anchor", "Center")}
            if bm:
                item["buildingMaterialId"] = bm
            return item
        if "limb" in p.params:                              # a straight piece of a leg: may turn, lean and taper (the taper
            b, rnd = p.params["limb"], p.params["section"] == "circle"                          # is a revise)
            d = np.subtract(b["c1"], b["c0"])
            to = float(np.arctan2(-d[0], d[1])) if np.hypot(*d) > 0 else 0.0
            item = {"id": self._id(k), "coordinates": {**self._xy(np.array([*b["c0"], 0.0])), "z": self._z(b["z0"])},
                    "height": float(b["z1"] - b["z0"]), "circleBased": rnd, "width": float(b["s0"][0]),
                    "depth": float(b["s0"][1]), "coreAnchor": "Center",
                    "axisRotationAngle": float(b["yaw"] - to)}   # AC30: a slanted section turns with the way it leans
            if np.hypot(*d) > 0:
                item.update(isSlanted=True, slantDirectionAngle=to,
                            slantAngle=float(np.pi / 2 - np.arctan2(np.hypot(*d), b["z1"] - b["z0"])))
            if bm:
                item["buildingMaterialId"] = bm
            return item
        if "lean" in p.params:                              # splayed leg. slantAngle runs from the horizontal, direction 0 = +Y (AC30)
            q, d = p.params, p.params["lean_dir"]
            item = {"id": self._id(k), "coordinates": {**self._xy(np.array([*q["origin"], 0.0])), "z": self._z(q["z0"])},
                    "height": float(q["z1"] - q["z0"]), "circleBased": True, "width": float(q["diameter"]),
                    "depth": float(q["diameter"]), "coreAnchor": "Center", "isSlanted": True,
                    "slantAngle": float(np.pi / 2 - q["lean"]), "slantDirectionAngle": float(np.arctan2(-d[0], d[1]))}
            if bm:
                item["buildingMaterialId"] = bm
            return item
        item = {"id": self._id(k), "coordinates": {**self._xy(c), "z": self._z(v[:, 2].min())},
                "height": float(np.ptp(v[:, 2])), "circleBased": rnd}
        if rnd:
            item.update(width=float(p.params["diameter"]), depth=float(p.params["diameter"]))
        else:
            item.update(width=float(np.ptp(v[:, 0])), depth=float(np.ptp(v[:, 1])))
        if bm:
            item["buildingMaterialId"] = bm
        return item

    def shell(self, k, p: Part):
        """Extruded Shell. Orientation (probed live AC30): with shapePlaneTilt pi/2 a profile point (px, py) lands at
        base (0, -px, py), the extrusion runs along base +x, the thickness goes to base +z."""
        f = p.params["frame"]
        u, n, Zv = np.array(f["u"]), np.array(f["n"]), np.array([0.0, 0, 1])
        ou, ow = f["origin_uw"]
        sid, bm = self._mat(k)
        vec = lambda a: {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}
        item = {"id": self._id(k), "shellClass": "Extruded", "structureType": "Basic",
                "thickness": float(p.params["thickness"]), "shapePlaneTilt": np.pi / 2,
                "begPlaneTilt": np.pi / 2, "endPlaneTilt": np.pi / 2}
        if p.params["kind"] == "board":                      # flat board in the (u, Z) plane, thickness along n
            W, H = p.params["width"], p.params["height"]
            O = u * (ou - W / 2) + Zv * (ow - H / 2) + n * f["nmin"]
            item.update(basePlane={"origin": vec(O + self.shift), "xAxis": vec(Zv), "yAxis": vec(-u), "zAxis": vec(n)},
                        extrusionVector={"x": float(H), "y": 0.0, "z": 0.0},
                        profile={"coordinates": [{"x": 0.0, "y": 0.0}, {"x": float(W), "y": 0.0}]})
            self.pending[k] = {"board": (W, H)}
        else:                                                # band: profile in (u, Z), extruded along +n
            O = u * ou + Zv * ow + n * f["nmin"]
            sq = p.params["side_square"]
            item.update(basePlane={"origin": vec(O + self.shift), "xAxis": vec(-n), "yAxis": vec(-u), "zAxis": vec(Zv)},
                        extrusionVector={"x": -float(f["ext"]), "y": 0.0, "z": 0.0},
                        profile={"coordinates": [{"x": float(x), "y": float(y)} for x, y in sq],
                                 "closed": bool(p.params["closed"])})
        if bm:
            item["buildingMaterialId"] = bm
        if sid:                                          # CreateShells takes no surfaces: set in pass 2
            self.pending.setdefault(k, {})["shell_surface"] = sid
        return item

    def beam(self, k, p: Part):
        v = _V(self.bodies[k])
        a = np.array(p.params.get("axis") or p.axes[2], float)[:2]
        a /= np.linalg.norm(a)
        c = np.array(p.center)
        L = float(np.ptp((v[:, :2] - c[:2]) @ a))
        rnd = p.params.get("section") == "circle"
        sid, bm = self._mat(k)
        perp = np.array([-a[1], a[0]])
        w = float(p.params["diameter"]) if rnd else float(np.ptp(v[:, :2] @ perp))
        h = float(p.params["diameter"]) if rnd else float(np.ptp(v[:, 2]))
        item = {"id": self._id(k), "begCoordinate": self._xy(c[:2] - a * L / 2),
                "endCoordinate": self._xy(c[:2] + a * L / 2), "zCoordinate": self._z(c[2]),
                "anchorPoint": "Center", "width": w, "height": h, "circleBased": rnd}
        if bm:
            item["buildingMaterialId"] = bm
            seg = {"segmentIndex": 0, "geometry": {"structureType": "Basic", "buildingMaterialId": bm}}
            if sid:
                for key in ("topMaterial", "bottomMaterial", "leftMaterial", "rightMaterial", "endsMaterial"):
                    seg[key] = self._ovr(sid)
            item["segments"] = [seg]
        return item

    def morph(self, k, p: Part):
        body = self.bodies[k]
        v = _V(body) + self.shift
        base = v.min(0)
        polys = [q["vertexIds"] for q in body["polygons"]]
        if body.get("meta", {}).get("faces") != "ready":     # (a cutter made by the engine has its faces already)
            polys = merge_coplanar(v, polys)
        sid, bm = self._mat(k)
        item = {"id": self._id(k), "basePoint": {"x": float(base[0]), "y": float(base[1]), "z": float(base[2])},
                "body": {"vertices": [{"x": float(x), "y": float(y), "z": float(z)} for x, y, z in (v - base)],
                         "polygons": [q if isinstance(q, dict) else {"vertexIds": q} for q in polys]}}
        if sid:
            item["surfaceId"] = sid
            for q in item["body"]["polygons"]:     # element surfaceId loses to the building material's surface;
                q["surfaceId"] = sid               # per-face surfaces take precedence (seen live, AC30)
        if bm:
            item["buildingMaterialId"] = bm
        return item

    # ---------------------------------------------------------------- run
    COMMANDS = {"SLAB": ("CreateSlabs", "slabsData"), "WALL": ("CreateWalls", "wallsData"),
                "COLUMN": ("CreateColumns", "columnsData"), "BEAM": ("CreateBeams", "beamsData"),
                "SHELL": ("CreateShells", "shellsData"), "MORPH": ("CreateMorphs", "morphsData")}

    def build(self) -> dict[str, list[tuple[int, dict]]]:
        """Pass 1 payloads: every part as its simple (square) native element."""
        self.prepare_attributes()
        self.prepare_profiles()
        self.pending: dict[int, dict] = {}
        items: dict[str, list[tuple[int, dict]]] = {t: [] for t in self.COMMANDS}
        for k, p in enumerate(self.parts):
            if p.tool in items:
                out = getattr(self, p.tool.lower())(k, p)
                for it in (out if isinstance(out, list) else [out]):
                    items[p.tool].append((k, it))
        return items

    def run(self) -> dict:
        items = self.build()
        created: dict[int, list[str]] = {}
        failed: list[dict] = []
        if items["MORPH"] and not self.dry:              # a Morph on a hidden layer is refused, and the tool's default layer may
            try:                                         # be hidden: put it on the object's own layer from the start
                layers, _, main = self._layers()
                for _, it in items["MORPH"] if main else ():
                    it["layerIndex"] = layers[main]
            except Exception as e:
                self.log.append({"note": "morphs start on the tool's default layer", "error": str(e)[:200]})
        for tool, lst in items.items():
            if not lst or self.dry:
                continue
            cmd, key = self.COMMANDS[tool]
            for start in range(0, len(lst), 50):
                chunk = lst[start:start + 50]
                try:
                    r = self.ac.call(cmd, {key: [it for _, it in chunk]})
                except Exception as e:                   # keep going: one bad command must not orphan the rest
                    failed += [{"part": k, "tool": tool, "id": it.get("id"), "error": str(e)[:300]} for k, it in chunk]
                    continue
                for (k, it), res in zip(chunk, r.get("elements", [])):
                    if not (isinstance(res, dict) and "elementId" in res) and tool == "SLAB" and it.get("holes"):
                        it2 = {kk: vv for kk, vv in it.items() if kk != "holes"}   # hole touching the edge: retry
                        try:
                            res = self.ac.call(cmd, {key: [it2]})["elements"][0]
                            self.log.append({"part": k, "note": "slab hole touches the outline: dropped"})
                            self.parts[k].params["revise"] = [dict(o, loops=o["loops"][:1])
                                                             for o in self.parts[k].params.get("revise", [])]
                        except Exception:
                            pass
                    if isinstance(res, dict) and "elementId" in res:
                        created.setdefault(k, []).append(res["elementId"]["guid"])
                    else:
                        failed.append({"part": k, "tool": tool, "id": it.get("id"), "error": res})
        revised = [] if self.dry else self.revise(created)
        filed = {} if self.dry else self.file_as_furniture(created)
        seo = []
        slots = [{"operator": o, "target": t, "operation": "Subtraction", "slot": True} for t, o in self.cuts]
        for ln in self.seo_links() + slots:              # pass 3: operators cut their targets (SEO links)
            gt, go = created.get(ln["target"]), created.get(ln["operator"])
            rec = {**ln}
            if not self.dry and gt and go:
                pairs = [(x, y) for x in gt for y in go] if ln.get("slot") else [(gt[0], go[0])]
                ok, info = self._try("CreateSolidElementLinks", {"solidLinks": [{
                    "targetId": {"guid": x}, "operatorId": {"guid": y}, "operation": ln["operation"],
                    "linkFlags": {"inheritOperatorAttributes": False, "skipPolygonHoles": False}} for x, y in pairs]})
                rec.update(ok=ok, **({} if ok else {"error": info}))
            seo.append(rec)
        done = [(r, g) for r in seo if r.get("ok") for g in created[r["target"]]]
        if done:                                         # Archicad reports success even when nothing is left of the target
            try:
                geo = self.ac.geometry([{"elementId": {"guid": g}} for _, g in done])
                for (r, _), x in zip(done, geo):
                    if not x.get("bodies"):
                        r.update(ok=False, error="the cut removed the whole element")
            except Exception as e:
                self.log.append({"note": "cuts not read back", "error": str(e)[:200]})
        groups = []
        if not self.dry:
            for gi, g in enumerate(self.data.get("groups") or []):
                ids = [{"elementId": {"guid": gd}} for k in g for gd in created.get(k, [])]
                if len(ids) >= 2:
                    try:                                 # e.g. 4001 while the user is mid-command: keep the run
                        r = self.ac.call("CreateGroups", {"elementGroups": [{"elements": ids}]})
                    except Exception as e:
                        r = {"error": str(e)[:200]}
                        self.log.append({"group": gi, "note": "group not created", "error": r["error"]})
                    groups.append({"object": gi, "elements": len(ids), "result": r})
        source = {k: self.bodies[k].get("meta", {}).get("src", k) for k in created}
        return {"created": sum(len(v) for v in created.values()), "failed": failed, "revised": revised,
                "source": source, "filed": filed,
                "groups": groups, "shift": self.shift.tolist(), "seo": seo,
                "profiles": [{a: x[a] for a in ("name", "size_mm", "parts")} for x in self.profiles],
                "items": {t: len(v) for t, v in items.items()}, "log": self.log, "guids": created}

    def _layers(self):
        """({name: index}, finder by pattern, the layer this object goes on)."""
        layers = {a["name"]: a["index"] for a in self.ac.call("GetAttributesByType", {"attributeType": "Layer"})["attributes"]}
        pick = lambda rx: next((n for n in layers if re.search(rx, n, re.I)), None)
        if self.layer and self.layer.strip() not in {n.strip() for n in layers}:
            raise ValueError(f"no layer named {self.layer!r} in the project")
        return layers, pick, next((n for n in layers if self.layer and n.strip() == self.layer.strip()), None) \
            or pick(r"furnit|joiner|casework")

    def file_as_furniture(self, created: dict[int, list[str]]) -> dict:
        """Wall / Slab / Shell are building tools: put the object on the project's furniture layer and classify it as
        Furniture (GAPS 1), SEO operators on the operator layer (GAPS 26). Uses existing layers and classes only."""
        info: dict = {}
        ops = {g for k, v in created.items() if self.parts[k].params.get("operator") for g in v}
        guids = [g for v in created.values() for g in v]
        try:
            layers, pick, main = self._layers()
            opl = pick(r"operator|\bSEO\b")
            items = [{"elementId": {"guid": g}, "details": {"layerIndex": layers[n]}}
                     for g in guids for n in [main or (opl if g in ops else None)] if n]
            info.update(layer=main, operator_layer=opl if ops else None)
            if items:
                ok, err = self._try("SetDetailsOfElements", {"elementsWithDetails": items})
                if not ok:                           # an Opening refuses: it follows its host. Judge by the result
                    want = {i["elementId"]["guid"]: i["details"]["layerIndex"] for i in items}
                    det = self.ac.call("GetDetailsOfElements", {"elements": [{"elementId": {"guid": g}} for g in want]})
                    wrong = sum(d.get("layerIndex") != w for d, w in zip(det["detailsOfElements"], want.values()))
                    ok, err = not wrong, f"{wrong} of {len(want)} not on their layer: {err}"
                info["layer_ok"] = ok if ok else str(err)[:300]
            else:
                info["layer_ok"] = "no furniture layer in this project: elements stay on the tool defaults (use --layer)"
        except Exception as e:
            info["layer_ok"] = str(e)[:300]
        try:
            api = lambda cmd, prm=None: self.ac._raw(self.ac.port, {"command": cmd, "parameters": prm or {}}, 30)["result"]

            def find(nodes):
                for x in nodes:
                    i = x["classificationItem"]
                    if i["id"].strip().lower() in ("furniture", "joinery"):
                        return i
                    r = find(i.get("children", []))
                    if r:
                        return r
                return None
            for s in api("API.GetAllClassificationSystems")["classificationSystems"]:
                sid = s["classificationSystemId"]
                it = find(api("API.GetAllClassificationsInSystem", {"classificationSystemId": sid})["classificationItems"])
                if it:
                    ok, err = self._try("SetClassificationsOfElements", {"elementClassifications": [
                        {"elementId": {"guid": g}, "classificationId": {"classificationSystemId": sid,
                         "classificationItemId": it["classificationItemId"]}} for g in guids]})
                    info.update(classification=f"{s['name']}: {it['id']}", classification_ok=ok if ok else str(err)[:300])
                    break
            else:
                info["classification_ok"] = "no Furniture class in this project"
        except Exception as e:
            info["classification_ok"] = str(e)[:300]
        try:                                         # last: on a hidden operator layer nothing can be classified (GAPS 45)
            if ops and opl and main:
                ok, err = self._try("SetDetailsOfElements", {"elementsWithDetails": [
                    {"elementId": {"guid": g}, "details": {"layerIndex": layers[opl]}} for g in ops]})
                info["operator_layer_ok"] = ok if ok else str(err)[:300]
        except Exception as e:
            info["operator_layer_ok"] = str(e)[:300]
        return info

    # ---------------------------------------------------------------- pass 2: revise
    def _try(self, cmd, params):
        try:
            r = self.ac.call(cmd, params)
            res = (r.get("executionResults") or r.get("elements") or [{}])
            bad = [x for x in res if isinstance(x, dict) and x.get("success") is False or "error" in (x or {})]
            return (not bad), (bad[0] if bad else r)
        except Exception as e:                         # a revision that fails leaves the square element in place
            return False, str(e)[:300]

    @staticmethod
    def _closed_poly(points, arcs, origin, xy):
        pts = [xy(np.array(q) + origin) for q in points]
        m = len(pts)
        return pts + [pts[0]], [{"begIndex": a["begIndex"], "endIndex": a["endIndex"] if a["endIndex"] else m,
                                 "arcAngle": a["arcAngle"]} for a in arcs]

    def revise(self, created: dict[int, list[str]]) -> list[dict]:
        out = []
        for k, p in enumerate(self.parts):
            guids = created.get(k)
            sid = self.pending.get(k, {}).get("shell_surface")
            if guids and sid:
                ok, info = self._try("ModifyShells", {"shellsWithDetails": [{"elementId": {"guid": guids[0]},
                                     "topMaterial": self._ovr(sid), "sideMaterial": self._ovr(sid),
                                     "bottomMaterial": self._ovr(sid)}]})
                out.append({"part": k, "op": "shell_surface", "ok": ok, **({} if ok else {"error": info})})
            if guids is None and any(o["op"] == "wall_arcs" for o in p.params.get("revise", [])):
                guids = created.setdefault(k, [])          # a path that is only arcs has no pass-1 wall
            for op in p.params.get("revise", []) if guids is not None else []:
                fn = getattr(self, "_rev_" + op["op"])
                ok, info = fn(k, p, op, guids)
                out.append({"part": k, "op": op["op"], "ok": ok, **({} if ok else {"error": info})})
        return out

    def _rev_slab_arcs(self, k, p, op, guids):
        o = np.array(op["origin"])
        loops = op["loops"]
        outline, arcs = self._closed_poly(loops[0]["points"], loops[0]["arcs"], o, self._xy)
        item = {"elementId": {"guid": guids[0]}, "polygonOutline": outline, "polygonArcs": arcs}
        if len(loops) > 1:
            item["holes"] = [dict(zip(("polygonOutline", "polygonArcs"),
                                      self._closed_poly(h["points"], h["arcs"], o, self._xy))) for h in loops[1:]]
        return self._try("ModifySlabs", {"slabsWithDetails": [item]})

    def _rev_column_taper(self, k, p, op, guids):
        """Column segment taper. NOT in the Tapir catalog's CreateColumns / ModifyColumns schema (gap G-taper); the
        live GetDetailsOfElements returns segments[].taper {isHomogeneous, endWidth, endDepth,
        isEndWidthAndDepthLinked}. Tried through ModifyColumns segments; a refusal is logged, the column stays
        untapered at its base size (re-check the 3D)."""
        lk = abs(op["endWidth"] - op["endDepth"]) < 1e-6 and p.params.get("section") == "circle"
        return self._try("ModifyColumns", {"columnsWithDetails": [{"elementId": {"guid": guids[0]}, "segments": [{
            "taper": {"isHomogeneous": False, "endWidth": op["endWidth"], "endDepth": op["endDepth"],
                      "isEndWidthAndDepthLinked": lk}}]}]})

    def _rev_wall_arcs(self, k, p, op, guids):
        d = self.pending[k]
        mods = [{"elementId": {"guid": g}, "begCoordinate": self._xy(b), "endCoordinate": self._xy(e)}
                for g, (b, e) in zip(guids, d["tangent"])]
        ok, info = self._try("ModifyWalls", {"wallsWithDetails": mods}) if mods else (True, None)
        if not ok:
            return ok, info
        arcs = []
        for n, (b, e, ang) in enumerate(d["arcs"]):
            flip = True
            if ang < 0:                                  # wall arcAngle is stored positive (CCW from beg to end):
                b, e, ang, flip = e, b, -ang, False      # a clockwise arc is the same arc drawn end -> beg
            it = self._wall_item(k, b, e, p.params["z0"], p.params["height"], p.params["thickness"], 50 + n,
                                 ref=p.params.get("ref"), flipped=flip)
            it["arcAngle"] = float(ang)
            arcs.append(it)
        if not arcs:
            return True, None
        try:
            r = self.ac.call("CreateWalls", {"wallsData": arcs})
        except Exception as e:
            return False, str(e)[:300]
        new = [x["elementId"]["guid"] for x in r.get("elements", []) if isinstance(x, dict) and "elementId" in x]
        guids.extend(new)                                # arc walls join the object's group
        return len(new) == len(arcs), r if len(new) != len(arcs) else None

    def _rev_openings(self, k, p, op, guids):
        """Each cut-out -> an Opening in the slab (Opening tool), placed at its centre on the slab top."""
        from .openings import cut, size
        top = self._z(p.params["top"] if "src" in self.bodies[k].get("meta", {}) else _V(self.bodies[k])[:, 2].max())
        data, made = [], []
        for o in op["openings"]:
            o = o if "round" in o else cut(o["loop"])
            c, w, h = size(o)
            rnd = o["round"]
            ext = {"shapeType": "Circular" if rnd else "Rectangular", "linkedStatus": "NotLinked",
                   "width": w, "height": h, "anchor": "Center", "limitType": "Infinite"}
            if rnd:
                ext.update(linkedStatus="Linked", height=w)
            data.append({"parentElementId": {"guid": guids[0]},
                         "point": {**self._xy(c), "z": top}, "extrusionParameters": ext})
        try:
            r = self.ac.call("PlaceOpenings", {"openingsData": data})
        except Exception as e:
            return False, str(e)[:300]
        res = r.get("elements") or r.get("openings") or []
        new = [x["elementId"]["guid"] for x in res if isinstance(x, dict) and "elementId" in x]
        guids.extend(new)
        return len(new) == len(data), (None if len(new) == len(data) else r)

    def _rev_wall_openings(self, k, p, op, guids):
        """Rule A14: cut-outs in a board Wall -> Opening tool. On a Wall the Opening extrudes perpendicular to the
        wall, x along it, y up (probed AC30), so a circle centred above the top edge cuts a curved notch."""
        data = []
        for o in op["openings"]:
            x, y, z = o["point"]
            best = None
            for g in guids:                                  # the wall segment that holds the point
                b = self.ac.call("Get3DBoundingBoxes", {"elements": [{"elementId": {"guid": g}}]})
                bb = b["boundingBoxes3D"][0].get("boundingBox3D")
                if not bb:
                    continue
                X, Y = x + self.shift[0], y + self.shift[1]
                dd = max(bb["xMin"] - X, X - bb["xMax"], 0) + max(bb["yMin"] - Y, Y - bb["yMax"], 0)
                if best is None or dd < best[0]:
                    best = (dd, g)
            if best is None:
                return False, "no host wall"
            ext = {"shapeType": o["shape"], "linkedStatus": "Linked" if o["shape"] == "Circular" else "NotLinked",
                   "width": float(o["width"]), "height": float(o["height"]), "anchor": "Center",
                   "limitType": "Infinite"}
            data.append({"parentElementId": {"guid": best[1]}, "point": {**self._xy((x, y)), "z": self._z(z)},
                         "extrusionParameters": ext})
        try:
            r = self.ac.call("PlaceOpenings", {"openingsData": data})
        except Exception as e:
            return False, str(e)[:300]
        new = [x["elementId"]["guid"] for x in r.get("elements", []) if isinstance(x, dict) and "elementId" in x]
        guids.extend(new)
        return len(new) == len(data), (None if len(new) == len(data) else r)

    def _rev_shell_contour(self, k, p, op, guids):
        W, H = self.pending[k]["board"]

        def ring(lp):
            pts, arcs = line_last(lp["points"], lp["arcs"])
            return {"coordinates": [{"x": float(y + H / 2), "y": float(-(x + W / 2))} for x, y in pts], "arcs": arcs}   # (s, h) -> (h, -s)
        item = {"elementId": {"guid": guids[0]}, "contour": ring(op["loops"][0])}
        t = float(p.params["thickness"])                     # native Shell holes: (loop, start, depth) from the base face
        cuts = [(h, -0.01, t + 0.02) for h in op["loops"][1:]]                       # through: past both faces
        cuts += [(h["loop"], -0.01 if h["side"] == "near" else t - h["depth"], h["depth"] + 0.01) for h in op.get("pockets", [])]
        if cuts:
            item["holes"] = [{
                **ring(h),
                "plane": {"origin": {"x": 0.0, "y": 0.0, "z": z}, "xAxis": {"x": 1.0, "y": 0.0, "z": 0.0},
                          "yAxis": {"x": 0.0, "y": 1.0, "z": 0.0}, "zAxis": {"x": 0.0, "y": 0.0, "z": 1.0}},
                "depth": dep} for h, z, dep in cuts]
        return self._try("ModifyShells", {"shellsWithDetails": [item]})

    def _bbox_err(self, k, guid):
        b = self.ac.call("Get3DBoundingBoxes", {"elements": [{"elementId": {"guid": guid}}]})["boundingBoxes3D"][0]
        b = b.get("boundingBox3D")
        if not b:
            return 1e9
        v = _V(self.bodies[k]) + self.shift
        return max(np.abs(np.array([b["xMin"], b["yMin"], b["zMin"]]) - v.min(0)).max(),
                   np.abs(np.array([b["xMax"], b["yMax"], b["zMax"]]) - v.max(0)).max())

    def _rev_shell_profile(self, k, p, op, guids):
        """The shell thickness grows to one side of the profile: draw it on the face that keeps it inside the part."""
        best = None
        for side in (p.params["side"], p.params["side_b"]):
            pts, arcs = line_last(side["points"], side["arcs"]) if p.params["closed"] else (side["points"], side["arcs"])
            prof = {"coordinates": [{"x": float(x), "y": float(y)} for x, y in pts],
                    "arcs": arcs, "closed": bool(p.params["closed"])}
            ok, info = self._try("ModifyShells", {"shellsWithDetails": [{"elementId": {"guid": guids[0]},
                                                                         "profile": prof}]})
            err = self._bbox_err(k, guids[0]) if ok else 1e9
            if best is None or err < best[0]:
                best = (err, prof, ok, info)
            if err < 1e-3:
                return True, None
        if best[2]:
            self._try("ModifyShells", {"shellsWithDetails": [{"elementId": {"guid": guids[0]}, "profile": best[1]}]})
        return best[2], best[3]

    def _rev_profile(self, k, p, op, guids):
        """Last resort (user rule): a new Profile Manager profile, then the column / beam takes it."""
        try:
            pid = self._make_profile(f"N3DR {self.prefix} {op['elem']} {k:03d}", op["loops"], k,
                                     coluType=op["elem"] == "column", beamType=op["elem"] == "beam")
        except Exception as e:
            return False, str(e)[:300]
        cmd, key = ("ModifyColumns", "columnsWithDetails") if op["elem"] == "column" else ("ModifyBeams", "beamsWithDetails")
        return self._try(cmd, {key: [{"elementId": {"guid": guids[0]}, "profileId": pid}]})


def merge_coplanar(v: np.ndarray, faces: list[list[int]], ang=1e-4, dist=1e-5) -> list[list[int]]:
    """Merge connected coplanar triangles into one polygon per planar region (when it has one simple boundary),
    keeping the triangles' winding. Render meshes otherwise draw every triangle edge in sections and 3D."""
    vl = np.asarray(v, float).tolist()

    def normal(f):                                           # plain floats: np.cross per edge is ~20x slower
        x = y = z = 0.0
        for a, b in zip(f, f[1:] + f[:1]):
            (a0, a1, a2), (b0, b1, b2) = vl[a], vl[b]
            x += a1 * b2 - a2 * b1
            y += a2 * b0 - a0 * b2
            z += a0 * b1 - a1 * b0
        ln = (x * x + y * y + z * z) ** 0.5
        return (x / ln, y / ln, z / ln) if ln > 1e-15 else None

    N = [normal(f) for f in faces]
    edge_faces: dict[tuple, list[int]] = {}
    for i, f in enumerate(faces):
        for a, b in zip(f, f[1:] + f[:1]):
            edge_faces.setdefault((min(a, b), max(a, b)), []).append(i)
    seen, out = set(), []
    for i in range(len(faces)):
        if i in seen:
            continue
        if N[i] is None:
            seen.add(i)
            continue
        region, stack = [], [i]
        seen.add(i)
        nx, ny, nz = N[i]
        p = vl[faces[i][0]]
        d0 = nx * p[0] + ny * p[1] + nz * p[2]
        while stack:
            j = stack.pop()
            region.append(j)
            f = faces[j]
            for a, b in zip(f, f[1:] + f[:1]):
                for nb in edge_faces[(min(a, b), max(a, b))]:
                    if nb in seen or N[nb] is None:
                        continue
                    m, p = N[nb], vl[faces[nb][0]]
                    if 1 - (m[0] * nx + m[1] * ny + m[2] * nz) < ang and \
                            abs(nx * p[0] + ny * p[1] + nz * p[2] - d0) < dist:
                        seen.add(nb)
                        stack.append(nb)
        if len(region) == 1:
            out.append(faces[i])
            continue
        # directed boundary edges of the region (an interior edge appears in both directions)
        directed = {}
        for j in region:
            f = faces[j]
            for a, b in zip(f, f[1:] + f[:1]):
                directed[(a, b)] = True
        pairs = [(a, b) for (a, b) in directed if (b, a) not in directed]
        bnd = dict(pairs)
        loops, ok = [], len(bnd) >= 3 and len(bnd) == len(pairs)   # no pinched vertices
        todo = set(bnd)
        while ok and todo:
            start = todo.pop()
            loop, cur = [start], bnd[start]
            while cur != start:
                if cur not in todo:
                    ok = False
                    break
                todo.discard(cur)
                loop.append(cur)
                cur = bnd[cur]
            loops.append(loop)
        if ok:
            # outer loop = largest area (projected on the region normal); the rest are holes, which already run
            # the opposite way (clockwise from outside) because they follow the triangles' winding
            if len(loops) > 1:
                n = np.array(N[i])
                loops.sort(key=lambda lp: -abs(_loop_area(v, lp, n)))
            # collinear points kept: neighbours may share them (no T-junctions)
            out.append({"vertexIds": loops[0], "holes": [{"vertexIds": h} for h in loops[1:]]} if loops[1:]
                       else loops[0])
        else:
            out.extend(faces[j] for j in region)
    return out


def _loop_area(v, loop, n):
    P = np.asarray(v, float)[loop]
    return 0.5 * float(np.cross(P, np.roll(P, -1, axis=0)).sum(0) @ n)
