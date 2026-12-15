"""Stage 6 ORDER of the N3DR engine: decisions -> list[Part] for the unchanged Writer (docs/ENGINE.md, L2 L3 L9 L10).

    data, parts, report = lower(data, decisions, datums_mm=None)

Input
  data       fixture dict ("parts" = bodies, "groups"); may be already boards.expand()-ed or not.
  decisions  list of Decision, keyed by "part" = index into data's bodies:
             {"part": k, "winner": W, "runner_up": ..., "confidence": 0..1, "action": build|flag|ask, "why": [str]}
             W = {"tool", "params", "geon", "source": "rules"|"geon"|"morph", ...optional:
                  "part":    a classify Part (rules winner): its dims/center/axes/reason/round/surface/volume are
                            reused, tool + params come from W (params deep-copied, Writer mutates "revise");
                  "subparts": [(body, Part), ...] a decomposed BOARDS winner, exactly what boards.expand adds per
                            parent (body = virtual body, meta src/sub filled here if absent). The parent k becomes a
                            SKIP part, subparts are appended and join the parent's groups (same as expand).}
             Without W["part"] the OBB (dims/center/axes) is computed from the body's vertices.
             A body with no decision becomes SKIP (reported action "skip", why "no decision").
Output
  data   copy with "parts" (bodies) and "groups" permuted/extended to match the part list (bodies[k] <-> parts[k]);
         bodies are copied only when a datum snap moves vertices. meta.src is remapped to the parent's new index.
  parts  list[Part], Part.index = position. Tools: SLAB WALL COLUMN BEAM SHELL MORPH OBJECT SKIP.
  report {parts: [{part, old, tool, confidence, own_confidence, action, why, rhythm_group, snaps}],
          rhythm_groups, snaps, order (new -> old), totals: {by_action, by_tool, native, built, native_share}}
          native_share = native tools (SLAB WALL COLUMN BEAM SHELL) / parts that are not SKIP.

Stages: groups (L3) -> snaps (L2/L9) -> order (L10). Order = SLAB/WALL carcass, then everything else, then MORPH,
stable inside each rank. Note: Writer element IDs use the list position, so IDs follow the new order.
No Archicad calls here.
"""
from __future__ import annotations

import copy

import numpy as np

from ..classify import Part, bodies_of, _obb

TOOLS = {"SLAB", "WALL", "COLUMN", "BEAM", "SHELL", "MORPH", "OBJECT", "SKIP"}
NATIVE = {"SLAB", "WALL", "COLUMN", "BEAM", "SHELL"}
RHYTHM_TOL = 0.002     # m, L3: dims equal within 2 mm
SNAP_TOL = 0.003       # m, L9/L2: heights snap to a datum within 3 mm
BUILD, FLAG = 0.80, 0.55


def _V(body) -> np.ndarray:
    return np.array([[p["x"], p["y"], p["z"]] for p in body["vertices"]], float)


def _action(conf: float) -> str:
    return "build" if conf >= BUILD else "flag" if conf >= FLAG else "ask"


def _virtual(body) -> bool:
    return "src" in body.get("meta", {})


def _virtual_dims(p: Part) -> list:
    """Own dims of a virtual board part (Part.dims is the parent's, so siblings would all look alike)."""
    q = p.params
    if p.tool == "SLAB" and q.get("outline"):
        o = np.array(q["outline"], float)
        return sorted([float(q["thickness"])] + [float(x) for x in np.ptp(o[:, :2], axis=0)])
    if p.tool == "WALL" and q.get("path"):
        pts = np.array(q["path"]["points"], float)
        ln = float(np.linalg.norm(np.ptp(pts[:, :2], axis=0))) if len(pts) else 0.0
        return sorted([float(q["thickness"]), float(q["height"]), ln])
    if p.tool == "COLUMN" and q.get("box"):
        return sorted(float(x) for x in np.ptp(np.array(q["box"], float), axis=0))
    return list(p.dims)


def _make_part(k: int, body: dict, w: dict) -> Part:
    tool = w["tool"]
    if tool not in TOOLS:
        raise ValueError(f"decision for part {k}: unknown tool {tool!r}")
    params = copy.deepcopy(w.get("params") or {})
    src = w.get("part")
    if src is not None:
        return Part(index=k, tool=tool, reason=src.reason, dims=list(src.dims), center=list(src.center),
                    axes=copy.deepcopy(src.axes), volume=src.volume, round=src.round, surface=src.surface,
                    params=params)
    d, ax, c = _obb(_V(body))
    return Part(index=k, tool=tool, reason=f"{w.get('source', '?')}: {w.get('geon', '')}".strip(), dims=list(d),
                center=list(c), axes=ax.tolist(), volume=float(np.prod(d)), params=params)


def _snap_value(z: float, datums: list):
    best = min(datums, key=lambda d: abs(d - z))
    return best if 1e-9 < abs(best - z) <= SNAP_TOL else None


def lower(data: dict, decisions: list, datums_mm: list | None = None):
    bodies0 = list(bodies_of(data))
    by_part = {d["part"]: d for d in decisions}
    n0 = len(bodies0)

    # ---- 1. entries: (body, Part, old_index, decision) incl. appended board subparts
    entries = []
    for k in range(n0):
        d = by_part.get(k)
        if d is None:
            sk = Part(index=k, tool="SKIP", reason="no decision", dims=[0, 0, 0], center=[0, 0, 0],
                      axes=np.eye(3).tolist(), volume=0.0)
            entries.append([bodies0[k], sk, k, None])
        elif d["winner"].get("subparts"):
            parent = _make_part(k, bodies0[k], {**d["winner"], "tool": "SKIP", "params": {}})
            parent.reason = f"rebuilt as {len(d['winner']['subparts'])} boards"
            entries.append([bodies0[k], parent, k, d])
        else:
            entries.append([bodies0[k], _make_part(k, bodies0[k], d["winner"]), k, d])
    subs_of: dict[int, list[int]] = {}
    for k in range(n0):
        d = entries[k][3]
        if d is None or not d["winner"].get("subparts"):
            continue
        for j, (sb, sp) in enumerate(d["winner"]["subparts"]):
            sb = {**sb, "meta": {**sb.get("meta", {}), "src": k, "sub": sb.get("meta", {}).get("sub", j)}}
            sp = copy.deepcopy(sp)
            sp.dims = _virtual_dims(sp)
            entries.append([sb, sp, len(entries), d])
            subs_of.setdefault(k, []).append(len(entries) - 1)
    for e in entries:                                      # old index of pass-through virtual bodies keeps own dims
        if _virtual(e[0]) and e[1].tool != "SKIP" and e[2] < n0:
            e[1].dims = _virtual_dims(e[1])

    # ---- 2. L3 rhythm groups (same tool, sorted dims within 2 mm)
    rg: dict[int, int] = {}
    groups_out = []
    buckets: dict[str, list[int]] = {}
    for i, e in enumerate(entries):
        if e[1].tool not in ("SKIP", "OBJECT"):
            buckets.setdefault(e[1].tool, []).append(i)
    for tool, idx in buckets.items():
        placed: list[list[int]] = []
        for i in idx:
            dm = np.array(sorted(entries[i][1].dims), float)
            for g in placed:
                if np.all(np.abs(np.array(sorted(entries[g[0]][1].dims), float) - dm) <= RHYTHM_TOL):
                    g.append(i)
                    break
            else:
                placed.append([i])
        for g in placed:
            if len(g) < 2:
                continue
            gid = len(groups_out)
            conf = max(float(entries[i][3]["confidence"]) if entries[i][3] else 0.0 for i in g)
            groups_out.append({"id": gid, "tool": tool, "dims_mm": [round(x * 1000, 1) for x in
                                                                     sorted(entries[g[0]][1].dims)],
                               "members": list(g), "confidence": round(conf, 4)})
            for i in g:
                rg[i] = gid

    # ---- 3. L2/L9 datum snaps (object-local mm from min z)
    snaps_all, snaps_of = [], {}
    if datums_mm:
        keep = [e[0] for e in entries if e[1].tool not in ("OBJECT", "SKIP")] or [e[0] for e in entries]
        lo_z = min(float(_V(b)[:, 2].min()) for b in keep)
        datums = [lo_z + d / 1000.0 for d in datums_mm]      # world z, m

        def rec(i, what, old, new):
            s = {"entry": i, "what": what, "old_mm": round((old - lo_z) * 1000, 2),
                 "new_mm": round((new - lo_z) * 1000, 2)}
            snaps_of.setdefault(i, []).append(s)
            snaps_all.append(s)

        for i, e in enumerate(entries):
            b, p = e[0], e[1]
            if p.tool not in ("SLAB", "WALL"):
                continue
            q = p.params
            if _virtual(b):
                if p.tool == "SLAB" and "top" in q:
                    n = _snap_value(float(q["top"]), datums)
                    if n is not None:
                        rec(i, "slab top", float(q["top"]), n)
                        q["top"] = n
                elif p.tool == "WALL" and "z0" in q:
                    z0, top = float(q["z0"]), float(q["z0"]) + float(q["height"])
                    nz0, ntop = _snap_value(z0, datums), _snap_value(top, datums)
                    if nz0 is not None:
                        rec(i, "wall bottom", z0, nz0)
                    if ntop is not None:
                        rec(i, "wall top", top, ntop)
                    nz0, ntop = nz0 if nz0 is not None else z0, ntop if ntop is not None else top
                    q["z0"], q["height"] = nz0, ntop - nz0
            else:
                v = _V(b)
                zmin, zmax = float(v[:, 2].min()), float(v[:, 2].max())
                moves = []
                if p.tool == "SLAB":
                    moves = [("slab top", zmax, _snap_value(zmax, datums), v[:, 2] >= zmax - 1e-6)]
                else:
                    moves = [("wall bottom", zmin, _snap_value(zmin, datums), v[:, 2] <= zmin + 1e-6),
                             ("wall top", zmax, _snap_value(zmax, datums), v[:, 2] >= zmax - 1e-6)]
                moves = [m for m in moves if m[2] is not None]
                if moves:
                    for what, old, new, mask in moves:
                        v[mask, 2] = new
                        rec(i, what, old, new)
                    e[0] = {**b, "vertices": [{"x": float(r[0]), "y": float(r[1]), "z": float(r[2])} for r in v]}

    # ---- 4. L10 order
    def rank(e):
        return 2 if e[1].tool == "MORPH" else 0 if e[1].tool in ("SLAB", "WALL") else 1

    order = sorted(range(len(entries)), key=lambda i: (rank(entries[i]), i))
    new_of = {old: new for new, old in enumerate(order)}

    bodies, parts = [], []
    for new, old in enumerate(order):
        b, p = entries[old][0], entries[old][1]
        if _virtual(b):
            b = {**b, "meta": {**b["meta"], "src": new_of[b["meta"]["src"]]}}
        p.index = new
        bodies.append(b)
        parts.append(p)

    groups = [list(g) for g in (data.get("groups") or [list(range(n0))])]
    for g in groups:
        for k in list(g):
            g.extend(subs_of.get(k, []))
    groups = [[new_of[i] for i in g if i in new_of] for g in groups]
    out = {**data, "parts": bodies, "groups": groups}

    # ---- report
    prow = []
    for new, old in enumerate(order):
        e = entries[old]
        d = e[3]
        own = float(d["confidence"]) if d else 0.0
        gid = rg.get(old)
        conf = groups_out[gid]["confidence"] if gid is not None else own
        action = (d["action"] if d else "skip")
        if d and conf > own and action != "build" and _action(conf) != action:
            action = _action(conf)
        prow.append({"part": new, "old": old, "tool": e[1].tool, "confidence": round(conf, 4),
                     "own_confidence": round(own, 4), "action": action,
                     "why": list(d["why"]) if d else ["no decision"], "rhythm_group": gid,
                     "snaps": snaps_of.get(old, [])})
    for g in groups_out:
        g["members"] = [new_of[i] for i in g["members"]]
    for s in snaps_all:
        s["part"] = new_of[s.pop("entry")]
    by_action, by_tool = {}, {}
    for r in prow:
        by_action[r["action"]] = by_action.get(r["action"], 0) + 1
        by_tool[r["tool"]] = by_tool.get(r["tool"], 0) + 1
    built = sum(n for t, n in by_tool.items() if t != "SKIP")
    native = sum(n for t, n in by_tool.items() if t in NATIVE)
    report = {"parts": prow, "rhythm_groups": groups_out, "snaps": snaps_all, "order": order,
              "totals": {"by_action": by_action, "by_tool": by_tool, "native": native, "built": built,
                         "native_share": round(native / built, 4) if built else 0.0}}
    return out, parts, report


def confidence_property(data: dict, report: dict, prefix: str) -> dict:
    """{Writer element ID: confidence} so a later step can write it as an Archicad property (no Archicad calls).
    ID formula mirrors Writer._id (group index = last group listing the part); SKIP parts are omitted."""
    group_of = {}
    for gi, g in enumerate(data.get("groups") or []):
        for k in g:
            group_of[k] = gi
    bodies = bodies_of(data)
    ids = {}
    for r in report["parts"]:
        if r["tool"] == "SKIP":
            continue
        k, m = r["part"], bodies[r["part"]].get("meta", {})
        if "src" in m:
            eid = f"N3DR-{prefix}-G{group_of.get(k, 0):02d}-{m['src']:03d}-{m['sub'] + 1:02d}"
        else:
            eid = f"N3DR-{prefix}-G{group_of.get(k, 0):02d}-{k:03d}"
        ids[eid] = r["confidence"]
    return ids
