"""Twins (A34): copies and mirror images of one part must come out with the same amount of material.

    apply(r)      over a read() result: a twin whose reading holds clearly more or less than the others' becomes "ask"

The engine reads every part by itself, so a fault that hits one armrest and not its mirror image shows here, however well each reading
seems to fit. Nothing is copied from one twin to the other: the odd one is a question for a person.
"""
from __future__ import annotations

import numpy as np

from ..classify import bodies_of

SAME = 0.001           # m: the corners of two twins lie equally far from their middles within this
DIFFER = 0.10          # material differs by more than this share
OFF_MIN = 0.002        # m: ... and by this much on average over the part's surface (a 25 mm foot read 1 mm thicker is no fault)
SAME_MESH = 0.02       # twins hold the same volume in the file within this share (boards of 20 and 15 mm are no twins)
VERTS = 4


def _shape(b):
    V = np.array([[q["x"], q["y"], q["z"]] for q in b["vertices"]], float).reshape(-1, 3)
    if len(V) < VERTS:
        return None
    c = V - V.mean(0)
    return np.sort(np.linalg.norm(c, axis=1)), np.sort(c[:, 2]), _mesh_volume(b)       # (blind to turning in plan and to mirroring)


def groups(bodies) -> list[list[int]]:
    """Parts that are the same shape: moved, turned in plan or mirrored."""
    S = [_shape(b) for b in bodies]
    by: dict[int, list[list[int]]] = {}
    for k, s in enumerate(S):
        if s is None:
            continue
        for g in by.setdefault(len(s[0]), []):
            o = S[g[0]]
            up = np.abs(o[1] - s[1]).max() <= SAME or np.abs(o[1] + s[1][::-1]).max() <= SAME       # upside down is a twin too
            if up and abs(o[2] - s[2]) <= SAME_MESH * max(o[2], s[2]) and np.abs(o[0] - s[0]).max() <= SAME:
                g.append(k)
                break
        else:
            by[len(s[0])].append([k])
    return [g for gs in by.values() for g in gs if len(g) > 1]


def _material(w, body):
    """Volume of a reading's elements, m3; None: a Morph (exact) or nothing to measure."""
    from . import intent
    from .judge import _prism_volume, member_prisms
    if w["tool"] in ("MORPH", "SKIP", "OBJECT"):
        return None
    v = 0.0
    for tool, q, part, V, virtual in intent.members(w, body):
        if tool in ("SKIP", "OBJECT", "MORPH"):
            continue
        v += sum(map(_prism_volume, member_prisms(tool, q, part, V, virtual)[0])) * (-1 if q.get("operator") else 1)
    return v


def _mesh_volume(body):
    from .coverage import _mesh
    T = _mesh(body)
    T = T - T.reshape(-1, 3).mean(0) if len(T) else T
    return abs(float(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6)) if len(T) else 0.0


def _area(body):
    from .coverage import _mesh
    T = _mesh(body)
    return float(np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum() / 2) if len(T) else 0.0


def apply(r: dict, log=print) -> dict:
    bodies = list(bodies_of(r["data"]))
    at = {d["part"]: i for i, d in enumerate(r["decisions"])}
    out = list(r["decisions"])
    for g in groups(bodies):
        vol = {}
        for k in g:
            d = out[at[k]] if k in at else None
            if d is None or d["winner"].get("row") is not None:
                continue
            try:
                v = _material(d["winner"], bodies[k])
            except Exception as e:
                log(f"  twins: #{k} has no solid: {e!r}")
                continue
            if v:
                vol[k] = v
        if len(vol) < 2 or max(vol.values()) <= (1 + DIFFER) * min(vol.values()):
            continue
        if max(vol.values()) - min(vol.values()) < OFF_MIN * _area(bodies[g[0]]):
            continue
        want = _mesh_volume(bodies[g[0]]) if len(vol) == 2 else float(np.median(list(vol.values())))
        far = {k: abs(v - want) for k, v in vol.items()}
        odd = [max(far, key=far.get)] if len(vol) == 2 else [k for k, x in far.items() if x > DIFFER * want]
        for k in odd:
            twin = next((j for j in vol if j not in odd), next(j for j in vol if j != k))
            d = out[at[k]]
            why = f"A34: its twin #{twin} comes out with {vol[twin] * 1e6:.0f} cm3, this one with {vol[k] * 1e6:.0f}: one is misread"
            out[at[k]] = {**d, "action": "ask", "why": [*d["why"], why]}
            log(f"  TWINS #{k}: {why}")
    return {**r, "decisions": out}
