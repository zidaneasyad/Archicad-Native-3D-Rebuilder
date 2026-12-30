"""Question sheets: the readings of a part the engine measured, laid side by side for an outside decider (an AI or a person).

    sheets(r, outdir, controls=6)  -> [question]      one PNG per different part + the list behind it (questions.json, key.json)

The decider chooses between readings, it never gives sizes: every option is a solid the engine built and measured. A sheet hides
what the engine chose, its score and its confidence, and the options are shuffled, so the answer is the decider's own.
Equal copies of a part are asked once ("copies").
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..classify import bodies_of
from . import coverage, intent
from .judge import _off, member_prisms
from .render import Mesh, _lines, depth_buffer

LETTERS = "ABCDEF"
BRIEF = """You decide how furniture and joinery parts are rebuilt with NATIVE Archicad 30 elements. One PNG sheet per part.
Each sheet: the whole object with the part in red (all its copies too), the part alone, then options A, B, C... drawn as they would be built.

Think like a LAZY but good modeller: what is the least work (fewest elements, fewest points, quickest to edit later) that still looks
like the part in the whole object at 1:20? Detail nobody would draw is not worth an element.

House rule (the owner's own choice, it beats accuracy)
1. One native element per real PIECE wins, even when it is 10-15 mm off or loses a dome, a small bend, a rebate or a groove.
   Not a stack of slices for one piece. But a thing made of real pieces is built from them: an H stretcher = 2 posts + 1 rail,
   a U-shaped handle = a bar + its 2 ends (Beams; an upright one Column + 2 Beams), a C-shaped plinth = 3 Walls.
2. Small does not mean Morph. A round knob or wheel = round Beam lying on its axis, a turned one = Beam with segments, a cup or peg =
   tapered Column or Beam. Morph only for a crooked little bracket or when nothing native resembles the part.
3. A hollow body stays hollow: straight ones from Walls + Slabs, curved ones as one Shell with its bays cut out (Solid Element Operation).
   A plate with a hole = one Slab with the hole, an upright board with a hole = one Wall + an Opening. If every option fills it, answer NONE and say so.
4. Between single elements take the one that says what the part IS: horizontal board = Slab, upright board or plinth = Wall,
   rail or post that spans or lies = Beam, straight leg or spindle = Column (a leaning round one = slanted Column, its rings left out),
   shaped outline = Shell.
   A front edge with a shape (rounded, moulded) is kept when one element can keep it.

Facts
- Slab: flat outline (holes, true arcs), always horizontal. Wall: upright, follows a line or arc in plan, constant thickness or a drawn profile.
  Column: upright or slanted, round or rectangular, may taper. Beam: along a line, may slope. Shell (extruded): any outline pushed in any
  direction. Morph: exact copy of the mesh, no dimensions to edit.
- "within x mm" = 95 % of the part's own surface lies this close to the option. It does NOT say the option adds no material: compare the pictures.
- "+ row cuts" = the same plain rectangular Wall repeated for every rib of a row, shaped by 2 bodies that run through the whole row
  (Solid Element Operations): 2 shapes to edit instead of one outline per rib.
- Element counts are per single part. The options are only what the engine found. When a clearly better native way is not
  offered (a Beam where only a Wall and a Slab are shown), answer NONE and name it in `better` ("1 x Beam, round").

Answer: a JSON list, one entry per question:
{"id": "...", "pick": "A", "sure": 0.0-1.0, "is": "what the part is, max 6 words", "why": "max 20 words", "better": ""}
"""
RED, GREY = (226, 92, 70), (232, 232, 230)
SIZE = 460                        # px: one picture
W_ = np.array([0.62, 0.62, -0.48])  # looking from the south-west and above
W_ = W_ / np.linalg.norm(W_)
U_ = np.cross(W_, [0, 0, 1.0]) / np.linalg.norm(np.cross(W_, [0, 0, 1.0]))
V_ = np.cross(U_, W_)


def _font(px):
    for f in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, px)
        except OSError:
            pass
    return ImageFont.load_default()


def _tri_body(T):
    T = np.asarray(T, float).reshape(-1, 3)
    return {"vertices": [{"x": a, "y": b, "z": c} for a, b, c in T.tolist()],
            "polygons": [{"vertexIds": [i, i + 1, i + 2]} for i in range(0, len(T), 3)]}


def picture(bodies, hot=(), size=SIZE, lohi=None):
    """Shaded line drawing from above; bodies in `hot` are red. lohi = corners the picture has to hold."""
    m = Mesh(bodies)
    P = m.V if lohi is None else np.array([[x, y, z] for x in lohi[:, 0] for y in lohi[:, 1] for z in lohi[:, 2]])
    a, b = P @ U_, P @ V_
    res = max(np.ptp(a), np.ptp(b), 1e-3) / (size * 0.9)
    u0, v1 = (a.min() + a.max()) / 2 - size * res / 2, (b.min() + b.max()) / 2 + size * res / 2
    pb, zb = depth_buffer(m, U_, V_, W_, u0, v1, res, size, size)
    ids = np.where(pb >= 0, m.part[pb], -1)
    ink = _lines(pb, zb, ids, m.N, res)
    base = np.where(np.isin(ids, list(hot))[..., None], RED, GREY).astype(float)
    shade = 0.62 + 0.38 * np.abs(m.N[pb] @ np.array([0.35, -0.5, 0.79]))
    im = np.where((pb >= 0)[..., None], base * shade[..., None], 255.0)
    im[(ink == 0)] = 30
    return Image.fromarray(im.astype(np.uint8))


def _smooth(prisms):
    """A leaning or tapered Column is measured as thin steps; Archicad builds it smooth, so it is drawn smooth."""
    n = {len(p["outer"]) for p in prisms}
    if len(prisms) < 4 or len(n) > 1 or any(abs(a["l1"] - b["l0"]) > 1e-6 for a, b in zip(prisms, prisms[1:])):
        return None
    R = [np.c_[p["outer"], np.full(len(p["outer"]), (p["l0"] + p["l1"]) / 2)] for p in prisms]
    R[0][:, 2], R[-1][:, 2] = prisms[0]["l0"], prisms[-1]["l1"]
    T = [np.array([[r[0], r[i], r[i + 1]] for i in range(1, len(r) - 1)]) for r in (R[0], R[-1])]
    a, b = R[0], R[-1]                                          # straight from end to end
    a1, b1 = np.roll(a, -1, 0), np.roll(b, -1, 0)
    return np.concatenate([*T, np.stack([a, a1, b1], 1), np.stack([a, b1, b], 1)])


def option(w, body) -> dict | None:
    """One reading as solids: {"tools", "T", "mm", "off"}; mm = 95 % of the part's surface lies this close to it.
    off = the same both ways, for people: material the reading adds counts too (a full board covers any shape cut from it)."""
    P = coverage._samples(body)
    if w["tool"] == "MORPH":
        return {"tools": ["MORPH"], "T": [coverage._mesh(body)], "mm": 0.0, "off": 0.0}
    T, tools = [], []
    for tool, q, part, V, virtual in intent.members(w, body):
        if tool in ("SKIP", "OBJECT") or (q or {}).get("operator"):
            continue
        try:
            prisms = member_prisms(tool, q, part, V, virtual)[0]
            s = _smooth(prisms) if tool == "COLUMN" else None
            tris = [coverage._prism_mesh(p) for p in prisms] if s is None else [s]
        except Exception:
            return None
        T += [np.asarray(t).reshape(-1, 3, 3) for t in tris if len(t)]
        path = (q or {}).get("path") if tool == "WALL" else None      # a bent line is one Wall per side in Archicad
        tools += [tool] * (len(path["points"]) - (0 if path.get("closed") else 1) if path else 1)
    if not T:
        return None
    A = np.concatenate(T)
    mm = float(np.percentile(coverage._Surface(A).distance(P), 95) * 1000)
    return {"tools": tools, "T": T, "mm": mm, "off": max(mm, 1000 * _off(body, A)[2])}


def say(tools):
    return " + ".join(f"{n} x {t.capitalize()}" for t, n in sorted(Counter(tools).items()))


ROW = " + row cuts"          # A31: plain Wall, repeated, shaped by 2 bodies shared with the whole row


def _sig(body, opts, action):
    V = np.array([[q["x"], q["y"], q["z"]] for q in body["vertices"]])
    if opts[0].get("row") is not None:
        return ("row", opts[0]["row"])
    return (tuple(np.round(np.sort(np.ptp(V, axis=0)[:2]), 2)), round(float(np.ptp(V[:, 2])), 2), len(V),
            tuple(sorted(say(o["tools"]) for o in opts)), action == "build")


def sheets(r: dict, outdir, controls=6, log=print, only=()) -> list[dict]:
    """r = run.read(). Every different unsure part, plus up to `controls` sure ones (to see if the decider breaks those).
    only: just the questions about these parts, sure or not."""
    out, name = Path(outdir), Path(r["src"]).stem
    out.mkdir(parents=True, exist_ok=True)
    bodies = list(bodies_of(r["data"]))
    seen, qs, sure = {}, [], 0
    for d in r["decisions"]:
        k = d["part"]
        if d["action"] in ("skip", "object"):
            continue
        row = ("row", d["winner"].get("row"))
        if row in seen:                                          # A31: a row of ribs is one question
            seen[row]["copies"].append(k)
            continue
        ws, opts = [d["winner"], *r["choices"].get(k, [])], []
        for w in ws:
            o = option(w, bodies[k])
            if o and say(o["tools"]) not in [say(x["tools"]) for x in opts]:
                opts.append({**o, "engine": w is d["winner"], "row": w.get("row")})
        if "MORPH" not in [t for o in opts for t in o["tools"]]:
            opts.append({**option({"tool": "MORPH"}, bodies[k]), "engine": False})
        # readings far off the shape are no real choice; the engine's own and the exact body always stay
        opts = [o for o in opts if o["engine"] or o["tools"] == ["MORPH"] or o["mm"] <= 15][:len(LETTERS)]
        if len(opts) < 2 or not opts[0]["engine"]:
            continue
        s = _sig(bodies[k], opts, d["action"])
        if s in seen:
            seen[s]["copies"].append(k)
            continue
        if d["action"] == "build":
            sure += 1
            if sure > controls and not only:
                continue
        rng = np.random.default_rng(int(hashlib.sha1(f"{name}{k}".encode()).hexdigest()[:8], 16))
        opts = [opts[i] for i in rng.permutation(len(opts))]
        seen[s] = {"id": f"{name}-{k}", "object": name, "part": k, "copies": [], "action": d["action"], "confidence": d["confidence"],
                   "opts": opts}
        qs.append(seen[s])
    if only:
        qs = [{**q, "part": k, "id": f"{name}-{k}", "copies": [c for c in (q["part"], *q["copies"]) if c != k]}
              for q in qs for k in only if k in (q["part"], *q["copies"])]
    whole = np.array([[v["x"], v["y"], v["z"]] for b in bodies for v in b["vertices"]])
    whole = np.array([whole.min(0), whole.max(0)])
    big, small = _font(22), _font(16)
    pub, key = [], []
    for q in qs:
        b = bodies[q["part"]]
        V = np.array([[p["x"], p["y"], p["z"]] for p in b["vertices"]])
        lohi = np.array([V.min(0), V.max(0)])
        pics = [(picture(bodies, [q["part"], *q["copies"]], lohi=whole), "the whole object", "this part and its copies in red"),
                (picture([b], lohi=lohi), "the part itself", " x ".join(f"{1000 * e:.0f}" for e in np.ptp(V, axis=0)) + " mm (x, y, z)")]
        for l, o in zip(LETTERS, q["opts"]):
            pics.append((picture([_tri_body(t) for t in o["T"]], lohi=lohi), f"{l}: {say(o['tools'])}" + (ROW if o.get("row") is not None else ""), f"within {o['off']:.1f} mm of the part"))
        cols = min(4, len(pics))
        rows = -(-len(pics) // cols)
        im = Image.new("RGB", (cols * (SIZE + 10), rows * (SIZE + 70)), "white")
        dr = ImageDraw.Draw(im)
        for i, (p, t1, t2) in enumerate(pics):
            x, y = (i % cols) * (SIZE + 10), (i // cols) * (SIZE + 70)
            im.paste(p, (x, y + 60))
            dr.text((x + 6, y + 4), t1, fill="black", font=big)
            dr.text((x + 6, y + 34), t2, fill=(90, 90, 90), font=small)
        im.save(out / f"{q['id']}.png")
        o_ = [{"letter": l, "tools": say(o["tools"]) + (ROW if o.get("row") is not None else ""), "mm": round(o["off"], 1)} for l, o in zip(LETTERS, q["opts"])]
        pub.append({"id": q["id"], "sheet": f"{q['id']}.png", "object": name, "count": 1 + len(q["copies"]),
                    "size_mm": np.round(1000 * np.ptp(V, axis=0)).astype(int).tolist(),
                    "above_floor_mm": round(1000 * float(V[:, 2].min() - whole[0, 2])), "options": o_})
        key.append({"id": q["id"], "part": q["part"], "copies": q["copies"], "action": q["action"], "confidence": q["confidence"],
                    "engine": next(l for l, o in zip(LETTERS, q["opts"]) if o["engine"])})
    log(f"{name}: {len(pub)} questions ({sum(k['action'] != 'build' for k in key)} unsure, "
        f"{sum(k['action'] == 'build' for k in key)} sure) for {sum(q['count'] for q in pub)} parts")
    (out / "BRIEF.md").write_text(BRIEF, encoding="utf-8")
    (out / f"{name}.questions.json").write_text(json.dumps(pub, indent=1), encoding="utf-8")
    return pub, key
