"""One run of the engine in three steps, shared by scripts/engine.py and scripts/preview.py.

    r  = read(src)                       every part read (the slow step). Kept in out/<name>.engine/read.json until the
                                         object or the reading code changes, so a second run or a live build starts at once.
    pl = plan(r, prefix, origin, intent) readings + the person's intent -> Writer-ready parts and checks. Seconds.
    build(pl, project)                   the plan sent to Archicad (live).

No step guesses a project: build() takes it by name.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..classify import Part, bodies_of
from ..writer import Writer
from . import coverage, pairs, rows
from . import intent as intents
from .joints import clashes, join_runs, trim_buried
from .judge import judge, member_prisms
from .lower import lower

ROOT = Path(__file__).resolve().parents[2]
READERS = ("boards.py", "carcass.py", "classify.py", "dense.py", "nd.py", "engine/cad.py", "engine/habits.py", "engine/joints.py",
           "engine/judge.py", "engine/render.py", "engine/run.py", "engine/section.py", "engine/slicer.py", "openings.py")       # code a reading depends on
NATIVE = ("SLAB", "WALL", "SHELL", "COLUMN", "BEAM")


# ------------------------------------------------------------------ readings <-> plain JSON
def _plain(o):
    if isinstance(o, Part):
        return {"~part": {f.name: _plain(getattr(o, f.name)) for f in dataclasses.fields(o)}}
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(o.tolist())
    return o.item() if isinstance(o, np.generic) else o


def _winner_out(w, bodies, k):
    """A sub-element that keeps its parent's mesh stores a reference, not one more copy of it."""
    if not w.get("subparts"):
        return _plain(w)
    subs = [[{"~mesh": k, "meta": b["meta"]} if b["vertices"] == bodies[k]["vertices"]
             and b["polygons"] == bodies[k]["polygons"] else b, p] for b, p in w["subparts"]]
    return _plain({**w, "subparts": subs})


def _winner_in(w, bodies):
    if w.get("subparts"):
        w["subparts"] = [({**bodies[b["~mesh"]], "meta": b["meta"]} if "~mesh" in b else b, p) for b, p in w["subparts"]]
    return w


def _hook(d):
    return Part(**d["~part"]) if "~part" in d else d


def _key(src: Path) -> str:
    h = hashlib.sha256(src.read_bytes())
    for f in READERS:
        h.update((ROOT / "n3dr" / f).read_bytes())
    return h.hexdigest()


# ------------------------------------------------------------------ 1. read
def load(src) -> dict:
    return json.loads(Path(src).read_text(encoding="utf-8"))


def _across(r, log):
    """The steps that compare parts with each other: rows of ribs (A31), then twins (A34)."""
    return pairs.apply(rows.apply(r, log), log)


def read(src, log=print, jobs=None, look=False, fresh=False, data=None, progress=None) -> dict:
    """{data, trims, decisions, choices {part: [reading]}, candidates, views, seconds, cached}."""
    t0 = time.time()
    src = Path(src)
    vdir = ROOT / "out" / f"{src.stem}.engine"
    vj, cache = vdir / "views.json", vdir / "read.json"
    data = data or load(src)
    keys = [intents.key_of(b) for b in bodies_of(data)]      # parts as imported, before buried ends are cut
    key = _key(src)
    if cache.exists() and vj.exists() and not (look or fresh):
        c = json.loads(cache.read_text(encoding="utf-8"), object_hook=_hook)
        if c["key"] == key:
            bodies = list(bodies_of(data))
            for k, b in c["trimmed"].items():
                bodies[int(k)] = b
            for k, m in enumerate(c["meta"]):
                bodies[k] = {**bodies[k], "meta": m}
            data = {**data, "parts": bodies}
            for d in c["decisions"]:
                d["winner"] = _winner_in(d["winner"], bodies)
            choices = {int(k): [_winner_in(w, bodies) for w in ws] for k, ws in c["choices"].items()}
            log(f"readings kept from the last run ({cache.relative_to(ROOT)})")
            return _across({"src": src, "data": data, "trims": c["trims"], "decisions": c["decisions"], "choices": choices, "keys": keys,
                    "candidates": {int(k): v for k, v in c["candidates"].items()}, "cached": True,
                    "views": json.loads(vj.read_text(encoding="utf-8")),
                    "seconds": {"look": 0.0, "judge": round(time.time() - t0, 1), "judge_classify": 0.0, "judge_total": 0.0}}, log)
    ex = None                                        # LOOK runs in the background while the parts are read
    if look or not vj.exists() or vj.stat().st_mtime < src.stat().st_mtime:      # (a re-imported object: look again)
        from .render import render
        ex = ThreadPoolExecutor(1).submit(render, src, vdir)
    waited = []

    def get_views():
        t = time.time()
        if ex:
            ex.result()
        waited.append(time.time() - t)
        return json.loads(vj.read_text(encoding="utf-8"))
    data, trims = trim_buried(data, log)             # G02: hidden ends inside a neighbour are no shape
    decisions, info = judge(data, get_views, log, jobs=jobs, progress=progress)   # parts in parallel (None = automatic)
    views = get_views()
    t_look = waited[0]                               # only the time spent waiting for it
    bodies = bodies_of(data)
    sec = {"look": round(t_look, 1), "judge": round(time.time() - t0 - t_look, 1),
           **{"judge_" + k: v for k, v in info["seconds"].items()}}
    choices = {k: v.get("choices", []) for k, v in info["parts"].items()}
    cands = {k: v.get("candidates") for k, v in info["parts"].items()}
    cut = {t["part"] for t in trims}
    vdir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(_plain({
        "key": key, "trims": trims, "trimmed": {k: bodies[k] for k in cut}, "meta": [b.get("meta", {}) for b in bodies],
        "decisions": [{**d, "winner": _winner_out(d["winner"], bodies, d["part"])} for d in decisions],
        "choices": {k: [_winner_out(w, bodies, k) for w in ws] for k, ws in choices.items()}, "candidates": cands})),
        encoding="utf-8")
    return _across({"src": src, "data": data, "trims": trims, "decisions": decisions, "choices": choices, "candidates": cands,
            "keys": keys, "views": views, "seconds": sec, "cached": False}, log)


# ------------------------------------------------------------------ 2. plan
def planned_solids(w: Writer, log=print) -> dict[int, list]:
    """{element: prisms} of every native element as it will be built (Morphs and SEO operators left out)."""
    out = {}
    for k, p in enumerate(w.parts):
        if p.tool in NATIVE and not p.params.get("operator"):
            V = np.array([[q["x"], q["y"], q["z"]] for q in w.bodies[k]["vertices"]], float)
            try:
                prs = member_prisms(p.tool, p.params, p, V, "src" in w.bodies[k].get("meta", {}))[0]
            except Exception as e:
                log(f"  overlap check skipped {w._id(k)}: {e!r}")
                continue
            if prs:
                out[k] = prs
    return out


def plan(r: dict, prefix: str, origin=(2.0, 0.0), intent: dict | None = None, log=print) -> dict:
    """{decisions, data, parts, report, writer (dry), items, joined, overlaps, cuts, notes, coverage}."""
    data = r["data"]
    decisions, notes = intents.apply_all(r, intent)
    for n in notes:
        log(f"  INTENT #{n['part']}: {n['what']}" + ("" if n["ok"] else "  ** NOT APPLIED **"))
    decisions = [{**d, "why": list(d["why"])} for d in decisions]
    decisions = rows.attach(decisions, r.get("rows", []), bodies_of(data))   # A31: cutters shared by a row of ribs
    ldata, parts, report = lower(data, decisions, r["views"].get("datums_mm"))
    joined = join_runs(ldata, parts, log)            # G03: a frame cut in two by the file is one run of Walls
    for j in joined:
        for k in j["joined"]:
            report["parts"][k]["tool"] = "SKIP"
            n = report["totals"]
            n["by_tool"]["WALL"] -= 1
            n["by_tool"]["SKIP"] = n["by_tool"].get("SKIP", 0) + 1
            n["native"], n["built"] = n["native"] - 1, n["built"] - 1
    w = Writer(ldata, parts, prefix=prefix, origin=origin, dry=True)
    items = w.build()
    old_of = lambda k: report["order"][w.bodies[k].get("meta", {}).get("src", k)]
    src_bodies = bodies_of(data)

    def source_of(k):
        """(part id, source body); a joined run has the material of all its parts."""
        more = [src_bodies[old_of(j)] for j in w.bodies[k].get("meta", {}).get("joined", [])]
        b = src_bodies[old_of(k)]
        for m in more:
            n = len(b["vertices"])
            b = {"vertices": b["vertices"] + m["vertices"],
                 "polygons": b["polygons"] + [{"vertexIds": [i + n for i in q["vertexIds"]]} for q in m["polygons"]]}
        return old_of(k), b
    over, cuts = [], []
    edge_run = lambda k: w.parts[k].params.get("run")
    solids = planned_solids(w, log)
    for c in clashes(solids, source_of):
        if edge_run(c["a"]) is not None and edge_run(c["a"]) == edge_run(c["b"]):
            continue                                 # two Walls of one edging: Archicad mitres them at the corner (A24)
        pa = [old_of(c["a"]), old_of(c["b"])]
        c = {**c, "a": w._id(c["a"]), "b": w._id(c["b"]), "parts": pa}
        over.append(c)
        cut = c.get("cut")
        if cut:                                      # the part in the slot cuts it (Solid Element Operation)
            cuts.append(cut)
            c["cut"] = [w._id(x) for x in cut]
            why = f"slot in {c['cut'][0]}: cut by {c['cut'][1]}"
        else:
            why = "also in the source" if c["in_source"] else "in neither source part"
        log(f"  {'SLOT' if cut else 'OVERLAP'} {c['a']} x {c['b']}: {c['size_mm']} mm ({why})")
        for d in decisions:                          # G02: an open overlap is for the modeller to look at, never "build"
            if d["part"] in pa:
                d["why"].append(f"overlaps part {pa[1] if d['part'] == pa[0] else pa[0]}: {why}")
                d["action"] = "flag" if d["action"] == "build" and not cut else d["action"]
    cover = coverage.check(data, decisions, report, w, items, solids, joined, log)     # no part disappears unreported
    return {"decisions": decisions, "data": ldata, "parts": parts, "report": report, "writer": w, "items": items,
            "coverage": cover,
            "joined": joined, "overlaps": over, "cuts": cuts, "notes": notes, "old_of": old_of,
            "prefix": prefix, "origin": origin}


# ------------------------------------------------------------------ 3. build (live)
def build(pl: dict, project: str, layer: str | None = None, log=print) -> dict:
    """The planned parts sent to the open Archicad project <project> (chosen by name). One writer at a time."""
    from ..tapir import Tapir
    ac = Tapir.for_project(project)                  # several Archicads may be open: by project name, not port
    log(f"LIVE target: {project} on port {ac.port}")
    live = Writer(pl["data"], pl["parts"], ac=ac, prefix=pl["prefix"], origin=pl["origin"], layer=layer, cuts=pl["cuts"]).run()
    log(f"LIVE created {live['created']}  failed {len(live['failed'])}  revised {len(live.get('revised', []))}  "
        f"groups {len(live['groups'])}")
    log(f"LIVE filed {live['filed']}")
    log(f"LIVE cuts {sum(bool(x.get('ok')) for x in live['seo'])} of {len(live['seo'])} linked")
    for x in [x for x in live["seo"] if x.get("error")][:10]:
        log(f"  CUT FAILED {x}")
    for x in [x for x in live.get("revised", []) if not x["ok"]][:10]:
        log(f"  REVISION FAILED {x}")
    for f in live["failed"][:10]:
        log(f"  FAIL {f}")
    return live
