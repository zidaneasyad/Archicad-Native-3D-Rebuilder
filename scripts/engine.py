"""N3DR translation engine, end to end: LOOK -> DESCRIBE -> PROPOSE / JUDGE / DECIDE -> ORDER -> BUILD.

Usage:  python scripts/engine.py fixtures/<name>.json <PREFIX> [--dry] [--x 2.0 --y 0.0] [--render]
        without --dry: --project <name> is required; builds into that open Archicad project only
        (out/<name>.engine.rebuild.json)
        python scripts/engine.py fixtures/<name>.json <PREFIX> --score out/<name>_v4.rebuild.compare.json
--dry      builds every Writer payload, sends nothing (no Archicad calls).
--render   re-render the survey views even if out/<name>.engine/views.json exists.
--score    OFFLINE scoring after the run, against a hand-model answer key (compare.py rows). The engine itself never
           reads the key: it is opened only inside score(), after the decisions are written.
Writes out/<name>.engine.json (decisions, per-part element types, totals).
"""
import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n3dr.engine.joints import clashes, trim_buried  # noqa: E402
from n3dr.engine.judge import judge  # noqa: E402
from n3dr.engine.lower import lower  # noqa: E402
from n3dr.writer import Writer  # noqa: E402

AC_TYPE = {"SLAB": "Slab", "WALL": "Wall", "SHELL": "Shell", "COLUMN": "Column", "BEAM": "Beam", "MORPH": "Morph"}


def element_types(w: Writer, items: dict, report: dict) -> dict[int, Counter]:
    """Archicad element types per SOURCE part after pass 1 + pass 2 (arc walls, Openings), from the dry payloads."""
    order = report["order"]
    src_of = lambda k: order[w.bodies[k].get("meta", {}).get("src", k)]
    out: dict[int, Counter] = {}
    for tool, lst in items.items():
        for k, _ in lst:
            out.setdefault(src_of(k), Counter())[AC_TYPE[tool]] += 1
    for k, p in enumerate(w.parts):
        for op in p.params.get("revise", []) if p.tool in AC_TYPE else []:
            if op["op"] == "wall_arcs":
                out.setdefault(src_of(k), Counter())["Wall"] += len(w.pending.get(k, {}).get("arcs", []))
            elif op["op"] in ("openings", "wall_openings"):
                out.setdefault(src_of(k), Counter())["Opening"] += len(op["openings"])
    return out


def arc_geometry(w: Writer, report: dict) -> dict[int, dict]:
    """Per SOURCE part: every arc of the lowered output (slab polygon arcs, wall-path arcs = arc walls, shell profile /
    contour arcs, beam profile arcs) with |sweep - turn of its corner| (deg), plus the source's fillet count
    (Rhino meta, rhino_in._fillets: cylinder faces that are not full tubes)."""
    from n3dr.engine.judge import arc_errors, member_prisms
    order = report["order"]
    out: dict[int, dict] = {}
    for k, p in enumerate(w.parts):
        if p.tool not in ("SLAB", "WALL", "SHELL", "COLUMN", "BEAM"):
            continue
        b = w.bodies[k]
        src = order[b.get("meta", {}).get("src", k)]
        V = np.array([[q["x"], q["y"], q["z"]] for q in b["vertices"]], float)
        try:
            loops = member_prisms(p.tool, p.params, p, V, "src" in b.get("meta", {}))[2]
        except Exception:
            continue
        r = out.setdefault(src, {"arcs": 0, "sweeps_deg": [], "err_deg": []})
        for pa in loops:
            r["arcs"] += len(pa.get("arcs", []))
            r["sweeps_deg"] += [round(float(np.degrees(a["arcAngle"])), 1) for a in pa.get("arcs", [])]
            r["err_deg"] += [round(e, 2) for e in arc_errors(pa)]
            r.setdefault("err_deg_strict", []).extend(round(e, 2) for e in arc_errors(pa, one_sided=False))
    for new, old in enumerate(order):
        b = w.bodies[new]
        if "src" in b.get("meta", {}):
            continue
        fil = b.get("meta", {}).get("fillets")
        if fil is not None:
            out.setdefault(old, {"arcs": 0, "sweeps_deg": [], "err_deg": []})["source_fillets"] = sum(1 for f in fil if f.get("ok") and f.get("sweep", 0) < 350)
    return out


def planned_solids(w: Writer) -> dict[int, list]:
    """{element: prisms} of every native element as it will be built (Morphs and SEO operators left out)."""
    from n3dr.engine.judge import member_prisms
    out = {}
    for k, p in enumerate(w.parts):
        if p.tool in ("SLAB", "WALL", "SHELL", "COLUMN", "BEAM") and not p.params.get("operator"):
            V = np.array([[q["x"], q["y"], q["z"]] for q in w.bodies[k]["vertices"]], float)
            try:
                prs = member_prisms(p.tool, p.params, p, V, "src" in w.bodies[k].get("meta", {}))[0]
            except Exception as e:
                print(f"  overlap check skipped {w._id(k)}: {e!r}")
                continue
            if prs:
                out[k] = prs
    return out


def _jac(a: Counter, b: Counter) -> float:
    return sum((a & b).values()) / max(sum((a | b).values()), 1)


def score(engine_json: Path, key_path: Path) -> dict:
    """Per-part element-type Jaccard of the engine's lowered output vs the hand model, and vs the v4 run."""
    e = json.loads(engine_json.read_text(encoding="utf-8"))
    key = json.loads(key_path.read_text(encoding="utf-8"))
    types = {int(k): Counter(v) for k, v in e["types"].items()}
    dec = {d["part"]: d for d in e["decisions"]}
    rows, jv4, je, conf_ok, conf_bad = [], [], [], [], []
    errs, errs_s, n_arcs, n_src_fil = [], [], 0, 0
    for k, ci, cm, j4 in key["rows"]:
        ci, cm = Counter(ci), Counter(cm)
        mine = types.get(k, Counter())
        j = _jac(ci, mine)
        jv4.append(_jac(ci, cm))
        je.append(j)
        d = dec.get(k, {})
        c = d.get("confidence")
        if c is not None and d.get("action") not in ("skip", "object"):
            (conf_ok if j == 1 else conf_bad).append(c)
        ag = e.get("arcs", {}).get(str(k), {})
        errs += ag.get("err_deg", [])
        errs_s += ag.get("err_deg_strict", ag.get("err_deg", []))
        n_arcs += ag.get("arcs", 0)
        n_src_fil += ag.get("source_fillets") or 0
        rows.append({"part": k, "intended": dict(ci), "v4": dict(cm), "engine": dict(mine), "j_v4": round(_jac(ci, cm), 2),
                     "arcs": ag.get("arcs", 0), "sweeps_deg": ag.get("sweeps_deg", []), "arc_err_deg": ag.get("err_deg", []),
                     "source_fillets": ag.get("source_fillets"),
                     "j_engine": round(j, 2), "winner": f"{d.get('winner', {}).get('source')}/{d.get('winner', {}).get('tool')}",
                     "confidence": c, "action": d.get("action")})
    res = {"parts": len(rows), "engine_mean": round(float(np.mean(je)), 4), "engine_exact": sum(j == 1 for j in je),
           "v4_mean": round(float(np.mean(jv4)), 4), "v4_exact": sum(j == 1 for j in jv4),
           "conf_exact_mean": round(float(np.mean(conf_ok)), 4) if conf_ok else None,
           "conf_mismatch_mean": round(float(np.mean(conf_bad)), 4) if conf_bad else None,
           "n_exact_conf": len(conf_ok), "n_mismatch_conf": len(conf_bad),
           "arc_metric": {"arcs": n_arcs, "corner_arcs_checked": len(errs),
                          "share_within_2deg": round(float(np.mean([x <= 2 for x in errs])), 4) if errs else None,
                          "mean_err_deg": round(float(np.mean(errs)), 2) if errs else None,
                          "max_err_deg": round(float(np.max(errs)), 1) if errs else None,
                          "share_within_2deg_strict": round(float(np.mean([x <= 2 for x in errs_s])), 4) if errs_s else None,
                          "mean_err_deg_strict": round(float(np.mean(errs_s)), 2) if errs_s else None,
                          "source_fillets": n_src_fil},
           "rows": rows}
    by_action: dict[str, list] = {}
    for r in rows:
        by_action.setdefault(r["action"], []).append(r["j_engine"])
    res["jaccard_by_action"] = {a: {"n": len(v), "mean": round(float(np.mean(v)), 3), "exact": sum(x == 1 for x in v)}
                                for a, v in by_action.items()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture")
    ap.add_argument("prefix")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--x", type=float, default=2.0)
    ap.add_argument("--y", type=float, default=0.0)
    ap.add_argument("--project", help="live build: name of the open Archicad project to write into (e.g. test)")
    ap.add_argument("--layer", help="Archicad layer for the object (default: the project's furniture layer)")
    ap.add_argument("--jobs", type=int, help="worker processes for judging (default: automatic; 1 = no parallel)")
    ap.add_argument("--score", help="answer key (compare.py json); read only after the run, for scoring")
    a = ap.parse_args()
    t0 = time.time()
    src = Path(a.fixture)
    vdir = ROOT / "out" / f"{src.stem}.engine"
    vj = vdir / "views.json"
    look = None                                      # LOOK runs in the background while the parts are read
    if a.render or not vj.exists() or vj.stat().st_mtime < src.stat().st_mtime:      # (a re-imported object: look again)
        from n3dr.engine.render import render
        look = ThreadPoolExecutor(1).submit(render, src, vdir)
    waited = []

    def get_views():
        t = time.time()
        if look:
            look.result()
        waited.append(time.time() - t)
        return json.loads(vj.read_text(encoding="utf-8"))
    data = json.loads(src.read_text(encoding="utf-8"))
    data, trims = trim_buried(data)                  # G02: hidden ends inside a neighbour are no shape
    decisions, info = judge(data, get_views, jobs=a.jobs)   # parts in parallel (None = automatic)
    views = get_views()
    t_look = waited[0]                               # only the time spent waiting for it
    t_judge = time.time() - t0 - t_look
    ldata, parts, report = lower(data, decisions, views.get("datums_mm"))
    w = Writer(ldata, parts, prefix=a.prefix, origin=(a.x, a.y), dry=True)
    items = w.build()
    types = element_types(w, items, report)
    arcs = arc_geometry(w, report)
    old_of = lambda k: report["order"][w.bodies[k].get("meta", {}).get("src", k)]
    src_bodies = data.get("parts") or [b for g in data["geometries3D"] for b in g.get("bodies", [])]
    over, cuts = [], []
    for c in clashes(planned_solids(w), lambda k: (old_of(k), src_bodies[old_of(k)])):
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
        print(f"  {'SLOT' if cut else 'OVERLAP'} {c['a']} x {c['b']}: {c['size_mm']} mm ({why})")
        for d in decisions:                          # G02: an open overlap is for the modeller to look at, never "build"
            if d["part"] in pa:
                d["why"].append(f"overlaps part {pa[1] if d['part'] == pa[0] else pa[0]}: {why}")
                d["action"] = "flag" if d["action"] == "build" and not cut else d["action"]
    live = None
    if not a.dry:                                   # BUILD (one writer at a time): same lowered parts, sent to Archicad
        if not a.project:
            raise SystemExit("live build needs --project <name>: the Archicad project to write into (never guessed)")
        from n3dr.tapir import Tapir, TapirError
        try:
            ac = Tapir.for_project(a.project)            # several Archicads may be open: by project name, not port
        except TapirError as e:
            raise SystemExit(str(e))
        print(f"LIVE target: {a.project} on port {ac.port}")
        wl = Writer(ldata, parts, ac=ac, prefix=a.prefix, origin=(a.x, a.y), layer=a.layer, cuts=cuts)
        live = wl.run()
        print(f"LIVE created {live['created']}  failed {len(live['failed'])}  revised {len(live.get('revised', []))}  "
              f"groups {len(live['groups'])}")
        print(f"LIVE filed {live['filed']}")
        print(f"LIVE cuts {sum(bool(x.get('ok')) for x in live['seo'])} of {len(live['seo'])} linked")
        for r in [r for r in live["seo"] if r.get("error")][:10]:
            print("  CUT FAILED", r)
        for r in [r for r in live.get("revised", []) if not r["ok"]][:10]:
            print("  REVISION FAILED", r)
        for f in live["failed"][:10]:
            print("  FAIL", f)
        (ROOT / "out" / f"{src.stem}.engine.rebuild.json").write_text(json.dumps(live, indent=1, default=str),
                                                                     encoding="utf-8")
    secs = round(time.time() - t0, 1)
    # ---- outputs
    by_action, by_tool = Counter(), Counter()
    for d in decisions:
        by_action[d["action"]] += 1
        by_tool[d["winner"]["tool"]] += 1
    srcs = Counter(d["winner"]["source"] for d in decisions if d["action"] not in ("skip", "object"))
    out = {"source": src.name, "prefix": a.prefix, "seconds": {"look": round(t_look, 1), "judge": round(t_judge, 1),
                                                                "total": secs, **{"judge_" + k: v for k, v in info["seconds"].items()}},
           "totals": {"decisions_by_action": dict(by_action), "winners_by_tool": dict(by_tool),
                      "winners_by_source": dict(srcs), "lowered": report["totals"],
                      "payload_items": {t: len(v) for t, v in items.items()}},
           "decisions": [{"part": d["part"], "winner": {"tool": d["winner"]["tool"], "source": d["winner"]["source"],
                                                       "geon": d["winner"].get("geon"),
                                                       "members": [sp.tool for _, sp in d["winner"].get("subparts") or []]
                                                       or [d["winner"]["tool"]],
                                                       "score": d["winner"].get("score")},
                          "runner_up": d["runner_up"], "confidence": d["confidence"], "action": d["action"],
                          "margin": d.get("margin"), "visibility": d.get("visibility"), "why": d["why"],
                          "candidates": info["parts"].get(d["part"], {}).get("candidates")}
                         for d in decisions],
           "trimmed": trims, "overlaps": over,
           "types": {str(k): dict(v) for k, v in sorted(types.items())},
           "arcs": {str(k): v for k, v in sorted(arcs.items())},
           "lower_report": {kk: vv for kk, vv in report.items() if kk != "parts"}}
    dst = ROOT / "out" / f"{src.stem}.engine.json"
    dst.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    lt = report["totals"]
    print(f"\ndecisions by action {dict(by_action)}")
    print(f"winners by tool {dict(by_tool)}  by source {dict(srcs)}")
    print(f"lowered parts by tool {lt['by_tool']}  native share {lt['native_share']:.1%} "
          f"({lt['native']}/{lt['built']} non-SKIP)")
    print(f"payload items {out['totals']['payload_items']}")
    print(f"seconds look {t_look:.1f}  judge {t_judge:.1f}  total {secs}")
    print("->", dst)
    if a.score:
        s = score(dst, ROOT / a.score)
        (ROOT / "out" / f"{src.stem}.engine.score.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
        print(f"\nSCORE vs hand model ({s['parts']} parts): engine mean Jaccard {s['engine_mean']:.3f}, exact "
              f"{s['engine_exact']}/{s['parts']}  |  v4 {s['v4_mean']:.3f}, exact {s['v4_exact']}/{s['parts']}")
        am = s["arc_metric"]
        print(f"arcs: {am['arcs']} in lowered output of the key parts; corner arcs checked {am['corner_arcs_checked']}, "
              f"within 2 deg {am['share_within_2deg']}, mean err {am['mean_err_deg']} deg, max {am['max_err_deg']}; "
              f"source fillets (same parts) {am['source_fillets']}; strict two-sided: within 2 deg "
              f"{am.get('share_within_2deg_strict')}, mean err {am.get('mean_err_deg_strict')} deg")
        print(f"confidence: exact-match parts {s['conf_exact_mean']} (n={s['n_exact_conf']}), mismatches "
              f"{s['conf_mismatch_mean']} (n={s['n_mismatch_conf']})  by action {s['jaccard_by_action']}")
        for r in s["rows"]:
            if r["j_engine"] != r["j_v4"]:
                tag = "BETTER" if r["j_engine"] > r["j_v4"] else "WORSE "
                print(f"  {tag} #{r['part']:3d} intended {r['intended']}  v4 {r['v4']} ({r['j_v4']})  engine "
                      f"{r['engine']} ({r['j_engine']})  {r['winner']} conf {r['confidence']} {r['action']}")


if __name__ == "__main__":
    main()
