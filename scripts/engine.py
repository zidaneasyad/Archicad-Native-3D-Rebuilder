"""N3DR translation engine, end to end: LOOK -> DESCRIBE -> PROPOSE / JUDGE / DECIDE -> ORDER -> BUILD.

Usage:  python scripts/engine.py fixtures/<name>.json <PREFIX> [--dry] [--x 2.0 --y 0.0] [--render]
        without --dry: --project <name> is required; builds into that open Archicad project only
        (out/<name>.engine.rebuild.json)
        python scripts/engine.py fixtures/<name>.json <PREFIX> --score out/<name>_v4.rebuild.compare.json
--dry      builds every Writer payload, sends nothing (no Archicad calls).
--render   re-render the survey views even if out/<name>.engine/views.json exists.
Readings are kept in out/<name>.engine/read.json: a live build after a dry run starts at once (--fresh reads again).
What a person marked in scripts/preview.py (intent/<name>.json) is laid over the readings (--no-intent leaves it out).
--score    OFFLINE scoring after the run, against a hand-model answer key (compare.py rows). The engine itself never
           reads the key: it is opened only inside score(), after the decisions are written.
Writes out/<name>.engine.json (decisions, per-part element types, totals).
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n3dr.engine.intent import load as load_intent  # noqa: E402
from n3dr.engine.run import build, plan, read  # noqa: E402
from n3dr.engine.rows import tidy as tidy_rows  # noqa: E402
from n3dr.tapir import TapirError  # noqa: E402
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
    ap.add_argument("--fresh", action="store_true", help="read every part again, even if the last readings still hold")
    ap.add_argument("--no-intent", action="store_true", help="ignore intent/<name>.json (what a person marked in the preview)")
    ap.add_argument("--score", help="answer key (compare.py json); read only after the run, for scoring")
    a = ap.parse_args()
    t0 = time.time()
    src = Path(a.fixture)
    r = read(src, jobs=a.jobs, look=a.render, fresh=a.fresh)
    pl = plan(r, a.prefix, (a.x, a.y), None if a.no_intent else load_intent(src))
    w, items, report, decisions = pl["writer"], pl["items"], pl["report"], pl["decisions"]
    types = element_types(w, items, report)
    arcs = arc_geometry(w, report)
    if not a.dry:                                   # BUILD (one writer at a time): same lowered parts, sent to Archicad
        if not a.project:
            raise SystemExit("live build needs --project <name>: the Archicad project to write into (never guessed)")
        try:
            live = build(pl, a.project, a.layer)
        except TapirError as e:
            raise SystemExit(str(e))
        (ROOT / "out" / f"{src.stem}.engine.rebuild.json").write_text(json.dumps(live, indent=1, default=str),
                                                                     encoding="utf-8")
    secs = round(time.time() - t0, 1)
    # ---- outputs
    by_action, by_tool = Counter(), Counter()
    for d in decisions:
        by_action[d["action"]] += 1
        by_tool[d["winner"]["tool"]] += 1
    srcs = Counter(d["winner"]["source"] for d in decisions if d["action"] not in ("skip", "object"))
    out = {"source": src.name, "prefix": a.prefix, "seconds": {**r["seconds"], "total": secs}, "readings_kept": r["cached"],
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
                          "candidates": r["candidates"].get(d["part"]), **({"intent": d["intent"]} if d.get("intent") else {})}
                         for d in decisions],
           "trimmed": r["trims"], "overlaps": pl["overlaps"], "coverage": pl["coverage"], "rows": tidy_rows(r["rows"]),
           "joined": [{"id": w._id(j["part"]), "parts": [pl["old_of"](k) for k in (j["part"], *j["joined"])], "closed": j["closed"]}
                      for j in pl["joined"]],
           "profiles": [{"name": x["name"], "reused": bool(x.get("reused")), "size_mm": x["size_mm"], "points": x["loop"]["points"], "arcs": x["loop"]["arcs"],
                         "elements": [w._id(k) for k in x["parts"]]} for x in w.profiles],
           "types": {str(k): dict(v) for k, v in sorted(types.items())},
           "arcs": {str(k): v for k, v in sorted(arcs.items())},
           "lower_report": {kk: vv for kk, vv in report.items() if kk != "parts"}}
    dst = ROOT / "out" / f"{src.stem}.engine.json"
    dst.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    lt = report["totals"]
    print(f"\ndecisions by action {dict(by_action)}")
    for x in out["profiles"]:
        print(f"{'the project' + chr(39) + 's own' if x['reused'] else 'new'} profile {x['name']}: {x['size_mm'][0]:g} x {x['size_mm'][1]:g} mm, for {len(x['elements'])} Wall part(s)")
    print(f"winners by tool {dict(by_tool)}  by source {dict(srcs)}")
    print(f"lowered parts by tool {lt['by_tool']}  native share {lt['native_share']:.1%} "
          f"({lt['native']}/{lt['built']} non-SKIP)")
    print(f"payload items {out['totals']['payload_items']}")
    cv = pl["coverage"]
    off = sorted(v["p95_mm"] for v in cv["by_part"].values() if v["status"] == "built" and v["p95_mm"] is not None)
    print(f"coverage {cv['parts']} parts: {cv['built']} built, {cv['merged']} merged, {cv['dropped']} dropped, "
          f"{len(cv['missing'])} missing{' ' + str(cv['missing']) if cv['missing'] else ''}, {len(cv['extra'])} sticking out{' ' + str(cv['extra']) if cv['extra'] else ''}"
          + (f"; surface (95 %) median {off[len(off) // 2]:g} mm, worst {off[-1]:g} mm" if off else "") + f"  ({cv['seconds']} s)")
    print(f"seconds look {r['seconds']['look']:.1f}  judge {r['seconds']['judge']:.1f}  total {secs}"
          + ("  (readings kept from the last run)" if r["cached"] else ""))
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
