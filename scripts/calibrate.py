"""How far can the engine's confidence be trusted? Scores its choices against tools chosen by a PERSON.

  python scripts/calibrate.py                                   all known answers -> out/calibration.json + a table
  python scripts/calibrate.py --add <name> --from out/<rebuild>.compare.json
                                                                take answers from a hand model scored by scripts/compare.py

Answers live in answers/<object>.json: {"object", "by", "parts": {"<part>": ["SLAB", "WALL"]}}. Tools picked in the preview
(intent/<object>.json, "tool") count as answers too. Elements the engine built itself never do.
Identical copies of a part (same size, same mesh) count once: four equal legs are one answer.
Reads files only, never Archicad.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n3dr.classify import bodies_of  # noqa: E402
from n3dr.engine import calibrate, intent  # noqa: E402
from n3dr.engine.judge import BUILD, judge  # noqa: E402

ANSWERS = ROOT / "answers"


def add(name, src):
    rows = json.loads(Path(src).read_text(encoding="utf-8"))["rows"]
    parts = {str(r[0]): sorted({t.upper() for t in r[1]} - {"OPENING"}) for r in rows}
    parts = {k: v for k, v in parts.items() if v}
    ANSWERS.mkdir(exist_ok=True)
    (ANSWERS / f"{name}.json").write_text(json.dumps({"object": name, "by": "hand model", "parts": parts}, indent=1), encoding="utf-8")
    print(f"{len(parts)} answers -> answers/{name}.json")


def answers() -> dict:
    out = {}
    for p in sorted(ANSWERS.glob("*.json")):
        a = json.loads(p.read_text(encoding="utf-8"))
        out.setdefault(a["object"], {}).update({int(k): set(v) for k, v in a["parts"].items()})
    for p in sorted((ROOT / "intent").glob("*.json")):          # a tool picked by hand in the preview
        for k, v in json.loads(p.read_text(encoding="utf-8")).get("parts", {}).items():
            if v.get("tool"):
                out.setdefault(p.stem, {})[int(k)] = {v["tool"]} if isinstance(v["tool"], str) else set(v["tool"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--add")
    ap.add_argument("--from", dest="src")
    ap.add_argument("--want", type=float, default=0.90, help="share that must be right among parts built without asking")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.add:
        return add(a.add, a.src)
    rows, copies = [], 0
    for name, ans in answers().items():
        fx = ROOT / "fixtures" / f"{name}.json"
        if not fx.exists():
            print(f"{name}: no fixture, {len(ans)} answers not used")
            continue
        data = json.loads(fx.read_text(encoding="utf-8"))
        bodies, seen = bodies_of(data), {}
        dec, _ = judge(data, None, lambda *_: None, only=set(ans), jobs=a.jobs)
        for d in dec:
            k, w = d["part"], d["winner"]
            V = np.array([[q["x"], q["y"], q["z"]] for q in bodies[k]["vertices"]])
            mine = {p.tool for _, p in w.get("subparts") or []} or {w["tool"]}
            row = {"object": name, "part": k, "confidence": round(d["confidence"], 4), "action": d["action"],
                   "engine": sorted(mine), "person": sorted(ans[k]), "right": mine == ans[k]}
            sig = (len(V), tuple(np.round(np.sort(np.ptp(V, axis=0)), 3)), row["right"], tuple(row["person"]))
            if sig in seen:
                copies += 1
                continue
            seen[sig] = k
            rows.append(row)
    pairs = [(r["confidence"], r["right"]) for r in rows]
    if len(pairs) < 2:
        return print("no known answers yet: model an object by hand, or pick tools in the preview")
    cal, chk = calibrate.fit(pairs), calibrate.check(pairs)
    n, k = len(pairs), sum(r for _, r in pairs)
    top = [r for c, r in pairs if c >= BUILD]
    line = calibrate.safe_line(pairs, a.want)
    use = chk["curve"] < min(chk["confidence"], chk["average"])
    print(f"{n} different parts with a known answer ({copies} copies left out): {k} right, {k / n:.0%}")
    print("confidence      right   at least (95 % sure)")
    for s in cal["steps"]:
        print(f"{s['from']:.2f} - {s['to']:.2f}   {s['right']:>3}/{s['n']:<3}  {s['at_least']:.0%}")
    if top:
        print(f"built without asking (>= {BUILD}): {sum(top)} of {len(top)} right, at least {calibrate.lower(sum(top), len(top)):.0%}")
    print(f"line for {a.want:.0%} right: " + (f"{line:.2f}" if line else "cannot be proven with these answers"))
    print(f"error on answers left out: confidence as it is {chk['confidence']:.3f}, curve {chk['curve']:.3f}, average {chk['average']:.3f}"
          f" -> the curve is {'better' if use else 'NOT better, keep the confidence as it is'}")
    for r in sorted((r for r in rows if not r["right"]), key=lambda r: -r["confidence"]):
        print(f"  wrong: {r['object']} #{r['part']} {r['confidence']:.2f} {r['action']}: engine {'+'.join(r['engine'])}, person {'+'.join(r['person'])}")
    out = ROOT / "out" / "calibration.json"
    out.write_text(json.dumps({"answers": n, "right": k, "copies": copies, "safe_line": line, "want": a.want, "curve_is_better": use,
                               "check": chk, "steps": cal["steps"], "rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
