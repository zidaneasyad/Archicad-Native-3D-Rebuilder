"""Scoreboard: every fixture dry-run with two versions of the code, part by part. No Archicad.

Usage:  python scripts/scoreboard.py --base <git ref> [--only name,name] [--skip name,name] [--jobs 8]
--base   the version to compare the working tree with.
Both versions run from copies in a temporary folder (so out/<name>.engine* stays as it is), read every part again, ignore
intent files, and are measured by the SAME coverage check (n3dr/engine/coverage.py of the working tree).
A part is always a SOURCE part, never an element. Fixtures that are Archicad dumps know each element's true type: there the
parts rebuilt with that tool alone are counted too.
Writes out/scoreboard.md and out/scoreboard.json (again after every object).
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ("SLAB", "WALL", "SHELL", "COLUMN", "BEAM")
TYPED = {"Slab": "SLAB", "Wall": "WALL", "Shell": "SHELL", "Column": "COLUMN", "Beam": "BEAM", "Morph": "MORPH"}
COLUMNS = ("parts", "judged", "native", "morph", "merged", "dropped", "missing", "build", "flag", "ask", "median_mm",
           "worst_mm", "right", "seconds")


# ------------------------------------------------------------------ one object, one version (its own process)
def worker(root: str, fixture: str, dst: str, jobs: int):
    sys.path.insert(0, root)
    from n3dr.engine import run
    assert Path(run.__file__).resolve().is_relative_to(Path(root).resolve()), run.__file__
    t0 = time.time()
    r = run.read(fixture, log=lambda *a: None, jobs=jobs, fresh=True)
    pl = run.plan(r, "SB", intent=None, log=lambda *a: None)
    secs = time.time() - t0
    cover = pl.get("coverage")
    if cover is None:                                       # an older version: the new check on its plan
        spec = importlib.util.spec_from_file_location("n3dr.engine.coverage", ROOT / "n3dr" / "engine" / "coverage.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        solids = run.planned_solids(pl["writer"], lambda *a: None)
        cover = mod.check(r["data"], pl["decisions"], pl["report"], pl["writer"], pl["items"], solids, pl["joined"],
                          log=lambda *a: None)
    else:
        secs -= cover["seconds"]                            # (compare the engine's time without the check)
    dec = {d["part"]: d for d in pl["decisions"]}
    true = [(b.get("source") or {}).get("type") for b in r["data"].get("parts") or run.bodies_of(r["data"])]
    rows = {}
    for k, c in cover["by_part"].items():
        d = dec.get(k, {})
        rows[k] = {**c, "tools": c.get("tools", {}), "confidence": d.get("confidence"), "action": d.get("action"),
                   "judged": d.get("action") is not None and not any("not judged" in w for w in d.get("why", [])),
                   "true": TYPED.get(true[k]) if k < len(true) else None}
    Path(dst).write_text(json.dumps({"seconds": round(secs, 1), "coverage_seconds": cover["seconds"], "rows": rows,
                                     "unmeasured": cover["unmeasured"]}), encoding="utf-8")


# ------------------------------------------------------------------ numbers
def totals(res: dict) -> dict:
    rows = list(res["rows"].values())
    native = [r for r in rows if r["tools"] and "MORPH" not in r["tools"]]
    off = [r["p95_mm"] for r in native if r["p95_mm"] is not None]
    typed = [r for r in rows if r["true"]]
    count = lambda f: sum(map(f, rows))
    return {"parts": len(rows), "judged": count(lambda r: r["judged"]), "native": len(native),
            "morph": count(lambda r: "MORPH" in r["tools"]), "merged": count(lambda r: r["status"] == "merged"),
            "dropped": count(lambda r: r["status"] == "dropped"), "missing": count(lambda r: bool(r.get("missing"))),
            **{a: count(lambda r, a=a: r["action"] == a) for a in ("build", "flag", "ask")},
            "median_mm": round(median(off), 2) if off else None, "worst_mm": max(off) if off else None,
            "right": f"{sum(set(r['tools']) == {r['true']} for r in typed)}/{len(typed)}" if typed else None,
            "seconds": res["seconds"]}


def tool_of(r: dict) -> str:
    if not r["tools"]:
        return r["status"]
    return "+".join(t if n == 1 else f"{t}x{n}" for t, n in sorted(r["tools"].items()))


def changes(old: dict, new: dict) -> list[dict]:
    """Parts whose tool, or number of elements, is not the same any more."""
    out = []
    for k, a in old["rows"].items():
        b = new["rows"].get(k)
        if b and (a["tools"] != b["tools"] or (not a["tools"] and a["status"] != b["status"])):
            out.append({"part": int(k), "old": tool_of(a), "new": tool_of(b), "old_conf": a["confidence"],
                        "new_conf": b["confidence"], "old_mm": a["p95_mm"], "new_mm": b["p95_mm"], "true": b["true"],
                        "size_mm": b["size_mm"]})
    return out


# ------------------------------------------------------------------ report
def write(out: Path, res: dict):
    show = lambda v: "-" if v is None else str(v)
    md = [f"# Scoreboard: {res['base']} (base) -> working tree (new)", "",
          "Source parts, not elements. native = no Morph element. mm = 95 % of a part's surface is this close to the plan "
          "(median and worst over the native parts).", "",
          "| object | version | " + " | ".join(COLUMNS) + " |", "|---" * (len(COLUMNS) + 2) + "|"]
    for name, o in res["objects"].items():
        for v in ("base", "new"):
            r = o.get(v)
            if r is None:
                continue
            if "crashed" in r:
                md.append(f"| {name} | {v} | {v} crashed: {r['crashed']} |" + " |" * (len(COLUMNS) - 1))
            else:
                t = totals(r)
                md.append(f"| {name} | {v} | " + " | ".join(show(t[c]) for c in COLUMNS) + " |")
    for name, o in res["objects"].items():
        lines = []
        for v in ("base", "new"):
            r = o.get(v)
            if not r or "crashed" in r:
                continue
            lost = [(k, x) for k, x in r["rows"].items() if x.get("missing")]
            if lost:
                lines += ["", f"Really missing ({v}):", ""]
                lines += [f"- #{k}: {x['size_mm']} mm, {show(x['p95_mm'])} mm from the plan, {x.get('why')}" for k, x in lost]
        if o.get("changed"):
            lines += ["", "Tool or element count changed:", "", "| part | size mm | true | old | new | conf old | conf new | mm old | mm new |",
                      "|---" * 9 + "|"]
            lines += ["| " + " | ".join(show(c[x]) for x in ("part", "size_mm", "true", "old", "new", "old_conf", "new_conf",
                                                             "old_mm", "new_mm")) + " |" for c in o["changed"]]
        if lines:
            md += ["", f"## {name}", *lines]
    out.mkdir(exist_ok=True)
    (out / "scoreboard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "scoreboard.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--only", help="fixture names, comma separated")
    ap.add_argument("--skip", help="fixture names to leave out, comma separated")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    names = lambda s: {x.strip() for x in (s or "").split(",") if x.strip()}
    fixtures = sorted((p for p in (ROOT / "fixtures").glob("*.json")
                       if (not a.only or p.stem in names(a.only)) and p.stem not in names(a.skip)), key=lambda p: p.stat().st_size)
    if not fixtures:
        raise SystemExit("no fixtures")
    res = {"base": a.base, "jobs": a.jobs, "objects": {}}
    with tempfile.TemporaryDirectory(prefix="n3dr_sb_", ignore_cleanup_errors=True) as tmp:
        roots = {"base": Path(tmp) / "base", "new": Path(tmp) / "new"}
        tar = subprocess.run(["git", "archive", "--format=tar", a.base, "n3dr"], cwd=ROOT, capture_output=True, check=True)
        with tarfile.open(fileobj=io.BytesIO(tar.stdout)) as t:
            t.extractall(roots["base"], filter="data")
        shutil.copytree(ROOT / "n3dr", roots["new"] / "n3dr", ignore=shutil.ignore_patterns("__pycache__"))
        for f in fixtures:
            o = res["objects"][f.stem] = {}
            for v, root in roots.items():
                dst = Path(tmp) / f"{f.stem}.{v}.json"
                p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(root), str(f), str(dst),
                                    str(a.jobs)], capture_output=True, text=True, errors="replace")
                if p.returncode or not dst.exists():
                    tail = [x for x in p.stderr.strip().splitlines() if x.strip()][-1:] or [f"exit {p.returncode}"]
                    o[v] = {"crashed": tail[0][:200].replace("|", "/")}
                    print(f"{f.stem} {v}: CRASHED {o[v]['crashed']}", flush=True)
                    (ROOT / "out" / f"_scoreboard.{f.stem}.{v}.err").write_text(p.stderr, encoding="utf-8")
                else:
                    o[v] = json.loads(dst.read_text(encoding="utf-8"))
                    print(f"{f.stem} {v}: {totals(o[v])}", flush=True)
                if len(o) == 2 and not any("crashed" in o[x] for x in o):
                    o["changed"] = changes(o["base"], o["new"])
                write(ROOT / "out", res)
    print("->", ROOT / "out" / "scoreboard.md")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    else:
        main()
