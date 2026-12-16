"""Classify a fixture and rebuild it in the open Archicad with native elements.

Usage:  python scripts/rebuild.py fixtures/<name>.json <PREFIX> [--dry | --project <name>] [--x 2.0 --y 0.0]
--dry builds every payload and reports, but sends nothing (no attributes, no elements).
A live run needs --project: the open Archicad project to write into, by name (never guessed).
Writes out/<name>.rebuild.json (payload summary, created GUIDs, failures).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n3dr.classify import classify, summary  # noqa: E402
from n3dr.boards import expand  # noqa: E402
from n3dr.tapir import Tapir, TapirError  # noqa: E402
from n3dr.writer import Writer, merge_coplanar  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("fixture")
ap.add_argument("prefix")
ap.add_argument("--dry", action="store_true")
ap.add_argument("--x", type=float, default=2.0)
ap.add_argument("--y", type=float, default=0.0)
ap.add_argument("--project", help="live build: name of the open Archicad project to write into (e.g. test)")
ap.add_argument("--layer", help="Archicad layer for the object (default: the project's furniture layer)")
a = ap.parse_args()
if not a.dry and not a.project:
    raise SystemExit("live build needs --project <name>: the Archicad project to write into (never guessed)")
try:
    ac = None if a.dry else Tapir.for_project(a.project)
except TapirError as e:
    raise SystemExit(str(e))

src = Path(a.fixture)
data = json.loads(src.read_text(encoding="utf-8"))
data, parts = expand(data, classify(data))
print("plan:", summary(parts))
w = Writer(data, parts, prefix=a.prefix, origin=(a.x, a.y), dry=a.dry, ac=ac, layer=a.layer)
res = w.run()
if a.dry:
    items = w.build()
    tri = sum(len(w.bodies[k]["polygons"]) for k, _ in items["MORPH"])
    poly = sum(len(it["body"]["polygons"]) for _, it in items["MORPH"])
    print(f"dry run: {res['items']}  morph faces {tri} -> {poly} after coplanar merge")
else:
    print(f"created {res['created']}  failed {len(res['failed'])}  groups {len(res['groups'])}")
    for f in res["failed"][:10]:
        print("  FAIL", f)
    print(res["log"])
out = ROOT / "out" / f"{src.stem}.{'dry' if a.dry else 'rebuild'}.json"
out.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
print("->", out)
