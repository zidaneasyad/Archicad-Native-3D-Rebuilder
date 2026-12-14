"""Dry run: classify every body of a fixture and print the rebuild plan + native coverage.

Usage:  python scripts/plan_rebuild.py fixtures/office_cabinet.json
Writes out/<fixture>.plan.json. Nothing is sent to Archicad.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n3dr.classify import classify, summary, to_json  # noqa: E402


def main() -> None:
    src = Path(sys.argv[1])
    data = json.loads(src.read_text(encoding="utf-8"))
    parts = classify(data)
    groups = data.get("groups") or [list(range(len(parts)))]
    for gi, g in enumerate(groups):
        print(f"--- object G{gi:02d} ({len(g)} parts)")
        for k in g:
            p = parts[k]
            d = " x ".join(f"{x*1000:.0f}" for x in p.dims)
            print(f"#{p.index:02d} {p.tool:7s} {d:>20s} mm  {p.reason}")
        print("   ", summary([parts[k] for k in g]))
    s = summary(parts)
    s["bodies_total"] = len(parts)
    s["library_objects"] = sum(p.tool == "OBJECT" for p in parts)
    print(json.dumps(s, indent=1))
    out = ROOT / "out" / f"{src.stem}.plan.json"
    out.write_text(json.dumps({"summary": s, "parts": to_json(parts)}, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
