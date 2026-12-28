"""Dump the 3D bodies of the selected Archicad elements to fixtures/<name>.json.

Usage:  python scripts/dump_geometry.py <name>            (select the object in Archicad first)
        python scripts/dump_geometry.py <name> <guid> ...  (or name the elements)
        --project <project name>: which open Archicad (needed when several are open)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n3dr.tapir import Tapir  # noqa: E402


def main() -> None:
    project = None
    if "--project" in sys.argv:
        i = sys.argv.index("--project")
        project = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    name = sys.argv[1] if len(sys.argv) > 1 else "selection"
    ac = Tapir.for_project(project) if project else Tapir()
    if len(sys.argv) > 2:                     # explicit GUIDs instead of the selection
        ids = [{"elementId": {"guid": g}} for g in sys.argv[2:]]
    else:
        sel = ac.selected()
        if not sel:
            sys.exit("Nothing selected in Archicad.")
        ids = [{"elementId": e["elementId"]} for e in sel]
    details = ac.details(ids)
    data = {"source": "archicad", "port": ac.port, "elements": ids, "details": details,
            "geometries3D": ac.geometry(ids), "profiles": ac.profiles_of(details)}
    out = ROOT / "fixtures" / f"{name}.json"
    out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    n = sum(len(g.get("bodies", [])) for g in data["geometries3D"])
    print(f"{len(ids)} element(s), {n} bodies -> {out}")


if __name__ == "__main__":
    main()
