# Archicad Native 3D Rebuilder (N3DR)

Rebuild a 3D object (cabinet, counter, reception desk, built-in joinery…) **inside Archicad with native
tools** (Slab, Wall, Column, Beam, Shell, Morph) so it is editable and documents properly in plan,
section and elevation.

**Main input:** 3D models from Rhino (`.3dm`, read directly with rhino3dm) and other 3D formats, imported
directly (not via an Object Creator `.gsm`, see `docs/PIPELINE.md`). Objects already in Archicad work too.

**Target:** automate ~70 % of the rebuild work. The rest is finished by hand. Done = "a draughtsman
only fixes, never redraws".

## Status (2026-12-14): M0 environment + dry run
- `n3dr/tapir.py`: stdlib Tapir HTTP client (finds the port itself).
- `scripts/dump_geometry.py`: selected elements -> `fixtures/<name>.json` (3D bodies + details).
- `n3dr/classify.py` + `scripts/plan_rebuild.py`: body -> tool rule table, dry run, coverage report.
- First result: AC30 library **Office Cabinet**, 22 bodies -> 7 SLAB + 9 WALL + 6 MORPH (handles)
  = **72.7 % native by count, 100 % by volume**. Nothing has been written back to Archicad yet.

- **2026-12-14 first live rebuild from Rhino**: P25003 MSQM joinery `.3dm` -> 82 native elements in Archicad
  (21 Slab, 9 Wall, 10 Column, 42 Morph), 0 failures, 48.8 % native by count. See `docs/PIPELINE.md`.

## Quick start
```powershell
# Rhino route (main)
python scripts/read_rhino.py "C:\path\model.3dm" my_object
python scripts/rebuild.py fixtures/my_object.json MYOBJ --dry     # payloads only, nothing sent
python scripts/rebuild.py fixtures/my_object.json MYOBJ           # writes into the open Archicad (x = 2 m)
# Archicad route (object already in the project)
python scripts/dump_geometry.py my_object        # select the object in Archicad first
python scripts/plan_rebuild.py fixtures/my_object.json
```
Needs Archicad 30 with Tapir, Python 3.12+, numpy. Rhino input (M2) adds `rhino3dm`; other formats (M3) add trimesh.

## Layout
| Path | What |
|---|---|
| `n3dr/` | library code (client, classifier; writer comes in M1) |
| `scripts/` | command-line entry points |
| `fixtures/` | dumped test geometry (JSON) |
| `out/` | generated plans / reports |
| `docs/RESEARCH.md` | what the 3 bridges can do, skills search, prior art |
| `docs/PIPELINE.md` | architecture, tool-mapping rules, milestones |
| `docs/GAPS.md` | semantic gaps found while building |
