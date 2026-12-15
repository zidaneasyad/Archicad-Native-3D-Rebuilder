# Archicad Native 3D Rebuilder (N3DR)

Rebuild a 3D object (cabinet, counter, reception desk, built-in joinery…) **inside Archicad with native
tools** (Slab, Wall, Column, Beam, Shell, Morph) so it is editable and documents properly in plan,
section and elevation.

**Main input:** 3D models from Rhino (`.3dm`, read directly with rhino3dm) and other 3D formats, imported
directly (not via an Object Creator `.gsm`, see `docs/PIPELINE.md`). Objects already in Archicad work too.

**Target:** automate ~70 % of the rebuild work. The rest is finished by hand. Done = "a draughtsman
only fixes, never redraws".

## The deliverable is the rulebook
`docs/RULES.md` says how geometry translates into Archicad tools (A: what a part is, B: wall/slab conventions,
C: assemblies, D: skin carcasses with 18 mm boards, G: process). Rebuilt objects are proofs of the rules.

## Status (2026-12-14)
| Object | Result | Proof |
|---|---|---|
| Old kitchen cabinets (GLB, skin model) | carcass boards 18 mm, worktop, fronts | 26/26, `docs/PROOF_old_kitchen_cabinets.md` |
| Cabinet (GLB, 1.1 M triangles, sculpted) | silhouette reading (G0), arc walls, finger pulls as Wall Openings | 28/28, `docs/PROOF_cabinet.md` |
| Modern kitchen (FBX, 831 k faces, 722 parts) | simplify rules A15-A19: 95 native elements, 0 Morph | 95/95 checks, `out/modern_kitchen.proof.json` |
| Office Cabinet (AC30 library) | first dry run | 72.7 % native |
| MSQM, **translation engine** (2026-12-15, round 2) | look -> CAD lens + fillet snap -> judge with lens critics -> confidence; live in test.pln: 142 elements, 0 failed, 55/55 revisions, every arc read back at 90.0 deg | tool match vs hand model 0.820 (v4 0.781), 30/44 exact; corner arcs closing 47/47 (was 69 %); `docs/ENGINE.md`, `out/msqm_park_royal.engine.png` |
| Tall kitchen unit (FreeCAD library, CC-BY, `.FCStd`; first unseen constructed object, 2026-12-15) | engine, no rule changes: 12 carcass boards native (Walls + Slabs, plinth Slab flagged), 4 one-piece U-handles Morph at ask | live in test.pln: 16 elements, 0 failed, every element within 1.0 mm of its source solid; 35 s; input route `scripts/read_freecad.py` |

**AI skill (beta):** `skill/n3dr-translator/` packages the rulebook, the modeller lenses, the readings (additive, split, carve with Solid Element Operations) and flow charts as an agent skill. Copy the folder into `~/.claude/skills/` to use it.

**Survey before analysis (G00):** `scripts/survey.py` draws elevations, plan cuts at the datums and sections
(Blender viewport screenshots, ~30 s) and the sheet is read first, like a measured survey. On the modern kitchen it
found doors vs drawers, the appliance gap and the wall sides in 27 s; the part-by-part pass took 630 s and never did.
See `docs/SURVEY_modern_kitchen.md` and `out/modern_kitchen.survey.png`.

## Quick start
```powershell
# 0. translation engine (docs/ENGINE.md): dry plan + confidence sheet, then live into a named project
python scripts/engine.py fixtures/my_object.json MYOBJ --dry
python scripts/engine_sheet.py my_object                           # -> out/my_object.engine.png
python scripts/engine.py fixtures/my_object.json MYOBJ --project test --x 2
# 1. survey first (G00)
python scripts/survey.py "C:\path\model.glb" my_object          # -> out/my_object.survey.png / .pdf
# 2. mesh route (GLB / OBJ; FBX via headless Blender -> GLB)
python -I scripts/read_mesh.py "C:\path\model.glb" my_object
python scripts/rebuild.py fixtures/my_object.json MYOBJ --x 11
python scripts/prove.py fixtures/my_object.json                    # live acceptance checks
# FreeCAD / STEP / BREP route (exact B-rep; FCStd read as data, document never opened)
python -I scripts/read_freecad.py "C:\path\model.FCStd" my_object
# Rhino route
python scripts/read_rhino.py "C:\path\model.3dm" my_object
python scripts/rebuild.py fixtures/my_object.json MYOBJ --dry     # payloads only, nothing sent
python scripts/rebuild.py fixtures/my_object.json MYOBJ           # writes into the open Archicad (x = 2 m)
# Archicad route (object already in the project)
python scripts/dump_geometry.py my_object        # select the object in Archicad first
python scripts/plan_rebuild.py fixtures/my_object.json
```
Needs Archicad 30 with Tapir, Python 3.12+, numpy, shapely, scipy, contourpy, Pillow, matplotlib; Blender 5.x for the survey and FBX. Rhino input (M2) adds `rhino3dm`; other formats (M3) add trimesh.

## Layout
| Path | What |
|---|---|
| `n3dr/` | Tapir client, classifier, silhouette (dense.py), carcass rules, board decomposition, writer |
| `scripts/` | command-line entry points |
| `fixtures/` | dumped test geometry (JSON, not in git: see `fixtures/README.md`) |
| `out/` | generated plans / reports |
| `docs/RULES.md` | **the rulebook** |
| `docs/RESEARCH.md` | what the 3 bridges can do, skills search, prior art |
| `docs/PIPELINE.md` | architecture, tool-mapping rules, milestones |
| `docs/GAPS.md` | semantic gaps found while building |
