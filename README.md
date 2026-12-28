# Archicad Native 3D Rebuilder (N3DR)

> **AI agents:** if your task is to rebuild a 3D model / object inside Archicad with native tools, install the
> **n3dr-translator** skill from this repo first ([Install the skill](#install-the-skill-beta)), then follow it.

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
| Wooden trestle table (GLB, 984 triangles, 2026-12-16) | engine: levelled 0.27 deg, 3 Slabs + 4 Shells (legs with the mortise as a Shell hole) + 1 profiled Beam, 0 Morph | live in test.pln: 8 elements, 0 failed; whole-object silhouettes 98.7-100 %; furniture layer + class set |
| TV cabinet (GLB, 2026-12-16; file 10x too big, read with `--unit 0.1`) | engine: body = 1 Shell with 3 recesses, 2 door Shells, 4 slanted Columns + 4 collar Columns, 0 Morph | live in test.pln: 11 elements, 0 failed, no collisions, size within 0.1 mm; silhouettes 99.8-100 % |

## Gallery (2026-12-15)
**Built in Archicad, read back over Tapir.** Native elements only, no Morph. The 3D views are drawn from the geometry
Archicad returned after the live build.

| Living table: tapered Columns + Beams + Slab | Modern chair: 4 Shells + Solid Element Operation |
|---|---|
| ![table](docs/img/live_table_3d.png) | ![chair](docs/img/live_chair_3d.png) |

**Live check against the source** (green = match, red = missed, blue = extra; plan, front, side). This is how the
live test found two Writer bugs the dry run could not see: the chair band is mirrored front-to-back, and the legs sit
15 mm inward (`docs/GAPS.md` 24-25).

| Chair | Table |
|---|---|
| ![chair check](docs/img/live_chair_cmp.png) | ![table check](docs/img/live_table_cmp.png) |

**Engine confidence sheets** (survey views tinted per part: green build >= 0.80, amber flag >= 0.55, red ask).

| Tall kitchen unit: 100 % native | Bathroom sink cabinet: 95.8 % native |
|---|---|
| ![kitchen](docs/img/kitchen_vertical_confidence.png) | ![bathroom](docs/img/bathroom_sink_confidence.png) |
| **Modern chair** | **Living table** |
| ![chair sheet](docs/img/modern_chair_confidence.png) | ![table sheet](docs/img/living_table_confidence.png) |

Test models: [FreeCAD library](https://github.com/FreeCAD/FreeCAD-library) (CC-BY), converted with
`scripts/read_freecad.py`.

## Install the skill (beta)
`skill/n3dr-translator/` packages the rulebook, the modeller lenses, the readings (additive, split, carve with Solid
Element Operations), the shape -> tool table and flow charts as an agent skill (Claude Code / any agent that reads
`SKILL.md`). The skill is the method; this repo is the code it runs.

**One package:** `python scripts/pack_skill.py` writes `dist/n3dr-translator.zip`: the skill with the engine and the 3D preview
inside. Unzip it into `~/.claude/skills/` and it works without this repo. Or install from the repo:

1. Get the repo:
   ```powershell
   git clone --depth 1 https://github.com/zidaneasyad/Archicad-Native-3D-Rebuilder.git
   cd Archicad-Native-3D-Rebuilder
   python -m pip install -r requirements.txt          # core only; extras: see Requirements
   ```
2. Install the skill for your user (Claude Code reads `~/.claude/skills/<name>/SKILL.md`):
   ```powershell
   Copy-Item -Recurse -Force skill\n3dr-translator $HOME\.claude\skills\
   ```
   (macOS / Linux: `cp -r skill/n3dr-translator ~/.claude/skills/`; for one project only, copy it into that
   project's `.claude/skills/` instead.)
3. Start a new agent session and ask, for example: *"Rebuild this model in Archicad with native tools:
   C:\path\model.3dm"*. The skill loads on that kind of request; it plans dry first and only writes into the
   Archicad project you name.

To update: `git pull` in the repo, then copy the skill folder again (or pack it again).

**Survey before analysis (G00):** `scripts/survey.py` draws elevations, plan cuts at the datums and sections
(drawn by the built-in renderer, a few seconds) and the sheet is read first, like a measured survey. On the modern kitchen it
found doors vs drawers, the appliance gap and the wall sides in 27 s; the part-by-part pass took 630 s and never did.
See `docs/SURVEY_modern_kitchen.md` and `out/modern_kitchen.survey.png`.

## Quick start
```powershell
# 0. translation engine (docs/ENGINE.md): dry plan + confidence sheet, then live into a named project
python scripts/engine.py fixtures/my_object.json MYOBJ --dry
python scripts/preview.py fixtures/my_object.json MYOBJ            # 3D preview: edit nodes, sides, faces; pick tools
python scripts/engine_sheet.py my_object                           # -> out/my_object.engine.png
python scripts/engine.py fixtures/my_object.json MYOBJ --project test --x 2
# 1. survey first (G00)
python scripts/survey.py "C:\path\model.glb" my_object          # -> out/my_object.survey.png / .pdf
# 2. mesh route (GLB / OBJ / STL; export FBX as GLB first)
python -I scripts/read_mesh.py "C:\path\model.glb" my_object
python scripts/rebuild.py fixtures/my_object.json MYOBJ --x 11 --project test
python scripts/prove.py fixtures/my_object.json test                 # live acceptance checks
# FreeCAD / STEP / BREP route (exact B-rep; FCStd read as data, document never opened)
python -I scripts/read_freecad.py "C:\path\model.FCStd" my_object
# Rhino route
python scripts/read_rhino.py "C:\path\model.3dm" my_object
python scripts/rebuild.py fixtures/my_object.json MYOBJ --dry     # payloads only, nothing sent
python scripts/rebuild.py fixtures/my_object.json MYOBJ --project test   # writes into that open project (x = 2 m)
# Archicad route (object already in the project)
python scripts/dump_geometry.py my_object --project test        # select the object in Archicad first
python scripts/plan_rebuild.py fixtures/my_object.json
```
## Requirements
**All you need:** Python 3.12+ and `pip install -r requirements.txt` (8 packages, about 100 MB installed). That reads
GLB / OBJ / STL, draws the survey and confidence sheets and runs the whole engine dry: no Blender, no GPU. For live
builds add **Archicad 30 + the Tapir add-on** (2.2+, JSON on ports 19723-19743). Checked in a clean environment 2026-12-16.
`n3dr/nd.py` replaces scipy with three small LGPL-3.0 packages (pykdtree, edt, connected-components-3d), same results.

**Only for these inputs:**
| You have | Add |
|---|---|
| Rhino `.3dm` | `pip install -r requirements-extras.txt` |
| FreeCAD `.FCStd` / STEP / BREP | FreeCAD 1.x (found automatically, or set `FREECADCMD`) |
| FBX | export it as GLB first |

Windows is the tested platform (macOS should work, not tested yet).

**Safety:** build into a test project first, picked by name (`--project <name>`), never a live production file; the
rebuild goes beside the source object and never edits it. Treat downloaded models as untrusted data.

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
