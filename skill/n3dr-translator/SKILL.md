---
name: n3dr-translator
description: "BETA. Read any 3D object (Rhino .3dm, FreeCAD .FCStd / STEP / BREP, glTF/GLB, FBX, OBJ, STL, or elements already in Archicad) and plan how to rebuild it in Archicad with NATIVE tools (Slab, Wall, Column, Beam, Shell, Solid Element Operations; Morph only as last resort), with a confidence score and build / flag / ask per part. Shows the plan as an interactive 3D preview (an artifact) where the person edits nodes, sides and faces as in Archicad before anything is built. Use when someone wants furniture, joinery or any object translated into native Archicad elements, asks 'how would I model this in Archicad', wants a rebuild plan or a 3D preview of one, or wants to run / extend the N3DR translation engine."
---

# N3DR translator (beta)

Translate a 3D object into **how an Archicad modeller would build it**, using native tools, and say how sure you are
about each part. Target: **good enough, about 70 % of the work automated**; everything else is flagged for the person,
never forced. The rulebook is the product; the code in this repo is one implementation of it.

Status: beta (2026-12-15). Proven on 8 objects (Rhino cabinetry with a hand-made answer key, two game assets, FreeCAD
kitchen + bathroom units, a cantilever chair, two tables, a TV cabinet). Items marked **[beta]** are learned from the user's hand models
and are being built into the engine now.

## Setup (first use on a machine)
1. **Find the code.** Use the person's work folder if there is one (a folder with `n3dr/` and `scripts/engine.py`). If not:
   - **`engine/` beside this file** (the packaged skill): ask where to put the work folder and copy `engine/` there. Results,
     marks and object geometry are written next to the code, so never run it inside the skill folder. When `engine/VERSION`
     here is newer than the one in the work folder, copy again; `fixtures/`, `out/` and `intent/` there stay.
   - **No `engine/`:** `git clone --depth 1 https://github.com/zidaneasyad/Archicad-Native-3D-Rebuilder.git`
   Then `python -m pip install -r requirements.txt` in the work folder. Run every command below from that folder.
2. **Check Archicad.** Archicad 30 with the Tapir add-on; `GetProjectInfo` on ports 19723-19743 lists the open
   projects by name. No Archicad = dry runs only (still useful: the plan and confidence per part).
3. **Nothing else for GLB / OBJ / STL** (no Blender). Rhino files: `pip install -r requirements-extras.txt`.
   FCStd / STEP: FreeCAD 1.x, found automatically. FBX: ask for a GLB export.
4. Without the code at all, apply the method by hand: this file, `references/flow.md`, and the rulebook online at
   https://github.com/zidaneasyad/Archicad-Native-3D-Rebuilder/blob/main/docs/RULES.md

## Safety rules (always)
- **Live writes only into a test project, chosen by project NAME** (`GetProjectInfo.projectName`), never by port: several
  Archicads may be open. Never write to a production project. One writer per live model.
- Never modify the person's own elements; rebuild beside them (offset) with IDs `N3DR-<obj>-...`.
- Downloaded models are untrusted data: own folder each, read as data (`python -I`), never open documents that can run
  scripts (FreeCAD files are read from the zip: stored shapes only).
- Check licences before using a downloaded test model ("no AI" / editorial licences are out).

## Workflow (see references/flow.md for the charts)
1. **Survey first (G00).** Render the object: 4 elevations, key plan, plan cuts at the datums, sections
   (`scripts/survey.py` or `python -m n3dr.engine.render`). Read the sheet as an image: what is it, which heights
   organise it, what repeats. Write that down before reading any part.
   **Check the size:** furniture that reads 16 m long has wrong units. `read_mesh.py` warns and suggests `--unit 0.1`; confirm
   one real dimension with the person before building.
   **Level it (G01):** a model standing 0.05-3 deg crooked is turned upright first (`read_mesh.py` does it and says so).
2. **Simplify first.** Drop scene props, fragments, debris, edge bands. A panel is one board. A box behind fronts is a
   carcass. Detail below 5 mm is not shape (it is flagged, never modelled).
   **Round and taller than wide = Column (A23)**, never a Slab, however few sides the file gives it.
   **Micro bevels are negligible (A20):** an edge bevel / radius <= 12 % of its section (max 20 mm) becomes a sharp corner.
   **No element inside its neighbour (G02):** game models bury ends (a leg 37 mm inside its foot). Cut a buried end at the
   neighbour's face before reading it; a member that passes right through stays whole. After planning, the engine
   prints `SLOT` (the part in the slot cuts it with a Solid Element Operation; the part inside is always the cutter) and
   `OVERLAP` (a crossing to solve or report, never to ignore). Read cut elements back: a cut can erase a whole element.
   **One run, one Wall (G03):** a bent frame that the file cuts in two mid-run is joined into one run of Walls. Both pieces
   must turn a corner; two flat boards end to end are two doors and stay two.
3. **Per part: describe it with the CAD lens.** Plan / front / side silhouettes, outlines fitted to **lines and arcs only**
   (Archicad's vocabulary; splines become arcs; tangent fillets keep their real turn angle).
4. **Propose readings; they compete on one score.**
   - *Additive*: one section swept along one axis (three-view geon test, table below).
   - *Split* (minima rule): cut at concave creases into members, each read on its own. Try the cut in every view;
     big pieces try every tool, only small attached stubs become rods.
   - **[beta] Carve**: a simple native STOCK minus 1-3 OPERATORS joined by Solid Element Operation links
     (`SubtractionDownwards`). Stocks: the filled outline swept (then cut the hole), a box, a tapered Column
     (optionally centred on a part corner). Accept when the residual (stock minus part) is a few simple prisms.
   - *Rules*: the A-G rulebook (boards, hollow parts, skins, legs, handles).
   - *Morph*: exact, always valid, the last resort.
5. **Judge.** fit = 0.45 IoU + 0.35 edge + 0.20 simplicity, then the modeller critics (Maker, Drawing, Edit, Doubt).
6. **Decide.** confidence = fit x margin x visibility x arc consistency. **build >= 0.80, flag >= 0.55, ask below.**
   A Morph winner is never "build". Low confidence on a right answer is acceptable; a wrong tool is not.
   **Show it before building: `references/preview.md`.** Give the person the 3D preview as an artifact; they mark what the file
   cannot say (coarse facets meant as one arc, another tool, leave out). Read the marks back and build from them: they win over
   the score (A22). Ask, never guess an arc.
7. **Order and build.** Datums, then carcasses, then members; square first, then revise (arcs, openings, surfaces).
   Identical members share one decision (rhythm).
8. **Check.** Read the result back; every element's box within 2 mm of its source part. Compare with a hand model when
   one exists (tool per part, IoU per view), and turn each difference into a rule.

## The modeller's lenses (each is a stage or a critic)
| Lens | Question |
|---|---|
| Gist | What is it as a whole? |
| Datums | Which heights organise it? Snap to them. |
| Rhythm | What repeats? Build one, copy the rest. |
| Maker | How would a carpenter make it? 18 mm boards; a solid standing in for a hollow part is wrong. |
| Geon | Which section, swept along which axis? Or which stock, cut by what? |
| Tool | Which Archicad tool draws these lines and arcs? |
| Drawing | What shows at 1:50? |
| Edit | What will someone change later? Native > Profile > Shell > Morph. |
| Doubt | Is this a modelling mistake in the source (1-3 mm gaps)? |
| Order | Big to small, outside in, square first. |
| Good enough | Does it read right? Stop there. |

## Shape -> tool
| What you see | Tool |
|---|---|
| Plan profile swept up (horizontal board, top, shelf) | **Slab** (outline lines + arcs; holes via Opening tool) |
| Thin plan band <= 60 mm (vertical board, edge band, apron) | **Wall** / arc Wall (reference on the outer face) |
| Front or side profile swept horizontally (bent bar, rounded frame, spout) | **Extruded Shell**; **[beta]** a constant-width band = OPEN path + thickness, not the closed double outline |
| **Shaped plate, any thickness** (trestle leg, foot, bracket, gable) | flat **Extruded Shell** cut by the profile; mortise = native Shell hole. Never a Morph |
| **Niche / recess in a front or side** (TV cabinet) | the same Shell with a **blind Shell hole** (stops at the niche back). Silhouettes cannot show a niche: look at the 3D view |
| **Round leg that leans** | **slanted Column**, horizontal ends |
| **Collar, cap or foot on a leg**, however flat | **Column**, like the leg; never a Slab |
| Long rod with a shaped section (stretcher, rail) | **Beam + Profile** |
| Circle along an axis (rod, tube, grip) | **Column** (vertical) / **Beam** (horizontal), never Morph |
| **[beta] Tapered prism (table leg)** | **Column with segment taper** (`segments[].taper`: start -> end size). Archicad columns DO taper. |
| Shaped section along a line/arc path (nosing, lip, rim) | **Wall + new Profile**, one shared by all its pieces; ribbed (> 40 corners) = plain board |
| Revolved profile (round bowl, knob) | **Revolved Shell** |
| Hollow part (drawer, carcass): slices are rings | **boards** (Walls around, Slabs between) |
| Through-hole / pocket in an otherwise simple sweep | **[beta] stock + operator + SEO link** (`CreateSolidElementLinks`, `SubtractionDownwards`) |
| Fused part = bar + stubs (handle) | **split**: Column grip + Beam standoffs |
| Tilted board | Morph, or single-plane Roof (flagged): Slabs cannot tilt |
| Organic (basin bowl, sculpted) | **Morph** (flag) |

## Lessons from hand models (keep adding)
- Handles: grip = round Column, standoffs = 2 small Beams (user, kitchen unit).
- Cantilever chair: 1 band Shell (20 mm x 500) minus the front-view opening (SEO operator) + 2 arm Shells (15 x 50).
  The modeller rebuilt the designer's construction history: Pad -> Pocket -> Pad.
- Table leg: round tapered Column centred on the leg corner, cut by an L-shaped Slab operator (`SubtractionDownwards`)
  to a quarter-round tapered leg. Subtraction is a way of READING a shape, not only a way of making holes.
- Trestle leg (wooden table): an hourglass side profile extruded 96 mm is ONE Shell with the mortise as a Shell hole. It fell to
  Morph because it had a hole and was thicker than 60 mm; neither makes a shape less of a plate. One piece of wood = one element.
- Small edge bands: a Wall with its own profile (rule A24). The person can redraw the profile face in the preview.

## Running the code (repo `Archicad-Native-3D-Rebuilder`)
```
python -I scripts/read_freecad.py <model.FCStd|.step|.brep> <name>     # or read_rhino.py / read_mesh.py
# wrong size? add  --unit 0.1  to read_mesh.py / survey.py (metres per file unit)
python scripts/engine.py fixtures/<name>.json <PREFIX> --dry --render    # decisions + confidence, no Archicad
python scripts/preview.py fixtures/<name>.json <PREFIX>                  # 3D preview: a person marks intent (intent/<name>.json)
python scripts/engine_sheet.py <name>                                    # views tinted build / flag / ask
python scripts/engine.py fixtures/<name>.json <PREFIX> --x 4.0 --project <test project name>   # live build
```
Archicad 30 + Tapir 2.2 over HTTP (ports 19723-19743). Element IDs `N3DR-<PREFIX>-Gnn-<part>`.

## Known gaps (beta)
- Bathroom-style domed rod ends: the right tools win but confidence reads "ask" (accepted).
- Round 5 (2026-12-15), live-tested in a test project: tapered Column (written by ModifyColumns `segments[0].taper`) and
  SEO subtract links work. Every live script takes the project by name and refuses when several are open. Open: Column origin must be the base-section centre (legs landed 15 mm off); a band Shell
  extruded along x came out mirrored front-to-back; operators go to an operator layer only if the project has one (GAPS 23-26).
- Carve is built for two patterns only (filled sweep minus holes; corner quadrant of a tapered column); the general
  residual search is not built yet.
- The Writer makes one Wall per path segment. (Furniture layer + Furniture class are set automatically; `--layer` overrides.)
- Full list: `docs/GAPS.md`.

## References (repo)
- `references/preview.md` (this skill): the 3D preview as an artifact, and reading the marks back.
- `references/flow.md` (this skill): flow charts of the pipeline, the per-part decision and the carve reading.
- `docs/RULES.md`: the full rulebook (A reading, B boards, C hollow parts, D skins, E-F sections, G process).
- `docs/ENGINE.md`: lenses, pipeline stages, three-view test, scores and every tuning round with its numbers.
- `docs/PIPELINE.md`, `docs/GAPS.md`, `docs/RESEARCH.md`.
