# Pipeline and milestones

**Main goal:** a 3D model from Rhino or another 3D format -> native Archicad elements.
**Decision 2026-12-14: import directly.** Do not go through an Object Creator `.gsm` first.
Object Creator writes welded triangles chunked into bodies of up to 30,000 faces (`gdl.py` `CHUNK`) and decimates
to fit 2 MB, and its `.3dm` loader uses render meshes. Reading such an object back would lose the part split and the
exact geometry the classifier needs.

```
INPUT ROUTES                         PARTS (common format)      CLASSIFY             WRITE                 DOCUMENT
A Rhino  (.3dm via rhino3dm,     ->  one record per part:   ->  rule table       ->  Tapir Create*     ->  section +
          or live via rhino MCP)     solid faces + exact        -> tool + params     one undo step,        elevation,
          Breps/Extrusions/blocks    hints (extrusion axis,     (+ AI label /        ID/layer/property,    view standard,
B Other files (obj/glb/fbx/ifc)      profile, is-box, name,     review)              Group                 check vs. source
          Object Creator loaders     layer, material)
          as a library -> mesh
          components (+ planar
          segmentation if welded)
C Archicad element (vendor .gsm)
          Get3DGeometryOfElements
          -> one body per primitive
```

### Route A: Rhino (main route, best quality)
- Read with `rhino3dm` (8.35 installed, no Rhino needed) or the live `rhino` MCP when the user wants to pick objects.
- Walk blocks with their transforms; each Brep / Extrusion / block instance = one part. Rhino layer and block
  names become part names (feeds the AI labelling step for free).
- Use exact geometry before meshing: an `Extrusion` gives profile + path directly (-> Slab if the path is vertical,
  Wall / Beam if horizontal); a Brep whose faces are all planar is a polyhedron, read its faces/edges exactly.
  Mesh only what is left (SubD, free-form Breps) and send it to the Morph fallback.
- Units: from the 3dm unit system, with Object Creator's sanity check for implausible units.
- To verify in M2: which planar / box tests `rhino3dm` exposes on Brep faces; block-in-block transforms.

### Route B: other formats
- Import Object Creator's loader functions (`objcreator/loaders.py`) as a library: load, fix units, align,
  split into connected components. No GDL step.
- One welded mesh (common in vendor glb/fbx): split into planar regions first, then group regions into parts.

### Route C: already in Archicad
- `Get3DGeometryOfElements` (done in M0). Works well when the GDL author modelled each part as its own primitive.

### Object Creator's role
Object Creator stays the route for parts that should remain one library object (handles, taps, decorative
pieces). Later: the rebuilder can send its leftover Morph parts there.

## Tool-mapping rules (v0, `n3dr/classify.py`)
| Shape (OBB dims t ≤ m ≤ L) | Orientation | Native tool |
|---|---|---|
| all dims < 40 mm | – | MORPH (hardware) |
| round prism (n-gon caps ≥ 8) | axis vertical / horizontal / tilted | round COLUMN / round BEAM / MORPH |
| board: t ≤ 60 mm, m ≥ 3t | normal vertical | SLAB (outline = footprint, thickness t) |
| board | normal horizontal | WALL (ref line along long horizontal axis, thickness t, height = z-extent) |
| board | tilted | MORPH (slabs cannot tilt) |
| rod: L ≥ 4m | vertical / horizontal / tilted | COLUMN / BEAM / MORPH |
| block, all faces horizontal or vertical | – | SLAB with footprint outline |
| anything else | – | MORPH (exact body) |

Route A will add exact rules on top (Extrusion path direction + profile instead of OBB guesses).
Metric: **native share** by count and by volume (Morph = not native). Target ≥ 70 %.

## Milestones
- **M0 (done 2026-12-14)**: environment, Tapir client, geometry dump (route C), dry-run classifier.
  Office Cabinet: 72.7 % native by count / 100 % by volume.
- **First live run (2026-12-14), M1 + M2 together** on `MSQM-Park Royal Object Creation.3dm` (P25003 joinery):
  91 parts in 4 objects; 9 dense meshes (bottles, glasses, chair) left as OBJECT; 82 rebuilt = 21 Slab, 9 Wall,
  10 Column, 42 Morph, 0 failures, 4 Groups. Native 48.8 % by count / 40.7 % by volume (OBB proxy).
  Rhino materials imported as Archicad surfaces (same names), building material matched by keyword.
  Not yet: section/elevation check, classification override, beams (none found), textures.
  Biggest remaining Morph classes: notched carcass panels, rounded-corner boards, curved shelf tower -> M5.
- **Build simple, then revise (2026-12-14, user rule)**. Pass 1 creates every part as its plain square tool;
  pass 2 edits those same elements, the way a modeller works ("Revit = Revise + Edit"). Each Rhino fillet is measured
  (axis, radius, sweep); a part whose fillets share one axis is a prism along it. Tool priority:
  1. a native tool that carries the arcs itself: Slab outline arcs (horizontal boards), Walls + arc walls (thin plan
     bands / rings), Extruded Shell (bands in a vertical plane: profile arcs; flat vertical boards: clip contour);
     round rods / tubes = plain Column / Beam (circleBased);
  2. a new Profile (Profile Manager) on a column / beam, only for a solid rounded section nothing else fits;
  3. Morph, last resort.
  MSQM run 3: 93 elements, 0 failures, 38/38 revisions applied, every part within 2 mm of its Rhino bbox;
  native 70.7 % by count / 81.5 % by volume (was 48.8 / 40.7). Left as Morph: notched flat carcass panels,
  open stone tops with bullnose edges, one freeform piece, decor meshes.
- **M1 Writer**: plan -> Tapir `CreateSlabs` / `CreateWalls` / `CreateColumns` / `CreateBeams` / `CreateMorphs`,
  offset beside the source, Element IDs, surfaces copied, one Group, classification overridden to furniture.
  Acceptance: the Office Cabinet (route C fixture) rebuilt; section + elevation match the source.
- **M2 Rhino input (route A)**: `.3dm` -> parts with exact Extrusion/Brep hints -> classifier -> writer.
  Acceptance: one real joinery/cabinet model from a project `.3dm`.
- **M3 Other files (route B)**: Object Creator loaders + planar segmentation for welded meshes.
  Acceptance: one real vendor cabinet file (glb/obj/fbx).
- **M4 AI layer**: preview image + part table (+ Rhino names) -> LLM labels parts (door, shelf, carcass…) and
  flags ambiguous tool choices; office presets for which board becomes what.
- **M5 Harder shapes**: extruded profiles -> Shell / Slab with custom outline, revolved -> revolved Shell,
  tilted boards -> single-plane Roof (flagged).
- **M6 Packaging**: skill `archicad-native-rebuild` for agents + Tapir palette script / Rhino button for the team.
