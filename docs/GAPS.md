# Semantic gaps (log as found: what was asked / what the API can do / workaround)

1. **No native "board / panel / joinery" tool in Archicad.** Asked: rebuild a cabinet with native tools.
   Available: Wall, Slab, Column, Beam, Shell, Morph (all building-element semantics, IFC exports IfcWall/IfcSlab…).
   Workaround: Wall for vertical boards, Slab for horizontal boards + classification/IFC type overridden to
   furniture, own layer, Group per object. Flag in every report. (2026-12-16: the Writer now sets the furniture layer + Furniture class.)
2. **Slabs cannot tilt or slope** (known, see vault gap note). Tilted boards -> Morph, or single-plane Roof (flagged).
3. **Morph solid operations are destructive** (`CreateSolidOperations` replaces target + operator); SEO links
   (`CreateSolidElementLinks`) keep them editable. Prefer SEO for cut-outs.
4. **No edge radius / bullnose on Wall or Slab** (2026-12-14, MSQM file). Most Rhino boards are 6 planar + 2 curved
   faces (radiused edges). Workaround: a part filling >= 90 % of its bounding box is rebuilt as the box, flagged
   "simplified" in the plan. The radius is lost in sections at 1:5 / 1:10.
5. **`CreateSurfaces` with only `surfaceColor` renders black** in the AC30 3D window: ambient/diffuse reflection
   default to 0. Always send ambientReflection / diffuseReflection (writer `surface_data`).
6. **Morph element `surfaceId` loses to its Building Material's surface.** Seen live AC30: a Morph with both showed
   the Plywood surface. Workaround: set `surfaceId` on every Morph polygon (per-face wins).
7. ~~CreateColumns has no surface override~~ Corrected: column surfaces sit on `segments[].extrusionSurfaceMaterial /
   endsMaterial` (Create/ModifyColumns). Writer still to use it.
8. **Rhino texture paths are the last saver's (often a Mac `/Users/<name>/enzyme apd Dropbox/...`).** Re-rooted on the
   local Dropbox; if the folder is not synced the surface colour falls back to a keyword tone. Textures not imported
   yet (user decision 2026-12-14: skip until Dropbox is synced).
9. **No wall profile through the API.** `CreateWalls`/`ModifyWalls` take profileType Normal/Slanted/Trapez only.
   Workaround: elevation-rounded parts become an Extruded Shell (user method), not a profiled wall.
   **Correction 2026-12-14:** `CreateWalls` *does* take `structureType: Profile` + `profileId` (a complex-profile wall);
   only `ModifyWalls` cannot. A profile wall must be created with its profile, not revised into one.
   **2026-12-28:** the engine uses this (rule A24): it makes the profile first, then the Walls with it.
10. **Wall `arcAngle` is stored positive** (CCW from beg to end); a negative value is drawn on the wrong side.
    Workaround: clockwise arc -> swap beg/end, send |angle|. Polygon arcs (slab, shell, profile) do honour the sign.
11. **`CreateShells` takes no surface overrides** (top/side/bottomMaterial refused); `ModifyShells` does -> pass 2.
12. **Shell orientation** (probed AC30): shapePlaneTilt pi/2 -> profile (px, py) lands at base (0, -px, py), extrusion
    along base +x, clip contour in base XY seen along base z. Thickness grows outward from a closed profile:
    the writer draws the profile on whichever face keeps the 3D box inside the source.
13. **A slab hole that touches the outline is refused** ("Failed to create new Slab"). Writer retries without it, logs it.
14. **Points closer than ~1 um make Archicad refuse a shell profile** (zero-length edge). Dedupe at 0.1 mm.
15. **Archicad refuses writes while the user is mid-command** (code 4001 "ongoing user input"). Seen on CreateShells,
    CreateGroups and every pass-2 Modify. Pass 2 then silently keeps the square elements. The writer now logs a
    refused group and always writes its result; re-run when Archicad is idle (a delete is a cheap busy test).
16. **New Openings get Archicad's automatic ID** ("OP - nnn"), not the rebuild's ID. Track them by GUID (stored
    with their host slab), never by ID prefix.
17. **Furniture as Wall/Slab/Opening is still a semantic stretch** (IFC: IfcWall/IfcSlab/IfcOpeningElement).
    Classification override to furniture/joinery still to do (gap 1).
18. **Profile walls put the profile on the opposite side to Basic walls** (probed AC30, 2026-12-14). Profile y = height
    above the wall base; profile x = distance from the reference line, landing RIGHT of beg->end when `flipped: true`
    (a Basic wall's thickness goes LEFT). Coordinates are absolute: an offset profile stays offset.
    Stone edges #54/#55: an open edge band, constant 25 x 38 mm nosing section along a plan path (straight + R50 arc).
    Solved 2026-12-28 by `engine/section.py` (rule A24; `boards.sweep()` is gone). The side was checked on 6 real Profile Walls,
    straight and curved: the Writer mirrors the section (x -> -x). A clockwise arc needs `flipped: false`; that case and the first
    live build with new profiles are **not tested yet**.
    `CreateProfiles` with `overwriteExisting` ADDS `newSkins` to the skins a profile already has (`replaceSkins` replaces them, also
    in older elements that use it). `Get3DGeometryOfElements` returns the body AFTER neighbours have cut into it; the drawn section
    is only in `GetProfiles`. So the Writer never overwrites: an identical profile is used again, else the name gets " (2)".
19. **One bad element sinks its whole batch** (engine run 2026-12-15). `CreateSlabs` validates the batch as one JSON:
    a single 2-point outline (a full circle read as 2 half arcs) failed all 32 slabs. Fix: circles become 4 quarter arcs
    (`judge._segs_to_pa`). Still open: Writer should validate each payload (>= 3 points) and retry the batch without bad items.
20. **Several Archicads open: the client takes the first port.** test.pln and BMS.pln were open together; a live run
    could have written into the wrong project. `scripts/engine.py` now requires `--project <name>` and matches it by
    `GetProjectInfo.projectName`, never by port.
    2026-12-16: the same held for `rebuild.py`, `prove.py`, `compare.py`, `dump_geometry.py` (rebuild would have written into
    BMS.pln). Fixed at the root: `Tapir()` refuses when several projects are open, a live Writer needs `Tapir.for_project(name)`.
21. **A path is built as one Wall per segment; the modeller draws one Wall** (often a Profile wall, E1) for C-bands and
    stone edges (#17 #36 #54 #55 #63 #71). Tool choice is right, element count is not: biggest lever left on MSQM.
22. **Decor read as geometry.** Bottles (#6 #8 #10 #12, 1,951 faces, just under the 2,000-face OBJECT limit) win a geon
    COLUMN at action ask (conf ~0.52). A7 says decor stays an Object (Object Creator); the judge should keep them OBJECT.
23. **Column taper is writable, but not in the catalog** (live test 2026-12-15, test.pln). The Tapir catalog's
    CreateColumns / ModifyColumns schemas have no taper field, yet `ModifyColumns` with `segments[0].taper
    {isHomogeneous:false, endWidth, endDepth}` is accepted: 4 table legs read back 30x30 mm at the floor, 50x50 at the top.
    `coreAnchor` BottomLeft = min x / min y corner; the taper grows away from the anchor corner.
24. **Column origin is the base-section CENTRE, whatever `coreAnchor` says** (same test). The Writer passed the anchor
    corner, so every tapered leg landed 15 mm (half the 30 mm base) inward in x and y. Open: send the base centre.
25. **Extruded Shell band mirrored front-to-back** (same test, modern chair). Band Shell extruded along x: side-view IoU
    0.25 (plan 0.99, front 0.96); the arms and the SEO hole operator are correct. Open: profile orientation in the
    Writer's shell payload for this extrusion direction. The dry judge (side 0.96) cannot see it: live read-back is the check.
26. **SEO operators stay visible.** `CreateSolidElementLinks` works (operation Subtraction, read back with
    GetSolidElementLinks). The modeller puts operators on a hidden layer; the Writer only tags them `-OP`. 2026-12-16: operators go to the project's operator layer when it has one
    (name with "operator" / "SEO"); hiding that layer stays a view setting.
27. **Archicad trims overlapping members by itself** (2026-12-16, wooden table). A wedge Slab running through the stretcher Beam
    came back as two bodies: material priority cut it where they cross. Right for a wedged tenon, but a per-part silhouette check
    then reads 0.78 on a correct part: judge the whole object, or the part's box.
28. **`CreateSolidElementLinks` reports success when the cut erases the whole target** (2026-12-16, MSQM: the bottle cut the
    water inside it away). The element stays in the project with no 3D body. The Writer now reads every cut target back.
29. **Openings refuse a layer change** ("Failed to change element"): they follow their host. The Writer judges by the layer read back.
30. **Slanted Column angles** (2026-12-16, AC30, probed): `slantAngle` runs from the HORIZONTAL (upright = 90 deg), and
    `slantDirectionAngle` 0 leans toward +Y, counter-clockwise. The Writer converts.
31. **Archicad drops the arc on the closing edge of a Shell contour or hole** without an error (2026-12-16, TV cabinet: one
    corner of each door came out cut off). The Writer now starts every loop so that a straight edge closes it (`line_last`).
32. **Recesses in the top or bottom face** (sink, tray) are still invisible to the engine: only front / side faces are read (F5).
33. **The preview's pet palette is not all of Archicad's** (2026-12-28). Missing: Rotate, Mirror, Multiply, tangent curve. Add to /
    Subtract from polygon take a rectangle across one side, not a free polygon. A leaning or tapered Column, a bent Shell and cut-out
    operators have no nodes to edit. Extra, not in Archicad: Remove node, One curve between two nodes. The name "Push/Pull" for a face
    is from general knowledge; the Graphisoft help pages read for this name only the polygon commands, Fillet/Chamfer and Stretch.
34. **No multi-segment Column through the API** (2026-12-29, AC30, Tapir 3.1.0, probed). `CreateColumns` refuses `segments`; `ModifyColumns` only
    writes segments the Column already has. Asked: one Column per turned leg. Workaround: a stack of Columns, one per straight run. A leaning turned leg: one tapered Column, rings left out (A32).
35. **A slanted Column's section turns with the way it leans** (same probe): axisRotationAngle = wanted yaw - slantDirectionAngle.
    Slant + taper + rotation together read back within 0.3 mm.
36. **A Morph is refused when the Morph tool's default layer is hidden** ("its layer is hidden, so the surfaces of its faces cannot be
    set"). The Writer now creates Morphs with the furniture layer's `layerIndex`.
37. **Leaning horizontal members and lying legs stay Morph** (2026-12-29, TNC): A26 reads upright pieces only. Slanted Beams not probed.
38. **A recess is judged, not yet built** (2026-12-29): the SLICE critic lowers a reading that fills a sink or tray, for closed meshes; not
    yet tried on an object that has one.
39. **Readings a person uses that the engine did not propose** (2026-12-29, from the notes on 25 parts; most added the same day as rule A28, still
    open: a Beam or Column with segments, not yet built live: all of A28): a round Beam lying on its axis (wheel, knob),
    a Beam with segments (turned knob), a plain rectangular Beam for a rail or a shaped bar, 2 Columns + 1 Beam for an H frame, one segmented
    Column for a turned leg (API: see 34), a small plate as one Slab with its hole, Walls + Slabs for a straight hollow carcass, one Shell with
    its bays cut out (Solid Element Operation) for a curved one. Today: the nearest single element, a Morph, or "ask".
40. **A round hole in a Slab came out too big, and the check did not see it** (found 2026-12-29, **fixed 2026-12-30**, `computer_desk` #0): corners were
    squared off a circle, so a 60 mm hole became a 102 mm round Opening (drawn as a slot on the sheet). `n3dr/openings.py` now decides what an Opening is, for
    the judge and the Writer alike, and a spot over 15 mm wide where part and reading differ is never `build`. Live: 60.0 mm.
    Archicad's element preview image (GetElementPreviewImage) leaves Openings out: check holes with Get3DGeometryOfElements.
41. **A mirrored arm gets a wrong large arc** in its Slab outline (2026-12-29, `rocking_chair_ph` #2, fixed 2026-12-30 by A33 and at the source in `cad.py`: the arc took its direction from its first corner and went the long way round; #1, its mirror image, reads well). Drawn 2026-12-30: the arm becomes a
    disc wider than the chair. A27 calls it 5.7 mm off and `coverage.py` reports nothing, because both measure from the part to the element only: added material goes
    unseen. The part was `ask`, so it was never built unasked. Now 95 % within 3 mm, checked both ways.
42. **A simple shape with a fine mesh is thrown out as OBJECT** (2026-12-30, `tv_stand_marble` #7 and 2 slats, fixed the same day by A30): `classify` looks at the
    number of faces only, before any reading. A plain extrusion should be read however fine its mesh is.
43. **Thin upright slats are read as Walls, and sure of it** (2026-12-30, `tv_stand_marble`, 211 of 215, fixed the same day by A30): the owner makes them Columns.
    The limit rests on one object: a plain slat fills 0.86-1.00 of its box, a shaped handle 0.73, native edge strips about 0.6.
44. **The engine reads parts one by one, never a series** (2026-12-30, `parametric_furniture`, fixed the same day for rows of ribs by A31): 105 ribs came out as 105 different Shells. The owner makes
    one plain Wall, repeats it, and cuts the whole row with a top and a bottom surface (Shell or Morph + Solid Element Operation). Needs a step that finds rows of
    equal boards and reads the surfaces through them.
45. **An element on a hidden layer can neither be classified nor moved to another layer** (2026-12-30, the bench's 2 Morph cutters on the hidden `SE OPERATOR` layer:
    codes -2130312310 and -2130312912). They are left without the Furniture class. Classify an operator first, then put it on the operator layer. The Writer does it in that order now (not run live yet).
46. **The plan step is very slow on objects with dense meshes** (2026-12-30, `tv_stand_marble`, not fixed): overlaps (`joints.clashes`) and joints test every part's mesh
    point by point; the plan did not finish in 590 s, before and after A33. Reading the parts is not affected.
