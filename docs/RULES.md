# N3DR rulebook: geometry pattern -> Archicad native translation

The research output of N3DR is this list, not any one rebuilt model. Each rule says what to recognise in the source,
which Archicad tool and settings to use, the evidence for it, and how sure we are. The code (`n3dr/`) is one
implementation; an agent or a person can apply the same rules by hand.

Evidence: **MSQM** = Rhino cabinetry, scored against the user's hand model (`scripts/compare.py`);
**KIT** = `old_kitchen_cabinets.glb`, an unseen game asset (second object); **CAB** = `cabinet.glb`, dense sculpted asset (third object); **MKC** = `modern--kitchen--cabinets.zip` (FBX, L-shaped run, fourth object); **WTB** = `wooden_table.glb` (Sketchfab, CC-BY 4.0, FlukierJupiter; trestle table); **TNC** = `table_and_chairs.glb` (dining table + 6 chairs, open meshes). Confidence: H / M / L.

## A. Reading the source
| # | Pattern | How to recognise it | Translation | Evidence | Conf |
|---|---|---|---|---|---|
| A1 | Solid board | closed, fills >= 90 % of its box, thinnest dim <= 60 mm | one board (B1/B2); ignore bevels and grooves | MSQM, KIT drawer fronts | H |
| A2 | Hollow part (drawer, carcass, channel, tray) | closed, low fill; horizontal slices give thin rings / strips | split into boards (C1-C3) | MSQM #69 #72 #59 exact | H |
| A3 | Skin model (game asset) | open mesh, all dims > 250 mm, outer faces only | boards of **assumed** thickness (D1-D6), flagged | KIT | M |
| A4 | Constant section along a path | slices / cross-cuts repeat along a path (nosing, lip, edge) | profile wall (E1) | MSQM #54 #55 (user's model) | M |
| A5 | Rounded shape in a vertical plane | fillets on one horizontal axis | Extruded Shell (F1) | MSQM #4 #56 #61 #65 | H |
| A6 | Round rod / tube | one full cylinder | Column (vertical) / Beam (horizontal), never Morph | MSQM #42 #82 | H |
| A7 | Hardware / decor | all dims < 40 mm, or mesh > 2,000 faces | Morph now, Object Creator later | both | H |
| A9 | Mesh debris | open, every dim < 25 mm (cabinet: 267 fragments, 1,694 faces) | skip, logged; never a Morph | CAB | H |
| A10 | Dense mesh is not decor | face count says how a file was tessellated, not what a part is (cabinet panels ~120k faces each) | classify by shape (G0), not by face count | CAB | H |
| A11 | No volume: edge band / edge line | open part whose surface < 25 % of its box face, or < 5 mm across | skip, logged (it wraps the boards next to it) | CAB | H |
| A12 | Plate + residual (fallback) | two opposite planes carry >= 60 % of the area | board of the measured plate thickness; residual clusters become boards / legs | CAB | M |
| A13 | Legs | small (<= 120 mm) plan pieces under a board | Column per leg, footprint of its tallest plain section. A round leg of constant section that leans 3-60 deg = **slanted round Column** with horizontal ends (TVC: 19.4 deg) | CAB, TVC | M |
| A21 | Leg piece (collar, cap, foot) | compact part <= 120 mm wide, centred on the end of a Column leg, at most 3x its width, **however flat** | Column, like the leg; never a Slab. Decided after the first pass, because only the neighbour shows it. The leg ends exactly at its flat face (a 2 deg tilt in the file gave a 1.1 mm overlap) | TVC collars | H (user: "the leg top should be using column instead of slab") |
| A14 | Cut-out part | hardware-size part inside another part's box (cabinet finger pulls) | Opening in the host Wall; notch from the top edge = circle segment (R = (w^2/4 + d^2) / 2d, centre above the edge) | CAB, probed | H |
| A15 | Scene prop | flat sheet (< 1 mm) whose plan is > 2x everything else (ground plane, backdrop) | skip before looking and classifying | MKC (19.85 m plane) | H |
| A16 | Face fragment | open part with <= 4 faces (one quad: groove face, slat line) | skip | MKC (~450 pieces) | H |
| A17 | A panel is one board | <= 40 mm thin, the other two >= 250 mm, whatever the mesh does inside | one Wall / Slab of its size; grooves, slats, raised fields dropped (flagged) | MKC fronts, slatted sides | H (user: "simplify") |
| A18 | Box behind fronts | box-sized part (all >= 250 mm) with separate front panels against one side | carcass boards 18 mm: 2 end Walls, back Wall, bottom + top Slab, starting behind the deepest real front (D8); nothing inside | MKC runs | M |
| A19 | A handle is one bar | cluster of touching hardware-size parts (bar + standoffs + end caps + grip collars <= 50 mm); the bar is at least 2 x as long as wide and every other piece at most 0.6 x its length, else it is no handle (castor, reeds of a turned leg: TNC) | one board element of the longest part's box; standoffs / caps dropped (flagged) | MKC 30 handles x 5 parts | H (user: "simplify") |
| A20 | Micro bevel | a bevel / edge radius <= 12 % of its section's small side, at most 20 mm (R12 on a 117 mm foot: yes; R9 on an 18 mm board: no) | negligible: back to the sharp corner, and dropping it costs a reading nothing | WTB feet, leg edges | H (user: "micro bevel edge is negligible") |
| A22 | Coarse facets: ask, do not guess | a run of straight facets on an outline that keeps turning one way, no corner sharper than 50 deg, within 5 % of its chord of one arc (at least 4 mm) | shown as "Are these curves?" in the 3D preview (`scripts/preview.py`). A person says arc / straight / other tool / leave out; the mark (`intent/<name>.json`) is laid over the reading and wins. Mirrored halves and identical parts share one arc depth. Never turned into an arc without a mark | WTB legs: 3 runs each; one arc per side sits 12.5 mm off the source corners at most, the bottom arch 4.7 mm | H (user: "the leg is supposed to use arch instead of segmented meshes ... preview in 3d first and user can annotate") |
| A23 | Upright round piece | plan is one full circle, no hole, straight up, **taller than wide** | Column; never a Slab or a Wall (the same solid, so the score cannot tell them apart: 0.979 against 0.976 on an 8-sided leg). Both stay as choices in the preview. Only a straight piece becomes sure; a turned one (glass, sink fitting) is a Column too, but stays a question. Diameter = the circle its corners lie on: a fit through the facets reads a 25 mm leg with 8 sides as 23 mm | Client cabinet legs (d 25 x 75), read back from native Columns | H (user: "taller than wide and round becomes a Column") |
| A24 | Shaped edging | one section along a line in plan (straight pieces and arcs), up to 60 mm thick, at most 40 corners, filling less than 92 % of its box | Wall with a new Archicad profile, line on the outer face; pieces that meet at a corner with the same section become Walls together and share ONE profile. More than 40 corners is a ribbed surface: a plain board. A framed door has another section near its ends: not this rule. From an Archicad Profile Wall the section is its OWN profile, used as it is (a joint only looks like a notch in the 3D body). The face can be redrawn in the preview, and the drawing wins | Client cabinet rim: 4 straight + 2 curved pieces, 25 x 38 mm, ends 0.0 mm and arcs 0.0 deg off the native Walls; a second client cabinet, 2 parts (overlap 1.0 / 0.9995 with the hand-made profile) | H (read back from native Profile Walls) |
| A25 | Shape edited by hand | a person edits a node, a side or a face in the preview | the edited outline (points, arcs, depth, Wall thickness) is stored per outline as `shape` in `intent/<name>.json`, in the object's own metres, and replaces the reading's outline; the tool stays. Order: curves, then profile, then shape. A hand-set part is NOT snapped to the height datums (within 3 mm): what the person typed is what is built. An outline drawn on another reading (other tool or plane) is refused and listed, never bent to fit | 57 parts of 3 real objects, one edit each: preview against engine within 1 mm; unedited outlines written back: 0.0 mm off | H (user: "can the command and how to edit is the same as archicad? with the nodes, sides, and faces?") |
| A26 | Bent, tapered or turned leg | every horizontal cut is one round or square piece and the part is higher than 1.5 x its width (`slicer.limb`) | straight runs of its centre line and size (within 2.5 mm) -> one Column each, slanted and tapered as needed. A chair back leg: 3 runs of one 27 x 27 section; a cabriole leg: 6; a turned table leg: 13 | TNC | M |
| A27 | One native element first (the owner's rule, 2026-12-29) | the best reading is a Morph or several elements, and one native element is within 15 mm of the part (95 % of its surface), nowhere more than 20 mm off (a stepped table top keeps its 2 Slabs), scores 0.45 or more and holds at most 1.6 x the material | that one element. Parts up to 50 mm: Morph, unless a native element is within 1.5 mm, or a round Column/Beam within 5 mm. A single element whose own faces lie more than 20 mm from any face of the part (part at least 150 mm thick) may fill a hollow: ask, never build | TNC, KIT | M |
| A28 | What the piece is (the owner's notes, 2026-12-29; `engine/habits.py`) | (a) lying round piece up to 100 mm wide; (b) lying rod, run >= 4 x its section, section at most 2 : 1; (c) 2-6 posts with rails between them, all rods; (d) plate whose holes take less than half of it; (e) hollow body of which only the skin is drawn | (a) round Beam on its axis, 5 mm off at most when tiny; (b) rectangular Beam, but a strip that goes on round a corner or meets a curved piece stays a Wall (A24); (c) one Column per post, one Beam per rail; (d) Slab with the hole, no ring of Walls; (e) straight: Walls + Slabs of 18 mm (section D); rounded: one Shell with its bays cut 18 mm short of the back. Assumed boards are never better than flag | TNC, KIT, WTB | M |
| A29 | One member per side (the owner's picks in the CAD test, 2026-12-30; `engine/habits.py`) | (a) handle: one bent bar up to 400 mm long that fills at most 70 % of its box, three rods follow it within 3 mm; (b) plinth: C or L of straight boards on edge, at least twice as high as thick; (c) upright plain board up to 60 mm thick with round or square holes, less than half of it | (a) bar + two ends: 3 Beams lying, 2 Beams + 1 Column upright (A19 still holds for a handle that comes as separate bodies); (b) one Wall per side, not a Slab with a bite out of it, never instead of a good curved Wall; (c) Wall + Openings, no Shell | CAD test, KIT | M |
| A30 | Slats, closed bodies and fine meshes | (a) upright plain strip: 3 mm or thicker, at most 40 mm wide and 4 x its thickness, 4 x taller than wide, fills 0.85 or more of its box; (b) a solid block with a board on top and one below; (c) a closed fine mesh that is one outline pushed straight (0.95) or nearly a box (0.85) | (a) Column, not a Wall; a shaped strip (handle, 0.73) stays a Wall with its own profile. (b) Walls round its outline in as few straight and curved pieces as stay near it (5 mm fit), as thick as the thickest board on top; always `flag`, because the file has a solid. (c) read like any other part, not set aside as a library object | `tv_stand_marble`: 215 slats, 2 handles, body 2009 x 485 x 452 | H (user: Column; "walls ... with thickness same as thickest upper slab") |
| A31 | Rows of ribs | 5 or more upright boards of one thickness, equal steps (10 %), neighbours alike (overlap 0.60), outlines shaped and not all the same, no holes | ONE plain rectangular Wall repeated, cut by 2 Morph bodies (top, bottom) running through the whole row (Solid Element Operation). Cutters smooth when every rib stays within 5 mm, else level across each rib and stepping in the gaps; over 10 mm: no row, ribs keep their own reading. Always `flag`. A rib marked by hand leaves the row. `engine/rows.py` | `parametric_furniture`: 3 rows, 105 ribs | H (user: "all rectangle wall array with 2-3 shells as SE subtractive operators", "or morph") |
| A32 | Turned leg or spindle that leans | leans 3-60 deg, 60 mm or higher, 4 x longer than thick, at least 75 % of its cuts round, their centres on one straight line (within 15 % of its thickness), thickness changes along it | ONE slanted round Column of its usual thickness, tapered when it narrows by more than 15 % from end to end; the rings are left out. Never `build` by itself. Constant thickness: plain slanted Column. Bent: A26 | `rocking_chair_ph`: 14 legs and spindles, 95 % within 3 mm, worst 4.4 mm | H (user: "simplified 1x segemented + slanted column") |
| A33 | A reading that adds material | the reading reaches more than 25 mm out of the part's own box; or its faces lie more than 20 mm from any face of the part | The first is thrown out before the choice. The second is never `build` by itself. The final plan is checked the same way: an element more than 20 mm out of its part becomes `flag` | `rocking_chair_ph` #2: a disc 1.2 m too big passed every check that only looks from the part to the element | M |
| A34 | Twins: copies, turned copies and mirror images | same corners, same volume in the file | They must come out with the same material (within 10 % and 2 mm of thickness). The odd one becomes `ask`; nothing is copied from its twin | `rocking_chair_ph` #1 and #2: 607 against 31,295 cm3 before the fix | M |
| A8 | Thickness is not in the file | skin only | never invent silently: preset thickness + flag | KIT (user decision) | H |

## B. Boards
| # | Rule | Archicad | Conf |
|---|---|---|---|
| B1 | Horizontal board | **Slab**, reference plane Top, offset 0, top = board top | H |
| B2 | Vertical board | **Wall**, Basic, `referenceLineLocation: Outside`, `flipped: true` (thickness to the LEFT of beg->end) | H |
| B3 | Which face is the reference line | the **outer face** of the object; a loop runs counter-clockwise, so the material is on its left | H (70/71 user walls) |
| B4 | Single board, no inside/outside | reference on the face away from the object's centre | L |
| B5 | Rounded plan corners | build square first, then revise: Slab outline arcs; Wall corners become arc Walls (`arcAngle` > 0; a clockwise arc is drawn end->beg and flips the side) | H |

## C. Assemblies (hollow parts)
| # | Rule | Archicad | Conf |
|---|---|---|---|
| C1 | Thin ring / C-strip slice | Walls along the outer chain (B2/B3), straight + arc | H |
| C2 | Solid slice under / over / between walls | Slab **between** the walls (outline = slice minus walls); the walls run full height | H (user drawers) |
| C3 | Holes in a board | **Opening** tool (PlaceOpenings), not slab holes | H (user #40 #41) |
| C4 | Slices of a rounded edge zone | merge near-equal slices (< 6 % area); reject if it fragments into walls < 30 mm | M |

## D. Skin carcass (assumed boards)
| # | Rule | Archicad | Conf |
|---|---|---|---|
| D1 | Board thickness | 18 mm; a skin member thicker than 1.5 x board (27 mm) -> **double board** (36 mm) | H (user preset) |
| D2 | Front | the vertical side with the most recessed outward faces | M |
| D3 | Ends, back, bottom | end Walls on the envelope; back Wall between the ends; bottom Slab on the toe-kick line; no top if the skin has none | M |
| D4 | Bay dividers | stiles between front recesses -> Wall centred in the stile (D1 for thickness) | M |
| D5 | Toe-kick | recessed front face at the bottom -> Wall set back by that depth | H |
| D6 | Bays | open niche (recess > 60 mm) -> line it with boards; a bay already filled by other pieces (drawer fronts) -> nothing (interiors are not invented: real sources are detailed); otherwise -> door Walls in the recess, split at grooves | M |
| D8 | Real pieces outrank assumed boards | an assumed board that a real piece passes through moves to clear it (KIT: shelves 603 deep vs skin niche back 521 -> back moved to 603) | H |
| D7 | Worktop | open horizontal skin whose top face covers >= 60 % of plan -> Slab; a narrow raised strip -> upstand Wall | M |

## E-F. Special sections
| # | Rule | Archicad | Conf |
|---|---|---|---|
| E1 | Profile wall | `CreateWalls` with `structureType: Profile` + `profileId`; profile y = height above the base, profile x = distance from the reference line, landing RIGHT when `flipped: true` (opposite to Basic walls); create it with the profile, because ModifyWalls cannot add one | H (probed) |
| F2 | Shaped plate (table leg, foot, bracket, gable) | one shaped front / side profile, depth <= half its long side, **any thickness**: flat Extruded Shell cut by the profile, thickness = the depth; a mortise / through-hole = native Shell hole (`ModifyShells.holes`), not an SEO operator and not a Morph. Trace it clean: nicks and raster steps out, micro bevels sharp, >= 3 facets of one curve = one arc. One solid piece stays one element: a split must beat the Shell by > 0.03. Not for bent bars <= 30 mm (handles: Column + Beams) | H (user, WTB legs: "create that profile with shell and then extrude it") |
| F3 | Long rod with a shaped section (stretcher, rail) | run >= 3 x its section, section not a rectangle: Beam + Profile. A rod that goes on round a corner is an edging: A24 | M (WTB) |
| F5 | Blind recess (niche, sunk front) in a front / side face | native Shell hole that stops at the recess floor (`holes[].plane` + `depth`), never a filled solid. Silhouettes cannot show it: read it from a depth map. Recess >= 20 mm deep filled by a reading = penalty RECESS. Recess in the top / bottom face: not handled yet | M (TVC, live) |
| F1 | Shell for vertical rounded frames | Extruded Shell, profile in the frame plane; surfaces set in pass 2 (ModifyShells) | H |

## G. Process rules
- **Size check at import.** Longest side > 6 m or < 50 mm: `read_mesh.py` warns and suggests `--unit`. It never rescales by
  itself: ask the person for one real dimension.
- **G00 Survey before analysis (user, 2026-12-14).** Before any part is read: `scripts/survey.py <model> <name>`
  (`scripts/survey.py`, built-in renderer: 4 elevations, key plan, plan cuts at the datums, sections; datums from the area
  of horizontal faces). Read the sheet as an image, write the survey note (runs, datums, doors vs drawers, gaps,
  wall sides), then let the A/B/D rules only fill that plan in. MKC: 27 s vs 630 s, and it found doors vs drawers,
  the appliance gap and the wall sides, which the part-by-part pass never did. Evidence: docs/SURVEY_modern_kitchen.md.
- **G01 Level before reading (2026-12-16).** A downloaded model can stand crooked: when >= 70 % of the near-horizontal area
  shares one tilt of 0.05-3 deg, turn it upright first (`read_mesh.py`, automatic). WTB stood 0.27 deg off and its top read as
  4 stacked Slabs (0.56); levelled: 1 Slab (0.98).
- **G02 No element inside its neighbour (user, 2026-12-16: "the 2 elements should not overlap").** Parts are read one by one,
  so check them together. Before reading: an end that stops inside a neighbour (<= 60 mm and <= 50 % of its length, the
  neighbour's flat outer face covering its whole footprint) is cut at that face; hidden volume, the look is unchanged. A real
  mortise is a hole in that face, so a tenon is never cut. After planning: every pair of elements is checked.
  - **Slot** (the source has a recess there that the simple element fills): the part sitting in the slot cuts it, as a live
    Solid Element Operation. No extra operator element. A part wholly inside another is always the cutter (water in a
    bottle), and no cut may take more than 80 % of an element.
  - **Crossing** (both source parts have material there): reported, never "build".
  MSQM: 11 slots, read back from Archicad with 0 shared volume.
  WTB: legs sunk 37 mm into the feet. Living table: rails sunk 5 mm into the legs. `n3dr/engine/joints.py`.
- **G03 One run, one Wall (user, 2026-12-16: "the wall should be connected, not divided by segment").** A file may cut a bent
  frame in two bodies mid-run (client cabinet rim: two U shapes, 0.6 mm apart). Wall runs of one object that go straight on in each other
  become one run, a closed ring when both ends meet: gap <= 1.5 mm, in line and equally thick within 0.5 mm, same bottom, top
  and material. **Both parts must turn a corner**: two flat boards end to end are two doors and stay two. The first part keeps
  the Element ID. Client cabinet: 1 join (8 Walls -> 6); nine other objects: none. `join_runs` in `n3dr/engine/joints.py`.
- **Simplify first (user, 2026-12-14).** Order: drop scene / fragments (A9, A11, A15, A16) -> panels are one board (A17)
  -> boxes behind fronts are carcasses (A18) -> only then shape reading (G0). Detail is flagged, never modelled.
- Speed: OBB from the 3x3 covariance (not an N x N SVD), mesh volume vectorised; simplify before the silhouette
  pass so only true sculpted parts are rasterised. MKC 831 k faces: 630 s -> ~140 s.
- FBX input: export as GLB first, then `scripts/read_mesh.py`.
- **G0 Look first (user, 2026-12-14).** Render the object (`scripts/look.py`) and read the macro shape: silhouette,
  simple shapes, what each part is. Then measure only what the eye named. Per part: elevation silhouettes give the
  height bands, the filled plan silhouette gives each band's shape, smoothed at 30 % of the shape's plan thickness, 5-12 mm (smaller detail is not shape);
  a slab outline filling >= 97 % of its convex hull reads as the hull; the outline is fitted to straight runs + one arc per constant-turn run (turns < 15 deg read straight, turns tighter
  than R20 are corners); a strip's reference is the chain farther from the object (B3). Robust to unwelded,
  dense or noisy meshes where cutting the raw mesh fails. Evidence: cabinet.glb went 0 % -> 92 % native.
- A silhouette read must contain a real board (Wall / Slab); legs alone (bottles, vases) stay objects.
- Fitted paths: end segments shorter than the board thickness are fit noise, drop them (a 4 mm stub mitred the arc
  corner 6.8 mm out). Pass-1 square outline: when two close arcs make the tangent corners cross, use the chords.
- Proof tolerance: 2 mm; 2.5 mm for silhouette reads (1 mm pixels + smoothing). Overlap = real wall footprints
  (line / arc offset by the thickness), not boxes; segments of one wall path are joined by Archicad, not clashes.
- Tool priority: a native tool that carries the shape (Slab arcs, arc Walls, Shell) > new Profile > Morph (last resort).
- Build simple, then revise: square elements first, arcs / openings / surfaces in pass 2.
- Every element: ID `N3DR-<obj>-Gnn-<source>-<board>`, one Archicad Group per object, layer from the project.
- Furniture made from Wall / Slab / Shell: on the project's furniture layer and classified Furniture (Writer, automatic;
  existing layers and classes only, `--layer` overrides).
- Score every rule against a hand model when there is one; a rule that drops > 0.1 on a new object is fixed or becomes a preset.

## Not reachable from geometry (needs the user's intent or a preset)
Simplifications (3-sided drawers, ignoring flanges), deliberate offsets from the source, which of two valid methods,
and the board thickness of a skin model. These are recorded as presets or questions, never guessed silently.
