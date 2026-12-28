# N3DR translation engine (2026-12-15)

Goal: read any 3D object and plan how to build it in Archicad with native tools, fast and independent of file size,
with a **confidence** on every decision. Target is "good enough": ~70 % of the work automated, the rest flagged for
the modeller. The engine reads the object the way an Archicad modeller does (the lenses below), not part by part.

## 1. The modeller's lenses
How an experienced Archicad modeller looks at an object before rebuilding it. Each lens is a stage or a critic.

| # | Lens | The modeller's question | In the engine |
|---|---|---|---|
| L1 | Gist | What is it, as a whole? (L-kitchen, reception desk, cabinet) | LOOK: survey sheet, read by the agent |
| L2 | Datums | Which heights organise it? (floor, plinth, worktop, top) | LOOK: datums from horizontal-face area; DOUBT snaps to them |
| L3 | Rhythm | What repeats? Build one, copy / mirror the rest | ORDER: identical members share one decision (sibling agreement raises confidence) |
| L4 | Maker | How would a carpenter make this? Boards, 18 mm, carcass behind fronts | critic MAKER; candidate generators = existing A-D rules |
| L5 | Geon | Which section, swept along which axis? | DESCRIBE: three-view test (section 3) |
| L6 | Tool | Which Archicad tool draws these lines and arcs? | PROPOSE: geon -> tool table |
| L7 | Drawing | What shows at 1:50? Smaller detail is not shape | critic DRAWING; CAD lens smooths below 5 mm |
| L8 | Edit | What will someone change later? Keep it parametric | critic EDIT: native tool > Profile > Morph |
| L9 | Doubt | Is this a modelling mistake in the source? (1-3 mm gaps, near-datums) | critic DOUBT: snap, never copy noise |
| L10 | Order | Big to small, outside in, square first then revise | ORDER: datums -> carcasses -> members -> pass-2 revisions |
| L11 | Good enough | Does it read right? Stop there | DECIDE: thresholds; the rest is flagged, not forced |

## 2. Pipeline
```
fixture JSON (any route: .3dm / glb / fbx / Archicad)      size-independent: renders + rasters, no per-face loops in Python
 0 LOOK      n3dr/engine/render.py  numpy depth buffer: beauty + part-ID passes per view    -> views.json, *.png
 1 SPLIT     scene / fragments dropped (A9 A11 A15 A16), parts = fixture parts; a closed part with a concave crease
            (or no native fit) is also cut at its creases and the assembly competes (minima rule,
            judge._split_candidates, after stage 4 - see s4 rounds 3 and 4)
 2 DESCRIBE  n3dr/engine/cad.py     per part: plan / front / side silhouettes -> lines + arcs only
 3 PROPOSE   n3dr/engine/judge.py   candidates per part: existing rules (classify + boards) + geon hypotheses + MORPH
 4 JUDGE     n3dr/engine/judge.py   predicted vs real silhouettes + lens critics -> score per candidate
 5 DECIDE    n3dr/engine/judge.py   winner, confidence, action build / flag / ask
 6 ORDER     n3dr/engine/lower.py   rhythm groups, datum snap, build order -> list[Part] for the existing Writer
 7 BUILD     n3dr/writer.py         unchanged (pass 1 square, pass 2 revise)
 8 CHECK     scripts/engine.py      scripts/compare.py against the hand model (MSQM) + per-part confidence sheet
```
Entry point: `python scripts/engine.py fixtures/<name>.json <PREFIX> --dry [--x 5.0] [--render]
[--score out/<name>_v4.rebuild.compare.json]` (`--score` opens the answer key only after the decisions are written;
live build is a separate step).

## 3. Geometry logic: the CAD lens and the three-view test
- **CAD lens.** Every outline is lines and arcs only (Archicad's own vocabulary). Splines and facets become arcs
  (`dense.fit_loop`: straight runs + one arc per constant-turn run; turns < 15 deg straight, tighter than R20 = corner).
  Detail below 5 mm is dropped (L7).
- **Part frame.** World z up; the horizontal axes are the part's OBB yaw (furniture is mostly world-aligned).
  Views: PLAN (looking down z), FRONT (along the frame's second axis), SIDE (along the first).
- **Three-view test.** A tool is a hypothesis of how the part was made; each predicts the other two views:

| Geon (section, sweep) | Predicts | Tool |
|---|---|---|
| plan profile, swept up | front + side are rectangles of height h | SLAB (outline lines + arcs); thin plan band (<= 60 mm) -> WALL / arc WALL |
| front or side profile, swept horizontally | plan is a rectangle | Extruded SHELL (profile arcs), or WALL if the profile is a rectangle |
| circle, swept along an axis | two views rectangles, one a circle | COLUMN (vertical) / BEAM (horizontal) |
| constant section along a line + arc plan path | every cut across the path is the same | Profile WALL (E1, A24: `engine/section.py`) |
| profile revolved about a vertical axis | plan is a circle, front = side, symmetric | Revolved SHELL |
| hollow: slices are rings / strips | - | boards (C1-C3, existing `boards.decompose`) |
| none explains it | - | MORPH (always valid, coverage stays 100 %) |

## 4. Scores and confidence
Per candidate (0..1 each):
```
iou       = min over PLAN / FRONT / SIDE of IoU(predicted silhouette, real silhouette)
edge      = 1 - clamp(mean outline distance mm / 5 mm)        (5 mm = drawing tolerance at 1:50)
simple    = 1 / (1 + 0.05 * (segments - 4))  clamped to 0..1  (fewer segments, arcs over many lines)
fit       = 0.45 iou + 0.35 edge + 0.20 simple
critics   MAKER   +0.05 board thickness within 2 mm of a stock size (6 9 12 15 16 18 19 25 36 mm) or a hollow
                  part built as boards; -0.10 a solid slab standing for a hollow part
          DRAWING -0.05 candidate keeps detail under 5 mm
          EDIT    tool cost: native 0, Profile 0.05, Shell 0.03, MORPH 0.15
          DOUBT   +0.02 heights snap to a datum within 3 mm
score     = fit + MAKER + DRAWING + DOUBT - EDIT
```
Per part:
```
margin     = clamp((best - second) / 0.10)          close scores -> a real "which of two methods" question
visibility = share of the part's pixels visible in the survey views (part-ID pass), 0.5 floor
confidence = best.fit * (0.6 + 0.4 margin) * (0.8 + 0.2 visibility)
action     = build if >= 0.80;  flag (build + report) if >= 0.55;  ask (build best, list top 2) below
```
Siblings (L3: same dims within 2 mm and same top candidate) share the decision; their confidence is the group's
maximum. Weights are starting values, tuned on real objects, never on synthetic scenes.

**As implemented in `n3dr/engine/judge.py` (2026-12-15), changes from the formulas above, each with its reason (MSQM):**
- Predicted silhouettes are the candidate's FINAL geometry (after the Writer's pass-2 arcs / openings), rasterised
  as prisms on the real silhouette's own grid. `edge` = mean symmetric distance between the predicted and real mask
  boundaries (distance transform), averaged over the three views; `iou` stays the worst view.
- **Thin parts:** thin = thinnest band in any view (2 area / perimeter of the outline), not the bbox. A 2.8 mm sheet
  ring (#49) sits in a 50 x 150 x 440 mm box; the bbox test missed it and 1 mm pixels gave IoU 0.45 for a correct
  wall. Thin parts are re-read at 0.5 mm and use `fit = 0.20 iou + 0.60 edge + 0.20 simple`.
- **simple per element:** `segments_eff = segments / elements + 2 (elements - 1)`. Counting all segments made every
  board assembly (5 boards x 4-12 segments) lose to a solid stand-in on simplicity alone (#53 hollow part vs one
  Beam + Profile); a modeller's effort is each element's shape plus a small cost per extra element.
- **Margin against a different tool signature:** the runner-up is the best candidate whose sorted member tools differ
  from the winner's. When rules and geon propose the same single Slab they agree; that is not a "which of two
  methods" question and must not lower the confidence.
- **MAKER:** stock thickness = every board member (Slab / Wall / Shell) within 2 mm of a stock size. Hollow = closed
  mesh filling < 60 % of its frame box; a candidate whose volume is > 1.6 x the mesh volume is "a solid standing for
  a hollow part" (-0.10); a hollow part built only from boards within that volume gets +0.05.
- **DRAWING:** a straight edge < 5 mm between two straight edges (a kept step / notch). Short tangent stubs next to arcs
  are fit leftovers, not detail. MORPH: any mesh edge < 5 mm.
- **DOUBT:** +0.02 when every member's bottom and top are within 3 mm of a survey datum (views.json).
- **visibility** = max over the four elevations and the key plan of (ID-pass pixels / the part's own raster at the
  survey resolution), floor 0.5.
- **A MORPH winner is never `build`** (at most `flag`): it is the fallback (L8), the modeller should see it.
- Geon guards copied from the classifier's own thresholds: a plan / profile band must be long (half-perimeter
  >= 4.5 t), a profile-rectangle Wall must be a panel (min side >= 3 t), a rectangle Beam / Column must be a rod
  section (sides within 3x / 2x), and a prism taller than 4x its plan is a rod, not a plan-swept Slab.
- SKIP / OBJECT parts from the rules (A9 A11 A15 A16 A19 fragments, dense decor) are not re-judged: action
  `skip` / `object`.

**Result MSQM (2026-12-15, one run, dry):** element-type Jaccard vs the hand model 0.794 (29/44 exact) vs v4 0.781
(29/44). Geon won 27 of 85 judged parts. Confidence: parts with the right element types (36) mean 0.885, wrong
types (8) 0.764; exact count matches 0.877 vs 0.835 (the count misses are mostly wall paths that the Writer splits
into one Wall per segment where the user drew one Wall: #17 #36 #54 #55 #63 #71).

**Round 2 (2026-12-15), after the live MSQM audit. Algorithm changes, not per-part fixes:**
- **Fillet snap (L9 doubt applied to arcs), `cad.snap_loop` + `cad.snap_end_arcs`, run on every outline loop.**
  Raster-fitted arcs landed short / long (#40 77/81 deg, #49 63-101, #54 79, #36 54) and lost tangency.
  - Long lines (>= 8 mm) within 1 deg of the frame axes are snapped onto them.
  - Between two consecutive long lines, whatever the fitter left (arc, chords, zigzag; up to 3 short lines
    absorbed) becomes ONE tangent fillet: sweep = the exact turn of the two lines, r = least-squares fit to the
    mask contour around the estimate from the corner gap, rounded to 1 mm.
  - r < 5 mm: sharp corner. A corner without a fitted arc stays sharp if the sharp corner explains the contour.
  - Antiparallel lines joined by a round end: one semicircle, r = half their spacing (slot ends, #40/#41).
  - One-sided arcs (tangent to one long line, the other end at a sharp corner / band cap): the free-end tangent
    is snapped to the frame axis and r refitted. A cap parallel to the tangent line fixes r = spacing (#76: 50/32/32/50 mm
    = the Rhino fillets exactly).
  - Accepted only within max(2 mm, 2.5 px) of the contour and +-3 % of the area; else the fitter's segments stay.
    Snapped arcs carry `snap: true`.
- **Dropped plan / profile corners (DRAWING, F2):** every snapped real fillet (r >= 5 mm) is checked against the
  candidate's predicted boundary at the arc mid point. Tolerance = half the sharp-corner gap r (1 - cos(turn / 2)),
  capped at 2 mm, floored at 1.5 px. Any miss: DRAWING -0.05. A rounded plan corner is shape, not detail: the
  geon Slab with fillets now beats the squared rules Slab (#14, #15).
- **Thin closed ring reads filled (L7, F3):** if every plan item with holes has band thickness 2A/P < 6 mm, the PLAN
  silhouette is hole-filled before candidates and scoring. At 1:50 such a sheet ring is its filled outline, so
  #49 (2.8 mm tray, no bottom) becomes one Slab with 4 x 90 deg arcs instead of an 8-wall ring. Open C / U bands
  have no hole: unaffected (#16 #17 stay walls).
- **Arc consistency in confidence (F4):** `arc_ok` = arcs whose |sweep - turn| <= 2 deg / (arcs checked + real fillets
  the candidate drops). Confidence *= 0.7 + 0.3 arc_ok, and arc_ok < 1 caps the action at `flag`. `arc_errors` also accepts
  a one-sided fillet that used up its straight edge (tangent on one side, sweep a multiple of 90 deg; #76 notch).
- **End-cap arcs (F5):** an arc at an open wall-path end shorter than the band thickness becomes the straight
  continuation of its neighbour (geon band paths and rules board paths). #63 / #71 do NOT trigger it: their end
  arcs are 90 deg turns longer than the board thickness, so the W2-vs-W1 miss remains.
- **Overfill (MAKER):** a closed, non-hollow part whose candidate volume is > 1.20 x the mesh volume gets -0.05 instead
  of the stock bonus (material that is not there). Without it the cleaner snapped plan band let a Wall beat the
  rules Beam on two bronze rods (#5, #75).

**Result MSQM round 2 (one run, dry):** Jaccard 0.820, 30/44 exact (round 1: 0.794, 29/44; v4 0.781, 29/44).
Arcs in the lowered key parts: 52 (round 1: 44; source Rhino fillets on the same parts 77, many of them edge rounds
that are dropped as detail). Within 2 deg of their corner turn: 47/47 = 100 % (round 1: 69 %, mean error 6.4 deg,
max 143 deg). Confidence: exact parts 0.894 (n=30) vs mismatches 0.819 (n=14) (round 1: 0.877 vs 0.835). The remaining
count misses are mainly the Writer's one-Wall-per-segment split (#17 #36 #54 #55 #63 #71). #54 / #55 have one rounded
and one sharp plan corner in the source mesh (fillets r50 / r25 on z only), so 1 arc each is correct there.

**Round 3 (2026-12-15): SPLIT stage, minima rule (`judge._split_candidates`, `cad.split_cells`, `cad.clip_to_cell`).**
Every geon hypothesis needs ONE section swept along ONE axis to explain the WHOLE part. A compound solid (a bar handle:
round grip + two standoffs) had no geon candidate, only MORPH and the A19 envelope box.
- **Trigger:** the part is closed and the best native candidate (by total) fits < 0.85, or none exists. A board
  carcass that fits well never gets here.
- **Cut:** take the view whose single outline (no holes) has the most concave creases (turn away from the material
  > 20 deg, at most 8). At each crease, either of the two edges meeting there can be extended to the far boundary
  (exact ray against the loop's own lines / arcs).
  - All choices are tried (one extension per crease; one cut may close two creases).
  - The kept choice has the largest biggest cell (the main member stays whole), then the fewest cells.
  - Limits: at most 8 cells, each >= 4 mm across.
- **Lift:** a cell is a prism along the view's depth axis. Faces near one of the cell's own cuts are clipped by the
  cut plane, then kept when their projected centroid is in the cell. An edge-on face is tested a pixel behind itself
  (on its material side), so a face lying on a cut goes to the member it bounds. The cut faces stay open: the
  silhouettes do not need them.
- **Judge the pieces** on their own silhouettes with the existing single-geon generators (one level, no recursion).
  - The largest cell asks every generator.
  - An attached cell is swept along the normal of the cut that freed it: a standoff / leg runs away from the main
    member. Only that generator is asked, with an attached-rod rule: run >= 1.5 x section, section compact
    (< 3:1) and >= 60 % of its box -> BEAM with the section box. If nothing comes back, all generators are asked.
  - No native winner for a cell -> no split.
- **Candidates (source `split`):**
  - the ASSEMBLY of the members' winners (`subparts` [(piece body, Part)] as boards.expand; `member_V` carries each
    member's own vertices for prediction);
  - the dominant member alone ("attached members dropped"), the replacement for A19's envelope box.
  - Both are scored on the whole part's real views with the same fit and critics.

**Result round 3 (one run each, dry):**
- kitchen_vertical: the 4 bar handles (#3 #4 #6 #7) = ASSEMBLY of COLUMN round D9.9 x 120 + 2 BEAM rect about
  5.5 x 5.6-6.9 x 12.5 mm along frame y. Conf 0.93-0.94 build (was MORPH, 0.51 ask).
- kitchen_vertical totals: native 100 % (24/24, was 75 %), build 15 / flag 1, judge 23 s.
- MSQM: unchanged, 0.820 / 30/44, arcs 100 % within 2 deg.
  - Split tried on #0 #18 #19 #28 #51. Only #28 produced an assembly (3 walls in plan, 0.72 vs 0.73): it lost, and
    the winner's confidence fell from 0.49 to 0.32 (still `ask`).
  - #18 #19 #51: no concave crease. #0: one cell had no native geon.
  - #53 (fit 0.96), #4, #64 / #65 do not trigger.

**Round 4 (2026-12-15): SPLIT always competes.**
- **Trigger:** closed part AND (best native fit < 0.85 OR any single-outline, no-hole view has >= 1 concave crease).
  Skipped when a rules candidate already explains the geometry: min(IoU, edge) >= 0.97 (`SPLIT_SKIP_RULES`), so
  carcass boards and frames are untouched. No time cap (removed 2026-12-16: the answer depended on how fast the computer was).
- **Attached run axis:** the cell's long side in the split view (>= 1.2:1), else the cut normal.
- **Round section first:** in `_profile_candidates` a section read as a circle is a round BEAM before the stub-box rule.
- **Rods joined at the main axis:** when attached BEAMs butt into a rod main member (COLUMN / BEAM) along their own
  run, a second assembly runs them on to the main member's axis (how a bent / mitred rod is modelled). Scoring decides.
- **RECESS (2026-12-16):** silhouettes cannot see a blind recess, so front and side also get a depth map (`_pockets`). A
  candidate that fills more than 30 % of a recess >= 20 mm deep loses 0.15; the shaped Shell carries recesses as blind holes.
- **Critics (no hand bias, evidence only):**
  - MAKER stock-board +0.05 and "hollow part built as boards" +0.05 now need every board member to BE a board (middle
    3D extent >= 3 x thickness). A 10 x 10 mm U-bar read as a SHELL band was getting both.
  - DRAWING round ends: a snapped arc with sweep >= 120 deg and r >= 2.5 mm (a bar >= 5 mm read round) is tested at
    +-45 deg from its mid point; a squared end misses those points.
  - COLUMN circle diameter <= the part's own plan box.
- `cad.split_cells(top=n)` returns the n best different partitions; `SPLIT_PARTITIONS` = 1 (2 only added
  near-duplicate readings that diluted the margin of the kitchen handles).

**Result round 4 (one run each, dry):**
- bathroom_sink: handles #18 #19 = ASSEMBLY COLUMN round D9.5 x 110 + 2 BEAM round D9.9-10 x 20.1 along y, joined at
  the grip axis; conf 0.47 / 0.50 ask (was SHELL band 0.91 build). Fit 0.93 beats SHELL 0.92 once the bonus for
  boards is gone. Ask because arc consistency 0: the FRONT view's round grip ends (mitred bent rod) cannot come from
  COLUMN + BEAM. #11 drain trap: ASSEMBLY SLAB x3 + WALL, 0.32 ask (was SLAB 0.41 ask). #7 conf 0.64 -> 0.73.
  Native 96.3 % (26/27), judge 47 s.
- kitchen_vertical: unchanged (handles COLUMN + 2 BEAM build 0.93-0.94, now joined at the axis), 100 % native, 18 s.
- MSQM: 0.820 / 30/44, arcs 100 %, judge 100 s. Changed: #59 #76 rules/geon WALL -> split ASSEMBLY 3 WALL (flag);
  #37 #38 rules -> geon COLUMN; #40 #41 SLAB build -> flag (round ends); #67 SHELL flag -> build.

**Round 5 (2026-12-15): lessons from the user's hand builds (cantilever chair, living table legs).**
- **SUBTRACT reading** (`_subtract_candidates`, source `subtract`): a FRONT / SIDE outline with through-holes -> the
  top 3 native readings of the FILLED outline + one operator per hole: a SHELL (band kind, closed profile = the
  hole, thickness = the hole's inradius = a solid prism) extruded along the view depth over the part + 10 mm.
  Only bases that fill >= half of the hole; never on WALL / SLAB bases (a hole in a wall / slab is an Opening,
  user rule). Operation `Subtraction` (a through-prism; `SubtractionDownwards` would also cut whatever lies under
  the hole, e.g. the runner of the chair). Also runs on split pieces.
- **CARVE reading** (`_taper_candidates`, source `carve`): when a tapered leg keeps one corner fixed: round tapered
  column centred on that corner (radius = the sides) minus an L-shaped SLAB operator laid on the top
  (`SubtractionDownwards`, keeps one quadrant). The user's table build. General residual cover (any stock minus
  <= 3 prisms found from the voxel residual) is NOT built: only these two patterns.
- **Tapered COLUMN** (source `geon`): horizontal sections at 2 / 50 / 98 % of the height, same kind (rect: area /
  bbox >= 0.85; circle), linear, a change >= 1 mm, height >= 2 x the section. Anchor = what stays put (centre, an
  edge, a corner -> `coreAnchor`). Judged as 16 stacked prisms. Writer: base width / depth + `coreAnchor`, then
  revise `column_taper` (ModifyColumns `segments[0].taper {isHomogeneous: false, endWidth, endDepth}`): taper is
  NOT in the catalog's CreateColumns / ModifyColumns schema (gap; the live GetDetailsOfElements returns it).
- **Scoring operators:** predicted views = main minus operators: an operator's own view (it runs through the depth)
  removes its projection exactly; other views on a voxel grid (<= 2e6 voxels, >= 1.5 mm), a pixel goes only when
  all main material on that line of sight is cut. `SubtractionDownwards` operators reach down to the part bottom.
  EDIT +0.05 per operator (`EDIT_SEO`); operator segments count in simplicity.
- **Writer SEO:** operators get Element ID suffix `-OP`; after revise, `CreateSolidElementLinks {solidLinks:
  [{targetId, operatorId, operation, linkFlags: {inheritOperatorAttributes: false, skipPolygonHoles: false}}]}`;
  dry run lists the planned links (`run()["seo"]`). Target = same source object, `sub == operator.target_sub`.
- **SPLIT view choice:** every view with >= 1 concave crease competes (holes filled; the outer outline is cut);
  10 s budget per view; stops at the first view whose members all fit >= 0.85. Attached pieces try ALL generators
  unless a stub (depth along the split view <= 1.5 x its smaller in-view side).
- **Open band** (`_open_band`, L5): a constant-width strip outline -> SHELL with ONE open face (lines + arcs) +
  thickness w. Caps: arcs >= 75 deg (r 0.3-1.2 w) or square lines. Straight bars and tapers (faces not 0.8-1.25 w
  apart) are not bands. The user's own shells are CLOSED outlines with thickness = half the width; ours = one face
  + full width (same solid, simpler profile).
- **cad:** ray cuts snap to a concave vertex within half the min side (a 1 mm jog no longer turns the cut);
  clipped hairlines (< 1.5 px across the cut) dropped; a fused joint leaves a cap face on the cut (`_cut_cap`);
  a pinched mask splits instead of being dropped.

## 5. Data contracts (units: metres inside, mm in reports)
- **views.json** (render.py): `{source, lo, overall_mm, datums_mm, res_m, views: [{name, beauty, id, u_axis, v_axis,
  w_axis, u_range, v_range, px: [w, h]}], visible: {"<part>": {"<view>": pixels}}, seconds}`.
  ID pass: part k is drawn in flat colour RGB = (k + 1) as a 24-bit integer, background 0, no anti-aliasing.
- **Silhouettes** (cad.py): `silhouettes(V, polys, frame, res=0.001) -> {"PLAN"|"FRONT"|"SIDE": Sil}`,
  `Sil = {mask: bool ndarray, lo: (u, v) m, res: m}`.
  `outline(sil) -> [{"outer": Loop, "holes": [Loop]}]`, `Loop = {"segs": [{"t": "line", "a": [u, v], "b": [u, v]} |
  {"t": "arc", "a", "b", "c": centre, "r", "sweep": rad (signed, CCW +)}], "concave": [[u, v]...]}`.
  `frame_of(V) -> {"o": origin, "x", "y", "z": unit axes}` (z = world up, x/y = OBB yaw).
- **Candidate** (judge.py): `{part, tool, params (Part.params for Writer), geon, source: "rules"|"geon"|"morph",
  pred: {view: Sil}, score: {iou: {..}, edge, simple, fit, critics: {..}, total}}`.
- **Decision**: `{part, winner: Candidate, runner_up, confidence, action, why: [str]}`.
- **lower.py**: `lower(data, decisions) -> (data, list[Part], report)`; Parts go to `Writer` unchanged.
  Report per part: tool, confidence, action, why, rhythm group, datum snaps.
- Output files: `out/<name>.engine/` (views, silhouettes debug), `out/<name>.engine.json` (decisions),
  `out/<name>.engine.png` (confidence sheet: survey views tinted green >= 0.80, amber, red < 0.55).

## 6. What stays out
- Interiors that cannot be seen and are not in the file are not invented (D6).
- The engine never reads the user's hand model; only `scripts/compare.py` does, for scoring.
- No live Archicad writes in parallel; one writer at a time.

## Speed (2026-12-16)
Parts never depend on each other, so classify and judge run one part per worker process (`--jobs`, default automatic, 1 = off);
The survey views are drawn in the background meanwhile. Edge distances are looked up at the outline pixels only (not a distance map of
the whole image), and cell clipping tests all triangles at once. Output byte-identical to the serial code on 6 objects.
The time budget of the SPLIT stage is gone: it made the result depend on the computer.
Dry run without rendering, same laptop: MSQM (91 parts) 120 s -> 36 s. Live MSQM build: 142 elements, 55 s in total.
A script that calls `judge(jobs=None)` itself needs an `if __name__ == "__main__":` guard (Windows worker processes).

## Preview and intent (2026-12-28)
`python scripts/preview.py fixtures/<name>.json <PREFIX>` opens the engine's reading in 3D before anything is built. A person marks
what the file cannot say (this run is one arc, this edge is straight, build it as Column, leave it out); marks go to
`intent/<name>.json` as 3D points on the object, and `scripts/engine.py` lays them over the readings at the next run (A22).
- Readings are kept in `out/<name>.engine/read.json` until the fixture or the reading code changes, so a build after the preview
  starts at once (24 s -> 2 s on the slowest of 7 objects). A mark never needs a new reading.
- `--export <folder>` writes the page and its data as two files to share; `--import <marks.json>` takes the marks back.
- The page shows only what Archicad will get (user, 2026-12-28: "we need to preview only the AC built one, cuz the meshes from the
  source may be too bloated"). The source mesh never goes to it: cabinet 84 MB -> 192 KB. A Morph is the source mesh, so a heavy
  one is drawn thinned to 3,000 triangles (the Morph that gets built is not). A leaning or tapered Column is drawn as one body.
- **Read back from native elements** (47 selected elements of an earlier build, 45 bodies): Archicad knows the right tool of each, so
  the selection is an answer key. 38 of 45 right, the 7 misses all flagged. Three were round legs read as Slabs: rule A23
  (`UPRIGHT`, `_corner_circle` in judge.py) makes it 41 of 45; two rim Walls that go on round a corner make it 43 (A24). Left: 1 rim Wall read as a Beam, 1 Beam read as a Shell.
- The "one curve?" question tests the middles of the facets too: a board with two round corners has its corners near an arc.
- **Editing as in Archicad** (user, 2026-12-28: "can the command and how to edit is the same as archicad? with the nodes, sides, and
  faces?"): every native tool is a 2D outline carried along a direction, so one set of commands serves them all. First click on a node, a
  side or a face = selected, dormant; second click on it = pet palette -> move and click, or type into the Tracker; placed = done, nothing
  selected (user: "first click is select second one is operation"). A drag on a spot that is not selected turns the view. Defaults: node = Move node, side = Offset edge, face = Push/Pull
  (Stretch height on the ends of Walls and Columns). `intent.outlines()` gives the outlines of a reading, `intent.set_shape()` puts the
  edited ones back, `intent._write_back()` holds the per-tool part. What differs from Archicad: `docs/GAPS.md` 33.
- **Profile faces** (user, 2026-12-28: "can it also edit the preview of the profile faces?"): `engine/section.py` cuts a part across
  its line at up to five places, traces the section as straight sides + true arcs (A24), and the page carries that section along the
  line. "Edit the profile face" opens it as a flat drawing in mm: drag or type corners, bend a side, round, add, remove. One edit
  goes to every part that shares the profile. The mark is `"profile": {"on": "WALL"|"BEAM", "points", "arcs"}`. A plain board or
  Beam can get its own profile the same way.
  Objects read from Archicad bring their profiles along (`scripts/dump_geometry.py`, key `profiles`). The body alone misled: the top
  board cuts 5 x 17 mm into the rim, so the first preview showed a stepped face that was not the user's profile. Answer key: 42 of 42 tools right on the G00 cabinet (was 38), 43 of 45 on G02 (was 41).
- The page and Python use the same arc arithmetic; Python builds from the marks, never from the page's geometry.
- Speed: `trim_buried` measured the same faces again for every neighbour. Now once per part: cabinet 74 s -> 6 s, same result.

## LOOK without Blender (2026-12-16)
`n3dr/engine/render.py` draws the views with a scan-line depth buffer in numpy. Against Blender on 6 objects: at most 0.8 % of
pixels differ, all on edges; table 8-21 s -> 0.3 s, MSQM 11 s -> 6 s. Same tools chosen; MSQM score unchanged (0.820, 30/44).
Datums are now the real height of each level: the old 2 mm steps turned 95 mm into 94, and heights snapped to it.

## Efficiency audit (2026-12-16; vulture, ruff, pylint, cProfile)
- Triangle loops -> arrays (`clip_to_cell`, `_cut_cap`, `_fillet_dist`, `_dense_ring`, `_is_closed`, `merge_coplanar`) and no
  trimesh in the workers (`nd.mesh_pieces`): slowest part per object 24-29 % faster, output identical on 6 objects.
- The parts run in parallel, so an object takes at least as long as its slowest part (chair = one part, about 10 s).
- Fixed: `carcass()` crashed (`f0` undefined) on every skin-only cabinet; modern_kitchen reads again.
