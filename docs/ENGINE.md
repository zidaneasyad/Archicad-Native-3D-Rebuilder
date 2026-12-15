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
 0 LOOK      n3dr/engine/render.py  Blender: beauty + part-ID passes per survey view    -> views.json, *.png
 1 SPLIT     scene / fragments dropped (A9 A11 A15 A16), parts = fixture parts; concave creases noted per outline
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
| constant section along a line + arc plan path | every cut across the path is the same | Profile WALL (E1) |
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
