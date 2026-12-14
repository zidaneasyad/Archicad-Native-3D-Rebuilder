# v1 rebuild vs the user's intended model (MSQM, 2026-12-14)

- **v1** = the first rule set (no fillet logic), rebuilt live at x = 2 m, IDs `N3DR-MSQMV1-*`:
  82 elements = 21 Slab, 9 Wall, 10 Column, 42 Morph (48.8 % native by count).
- **Intended** = the user's hand model, the same cabinetry shifted dx = -1.682 m:
  133 elements = 79 Wall, 24 Slab, 8 Beam, 8 Shell, 6 Column, 4 Opening, **0 Morph**.
  It includes 4 elements kept from the later run: #74 beam, #77 slab, #73 and #67 shells.
- Out of scope (Object Creator later): the bottles, glasses, labels, water and chair (#6–13, #18, #19).
- How the parts were matched: each intended element was assigned to the Rhino part whose bounding box overlaps it most
  (IoU, 5 mm floor). The raw table is `out/compare_v1_vs_intended.json`.

## Where v1 already agreed with you
- **Flat boards → Slab:** #14, #15, #27, #80, #81, #83, #85, #86 (square slabs).
  #2, #40, #41, #58 and #79 were also Slabs in v1, but you rounded their corners.
- **Upright boards → Wall:** #32, #68, #90.
- **Round rods → round Column:** #25, #26, #37, #38, #42, #82.

## Where you differ: the rules to learn (in order of impact)
1. **Hollow boxes are built from boards, not as one solid.** The drawer and carcass boxes are Morphs in v1
   (#28, #30, #31, #35, #53, #69, #72, #84). Worse, v1 built #59 and #78 as *solid* 590 mm and 200 mm slabs.
   You build each one as its sides (straight walls, t10–20) plus a bottom (slab). Rule: a closed Brep with low
   fill that is all planar → split it into its boards.
2. **Rounded corners stay native:** slab outline arcs (#2, #3, #14, #15, #40, #41, #58, #79, #87–89).
   Thin plan bands become straight walls + arc walls (#36, #51, #52, #62, #63, #70, #71).
   v1 had Morphs or square slabs here. (The later run already does this.)
3. **Bent sheet metal = bottom slab + walls t5, with arc walls at the bends.** Applies to the bronze tray #49,
   the channels #16/#17 and the handles #43–46 (whose grip is a rect beam). v1 had square slabs and Morphs.
4. **Frames in a vertical plane = Extruded Shell:** #4 (open profile, 2 arcs, plus 2 beams and 2 walls),
   #64/#65 (closed profile, 4 arcs). Small bronze posts #56/#61 = Shell with a clipping contour.
   v1 had Morphs and Columns.
5. **Cut-outs use the Opening tool, not slab holes or Morph:** #40, #41, and two openings in back wall #90.
6. **Stone tops with edge details (#39, #54, #55) = Polygonal walls t25, straight + arc.** This is the one
   method Tapir cannot write: CreateWalls/ModifyWalls take no Polygonal outline (GAPS #9).
   Fallback: a Slab with outline arcs, flagged.
7. **Thin rods can be plain rect beams** (#5, #75). You didn't use a round section for these; a 20 mm rod
   documents fine as a square.

## Scorecard (cabinetry only, 70 parts)
- v1 picked the same tool family as you for about **24 parts (34 %)**.
- The rest were mainly Morphs (~32) where you used native tools, plus four wrong picks:
  solid slabs for boxes (#59, #78), slabs for bent sheet (#16, #17), and columns for posts you built as shells.

## Next (proposed)
- Rule 1 (box → boards) is the big win: it alone covers about 12 parts and removes the solid-slab error.
- Then rule 3 (sheet metal) and rule 5 (Opening tool).
- Re-run both v1 and the later run against this comparison: the score above becomes the acceptance metric.

## v4: rebuilt from the 3dm with these rules (2026-12-14)
Built at x = 3.5 m, IDs `N3DR-MSQMV4-*`: 151 elements, 0 failed, 45/45 pass-2 revisions OK.
Your model is used only by `scripts/compare.py` for scoring, never by the rebuild.

| metric | v1 | v4 |
|---|---|---|
| native share (by count, cabinetry + decor) | 48.8 % | 81.5 % |
| tool match per part (mean Jaccard, 44 parts you built) | 0.35 | **0.78** |
| parts matching exactly | 15/44 | **29/44** |
| your straight walls with my wall on the same reference line | 3/30 | 12/30 |
| ... of those, thickness on the same side | 3 | 11 |

What changed (code: `n3dr/boards.py`, writer):
- Hollow parts are sliced horizontally. Thin ring or strip slices become walls on the outer face
  (`Outside`, flipped, outer loop CCW). Solid slices under or over them become slabs between the walls,
  and the walls run full height. Fillet arcs come from the section facets, square first, arcs in pass 2.
- Slab holes become Openings (PlaceOpenings, pass 2). A path that is only an arc (corner posts #51/#52) works.

Reference lines: 16 of the 18 misses are your walls 10-30 mm outside the Rhino part (#30 drawers 25 mm,
#33 30 mm, #58 20 mm, #32, #59, #35), so the hand model differs from the 3dm there. On lines the 3dm supports
it is 12/14. Real method differences left:
- #17 channel: you simplified it to 1 wall + 2 arcs; I follow every leg.
- #30/#31/#53 drawers: you built 3 sides and no bottom; the 3dm has a closed ring and a bottom.
- #49 tray: you used a slab; I see walls only (the mesh has no bottom).
- #54/#55 stone edges: you used complex-profile walls; I still make a Morph (CreateWalls can do it: next step).
- #28 carcass: still Morph. Rounded edges change its section every few mm; you used 4 walls + 3 slabs.
- #4, #64, #65 frames: Shell like you, but you added beams or split them into 2 shells.
