# Survey: modern kitchen (rule G00)

Sheet: `out/modern_kitchen.survey.png` / `.pdf`. Made by `scripts/survey.py` (Blender viewport screenshots,
orthographic cameras; the clip plane is the cut). 1,672,818 faces. **27 s total** (import + datums 3.6 s,
12 screenshots 6.7 s, sheet layout the rest).

## Reading (from the sheet only, about one minute of looking)

- **L-shaped corner kitchen**, 5563 x 5805 x 2841 mm. North and west elevations are plain: those are the backs,
  standing against two walls.
- **Datums**: floor 0, base top 912, worktop 912-946 (34 mm), upper underside 1926, top 2834.
  Base 912 high with no toe-kick recess (fronts run to the floor); uppers 908 high; 980 clear between.
- **North run**: base 830 deep, x 830-5560; 6 full-height doors in 3 pairs (vertical bar handles meet at
  1620 / 3200 / 4780). Uppers 490 deep, 6 doors in pairs, same rhythm.
- **West run**: base 830 deep in two blocks, y 0-2120 and 3230-4960, with a **1110 mm gap**: appliance space
  (fridge / range), open in both base and upper rows. Base bays carry **horizontal handles at two heights: drawer
  stacks** (2 drawers a bay). Uppers 490 deep with vertical handle pairs: doors.
- **Corner**: the north run's base block covers the corner (x 0-830, y 4960-5800), so a blind corner unit.
- **Fronts**: fine horizontal lines on every front = slat / groove decoration, below 1:50, not modelled (A17).

## What this tells the rebuild before any part is analysed

| Item | Native plan |
|---|---|
| 4 base blocks + 2 upper runs | A18 carcass boxes, 18 mm |
| doors / drawer fronts | A17 one board each, named door / drawer |
| worktop 34 mm | Slab per run, top 946 |
| handles | A19 one bar each |
| gap 1110 mm | nothing (appliance space), flagged |
| plain backs | the run's back faces the wall: wall-side for placement |

## Old way vs survey

| | Old (part by part, bottom-up) | Survey (G00, top-down) |
|---|---|---|
| Time to a reading | first classify 630 s; usable only after ~5 rule rounds (~1.5 h of runs and fixes) | 27 s + one look |
| Unit of thought | 722 parts, one at a time | 4 elevations, 3 plan cuts, 4 sections |
| Knew it was an L kitchen against two walls | no (only boxes and boards) | yes, first glance |
| Doors vs drawers | no: all "panel -> one board" | yes: handle direction and rhythm |
| Appliance gap | no: just absence of parts | yes: 1110 mm, both rows |
| Datums (worktop 34, uppers 1926-2834) | implicit in slab z values | named, on the sheet |
| Exact board sizes | yes | no: the rules still measure |

Conclusion: the survey gives the **intent** (what each zone is), the rules give the **dimensions**. Survey first,
so the rules only fill in a plan instead of discovering the design part by part.

## Known gaps in the survey tool

- Cut faces are not filled (poché): open meshes show the cut as a thin outline only. Next: draw the plane-cut
  segments as heavy lines.
- Section planes are picked by plan density, so A-D run *along* the runs (long sections). Cross sections
  through each run's middle would show depth, worktop overhang and the front-to-carcass build-up better.
