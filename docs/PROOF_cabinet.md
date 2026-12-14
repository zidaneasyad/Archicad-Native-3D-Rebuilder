# Proof: cabinet.glb (third object, dense sculpted asset)

900 x 520 x 856 mm chest of drawers, 33 MB, 1,104,169 triangles in 290 mesh parts. Built live at x = 8.5 m, one
group. Verification: `python scripts/prove.py fixtures/cabinet.json`, read back live.

Result: **28/28 pass, 0 overlaps.** 12 native elements + 3 Openings, 100 % native by
count and volume (before this session's rules: 0 %, every panel was called decor by face count).

Read visually first (G0, `scripts/look.py`): a rounded-corner box on four legs, three drawers with finger pulls.

| What the eye sees | Archicad | Rules |
|---|---|---|
| top, base: rounded rectangles | Slab + slab arcs (top R80: 4 x 90 deg) | G0 B1 B5 |
| case: 4 curved panels meeting mid-corner | Wall: straight + arc ends (~36 deg), Outside, outer face | G0 B2 B3 B5 |
| 3 drawer fronts, same shape | Wall: straight + arc ends | G0 B2 B3 B5 |
| finger pulls | Opening in the drawer-front Wall, circle R107 above the top edge | A14 |
| 4 splayed legs | Column 44 x 44 x 58, splay dropped (flagged) | A13 |
| 267 fragments, 9 edge bands, 3 slivers | skipped, logged | A9 A11 |

| Element ID | Tool | Rules | What | Settings read back | Check |
|---|---|---|---|---|---|
| N3DR-CABINET-G00-088-05 | Slab | G0 B3 B5 B1 | board (silhouette) | ref Top, t20 | pass |
| N3DR-CABINET-G00-289-01 | Slab | G0 B3 B5 B1 | board (silhouette) | ref Top, t18 | pass |
| N3DR-CABINET-G00-192-01-00 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| N3DR-CABINET-G00-192-01-50 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| N3DR-CABINET-G00-192-01-51 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| N3DR-CABINET-G00-194-01-00 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| N3DR-CABINET-G00-194-01-50 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| N3DR-CABINET-G00-194-01-51 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| OP - 020 | Opening | A14 | cut-out (finger pull) | Circular 215, cuts host True | pass |
| N3DR-CABINET-G00-196-01-00 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| N3DR-CABINET-G00-196-01-50 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| N3DR-CABINET-G00-196-01-51 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| OP - 021 | Opening | A14 | cut-out (finger pull) | Circular 215, cuts host True | pass |
| N3DR-CABINET-G00-198-01-00 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| N3DR-CABINET-G00-198-01-50 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| N3DR-CABINET-G00-198-01-51 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| OP - 022 | Opening | A14 | cut-out (finger pull) | Circular 215, cuts host True | pass |
| N3DR-CABINET-G00-243-01-00 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| N3DR-CABINET-G00-243-01-01 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| N3DR-CABINET-G00-243-01-50 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| N3DR-CABINET-G00-243-01-51 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| N3DR-CABINET-G00-288-01-00 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| N3DR-CABINET-G00-288-01-50 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| N3DR-CABINET-G00-288-01-51 | Wall | G0 B3 B5 B2 | board (silhouette) | Outside, flipped True, t16 | pass |
| N3DR-CABINET-G00-088-01 | Column | G0 A13 | leg 45x44x58 (splay / taper simplified) | - | pass |
| N3DR-CABINET-G00-088-02 | Column | G0 A13 | leg 44x44x58 (splay / taper simplified) | - | pass |
| N3DR-CABINET-G00-088-03 | Column | G0 A13 | leg 44x44x58 (splay / taper simplified) | - | pass |
| N3DR-CABINET-G00-088-04 | Column | G0 A13 | leg 44x45x58 (splay / taper simplified) | - | pass |

Simplified (flagged): leg splay / taper, base front-corner flare (read as its hull), drawer-front 2 mm gaps kept
from the source bands. MSQM and kitchen re-checked with the new rules: MSQM 81.5 -> 85.4 % native (bottles kept as
objects by the board-required guard), kitchen unchanged, kitchen proof 26/26.
