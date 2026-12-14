# Geometry plan: old_kitchen_cabinets.glb (2026-12-14, second test object)

Input: GLB, 3 meshes, 1,764 triangles, mm, Y-up -> 12 pieces (`scripts/read_mesh.py`, fixture `old_kitchen_cabinets`).
Lower counter 1,859 x 899 x 871 mm. A low-poly game asset: the carcass is a solid block skin, not boards.

## What the current rules do (unchanged, first contact)
| piece | size mm | current tool | right? |
|---|---|---|---|
| carcass (#5) | 869 x 1817 x 765, open mesh, no top | Morph | no: largest part |
| countertop (#11) | 899 x 1859 x 106, open, bevelled | Morph | no |
| shelves (#6, #7) | 537 x 468 x 21 | Slab | yes |
| drawer fronts (#8-10) | 22 x 418 x 174 | Wall (fixed: #9/#10 were split in 2) | yes |
| handles (#0-4) | 36 x 38 x 36 | Morph (hardware) | Object Creator later |

Score: 41.7 % native by count, 0.6 % by volume. The rules assume closed solids with real board thickness.

## What the geometry says (measured)
- Carcass: outer skin (front x0, back 869, ends y0 / 1817), toe-kick recess 28 deep x 44 high, no top.
- Three bays on the front, separated by stiles (y 554-635, 1181-1231):
  left 52-554 = 3 drawers (separate pieces); middle 635-1181 = open niche 492 deep with 2 shelves;
  right 1231-1797 = 2 doors (1231-1494, 1533-1797), shown only as 11 mm recesses, 2 handles.
- Countertop: 30 mm slab, bevelled edges, 38 x 76 mm upstand along the back (backsplash).

## Proposed native plan (needs one assumption: board thickness, not in the file)
| element | tool | from |
|---|---|---|
| 2 end panels, back, bottom (on plinth, z 44) | Wall, Wall, Slab | outer skin + assumed t (18 mm?) |
| toe-kick board | Wall, set back 28 | recess |
| 2 stiles / bay dividers | Wall | stile positions |
| niche: 2 shelves | Slab t21 | real pieces |
| 3 drawer fronts | Wall t22 | real pieces |
| 2 doors | Wall (t assumed) in the recess | recess outlines |
| countertop | Slab t30 (bevel dropped, flagged) + upstand Wall 38 x 76 | top + step |
| handles | Morph now, Object Creator later | hardware |
Expected: about 15 native elements and 5 handle Morphs, ~99 % native by volume.

New rule needed: **solid carcass -> boards**. Read the envelope and front recesses from the skin's planar faces, then
put boards of an assumed (preset) thickness on them. It's an assumption, so it gets flagged, and the thickness is an office preset.
