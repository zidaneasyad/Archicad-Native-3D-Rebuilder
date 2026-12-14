# Proof: the rulebook on an unseen object

Object: `old_kitchen_cabinets.glb` (game asset, skin only). The rules in `docs/RULES.md` were written from MSQM; the
kitchen was not used to write them, except D1 (user preset) and D8 (found by this proof). Built live in Archicad 30
at x = 6 m, one group. Verification: `python scripts/prove.py fixtures/old_kitchen_cabinets.json`, read back live.

Result: **26/26 elements pass** (inside source piece <= 2 mm; Wall = Basic, Outside, flipped,
expected thickness; Slab = reference plane Top), **0 overlaps** between any two boards. 21/26 native
(5 handles Morph, rule A7), 100 % native by volume.

What the proof changed:
- Single boards (drawer fronts) were built Centre-line: rule B4 was in the book but not in the code. Fixed (now Outside).
- Cross-piece overlap check found the shelves 82 mm through the skin's niche back: new rule D8, real pieces outrank
  assumed boards.

| Element ID | Tool | Rules | What | Settings read back | Check |
|---|---|---|---|---|---|
| N3DR-KITCHEN-G00-006 | Slab | A1 B1 | horizontal board | ref Top, t21 | pass |
| N3DR-KITCHEN-G00-007 | Slab | A1 B1 | horizontal board | ref Top, t21 | pass |
| N3DR-KITCHEN-G00-005-06 | Slab | A3 D3 B1 | bottom | ref Top, t18 | pass |
| N3DR-KITCHEN-G00-005-11 | Slab | A3 D6 B1 | niche bottom | ref Top, t18 | pass |
| N3DR-KITCHEN-G00-005-12 | Slab | A3 D6 B1 | niche top | ref Top, t18 | pass |
| N3DR-KITCHEN-G00-011-01 | Slab | D7 B1 | worktop (edge bevel dropped) | ref Top, t30 | pass |
| N3DR-KITCHEN-G00-008 | Wall | A1 B4 B2 | vertical board | Outside, flipped True, t22 | pass |
| N3DR-KITCHEN-G00-009 | Wall | A1 B4 B2 | vertical board | Outside, flipped True, t22 | pass |
| N3DR-KITCHEN-G00-010 | Wall | A1 B4 B2 | vertical board | Outside, flipped True, t22 | pass |
| N3DR-KITCHEN-G00-005-01-00 | Wall | A3 D1 D3 B2 | end panel (skin member 52 mm) | Outside, flipped True, t36 | pass |
| N3DR-KITCHEN-G00-005-02-00 | Wall | A3 D1 D4 B2 | bay divider (stile 82 mm) | Outside, flipped True, t36 | pass |
| N3DR-KITCHEN-G00-005-03-00 | Wall | A3 D1 D4 B2 | bay divider (stile 49 mm) | Outside, flipped True, t36 | pass |
| N3DR-KITCHEN-G00-005-04-00 | Wall | A3 D1 D3 B2 | end panel (skin member 19 mm) | Outside, flipped True, t18 | pass |
| N3DR-KITCHEN-G00-005-05-00 | Wall | A3 D3 B2 | back | Outside, flipped True, t18 | pass |
| N3DR-KITCHEN-G00-005-07-00 | Wall | A3 D3 B2 | toe-kick, set back 28 mm | Outside, flipped True, t18 | pass |
| N3DR-KITCHEN-G00-005-08-00 | Wall | A3 D6 B2 | niche back | Outside, flipped True, t18 | pass |
| N3DR-KITCHEN-G00-005-09-00 | Wall | A3 D6 B2 | niche side | Outside, flipped True, t18 | pass |
| N3DR-KITCHEN-G00-005-10-00 | Wall | A3 D6 B2 | niche side | Outside, flipped True, t18 | pass |
| N3DR-KITCHEN-G00-005-13-00 | Wall | A3 D6 B2 | door in 264 mm recess (assumed from the skin) | Outside, flipped True, t18 | pass |
| N3DR-KITCHEN-G00-005-14-00 | Wall | A3 D6 B2 | door in 264 mm recess (assumed from the skin) | Outside, flipped True, t18 | pass |
| N3DR-KITCHEN-G00-011-02-00 | Wall | D7 B2 | upstand | Outside, flipped True, t34 | pass |
| N3DR-KITCHEN-G00-000 | Morph | A7 | hardware-size part (all dims < tiny) | - | pass |
| N3DR-KITCHEN-G00-001 | Morph | A7 | hardware-size part (all dims < tiny) | - | pass |
| N3DR-KITCHEN-G00-002 | Morph | A7 | hardware-size part (all dims < tiny) | - | pass |
| N3DR-KITCHEN-G00-003 | Morph | A7 | hardware-size part (all dims < tiny) | - | pass |
| N3DR-KITCHEN-G00-004 | Morph | A7 | hardware-size part (all dims < tiny) | - | pass |

Assumed, not measured (flagged): 18 / 36 mm board thickness, back and bottom boards, door leaves, niche lining.
Dropped: worktop edge bevel. Image: `out/kitchen_proof.png`.
