# N3DR: agent rules for this repo

- Goal: object -> native Archicad elements, ~70 % automated. Read `docs/PIPELINE.md` before changing the classifier or writer.
- Archicad 30 + Tapir on port 19723..19743. Standalone code talks HTTP via `n3dr/tapir.py`; agents may use the
  `archicad-tapir` / `archicad-architect` MCPs. Only one agent writes to a live model at a time.
- Geometry rules: units are metres (Archicad API). Slabs cannot tilt or slope: a tilted board is a Morph
  (or a single-plane Roof, flagged). Keep MORPH as the always-valid fallback so geometry coverage stays 100 %.
- Every rebuilt element gets: Element ID `N3DR-<object>-<nn>`, the source body index in a property,
  layer from the project (never invent a layer without the view-standard setup), and an Archicad Group per object.
- Furniture built with Wall/Slab tools is a semantic stretch (IFC exports IfcWall/IfcSlab). Always override the
  classification to furniture/joinery and log anything else of this kind in `docs/GAPS.md`.
- Views follow the user's view standard: no "Custom" layer combination / GO / MVO in any generated view.
- Tests: acceptance only, on real objects in `fixtures/`; one run, no synthetic scene examples.
- Do not delete or modify the user's original object; the rebuild goes beside it (offset) or on its own layer.
