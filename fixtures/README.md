# Fixtures

Mesh dumps are not in the repo (size, and third-party / client geometry). Regenerate them locally:

- 3D file (GLB / OBJ / STL; FBX: export as GLB first): `python -I scripts/read_mesh.py <file> <name>` -> `fixtures/<name>.json`
- Rhino `.3dm`: `python scripts/read_rhino.py <file> <name>`
- Elements already in Archicad: select them, `python scripts/dump_geometry.py <name>`

Objects used so far (evidence keys in `docs/RULES.md`): KIT `old_kitchen_cabinets.glb`, CAB `cabinet.glb`,
MKC `modern--kitchen--cabinets.zip` (FBX), MSQM (client joinery, private).
