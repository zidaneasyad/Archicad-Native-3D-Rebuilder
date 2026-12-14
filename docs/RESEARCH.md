# Research: where to start (2026-12-14)

## 1. What the bridges can do (probed live on AC30 build 3001, Tapir 2.2.0)

### Read side (input), the key finding
| Command (Tapir) | Use for N3DR |
|---|---|
| `Get3DGeometryOfElements` | **Main input.** Solid bodies of any element in world coords: vertices + planar faces (with holes) + surface attribute per face. A GDL object comes back **one body per GDL primitive** (BLOCK/PRISM/CYLIND…), so it is already segmented into parts. Office Cabinet = 22 bodies. |
| `Get3DBoundingBoxes` | quick size / placement check |
| `GetDetailsOfElements`, `GetGDLParametersOfElements` | source object's ID, layer, story, and GDL params (A/B/ZZYZX…) |
| `TriangulatePolygonsOfElements` (`convex: true`) | convex decomposition of 3D faces, for free-form parts |
| `GetSurfaceTypesOfElements`, `GetBodyMaterialsOfElements` | carry materials across |

### Write side (output)
| Native tool | Tapir | archicad-architect | Official MCP (AC30) |
|---|---|---|---|
| Slab | `CreateSlabs` (polygon outline + holes) | `place_slab` | `place_slab` |
| Wall | `CreateWalls` | `place_wall`, `place_walls_batch`, `set_wall_profile_modifier` | `place_wall` |
| Column / Beam | `CreateColumns`, `CreateBeams` | `place_column`, `place_beam`, multi-segment | yes |
| Shell (extruded / revolved / ruled) | `CreateShells` | `generate_shell_or_vault_wizard` | `place_*_shell` |
| Morph (exact body) | `CreateMorphs` (box or **arbitrary body**) | `place_morph` | `place_morph` |
| Solid ops | `CreateSolidOperations` (Morph only, destructive) | `solid_element_operation` | – |
| Grouping / properties / classification | `grouping`, `properties`, `classifications` groups | `manage_selection_and_groups`, `manage_properties_and_classifications` | `create_property`, `set_element_property_values` |
| Sections / elevations for checking | – | `create_and_configure_sections_elevations_3ddocs` | `switch_to_navigator_item` |

Other input bridges already on this machine: **rhino MCP** (Rhino 8, for .3dm and Grasshopper fitting) and
**Object Creator** loaders (`objcreator/loaders.py`: obj/fbx/glb/gltf/stl/dae/3ds/ply/3dm/ifc → mesh).

## 2. Skills search (`npx skills find`)
Nothing does mesh -> native BIM. Closest hits, none worth installing now:
- `weltmaister/archicad-agent-skills@archicad-automation` (16 installs): you already have an `archicad-automation` skill.
- `earthtojake/text-to-cad@sdf` (11.5K): text -> CAD via SDF, the opposite direction.
- `muend/geoai-skills@point-cloud-lidar` (112), MATLAB point-cloud skills: only useful if scans become an input (M4).
- `datadrivenconstruction/*` (excel-to-bim, bim-qto…): BIM data, not geometry.
Conclusion: this is a gap in the ecosystem; N3DR can become its own skill (`archicad-native-rebuild`) once M1 works.

## 3. Reuse from your own tools
- **Decision 2026-12-14:** reuse Object Creator's *loader code*, not its `.gsm` output (chunked welded triangles,
  decimated; parts merged). Rhino input reads Breps/Extrusions directly with `rhino3dm` 8.35 (installed).
- **AI Schematic Engine** (P25003 Sandbox, Rhino): already fits per part box / vertical lathe / horizontal rod /
  thin panel and welds touching parts. Same classification idea, but output is GDL. Port its fitting rules.
- **Object Creator**: file loaders, unit auto-correction, bottom-centre alignment, part filtering (min part size).
- Known gaps that matter here: slabs cannot tilt/slope (use Morph or single-plane Roof); `ModifySlabs` with only
  `polygonOutline` drops holes (send holes too); Morph bodyType is read-only in practice.

## 4. Prior art (methods to borrow)
- Primitive fitting on meshes/point clouds: Efficient RANSAC (Schnabel 2007), CGAL Shape Detection / region growing.
- Scan-to-BIM: plane segmentation -> walls/slabs. Same idea at furniture scale.
- CAD reverse engineering (B-rep from mesh): planar region growing + extrusion detection.

## 5. Where AI fits (and where it doesn't)
Deterministic geometry does the bulk (boxes, boards, rods: a library cabinet is already 73 % native with no AI).
AI is for the judgement calls:
1. **Naming / semantics**: "this board is a door, that one a shelf" (from size, position, surface, a 3D preview image).
2. **Ambiguous tool choice**: a drawer front as Wall vs Slab-on-edge vs Morph; office preference learned per project.
3. **Welded meshes** (external files, scans): segmenting one mesh into parts before fitting.
So: rule engine first, LLM as a reviewer/labeller on top, not the other way round.
