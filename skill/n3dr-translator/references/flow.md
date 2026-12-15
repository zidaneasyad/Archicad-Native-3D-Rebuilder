# N3DR flow charts (beta, 2026-12-15)

## 1. End to end
```mermaid
flowchart TD
    A[3D source: .3dm / .FCStd / STEP / GLB / FBX / Archicad] --> B[Input route -> fixture JSON<br/>one part per solid, metres]
    B --> C[0 LOOK: survey sheet<br/>elevations, key plan, plan cuts, sections]
    C --> D[Agent reads the sheet:<br/>gist, datums, rhythm, doors vs drawers]
    D --> E[1 SIMPLIFY / SPLIT<br/>drop props, fragments, debris; panels = one board]
    E --> F[2 DESCRIBE per part<br/>CAD lens: plan / front / side -> lines + arcs]
    F --> G[3 PROPOSE readings<br/>rules, geon, split, carve, morph]
    G --> H[4 JUDGE<br/>predicted vs real silhouettes + lens critics]
    H --> I{5 DECIDE confidence}
    I -->|>= 0.80| J[build]
    I -->|>= 0.55| K[flag]
    I -->|< 0.55| L[ask the modeller]
    J --> M[6 ORDER: rhythm groups, datum snap,<br/>carcasses first, Morph last]
    K --> M
    M --> N[7 BUILD in the TEST project, picked by name<br/>pass 1 square, pass 2 arcs / openings / SEO links]
    N --> O[8 CHECK: read back, bbox <= 2 mm;<br/>compare with the hand model -> new rules]
    O -.lessons.-> G
```

## 2. One part: readings compete
```mermaid
flowchart TD
    P[Part silhouettes<br/>PLAN, FRONT, SIDE as lines + arcs] --> R1[Rules A-G<br/>board, hollow part, leg, handle]
    P --> R2[Additive geon<br/>one section swept along one axis]
    P --> R3[Split at concave creases<br/>try every view; pieces read again]
    P --> R4[Carve beta<br/>stock minus 1-3 operators]
    P --> R5[Morph<br/>exact, always valid]
    R1 --> S[Score each:<br/>0.45 IoU + 0.35 edge + 0.20 simple<br/>+ Maker, Drawing, Edit, Doubt]
    R2 --> S
    R3 --> S
    R4 --> S
    R5 --> S
    S --> W[Winner + runner-up margin<br/>x visibility x arc consistency = confidence]
```

## 3. Carve reading (beta)
```mermaid
flowchart TD
    A[Part] --> B{Pick a stock}
    B --> B1[Filled outline swept<br/>e.g. chair band with the hole filled]
    B --> B2[Bounding box]
    B --> B3[Tapered Column<br/>round or rect, maybe centred on a corner]
    B1 --> C[Residual = stock minus part]
    B2 --> C
    B3 --> C
    C --> D{Residual = 1-3 simple prisms?<br/>through-cut or downward cut}
    D -->|yes| E[Candidate: stock + operators<br/>SEO links SubtractionDownwards]
    D -->|no| F[Drop this stock]
    E --> G[Scored with all other readings]
```

## 4. Three-view geon test
```mermaid
flowchart LR
    V[Which view is a clean profile?] -->|PLAN| S1[Slab / Wall if band <= 60 mm]
    V -->|FRONT or SIDE| S2[Extruded Shell<br/>band = open path + thickness]
    V -->|circle in one view| S3[Column vertical / Beam horizontal]
    V -->|section shrinks linearly| S4[Column with segment taper]
    V -->|revolved, plan is a circle| S5[Revolved Shell]
    V -->|slices are rings| S6[Boards: Walls + Slabs]
    V -->|none| S7[Split, Carve, or Morph]
```
