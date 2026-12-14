# 3298: source-proved reentrant cavity, not a scaled ordinary slope

The LDraw name uses the **nominal “33” class**. Geometry uses the actual source
roof plane **2Y + Z = -10**, not an ideal/trigonometric 33° fit. All values here
are original LDU before the exact right-handed SI conversion.

## Actual geometry and reusable extension

The outer profile is `(Y,Z) = (0,-10), (20,-50), (24,-50), (24,10), (0,10)`,
extruded over X ±20. The cavity spans X ±16 and has three real ceiling regions:

* Y=4, Z from -10 to 6;
* 2Y+Z=-2, Z from -42 to -10;
* **Y=20, Z from -46 to -42**, a real front ledge/stop.

The resulting cavity is **nonconvex**. Its convex hull erases real material;
continuing the inclined ceiling into the front stop fills real air. Neither is
accepted. `disjoint_hollow_prism_voids` subtracts two explicitly disjoint convex
void prisms from the outer body. No whole-cavity hull is formed. Each old
single-cavity recipe retains its prior exact partition.

Two 16-facet annular supports (outer radius8 / bore radius6) sit at X=0,
Z=-10 and -30. The first is clipped across the flat/inclined ceiling join; the
second's bore and outer wall attach to a fully inclined ceiling. The pinned
`stud4s`/`4-4cyls` descendants explain the actual slope, not ideal circles or
flat caps. Both actual ends reach Y=24. Source roof/chord patches, full bores,
source bounds and all 512 original source triangles must remain explained.

Every source face must cover the exact material boundary or an **actual material
attachment footprint** on an actual cancelled cell interface. Merely naming an
infinite attachment plane is insufficient: an unrelated interior sheet on that
plane is rejected. Footprints are independently formed from the original facet
profile and exact roof intervals; a faceted annulus is never a filled disc.

## Controls before native work

* Exact original-source coverage and independent oriented closure; an explicit
  two-void material contract is included in the manifest.
* Independent hand-enumerated nonconvex CAD boundary, signed source volume,
  COM and full tensor versus disjoint cell integration.
* All three bounded exact section axes and 24 material/air witnesses, including
  front reentrant material, front void, both bore ceilings and both real ends.
* Mutations reject hulled/continued cavity ceilings, omitted second support,
  filled/narrowed bores and all newly introduced descendant/hash mutations.
* Regression-only replay retains all26 prior slope proof members' **exact cell
  and inertial payloads** while checking stricter actual contact footprints.
  This is retention, not another catalog scan or inherited runtime pass.

The candidate is 42 compact convex cells with complete SI bounds
`[[-.008,-.020,-.0096],[.008,.004,.0016]]`. The origin is deliberately not
recentered; placement must use the full lower bound, never half-height.

Nominal ABS1050 kg/m³ / friction0.5 remain explicitly unmeasured assumptions.
All prior source proof/quarantine/native artifacts stay immutable. This adds
geometry capability only; it requires no new engine feature/material policy,
service activation or implicit native0.5 adoption. A later actual original0.4
upright tabletop result is distinct from source proof and implies no force,
grasp, clutch, hardware or general admission claim.
