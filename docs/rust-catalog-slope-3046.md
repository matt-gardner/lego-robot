# 3046: real nonconvex outer roof and void, three real studs

The actual3046 Double Concave is not3045 with another name. Its outer surface
and open cavity are both nonconvex. A whole-part hull fills real valley air;
a convex max-roof removes real flat-wing material. Neither is accepted.

## Exact source contract

Original source bounds: X∈[-10,30], Y∈[0,24], Z∈[-30,10]. The outer roof is
`Y >= max(0, min(X-10, -Z-10))`.
The real void spans X∈[-6,26], Y∈[4,24], Z∈[-26,6] with
`Y >= max(4, min(X-6, -Z-6))`.

Both positive and void volumes are independently partitioned at **X+Z=0**:

* On X+Z≤0, use the actual X-dependent roof.
* On X+Z≥0, use the actual Z-dependent roof.

The two positive components and two void components share boundaries only,
never positive volume. Exact subtraction checks each void is contained in the
positive UNION, not in a fabricated outer hull. Support cells are independently
checked inside the disjoint void partition and against each other.

The actual16-facet annular tube at X=10,Z=-10 retains outer radius8 / bore
radius6 and its real end at Y=24. Its upper three-quarter region is flat and its
remaining quarter meets the concave valley. All THREE top studs remain at
(X,Z)=(20,0),(0,0),(0,-20); no fourth stud or inherited stud layout is invented.
Full SI bounds remain `[[-.004,-.012,-.0096],[.012,.004,.0016]]` without recentering.

## Reusable source proof, not a min/max shortcut

`disjoint_hollow_polyhedra` checks disjoint positive and void partitions and
exact containment before constructing material cells. Existing single-outer
models delegate to the previous partition unchanged. Each void component's
ceiling domains derive from its own source halfspaces, including its diagonal
domain; a global max-envelope would be incorrect. Both portions of the actual
flat ceiling are retained. Stud origins are now explicit XZ positions rather
than an X-only row assumption.

Every one of344 original source triangles must explain actual material boundary
or a real material contact footprint. Original-source closure, signed moments,
complete appearance/decimal transforms/provenance and all-axis bounded exact
sections remain independent gates. Candidate size is43 compact convex cells.

## Controls before native work

* Independently enumerated NONconvex outer and cavity boundaries, not candidate
  half-cells, plus three flat90° and two sloped45° polygonal tube sectors.
* Original-source volume/COM/full tensor versus independent CAD and disjoint
  cell integration, plus28 material/air witnesses including valley air and all
  three real studs.
* Mutations reject a filled outer box/hull, a wrong convex max-roof, a hulled
  cavity, missing third stud, filled/narrowed bore and decimal support shift.
* Root and newly encountered line-only edge descendants remain hash-pinned;
  unknown/shadowed faces/lines fail closed. BFC remains winding, not Boolean
  material policy.

This is geometry-only until a separately recorded actual original0.4 import,
full-tensor/full-bounds upright drop and preview pass. It adds no engine feature,
material/density/friction measurement, canonical/service change or native0.5
adoption. Nominal ABS1050kg/m³ / friction0.5 remain unmeasured assumptions.
No force, grasp, clutch, hardware or general admission claim follows.
