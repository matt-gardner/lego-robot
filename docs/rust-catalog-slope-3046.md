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

**167 focused controls passed, zero skips (108.87s), before native work**, including
all37 prior slope proof members' exact cell/inertial retention.

## Actual bounded original0.4 result

Source checkpoint `ce54588` was independently staged in
`DATA/outputs/rust-catalog-v2/slope-source-core-019`. The actual3046 original0.4
import, mass/COM/full tensor, full-bounds placement,4mm/3s upright drop and
<=500-cell preview then passed in `slope-release-020` (3.54s staging).
Read-only `checkpoint-slope-3046.json` pins every source/producer/asset/native/
preview; SHA256
`acb77f92600efebbcc880f80261027f30908e97ff3098ea23f3ea815df02d20e`.
Native binary remains
`a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177`.
Terminal table gap was **-4.9996185874576216µm**.
`DATA` means `/mnt/dockyard/lego-robot-data`.

This adds an actual canonical-XML body qualified solely from its own source,
not another source-only runtime ID. Source-only72checked/79Rust-requested stages,
1528proof members and1456individuallyuntested therefore remain unchanged.

Source proof and this one actual runtime result remain distinct. It adds no
engine feature, material/density/friction measurement, canonical/service change
or native0.5 adoption. Nominal ABS1050kg/m³ / friction0.5 remain unmeasured
assumptions. No force, grasp, clutch, hardware or general admission claim follows.
