# 3045: genuine3D convex-corner roof, not a one-axis slope

The actual3045 Double Convex requires an X-dependent roof and a Z-dependent
roof meeting along a diagonal. A one-dimensional section sweep, a filled
bounding box/hull or a manually widened tube cannot preserve it.

## Exact source geometry and reusable core

In original LDU, the outer bounded halfspace cell is:

* X∈[-10,30], Y∈[0,24], Z∈[-30,10];
* Y≥X-10 and Y≥-Z-10, i.e. `Y≥max(0,X-10,-Z-10)`.

Its real open void is:

* X∈[-6,26], Y∈[4,24], Z∈[-26,6];
* Y≥X-6 and Y≥-Z-6, i.e. `Y≥max(4,X-6,-Z-6)`.

One actual16-facet annular support (outer radius8 / bore radius6) is centred
at X=10,Z=-10 and reaches Y=24. It joins THREE ceiling regions. One real top
stud remains at X=Z=0. All288 original source triangles must remain explained.

`bounded_halfspace_cell` builds the exact convex polytope from an explicit box
operand and rational cuts. The box is never a filled-part fallback or admission
criterion. Material cells subtract the actual void and retain the actual
source-faceted tube. The resulting candidate is24 compact disjoint cells.

Contact-region domains are **derived from the source void halfspaces**: each
ceiling plane's height must dominate every other affine height function, inside
the actual void's XZ bounds. This produces the flat region, X-dependent region
and Z-dependent region, including the X+Z diagonal. They are not a filename-
selected quadrant mask or a Z-only profile. Original face/plane coverage,
actual contact footprints, independent closure/moments and all-axis sections
remain mandatory.

Source line-only edge transforms contain literal0.707. Those are retained and
hash-guarded; they are not snapped to0.7071 or substituted for the actual source
cylinder facets. Unknown/changed/shadowed descendants, including edge children,
remain fail-closed. BFC inversion is winding, not an arbitrary Boolean operator.

## Independent controls before native work

* Independently hand-enumerated eight-face outer and inner CAD boundaries,
  plus three actual polygonal tube sectors (flat90°, right135°, front135°)
  and the source-faceted stud; no candidate clipping/hull/decoder call.
* Signed source volume, COM and **all three nonzero tensor cross terms** versus
  disjoint-cell integration; genuine asymmetry is not diagonalized away.
*26 material/air witnesses and all three bounded exact material-section axes.
* Mutations reject either omitted roof, filled/narrowed bore, decimal-shifted
  support, missing stud and every newly introduced descendant/root/line mutation.
* Regression-only retention keeps all37 prior slope proof members' exact cells
  and inertials. No existing root acquires runtime certification from this work.

Full SI bounds remain `[[-.004,-.012,-.0096],[.012,.004,.0016]]`; the origin is
not recentered. Full-bounds placement and explicit COM/full tensor are required.

**154 focused controls passed, zero skips (101.60s), before a native trial.**

## Actual bounded original0.4 result

Source checkpoint `ab3a333` was independently staged in
`DATA/outputs/rust-catalog-v2/slope-source-core-016`. The actual3045 original0.4
import, mass/COM/full non-diagonal tensor, full-bounds placement,4mm/3s upright
drop and <=500-cell preview then passed in `slope-release-017` (3.09s staging).
The read-only `checkpoint-slope-3045.json` audit pins all source/producer/
asset/native/preview fields, SHA256
`431978d4372239453c77e658db1143090727935dcbb9adf2d71c8629ee07b78d`.
Native binary remains
`a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177`.
Terminal table gap was **-4.99961861690542µm**.
`DATA` means `/mnt/dockyard/lego-robot-data`.

This adds one actual canonical-XML body qualified solely from its own source,
not another source-only runtime ID. Source-only72checked/79Rust-requested stages,
1528proof members and1456individuallyuntested therefore remain unchanged.

Source/geometry proof and this one actual runtime result remain distinct.
Nominal ABS1050kg/m³ and friction0.5 remain unmeasured assumptions. This requires
no new engine feature, material policy, service activation, canonical rewrite
or native0.5 adoption. The upright tabletop result grants no force, grasp,
clutch, hardware or general admission claim.
