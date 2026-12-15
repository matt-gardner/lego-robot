# #262 stage2: clipped native round primitives, no auto-derived mass

Parent approved end_clip_planes for BOTH annular_tube and cylinder. The same
BODY-frame contract applies: zero/one/two {normal:[nx,ny,nz],offset_m} entries,
unit outward normals, material retained where dot(n,p)<=offset. Primitive pose
and Z-axis convention are unchanged. Planes transform explicitly into each
Parry Y-axis leaf: nLocal=R^-1*nBody, dLocal=1000*dBody-nBody.dot(tLeaf_mm).
Empty/missing clips keep the old path. Nonempty clips are NEVER ignored.

## Geometry representation

Keep curved cylinders, do not polygonize them. Broad phase still uses the
containing cylinder; explicit per-leaf metadata controls the actual narrow
material. For clipped solid cylinders use exact convex support of a bounded
cylinder intersected with halfspaces. A linear objective's possible maximizing
strata are three linear planes, curved cylinder plus two planes, or curved
cylinder plus one plane. Enumerate these analytic candidates, retaining exact
circle/plane intersections and the single-plane curve optimizer. All selected
points must satisfy every halfspace. The radial quadratic uses stable roots;
roundoff acceptance is fixed from f64 machine epsilon and coordinate magnitude,
not fitted to a trajectory or a tolerance sweep.

For annular tubes, retain explicit bore subtraction using the existing union
of bore-tangent convex caps. Intersect EACH cap with the true end planes before
GJK/EPA, including both operands when both have annular/clipped material.
Actual cut faces can therefore create contacts; this is NOT deletion of old
outer-cylinder witnesses. Seed material caps with actual support strata and a
radial recession witness, so a thin retained crescent is not declared empty
merely because a fixed initial angular grid misses it. The original annular
finite-search refinement style and f32 collision-query precision remain: these
are geometric proxies, NOT certified global distances or force calibration.
Clipped solid cylinders never receive an inferred bore.

The metadata now carries radii plus optional per-leaf clips, including clips on
solid cylinders with NO radius entry. Existing empty/unclipped material paths
retain their arithmetic; five existing cold annular regressions pass. Contact
telemetry labels the new path native-clipped-round-support. All catalog leaves
remain native convex/support-map leaves at the broad boundary; static polyhedral
producers reject cylindrical leaves and yield to this explicit narrow path.

## Wellformedness and inertials

Reject nonfinite/nonunit planes, >2 clips, empty/zero-volume intersections.
Sequential minimum-support tests check strict remaining convex volume. With at
most2 radial halfspaces a nonzero radial recession direction exists, so any
positive-volume clipped cylinder still reaches its outer radius and retains
annular material when0<inner<outer. Check DECLARED f64 SI dimensions as well as
native f32 bounds: rounding a nominal end must not invent a microscopic sliver
at an exactly-empty clip. An initial PURE caught that issue; validation was fixed
at the declared geometry, not by relaxing a solver or changing the clip plane.

Manifest mass/COM/principal axes+diagonal (full tensor) are authoritative.
No clipped geometric auto-mass is computed or used. The old internal auto-mass
helper explicitly refuses clipped material instead of returning an unclipped
estimate. Loader PURE checks compare actual stored inverse mass/COM/inverse full
inertia BIT-EXACT with the supplied-data formula and check clipped/unclipped
loads retain those same inertials. BODY-frame translation/rotation is separately
checked, including a rotated solid pin.

## Checks and boundaries

Pre-wheel native PURE/cold geometry:4 new support/narrow tests (cut face,
removed volume,bore,both clipped operands,solid pin),3 loader/inertial/schema
checks,5 prior annular checks =12PASS, ZERO integration steps. Actual wheel
runtime checks will be recorded separately before handoff. Version0.6.2 isolates
this protocol change; old native World snapshots may NOT load with the new
binary. Collector pins/runtime adoption untouched; original grasp-slip RED
preserved and engine NOT fully qualified. No MuJoCo dynamics/render/GPU.

Parent's next order after stage2 handoff is #266 arm+catalog append fix BEFORE
the separately bounded overlapping-compound drop/rest check. No drop/rest
success or overlapping-child union guarantee is claimed by this component slice.
