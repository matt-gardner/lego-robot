# Minifig torso (973 family) — 4-clip design, pending #282

Status: design only. Blocked on an engine release that has #282 (up to 4
end_clip_planes on annular_tube/cylinder). legophys 0.6.6 does not include it.

## Measured alternative (rejected)
`bsp_bodies` (solid BSP on face planes) is exact for 973 (0.26/0.26 mm) but needs
129 hulls, because each socket and neck facet plane cuts the whole body. That
breaks the simplicity rule. Commit 8c31bcd.

## Design
Source facts (parts/s/973s01.dat): tapered side faces with normals
(±0.99, 0, ±0.17), front and back faces at y = ±4 mm, top at z = 0, bottom at
z = −12.8 mm. Arm sockets are blind round holes, r = 5 LDU (2 mm) and 2 LDU
(0.8 mm) deep, on tilted axes (columns (0.85, 4.925, 0) and (1.97, −0.34, 0)),
centred at about (±13.56, 9.22) LDU. The neck is a 4-4cyli/disc feature,
r = 6 LDU.

1. Filled body. Take the torso with each socket replaced by a square prism of
   half-width s = r_o/√2 along the socket axis, from the socket floor to the
   side face. Then convert it with the existing prism/grid path. With no round
   holes, the outline is polyhedral, so expect about 6–10 hulls.
2. One clipped annular_tube per socket: axis = socket axis, inner radius
   r_i = 2 mm, outer radius r_o = 4.24 mm (it must cover the square prism's
   corners). It runs axially from the socket floor to just past the side face.
   Clip planes (BODY frame, keep n·p ≤ offset): the side face, front y = 4,
   back y = −4 and top z = 0. That is exactly 4 planes. Bottom is not needed
   because the socket centre sits 3.7 mm below the top and well above the
   bottom.
3. Union: (filled body minus prism) ∪ tube = torso exactly, apart from facet
   chords. The 16-segment socket is within the 0.046 mm sagitta, well under the
   0.35 mm tolerance.
4. Neck: same pattern. If the neck is a solid pin, it becomes a native cylinder.
   If it is a hole, it becomes a clipped tube.

Expected total: about 10 hulls + 2 tubes + neck, versus 129 with BSP.

## Checks before admission
- Annulus feasibility: every tube keeps wall material, as the loader checks.
- Fidelity < 0.35 mm both ways; analytic mass within 0.1% of the voxel grid.
- Exploded view of 973 plus two prints, then the reference-set regression check.
