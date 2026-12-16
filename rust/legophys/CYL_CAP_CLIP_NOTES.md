# cyl-cap-clip (helper/physics-a): notes

The change: `face_clip::face()` now also accepts a cylinder cap. It uses parry's
4 cap points, which all lie on the true rim. Before this, a flat disc resting on
a hull face with more than 4 vertices kept a single rim row. The s637 u9386 base
disc on 3497 then pivoted about that row and sank 1.6 mm.
Regression test: `face_clip::tests::many_vertex_hull_face_supports_cylinder_cap`.

## Open notes (not pursued)

- **Fast-spinning cylinder witnesses (unconfirmed).** s1005 bar 30374 was
  replayed from recorded frame 56, with velocities estimated from frames 34 ms
  apart, so the 160-300 rad/s spin may be an artefact of that estimate. In that
  replay the persistent table rows trail along the rolling bar and its origin
  dips to -1.4 mm before recovering. The replay is identical on 267dafb, so this
  is not caused by this change. Evidence:
  `outputs/physics-a-wheels/cyl-cap-clip/s1005/`.
- **s1005 failure on this branch.** The bar rolls off the table edge (table-rim
  question pending with Matt; no change made for it). Pass-rate sweep over
  seeds 1005-1024 is in `outputs/physics-a-wheels/cyl-cap-clip/sweep_*.txt`.
