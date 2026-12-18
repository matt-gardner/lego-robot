# Direct dense-pile commands, seed 1723

Case artifacts: `/mnt/dockyard/lego-robot-data/outputs/side1723/`. Original pile is `piles-rust-v13-0616-list26/batch_1710-1749/seed_01723/pile_0001` (final four-gate accepted list). Fresh original pile for every command, including both yellow attempts; no modified part poses beyond a rigid pile+rim transform. Exact profile R1, ec70a6fd candidate wheel, SHA256 `284581ad2ada2ae0dd1a5f3cc214784ffa54827513f9a55622160073c0b92644`, native `ca0b69a5dedae1eed54a321e10eb8c156321d976acf3bacc461544941538e042`, measured-servo robot `6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176`, 2 ms. Real SO-101 servo commands and contacts; MuJoCo used only for rasterization. Per-command plan/env in shared receipts records full precision transform. No collection/training.

## Arch, body 109 / 92950

- `s1723t109/grasp.mp4`: +41.64 mm first lift, +51.36 mm at end; drift 0.000000667 mm over terminal hold. 49.9° seating during close, then ≤0.017 mm and 0.269° relative motion through lift. Max other-body translation 0.0171 mm. Only precontact partner was blue 72, which supported the arch, not the reverse.
- `s1723t109/place_seated.mp4`: the default controller aborted due to seating rotation, so a separate run disabled that command-stage abort (not physics). Transport, release at XY [0.2443,0.0889] m, 1.21 mm final error; at rest after arm retract. `.replay.json`: zero deviation across 334/334 and 616/616 recorded frames, all link/part poses and joints. `.energy.json`: whole/hold(or transport/place) net energy minus arm work −43.175/−0.000257 and −79.856/−0.13110 µJ respectively. Whole system gates pass, strict per-static work gates fail (up to +0.1313 µJ), rows tick-averaged; do not claim all ledger checks passed.

## Yellow car base, body 23 / 803

- Identified by segmentation (`s1723t109/yellow-id.png`); tan 1×8 above = body 59. Load probe on the original intact pile: yellow pushes upward on tan 59 by 0.0168 N, and on windscreen 54 by 0.219 N; 54 supports blue plate 72 by 0.292 N. Blue is not a direct 23 contact. These are averages over 0.4–0.5 s of settled precontact native impulse ledger at triage placement; not a claim that all load comes from the blue plate.
- `s1723t23/end_attempt.mp4`: end pinch failed; +0.607 mm at lift, 59 neighbors >1 mm final (max 23.36 mm). `wide_v1.mp4`: across 32 mm exposed section, −0.208 mm lift, 22 neighbors >1 mm final (max 34.19 mm). Both ended empty. Switched to the requested 1×8 rather than moving the chassis out by hand.

## Requested tan 1×8, body 59 / 925p0h

Under `s1723t59/`, `tan` is an invalid miss: the initial rigid placement caused up to 97.6 mm pre-approach neighbour displacement; the pickup consequently targeted stale coordinates. `tan_outer` starts still (largest change ~0.000003 mm through settling), but the arm collides with neighbours on approach (body 123 reaches 108.1 mm displacement). The target ended the lift 2.75 mm lower rather than held. Neither recording is a successful extraction. An independently planned end-on sidewall approach is being evaluated, with no change to the original pile.

## Other examined cases

Handle plate 2540, seed 1728 body 55: empty lift, −0.353 mm. Hollow panel 2362b, seed 1727 body 104: empty lift, +0.0004 mm. Slope 3037p10, seed 1725 body 77: lifted 43.9 mm but did not reach destination (110.4 mm miss). Plans and original recordings and phase measurements for these attempts are in the identically named case directories under the artifact root. Seed 1723 bracket 30250p01, body 98, directly supported 117/912; default local-section planner returned no feasible pose after 105 placements (not a proof of physical impossibility).
