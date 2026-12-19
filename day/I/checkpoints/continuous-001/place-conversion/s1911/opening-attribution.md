# s1911: the brick tipped and translated relative to the wrist during opening

Read only `episode.npz`, the frozen ordinary place command, the original 400 post-step rows of `opening_transfer.json`, the pre-open measurement and phase boundaries. Episode SHA `ee2245fa84a667121bac4ef05c9389b991dee6ca76b1c3aa96373b6266728648`. No extra physics or counterfactual. Run `day/I/opening_evidence.py <episode-dir>` for reproducible figures. This is the generator outcome; the already scheduled independent replay/energy/grounding checks are separate.

At 18.190 s the brick was 0.928 mm from goal, bottom gap 0.648 mm, intended face 0.327° off vertical, both jaws touching, zero signed table load. First positive table impulse at 18.356 s (tick 9178): 0.498× weight, jaw 4, XY error 1.711 mm. The target did not simply follow a translating wrist.

|Sustained crossing|Completed ticks|Seconds|Value before → after|
|---|---|---|---|
|5° off intended face|9314–9315|18.628–18.630|1.897° → 5.246°|
|2 mm XY error|9315–9316|18.630–18.632|1.825 → 2.020 mm|
|5 mm XY error|9321–9322|18.642–18.644|4.484 → 5.104 mm|
|10 mm XY tolerance|9329–9330|18.658–18.660|9.838 → 10.538 mm|

**Contact and signed load:** only jaw 4 detected at ticks 9184–9312; only moving jaw 5 at 9313–9317. Peak signed table vertical force over a 2 ms interval was 223.110× weight at 18.628 s, jaw 5 present. At the 2 mm crossing, jaw 5 was still present and signed load was 201.13→202.51×. Ticks 9318–9353 had no named jaw contact, including both the 5 and 10 mm crossings (zero signed table load at those crossings). Jaw 5 reappeared at 9354–9373; no jaw contact from 9374 to end of opening (9495). No other-piece overlap was reported in these rows. These contacts are native queries, not camera-bin unions; the table measurement is a signed vertical impulse divided by dt and target weight, not total per-finger force, a lateral force or a torque.

**Wrist versus brick:** of the six commanded joints only the opening jaw varied (33.0° range); setpoint constancy is not assumed to be actual rigidity. In 24 synchronized measured pose samples 18.200–18.968 s, the grasp site's maximum horizontal displacement from the first sample was 0.687 mm. Site offset and orientation are from the pinned robot. At the last sample actual brick ΔXY was (+3.336,+23.503) mm. Holding the initial brick-to-link-4 transform rigidly and applying measured link-4 translation *and rotation* predicts (−0.667,−0.052) mm. Residual (+4.003,+23.555) mm, relative rotation 158.396°. The brick did not remain rigid to moving link 5 either (final relative XY residual −4.257,−17.549 mm, link 5 rotation 29.416°). At 18.634 and 18.668 s, bracketing the 10 mm crossing, link-4-relative rotation increased 13.93°→87.42°; XY residual grew from (+0.307,+1.783) to (+2.892,+13.051) mm. There are no per-tick wrist poses in the opening trace; do not interpolate or assign exact finger contributions from those observations.

**Outcome and limits:** jaw/table interaction and a brief large upward impulse coincide with onset; the brick then moved off goal while neither jaw was touching at the measured 10 mm crossing. No attribution of the triggering lateral impulse or tipping torque to a particular finger, table friction or solver defect follows from these records. Withdrawal was executed 18.990–22.190 s, followed by a one-second jaw-free rest to 23.190 s. No measured rest translation or rotation. Final XY error 23.862 mm and signed-face error 158.198°: a released and stationary brick, but an unambiguous placement miss.
