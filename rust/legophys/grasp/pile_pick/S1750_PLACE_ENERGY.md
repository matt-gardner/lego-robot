# s1750 PLACE: why the five close/lift energy flags remain

**Conclusion.** The pile lost mechanical energy in every flagged 100 ms bin. However, the recorded jaws did not supply enough positive mechanical work to explain away the flags: their net estimated work out of the arm was negative in each bin. The small excess is localized mainly at nominally passive contacts under load, not an unexplained increase of the target’s KE, nor pose projection. The accounting locates the work; this one trajectory does not establish which solver decision caused it.

**Replay evidence:** One instrumented replay ran all 9,100 original controls. All 547 recorded body, quaternion, joint and arm-link frames were bit-identical, including the terminal frame at 18.2 s. Passive capture covered 250 ticks (5.6–6.1 s); archive SHA-256 `897aebfff3bb9e1a41a0544d88ad6d8588af454fd2cc168c6fef74a9ebaee670`.

## Unchanged original gate (µJ)

| Time (s) | Phase | Pile ΔE | Original W_arm | ΔE − W_arm | Static rows | Pile-pile net | PE drift + gravity work | Jaw-side work out¹ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 5.6–5.7 | close | −2.123 | −5.549 | **+3.427** | +3.318 | +0.545 | −0.437 | −9.357 |
| 5.7–5.8 | close | −0.098 | −1.631 | **+1.533** | +1.064 | +0.836 | −0.366 | −1.660 |
| 5.8–5.9 | lift | −0.284 | −2.919 | **+2.635** | +1.811 | +1.415 | −0.591 | −3.755 |
| 5.9–6.0 | lift | −2.653 | −4.461 | **+1.808** | +0.871 | +1.274 | −0.337 | −6.907 |
| 6.0–6.1 | lift | −1.154 | −2.798 | **+1.644** | +1.260 | +1.459 | −1.075 | −2.151 |
| **Total** | | **−6.311** | **−17.358** | **+11.047** | **+8.324** | **+5.529** | **−2.806** | **−23.831** |

All rows use the original tick-average pile velocity convention except the independent jaw-side check¹. Projection work is **0** for these bins; the remaining signed KE closure discrepancy totals **+0.000073 µJ**. The five +1 µJ flags reproduce within 3×10⁻¹¹ µJ apiece. Do not waive them based on the negative whole-run total.

## Why a stage-midpoint jaw work of +2.407 mJ is not actuator energy

Each 2 ms tick contains four 0.5 ms substeps. Contact impulses paired with velocity immediately before/after their solve yield pile-side arm-row work of +2,407.274 µJ, unlike the tick-average −17.358 µJ. Moving jaw 5 on **neighbor 42 (`6205`)** accounts for +2,349.473 µJ; the target is **84 (`3622px4`)**, not 42. The downward vertical impulse on 42 is −0.964915 N·s. The pre-solve velocity already includes this substep’s gravity kick: its half-kick alone contributes +2,366.454 µJ to the midpoint estimate. Removing just that known timing term leaves −16.981 µJ, almost the original −17.034 µJ. Opposed contact forces in a barely moving pile magnify the sampling difference. Summed stage balance: W_arm +2,407.274, W_static −4,996.335, pair net +5.159, integrated PE drift plus gravity +2,577.590, projection 0, closure +0.000073 µJ. The large cancelling terms are not macroscopic motion or useful actuator work.

## Independent displacement check: what the jaws actually did

¹ For each substep, use the actual arm joint poses and native FK to carry the contact point rigidly with the jaw. Dot its displacement with row impulse/h, adding the pure couple times angular displacement/h. This is a **discrete** mechanical work estimate, not the original gate or a hardware force measurement. FK link origins match the ledger moment references within 3.2×10⁻¹⁷ m. No nonzero arm-position corrections were recorded. The gripper angle varied by only 3.21×10⁻⁶ rad across the flagged tick endpoints: these are late close/early lift under load, not the earlier closing stroke. Estimated gripper-motor torque times joint displacement totals −1.299 µJ, distinct from work at the contacts.

On target 84 the fixed jaw delivers +179.416 µJ and the moving jaw −181.184 µJ; they nearly cancel. Moving jaw on 42 delivers −22.530 µJ and fixed jaw on plate 87 delivers +0.467 µJ. Total jaw-side delivery **−23.831 µJ**. The pile lost only 6.311 µJ, leaving **+17.520 µJ** relative to that estimate. Reconcile this using pile velocities actually used to advance poses:

- Arm-to-pile interface imbalance: **+6.519 µJ** = pile-side path work −17.312 minus jaw-side delivery −23.831.
- Static support rows: **+5.837 µJ net**. Static support against body 4 (`4864ap10`) contributes +8.280 µJ before offsets from other bodies.
- Pile-pile rows: **+5.422 µJ net**. Body 4 against 23 (`3297p01`) contributes +8.867 µJ on the motion-based balance; the stage midpoint gives +8.805 µJ, of which +8.641 µJ is normal work. Equal/opposite gravity-kick terms cancel for this pair; its positive work is not explained by the jaw-row sampling change. Its force-bearing row gaps range from about −11.3 to +5.0 µm.
- Pose projection **0**; residual **−0.259 µJ** with this path-work convention (not a positive hidden source).

**Evidence:** `place84-attribution/` under the original shared `dense-four-s1750` folder: `meta.json`, `replay.json`, the hashed 250-tick archive `windows.pickle.gz`, `decomposition.json` (per bin/tick/body/pair), `contact_detail.json`, `jaw_motion_work.json`, `drift_balance.json`. No dropped ledger rows or untagged fallback endpoints. The unexported arm bias/gravity/Coriolis split prevents an exact component-by-component articulated motor energy balance; it does not prevent the pile-row or observed-motion checks above. Original recording, command thresholds and diagnostic receipts remain unchanged.
