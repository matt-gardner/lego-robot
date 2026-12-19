# H pickup repair: same target, one controlled trial

The recorder used to take the first IK-reachable wrist heading. On seed 1950 that heading steered moving jaw 5 into neighboring brick #68 during descent. The target (#34, `3003p13`) barely moved vertically. The repair (`e0e478a`) checks sampled robot-link geometry through approach, descent and closing, searches alternate headings and rigid placements, and can consider another target **before** freezing a new production command. A sampled clearance flag is a planning hint, not proof of contact, grasp success, or impossibility. Some historically successful routes also triggered the conservative screen.

## Controlled result

The trial used exactly the original target, base placement and frozen goal; it did not use another target or move the pile. The report verified matching initial pile/arm observations through settling. Only the selected approach changed, from −41.19° to −131.19°. The original pickup grade was not edited.

| Measurement | Original | Repaired trial |
|---|---:|---:|
| Pickup verdict | FAIL | PASS |
| Target lift | −0.0012 mm | 44.1244 mm |
| Neighbor contact before closing | 24 affected observation intervals in approach/descent | 0 native ticks |
| Bilateral target contact during final hold | No hold reached | 500/500 consecutive ticks (1 s) |
| Clearance above pile during hold | No hold reached | 32.32 mm |

Observation intervals and native ticks are not interchangeable. The two-jaw values are same-tick contacts, not force measurements. This single paired result shows recovery on **this target**; it does not establish a population success rate or test release. No PLACE, replay/energy pass, training admission or quota credit is claimed. Bulk generation, the serial verifier and the cron remain stopped.

## Evidence and read-only reproduction

Paths below are relative to `/mnt/dockyard/lego-robot-data/outputs/`:

- Original: `day-20261218/H-continuous-001/H-c001-1950-grasp/episode.npz`, SHA256 `ad55ac3bb67f3d9b6f22ca50c9bb2a3b91eff05dd9905d4df1b8dc30f7aa0756`.
- Trial: `h-route-repair-validation-v1/Hprep-place-control-1950/episode.npz`, SHA256 `bf123fa4994275bcdee0d789efd681f476485fc49ab464207d379ad947cda696`.
- Same trial directory: `trial.json` (pins and harness commit), `generation.log`, and `comparison.json` (SHA256 `1c1f1ec4db31d53d7e786dfde1659198dee50e6cfda022288d4cabc7d9348b33`).

To inspect the result without running physics, pass the trial `episode.npz` to `h_route_same_target_report.py`. Do not rerun `h_route_one_trial.py`; the bounded trial has already completed. The pickup trial ended at the hold. A separate controlled continuation subsequently tested placement on this same scene.

## Fixed-goal continuation: physical outcome and original grade

All 316 archived observations matched through reconstruction of the 5,250-tick pickup. From that handoff, the robot issued 5,625 new control ticks using the +38° approach without changing the original destination (181.9, −105.0 mm) or +Z face. It opened and withdrew; the brick rested 4.47 mm from the goal, tilted 0.014° from upright, and showed no measured translation or rotation during the one-second rest. Static support exerted a net upward impulse of 0.014166 N·s across 500 rest ticks.

The original v3 **FAIL** is preserved: its terminal geometric table-contact query was false. The prospective v4 support test (`c1f0ffe`) accepts the saved signed-load evidence offline, without changing that grade. The continuation has zero quota credit, no independent suffix replay or strict energy verdict, and no training admission. Neither trial establishes a population success rate.

Evidence: `h-route-repair-validation-v1/original-goal-place-v1/{frozen_task.json,prefix_exact.json,support.json,result.json,continuation.npz}`. SHA256: `result.json` `e0dc107ab4604a94458fc6cf28b2fdbcf7d8ab563b717f93bc08b9cb58f8cd7b`; `continuation.npz` `aea67899cc3ffa044ad5ac0b6425c6dab26df38a61409fd42eda6a3656621b0e`. Inspect these files rather than rerunning the continuation.
