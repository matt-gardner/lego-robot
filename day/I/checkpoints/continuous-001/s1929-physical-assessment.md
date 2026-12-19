# Seed 1929, body 52: observed placement versus recorded legacy grade

Status as of 2026-12-19 05:35 UTC. Read-only interpretation, not a new command, label, grade, or energy approval. The emitted public command phrase on the original row is `place`, accompanied by the initially marked object and destination. The initial 41.379° pile lean is a measurement, not an instruction. Both manifest grades remain `placed=false`.

| Recording | What the brick did | Independent state |
|---|---|---|
| `I00087-s1929-b52-held-place` | Started release 1.659 mm from goal with the intended face 24.59° off level; tipped and settled 11.476 mm from goal, on a different face (90.003° error). A positional/landing miss as observed. | Full 13,440-tick bit-exact replay; table carried full weight throughout 500 terminal ticks after withdrawal. |
| `Iab1929v3-s1929-b52-held-place` | Same 5,550-tick pickup and frozen XY. At release, 1.375 mm XY error, face 0.231° off level, both jaws present. After opening and withdrawal: 1.394 mm from goal on the intended level face (0.00054° error), with no measured displacement during recorded final rest. A stable-looking, on-target placement in the generator trace. | Pickup prefix exact. Independent full replay and final signed rest support still pending at this snapshot; not yet independently verified. |

The legacy evaluator `tilt <= 5° OR (initial_up_face_tilt < 10° AND final_up_face_tilt <= 5°)` fails v3 because leveling changed the initial lean by 41.379°. It is not evidence that the actual user asked for that lean or that the brick missed the destination. Historical episode SHA-256: v3 `3dfb7a0bf4e596812e71a616a4a3f24d9a59a82a247c435f24a2c64856dc3cfa`. Neither historical result is scored under a new rule retroactively.

For **future ordinary** non-paired continuous-run PLACE launches, commit `ac781ed` declares a stable, reachable signed resting face and XY before carry, then grades face-to-level, XY, jaw clearance, withdrawal and measured contiguous rest. Signed replay support and behavior remain distinct from energy qualification and image grounding. The previously queued opt-in trial retains its separate rule ID and ledger.
