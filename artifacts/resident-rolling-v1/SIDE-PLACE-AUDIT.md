# Read-only audit: two legacy PLACE originals

**Disposition: confirmed behavior; previous applied action history unavailable in the inspected artifacts.** No trainer or collector change. No replay generated, no state interpolated, no nominal targets substituted.

| Original (`outputs/side1723/`) | Recording SHA-256 | Requested native ticks × joints | Measured joint observations | 16 / 17-tick intervals |
|---|---|---:|---:|---:|
| `s1725/bat55_easy.npz` | `ceacd8a5c00ab730fc4536e0f1273411eb69a517c18afc805f9511ec84119448` | 10100 × 6 | 607 | 202 / 404 |
| `s1723t109/place_seated.npz` | `29bd012177cdd5dbaf5d5ed1ef3d7fded15afedf49ac97d3aeeb19f3f8c666b9` | 10250 × 6 | 616 | 205 / 410 |

`t / 0.002` maps exactly (numerical tolerance 1e-8 seconds) to strictly increasing observation ticks, from tick 0 through the final native tick in both. The first nonreset observations therefore require the six **applied** setpoints at indices 16, 33, 49, 66, …, respectively. Neither recording contains this signal at native or camera rate. Both do contain measured `q`, `links`, `bodies`, timestamps, nominal `cmd`, phase, contact, and task metadata. The limit is not alignment, missing pixels, or a historical admission flag.

The original replay receipts pin planner `a3fdb98efba183e6033f242004d8521ad010094e`. Its `rust/legophys/grasp/pile_pick/pp_record.py` lines 17–23 call `control(ff(world, self.cmd))` but append `self.cmd.copy()`, and lines 592–594 serialize that log as `cmd`. It is not the applied setpoint. Both replay receipts verify 0 component deviation for observed body, link and joint poses over all frames, but publish only checks/aggregates, not numerical applied controls. The energy/outcome/goal evidence and renders likewise are not per-tick servo history. `bat55_easy.npz.jaw.npy` is a 1,550-entry phase/grip/link/jaw-height diagnostic, **not** an N×6 control trace (original recorder line 231; header/opcode inspection without executing pickle). `place_seated` has no jaw sidecar.

Lookup covered both original directories, the full `side1723` sidecar tree, SHA mentions in `entity-recording-inventory-20261219-b`, `entity-campaign-sources-20261219-b`, day and overnight packet roots; exact-size NPZ candidates under those roots, `dense-four-s1750`, `entity-*`, `original-entity-real-*` and `dense-pick`. Only the two original files matched their respective sizes. The only causal/applied/proprio files found anywhere under `side1723` are under `s1727/base82_export_v1` and bind a *different* GRASP SHA (`266553b6…`). No trace may be borrowed across those recordings. This is a bounded search of the mounted artifacts, not proof that no separate backup exists.

Reproduce the read-only array/receipt/header inspection with `python scripts/audit_side_place_history.py /mnt/dockyard/lego-robot-data/outputs` (NumPy). A later original-SHA-bound export of the actual previous applied setpoints would change this disposition. Until then keep both recordings in the evidence catalog, not the current action-history training input.
