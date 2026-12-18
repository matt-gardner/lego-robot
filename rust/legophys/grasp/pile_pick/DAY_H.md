# Daytime H trajectory collection

Use `helper/day/shard-h` and the absolute day-20261218/H destination. Do not run legacy shard scripts as standalone drivers; some still refer to the closed overnight run. Native wheel/robot are pinned by the original dense-four-s1750 identity receipt. The E data, other shards and accepted piles are read-only.

From this directory, in an isolated 3.12 venv with pinned runtime packages (see H/runtime_identity.json):

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LEGOPHYS_PROFILE=exact LEGOPHYS_STICK_R1=1
export H_BATCH_DEADLINE=$(date -d '+3 hours' +%s)
python -u day_h_lane.py 1710 4 0
```

Args: first accepted seed to consider (inclusive), max recordings per rotation, rotation ID. A successful GRASP may finish its derived PLACE at the batch boundary; they are serialized and tied to the same seed. A fresh rotation must start beyond the last processed seed; consult progress, do not overwrite existing rows. Excludes `(numeric seed, target index, command)` in overnight manifests. Pin this branch before running. A four-gate list and manifest/snapshot hash identify the original pile. Derive a new PLACE from a measured grip and freeze its goal before independently replaying its full grasp prefix from reset; never externally retarget or drop negatives.

Run `python -u day_h_evidence.py 4` in one additional bounded CPU lane for native exact replay and full energy diagnostics, measured native q/qdot, and prior (not future) applied controls. The `watch` subcommand is a lightweight bounded index and offline sidecar packer and performs no simulations. Keep disk reserve >=45 GiB. Keep checkouts until active workers have returned. Raw episodes and masks/references live only on the durable mounted H output. `phase_time.json` labels whole original input and evidence intervals without trimming. `render_refs.json` is private renderer metadata, not a public command image. `native_diagnostics.json` retains per-component window diagnostics and post-withdrawal signed support. Use `progress.json` for C-style counts, independent of trainer admission. VIEW is not physically confirmed until a separate worker validates actual wrist pixels. No inputs here have been rendered or trainer-tested.
