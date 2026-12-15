# F1 FIRST — one-box11036 rocking, pinned RED before producing-layer fix

Latest parent priority is F1, then F3tube, F2impact-tunnelling, F4load-sinking;
new shapes and arm/#261 work are parked. Original grasp-slip RED preserved;
engine NOT fully qualified. NO MuJoCo dynamics/stability authority or production
fallback, collection/pin changes, main push, solver/settings/geometry shortcuts.

New owned worktree /workspace/lego-physics-pile-rocking-f1,
basebb3a93c318e755ae13b5519f679d5e17436930c0 (shipped append wheel0.6.3).
Only rust/legophys/** and docs/legophys.md edited. Future native builds MUST use
checkout-specific target-pile-rocking-f1 and hash actual executable before run.
The RED intentionally tests the already-shipped immutable0.6.3wheel, not another
checkout's build directory or a claimed new candidate. Its sourcee018a697 is
physics-identical to basebb3a93c (only a verification script differs).

## Exact inputs, no approximated chat pose

Repro /mnt/dockyard/lego-robot-data/outputs/pile-jitter-repro-002/repro.json,
SHA36992bcd46d24a0d87d8df2fa070fab7d5ec6f18836dbebc75ed770a26b52f29.
Select ONLY part11036 row. Manifest path
.../outputs/rust-catalog-v2/pile-eligible-277/manifests/11036.json,
SHAa1aef4381842e56d279260e8d597960fb20d63cf738d1939da5efa9383a3e621.
Exactly one box half(.026,.020,.0008)m, child pose(0,0,-.0008)m, identityrotation.
Mass.003494400000000001kg and full explicit manifest COM/inertia unchanged.
Initial bodyxyz=(0,0,-.00193066316030185)m;
wxyz=(.0010079119431124696,-.613481959961645,-.7897069294257876,.0013544489756627002).
Use actual manifest/file bytes and exact numeric repro row, not rounded messages.
One native body/table only, NO arm/other parts/neighbours. Native benchmarktable
is existing z=-.003m top (cuboid half.4,.4,.01m,centerz-.013m), gravity-9.81z,
dt.002s unchanged. Existing bodyfriction.5/table1 and actual MAX law unchanged.
Keep all original contact slop, restitution behaviour, iterations/tolerance,
friction anchors, warm starts, geometry and inertials; do not make a pass by tuning.

## Bounded initial RED capture

ONE freshly constructed World.from_catalog_part, EXACT3000 native steps=6s,
initial+each integrated pose/rate observed. No warmup, off-ledger prefix, snapshots,
parameter/timestep/control sweep, re-restoration or automatic retry. Reconcile
owned jobs first and pin actual runtimeSO SHA before import/execution:
.../physics-reference-suite-v1/arm-catalog-append-001/unpacked/legophys/_native.cpython-312-aarch64-linux-gnu.so
SHA6d67aa3e3e88c1d33f541a1aa0f53f40f8812a500cd2e958e14f544fdb39576c.

Use the existing defaultOFF passive impulse ledger, enabled observationally for
this run. Capture actual per-tick cached PRE-integration contact witnesses,
normals, signedgaps, eligibility, finalimpulses and producer IDs; lastnative
interval gravity/impulses/posecorrections and post-tick state. No detached solver
or extra geometry/dynamics path. Ledger is model-only, NOT force certification.
Trace cap64MiB, exclusive STARTED/raw/result files; any unexpectedruntime/error,
nonfinite/drop/overflow/cap violation ->STOP/preservepartial, no automaticretry.
0MuJoCo imports/dynamics, no rendering/GPU. A setup mode may construct/read the
world at0ticks, not a physical warmup. No controls/broadpile runs in this phase.

Settlement stays EXACT configure_settlement(1s,max_motion1e-4m),criterion='path'.
Predeclared focused GREEN checks (not changed engine gates): finite; samepath
settled; final1s maximum COMspeed<=1e-4m/s, maximumspinspeed<=.003rad/s (~.1mm/s
at3.28cm support radius); terminal cold overlap proxy<=1e-5m (numerical contact
slop5um plus roundoff allowance, NOT zero-penetration certification). Record
all metrics even if failure; do NOT loosen bounds. Expected RED rocking has
path~.011m/1s and rad/s-scale alternating spin. If not reproduced, report that
fact and stop rather than hunt a different pose.

## Diagnosis/candidate boundary

Read raw evidence first: edge/face contact geometry, normal consistency,
persistence/warm mapping, actual impulse/moment and positional-correction energy.
Trace is NOT a force certificate or proof of a suspected producing cause.
No codefix selected before evidence. PURE/numeric tests around actual producing
code may isolate a cause without new World steps. Freeze ONE focused candidate
and exact GREEN/control counts before any further physical run. No fullpile
reruns or new shape work until the verified minimal fix is shipped to workers.
All prior REDs, committed binaries, checkpoints and peer repros remain intact.
