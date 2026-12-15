# Priority #262 stage1 — runtime unclipped annular tubes shipped

Engine NOT fully qualified; original grasp-slip RED preserved. No collector pins,
collection/runtime adoption, global env install, clipping approximation or dynamics.
New owned worktree /workspace/lego-physics-catalog-annular-runtime-v1,
baseb51bd23f91d38687e6d7299ea503e15d258539be; stage1source
**ef92ba668b8d37e4885286cd35a6923aedb37dc6**. #261 packaging is paused per parent;
its completed run/audit/source remain in their separate worktree/artifact paths.

The existing source ALREADY had unconditional runtime annular_tube admission;
the older pinned runtime was the missing delivery. No gratuitous narrow rewrite.
This build adds optional end_clip_planes=[] compatibility, accepts absent clips,
and explicitly REJECTS nonempty clips ("never ignored") until stage2 implements
them. Existing cylinder and pose fields preserved; annular axis must be'+Z'.
No silent convex-hull/solid-cylinder replacement. Parent clarified that supplied
manifest mass/COM/fulltensor are authoritative; no clipped auto-mass is required
or permitted for runtime use. Loader checks protect provided inertials.

## Available NOW to catalog worker

Version **legophys0.6.1**, CPython3.12 Linuxaarch64:
`/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/catalog-annular-runtime-001/wheels/legophys-0.6.1-cp312-cp312-manylinux_2_35_aarch64.whl`
WheelSHA256e7f8f4a7779ed1cd83c66e55b7f9c6049a1752d60eb51a2da93946c8b815894e.
Actual non-test runtimeSO SHA256
5414785c1acc0aeb5f51ee169b1426f4f9ba2e4aeb634c0e027e3a34b6ddcfb2.
Unpacked for isolated PYTHONPATH use, no install:
`.../catalog-annular-runtime-001/unpacked/legophys/_native.cpython-312-aarch64-linux-gnu.so`.
Both catalog worker and coordinator received exact wheel/version/source/hashes
immediately after actual runtime checks, BEFORE stage2 or overlap work.
No clipped planes support or drop/stack success is claimed for this stage.

## Actual shipped-binary zero-step tests

`check_catalog_annular_runtime_v1.py` hashes the actual SO BEFORE import,
checks imported SO path/version, then uses NON-test World.from_catalog_part and
body_mass_properties. All7 basic candidates PASS admission and supplied mass,
COM and full-tensor readback:3003,3001,3004,3005,3022,3020,3024.
Largest observed arithmetic readback differences:2.1684e-19kg,1.0842e-19m,
2.6470e-23kgm² (not geometry-derived replacement). Actual cold annular query:
probe entirely inside the bore -> NO contacts; probe intersecting annular wall
-> contact depthproxy-.000699999213m. Cylinder compatibility verified by probe.
Absent/empty clips accepted; nonempty clip explicitly rejected. ZERO dynamics,
no drop/rest/stack, no native World snapshots constructed/restored.
Receipt `.../catalog-annular-runtime-001/runtime-zero-step.json`.

## PURE and build

Unique CARGO_TARGET_DIR rust/legophys/target-catalog-annular-runtime-v1.
Maturin1.12.6 locked release build with existing Linux Python3.12 venv and
featurespython PASS (no env sync/install); output wheel above. Scoped locked
release --featurespython --lib --no-run PASS. Actual native PURE executableSHA
c9c9d755a25b552f7edefa283c44a5d36e79d500297ed60765858c3da6003e7c
checked BEFORE execution. Only catalog::runtime_annular_tests::pure_ ran:
2PASS/93filtered,0s; no full suite. Tests prove supplied mass/COM/inverse FULL
inertia formula BIT-EXACT internally (after JSON parse and declared SI->native
conversion), no auto-derived shape mass. Invalid dimensions/axis/nonempty clips
reject. Existing inertial/dry-friction diagnostic warnings and unused futureclip
fields noted; no errors. Yolo commands.md absent/inapplicable.

Stage2 must implement 1–2 BODY-frame outward-unit halfspaces dot(n,p)<=offset_m,
including actual cut face AND bore narrow phase, with no silent normal/pose
misinterpretation. Supplied inertials remain authoritative, no auto-derived
clipped mass. Then stage3 separately freezes a bounded Rust-only compound overlap
drop/rest check. No MuJoCo pile/stability authority or collection adoption.
