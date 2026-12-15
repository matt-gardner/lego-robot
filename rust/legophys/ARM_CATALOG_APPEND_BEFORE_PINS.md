# #266 pre-fix eight-tick guard pins (before any native tick)

Plan commit ed1ac36,
standalone test initialization d5aaf048edd9e548f703b557fdbc1de5cca2ab7b.
No production append/empty-boundary fix applied yet. BEFORE-only defaultOFF
cfg(test) empty-admission flag is disclosed in PLAN; it changes no actual
construction or World::step arithmetic and is absent from production binaries.

Actual before executable:
/workspace/lego-physics-arm-catalog-append-v1/rust/legophys/target-arm-catalog-append-v1/release/deps/legophys-265f62c15c41c368
SHA256230ef4f13f2ab07d364eb66b89968144f8658394c336be3ab2ce6f500a0161a3.
Checkout-specific target, scoped locked release featurespython --lib --no-run.
Initial standalone link failed on Python symbols; corrected with LOCAL
RUSTFLAGS='-C link-arg=/usr/lib/aarch64-linux-gnu/libpython3.12.so', unchanged
optimization/engine settings. No global config/env modification. Embed library
SHAd43d3827402a0958a0b787a47b01b3383f8f091e845ddc92bdf3fb53ef928172.
Use IDENTICAL flags for AFTER native guard; normal wheel omits embed flags.
Yolo commands.md absent/inapplicable; no full suite/environment install.

Ordinary fixture root:
/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/arm-catalog-append-001/fixture/
Its pins.json SHA5f324658b3492fd68bef854dd5bd16bec45166cec1691a51aafd61d87848f84a.
arm-no-free.xml SHA629d97f77ca9813d60b41ca360a3ff7b1d4a6772a3270651393ff93a5ebccb6c;
compiled-robot-only.json SHA6e0ee3aaec3f9897a7e0152d20db15bbb35b73afe03a51ec0a8c118c9614aadd.
No native World snapshots; freshly construct each side from SAME compiled JSON/XML.
Actual decoded dt=.0005s, q0all0,dq0, control=q0. Exactly8 World.step(1) calls
BEFORE and8 AFTER,16total. Eachtrajectory.004s; no warmup/bodyappend/pile/grasp.
Record initial+each of8 ticks, public physics fields+static state as typed hex.
Exact raw equality required, no tolerance/whitelist, no runtime-error retry.
The decoder capture used existing0.6.2actualnative SHA8f21bb71… with MuJoCo steps
forbidden; compile/FK only,0native/MJsteps during preparation. Mesh pins retained.

BEFORE exact command (after actual hash and exclusive STARTED marker):

```
ARM_APPEND_FIXTURE=/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/arm-catalog-append-001/fixture ARM_APPEND_OUTPUT=/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/arm-catalog-append-001/before/robot-only.jsonl /workspace/lego-physics-arm-catalog-append-v1/rust/legophys/target-arm-catalog-append-v1/release/deps/legophys-265f62c15c41c368 --exact pile::python::arm_catalog_append::arm_catalog_robot_only_bit_guard --ignored --nocapture --test-threads=1
```

Unexpected runtime/instrumentation error or bit mismatch:STOP/preservepartial,
no repeat. After proof, final actual wheel0.6.3 zero-step API/inertial checks and
handoff to dataworker. Original grasp-slip RED preserved, engineNOTqualified;
no collection/runtime adoption/collector pins/main push.
