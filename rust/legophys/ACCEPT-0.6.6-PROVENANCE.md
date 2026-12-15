# legophys 0.6.6 acceptance provenance

**Source:** commit `607c3ccc799245d82e0ae3879c17f58bc818931d`, branch `helper/physics-a/legophys-0.6.6`.

## Wheel under test
- Wheel: `legophys-0.6.6-cp312-cp312-manylinux_2_35_aarch64.whl`, sha256 `1f5a9ac9902a88060d28a9968f85c5f8d8737b78f8439b314e47e05daf527797`.
- Native `_native.cpython-312-aarch64-linux-gnu.so`: sha256 `524768eabb08d75c767e08bdc950dd0da30fcc8dc7ffdf1806ce79edadad9811`.
- Loaded from an unzipped wheel directory on `PYTHONPATH` (non-editable install).
- `accept_065.py` asserts the native sha before import, then asserts that the loaded `_native.__file__` is that file.

## Robot test binary (arm 8+8 and N6)
- Built from this commit with:
  `RUSTFLAGS='-C link-arg=/usr/lib/aarch64-linux-gnu/libpython3.12.so' cargo test --locked --offline --release --features python --lib --no-run`
- Sha256: `881c1e776008faaf1954bb194344e02e0181a7e3dc2471ea2ca63973d0868f70`.
- Preserved at `/mnt/dockyard/lego-robot-data/outputs/legophys-0.6.6-release/accept/test-binary-607c3cc`.

## Harness
- Script: `accept_065.py` on branch `helper/physics-a/archive/wip-0.6.4-f3f2f1` (`2a98a9d`), at `rust/legophys/accept_065.py`.
- Invocation: `python accept_065.py --pkg <unzipped wheel> --native-sha 524768ea… --version 0.6.6 --out .../legophys-0.6.6-release/accept --test-binary <binary above>`.
- Results: `/mnt/dockyard/lego-robot-data/outputs/legophys-0.6.6-release/accept/SUMMARY.json`.
  - arm_robot_only_8plus8: PASS.
  - n6_52_fixture: PASS.
  - All repros: PASS, including f4_stud_sink GREEN.
  - live_piles_20: 13/20.

## Pile evidence (80 seeds, list-v12)
- Runs: `outputs/physics-pile-f3f2f1-001/live40-066-4afae4c` and `live41-80-066-4afae4c`, both on pre-bump native `989f02bc…`.
- The version bump changes only version strings. Seed 5 is bit-identical (final poses and tick count) between the bumped and pre-bump builds.
- Scored with `hard_motion.py` (same archive branch): 54/80 pass, 1 hard failure (s54, >1 mm).
