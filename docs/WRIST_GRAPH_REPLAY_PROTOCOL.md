# Experimental graph replay on adjacent recorded poses (stock base `927ca929`)

Not imported by training. Each candidate scene has its own bounded `dr.freeze` callable, with the live scene and a dynamic UInt32 seed as explicit inputs. Poses/acceleration updates, final sRGB conversion and readback remain outside the recording. No stock implementation, label logic, material, camera, sample count, production seed sequence or geometry is changed. No stored image supplies an observation.

## Native correctness first

For the native owner at a natural boundary, using the normal `PYTHONPATH=$PWD/src`, `SO101_LDRAW_SOURCE` and native training interpreter:

```sh
"$PY" scripts/test_wrist_graph_metal.py "$DATA/outputs/overnight-20261218/E" --timing-after-state-gate
```

Separate bounded process, stdout/stderr/exit receipt. Candidate runs first; unsupported recording or an unusable witness stops the trial. Do not silently change quality or fall back to stock. Full native 320×240, 1,024 spp, 256/pass, depth 12, actual geometry and prints, fresh RGB on every call. Candidate and both stock arms follow the same requests, use the same seed at each state and each keep its scenes alive. Reference images remain in memory only for comparison.

### Adjacent recorded motion witnesses

* **Wrist motion, stationary pile:** VIEW 1733 f63→64; camera optical origin moves 3.778 mm, 1.908°, jaw rotation relative to wrist ≈0°, target static, maximum pile-center motion <1e−6 mm. Fix the seed for this negative control, then independently change it at f64.
* **Target motion, nearly stationary wrist:** PLACE 1736 heldleaf f155→156; target moves 2.124 mm and 1.476° while calibrated camera origin moves just 0.0056 mm and 0.0015°. This is a real grasp-close action (jaw also moves); the visible target-mask XOR is 803 pixels. The stock comparator matches both pose and seed.
* **Jaw uncovering a brick:** PLACE f508→509 during release. Stock CPU first-hit label rays identify 21 pixels that went from moving jaw `r42` to the named target. Holding only the prior jaw pose relative to the newer wrist, with camera, target and rest of scene identical to f509, confirms eight were revealed by the jaw itself. Native comparison checks the actual pair’s prior-jaw/new-target ROI. These are geometry witness counts, not CPU performance timings.
* **Exactly fixed-camera AS control:** additionally at PLACE f490, hold camera, arm, lighting, all other bodies and seed fixed; replace only the named target pose by its actual f358 pose then restore f490. This hybrid state is a deliberate stale-AS test, not a training input or a latency workload. CPU geometry sanity: 64.43 mm target displacement, 2,728→0→2,728 target pixels, original mask SHA restored. Compare RGB specifically in the target-mask XOR.
* Switch back to the original live VIEW scene f64 and advance to f65; no stale scene, acceleration structure, film, seed or image. Record per-call `n_recordings`.

### Decision and latency

**Byte identity is reported, not a Metal pass/fail condition.** Quality is compared with two fresh stock repeats at the same poses. Stock repeat must stay within one uint8 code at ≤23/230,400 channels; candidate changes must stay within one code, at most `min(23,max(8,4*stock_repeat_different_channels+4))` channels. This prospective guard allows sparse one-code variation while rejecting diffuse bias or lost detail. All pose, mask and label fields must match. A stale counterfactual must contrast in ≥1% of its tested region, max difference ≥2, and candidate must be at least 100× closer in MAE to correct stock than to the wrong stale stock. No timing verdict on a failed or non-discriminating state gate.

Only after passing the state gate, report measured per-case pose-update→fresh-RGB times on the same persistent scenes. Separately run new-scene stock/replay/stock streams of five single observations, the next advance chosen after readback. Report scene build, first recording, any re-recording and warm frames separately; last two replay frames must have a positive, unchanged recording count. These streams follow correctness probes in the same process, **not an empty process or cleared compiler cache**. No surrogate one-image training sample is timed.

Exit 0 = completed required state/quality gates; 3 = bad state, inadequate control or invalid steady replay. Other exceptions/timeouts are incomplete evidence, not speedups. No automatic adoption on any exit. `scripts/pick_adjacent_wrist_probes.py`, `scripts/check_jaw_uncover.py` and `scripts/check_wrist_graph_probe_roi.py` reproduce the fixture checks. The old `ca90aa97` bundle used a different probe schedule and strict byte exit semantics; it must not be interpreted as this revision.
