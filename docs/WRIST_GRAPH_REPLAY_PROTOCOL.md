# Experimental graph replay: predeclared gates, stock base `927ca929`

Not imported by training. The only candidate is a `DenseWristScene` subclass with a separately bounded `dr.freeze` callable per scene. It takes the live scene and an opaque dynamic UInt32 seed as inputs. Poses/acceleration updates, final sRGB conversion and readback are outside the frozen computation. No stock source, label logic, material, camera, sample count, seed sequence, geometry or trainer code is changed. No output image is cached as an observation.

## Native correctness first

For the native owner at a natural boundary, using the normal `PYTHONPATH=$PWD/src`, `SO101_LDRAW_SOURCE` and native training interpreter:

```sh
"$PY" scripts/test_wrist_graph_metal.py "$DATA/outputs/overnight-20261218/E" --timing-after-state-gate
```

Start a separate bounded process with stdout/stderr/exit receipt. No host fallback or permission elevation. The candidate runs *first*: if the installed DrJit/Mitsuba cannot record or replay the four-pass integrator, stop and retain the error; don't silently change profiles, run the stock baseline in its place or claim a speedup. Full resolution 320×240, 1,024 spp, 256/pass, depth 12, all prints/meshes. Stock repeats and candidate follow exactly the same probe schedule in freshly constructed scenes; independent references remain in RAM for comparison only.

1. VIEW 1733: change all recorded poses from frame 50 to 80 at a fixed seed; then change seed independently at identical pose.
2. Switch to PLACE 1736 f490. At fixed wrist camera, arm, lighting, all other bodies and seed, change **only the named target** to its actual recorded f358 pose; then restore f490. This hybrid state is a deliberate stale-acceleration control, never a training/performance observation. The stock visible target masks must differ by at least 16 XOR pixels; compare candidate pixels to proper/stale stock in that ROI, not solely global averages or a separate diagnostic ray. Verify all object/destination mask digests and oriented annotations.
3. Switch back to the original live VIEW scene at the same f80 pose/seed; advance it to f81. Resource ownership must not retain the other scene or an old camera, seed, acceleration structure, image, or film contents. Record per-call `n_recordings`; no shared cross-scene compiled callable.
4. **Two distinct gates.** Exact parity means no byte difference or label difference at all. The separate freshness guard detects stale state but never grants exact acceptance: A-repeat and B versus A0 must agree on every pose, mask and label; frame differences must be at most one uint8 code in at most 23/230,400 channels (0.01%). For each stale counterfactual, baseline contrast must change ≥1% of the tested region by a max of at least two codes, and the candidate must be at least 100× closer in MAE to correct stock than to the wrong stale stock. If a counterfactual fails to discriminate or causal guard fails: **no latency experiment**. The pre-existing strict byte gate is not weakened by the diagnostic guard.
5. Only after freshness passes: timed stock A0 / replay B / stock A1 in new scenes, 5 sequential fresh frames per arm, next recorded advance chosen only from the latest readback. The reference/seed used for timing is the ordinary production `render_wrist` boundary. Report new scene construction, first recording, re-recordings, warm moving observations and main CPU separately. For evidence of reuse, require the last two B frames not to increment the recording count and retain the integrity guard. This experiment's first timing frame follows correctness probes, **not an empty process or disk JIT cache**.

Container fixture sanity (not a latency or Metal result): `scripts/check_wrist_graph_probe_roi.py .../E-heldleaf-1736-place` measured the actual target translation of 0.0644295 m, fixed camera/other bodies, and 2,728 → 0 → 2,728 target pixels with exact original SHA-256 after restoration. The XOR region is therefore 2,728 pixels, not an empty or subpixel stale-AS control. Native RGB/label gates still apply.

Exit 0 = completed and byte exact; 2 = completed state checks but strict image parity failed; 3 = bad state or invalid timing comparison. Other errors/unsupported backend/memory timeout are incomplete evidence. No automatic adoption on any exit. Compare with repeated stock drift, honor strict failure and disclose instrumentation or replay failures by name. No extrapolation to closed-loop RL or to supervised future labels.
