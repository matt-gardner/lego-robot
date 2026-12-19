# Incremental native replay results (stock clean base 927ca929)

## Wrist movement: verified on this recording, not adopted

`42ba24648dea192e74119256eec5aded75fd0f03`, native Studio Metal, VIEW 1733. The only candidate behavior change is per-scene replay of the stock render graph; no cached image, reduced samples, material changes or future observations. Pose update, full render, sRGB readback and synchronization are inside the frame timer; independent label-ray checks are outside. 320×240, 1,024 spp, 256/pass. Process exit 0. `scripts/audit_wrist_pair.py` independently verified the three matching pose/seed/mask streams, numeric RGB comparisons, motion/seed counterfactuals and positive unchanged recording counts on the last two moving frames.

| Stage (seconds) | Replay B | Stock A0 | Stock A1 |
|---|---:|---:|---:|
| New scene construction | 10.903 | 10.861 | 13.019 |
| First observation f63 | 7.716 | 10.783 | 11.136 |
| Warm moving f65 | 0.195 | 9.958 | 7.706 |
| Warm moving f66 | 0.150 | 8.954 | 9.588 |
| Median of these two moving frames | **0.172** | **9.456** | **8.647** |

The first adjacent motion f64 triggered a second graph recording, taking **7.427 s**; it is not a warm reuse. Changing the seed at unchanged f64 took 0.121 s and is also excluded from the moving median. On f65/f66, main-thread CPU was 0.037/0.036 s; recording count stayed 2. On these two warm moving poses the candidate median was **50–55× faster** than the two measured stock medians. Short sample, single scene; not a claim about a new scene, arbitrary pose, trainer step, or closed-loop control throughput.

Stock repeat differences across the 5 requests were 2/5/0/3/0 of 230,400 channels; B vs stock A0 differences were 1/2/4/2/0, max one uint8 code. Matched masks, calibrated poses and scene IDs all agreed. At f64 fixed seed, stale pose differs by mean 12.015 codes vs 0.00000868 for the correct pose. At the same f64 independently changed seed, stale seed differs by mean 0.8524 vs 0.00001736 for correct seed. Both controls passed; byte identity is diagnostic, not required.

Receipt: `$DATA/outputs/wrist-metal-render-benchmark/studio-pair-42ba2464-a/wrist.{jsonl,stderr,receipt.json}`, JSONL SHA-256 `f3a145635c26a247902c2fe6c25d3e9ba78a126ce6252a9339dcbe452cf62c99`. The prior full state-switch run timed out; its record counts and exact diagnostic masks do not replace numeric RGB parity on a scene return. Still required before adoption: the independent jaw/target controls, fixed-camera target change/restore and a focused scene switch-back numeric comparison. No trainer was modified, and no full one-image trainer sample timing is claimed.
