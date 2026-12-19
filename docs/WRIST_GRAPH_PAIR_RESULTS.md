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

Receipt: `$DATA/outputs/wrist-metal-render-benchmark/studio-pair-42ba2464-a/wrist.{jsonl,stderr,receipt.json}`, JSONL SHA-256 `f3a145635c26a247902c2fe6c25d3e9ba78a126ce6252a9339dcbe452cf62c99`. The prior full state-switch run timed out; its record counts and exact diagnostic masks do not replace numeric RGB parity on a scene return. At the time of this wrist receipt, the independent jaw/target controls were outstanding; their completed results follow. No trainer was modified, and no full one-image trainer sample timing is claimed.

## Jaw uncovering and moving target: both short native cases passed

Same benchmark pin and policy as VIEW. Reported warm medians use the last **two advancing frames**, not the held-pose seed change, initial recording, or re-record. Units: seconds.

| Actual motion case | Candidate scene build | First recording | Re-record on first moving state | Warm replay (two frames) | Matched stock warm medians A0 / A1 |
|---|---:|---:|---:|---:|---:|
| Jaw opening, PLACE f508–511 | 13.677 | 16.155 | 13.506 | **0.220** (0.218 / 0.223) | 11.757 / 11.548 |
| Target moving with nearly stationary wrist, PLACE f155–158 | 16.144 | 17.506 | 12.615 | **0.261** (0.261 / 0.261) | 12.545 / 11.544 |

* Jaw: at fixed seed f508→509, stock rays identified 21 pixels where jaw became visible target. All 63 RGB channels in that region matched correct stock exactly; the old pose would differ at 62 channels, mean absolute error 15.43 codes (max 36). Across five full images, candidate differed at 1/4/6/3/3 of 230,400 channels by at most one code, stock-repeat 2/2/5/1/3 by at most one. Seed control passed. Warm replay main CPU 0.068/0.054 s; recording count stayed 2.
* Target: f155→156, named part moved 2.124 mm / 1.476° while calibrated camera moved only 0.0056 mm / 0.0015°. All RGB in the 803-pixel target-mask XOR matched correct stock exactly; stale pose differed at 2,388 channels, MAE 36.93 (max 115). Across five full images, candidate differed at 5/1/2/3/1 channels vs stock-repeat 4/1/2/4/3, at most one code in both. Seed control passed. Warm replay main CPU 0.049/0.055 s; recording count stayed 2.

Each process exited 0; frame poses, masks and stock-repeat RGB equivalence verified by `scripts/audit_wrist_pair.py`. JSONL SHA-256 under the same `studio-pair-42ba2464-a` root: jaw `96f2554b277961a059a55e634e80a66ee9e388c4141f24e4eef6a46c42dc9dbe`; target `a0bc75aa519e2b6a367064976f4da130d5126f00628576df6ff89f25e641f1f4`. The fixed-camera displaced-target/restore and actual cross-scene RGB return remain distinct correctness checks, not satisfied merely by matching the earlier mask-only hashes. A bounded targeted harness at `47857e96` completed these remaining checks (below). The candidate remains opt-in.

## Fixed-camera target move/restore and scene return: verified

Native `resources.receipt.json` rc=0, 299.96 s overall for the verification process (not per-frame latency). `$DATA/outputs/wrist-metal-render-benchmark/studio-resources-47857e96-a/resources.jsonl` SHA-256 `ee7c760009e8e82b705543b197ed9fc43a132cf3aa37b69c4db97452af4c5433`. Kept both candidate scenes live for VIEW→PLACE→VIEW. For numerical fidelity only, stock repeated each unique pose/seed with a single scene resident, so do **not** use these resource-arm times as matched speed ratios.

* **Acceleration structure:** fixed camera/seed, change only the target then restore it. Mask 2,728→0→2,728. For both change and restoration, all RGB channels in the 2,728-pixel contrast region matched current stock exactly. A stale target would differ at 8,145 channels, MAE 27.80, max 94.
* **Scene ownership:** returning to the original VIEW differed from correct stock by only two channels, one code each (stock repeat also two); a stale PLACE image would differ at 228,632 channels, MAE 37.82. The next moving VIEW frame differed at four channels vs five in stock repeat, max one code. All six candidate observations matched stock pose and target-mask digests.
* **Real rebuild costs matter.** With two live candidate scenes, initial PLACE recording cost 47.54 s, rebinding the moved target 46.31 s, and returning to VIEW re-recorded for **47.96 s**. Restoring target pose then reused its scene graph in 0.280 s; advancing VIEW after the return reused it in 0.173 s. These are measured transitions, not warm medians. Do not retain many scenes or promise uniform subsecond startup/switches.

## Owner handoff

The only candidate runtime file is `src/so101/experimental_wrist_replay.py`. Clean opt-in cherry-pick `b8498da3ec82fe89a96a0670dcc327b8d56132cd` on `helper/render/wrist-replay-runtime-only` is byte-identical to the native-tested module, based directly on corrected `927ca929`. It adds 35 lines without changing stock source or training defaults. Prefer one persistent scene per serial renderer and use normal action-dependent pose/seed input, not a per-window reconstruction. A new scene, graph re-record or scene-resource switch incurs measured cold costs. No live trainer modification/deployment, no combined label+replay throughput measurement, and no full one-current-image SFT sample or optimizer-step timing are claimed.

**Why the training sample still needs a real measurement:** In the historical 25-step, batch-1, four-image trace (`outputs/original-entity-real-20261219-f/sft_training.json`, SHA-256 `80e170a6da9a00feba85d275948fbfdd9d63097fcf56dc2f82375737098d835c`), 18 of 24 successive training samples changed recording SHA (five recordings total); just six transitions retained the same recording. Even those six are only potential inter-sample scene reuse because of validation and segment boundaries. Within each sample all four RGBs were from one recording. These are counts from the old training log, not an estimate of new single-image trainer time. On the new pin, record actual scene changes, builds, recording-count increments and warm reuses for the owner’s real sample sequence before claiming a training-throughput win.
