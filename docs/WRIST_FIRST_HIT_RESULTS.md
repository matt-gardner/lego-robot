# Isolated first-hit labels on native Metal

**Result:** On the measured VIEW supervised sample, first-hit labels saved 36.78–37.15 s of renderer preparation, 54.36% versus the mean of two stock runs. Every label, role, mask, oriented box, visibility and depth matched. No change was made to the online RGB path, and no online speed benefit is claimed. RGB is not byte-repeatable on this backend, including stock against stock. The exact combined image+label gate remains failed; no adoption or rollout is implied.

## Operational interpretation under the current stock-repeat RGB criterion

The historical process exit 2 above is retained for provenance. Byte identity is **not the current Metal acceptance criterion**. Comparing these same four matched images to the two stock renders: A1–A0 changed 1/1/3/1 channels, B–A0 changed 0/4/2/2 of 230,400 channels; no difference exceeded one code. This is sparse variation comparable to repeated stock, not evidence of lost motion, detail, printing or occlusion. All measured mask, oriented-box, visibility and depth fields on both recordings were exactly equal, including the 48 partially occluded destination poses. The label-only renderer change is qualified on these native cases under this interpretation; **do not require another standalone RGB benchmark for it**. No integration into a live trainer is claimed.

For the training owner: the runtime-only patch is `bf5141ec` on `helper/render/wrist-first-hit-only` (base `927ca929`). The default remains stock. The verified fast path is selected by enabling `first_hit_labels` on the `DenseWristScene` used for supervision; keep `render_wrist`, materials, film and seed unchanged. The earlier combined candidate and the experimental graph replay are not required. These 54.36% savings are for the historical **four-image plus 51-label** renderer sample only. No full **one-current-image** trainer sample timing exists at this pin; likewise no online RGB speedup comes from this change.

## Matched SFT sample: VIEW 1733

Native trainer owner ran A/A/B after trainer D naturally exited; commit `dc80f8b4b5a838a606a8bfea9fc05d9695e91ba9`. Runtime-only change `bf5141ec` adds an opt-in nearest-hit query to `wrist_labels`. The RGB implementation, geometry, material and profile files are unchanged from `927ca929`. Mitsuba 3.9.1/DrJit 1.5.0, `metal_ad_rgb`, 320×240, 1,024 spp, 256/pass. Four fresh RGB frames 50–53 + current/future labels 53–103, seeds 1108 + frame, no cached images. Numbers are measured seconds, not full optimizer-step times.

| Stage | Stock A0 | Stock A1 | First-hit B |
|---|---:|---:|---:|
| Scene build | 10.379 | 10.326 | 10.376 |
| 51 label poses: moving transforms | 1.187 | 1.209 | 0.895 |
| 51 label poses: rays and labels | 37.054 | 36.790 | 0.265 |
| Four RGB renders, end-to-end | 29.936 | 29.812 | 29.873 |
| Instrumented sample window, excl build | 68.193 | 67.826 | 31.042 |
| Window incl build | 78.573 | 78.152 | 41.419 |

A/A sample difference was 0.367 s, much smaller than the observed label-only savings on this recording. The four-frame RGB total is *within* stock variation. First RGB was 9.897/9.720/9.749 s; subsequent medians 6.667/6.693/6.706 s. This sample includes four images and cannot be divided into an online-control latency claim.

### Equivalence

* VIEW: all 51 target mask hashes and per-frame fields matched, including frames crossing into view; all 430 realized mesh array entries matched. Stock A1 vs A0 differed in 1/1/3/1 channels on the four RGB frames, B vs A0 in 0/4/2/2 of 230,400 channels; maximum difference one uint8 value. Thus exact RGB parity is **not** established (SFT rc=2), although the code path was not changed. No numeric acceptance threshold was substituted.
* PLACE 1736 heldleaf: opposite-order B/A on 51 frames 440–490, two roles each. All 102 visible mask hashes, projected disk masks, boxes, validity, visibility and depths matched, as did 530 geometry array entries; rc=0. In 48 frames the destination disk was both visible and partially occluded. At frame 444, 1,361 of 1,448 disk pixels remained; at 490, 617 of 1,807 remained, exactly 1,190 blocked. B label-only window 1.266 s vs stock 60.284 s, excl build (rays/box 0.374 vs 58.954 s). This was **not** a PLACE RGB sample timing.
* Online RGB: no labels are computed, and no RGB implementation changed. The separately measured stock fresh-moving online baseline was ~6.68–6.69 s per warm frame, ~9.66–10.04 s first frame excluding build; ~99.7% in tracing and film. See `WRIST_METAL_RESULTS.md`. The previous combined material+label candidate is separate and was not adopted.

## Reproduction and immutable evidence

Base `927ca9297e0ae7237705daedfb49443a0f16e713`; bundle `$DATA/outputs/wrist-metal-render-benchmark/wrist-first-hit-dc80f8b4b5a8.bundle`, SHA-256 `5f0144a6ede3bf9d72b9787e628379121dde31a0177bdd8a73f2513e8355d431`. Exact argv, raw JSONL, stderr and process receipts under `$DATA/outputs/wrist-metal-render-benchmark/studio-label-only-20261219-0357/`: `sft.jsonl` SHA-256 `97296b19d5b4ac4897013dcdcc4cbd47b3ae054bc5ebb2ed2ffb725f8f81d73c`, `labels.jsonl` SHA-256 `f42d217261fa86f2c1edb8a5257f40206154e4e7d79ec653eff428113f9bb447`. Use `scripts/summarize_wrist_metal.py` from report branch `helper/render/wrist-fresh-profile` at `3c7c60ad` or later; offline audit rechecks raw fields and projected/visible/blocked counts independently of the exit code.
