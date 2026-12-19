# Native Metal: supervised labels are expensive; online RGB remains trace-bound

**Disposition:** Do not adopt combined B. Stock and B both fail strict image repeatability. A clean label-only variant is qualified separately; these measurements are not for that isolated variant.

## Matched native receipt

Native trainer owner ran `7856386ae7da` after the active segment exited. macOS arm64, Mitsuba 3.9.1/DrJit 1.5.0 `metal_ad_rgb`, 320×240, 1,024 spp, 256/pass. Training never ran inside the benchmark. A is corrected stock, B shares identical material objects and uses first-hit labels. See `WRIST_METAL_BENCHMARK.md` for exact argv/fixtures. All results below are wall-clock seconds on fresh requested poses, not estimates. No future RGB was used, no image cache supplied the renderer. Online is renderer-only, not a closed-loop dynamics or policy measurement.

| Online VIEW (poses 50,51,52) | Stock A0 | Stock A1 | Combined B |
|---|---:|---:|---:|
| New scene build | 10.408 | 10.325 | 5.171 |
| First RGB | 10.035 | 9.661 | 9.554 |
| Subsequent RGB, each | 6.672 / 6.716 | 6.695 / 6.660 | 6.516 / 6.546 |
| Subsequent RGB median | 6.694 | 6.678 | 6.531 |
| Three-frame window incl build | 33.838 | 33.344 | 27.789 |

Evaluated path tracing + film took 99.7% of the RGB boundary in each arm. Transform updates were 16–25 ms and readback/conversion 0.9–1.5 ms. B's first-frame timing difference is smaller than the stock repeat spread: inconclusive. The two warm B frames were 0.14–0.17 s faster than their matched stock means, outside the two stock repeats' ranges, but B ran once, last. This is a small observed signal, not a robust online speedup or a control-rate renderer. A1 differed from A0 at 2/2/1 of 230,400 channels per image, B at 2/1/0, maximum one uint8 code. Matched poses, calibration and 430 mesh array entries; `online` exit 2.

| VIEW supervised window (50–53 RGB; 53–103 labels) | Stock A | Combined B |
|---|---:|---:|
| Scene build | 10.427 | 5.161 |
| 51 label poses: transforms | 1.205 | 0.891 |
| 51 label poses: rays + mask/box/depth | 36.831 | 0.270 |
| Four fresh RGB frames, incl their transforms | 26.846 | 29.176 |
| Instrumented sample window, excl build | 64.897 | 30.346 |
| Instrumented window, incl build | 75.325 | 35.506 |

The improvement in supervised renderer preparation is from **labels**, not from tracing four RGB images faster. All 51 visible masks, oriented annotations, projected centers, visibility and depths were identical. The four RGB images differed at 4/1/3/2 channels vs stock, max one code; `sft` exit 2. Process peak RSS was 1.733 GB, reported cumulatively across arms. No optimizer or full end-to-end train step was measured.

**Reverse-order two-role PLACE labels:** for frames 358–408, stock took 59.666 s, B 1.411 s post-build (rays/box 58.357 vs 0.482 s). All 102 target/destination masks and all per-frame labels exact; 530 mesh array entries exact; exit 0. This opposite-order result on a second real recording supports isolating the label change. It does not repair the combined RGB gate.

**Receipts:** `$DATA/outputs/wrist-metal-render-benchmark/studio-20261219-0258/{online,sft,labels}.{jsonl,stderr,receipt.json}`; JSONL SHA-256 respectively `fa0f05b0a2807e9b5be1e9937182c285e855facf47b32e322ea94b38bd322d68`, `b83b7ec92b008c5836981199cdf5dbde0a68b77c480495170661bad9759c0592`, `8b4d2f1b2649b81b3ba8468004cc653bc2d2fa543b113223a7cab785c0d00531`. Parse with `python scripts/summarize_wrist_metal.py RECEIPT.jsonl`. Stderr noted optional LLVM API initialization failure; the benchmark requires/records `metal_ad_rgb`, with Metal memory watermark and no fallback.

**Separate next check:** `helper/render/wrist-first-hit-only`, runtime patch `bf5141ec`, native harness `dc80f8b4`. Base and RGB/material source are exactly `927ca929`; the only runtime switch changes `wrist_labels` intersection detail. Matched VIEW SFT AAB and PLACE 440–490 labels BA with projected-vs-surviving disk masks at partial occlusion, for a later natural GPU boundary only. No online speedup is expected from labels absent on that path.
