# Returning to prewarmed VIEW: 51.989 s shared vs 0.203 s isolated

**Native result (one ordered trial):** Two persistent scenes were requested serially through identical local IPC. With both in one renderer process, registering and using PLACE induced another recording when returning to a demonstrably prewarmed VIEW (count 2→3). With each scene in its own bounded spawned renderer process, the same return used the existing graph (2→2). These measurements include receipt of the actual 320×240 uint8 image by the controller, not just worker time. Full 1,024 spp, 256/pass; live scenes, moving observations, independent seeds; no cached image supplied any request.

| Stage, seconds | Shared registry | Isolated registries |
|---|---:|---:|
| Worker startup→ready (VIEW; PLACE if second worker) | 0.921; no second worker | 1.614; 0.826 |
| True VIEW construction (`open` RPC) | 13.121 | 12.819 |
| First VIEW observation (0→1 capture) | 12.865 | 9.691 |
| VIEW warm just before PLACE (2→2) | 0.172 | 0.155 |
| True PLACE construction | 16.196 | 15.746 |
| First PLACE observation (0→1) | 54.704 | 18.032 |
| Next moved PLACE (1→2) | 51.369 | 13.575 |
| Return to resident VIEW with fresh pose | **51.989 (2→3)** | **0.203 (2→2)** |
| Next moving VIEW | 0.209 | 0.127 |
| Return to PLACE | 0.266 | 0.207 |

On the critical VIEW return, shared worker wall/main CPU were 51.989/43.824 s vs 0.202/0.050 s isolated. Request-to-image savings **51.786 s**. Do not describe this as a shorter first scene build or a steady-frame speedup. It specifically avoids a re-record on this resident return. Upstream `freeze.cpp::FlatVariables::traverse_with_registry` and `ad_call` in `src/extra/call.cpp` explain why another scene in the same variant/domain can enlarge a capture and change its key. The installed native wheel did not export the optional plain registry-count symbol; no registry cardinality or exclusive per-function duration was measured. The positive recording counts, matched warm precondition and same image boundary discriminate the mechanism without that counter.

**Actual cold construction is a different cost:** shared VIEW made 210 `mi.load_dict(roughplastic)` calls: 11.873 of 13.121 s. PLACE made 260: 14.724 of 16.195 s. Isolated also paid 11.643 of 12.819 s and 14.406 of 15.746 s, respectively. LDraw part processing measured 0.155–0.328 s; final scene `load_dict` 0.122–0.232 s. These inclusive host API times need not be all CPU-only; the outer mesh timer includes these material constructors. Process isolation did **not** solve true first opening cost. A separate bounded material-initialization optimization, tested independently rather than lowering quality, is the appropriate next cold-build target.

**Simultaneous memory peak** (controller + its child processes, both scenes resident): Darwin physical footprint **8.623 GB shared vs 8.957 GB isolated**, +0.334 GB (decimal). Aggregate RSS 6.468 vs 3.072 GB; do not infer unified-memory savings from RSS, or add independent per-process maxima. 1,363/537 valid samples, zero missed; largest sample gap 0.271/0.265 s. These are sampled simultaneous process charges, not the peak of all system/GPU memory. Draw Things CLI was observed at start, absent at finish; not controlled, stopped or displaced. Single shared→isolated order, so cold compiler/cache and load variation can affect absolute times.

**Quality:** All 13 cross-arm pose, target and jaw mask digests matched, RGB maximum one uint8 code at at most six channels per frame. Predeclared wrist, seed, jaw, fixed-camera target change and restore, and cross-scene return counterfactuals passed; all 2,728 changed target pixels were byte-exact in both change and restore comparisons. Same arm repeats bounded by the guard. Renderer runtime is the already-qualified `b8498da3`; this test did not combine in the label-only patch, modify training or change scene content.

**Use decision:** A bounded two-hot-scene worker experiment is warranted when workload measurements show actual revisits and there is sufficient memory. Don't provision one worker per pile, equate first-use and revisit cost, or infer optimizer throughput. A one-scene online controller already benefits from per-scene replay and does not need a second process. For a changing training cohort, measure real hit/miss distribution and replacement cost before deploying any cache.

Receipts: `$DATA/outputs/wrist-metal-render-benchmark/studio-cold-registry-94245faa-a/{registry.jsonl,registry.stderr,registry.receipt.json,start.json}`, native benchmark commit `94245faa8087415c888dacb94ed6623b19679ec1`, rc0 in 298.32 s. JSONL SHA-256 `f63552cceebe372aea3ce4e0050735e5e14480bb75deb0feec6ede716d0ee4c1`. Reproduce the audit with `python scripts/audit_cold_registry.py registry.jsonl registry.receipt.json`. Earlier `6e32539e` trial failed before first render; its receipt is not a performance result.
