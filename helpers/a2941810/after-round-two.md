# After the evaluation: merging to main (the coordinator merges)
helper/integrate-planner (0d40cc32, from 05e6eddd) holds main and the three planner branches; helper/sft-box-hide goes with it. One conflict, src/so101/episodes.py, PreparedStart.__init__: keep both arguments (prove=True, lead_limit_deg=None) and both texts; self.trial, self.lead_limit = trial, None; if prove: self._check(arm, trajectory, late, limit_s, build); then self.lead_limit = limit. Seven planner scripts call it with prove=False. Check it myself and run the tests before it goes in.

# Limits fixed BEFORE the training (21f1f7ff, Dec 25 12:20; results/weights/README.md), beside my own stop rules
- grasps from rest, hand turned right: 13 of 68 now, shown from 28
- pushes from rest, hand ever low, near and behind: 9 of 45 now, shown from 22
- pushes brought near, succeed: 1 of 33 now, shown from 10
- places: 20 of 26 nearer to the goal than 012363 from the same start
Five folders for it, one each, same seeds: wide grasps, whole old test, wide pushes, the 26 places, the 67 fair starts (fair.json; the server refuses the same 16 starts).

# After round two, step 1,000: what to play, same starts AND seeds as 012363
1. The 106 (stop rule), then the wide starts (stop rule), views among them.
2. Places while lowering: drift-validation.json (26 playable; fair test) and drift-training.json (25; before-and-after only). 012363: 16 of 26, 19 within 10 mm, 24 ended outward, middle 5.2 mm outward; training starts 12 of 25, 8.5 mm outward. 24 of 26 would count (p 0.02), 23 borderline; distance start by start shows more.
3. FAIR starts of 21f1f7ff, both weights, same seeds: fair.json = its to-play.json, 85 (21 pushes from rest, 42 pushes near, 22 grasps from rest, optional). 012363: `validate.sh sft-eval-1 fair-now` waits at the gate since 11:09 (remove rollouts_off, touch rollouts_go, only after the Gallery's "done"; Matt's yes interrupts at once). Refused starts: tell 21f1f7ff, same remaining ones for both.
   Wide pushes from rest, known: hand ever low, near and behind the piece 012363 6 of 29, k 5 of 29; piece moved over 5 mm toward the goal 12 against 2 (results/weights/012363-validation-pushes, k-validation-pushes). When 012363 has played the 85: send 21f1f7ff folder and refused starts.
   The wide starts and the old test (1) already hold the 28 + 22 grasps and 29 pushes from rest it compares; keep their seeds.
4. Last, only a hint: attempts-5 and attempts-4. All 50 of their grasps from rest have corrections in training, and at least 28 of 47 pushes are on piles with push examples.
Deliver with deliver.py,tell 21f1f7ff the folders; it runs scripts/check_weights.py DATA OUT ATTEMPTS... --before OLD (helper/planner-takeover), training and validation separately.
