# Notes for the round-two proposal. SENT at 05:42 to the coordinator; waiting for Matt's answer (go / start weights / Gallery pause). Start NOTHING before.
Added after these notes: close goals of both sets agree and are pooled, 397 cases on 45 piles: today 0.08 [0.06-0.10], k 0.02, planner 0.76 (close_look_both.txt). k at 1.0 s: 45 -> 46. After step 1,000: at least 45 of 106 and clearly more than 4 of 256.

Data
- Grasps: 11 sets of 21f1f7ff, final names in final_counts.py (the two "quick2" sets replace "quick"; out: twice-quick2.json and further same motions). Run `$PY final_counts.py LIST-FOLDER` with 05e6eddd's last list for all final numbers. Round one: 3,579.
- CHECKED COUNTS (05:30): round-2-1322 plus grasps = 10,767 recordings on 1,113 piles, 458 copies out: grasp 6,122 (987 piles), place 2,902 (718), push 1,592 (463), view 151 (75) + 267 round-one views (still check these: other-commands/round-1/view.txt). Round one: 3,579 / 882 / 619 / 267. Replay sample of 24 is running at 05e6eddd.
- Places, pushes, views: 05e6eddd's second list (about 05:45) and the last one by 06:30; first list round-2-first-1226 was clean (2,807). Check only the difference. No let-go answers beside the goal, no waiting ones. It counts 852 pushes on 274 piles.
- Round-one places, pushes, grasps are LEFT OUT; round-one views (267) stay.

Recipe (from step 1,000; alternative k, which has no pull back at all and reads the offset worse)
- 32 ordinary + 16 corrections weight 0.5, 2 groups, off-path 0.5, box-to-base 0.78, loss unchanged. New: --corrections-closing 0.3, --corrections-at-decision 0.8 (branch helper/sft-box-hide).

Time and memory
- 1,000 steps: 2.9 s each in round one, about 57 min plus scoring, 3+2 renderers, no waiting.
- Measured: trainer 29 GB, main renderers 4.2 each, correction renderers 4.8 each, 51 GB. One renderer alone gave 5.7 correction pictures/s; a step needs 48. 2+1 (about 42 GB) should just keep up, 1+1 (38 GB) about 5-6 s per step. Untested under training.
- Gallery (04:45): one edit peaks at 11 GB by its own footprint, its LoRA renders 25 GB, training-code pictures 16 GB, picture encoder up to 6 GB for 20-25 s. 42 + 11 fits on paper, but three real tries beside training all went into swap. SO: PLAN NO EDITS BESIDE TRAINING, take turns. Possible only as a short supervised test: begin at 64% free or more, stop at 500 MB of new swap. Before any start: Matt's yes, then a word to the Gallery so its running edit can finish.

Stop rule at step 500: share of the planner's way after 0.5 s
- grasps, 51 quick near states: today 0.07, planner 0.94; places, 178 close goals on only 13 piles: today 0.08 [0.05-0.12], planner 0.75.
- More close goals on up to 33 further validation piles are being made (EVALUATION-ONLY-place-close-goals-more, not ready by 06:30). Before any start: check it, measure today's values of k and step 1,000 on it (PARTS=..., near.py), compare with the first set, only then pool.
- Stop if either is below 0.20 or its range reaches today's value, or if ordinary windows get clearly worse.

Success check (21f1f7ff, results/success-check/README.md): old and changed check give the same verdict on all 317 policy attempts, so no number changes and no change is needed for round two. 2 of the 40 policy successes lose the piece within 3 s more, among them the ONLY wide-grasp success of the new weights. Mention both; a change is Matt's decision alone.

Results of the night so far (reported): wide pushes k 0, new 1 of 87, touches the told piece 18 -> 50 of 87; all wide starts k 3, new 4 of 256. The 106 at 1.0 s, new: jaw never closes 34 -> 9 of 84 late starts, success 24 -> 28 (+4 points [-4 to +12], not shown better), hand still 8-12 mm off: late start explains the waiting, not the missing success. attempts-5: late 19/47, from rest 2/50. Late places k 5, new 7 of 27. Still open when written: k at 1.0 s, views. Success is judged at step 1,000 on the 106 and the wide starts.

Results of the night: attempts-5, pushes, the 106 at 1.0 s, views (see last.log), and what is still open.
