# Step 450 of night-2 (agreed with 262ce8a1, 17:59Z and 18:06Z)
Raw gap (short_comes_back - done_comes_back) under 20 points: in rl-options.sh set `HOMEWARD=1` (was 2.5) and add `export PAIRS=2 DOWN_GIVES=2`, then `touch outputs/night-2/STOP`. pairs.json is for round-rl39 (build_next.sh makes it for later sets; a set without it stops the run at once). Tell 262ce8a1 before the 106.
20 or more: leave the mix alone.
Counted (40 steps, rl39): pushes 12.2 (was 11.1), strokes at the piece with more to go 3.4 (4.5 now; 2.6 without DOWN_GIVES), gone done 1.7 / gone short 2.1, tilted grasps 4.5 (4.7), upright others incl. closing 7.0 (7.1), upright only down .9 (1.85).
Checked: test_pairs.py, done_or_short.py. Why: motion_sign.py (hand already coming back in a third of the short windows).
