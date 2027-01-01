# Read by rl_forever.sh at every beginning.
export STATES_GB=30 RL_RATE=1e-6 SLOTS=32 CORRECTIONS=round-rl52 STARTS="$W/rl-starts-mixed.json" WORKERS=5 STARTS_EACH=20
# The newest living server; it says itself how many slots it has.
export SERVER=$(for n in $(ls "$E" | sed -n 's/^rl-\([0-9]*\)-train$/\1/p' | sort -rn); do [ "$n" -ge 8 ] && [ ! -e "$E/rl-$n-train/STOPPED" ] && { [ -e "$E/rl-$n-train/ready.npz" ] || [ -e "$W/servers/rl-$n-train/server.json" ]; } && { echo "rl-$n-train"; break; }; done)
export OVERLAP=0  # Off since Dec 29 18:50Z: the 20 lessons between play and learning move the probabilities far outside the clip (61%).
export SEED=2 TASKS_FROM="$LEGO_ROOT/outputs/rl-sft-1/state.pt" MEAN_STEPS=105  # rl-sft-2: from turn-mix-7 again with its turned and closing windows in the lessons; tasks played in rl-sft-1 stay played.
export TURNS_LIVE=1 CORRECTION_WORKERS=1 LESSONS_AHEAD=21 TURNS_AHEAD=21  # A renderer holds 3.3 GB; one of each has time enough while the tries are played.
export RENDERER_BYTES=5e9  # 2.5 GB made them start anew after nearly every picture (Dec 29).
export LESSON_PIECES=4 LESSON_CACHE=12e9  # The peak of cycle 5 was 39.5 GB, wanted under 35.
export PANEL_BETWEEN=0  # Four updates running the RL step moved nothing; the time goes to the panel of the running mean.
export SFT_RATE=5e-6 IMAGE_RATE=1.5e-6  # Halved from cycle 8 on (coordinator, Dec 29 ~23:05Z): the closing panel of the running mean sinks slowly, .800 .778 .769 .766 after 0, 3, 5, 6.
export PANEL_BETWEEN=1  # On again: with twice the RL rate (from cycle 8) what was found at 5e-7 no longer holds by itself.
export KEEP="150 300 450 600 750 900 1200 1500 1800 2100 2400 2700 3000"  # night-1: a look at both panels every ~30-60 minutes (the raw closing was .594 at step 150).
export NEWEST=.8  # From rl29 on: 314 scenes on the way down among the newest; their share comes from the older rounds.
export UPRIGHT=.75 UPRIGHT_TURNED=.5  # Dec 30 (Matt): tilted grasps are weak; of the upright ones drawn a quarter (corrections) or half (single turned windows) give their place to the next. With tilt-batch1 those over 10 degrees make up ~40% of the grasps among the corrections.
export PAIRS=2 DOWN_GIVES=2  # Dec 30 18:35Z (agreed with the coordinator; gap at step 450 only 5 points): two pairs a step from one recording, hand gone and leaving, piece short / piece done; up to two upright grasps on the way down give their places to pushes. Needs pairs.json for the set (build_next.sh).
export HOMEWARD=1  # Since the pairs balance the two (was 2.5). Dec 30 (coordinator, 17:2xZ): hand gone and piece at the goal as often as hand gone and piece short; it was 1 to 9 at .25, and night-2 had learned at step 150 to come back whatever the distance (.25 since 14:3xZ was wrong). Before: Dec 30 (coordinator, 14:3xZ): the way home after a push, once the hand is over 5 cm from the piece, a quarter as often; the moment of the choice itself stays.
export PUSH_PANEL=1  # Is the push done? push_panel.py: 40 pushes on ask-only piles, each moment asked with the piece at the goal and 10-20 mm short of it.
export PUSH_SHARE=.33  # Dec 30 (coordinator, 15:2xZ): pushes a third of the correction windows; practice-2: 13 of 51.
export ENCODER_PART=.1  # Dec 30 23:45Z, night-3: at a third of the main rate the 12 open image layers jittered (turned 0.28 -> 0.32, push 0.04 -> 0.10 on the same windows; with the old image layers 0.23 / 0.07). As in night-2.
[ -e "$W/image-to-mean" ] && { rm -f "$W/image-to-mean"; "$PY" -W ignore "$W/image_to_mean.py" "$(cat "$W/image-to-mean-run")" >> "$W/image-to-mean.log" 2>&1; }  # Once.
true
export RENDERER_BYTES=4e9  # Dec 31 00:35Z: night-3 with 12 image layers had grown to 34.6 GB (limit 35).
export RENDERER_BYTES=3.4e9  # Dec 31 02:25Z: at 4 GB the peak still reached 35.5 GB after 90 minutes.
export RENDERER_BYTES=4e9 LESSON_CACHE=10e9  # Dec 31 02:44Z: 3.4 GB made the renderers start anew all the time; the graphics cache is emptied earlier instead (was 12e9).
export UNTAUGHT=""  # OFF until 05e6eddd has confirmed ordinary-low-passages-46.txt from a second side (Dec 31 04:0xZ, provisional); then its path. Dec 31 03:0xZ: moments of pushes in which the hand passes low over the piece are not taught (rl_sft.py; tested by test_untaught.py).
export UNTAUGHT="$W/untaught-46.txt"  # Dec 31 04:3xZ: checked by 05e6eddd (15 of 20 on or over the piece, 2 borderline, 3 beside); 226 moments in 211 pushes.
export PUSH_SHARE=.28 DOWN_GIVES=0  # Dec 31 05:4xZ (coordinator: grasps back, the hand-gone choice is nearly learned): grasps among the corrections 12.0 -> 14.2 a step (night-2: 15), pushes 11.6 -> 9.1 (shares.py). With set 47 the hand-gone pairs go from 2 to 1 by themselves, the other is one at the piece.
export OPEN_TABLE=.5  # Dec 31 09:0xZ (coordinator; Matt's page has no walls): half of the windows are drawn without them (dense_render_owner.py; test_open_table.py).
export ACT_NOW=2 MOVE_FIRST=3 ACT_NOW_PLACE=4  # Dec 31 10:1xZ (coordinator): 2 a step back, from the next restart. New brake: mean too early over 2%, or raw over 5% in two looks running. Steps 2417 to that restart had 0: Dec 31 10:0xZ, the brake: look 2400 raw closes too early in 3.1% (2100: .6; mean .9), so no extra grasps that close at once; as drawn there are about 1.6 a step. Before: Dec 31 09:4xZ: half of the 6 now shift the hand a little first (stand_moves.py); 21f1f7ff: closing on the spot failed at 11 of 11 stands. Used from the restart after look 2400 on. Before: Dec 31 09:1xZ (coordinator): hand stands at the piece and the answer acts at once (stand_keys.py), so many a step; was 1.6 and .13. Off again if the panel closes too early in over 3%.
export ELSEWHERE_GRASP=2 ELSEWHERE_PLACE=1  # Dec 31 12:0xZ: robot moved, any start pose, open table, as on the page (draws.py); 0 of them with set 49, begins with set 50.
export UNTAUGHT="$W/untaught-46.txt:$W/untaught-shoulder.txt"  # Dec 31 12:5xZ, from the next run on: 25 pushes with the hand up on the arm's own shoulder (05e6eddd, coordinator), whole recordings.
export PAIRS=3  # Dec 31 13:3xZ, with set 50: the pairs at the piece (short 1, aside 1 a step now) had taken all places from those with the hand gone.
export UNTAUGHT="$UNTAUGHT:$W/untaught-sideways.txt"  # Dec 31 14:3xZ, from the next run on: pushes that drag the piece 4 mm or more on the way to the stroke (05e6eddd).
export CUT_PAUSES=1  # Dec 31 15:4xZ, from the next run on: the planner standing still is not taught (so101/control_model/pauses.py; tested by test_cut.py on 4,000 windows). Coordinator.
export DONE_STAYS=.3 WRONG=20  # Dec 31 16:1xZ, training C: fewer "all done, stand still"; 20 of 32 correction windows a step from states in which the model itself was wrong (wrong_keys.py; needs set 51).
export COURSE_C=1  # Dec 31 16:2xZ, training C.
export CORRECTED=48 WRONG=32 PAIRS=1 ACT_NOW=1 MOVE_FIRST=2 ACT_NOW_PLACE=2 ELSEWHERE_GRASP=2 ELSEWHERE_PLACE=1 DONE_STAYS=.3 WRONG_EACH=60 TOLD_PLACES=.5
export WRONG_EACH=30  # Dec 31 17:5xZ, from the restart with set 52 on: about 330 steps are left then, so a state still comes about 10 times.
export ACT_NOW=0  # Dec 31 18:3xZ, from the restart with set 52 on: the brake. Look 150 of C-1: the mean closes too early in 3.4% (limit 2%), raw 7.5%; closes on time .866 / .90.
export ACT_NOW=1  # Dec 31 19:2xZ, from the next beginning on (the loop): measured against the planner with its pauses cut, the mean closes too early in 0 of 234 (too_early.py); the brake of 18:3xZ was a fault of the measure.
export LESSON_CACHE=10e9 LESSON_PIECES=4 RENDERER_BYTES=4.5e9  # Jan 1 00:56Z: at 3.8e9 the picture helpers began anew 85 times in 25 min and the trainer stood waiting. Pieces of 4 again (~1.5 s a step slower than 6) give them the memory.
# Jan 1 00:25Z: with 14e9 and 5e9 the whole grew to 62 GB (limit 55).
# Before, Dec 31 23:59Z: pieces of 6 instead of 4, same gradients, faster; 8 is 26% faster but takes 10 GB more.  Dec 31 22:3xZ, the parallel loop: Matt allows a lot more than 35 GB; 50 for training and plays together. Were 8e9 and 4e9 only for memory.
export UNTAUGHT="$UNTAUGHT:$W/untaught-test-piles.txt"  # Dec 31 21:3xZ: pile_0305 is Matt's test pile now; its ordinary recordings teach no action (its corrections are not drawn at all, draws.py).
export FRESH_RETRY=2,2  # Coordinator, Jan 1 08:20Z: windows a step just after an empty closing: too high, at the right height but beside or turned (loop_fresh.py, retry_kinds.py).
export LOOP_TASKS=place=15,far=15,piece=15  # Coordinator, Jan 1 08:30Z: a third ordinary, a third with the PIECE at 28-36 cm, a third with only the GOAL far; what is missing is filled with ordinary ones.
export SAVE_EVERY=7200  # Jan 1 08:30Z: the hourly save with its two panels took 4.5 minutes of every hour without lessons; its weights are deleted anyway. state.pt stays at every 40 steps.
[ "${HEAVY:-0}" != 1 ] || export CORRECTED=72 FRESH_MOST=48 FRESH_LINES=14 FRESH_RETRY=4,4 FRESH_FAR=8 FRESH_ENDS=8  # LESSON-HEAVY (262ce8a1, Jan 1 11:36Z): 48 windows of new answers a step beside the 24 older corrections, which carry the guards. Set HEAVY=1 before loop_c.sh.
[ "${HEAVY:-0}" != 1 ] || export FALL=1145:150:5e-6 SAVE_STEPS=20  # THE RATE FALLS (262ce8a1, Jan 1 14:20Z): 4e-5 to 5e-6 as a cosine within 150 steps, everything else alike. Success, fixed before: never-drawn RIGHT 40% or more (35% at 921), panel within its limits; read at 75 and 150 steps, raw and mean.
