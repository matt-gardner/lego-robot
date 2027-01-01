# Read by rl_forever.sh at every beginning.
export STATES_GB=30 RL_RATE=1e-6 SLOTS=32 CORRECTIONS=round-rl44 STARTS="$W/rl-starts-mixed.json" WORKERS=5 STARTS_EACH=20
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
