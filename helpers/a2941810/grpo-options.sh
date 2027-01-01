# The GRPO trial (Matt, Jan 1 16:56Z). Read instead of rl-options.sh; WEIGHTS, SERVER, NAME and ENGINE_SHA256 come from grpo.sh.
export STARTS=${STARTS:-"$W/rl-starts-grpo.json"} LISTED=1 STARTS_EACH=${STARTS_EACH:-20} EACH=${EACH:-8} SEED=11 AHEAD=2
export SEVERAL=1 PASSES=3 PARTS=4 ENOUGH=.15 MOST_OUTSIDE=.2 TIE=.1 EFFICIENCY=.5
# Against rl-test-1, so that a cycle moves the model more: more exploration noise (.15 for .1: the same change of a plan moves the probabilities by less, so the clip leaves room for more), no lessons in the RL step (half its direction was theirs) nor after it,
# 10 decisions a try instead of 6 (a steadier direction). The rate halves by itself if the first pass goes too far, and doubles when there is room.
export NOISE=${NOISE:-.15} SFT_SHARE=0 SFT_STEPS_GRPO=${SFT_STEPS_GRPO:-0} DECISIONS=10 RL_RATE=${RL_RATE:-1.25e-7} MEAN_STEPS=3  # 2.5e-7 put 28% outside the clip in the first pass of the dry run and was halved.
export IMAGE_LAYERS=12 CORRECTIONS=round-rl52 MIX_POOL=mix-live-3 TURNS_SET=turns-live-3 OPEN_TABLE_PLAY=1 LOOP_LESSONS=1 KEEP_STATES=1 KEEP=1 PANEL_BETWEEN=0 OVERLAP=0 LEAST_CLOSING=.77 LEAST_TURN=.35
export SLOTS=${SLOTS:-32} WORKERS=4 STATES_GB=30 CORRECTION_WORKERS=1 TURNS_LIVE=1 LESSONS_AHEAD=1 TURNS_AHEAD=1 RENDERER_BYTES=3.8e9 LESSON_PIECES=4 LESSON_CACHE=10e9 GB=34
