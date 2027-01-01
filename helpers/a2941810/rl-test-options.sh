# The RL test after the night (rl-plan.md), run folder rl-test-1. Read instead of rl-options.sh; WEIGHTS, SERVER and CORRECTIONS are given at the start.
export NAME=rl-test-1 STARTS="$W/rl-starts-test.json" HALF_REST=1 STARTS_EACH=20 EACH=8 SEED=5 AHEAD=3
export SEVERAL=1 PASSES=3 PARTS=4 ENOUGH=.15 MOST_OUTSIDE=.2 TIE=.1 EFFICIENCY=.5 RL_RATE=1.25e-7
export SFT_RATE=5e-7 IMAGE_RATE=5e-8 MEAN_STEPS=25 KEEP=1 PANEL_BETWEEN=1 OVERLAP=0
export SLOTS=${SLOTS:-24} WORKERS=${CYCLE_WORKERS:-5} STATES_GB=30
export TURNS_LIVE=1 CORRECTION_WORKERS=1 LESSONS_AHEAD=6 TURNS_AHEAD=6 RENDERER_BYTES=5e9 LESSON_PIECES=4 LESSON_CACHE=${CYCLE_CACHE:-12e9}
# Rates from the small real cycle (Dec 30 08:24Z, 2 mixed groups of 4): a fresh optimizer steps by the full rate, so 1e-6 put 75% of the probabilities outside the clip after 4 steps, 5e-7 57%, 2.5e-7 34%, 1.25e-7 19%.
# The 5 lessons at 5e-6 after it moved the same decisions 8 times as far (1.04 against .13): at a tenth of that rate both should move about alike.
export NEWEST=.8 UPRIGHT=.75 UPRIGHT_TURNED=.5
export LESSONS_FROM=night-1/state.pt  # The lessons go on with the optimizer of the night; the RL step has its own, kept in state.pt from cycle to cycle.
export MIX_WEIGHTS='{"ordinary": 0.795, "corrections": 0.595, "turn": 0.91, "push": 0.3}'  # Turned windows 35% (coordinator, Dec 30 12:3xZ): turning fell from .39 to .34 in the second half of the night.
