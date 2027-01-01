# GRPO without an end (Matt, Jan 1 21:31Z "Why not be running rl now?"; 262ce8a1 21:33Z). On top of grpo-options.sh; read anew at every start of the trainer.
export STARTS="$W/rl-starts-grpo2.json" STARTS_EACH=10 AHEAD=2  # Two updates ahead: a moved level reaches the starts after one or two updates.
# All training starts there are, made anew at every start of the trainer, from what was played so far (262ce8a1, Jan 1 21:36Z).
PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:." "$PY" -W ignore rl_grpo2_lists.py "$STARTS" $(( $(tail -1 "$LEGO_ROOT/outputs/grpo-2/log.jsonl" | jq .update) + 1 )) 2>&1 | grep -v objc >> grpo2-lists.log || echo "the start list could not be made anew; the old one is used"
export PASSES=2 LEAST_CHANGE=.03 ROOM=.03  # A batch is used once; a second time only if the first pass moved it by less than .03. The rate doubles only while under 3% are outside the clip, and halves by itself over 20%.
export NOISE=.3  # From update 9 on (262ce8a1, Jan 1 21:5xZ): with .15 four cycles moved the plans by .3 mm, an eighth of the noise itself; the clip and the small noise bind. Falls back to .2 if the training tries of like kinds fall clearly.
export LEVELS=1  # The starting point follows success, for each kind by itself (rl_levels.py; Matt's direction, back from update 20 on). Without it every row begins as listed.
export MIX="8 places, 2 grasps, starting point by level, at least 5 of 10 from rest"  # Written into every line of log.jsonl. Lines without it, updates 6-19: 5 from rest, 5 from a kept state, 2 of them or 1 with the piece in the hand.
export MOST_APART=.05  # Decisions that do not fit their stored probability stay out (cycle 3 of grpo-1).
export PANEL_EVERY=10 KEEP=10 MEAN_STEPS=10 HOLD_AT_ONCE=1 TIDY=1
