# Replaces /tmp/rs_env.sh, which the power outage deleted.
# The one place that says where the data are; every script here takes it from LEGO_ROOT.
# Since the move of Dec 26 the data are at lego-robot/data, before it at lego-robot-data. CODES (code-mask, code-pairs, code-seen) stays in its outputs/scratch-a2941810 until somebody moves it to lego-robot/code.
NEW="/Volumes/App Storage/lego-robot"
if [ -e "$NEW/data/.lego-data-root" ]; then export LEGO_ROOT="${LEGO_ROOT:-$NEW/data}"; else export LEGO_ROOT="${LEGO_ROOT:-/Volumes/App Storage/lego-robot-data}"; fi
if [ -e "$NEW/code/code-seen/src" ]; then export CODES="$NEW/code"; else export CODES="$LEGO_ROOT/outputs/scratch-a2941810"; fi
D=$LEGO_ROOT
export LEGO_PLANNER="${LEGO_PLANNER:-/Volumes/App Storage/lego-robot/planner}"  # The planner's folder, on the new drive since Dec 25, 22:53. The old path under ~/data is a stub.
[ -e "$LEGO_PLANNER/.lego-planner-root" ] || { echo "$LEGO_PLANNER is not marked as the planner's folder"; exit 1; }
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work
# CHECKOUTS holds lego-robot, lego-robot-next, lego-robot-turned ...; the copies on the new drive count only once the data are there too.
# The new path has a space and $PY stands unquoted in many scripts, so there it goes through the link venv.
if [ -e "$NEW/data/.lego-data-root" ]; then
  export CHECKOUTS="$NEW/code"; [ -e "$W/venv" ] || ln -s "$CHECKOUTS/lego-robot/.venv" "$W/venv"; PY=$W/venv/bin/python
else export CHECKOUTS=/Users/matt; PY=/Users/matt/lego-robot/.venv/bin/python; fi
E=$D/data/collection-logs/episode-tests
P=original-entity-sft-256
export PYTHONUNBUFFERED=1 HF_HOME=$D/hf HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 SO101_LDRAW_SOURCE=$D/data/catalog/source
# Prints the GPU programs that run. Anchored, so that a shell that only names one does not count; the path on the new drive has a space.
gpu_busy() { pgrep -fl "^(/Volumes/App Storage/)?[^ ]*[Pp]ython[^ ]* .*(rollouts\.py play|validate\.py play|score4\.py|closing\.py score|mirror\.py score|train_rl\.py|so101\.train_entity_sim)"; }
say() { echo "$(date +%T) $*"; }
