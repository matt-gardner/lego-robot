# Resumes grasp-rl-1. usage: [TOKEN=...] [MANIFEST=FILE] resume_rl.sh ROOT TRAIN_SERVER EVAL_SERVER [ORIGINAL]. ROOT holds data, outputs, hf, lego-canonical. ORIGINAL: the place it was copied from.
# TOKEN: what the servers' side wrote into episode-tests/SERVER-token.txt. Seeing it here proves that both sides use the same folder.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; . $W/env.sh
D=$1; E=$D/data/collection-logs/episode-tests; O=$D/outputs/grasp-rl-1; export HF_HOME=$D/hf SO101_LDRAW_SOURCE=$D/data/catalog/source LEGO_ROOT=$D
case "$D" in
  /Library/MgardnerWeb/*) ;;  # The old place has no marker.
  *) [ "$(cat "$D/.lego-data-root" 2>/dev/null)" = "lego-robot-data on App Storage" ] || { say "$D is not marked as the data root (.lego-data-root); is the drive connected?"; exit 1; }
     git -C /Users/matt/lego-robot-episodes merge-base --is-ancestor 6dec3148 HEAD || { say "the trainer's checkout cannot load from a new place yet; it needs 6dec3148"; exit 1; } ;;
esac
pgrep -f "^[^ ]*python[^ ]* .*(train_rl.py|so101.train_entity_sim)" > /dev/null && { say "a trainer is running; nothing started"; exit 1; }
$PY $W/check_root.py "$D" ${4:+"$4"} || { say "not resumed at $D"; exit 1; }
for s in $2 $3; do [ -e "$E/$s/ready.npz" ] && [ ! -e "$E/$s/STOPPED" ] || { say "server $s is not ready at $E"; exit 1; }; done
if [ -n "${TOKEN:-}" ]; then for s in $2 $3; do [ "$(tr -d '[:space:]' < "$E/$s-token.txt" 2>/dev/null)" = "$TOKEN" ] || { say "the token of $s is not seen at $E: not the servers' folder"; exit 1; }; done; say "tokens seen"; fi
say "drive: $(df "$E" | tail -1)"
$PY $W/prepare_rl.py grasp-rl-1 k $2 $3 --decisions 6 --easier 0 --whole 0 --length-weight 0.5 || exit 1
say "resumes at $D"; cd /Users/matt/lego-robot-episodes
$PY scripts/sync_gpu_dashboard.py --local --job-id grasp-rl-1 --output "$O" --launch-command "$O/prepared.json" > $W/grasp-rl-1c.log 2>&1; say "RL ended, status $?"
