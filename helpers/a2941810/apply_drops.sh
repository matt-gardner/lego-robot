# From the auditors' final lists to a staged big run; starts nothing. usage: apply_drops.sh ORDINARY.txt CORRECTIONS.txt STORE-NAME [TABLE-PROCESSES]
# ORDINARY: pile_NNNN/traj_<id> per line (training only); CORRECTIONS: traj_<id> per line; STORE-NAME: 'sft-...', made if it isn't there. The shared ordinary view stays as it is.
set -eu
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; A=$1; B=$2; S=$3; N=${4:-8}
t() { echo "== $(date +%T) $*"; }
if [ ! -e "$LEGO_ROOT/data/$S/CURRENT.json" ]; then t "ordinary view and its table"; nice -n 19 $PY -W ignore drop_ordinary.py "$A" "$S"; fi
t "correction set"; FULL=100 nice $PY -W ignore drop_from_set.py all-corrections-1 "$B"
t "its table"; nice -n 19 $PY -W ignore table_set.py all-corrections-1 $N
echo "$LEGO_ROOT/data/$S" > ordinary-store
t "staging"; bash stage_big.sh
t "check"; for n in big-run-from-mask big-run-from-mask-16 big-run-from-670; do echo "-- $n"; nice $PY -W ignore check_staged.py $n "$A" "$B" 2>&1 | grep -v objc; done
t "what it draws"; nice $PY -W ignore draw_shares.py all-corrections-1 2>&1 | grep -v objc
t "READY"
