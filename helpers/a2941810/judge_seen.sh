# After the seen-box run: the 106 in the coordinator's order. Starts by itself when the run has ended with its average saved. usage: judge_seen.sh
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh
while ! grep -q " ended$" run-seen.log; do sleep 3; done; sleep 8
[ -e "$LEGO_ROOT/outputs/seen-box-from-g/training/averaged/model.pt" ] || { say "NO AVERAGE: the run did not end well"; exit 1; }
$PY run_state.py seen-box-from-g | grep -v "^  "
NEW=seen-box-from-g/training/averaged OLD=seen-check-a2941810/training/best
bash play_seen.sh seenbox $NEW errors; bash play_seen.sh converted $OLD errors; bash play_seen.sh seenbox $NEW exact; bash play_seen.sh converted $OLD exact
for how in errors exact; do say "new run against converted G, told $how"; $PY -W ignore validate.py compare validation/seenbox-$how validation/converted-$how 2>/dev/null; done
say "converted G told without errors, against G as it was"; $PY -W ignore validate.py compare validation/converted-exact validation/G-old 2>/dev/null
say "ALL PLAYED"
