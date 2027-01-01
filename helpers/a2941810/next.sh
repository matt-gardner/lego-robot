# After the Gallery's window: publisher on the new main (stays on), pile_0021's video again. After the comparison: the short trainer check. Log: next.log
set -u
. /Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work/env.sh
until grep -q "^begins" $W/compare_weights.log; do sleep 1; done
cd /Users/matt/lego-robot-episodes; export PYTHONPATH=src
T=$W/again; rm -rf $T; $PY -W ignore scripts/render_recordings.py $D/data $T pile_0021/traj_788b88036743fa85fd8e --every 2 2>&1 | grep -v "objc\|jitc"
[ -s $T/place-pile_0021.mp4 ] && chmod 644 $T/place-pile_0021.mp4 && cp -p $T/place-pile_0021.mp4 $D/review/samples-20261224/.new.mp4 && mv $D/review/samples-20261224/.new.mp4 $D/review/samples-20261224/place-pile_0021.mp4 && say "video replaced"
cd /Users/matt/lego-robot-publisher; PYTHONPATH=$PWD/src $PY -W ignore scripts/publish_sft_view.py $D/data --watch --every 1800 > $W/publisher.log 2>&1 &
say "publisher started, $!"
until grep -q "weights compared" $W/check.log; do sleep 2; done
cd /Users/matt/lego-robot-episodes; C=$W/rl-check; rm -rf $C; : > $W/rl-check.log
check() { $PY -W ignore scripts/train_rl.py $D/data $D/outputs/$P-k/training $C --server $E/$1 --decisions 6 --groups 8 "${@:2}" >> $W/rl-check.log 2>&1; r=$?; say "trainer check on $1 done, status $r"; return $r; }
say "short check begins, code $(git log --oneline -1)"
check rl-check-resume-2 --updates 2 && check rl-check-resume-3 --updates 3 --most-change 1e-9
rm -rf $W/rl-check-logs; mkdir -p $W/rl-check-logs; cp $C/*.jsonl $C/summary.json $W/rl-check-logs/; rm -rf $C; say "checked"
wait
