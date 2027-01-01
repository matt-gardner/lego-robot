# Rehearsal of the end of switch25b.sh and resume_rl.sh in /tmp/reh: a small root behind a link, no trainer, no GPU.
set -u
. /Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work/env.sh
T=/tmp/reh; rm -rf $T; mkdir -p "$T/New Drive/root/data/collection-logs/episode-tests/a-train" "$T/New Drive/root/data/collection-logs/episode-tests/a-eval" "$T/New Drive/root/outputs" $T/w
for x in $D/data/* $D/data/.[a-z]*; do n=$(basename "$x"); [ $n = collection-logs ] || ln -s "$x" "$T/New Drive/root/data/$n"; done; ln -s $D/hf "$T/New Drive/root/hf"; ln -s $D/outputs/original-entity-sft-256-k "$T/New Drive/root/outputs/"
G="$T/New Drive/root/outputs/grasp-rl-1"; mkdir -p "$G/training" "$G/launcher-1"; cp $D/outputs/grasp-rl-1/training/*.jsonl $D/outputs/grasp-rl-1/training/summary.json "$G/training/"; head -c 5000000 $D/outputs/grasp-rl-1/training/state.pt > "$G/training/state.pt"
E2="$T/New Drive/root/data/collection-logs/episode-tests"; touch "$E2/a-train/ready.npz" "$E2/a-eval/ready.npz"; ln -s "$T/New Drive/root" $T/old
# The same scripts, but the last line prints the launch instead of starting it, and a running trainer does not stop them.
grep -v 'a trainer is running' $W/resume_rl.sh | sed 's#^\$PY scripts/sync_gpu_dashboard.py.*#say "would launch"; cat "$O/prepared.json" | head -12#; s#cd /Users/matt/lego-robot-episodes#cd /tmp#' > $T/w/resume.sh
export MANIFEST=$T/w/m.json
echo "1 manifest"; $PY $W/check_root.py $T/old | tail -3
echo "2 wrong token"; echo abc > "$E2/a-train-token.txt"; echo xyz > "$E2/a-eval-token.txt"; TOKEN=abc bash $T/w/resume.sh $T/old a-train a-eval | tail -2
echo "3 state changed"; cp "$G/training/state.pt" $T/w/s; printf x | dd of="$G/training/state.pt" bs=1 seek=99 conv=notrunc 2>/dev/null; echo abc > "$E2/a-eval-token.txt"; TOKEN=abc bash $T/w/resume.sh $T/old a-train a-eval | tail -3; cp $T/w/s "$G/training/state.pt"
echo "4 server ended"; touch "$E2/a-eval/STOPPED"; TOKEN=abc bash $T/w/resume.sh $T/old a-train a-eval | tail -1; rm "$E2/a-eval/STOPPED"
echo "5 all good"; TOKEN=abc bash $T/w/resume.sh $T/old a-train a-eval | tail -17
rm -rf $T
