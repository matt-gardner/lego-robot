#!/bin/bash
# When a night run is over: at once the 60 grasps from rest and from poses like Matt's with its newest mean. usage: after_night.sh PID-OF-THE-NIGHT-RUN NAME SERVER TAG
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs/$2"
while kill -0 "$1" 2>/dev/null; do sleep 2; done
S=$(ls -d "$O"/weights-*-mean | sed 's/.*weights-\([0-9]*\)-mean/\1/' | sort -n | tail -1); L=$(tail -1 "$O/log.jsonl" | jq .step)
say "$2 is over after step $L; newest mean $S"; [ -s "$O/weights-$S-mean/model.pt" ] || { say "no weights"; exit 1; }
while gpu_busy > /dev/null; do sleep 2; done
exec bash anywhere.sh "$3" "$2/weights-$S-mean" "$4"
