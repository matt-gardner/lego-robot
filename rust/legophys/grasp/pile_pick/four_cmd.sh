#!/bin/sh
# four_cmd.sh NPZ STEM "LABEL" -> /mnt/dockyard/lego-robot-data/review/four_cmd/STEM.{png,mp4} (0644)
set -e
D=/mnt/dockyard/lego-robot-data/review/four_cmd
T=/tmp/dpo/fc_$2
mkdir -p $T
REVIEW_DIR=$T sh "$(dirname "$0")/render_one.sh" "$1" "$2" "$3"
cp $T/dense_pick_$2.png $D/$2.png; cp $T/dense_pick_$2.mp4 $D/$2.mp4; cp $T/dense_pick_$2_mid.png /tmp/dpo/fc_$2_mid.png 2>/dev/null || true
chmod 644 $D/$2.png $D/$2.mp4
ls -la $D/$2.png $D/$2.mp4
