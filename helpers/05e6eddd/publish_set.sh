#!/bin/bash
# usage: [AFTER="earlier sets"] publish_set.sh SET WORK   After ALL new pictures of WORK were looked at: frames of its grasps, names of weights, closing as other-commands/SET (8 a pile), the loader's and training's check, and, only if every answer is good, publication; then overlap.py.
cd /tmp/audit || exit 1; export NICE=5; O=/mnt/data/lego-planner-takeover/other-commands; r="bash run.sh /tmp/audit"
$r/frames_of.py $2 > /dev/null || exit 1
$r/name_weights.py --do $2 | tail -n 1
$r/work_close.py $1 8 $2 | head -c 300; echo
found=$($r/loads.py $O/$1 | tail -n 1); echo "$found"
echo "$found" | grep -q "{'good': [0-9]*}$" || { echo "NOT PUBLISHED: not all good"; exit 1; }
$r/mass_publish.py --do $1
python3 overlap.py | cut -c1-40
