#!/bin/bash
# N4: the winner's data plus "is it between the jaws, missed, or held" (grasps) and the same while carrying (places). Builds, checks and stages; starts nothing.
# Per step up to 2 single grasps and 1 single place give way; "near goal" and "set down beside" windows never do. Each kind counts the same.
cd "$(dirname "$0")"; . ./env.sh
export CODE_NAME=code-closing KINDS=$PWD/closing-n4/kinds.json DROP=$PWD/closing-n4/leave-out.txt
export INSTEAD='[{"sets":["grasp-closing-20261226-beside","grasp-closing-20261226-between","grasp-closing-20261226-missed","grasp-closing-20261226-holds"],"count":2,"of":["grasp-attempts-tonight"]},{"command":"place","sets":["round-3-addition-place-pairs-holds","round-3-addition-place-pairs-missed","round-3-addition-place-pairs-goal"],"count":1,"of":[],"keep":["near goal","set down beside"]}]'
bash build_added.sh closing-pairs round-4-B-closing-pairs "corrections/grasp-closing-20261226 other-commands/round-3-addition-place-pairs" closing-n4/frames.json grasp-closing-20261226-beside=1 && nice -n 10 "$PY" step_table.py closing-pairs
