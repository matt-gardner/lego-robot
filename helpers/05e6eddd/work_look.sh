#!/bin/bash
# usage: work_look.sh WORK BATCH   Audits other-commands/WORK (held_states.py, play_places.py) and draws what no earlier batch has shown: results/content-audit/WORK-sheets/audit-BATCH-*.jpg. One process. By until.sh.
export ROOT=$1 NICE=19 MUJOCO_GL=egl
python3 /tmp/audit/held_as_states.py /mnt/data/lego-planner-takeover/other-commands/$1
exec bash /tmp/audit/rl_sheets2.sh audit $2
