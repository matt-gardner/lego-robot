#!/bin/bash
# usage: rested.sh OUT ARGUMENTS...   playm.sh --rested with checkout lego-rest (rc6): whole places from home or from a hand standing over the pile; never a piece of an unplayed task or with enough lessons. By until.sh.
python3 /tmp/audit/wayin_lists.py /tmp/audit/barred-rested.txt /tmp/audit/rested-pieces.json || exit 1
export CHECKOUT=/workspace/lego-rest; out=$1; shift
exec bash /tmp/audit/playm.sh $out --rested --not-pieces /tmp/audit/rested-pieces.json "$@"
