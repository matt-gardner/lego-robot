#!/bin/bash
# usage: look_all.sh BATCH WORK...   work_look.sh for each, one after the other.
n=$1; shift
for w in "$@"; do echo "== $w"; bash /tmp/audit/work_look.sh $w $n 2>&1 | tail -n 7; done
echo ALLDRAWN
