#!/bin/bash
# Per-batch HEADLINE triage (Matt's scoring rule): export every failed attempt of a production batch as a portable
# state (on the batch's own build), rebuild each cold on that build, Rapier-Coulomb oracle, then report
# ENGINE (fails where the reference holds, or > 1 mm overlap) vs PHYSICAL vs WARM-ONLY.
# usage: triage_headline.sh BATCH_DIR PYTHON TAG
set -u
B=$1; PY=$2; TAG=$3
HERE=/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests
OUT=/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/triage/headline-$(basename $(dirname $B))-$(basename $B)
mkdir -p $OUT
cd $HERE
$PY rejudge.py export $B $TAG $OUT > $OUT/export.log 2>&1
$PY rejudge.py eval $OUT $TAG > $OUT/eval.log 2>&1
$PY rejudge.py oracle $OUT > $OUT/oracle.log 2>&1
N=$(cat $B/seed_*/attempts.jsonl 2>/dev/null | wc -l)
F=$(ls $OUT/states | wc -l)
{ echo "batch $B: $N attempts, $F failed (exported)"; $PY rejudge.py report $OUT | sed -n '/HEADLINE/,$p'; } > $OUT/HEADLINE.txt
cat $OUT/HEADLINE.txt
