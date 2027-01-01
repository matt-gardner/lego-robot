#!/bin/bash
# Round 8 as ONE owned job: play, build of the corrections, rendering + training, tests; each waits for the one before by itself. usage: round8.sh
cd "$(dirname "$0")"; . ./env.sh; at() { date -j -u -f "%Y-%m-%d %H:%M:%S" "$(date -u +%F) $1:00" +%s; }
RECORDINGS="$LEGO_PLANNER/other-commands/dagger-8/data" bash play_round.sh dagger-8 sft-heaps-17 turn-mix-6/training/averaged 35 > play8.log 2>&1 &
sleep 20; bash build_own.sh dagger-8 $(at 13:46) > build-dagger-8.log 2>&1 &
sleep 30; NEW_T="turns-round10 turns-round10b turns-replace-3" NEW_P="push-3 push-4" bash block_mix7.sh 13:59 15:00 > block-mix7.log 2>&1 &
sleep 40; bash tests_mix7.sh $(at 15:12) > tests-mix7.log 2>&1 &
wait; tail -12 tests-mix7.log | cut -c1-250; say "ROUND 8 OVER"
