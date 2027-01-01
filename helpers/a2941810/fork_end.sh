#!/bin/bash
# Ends F after its look 30 and S after its look 10 (the loop waits), then starts the loop. Started 12:05Z.
cd "$(dirname "$0")"; . ./env.sh; O="$LEGO_ROOT/outputs"
until [ -s "$O/fork-921-F/foretold-30.pkl" ]; do sleep 2; done; sleep 2; kill $(pgrep -f "^/[^ ]*python -W ignore fork_learn.py run F"); say "F ended after 30 looks"
until [ -s "$O/fork-921-S/foretold-10.pkl" ] || [ "$(date -u +%H%M)" -ge 1249 ]; do sleep 2; done; sleep 2; kill $(pgrep -f "^/[^ ]*python -W ignore fork_learn.py run S"); say "S ended"; sleep 15
export HEAVY=1 STEADY=1 STEADY_SLOTS=10 HOLD_C=.91
exec bash loop_c.sh loop-1 c-1/weights-492-mean "2027-01-02 02:00" loop-rc6-4 f6164ab7edd425a379d917fa009eeccc39532d7e05b83bc8e81cb709847baf9e
