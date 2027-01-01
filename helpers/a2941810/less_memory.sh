#!/bin/bash
# Cycle 2 of the RL test peaked at 36.8 GB (limit 35). While the measurement after cycle 3 plays, the script that runs the test (its PID is given) is paused; when the measurement is closed it is ended and begun anew with less memory. It goes on with cycle 4 by itself.
# usage: less_memory.sh PID
cd "$(dirname "$0")"; . ./env.sh; P=$1; C="$LEGO_PLANNER/other-commands/rl-measure-2/attempts/CLOSED"
ps -o command= -p "$P" | grep -q "rl_test.sh night-1/weights-1500-mean round-rl34" || { say "PID $P is not the test"; exit 1; }
until pgrep -f "play_round.sh rl-measure-2 " > /dev/null; do ps -p "$P" > /dev/null || { say "the test ended before the measurement"; exit 1; }; sleep 1; done
kill -STOP "$P"; say "measurement 2 plays, the test's script is paused"
while pgrep -f "play_round.sh rl-measure-2 " > /dev/null; do R=$(pgrep -f "play_round.sh rl-measure-2 " | head -1); case "$(ps -o state= -p "$R")" in Z*) break;; esac; sleep 2; done
[ -e "$C" ] || { say "MEASUREMENT rl-measure-2 NOT CLOSED: the script goes on and says why"; kill -CONT "$P"; exit 1; }
"$PY" clean_1400.py measure-2 go
kill -KILL "$P"; say "begins anew with 4 renderers and a smaller cache"
export CYCLE_WORKERS=4 CYCLE_CACHE=9e9
"$PY" rl_measure.py rl-measure-1 rl-measure-2
exec bash rl_test.sh night-1/weights-1500-mean round-rl34
