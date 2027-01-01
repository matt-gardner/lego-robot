#!/bin/bash
# Lets a running play_round.sh go on longer: its clock is paused, this script says when no attempt begins any more, and wakes it when the player has ended, so that it closes the round as usual.
# usage: longer_play.sh ROUND LAST-BEGIN-HH:MM OFF-HH:MM (UTC today)
cd "$(dirname "$0")"; . ./env.sh
at() { date -j -u -f "%Y-%m-%d %H:%M" "$(date -u +%Y-%m-%d) $1" +%s; }
S=$(pgrep -f "^bash play_round.sh $1 "); V=$(pgrep -f "validate.py play .*/$1/attempts")
[ "$(echo "$S" | wc -w)" -eq 1 ] && [ "$(echo "$V" | wc -w)" -eq 1 ] || { echo "not exactly one: script '$S' player '$V'"; exit 1; }
kill -STOP "$S"; trap 'kill -CONT "$S"' EXIT; say "clock of $S paused, player $V goes on"
while kill -0 "$V" 2>/dev/null && [ "$(ps -o stat= -p "$V" | cut -c1)" != Z ]; do N=$(date +%s)
  [ -e THERMAL-STOP ] && { say "stopped by heat"; break; }
  [ $N -ge $(at $2) ] && [ ! -e rollouts_finish ] && { say "no new attempts, the running ones end"; touch rollouts_finish; }
  [ $N -ge $(at $3) ] && { say "OUT OF TIME"; kill "$V"; sleep 5; break; }; sleep 2; done
say "player ended"
