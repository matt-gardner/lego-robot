#!/bin/bash
# usage: matt_wait.sh   Ends, and so wakes the session, as soon as a job of Matt's without ID.place.json lies in the queue. By until.sh.
Q=/mnt/data/lego-planner-takeover/work/matt-queue
while true; do
    for f in $Q/20*.json; do
        case $f in *.place.json|*.grasp.json) continue;; esac
        case " $* " in *" $(basename "${f%.json}") "*) continue;; esac  # Already being answered.
        [ -n "$GATHER" ] && grep -q "\"pile\": \"$GATHER\"" "$f" && grep -q '"use": "test"' "$f" && continue  # Test plays on this pile are answered together later.
        [ -e "${f%.json}.place.json" ] || { echo "NEW JOB $f $(date -u)"; exit; }
    done
    sleep 10
done
