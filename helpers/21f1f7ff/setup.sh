#!/bin/bash
# Puts these files into /tmp/planner and makes the worktrees they run from. Nothing that exists is replaced. usage: setup.sh LOOP_COMMIT MAKERS_COMMIT      TO=/tmp/planner
set -e
HERE=$(cd "$(dirname "$0")" && pwd); TO=${TO:-/tmp/planner}; REPO=$(git -C "$HERE" rev-parse --show-toplevel)
[ $# = 2 ] || { sed -n 2p "$0"; exit 2; }
mkdir -p "$TO"
cp -n "$HERE"/*.sh "$HERE"/*.py "$HERE"/banned-any-size.txt "$TO"/
worktree() { [ -e "$TO/$1" ] || git -C "$REPO" worktree add -q --detach "$TO/$1" "$2"; }
worktree loop-live "$1"; worktree loop-run "$1"; worktree sight-live10 "$2"
[ -e "$TO/rulers.py" ] || cp "$TO/sight-live10/experiments/planner_takeover/rulers.py" "$TO/rulers.py"
git -C "$REPO" worktree list | grep "$TO/\(loop-live\|loop-run\|sight-live10\) "
