#!/bin/bash
# Puts these files into /tmp/planner and makes the two worktrees they run from, both at one commit of main. Nothing that exists is replaced. usage: setup.sh COMMIT      TO=/tmp/planner
set -e
HERE=$(cd "$(dirname "$0")" && pwd); TO=${TO:-/tmp/planner}; REPO=$(git -C "$HERE" rev-parse --show-toplevel)
[ $# = 1 ] || { sed -n 2p "$0"; exit 2; }
git -C "$REPO" merge-base --is-ancestor "$1" origin/main || { echo "$1 is not on main"; exit 1; }
mkdir -p "$TO"
for file in "$HERE"/*.sh "$HERE"/*.py "$HERE"/banned-any-size.txt; do
  [ -e "$TO/$(basename "$file")" ] || cp "$file" "$TO"/
  cmp -s "$file" "$TO/$(basename "$file")" || echo "other than here, left as it is: $TO/$(basename "$file")"
done
for name in main-live loop-run; do [ -e "$TO/$name" ] || git -C "$REPO" worktree add -q --detach "$TO/$name" "$1"; echo "$name $(git -C "$TO/$name" log --oneline -1)"; done
