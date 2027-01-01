#!/bin/bash
# usage: set_up_tools.sh   In a new container, from helpers/05e6eddd of a checkout: puts the tools where they expect to be (/tmp/audit) and makes the checkouts they run from under /workspace. Overwrites nothing. The Python environment comes from results/continue-tools/set_up.sh in the data folder.
here=$(cd "$(dirname "$0")" && pwd); repo=$(git -C "$here" rev-parse --show-toplevel) || exit 1
mkdir -p /tmp/audit/ret /tmp/audit/lib
cp -n "$here"/*.py "$here"/*.sh "$here"/*.txt /tmp/audit/
git -C "$repo" fetch -q origin || exit 1
while read -r name commit; do
  [ -e /workspace/$name ] || git -C "$repo" worktree add --detach /workspace/$name $commit || exit 1
done < "$here/checkouts.list"
echo "ready; next: python3 /tmp/audit/pushed.py"
