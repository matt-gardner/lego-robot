#!/bin/bash
# usage: set_up_tools.sh   Everything the tools here need, in a new container or over an older set-up; needs no other script. From helpers/05e6eddd of a checkout, which always wins:
#   ~/venvs/continue   the Python environment of python-env.txt, if it is not there yet, and /tmp/audit/lib
#   /tmp/audit         these tools. One of the same name that differs is replaced; the old one goes to /tmp/audit/replaced-TIME
#   /workspace         the checkouts of checkouts.list, each at its commit, lego-frommain at origin/main, and lego-tools if it is missing. A checkout with changes of its own is not touched: then this ends with an error
# The data drive has to be at /mnt/data/lego-planner-takeover. Stop what runs from /tmp/audit first.
here=$(cd "$(dirname "$0")" && pwd); repo=$(git -C "$here" rev-parse --show-toplevel) || exit 1
[ -d /mnt/data/lego-planner-takeover/loop ] || { echo "the data drive is not at /mnt/data/lego-planner-takeover"; exit 1; }
fail=0
mkdir -p /tmp/audit/ret /tmp/audit/lib
old=/tmp/audit/replaced-$(date -u +%Y%m%d-%H%M%S)
for file in "$here"/*.py "$here"/*.sh "$here"/*.txt; do
  there=/tmp/audit/$(basename "$file")
  cmp -s "$file" "$there" && continue
  [ -e "$there" ] && { mkdir -p "$old"; mv "$there" "$old/" || exit 1; echo "replaced $(basename "$file")"; }
  cp -p "$file" "$there" || exit 1
done
python=~/venvs/continue/bin/python
[ -x $python ] || { uv venv -q --python 3.12 ~/venvs/continue && uv pip install -q -p $python -r "$here/python-env.txt"; } || exit 1
[ -d /tmp/audit/lib/sklearn ] || uv pip install -q -p $python --target /tmp/audit/lib --no-deps scikit-learn joblib threadpoolctl cloudpickle narwhals || exit 1
git -C "$repo" fetch -q origin || exit 1
at() {  # NAME COMMIT
  local where=/workspace/$1 wanted; wanted=$(git -C "$repo" rev-parse --verify -q "$2^{commit}") || { echo "$1: no commit $2"; fail=1; return; }
  if [ ! -e "$where" ]; then git -C "$repo" worktree add -f --detach "$where" "$wanted" > /dev/null 2>&1 || { echo "$1: cannot be made"; fail=1; }; return; fi
  [ "$(git -C "$where" rev-parse HEAD)" = "$wanted" ] && return
  [ -z "$(git -C "$where" status --porcelain)" ] || { echo "$1: stands at $(git -C "$where" rev-parse --short HEAD) with changes of its own, not at $2"; fail=1; return; }
  echo "$1: from $(git -C "$where" rev-parse --short HEAD) to ${wanted:0:8}"
  git -C "$where" fetch -q origin && git -C "$where" checkout -q --detach "$wanted" || { echo "$1: cannot be moved"; fail=1; }
}
while read -r name commit; do at $name $commit; done < "$here/checkouts.list"
at lego-frommain origin/main
[ -e /workspace/lego-tools ] || at lego-tools HEAD
for file in "$here"/*.py "$here"/*.sh "$here"/*.txt; do cmp -s "$file" "/tmp/audit/$(basename "$file")" || { echo "not as here: $(basename "$file")"; fail=1; }; done
[ $fail = 0 ] && echo "ready, tools of $(git -C "$repo" rev-parse --short HEAD)" || { echo "NOT READY, see above"; exit 1; }
