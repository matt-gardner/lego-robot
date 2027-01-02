#!/bin/bash
# Everything the runs use goes to origin (Matt, Jan 1: "aren't you all checking in code to a shared repo?"): the checkout as it lies on the disk, with its tests, and the scripts of this folder under helpers/a2941810/. No data, no weights, no secrets.
# It builds the commit with an index of its own: neither the checkout, its branch nor a running process is touched.
# usage: commit_code.sh "what changed"     prints the pushed commit as its last line; ends with 1 if origin does not have it
set -e -o pipefail
cd "$(dirname "$0")"; . ./env.sh; B=helper/training-loop; G="$CODES/code-closing"; HERE=$PWD
export GIT_INDEX_FILE=$(mktemp /tmp/a294-index.XXXXXX); trap 'rm -f "$GIT_INDEX_FILE"' EXIT; rm -f "$GIT_INDEX_FILE"
g() { git -C "$G" "$@"; }
if grep -nE "ghp_[A-Za-z0-9]|github_pat_|sk-[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE|xox[bp]-" ./*.py ./*.sh ./*.md > /dev/null; then [ "$(grep -lE "ghp_[A-Za-z0-9]|github_pat_|sk-[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE|xox[bp]-" ./*.py ./*.sh ./*.md)" = ./commit_code.sh ] || { echo "looks like a secret, nothing committed" >&2; exit 1; }; fi
g fetch -q origin
parent=$(g rev-parse -q --verify "origin/$B" || g rev-parse HEAD)
g read-tree HEAD
(cd "$G"; git add -u; git ls-files -o --exclude-standard -- src scripts tests docs configs | grep -v -e '\.orig$' -e '\.before' | while IFS= read -r f; do git add -- "$f"; done)
find . -maxdepth 2 -type f \( -name '*.py' -o -name '*.sh' -o -name '*.md' \) -not -path './venv/*' -not -path './.pytest_cache/*' -size -500k | sed 's#^\./##' | sort | while IFS= read -r f; do
  x=100644; [ -x "$f" ] && x=100755; printf '%s %s\t%s\n' $x "$(g hash-object -w "$HERE/$f")" "helpers/a2941810/$f"; done | g update-index --index-info
tree=$(g write-tree)
if [ "$tree" = "$(g rev-parse "$parent^{tree}")" ]; then made=$parent; else made=$(g commit-tree "$tree" -p "$parent" -m "${1:-Training loop: code as it runs}"); fi
g push -q origin "$made:refs/heads/$B"
g fetch -q origin; [ "$(g rev-parse "origin/$B")" = "$made" ] || { echo "origin has another commit" >&2; exit 1; }
echo "$made"
