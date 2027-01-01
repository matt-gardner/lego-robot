#!/bin/bash
# After a round's play: waits for both correctors, builds, trains and tests in one go, so that the GPU does not wait. Stops at the first error.
# usage: after_play.sh N PARENT-RUN BASE-SET LATEST-HH:MM "SECOND-JSON" "OF-JSON"      env: RESERVED LEAST HOME_WINDOWS
#   N: the round's number. After LATEST (UTC) it goes on with whatever has closed, and says so.
set -euo pipefail
cd "$(dirname "$0")"; . ./env.sh
N=$1; R="dagger-$1"; A="$LEGO_PLANNER/other-commands/$R"; B="$LEGO_PLANNER/results/$R"; END=$(date -j -u -f "%Y-%m-%d %H:%M" "$(date -u +%Y-%m-%d) $4" +%s)
until [ -e "$A/attempts/CLOSED" ]; do sleep 3; done; say "attempts closed: $(cat "$A/attempts/CLOSED")"
done1() { [ -e "$B/CLOSED" ] || [ -e "$A/before-lift/CLOSED" ]; }
until done1 && [ -e "$A/places-after-pick/CLOSED" ]; do [ $(date +%s) -ge $END ] && { say "NOT WAITING ANY LONGER"; break; }; sleep 3; done
F=(); U=(); S=""
if done1; then F+=("other-commands/$R/before-lift"); U+=("$B/use.txt"); S="$B/frames.json"; else say "MISSING: before the lift"; fi
if [ -e "$A/places-after-pick/CLOSED" ]; then F+=("other-commands/$R/places-after-pick"); U+=("$A/places-after-pick/use.txt"); else say "MISSING: places after the lift"; fi
[ ${#F[@]} -gt 0 ] || { say "no corrections at all"; exit 1; }
wc -l "${U[@]}"
"$PY" - "$R" "$B/kinds.json" "$A/places-after-pick/kinds.json" "${U[@]}" <<'E'
import json,sys
from collections import Counter
from pathlib import Path
for f in sys.argv[2:4]:
    if Path(f).exists(): print(Path(f).parent.name, dict(Counter(json.loads(Path(f).read_text()).values()).most_common()))
E
bash build_round.sh "$R" "$2" "$3" "$R" "${F[*]}" "$(IFS='|'; echo "${U[*]}")" "$S" "$5" "$6"
say "TRAINING BEGINS"; export CODE_NAME=code-closing
bash slot.sh "$R" "dagger$N"
