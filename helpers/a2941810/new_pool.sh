#!/bin/bash
# A new pool of turned scenes beside the one in use: mix-live-N and the set turns-live-N. Used with `export MIX_POOL=mix-live-N TURNS_SET=turns-live-N` in rl-options.sh. usage: new_pool.sh N "round12 round13 ..."      CPU, some 10 GB for a while
cd "$(dirname "$0")"; . ./env.sh; export MIX_POOL="mix-live-$1" TURNS_SET="turns-live-$1" MORE_ROUNDS="$2" MORE_SETS="$(for r in $2; do printf 'turns-%s ' "$r"; done)"
[ -e "$LEGO_ROOT/data/corrections/$TURNS_SET" ] && { say "$TURNS_SET is there already"; exit 1; }
bash rl_mix_prepare.sh || exit 1; [ -s "$MIX_POOL/rows.pkl" ] || { say "NO POOL"; exit 1; }
nice -n 10 "$PY" -W ignore turns_live.py build 2>&1 | grep -v -e objc -e jitc; nice -n 10 "$PY" -W ignore turns_live_ticks.py 2>&1 | grep -v -e objc -e jitc
"$PY" - <<'E'
import json, os, pickle
from pathlib import Path
old, new = (pickle.loads((Path(d) / 'rows.pkl').read_bytes()) for d in ('mix-live', os.environ['MIX_POOL']))
ids = lambda pool: {k: [(r['id'], r.get('tick'), r['pile']) for r in v] for k, v in pool['asked'].items()}
print('PANEL THE SAME' if ids(old) == ids(new) else 'PANEL CHANGED', {k: len(v) for k, v in new['asked'].items()}, '| pools', {k: (len(old['pools'][k]), len(new['pools'][k])) for k in new['pools']}, '| live windows', len(json.loads((Path(os.environ['MIX_POOL']) / 'keys.json').read_text())))
E
say "NEW POOL $1 READY"
