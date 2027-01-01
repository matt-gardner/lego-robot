#!/bin/bash
# Closes a set after the pictures, only if every recording in use.txt has its frames. usage: close.sh NAME ...
R=/mnt/data/lego-planner-takeover/results
for n in "$@"; do python3 - $R/$n <<'Q' && touch $R/$n/CLOSED && wc -l $R/$n/use.txt && sha256sum $R/$n/use.txt
import json, sys
use, frames = open(sys.argv[1] + '/use.txt').read().split(), json.load(open(sys.argv[1] + '/frames.json'))
bad = [k for k in use if None in (frames.get(k, {}).get('start'), frames.get(k, {}).get('closes'))]
print(sys.argv[1], len(use), 'recordings, without frames', len(bad), bad[:3]); sys.exit(bool(bad) or not use)
Q
done
