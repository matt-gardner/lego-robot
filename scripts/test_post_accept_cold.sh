#!/bin/bash
# Tests for the cold pass in post_accept_gate.py (scratch copies only).
#  C1: COLD off -> warm sidecars byte-identical to the existing 5 s sidecars (default rule) and to the pre-change code path
#  C2: COLD on, workers 1 vs 4 -> byte-identical warm+cold sidecars, accepted.json, stdout
#  C3: cold 3 s on 0.6.13 seed 1343 reproduces cold_rebuild_probe.py numbers (net 0.017227778771495665 mm, window 0.020580645658659132 mm)
set -euo pipefail
P=/workspace/v0613/bin/python; G=$(dirname "$0")/post_accept_gate.py
SRC=/mnt/dockyard/lego-robot-data/outputs/pile-v13rim-test-0613release
SEEDS="seed_00900 seed_00903"
mk() {
  rm -rf $1; mkdir -p $1
  for s in $SEEDS; do cp -r $SRC/$s $1/; rm -f $1/$s/pile_0001/gate-post-accept*.json; done
  python3 -c "
import json;a=json.load(open('$SRC/accepted-pre-stability.json'));a['accepted']=[e for e in a['accepted'] if e['pile'].split('/')[0] in '$SEEDS'.split()];json.dump(a,open('$1/accepted.json','w'),indent=1)"
}
mk /tmp/c1; $P $G /tmp/c1 > /tmp/c1.out
for s in $SEEDS; do cmp $SRC/$s/pile_0001/gate-post-accept.json /tmp/c1/$s/pile_0001/gate-post-accept.json; test ! -e /tmp/c1/$s/pile_0001/gate-post-accept-cold.json; done
grep -q '"post_accept_cold' /tmp/c1/accepted.json && { echo "cold fields present with COLD off"; exit 1; }
echo "C1 COLD off: warm sidecars byte-identical to existing, no cold files/fields: OK"
mk /tmp/c2a; POST_ACCEPT_COLD=1 $P $G /tmp/c2a > /tmp/c2a.out
mk /tmp/c2b; POST_ACCEPT_COLD=1 POST_ACCEPT_WORKERS=4 $P $G /tmp/c2b > /tmp/c2b.out
for s in $SEEDS; do for f in gate-post-accept.json gate-post-accept-cold.json; do cmp /tmp/c2a/$s/pile_0001/$f /tmp/c2b/$s/pile_0001/$f; done
  cmp $SRC/$s/pile_0001/gate-post-accept.json /tmp/c2a/$s/pile_0001/gate-post-accept.json; done
cmp /tmp/c2a/accepted.json /tmp/c2b/accepted.json; cmp /tmp/c2a.out /tmp/c2b.out
echo "C2 COLD on: workers 1 == workers 4 (warm+cold sidecars, accepted.json, stdout); warm unchanged by COLD: OK"
B=/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0613-list26/batch_1310-1349
rm -rf /tmp/c3; mkdir -p /tmp/c3; cp -r $B/seed_01343 /tmp/c3/; rm -f /tmp/c3/seed_01343/pile_0001/gate-post-accept*.json
POST_ACCEPT_SECONDS=3 POST_ACCEPT_PATH_MM=1e9 $P -c "
import sys; sys.path.insert(0,'$(dirname "$0")'); import post_accept_gate as g, json; from pathlib import Path
r=g.measure_cold(Path('/tmp/c3/seed_01343/pile_0001'))
print('cold 3 s net',r['max_net_mm'],'window',r['max_window_path_mm'],'pose_err',r['cold_rebuild_pose_err_m'])
assert r['max_net_mm']==0.017227778771495665 and r['max_window_path_mm']==0.020580645658659132 and r['cold_rebuild_pose_err_m']==0.0, r
print('C3 probe numbers reproduced exactly: OK')"
grep -h cold_max_net_mm /tmp/c2a.out | head -2
rm -rf /tmp/c1 /tmp/c2a /tmp/c2b /tmp/c3 /tmp/c1.out /tmp/c2a.out /tmp/c2b.out
echo ALLCOLDTESTS
