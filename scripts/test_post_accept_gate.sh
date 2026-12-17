#!/bin/bash
# Scratch tests for post_accept_gate.py: default byte-identity vs existing sidecars, worker-count independence, path mode.
set -euo pipefail
SRC=/mnt/dockyard/lego-robot-data/outputs/pile-v13rim-test-0613release
P=/workspace/v0613/bin/python; G=/workspace/lego-v13/scripts/post_accept_gate.py
SEEDS="seed_00900 seed_00903 seed_00904 seed_00908"
mk() {  # fresh scratch run dir without any gate sidecars, pre-stability accepted list restricted to SEEDS
  rm -rf $1; mkdir -p $1
  for s in $SEEDS; do cp -r $SRC/$s $1/; rm -f $1/$s/pile_0001/gate-post-accept*.json; done
  python3 -c "
import json;a=json.load(open('$SRC/accepted-pre-stability.json'));a['accepted']=[e for e in a['accepted'] if e['pile'].split('/')[0] in '$SEEDS'.split()];json.dump(a,open('$1/accepted.json','w'),indent=1)"
}
mk /tmp/pa_d1; $P $G /tmp/pa_d1 > /tmp/pa_d1.out
for s in $SEEDS; do cmp $SRC/$s/pile_0001/gate-post-accept.json /tmp/pa_d1/$s/pile_0001/gate-post-accept.json; done
echo "T1 default fresh == existing sidecars: OK"
mk /tmp/pa_d4; POST_ACCEPT_WORKERS=4 $P $G /tmp/pa_d4 > /tmp/pa_d4.out
for s in $SEEDS; do cmp /tmp/pa_d1/$s/pile_0001/gate-post-accept.json /tmp/pa_d4/$s/pile_0001/gate-post-accept.json; done
cmp /tmp/pa_d1/accepted.json /tmp/pa_d4/accepted.json; cmp /tmp/pa_d1.out /tmp/pa_d4.out
echo "T2 workers 1 == workers 4 (sidecars, accepted.json, stdout): OK"
mk /tmp/pa_p1; POST_ACCEPT_PATH_MM=0.5 POST_ACCEPT_ROT_RAD=0.01 $P $G /tmp/pa_p1 > /tmp/pa_p1.out
mk /tmp/pa_p4; POST_ACCEPT_WORKERS=4 POST_ACCEPT_PATH_MM=0.5 POST_ACCEPT_ROT_RAD=0.01 $P $G /tmp/pa_p4 > /tmp/pa_p4.out
for s in $SEEDS; do cmp /tmp/pa_p1/$s/pile_0001/gate-post-accept-5s-path30fps.json /tmp/pa_p4/$s/pile_0001/gate-post-accept-5s-path30fps.json; done
cmp /tmp/pa_p1/accepted.json /tmp/pa_p4/accepted.json
echo "T3 path mode workers 1 == workers 4: OK"
python3 -c "
import json
for s in '$SEEDS'.split():
  a=json.load(open('/tmp/pa_d1/%s/pile_0001/gate-post-accept.json'%s)); b=json.load(open('/tmp/pa_p1/%s/pile_0001/gate-post-accept-5s-path30fps.json'%s))
  same=all(a[k]==b[k] for k in a if k not in ('rejected','not_fully_at_rest'))
  print(s,'legacy fields equal in path mode:',same,'frames',b['frames'],'win_path_mm',round(b['max_window_path_mm'],4),'win_rot',round(b['max_window_rot_rad'],5),'rej',b['rejected'])
a=json.load(open('/tmp/pa_p1/accepted.json'));print(a['gates'][-1])"
echo ALLTESTS
